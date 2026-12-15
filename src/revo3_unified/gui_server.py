"""Zero-dependency local Web GUI host server for guided REVO3 Ultra21 Unified SysID.

Serves a 5-step Chinese engineering wizard over ``http.server.ThreadingHTTPServer``
with Server-Sent Events (SSE) live log streaming, subprocess-isolated ``collect`` and
``fit`` execution (fork-safe for multi-core C-pthread CMA-ES / Gauss-Newton), real-time
21-DoF health telemetry, emergency software-stop (E-STOP), Laplace Posterior DR export,
and one-click standalone ZIP asset download.
"""
from __future__ import annotations

import faulthandler
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import importlib.util
import io
import json
import mimetypes
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
import zipfile

import mujoco
import numpy as np

from . import __version__
from ._c_kernel import get_unified_c_lib
from .constants import DOF
from .dynamics import UnifiedConfig, UnifiedPosteriorDR, UnifiedRevo3Model
from .exporter import export_all_assets
from .isaaclab_actuator import Revo3UnifiedBatchedActuatorCore
from .model import build_model_index, compile_revo3_model
from .paths import (
    build_internal_module_cmd,
    default_dataset_path,
    default_plans_dir,
    default_pretrained_dir,
    default_pretrained_json,
    default_usd_path,
    default_writable_work_root,
    default_xml_path,
    package_dir,
    repo_root,
    user_cache_dir,
)

_PROGRESS_COLLECT_RE = re.compile(r"\[(\d+)/(\d+)\]\s+(\S+)")
_PROGRESS_GN_BLOCK_RE = re.compile(r"\[GN Block\s+(little|ring|middle|index|thumb_dist|thumb_diff)\s*\]")


def _parse_slave_id(raw: object, default: int | None = 127) -> int | None:
    """Strictly parse Modbus unicast slave ID (`1..247`); never coerce invalid `0` to `127`."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise ValueError("slave_id must be an integer in 1..247")
    sid = int(raw)
    if not (1 <= sid <= 247):
        raise ValueError(f"slave_id must be a Modbus unicast address (1..247), got {sid}")
    return sid


def _strict_bool(val: object, default: bool = False) -> bool:
    """Safely parse JSON boolean parameters; never coerce non-empty strings like 'false' to True."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    raise ValueError(f"Expected explicit boolean value, got {val!r}")


def _sdk_available() -> tuple[bool, str]:
    """Check bc-revo3-sdk availability WITHOUT loading native Rust/Tokio libraries in-process."""
    if importlib.util.find_spec("bc_revo3_sdk") is None:
        return False, "not installed"
    try:
        return True, importlib.metadata.version("bc-revo3-sdk")
    except importlib.metadata.PackageNotFoundError:
        return True, "installed"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    src_dir = str(package_dir().parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_hw_worker(
    action: str,
    *,
    port: str | None = None,
    slave_id: int | None = None,
    serial: str | None = None,
    timeout_s: float = 25.0,
) -> dict:
    """Execute scan/status/estop/recover in a clean isolated subprocess so native SDK never crashes GUI."""
    cmd = build_internal_module_cmd("revo3_unified._hw_worker", action)
    if port:
        cmd.extend(["--port", str(port)])
    if slave_id is not None:
        cmd.extend(["--slave-id", str(int(slave_id))])
    if serial:
        cmd.extend(["--serial", str(serial)])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=_subproc_env(),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"硬件操作 ({action}) 超时（>{timeout_s:.0f}s），请检查串口连接或供电。")

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if lines:
        try:
            payload = json.loads(lines[-1])
            if isinstance(payload, dict):
                if not payload.get("ok"):
                    raise RuntimeError(payload.get("error") or f"硬件操作 ({action}) 失败")
                return payload
        except json.JSONDecodeError:
            pass
    err_detail = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
    raise RuntimeError(f"硬件子进程 ({action}) 异常退出 (code={proc.returncode}): {err_detail[-300:]}")


def _discover_datasets(work_root: Path) -> list[dict]:
    found: list[dict] = []
    seen: set[Path] = set()

    # 1. Local 50 Hz manifest captures
    for base in (work_root / "captures", Path.cwd() / "captures", repo_root() / "captures"):
        if not base.is_dir():
            continue
        for mf in sorted(base.glob("*/manifest.json"), reverse=True):
            res = mf.parent.resolve()
            if res in seen:
                continue
            seen.add(res)
            try:
                raw = json.loads(mf.read_text(encoding="utf-8"))
                found.append(dict(
                    name=res.name,
                    path=str(res),
                    mode=f"50Hz-{raw.get('mode', 'custom')}",
                    captures=len(raw.get("captures", [])),
                    created_at=raw.get("created_at", ""),
                ))
            except Exception:
                continue

    # 2. Bundled 160 Hz multi-regime reference dataset (.npz)
    bundled = default_dataset_path()
    if bundled.is_file() and bundled.resolve() not in seen:
        seen.add(bundled.resolve())
        found.append(dict(
            name=f"内置示例数据集 ({bundled.name})",
            path=str(bundled),
            mode="160Hz-NPZ",
            captures=20,
            created_at="bundled",
        ))
    return found


def _discover_models(work_root: Path, last_fit: dict | None = None, *, is_allowed=None) -> list[dict]:
    models: list[dict] = []
    seen: set[Path] = set()
    pre = default_pretrained_json()
    if pre.is_file():
        pre_res = pre.resolve()
        seen.add(pre_res)
        models.append(dict(
            label="出厂模型 · REVO3 右手",
            path=str(pre_res),
            dir=str(pre_res.parent),
            builtin=True,
        ))
    # Custom fit destinations need not be direct children of outputs/.
    if last_fit and last_fit.get("config_json"):
        fitted = Path(str(last_fit["config_json"])).expanduser().resolve()
        if (is_allowed is None or is_allowed(fitted)) and fitted.is_file() and fitted not in seen:
            seen.add(fitted)
            models.append(dict(
                label=f"最近辨识 · {fitted.parent.name} · {last_fit.get('serial_number') or '未知序列号'}",
                path=str(fitted),
                dir=str(fitted.parent),
                builtin=False,
            ))
    for base in (work_root / "outputs", Path.cwd() / "outputs", repo_root() / "outputs"):
        if not base.is_dir():
            continue
        for jf in sorted(base.glob("*/revo3_*_unified.json"), reverse=True):
            res = jf.resolve()
            if res in seen:
                continue
            seen.add(res)
            models.append(dict(
                label=f"本地辨识结果 ({res.parent.name})",
                path=str(res),
                dir=str(res.parent),
                builtin=False,
            ))
    return models


class GuiAppState:
    """Thread-safe backend coordinator for the REVO3 Unified Web GUI."""

    def __init__(self, work_root: Path | None = None) -> None:
        self.work_root = default_writable_work_root(work_root)
        self._lock = threading.Lock()
        self._serial_lock = threading.Lock()
        self._subscribers: list[queue.Queue[str]] = []
        self._log_history: list[dict] = []
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self.active_job: dict | None = None
        self.last_scan: list[dict] = []
        self.last_status: dict | None = None
        self.last_dataset: str | None = None
        self.last_fit_out: str | None = None
        self.last_fit: dict | None = None
        self.last_export_out: str | None = str(default_pretrained_dir())
        self.last_export_files: dict[str, str] = {}
        self.selected_device: dict = dict(port=None, slave_id=127, serial=None)

    def is_live_collect_running(self) -> bool:
        with self._lock:
            return bool(
                self._proc is not None
                and self._proc.poll() is None
                and self.active_job is not None
                and self.active_job.get("kind") == "collect"
                and self.active_job.get("meta", {}).get("run")
            )

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def emit(self, event: str, data: dict) -> None:
        payload = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        with self._lock:
            if event == "log":
                self._log_history.append(data)
                if len(self._log_history) > 400:
                    self._log_history = self._log_history[-400:]
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def log(self, text: str, level: str = "info") -> None:
        ts = time.strftime("%H:%M:%S")
        self.emit("log", dict(ts=ts, level=level, text=text))
        try:
            log_dir = user_cache_dir("revo3-unified")
            with (log_dir / "gui_server.log").open("a", encoding="utf-8") as f:
                f.write(f"[{ts}] ({level}) {text}\n")
        except Exception:
            pass

    def snapshot(self) -> dict:
        sdk_ok, sdk_info = _sdk_available()
        c_ok = get_unified_c_lib(mujoco) is not None
        with self._lock:
            job = None if self.active_job is None else dict(self.active_job)
            logs = list(self._log_history[-120:])
            last_fit = None if self.last_fit is None else dict(self.last_fit)
            last_fit_out = self.last_fit_out
        return dict(
            work_root=str(self.work_root),
            repo_root=str(repo_root()),
            sdk_available=sdk_ok,
            sdk_info=sdk_info,
            c_kernel_ready=c_ok,
            cpu_count=os.cpu_count() or 1,
            xml_path=str(default_xml_path("right")),
            usd_path=str(default_usd_path("right")),
            plans_dir=str(default_plans_dir()),
            pretrained_json=str(default_pretrained_json().resolve()),
            pretrained_dir=str(default_pretrained_dir()),
            active_job=job,
            selected_device=dict(self.selected_device),
            last_scan=list(self.last_scan),
            last_status=self.last_status,
            last_dataset=self.last_dataset,
            last_fit_out=last_fit_out,
            last_fit=last_fit,
            last_export_out=self.last_export_out,
            datasets=_discover_datasets(self.work_root),
            models=_discover_models(self.work_root, last_fit, is_allowed=self.is_allowed_path),
            logs=logs,
        )

    def start_subprocess_job(
        self,
        kind: str,
        cmd: list[str],
        *,
        meta: dict | None = None,
        on_done=None,
    ) -> dict:
        with self._lock:
            if self._proc is not None:
                cur_kind = self.active_job["kind"] if self.active_job else "unknown"
                raise RuntimeError(f"当前已有正在运行的任务：{cur_kind}，请等待完成或先点击停止。")
            job = dict(
                id=f"{kind}_{int(time.time() * 1000)}_{os.getpid()}",
                kind=kind,
                status="running",
                progress=0.0,
                stage="启动中...",
                started_at=time.time(),
                meta=dict(meta or {}),
                returncode=None,
            )
            popen_kw: dict = {}
            if os.name == "nt":
                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                popen_kw["start_new_session"] = True
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.work_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=_subproc_env(),
                **popen_kw,
            )
            self._proc = proc
            self.active_job = job

        self.log(f"$ {' '.join(cmd)}", level="cmd")
        self.emit("job", dict(job))

        def _reader() -> None:
            completed_blocks: set[str] = set()
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if not line:
                        continue
                    self.log(line)
                    updated = False
                    if kind == "collect":
                        m = _PROGRESS_COLLECT_RE.search(line)
                        if m:
                            cur, tot, cap_id = int(m.group(1)), int(m.group(2)), m.group(3)
                            job["progress"] = round(100.0 * (cur - 1) / max(tot, 1), 1)
                            job["stage"] = f"采集中 {cur}/{tot}: {cap_id}"
                            updated = True
                        elif "Saved capture ->" in line or "[DRY-RUN]" in line:
                            updated = True
                    elif kind == "fit":
                        if "[Stage A]" in line:
                            job["progress"] = 10.0
                            job["stage"] = "Stage A · 双相位电学环辨识完成"
                            updated = True
                        elif "[Stage B1]" in line:
                            job["progress"] = 18.0
                            job["stage"] = "Stage B1 · 真实 SI 逆动力学初值估计完成"
                            updated = True
                        elif "[Stage B2-a]" in line:
                            job["progress"] = 58.0
                            job["stage"] = "Stage B2-a · 串联链全局 CMA-ES + Powell 完成"
                            updated = True
                        elif "[Stage C]" in line:
                            job["progress"] = 92.0
                            job["stage"] = "Stage C · 门控残差与资产导出中..."
                            updated = True
                        else:
                            mb = _PROGRESS_GN_BLOCK_RE.search(line)
                            if mb:
                                completed_blocks.add(mb.group(1))
                                job["progress"] = round(58.0 + 30.0 * len(completed_blocks) / 6.0, 1)
                                job["stage"] = f"Stage B2-b · 耦合高斯牛顿 {len(completed_blocks)}/6 ({mb.group(1)})"
                                updated = True
                    if updated:
                        self.emit("job", dict(job))
                rc = proc.wait()
            except Exception as exc:
                self.log(f"后台任务异常: {exc!r}", level="error")
                rc = -1

            # Publish terminal status and validated result atomically so /api/state never
            # reports a succeeded fit before revo3_right_unified.json has been verified.
            finished = dict(job, returncode=int(rc), finished_at=time.time())
            if finished.get("status") == "aborted":
                finished["stage"] = "已中止"
            elif rc != 0:
                finished.update(status="failed", stage=f"执行失败 (exit={rc})")
            else:
                finished.update(status="succeeded", stage="已完成", progress=100.0)
                if on_done is not None:
                    try:
                        result = on_done(finished)
                        if result is not None:
                            finished["result"] = result
                    except Exception as exc:
                        finished.update(status="failed", stage=f"结果读取失败 ({exc})")
                        self.log(finished["stage"], level="error")

            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._reader_thread = None
                if self.active_job is not None and self.active_job.get("id") == job["id"]:
                    self.active_job = finished
                    if kind == "fit":
                        result = finished.get("result") or {}
                        self.last_fit = dict(
                            id=job["id"],
                            config_json=result.get("config_json"),
                            serial_number=result.get("serial_number"),
                        )
                        self.last_fit_out = result.get("out_dir")
                        if self.last_fit_out:
                            self.last_export_out = self.last_fit_out
            self.emit("job", finished)

        t = threading.Thread(target=_reader, daemon=True)
        with self._lock:
            if self._proc is proc:
                self._reader_thread = t
        t.start()
        return dict(job)

    def stop_active_job(self) -> bool:
        with self._lock:
            proc = self._proc
            reader_t = self._reader_thread
            if proc is None or proc.poll() is not None:
                return False
            if self.active_job is not None:
                self.active_job["status"] = "aborted"
                self.active_job["stage"] = "正在停止..."
        self.log("用户请求停止当前任务，正在终止后台进程...", level="warn")
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=3.0,
                )
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=0.8)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        if reader_t is not None and reader_t is not threading.current_thread():
            reader_t.join(timeout=1.5)
        return True

    def is_allowed_path(self, target: Path) -> bool:
        t = target.expanduser().resolve()
        roots: list[Path] = [
            repo_root().resolve(),
            self.work_root.resolve(),
            default_pretrained_dir().resolve(),
            default_dataset_path().parent.resolve(),
        ]
        cwd = Path.cwd().resolve()
        home_p = Path.home().resolve()
        tmp_p = Path("/tmp").resolve() if os.name != "nt" else Path(os.environ.get("TEMP", "C:\\Temp")).resolve()
        if (
            cwd != cwd.parent
            and cwd != home_p
            and cwd != tmp_p
            and not cwd.as_posix().startswith("/tmp/.mount_")
        ):
            roots.append(cwd)
        elif cwd == home_p:
            roots.extend([(home_p / "captures").resolve(), (home_p / "outputs").resolve()])
        for root in roots:
            if root == root.parent:
                continue
            try:
                t.relative_to(root)
                return True
            except ValueError:
                continue
        return False


def _run_demo_action(state: GuiAppState) -> dict:
    xml_path = default_xml_path("right")
    usd_path = default_usd_path("right")
    cfg_path = default_pretrained_json()
    cfg = UnifiedConfig.load(cfg_path)
    vm = UnifiedRevo3Model.from_config(cfg)

    ct = np.arange(100, dtype=np.float64) * 0.02  # 2.0 s @ 50 Hz
    qt = np.zeros((len(ct), DOF), dtype=np.float64)
    vt = np.zeros((len(ct), DOF), dtype=np.float64)
    i_pip = cfg.joint_names.index("right_index_PIP_joint")
    i_cmp = cfg.joint_names.index("right_thumb_CMP_joint")
    qt[:, i_pip] = 0.40 * (1.0 - np.cos(2.0 * np.pi * 1.0 * ct))
    vt[:, i_pip] = 0.40 * 2.0 * np.pi * np.sin(2.0 * np.pi * 1.0 * ct)
    qt[:, i_cmp] = 0.30 * (1.0 - np.cos(2.0 * np.pi * 0.75 * ct))
    vt[:, i_cmp] = 0.30 * 1.5 * np.pi * np.sin(2.0 * np.pi * 0.75 * ct)

    m_2ms = compile_revo3_model(xml_path, dt=0.002)
    idx_2ms = build_model_index(m_2ms, cfg.joint_names)
    t0 = time.perf_counter()
    q_sim, _, i_sim = vm.rollout_mujoco(m_2ms, idx_2ms, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF), backend="auto")
    rollout_ms = round((time.perf_counter() - t0) * 1e3, 2)

    m_12ms = compile_revo3_model(xml_path, dt=0.0125)
    idx_12ms = build_model_index(m_12ms, cfg.joint_names)
    q_12, _, _ = vm.rollout_mujoco(m_12ms, idx_12ms, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF), backend="auto")
    rl_gap_deg = round(float(np.rad2deg(np.sqrt(np.mean((q_12 - q_sim) ** 2)))), 3)

    core = Revo3UnifiedBatchedActuatorCore(cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=8)
    tau = core.step(np.zeros((8, DOF)), np.zeros((8, DOF)), np.zeros((8, DOF)), np.zeros((8, DOF)))
    dr = UnifiedPosteriorDR(cfg)
    samples = dr.sample_envs(num_envs=16, sigma_scale=1.0, seed=42)

    state.log(
        f"[自检通过] 21-DoF 2.0s@2ms 耗时 {rollout_ms:.1f} ms | 80Hz(12.5ms) 步长偏差 {rl_gap_deg:.3f}° | "
        f"Isaac Lab 批处理核 {tuple(tau.shape)} | DR 刚度 [{samples['stiffness'].min():.2f}, {samples['stiffness'].max():.2f}] N·m/rad",
        level="ok",
    )
    return dict(
        ok=True,
        rollout_ms=rollout_ms,
        rl_gap_deg=rl_gap_deg,
        c_kernel_ready=get_unified_c_lib(mujoco) is not None,
        xml_exists=xml_path.is_file(),
        usd_exists=usd_path.is_file(),
        isaac_tau_shape=list(tau.shape),
        waveforms=dict(
            t_s=np.round(ct, 3).tolist(),
            j02_cmd_deg=np.round(np.rad2deg(qt[:, i_pip]), 2).tolist(),
            j02_sim_deg=np.round(np.rad2deg(q_sim[:, i_pip]), 2).tolist(),
            j19_cmd_deg=np.round(np.rad2deg(qt[:, i_cmp]), 2).tolist(),
            j19_sim_deg=np.round(np.rad2deg(q_sim[:, i_cmp]), 2).tolist(),
            j19_i_a=np.round(i_sim[:, i_cmp], 3).tolist(),
        ),
    )


def _estop_hardware(port: str | None, slave_id: int, serial: str | None) -> dict:
    return _run_hw_worker("estop", port=port, slave_id=slave_id, serial=serial, timeout_s=15.0)


def _make_handler(state: GuiAppState):
    static_html_path = package_dir() / "gui_static" / "index.html"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self) -> None:
            # Browsers may drop an idle socket on reload or when cancelling a download.
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                self.close_connection = True

        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, obj: dict, code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                html = static_html_path.read_bytes()
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/state":
                self._send_json(state.snapshot())
                return

            if path in ("/api/stream", "/api/events"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = state.subscribe()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    state.unsubscribe(q)
                return

            if path == "/api/file":
                raw_p = (qs.get("path") or [""])[0]
                if not raw_p:
                    self._send_json(dict(error="missing path"), 400)
                    return
                target = Path(raw_p).expanduser().resolve()
                if not state.is_allowed_path(target) or not target.is_file():
                    self._send_json(dict(error="file not found or access denied"), 404)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/download_zip":
                raw_dir = (qs.get("dir") or [state.last_export_out or ""])[0]
                target_dir = Path(raw_dir).expanduser().resolve()
                if not state.is_allowed_path(target_dir) or not target_dir.is_dir():
                    self._send_json(dict(error="export directory not found"), 404)
                    return
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for f in sorted(target_dir.rglob("*")):
                        if (
                            f.is_file()
                            and not f.is_symlink()
                            and "__pycache__" not in f.parts
                            and f.suffix not in {".pyc", ".pyo"}
                            and f.name != ".DS_Store"
                        ):
                            zf.write(f, arcname=f.relative_to(target_dir).as_posix())
                data = buf.getvalue()
                fname = f"revo3_unified_assets_{target_dir.name}.zip"
                encoded = urllib.parse.quote(fname, safe="")
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f"attachment; filename=\"revo3_assets.zip\"; filename*=UTF-8''{encoded}")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json(dict(error="not found"), 404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(dict(error=f"invalid JSON: {exc}"), 400)
                return

            try:
                if path == "/api/demo":
                    self._send_json(_run_demo_action(state))
                    return

                if path == "/api/scan":
                    if state.is_live_collect_running():
                        self._send_json(dict(ok=False, error="当前正在实机采数中，串口已占用，请等待采数完成或先停止。"), 409)
                        return
                    port = body.get("port") or None
                    slave_id = _parse_slave_id(body.get("slave_id"), default=None)
                    state.log(f"正在扫描 RS-485 总线 (port={port or 'auto'}, slave_id={slave_id or 'all'})...")
                    with state._serial_lock:
                        res = _run_hw_worker("scan", port=port, slave_id=slave_id, timeout_s=30.0)
                    devs = res.get("devices", [])
                    state.last_scan = devs
                    supported_devs = [d for d in devs if d.get("firmware_supported", True)]
                    unsupported_devs = [d for d in devs if d.get("firmware_supported") is False]
                    for ud in unsupported_devs:
                        state.log(
                            f"固件版本受限：设备 {ud.get('serial')} ({ud.get('port')}) 固件为 {ud.get('firmware')!r}，要求 >= {ud.get('min_firmware', '0.1.5')}，已禁止连接与采数！",
                            level="error",
                        )
                    if supported_devs:
                        state.selected_device = dict(
                            port=supported_devs[0]["port"],
                            slave_id=supported_devs[0]["slave_id"],
                            serial=supported_devs[0]["serial"],
                        )
                        state.log(
                            f"发现 {len(supported_devs)} 台符合固件要求 (>=0.1.5) 的 REVO3 设备：{supported_devs[0]['serial']} ({supported_devs[0]['port']}, fw={supported_devs[0]['firmware']})",
                            level="ok",
                        )
                    elif not unsupported_devs:
                        state.log("未检测到 REVO3 设备，请检查供电、USB 转 RS-485 接线及 Linux dialout 串口权限。", level="warn")
                    self._send_json(dict(ok=True, devices=devs))
                    return

                if path == "/api/status":
                    if state.is_live_collect_running():
                        self._send_json(dict(ok=False, error="当前正在实机采数中，已暂停状态读取以避免串口冲突。"), 409)
                        return
                    port = body.get("port") or state.selected_device.get("port") or None
                    def_sid = int(state.selected_device.get("slave_id") or 127)
                    slave_id = int(_parse_slave_id(body.get("slave_id"), default=def_sid) or 127)
                    serial = body.get("serial") or state.selected_device.get("serial") or None
                    state.selected_device = dict(port=port, slave_id=slave_id, serial=serial)

                    with state._serial_lock:
                        payload = _run_hw_worker("status", port=port, slave_id=slave_id, serial=serial, timeout_s=20.0)
                    state.last_status = payload
                    info = payload["device"]
                    health = payload["health"]
                    warnings = payload.get("warnings", [])
                    state.log(
                        f"状态读取成功：{info['serial']} | safety={health['safety_state']} | faults={health['faulted_motor_count']} | stop_latched={health['software_stop_enabled']}",
                        level="warn" if warnings else "ok",
                    )
                    self._send_json(payload)
                    return

                if path == "/api/estop":
                    stopped_job = state.stop_active_job()
                    hw_res = None
                    sdk_ok, _ = _sdk_available()
                    want_hw = _strict_bool(body.get("hardware"), True)
                    overall_ok = not want_hw
                    if want_hw and sdk_ok:
                        port = body.get("port") or state.selected_device.get("port") or None
                        def_sid = int(state.selected_device.get("slave_id") or 127)
                        slave_id = int(_parse_slave_id(body.get("slave_id"), default=def_sid) or 127)
                        serial = body.get("serial") or state.selected_device.get("serial") or None
                        try:
                            with state._serial_lock:
                                hw_res = _estop_hardware(port, slave_id, serial)
                            latched = bool(hw_res.get("ok") and hw_res.get("software_stop_enabled") is True)
                            overall_ok = latched
                            state.log(
                                f"[E-STOP] 已向硬件下发 software_stop()，回读锁存={latched}",
                                level="warn" if latched else "error",
                            )
                        except Exception as exc:
                            hw_res = dict(ok=False, software_stop_enabled=False, error=str(exc))
                            overall_ok = False
                            state.log(f"[E-STOP] 已中止本地任务，但硬件急停锁存失败：{exc}", level="error")
                    elif want_hw and not sdk_ok:
                        hw_res = dict(ok=False, software_stop_enabled=False, error="未安装 bc_revo3_sdk，无法向硬件下发 software_stop()")
                        overall_ok = False
                        state.log("[E-STOP] 已中止本地任务，但当前环境未安装 bc_revo3_sdk，硬件急停未执行！", level="error")
                    else:
                        state.log("[E-STOP] 已中止当前本地任务（请求仅停止本地任务）。", level="warn")
                    self._send_json(dict(ok=overall_ok, stopped_job=stopped_job, hardware=hw_res))
                    return

                if path == "/api/recover_stop":
                    if state.is_live_collect_running():
                        self._send_json(dict(ok=False, error="当前正在实机采数中，无法执行解除急停。"), 409)
                        return
                    port = body.get("port") or state.selected_device.get("port") or None
                    def_sid = int(state.selected_device.get("slave_id") or 127)
                    slave_id = int(_parse_slave_id(body.get("slave_id"), default=def_sid) or 127)
                    serial = body.get("serial") or state.selected_device.get("serial") or None
                    with state._serial_lock:
                        hw_res = _run_hw_worker("recover", port=port, slave_id=slave_id, serial=serial, timeout_s=15.0)
                    state.log("[恢复就绪] 已解除 REVO3 software_stop() 急停锁存 (readback=False)。", level="ok")
                    self._send_json(dict(ok=True, hardware=hw_res))
                    return

                if path == "/api/stop_job":
                    stopped = state.stop_active_job()
                    self._send_json(dict(ok=True, stopped=stopped))
                    return

                if path in ("/api/capture", "/api/collect"):
                    mode = str(body.get("mode", "full"))
                    run_live = _strict_bool(body.get("run"), False)
                    recover_stop = _strict_bool(body.get("recover_stop"), False)
                    out_name = str(body.get("out") or f"captures/revo3_{mode}_{time.strftime('%Y%m%d_%H%M%S')}")
                    out_path = Path(out_name).expanduser()
                    if not out_path.is_absolute():
                        out_path = (state.work_root / out_path).resolve()
                    else:
                        out_path = out_path.resolve()
                    if not state.is_allowed_path(out_path):
                        self._send_json(dict(ok=False, error=f"输出目录超出允许的工作区范围: {out_path}"), 403)
                        return

                    cmd = build_internal_module_cmd(
                        "revo3_unified",
                        "collect",
                        "--mode", mode,
                        "--out", str(out_path),
                        unbuffered=True,
                    )
                    port = body.get("port") or state.selected_device.get("port")
                    def_sid = int(state.selected_device.get("slave_id") or 127)
                    slave_id = _parse_slave_id(body.get("slave_id"), default=def_sid)
                    serial = body.get("serial") or state.selected_device.get("serial")
                    if port:
                        cmd.extend(["--port", str(port)])
                    if slave_id is not None:
                        cmd.extend(["--slave-id", str(int(slave_id))])
                    if serial:
                        cmd.extend(["--serial", str(serial)])
                    if run_live:
                        cmd.append("--run")
                        if recover_stop:
                            cmd.append("--recover-stop")

                    def _on_collect_done(job_info):
                        if run_live and (out_path / "manifest.json").is_file():
                            state.last_dataset = str(out_path)
                            return dict(dry_run=False, dataset=str(out_path))
                        return dict(dry_run=True, out_dir=str(out_path))

                    job = state.start_subprocess_job(
                        "collect", cmd,
                        meta=dict(mode=mode, run=run_live, out=str(out_path)),
                        on_done=_on_collect_done,
                    )
                    self._send_json(dict(ok=True, job=job))
                    return

                if path == "/api/fit":
                    dataset_raw = str(body.get("dataset") or state.last_dataset or default_dataset_path()).strip()
                    ds_p = Path(dataset_raw).expanduser()
                    if not ds_p.is_absolute():
                        ds_p = (state.work_root / ds_p).resolve()
                    else:
                        ds_p = ds_p.resolve()
                    if not state.is_allowed_path(ds_p):
                        self._send_json(dict(ok=False, error=f"数据集路径超出允许的工作区范围: {ds_p}"), 403)
                        return
                    dataset = str(ds_p)

                    out_name = str(body.get("out") or f"outputs/revo3_fit_{time.strftime('%Y%m%d_%H%M%S')}")
                    out_path = Path(out_name).expanduser()
                    if not out_path.is_absolute():
                        out_path = (state.work_root / out_path).resolve()
                    else:
                        out_path = out_path.resolve()
                    if not state.is_allowed_path(out_path):
                        self._send_json(dict(ok=False, error=f"输出目录超出允许的工作区范围: {out_path}"), 403)
                        return

                    cma_gens = int(body.get("cma_gens", 12))
                    gn_nfev = int(body.get("gn_nfev", 6))
                    kp_cmd = float(2.0 if body.get("kp_cmd") in (None, "") else body.get("kp_cmd"))
                    kd_cmd = float(0.2 if body.get("kd_cmd") in (None, "") else body.get("kd_cmd"))
                    sim_dt = float(0.002 if body.get("sim_dt") in (None, "") else body.get("sim_dt"))
                    if cma_gens < 1 or gn_nfev < 1 or kp_cmd < 0 or kd_cmd < 0 or sim_dt <= 0:
                        raise ValueError("cma_gens/gn_nfev must be >= 1, kp_cmd/kd_cmd >= 0, and sim_dt > 0")
                    standalone = _strict_bool(body.get("standalone"), True)

                    cmd = build_internal_module_cmd(
                        "revo3_unified",
                        "fit",
                        "--dataset", dataset,
                        "--out", str(out_path),
                        "--cma-gens", str(cma_gens),
                        "--gn-nfev", str(gn_nfev),
                        "--kp-cmd", str(kp_cmd),
                        "--kd-cmd", str(kd_cmd),
                        "--sim-dt", str(sim_dt),
                        unbuffered=True,
                    )
                    if standalone:
                        cmd.append("--standalone")

                    def _on_fit_done(job_info):
                        cfg_file = (out_path / "revo3_right_unified.json").resolve()
                        if not state.is_allowed_path(cfg_file) or not cfg_file.is_file():
                            raise ValueError("未找到本次辨识的模型文件，请检查输出目录。")
                        cfg = UnifiedConfig.load(cfg_file)
                        md = cfg.metadata
                        summary: dict = {}
                        sb2 = md.get("benchmark_scoreboard_2ms", {})
                        sb12 = md.get("benchmark_scoreboard_12p5ms", {})
                        if "unseen_holdout_5finger" in sb2:
                            summary["val_all_rmse_deg"] = sb2["unseen_holdout_5finger"].get("rmse_deg")
                            summary["heldout_all_rmse_deg"] = sb12.get("unseen_holdout_5finger", {}).get("rmse_deg")
                            summary["metric_labels"] = ("2ms 留出 RMSE", "12.5ms(80Hz) 留出 RMSE")
                        else:
                            summary["val_all_rmse_deg"] = md.get("validation_summary", {}).get("rmse_deg")
                            summary["heldout_all_rmse_deg"] = md.get("heldout_gain_summary", {}).get("rmse_deg")
                            summary["metric_labels"] = ("验证集位置 RMSE", "未见增益留出 RMSE")
                        summary["fit_stats"] = md.get("fit_stats", {})
                        return dict(
                            out_dir=str(out_path),
                            summary=summary,
                            config_json=str(cfg_file),
                            serial_number=cfg.serial_number,
                        )

                    job = state.start_subprocess_job(
                        "fit", cmd,
                        meta=dict(dataset=dataset, out=str(out_path)),
                        on_done=_on_fit_done,
                    )
                    self._send_json(dict(ok=True, job=job))
                    return

                if path == "/api/export":
                    # Allow omitted/null config to default to factory model ONLY before any fit attempt;
                    # empty string ("") or missing config after a fit attempt requires explicit user choice.
                    raw_cfg_in = body.get("config")
                    if raw_cfg_in is None and state.last_fit is None:
                        cfg_raw = str(default_pretrained_json().resolve())
                    elif isinstance(raw_cfg_in, str) and raw_cfg_in.strip():
                        cfg_raw = raw_cfg_in.strip()
                    else:
                        raise ValueError("请先在第 5 步选择要导出的模型文件。")
                    cfg_p = Path(cfg_raw).expanduser()
                    cfg_path = ((state.work_root / cfg_p) if not cfg_p.is_absolute() else cfg_p).resolve()
                    if not state.is_allowed_path(cfg_path) or not cfg_path.is_file():
                        self._send_json(dict(ok=False, error=f"模型配置文件不存在或超出工作区范围: {cfg_path}"), 403)
                        return
                    out_name = str(body.get("out") or f"outputs/revo3_assets_{time.strftime('%Y%m%d_%H%M%S')}")
                    out_path = Path(out_name).expanduser()
                    if not out_path.is_absolute():
                        out_path = (state.work_root / out_path).resolve()
                    else:
                        out_path = out_path.resolve()
                    if not state.is_allowed_path(out_path):
                        self._send_json(dict(ok=False, error=f"导出目录超出允许的工作区范围: {out_path}"), 403)
                        return

                    kp_cmd = float(2.0 if body.get("kp_cmd") in (None, "") else body.get("kp_cmd"))
                    kd_cmd = float(0.2 if body.get("kd_cmd") in (None, "") else body.get("kd_cmd"))
                    sim_dt = float(0.002 if body.get("sim_dt") in (None, "") else body.get("sim_dt"))
                    standalone = _strict_bool(body.get("standalone"), True)
                    dr_envs = int(0 if body.get("dr_num_envs") in (None, "") else body.get("dr_num_envs"))
                    if kp_cmd < 0 or kd_cmd < 0 or sim_dt <= 0 or dr_envs < 0:
                        raise ValueError("kp_cmd/kd_cmd/dr_num_envs must be >= 0 and sim_dt > 0")

                    cfg = UnifiedConfig.load(cfg_path)
                    exported = export_all_assets(
                        cfg, out_path,
                        kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt,
                        standalone=standalone,
                    )
                    files_str = {k: str(v) for k, v in exported.items()}
                    if dr_envs > 0:
                        dr = UnifiedPosteriorDR(cfg)
                        samples = dr.sample_envs(num_envs=dr_envs, sigma_scale=1.0, seed=42)
                        dr_path = out_path / f"posterior_dr_{dr_envs}.npz"
                        np.savez_compressed(str(dr_path), joint_names=np.array(dr.joint_names), **samples)
                        files_str["posterior_dr_npz"] = str(dr_path)

                    state.last_export_out = str(out_path)
                    state.last_export_files = files_str
                    state.log(f"[导出完成] 已导出 MuJoCo + Isaac Lab + Posterior DR 资产到 {out_path} (standalone={standalone})", level="ok")
                    self._send_json(dict(
                        ok=True,
                        out_dir=str(out_path),
                        standalone=standalone,
                        files=files_str,
                        config_json=str(cfg_path),
                        serial_number=cfg.serial_number,
                        zip_url=f"/api/download_zip?dir={urllib.parse.quote(str(out_path))}",
                    ))
                    return

                self._send_json(dict(error="unknown endpoint"), 404)
            except ValueError as exc:
                state.log(f"参数错误 ({path}): {exc}", level="warn")
                self._send_json(dict(ok=False, error=str(exc)), 400)
            except Exception as exc:
                state.log(f"操作失败 ({path}): {exc}", level="error")
                self._send_json(dict(ok=False, error=str(exc)), 500)

    return Handler


def create_gui_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    work_root: Path | None = None,
) -> tuple[ThreadingHTTPServer, GuiAppState]:
    state = GuiAppState(work_root=work_root)
    server = ThreadingHTTPServer((host, int(port)), _make_handler(state))
    server.daemon_threads = True
    return server, state


def serve_gui(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    open_browser: bool = True,
    work_root: Path | None = None,
) -> int:
    faulthandler.enable()
    server, state = create_gui_server(host=host, port=port, work_root=work_root)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"REVO3-Unified-SysID v{__version__} 引导上位机已启动: {url}", flush=True)
    if host == "0.0.0.0":
        print(f"远程访问提示: 浏览器打开 http://<服务器IP>:{actual_port} 或使用 SSH 端口转发 -L {actual_port}:127.0.0.1:{actual_port}", flush=True)
    print(f"运行日志: {user_cache_dir('revo3-unified') / 'gui_server.log'}", flush=True)
    print("按 Ctrl+C 退出上位机服务。", flush=True)
    if open_browser and host in ("127.0.0.1", "localhost"):
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭上位机...", flush=True)
        state.stop_active_job()
    finally:
        server.server_close()
    return 0
