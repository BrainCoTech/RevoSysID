"""Regression tests for cross-platform Windows/Ubuntu support, prebuilt C kernel, XML distillation, and PySide6 3D GUI."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from revo3_unified._c_kernel import _load_cdll, _native_ext, compile_c_kernel_to
from revo3_unified._hw_worker import _do_recover
from revo3_unified.constants import DOF
from revo3_unified.device import _acquire_port_flock, _release_port_flock, list_serial_ports
from revo3_unified.dynamics import UnifiedConfig
from revo3_unified.exporter import _safe_relpath_posix, distill_native_xml_params
from revo3_unified.paths import build_internal_module_cmd, default_pretrained_json, repo_root, user_cache_dir


def test_crossplatform_paths_and_frozen_cmd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cache_p = user_cache_dir("revo3-test-cache")
    assert cache_p.is_dir()

    cmd_norm = build_internal_module_cmd("revo3_unified._hw_worker", "scan", unbuffered=True)
    assert cmd_norm[:4] == [sys.executable, "-u", "-m", "revo3_unified._hw_worker"]

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(repo_root()), raising=False)
    cmd_frozen = build_internal_module_cmd("revo3_unified._hw_worker", "estop")
    assert cmd_frozen == [sys.executable, "--internal-mod", "revo3_unified._hw_worker", "estop"]
    assert (repo_root() / "assets").is_dir()

    rel = _safe_relpath_posix(tmp_path / "a" / "b.xml", tmp_path / "c")
    assert "/" in rel and "\\" not in rel


def test_crossplatform_port_flock_exclusivity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("REVO3_LOCK_DIR", str(tmp_path))
    fh = _acquire_port_flock("COM12")
    try:
        with pytest.raises(RuntimeError, match="locked"):
            _acquire_port_flock("COM12")
    finally:
        _release_port_flock(fh)

    fh2 = _acquire_port_flock("COM12")
    _release_port_flock(fh2)
    assert isinstance(list_serial_ports(), list)


def test_portable_c_kernel_compile_and_bind(tmp_path: Path):
    out_so = tmp_path / f"unified_kernel_prebuilt{_native_ext()}"
    compiled = compile_c_kernel_to(out_so, mujoco, portable=True)
    assert compiled.is_file() and compiled.stat().st_size > 4096
    lib = _load_cdll(compiled, None)
    assert hasattr(lib, "rollout_unified_fusion_c")
    assert hasattr(lib, "rollout_batch_unified_c")


def test_distill_native_xml_params_with_velocity_ff():
    cfg = UnifiedConfig.load(default_pretrained_json())
    dm = distill_native_xml_params(cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.008)
    assert len(dm) == DOF
    for jn, vals in dm.items():
        assert vals["stiffness_nm_per_rad"] > 0.0, jn
        assert vals["damping_nms_per_rad"] > 0.0, jn
        assert vals["effort_limit_peak_nm"] > 0.0, jn


def test_hw_worker_recover_stop_verifies_readback(monkeypatch: pytest.MonkeyPatch):
    calls = {"recover": 0}

    class FakeMotion:
        async def recover_software_stop(self):
            calls["recover"] += 1

    class FakeConfig:
        def __init__(self, latched: bool):
            self.latched = latched

        async def snapshot(self):
            return SimpleNamespace(
                joint_min_position_deg=[-30.0] * DOF,
                joint_max_position_deg=[90.0] * DOF,
                joint_max_speed_rpm=[120.0] * DOF,
                joint_protect_current_ma=[900.0] * DOF,
                software_stop_enabled=self.latched,
                teaching_mode_enabled=False,
            )

    class FakeHealth:
        async def snapshot(self):
            return SimpleNamespace(
                safety_state="Operational",
                system_state=0,
                error_code=0,
                faulted_motor_count=0,
                motor_fault_codes=[0] * DOF,
            )

    import revo3_unified._hw_worker as hw_mod

    class FakeDevice:
        def __init__(self, **kwargs):
            self.hand = SimpleNamespace(
                motion=FakeMotion(),
                config=FakeConfig(latched=False),
                health=FakeHealth(),
            )
            self._session = None
            self._mode = None

        async def connect(self):
            return {"serial": "FAKE001"}

        async def recover_software_stop(self):
            await self.hand.motion.recover_software_stop()
            cfg = await self.hand.config.snapshot()
            if cfg.software_stop_enabled:
                raise RuntimeError("still latched")
            return True

        async def health(self, *, include_config=True):
            cfg = await self.hand.config.snapshot()
            return {"software_stop_enabled": cfg.software_stop_enabled, "motor_fault_codes": [0] * DOF}

        async def close(self):
            return None

    monkeypatch.setattr(hw_mod, "Revo3Device", FakeDevice)
    res = asyncio.run(_do_recover(None, 127, None))
    assert res["ok"] is True and res["software_stop_enabled"] is False
    assert calls["recover"] == 1


def test_qt_gui_3d_dual_pose_rendering_and_replay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pytest.importorskip("PySide6")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    elif os.environ.get("CI") == "true" and not os.environ.get("QT_QPA_PLATFORM"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    from revo3_unified.qt_gui import Revo3QtMainWindow, run_qt_self_test

    from revo3_unified import __version__

    snap = tmp_path / "qt_dual_pose.png"
    res = run_qt_self_test(snap)
    assert res["version"] == __version__
    assert snap.is_file() and snap.stat().st_size > 2000
    if res["gl_rendered"]:
        assert res["ok"] is True
        assert res["dual_pose_ghost_diff_pixels"] > 500

    # Also test split-screen mode and synthetic feedback.npz offline replay
    fb_path = tmp_path / "feedback.npz"
    n = 40
    t_ns = np.arange(n, dtype=np.int64) * 20_000_000
    q_cmd = np.zeros((n, DOF), dtype=np.float64)
    q_cmd[:, 14] = np.linspace(0.0, 0.85, n)
    q_meas = 0.72 * q_cmd
    np.savez_compressed(
        fb_path,
        state_host_ns=t_ns,
        q=q_meas,
        q_cmd=q_cmd,
        effort=0.15 * q_cmd,
    )

    app = QApplication.instance() or QApplication([])
    win = Revo3QtMainWindow(dataset=str(fb_path), work_root=tmp_path)
    win.show()
    app.processEvents()
    win._apply_replay_frame(25, record_trail=True)
    win.viewport.view_mode = "split"
    rgb_split = win.viewport.render_rgb_frame(width=800, height=440)
    if rgb_split is not None:
        assert rgb_split.ndim == 3 and rgb_split.shape[2] == 3
        assert float(np.mean(rgb_split)) > 3.0
    win.close()
    app.processEvents()


def test_c_iir1_and_vectorized_batch_interp_parity() -> None:
    """Verify bit-identical C variable-dt IIR filter and <1e-13 vectorized batch interpolation parity."""
    import copy
    import mujoco
    from revo3_unified._c_kernel import get_unified_c_lib
    from revo3_unified.data import ensure_disjoint_holdout_splits, load_npz_dataset
    from revo3_unified.dynamics import UnifiedConfig, UnifiedRevo3Model
    from revo3_unified.fitter import _iir1_filter
    from revo3_unified.model import build_model_index, compile_revo3_model
    from revo3_unified.paths import default_dataset_path, default_pretrained_json

    c_lib = get_unified_c_lib(mujoco)
    assert c_lib is not None and hasattr(c_lib, "iir1_variable_dt_c")

    rng = np.random.default_rng(1234)
    x = rng.standard_normal(512)
    alphas = rng.uniform(0.02, 0.75, size=511)
    y_c = _iir1_filter(x, alphas, c_lib)
    y_py = _iir1_filter(x, alphas, None)
    assert float(np.max(np.abs(y_c - y_py))) <= 1e-14

    cfg = UnifiedConfig.load(default_pretrained_json())
    _, raw = load_npz_dataset(default_dataset_path())
    segs = ensure_disjoint_holdout_splits(raw)
    seg = dict(segs["thumb_holdout"], _zoh_cache={})
    dq_fd = np.gradient(seg["q_meas"], seg["t_state"], axis=0)

    mj_m = compile_revo3_model(None, align_hw_limits=True, dt=0.002, gravity=cfg.gravity)
    idx_map = build_model_index(mj_m, cfg.joint_names)
    vm0 = UnifiedRevo3Model.from_config(cfg)
    p_mod = copy.copy(cfg.joints["right_thumb_CMP_joint"])
    p_mod.delay_ms = p_mod.delay_ms + 3.5
    p_mod.current_obs_lead_ms = max(0.0, p_mod.current_obs_lead_ms + 1.5)
    vm1 = vm0.clone_updating_joints({"right_thumb_CMP_joint": p_mod})

    name_to_i = {n: i for i, n in enumerate(cfg.joint_names)}
    act_ids = tuple(name_to_i[jn] for jn in seg["active_joints"])
    b_out = UnifiedRevo3Model.rollout_batch_segments(
        [vm0, vm1], mj_m, idx_map, [seg], [dq_fd[0]],
        active_joint_ids=act_ids, use_residual_head=True, shared_delay=False,
    )
    for vm, (qb, dqb, ib) in zip((vm0, vm1), (b_out[0][0], b_out[1][0])):
        qr, dqr, ir = vm.rollout_mujoco(
            mj_m, idx_map, seg["t_cmd"], seg["q_cmd"], seg["dq_cmd"],
            seg["kp_cmd"], seg["kd_cmd"], seg["t_state"], seg["q_meas"][0],
            dq_init=dq_fd[0], use_residual_head=True, active_joint_ids=act_ids,
        )
        assert np.max(np.abs(qb - qr[:, act_ids])) < 1e-13
        assert np.max(np.abs(dqb - dqr[:, act_ids])) < 1e-12
        assert np.max(np.abs(ib - ir[:, act_ids])) < 1e-13


def test_single_capture_feedback_npz_direct_loading(tmp_path: Path) -> None:
    """Verify standalone capture folder (`feedback.npz` + `source.json` without `manifest.json`) loads in data pipeline."""
    import json
    from revo3_unified.data import (
        extract_manifest_serial,
        is_bundled_npz_dataset,
        load_combined_datasets,
        load_manifest_dataset,
    )
    from revo3_unified.paths import default_dataset_path

    assert is_bundled_npz_dataset(default_dataset_path()) is True

    cap_dir = tmp_path / "capture_planT_live"
    cap_dir.mkdir(parents=True)
    n = 140
    t_ns = np.arange(n, dtype=np.int64) * 20_000_000
    q_cmd = np.zeros((n, DOF), dtype=np.float64)
    q_cmd[:, 19] = 0.35 * np.sin(np.linspace(0.0, 6.0, n))
    q_cmd[:, 20] = 0.25 * np.cos(np.linspace(0.0, 6.0, n))
    fb_path = cap_dir / "feedback.npz"
    np.savez_compressed(
        fb_path,
        state_host_ns=t_ns,
        cmd_sent_ns=t_ns,
        q=0.85 * q_cmd,
        v=np.zeros_like(q_cmd),
        effort=0.12 * q_cmd,
        q_cmd=q_cmd,
        qd_cmd=np.zeros_like(q_cmd),
        kp=np.full((n, DOF), 2.0),
        kd=np.full((n, DOF), 0.2),
        cmd_sent=np.ones(n, dtype=bool),
    )
    (cap_dir / "source.json").write_text(
        json.dumps({"plan": "planT", "kp": 2.0, "kd": 0.2, "device": {"serial": "BCUTR2291J2600001"}}),
        encoding="utf-8",
    )

    assert is_bundled_npz_dataset(fb_path) is False
    assert extract_manifest_serial(fb_path) == "BCUTR2291J2600001"
    fit_b, val_b, _ = load_manifest_dataset(fb_path)
    assert len(fit_b["thumb"]) == 1 and len(val_b["thumb"]) == 1
    fit_comb, eval_comb, serial = load_combined_datasets(fb_path)
    assert serial == "BCUTR2291J2600001"
    assert len(fit_comb["thumb"]) == 1 and len(eval_comb) == 1


def test_qt_dataset_sync_pan_and_dirty_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Tab 2 -> Tab 4 dataset sync, dirty-frame render cache, right-drag pan, and full-physics stepper."""
    pytest.importorskip("PySide6")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    elif os.environ.get("CI") == "true" and not os.environ.get("QT_QPA_PLATFORM"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from revo3_unified.paths import default_pretrained_json
    from revo3_unified.qt_gui import Revo3QtMainWindow

    cap_dir = tmp_path / "single_cap_planC"
    cap_dir.mkdir(parents=True)
    n = 60
    t_ns = np.arange(n, dtype=np.int64) * 20_000_000
    q_cmd = np.zeros((n, DOF), dtype=np.float64)
    q_cmd[:, 14] = np.linspace(0.0, 0.7, n)
    fb_path = cap_dir / "feedback.npz"
    np.savez_compressed(fb_path, state_host_ns=t_ns, q=0.8 * q_cmd, q_cmd=q_cmd, effort=0.1 * q_cmd)

    app = QApplication.instance() or QApplication([])
    win = Revo3QtMainWindow(dataset=str(fb_path), work_root=tmp_path)
    try:
        win.show()
        app.processEvents()

        # Tab 2 loading must synchronize Tab 4 fit target to the capture directory
        assert Path(win.edt_fit_dataset.text()).resolve() == cap_dir.resolve()
        assert Path(win.backend_state.last_dataset).resolve() == cap_dir.resolve()

        # Dirty-frame cache hit on unchanged state + automatic invalidation on view_mode toggle
        f1 = win.viewport.render_rgb_frame()
        rev1 = win.viewport._pose_rev
        f2 = win.viewport.render_rgb_frame()
        assert win.viewport._pose_rev == rev1
        if f1 is not None and f2 is not None:
            assert f1 is f2
            win.viewport.view_mode = "desired_only"
            f3 = win.viewport.render_rgb_frame()
            assert f3 is not None and f3 is not f1

        # Right-button camera pan uses MuJoCo 3.2+/4.x 5-arg mjv_moveCamera safely and shifts lookat
        look_before = win.viewport.cam.lookat.copy()
        ev_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(200.0, 200.0),
            QPointF(200.0, 200.0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ev_move = QMouseEvent(
            QMouseEvent.Type.MouseMove,
            QPointF(230.0, 215.0),
            QPointF(230.0, 215.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.viewport.mousePressEvent(ev_press)
        win.viewport.mouseMoveEvent(ev_move)
        assert not np.allclose(win.viewport.cam.lookat, look_before)

        # Active config hot-reload
        win._reload_active_config(default_pretrained_json())
        assert win.sim_stepper.core.n_dof == DOF
    finally:
        win.close()
        app.processEvents()


def test_v133_security_safety_and_numerical_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial regression suite covering sandbox isolation, plan SHA-256, slave_id=0, kd=0 distill, and stiction parity."""
    import json
    import subprocess
    import threading
    import urllib.error
    import urllib.request

    from revo3_unified._hw_worker import main as hw_worker_main
    from revo3_unified.collector import build_quintic_blend, verify_plans_dry_run
    from revo3_unified.dynamics import UnifiedConfig, UnifiedPosteriorDR, UnifiedRevo3Model
    from revo3_unified.exporter import distill_native_xml_params
    from revo3_unified.gui_server import GuiAppState, _parse_slave_id, create_gui_server
    from revo3_unified.model import build_model_index, compile_revo3_model
    from revo3_unified.paths import default_plans_dir, default_pretrained_json, default_xml_path, repo_root

    # 1. CWD == "/" must NOT bypass GuiAppState.is_allowed_path sandbox
    monkeypatch.chdir("/")
    st = GuiAppState(work_root=tmp_path)
    assert st.is_allowed_path(tmp_path / "outputs" / "ok.json") is True
    if os.name != "nt":
        assert st.is_allowed_path(Path("/etc/hosts")) is False

    # 2. HTTP /api/export & /api/fit reject paths outside workspace (403) and invalid slave_id=0 (400)
    with pytest.raises(ValueError):
        _parse_slave_id(0)
    assert hw_worker_main(["status", "--slave-id", "0"]) == 1

    srv, _ = create_gui_server("127.0.0.1", 0, work_root=tmp_path)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        outside_dir = tmp_path.parent / f"outside_revo3_{os.getpid()}"
        req_exp = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps({"out": str(outside_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_exp:
            urllib.request.urlopen(req_exp, timeout=5)
        assert e_exp.value.code == 403

        req_sid = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/scan",
            data=json.dumps({"slave_id": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_sid:
            urllib.request.urlopen(req_sid, timeout=5)
        assert e_sid.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Bundled plans pass strict SHA-256 verification; tampered trajectory or missing sha256 or negative pair_start fails
    rep = verify_plans_dry_run(default_plans_dir(), mode="quick")
    assert rep["total_captures"] == 9

    p_copy = tmp_path / "plans_copy"
    p_copy.mkdir(parents=True)
    for f in default_plans_dir().iterdir():
        if f.is_file():
            (p_copy / f.name).write_bytes(f.read_bytes())

    p_c = p_copy / "plan_C_fingers_J00_J15.npz"
    with np.load(p_c, allow_pickle=True) as z:
        d = {k: z[k].copy() for k in z.files}
    d["q"][:, 0] = 0.111
    np.savez_compressed(p_c, **d)
    with pytest.raises(ValueError, match="sha256"):
        verify_plans_dry_run(p_copy, mode="quick")

    sc_raw = json.loads((p_copy / "screen_report.json").read_text(encoding="utf-8"))
    sc_raw["plan_C_fingers_J00_J15.npz"].pop("sha256", None)
    (p_copy / "screen_report.json").write_text(json.dumps(sc_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        verify_plans_dry_run(p_copy, mode="quick")

    # 4. build_quintic_blend(duration_s=0.0) stays finite; distill_native_xml_params(kd_cmd=0.0) succeeds
    qb, vb = build_quintic_blend(np.zeros(DOF), np.ones(DOF) * 0.15, 0.0, 50.0)
    assert np.all(np.isfinite(qb)) and np.all(np.isfinite(vb))

    cfg = UnifiedConfig.load(default_pretrained_json())
    dm_kd0 = distill_native_xml_params(cfg, kp_cmd=2.0, kd_cmd=0.0, sim_dt=0.002)
    assert len(dm_kd0) == DOF and all(np.isfinite(v["damping_nms_per_rad"]) for v in dm_kd0.values())

    # 5. Nested metadata compatibility & PosteriorDR validation
    nested_raw = cfg.to_dict()
    nested_raw["metadata"] = {"custom_nested_flag": 99}
    cfg_re = UnifiedConfig.from_dict(nested_raw)
    assert cfg_re.metadata.get("custom_nested_flag") == 99
    cfg_bad = UnifiedConfig.from_dict(cfg.to_dict())
    cfg_bad.posterior_dr[cfg_bad.joint_names[0]] = {"chol_log6": [[1.0, 0.0], [0.0, 1.0]]}
    with pytest.raises(ValueError, match="chol_log6"):
        UnifiedPosteriorDR(cfg_bad).sample_envs(4)

    # 6. LiveGreyBoxStepper near-threshold static stiction parity & example 05 raw feedback.npz check
    fb_dir = tmp_path / "raw_cap"
    fb_dir.mkdir(parents=True)
    n = 120
    t_ns = np.arange(n, dtype=np.int64) * 20_000_000
    qz = np.zeros((n, DOF))
    np.savez_compressed(fb_dir / "feedback.npz", state_host_ns=t_ns, q=qz, q_cmd=qz, effort=qz)
    ex05 = repo_root() / "examples" / "05_check_custom_dataset.py"
    if ex05.is_file():
        proc = subprocess.run([sys.executable, str(ex05), str(fb_dir / "feedback.npz")], capture_output=True, text=True)
        assert proc.returncode == 0

    if importlib_has_pyside6():
        from revo3_unified.qt_gui import LiveGreyBoxStepper

        cfg_clean = UnifiedConfig.load(default_pretrained_json())
        stepper = LiveGreyBoxStepper(cfg_clean, dt=0.002)
        stepper.reset(np.zeros(DOF))
        q_target = np.zeros(DOF)
        i_pip = cfg_clean.joint_names.index("right_index_PIP_joint")
        q_target[i_pip] = 0.35
        for _ in range(80):
            q_st, _, _ = stepper.step_frame(q_target, np.zeros(DOF), kp_cmd=2.0, kd_cmd=0.2, substeps=1)

        m_ref = compile_revo3_model(default_xml_path("right"), align_hw_limits=True, dt=0.002, gravity=cfg_clean.gravity)
        idx_ref = build_model_index(m_ref, cfg_clean.joint_names)
        vm_ref = UnifiedRevo3Model.from_config(cfg_clean)
        # Causal step starting from 0.0 at t <= 0 so initial delay ring-buffer matches rollout_mujoco pre_val=0.0
        tc = np.array([0.0, 0.002, 0.160], dtype=np.float64)
        qc = np.vstack([np.zeros(DOF), q_target, q_target])
        q_ref, _, _ = vm_ref.rollout_mujoco(m_ref, idx_ref, tc, qc, np.zeros_like(qc), 2.0, 0.2, tc, np.zeros(DOF), use_residual_head=True)
        assert abs(float(np.rad2deg(q_st[i_pip] - q_ref[-1, i_pip]))) < 0.25


def importlib_has_pyside6() -> bool:
    import importlib.util

    return importlib.util.find_spec("PySide6") is not None


def test_v134_post1_audit_regressions(tmp_path: Path) -> None:
    """Verify fixes for all bugs discovered in RevoSysID-Source-v1.3.3.post1."""
    import io
    import json
    import threading
    import time
    import urllib.error
    import urllib.parse
    import urllib.request
    import zipfile

    from revo3_unified.gui_server import GuiAppState, _discover_models, create_gui_server
    from revo3_unified.paths import default_pretrained_json, package_dir

    # 1. _discover_models must canonicalize paths so relative/un-resolved last_fit paths never produce duplicates,
    #    and must block paths outside allowed workspace roots.
    st = GuiAppState(work_root=tmp_path)
    out_fit = tmp_path / "outputs" / "hand_run1"
    out_fit.mkdir(parents=True)
    cfg_p = out_fit / "revo3_right_unified.json"
    cfg_p.write_text(default_pretrained_json().read_text(encoding="utf-8"), encoding="utf-8")

    rel_trick = out_fit / ".." / "hand_run1" / "revo3_right_unified.json"
    models = _discover_models(
        tmp_path,
        {"id": "fit_1", "config_json": str(rel_trick), "serial_number": "BCUTR2291"},
        is_allowed=st.is_allowed_path,
    )
    matching = [m for m in models if Path(m["path"]).resolve() == cfg_p.resolve()]
    assert len(matching) == 1, f"Duplicate model entries detected: {matching}"

    # 2. stop_active_job() must synchronously join _reader so an immediate next start_subprocess_job() never races!
    st.start_subprocess_job("fit", [sys.executable, "-c", "import time; time.sleep(30)"])
    assert st.stop_active_job() is True
    assert st._proc is None
    assert st.active_job is not None and st.active_job["status"] == "aborted"
    # Immediate follow-up job must succeed without '当前已有正在运行的任务' race
    j2 = st.start_subprocess_job("collect", [sys.executable, "-c", "print('ok')"])
    deadline = time.time() + 5.0
    while st._proc is not None and time.time() < deadline:
        time.sleep(0.02)
    assert j2["kind"] == "collect"

    # 3. HTTP /api/export: accepts {"config": None} BEFORE any fit, rejects {"config": ""} always,
    #    and rejects omitted/None config AFTER a failed fit (preventing silent factory fallback!).
    #    Also /api/download_zip handles non-ASCII Chinese folder names (RFC 5987) and excludes symlinks.
    srv, srv_state = create_gui_server("127.0.0.1", 0, work_root=tmp_path)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 3a. {"config": None} before any fit succeeds
        cn_out = tmp_path / "outputs" / "右手导出_测试"
        req_null = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps({"config": None, "out": str(cn_out), "standalone": False, "dr_num_envs": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_null, timeout=15) as r_ok:
            res_ok = json.loads(r_ok.read().decode("utf-8"))
        assert res_ok["ok"] is True and res_ok["serial_number"]

        # Place a symlink inside cn_out and verify download_zip succeeds on Chinese dir name & skips symlink!
        if os.name != "nt":
            (cn_out / "secret_link.txt").symlink_to(default_pretrained_json())
        zip_req_url = f"http://127.0.0.1:{port}{res_ok['zip_url']}"
        with urllib.request.urlopen(zip_req_url, timeout=15) as r_zip:
            cd_hdr = r_zip.headers.get("Content-Disposition", "")
            zip_raw = r_zip.read()
        assert "filename*=UTF-8''" in cd_hdr
        with zipfile.ZipFile(io.BytesIO(zip_raw), "r") as zf:
            assert "secret_link.txt" not in set(zf.namelist())
            assert "revo3_right_unified.xml" in set(zf.namelist())

        # 3b. Empty string config ("请选择模型") is rejected (400)
        req_empty = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps({"config": "", "out": str(tmp_path / "outputs" / "e1")}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_emp:
            urllib.request.urlopen(req_empty, timeout=5)
        assert e_emp.value.code == 400

        # 3c. Simulate a failed fit -> omitted/null config MUST now return 400 instead of silently exporting factory model!
        srv_state.last_fit = {"id": "fit_failed_1", "config_json": None, "serial_number": None}
        req_after_fail = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps({"out": str(tmp_path / "outputs" / "e2")}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e_fail:
            urllib.request.urlopen(req_after_fail, timeout=5)
        assert e_fail.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Verify index.html immediately calls renderJob on terminal SSE events before refreshState
    html_src = (package_dir() / "gui_static" / "index.html").read_text(encoding="utf-8")
    assert 'renderJob(job, { markSynced: false })' in html_src
    assert "if (lastFinishedJobId === job.id) lastFinishedJobId = null;" in html_src


def test_v135_readme_and_benchmark_report_consistency() -> None:
    """Prevent stale package names, version strings, or mismatched benchmark reports in docs/UI."""
    import json

    from revo3_unified import __version__
    from revo3_unified.paths import package_dir, repo_root

    root = repo_root()
    readme_p = root / "README.md"
    ready_rep_p = root / "ready_to_use_assets" / "benchmark_report.json"
    pre_rep_p = root / "pretrained" / "revo3_right_v1" / "benchmark_report.json"
    if not (readme_p.is_file() and ready_rep_p.is_file() and pre_rep_p.is_file()):
        pytest.skip("Repository docs/benchmark_report files not present in this layout")

    ready_rep = json.loads(ready_rep_p.read_text(encoding="utf-8"))
    pre_rep = json.loads(pre_rep_p.read_text(encoding="utf-8"))
    assert ready_rep == pre_rep
    assert ready_rep["version"] == __version__
    assert ready_rep["native_xml_delayed_2ms_holdout"]["current_rmse_ma"] is None

    readme = readme_p.read_text(encoding="utf-8")
    assert "RevoSysID-Linux-v1.2.0" not in readme
    assert "v1.2.0" not in readme
    assert f"RevoSysID-Source-v{__version__}.tar.gz" in readme
    assert f"{ready_rep['greybox_2ms']['unseen_holdout_5finger']['rmse_deg']:.3f}°" in readme
    assert f"{ready_rep['greybox_12p5ms']['unseen_holdout_5finger']['rmse_deg']:.3f}°" in readme
    assert f"{ready_rep['native_xml_delayed_2ms_holdout']['rmse_deg']:.3f}°" in readme

    html_src = (package_dir() / "gui_static" / "index.html").read_text(encoding="utf-8")
    assert f"v{__version__}" in html_src
    assert "2.5 分钟" not in html_src


