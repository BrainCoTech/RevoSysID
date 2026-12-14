"""End-to-end HTTP API tests for the v1.2.0 Web GUI, feedback.npz manifest loader, and SDK version checks."""
from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np

from revo3_unified.constants import DOF
from revo3_unified.data import load_manifest_dataset
from revo3_unified.device import MIN_SDK_VERSION, _parse_version
from revo3_unified.gui_server import create_gui_server


def _http_get(url: str) -> tuple[int, bytes, dict]:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return resp.status, resp.read(), dict(resp.headers)


def _http_post(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_sdk_version_parsing():
    assert _parse_version("2.3.2") >= MIN_SDK_VERSION
    assert _parse_version("2.3.5") >= MIN_SDK_VERSION
    assert _parse_version("2.4.0") >= MIN_SDK_VERSION
    assert _parse_version("2.3.1") < MIN_SDK_VERSION


def test_manifest_feedback_npz_controller_schema(tmp_path: Path):
    """Ensure feedback.npz emitted by Revo3Controller/collector.py loads cleanly via load_manifest_dataset."""
    cap_dir = tmp_path / "planC_kp2_kd0p2"
    cap_dir.mkdir(parents=True)
    n = 80
    dt_ns = int(20_000_000)  # 50 Hz
    t_ns = 1_000_000_000 + np.arange(n, dtype=np.int64) * dt_ns
    sent = np.ones(n, dtype=bool)
    sent[:2] = False
    q = np.zeros((n, DOF), dtype=np.float64)
    q[:, 2] = 0.2 * np.sin(np.linspace(0.0, 2.0 * np.pi, n))
    qd = np.gradient(q, 0.02, axis=0)
    effort = 0.1 * q
    split = np.array(["approach"] * 5 + ["fit"] * 45 + ["validation"] * 30, dtype="<U12")
    stage = np.full(n, "chirp", dtype="<U12")
    np.savez_compressed(
        cap_dir / "feedback.npz",
        state_host_ns=t_ns,
        command_sent=sent,
        send_return_ns=t_ns + 2_000_000,
        q=q,
        qd=qd,
        effort=effort,
        q_cmd=q,
        qd_cmd=qd,
        kp=np.full((n, DOF), 2.0),
        kd=np.full((n, DOF), 0.2),
        split=split,
        stage=stage,
    )
    manifest = {
        "format": "revo3-unified-dataset-v1",
        "mode": "quick",
        "captures": [
            {"id": "planC_kp2_kd0p2", "plan": "planC", "kp": 2.0, "kd": 0.2, "gain_role": "train", "path": "planC_kp2_kd0p2"}
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    fit_f, val_f, ho_f = load_manifest_dataset(tmp_path)
    assert len(fit_f["little"]) == 1
    assert len(val_f["index"]) == 1
    assert fit_f["little"][0]["q_meas"].shape == (45, DOF)
    assert len(ho_f["little"]) == 0


def test_gui_server_demo_dryrun_export_zip_and_security(tmp_path: Path):
    server, state = create_gui_server(host="127.0.0.1", port=0, work_root=tmp_path)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Index HTML loads cleanly with current version labels
        from revo3_unified import __version__

        code, raw, _ = _http_get(f"{base}/")
        assert code == 200
        html = raw.decode("utf-8")
        assert f"REVO3-Unified-SysID v{__version__}" in html and "E-STOP" in html and "Step 5" in html

        # 2. State endpoint discovers built-in pretrained model and bundled dataset
        code, raw, _ = _http_get(f"{base}/api/state")
        assert code == 200
        st = json.loads(raw.decode("utf-8"))
        assert Path(st["xml_path"]).is_file()
        assert Path(st["usd_path"]).is_file()
        assert len(st["models"]) >= 1
        assert len(st["datasets"]) >= 1

        # 3. Demo endpoint returns waveforms, fast rollout timing, and 80 Hz RL parity
        code, demo = _http_post(f"{base}/api/demo", {})
        assert code == 200 and demo["ok"] is True
        assert demo["rollout_ms"] > 0
        assert demo["rl_gap_deg"] < 0.2
        assert len(demo["waveforms"]["t_s"]) == 100

        # 4. Dry-run collect subprocess completes cleanly without touching hardware
        code, col = _http_post(f"{base}/api/capture", {"mode": "quick", "run": False, "out": "captures/dry_test"})
        assert code == 200 and col["ok"] is True
        deadline = time.time() + 20.0
        final_job = None
        while time.time() < deadline:
            _, raw, _ = _http_get(f"{base}/api/state")
            job = json.loads(raw.decode("utf-8"))["active_job"]
            if job and job["status"] != "running":
                final_job = job
                break
            time.sleep(0.15)
        assert final_job is not None and final_job["status"] == "succeeded"
        assert final_job["result"]["dry_run"] is True

        # 5. Export standalone assets + Posterior DR and verify ZIP download
        code, exp = _http_post(
            f"{base}/api/export",
            {
                "out": "outputs/gui_exp_test",
                "kp_cmd": 2.0,
                "kd_cmd": 0.2,
                "sim_dt": 0.002,
                "standalone": True,
                "dr_num_envs": 32,
            },
        )
        assert code == 200 and exp["ok"] is True
        assert Path(exp["files"]["mujoco_xml"]).is_file()
        assert Path(exp["files"]["isaaclab_usda"]).is_file()
        assert Path(exp["files"]["isaaclab_cfg_py"]).is_file()
        assert Path(exp["files"]["posterior_dr_npz"]).is_file()

        code, zip_bytes, _ = _http_get(f"{base}{exp['zip_url']}")
        assert code == 200
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            assert "revo3_right_unified.xml" in names
            assert "revo3_right_unified.usda" in names
            assert "isaaclab_revo3_cfg.py" in names
            assert "revo3_right.usd" in names
            assert "posterior_dr_32.npz" in names

        # 6. Path traversal outside repo/work_root must be blocked
        try:
            _http_get(f"{base}/api/file?path=/etc/passwd")
            assert False, "Expected 404 for /etc/passwd"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        server.shutdown()
        server.server_close()
