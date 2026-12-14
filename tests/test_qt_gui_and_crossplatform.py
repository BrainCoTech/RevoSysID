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
