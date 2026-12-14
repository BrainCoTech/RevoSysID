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
    assert np.array_equal(y_c, y_py)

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
