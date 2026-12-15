"""Comprehensive regression tests for all v1.2.1 safety, physics, speed, and simulator export fixes."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

from revo3_unified import (
    DOF,
     Revo3UnifiedBatchedActuatorCore,
    THUMB_DIFF_PAIR,
    UnifiedConfig,
    UnifiedRevo3Model,
    build_model_index,
    compile_revo3_model,
    default_dataset_path,
    default_plans_dir,
    default_pretrained_json,
    evaluate_config_on_segments,
    evaluate_native_xml_on_segments,
    export_all_assets,
    export_mujoco_xml,
    joint_ctrl_to_xml_ctrl,
    load_combined_datasets,
)
from revo3_unified._hw_worker import _do_estop, _do_recover, _do_status
from revo3_unified.cli import main as cli_main
from revo3_unified.collector import collect_plan, verify_plans_dry_run
from revo3_unified.controller import Revo3Controller
from revo3_unified.data import extract_manifest_serial, load_manifest_dataset, summarize_split_metrics
from revo3_unified.device import (
    MIN_FIRMWARE_VERSION,
    MIN_FIRMWARE_VERSION_STR,
    Revo3Device,
    _acquire_port_flock,
    _find_other_pids_holding_tty,
    _release_port_flock,
    discover,
    is_firmware_015,
    is_firmware_supported,
    parse_firmware_version,
    validate_firmware_version,
)
from revo3_unified.fitter import _seg_has_joint
from revo3_unified.gui_server import GuiAppState, _strict_bool
import revo3_unified.isaaclab_actuator as il_act


def _install_mock_sdk(
    monkeypatch: pytest.MonkeyPatch,
    *,
    latch_succeeds: bool = True,
    firmware: str | None = "0.1.5",
    product_code: str = "UT2",
    initial_control_mode: str = "Position",
) -> dict[str, Any]:
    """Install an in-memory mock `bc_revo3_sdk` matching `Revo3Device.connect()` & `latch_software_stop()`."""
    counts: dict[str, Any] = {
        "software_stop": 0,
        "recover_software_stop": 0,
        "connect": 0,
        "close": 0,
        "set_control_mode": [],
        "servo_cmds": [],
        "control_mode": initial_control_mode,
    }
    fw_val = firmware
    pc_val = product_code

    @dataclass
    class _CfgSnap:
        software_stop_enabled: bool = False
        teaching_mode_enabled: bool = False
        joint_min_position_deg: list[float] | None = None
        joint_max_position_deg: list[float] | None = None
        joint_max_speed_rpm: list[float] | None = None
        joint_protect_current_ma: list[float] | None = None

        def __post_init__(self) -> None:
            self.joint_min_position_deg = [-20.0] * DOF
            self.joint_max_position_deg = [90.0] * DOF
            self.joint_max_speed_rpm = [200.0] * DOF
            self.joint_protect_current_ma = [1500.0] * DOF

    class _Cfg:
        def __init__(self) -> None:
            self._latched = False

        async def snapshot(self) -> _CfgSnap:
            return _CfgSnap(software_stop_enabled=self._latched)

    @dataclass
    class _HealthSnap:
        safety_state: str = "Operational"
        system_state: int = 0
        error_code: int = 0
        faulted_motor_count: int = 0
        motor_fault_codes: list[int] | None = None

        def __post_init__(self) -> None:
            self.motor_fault_codes = [0] * DOF

    class _Health:
        async def snapshot(self) -> _HealthSnap:
            return _HealthSnap()

    class _ServoSession:
        def close(self) -> None:
            counts["servo_cmds"].append("close")

        async def send_position(self, pos: list[float]) -> None:
            counts["servo_cmds"].append(("pos", len(pos)))

        async def send_mit(self, pos: list[float], rpm: list[float], kp: list[float], kd: list[float], ma: list[float]) -> None:
            counts["servo_cmds"].append(("mit", len(pos)))

        async def send_current(self, ma: list[float]) -> None:
            counts["servo_cmds"].append(("current", len(ma)))

    class _Motion:
        def __init__(self, cfg: _Cfg) -> None:
            self._cfg = cfg

        async def software_stop(self) -> None:
            counts["software_stop"] += 1
            if latch_succeeds:
                self._cfg._latched = True

        async def recover_software_stop(self) -> None:
            counts["recover_software_stop"] += 1
            self._cfg._latched = False

        async def get_control_mode(self) -> str:
            return str(counts["control_mode"])

        async def set_control_mode(self, mode: Any) -> None:
            label = str(mode).rsplit(".", 1)[-1]
            counts["set_control_mode"].append(label)
            counts["control_mode"] = label

        def open_servo(self, command_timeout_ms: int = 250) -> _ServoSession:
            counts["servo_cmds"].append(("open", command_timeout_ms))
            return _ServoSession()

    class _State:
        async def snapshot(self) -> Any:
            return types.SimpleNamespace(
                positions_deg=[0.0] * DOF,
                velocities_rpm=[0.0] * DOF,
                currents_ma=[0.0] * DOF,
                operating_states=[2048] * DOF,
                timestamp=types.SimpleNamespace(sec=1, nsec=5000, clock="ProcessMonotonic"),
            )

    @dataclass
    class _Endpoint:
        port_name: str = "/dev/mockUSB0"
        slave_id: int = 127
        serial_number: str = "BCUTR2291J2600001"
        hand_side: str = "Right"
        model: str = "Revo3UltraTouch"
        firmware_version: str = fw_val

    @dataclass
    class _DevInfo:
        serial_number: str = "BCUTR2291J2600001"
        hand_side: str = "Right"
        model: str = "Revo3UltraTouch"
        product_code: str = pc_val

    @dataclass
    class _FwInfo:
        controller_firmware_version: str = fw_val

    @dataclass
    class _Layout:
        layout_id: str = "Revo3Ultra21"
        version: int = 1
        joint_count: int = DOF

    class _MockHand:
        def __init__(self) -> None:
            self.config = _Cfg()
            self.health = _Health()
            self.state = _State()
            self.motion = _Motion(self.config)
            self.device_info = _DevInfo()
            self.firmware_info = _FwInfo()
            self.joint_layout = _Layout()

        async def close(self) -> None:
            counts["close"] += 1

    class _MockManager:
        async def discover(self, **_: Any) -> list[_Endpoint]:
            return [_Endpoint()]

        async def connect(self, endpoint: _Endpoint) -> _MockHand:
            counts["connect"] += 1
            return _MockHand()

        async def close(self) -> None:
            return None

    fake_mod = types.ModuleType("bc_revo3_sdk")
    fake_mod.__version__ = "2.3.5"
    fake_mod.get_sdk_version = lambda: "2.3.5"
    fake_mod.Manager = _MockManager
    fake_mod.ProtocolType = types.SimpleNamespace(Modbus="Modbus")
    fake_mod.Rs485Baudrate = types.SimpleNamespace(Baud5Mbps="Baud5Mbps")
    fake_mod.HandControlMode = types.SimpleNamespace(Mit="HandControlMode.Mit", Position="HandControlMode.Position", Damping="HandControlMode.Damping")
    fake_mod.main_mod = fake_mod
    monkeypatch.setitem(sys.modules, "bc_revo3_sdk", fake_mod)
    monkeypatch.setattr("revo3_unified.device._assert_serial_ports_free", lambda port: None)
    return counts


def test_estop_unconditional_software_stop_on_unarmed_device_and_readback_veto(monkeypatch: pytest.MonkeyPatch):
    counts_ok = _install_mock_sdk(monkeypatch, latch_succeeds=True)
    res = asyncio.run(_do_estop(port="/dev/mockUSB0", slave_id=127, serial=None))
    assert counts_ok["software_stop"] == 1
    assert res["ok"] is True and res["software_stop_enabled"] is True

    # If firmware readback stays False, _do_estop MUST raise RuntimeError instead of reporting ok=True!
    counts_bad = _install_mock_sdk(monkeypatch, latch_succeeds=False)
    with pytest.raises(RuntimeError, match="readback"):
        asyncio.run(_do_estop(port="/dev/mockUSB0", slave_id=127, serial=None))
    assert counts_bad["software_stop"] == 1


def test_serial_port_busy_detection_and_exclusive_flock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("REVO3_LOCK_DIR", str(tmp_path))
    dummy_port = tmp_path / "ttyUSB99"
    dummy_port.write_text("mock", encoding="utf-8")
    real_dummy = os.path.realpath(str(dummy_port))
    if os.name != "nt" and os.path.isdir("/proc"):
        proc = subprocess.Popen(
            [sys.executable, "-c", f"import time; f=open({real_dummy!r}, 'r'); time.sleep(10)"],
        )
        try:
            holders = []
            for _ in range(30):
                holders = _find_other_pids_holding_tty(real_dummy)
                if any(pid == proc.pid for pid, _ in holders):
                    break
                asyncio.run(asyncio.sleep(0.05))
            assert any(pid == proc.pid for pid, _ in holders)
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    fh = _acquire_port_flock(real_dummy)
    try:
        with pytest.raises(RuntimeError, match="locked"):
            _acquire_port_flock(real_dummy)
    finally:
        _release_port_flock(fh)


def test_legacy_mit_auto_resolution_and_controller_zero_periodic_config_stall(monkeypatch: pytest.MonkeyPatch):
    _install_mock_sdk(monkeypatch, firmware="0.1.5", product_code="UT2")
    dev_old = Revo3Device(port="/dev/mockUSB0", legacy_mit="auto")
    asyncio.run(dev_old.connect())
    assert dev_old.legacy_mit is True
    asyncio.run(dev_old.close())

    _install_mock_sdk(monkeypatch, firmware="0.2.1", product_code="UT2")
    dev_new = Revo3Device(port="/dev/mockUSB0", legacy_mit="auto")
    asyncio.run(dev_new.connect())
    assert dev_new.legacy_mit is False
    asyncio.run(dev_new.close())

    ctrl = Revo3Controller(port="/dev/mockUSB0")
    assert ctrl._config_check_every == 0


def test_dry_run_rejects_out_of_limit_plan_and_missing_screen_report(tmp_path: Path):
    pdir = tmp_path / "plans"
    shutil.copytree(default_plans_dir(), pdir)

    # 1. Corrupting frame 0 to 4.0 rad (~229 deg) MUST fail both verify_plans_dry_run and collect_plan(run=False)
    p_c = pdir / "plan_C_fingers_J00_J15.npz"
    with np.load(p_c, allow_pickle=True) as z:
        payload = {k: z[k] for k in z.files}
    q_bad = np.array(payload["q"], dtype=np.float64, copy=True)
    q_bad[0, 0] = 4.0
    payload["q"] = q_bad
    np.savez(p_c, **payload)

    with pytest.raises(ValueError, match="HW_LIMITS_DEG"):
        verify_plans_dry_run(pdir, mode="quick")
    with pytest.raises(ValueError, match="HW_LIMITS_DEG"):
        asyncio.run(collect_plan(p_c, run=False))

    # 2. Removing screen_report.json MUST fail dry-run instead of reporting collision_screen_passed=True
    shutil.rmtree(pdir)
    shutil.copytree(default_plans_dir(), pdir)
    (pdir / "screen_report.json").unlink()
    with pytest.raises(FileNotFoundError, match="screen_report"):
        verify_plans_dry_run(pdir, mode="quick")
    with pytest.raises(FileNotFoundError, match="screen_report"):
        asyncio.run(collect_plan(pdir / "plan_C_fingers_J00_J15.npz", run=False))

    # 3. String "passed": "false", mismatched sha256, NaN excitation velocity, and NaN transition must all fail!
    shutil.rmtree(pdir)
    shutil.copytree(default_plans_dir(), pdir)
    sp = pdir / "screen_report.json"
    sdata = json.loads(sp.read_text(encoding="utf-8"))
    sdata["plan_C_fingers_J00_J15.npz"]["passed"] = "false"
    sp.write_text(json.dumps(sdata), encoding="utf-8")
    with pytest.raises(ValueError, match="collision screen"):
        verify_plans_dry_run(pdir, mode="quick")
    with pytest.raises(RuntimeError, match="collision screen"):
        asyncio.run(collect_plan(pdir / "plan_C_fingers_J00_J15.npz", run=False))

    # Mismatched sha256 in collect_plan
    shutil.rmtree(pdir)
    shutil.copytree(default_plans_dir(), pdir)
    sdata = json.loads((pdir / "screen_report.json").read_text(encoding="utf-8"))
    sdata["plan_C_fingers_J00_J15.npz"]["sha256"] = "000000000000"
    (pdir / "screen_report.json").write_text(json.dumps(sdata), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        asyncio.run(collect_plan(pdir / "plan_C_fingers_J00_J15.npz", run=False))

    # NaN excitation velocity & NaN transition position
    shutil.rmtree(pdir)
    shutil.copytree(default_plans_dir(), pdir)
    p_c2 = pdir / "plan_C_fingers_J00_J15.npz"
    with np.load(p_c2, allow_pickle=True) as z:
        pl2 = {k: z[k] for k in z.files}
    v_bad = np.array(pl2["v"], dtype=np.float64, copy=True)
    v_bad[0, 0] = np.nan
    pl2["v"] = v_bad
    np.savez(p_c2, **pl2)
    with pytest.raises(ValueError, match="velocity|finite"):
        verify_plans_dry_run(pdir, mode="quick")
    with pytest.raises(ValueError, match="non-finite"):
        asyncio.run(collect_plan(p_c2, run=False))

    shutil.rmtree(pdir)
    shutil.copytree(default_plans_dir(), pdir)
    tr_f = pdir / "transition_fingers_to_thumb.npz"
    with np.load(tr_f, allow_pickle=True) as z:
        plt = {k: z[k] for k in z.files}
    qt_bad = np.array(plt["q"], dtype=np.float64, copy=True)
    qt_bad[0, 0] = np.nan
    plt["q"] = qt_bad
    np.savez(tr_f, **plt)
    with pytest.raises(ValueError, match="non-finite"):
        asyncio.run(collect_plan(pdir / "plan_D_thumb_J16_J18.npz", transition_npz=tr_f, run=False))


def test_gui_strict_bool_atomic_job_lock_and_flattened_metadata(tmp_path: Path):
    assert _strict_bool(False) is False
    assert _strict_bool("false") is False
    assert _strict_bool("False") is False
    assert _strict_bool("0") is False
    assert _strict_bool("no") is False
    assert _strict_bool("") is False
    assert _strict_bool(True) is True
    assert _strict_bool("true") is True
    assert _strict_bool("1") is True

    state = GuiAppState(tmp_path)
    j1 = state.start_subprocess_job("job1", [sys.executable, "-c", "import time; time.sleep(2.0)"])
    try:
        assert j1["status"] == "running"
        with pytest.raises(RuntimeError, match="已有正在运行的任务"):
            state.start_subprocess_job("job2", [sys.executable, "-c", "print('concurrent')"])
    finally:
        state.stop_active_job()

    # Verify flattened UnifiedConfig JSON metadata is extracted cleanly by GUI state
    cfg = UnifiedConfig.load(default_pretrained_json())
    cfg.metadata["validation_summary"] = {"rmse_deg": 0.412}
    cfg.metadata["heldout_gain_summary"] = {"rmse_deg": 0.318}
    out_dir = tmp_path / "fit_out"
    json_p = cfg.save(out_dir / "revo3_right_unified.json")

    raw_cfg = json.loads(json_p.read_text(encoding="utf-8"))
    meta_src = raw_cfg.get("metadata") if isinstance(raw_cfg.get("metadata"), dict) else raw_cfg
    assert meta_src.get("validation_summary") == {"rmse_deg": 0.412}
    assert meta_src.get("heldout_gain_summary") == {"rmse_deg": 0.318}
    assert isinstance(meta_src.get("benchmark_scoreboard_2ms"), dict)


def test_custom_thumb_T_and_quadrant_back_emf_c_vs_python_and_core_parity():
    cfg = UnifiedConfig.load(default_pretrained_json())
    theta = math.radians(30.0)
    c, s = math.cos(theta), math.sin(theta)
    cfg.thumb_T = [[c, s], [-s, c]]
    for jn in THUMB_DIFF_PAIR:
        cfg.joints[jn].k_emf_a_per_rads = 0.16
    cfg.joints["right_thumb_CMP_joint"].res_weights = (0.11, -0.06, 0.04, 0.03, -0.05, 0.0, 0.05, -0.03)

    vm = UnifiedRevo3Model.from_config(cfg)
    model = compile_revo3_model(dt=0.002)
    # Artificially enable actuator_forcelimited on model to verify C kernel zeros & restores it cleanly
    model.actuator_forcelimited[:] = 1
    model.actuator_forcerange[:, 0] = -0.05
    model.actuator_forcerange[:, 1] = 0.05
    idx_map = build_model_index(model, cfg.joint_names)

    ct = np.arange(70, dtype=np.float64) * 0.02
    qt = np.zeros((70, DOF), dtype=np.float64)
    vt = np.zeros((70, DOF), dtype=np.float64)
    qt[:, 4] = 0.65 * np.sin(2.0 * np.pi * 2.2 * ct)
    vt[:, 4] = 0.65 * 2.0 * np.pi * 2.2 * np.cos(2.0 * np.pi * 2.2 * ct)
    qt[:, 5] = 0.40 * np.cos(2.0 * np.pi * 1.8 * ct)
    vt[:, 5] = -0.40 * 2.0 * np.pi * 1.8 * np.sin(2.0 * np.pi * 1.8 * ct)

    q_c, dq_c, i_c = vm.rollout_mujoco(model, idx_map, ct, qt, vt, 3.5, 0.2, ct, qt[0], backend="c")
    assert np.all(model.actuator_forcelimited == 1), "C kernel must restore actuator_forcelimited"
    q_py, dq_py, i_py = vm.rollout_mujoco(model, idx_map, ct, qt, vt, 3.5, 0.2, ct, qt[0], backend="python")

    assert np.max(np.abs(q_c - q_py)) < 1e-12
    assert np.max(np.abs(dq_c - dq_py)) < 1e-10
    assert np.max(np.abs(i_c - i_py)) < 1e-12

    # Direct check that braking authority (i_des < 0 while dq > 0) is NOT starved by Back-EMF!
    cfg_b = UnifiedConfig.load(default_pretrained_json())
    j_idx = cfg_b.joint_names.index("right_index_MCP_joint")
    p_j = cfg_b.joints["right_index_MCP_joint"]
    p_j.delay_ms = 0.0
    p_j.tau_elec_s = 1e-5
    p_j.k_emf_a_per_rads = 0.18
    p_j.i_max_pos_a = 1.20
    p_j.i_max_neg_a = 1.20
    p_j.i_cont_ratio = 1.0
    core = Revo3UnifiedBatchedActuatorCore(cfg_b, kp_cmd=4.0, kd_cmd=0.3, sim_dt=0.002, num_envs=1, include_passive_spring=False, use_residual_head=False)
    q_m = np.zeros((1, DOF), dtype=np.float64)
    dq_fast_pos = np.zeros((1, DOF), dtype=np.float64)
    dq_fast_pos[0, j_idx] = 8.0  # +8 rad/s positive motion
    q_brake = np.zeros((1, DOF), dtype=np.float64)
    q_brake[0, j_idx] = -0.8     # strong negative braking command
    core.step(q_brake, np.zeros_like(q_m), q_m, dq_fast_pos)
    i_brake = float(core.i_act[0, j_idx])
    # Under quadrant-correct Back-EMF, braking current approaches -1.20 A instead of -0.144 A (-0.12 * i_max)
    assert i_brake < -0.95


def test_openusd_degree_units_and_isaaclab_cfg_single_viscous_and_greybox_overrides(tmp_path: Path):
    cfg = UnifiedConfig.load(default_pretrained_json())
    exported = export_all_assets(cfg, tmp_path / "bundle", kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, standalone=False)
    si = json.loads(exported["isaaclab_params_json"].read_text(encoding="utf-8"))
    usda_txt = exported["isaaclab_usda"].read_text(encoding="utf-8")

    jn = "right_index_MCP_joint"
    expected_stiff_deg = round(si["stiffness_nm_per_rad"][jn] * (math.pi / 180.0), 8)
    expected_damp_deg = round((si["damping_nms_per_rad"][jn] + si["viscous_b_mech_nms_per_rad"][jn]) * (math.pi / 180.0), 8)
    assert f"float drive:angular:physics:stiffness = {expected_stiff_deg}" in usda_txt
    assert f"float drive:angular:physics:damping = {expected_damp_deg}" in usda_txt

    spec = importlib.util.spec_from_file_location("isaaclab_cfg_v121", exported["isaaclab_cfg_py"])
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    # Default _si_gains(include_viscous_in_damping=False) does NOT add viscous_b_mech twice
    _, damp_no_visc = mod._si_gains(2.0, 0.2, include_viscous_in_damping=False)
    _, damp_with_visc = mod._si_gains(2.0, 0.2, include_viscous_in_damping=True)
    b_mech = si["viscous_b_mech_nms_per_rad"][jn]
    assert damp_no_visc[jn] == pytest.approx(si["damping_nms_per_rad"][jn], abs=1e-6)
    assert damp_with_visc[jn] == pytest.approx(si["damping_nms_per_rad"][jn] + b_mech, abs=1e-6)

    # Check make_revo3_unified_greybox_cfg via lightweight mock isaaclab modules
    @dataclass
    class _FakeSpawn:
        kwargs: dict[str, Any]

    fake_sim = types.ModuleType("isaaclab.sim")
    fake_sim.UsdFileCfg = lambda **kw: _FakeSpawn(kw)
    fake_sim.RigidBodyPropertiesCfg = lambda **kw: kw
    fake_sim.ArticulationRootPropertiesCfg = lambda **kw: kw
    fake_assets = types.ModuleType("isaaclab.assets")
    fake_assets.ArticulationCfg = lambda **kw: kw
    fake_act = types.ModuleType("isaaclab.actuators")

    @dataclass
    class _FakeDelayedPDCfg:
        joint_names_expr: Any = None
        stiffness: Any = None
        damping: Any = None
        effort_limit_sim: Any = None
        effort_limit: Any = None
        armature: Any = None
        friction: Any = None
        viscous_friction: Any = None
        min_delay: int = 0
        max_delay: int = 0

    fake_act.DelayedPDActuatorCfg = _FakeDelayedPDCfg
    fake_act.ImplicitActuatorCfg = _FakeDelayedPDCfg
    fake_root = types.ModuleType("isaaclab")

    old_mods = {k: sys.modules.get(k) for k in ("isaaclab", "isaaclab.sim", "isaaclab.assets", "isaaclab.actuators")}
    try:
        sys.modules["isaaclab"] = fake_root
        sys.modules["isaaclab.sim"] = fake_sim
        sys.modules["isaaclab.assets"] = fake_assets
        sys.modules["isaaclab.actuators"] = fake_act

        pd_art = mod.make_revo3_delayed_pd_cfg(kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002)
        pd_cfg = pd_art["actuators"]["revo3_hand"]
        # Total viscous damping (damping + viscous_friction) must equal kd_si + 1*b_mech (not + 2*b_mech!)
        assert pd_cfg.damping[jn] + pd_cfg.viscous_friction[jn] == pytest.approx(
            si["damping_nms_per_rad"][jn] + b_mech, abs=1e-6
        )

        if il_act.HAS_TORCH or il_act.HAS_ISAACLAB:
            gb_art = mod.make_revo3_unified_greybox_cfg(kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002)
            gb_cfg = gb_art["actuators"]["revo3_hand"]
            assert gb_cfg.stiffness == 0.0 and gb_cfg.damping == 0.0
            assert gb_cfg.friction == 0.0 and gb_cfg.viscous_friction == 0.0
            assert min(gb_cfg.effort_limit.values()) >= 3.5
    finally:
        for k, v in old_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_example_03_positive_torque_and_pytorch_actuator_residual_parity(tmp_path: Path):
    cfg = UnifiedConfig.load(default_pretrained_json())
    core = Revo3UnifiedBatchedActuatorCore(cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=4)
    q = np.zeros((4, DOF), dtype=np.float64)
    dq = np.zeros((4, DOF), dtype=np.float64)
    q_des = np.full((4, DOF), 0.30, dtype=np.float64)
    dq_des = np.zeros((4, DOF), dtype=np.float64)
    tau = None
    for _ in range(15):
        tau = core.step(q_des, dq_des, q, dq)
    assert tau is not None
    assert float(np.mean(tau)) > 0.5
    assert np.all(tau[0] > 0.0)

    # Also run examples/03_isaaclab_integration.py subprocess end-to-end
    ex_script = Path(__file__).resolve().parents[1] / "examples" / "03_isaaclab_integration.py"
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{old_pp}" if old_pp else src_dir
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    out = subprocess.check_output(
        [sys.executable, str(ex_script)],
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert "平均驱动力矩=-" not in out

    if il_act.HAS_TORCH:
        import torch

        cfg.joints["right_index_MCP_joint"].res_cap_nm = 0.04
        cfg.joints["right_index_MCP_joint"].res_weights = (0.35, -0.20, 0.15, 0.10, -0.18, 0.12, 0.25, -0.15)
        cfg.joints["right_thumb_CMP_joint"].res_cap_nm = 0.04
        cfg.joints["right_thumb_CMP_joint"].res_weights = (0.30, -0.15, 0.10, 0.08, -0.12, 0.0, 0.20, -0.10)
        cfg_p = cfg.save(tmp_path / "res_test.json")

        core_np = Revo3UnifiedBatchedActuatorCore(cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=2, use_residual_head=True)
        act_cfg_on = il_act.Revo3UnifiedIsaacLabActuatorCfg(
            unified_json=str(cfg_p), kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, use_residual_head=True, effort_limit=10.0
        )
        act_cfg_off = il_act.Revo3UnifiedIsaacLabActuatorCfg(
            unified_json=str(cfg_p), kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, use_residual_head=False, effort_limit=10.0
        )
        act_on = il_act.Revo3UnifiedIsaacLabActuator(act_cfg_on, joint_names=cfg.joint_names, num_envs=2, device="cpu")
        act_off = il_act.Revo3UnifiedIsaacLabActuator(act_cfg_off, joint_names=cfg.joint_names, num_envs=2, device="cpu")

        q_np = np.full((2, DOF), 0.15, dtype=np.float64)
        dq_np = np.full((2, DOF), -0.4, dtype=np.float64)
        qd_np = np.full((2, DOF), 0.45, dtype=np.float64)
        dqd_np = np.full((2, DOF), 0.2, dtype=np.float64)
        q_t = torch.tensor(q_np, dtype=torch.float32)
        dq_t = torch.tensor(dq_np, dtype=torch.float32)
        cmd_t = il_act.ArticulationActions(
            joint_positions=torch.tensor(qd_np, dtype=torch.float32),
            joint_velocities=torch.tensor(dqd_np, dtype=torch.float32),
        )

        tau_np = None
        res_on = None
        res_off = None
        for _ in range(16):
            tau_np = core_np.step(qd_np, dqd_np, q_np, dq_np)
            res_on = act_on.compute(cmd_t, q_t, dq_t).joint_efforts.numpy()
            res_off = act_off.compute(cmd_t, q_t, dq_t).joint_efforts.numpy()
        assert np.max(np.abs(tau_np - res_on)) < 2e-5
        assert np.max(np.abs(res_on - res_off)) > 1e-3


def test_native_xml_velocity_feedforward_tendon_mode_and_none_current(tmp_path: Path):
    cfg = UnifiedConfig.load(default_pretrained_json())
    q_cmd = np.full((5, DOF), 0.2, dtype=np.float64)
    dq_cmd = np.full((5, DOF), 1.5, dtype=np.float64)
    u_ff = joint_ctrl_to_xml_ctrl(q_cmd, cfg, dq_cmd=dq_cmd, kp_cmd=2.0, kd_cmd=0.2)
    u_pos = joint_ctrl_to_xml_ctrl(q_cmd, cfg)
    j0 = 0
    p0 = cfg.joints[cfg.joint_names[j0]]
    ratio = (p0.c_d_a_per_unit_rads * p0.vel_mult * 0.2) / (p0.c_p_a_per_unit_rad * 2.0)
    assert np.allclose(u_ff[:, j0] - u_pos[:, j0], ratio * 1.5)

    # Evaluate tendon-mode XML on a synthetic segment with velocity feedforward and verify current_rmse_ma is None
    xml_t = export_mujoco_xml(cfg, tmp_path / "tendon_eval.xml", thumb_ctrl_space="tendon", use_distilled=False)
    ts = np.arange(40, dtype=np.float64) * 0.02
    q_m = np.zeros((40, DOF), dtype=np.float64)
    seg = {
        "seg0": {
            "name": "seg0",
            "finger": "thumb",
            "split": "validation",
            "hz": 50.0,
            "active_joints": list(THUMB_DIFF_PAIR),
            "t_cmd": ts,
            "q_cmd": q_m,
            "dq_cmd": np.zeros_like(q_m),
            "kp_cmd": np.full_like(q_m, 2.0),
            "kd_cmd": np.full_like(q_m, 0.2),
            "t_state": ts,
            "q_meas": q_m,
            "dq_meas": np.zeros_like(q_m),
            "effort_a": np.zeros_like(q_m),
        }
    }
    ev = evaluate_native_xml_on_segments(xml_t, cfg, seg, dt=0.002)
    assert ev["seg0"]["current_rmse_ma"] is None
    assert ev["seg0"]["current_r2"] is None
    summary = summarize_split_metrics(ev, ["seg0"])
    assert summary["current_rmse_ma"] is None and summary["current_r2"] is None


def test_mixed_npz_and_manifest_thumb_retention_serial_extraction_and_cli_eval(tmp_path: Path):
    cap_dir = tmp_path / "live_captures_BCUTR2291" / "planT_kp2_kd0p2"
    cap_dir.mkdir(parents=True)
    n = 60
    t_ns = 1_000_000_000 + np.arange(n, dtype=np.int64) * 20_000_000
    q = np.zeros((n, DOF), dtype=np.float64)
    q[:, 19] = 0.25 * np.sin(np.linspace(0.0, 2.0 * np.pi, n))
    qd = np.gradient(q, 0.02, axis=0)
    np.savez_compressed(
        cap_dir / "feedback.npz",
        state_host_ns=t_ns,
        command_sent=np.ones(n, dtype=bool),
        send_return_ns=t_ns + 1_500_000,
        q=q,
        qd=qd,
        effort=0.15 * q,
        q_cmd=q,
        qd_cmd=qd,
        kp=np.full((n, DOF), 2.0),
        kd=np.full((n, DOF), 0.2),
        split=np.array(["fit"] * 35 + ["validation"] * 25, dtype="<U12"),
        stage=np.full(n, "chirp", dtype="<U12"),
    )
    (cap_dir / "source.json").write_text(
        json.dumps({"device": {"serial": "BCUTR2291J2600001", "side": "right"}}), encoding="utf-8"
    )
    mroot = cap_dir.parent
    (mroot / "manifest.json").write_text(
        json.dumps({
            "format": "revo3-unified-dataset-v1",
            "mode": "quick",
            "captures": [{"id": "planT_kp2_kd0p2", "plan": "planT", "kp": 2.0, "kd": 0.2, "gain_role": "train", "path": "planT_kp2_kd0p2"}],
        }),
        encoding="utf-8",
    )

    assert extract_manifest_serial(mroot) == "BCUTR2291J2600001"
    fit_f, all_segs, _ = load_combined_datasets([default_dataset_path(), mroot])
    thumb_segs = fit_f["thumb"]
    # Both bundled NPZ thumb segments AND manifest planT must be retained by _seg_has_joint!
    kept_diff = [s for s in thumb_segs if _seg_has_joint(s, THUMB_DIFF_PAIR[0], "planT")]
    assert any(s.get("plan") == "planT" for s in kept_diff)
    assert any(s["name"].startswith("thumb_") for s in kept_diff)
    assert len(kept_diff) == len(thumb_segs)

    # CLI eval on manifest directory must succeed (previously crashed with BadZipFile on load_npz_dataset)
    assert cli_main(["eval", "--dataset", str(mroot), "--dts", "0.002", "--compare-native-xml"]) == 0


def test_single_finger_pruned_submodel_machine_precision_parity_all_fingers():
    from revo3_unified import FINGER_JOINTS, FINGER_ORDER

    cfg = UnifiedConfig.load(default_pretrained_json())
    m_full = compile_revo3_model(dt=0.002)
    idx_full = build_model_index(m_full, cfg.joint_names)
    vm_full = UnifiedRevo3Model.from_config(cfg)
    name_to_i = {n: i for i, n in enumerate(cfg.joint_names)}

    ct = np.arange(45, dtype=np.float64) * 0.02
    qt = 0.25 * np.sin(2.0 * np.pi * 1.4 * ct)[:, None] * np.ones((1, DOF))
    vt = 0.25 * 2.0 * np.pi * 1.4 * np.cos(2.0 * np.pi * 1.4 * ct)[:, None] * np.ones((1, DOF))
    q0 = np.zeros(DOF, dtype=np.float64)

    for fg in FINGER_ORDER:
        sub_j = list(FINGER_JOINTS[fg])
        cols = [name_to_i[jn] for jn in sub_j]
        m_sub = compile_revo3_model(dt=0.002, keep_joints=sub_j)
        assert m_sub.nv == len(sub_j)
        idx_sub = build_model_index(m_sub, sub_j)
        vm_sub = UnifiedRevo3Model(sub_j, {jn: cfg.joints[jn] for jn in sub_j}, thumb_differential=cfg.thumb_differential)
        qf, dqf, if_ = vm_full.rollout_mujoco(m_full, idx_full, ct, qt, vt, 2.0, 0.2, ct, q0, active_joint_ids=cols)
        qs, dqs, is_ = vm_sub.rollout_mujoco(m_sub, idx_sub, ct, qt[:, cols], vt[:, cols], 2.0, 0.2, ct, q0[cols], active_joint_ids=list(range(len(sub_j))))
        assert np.max(np.abs(qf[:, cols] - qs)) < 1.5e-14
        assert np.max(np.abs(dqf[:, cols] - dqs)) < 1e-11
        assert np.max(np.abs(if_[:, cols] - is_)) < 1.5e-14


def test_gui_estop_fails_when_sdk_unavailable_and_torch_only_import_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import importlib
    import threading
    import urllib.request
    from revo3_unified.gui_server import create_gui_server

    monkeypatch.setattr("revo3_unified.gui_server._sdk_available", lambda: (False, "missing"))
    server, _ = create_gui_server(host="127.0.0.1", port=0, work_root=tmp_path)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/estop",
            data=json.dumps({"hardware": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["ok"] is False
        assert payload["hardware"]["software_stop_enabled"] is False
    finally:
        server.shutdown()
        server.server_close()

    # Simulate PyTorch installed WITHOUT Isaac Lab and verify Revo3UnifiedIsaacLabActuatorCfg imports & instantiates cleanly
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.long = "long"
    fake_torch.bool = "bool"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "isaaclab", raising=False)
    reloaded = importlib.reload(il_act)
    try:
        assert reloaded.HAS_TORCH is True and reloaded.HAS_ISAACLAB is False
        cfg_inst = reloaded.Revo3UnifiedIsaacLabActuatorCfg(unified_json=str(default_pretrained_json()))
        assert cfg_inst.stiffness == 0.0 and cfg_inst.damping == 0.0
    finally:
        monkeypatch.undo()
        importlib.reload(il_act)


@pytest.mark.skipif(
    not Path("/home/brainco/revo3-sysid/captures/revo3_full_20261124_031225/manifest.json").is_file(),
    reason="Legacy 21-capture hardware campaign not present on this machine",
)
def test_legacy_21capture_36_validation_segments_zero_divergence():
    cfg = UnifiedConfig.load(default_pretrained_json())
    _, val_f, _ = load_manifest_dataset("/home/brainco/revo3-sysid/captures/revo3_full_20261124_031225")
    va_segs = {s["name"]: s for sl in val_f.values() for s in sl}
    assert len(va_segs) == 36
    for dt_v in (0.001, 0.002, 0.0125):
        ev = evaluate_config_on_segments(cfg, va_segs, dt=dt_v)
        summary = summarize_split_metrics(ev, list(va_segs.keys()))
        assert summary.get("diverged_segments", 0) == 0
        assert math.isfinite(summary["rmse_deg"])


def test_v134_firmware_min_015_gate_and_modern_mit_switch(monkeypatch: pytest.MonkeyPatch):
    assert MIN_FIRMWARE_VERSION == (0, 1, 5)
    assert MIN_FIRMWARE_VERSION_STR == "0.1.5"

    # 1. SemVer / embedded firmware string parsing & >= 0.1.5 boundary checks
    for bad_fw in (None, "", "   ", "unknown", "0.0.9", "0.1.0", "0.1.4", "v0.1.4", "0.1.4.9", "0.1.5-rc1", "0.1.5-beta"):
        assert not is_firmware_supported(bad_fw), f"Expected {bad_fw!r} to be rejected"
        assert not is_firmware_015(bad_fw)
        with pytest.raises(RuntimeError, match="0.1.5"):
            validate_firmware_version(bad_fw)

    for ok_015 in ("0.1.5", "v0.1.5", "V0.1.5", "0.1.5.0", "0.1.5+20261215"):
        assert is_firmware_supported(ok_015), f"Expected {ok_015!r} to be accepted"
        assert is_firmware_015(ok_015)
        assert parse_firmware_version(ok_015) == (0, 1, 5, 0)

    for ok_newer in ("0.1.5.1", "0.1.6", "v0.1.6", "0.1.6-rc1", "0.2.0", "0.2.1", "1.0.0"):
        assert is_firmware_supported(ok_newer), f"Expected {ok_newer!r} to be accepted"
        assert not is_firmware_015(ok_newer)

    # 2. Old firmware (< 0.1.5) is flagged in discover() and strictly blocked on connect/status/recover/controller,
    #    while emergency hardware E-STOP remains unconditionally operational!
    for old_fw in ("0.1.4", None):
        counts_old = _install_mock_sdk(monkeypatch, firmware=old_fw, product_code="UT2")
        found = asyncio.run(discover(port="/dev/mockUSB0", slave_id=127))
        assert len(found) == 1
        assert found[0]["firmware_supported"] is False
        assert found[0]["min_firmware"] == "0.1.5"

        dev_bad = Revo3Device(port="/dev/mockUSB0", slave_id=127, legacy_mit="auto")
        with pytest.raises(RuntimeError, match=">= 0.1.5"):
            asyncio.run(dev_bad.connect())
        assert dev_bad.hand is None and dev_bad.manager is None and dev_bad._lock_fh is None
        assert counts_old["close"] >= 1

        with pytest.raises(RuntimeError, match=">= 0.1.5"):
            asyncio.run(_do_status("/dev/mockUSB0", 127, None))
        with pytest.raises(RuntimeError, match=">= 0.1.5"):
            asyncio.run(_do_recover("/dev/mockUSB0", 127, None))

        ctrl_bad = Revo3Controller(port="/dev/mockUSB0", mode="impedance")
        with pytest.raises(RuntimeError, match=">= 0.1.5"):
            asyncio.run(ctrl_bad.start())

        # Emergency E-STOP must NEVER refuse to stop a motor even on degraded/old firmware
        es_res = asyncio.run(_do_estop("/dev/mockUSB0", 127, None))
        assert es_res["ok"] is True and es_res["software_stop_enabled"] is True

    # 3. Firmware == 0.1.5 supports both impedance/torque (legacy_mit=True) and position (legacy_mit=False) under 'auto'
    _install_mock_sdk(monkeypatch, firmware="v0.1.5", product_code="UT2")
    dev_015 = Revo3Device(port="/dev/mockUSB0", legacy_mit="auto")
    info_015 = asyncio.run(dev_015.connect())
    assert info_015["firmware_supported"] is True
    assert dev_015.legacy_mit is True
    asyncio.run(dev_015.arm("position"))
    assert dev_015.legacy_mit is False
    asyncio.run(dev_015.close())

    # 4. Firmware > 0.1.5 (e.g. 0.1.6 / 0.2.1) auto-switches whole-hand register 900 from Position -> Mit on arm(),
    #    and still raises during check_health() if mode is externally altered mid-servo!
    counts_new = _install_mock_sdk(monkeypatch, firmware="0.1.6", product_code="UT2", initial_control_mode="Position")
    found_new = asyncio.run(discover(port="/dev/mockUSB0", slave_id=127))
    assert found_new[0]["firmware_supported"] is True

    dev_new = Revo3Device(port="/dev/mockUSB0", legacy_mit="auto")
    asyncio.run(dev_new.connect())
    assert dev_new.legacy_mit is False
    kp_arr = np.full(DOF, 2.0)
    kd_arr = np.full(DOF, 0.2)
    asyncio.run(dev_new.arm("impedance", kp=kp_arr, kd=kd_arr))
    assert counts_new["set_control_mode"] == ["Mit"]
    assert counts_new["control_mode"] == "Mit"

    # External drift to Damping during active Servo must be caught by check_health() without writing register 900
    counts_new["control_mode"] = "Damping"
    with pytest.raises(RuntimeError, match="select Mit"):
        asyncio.run(dev_new.check_health(include_config=True))
    assert counts_new["set_control_mode"] == ["Mit"]
    asyncio.run(dev_new.close())

