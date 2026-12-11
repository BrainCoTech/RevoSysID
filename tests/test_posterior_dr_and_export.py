"""Tests for Laplace PosteriorDR, batched Isaac Lab SI actuator core, and standalone asset export."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np

from revo3_unified import (
    DOF,
    FINGER_ORDER,
    Revo3UnifiedBatchedActuatorCore,
    UnifiedConfig,
    UnifiedPosteriorDR,
    default_dataset_path,
    default_pretrained_json,
    evaluate_native_xml_on_segments,
    export_all_assets,
    export_mujoco_xml,
    joint_ctrl_to_xml_ctrl,
)
from revo3_unified.data import ensure_disjoint_holdout_splits, load_npz_dataset, summarize_split_metrics


def test_laplace_posterior_dr_sampling():
    dr = UnifiedPosteriorDR.from_json(default_pretrained_json())
    s = dr.sample_envs(num_envs=64, sigma_scale=1.0, seed=123)
    for k in ("stiffness", "damping", "armature", "frictionloss", "effort_limit", "jnt_stiffness", "delay_ms"):
        assert s[k].shape == (64, DOF)
        assert np.all(np.isfinite(s[k]))
        assert np.all(s[k] > 0.0)
    assert float(np.std(s["stiffness"])) > 0.01
    assert float(np.std(s["delay_ms"])) > 0.2
    assert float(np.min(s["delay_ms"])) >= 8.0 and float(np.max(s["delay_ms"])) <= 52.0


def test_batched_si_actuator_core_reset_prefill_and_passive_spring():
    cfg = UnifiedConfig.load(default_pretrained_json())
    cfg.joints["right_index_MCP_joint"].k_elast_nm_per_rad = 0.15
    cfg.joints["right_index_MCP_joint"].q_rest_rad = 0.0
    cfg.joints["right_index_MCP_joint"].i_bias_a = 0.0
    cfg.joints["right_index_MCP_joint"].res_weights = (0.0,) * 8

    core_sp = Revo3UnifiedBatchedActuatorCore(
        cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=4, include_passive_spring=True
    )
    core_no = Revo3UnifiedBatchedActuatorCore(
        cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=4, include_passive_spring=False
    )

    # 1. Verify reset prefill: holding q_des == q_meas == 0.5 rad from step 0 produces zero PD jump!
    q_hold = np.full((4, DOF), 0.5, dtype=np.float64)
    z = np.zeros((4, DOF), dtype=np.float64)
    j_mcp = cfg.joint_names.index("right_index_MCP_joint")
    tau_no_0 = core_no.step(q_hold, z, q_hold, z)
    assert abs(float(tau_no_0[0, j_mcp])) < 1e-9

    # 2. Verify passive silicone-skin restoring spring contributes -k_elast * (q - q_rest) = -0.075 N*m
    tau_sp_0 = core_sp.step(q_hold, z, q_hold, z)
    assert abs(float(tau_sp_0[0, j_mcp] - tau_no_0[0, j_mcp]) + 0.075) < 1e-9

    # 3. Positive step command produces positive restoring torque after transport delay
    q_des = np.full((4, DOF), 0.4, dtype=np.float64)
    core_sp.reset()
    for _ in range(25):
        tau = core_sp.step(q_des, z, z, z)
    assert tau.shape == (4, DOF)
    assert np.all(np.isfinite(tau))
    assert float(np.mean(tau[:, 1])) > 0.05

    core_sp.reset(env_ids=np.array([0, 2]))
    assert np.all(core_sp.i_act[0] == 0.0)
    assert np.any(core_sp.i_act[1] != 0.0)


def test_standalone_mujoco_and_isaaclab_export_and_1to1_ctrl_alignment(tmp_path: Path):
    cfg = UnifiedConfig.load(default_pretrained_json())
    out = tmp_path / "standalone_revo3_bundle"
    exported = export_all_assets(cfg, out, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, standalone=True)

    # 1. Standalone MuJoCo XML compiles cleanly with 2 thumb differential tendons + 1:1 joint-ordered actuators!
    xml_p = exported["mujoco_xml"]
    assert xml_p.is_file()
    m = mujoco.MjModel.from_xml_path(str(xml_p))
    assert m.njnt == DOF
    assert m.nu == DOF
    assert m.ntendon == 2
    assert int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)

    act_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    assert act_names == [f"{jn}_actuator" for jn in cfg.joint_names]

    # Passing joint angles directly into data.ctrl[:] converges every single joint (including thumb CMP/CMR) accurately!
    d = mujoco.MjData(m)
    m.opt.gravity[:] = 0.0
    q_target = np.zeros(DOF, dtype=np.float64)
    q_target[cfg.joint_names.index("right_thumb_CMP_joint")] = 0.65
    q_target[cfg.joint_names.index("right_thumb_CMR_joint")] = 0.25
    q_target[cfg.joint_names.index("right_index_PIP_joint")] = 0.50
    d.ctrl[:] = q_target
    for _ in range(300):
        mujoco.mj_step(m, d)
    q_steady = np.array([d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]] for jn in cfg.joint_names])
    assert float(np.max(np.abs(q_steady - q_target))) < 0.05

    # Tendon control mode also keeps indices 6..20 unshifted and matches via joint_ctrl_to_xml_ctrl
    xml_tendon = export_mujoco_xml(cfg, tmp_path / "tendon_mode.xml", thumb_ctrl_space="tendon")
    mt = mujoco.MjModel.from_xml_path(str(xml_tendon))
    act_t = [mujoco.mj_id2name(mt, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(mt.nu)]
    assert act_t[4:6] == ["act_thumb_diff_0", "act_thumb_diff_1"]
    assert act_t[6] == "right_thumb_MCP_joint_actuator"
    dt_data = mujoco.MjData(mt)
    mt.opt.gravity[:] = 0.0
    dt_data.ctrl[:] = joint_ctrl_to_xml_ctrl(q_target, cfg, thumb_ctrl_space="tendon")
    for _ in range(300):
        mujoco.mj_step(mt, dt_data)
    qt_steady = np.array([dt_data.qpos[mt.jnt_qposadr[mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, jn)]] for jn in cfg.joint_names])
    assert float(np.max(np.abs(qt_steady - q_target))) < 0.05

    # 2. Standalone OpenUSD sublayer + passive spring attributes + limits exist
    usda_p = exported["isaaclab_usda"]
    assert (out / "revo3_right.usd").is_file()
    usda_txt = usda_p.read_text(encoding="utf-8")
    assert "@./revo3_right.usd@" in usda_txt
    assert "physxJoint:armature" in usda_txt
    assert "revo3:passiveSpringStiffnessNmPerRad" in usda_txt
    assert "physics:lowerLimit" in usda_txt

    # 3. True SI Isaac Lab JSON and generated ArticulationCfg module (including greybox cfg) load cleanly
    si_params = json.loads(exported["isaaclab_params_json"].read_text(encoding="utf-8"))
    assert si_params["units"].startswith("SI")
    assert len(si_params["stiffness_nm_per_rad"]) == DOF

    spec = importlib.util.spec_from_file_location("isaaclab_revo3_cfg_test", exported["isaaclab_cfg_py"])
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    stiff, damp = mod._si_gains(2.0, 0.2)
    assert len(stiff) == DOF and len(damp) == DOF
    assert hasattr(mod, "make_revo3_unified_greybox_cfg")
    assert len(si_params["load_friction_mu"]) == DOF
    assert len(si_params["passive_spring_quad_nm_per_rad2"]) == DOF


def test_batched_si_actuator_core_load_friction_and_nonlinear_skin():
    cfg = UnifiedConfig.load(default_pretrained_json())
    p = cfg.joints["right_index_MCP_joint"]
    p.k_elast_nm_per_rad = 0.0
    p.q_rest_rad = 0.0
    p.k_elast_quad_nm_per_rad2 = 0.20
    p.q_knee_rad = 0.50
    p.mu_load = 0.15
    p.i_bias_a = 0.0
    p.res_weights = (0.0,) * 8
    j_mcp = cfg.joint_names.index("right_index_MCP_joint")

    core = Revo3UnifiedBatchedActuatorCore(cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=2, include_passive_spring=True)
    # At q_hold = 1.0 rad (> q_knee = 0.50 rad) with zero PD error, nonlinear skin adds -0.20 * (1.0 - 0.5)^2 = -0.05 N*m
    q_hold = np.full((2, DOF), 1.0, dtype=np.float64)
    z = np.zeros((2, DOF), dtype=np.float64)
    tau0 = core.step(q_hold, z, q_hold, z)
    assert abs(float(tau0[0, j_mcp]) + 0.05) < 1e-9

    # Under positive motor motion and positive step torque, mu_load > 0 opposes velocity and reduces net drive torque
    cfg_no_load = UnifiedConfig.from_dict(cfg.to_dict())
    cfg_no_load.joints["right_index_MCP_joint"].mu_load = 0.0
    core_nl = Revo3UnifiedBatchedActuatorCore(cfg_no_load, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=2, include_passive_spring=True)
    core.reset()
    core_nl.reset()
    q_des = np.full((2, DOF), 0.8, dtype=np.float64)
    dq_pos = np.full((2, DOF), 1.5, dtype=np.float64)
    for _ in range(25):
        t_with = core.step(q_des, z, z, dq_pos)
        t_without = core_nl.step(q_des, z, z, dq_pos)
    assert float(t_with[0, j_mcp]) < float(t_without[0, j_mcp]) - 1e-3


def test_native_xml_evaluation_accuracy_on_real_holdout():
    cfg = UnifiedConfig.load(default_pretrained_json())
    _, raw = load_npz_dataset(default_dataset_path())
    segs = ensure_disjoint_holdout_splits(raw)
    ho_segs = {f"{f}_holdout": segs[f"{f}_holdout"] for f in FINGER_ORDER}
    ev_xml = evaluate_native_xml_on_segments(cfg, ho_segs, dt=0.002, use_distilled=False)
    ho = summarize_split_metrics(ev_xml, list(ho_segs.keys()))
    assert ho["rmse_deg"] < 1.10
