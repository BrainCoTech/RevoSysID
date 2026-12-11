"""Tests for native gcc -O3 C kernel parity, IMPLICITFAST coarse-dt stability, and 45-deg thumb differential."""
from __future__ import annotations

import numpy as np
import pytest

from revo3_unified import (
    DOF,
    UnifiedConfig,
    UnifiedJointParams,
    UnifiedRevo3Model,
    build_model_index,
    compile_revo3_model,
    default_dataset_path,
    default_pretrained_json,
    zoh_interval_average,
)
from revo3_unified.data import ensure_disjoint_holdout_splits, load_npz_dataset
from revo3_unified.fitter import fit_stage_a_electrical


def _make_test_command(n_cmd: int = 80, dt_cmd: float = 0.02):
    ct = np.arange(n_cmd, dtype=np.float64) * dt_cmd
    qt = np.zeros((n_cmd, DOF), dtype=np.float64)
    vt = np.zeros((n_cmd, DOF), dtype=np.float64)
    # Excite finger flexion + thumb CMP/CMR simultaneously
    qt[:, 1] = 0.45 * (1.0 - np.cos(2.0 * np.pi * 1.2 * ct))
    vt[:, 1] = 0.45 * 2.0 * np.pi * 1.2 * np.sin(2.0 * np.pi * 1.2 * ct)
    qt[:, 4] = 0.55 * (1.0 - np.cos(2.0 * np.pi * 0.9 * ct))  # thumb CMP
    vt[:, 4] = 0.55 * 2.0 * np.pi * 0.9 * np.sin(2.0 * np.pi * 0.9 * ct)
    qt[:, 5] = 0.35 * np.sin(2.0 * np.pi * 1.1 * ct)          # thumb CMR
    vt[:, 5] = 0.35 * 2.0 * np.pi * 1.1 * np.cos(2.0 * np.pi * 1.1 * ct)
    return ct, qt, vt


def test_c_kernel_matches_python_reference():
    cfg = UnifiedConfig.load(default_pretrained_json())
    # Activate residual weights + v3 load-dependent friction + nonlinear skin folding on finger & thumb differential
    p_mid = cfg.joints["right_index_MCP_joint"]
    p_mid.mu_load = 0.14
    p_mid.k_elast_quad_nm_per_rad2 = 0.12
    p_mid.q_knee_rad = 0.25
    p_mid.res_weights = (0.12, -0.08, 0.05, 0.04, -0.06, 0.09, 0.03, -0.05)

    for jn in ("right_thumb_CMP_joint", "right_thumb_CMR_joint"):
        pt = cfg.joints[jn]
        pt.mu_load = 0.11
        pt.k_elast_quad_nm_per_rad2 = 0.09
        pt.q_knee_rad = 0.20
    cfg.joints["right_thumb_CMP_joint"].res_weights = (0.10, -0.05, 0.04, 0.02, -0.03, 0.0, 0.06, -0.04)

    vm = UnifiedRevo3Model.from_config(cfg)
    model = compile_revo3_model(dt=0.002)
    idx_map = build_model_index(model, cfg.joint_names)
    ct, qt, vt = _make_test_command()

    q_c, dq_c, i_c = vm.rollout_mujoco(model, idx_map, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF), backend="c")
    q_py, dq_py, i_py = vm.rollout_mujoco(model, idx_map, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF), backend="python")

    assert np.max(np.abs(q_c - q_py)) < 1e-12
    assert np.max(np.abs(dq_c - dq_py)) < 1e-10
    assert np.max(np.abs(i_c - i_py)) < 1e-12


def test_c_pthread_batch_rollout_exact_parity():
    cfg = UnifiedConfig.load(default_pretrained_json())
    vm = UnifiedRevo3Model.from_config(cfg)
    model = compile_revo3_model(dt=0.002)
    idx_map = build_model_index(model, cfg.joint_names)
    ct, qt, vt = _make_test_command(n_cmd=50)
    seg = {
        "t_cmd": ct,
        "q_cmd": qt,
        "dq_cmd": vt,
        "kp_cmd": 2.0,
        "kd_cmd": 0.2,
        "t_state": ct,
        "q_meas": np.zeros((len(ct), DOF), dtype=np.float64),
    }
    dq_init = np.zeros(DOF, dtype=np.float64)
    act_ids = [1, 4, 5]

    # Build 12 distinct candidate models (testing both shared_delay and residual head)
    for shared_delay, use_res in ((True, False), (False, True)):
        cand_models = []
        for b in range(12):
            cfg_b = UnifiedConfig.from_dict(cfg.to_dict())
            p1 = cfg_b.joints["right_index_MCP_joint"]
            p1.k_t_nm_per_a *= 0.90 + 0.02 * b
            p1.mu_load = 0.02 * (b % 5)
            p1.k_elast_quad_nm_per_rad2 = 0.03 * (b % 4)
            p1.q_knee_rad = 0.30
            if not shared_delay:
                p1.delay_ms = 16.0 + 1.5 * b
            cand_models.append(UnifiedRevo3Model.from_config(cfg_b))

        res_batch = UnifiedRevo3Model.rollout_batch_segments(
            cand_models, model, idx_map, [seg], [dq_init],
            active_joint_ids=act_ids, use_residual_head=use_res, n_threads=4, shared_delay=shared_delay,
        )
        assert len(res_batch) == 12
        for b in (0, 5, 11):
            q_ref, dq_ref, i_ref = cand_models[b].rollout_mujoco(
                model, idx_map, ct, qt, vt, 2.0, 0.2, ct, seg["q_meas"][0],
                dq_init=dq_init, use_residual_head=use_res, active_joint_ids=act_ids, backend="c",
            )
            q_b, dq_b, i_b = res_batch[b][0]
            assert np.max(np.abs(q_b - q_ref[:, act_ids])) < 1e-13
            assert np.max(np.abs(dq_b - dq_ref[:, act_ids])) < 1e-11
            assert np.max(np.abs(i_b - i_ref[:, act_ids])) < 1e-13


@pytest.mark.parametrize("dt", [0.001, 0.002, 0.005, 0.0125])
def test_implicitfast_stability_across_timesteps_and_high_gain(dt: float):
    cfg = UnifiedConfig.load(default_pretrained_json())
    vm = UnifiedRevo3Model.from_config(cfg)
    model = compile_revo3_model(dt=dt)
    idx_map = build_model_index(model, cfg.joint_names)
    ct, qt, vt = _make_test_command(n_cmd=60)

    q_s, dq_s, i_s = vm.rollout_mujoco(model, idx_map, ct, qt, vt, kp_cmd=4.0, kd_cmd=0.36, t_state=ct, q_init=np.zeros(DOF))
    assert np.all(np.isfinite(q_s))
    assert np.all(np.isfinite(dq_s))
    assert np.all(np.isfinite(i_s))
    assert np.max(np.abs(q_s)) < 2.5


def test_thumb_45deg_differential_symmetric_motor_physics():
    cfg = UnifiedConfig.load(default_pretrained_json())
    p_cmp = cfg.joints["right_thumb_CMP_joint"]
    p_cmr = cfg.joints["right_thumb_CMR_joint"]
    # Symmetric physical motors must share K_t, armature, c_p, c_d, and delay
    assert p_cmp.k_t_nm_per_a == pytest.approx(p_cmr.k_t_nm_per_a, rel=1e-4)
    assert p_cmp.armature == pytest.approx(p_cmr.armature, rel=1e-4)
    assert p_cmp.delay_ms == pytest.approx(p_cmr.delay_ms, abs=1e-3)
    # Physical SI motor-family K_t sanity check across all 21 joints
    kts = [cfg.joints[jn].k_t_nm_per_a for jn in cfg.joint_names]
    assert min(kts) >= 0.85 and max(kts) <= 1.45
    # Realistic winding thermal time constant (>= 0.3s, not 35ms) on new UnifiedJointParams
    assert UnifiedJointParams().tau_i2t_s >= 0.30


def test_zoh_interval_average_impulse_invariance_and_delay_gradient():
    tc = np.array([0.0, 0.05, 0.10, 0.15, 0.20], dtype=np.float64)
    vals = np.array([0.0, 0.8, 0.3, 1.0, 0.2], dtype=np.float64)
    delay = 0.0273

    impulses = []
    for dt in (0.001, 0.002, 0.005, 0.0125):
        n_steps = int(round(0.25 / dt))
        t_start = np.arange(n_steps, dtype=np.float64) * dt - delay
        u_avg = zoh_interval_average(tc, vals, t_start, dt, pre_val=0.0)
        impulses.append(float(np.sum(u_avg) * dt))
    # Telescoping integral guarantees identical total impulse across all timesteps!
    assert max(impulses) - min(impulses) < 1e-13

    # Verify non-zero smooth gradient wrt delay when command edge falls inside a substep
    dt = 0.002
    t_s = np.arange(120, dtype=np.float64) * dt
    u1 = zoh_interval_average(tc, vals, t_s - 0.0270, dt, 0.0)
    u2 = zoh_interval_average(tc, vals, t_s - 0.0276, dt, 0.0)
    assert float(np.linalg.norm(u2 - u1)) > 1e-3


def test_stage_a_motor_space_thumb_symmetry():
    _, raw = load_npz_dataset(default_dataset_path())
    segs = ensure_disjoint_holdout_splits(raw)
    cfg0 = UnifiedConfig.load(default_pretrained_json())
    fit_thumb = {"thumb": [segs["thumb_chirp_multisine"], segs["thumb_steps_saturation"]]}
    er = fit_stage_a_electrical(cfg0.joint_names, fit_thumb, thumb_differential=True)
    e_cmp, e_cmr = er["right_thumb_CMP_joint"], er["right_thumb_CMR_joint"]
    for k in ("d_cmd_elec_ms", "current_obs_lead_ms", "tau_elec_s", "c_p_a_per_unit_rad", "c_d_a_per_unit_rads", "k_emf_a_per_rads"):
        assert e_cmp[k] == pytest.approx(e_cmr[k], rel=1e-6)
