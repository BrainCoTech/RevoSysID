"""3-Stage Next-Gen Hybrid System Identification Fitter & Evaluator for `revo3-unified-sysid`.

Pipeline:
  - Stage A: Decoupled dual-phase electrical loop (`CMA-ES + Powell` with smooth pseudo-Huber
             current likelihood, Back-EMF, and 45-deg motor-space symmetric thumb saturation).
  - Stage B1: Unit-consistent SI `mj_inverse` mechanical seed anchored by motor-family K_t prior.
  - Stage B2-a: Multi-threaded C `pthread` batch-parallel serial-chain CMA-ES + 1D global delay
                profile scan + Powell (`19D` standard joint + `21D` symmetric 45-deg thumb diff,
                including load-dependent gear friction `mu_load` & flexion silicone hardening `k_quad`).
  - Stage B2-b: Segment-balanced coupled whole-finger C-batch-Jacobian TRF Gauss-Newton
                + analytical Laplace Hessian `(J^T J / s^2 + reg)^-1` Cholesky PosteriorDR.
  - Stage C: Validation-gated Gauss-Newton bounded Lipschitz residual head.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import mujoco
import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize

from ._c_kernel import get_unified_c_lib
from .cma import run_cmaes
from .constants import (
    DEFAULT_GRAVITY,
    FINGER_JOINTS,
    FINGER_ORDER,
    HW_LIMITS_DEG,
    POLICY_JOINT_NAMES,
    T_DIFF_45,
    THUMB_DIFF_PAIR,
    motor_family_kt_prior,
)
from .data import (
    ensure_disjoint_holdout_splits,
    extract_manifest_serial,
    is_bundled_npz_dataset,
    load_combined_datasets,
    load_manifest_dataset,
    load_npz_dataset,
    summarize_split_metrics,
)
from .dynamics import UnifiedConfig, UnifiedJointParams, UnifiedRevo3Model, zoh_interval_average
from .exporter import export_all_assets
from .model import build_model_index, compile_revo3_model

# Per-joint 19D bounds:
# [0:log_kt, 1:log_arm, 2:a1, 3:a2, 4:k_elast, 5:q_rest, 6:b_mech, 7:log_tcp, 8:log_tcn,
#  9:strib, 10:backlash, 11:k_hyst, 12:delay_ms, 13:log_cp_mult, 14:log_cd, 15:i_cont_ratio,
#  16:mu_load, 17:k_elast_quad, 18:q_knee_rad]
LO_1J = np.array([
    math.log(0.88), math.log(3.0e-4), -0.36, -0.24, 0.0, -0.35, 0.0,
    math.log(0.0005), math.log(0.0005), 0.0, 0.0, 0.0,
    10.5, math.log(0.70), math.log(0.06), 0.62,
    0.0, 0.0, 0.45,
], dtype=np.float64)

HI_1J = np.array([
    math.log(1.40), math.log(0.010), +0.36, +0.24, 0.28, +0.85, 0.012,
    math.log(0.14), math.log(0.14), 0.045, 0.030, 1.60,
    45.0, math.log(1.75), math.log(2.40), 1.00,
    0.15, 0.24, 1.25,
], dtype=np.float64)

# Symmetric 45-deg thumb differential 21D bounds:
# [0:log_kt, 1:log_arm, 2:b_mech, 3:delay_ms, 4:log_cp_mult, 5:log_cd, 6:i_cont_ratio,
#  7:log_tc0, 8:log_tc1, 9:strib, 10:backlash, 11:k_hyst,
#  12:ke0, 13:qr0, 14:ke1, 15:qr1, 16:ib0, 17:ib1,
#  18:mu_load, 19:k_quad0, 20:k_quad1]
LO_DIFF = np.array([
    math.log(0.88), math.log(3.0e-4), 0.0,
    10.5, math.log(0.72), math.log(0.06),
    0.62, math.log(0.0005), math.log(0.0005),
    0.0, 0.0, 0.0,
    0.0, -0.30, 0.0, -0.30, -0.08, -0.08,
    0.0, 0.0, 0.0,
], dtype=np.float64)

HI_DIFF = np.array([
    math.log(1.40), math.log(0.008), 0.012,
    44.0, math.log(1.75), math.log(2.40),
    1.00, math.log(0.14), math.log(0.14),
    0.045, 0.030, 1.60,
    0.26, +1.50, 0.26, +1.50, +0.08, +0.08,
    0.15, 0.24, 0.24,
], dtype=np.float64)

# Include delay_ms (index 12 in LO_1J, index 3 in LO_DIFF) — smooth gradient unlocked by zoh_interval_average,
# with z_cache in rollout_batch_segments caching ZOH across all unperturbed Jacobian columns!
COUP_IDX = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17], dtype=np.int32)
DIFF_GN_IDX = np.arange(21, dtype=np.int32)
POWELL_1J_IDX = np.array([0, 1, 4, 5, 6, 7, 12, 13, 14, 16, 17], dtype=np.int32)
POWELL_DIFF_IDX = np.array([0, 1, 2, 3, 4, 5, 7, 8, 12, 13, 14, 15, 18], dtype=np.int32)


def _pseudo_huber_vec(err: np.ndarray, delta: float = 0.20) -> np.ndarray:
    """C-infinity smooth pseudo-Huber residual mapping matching L2 near 0 and sqrt(|e|) on PWM spikes."""
    r = err / delta
    w = np.sqrt(2.0 * (np.sqrt(1.0 + r * r) - 1.0)) * delta
    return np.copysign(w, err)


def _pseudo_huber_rmse(err: np.ndarray, delta: float = 0.20) -> float:
    """Root-mean-square pseudo-Huber loss in original physical units."""
    r = err / delta
    mean_rho = float(np.mean(2.0 * (delta * delta) * (np.sqrt(1.0 + r * r) - 1.0)))
    return math.sqrt(max(mean_rho, 0.0))


def _iir1_filter(x: np.ndarray, alphas: np.ndarray, c_lib: ctypes.CDLL | None) -> np.ndarray:
    """Bit-identical 1st-order variable-dt electrical filter using compiled C loop when available."""
    n = len(x)
    if n <= 1:
        return x.copy()
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    a_c = np.ascontiguousarray(alphas, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    if c_lib is not None and hasattr(c_lib, "iir1_variable_dt_c"):
        p_d = ctypes.POINTER(ctypes.c_double)
        c_lib.iir1_variable_dt_c(
            x_c.ctypes.data_as(p_d),
            a_c.ctypes.data_as(p_d),
            ctypes.c_int(n),
            out.ctypes.data_as(p_d),
        )
        return out
    out[0] = x_c[0]
    pv = float(x_c[0])
    for s_i in range(1, n):
        pv += float(a_c[s_i - 1]) * (float(x_c[s_i]) - pv)
        out[s_i] = pv
    return out


def _seg_has_joint(seg: dict[str, Any], jn: str, fallback_plan: str | None = None) -> bool:
    """Check whether `jn` is actively excited in `seg` (compatible with both `.npz` and `manifest.json`)."""
    aj = seg.get("active_joints")
    if aj:
        return jn in aj
    if fallback_plan is not None and seg.get("plan") is not None:
        return seg.get("plan") == fallback_plan
    return True


def _fit_thumb_diff_stage_a_motor_space(
    segs: list[dict[str, Any]],
    i_cmp: int,
    i_cmr: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Fit shared symmetric electrical parameters of thumb CMP/CMR directly in 45-deg motor space `(+, -)`."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    plan_t = [s for s in segs if _seg_has_joint(s, THUMB_DIFF_PAIR[0], "planT")]
    use_segs = plan_t if plan_t else segs

    cache = []
    max_obs_i = 0.30
    for seg in use_segs:
        t_rel = seg["t_state"] - seg["t_state"][0]
        v = t_rel >= 0.20
        ts = seg["t_state"][v]
        if len(ts) < 20:
            continue
        q0, q1 = seg["q_meas"][v, i_cmp], seg["q_meas"][v, i_cmr]
        qp, qm = inv_s2 * (q0 + q1), inv_s2 * (q0 - q1)
        dqp, dqm = np.gradient(qp, ts), np.gradient(qm, ts)
        e0, e1 = seg["effort_a"][v, i_cmp], seg["effort_a"][v, i_cmr]
        ep, em = inv_s2 * (e0 + e1), inv_s2 * (e0 - e1)
        max_obs_i = max(max_obs_i, float(np.percentile(np.abs(ep), 99.95)), float(np.percentile(np.abs(em), 99.95)))

        tc = seg["t_cmd"]
        qcp = inv_s2 * (seg["q_cmd"][:, i_cmp] + seg["q_cmd"][:, i_cmr])
        qcm = inv_s2 * (seg["q_cmd"][:, i_cmp] - seg["q_cmd"][:, i_cmr])
        dqcp = inv_s2 * (seg["dq_cmd"][:, i_cmp] + seg["dq_cmd"][:, i_cmr])
        dqcm = inv_s2 * (seg["dq_cmd"][:, i_cmp] - seg["dq_cmd"][:, i_cmr])
        kpm = 0.5 * (seg["kp_cmd"][:, i_cmp] + seg["kp_cmd"][:, i_cmr])
        kdm = 0.5 * (seg["kd_cmd"][:, i_cmp] + seg["kd_cmd"][:, i_cmr])
        dts = np.maximum(np.diff(ts), 1e-5)
        cache.append((tc, qcp, qcm, dqcp, dqcm, kpm, kdm, ts, dts, qp, qm, dqp, dqm, ep, em))

    i_init = float(np.clip(1.12 * max_obs_i, 0.65, 2.20))
    is_async_20hz = float(use_segs[0].get("hz", 20.0)) < 35.0
    lead_grid = (8.0, 14.0) if is_async_20hz else (0.0, 6.0, 12.0, 16.0)
    c_lib = get_unified_c_lib(mujoco)
    best = None
    for lead_ms in lead_grid:
        lead_s = lead_ms * 1e-3
        lead_shifted = []
        for tc, qcp, qcm, dqcp, dqcm, kpm, kdm, ts, _, qp, qm, dqp, dqm, ep, em in cache:
            if lead_s > 1e-5:
                t_enc = np.clip(ts + lead_s, ts[0], ts[-1])
                qp_s, qm_s = np.interp(t_enc, ts, qp), np.interp(t_enc, ts, qm)
                dqp_s, dqm_s = np.interp(t_enc, ts, dqp), np.interp(t_enc, ts, dqm)
            else:
                qp_s, qm_s, dqp_s, dqm_s = qp, qm, dqp, dqm
            up = np.abs(ep) < max(0.35, 0.85 * max_obs_i)
            um = np.abs(em) < max(0.35, 0.85 * max_obs_i)
            if int(np.sum(up)) < 15:
                up = np.ones_like(ep, dtype=bool)
            if int(np.sum(um)) < 15:
                um = np.ones_like(em, dtype=bool)
            lead_shifted.append((tc, qcp, qcm, dqcp, dqcm, kpm, kdm, ts, qp_s, qm_s, dqp_s, dqm_s, ep, em, up, um))
        for d_cmd_ms in np.arange(4.0, 30.0, 2.0):
            d_cmd_s = float(d_cmd_ms) * 1e-3
            xs_l, ys_l = [], []
            for tc, qcp, qcm, dqcp, dqcm, kpm, kdm, ts, qp_s, qm_s, dqp_s, dqm_s, ep, em, up, um in lead_shifted:
                tl = ts - d_cmd_s
                idx = np.clip(np.searchsorted(tc, tl, side="right") - 1, 0, len(tc) - 1)
                bef = tl < tc[0]
                kpc_l, kdc_l = kpm[idx].copy(), kdm[idx].copy()
                qcp_l, qcm_l = qcp[idx].copy(), qcm[idx].copy()
                dqcp_l, dqcm_l = dqcp[idx].copy(), dqcm[idx].copy()
                if np.any(bef):
                    kpc_l[bef], kdc_l[bef] = kpm[0], kdm[0]
                    qcp_l[bef], qcm_l[bef] = qcp[0], qcm[0]
                    dqcp_l[bef], dqcm_l[bef] = 0.0, 0.0
                Xp = np.column_stack((np.ones(int(np.sum(up))), np.zeros(int(np.sum(up))), kpc_l[up] * (qcp_l[up] - qp_s[up]), kdc_l[up] * (dqcp_l[up] - dqp_s[up])))
                Xm = np.column_stack((np.zeros(int(np.sum(um))), np.ones(int(np.sum(um))), kpc_l[um] * (qcm_l[um] - qm_s[um]), kdc_l[um] * (dqcm_l[um] - dqm_s[um])))
                xs_l.extend((Xp, Xm))
                ys_l.extend((ep[up], em[um]))
            X_all = np.vstack(xs_l)
            y_all = np.concatenate(ys_l)
            X_aug = np.vstack([X_all, np.array([[0.0, 0.0, 0.0, 1.8]])])
            y_aug = np.concatenate([y_all, np.array([1.8 * 0.22])])
            res = lsq_linear(X_aug, y_aug, bounds=([-0.15, -0.15, 0.25, 0.08], [0.15, 0.15, 5.5, 3.5]))
            rmse = float(np.sqrt(np.mean((X_all @ res.x - y_all) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, float(d_cmd_ms), float(lead_ms), res.x)

    _, best_d_cmd, best_lead, w_lin = best
    ibp0, ibm0, cp0, cd0 = [float(x) for x in w_lin]
    # Dedicated step-saturation regimes (`fit_steps`) directly observe flat-top current limits (down to 0.55 A);
    # chirp-only campaigns never saturate, so anchor unobserved current ceiling near physical ~1.2 A.
    has_sat_data = any(s.get("split", "") == "fit_steps" or "saturation" in str(s.get("name", "")) for s in use_segs)
    if has_sat_data:
        i_init = float(np.clip(1.15 * max_obs_i, 0.75, 2.25))
        lo_imax = 0.55
        w_ianchor = 0.0
    else:
        i_init = float(np.clip(max(1.22, 1.20 * max_obs_i), 1.15, 2.25))
        lo_imax = 1.05
        w_ianchor = 0.03
    lo_e = np.array([0.0, 0.0, 0.0004, -0.15, -0.15, 0.25, 0.08, lo_imax, 0.000], dtype=np.float64)
    hi_e = np.array([32.0, 26.0, 0.0200, +0.15, +0.15, 5.50, 3.80, 2.50, 0.220], dtype=np.float64)
    x0_e = np.clip(np.array([best_d_cmd, best_lead, 0.004, ibp0, ibm0, cp0, cd0, i_init, 0.018], dtype=np.float64), lo_e, hi_e)
    stride_e = 4 if len(cache) > 6 else 2

    zoh_diff_cache: dict[tuple[int, float], tuple[np.ndarray, ...]] = {}
    lead_diff_cache: dict[tuple[int, float], tuple[np.ndarray, ...]] = {}

    def _res_diff_e(xe: np.ndarray) -> np.ndarray:
        d_cmd_s, lead_s, tau_e = float(xe[0]) * 1e-3, float(xe[1]) * 1e-3, float(xe[2])
        ibp, ibm, cp, cd, imax, kemf = (float(xe[k]) for k in range(3, 9))
        parts = []
        for s_idx, (tc, qcp, qcm, dqcp, dqcm, kpm, kdm, ts, dts, qp, qm, dqp, dqm, ep, em) in enumerate(cache):
            z_key = (s_idx, d_cmd_s)
            if z_key not in zoh_diff_cache:
                if len(zoh_diff_cache) > 256:
                    zoh_diff_cache.clear()
                tl = ts - d_cmd_s - 0.001
                zoh_diff_cache[z_key] = (
                    zoh_interval_average(tc, qcp, tl, 0.002, float(qcp[0])),
                    zoh_interval_average(tc, qcm, tl, 0.002, float(qcm[0])),
                    zoh_interval_average(tc, dqcp, tl, 0.002, 0.0),
                    zoh_interval_average(tc, dqcm, tl, 0.002, 0.0),
                    zoh_interval_average(tc, kpm, tl, 0.002, float(kpm[0])),
                    zoh_interval_average(tc, kdm, tl, 0.002, float(kdm[0])),
                )
            qcp_l, qcm_l, dqcp_l, dqcm_l, kpc_l, kdc_l = zoh_diff_cache[z_key]

            l_key = (s_idx, lead_s)
            if l_key not in lead_diff_cache:
                if len(lead_diff_cache) > 256:
                    lead_diff_cache.clear()
                if lead_s > 1e-5:
                    t_enc = np.clip(ts + lead_s, ts[0], ts[-1])
                    lead_diff_cache[l_key] = (
                        np.interp(t_enc, ts, qp),
                        np.interp(t_enc, ts, qm),
                        np.interp(t_enc, ts, dqp),
                        np.interp(t_enc, ts, dqm),
                    )
                else:
                    lead_diff_cache[l_key] = (qp, qm, dqp, dqm)
            qp_s, qm_s, dqp_s, dqm_s = lead_diff_cache[l_key]

            alphas = (1.0 - np.exp(-dts / tau_e)) if tau_e > 3e-4 else None
            for ib_m, qc_l, dqc_l, q_s, dq_s, eff_m in (
                (ibp, qcp_l, dqcp_l, qp_s, dqp_s, ep),
                (ibm, qcm_l, dqcm_l, qm_s, dqm_s, em),
            ):
                i_des = ib_m + cp * kpc_l * (qc_l - q_s) + cd * kdc_l * (dqc_l - dq_s)
                dq_mot = np.where(i_des >= 0.0, np.maximum(0.0, dq_s), np.maximum(0.0, -dq_s))
                lim = np.maximum(0.12 * imax, imax - kemf * dq_mot)
                i_sat = lim * np.tanh(i_des / np.maximum(lim, 1e-4))
                i_f = _iir1_filter(i_sat, alphas, c_lib) if alphas is not None else i_sat
                parts.append((i_f - eff_m)[::stride_e])
        parts.append(np.array([0.02 * (kemf / 0.15), w_ianchor * ((imax - i_init) / 0.35)], dtype=np.float64))
        return np.concatenate(parts)

    res_nl = least_squares(_res_diff_e, x0_e, bounds=(lo_e, hi_e), loss="soft_l1", f_scale=0.35, max_nfev=24, xtol=1e-3, ftol=1e-3)
    xf = np.clip(res_nl.x, lo_e, hi_e)
    r_fin = _res_diff_e(xf)[:-2]
    rmse_a = float(np.sqrt(np.mean(r_fin**2)))
    ib_cmp = inv_s2 * (float(xf[3]) + float(xf[4]))
    ib_cmr = inv_s2 * (float(xf[3]) - float(xf[4]))
    common = {
        "d_cmd_elec_ms": float(xf[0]),
        "current_obs_lead_ms": float(xf[1]),
        "delay_ms": float(np.clip(xf[0] + xf[1], 10.5, 44.0)),
        "tau_elec_s": float(xf[2]),
        "c_p_a_per_unit_rad": float(xf[5]),
        "c_d_a_per_unit_rads": float(xf[6]),
        "vel_mult": 1.0,
        "i_max_pos_a": float(xf[7]),
        "i_max_neg_a": float(xf[7]),
        "k_emf_a_per_rads": float(xf[8]),
        "elec_openloop_rmse_a": rmse_a,
        "has_sat_data": float(has_sat_data),
    }
    return {**common, "i_bias_a": ib_cmp}, {**common, "i_bias_a": ib_cmr}


def fit_stage_a_electrical(
    policy_names: list[str],
    fit_segs_by_finger: dict[str, list[dict[str, Any]]],
    *,
    thumb_differential: bool = True,
    workers: int | None = None,
) -> dict[str, dict[str, float]]:
    """Stage A: Decoupled dual-phase electrical loop (`CMA-ES + Powell` + pseudo-Huber likelihood)."""
    c_lib = get_unified_c_lib(mujoco)
    name_to_i = {n: i for i, n in enumerate(policy_names)}
    out: dict[str, dict[str, float]] = {}

    def _fit_one_std_joint(item: tuple[str, list[dict[str, Any]]]) -> tuple[str, dict[str, float]]:
        jn, segs = item
        ji = name_to_i[jn]
        segs_jn = [s for s in segs if _seg_has_joint(s, jn)]
        use_segs_jn = segs_jn if segs_jn else segs
        cache = []
        max_obs_i = 0.25
        for seg in use_segs_jn:
            t_rel = seg["t_state"] - seg["t_state"][0]
            v = t_rel >= 0.20
            ts = seg["t_state"][v]
            if len(ts) < 20:
                continue
            qm = seg["q_meas"][v, ji]
            dq_fd = np.gradient(qm, ts)
            eff = seg["effort_a"][v, ji]
            max_obs_i = max(max_obs_i, float(np.percentile(np.abs(eff), 99.95)))
            cache.append((
                seg["t_cmd"], seg["q_cmd"][:, ji], seg["dq_cmd"][:, ji],
                seg["kp_cmd"][:, ji], seg["kd_cmd"][:, ji],
                ts, np.maximum(np.diff(ts), 1e-5), qm, dq_fd, eff,
            ))

        is_async_20hz = all(float(s.get("hz", 20.0)) < 35.0 for s in use_segs_jn)
        lead_grid = (14.0,) if is_async_20hz else (0.0, 6.0, 12.0, 16.0)
        best = None
        for lead_ms in lead_grid:
            lead_s = lead_ms * 1e-3
            lead_shifted = []
            for tc, qc, dqc, kpc, kdc, ts, _, qm, dq_fd, eff in cache:
                if lead_s > 1e-5:
                    t_enc = np.clip(ts + lead_s, ts[0], ts[-1])
                    q_sh, dq_sh = np.interp(t_enc, ts, qm), np.interp(t_enc, ts, dq_fd)
                else:
                    q_sh, dq_sh = qm, dq_fd
                unsat = np.abs(eff) < max(0.35, 0.85 * max_obs_i)
                if int(np.sum(unsat)) < 20:
                    unsat = np.ones_like(eff, dtype=bool)
                lead_shifted.append((tc, qc, dqc, kpc, kdc, ts, q_sh, dq_sh, eff, unsat))
            for d_cmd_ms in np.arange(6.0 if is_async_20hz else 0.0, 30.5, 1.5 if is_async_20hz else 2.0):
                d_cmd_s = float(d_cmd_ms) * 1e-3
                xs_l, ys_l = [], []
                for tc, qc, dqc, kpc, kdc, ts, q_sh, dq_sh, eff, unsat in lead_shifted:
                    tl = ts - d_cmd_s
                    idx = np.clip(np.searchsorted(tc, tl, side="right") - 1, 0, len(tc) - 1)
                    bef = tl < tc[0]
                    qc_l, dqc_l, kpc_l, kdc_l = qc[idx].copy(), dqc[idx].copy(), kpc[idx].copy(), kdc[idx].copy()
                    if np.any(bef):
                        qc_l[bef], dqc_l[bef], kpc_l[bef], kdc_l[bef] = qc[0], 0.0, kpc[0], kdc[0]
                    X = np.column_stack((
                        np.ones(int(np.sum(unsat))),
                        kpc_l[unsat] * (qc_l[unsat] - q_sh[unsat]),
                        kdc_l[unsat] * (dqc_l[unsat] - dq_sh[unsat]),
                    ))
                    xs_l.append(X)
                    ys_l.append(eff[unsat])
                X_all = np.vstack(xs_l)
                y_all = np.concatenate(ys_l)
                reg_m = np.diag([1e-3, 1e-2, 2.0])
                w = np.linalg.solve(X_all.T @ X_all + reg_m, X_all.T @ y_all + np.array([0.0, 0.0, 2.0 * 0.18]))
                w[0] = float(np.clip(w[0], -0.12, 0.12))
                w[1] = float(np.clip(w[1], 0.28, 3.50 if is_async_20hz else 5.20))
                w[2] = float(np.clip(w[2], 0.08, 0.95 if is_async_20hz else 3.50))
                rmse = float(np.sqrt(np.mean((X_all @ w - y_all) ** 2)))
                if best is None or rmse < best[0]:
                    best = (rmse, float(d_cmd_ms), float(lead_ms), w)

        _, best_d_cmd, best_lead, w_lin = best
        ib0, cp0, cd0 = [float(x) for x in w_lin]
        has_sat_j = any(s.get("split", "") == "fit_steps" or "saturation" in str(s.get("name", "")) for s in use_segs_jn)
        if has_sat_j:
            i_init = float(np.clip(1.15 * max_obs_i, 0.70, 2.35))
            lo_im_j = 0.50
            w_ia_j = 0.0
        else:
            i_init = float(np.clip(max(1.05, 1.18 * max_obs_i), 0.95, 2.35))
            lo_im_j = 0.85
            w_ia_j = 0.02

        lo_e = np.array([0.0, 0.0, 0.0004, -0.15, 0.25, 0.08, lo_im_j, lo_im_j, 0.000], dtype=np.float64)
        hi_e = np.array([32.0, 26.0, 0.0200, +0.15, 5.50, 3.80, 2.50, 2.50, 0.220], dtype=np.float64)
        x0_e = np.clip(
            np.array([best_d_cmd, best_lead, 0.004, ib0, cp0, cd0, i_init, i_init, 0.018], dtype=np.float64),
            lo_e, hi_e,
        )
        stride_e = 4 if len(cache) > 6 else 2
        zoh_e_cache: dict[tuple[int, float], tuple[np.ndarray, ...]] = {}
        lead_e_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}

        def _res_elec(xe: np.ndarray) -> np.ndarray:
            d_cmd_s, lead_s, tau_e = float(xe[0]) * 1e-3, float(xe[1]) * 1e-3, float(xe[2])
            ib, cp, cd, imp, imn, kemf = (float(xe[k]) for k in range(3, 9))
            parts = []
            for s_idx, (tc, qc, dqc, kpc, kdc, ts, dts, qm, dq_fd, eff) in enumerate(cache):
                z_key = (s_idx, d_cmd_s)
                if z_key not in zoh_e_cache:
                    if len(zoh_e_cache) > 256:
                        zoh_e_cache.clear()
                    tl = ts - d_cmd_s - 0.001
                    zoh_e_cache[z_key] = (
                        zoh_interval_average(tc, qc, tl, 0.002, float(qc[0])),
                        zoh_interval_average(tc, dqc, tl, 0.002, 0.0),
                        zoh_interval_average(tc, kpc, tl, 0.002, float(kpc[0])),
                        zoh_interval_average(tc, kdc, tl, 0.002, float(kdc[0])),
                    )
                qc_l, dqc_l, kpc_l, kdc_l = zoh_e_cache[z_key]

                l_key = (s_idx, lead_s)
                if l_key not in lead_e_cache:
                    if len(lead_e_cache) > 256:
                        lead_e_cache.clear()
                    if lead_s > 1e-5:
                        t_enc = np.clip(ts + lead_s, ts[0], ts[-1])
                        lead_e_cache[l_key] = (np.interp(t_enc, ts, qm), np.interp(t_enc, ts, dq_fd))
                    else:
                        lead_e_cache[l_key] = (qm, dq_fd)
                q_sh, dq_sh = lead_e_cache[l_key]

                i_des = ib + cp * kpc_l * (qc_l - q_sh) + cd * kdc_l * (dqc_l - dq_sh)
                dq_mot = np.where(i_des >= 0.0, np.maximum(0.0, dq_sh), np.maximum(0.0, -dq_sh))
                lp = np.maximum(0.12 * imp, imp - kemf * dq_mot)
                ln = np.maximum(0.12 * imn, imn - kemf * dq_mot)
                i_sat = np.where(
                    i_des >= 0.0,
                    lp * np.tanh(i_des / np.maximum(lp, 1e-4)),
                    ln * np.tanh(i_des / np.maximum(ln, 1e-4)),
                )
                if tau_e > 3e-4:
                    alphas = 1.0 - np.exp(-dts / tau_e)
                    i_f = _iir1_filter(i_sat, alphas, c_lib)
                else:
                    i_f = i_sat
                parts.append((i_f - eff)[::stride_e])
            parts.append(np.array([0.05 * (imp - imn), 0.02 * (kemf / 0.15), w_ia_j * ((0.5 * (imp + imn) - i_init) / 0.40)], dtype=np.float64))
            return np.concatenate(parts)

        res_nl = least_squares(_res_elec, x0_e, bounds=(lo_e, hi_e), loss="soft_l1", f_scale=0.35, max_nfev=22, xtol=1e-3, ftol=1e-3)
        xf = np.clip(res_nl.x, lo_e, hi_e)
        r_fin = _res_elec(xf)[:-3]
        return jn, {
            "d_cmd_elec_ms": float(xf[0]),
            "current_obs_lead_ms": float(xf[1]),
            "delay_ms": float(np.clip(xf[0] + xf[1], 10.5, 45.0)),
            "tau_elec_s": float(xf[2]),
            "i_bias_a": float(xf[3]),
            "c_p_a_per_unit_rad": float(xf[4]),
            "c_d_a_per_unit_rads": float(xf[5]),
            "vel_mult": 1.0,
            "i_max_pos_a": float(xf[6]),
            "i_max_neg_a": float(xf[7]),
            "k_emf_a_per_rads": float(xf[8]),
            "elec_openloop_rmse_a": float(np.sqrt(np.mean(r_fin**2))),
            "has_sat_data": float(has_sat_j),
        }

    std_tasks: list[tuple[str, list[dict[str, Any]]]] = []
    skip_set = set(THUMB_DIFF_PAIR) if (thumb_differential and fit_segs_by_finger.get("thumb")) else set()
    for finger, jnames in FINGER_JOINTS.items():
        segs = fit_segs_by_finger.get(finger, [])
        if not segs:
            continue
        for jn in jnames:
            if jn not in skip_set:
                std_tasks.append((jn, segs))

    n_par = max(1, min(8, workers or (os.cpu_count() or 4), len(std_tasks) + (1 if skip_set else 0)))
    if n_par > 1 and (std_tasks or skip_set):
        with ThreadPoolExecutor(max_workers=n_par) as ex:
            diff_fut = (
                ex.submit(
                    _fit_thumb_diff_stage_a_motor_space,
                    fit_segs_by_finger["thumb"],
                    name_to_i[THUMB_DIFF_PAIR[0]],
                    name_to_i[THUMB_DIFF_PAIR[1]],
                )
                if skip_set
                else None
            )
            std_results = list(ex.map(_fit_one_std_joint, std_tasks))
            if diff_fut is not None:
                out[THUMB_DIFF_PAIR[0]], out[THUMB_DIFF_PAIR[1]] = diff_fut.result()
            for jn, res_j in std_results:
                out[jn] = res_j
    else:
        if skip_set:
            out[THUMB_DIFF_PAIR[0]], out[THUMB_DIFF_PAIR[1]] = _fit_thumb_diff_stage_a_motor_space(
                fit_segs_by_finger["thumb"], name_to_i[THUMB_DIFF_PAIR[0]], name_to_i[THUMB_DIFF_PAIR[1]]
            )
        for item in std_tasks:
            jn, res_j = _fit_one_std_joint(item)
            out[jn] = res_j
    return out


def fit_stage_b1_inverse_seed(
    model: mujoco.MjModel,
    idx_map: dict[str, np.ndarray],
    policy_names: list[str],
    fit_segs_by_finger: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, float]]:
    """Stage B1: Unit-consistent SI `mj_inverse` mechanical seed anchored by motor-family K_t."""
    m_inv = copy.deepcopy(model)
    d_inv = mujoco.MjData(m_inv)
    m_inv.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    m_inv.dof_armature[:] = 0.0
    m_inv.dof_damping[:] = 0.0
    m_inv.dof_frictionloss[:] = 0.0
    m_inv.jnt_stiffness[:] = 0.0
    mujoco.mj_setConst(m_inv, d_inv)

    qa, va = idx_map["qpos_adr"], idx_map["dof_adr"]
    name_to_i = {n: i for i, n in enumerate(policy_names)}
    out: dict[str, dict[str, float]] = {}

    for finger, jnames in FINGER_JOINTS.items():
        segs = fit_segs_by_finger.get(finger, [])
        if not segs:
            continue
        for jn in jnames:
            ji = name_to_i[jn]
            kt_nom, _ = motor_family_kt_prior(jn)
            segs_jn = [s for s in segs if _seg_has_joint(s, jn)]
            use_segs_jn = segs_jn if segs_jn else segs
            rows_X, rows_y = [], []
            for seg in use_segs_jn:
                t, q, eff = seg["t_state"], seg["q_meas"], seg["effort_a"]
                v = np.gradient(q, t, axis=0)
                stride = max(1, len(t) // 450)
                for k in range(2, len(t) - 2, stride):
                    if abs(v[k, ji]) < 0.05:
                        continue
                    dt_win = t[k - 2 : k + 3] - t[k]
                    if np.max(np.diff(dt_win)) > 0.06:
                        continue
                    c = dt_win - dt_win.mean()
                    acc = float(c @ v[k - 2 : k + 3, ji] / max(float(c @ c), 1e-12))
                    d_inv.qpos[qa] = q[k]
                    d_inv.qvel[va] = v[k]
                    d_inv.qacc[va] = 0.0
                    d_inv.qacc[va[ji]] = acc
                    mujoco.mj_inverse(m_inv, d_inv)
                    tau_res = float(kt_nom * eff[k, ji] - d_inv.qfrc_inverse[va[ji]])
                    rows_X.append([acc, v[k, ji], math.copysign(1.0, v[k, ji]), q[k, ji], 1.0])
                    rows_y.append(tau_res)
            if len(rows_X) < 25:
                out[jn] = dict(armature=1.2e-3, b_mech=0.003, tau_c=0.015, k_elast=0.02, q_rest=0.05)
                continue
            X, y = np.asarray(rows_X, dtype=np.float64), np.asarray(rows_y, dtype=np.float64)
            res = lsq_linear(X, y, bounds=([3.0e-4, 0.0, 0.001, 0.0, -0.4], [0.008, 0.020, 0.12, 0.25, 0.4]))
            arm, bm, tc, ke, c0 = [float(x) for x in res.x]
            q_rest = float(np.clip(-c0 / ke if ke > 1e-3 else 0.0, -0.35, 0.85))
            out[jn] = dict(armature=arm, b_mech=min(bm, 0.010), tau_c=tc, k_elast=ke, q_rest=q_rest)
    return out


def _apply_1j_phys(jn: str, xv: np.ndarray, er: dict[str, float], params_map: dict[str, UnifiedJointParams]) -> None:
    xc = np.clip(xv, LO_1J, HI_1J)
    p = params_map[jn]
    p.k_t_nm_per_a = float(math.exp(xc[0]))
    p.armature = float(math.exp(xc[1]))
    p.link_a1 = float(xc[2])
    p.link_a2 = float(xc[3])
    p.k_elast_nm_per_rad = float(xc[4])
    p.q_rest_rad = float(xc[5])
    p.b_mech_nm_s_per_rad = float(xc[6])
    p.tau_c_pos_nm = float(math.exp(xc[7]))
    p.tau_c_neg_nm = float(math.exp(xc[8]))
    p.tau_stribeck_nm = float(xc[9])
    p.backlash_rad = float(xc[10])
    p.k_hyst_nm_per_rad = float(xc[11])
    p.delay_ms = float(xc[12])
    p.current_obs_lead_ms = float(np.clip(p.delay_ms - er["d_cmd_elec_ms"], 0.0, 32.0))
    p.c_p_a_per_unit_rad = float(er["c_p_a_per_unit_rad"] * math.exp(xc[13]))
    p.c_d_a_per_unit_rads = float(math.exp(xc[14]))
    p.i_cont_ratio = float(xc[15])
    p.mu_load = 0.0 if "_MPR_" in jn else float(xc[16])
    p.k_elast_quad_nm_per_rad2 = 0.0 if "_MPR_" in jn else float(xc[17])
    p.q_knee_rad = float(xc[18])


def _apply_diff_phys(
    xd: np.ndarray,
    er_cmp: dict[str, float],
    er_cmr: dict[str, float],
    params_map: dict[str, UnifiedJointParams],
) -> None:
    xc = np.clip(xd, LO_DIFF, HI_DIFF)
    cp0 = 0.5 * (er_cmp["c_p_a_per_unit_rad"] + er_cmr["c_p_a_per_unit_rad"])
    d_cmd0 = 0.5 * (er_cmp["d_cmd_elec_ms"] + er_cmr["d_cmd_elec_ms"])
    vm0 = 0.5 * (er_cmp["vel_mult"] + er_cmr["vel_mult"])
    i_max0 = 0.5 * (er_cmp["i_max_pos_a"] + er_cmr["i_max_pos_a"])
    tau_e0 = 0.5 * (er_cmp["tau_elec_s"] + er_cmr["tau_elec_s"])
    kemf0 = 0.5 * (er_cmp["k_emf_a_per_rads"] + er_cmr["k_emf_a_per_rads"])

    kt, arm, bm, d_ms = float(math.exp(xc[0])), float(math.exp(xc[1])), float(xc[2]), float(xc[3])
    lead_ms = float(np.clip(d_ms - d_cmd0, 0.0, 32.0))
    cp, cd, icr = float(cp0 * math.exp(xc[4])), float(math.exp(xc[5])), float(xc[6])
    tc0, tc1 = float(math.exp(xc[7])), float(math.exp(xc[8]))
    strib, bl, kh = float(xc[9]), float(xc[10]), float(xc[11])
    ml = float(xc[18])

    for jn, tc_m, ke_j, qr_j, ib_j, kq_j in (
        (THUMB_DIFF_PAIR[0], tc0, float(xc[12]), float(xc[13]), float(xc[16]), float(xc[19])),
        (THUMB_DIFF_PAIR[1], tc1, float(xc[14]), float(xc[15]), float(xc[17]), float(xc[20])),
    ):
        p = params_map[jn]
        p.k_t_nm_per_a = kt
        p.armature = arm
        p.b_mech_nm_s_per_rad = bm
        p.delay_ms = d_ms
        p.current_obs_lead_ms = lead_ms
        p.c_p_a_per_unit_rad = cp
        p.c_d_a_per_unit_rads = cd
        p.vel_mult = vm0
        p.i_max_pos_a = i_max0
        p.i_max_neg_a = i_max0
        p.tau_elec_s = tau_e0
        p.k_emf_a_per_rads = kemf0
        p.i_cont_ratio = icr
        p.tau_c_pos_nm = tc_m
        p.tau_c_neg_nm = tc_m
        p.tau_stribeck_nm = strib
        p.mu_load = ml
        p.backlash_rad = bl
        p.k_hyst_nm_per_rad = kh
        p.link_a1 = 0.0
        p.link_a2 = 0.0
        p.k_elast_nm_per_rad = ke_j
        p.q_rest_rad = qr_j
        p.k_elast_quad_nm_per_rad2 = kq_j
        p.q_knee_rad = 0.90
        p.i_bias_a = ib_j


def _parallel_coord_polish(
    x_init: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    batch_fn: Any,
    steps_frac: tuple[float, ...] = (0.045, 0.015),
) -> np.ndarray:
    """Fast multi-core C-batch coordinate polish: evaluates all +/- perturbations in ONE C-batch call per round."""
    xb = np.clip(x_init.copy(), lo, hi)
    span = hi - lo
    dim = len(xb)
    for frac in steps_frac:
        cands = [xb]
        meta = [(-1, 0.0)]
        for i in range(dim):
            h = float(frac * span[i])
            if h <= 1e-9:
                continue
            if xb[i] + 1e-7 < hi[i]:
                xp = xb.copy()
                xp[i] = min(float(hi[i]), float(xb[i] + h))
                cands.append(xp)
                meta.append((i, float(xp[i] - xb[i])))
            if xb[i] - 1e-7 > lo[i]:
                xm = xb.copy()
                xm[i] = max(float(lo[i]), float(xb[i] - h))
                cands.append(xm)
                meta.append((i, float(xm[i] - xb[i])))
        losses = batch_fn(np.stack(cands, axis=0))
        l0 = float(losses[0])
        # Combine up to top-4 improving orthogonal coordinate directions + check greedy best
        best_single_idx = int(np.argmin(losses))
        x_single = cands[best_single_idx].copy()
        l_single = float(losses[best_single_idx])
        if l_single >= l0 - 1e-6:
            continue

        best_per_dim: dict[int, tuple[float, float]] = {}
        for k in range(1, len(cands)):
            di, delta = meta[k]
            gain = l0 - float(losses[k])
            if gain > 1e-6 and (di not in best_per_dim or gain > best_per_dim[di][0]):
                best_per_dim[di] = (gain, delta)

        top_dims = sorted(best_per_dim.items(), key=lambda kv: kv[1][0], reverse=True)[:5]
        combo_cands = [x_single]
        for scale in (1.0, 0.65, 0.35):
            xc = xb.copy()
            for di, (_, delta) in top_dims:
                xc[di] = float(np.clip(xc[di] + scale * delta, lo[di], hi[di]))
            combo_cands.append(xc)
        combo_losses = batch_fn(np.stack(combo_cands, axis=0))
        best_ci = int(np.argmin(combo_losses))
        if float(combo_losses[best_ci]) < l0:
            xb = combo_cands[best_ci].copy()
    return xb


def _polish_subspace(
    x_base: np.ndarray,
    sub_idx: np.ndarray,
    lo_full: np.ndarray,
    hi_full: np.ndarray,
    batch_score_fn: Any,
    steps_frac: tuple[float, ...] = (0.045, 0.015, 0.005),
) -> np.ndarray:
    """Vectorized C-batch coordinate polish over an active parameter subspace `sub_idx`."""
    def _sub_batch(u_mat: np.ndarray) -> np.ndarray:
        x_mat = np.repeat(x_base[None, :], len(u_mat), axis=0)
        x_mat[:, sub_idx] = u_mat
        return batch_score_fn(x_mat)

    u_best = _parallel_coord_polish(
        x_base[sub_idx], lo_full[sub_idx], hi_full[sub_idx], _sub_batch, steps_frac=steps_frac
    )
    out = x_base.copy()
    out[sub_idx] = u_best
    return out


def _slice_segs_for_joints(
    segs: list[dict[str, Any]],
    dqs: list[np.ndarray],
    all_names: list[str],
    sub_names: Sequence[str],
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Slice 21-DoF segment tensors down to a single finger's joint columns for single-finger MjModel fitting."""
    name_to_i = {n: i for i, n in enumerate(all_names)}
    cols = np.array([name_to_i[jn] for jn in sub_names], dtype=np.int32)
    out_segs: list[dict[str, Any]] = []
    out_dqs: list[np.ndarray] = []
    for s, dq in zip(segs, dqs):
        s_sub = dict(s)
        for k in ("q_cmd", "dq_cmd", "q_meas", "dq_meas", "effort_a"):
            if k in s_sub and isinstance(s_sub[k], np.ndarray) and s_sub[k].ndim == 2:
                s_sub[k] = s_sub[k][:, cols].copy()
        for k in ("kp_cmd", "kd_cmd"):
            v = s_sub.get(k)
            if isinstance(v, np.ndarray) and v.ndim == 2:
                s_sub[k] = v[:, cols].copy()
        out_segs.append(s_sub)
        out_dqs.append(dq[:, cols].copy())
    return out_segs, out_dqs


def _fit_finger_stage_b2a_c_batch(
    finger: str,
    model: mujoco.MjModel,
    model_coarse: mujoco.MjModel,
    idx_map: dict[str, np.ndarray],
    policy_names: list[str],
    base_params: dict[str, UnifiedJointParams],
    elec_map: dict[str, dict[str, float]],
    inv_map: dict[str, dict[str, float]],
    segs_all: list[dict[str, Any]],
    dq_all: list[np.ndarray],
    *,
    cma_gens: int,
    seed_base: int,
    n_threads: int,
    thumb_differential: bool,
    only_mode: str = "all",
) -> dict[str, Any]:
    """Serial-chain Stage B2-a for one finger (or thumb sub-block) powered by C `pthread` batch rollouts."""
    name_to_i = {n: i for i, n in enumerate(policy_names)}
    act_ids = tuple(name_to_i[x] for x in FINGER_JOINTS[finger])
    pmap = {k: copy.copy(v) for k, v in base_params.items()}
    vecs_out: dict[str, np.ndarray] = {}
    diff_vec_out: np.ndarray | None = None
    fitted_jnames: list[str] = []

    if finger == "thumb" and thumb_differential and only_mode in ("all", "diff"):
        i0, i1 = name_to_i[THUMB_DIFF_PAIR[0]], name_to_i[THUMB_DIFF_PAIR[1]]
        loc0, loc1 = act_ids.index(i0), act_ids.index(i1)
        loc_pair = np.array([loc0, loc1], dtype=np.int32)
        idx_pair = np.array([i0, i1], dtype=np.int32)

        plan_t = [i for i, s in enumerate(segs_all) if _seg_has_joint(s, THUMB_DIFF_PAIR[0], "planT")]
        segs_t = [segs_all[i] for i in plan_t] if plan_t else segs_all
        dq_t = [dq_all[i] for i in plan_t] if plan_t else dq_all
        dq0_t = [d[0] for d in dq_t]
        v_masks_t = [(s["t_state"] - s["t_state"][0]) >= 0.25 for s in segs_t]

        er0, er1 = elec_map[THUMB_DIFF_PAIR[0]], elec_map[THUMB_DIFF_PAIR[1]]
        ms0, ms1 = inv_map[THUMB_DIFF_PAIR[0]], inv_map[THUMB_DIFF_PAIR[1]]
        kt_nom, kt_sig = motor_family_kt_prior(THUMB_DIFF_PAIR[0])
        d_prior_diff = float(np.clip(0.5 * (er0["delay_ms"] + er1["delay_ms"]), 14.0, 38.0))
        cd_init = float(np.clip(max(0.5 * (er0["c_d_a_per_unit_rads"] + er1["c_d_a_per_unit_rads"]), 0.30), 0.12, 1.8))
        x0 = np.clip(np.array([
            math.log(kt_nom), math.log(np.clip(0.5 * (ms0["armature"] + ms1["armature"]), 4e-4, 0.005)),
            np.clip(0.5 * (ms0["b_mech"] + ms1["b_mech"]), 0.0005, 0.006),
            d_prior_diff,
            0.0, math.log(cd_init), 0.88,
            math.log(np.clip(ms0["tau_c"], 0.001, 0.08)), math.log(np.clip(ms1["tau_c"], 0.001, 0.08)),
            0.002, 0.005, 0.15,
            np.clip(ms0["k_elast"], 0.0, 0.22), np.clip(ms0["q_rest"], -0.25, 1.2),
            np.clip(ms1["k_elast"], 0.0, 0.22), np.clip(ms1["q_rest"], -0.25, 1.2),
            np.clip(er0["i_bias_a"], -0.06, 0.06), np.clip(er1["i_bias_a"], -0.06, 0.06),
            0.03, 0.02, 0.02,
        ], dtype=np.float64), LO_DIFF, HI_DIFF)

        def _make_score_diff(mj_m: mujoco.MjModel):
            base_vm_d = UnifiedRevo3Model(policy_names, pmap, thumb_differential=True)

            def _score(xs_batch: np.ndarray) -> np.ndarray:
                cands = []
                for xd in xs_batch:
                    pm_c = {
                        THUMB_DIFF_PAIR[0]: copy.copy(pmap[THUMB_DIFF_PAIR[0]]),
                        THUMB_DIFF_PAIR[1]: copy.copy(pmap[THUMB_DIFF_PAIR[1]]),
                    }
                    _apply_diff_phys(xd, er0, er1, pm_c)
                    cands.append(base_vm_d.clone_updating_joints(pm_c))
                b_res = UnifiedRevo3Model.rollout_batch_segments(
                    cands, mj_m, idx_map, segs_t, dq0_t, active_joint_ids=act_ids, n_threads=n_threads
                )
                losses = np.empty(len(xs_batch), dtype=np.float64)
                for ci, (xd, seg_outs) in enumerate(zip(xs_batch, b_res)):
                    xc = np.clip(xd, LO_DIFF, HI_DIFF)
                    seg_rmses, sq_dq, hub_i_list, p95_sum, n_q = [], 0.0, [], 0.0, 0
                    bad = False
                    for (q_s, dq_s, i_s), seg, dqf, vm_k in zip(seg_outs, segs_t, dq_t, v_masks_t):
                        if not np.all(np.isfinite(q_s)):
                            bad = True
                            break
                        eq = q_s[vm_k][:, loc_pair] - seg["q_meas"][vm_k][:, idx_pair]
                        edq = dq_s[vm_k][:, loc_pair] - dqf[vm_k][:, idx_pair]
                        ei = i_s[vm_k][:, loc_pair] - seg["effort_a"][vm_k][:, idx_pair]
                        w_seg = 1.35 if seg.get("split", "") in ("fit_chirp", "fit_multigain") else 1.0
                        seg_rmses.append(w_seg * math.sqrt(float(np.mean(eq * eq))))
                        sq_dq += w_seg * float(np.sum(edq * edq))
                        hub_i_list.append(ei.ravel())
                        p95_sum += float(np.percentile(np.abs(eq), 95))
                        n_q += int(round(w_seg * eq.size))
                    if bad:
                        losses[ci] = 5.0
                        continue
                    w_icr_d = 0.0 if er0.get("has_sat_data", 0.0) > 0.5 else 2.5e-3
                    reg = (
                        3.5e-3 * ((float(xc[0]) - math.log(kt_nom)) / kt_sig) ** 2
                        + 1.0e-3 * float(xc[4] ** 2)
                        + 0.025 * (float(xc[2]) ** 2)
                        + 3.5e-3 * (float(xc[18]) ** 2)
                        + 2.0e-3 * float(xc[19] ** 2 + xc[20] ** 2)
                        + w_icr_d * (((float(xc[6]) - 0.92) / 0.10) ** 2)
                        + 2.5e-4 * (((float(xc[3]) - d_prior_diff) / 6.0) ** 2)
                    )
                    i_hub = _pseudo_huber_rmse(np.concatenate(hub_i_list), delta=0.35)
                    losses[ci] = (
                        float(np.mean(seg_rmses))
                        + 0.022 * (p95_sum / max(1, len(segs_t)))
                        + 0.010 * math.sqrt(sq_dq / max(1, n_q))
                        + 0.025 * i_hub
                        + reg
                    )
                return losses
            return _score

        _score_diff_fine = _make_score_diff(model)

        # 1-call C-batch 5-point global delay basin pre-scan (exact dt=0.002s) so CMA-ES never starts in a shifted ZOH bucket
        d0_cands = np.array(sorted({round(float(x0[3]), 2), 14.0, 20.0, 26.0, 32.0}), dtype=np.float64)
        x0_mat = np.repeat(x0[None, :], len(d0_cands), axis=0)
        x0_mat[:, 3] = d0_cands
        x0[3] = float(d0_cands[int(np.argmin(_score_diff_fine(x0_mat)))])
        x0[6] = 0.94

        tot_diff_gens = max(2, int(cma_gens) + 2)
        x_cma, _, _ = run_cmaes(
            lambda xd: float(_score_diff_fine(xd[None, :])[0]),
            x0, LO_DIFF, HI_DIFF,
            generations=tot_diff_gens, popsize=12, sigma0=0.20, seed=seed_base + 90,
            batch_loss_fn=_score_diff_fine,
        )

        diff_vec_out = _polish_subspace(
            x_cma, POWELL_DIFF_IDX, LO_DIFF, HI_DIFF, _score_diff_fine, steps_frac=(0.050, 0.018, 0.006)
        )
        _apply_diff_phys(diff_vec_out, er0, er1, pmap)
        fitted_jnames.extend(THUMB_DIFF_PAIR)

    std_joints = (
        []
        if only_mode == "diff"
        else [jn for jn in FINGER_JOINTS[finger] if not (thumb_differential and jn in THUMB_DIFF_PAIR)]
    )
    for jl, jn in enumerate(std_joints):
        ji = name_to_i[jn]
        loc_j = act_ids.index(ji)
        segs_j, dq_j = segs_all, dq_all
        if finger == "thumb":
            plan_d = [i for i, s in enumerate(segs_all) if _seg_has_joint(s, jn, "planD")]
            if plan_d:
                segs_j, dq_j = [segs_all[i] for i in plan_d], [dq_all[i] for i in plan_d]
        dq0_j = [d[0] for d in dq_j]
        v_masks_j = [(s["t_state"] - s["t_state"][0]) >= 0.25 for s in segs_j]

        er, ms = elec_map[jn], inv_map[jn]
        kt_nom, kt_sig = motor_family_kt_prior(jn)
        d_prior_j = float(np.clip(er["delay_ms"], 14.0, 40.0))
        cd_init = float(np.clip(max(er["c_d_a_per_unit_rads"], 0.30), 0.12, 1.8))
        is_mpr = "_MPR_" in jn
        x0 = np.clip(np.array([
            math.log(kt_nom), math.log(np.clip(ms["armature"], 4e-4, 0.006)),
            0.0, 0.0, np.clip(ms["k_elast"], 0.0, 0.25), np.clip(ms["q_rest"], -0.35, 0.85),
            np.clip(ms["b_mech"], 0.0005, 0.006),
            math.log(np.clip(ms["tau_c"], 0.001, 0.08)), math.log(np.clip(ms["tau_c"], 0.001, 0.08)),
            0.002, 0.005, 0.15, d_prior_j, 0.0, math.log(cd_init), 0.88,
            0.0 if is_mpr else 0.03, 0.0 if is_mpr else 0.02, 0.85,
        ], dtype=np.float64), LO_1J, HI_1J)

        def _make_score_1j(mj_m: mujoco.MjModel):
            base_vm_j = UnifiedRevo3Model(policy_names, pmap, thumb_differential=thumb_differential)

            def _score(xs_batch: np.ndarray) -> np.ndarray:
                cands = []
                p_list = []
                for xm in xs_batch:
                    pm_c = {jn: copy.copy(pmap[jn])}
                    _apply_1j_phys(jn, xm, er, pm_c)
                    cands.append(base_vm_j.clone_updating_joints(pm_c))
                    p_list.append(pm_c[jn])
                b_res = UnifiedRevo3Model.rollout_batch_segments(
                    cands, mj_m, idx_map, segs_j, dq0_j, active_joint_ids=act_ids, n_threads=n_threads
                )
                losses = np.empty(len(xs_batch), dtype=np.float64)
                for ci, (xm, pj, seg_outs) in enumerate(zip(xs_batch, p_list, b_res)):
                    seg_rmses, sq_dq, hub_i_list, p95_sum, n_q = [], 0.0, [], 0.0, 0
                    bad = False
                    for (q_s, dq_s, i_s), seg, dqf, vm_k in zip(seg_outs, segs_j, dq_j, v_masks_j):
                        if not np.all(np.isfinite(q_s)):
                            bad = True
                            break
                        eq = q_s[vm_k, loc_j] - seg["q_meas"][vm_k, ji]
                        edq = dq_s[vm_k, loc_j] - dqf[vm_k, ji]
                        ei = i_s[vm_k, loc_j] - seg["effort_a"][vm_k, ji]
                        w_seg = 1.35 if seg.get("split", "") in ("fit_chirp", "fit_multigain") else 1.0
                        seg_rmses.append(w_seg * math.sqrt(float(np.mean(eq * eq))))
                        sq_dq += w_seg * float(np.sum(edq * edq))
                        hub_i_list.append(ei)
                        p95_sum += float(np.percentile(np.abs(eq), 95))
                        n_q += int(round(w_seg * len(eq)))
                    if bad:
                        losses[ci] = 5.0
                        continue
                    w_icr_j = 0.0 if er.get("has_sat_data", 0.0) > 0.5 else 2.5e-3
                    reg = (
                        3.5e-3 * ((math.log(pj.k_t_nm_per_a / kt_nom) / kt_sig) ** 2)
                        + 4e-4 * float(xm[2] ** 2 + xm[3] ** 2)
                        + 1.0e-3 * float(xm[13] ** 2)
                        + 0.025 * (pj.b_mech_nm_s_per_rad ** 2)
                        + 3.5e-3 * (pj.mu_load ** 2)
                        + 2.0e-3 * (pj.k_elast_quad_nm_per_rad2 ** 2)
                        + w_icr_j * (((pj.i_cont_ratio - 0.92) / 0.10) ** 2)
                        + 2.5e-4 * (((pj.delay_ms - d_prior_j) / 6.0) ** 2)
                    )
                    i_hub = _pseudo_huber_rmse(np.concatenate(hub_i_list), delta=0.35)
                    losses[ci] = (
                        float(np.mean(seg_rmses))
                        + 0.022 * (p95_sum / max(1, len(segs_j)))
                        + 0.010 * math.sqrt(sq_dq / max(1, n_q))
                        + 0.025 * i_hub
                        + reg
                    )
                return losses
            return _score

        _score_1j_fine = _make_score_1j(model)

        # 1-call C-batch 5-point global delay basin pre-scan (exact dt=0.002s)
        d0_cands = np.array(sorted({round(float(x0[12]), 2), 14.0, 22.0, 30.0, 37.0}), dtype=np.float64)
        x0_mat = np.repeat(x0[None, :], len(d0_cands), axis=0)
        x0_mat[:, 12] = d0_cands
        x0[12] = float(d0_cands[int(np.argmin(_score_1j_fine(x0_mat)))])
        x0[15] = 0.94

        tot_1j_gens = max(2, int(cma_gens))
        x_cma, _, _ = run_cmaes(
            lambda xm: float(_score_1j_fine(xm[None, :])[0]),
            x0, LO_1J, HI_1J,
            generations=tot_1j_gens, popsize=12, sigma0=0.20, seed=seed_base + jl,
            batch_loss_fn=_score_1j_fine,
        )

        xb = _polish_subspace(
            x_cma, POWELL_1J_IDX, LO_1J, HI_1J, _score_1j_fine, steps_frac=(0.050, 0.018, 0.006)
        )
        _apply_1j_phys(jn, xb, er, pmap)
        vecs_out[jn] = xb
        fitted_jnames.append(jn)

    return {
        "finger": finger,
        "vecs": vecs_out,
        "diff_vec": diff_vec_out,
        "params": {jn: pmap[jn] for jn in fitted_jnames},
    }


def polish_block_gn(
    block_name: str,
    finger: str,
    block_joints: list[str],
    mode: str,
    base_vecs: dict[str, np.ndarray],
    diff_base_vec: np.ndarray | None,
    segs: list[dict[str, Any]],
    dq_fds: list[np.ndarray],
    model: mujoco.MjModel,
    idx_map: dict[str, np.ndarray],
    policy_names: list[str],
    base_params: dict[str, UnifiedJointParams],
    elec_map: dict[str, dict[str, float]],
    *,
    thumb_differential: bool = True,
    workers: int = 20,
    max_nfev: int = 8,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[dict[str, UnifiedJointParams], dict[str, dict[str, Any]], float]:
    """Stage B2-b: Coupled whole-finger TRF Gauss-Newton using C `pthread` batch Jacobian (`shared_delay=True`)."""
    t0 = time.perf_counter()
    name_to_i = {n: i for i, n in enumerate(policy_names)}
    act_ids = tuple(name_to_i[jn] for jn in FINGER_JOINTS[finger])
    b_global_arr = np.array([name_to_i[jn] for jn in block_joints], dtype=np.int32)
    b_local_arr = np.array([act_ids.index(int(g)) for g in b_global_arr], dtype=np.int32)
    dq0_list = [d[0] for d in dq_fds]

    if mode == "std":
        u0 = np.concatenate([
            np.clip((base_vecs[jn][COUP_IDX] - LO_1J[COUP_IDX]) / (HI_1J[COUP_IDX] - LO_1J[COUP_IDX]), 0.005, 0.995)
            for jn in block_joints
        ])
    else:
        u0 = np.clip(
            (diff_base_vec[DIFF_GN_IDX] - LO_DIFF[DIFF_GN_IDX]) / (HI_DIFF[DIFF_GN_IDX] - LO_DIFF[DIFF_GN_IDX]),
            0.005, 0.995,
        )

    dim_b = len(u0)
    eps_vec = np.full(dim_b, 0.006, dtype=np.float64)
    if mode == "std":
        n_c = len(COUP_IDX)
        d_pos = int(np.where(COUP_IDX == 12)[0][0]) if 12 in COUP_IDX else -1
        if d_pos >= 0:
            for k in range(len(block_joints)):
                eps_vec[k * n_c + d_pos] = 0.015
    else:
        d_pos = int(np.where(DIFF_GN_IDX == 3)[0][0]) if 3 in DIFF_GN_IDX else -1
        if d_pos >= 0:
            eps_vec[d_pos] = 0.015

    def _u_to_pmap(u_vec: np.ndarray) -> dict[str, UnifiedJointParams]:
        pmap = {k: copy.copy(v) for k, v in base_params.items()}
        if mode == "std":
            n_c = len(COUP_IDX)
            for k, jn in enumerate(block_joints):
                fv = base_vecs[jn].copy()
                u_k = np.clip(u_vec[k * n_c : (k + 1) * n_c], 0.0, 1.0)
                fv[COUP_IDX] = LO_1J[COUP_IDX] + u_k * (HI_1J[COUP_IDX] - LO_1J[COUP_IDX])
                _apply_1j_phys(jn, fv, elec_map[jn], pmap)
        else:
            fv = diff_base_vec.copy()
            fv[DIFF_GN_IDX] = LO_DIFF[DIFF_GN_IDX] + np.clip(u_vec, 0.0, 1.0) * (HI_DIFF[DIFF_GN_IDX] - LO_DIFF[DIFF_GN_IDX])
            _apply_diff_phys(fv, elec_map[THUMB_DIFF_PAIR[0]], elec_map[THUMB_DIFF_PAIR[1]], pmap)
        return pmap

    base_vm_gn = UnifiedRevo3Model(policy_names, base_params, thumb_differential=thumb_differential)

    def _eval_batch_u(u_batch: list[np.ndarray]) -> list[np.ndarray]:
        pmaps = [_u_to_pmap(uv) for uv in u_batch]
        vms = [base_vm_gn.clone_updating_joints({jn: pm[jn] for jn in block_joints}) for pm in pmaps]
        # z_cache in rollout_batch_segments caches ZOH across all unperturbed delay columns!
        b_outs = UnifiedRevo3Model.rollout_batch_segments(
            vms, model, idx_map, segs, dq0_list,
            active_joint_ids=act_ids, use_residual_head=False, n_threads=workers, shared_delay=False,
        )
        res_vecs: list[np.ndarray] = []
        for pm, seg_outs in zip(pmaps, b_outs):
            parts = []
            n_segs_eff = 0
            for (q_s, dq_s, i_s), seg, dqf in zip(seg_outs, segs, dq_fds):
                t_rel = seg["t_state"] - seg["t_state"][0]
                v = np.flatnonzero(t_rel >= 0.25)[::2]
                if len(v) == 0:
                    continue
                sp = seg.get("split", "")
                w_seg = 1.45 if sp == "fit_chirp" else (1.35 if sp == "fit_multigain" else (0.75 if sp == "fit_steps" else 1.0))
                if not np.all(np.isfinite(q_s)):
                    q_c = np.nan_to_num(q_s, nan=3.0, posinf=3.0, neginf=-3.0)
                    dq_c = np.nan_to_num(dq_s, nan=30.0, posinf=30.0, neginf=-30.0)
                    i_c = np.nan_to_num(i_s, nan=2.0, posinf=2.0, neginf=-2.0)
                else:
                    q_c, dq_c, i_c = q_s, dq_s, i_s
                eq_raw = q_c[v][:, b_local_arr] - seg["q_meas"][v][:, b_global_arr]
                edq_raw = dq_c[v][:, b_local_arr] - dqf[v][:, b_global_arr]
                ei_raw = _pseudo_huber_vec(i_c[v][:, b_local_arr] - seg["effort_a"][v][:, b_global_arr], delta=0.22)
                inv_n = 1.0 / math.sqrt(max(1, eq_raw.size))
                parts.append(eq_raw.ravel() * (w_seg * inv_n))
                parts.append(edq_raw.ravel() * (0.010 * w_seg * inv_n))
                parts.append(ei_raw.ravel() * (0.022 * inv_n))
                n_segs_eff += 1

            sc = math.sqrt(max(1, n_segs_eff))
            priors = []
            for jn in block_joints:
                p = pm[jn]
                kt_nom, kt_sig = motor_family_kt_prior(jn)
                priors.append(sc * 0.022 * (math.log(p.k_t_nm_per_a / kt_nom) / kt_sig))
                priors.append(sc * 0.14 * p.b_mech_nm_s_per_rad)
                priors.append(sc * 0.014 * p.link_a1)
                priors.append(sc * 0.014 * p.link_a2)
                priors.append(sc * 0.012 * math.log(p.c_p_a_per_unit_rad / max(1e-4, elec_map[jn]["c_p_a_per_unit_rad"])))
                priors.append(sc * 0.045 * p.mu_load)
                priors.append(sc * 0.030 * p.k_elast_quad_nm_per_rad2)
                if elec_map[jn].get("has_sat_data", 0.0) <= 0.5:
                    priors.append(sc * 0.035 * ((p.i_cont_ratio - 0.92) / 0.10))
            parts.append(np.asarray(priors, dtype=np.float64))
            res_vecs.append(np.concatenate(parts))
        return res_vecs

    cache_r: dict[bytes, np.ndarray] = {}

    def fun_r(xv: np.ndarray) -> np.ndarray:
        kb = xv.tobytes()
        if kb not in cache_r:
            cache_r[kb] = _eval_batch_u([xv])[0]
        return cache_r[kb]

    def jac_r(xv: np.ndarray) -> np.ndarray:
        r0 = fun_r(xv)
        pert, hs = [], []
        for i in range(dim_b):
            xp = xv.copy()
            ei = float(eps_vec[i])
            h = ei if xp[i] + ei <= 1.0 else -ei
            xp[i] += h
            pert.append(xp)
            hs.append(h)
        rs = _eval_batch_u(pert)
        J = np.empty((len(r0), dim_b), dtype=np.float64)
        for i, (ri, h) in enumerate(zip(rs, hs)):
            J[:, i] = (ri - r0) / h
        return J

    res_gn = least_squares(
        fun_r, u0, jac=jac_r, method="trf", bounds=(0.0, 1.0),
        xtol=6e-4, ftol=4e-4, gtol=1e-4, max_nfev=max_nfev,
    )

    uf = np.clip(res_gn.x, 0.0, 1.0)
    out_p = _u_to_pmap(uf)

    # Analytical Laplace Posterior DR via Gauss-Newton Hessian (J^T J / s^2)^-1
    J_fin = res_gn.jac
    s2 = float(np.mean(res_gn.fun**2))
    H_reg = (J_fin.T @ J_fin) / max(s2, 1e-8) + 25.0 * np.eye(dim_b)
    try:
        cov_u = np.linalg.inv(H_reg)
    except np.linalg.LinAlgError:
        cov_u = 0.008 * np.eye(dim_b)
    cov_u = 0.5 * (cov_u + cov_u.T) + 1e-6 * np.eye(dim_b)
    try:
        L_u = np.linalg.cholesky(cov_u)
    except np.linalg.LinAlgError:
        L_u = np.diag(np.sqrt(np.clip(np.diag(cov_u), 1e-6, 0.05)))

    rng = np.random.default_rng(seed)
    z_mc = np.clip(rng.standard_normal((64, dim_b)), -2.5, 2.5)
    mc_draws: dict[str, list[np.ndarray]] = {jn: [] for jn in block_joints}
    for rz in z_mc:
        us = np.clip(uf + rz @ L_u.T, 0.0, 1.0)
        pm_s = _u_to_pmap(us)
        for jn in block_joints:
            pe = pm_s[jn]
            mc_draws[jn].append(np.log(np.maximum(1e-5, [
                pe.implicit_stiffness, pe.implicit_damping, pe.armature,
                max(1e-4, pe.implicit_frictionloss), pe.nominal_effort_limit_peak,
                max(1e-4, pe.k_elast_nm_per_rad),
            ])))

    posterior_dr = {}
    for jn in block_joints:
        arr = np.stack(mc_draws[jn], axis=0)
        cov6 = np.cov(arr, rowvar=False) + 1e-4 * np.eye(6)
        stds = np.sqrt(np.diag(cov6))
        cap = np.minimum(1.0, 0.20 / np.maximum(stds, 1e-6))
        cov6 = (cap[:, None] * cap[None, :]) * cov6 + 1e-5 * np.eye(6)
        chol6 = np.linalg.cholesky(cov6)
        posterior_dr[jn] = {
            "log_std6": [round(float(v), 5) for v in np.sqrt(np.diag(cov6))],
            "chol_log6": [[round(float(v), 6) for v in row] for row in chol6],
            "delay_jitter_std_ms": 2.2,
        }

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"  -> [GN Block {block_name:10s}] {elapsed:4.1f}s | "
            f"delays={[round(out_p[jn].delay_ms, 1) for jn in block_joints]} ms | "
            f"K_t={[round(out_p[jn].k_t_nm_per_a, 2) for jn in block_joints]} N·m/A | "
            f"mu_load={[round(out_p[jn].mu_load, 3) for jn in block_joints]}",
            flush=True,
        )
    return {jn: out_p[jn] for jn in block_joints}, posterior_dr, elapsed


def _fit_stage_c_residual_c_batch(
    jn: str,
    finger: str,
    model: mujoco.MjModel,
    idx_map: dict[str, np.ndarray],
    policy_names: list[str],
    base_params: dict[str, UnifiedJointParams],
    segs: list[dict[str, Any]],
    dq_fds: list[np.ndarray],
    *,
    val_segs_ext: list[dict[str, Any]] | None = None,
    val_dq_fds_ext: list[np.ndarray] | None = None,
    thumb_differential: bool,
    n_threads: int,
) -> tuple[tuple[float, ...], bool]:
    """Stage C: Validation-gated 8-basis bounded Lipschitz residual head using C-batch Jacobian."""
    act_fit_idx = [i for i, s in enumerate(segs) if _seg_has_joint(s, jn)]
    if not act_fit_idx:
        return (0.0,) * 8, False
    segs_j = [segs[i] for i in act_fit_idx]
    dq_j = [dq_fds[i] for i in act_fit_idx]

    if val_segs_ext:
        act_va_idx = [i for i, s in enumerate(val_segs_ext) if _seg_has_joint(s, jn)]
    else:
        act_va_idx = []

    if val_segs_ext and val_dq_fds_ext and act_va_idx:
        tr_segs = segs_j
        tr_dq0 = [d[0] for d in dq_j]
        va_segs = [val_segs_ext[i] for i in act_va_idx]
        va_dq0 = [val_dq_fds_ext[i][0] for i in act_va_idx]
    else:
        tr_idx = [i for i, s in enumerate(segs_j) if s.get("split", "") in ("fit_quasistatic", "fit_chirp", "fit_steps")]
        va_idx = [i for i, s in enumerate(segs_j) if s.get("split", "") in ("fit_multigain", "fit_50hz_velff", "validation")]
        if not tr_idx or not va_idx:
            return (0.0,) * 8, False
        tr_segs = [segs_j[i] for i in tr_idx]
        tr_dq0 = [dq_j[i][0] for i in tr_idx]
        va_segs = [segs_j[i] for i in va_idx]
        va_dq0 = [dq_j[i][0] for i in va_idx]

    name_to_i = {n: i for i, n in enumerate(policy_names)}
    act_ids = tuple(name_to_i[x] for x in FINGER_JOINTS[finger])
    ji = name_to_i[jn]
    loc_j = act_ids.index(ji)

    cap_nm = float(min(0.045, 0.12 * base_params[jn].k_t_nm_per_a * max(base_params[jn].i_max_pos_a, base_params[jn].i_max_neg_a)))

    base_vm_c = UnifiedRevo3Model(policy_names, base_params, thumb_differential=thumb_differential)

    def _make_vm(w8: np.ndarray) -> UnifiedRevo3Model:
        pj = copy.copy(base_params[jn])
        pj.res_cap_nm = cap_nm
        pj.res_weights = tuple(float(x) for x in w8)
        return base_vm_c.clone_updating_joints({jn: pj})

    def _eval_va(w8: np.ndarray) -> float:
        b_out = UnifiedRevo3Model.rollout_batch_segments(
            [_make_vm(w8)], model, idx_map, va_segs, va_dq0,
            active_joint_ids=act_ids, use_residual_head=True, n_threads=n_threads, shared_delay=True,
        )[0]
        sq, nt = 0.0, 0
        for (q_s, _, _), seg in zip(b_out, va_segs):
            v = (seg["t_state"] - seg["t_state"][0]) >= 0.25
            eq = q_s[v, loc_j] - seg["q_meas"][v, ji]
            sq += float(np.sum(eq * eq))
            nt += int(np.sum(v))
        return math.sqrt(sq / max(1, nt))

    def _batch_res_tr(ws: list[np.ndarray]) -> list[np.ndarray]:
        vms = [_make_vm(w) for w in ws]
        b_outs = UnifiedRevo3Model.rollout_batch_segments(
            vms, model, idx_map, tr_segs, tr_dq0,
            active_joint_ids=act_ids, use_residual_head=True, n_threads=n_threads, shared_delay=True,
        )
        out_r = []
        for w, seg_outs in zip(ws, b_outs):
            parts, nt = [], 0
            for (q_s, _, _), seg in zip(seg_outs, tr_segs):
                t_rel = seg["t_state"] - seg["t_state"][0]
                v = np.flatnonzero(t_rel >= 0.25)[::2]
                eq = np.nan_to_num(q_s[v, loc_j] - seg["q_meas"][v, ji], nan=2.0)
                parts.append(eq)
                nt += len(eq)
            parts.append(math.sqrt(max(1, nt)) * 0.015 * w)
            out_r.append(np.concatenate(parts))
        return out_r

    cache_c: dict[bytes, np.ndarray] = {}

    def fun_c(w8: np.ndarray) -> np.ndarray:
        kb = w8.tobytes()
        if kb not in cache_c:
            cache_c[kb] = _batch_res_tr([w8])[0]
        return cache_c[kb]

    def jac_c(w8: np.ndarray) -> np.ndarray:
        r0 = fun_c(w8)
        pert, hs = [], []
        for i in range(8):
            wp = w8.copy()
            h = 0.01 if wp[i] + 0.01 <= 1.5 else -0.01
            wp[i] += h
            pert.append(wp)
            hs.append(h)
        rs = _batch_res_tr(pert)
        J = np.empty((len(r0), 8), dtype=np.float64)
        for i, (ri, h) in enumerate(zip(rs, hs)):
            J[:, i] = (ri - r0) / h
        return J

    va_before = _eval_va(np.zeros(8, dtype=np.float64))
    res = least_squares(fun_c, np.zeros(8, dtype=np.float64), jac=jac_c, bounds=(-1.5, 1.5), method="trf", max_nfev=3, xtol=2e-3, ftol=2e-3)
    w_cand = np.clip(res.x, -1.5, 1.5)
    if _eval_va(w_cand) < va_before - 1e-4:
        return tuple(float(x) for x in w_cand), True
    return (0.0,) * 8, False


def fit_unified_21dof(
    fit_by_finger: dict[str, list[dict[str, Any]]],
    *,
    val_by_finger: dict[str, list[dict[str, Any]]] | None = None,
    xml_path: Path | str | None = None,
    policy_names: list[str] | tuple[str, ...] = POLICY_JOINT_NAMES,
    serial_number: str = "unknown",
    dt: float = 0.002,
    workers: int | None = None,
    cma_gens: int = 12,
    gn_nfev: int = 6,
    run_stage_c: bool = True,
    thumb_differential: bool = True,
    verbose: bool = True,
) -> tuple[UnifiedConfig, dict[str, Any]]:
    """Run the complete 3-stage `Revo3-Unified-SysID` v3 hybrid fitter across all 21 DoFs."""
    for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(_k, "1")

    t0 = time.perf_counter()
    get_unified_c_lib(mujoco)  # Compile/load native C kernel once on main thread before spawning workers
    n_workers = int(workers or min(24, os.cpu_count() or 8))
    jnames = list(policy_names)
    model_fit = compile_revo3_model(xml_path, align_hw_limits=True, dt=dt)
    idx_map = build_model_index(model_fit, jnames)

    t_a = time.perf_counter()
    elec_map = fit_stage_a_electrical(jnames, fit_by_finger, thumb_differential=thumb_differential, workers=n_workers)
    t_a_s = time.perf_counter() - t_a
    if verbose:
        print(
            f"  [Stage A] Electrical dual-phase (CMA-ES + pseudo-Huber) done in {t_a_s:.1f}s | "
            f"open-loop I_Huber={np.mean([v['elec_openloop_rmse_a']*1000 for v in elec_map.values()]):.1f} mA",
            flush=True,
        )

    t_b1 = time.perf_counter()
    inv_seed = fit_stage_b1_inverse_seed(model_fit, idx_map, jnames, fit_by_finger)
    t_b1_s = time.perf_counter() - t_b1
    if verbose:
        print(f"  [Stage B1] SI mj_inverse seed done in {t_b1_s:.1f}s", flush=True)

    _def_elec = {
        "delay_ms": 22.0, "d_cmd_elec_ms": 14.0, "current_obs_lead_ms": 8.0,
        "tau_elec_s": 0.004, "i_bias_a": 0.0, "c_p_a_per_unit_rad": 1.0,
        "c_d_a_per_unit_rads": 0.30, "vel_mult": 1.0, "i_max_pos_a": 1.4,
        "i_max_neg_a": 1.4, "k_emf_a_per_rads": 0.015, "elec_openloop_rmse_a": 0.0,
    }
    params_map: dict[str, UnifiedJointParams] = {}
    for jn in jnames:
        lo_d, hi_d = HW_LIMITS_DEG[jn]
        er = elec_map.setdefault(jn, dict(_def_elec))
        inv_seed.setdefault(jn, dict(armature=1.2e-3, b_mech=0.003, tau_c=0.015, k_elast=0.02, q_rest=0.05))
        params_map[jn] = UnifiedJointParams(
            q_lo_rad=math.radians(lo_d), q_hi_rad=math.radians(hi_d),
            delay_ms=er["delay_ms"], current_obs_lead_ms=er["current_obs_lead_ms"],
            tau_elec_s=er["tau_elec_s"], i_bias_a=er["i_bias_a"],
            c_p_a_per_unit_rad=er["c_p_a_per_unit_rad"], c_d_a_per_unit_rads=er["c_d_a_per_unit_rads"],
            vel_mult=er["vel_mult"], i_max_pos_a=er["i_max_pos_a"], i_max_neg_a=er["i_max_neg_a"],
            k_emf_a_per_rads=er["k_emf_a_per_rads"],
        )

    dq_by_finger = {
        fg: [np.gradient(s["q_meas"], s["t_state"], axis=0) for s in segs]
        for fg, segs in fit_by_finger.items()
    }

    # Pre-compile machine-precision (< 1.5e-14 rad) single-finger submodels (`nv=4..5` instead of `21`) once on main thread
    fg_names_map: dict[str, list[str]] = {}
    fg_sub_model: dict[str, mujoco.MjModel] = {}
    fg_sub_idx: dict[str, dict[str, np.ndarray]] = {}
    fg_fit_sub: dict[str, list[dict[str, Any]]] = {}
    fg_dq_sub: dict[str, list[np.ndarray]] = {}
    for fg in FINGER_ORDER:
        if not fit_by_finger.get(fg):
            continue
        sub_j = [jn for jn in FINGER_JOINTS[fg] if jn in jnames]
        if len(sub_j) != len(FINGER_JOINTS[fg]):
            fg_names_map[fg] = jnames
            fg_sub_model[fg] = model_fit
            fg_sub_idx[fg] = idx_map
            fg_fit_sub[fg] = fit_by_finger[fg]
            fg_dq_sub[fg] = dq_by_finger[fg]
        else:
            fg_names_map[fg] = sub_j
            fg_sub_model[fg] = compile_revo3_model(xml_path, align_hw_limits=True, dt=dt, keep_joints=sub_j)
            fg_sub_idx[fg] = build_model_index(fg_sub_model[fg], sub_j)
            fg_fit_sub[fg], fg_dq_sub[fg] = _slice_segs_for_joints(fit_by_finger[fg], dq_by_finger[fg], jnames, sub_j)

    t_b2a = time.perf_counter()
    base_vecs: dict[str, np.ndarray] = {}
    diff_base_vec: np.ndarray | None = None
    b2a_tasks: list[tuple[int, str, str]] = []
    if fit_by_finger.get("thumb"):
        thumb_jointly_excited = any(
            _seg_has_joint(s, THUMB_DIFF_PAIR[0]) and _seg_has_joint(s, "right_thumb_MCP_joint")
            for s in fit_by_finger["thumb"]
        )
        if thumb_differential and not thumb_jointly_excited:
            b2a_tasks.append((0, "thumb", "diff"))
            b2a_tasks.append((1, "thumb", "std"))
        else:
            b2a_tasks.append((0, "thumb", "all"))
    for idx_f, fg in enumerate(FINGER_ORDER):
        if fg != "thumb" and fit_by_finger.get(fg):
            b2a_tasks.append((idx_f + 2, fg, "all"))

    n_f_par = max(1, min(len(b2a_tasks), max(1, n_workers // 3)))
    nt_per_f = max(2, n_workers // n_f_par)

    def _run_one_finger_b2a(item: tuple[int, str, str]) -> dict[str, Any]:
        idx_f, fg, omode = item
        m_priv = copy.deepcopy(fg_sub_model[fg])
        sub_j = fg_names_map[fg]
        pm_snap = {k: copy.copy(params_map[k]) for k in sub_j}
        segs_priv = [dict(s, _zoh_cache={}) for s in fg_fit_sub[fg]]
        return _fit_finger_stage_b2a_c_batch(
            fg, m_priv, m_priv, fg_sub_idx[fg], sub_j, pm_snap, elec_map, inv_seed,
            segs_priv, fg_dq_sub[fg],
            cma_gens=cma_gens, seed_base=500 + 10 * idx_f,
            n_threads=nt_per_f, thumb_differential=thumb_differential, only_mode=omode,
        )

    with ThreadPoolExecutor(max_workers=n_f_par) as ex_f:
        b2a_results = list(ex_f.map(_run_one_finger_b2a, b2a_tasks))

    for res in b2a_results:
        base_vecs.update(res["vecs"])
        if res["diff_vec"] is not None:
            diff_base_vec = res["diff_vec"]
        params_map.update(res["params"])
    t_b2a_s = time.perf_counter() - t_b2a
    if verbose:
        print(
            f"  [Stage B2-a] 2-level C-pthread coarse-to-fine CMA-ES + C-batch polish done in {t_b2a_s:.1f}s | "
            f"mean delay={np.mean([p.delay_ms for p in params_map.values()]):.1f} ms",
            flush=True,
        )

    t_b2b = time.perf_counter()
    # Group the 6 GN blocks into 5 independent finger chains (`thumb_dist -> thumb_diff` runs sequentially on thumb)
    finger_block_chains: list[list[tuple[str, str, list[str], str, int]]] = [
        [("little", "little", list(FINGER_JOINTS["little"]), "std", 601)],
        [("ring", "ring", list(FINGER_JOINTS["ring"]), "std", 602)],
        [("middle", "middle", list(FINGER_JOINTS["middle"]), "std", 603)],
        [("index", "index", list(FINGER_JOINTS["index"]), "std", 604)],
        [
            ("thumb_dist", "thumb", ["right_thumb_MCP_joint", "right_thumb_PIP_joint", "right_thumb_DIP_joint"], "std", 605),
            ("thumb_diff", "thumb", list(THUMB_DIFF_PAIR), "diff", 606),
        ],
    ]
    active_chains = [ch for ch in finger_block_chains if fit_by_finger.get(ch[0][1])]
    n_gn_par = max(1, min(len(active_chains), max(1, n_workers // 3)))
    nt_per_gn = max(2, n_workers // n_gn_par)

    def _run_gn_chain(chain: list[tuple[str, str, list[str], str, int]]) -> tuple[dict[str, UnifiedJointParams], dict[str, dict[str, Any]]]:
        fg = chain[0][1]
        m_priv = copy.deepcopy(fg_sub_model[fg])
        sub_j = fg_names_map[fg]
        pm_chain = {k: copy.copy(params_map[k]) for k in sub_j}
        segs_chain = [dict(s, _zoh_cache={}) for s in fg_fit_sub[fg]]
        dqs_chain = fg_dq_sub[fg]
        fitted_acc: dict[str, UnifiedJointParams] = {}
        pdr_acc: dict[str, dict[str, Any]] = {}
        for bname, _, bjoints, mode, sd in chain:
            segs_b, dqs_b = segs_chain, dqs_chain
            if bname == "thumb_dist":
                idx_f = [i for i, s in enumerate(segs_b) if _seg_has_joint(s, "right_thumb_MCP_joint", "planD")]
                if idx_f:
                    segs_b, dqs_b = [segs_b[i] for i in idx_f], [dqs_b[i] for i in idx_f]
            elif bname == "thumb_diff":
                idx_f = [i for i, s in enumerate(segs_b) if _seg_has_joint(s, THUMB_DIFF_PAIR[0], "planT")]
                if idx_f:
                    segs_b, dqs_b = [segs_b[i] for i in idx_f], [dqs_b[i] for i in idx_f]
            fitted_b, pdr_b, _ = polish_block_gn(
                bname, fg, bjoints, mode, base_vecs, diff_base_vec, segs_b, dqs_b,
                m_priv, fg_sub_idx[fg], sub_j, pm_chain, elec_map,
                thumb_differential=thumb_differential, workers=nt_per_gn, max_nfev=gn_nfev, seed=sd, verbose=verbose,
            )
            pm_chain.update(fitted_b)
            fitted_acc.update(fitted_b)
            pdr_acc.update(pdr_b)
        return fitted_acc, pdr_acc

    posterior_dr: dict[str, dict[str, Any]] = {}
    if active_chains:
        with ThreadPoolExecutor(max_workers=n_gn_par) as ex_gn:
            gn_results = list(ex_gn.map(_run_gn_chain, active_chains))
        for fitted_c, pdr_c in gn_results:
            params_map.update(fitted_c)
            posterior_dr.update(pdr_c)
    t_b2b_s = time.perf_counter() - t_b2b

    n_res_acc = 0
    t_c_s = 0.0
    if run_stage_c:
        t_c = time.perf_counter()
        c_tasks = [
            (jn, next(f for f, jls in FINGER_JOINTS.items() if jn in jls))
            for jn in jnames
            if fit_by_finger.get(next(f for f, jls in FINGER_JOINTS.items() if jn in jls))
        ]
        n_c_par = max(1, min(6, len(c_tasks), max(1, n_workers // 3)))
        nt_per_c = max(2, n_workers // n_c_par)
        pm_frozen = {k: copy.copy(v) for k, v in params_map.items()}

        fg_val_sub: dict[str, list[dict[str, Any]]] = {}
        fg_val_dq_sub: dict[str, list[np.ndarray]] = {}
        if val_by_finger:
            for fg, v_segs in val_by_finger.items():
                if v_segs and fg in fg_names_map:
                    v_dqs = [np.gradient(s["q_meas"], s["t_state"], axis=0) for s in v_segs]
                    if fg_names_map[fg] == jnames:
                        fg_val_sub[fg], fg_val_dq_sub[fg] = v_segs, v_dqs
                    else:
                        fg_val_sub[fg], fg_val_dq_sub[fg] = _slice_segs_for_joints(v_segs, v_dqs, jnames, fg_names_map[fg])

        def _run_one_joint_c(item: tuple[str, str]) -> tuple[str, tuple[float, ...], bool]:
            jn_c, fg_c = item
            m_priv = copy.deepcopy(fg_sub_model[fg_c])
            sub_j = fg_names_map[fg_c]
            pm_sub_c = {k: copy.copy(pm_frozen[k]) for k in sub_j}
            segs_c_priv = [dict(s, _zoh_cache={}) for s in fg_fit_sub[fg_c]]
            val_c_priv = [dict(s, _zoh_cache={}) for s in fg_val_sub[fg_c]] if (val_by_finger and fg_c in fg_val_sub) else None
            w8_c, acc_c = _fit_stage_c_residual_c_batch(
                jn_c, fg_c, m_priv, fg_sub_idx[fg_c], sub_j, pm_sub_c,
                segs_c_priv, fg_dq_sub[fg_c],
                val_segs_ext=val_c_priv,
                val_dq_fds_ext=fg_val_dq_sub.get(fg_c) if val_by_finger else None,
                thumb_differential=thumb_differential, n_threads=nt_per_c,
            )
            return jn_c, w8_c, acc_c

        with ThreadPoolExecutor(max_workers=n_c_par) as ex_c:
            c_results = list(ex_c.map(_run_one_joint_c, c_tasks))

        for jn_c, w8, acc in c_results:
            p = params_map[jn_c]
            p.res_cap_nm = float(min(0.045, 0.12 * p.k_t_nm_per_a * max(p.i_max_pos_a, p.i_max_neg_a)))
            p.res_weights = w8
            if acc:
                n_res_acc += 1
        t_c_s = time.perf_counter() - t_c
        if verbose:
            print(f"  [Stage C] 2-level C-pthread gated residual done in {t_c_s:.1f}s | accepted={n_res_acc}/21", flush=True)

    stats = {
        "total_fit_s": round(time.perf_counter() - t0, 1),
        "stage_a_s": round(t_a_s, 1),
        "stage_b1_s": round(t_b1_s, 1),
        "stage_b2a_cma_s": round(t_b2a_s, 1),
        "stage_b2b_gn_s": round(t_b2b_s, 1),
        "stage_c_s": round(t_c_s, 1),
        "residual_accepted": n_res_acc,
        "cma_gens": int(cma_gens),
        "gn_nfev": int(gn_nfev),
    }
    cfg = UnifiedConfig(
        side="right",
        serial_number=serial_number,
        fit_mujoco_dt_s=float(dt),
        gravity=DEFAULT_GRAVITY.tolist(),
        thumb_differential=thumb_differential,
        thumb_T=T_DIFF_45.tolist(),
        joint_names=jnames,
        joints=params_map,
        posterior_dr=posterior_dr,
        metadata={"fit_stats": stats},
    )
    return cfg, stats


def evaluate_config_on_segments(
    config: UnifiedConfig,
    segments: dict[str, dict[str, Any]],
    *,
    xml_path: Path | str | None = None,
    dt: float = 0.002,
    use_residual_head: bool = True,
) -> dict[str, dict[str, Any]]:
    """Evaluate a `UnifiedConfig` across all named trajectory segments in parallel via C `pthread` batch rollouts."""
    if not segments:
        return {}
    model = compile_revo3_model(xml_path, align_hw_limits=True, dt=dt, gravity=config.gravity)
    idx_map = build_model_index(model, config.joint_names)
    vm = UnifiedRevo3Model.from_config(config)
    name_to_i = {n: i for i, n in enumerate(config.joint_names)}

    # Group segments by `tuple(act_ids)` so each finger's trajectories run concurrently in C pthreads with exact active sets
    groups_by_act: dict[tuple[int, ...], list[tuple[str, dict[str, Any], np.ndarray]]] = {}
    for sname, seg in segments.items():
        ts = seg["t_state"]
        dq_fd = np.gradient(seg["q_meas"], ts, axis=0)
        act_tuple = tuple(name_to_i[jn] for jn in seg["active_joints"])
        groups_by_act.setdefault(act_tuple, []).append((sname, seg, dq_fd[0]))

    rollout_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for act_tuple, items in groups_by_act.items():
        grp_segs = [it[1] for it in items]
        grp_dq0 = [it[2] for it in items]
        b_res = UnifiedRevo3Model.rollout_batch_segments(
            [vm], model, idx_map, grp_segs, grp_dq0,
            active_joint_ids=act_tuple, use_residual_head=use_residual_head, shared_delay=True,
        )[0]
        for (sname, _, _), (q_act, dq_act, i_act) in zip(items, b_res):
            rollout_map[sname] = (q_act, dq_act, i_act)

    out: dict[str, dict[str, Any]] = {}
    for sname, seg in segments.items():
        ts = seg["t_state"]
        act_ids = [name_to_i[jn] for jn in seg["active_joints"]]
        q_act, dq_act, i_act = rollout_map[sname]
        v = (ts - ts[0]) >= 0.25
        if not (np.all(np.isfinite(q_act)) and np.all(np.isfinite(dq_act)) and np.all(np.isfinite(i_act))):
            nan_v = float("nan")
            out[sname] = {
                "rmse_deg": nan_v,
                "p95_deg": nan_v,
                "max_deg": nan_v,
                "dq_rmse_dps": nan_v,
                "current_rmse_ma": nan_v,
                "current_r2": nan_v,
                "per_joint": {
                    config.joint_names[ji]: {
                        "rmse_deg": nan_v,
                        "p95_deg": nan_v,
                        "max_deg": nan_v,
                        "current_rmse_ma": nan_v,
                    }
                    for ji in act_ids
                },
            }
            continue
        eq_deg = np.rad2deg(q_act[v] - seg["q_meas"][v][:, act_ids])
        edq_dps = np.rad2deg(dq_act[v] - seg["dq_meas"][v][:, act_ids])
        ei_ma = 1000.0 * (i_act[v] - seg["effort_a"][v][:, act_ids])
        ir_ma = 1000.0 * seg["effort_a"][v][:, act_ids]
        ss_res = float(np.sum(ei_ma**2))
        ss_tot = float(np.sum((ir_ma - np.mean(ir_ma, axis=0, keepdims=True)) ** 2))

        per_joint = {}
        for loc, ji in enumerate(act_ids):
            jn = config.joint_names[ji]
            per_joint[jn] = {
                "rmse_deg": round(float(np.sqrt(np.mean(eq_deg[:, loc] ** 2))), 3),
                "p95_deg": round(float(np.percentile(np.abs(eq_deg[:, loc]), 95)), 3),
                "max_deg": round(float(np.max(np.abs(eq_deg[:, loc]))), 3),
                "current_rmse_ma": round(float(np.sqrt(np.mean(ei_ma[:, loc] ** 2))), 1),
            }
        out[sname] = {
            "rmse_deg": float(np.sqrt(np.mean(eq_deg**2))),
            "p95_deg": float(np.percentile(np.abs(eq_deg), 95)),
            "max_deg": float(np.max(np.abs(eq_deg))),
            "dq_rmse_dps": float(np.sqrt(np.mean(edq_dps**2))),
            "current_rmse_ma": float(np.sqrt(np.mean(ei_ma**2))),
            "current_r2": float(1.0 - ss_res / max(ss_tot, 1e-6)),
            "per_joint": per_joint,
        }
    return out


def run_fit_pipeline(
    dataset_path: Path | str | Sequence[Path | str],
    out_dir: Path | str,
    *,
    xml_path: Path | str | None = None,
    usd_path: Path | str | None = None,
    dt: float = 0.002,
    workers: int | None = None,
    cma_gens: int = 12,
    gn_nfev: int = 6,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
    standalone: bool = False,
    distill_native: bool = False,
) -> tuple[UnifiedConfig, dict[str, Path]]:
    """End-to-end fit + evaluate + export on one or multiple `.npz` and/or 50 Hz `manifest.json` datasets."""
    is_multi = not isinstance(dataset_path, (Path, str)) and len(dataset_path) > 1
    single_ds = Path(dataset_path[0] if not isinstance(dataset_path, (Path, str)) else dataset_path).expanduser().resolve()

    if is_multi:
        fit_by_finger, all_segs, serial = load_combined_datasets(list(dataset_path))
        cfg, _ = fit_unified_21dof(
            fit_by_finger, xml_path=xml_path, serial_number=serial,
            dt=dt, workers=workers, cma_gens=cma_gens, gn_nfev=gn_nfev, run_stage_c=True,
        )
        npz_ho = {k: v for k, v in all_segs.items() if any(k.endswith(suf) for suf in ("_holdout", "_ood_steps", "_ood_damped_gain", "_ood_backlash", "_multigain"))}
        if npz_ho:
            ev_2ms = evaluate_config_on_segments(cfg, npz_ho, xml_path=xml_path, dt=0.002)
            ev_12ms = evaluate_config_on_segments(cfg, npz_ho, xml_path=xml_path, dt=0.0125)
            groups = {
                "unseen_holdout_5finger": [f"{f}_holdout" for f in FINGER_ORDER],
                "unseen_ood_fast_steps": [f"{f}_ood_steps" for f in FINGER_ORDER],
                "unseen_ood_damped_gain": [f"{f}_ood_damped_gain" for f in FINGER_ORDER],
                "unseen_ood_backlash": [f"{f}_ood_backlash" for f in FINGER_ORDER],
                "fit_multigain": [f"{f}_multigain" for f in FINGER_ORDER],
            }
            cfg.metadata["benchmark_scoreboard_2ms"] = {g: summarize_split_metrics(ev_2ms, sl) for g, sl in groups.items()}
            cfg.metadata["benchmark_scoreboard_12p5ms"] = {g: summarize_split_metrics(ev_12ms, sl) for g, sl in groups.items()}
        man_ho = {k: v for k, v in all_segs.items() if v.get("split") == "holdout_gain"}
        if man_ho:
            ev_ho = evaluate_config_on_segments(cfg, man_ho, xml_path=xml_path, dt=0.001, use_residual_head=False)
            cfg.metadata["heldout_gain_summary"] = summarize_split_metrics(ev_ho, list(ev_ho.keys()))
    elif is_bundled_npz_dataset(single_ds):
        meta, raw = load_npz_dataset(single_ds)
        segs = ensure_disjoint_holdout_splits(raw)
        fit_by_finger = {
            fg: [
                segs[s]
                for s in (
                    f"{fg}_quasistatic_backlash", f"{fg}_chirp_multisine",
                    f"{fg}_steps_saturation", f"{fg}_multigain", f"{fg}_highrate50hz_velff",
                )
                if s in segs
            ]
            for fg in FINGER_ORDER
        }
        cfg, _ = fit_unified_21dof(
            fit_by_finger, xml_path=xml_path, serial_number=str(meta.get("serial_number", "unknown")),
            dt=dt, workers=workers, cma_gens=cma_gens, gn_nfev=gn_nfev, run_stage_c=True,
        )
        ev_2ms = evaluate_config_on_segments(cfg, segs, xml_path=xml_path, dt=0.002)
        ev_12ms = evaluate_config_on_segments(cfg, segs, xml_path=xml_path, dt=0.0125)
        groups = {
            "unseen_holdout_5finger": [f"{f}_holdout" for f in FINGER_ORDER],
            "unseen_ood_fast_steps": [f"{f}_ood_steps" for f in FINGER_ORDER],
            "unseen_ood_damped_gain": [f"{f}_ood_damped_gain" for f in FINGER_ORDER],
            "unseen_ood_backlash": [f"{f}_ood_backlash" for f in FINGER_ORDER],
            "fit_multigain": [f"{f}_multigain" for f in FINGER_ORDER],
        }
        cfg.metadata["benchmark_scoreboard_2ms"] = {g: summarize_split_metrics(ev_2ms, sl) for g, sl in groups.items()}
        cfg.metadata["benchmark_scoreboard_12p5ms"] = {g: summarize_split_metrics(ev_12ms, sl) for g, sl in groups.items()}
    else:
        fit_by_finger, val_by_finger, ho_by_finger = load_manifest_dataset(single_ds)
        serial = extract_manifest_serial(single_ds)
        cfg, _ = fit_unified_21dof(
            fit_by_finger, val_by_finger=val_by_finger, xml_path=xml_path, serial_number=serial,
            dt=dt, workers=workers, cma_gens=cma_gens, gn_nfev=gn_nfev, run_stage_c=True,
        )
        ho_segs = {s["name"]: s for sl in ho_by_finger.values() for s in sl}
        va_segs = {s["name"]: s for sl in val_by_finger.values() for s in sl}
        if ho_segs:
            ev_ho_1 = evaluate_config_on_segments(cfg, ho_segs, xml_path=xml_path, dt=0.001)
            ev_ho_2 = evaluate_config_on_segments(cfg, ho_segs, xml_path=xml_path, dt=0.002)
            ev_ho_12 = evaluate_config_on_segments(cfg, ho_segs, xml_path=xml_path, dt=0.0125)
            cfg.metadata["heldout_gain_summary"] = summarize_split_metrics(ev_ho_1, list(ev_ho_1.keys()))
            cfg.metadata["heldout_gain_summary_2ms"] = summarize_split_metrics(ev_ho_2, list(ev_ho_2.keys()))
            cfg.metadata["heldout_gain_summary_12p5ms"] = summarize_split_metrics(ev_ho_12, list(ev_ho_12.keys()))
        if va_segs:
            ev_va_1 = evaluate_config_on_segments(cfg, va_segs, xml_path=xml_path, dt=0.001)
            ev_va_2 = evaluate_config_on_segments(cfg, va_segs, xml_path=xml_path, dt=0.002)
            ev_va_12 = evaluate_config_on_segments(cfg, va_segs, xml_path=xml_path, dt=0.0125)
            cfg.metadata["validation_summary"] = summarize_split_metrics(ev_va_1, list(ev_va_1.keys()))
            cfg.metadata["validation_summary_2ms"] = summarize_split_metrics(ev_va_2, list(ev_va_2.keys()))
            cfg.metadata["validation_summary_12p5ms"] = summarize_split_metrics(ev_va_12, list(ev_va_12.keys()))

    exported = export_all_assets(
        cfg, out_dir, xml_path=xml_path, usd_path=usd_path,
        kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt, standalone=standalone,
        distill_native=distill_native,
    )
    return cfg, exported
