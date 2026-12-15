"""Auto-compiled native `gcc/clang -O3 -lpthread` C rollout & batch-parallel kernel for `revo3-unified-sysid`.

Combines:
  1. Gain-consistent `mjINT_IMPLICITFAST` implicit-explicit (IMEX) splitting for unconditional
     stability from `dt = 1 ms` up to coarse RL `dt = 12.5 ms` (including implicitized tangent
     stiffness for nonlinear silicone-skin flexion hardening).
  2. Exact symmetric 45-degree orthonormal thumb differential transmission `T_DIFF_45` on
     `CMP / CMR`: motor-space MIT current law, `i^2*t` thermal limiter, Back-EMF droop,
     1st-order electrical filter, asymmetric Coulomb + Stribeck + load-dependent gear friction,
     and play backlash mapped back to joint torques and virtual joint currents via `T^T`.
  3. Four-bar linkage Jacobian modulation `r(q)`, load-dependent gear/pin friction `mu_load * |tau_mot|`,
     nonlinear flexion silicone-skin folding stiffness `k_quad * max(0, q - q_knee)^2`,
     Prandtl-Ishlinskii play backlash, and optional bounded Lipschitz residual head.
  4. Lock-free POSIX `pthread` batch parallel rollout (`rollout_batch_unified_c`) utilizing all CPU
     cores in C without GIL or multiprocessing fork overhead (~8-15x faster 21-DoF SysID fitting).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

from .paths import package_dir, user_cache_dir

_C_SOURCE = r"""
#include <mujoco/mujoco.h>
#include <math.h>
#include <stddef.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define REVO3_EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#define REVO3_EXPORT
#endif
#pragma STDC FP_CONTRACT OFF

static inline double clipd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

REVO3_EXPORT void iir1_variable_dt_c(
    const double* x,
    const double* alphas,
    int n,
    double* out
) {
    if (n <= 0) {
        return;
    }
    double pv = x[0];
    out[0] = pv;
    for (int i = 1; i < n; ++i) {
        pv += alphas[i - 1] * (x[i] - pv);
        out[i] = pv;
    }
}

REVO3_EXPORT void rollout_unified_fusion_c(
    mjModel* m, mjData* d,
    int n_sim, int k_act,
    int has_diff, int diff_c0, int diff_c1,
    const double* t_diff,
    const int* qadr, const int* dof, const int* aid,
    const double* qc_flat, const double* dqc_flat,
    const double* kpc_flat, const double* kdc_flat,
    const double* ib, const double* cp, const double* cd, const double* vmult,
    const double* imp, const double* imn,
    const double* icr, const double* tau_i2t,
    const double* kemf, const double* alpha_e,
    const double* kt, const double* a1, const double* a2,
    const double* qmid, const double* qhalf,
    const double* bm, const double* tcp, const double* tcn,
    const double* tst, const double* vst, const double* vs,
    const double* ifric, const double* bl, const double* kh,
    const double* muload, const double* kquad, const double* qknee,
    const double* rcap, const double* rw_flat, const int* has_res,
    double* q_out, double* dq_out, double* i_out
) {
    if (n_sim <= 0 || k_act <= 0 || k_act > 32) {
        return;
    }
    const double dt = m->opt.timestep;
    const double inv_3 = 1.0 / 3.0;
    const double pi_c = 3.14159265358979323846;
    const double T00 = t_diff ? t_diff[0] : 0.70710678118654752440;
    const double T01 = t_diff ? t_diff[1] : 0.70710678118654752440;
    const double T10 = t_diff ? t_diff[2] : 0.70710678118654752440;
    const double T11 = t_diff ? t_diff[3] : -0.70710678118654752440;

    double q_prev[32];
    double z_play[32];
    double i_act[32];
    double s_therm[32];
    double ic_sq[32];
    double denom_th[32];
    int use_th[32];

    for (int c = 0; c < k_act; ++c) {
        m->actuator_forcelimited[aid[c]] = 0;
        z_play[c] = 0.0;
        s_therm[c] = 0.0;
        const double i_avg = 0.5 * (imp[c] + imn[c]);
        const double r_c = clipd(icr[c], 0.25, 1.0);
        if (r_c < 0.999 && tau_i2t[c] > 1e-4) {
            use_th[c] = 1;
            const double ic = r_c * i_avg;
            ic_sq[c] = ic * ic;
            const double ip2 = i_avg * i_avg;
            denom_th[c] = fmax((ip2 - ic_sq[c]) * tau_i2t[c], 1e-7);
        } else {
            use_th[c] = 0;
            ic_sq[c] = 0.0;
            denom_th[c] = 1.0;
        }
    }

    for (int c = 0; c < k_act; ++c) {
        const double q0 = d->qpos[qadr[c]];
        const double dq0 = d->qvel[dof[c]];
        q_out[c] = q0;
        dq_out[c] = dq0;
        if (has_diff && (c == diff_c0 || c == diff_c1)) {
            continue;
        }
        q_prev[c] = q0;
        const double ides0 = ib[c] + cp[c] * kpc_flat[c] * (qc_flat[c] - q0)
                           + cd[c] * kdc_flat[c] * (vmult[c] * dqc_flat[c] - dq0);
        const double i0 = clipd(ides0, -imn[c], imp[c]);
        i_act[c] = i0;
        i_out[c] = i0;
    }

    if (has_diff && diff_c0 >= 0 && diff_c1 >= 0) {
        const double q0_0 = d->qpos[qadr[diff_c0]];
        const double q0_1 = d->qpos[qadr[diff_c1]];
        const double dq0_0 = d->qvel[dof[diff_c0]];
        const double dq0_1 = d->qvel[dof[diff_c1]];
        const double qp = T00 * q0_0 + T01 * q0_1;
        const double qm = T10 * q0_0 + T11 * q0_1;
        const double dqp = T00 * dq0_0 + T01 * dq0_1;
        const double dqm = T10 * dq0_0 + T11 * dq0_1;
        const double qcp = T00 * qc_flat[diff_c0] + T01 * qc_flat[diff_c1];
        const double qcm = T10 * qc_flat[diff_c0] + T11 * qc_flat[diff_c1];
        const double dqcp = T00 * dqc_flat[diff_c0] + T01 * dqc_flat[diff_c1];
        const double dqcm = T10 * dqc_flat[diff_c0] + T11 * dqc_flat[diff_c1];
        const double kp_m = 0.5 * (kpc_flat[diff_c0] + kpc_flat[diff_c1]);
        const double kd_m = 0.5 * (kdc_flat[diff_c0] + kdc_flat[diff_c1]);
        const double ib_p = T00 * ib[diff_c0] + T01 * ib[diff_c1];
        const double ib_m = T10 * ib[diff_c0] + T11 * ib[diff_c1];

        q_prev[diff_c0] = qp;
        q_prev[diff_c1] = qm;
        const double idp = ib_p + cp[diff_c0] * kp_m * (qcp - qp) + cd[diff_c0] * kd_m * (vmult[diff_c0] * dqcp - dqp);
        const double idm = ib_m + cp[diff_c1] * kp_m * (qcm - qm) + cd[diff_c1] * kd_m * (vmult[diff_c1] * dqcm - dqm);
        i_act[diff_c0] = clipd(idp, -imn[diff_c0], imp[diff_c0]);
        i_act[diff_c1] = clipd(idm, -imn[diff_c1], imp[diff_c1]);
        i_out[diff_c0] = T00 * i_act[diff_c0] + T10 * i_act[diff_c1];
        i_out[diff_c1] = T01 * i_act[diff_c0] + T11 * i_act[diff_c1];
    }

    int diverged = 0;
    for (int s = 1; s < n_sim; ++s) {
        const size_t row_prev = (size_t)(s - 1) * (size_t)k_act;
        const size_t row_cur = (size_t)s * (size_t)k_act;

        if (diverged) {
            for (int c = 0; c < k_act; ++c) {
                q_out[row_cur + c] = NAN;
                dq_out[row_cur + c] = NAN;
                i_out[row_cur + c] = NAN;
            }
            continue;
        }

        for (int c = 0; c < k_act; ++c) {
            if (has_diff && (c == diff_c0 || c == diff_c1)) {
                continue;
            }
            const double q_c = d->qpos[qadr[c]];
            const double dq_c = d->qvel[dof[c]];
            const double qc_c = qc_flat[row_prev + c];
            const double dqc_c = dqc_flat[row_prev + c];
            const double kpc_c = kpc_flat[row_prev + c];
            const double kdc_c = kdc_flat[row_prev + c];

            const double bl_c = bl[c];
            const double dq_step = q_c - q_prev[c];
            q_prev[c] = q_c;
            double zp = 0.0;
            if (bl_c > 1e-6) {
                zp = clipd(z_play[c] + dq_step, -bl_c, bl_c);
                z_play[c] = zp;
            }

            const double q_err = qc_c - q_c;
            const double i_des = ib[c] + cp[c] * kpc_c * q_err + cd[c] * kdc_c * (vmult[c] * dqc_c - dq_c);
            const double th_scale = use_th[c] ? (1.0 - (1.0 - clipd(icr[c], 0.25, 1.0)) * s_therm[c]) : 1.0;

            double i_sat;
            if (i_des >= 0.0) {
                const double imp_c = imp[c];
                const double dq_mot = dq_c > 0.0 ? dq_c : 0.0;
                double lim = imp_c * th_scale - kemf[c] * dq_mot;
                const double min_lim = 0.12 * imp_c;
                if (lim < min_lim) lim = min_lim;
                i_sat = lim * tanh(i_des / (lim > 1e-4 ? lim : 1e-4));
            } else {
                const double imn_c = imn[c];
                const double dq_mot = dq_c < 0.0 ? (-dq_c) : 0.0;
                double lim = imn_c * th_scale - kemf[c] * dq_mot;
                const double min_lim = 0.12 * imn_c;
                if (lim < min_lim) lim = min_lim;
                i_sat = lim * tanh(i_des / (lim > 1e-4 ? lim : 1e-4));
            }

            const double i_c = i_act[c] + alpha_e[c] * (i_sat - i_act[c]);
            i_act[c] = i_c;

            if (use_th[c]) {
                const double ds = (i_c * i_c - ic_sq[c]) / denom_th[c] * dt;
                s_therm[c] = clipd(s_therm[c] + ds, 0.0, 1.0);
            }

            const double qb = clipd((q_c - qmid[c]) / qhalf[c], -1.2, 1.2);
            const double expo = clipd(a1[c] * qb + a2[c] * (qb * qb - inv_3), -0.65, 0.65);
            const double tau_motor = kt[c] * exp(expo) * i_c;

            const double dqk = q_c - qknee[c];
            const double tau_nl_spring = (dqk > 0.0 && kquad[c] > 0.0) ? (kquad[c] * dqk * dqk) : 0.0;
            const double k_tan_nl = (dqk > 0.0 && kquad[c] > 0.0) ? (2.0 * kquad[c] * dqk) : 0.0;

            const double th_v = tanh(dq_c / vs[c]);
            const double sig = 0.5 * (1.0 + th_v);
            const double tau_c_asym = tcp[c] * sig + tcn[c] * (1.0 - sig);
            const double du = dq_c / vst[c];
            const double strib = tst[c] * exp(-(du * du));
            double extra_coul = tau_c_asym + strib + muload[c] * fabs(tau_motor) - ifric[c];
            if (extra_coul < 0.0) extra_coul = 0.0;
            const double tau_diss = bm[c] * dq_c + extra_coul * th_v + kh[c] * zp + tau_nl_spring;

            double tau_res = 0.0;
            if (has_res[c]) {
                const double* w = rw_flat + (size_t)c * 8;
                const double zn = (bl_c > 1e-6) ? (zp / bl_c) : 0.0;
                const double th_08d = tanh(0.8 * dq_c);
                const double th_06d = tanh(0.6 * dq_c);
                const double raw_res =
                      w[0] * tanh(2.5 * q_err)
                    + w[1] * th_08d
                    + w[2] * (qb * tanh(2.0 * q_err))
                    + w[3] * (qb * th_08d)
                    + w[4] * (tanh(1.5 * i_c) * (1.0 - th_06d * th_06d))
                    + w[5] * zn
                    + w[6] * sin(pi_c * qb)
                    + w[7] * (cos(pi_c * qb) * tanh(1.5 * q_err));
                tau_res = rcap[c] * tanh(raw_res);
            }

            double kp_inst = kt[c] * cp[c] * kpc_c + k_tan_nl;
            if (kp_inst < 0.02) kp_inst = 0.02;
            double kd_inst = kt[c] * cd[c] * kdc_c + bm[c];
            if (kd_inst < 0.001) kd_inst = 0.001;

            const int aid_c = aid[c];
            m->actuator_gainprm[aid_c * mjNGAIN + 0] = kp_inst;
            m->actuator_biasprm[aid_c * mjNBIAS + 1] = -kp_inst;
            m->actuator_biasprm[aid_c * mjNBIAS + 2] = -kd_inst;

            const double tau_net = tau_motor - tau_diss + tau_res;
            const double tau_imp = kp_inst * q_err - kd_inst * dq_c;
            d->ctrl[aid_c] = qc_c;
            d->qfrc_applied[dof[c]] = tau_net - tau_imp;
        }

        if (has_diff && diff_c0 >= 0 && diff_c1 >= 0) {
            const int c0 = diff_c0;
            const int c1 = diff_c1;
            const double q_j[2] = { d->qpos[qadr[c0]], d->qpos[qadr[c1]] };
            const double dq_j[2] = { d->qvel[dof[c0]], d->qvel[dof[c1]] };
            const double qc_j[2] = { qc_flat[row_prev + c0], qc_flat[row_prev + c1] };
            const double dqc_j[2] = { dqc_flat[row_prev + c0], dqc_flat[row_prev + c1] };
            const double kp_m = 0.5 * (kpc_flat[row_prev + c0] + kpc_flat[row_prev + c1]);
            const double kd_m = 0.5 * (kdc_flat[row_prev + c0] + kdc_flat[row_prev + c1]);

            const double q_m[2] = { T00 * q_j[0] + T01 * q_j[1], T10 * q_j[0] + T11 * q_j[1] };
            const double dq_m[2] = { T00 * dq_j[0] + T01 * dq_j[1], T10 * dq_j[0] + T11 * dq_j[1] };
            const double qc_m[2] = { T00 * qc_j[0] + T01 * qc_j[1], T10 * qc_j[0] + T11 * qc_j[1] };
            const double dqc_m[2] = { T00 * dqc_j[0] + T01 * dqc_j[1], T10 * dqc_j[0] + T11 * dqc_j[1] };
            const double ib_m[2] = { T00 * ib[c0] + T01 * ib[c1], T10 * ib[c0] + T11 * ib[c1] };

            const int cs[2] = { c0, c1 };
            double tau_m[2] = { 0.0, 0.0 };
            double kp_mode[2] = { 0.0, 0.0 };
            double kd_mode[2] = { 0.0, 0.0 };

            for (int mi = 0; mi < 2; ++mi) {
                const int c = cs[mi];
                const double bl_c = bl[c];
                const double dq_step = q_m[mi] - q_prev[c];
                q_prev[c] = q_m[mi];
                double zp = 0.0;
                if (bl_c > 1e-6) {
                    zp = clipd(z_play[c] + dq_step, -bl_c, bl_c);
                    z_play[c] = zp;
                }

                const double q_err_m = qc_m[mi] - q_m[mi];
                const double i_des = ib_m[mi] + cp[c] * kp_m * q_err_m + cd[c] * kd_m * (vmult[c] * dqc_m[mi] - dq_m[mi]);
                const double th_scale = use_th[c] ? (1.0 - (1.0 - clipd(icr[c], 0.25, 1.0)) * s_therm[c]) : 1.0;

                double i_sat;
                if (i_des >= 0.0) {
                    const double imp_c = imp[c];
                    const double dq_mot = dq_m[mi] > 0.0 ? dq_m[mi] : 0.0;
                    double lim = imp_c * th_scale - kemf[c] * dq_mot;
                    const double min_lim = 0.12 * imp_c;
                    if (lim < min_lim) lim = min_lim;
                    i_sat = lim * tanh(i_des / (lim > 1e-4 ? lim : 1e-4));
                } else {
                    const double imn_c = imn[c];
                    const double dq_mot = dq_m[mi] < 0.0 ? (-dq_m[mi]) : 0.0;
                    double lim = imn_c * th_scale - kemf[c] * dq_mot;
                    const double min_lim = 0.12 * imn_c;
                    if (lim < min_lim) lim = min_lim;
                    i_sat = lim * tanh(i_des / (lim > 1e-4 ? lim : 1e-4));
                }

                const double i_c = i_act[c] + alpha_e[c] * (i_sat - i_act[c]);
                i_act[c] = i_c;

                if (use_th[c]) {
                    const double ds = (i_c * i_c - ic_sq[c]) / denom_th[c] * dt;
                    s_therm[c] = clipd(s_therm[c] + ds, 0.0, 1.0);
                }

                const double tau_mot = kt[c] * i_c;

                const double th_v = tanh(dq_m[mi] / vs[c]);
                const double sig = 0.5 * (1.0 + th_v);
                const double tau_c_asym = tcp[c] * sig + tcn[c] * (1.0 - sig);
                const double du = dq_m[mi] / vst[c];
                const double strib = tst[c] * exp(-(du * du));
                double extra_coul = tau_c_asym + strib + muload[c] * fabs(tau_mot) - ifric[c];
                if (extra_coul < 0.0) extra_coul = 0.0;
                const double tau_diss = bm[c] * dq_m[mi] + extra_coul * th_v + kh[c] * zp;

                tau_m[mi] = tau_mot - tau_diss;
                kp_mode[mi] = kt[c] * cp[c] * kp_m;
                kd_mode[mi] = kt[c] * cd[c] * kd_m + bm[c];
            }

            double tau_j[2] = {
                T00 * tau_m[0] + T10 * tau_m[1],
                T01 * tau_m[0] + T11 * tau_m[1]
            };
            double k_tan_j[2] = { 0.0, 0.0 };

            for (int mi = 0; mi < 2; ++mi) {
                const int c = cs[mi];
                const double dqk = q_j[mi] - qknee[c];
                if (dqk > 0.0 && kquad[c] > 0.0) {
                    tau_j[mi] -= kquad[c] * dqk * dqk;
                    k_tan_j[mi] = 2.0 * kquad[c] * dqk;
                }
                if (has_res[c]) {
                    const double* w = rw_flat + (size_t)c * 8;
                    const double q_err = qc_j[mi] - q_j[mi];
                    const double qb = clipd((q_j[mi] - qmid[c]) / qhalf[c], -1.2, 1.2);
                    const double i_j = (mi == 0) ? (T00 * i_act[c0] + T10 * i_act[c1]) : (T01 * i_act[c0] + T11 * i_act[c1]);
                    const double th_08d = tanh(0.8 * dq_j[mi]);
                    const double th_06d = tanh(0.6 * dq_j[mi]);
                    const double raw_res =
                          w[0] * tanh(2.5 * q_err)
                        + w[1] * th_08d
                        + w[2] * (qb * tanh(2.0 * q_err))
                        + w[3] * (qb * th_08d)
                        + w[4] * (tanh(1.5 * i_j) * (1.0 - th_06d * th_06d))
                        + w[5] * 0.0
                        + w[6] * sin(pi_c * qb)
                        + w[7] * (cos(pi_c * qb) * tanh(1.5 * q_err));
                    tau_j[mi] += rcap[c] * tanh(raw_res);
                }
            }

            const double kp_base = 0.5 * (kp_mode[0] + kp_mode[1]);
            double kd_imp = 0.5 * (kd_mode[0] + kd_mode[1]);
            if (kd_imp < 0.001) kd_imp = 0.001;

            for (int mi = 0; mi < 2; ++mi) {
                const int c = cs[mi];
                const int aid_c = aid[c];
                double kp_imp = kp_base + k_tan_j[mi];
                if (kp_imp < 0.02) kp_imp = 0.02;
                m->actuator_gainprm[aid_c * mjNGAIN + 0] = kp_imp;
                m->actuator_biasprm[aid_c * mjNBIAS + 1] = -kp_imp;
                m->actuator_biasprm[aid_c * mjNBIAS + 2] = -kd_imp;
                const double tau_imp = kp_imp * (qc_j[mi] - q_j[mi]) - kd_imp * dq_j[mi];
                d->ctrl[aid_c] = qc_j[mi];
                d->qfrc_applied[dof[c]] = tau_j[mi] - tau_imp;
            }
        }

        mj_step(m, d);

        for (int c = 0; c < k_act; ++c) {
            const double qv = d->qpos[qadr[c]];
            const double dqv = d->qvel[dof[c]];
            if (!isfinite(qv) || !isfinite(dqv) || fabs(qv) > 25.0 || fabs(dqv) > 400.0) {
                diverged = 1;
            }
            q_out[row_cur + c] = qv;
            dq_out[row_cur + c] = dqv;
            if (has_diff && (c == diff_c0 || c == diff_c1)) {
                continue;
            }
            i_out[row_cur + c] = i_act[c];
        }
        if (has_diff && diff_c0 >= 0 && diff_c1 >= 0) {
            i_out[row_cur + diff_c0] = T00 * i_act[diff_c0] + T10 * i_act[diff_c1];
            i_out[row_cur + diff_c1] = T01 * i_act[diff_c0] + T11 * i_act[diff_c1];
        }
        if (diverged) {
            for (int c = 0; c < k_act; ++c) {
                q_out[row_cur + c] = NAN;
                dq_out[row_cur + c] = NAN;
                i_out[row_cur + c] = NAN;
            }
        }
    }
}

typedef struct {
    const mjModel* m_proto;
    int n_cand;
    int n_segs;
    int n_tasks;
#ifdef _WIN32
    volatile LONG next_task;
#else
    volatile int next_task;
#endif

    int n_joints_all;
    const int* jid_all;
    const int* qadr_all;
    const int* dof_all;
    const int* aid_all;

    int k_act;
    int has_diff;
    int diff_c0;
    int diff_c1;
    const double* t_diff;
    const int* qadr_act;
    const int* dof_act;
    const int* aid_act;
    const int* is_active_all;

    const int* seg_n_sim;
    const int* seg_step_off;
    size_t total_seg_steps;
    const double* seg_q0_all;
    const double* seg_dq0_all;
    const double* seg_idle_ctrl_all;

    int cmd_shared;
    const double* qc_all;
    const double* dqc_all;
    const double* kpc_all;
    const double* kdc_all;

    const double* cand_imp_kp;
    const double* cand_imp_kd;
    const double* cand_imp_eff;
    const double* cand_armature;
    const double* cand_imp_fric;
    const double* cand_k_elast;
    const double* cand_q_rest;

    const double* ib;
    const double* cp;
    const double* cd;
    const double* vmult;
    const double* imp;
    const double* imn;
    const double* icr;
    const double* tau_i2t;
    const double* kemf;
    const double* alpha_e;
    const double* kt;
    const double* a1;
    const double* a2;
    const double* qmid;
    const double* qhalf;
    const double* bm;
    const double* tcp;
    const double* tcn;
    const double* tst;
    const double* vst;
    const double* vs;
    const double* ifric;
    const double* bl;
    const double* kh;
    const double* muload;
    const double* kquad;
    const double* qknee;
    const double* rcap;
    const double* rw_flat;
    const int* has_res;

    double* q_out_all;
    double* dq_out_all;
    double* i_out_all;
} BatchRolloutCtx;

static void _batch_worker_core(BatchRolloutCtx* ctx) {
    mjModel* m_loc = mj_copyModel(NULL, ctx->m_proto);
    mjData* d_loc = mj_makeData(m_loc);
    const int nj = ctx->n_joints_all;
    const int ka = ctx->k_act;

    while (1) {
#ifdef _WIN32
        const int task_id = (int)(InterlockedIncrement(&ctx->next_task) - 1);
#else
        const int task_id = __atomic_fetch_add(&ctx->next_task, 1, __ATOMIC_RELAXED);
#endif
        if (task_id >= ctx->n_tasks) {
            break;
        }
        const int cand = task_id / ctx->n_segs;
        const int seg = task_id % ctx->n_segs;

        const size_t bj = (size_t)cand * (size_t)nj;
        for (int j = 0; j < nj; ++j) {
            const int aid = ctx->aid_all[j];
            const int dof = ctx->dof_all[j];
            const int jid = ctx->jid_all[j];
            const int qadr = ctx->qadr_all[j];
            const double ikp = ctx->cand_imp_kp[bj + j];
            const double ikd = ctx->cand_imp_kd[bj + j];
            m_loc->actuator_forcelimited[aid] = 0;
            m_loc->actuator_gainprm[aid * mjNGAIN + 0] = ikp;
            m_loc->actuator_biasprm[aid * mjNBIAS + 1] = -ikp;
            m_loc->actuator_biasprm[aid * mjNBIAS + 2] = -ikd;
            m_loc->dof_armature[dof] = ctx->cand_armature[bj + j];
            m_loc->dof_frictionloss[dof] = ctx->cand_imp_fric[bj + j];
            m_loc->jnt_stiffness[jid] = ctx->cand_k_elast[bj + j];
            m_loc->qpos_spring[qadr] = ctx->cand_q_rest[bj + j];
        }

        mj_resetData(m_loc, d_loc);

        const size_t sj = (size_t)seg * (size_t)nj;
        for (int j = 0; j < nj; ++j) {
            const double q0 = ctx->seg_q0_all[sj + j];
            d_loc->qpos[ctx->qadr_all[j]] = q0;
            d_loc->qvel[ctx->dof_all[j]] = ctx->seg_dq0_all[sj + j];
            d_loc->ctrl[ctx->aid_all[j]] = ctx->is_active_all[j] ? q0 : ctx->seg_idle_ctrl_all[sj + j];
        }
        mj_forward(m_loc, d_loc);

        const int n_sim = ctx->seg_n_sim[seg];
        const size_t step_off = (size_t)ctx->seg_step_off[seg];
        const size_t out_off = ((size_t)cand * ctx->total_seg_steps + step_off) * (size_t)ka;
        const size_t cmd_off = ctx->cmd_shared ? (step_off * (size_t)ka) : out_off;
        const size_t ca = (size_t)cand * (size_t)ka;

        rollout_unified_fusion_c(
            m_loc, d_loc,
            n_sim, ka,
            ctx->has_diff, ctx->diff_c0, ctx->diff_c1,
            ctx->t_diff,
            ctx->qadr_act, ctx->dof_act, ctx->aid_act,
            ctx->qc_all + cmd_off, ctx->dqc_all + cmd_off,
            ctx->kpc_all + cmd_off, ctx->kdc_all + cmd_off,
            ctx->ib + ca, ctx->cp + ca, ctx->cd + ca, ctx->vmult + ca,
            ctx->imp + ca, ctx->imn + ca, ctx->icr + ca, ctx->tau_i2t + ca,
            ctx->kemf + ca, ctx->alpha_e + ca,
            ctx->kt + ca, ctx->a1 + ca, ctx->a2 + ca, ctx->qmid + ca, ctx->qhalf + ca,
            ctx->bm + ca, ctx->tcp + ca, ctx->tcn + ca, ctx->tst + ca, ctx->vst + ca, ctx->vs + ca,
            ctx->ifric + ca, ctx->bl + ca, ctx->kh + ca,
            ctx->muload + ca, ctx->kquad + ca, ctx->qknee + ca,
            ctx->rcap + ca, ctx->rw_flat + ca * 8, ctx->has_res + ca,
            ctx->q_out_all + out_off, ctx->dq_out_all + out_off, ctx->i_out_all + out_off
        );
    }

    mj_deleteData(d_loc);
    mj_deleteModel(m_loc);
}

#ifdef _WIN32
static DWORD WINAPI _batch_worker_win32(LPVOID arg) {
    _batch_worker_core((BatchRolloutCtx*)arg);
    return 0;
}
#else
static void* _batch_worker_fn(void* arg) {
    _batch_worker_core((BatchRolloutCtx*)arg);
    return NULL;
}
#endif

REVO3_EXPORT void rollout_batch_unified_c(
    const mjModel* m_proto,
    int n_cand, int n_segs, int n_threads,
    int n_joints_all,
    const int* jid_all, const int* qadr_all, const int* dof_all, const int* aid_all, const int* is_active_all,
    int k_act, int has_diff, int diff_c0, int diff_c1,
    const double* t_diff,
    const int* qadr_act, const int* dof_act, const int* aid_act,
    const int* seg_n_sim, const int* seg_step_off, int total_seg_steps,
    const double* seg_q0_all, const double* seg_dq0_all, const double* seg_idle_ctrl_all,
    int cmd_shared,
    const double* qc_all, const double* dqc_all, const double* kpc_all, const double* kdc_all,
    const double* cand_imp_kp, const double* cand_imp_kd, const double* cand_imp_eff,
    const double* cand_armature, const double* cand_imp_fric, const double* cand_k_elast, const double* cand_q_rest,
    const double* ib, const double* cp, const double* cd, const double* vmult,
    const double* imp, const double* imn, const double* icr, const double* tau_i2t,
    const double* kemf, const double* alpha_e,
    const double* kt, const double* a1, const double* a2, const double* qmid, const double* qhalf,
    const double* bm, const double* tcp, const double* tcn, const double* tst, const double* vst, const double* vs,
    const double* ifric, const double* bl, const double* kh,
    const double* muload, const double* kquad, const double* qknee,
    const double* rcap, const double* rw_flat, const int* has_res,
    double* q_out_all, double* dq_out_all, double* i_out_all
) {
    const int n_tasks = n_cand * n_segs;
    if (n_tasks <= 0) return;

    BatchRolloutCtx ctx;
    ctx.m_proto = m_proto;
    ctx.n_cand = n_cand;
    ctx.n_segs = n_segs;
    ctx.n_tasks = n_tasks;
    ctx.next_task = 0;
    ctx.n_joints_all = n_joints_all;
    ctx.jid_all = jid_all;
    ctx.qadr_all = qadr_all;
    ctx.dof_all = dof_all;
    ctx.aid_all = aid_all;
    ctx.is_active_all = is_active_all;
    ctx.k_act = k_act;
    ctx.has_diff = has_diff;
    ctx.diff_c0 = diff_c0;
    ctx.diff_c1 = diff_c1;
    ctx.t_diff = t_diff;
    ctx.qadr_act = qadr_act;
    ctx.dof_act = dof_act;
    ctx.aid_act = aid_act;
    ctx.seg_n_sim = seg_n_sim;
    ctx.seg_step_off = seg_step_off;
    ctx.total_seg_steps = (size_t)total_seg_steps;
    ctx.seg_q0_all = seg_q0_all;
    ctx.seg_dq0_all = seg_dq0_all;
    ctx.seg_idle_ctrl_all = seg_idle_ctrl_all;
    ctx.cmd_shared = cmd_shared;
    ctx.qc_all = qc_all;
    ctx.dqc_all = dqc_all;
    ctx.kpc_all = kpc_all;
    ctx.kdc_all = kdc_all;
    ctx.cand_imp_kp = cand_imp_kp;
    ctx.cand_imp_kd = cand_imp_kd;
    ctx.cand_imp_eff = cand_imp_eff;
    ctx.cand_armature = cand_armature;
    ctx.cand_imp_fric = cand_imp_fric;
    ctx.cand_k_elast = cand_k_elast;
    ctx.cand_q_rest = cand_q_rest;
    ctx.ib = ib;
    ctx.cp = cp;
    ctx.cd = cd;
    ctx.vmult = vmult;
    ctx.imp = imp;
    ctx.imn = imn;
    ctx.icr = icr;
    ctx.tau_i2t = tau_i2t;
    ctx.kemf = kemf;
    ctx.alpha_e = alpha_e;
    ctx.kt = kt;
    ctx.a1 = a1;
    ctx.a2 = a2;
    ctx.qmid = qmid;
    ctx.qhalf = qhalf;
    ctx.bm = bm;
    ctx.tcp = tcp;
    ctx.tcn = tcn;
    ctx.tst = tst;
    ctx.vst = vst;
    ctx.vs = vs;
    ctx.ifric = ifric;
    ctx.bl = bl;
    ctx.kh = kh;
    ctx.muload = muload;
    ctx.kquad = kquad;
    ctx.qknee = qknee;
    ctx.rcap = rcap;
    ctx.rw_flat = rw_flat;
    ctx.has_res = has_res;
    ctx.q_out_all = q_out_all;
    ctx.dq_out_all = dq_out_all;
    ctx.i_out_all = i_out_all;

    int nt = n_threads < 1 ? 1 : (n_threads > n_tasks ? n_tasks : n_threads);
    if (nt > 64) nt = 64;
    if (nt == 1) {
        _batch_worker_core(&ctx);
        return;
    }

#ifdef _WIN32
    HANDLE tids[64];
    int created = 0;
    for (int t = 0; t < nt; ++t) {
        HANDLE h = CreateThread(NULL, 0, _batch_worker_win32, &ctx, 0, NULL);
        if (h != NULL) {
            tids[created++] = h;
        }
    }
    if (created == 0) {
        _batch_worker_core(&ctx);
        return;
    }
    WaitForMultipleObjects((DWORD)created, tids, TRUE, INFINITE);
    for (int t = 0; t < created; ++t) {
        CloseHandle(tids[t]);
    }
#else
    pthread_t tids[64];
    int created = 0;
    for (int t = 0; t < nt; ++t) {
        if (pthread_create(&tids[created], NULL, _batch_worker_fn, &ctx) == 0) {
            created++;
        }
    }
    if (created == 0) {
        _batch_worker_core(&ctx);
        return;
    }
    for (int t = 0; t < created; ++t) {
        pthread_join(tids[t], NULL);
    }
#endif
}
"""

_CACHED_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False
_COMPILE_LOCK = threading.Lock()
_DLL_DIRS_KEPT: list[Any] = []


def _native_ext() -> str:
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _find_libmujoco(mj_dir: Path) -> Path | None:
    """Locate `libmujoco.so*` (Linux), `libmujoco*.dylib` (macOS), or `mujoco.dll` (Windows)."""
    for pat in ("libmujoco.so*", "libmujoco*.dylib", "mujoco.dll", "libmujoco*.dll"):
        matches = [c for c in sorted(mj_dir.glob(pat)) if c.is_file()]
        if matches:
            return matches[0]
    for sub in (mj_dir / "bin", mj_dir / "lib", mj_dir.parent):
        if sub.is_dir():
            for pat in ("mujoco.dll", "libmujoco.so*", "libmujoco*.dylib"):
                matches = [c for c in sorted(sub.glob(pat)) if c.is_file()]
                if matches:
                    return matches[0]
    fw = mj_dir / "mujoco.framework" / "Versions" / "Current"
    if fw.is_dir():
        for c in sorted(fw.glob("libmujoco*")):
            if c.is_file():
                return c
    return None


def _find_mujoco_import_lib(mj_dir: Path) -> Path | None:
    """Locate MSVC `mujoco.lib` inside the installed Windows `mujoco` wheel if available."""
    for base in (mj_dir, mj_dir / "lib"):
        if base.is_dir():
            for c in sorted(base.glob("mujoco*.lib")):
                if c.is_file():
                    return c
    return None


def _bind_c_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    p_d = ctypes.POINTER(ctypes.c_double)
    p_i = ctypes.POINTER(ctypes.c_int)
    lib.rollout_unified_fusion_c.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        p_d,
        p_i, p_i, p_i,
        p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d,
        p_d, p_d,
        p_d, p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d, p_d,
        p_d, p_d, p_d,
        p_d, p_d, p_d,
        p_d, p_d, p_i,
        p_d, p_d, p_d,
    ]
    lib.rollout_unified_fusion_c.restype = None

    lib.rollout_batch_unified_c.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        p_i, p_i, p_i, p_i, p_i,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        p_d,
        p_i, p_i, p_i,
        p_i, p_i, ctypes.c_int,
        p_d, p_d, p_d,
        ctypes.c_int,
        p_d, p_d, p_d, p_d,
        p_d, p_d, p_d,
        p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d,
        p_d, p_d,
        p_d, p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d, p_d,
        p_d, p_d, p_d,
        p_d, p_d, p_d,
        p_d, p_d, p_i,
        p_d, p_d, p_d,
    ]
    lib.rollout_batch_unified_c.restype = None
    if hasattr(lib, "iir1_variable_dt_c"):
        lib.iir1_variable_dt_c.argtypes = [p_d, p_d, ctypes.c_int, p_d]
        lib.iir1_variable_dt_c.restype = None
    return lib


def compile_c_kernel_to(out_path: Path, mujoco_mod: Any, *, portable: bool = False) -> Path:
    """Compile `_C_SOURCE` to `out_path` using GCC, Clang, MinGW-w64, or MSVC (`cl.exe`)."""
    mj_dir = Path(mujoco_mod.__file__).resolve().parent
    inc_dir = mj_dir / "include"
    if not (inc_dir / "mujoco" / "mujoco.h").is_file():
        raise RuntimeError(f"MuJoCo headers not found under {inc_dir}")
    mj_lib = _find_libmujoco(mj_dir)
    if mj_lib is None:
        raise RuntimeError(f"MuJoCo shared library not found under {mj_dir}")

    ext = _native_ext()
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cc = shutil.which("gcc") or shutil.which("clang")
    cl_exe = shutil.which("cl") if sys.platform == "win32" else None

    with tempfile.TemporaryDirectory() as td:
        c_file = Path(td) / "unified_kernel.c"
        tmp_so = Path(td) / f"unified_kernel{ext}"
        c_file.write_text(_C_SOURCE, encoding="utf-8")

        compiled_ok = False
        last_err = ""
        if cc is not None:
            if sys.platform == "win32":
                base_cmd = [cc, "-O3", "-ffp-contract=off", "-shared", f"-I{inc_dir}", str(c_file), str(mj_lib), "-o", str(tmp_so)]
                cmds = [base_cmd] if portable else [[cc, "-O3", "-ffp-contract=off", "-march=native", "-shared", f"-I{inc_dir}", str(c_file), str(mj_lib), "-o", str(tmp_so)], base_cmd]
            else:
                arch_flag = "-mcpu=native" if sys.platform == "darwin" else "-march=native"
                base_cmd = [
                    cc, "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                    f"-I{inc_dir}", str(c_file), str(mj_lib),
                    f"-Wl,-rpath,{mj_lib.parent}", "-lpthread", "-lm", "-o", str(tmp_so),
                ]
                cmds = [base_cmd] if portable else [[cc, "-O3", "-ffp-contract=off", arch_flag, *base_cmd[3:]], base_cmd]
            for cmd in cmds:
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0 and tmp_so.is_file():
                    compiled_ok = True
                    break
                last_err = (proc.stderr or proc.stdout or "").strip()

        if not compiled_ok and cl_exe is not None:
            imp_lib = _find_mujoco_import_lib(mj_dir)
            if imp_lib is not None:
                cmd_cl = [cl_exe, "/nologo", "/O2", "/LD", f"/I{inc_dir}", str(c_file), str(imp_lib), f"/Fe:{tmp_so}"]
                proc = subprocess.run(cmd_cl, cwd=td, capture_output=True, text=True)
                if proc.returncode == 0 and tmp_so.is_file():
                    compiled_ok = True
                else:
                    last_err = (proc.stderr or proc.stdout or "").strip()

        if not compiled_ok:
            raise RuntimeError(f"Failed to compile native C kernel: {last_err or 'no C compiler available'}")

        tmp_out = out_path.with_suffix(f".tmp.{os.getpid()}{ext}")
        shutil.copy2(tmp_so, tmp_out)
        os.replace(tmp_out, out_path)
        if out_path.name.startswith("unified_kernel_prebuilt"):
            tag_p = out_path.with_suffix(out_path.suffix + ".tag")
            tag_p.write_text(hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16], encoding="utf-8")
    return out_path


def _load_cdll(so_path: Path, mj_lib: Path | None) -> ctypes.CDLL:
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        for d in {so_path.parent, *( [mj_lib.parent] if mj_lib is not None else [] )}:
            if d.is_dir():
                _DLL_DIRS_KEPT.append(os.add_dll_directory(str(d)))
    return _bind_c_lib_signatures(ctypes.CDLL(str(so_path)))


def get_unified_c_lib(mujoco_mod: Any) -> ctypes.CDLL | None:
    """Return cached native C library (`rollout_unified_fusion_c` + `rollout_batch_unified_c`), loading prebuilt or compiling once."""
    global _CACHED_LIB, _TRIED_LOAD
    if os.environ.get("REVO3_UNIFIED_NO_C", "0") == "1":
        return None
    if _TRIED_LOAD:
        return _CACHED_LIB

    with _COMPILE_LOCK:
        if _TRIED_LOAD:
            return _CACHED_LIB
        try:
            mj_dir = Path(mujoco_mod.__file__).resolve().parent
            mj_lib = _find_libmujoco(mj_dir)
            ext = _native_ext()

            # 1. Check for prebuilt portable binary bundled inside release or PyInstaller package
            c_src_tag = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16]
            is_frozen = bool(getattr(sys, "frozen", False))
            prebuilt_dirs = [package_dir()]
            if is_frozen:
                meipass = getattr(sys, "_MEIPASS", None)
                if meipass:
                    prebuilt_dirs.insert(0, Path(meipass) / "revo3_unified")
                    prebuilt_dirs.append(Path(meipass))
            fallback_prebuilt: Path | None = None
            for bdir in prebuilt_dirs:
                cand_prebuilt = bdir / f"unified_kernel_prebuilt{ext}"
                if cand_prebuilt.is_file():
                    fallback_prebuilt = cand_prebuilt
                    tag_file = cand_prebuilt.with_suffix(ext + ".tag")
                    tag_matches = tag_file.is_file() and tag_file.read_text(encoding="utf-8").strip() == c_src_tag
                    if is_frozen or tag_matches:
                        try:
                            _CACHED_LIB = _load_cdll(cand_prebuilt, mj_lib)
                            return _CACHED_LIB
                        except Exception:
                            pass

            # 2. Compile and cache dynamically if a local C compiler is present
            arch_tag = "win32" if sys.platform == "win32" else ("-mcpu=native" if sys.platform == "darwin" else "-march=native")
            src_hash = hashlib.sha256(
                (_C_SOURCE + getattr(mujoco_mod, "__version__", "") + sys.platform + platform.machine() + arch_tag).encode("utf-8")
            ).hexdigest()[:16]
            cache_dir = user_cache_dir("revo3-unified-sysid")
            so_path = cache_dir / f"unified_kernel_{src_hash}{ext}"
            try:
                if not so_path.is_file():
                    compile_c_kernel_to(so_path, mujoco_mod, portable=False)
                _CACHED_LIB = _load_cdll(so_path, mj_lib)
                return _CACHED_LIB
            except Exception:
                if fallback_prebuilt is not None:
                    _CACHED_LIB = _load_cdll(fallback_prebuilt, mj_lib)
                    return _CACHED_LIB
                raise
        except Exception:
            return None
        finally:
            _TRIED_LOAD = True
