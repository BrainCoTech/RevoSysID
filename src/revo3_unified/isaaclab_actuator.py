"""Batched vectorized actuator core & Isaac Lab GPU ActuatorBase for `revo3-unified-sysid`.

Implements true SI [N*m] Revo3-Unified-SysID actuator physics across `(num_envs, 21)`:
  - Per-joint transport delay ring buffer (pre-filled on episode reset to prevent zero-jump spikes)
  - Symmetric 45-deg orthonormal thumb differential (`CMP / CMR`)
  - Two-tier `i^2*t` thermal limiter + Back-EMF speed droop + 1st-order electrical filter
  - Four-bar linkage Jacobian `r(q)`, asymmetric Coulomb + Stribeck, and play backlash hysteresis
  - Passive silicone-skin / flex-cable restoring spring `-k_elast * (q - q_rest)`
  - Optional 8-basis bounded Lipschitz residual torque head (`|tau_res| <= res_cap_nm`)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .constants import THUMB_DIFF_PAIR
from .dynamics import UnifiedConfig


class Revo3UnifiedBatchedActuatorCore:
    """Zero-dependency NumPy batched actuator engine matching `_c_kernel.py` physics."""

    def __init__(
        self,
        config: UnifiedConfig,
        joint_names: Sequence[str] | None = None,
        *,
        kp_cmd: float = 2.0,
        kd_cmd: float = 0.2,
        sim_dt: float = 0.002,
        num_envs: int = 1,
        include_passive_spring: bool = True,
        use_residual_head: bool = True,
    ):
        self.config = config
        self.joint_names = tuple(config.joint_names if joint_names is None else joint_names)
        self.n_dof = len(self.joint_names)
        self.dt = float(sim_dt)
        self.num_envs = int(num_envs)
        self.kp_cmd = float(kp_cmd)
        self.kd_cmd = float(kd_cmd)
        self.include_passive_spring = bool(include_passive_spring)
        self.use_residual_head = bool(use_residual_head)

        plist = [config.joints[jn] for jn in self.joint_names]
        self.has_diff = (
            config.thumb_differential
            and THUMB_DIFF_PAIR[0] in self.joint_names
            and THUMB_DIFF_PAIR[1] in self.joint_names
        )
        self.i0 = self.joint_names.index(THUMB_DIFF_PAIR[0]) if self.has_diff else -1
        self.i1 = self.joint_names.index(THUMB_DIFF_PAIR[1]) if self.has_diff else -1
        t_mat = np.asarray(config.thumb_T, dtype=np.float64)
        if t_mat.shape != (2, 2):
            raise ValueError(f"thumb_T must have shape (2, 2), got {t_mat.shape}")
        self.t00 = float(t_mat[0, 0])
        self.t01 = float(t_mat[0, 1])
        self.t10 = float(t_mat[1, 0])
        self.t11 = float(t_mat[1, 1])

        self.delay_steps = np.array([max(0, int(round((p.delay_ms * 1e-3) / self.dt))) for p in plist], dtype=np.int32)
        self.max_delay = int(np.max(self.delay_steps)) if self.n_dof else 0
        self.alpha_e = np.array([1.0 - math.exp(-self.dt / max(1e-4, p.tau_elec_s)) for p in plist], dtype=np.float64)
        self.i_bias = np.array([p.i_bias_a for p in plist], dtype=np.float64)
        self.c_p = np.array([p.c_p_a_per_unit_rad for p in plist], dtype=np.float64)
        self.c_d = np.array([p.c_d_a_per_unit_rads for p in plist], dtype=np.float64)
        self.vel_mult = np.array([p.vel_mult for p in plist], dtype=np.float64)
        self.i_max_pos = np.array([p.i_max_pos_a for p in plist], dtype=np.float64)
        self.i_max_neg = np.array([p.i_max_neg_a for p in plist], dtype=np.float64)
        self.i_cont_ratio = np.clip([p.i_cont_ratio for p in plist], 0.25, 1.0)
        self.tau_i2t = np.array([p.tau_i2t_s for p in plist], dtype=np.float64)
        self.k_emf = np.array([p.k_emf_a_per_rads for p in plist], dtype=np.float64)
        self.k_t = np.array([p.k_t_nm_per_a for p in plist], dtype=np.float64)
        self.link_a1 = np.array([p.link_a1 for p in plist], dtype=np.float64)
        self.link_a2 = np.array([p.link_a2 for p in plist], dtype=np.float64)
        self.k_elast = np.array([p.k_elast_nm_per_rad for p in plist], dtype=np.float64)
        self.q_rest = np.array([p.q_rest_rad for p in plist], dtype=np.float64)
        self.k_quad = np.array([max(0.0, p.k_elast_quad_nm_per_rad2) for p in plist], dtype=np.float64)
        self.q_knee = np.array([p.q_knee_rad for p in plist], dtype=np.float64)
        self.q_mid = np.array([0.5 * (p.q_lo_rad + p.q_hi_rad) for p in plist], dtype=np.float64)
        self.q_half = np.array([max(0.5 * (p.q_hi_rad - p.q_lo_rad), 1e-3) for p in plist], dtype=np.float64)
        self.b_mech = np.array([p.b_mech_nm_s_per_rad for p in plist], dtype=np.float64)
        self.tau_c_pos = np.array([p.tau_c_pos_nm for p in plist], dtype=np.float64)
        self.tau_c_neg = np.array([p.tau_c_neg_nm for p in plist], dtype=np.float64)
        self.tau_strib = np.array([p.tau_stribeck_nm for p in plist], dtype=np.float64)
        self.v_strib = np.array([max(1e-3, p.v_stribeck_rads) for p in plist], dtype=np.float64)
        self.v_smooth = np.array([max(1e-3, p.v_smooth_rads) for p in plist], dtype=np.float64)
        self.mu_load = np.array([max(0.0, p.mu_load) for p in plist], dtype=np.float64)
        self.backlash = np.array([max(0.0, p.backlash_rad) for p in plist], dtype=np.float64)
        self.k_hyst = np.array([p.k_hyst_nm_per_rad for p in plist], dtype=np.float64)
        self.res_cap = np.array([p.res_cap_nm for p in plist], dtype=np.float64)
        self.res_w = np.array([p.res_weights for p in plist], dtype=np.float64)  # (n_dof, 8)
        self.has_res_mask = np.any(np.abs(self.res_w) > 1e-9, axis=-1)

        i_avg = 0.5 * (self.i_max_pos + self.i_max_neg)
        self.use_th = (self.i_cont_ratio < 0.999) & (self.tau_i2t > 1e-4)
        self.ic_sq = np.where(self.use_th, (i_avg * self.i_cont_ratio) ** 2, 0.0)
        self.denom_th = np.where(self.use_th, np.maximum((i_avg**2 - self.ic_sq) * self.tau_i2t, 1e-7), 1.0)
        self.reset()

    def reset(self, env_ids: np.ndarray | None = None) -> None:
        buf_len = self.max_delay + 1
        if env_ids is None or not hasattr(self, "i_act"):
            self.q_buf = np.zeros((self.num_envs, buf_len, self.n_dof), dtype=np.float64)
            self.dq_buf = np.zeros((self.num_envs, buf_len, self.n_dof), dtype=np.float64)
            self.ptr = 0
            self.i_act = np.zeros((self.num_envs, self.n_dof), dtype=np.float64)
            self.s_therm = np.zeros((self.num_envs, self.n_dof), dtype=np.float64)
            self.q_prev = np.zeros((self.num_envs, self.n_dof), dtype=np.float64)
            self.z_play = np.zeros((self.num_envs, self.n_dof), dtype=np.float64)
            self.inited = np.zeros(self.num_envs, dtype=bool)
        else:
            self.q_buf[env_ids] = 0.0
            self.dq_buf[env_ids] = 0.0
            self.i_act[env_ids] = 0.0
            self.s_therm[env_ids] = 0.0
            self.q_prev[env_ids] = 0.0
            self.z_play[env_ids] = 0.0
            self.inited[env_ids] = False

    def step(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
    ) -> np.ndarray:
        """Compute applied joint torques `[N*m]` of shape `(num_envs, n_dof)`."""
        buf_len = self.max_delay + 1
        # Pre-fill delay buffer on first step after reset so non-zero initial poses have no 0-rad spike
        uninit = ~self.inited
        if np.any(uninit):
            self.q_buf[uninit] = q_des[uninit][:, None, :]
            self.dq_buf[uninit] = 0.0

        self.q_buf[:, self.ptr, :] = q_des
        self.dq_buf[:, self.ptr, :] = dq_des
        j_idx = np.arange(self.n_dof)
        read_idx = (self.ptr - self.delay_steps) % buf_len
        qc = self.q_buf[:, read_idx, j_idx]
        dqc = self.dq_buf[:, read_idx, j_idx]
        self.ptr = (self.ptr + 1) % buf_len

        q_work = q_meas.copy()
        dq_work = dq_meas.copy()
        qc_work = qc.copy()
        dqc_work = dqc.copy()
        ib_work = self.i_bias.copy()

        if self.has_diff:
            i0, i1 = self.i0, self.i1
            for arr in (q_work, dq_work, qc_work, dqc_work):
                a0, a1 = arr[:, i0].copy(), arr[:, i1].copy()
                arr[:, i0] = self.t00 * a0 + self.t01 * a1
                arr[:, i1] = self.t10 * a0 + self.t11 * a1
            b0, b1 = ib_work[i0], ib_work[i1]
            ib_work[i0] = self.t00 * b0 + self.t01 * b1
            ib_work[i1] = self.t10 * b0 + self.t11 * b1

        if np.any(uninit):
            self.q_prev[uninit] = q_work[uninit]
            i_des0 = (
                ib_work
                + self.c_p * self.kp_cmd * (qc_work[uninit] - q_work[uninit])
                + self.c_d * self.kd_cmd * (self.vel_mult * dqc_work[uninit] - dq_work[uninit])
            )
            self.i_act[uninit] = np.clip(i_des0, -self.i_max_neg, self.i_max_pos)
            self.inited[uninit] = True

        dq_step = q_work - self.q_prev
        self.q_prev[:] = q_work
        self.z_play = np.where(self.backlash > 1e-6, np.clip(self.z_play + dq_step, -self.backlash, self.backlash), 0.0)

        i_des = ib_work + self.c_p * self.kp_cmd * (qc_work - q_work) + self.c_d * self.kd_cmd * (self.vel_mult * dqc_work - dq_work)
        th_sc = np.where(self.use_th, 1.0 - (1.0 - self.i_cont_ratio) * self.s_therm, 1.0)
        base_lim = np.where(i_des >= 0.0, self.i_max_pos, self.i_max_neg)
        dq_mot = np.where(i_des >= 0.0, np.maximum(0.0, dq_work), np.maximum(0.0, -dq_work))
        lim = np.maximum(0.12 * base_lim, base_lim * th_sc - self.k_emf * dq_mot)
        i_sat = lim * np.tanh(i_des / np.maximum(lim, 1e-4))
        self.i_act += self.alpha_e * (i_sat - self.i_act)
        self.s_therm = np.where(
            self.use_th,
            np.clip(self.s_therm + (self.i_act**2 - self.ic_sq) / self.denom_th * self.dt, 0.0, 1.0),
            0.0,
        )

        qb = np.clip((q_meas - self.q_mid) / self.q_half, -1.2, 1.2)
        expo = np.clip(self.link_a1 * qb + self.link_a2 * (qb**2 - 1.0 / 3.0), -0.65, 0.65)
        if self.has_diff:
            expo[:, self.i0] = 0.0
            expo[:, self.i1] = 0.0
        tau_mot = self.k_t * np.exp(expo) * self.i_act

        th_v = np.tanh(dq_work / self.v_smooth)
        sig = 0.5 * (1.0 + th_v)
        tau_c = self.tau_c_pos * sig + self.tau_c_neg * (1.0 - sig)
        strib = self.tau_strib * np.exp(-((dq_work / self.v_strib) ** 2))
        load_fric = self.mu_load * np.abs(tau_mot)
        tau_net = tau_mot - (self.b_mech * dq_work + (tau_c + strib + load_fric) * th_v + self.k_hyst * self.z_play)

        if self.has_diff:
            i0, i1 = self.i0, self.i1
            t0, t1 = tau_net[:, i0].copy(), tau_net[:, i1].copy()
            tau_net[:, i0] = self.t00 * t0 + self.t10 * t1
            tau_net[:, i1] = self.t01 * t0 + self.t11 * t1

        if self.use_residual_head and np.any(self.has_res_mask):
            q_err_j = qc - q_meas
            i_joint = self.i_act.copy()
            zn = np.where(self.backlash > 1e-6, self.z_play / np.maximum(self.backlash, 1e-6), 0.0)
            if self.has_diff:
                i0, i1 = self.i0, self.i1
                ia0, ia1 = i_joint[:, i0].copy(), i_joint[:, i1].copy()
                i_joint[:, i0] = self.t00 * ia0 + self.t10 * ia1
                i_joint[:, i1] = self.t01 * ia0 + self.t11 * ia1
                zn[:, i0] = 0.0
                zn[:, i1] = 0.0
            t08 = np.tanh(0.8 * dq_meas)
            t06 = np.tanh(0.6 * dq_meas)
            raw_res = (
                self.res_w[:, 0] * np.tanh(2.5 * q_err_j)
                + self.res_w[:, 1] * t08
                + self.res_w[:, 2] * (qb * np.tanh(2.0 * q_err_j))
                + self.res_w[:, 3] * (qb * t08)
                + self.res_w[:, 4] * (np.tanh(1.5 * i_joint) * (1.0 - t06 * t06))
                + self.res_w[:, 5] * zn
                + self.res_w[:, 6] * np.sin(math.pi * qb)
                + self.res_w[:, 7] * (np.cos(math.pi * qb) * np.tanh(1.5 * q_err_j))
            )
            tau_res = np.where(self.has_res_mask, self.res_cap * np.tanh(raw_res), 0.0)
            tau_net = tau_net + tau_res

        if self.include_passive_spring:
            dq_knee = np.maximum(0.0, q_meas - self.q_knee)
            tau_net = tau_net - self.k_elast * (q_meas - self.q_rest) - self.k_quad * (dq_knee**2)

        return tau_net


# ---------------------------------------------------------------------------
# Optional GPU PyTorch + Isaac Lab ActuatorBase integration
# ---------------------------------------------------------------------------
try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.types import ArticulationActions

    HAS_ISAACLAB = True
except ImportError:
    HAS_ISAACLAB = False
    if HAS_TORCH:
        from dataclasses import dataclass

        configclass = dataclass

        @dataclass
        class ArticulationActions:  # type: ignore[no-redef]
            joint_positions: Any = None
            joint_velocities: Any = None
            joint_efforts: Any = None

        @dataclass
        class ActuatorBaseCfg:  # type: ignore[no-redef]
            joint_names_expr: Sequence[str] = ()
            effort_limit: Any = None
            effort_limit_sim: Any = None
            velocity_limit: Any = None
            stiffness: Any = 0.0
            damping: Any = 0.0
            armature: Any = None
            friction: Any = 0.0
            viscous_friction: Any = 0.0

        class ActuatorBase:  # type: ignore[no-redef]
            def __init__(self, cfg: Any, joint_names: Sequence[str], joint_ids: Any = None, num_envs: int = 1, device: str = "cpu", **_: Any):
                self.cfg = cfg
                self._joint_names = list(joint_names)
                self.num_joints = len(self._joint_names)
                self._num_envs = int(num_envs)
                self._device = device
                self.computed_effort: Any = None
                self.applied_effort: Any = None
                if isinstance(cfg.effort_limit, dict):
                    self.effort_limit = torch.tensor([float(cfg.effort_limit[j]) for j in self._joint_names], dtype=torch.float32, device=device)
                elif cfg.effort_limit is not None:
                    self.effort_limit = torch.full((self.num_joints,), float(cfg.effort_limit), dtype=torch.float32, device=device)
                else:
                    self.effort_limit = torch.full((self.num_joints,), float("inf"), dtype=torch.float32, device=device)

            def _clip_effort(self, effort: Any) -> Any:
                return torch.clamp(effort, -self.effort_limit, self.effort_limit)


if HAS_ISAACLAB or HAS_TORCH:

    class Revo3UnifiedIsaacLabActuator(ActuatorBase):
        """GPU-batched PyTorch Isaac Lab actuator implementing full Revo3-Unified-SysID grey-box physics."""

        cfg: "Revo3UnifiedIsaacLabActuatorCfg"

        def __init__(self, cfg: "Revo3UnifiedIsaacLabActuatorCfg", *args: Any, **kwargs: Any):
            if not getattr(cfg, "unified_json", ""):
                raise ValueError("Revo3UnifiedIsaacLabActuatorCfg.unified_json path is required")
            super().__init__(cfg, *args, **kwargs)
            ucfg = UnifiedConfig.load(Path(cfg.unified_json))
            plist = [ucfg.joints[jn] for jn in self._joint_names]
            dt = float(cfg.sim_dt)
            dev = self._device
            dt_t = torch.float32

            self._dt = dt
            self._kp_cmd = float(cfg.kp_cmd)
            self._kd_cmd = float(cfg.kd_cmd)
            self._include_spring = bool(cfg.include_passive_spring)
            self._use_res = bool(cfg.use_residual_head)

            jnames = list(self._joint_names)
            self._has_diff = (
                ucfg.thumb_differential
                and THUMB_DIFF_PAIR[0] in jnames
                and THUMB_DIFF_PAIR[1] in jnames
            )
            self._i0 = jnames.index(THUMB_DIFF_PAIR[0]) if self._has_diff else -1
            self._i1 = jnames.index(THUMB_DIFF_PAIR[1]) if self._has_diff else -1
            t_mat = np.asarray(ucfg.thumb_T, dtype=np.float64)
            if t_mat.shape != (2, 2):
                raise ValueError(f"thumb_T must have shape (2, 2), got {t_mat.shape}")
            self._t00 = float(t_mat[0, 0])
            self._t01 = float(t_mat[0, 1])
            self._t10 = float(t_mat[1, 0])
            self._t11 = float(t_mat[1, 1])

            d_steps = [max(0, int(round((p.delay_ms * 1e-3) / dt))) for p in plist]
            self._max_delay = max(d_steps) if d_steps else 0
            self._delay_steps = torch.tensor(d_steps, dtype=torch.long, device=dev)
            self._j_idx = torch.arange(self.num_joints, dtype=torch.long, device=dev)

            def _t(vals):
                return torch.tensor(vals, dtype=dt_t, device=dev)

            self._alpha_e = _t([1.0 - math.exp(-dt / max(1e-4, p.tau_elec_s)) for p in plist])
            self._i_bias = _t([p.i_bias_a for p in plist])
            self._c_p = _t([p.c_p_a_per_unit_rad for p in plist])
            self._c_d = _t([p.c_d_a_per_unit_rads for p in plist])
            self._vel_mult = _t([p.vel_mult for p in plist])
            self._i_max_pos = _t([p.i_max_pos_a for p in plist])
            self._i_max_neg = _t([p.i_max_neg_a for p in plist])
            self._icr = _t([max(0.25, min(1.0, p.i_cont_ratio)) for p in plist])
            tau_i2t = _t([p.tau_i2t_s for p in plist])
            self._k_emf = _t([p.k_emf_a_per_rads for p in plist])
            self._k_t = _t([p.k_t_nm_per_a for p in plist])
            self._link_a1 = _t([p.link_a1 for p in plist])
            self._link_a2 = _t([p.link_a2 for p in plist])
            self._k_elast = _t([p.k_elast_nm_per_rad for p in plist])
            self._q_rest = _t([p.q_rest_rad for p in plist])
            self._k_quad = _t([max(0.0, p.k_elast_quad_nm_per_rad2) for p in plist])
            self._q_knee = _t([p.q_knee_rad for p in plist])
            self._q_mid = _t([0.5 * (p.q_lo_rad + p.q_hi_rad) for p in plist])
            self._q_half = _t([max(0.5 * (p.q_hi_rad - p.q_lo_rad), 1e-3) for p in plist])
            self._b_mech = _t([p.b_mech_nm_s_per_rad for p in plist])
            self._tcp = _t([p.tau_c_pos_nm for p in plist])
            self._tcn = _t([p.tau_c_neg_nm for p in plist])
            self._tst = _t([p.tau_stribeck_nm for p in plist])
            self._vst = _t([max(1e-3, p.v_stribeck_rads) for p in plist])
            self._vs = _t([max(1e-3, p.v_smooth_rads) for p in plist])
            self._muload = _t([max(0.0, p.mu_load) for p in plist])
            self._bl = _t([max(0.0, p.backlash_rad) for p in plist])
            self._kh = _t([p.k_hyst_nm_per_rad for p in plist])
            self._rcap = _t([p.res_cap_nm for p in plist])
            self._rw = _t([list(p.res_weights) for p in plist])  # (J, 8)
            self._has_res = torch.any(torch.abs(self._rw) > 1e-9, dim=-1)

            i_avg = 0.5 * (self._i_max_pos + self._i_max_neg)
            self._use_th = (self._icr < 0.999) & (tau_i2t > 1e-4)
            self._ic_sq = torch.where(self._use_th, (i_avg * self._icr) ** 2, torch.zeros_like(i_avg))
            self._denom_th = torch.where(
                self._use_th, torch.clamp((i_avg**2 - self._ic_sq) * tau_i2t, min=1e-7), torch.ones_like(i_avg)
            )

            buf_len = self._max_delay + 1
            self._q_buf = torch.zeros((self._num_envs, buf_len, self.num_joints), dtype=dt_t, device=dev)
            self._dq_buf = torch.zeros((self._num_envs, buf_len, self.num_joints), dtype=dt_t, device=dev)
            self._ptr = 0
            self._i_act = torch.zeros((self._num_envs, self.num_joints), dtype=dt_t, device=dev)
            self._s_therm = torch.zeros((self._num_envs, self.num_joints), dtype=dt_t, device=dev)
            self._q_prev = torch.zeros((self._num_envs, self.num_joints), dtype=dt_t, device=dev)
            self._z_play = torch.zeros((self._num_envs, self.num_joints), dtype=dt_t, device=dev)
            self._inited = torch.zeros(self._num_envs, dtype=torch.bool, device=dev)

        def reset(self, env_ids: Sequence[int]) -> None:
            self._q_buf[env_ids] = 0.0
            self._dq_buf[env_ids] = 0.0
            self._i_act[env_ids] = 0.0
            self._s_therm[env_ids] = 0.0
            self._q_prev[env_ids] = 0.0
            self._z_play[env_ids] = 0.0
            self._inited[env_ids] = False

        def compute(
            self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
        ) -> ArticulationActions:
            q_des = joint_pos if control_action.joint_positions is None else control_action.joint_positions
            dq_des = torch.zeros_like(joint_vel) if control_action.joint_velocities is None else control_action.joint_velocities

            buf_len = self._max_delay + 1
            uninit = ~self._inited
            if torch.any(uninit):
                self._q_buf[uninit] = q_des[uninit].unsqueeze(1)
                self._dq_buf[uninit] = 0.0

            self._q_buf[:, self._ptr, :] = q_des
            self._dq_buf[:, self._ptr, :] = dq_des
            r_idx = (self._ptr - self._delay_steps) % buf_len
            qc = self._q_buf[:, r_idx, self._j_idx]
            dqc = self._dq_buf[:, r_idx, self._j_idx]
            self._ptr = (self._ptr + 1) % buf_len

            qw, dqw, qcw, dqcw = joint_pos.clone(), joint_vel.clone(), qc.clone(), dqc.clone()
            ibw = self._i_bias.clone()
            if self._has_diff:
                i0, i1 = self._i0, self._i1
                for arr in (qw, dqw, qcw, dqcw):
                    a0, a1 = arr[:, i0].clone(), arr[:, i1].clone()
                    arr[:, i0] = self._t00 * a0 + self._t01 * a1
                    arr[:, i1] = self._t10 * a0 + self._t11 * a1
                b0, b1 = ibw[i0].clone(), ibw[i1].clone()
                ibw[i0] = self._t00 * b0 + self._t01 * b1
                ibw[i1] = self._t10 * b0 + self._t11 * b1

            if torch.any(uninit):
                self._q_prev[uninit] = qw[uninit]
                id0 = ibw + self._c_p * self._kp_cmd * (qcw[uninit] - qw[uninit]) + self._c_d * self._kd_cmd * (self._vel_mult * dqcw[uninit] - dqw[uninit])
                self._i_act[uninit] = torch.clamp(id0, -self._i_max_neg, self._i_max_pos)
                self._inited[uninit] = True

            dqs = qw - self._q_prev
            self._q_prev.copy_(qw)
            self._z_play = torch.where(self._bl > 1e-6, torch.clamp(self._z_play + dqs, -self._bl, self._bl), torch.zeros_like(self._z_play))

            i_des = ibw + self._c_p * self._kp_cmd * (qcw - qw) + self._c_d * self._kd_cmd * (self._vel_mult * dqcw - dqw)
            th_sc = torch.where(self._use_th, 1.0 - (1.0 - self._icr) * self._s_therm, torch.ones_like(self._s_therm))
            blim = torch.where(i_des >= 0.0, self._i_max_pos, self._i_max_neg)
            dq_mot = torch.where(i_des >= 0.0, torch.clamp(dqw, min=0.0), torch.clamp(-dqw, min=0.0))
            lim = torch.maximum(0.12 * blim, blim * th_sc - self._k_emf * dq_mot)
            i_sat = lim * torch.tanh(i_des / torch.clamp(lim, min=1e-4))
            self._i_act = self._i_act + self._alpha_e * (i_sat - self._i_act)
            self._s_therm = torch.where(
                self._use_th,
                torch.clamp(self._s_therm + (self._i_act**2 - self._ic_sq) / self._denom_th * self._dt, 0.0, 1.0),
                torch.zeros_like(self._s_therm),
            )

            qb = torch.clamp((joint_pos - self._q_mid) / self._q_half, -1.2, 1.2)
            expo = torch.clamp(self._link_a1 * qb + self._link_a2 * (qb**2 - 1.0 / 3.0), -0.65, 0.65)
            if self._has_diff:
                expo[:, self._i0] = 0.0
                expo[:, self._i1] = 0.0
            tau_mot = self._k_t * torch.exp(expo) * self._i_act

            th_v = torch.tanh(dqw / self._vs)
            sig = 0.5 * (1.0 + th_v)
            tau_c = self._tcp * sig + self._tcn * (1.0 - sig)
            strib = self._tst * torch.exp(-((dqw / self._vst) ** 2))
            lfric = self._muload * torch.abs(tau_mot)
            tau = tau_mot - (self._b_mech * dqw + (tau_c + strib + lfric) * th_v + self._kh * self._z_play)

            if self._has_diff:
                i0, i1 = self._i0, self._i1
                t0, t1 = tau[:, i0].clone(), tau[:, i1].clone()
                tau[:, i0] = self._t00 * t0 + self._t10 * t1
                tau[:, i1] = self._t01 * t0 + self._t11 * t1

            if self._use_res and torch.any(self._has_res):
                q_err_j = qc - joint_pos
                i_joint = self._i_act.clone()
                zn = torch.where(self._bl > 1e-6, self._z_play / torch.clamp(self._bl, min=1e-6), torch.zeros_like(self._z_play))
                if self._has_diff:
                    i0, i1 = self._i0, self._i1
                    ia0, ia1 = i_joint[:, i0].clone(), i_joint[:, i1].clone()
                    i_joint[:, i0] = self._t00 * ia0 + self._t10 * ia1
                    i_joint[:, i1] = self._t01 * ia0 + self._t11 * ia1
                    zn[:, i0] = 0.0
                    zn[:, i1] = 0.0
                t08 = torch.tanh(0.8 * joint_vel)
                t06 = torch.tanh(0.6 * joint_vel)
                raw_res = (
                    self._rw[:, 0] * torch.tanh(2.5 * q_err_j)
                    + self._rw[:, 1] * t08
                    + self._rw[:, 2] * (qb * torch.tanh(2.0 * q_err_j))
                    + self._rw[:, 3] * (qb * t08)
                    + self._rw[:, 4] * (torch.tanh(1.5 * i_joint) * (1.0 - t06 * t06))
                    + self._rw[:, 5] * zn
                    + self._rw[:, 6] * torch.sin(math.pi * qb)
                    + self._rw[:, 7] * (torch.cos(math.pi * qb) * torch.tanh(1.5 * q_err_j))
                )
                tau_res = torch.where(self._has_res, self._rcap * torch.tanh(raw_res), torch.zeros_like(raw_res))
                tau = tau + tau_res

            if self._include_spring:
                dq_k = torch.clamp(joint_pos - self._q_knee, min=0.0)
                tau = tau - self._k_elast * (joint_pos - self._q_rest) - self._k_quad * (dq_k**2)
            if control_action.joint_efforts is not None:
                tau = tau + control_action.joint_efforts

            self.computed_effort = tau
            self.applied_effort = self._clip_effort(tau)
            return ArticulationActions(
                joint_positions=None,
                joint_velocities=None,
                joint_efforts=self.applied_effort,
            )

    @configclass
    class Revo3UnifiedIsaacLabActuatorCfg(ActuatorBaseCfg):
        """Configuration for `Revo3UnifiedIsaacLabActuator` inside Isaac Lab."""

        class_type: type = Revo3UnifiedIsaacLabActuator
        unified_json: str = ""
        kp_cmd: float = 2.0
        kd_cmd: float = 0.2
        sim_dt: float = 0.002
        include_passive_spring: bool = True
        use_residual_head: bool = True
        stiffness: Any = 0.0
        damping: Any = 0.0
