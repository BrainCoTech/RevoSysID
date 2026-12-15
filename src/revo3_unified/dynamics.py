"""Unified 21-DoF Electro-Mechanical Grey-Box & 45-deg Differential Dynamics Engine + Posterior DR."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

from ._c_kernel import get_unified_c_lib
from .constants import DEFAULT_GRAVITY, HW_LIMITS_DEG, POLICY_JOINT_NAMES, T_DIFF_45, THUMB_DIFF_PAIR


@dataclass
class UnifiedJointParams:
    """Electro-mechanical parameters for one joint / differential motor mode in true SI units."""

    # Electrical / Firmware MIT loop (q_cmd, dq_cmd, kp_sdk, kd_sdk -> current I [A])
    delay_ms: float = 28.0
    current_obs_lead_ms: float = 14.0
    tau_elec_s: float = 0.005
    i_bias_a: float = 0.0
    c_p_a_per_unit_rad: float = 0.90
    c_d_a_per_unit_rads: float = 0.35
    vel_mult: float = 1.0
    i_max_pos_a: float = 0.95
    i_max_neg_a: float = 0.95
    i_cont_ratio: float = 0.88
    tau_i2t_s: float = 0.65
    k_emf_a_per_rads: float = 0.020

    # Mechanical torque & four-bar linkage transmission [SI: N*m, kg*m^2]
    k_t_nm_per_a: float = 1.15
    armature: float = 1.2e-3
    link_a1: float = 0.0
    link_a2: float = 0.0

    # Passive silicone skin / flex cable elastic restoring spring (linear + flexion folding hardening)
    k_elast_nm_per_rad: float = 0.02
    q_rest_rad: float = 0.0
    k_elast_quad_nm_per_rad2: float = 0.0
    q_knee_rad: float = 0.85

    # Passive dissipation: viscous + asymmetric Coulomb + Stribeck + load-dependent gear friction + play backlash
    b_mech_nm_s_per_rad: float = 0.004
    tau_c_pos_nm: float = 0.015
    tau_c_neg_nm: float = 0.015
    tau_stribeck_nm: float = 0.004
    v_stribeck_rads: float = 0.25
    v_smooth_rads: float = 0.06
    mu_load: float = 0.0
    backlash_rad: float = 0.006
    k_hyst_nm_per_rad: float = 0.20

    # Joint bounds & reference MIT gains
    q_lo_rad: float = -0.2
    q_hi_rad: float = 1.57
    nom_kp_sdk: float = 2.0
    nom_kd_sdk: float = 0.20

    # 8-dim bounded Lipschitz physics-basis residual head (`|tau_res| <= res_cap_nm`)
    res_cap_nm: float = 0.035
    res_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Optional trajectory-distilled equivalent linear MJCF/PhysX parameters
    distilled_native_mjcf: dict[str, float] | None = None

    @property
    def implicit_stiffness(self) -> float:
        return max(0.05, float(self.k_t_nm_per_a * self.c_p_a_per_unit_rad * self.nom_kp_sdk))

    @property
    def implicit_damping(self) -> float:
        return max(0.002, float(self.k_t_nm_per_a * self.c_d_a_per_unit_rads * self.nom_kd_sdk + self.b_mech_nm_s_per_rad))

    @property
    def implicit_frictionloss(self) -> float:
        return max(0.0, float(min(self.tau_c_pos_nm, self.tau_c_neg_nm) * 0.5))

    @property
    def nominal_effort_limit_peak(self) -> float:
        i_avg = 0.5 * (float(self.i_max_pos_a) + float(self.i_max_neg_a))
        r_mid = math.exp(max(-0.45, min(0.45, -float(self.link_a2) / 3.0)))
        return max(0.08, float(self.k_t_nm_per_a * i_avg * r_mid))

    @property
    def nominal_effort_limit_cont(self) -> float:
        return max(0.06, float(self.nominal_effort_limit_peak * self.i_cont_ratio))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "delay_ms": round(float(self.delay_ms), 3),
            "current_obs_lead_ms": round(float(self.current_obs_lead_ms), 3),
            "tau_elec_s": round(float(self.tau_elec_s), 5),
            "i_bias_a": round(float(self.i_bias_a), 5),
            "c_p_a_per_unit_rad": round(float(self.c_p_a_per_unit_rad), 5),
            "c_d_a_per_unit_rads": round(float(self.c_d_a_per_unit_rads), 5),
            "vel_mult": round(float(self.vel_mult), 5),
            "i_max_pos_a": round(float(self.i_max_pos_a), 5),
            "i_max_neg_a": round(float(self.i_max_neg_a), 5),
            "i_cont_ratio": round(float(self.i_cont_ratio), 5),
            "tau_i2t_s": round(float(self.tau_i2t_s), 5),
            "k_emf_a_per_rads": round(float(self.k_emf_a_per_rads), 5),
            "k_t_nm_per_a": round(float(self.k_t_nm_per_a), 6),
            "armature": round(float(self.armature), 7),
            "link_a1": round(float(self.link_a1), 5),
            "link_a2": round(float(self.link_a2), 5),
            "k_elast_nm_per_rad": round(float(self.k_elast_nm_per_rad), 6),
            "q_rest_rad": round(float(self.q_rest_rad), 5),
            "k_elast_quad_nm_per_rad2": round(float(self.k_elast_quad_nm_per_rad2), 6),
            "q_knee_rad": round(float(self.q_knee_rad), 5),
            "b_mech_nm_s_per_rad": round(float(self.b_mech_nm_s_per_rad), 6),
            "tau_c_pos_nm": round(float(self.tau_c_pos_nm), 6),
            "tau_c_neg_nm": round(float(self.tau_c_neg_nm), 6),
            "tau_stribeck_nm": round(float(self.tau_stribeck_nm), 6),
            "v_stribeck_rads": round(float(self.v_stribeck_rads), 5),
            "v_smooth_rads": round(float(self.v_smooth_rads), 5),
            "mu_load": round(float(self.mu_load), 6),
            "backlash_rad": round(float(self.backlash_rad), 6),
            "k_hyst_nm_per_rad": round(float(self.k_hyst_nm_per_rad), 6),
            "q_lo_rad": round(float(self.q_lo_rad), 6),
            "q_hi_rad": round(float(self.q_hi_rad), 6),
            "nom_kp_sdk": round(float(self.nom_kp_sdk), 4),
            "nom_kd_sdk": round(float(self.nom_kd_sdk), 4),
            "res_cap_nm": round(float(self.res_cap_nm), 6),
            "res_weights": [round(float(w), 6) for w in self.res_weights],
            "equivalent_si_mjcf": {
                "stiffness_nm_per_rad": round(self.implicit_stiffness, 6),
                "damping_nms_per_rad": round(self.implicit_damping, 6),
                "armature_kgm2": round(float(self.armature), 7),
                "frictionloss_nm": round(self.implicit_frictionloss, 6),
                "effort_limit_cont_nm": round(self.nominal_effort_limit_cont, 6),
                "effort_limit_peak_nm": round(self.nominal_effort_limit_peak, 6),
                "jnt_stiffness_nm_per_rad": round(float(self.k_elast_nm_per_rad), 6),
                "qpos_spring_rad": round(float(self.q_rest_rad), 6),
            },
        }
        if self.distilled_native_mjcf:
            out["distilled_native_mjcf"] = {k: round(float(v), 6) for k, v in self.distilled_native_mjcf.items()}
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UnifiedJointParams":
        valid = cls.__dataclass_fields__
        fields = {k: v for k, v in d.items() if k in valid}
        if "res_weights" in fields:
            fields["res_weights"] = tuple(float(x) for x in fields["res_weights"])
        return cls(**fields)


@dataclass
class UnifiedConfig:
    """Complete 21-DoF `revo3-unified-sysid` identified configuration + Laplace Posterior DR."""

    side: str = "right"
    serial_number: str = "unknown"
    fit_mujoco_dt_s: float = 0.002
    gravity: list[float] = field(default_factory=lambda: DEFAULT_GRAVITY.tolist())
    thumb_differential: bool = True
    thumb_T: list[list[float]] = field(default_factory=lambda: T_DIFF_45.tolist())
    joint_names: list[str] = field(default_factory=lambda: list(POLICY_JOINT_NAMES))
    joints: dict[str, UnifiedJointParams] = field(default_factory=dict)
    posterior_dr: dict[str, dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.joints:
            self.joints = {
                jn: UnifiedJointParams(
                    q_lo_rad=math.radians(HW_LIMITS_DEG[jn][0]),
                    q_hi_rad=math.radians(HW_LIMITS_DEG[jn][1]),
                )
                for jn in self.joint_names
            }

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "revo3_unified_fusion_21dof_v2",
            "side": self.side,
            "serial_number": self.serial_number,
            "fit_mujoco_dt_s": float(self.fit_mujoco_dt_s),
            "gravity": [float(g) for g in self.gravity],
            "thumb_differential": bool(self.thumb_differential),
            "thumb_T": [[float(v) for v in row] for row in self.thumb_T],
            "joint_names": list(self.joint_names),
            "joints": {jn: self.joints[jn].to_dict() for jn in self.joint_names},
            "posterior_dr": self.posterior_dr,
        }
        payload.update(self.metadata)
        return payload

    def save(self, path: Path | str) -> Path:
        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "UnifiedConfig":
        jnames = list(raw.get("joint_names", POLICY_JOINT_NAMES))
        joints = {jn: UnifiedJointParams.from_dict(raw["joints"][jn]) for jn in jnames}
        known = {
            "schema", "side", "serial_number", "fit_mujoco_dt_s", "gravity",
            "thumb_differential", "thumb_T", "joint_names", "joints", "posterior_dr", "metadata",
        }
        meta: dict[str, Any] = {}
        if isinstance(raw.get("metadata"), dict):
            meta.update(raw["metadata"])
        meta.update({k: v for k, v in raw.items() if k not in known})
        return cls(
            side=str(raw.get("side", "right")),
            serial_number=str(raw.get("serial_number", "unknown")),
            fit_mujoco_dt_s=float(raw.get("fit_mujoco_dt_s", 0.002)),
            gravity=[float(g) for g in raw.get("gravity", DEFAULT_GRAVITY.tolist())],
            thumb_differential=bool(raw.get("thumb_differential", True)),
            thumb_T=raw.get("thumb_T", T_DIFF_45.tolist()),
            joint_names=jnames,
            joints=joints,
            posterior_dr=dict(raw.get("posterior_dr", {})),
            metadata=meta,
        )

    @classmethod
    def load(cls, path: Path | str) -> "UnifiedConfig":
        raw = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def zoh_interval_average(
    tc: np.ndarray,
    vals: np.ndarray,
    t_start: np.ndarray,
    window_dt: float,
    pre_val: float,
) -> np.ndarray:
    """Exact analytical interval average `(1/dt) * int_{t_start}^{t_start + dt} ZOH(u) du`.

    Eliminates `+0.5 * dt` Zero-Order-Hold discretization phase drift across simulation timesteps
    (`dt = 1 ms .. 12.5 ms`) and provides an exact, continuous piecewise-linear derivative with
    respect to transport delay `delay_s`.
    """
    n_out = len(t_start)
    if len(vals) > 0:
        v0 = float(vals[0])
        if float(pre_val) == v0 and float(np.min(vals)) == v0 and float(np.max(vals)) == v0:
            return np.full(n_out, v0, dtype=np.float64)

    w = max(float(window_dt), 1e-7)
    if len(tc) > 1 and not bool(np.all(np.diff(tc) > 0.0)):
        keep = np.concatenate((np.diff(tc) > 0.0, np.array([True])))
        tc_u = tc[keep]
        v_u = vals[keep]
    else:
        tc_u = tc
        v_u = vals
    k_n = len(tc_u)
    t_lo = min(float(t_start[0]) - 1.0, float(tc_u[0]) - 1.0)
    t_hi = max(float(t_start[-1]) + w + 1.0, float(tc_u[-1]) + 1.0)
    knots = np.empty(k_n + 2, dtype=np.float64)
    knots[0] = t_lo
    knots[1 : k_n + 1] = tc_u
    knots[k_n + 1] = t_hi
    seg_v = np.empty(k_n + 1, dtype=np.float64)
    seg_v[0] = float(pre_val)
    if k_n > 1:
        seg_v[1:k_n] = v_u[:-1]
    seg_v[k_n] = float(v_u[-1])
    u_int = np.empty(k_n + 2, dtype=np.float64)
    u_int[0] = 0.0
    np.cumsum(seg_v * np.diff(knots), out=u_int[1:])
    return (np.interp(t_start + w, knots, u_int) - np.interp(t_start, knots, u_int)) / w


class UnifiedRevo3Model:
    """21-DoF Fused Dynamics Engine (`IMPLICITFAST` IMEX + Symmetric 45-deg Thumb Differential)."""

    def __init__(
        self,
        joint_names: list[str] | tuple[str, ...],
        params_by_joint: dict[str, UnifiedJointParams],
        *,
        thumb_differential: bool = True,
        thumb_diff_pair: tuple[str, str] = THUMB_DIFF_PAIR,
        thumb_T: Sequence[Sequence[float]] | np.ndarray = T_DIFF_45,
    ):
        self.joint_names = tuple(joint_names)
        self.n_joints = len(self.joint_names)
        if self.n_joints <= 0 or self.n_joints > 32:
            raise ValueError(f"n_joints must be in 1..32, got {self.n_joints}")
        self.thumb_differential = bool(thumb_differential)
        self.thumb_diff_pair = thumb_diff_pair
        t_mat = np.asarray(thumb_T, dtype=np.float64)
        if t_mat.shape != (2, 2) or not np.all(np.isfinite(t_mat)):
            raise ValueError(f"thumb_T must be a finite (2, 2) matrix, got shape {t_mat.shape}")
        self.t_diff = np.ascontiguousarray(t_mat.reshape(4), dtype=np.float64)
        self.diff_global_ids = (
            (self.joint_names.index(thumb_diff_pair[0]), self.joint_names.index(thumb_diff_pair[1]))
            if (self.thumb_differential and thumb_diff_pair[0] in self.joint_names and thumb_diff_pair[1] in self.joint_names)
            else None
        )

        plist = [params_by_joint[n] for n in self.joint_names]
        self.params_list = plist

        self.delay_s = np.array([p.delay_ms * 1e-3 for p in plist], dtype=np.float64)
        self.curr_lead_s = np.array([p.current_obs_lead_ms * 1e-3 for p in plist], dtype=np.float64)
        self.tau_elec_s = np.array([max(1e-4, p.tau_elec_s) for p in plist], dtype=np.float64)
        self.i_bias = np.array([p.i_bias_a for p in plist], dtype=np.float64)
        self.c_p = np.array([p.c_p_a_per_unit_rad for p in plist], dtype=np.float64)
        self.c_d = np.array([p.c_d_a_per_unit_rads for p in plist], dtype=np.float64)
        self.vel_mult = np.array([p.vel_mult for p in plist], dtype=np.float64)
        self.i_max_pos = np.array([p.i_max_pos_a for p in plist], dtype=np.float64)
        self.i_max_neg = np.array([p.i_max_neg_a for p in plist], dtype=np.float64)
        self.i_cont_ratio = np.array([p.i_cont_ratio for p in plist], dtype=np.float64)
        self.tau_i2t_s = np.array([p.tau_i2t_s for p in plist], dtype=np.float64)
        self.k_emf = np.array([p.k_emf_a_per_rads for p in plist], dtype=np.float64)

        self.k_t = np.array([p.k_t_nm_per_a for p in plist], dtype=np.float64)
        self.armature = np.array([p.armature for p in plist], dtype=np.float64)
        self.link_a1 = np.array([p.link_a1 for p in plist], dtype=np.float64)
        self.link_a2 = np.array([p.link_a2 for p in plist], dtype=np.float64)

        self.k_elast = np.array([p.k_elast_nm_per_rad for p in plist], dtype=np.float64)
        self.q_rest = np.array([p.q_rest_rad for p in plist], dtype=np.float64)
        self.k_quad = np.array([max(0.0, p.k_elast_quad_nm_per_rad2) for p in plist], dtype=np.float64)
        self.q_knee = np.array([p.q_knee_rad for p in plist], dtype=np.float64)

        self.b_mech = np.array([p.b_mech_nm_s_per_rad for p in plist], dtype=np.float64)
        self.tau_c_pos = np.array([p.tau_c_pos_nm for p in plist], dtype=np.float64)
        self.tau_c_neg = np.array([p.tau_c_neg_nm for p in plist], dtype=np.float64)
        self.tau_strib = np.array([p.tau_stribeck_nm for p in plist], dtype=np.float64)
        self.v_strib = np.array([max(1e-3, p.v_stribeck_rads) for p in plist], dtype=np.float64)
        self.v_smooth = np.array([max(1e-3, p.v_smooth_rads) for p in plist], dtype=np.float64)
        self.mu_load = np.array([max(0.0, p.mu_load) for p in plist], dtype=np.float64)
        self.backlash = np.array([max(0.0, p.backlash_rad) for p in plist], dtype=np.float64)
        self.k_hyst = np.array([p.k_hyst_nm_per_rad for p in plist], dtype=np.float64)

        self.q_lo = np.array([p.q_lo_rad for p in plist], dtype=np.float64)
        self.q_hi = np.array([p.q_hi_rad for p in plist], dtype=np.float64)
        self.q_mid = 0.5 * (self.q_lo + self.q_hi)
        self.q_half = np.maximum(0.5 * (self.q_hi - self.q_lo), 1e-3)

        self.imp_kp = np.array([p.implicit_stiffness for p in plist], dtype=np.float64)
        self.imp_kd = np.array([p.implicit_damping for p in plist], dtype=np.float64)
        self.imp_fric = np.array([p.implicit_frictionloss for p in plist], dtype=np.float64)
        self.imp_eff = np.array([p.nominal_effort_limit_peak for p in plist], dtype=np.float64)

        self.res_cap = np.array([p.res_cap_nm for p in plist], dtype=np.float64)
        for jn, p in zip(self.joint_names, plist):
            if len(p.res_weights) != 8:
                raise ValueError(f"Joint {jn!r} res_weights must have length 8, got {len(p.res_weights)}")
        self.res_w = np.array([p.res_weights for p in plist], dtype=np.float64)

    @classmethod
    def from_config(cls, cfg: UnifiedConfig) -> "UnifiedRevo3Model":
        return cls(
            cfg.joint_names,
            cfg.joints,
            thumb_differential=cfg.thumb_differential,
            thumb_T=cfg.thumb_T,
        )

    def clone_updating_joints(self, updated_joints: dict[str, UnifiedJointParams]) -> "UnifiedRevo3Model":
        """Fast O(k) shallow-array clone updating only modified joints (avoids 35 full-list comprehensions)."""
        obj = cls_new = object.__new__(UnifiedRevo3Model)
        obj.joint_names = self.joint_names
        obj.n_joints = self.n_joints
        obj.thumb_differential = self.thumb_differential
        obj.thumb_diff_pair = self.thumb_diff_pair
        obj.t_diff = self.t_diff
        obj.diff_global_ids = self.diff_global_ids
        plist = list(self.params_list)
        obj.params_list = plist

        for attr in (
            "delay_s", "curr_lead_s", "tau_elec_s", "i_bias", "c_p", "c_d", "vel_mult",
            "i_max_pos", "i_max_neg", "i_cont_ratio", "tau_i2t_s", "k_emf",
            "k_t", "armature", "link_a1", "link_a2", "k_elast", "q_rest", "k_quad", "q_knee",
            "b_mech", "tau_c_pos", "tau_c_neg", "tau_strib", "v_strib", "v_smooth",
            "mu_load", "backlash", "k_hyst", "q_lo", "q_hi", "q_mid", "q_half",
            "imp_kp", "imp_kd", "imp_fric", "imp_eff", "res_cap", "res_w",
        ):
            setattr(obj, attr, getattr(self, attr).copy())

        name_map = getattr(self, "_name_to_idx", None)
        if name_map is None:
            name_map = {n: i for i, n in enumerate(self.joint_names)}
            self._name_to_idx = name_map
        obj._name_to_idx = name_map

        for jn, p in updated_joints.items():
            idx = name_map.get(jn)
            if idx is None:
                continue
            plist[idx] = p
            obj.delay_s[idx] = p.delay_ms * 1e-3
            obj.curr_lead_s[idx] = p.current_obs_lead_ms * 1e-3
            obj.tau_elec_s[idx] = max(1e-4, p.tau_elec_s)
            obj.i_bias[idx] = p.i_bias_a
            obj.c_p[idx] = p.c_p_a_per_unit_rad
            obj.c_d[idx] = p.c_d_a_per_unit_rads
            obj.vel_mult[idx] = p.vel_mult
            obj.i_max_pos[idx] = p.i_max_pos_a
            obj.i_max_neg[idx] = p.i_max_neg_a
            obj.i_cont_ratio[idx] = p.i_cont_ratio
            obj.tau_i2t_s[idx] = p.tau_i2t_s
            obj.k_emf[idx] = p.k_emf_a_per_rads
            obj.k_t[idx] = p.k_t_nm_per_a
            obj.armature[idx] = p.armature
            obj.link_a1[idx] = p.link_a1
            obj.link_a2[idx] = p.link_a2
            obj.k_elast[idx] = p.k_elast_nm_per_rad
            obj.q_rest[idx] = p.q_rest_rad
            obj.k_quad[idx] = max(0.0, p.k_elast_quad_nm_per_rad2)
            obj.q_knee[idx] = p.q_knee_rad
            obj.b_mech[idx] = p.b_mech_nm_s_per_rad
            obj.tau_c_pos[idx] = p.tau_c_pos_nm
            obj.tau_c_neg[idx] = p.tau_c_neg_nm
            obj.tau_strib[idx] = p.tau_stribeck_nm
            obj.v_strib[idx] = max(1e-3, p.v_stribeck_rads)
            obj.v_smooth[idx] = max(1e-3, p.v_smooth_rads)
            obj.mu_load[idx] = max(0.0, p.mu_load)
            obj.backlash[idx] = max(0.0, p.backlash_rad)
            obj.k_hyst[idx] = p.k_hyst_nm_per_rad
            obj.q_lo[idx] = p.q_lo_rad
            obj.q_hi[idx] = p.q_hi_rad
            obj.q_mid[idx] = 0.5 * (p.q_lo_rad + p.q_hi_rad)
            obj.q_half[idx] = max(0.5 * (p.q_hi_rad - p.q_lo_rad), 1e-3)
            obj.imp_kp[idx] = p.implicit_stiffness
            obj.imp_kd[idx] = p.implicit_damping
            obj.imp_fric[idx] = p.implicit_frictionloss
            obj.imp_eff[idx] = p.nominal_effort_limit_peak
            obj.res_cap[idx] = p.res_cap_nm
            if len(p.res_weights) != 8:
                raise ValueError(f"Joint {jn!r} res_weights must have length 8, got {len(p.res_weights)}")
            obj.res_w[idx] = p.res_weights
        return cls_new

    def apply_implicit_backbone_to_mujoco(self, model: mujoco.MjModel, idx_map: dict[str, np.ndarray]) -> None:
        jids = idx_map["jids"]
        aids = idx_map["aids"]
        dof_adr = idx_map["dof_adr"]
        qpos_adr = idx_map["qpos_adr"]
        for i in range(self.n_joints):
            aid = int(aids[i])
            dof = int(dof_adr[i])
            jid = int(jids[i])
            qadr = int(qpos_adr[i])
            model.actuator_forcelimited[aid] = 0
            model.actuator_gainprm[aid, 0] = self.imp_kp[i]
            model.actuator_biasprm[aid, 1] = -self.imp_kp[i]
            model.actuator_biasprm[aid, 2] = -self.imp_kd[i]
            model.dof_armature[dof] = self.armature[i]
            model.dof_frictionloss[dof] = self.imp_fric[i]
            model.jnt_stiffness[jid] = self.k_elast[i]
            model.qpos_spring[qadr] = self.q_rest[i]

    def rollout_mujoco(
        self,
        model: mujoco.MjModel,
        idx_map: dict[str, np.ndarray],
        t_cmd: np.ndarray,
        q_cmd: np.ndarray,
        dq_cmd: np.ndarray,
        kp_cmd: np.ndarray | float,
        kd_cmd: np.ndarray | float,
        t_state: np.ndarray,
        q_init: np.ndarray,
        *,
        dq_init: np.ndarray | None = None,
        use_residual_head: bool = True,
        disable_contacts: bool = True,
        active_joint_ids: tuple[int, ...] | list[int] | None = None,
        backend: str = "auto",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Roll out full unified electro-mechanical dynamics in MuJoCo (`IMPLICITFAST`)."""
        act_ids = tuple(range(self.n_joints)) if active_joint_ids is None else tuple(int(i) for i in active_joint_ids)
        k_act = len(act_ids)
        if k_act <= 0 or k_act > 32 or len(set(act_ids)) != k_act or any(j < 0 or j >= self.n_joints for j in act_ids):
            raise ValueError(f"active_joint_ids must be 1..32 unique valid joint indices in 0..{self.n_joints - 1}, got {act_ids}")
        if len(t_state) == 0 or len(t_cmd) == 0 or not np.all(np.isfinite(t_state)) or not np.all(np.isfinite(t_cmd)):
            raise ValueError("t_state and t_cmd must be non-empty finite time arrays")

        saved_flim = model.actuator_forcelimited.copy()
        saved_gain = model.actuator_gainprm[:, 0].copy()
        saved_bias1 = model.actuator_biasprm[:, 1].copy()
        saved_bias2 = model.actuator_biasprm[:, 2].copy()
        prev_dis = int(model.opt.disableflags)

        self.apply_implicit_backbone_to_mujoco(model, idx_map)
        data = mujoco.MjData(model)
        if disable_contacts:
            model.opt.disableflags = prev_dis | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

        has_diff = 0
        diff_c0 = -1
        diff_c1 = -1
        if self.diff_global_ids is not None:
            g0, g1 = self.diff_global_ids
            if g0 in act_ids and g1 in act_ids:
                has_diff = 1
                diff_c0 = act_ids.index(g0)
                diff_c1 = act_ids.index(g1)

        kp_arr = np.broadcast_to(np.asarray(kp_cmd, dtype=np.float64), q_cmd.shape)
        kd_arr = np.broadcast_to(np.asarray(kd_cmd, dtype=np.float64), q_cmd.shape)

        try:
            qpos_adr = idx_map["qpos_adr"]
            dof_adr = idx_map["dof_adr"]
            aids = idx_map["aids"]
            jids = idx_map["jids"]

            data.qpos[:] = 0.0
            data.qvel[:] = 0.0
            q0 = np.clip(q_init, model.jnt_range[jids, 0], model.jnt_range[jids, 1])
            data.qpos[qpos_adr] = q0
            if dq_init is not None:
                data.qvel[dof_adr] = np.asarray(dq_init, dtype=np.float64)
            data.ctrl[aids] = q0
            data.qfrc_applied[:] = 0.0
            mujoco.mj_forward(model, data)

            t0_state = float(t_state[0])
            t_rel = np.asarray(t_state, dtype=np.float64) - t0_state
            tc_rel = np.asarray(t_cmd, dtype=np.float64) - t0_state
            dt = float(model.opt.timestep)
            t_end = float(max(t_rel[-1], tc_rel[-1])) + dt
            n_sim = int(math.ceil(t_end / dt)) + 1
            t_sim = np.arange(n_sim, dtype=np.float64) * dt

            if k_act < self.n_joints:
                act_set = set(act_ids)
                for j_idle in range(self.n_joints):
                    if j_idle not in act_set:
                        data.ctrl[int(aids[j_idle])] = float(q_cmd[0, j_idle])

            qc_mat = np.empty((n_sim, k_act), dtype=np.float64)
            dqc_mat = np.empty((n_sim, k_act), dtype=np.float64)
            kpc_mat = np.empty((n_sim, k_act), dtype=np.float64)
            kdc_mat = np.empty((n_sim, k_act), dtype=np.float64)

            for c_i, j in enumerate(act_ids):
                t_look = t_sim - float(self.delay_s[j])
                qc_mat[:, c_i] = zoh_interval_average(tc_rel, q_cmd[:, j], t_look, dt, float(q_cmd[0, j]))
                dqc_mat[:, c_i] = zoh_interval_average(tc_rel, dq_cmd[:, j], t_look, dt, 0.0)
                kpc_mat[:, c_i] = zoh_interval_average(tc_rel, kp_arr[:, j], t_look, dt, float(kp_arr[0, j]))
                kdc_mat[:, c_i] = zoh_interval_average(tc_rel, kd_arr[:, j], t_look, dt, float(kd_arr[0, j]))

            q_sim_act = np.empty((n_sim, k_act), dtype=np.float64)
            dq_sim_act = np.empty((n_sim, k_act), dtype=np.float64)
            i_sim_act = np.empty((n_sim, k_act), dtype=np.float64)

            c_lib = None if backend == "python" else get_unified_c_lib(mujoco)
            if backend == "c" and c_lib is None:
                raise RuntimeError("Native C kernel requested but gcc/clang or libmujoco unavailable.")

            act_arr = np.asarray(act_ids, dtype=np.int32)
            if c_lib is not None:
                qadr_c = np.ascontiguousarray(qpos_adr[act_arr], dtype=np.int32)
                dof_c = np.ascontiguousarray(dof_adr[act_arr], dtype=np.int32)
                aid_c = np.ascontiguousarray(aids[act_arr], dtype=np.int32)
                ib_c = np.ascontiguousarray(self.i_bias[act_arr], dtype=np.float64)
                cp_c = np.ascontiguousarray(self.c_p[act_arr], dtype=np.float64)
                cd_c = np.ascontiguousarray(self.c_d[act_arr], dtype=np.float64)
                vm_c = np.ascontiguousarray(self.vel_mult[act_arr], dtype=np.float64)
                imp_c = np.ascontiguousarray(self.i_max_pos[act_arr], dtype=np.float64)
                imn_c = np.ascontiguousarray(self.i_max_neg[act_arr], dtype=np.float64)
                icr_c = np.ascontiguousarray(self.i_cont_ratio[act_arr], dtype=np.float64)
                tau_th_c = np.ascontiguousarray(self.tau_i2t_s[act_arr], dtype=np.float64)
                kemf_c = np.ascontiguousarray(self.k_emf[act_arr], dtype=np.float64)
                alpha_c = np.ascontiguousarray(1.0 - np.exp(-dt / self.tau_elec_s[act_arr]), dtype=np.float64)
                kt_c = np.ascontiguousarray(self.k_t[act_arr], dtype=np.float64)
                a1_c = np.ascontiguousarray(self.link_a1[act_arr], dtype=np.float64)
                a2_c = np.ascontiguousarray(self.link_a2[act_arr], dtype=np.float64)
                qmid_c = np.ascontiguousarray(self.q_mid[act_arr], dtype=np.float64)
                qhalf_c = np.ascontiguousarray(self.q_half[act_arr], dtype=np.float64)
                bm_c = np.ascontiguousarray(self.b_mech[act_arr], dtype=np.float64)
                tcp_c = np.ascontiguousarray(self.tau_c_pos[act_arr], dtype=np.float64)
                tcn_c = np.ascontiguousarray(self.tau_c_neg[act_arr], dtype=np.float64)
                tst_c = np.ascontiguousarray(self.tau_strib[act_arr], dtype=np.float64)
                vst_c = np.ascontiguousarray(self.v_strib[act_arr], dtype=np.float64)
                vs_c = np.ascontiguousarray(self.v_smooth[act_arr], dtype=np.float64)
                ifric_c = np.ascontiguousarray(self.imp_fric[act_arr], dtype=np.float64)
                bl_c = np.ascontiguousarray(self.backlash[act_arr], dtype=np.float64)
                kh_c = np.ascontiguousarray(self.k_hyst[act_arr], dtype=np.float64)
                ml_c = np.ascontiguousarray(self.mu_load[act_arr], dtype=np.float64)
                kq_c = np.ascontiguousarray(self.k_quad[act_arr], dtype=np.float64)
                qk_c = np.ascontiguousarray(self.q_knee[act_arr], dtype=np.float64)
                rcap_c = np.ascontiguousarray(self.res_cap[act_arr], dtype=np.float64)
                rw_c = np.ascontiguousarray(self.res_w[act_arr], dtype=np.float64)
                has_res_c = np.ascontiguousarray(
                    (np.any(np.abs(rw_c) > 1e-9, axis=-1) if use_residual_head else np.zeros(k_act, dtype=bool)).astype(np.int32),
                    dtype=np.int32,
                )

                p_d = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                p_i = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
                c_lib.rollout_unified_fusion_c(
                    ctypes.c_void_p(model._address), ctypes.c_void_p(data._address),
                    ctypes.c_int(n_sim), ctypes.c_int(k_act),
                    ctypes.c_int(has_diff), ctypes.c_int(diff_c0), ctypes.c_int(diff_c1),
                    p_d(self.t_diff),
                    p_i(qadr_c), p_i(dof_c), p_i(aid_c),
                    p_d(qc_mat), p_d(dqc_mat), p_d(kpc_mat), p_d(kdc_mat),
                    p_d(ib_c), p_d(cp_c), p_d(cd_c), p_d(vm_c),
                    p_d(imp_c), p_d(imn_c), p_d(icr_c), p_d(tau_th_c),
                    p_d(kemf_c), p_d(alpha_c),
                    p_d(kt_c), p_d(a1_c), p_d(a2_c), p_d(qmid_c), p_d(qhalf_c),
                    p_d(bm_c), p_d(tcp_c), p_d(tcn_c), p_d(tst_c), p_d(vst_c), p_d(vs_c),
                    p_d(ifric_c), p_d(bl_c), p_d(kh_c),
                    p_d(ml_c), p_d(kq_c), p_d(qk_c),
                    p_d(rcap_c), p_d(rw_c), p_i(has_res_c),
                    p_d(q_sim_act), p_d(dq_sim_act), p_d(i_sim_act),
                )
            else:
                self._rollout_python_fallback(
                    model, data, n_sim, k_act, bool(has_diff), diff_c0, diff_c1,
                    act_arr, qpos_adr, dof_adr, aids,
                    qc_mat, dqc_mat, kpc_mat, kdc_mat,
                    use_residual_head, q_sim_act, dq_sim_act, i_sim_act,
                )

            q_out = np.empty((len(t_rel), self.n_joints), dtype=np.float64)
            dq_out = np.empty((len(t_rel), self.n_joints), dtype=np.float64)
            i_out = np.zeros((len(t_rel), self.n_joints), dtype=np.float64)
            if k_act < self.n_joints:
                q_out[:] = q_init[None, :]
                dq_out[:] = 0.0
            for c_i, j in enumerate(act_ids):
                q_out[:, j] = np.interp(t_rel, t_sim, q_sim_act[:, c_i])
                dq_out[:, j] = np.interp(t_rel, t_sim, dq_sim_act[:, c_i])
                t_i_eval = np.clip(t_rel + float(self.curr_lead_s[j]), t_sim[0], t_sim[-1])
                i_out[:, j] = np.interp(t_i_eval, t_sim, i_sim_act[:, c_i])
            return q_out, dq_out, i_out
        finally:
            model.opt.disableflags = prev_dis
            model.actuator_forcelimited[:] = saved_flim
            model.actuator_gainprm[:, 0] = saved_gain
            model.actuator_biasprm[:, 1] = saved_bias1
            model.actuator_biasprm[:, 2] = saved_bias2

    @classmethod
    def rollout_batch_segments(
        cls,
        models: Sequence["UnifiedRevo3Model"],
        mj_model: mujoco.MjModel,
        idx_map: dict[str, np.ndarray],
        segs: Sequence[dict[str, Any]],
        dq_inits: Sequence[np.ndarray],
        *,
        active_joint_ids: tuple[int, ...] | list[int],
        use_residual_head: bool = False,
        n_threads: int | None = None,
        shared_delay: bool = False,
    ) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Evaluate `len(models) * len(segs)` trajectories in parallel via C `pthread` pool.

        Returns `results[cand_idx][seg_idx] = (q_act, dq_act, i_act)` evaluated at `seg["t_state"]`,
        where each array has shape `(len(t_state), len(active_joint_ids))`.
        """
        n_cand = len(models)
        n_segs = len(segs)
        if n_cand == 0 or n_segs == 0:
            return []
        if len(dq_inits) != n_segs:
            raise ValueError(f"dq_inits length ({len(dq_inits)}) must equal segs length ({n_segs})")

        m0 = models[0]
        act_ids = tuple(int(i) for i in active_joint_ids)
        k_act = len(act_ids)
        if k_act <= 0 or k_act > 32 or len(set(act_ids)) != k_act or any(j < 0 or j >= m0.n_joints for j in act_ids):
            raise ValueError(f"active_joint_ids must be 1..32 unique valid joint indices, got {act_ids}")
        act_arr = np.asarray(act_ids, dtype=np.int32)
        c_lib = get_unified_c_lib(mujoco)

        if c_lib is None:
            out_fb: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
            for vm in models:
                row_fb = []
                for seg, dqf0 in zip(segs, dq_inits):
                    qs, dqs, is_ = vm.rollout_mujoco(
                        mj_model, idx_map, seg["t_cmd"], seg["q_cmd"], seg["dq_cmd"],
                        seg["kp_cmd"], seg["kd_cmd"], seg["t_state"], seg["q_meas"][0],
                        dq_init=dqf0, use_residual_head=use_residual_head, active_joint_ids=act_ids,
                    )
                    row_fb.append((qs[:, act_arr], dqs[:, act_arr], is_[:, act_arr]))
                out_fb.append(row_fb)
            return out_fb

        m0 = models[0]
        nj = m0.n_joints
        dt = float(mj_model.opt.timestep)
        jids = np.ascontiguousarray(idx_map["jids"], dtype=np.int32)
        qpos_adr = np.ascontiguousarray(idx_map["qpos_adr"], dtype=np.int32)
        dof_adr = np.ascontiguousarray(idx_map["dof_adr"], dtype=np.int32)
        aids = np.ascontiguousarray(idx_map["aids"], dtype=np.int32)
        is_active_all = np.zeros(nj, dtype=np.int32)
        is_active_all[act_arr] = 1

        has_diff, diff_c0, diff_c1 = 0, -1, -1
        if m0.diff_global_ids is not None:
            g0, g1 = m0.diff_global_ids
            if g0 in act_ids and g1 in act_ids:
                has_diff = 1
                diff_c0 = act_ids.index(g0)
                diff_c1 = act_ids.index(g1)

        # Precompute segment simulation grids
        seg_n_sim = np.empty(n_segs, dtype=np.int32)
        seg_step_off = np.empty(n_segs, dtype=np.int32)
        seg_q0_all = np.empty((n_segs, nj), dtype=np.float64)
        seg_dq0_all = np.empty((n_segs, nj), dtype=np.float64)
        seg_idle_ctrl_all = np.empty((n_segs, nj), dtype=np.float64)
        t_rels: list[np.ndarray] = []
        tc_rels: list[np.ndarray] = []
        t_sims: list[np.ndarray] = []

        off = 0
        jnt_lo = mj_model.jnt_range[jids, 0]
        jnt_hi = mj_model.jnt_range[jids, 1]
        for s_i, (seg, dq0) in enumerate(zip(segs, dq_inits)):
            t0_s = float(seg["t_state"][0])
            tr = np.asarray(seg["t_state"], dtype=np.float64) - t0_s
            tcr = np.asarray(seg["t_cmd"], dtype=np.float64) - t0_s
            t_end = float(max(tr[-1], tcr[-1])) + dt
            ns = int(math.ceil(t_end / dt)) + 1
            seg_n_sim[s_i] = ns
            seg_step_off[s_i] = off
            off += ns
            t_rels.append(tr)
            tc_rels.append(tcr)
            t_sims.append(np.arange(ns, dtype=np.float64) * dt)
            seg_q0_all[s_i] = np.clip(seg["q_meas"][0], jnt_lo, jnt_hi)
            seg_dq0_all[s_i] = np.asarray(dq0, dtype=np.float64)
            seg_idle_ctrl_all[s_i] = seg["q_cmd"][0]
        total_steps = int(off)

        # Precompute ZOH interval-averaged delayed command tensors (shared when shared_delay=True)
        cmd_shared = 1 if shared_delay else 0
        dt_key = round(dt, 7)
        if shared_delay:
            qc_all = np.empty((total_steps, k_act), dtype=np.float64)
            dqc_all = np.empty((total_steps, k_act), dtype=np.float64)
            kpc_all = np.empty((total_steps, k_act), dtype=np.float64)
            kdc_all = np.empty((total_steps, k_act), dtype=np.float64)
            for s_i, seg in enumerate(segs):
                st0, st1 = int(seg_step_off[s_i]), int(seg_step_off[s_i] + seg_n_sim[s_i])
                tsim = t_sims[s_i]
                tcr = tc_rels[s_i]
                qc_s, dqc_s = seg["q_cmd"], seg["dq_cmd"]
                kpc_s = np.broadcast_to(np.asarray(seg["kp_cmd"], dtype=np.float64), qc_s.shape)
                kdc_s = np.broadcast_to(np.asarray(seg["kd_cmd"], dtype=np.float64), qc_s.shape)
                seg_zc = seg.get("_zoh_cache") if isinstance(seg, dict) else None
                for c_i, j in enumerate(act_ids):
                    d_val = float(m0.delay_s[j])
                    ck = (dt_key, j, round(d_val, 7))
                    if seg_zc is not None and ck in seg_zc:
                        zq, zdq, zkp, zkd = seg_zc[ck]
                    else:
                        tl = tsim - d_val
                        zq = zoh_interval_average(tcr, qc_s[:, j], tl, dt, float(qc_s[0, j]))
                        zdq = zoh_interval_average(tcr, dqc_s[:, j], tl, dt, 0.0)
                        zkp = zoh_interval_average(tcr, kpc_s[:, j], tl, dt, float(kpc_s[0, j]))
                        zkd = zoh_interval_average(tcr, kdc_s[:, j], tl, dt, float(kdc_s[0, j]))
                        if seg_zc is not None:
                            if len(seg_zc) > 384:
                                seg_zc.clear()
                            seg_zc[ck] = (zq, zdq, zkp, zkd)
                    qc_all[st0:st1, c_i] = zq
                    dqc_all[st0:st1, c_i] = zdq
                    kpc_all[st0:st1, c_i] = zkp
                    kdc_all[st0:st1, c_i] = zkd
        else:
            qc_all = np.empty((n_cand, total_steps, k_act), dtype=np.float64)
            dqc_all = np.empty((n_cand, total_steps, k_act), dtype=np.float64)
            kpc_all = np.empty((n_cand, total_steps, k_act), dtype=np.float64)
            kdc_all = np.empty((n_cand, total_steps, k_act), dtype=np.float64)
            # Cache by (seg_idx, local_col, round(delay_s, 7)) + optional per-segment persistent cache
            z_cache: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for s_i, seg in enumerate(segs):
                st0, st1 = int(seg_step_off[s_i]), int(seg_step_off[s_i] + seg_n_sim[s_i])
                tsim = t_sims[s_i]
                tcr = tc_rels[s_i]
                qc_s, dqc_s = seg["q_cmd"], seg["dq_cmd"]
                kpc_s = np.broadcast_to(np.asarray(seg["kp_cmd"], dtype=np.float64), qc_s.shape)
                kdc_s = np.broadcast_to(np.asarray(seg["kd_cmd"], dtype=np.float64), qc_s.shape)
                seg_zc = seg.get("_zoh_cache") if isinstance(seg, dict) else None
                for cand_i, vm in enumerate(models):
                    for c_i, j in enumerate(act_ids):
                        d_key = round(float(vm.delay_s[j]), 7)
                        ck = (s_i, c_i, d_key)
                        if ck not in z_cache:
                            p_ck = (dt_key, j, d_key)
                            if seg_zc is not None and p_ck in seg_zc:
                                z_cache[ck] = seg_zc[p_ck]
                            else:
                                tl = tsim - d_key
                                entry = (
                                    zoh_interval_average(tcr, qc_s[:, j], tl, dt, float(qc_s[0, j])),
                                    zoh_interval_average(tcr, dqc_s[:, j], tl, dt, 0.0),
                                    zoh_interval_average(tcr, kpc_s[:, j], tl, dt, float(kpc_s[0, j])),
                                    zoh_interval_average(tcr, kdc_s[:, j], tl, dt, float(kdc_s[0, j])),
                                )
                                z_cache[ck] = entry
                                if seg_zc is not None:
                                    if len(seg_zc) > 384:
                                        seg_zc.clear()
                                    seg_zc[p_ck] = entry
                        zq, zdq, zkp, zkd = z_cache[ck]
                        qc_all[cand_i, st0:st1, c_i] = zq
                        dqc_all[cand_i, st0:st1, c_i] = zdq
                        kpc_all[cand_i, st0:st1, c_i] = zkp
                        kdc_all[cand_i, st0:st1, c_i] = zkd

        # Pack candidate parameter matrices
        cand_imp_kp = np.ascontiguousarray([vm.imp_kp for vm in models], dtype=np.float64)
        cand_imp_kd = np.ascontiguousarray([vm.imp_kd for vm in models], dtype=np.float64)
        cand_imp_eff = np.ascontiguousarray([vm.imp_eff for vm in models], dtype=np.float64)
        cand_arm = np.ascontiguousarray([vm.armature for vm in models], dtype=np.float64)
        cand_ifric = np.ascontiguousarray([vm.imp_fric for vm in models], dtype=np.float64)
        cand_kelast = np.ascontiguousarray([vm.k_elast for vm in models], dtype=np.float64)
        cand_qrest = np.ascontiguousarray([vm.q_rest for vm in models], dtype=np.float64)

        def _pk(attr: str) -> np.ndarray:
            return np.ascontiguousarray([getattr(vm, attr)[act_arr] for vm in models], dtype=np.float64)

        ib_m, cp_m, cd_m, vm_m = _pk("i_bias"), _pk("c_p"), _pk("c_d"), _pk("vel_mult")
        imp_m, imn_m, icr_m, tth_m = _pk("i_max_pos"), _pk("i_max_neg"), _pk("i_cont_ratio"), _pk("tau_i2t_s")
        kemf_m = _pk("k_emf")
        alpha_m = np.ascontiguousarray([1.0 - np.exp(-dt / vm.tau_elec_s[act_arr]) for vm in models], dtype=np.float64)
        kt_m, a1_m, a2_m, qmid_m, qhalf_m = _pk("k_t"), _pk("link_a1"), _pk("link_a2"), _pk("q_mid"), _pk("q_half")
        bm_m, tcp_m, tcn_m, tst_m = _pk("b_mech"), _pk("tau_c_pos"), _pk("tau_c_neg"), _pk("tau_strib")
        vst_m, vs_m, ifric_m = _pk("v_strib"), _pk("v_smooth"), _pk("imp_fric")
        bl_m, kh_m = _pk("backlash"), _pk("k_hyst")
        ml_m, kq_m, qk_m = _pk("mu_load"), _pk("k_quad"), _pk("q_knee")
        rcap_m = _pk("res_cap")
        rw_m = np.ascontiguousarray([vm.res_w[act_arr] for vm in models], dtype=np.float64)
        if use_residual_head:
            has_res_m = np.ascontiguousarray(np.any(np.abs(rw_m) > 1e-9, axis=-1).astype(np.int32), dtype=np.int32)
        else:
            has_res_m = np.zeros((n_cand, k_act), dtype=np.int32)

        qadr_act = np.ascontiguousarray(qpos_adr[act_arr], dtype=np.int32)
        dof_act = np.ascontiguousarray(dof_adr[act_arr], dtype=np.int32)
        aid_act = np.ascontiguousarray(aids[act_arr], dtype=np.int32)

        q_out_all = np.empty((n_cand, total_steps, k_act), dtype=np.float64)
        dq_out_all = np.empty((n_cand, total_steps, k_act), dtype=np.float64)
        i_out_all = np.empty((n_cand, total_steps, k_act), dtype=np.float64)

        prev_dis = int(mj_model.opt.disableflags)
        mj_model.opt.disableflags = prev_dis | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        nt = int(n_threads or (os.cpu_count() or 8))
        p_d = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        p_i = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        try:
            c_lib.rollout_batch_unified_c(
                ctypes.c_void_p(mj_model._address),
                ctypes.c_int(n_cand), ctypes.c_int(n_segs), ctypes.c_int(nt),
                ctypes.c_int(nj),
                p_i(jids), p_i(qpos_adr), p_i(dof_adr), p_i(aids), p_i(is_active_all),
                ctypes.c_int(k_act), ctypes.c_int(has_diff), ctypes.c_int(diff_c0), ctypes.c_int(diff_c1),
                p_d(m0.t_diff),
                p_i(qadr_act), p_i(dof_act), p_i(aid_act),
                p_i(seg_n_sim), p_i(seg_step_off), ctypes.c_int(total_steps),
                p_d(seg_q0_all), p_d(seg_dq0_all), p_d(seg_idle_ctrl_all),
                ctypes.c_int(cmd_shared),
                p_d(qc_all), p_d(dqc_all), p_d(kpc_all), p_d(kdc_all),
                p_d(cand_imp_kp), p_d(cand_imp_kd), p_d(cand_imp_eff),
                p_d(cand_arm), p_d(cand_ifric), p_d(cand_kelast), p_d(cand_qrest),
                p_d(ib_m), p_d(cp_m), p_d(cd_m), p_d(vm_m),
                p_d(imp_m), p_d(imn_m), p_d(icr_m), p_d(tth_m),
                p_d(kemf_m), p_d(alpha_m),
                p_d(kt_m), p_d(a1_m), p_d(a2_m), p_d(qmid_m), p_d(qhalf_m),
                p_d(bm_m), p_d(tcp_m), p_d(tcn_m), p_d(tst_m), p_d(vst_m), p_d(vs_m),
                p_d(ifric_m), p_d(bl_m), p_d(kh_m),
                p_d(ml_m), p_d(kq_m), p_d(qk_m),
                p_d(rcap_m), p_d(rw_m), p_i(has_res_m),
                p_d(q_out_all), p_d(dq_out_all), p_d(i_out_all),
            )
        finally:
            mj_model.opt.disableflags = prev_dis

        # Vectorized uniform-grid linear interpolation onto `t_rels[s_i]` across all candidates & joints
        inv_dt = 1.0 / dt
        leads_mat = np.array([vm.curr_lead_s[act_arr] for vm in models], dtype=np.float64)  # (n_cand, k_act)
        shared_leads = bool(n_cand == 1 or np.all(leads_mat == leads_mat[0]))
        results: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(n_cand)]

        for s_i in range(n_segs):
            st0 = int(seg_step_off[s_i])
            ns = int(seg_n_sim[s_i])
            st1 = st0 + ns
            tr = t_rels[s_i]
            n_tr = len(tr)

            qs_seg = q_out_all[:, st0:st1, :]
            dqs_seg = dq_out_all[:, st0:st1, :]
            is_seg = i_out_all[:, st0:st1, :]
            fin_mask = (
                np.isfinite(qs_seg).all(axis=(1, 2))
                & np.isfinite(dqs_seg).all(axis=(1, 2))
                & np.isfinite(is_seg).all(axis=(1, 2))
            )
            fin_idx = np.flatnonzero(fin_mask)

            if len(fin_idx) > 0:
                qs_f = qs_seg[fin_idx]
                dqs_f = dqs_seg[fin_idx]
                is_f = is_seg[fin_idx]
                if ns <= 1:
                    q_b = np.repeat(qs_f[:, :1, :], n_tr, axis=1)
                    dq_b = np.repeat(dqs_f[:, :1, :], n_tr, axis=1)
                    i_b = np.repeat(is_f[:, :1, :], n_tr, axis=1)
                else:
                    max_u = float(ns - 1)
                    tsim_end = max_u * dt
                    u_q = np.clip(tr * inv_dt, 0.0, max_u)
                    i0_q = np.minimum(u_q.astype(np.intp), ns - 2)
                    w_q = (u_q - i0_q)[None, :, None]
                    q0_f = qs_f[:, i0_q, :]
                    q_b = q0_f + w_q * (qs_f[:, i0_q + 1, :] - q0_f)
                    dq0_f = dqs_f[:, i0_q, :]
                    dq_b = dq0_f + w_q * (dqs_f[:, i0_q + 1, :] - dq0_f)

                    if shared_leads:
                        ti = np.clip(tr[:, None] + leads_mat[0, None, :], 0.0, tsim_end)
                        u_i = np.clip(ti * inv_dt, 0.0, max_u)
                        i0_i = np.minimum(u_i.astype(np.intp), ns - 2)
                        w_i = (u_i - i0_i)[None, :, :]
                        col_idx = np.arange(k_act)[None, :]
                        is0_f = is_f[:, i0_i, col_idx]
                        i_b = is0_f + w_i * (is_f[:, i0_i + 1, col_idx] - is0_f)
                    else:
                        leads_f = leads_mat[fin_idx]
                        ti = np.clip(tr[None, :, None] + leads_f[:, None, :], 0.0, tsim_end)
                        u_i = np.clip(ti * inv_dt, 0.0, max_u)
                        i0_i = np.minimum(u_i.astype(np.intp), ns - 2)
                        w_i = u_i - i0_i
                        c_idx = np.arange(len(fin_idx))[:, None, None]
                        col_idx = np.arange(k_act)[None, None, :]
                        is0_f = is_f[c_idx, i0_i, col_idx]
                        i_b = is0_f + w_i * (is_f[c_idx, i0_i + 1, col_idx] - is0_f)
            else:
                q_b = dq_b = i_b = np.empty((0, n_tr, k_act), dtype=np.float64)

            nan_arr: np.ndarray | None = None
            f_pos = 0
            for cand_i in range(n_cand):
                if fin_mask[cand_i]:
                    results[cand_i].append((q_b[f_pos], dq_b[f_pos], i_b[f_pos]))
                    f_pos += 1
                else:
                    if nan_arr is None:
                        nan_arr = np.full((n_tr, k_act), np.nan, dtype=np.float64)
                    results[cand_i].append((nan_arr, nan_arr, nan_arr))
        return results

    def _rollout_python_fallback(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        n_sim: int,
        k_act: int,
        has_diff: bool,
        diff_c0: int,
        diff_c1: int,
        act_arr: np.ndarray,
        qpos_adr: np.ndarray,
        dof_adr: np.ndarray,
        aids: np.ndarray,
        qc_mat: np.ndarray,
        dqc_mat: np.ndarray,
        kpc_mat: np.ndarray,
        kdc_mat: np.ndarray,
        use_residual_head: bool,
        q_out: np.ndarray,
        dq_out: np.ndarray,
        i_out: np.ndarray,
    ) -> None:
        """Exact double-precision reference Python loop mirroring `_c_kernel.py`."""
        dt = float(model.opt.timestep)
        inv_3 = 1.0 / 3.0
        T00, T01, T10, T11 = (float(self.t_diff[0]), float(self.t_diff[1]), float(self.t_diff[2]), float(self.t_diff[3]))
        clip = lambda x, lo, hi: lo if x < lo else (hi if x > hi else x)

        qadr = [int(qpos_adr[j]) for j in act_arr]
        dof = [int(dof_adr[j]) for j in act_arr]
        aid = [int(aids[j]) for j in act_arr]
        ib = [float(self.i_bias[j]) for j in act_arr]
        cp = [float(self.c_p[j]) for j in act_arr]
        cd = [float(self.c_d[j]) for j in act_arr]
        vm = [float(self.vel_mult[j]) for j in act_arr]
        imp = [float(self.i_max_pos[j]) for j in act_arr]
        imn = [float(self.i_max_neg[j]) for j in act_arr]
        icr = [clip(float(self.i_cont_ratio[j]), 0.25, 1.0) for j in act_arr]
        tau_th = [float(self.tau_i2t_s[j]) for j in act_arr]
        kemf = [float(self.k_emf[j]) for j in act_arr]
        alpha_e = [1.0 - math.exp(-dt / float(self.tau_elec_s[j])) for j in act_arr]
        kt = [float(self.k_t[j]) for j in act_arr]
        a1 = [float(self.link_a1[j]) for j in act_arr]
        a2 = [float(self.link_a2[j]) for j in act_arr]
        qmid = [float(self.q_mid[j]) for j in act_arr]
        qhalf = [float(self.q_half[j]) for j in act_arr]
        bm = [float(self.b_mech[j]) for j in act_arr]
        tcp = [float(self.tau_c_pos[j]) for j in act_arr]
        tcn = [float(self.tau_c_neg[j]) for j in act_arr]
        tst = [float(self.tau_strib[j]) for j in act_arr]
        vst = [float(self.v_strib[j]) for j in act_arr]
        vs = [float(self.v_smooth[j]) for j in act_arr]
        ifric = [float(self.imp_fric[j]) for j in act_arr]
        bl = [float(self.backlash[j]) for j in act_arr]
        kh = [float(self.k_hyst[j]) for j in act_arr]
        ml = [float(self.mu_load[j]) for j in act_arr]
        kq = [float(self.k_quad[j]) for j in act_arr]
        qk = [float(self.q_knee[j]) for j in act_arr]
        rcap = [float(self.res_cap[j]) for j in act_arr]
        rw = [tuple(float(w) for w in self.res_w[j]) for j in act_arr]
        has_res = [bool(use_residual_head and any(abs(w) > 1e-9 for w in rw[c])) for c in range(k_act)]

        q_prev = [0.0] * k_act
        z_play = [0.0] * k_act
        i_act = [0.0] * k_act
        s_therm = [0.0] * k_act
        use_th = [icr[c] < 0.999 and tau_th[c] > 1e-4 for c in range(k_act)]
        ic_sq = [((0.5 * (imp[c] + imn[c])) * icr[c]) ** 2 if use_th[c] else 0.0 for c in range(k_act)]
        denom_th = [
            max(((0.5 * (imp[c] + imn[c])) ** 2 - ic_sq[c]) * tau_th[c], 1e-7) if use_th[c] else 1.0
            for c in range(k_act)
        ]

        for c in range(k_act):
            q0 = float(data.qpos[qadr[c]])
            dq0 = float(data.qvel[dof[c]])
            q_out[0, c] = q0
            dq_out[0, c] = dq0
            if has_diff and (c == diff_c0 or c == diff_c1):
                continue
            q_prev[c] = q0
            ides0 = ib[c] + cp[c] * float(kpc_mat[0, c]) * (float(qc_mat[0, c]) - q0) + cd[c] * float(kdc_mat[0, c]) * (vm[c] * float(dqc_mat[0, c]) - dq0)
            i_act[c] = clip(ides0, -imn[c], imp[c])
            i_out[0, c] = i_act[c]

        if has_diff and diff_c0 >= 0 and diff_c1 >= 0:
            q00, q01 = float(data.qpos[qadr[diff_c0]]), float(data.qpos[qadr[diff_c1]])
            dq00, dq01 = float(data.qvel[dof[diff_c0]]), float(data.qvel[dof[diff_c1]])
            qp, qm = T00 * q00 + T01 * q01, T10 * q00 + T11 * q01
            dqp, dqm = T00 * dq00 + T01 * dq01, T10 * dq00 + T11 * dq01
            qcp = T00 * float(qc_mat[0, diff_c0]) + T01 * float(qc_mat[0, diff_c1])
            qcm = T10 * float(qc_mat[0, diff_c0]) + T11 * float(qc_mat[0, diff_c1])
            dqcp = T00 * float(dqc_mat[0, diff_c0]) + T01 * float(dqc_mat[0, diff_c1])
            dqcm = T10 * float(dqc_mat[0, diff_c0]) + T11 * float(dqc_mat[0, diff_c1])
            kpm = 0.5 * (float(kpc_mat[0, diff_c0]) + float(kpc_mat[0, diff_c1]))
            kdm = 0.5 * (float(kdc_mat[0, diff_c0]) + float(kdc_mat[0, diff_c1]))
            ibp = T00 * ib[diff_c0] + T01 * ib[diff_c1]
            ibm = T10 * ib[diff_c0] + T11 * ib[diff_c1]
            q_prev[diff_c0], q_prev[diff_c1] = qp, qm
            i_act[diff_c0] = clip(ibp + cp[diff_c0] * kpm * (qcp - qp) + cd[diff_c0] * kdm * (vm[diff_c0] * dqcp - dqp), -imn[diff_c0], imp[diff_c0])
            i_act[diff_c1] = clip(ibm + cp[diff_c1] * kpm * (qcm - qm) + cd[diff_c1] * kdm * (vm[diff_c1] * dqcm - dqm), -imn[diff_c1], imp[diff_c1])
            i_out[0, diff_c0] = T00 * i_act[diff_c0] + T10 * i_act[diff_c1]
            i_out[0, diff_c1] = T01 * i_act[diff_c0] + T11 * i_act[diff_c1]

        diverged = False
        for s in range(1, n_sim):
            if diverged:
                q_out[s, :] = math.nan
                dq_out[s, :] = math.nan
                i_out[s, :] = math.nan
                continue
            sm1 = s - 1
            for c in range(k_act):
                if has_diff and (c == diff_c0 or c == diff_c1):
                    continue
                qc_c, dqc_c = float(qc_mat[sm1, c]), float(dqc_mat[sm1, c])
                kpc_c, kdc_c = float(kpc_mat[sm1, c]), float(kdc_mat[sm1, c])
                q_c, dq_c = float(data.qpos[qadr[c]]), float(data.qvel[dof[c]])
                dq_step = q_c - q_prev[c]
                q_prev[c] = q_c
                zp = clip(z_play[c] + dq_step, -bl[c], bl[c]) if bl[c] > 1e-6 else 0.0
                z_play[c] = zp

                q_err = qc_c - q_c
                i_des = ib[c] + cp[c] * kpc_c * q_err + cd[c] * kdc_c * (vm[c] * dqc_c - dq_c)
                th_sc = (1.0 - (1.0 - icr[c]) * s_therm[c]) if use_th[c] else 1.0
                base_lim = imp[c] if i_des >= 0.0 else imn[c]
                dq_mot = max(0.0, dq_c) if i_des >= 0.0 else max(0.0, -dq_c)
                lim = max(0.12 * base_lim, base_lim * th_sc - kemf[c] * dq_mot)
                i_sat = lim * math.tanh(i_des / max(lim, 1e-4))
                i_c = i_act[c] + alpha_e[c] * (i_sat - i_act[c])
                i_act[c] = i_c
                if use_th[c]:
                    s_therm[c] = clip(s_therm[c] + (i_c * i_c - ic_sq[c]) / denom_th[c] * dt, 0.0, 1.0)

                qb = clip((q_c - qmid[c]) / qhalf[c], -1.2, 1.2)
                expo = clip(a1[c] * qb + a2[c] * (qb * qb - inv_3), -0.65, 0.65)
                tau_motor = kt[c] * math.exp(expo) * i_c

                dqk = q_c - qk[c]
                tau_nl_spring = (kq[c] * dqk * dqk) if (dqk > 0.0 and kq[c] > 0.0) else 0.0
                k_tan_nl = (2.0 * kq[c] * dqk) if (dqk > 0.0 and kq[c] > 0.0) else 0.0

                th_v = math.tanh(dq_c / vs[c])
                sig = 0.5 * (1.0 + th_v)
                tau_c_asym = tcp[c] * sig + tcn[c] * (1.0 - sig)
                strib = tst[c] * math.exp(-((dq_c / vst[c]) ** 2))
                extra_coul = max(0.0, tau_c_asym + strib + ml[c] * abs(tau_motor) - ifric[c])
                tau_diss = bm[c] * dq_c + extra_coul * th_v + kh[c] * zp + tau_nl_spring

                tau_res = 0.0
                if has_res[c]:
                    w = rw[c]
                    zn = zp / bl[c] if bl[c] > 1e-6 else 0.0
                    t08 = math.tanh(0.8 * dq_c)
                    t06 = math.tanh(0.6 * dq_c)
                    raw_res = (
                        w[0] * math.tanh(2.5 * q_err) + w[1] * t08
                        + w[2] * qb * math.tanh(2.0 * q_err) + w[3] * qb * t08
                        + w[4] * math.tanh(1.5 * i_c) * (1.0 - t06 * t06)
                        + w[5] * zn + w[6] * math.sin(math.pi * qb)
                        + w[7] * math.cos(math.pi * qb) * math.tanh(1.5 * q_err)
                    )
                    tau_res = rcap[c] * math.tanh(raw_res)

                kp_inst = max(0.02, kt[c] * cp[c] * kpc_c + k_tan_nl)
                kd_inst = max(0.001, kt[c] * cd[c] * kdc_c + bm[c])
                model.actuator_gainprm[aid[c], 0] = kp_inst
                model.actuator_biasprm[aid[c], 1] = -kp_inst
                model.actuator_biasprm[aid[c], 2] = -kd_inst
                data.ctrl[aid[c]] = qc_c
                data.qfrc_applied[dof[c]] = (tau_motor - tau_diss + tau_res) - (kp_inst * q_err - kd_inst * dq_c)

            if has_diff and diff_c0 >= 0 and diff_c1 >= 0:
                cs = (diff_c0, diff_c1)
                qj = (float(data.qpos[qadr[diff_c0]]), float(data.qpos[qadr[diff_c1]]))
                dqj = (float(data.qvel[dof[diff_c0]]), float(data.qvel[dof[diff_c1]]))
                qcj = (float(qc_mat[sm1, diff_c0]), float(qc_mat[sm1, diff_c1]))
                dqcj = (float(dqc_mat[sm1, diff_c0]), float(dqc_mat[sm1, diff_c1]))
                kpm = 0.5 * (float(kpc_mat[sm1, diff_c0]) + float(kpc_mat[sm1, diff_c1]))
                kdm = 0.5 * (float(kdc_mat[sm1, diff_c0]) + float(kdc_mat[sm1, diff_c1]))
                qm = (T00 * qj[0] + T01 * qj[1], T10 * qj[0] + T11 * qj[1])
                dqm = (T00 * dqj[0] + T01 * dqj[1], T10 * dqj[0] + T11 * dqj[1])
                qcm = (T00 * qcj[0] + T01 * qcj[1], T10 * qcj[0] + T11 * qcj[1])
                dqcm = (T00 * dqcj[0] + T01 * dqcj[1], T10 * dqcj[0] + T11 * dqcj[1])
                ibm = (T00 * ib[diff_c0] + T01 * ib[diff_c1], T10 * ib[diff_c0] + T11 * ib[diff_c1])
                tau_m = [0.0, 0.0]
                kp_m_l = [0.0, 0.0]
                kd_m_l = [0.0, 0.0]
                for mi, c in enumerate(cs):
                    dq_step = qm[mi] - q_prev[c]
                    q_prev[c] = qm[mi]
                    zp = clip(z_play[c] + dq_step, -bl[c], bl[c]) if bl[c] > 1e-6 else 0.0
                    z_play[c] = zp
                    i_des = ibm[mi] + cp[c] * kpm * (qcm[mi] - qm[mi]) + cd[c] * kdm * (vm[c] * dqcm[mi] - dqm[mi])
                    th_sc = (1.0 - (1.0 - icr[c]) * s_therm[c]) if use_th[c] else 1.0
                    base_lim = imp[c] if i_des >= 0.0 else imn[c]
                    dq_mot = max(0.0, dqm[mi]) if i_des >= 0.0 else max(0.0, -dqm[mi])
                    lim = max(0.12 * base_lim, base_lim * th_sc - kemf[c] * dq_mot)
                    i_sat = lim * math.tanh(i_des / max(lim, 1e-4))
                    i_c = i_act[c] + alpha_e[c] * (i_sat - i_act[c])
                    i_act[c] = i_c
                    if use_th[c]:
                        s_therm[c] = clip(s_therm[c] + (i_c * i_c - ic_sq[c]) / denom_th[c] * dt, 0.0, 1.0)
                    tau_mot = kt[c] * i_c
                    th_v = math.tanh(dqm[mi] / vs[c])
                    sig = 0.5 * (1.0 + th_v)
                    extra_coul = max(
                        0.0,
                        tcp[c] * sig + tcn[c] * (1.0 - sig) + tst[c] * math.exp(-((dqm[mi] / vst[c]) ** 2)) + ml[c] * abs(tau_mot) - ifric[c],
                    )
                    tau_m[mi] = tau_mot - (bm[c] * dqm[mi] + extra_coul * th_v + kh[c] * zp)
                    kp_m_l[mi] = kt[c] * cp[c] * kpm
                    kd_m_l[mi] = kt[c] * cd[c] * kdm + bm[c]

                tau_j = [T00 * tau_m[0] + T10 * tau_m[1], T01 * tau_m[0] + T11 * tau_m[1]]
                k_tan_j = [0.0, 0.0]
                for mi, c in enumerate(cs):
                    dqk = qj[mi] - qk[c]
                    if dqk > 0.0 and kq[c] > 0.0:
                        tau_j[mi] -= kq[c] * dqk * dqk
                        k_tan_j[mi] = 2.0 * kq[c] * dqk
                    if has_res[c]:
                        w = rw[c]
                        q_err = qcj[mi] - qj[mi]
                        qb = clip((qj[mi] - qmid[c]) / qhalf[c], -1.2, 1.2)
                        ij = (T00 * i_act[diff_c0] + T10 * i_act[diff_c1]) if mi == 0 else (T01 * i_act[diff_c0] + T11 * i_act[diff_c1])
                        t08, t06 = math.tanh(0.8 * dqj[mi]), math.tanh(0.6 * dqj[mi])
                        raw_res = (
                            w[0] * math.tanh(2.5 * q_err) + w[1] * t08
                            + w[2] * qb * math.tanh(2.0 * q_err) + w[3] * qb * t08
                            + w[4] * math.tanh(1.5 * ij) * (1.0 - t06 * t06)
                            + w[6] * math.sin(math.pi * qb) + w[7] * math.cos(math.pi * qb) * math.tanh(1.5 * q_err)
                        )
                        tau_j[mi] += rcap[c] * math.tanh(raw_res)

                kp_base = 0.5 * (kp_m_l[0] + kp_m_l[1])
                kd_imp = max(0.001, 0.5 * (kd_m_l[0] + kd_m_l[1]))
                for mi, c in enumerate(cs):
                    kp_imp = max(0.02, kp_base + k_tan_j[mi])
                    model.actuator_gainprm[aid[c], 0] = kp_imp
                    model.actuator_biasprm[aid[c], 1] = -kp_imp
                    model.actuator_biasprm[aid[c], 2] = -kd_imp
                    data.ctrl[aid[c]] = qcj[mi]
                    data.qfrc_applied[dof[c]] = tau_j[mi] - (kp_imp * (qcj[mi] - qj[mi]) - kd_imp * dqj[mi])

            mujoco.mj_step(model, data)
            for c in range(k_act):
                qv = float(data.qpos[qadr[c]])
                dqv = float(data.qvel[dof[c]])
                if (not math.isfinite(qv)) or (not math.isfinite(dqv)) or abs(qv) > 25.0 or abs(dqv) > 400.0:
                    diverged = True
                q_out[s, c] = qv
                dq_out[s, c] = dqv
                if has_diff and (c == diff_c0 or c == diff_c1):
                    continue
                i_out[s, c] = i_act[c]
            if has_diff and diff_c0 >= 0 and diff_c1 >= 0:
                i_out[s, diff_c0] = T00 * i_act[diff_c0] + T10 * i_act[diff_c1]
                i_out[s, diff_c1] = T01 * i_act[diff_c0] + T11 * i_act[diff_c1]
            if diverged:
                q_out[s, :] = math.nan
                dq_out[s, :] = math.nan
                i_out[s, :] = math.nan


class UnifiedPosteriorDR:
    """Correlated Ellipsoidal Domain Randomization sampler derived from Gauss-Newton Laplace covariance."""

    def __init__(self, config: UnifiedConfig):
        self.config = config
        self.joint_names = tuple(config.joint_names)

    @classmethod
    def from_json(cls, path: Path | str) -> "UnifiedPosteriorDR":
        return cls(UnifiedConfig.load(path))

    def sample_envs(
        self,
        num_envs: int,
        *,
        sigma_scale: float = 1.0,
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Sample `(num_envs, 21)` correlated SI dynamics + RS-485 bus delay jitter from the Laplace posterior."""
        num_envs = int(num_envs)
        if num_envs < 0:
            raise ValueError(f"num_envs must be >= 0, got {num_envs}")
        if not math.isfinite(sigma_scale) or sigma_scale < 0.0:
            raise ValueError(f"sigma_scale must be finite and >= 0, got {sigma_scale}")
        rng = np.random.default_rng(seed)
        n_j = len(self.joint_names)
        keys = ("stiffness", "damping", "armature", "frictionloss", "effort_limit", "jnt_stiffness")
        out = {k: np.empty((num_envs, n_j), dtype=np.float64) for k in keys}
        out["delay_ms"] = np.empty((num_envs, n_j), dtype=np.float64)
        for ji, jn in enumerate(self.joint_names):
            p = self.config.joints[jn]
            base_vec = np.log(
                np.maximum(
                    1e-6,
                    np.array([
                        p.implicit_stiffness,
                        p.implicit_damping,
                        p.armature,
                        max(1e-4, p.implicit_frictionloss),
                        p.nominal_effort_limit_peak,
                        max(1e-4, p.k_elast_nm_per_rad),
                    ], dtype=np.float64),
                )
            )
            blk = self.config.posterior_dr.get(jn)
            if blk is not None and "chol_log6" in blk:
                chol = np.asarray(blk["chol_log6"], dtype=np.float64)
                if chol.shape != (6, 6) or not np.all(np.isfinite(chol)):
                    raise ValueError(f"posterior_dr[{jn!r}]['chol_log6'] must be a finite (6, 6) matrix, got {chol.shape}")
                z = np.clip(rng.standard_normal((num_envs, 6)), -2.5, 2.5)
                draws = np.exp(base_vec[None, :] + float(sigma_scale) * (z @ chol.T))
            else:
                draws = np.exp(base_vec[None, :]) * np.ones((num_envs, 6), dtype=np.float64)
            for col, k in enumerate(keys):
                out[k][:, ji] = draws[:, col]
            jitter_std = float(blk.get("delay_jitter_std_ms", 2.2)) if blk is not None else 2.2
            d_draws = float(p.delay_ms) + float(sigma_scale) * jitter_std * np.clip(rng.standard_normal(num_envs), -2.0, 2.0)
            out["delay_ms"][:, ji] = np.clip(d_draws, 8.0, 48.0)
        return out
