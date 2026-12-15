"""Multi-simulator asset exporter: MuJoCo XML (SI + 45-deg tendons, 1:1 joint-ordered ctrl), OpenUSD `.usda`, & Isaac Lab Cfg."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import minimize

from .constants import DOF, FINGER_JOINTS, HW_LIMITS_DEG, POLICY_JOINT_NAMES, SDK_JOINT_NAMES, T_DIFF_45, THUMB_DIFF_PAIR
from .dynamics import UnifiedConfig, UnifiedRevo3Model, zoh_interval_average
from .model import build_model_index, compile_revo3_model
from .paths import default_usd_path, default_xml_path


def _safe_relpath_posix(target: Path, start: Path) -> str:
    """Compute POSIX-formatted relative path, falling back to absolute POSIX path across Windows drives."""
    try:
        return Path(os.path.relpath(target, start)).as_posix()
    except ValueError:
        return target.resolve().as_posix()


def joint_ctrl_to_xml_ctrl(
    q_cmd: np.ndarray,
    config: UnifiedConfig,
    *,
    dq_cmd: np.ndarray | None = None,
    kp_cmd: float | np.ndarray = 2.0,
    kd_cmd: float | np.ndarray = 0.2,
    thumb_ctrl_space: str = "joint",
    use_distilled: bool = False,
) -> np.ndarray:
    """Map joint-space targets `(q_cmd, optional dq_cmd)` (in `config.joint_names` order) to MuJoCo `data.ctrl`.

    When `dq_cmd` is provided, uses the exact affine PD identity:
    `Kp * (q_cmd - q) + Kd * (vel_mult * dq_cmd - dq) == Kp * ((q_cmd + (Kd * vel_mult / Kp) * dq_cmd) - q) - Kd * dq`
    preserving all 21 actuators (`nu = 21`) with full MIT velocity feedforward.
    """
    ctrl = np.asarray(q_cmd, dtype=np.float64).copy()
    if dq_cmd is not None:
        dqc = np.broadcast_to(np.asarray(dq_cmd, dtype=np.float64), ctrl.shape)
        kp_arr = np.broadcast_to(np.asarray(kp_cmd, dtype=np.float64), ctrl.shape)
        kd_arr = np.broadcast_to(np.asarray(kd_cmd, dtype=np.float64), ctrl.shape)
        for j, jn in enumerate(config.joint_names):
            p = config.joints[jn]
            dm = p.distilled_native_mjcf if (use_distilled and p.distilled_native_mjcf) else None
            kp_s = (dm["stiffness_nm_per_rad"] / 2.0) if dm else (p.k_t_nm_per_a * p.c_p_a_per_unit_rad)
            kd_s = (dm["damping_nms_per_rad"] / 0.2) if dm else (p.k_t_nm_per_a * p.c_d_a_per_unit_rads)
            kp_eff = kp_s * kp_arr[..., j]
            kd_eff = kd_s * p.vel_mult * kd_arr[..., j]
            ctrl[..., j] = ctrl[..., j] + np.where(
                kp_eff > 1e-6,
                (kd_eff / np.maximum(kp_eff, 1e-6)) * dqc[..., j],
                0.0,
            )
    if (
        thumb_ctrl_space == "tendon"
        and config.thumb_differential
        and THUMB_DIFF_PAIR[0] in config.joint_names
        and THUMB_DIFF_PAIR[1] in config.joint_names
    ):
        i0 = config.joint_names.index(THUMB_DIFF_PAIR[0])
        i1 = config.joint_names.index(THUMB_DIFF_PAIR[1])
        T = np.asarray(config.thumb_T, dtype=np.float64)
        c0 = ctrl[..., i0].copy()
        c1 = ctrl[..., i1].copy()
        ctrl[..., i0] = T[0, 0] * c0 + T[0, 1] * c1
        ctrl[..., i1] = T[1, 0] * c0 + T[1, 1] * c1
    return ctrl


def export_mujoco_xml(
    config: UnifiedConfig,
    out_xml: Path | str,
    *,
    base_xml: Path | str | None = None,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
    standalone: bool = False,
    thumb_ctrl_space: str = "joint",
    use_peak_effort: bool = True,
    use_distilled: bool = True,
) -> Path:
    """Export a portable MuJoCo MJCF with SI dynamics, `IMPLICITFAST`, and 45-deg thumb tendons.

    Actuators are emitted strictly in `config.joint_names` (0..20) order so `data.ctrl[i]` always
    corresponds to joint `i` with zero index shift:
      - `thumb_ctrl_space="joint"` (default): `data.ctrl[0..20]` directly accepts joint angles `[rad]`
        on all 21 joints (leveraging `T_45^T (kp I) T_45 = kp I` for symmetric differential motors),
        while the two 45-deg `<fixed>` tendons preserve exact motor-space rotor armature, viscous drag,
        and coupled Coulomb dry friction.
      - `thumb_ctrl_space="tendon"`: `ctrl[4]` and `ctrl[5]` drive `thumb_diff_0` and `thumb_diff_1`
        directly in 45-deg tendon coordinates (`ctrl[6..20]` remain 1:1 aligned with joints `6..20`).
    """
    if not (math.isfinite(sim_dt) and sim_dt > 0.0):
        raise ValueError(f"sim_dt must be finite and positive, got {sim_dt}")
    if not (math.isfinite(kp_cmd) and kp_cmd >= 0.0 and math.isfinite(kd_cmd) and kd_cmd >= 0.0):
        raise ValueError(f"kp_cmd and kd_cmd must be finite and nonnegative, got kp={kp_cmd}, kd={kd_cmd}")
    if thumb_ctrl_space not in ("joint", "tendon"):
        raise ValueError(f"thumb_ctrl_space must be 'joint' or 'tendon', got {thumb_ctrl_space!r}")

    out_path = Path(out_xml).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_xml = default_xml_path(config.side) if base_xml is None else Path(base_xml).expanduser().resolve(strict=True)

    tree = ET.parse(src_xml)
    root = tree.getroot()

    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    if standalone:
        for sub in ("meshes", "textures"):
            sdir = src_xml.parent / sub
            ddir = out_path.parent / sub
            if sdir.is_dir() and sdir.resolve() != ddir.resolve():
                shutil.copytree(sdir, ddir, dirs_exist_ok=True)
        comp.set("meshdir", ".")
        comp.set("texturedir", ".")
    else:
        rel_dir = _safe_relpath_posix(src_xml.parent, out_path.parent)
        comp.set("meshdir", rel_dir)
        comp.set("texturedir", rel_dir)

    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", f"{sim_dt:.6f}")
    opt.set("integrator", "implicitfast")
    opt.set("solver", "Newton")
    opt.set("gravity", " ".join(f"{g:.6f}" for g in config.gravity))

    # Write SI mechanical properties onto every hinge joint
    for j_el in root.iter("joint"):
        jn = j_el.get("name")
        if jn not in config.joints:
            continue
        p = config.joints[jn]
        dm = p.distilled_native_mjcf if (use_distilled and p.distilled_native_mjcf) else None
        lo_r, hi_r = (math.radians(v) for v in HW_LIMITS_DEG[jn])
        j_el.set("limited", "true")
        j_el.set("range", f"{lo_r:.8f} {hi_r:.8f}")
        k_sp = dm["jnt_stiffness_nm_per_rad"] if dm else p.k_elast_nm_per_rad
        q_sp = dm["qpos_spring_rad"] if dm else p.q_rest_rad
        fric_j = dm["frictionloss_nm"] if dm else (0.5 * (p.tau_c_pos_nm + p.tau_c_neg_nm))
        j_el.set("stiffness", f"{k_sp:.6f}")
        j_el.set("springref", f"{q_sp:.6f}")
        if config.thumb_differential and jn in THUMB_DIFF_PAIR:
            # Motor inertia/damping/friction live on the 45-deg orthonormal <fixed> tendons
            j_el.set("armature", "0.0")
            j_el.set("damping", "0.0")
            j_el.set("frictionloss", "0.0")
        else:
            j_el.set("armature", f"{p.armature:.7f}")
            j_el.set("damping", f"{p.b_mech_nm_s_per_rad:.6f}")
            j_el.set("frictionloss", f"{fric_j:.6f}")

    for tag in ("tendon", "actuator"):
        old = root.find(tag)
        if old is not None:
            root.remove(old)

    # Author symmetric 45-deg thumb differential <fixed> tendons for motor-space inertia/damping/friction
    if config.thumb_differential:
        tendon_el = ET.SubElement(root, "tendon")
        p0, p1 = config.joints[THUMB_DIFF_PAIR[0]], config.joints[THUMB_DIFF_PAIR[1]]
        T = np.asarray(config.thumb_T, dtype=np.float64)
        for mode, pm in enumerate((p0, p1)):
            dm_t = pm.distilled_native_mjcf if (use_distilled and pm.distilled_native_mjcf) else None
            fric_t = dm_t["frictionloss_nm"] if dm_t else (0.5 * (pm.tau_c_pos_nm + pm.tau_c_neg_nm))
            tname = f"thumb_diff_{mode}"
            t_el = ET.SubElement(
                tendon_el,
                "fixed",
                name=tname,
                armature=f"{pm.armature:.7f}",
                damping=f"{pm.b_mech_nm_s_per_rad:.6f}",
                frictionloss=f"{fric_t:.6f}",
            )
            for col, jn_c in enumerate(THUMB_DIFF_PAIR):
                ET.SubElement(t_el, "joint", joint=jn_c, coef=f"{T[mode, col]:.12f}")

    # Emit all 21 actuators strictly in `config.joint_names` order (zero index shift!)
    act_el = ET.SubElement(root, "actuator")
    kp_ratio = float(kp_cmd) / 2.0
    kd_ratio = float(kd_cmd) / 0.2
    for jn in config.joint_names:
        p = config.joints[jn]
        dm = p.distilled_native_mjcf if (use_distilled and p.distilled_native_mjcf) else None
        if dm:
            kp_si = dm["stiffness_nm_per_rad"] * kp_ratio
            kd_si = dm["damping_nms_per_rad"] * kd_ratio
            eff_pk = dm.get("effort_limit_peak_nm", p.nominal_effort_limit_peak)
            eff = eff_pk if use_peak_effort else max(0.06, eff_pk * p.i_cont_ratio)
        else:
            kp_si = p.k_t_nm_per_a * p.c_p_a_per_unit_rad * kp_cmd
            kd_si = p.k_t_nm_per_a * p.c_d_a_per_unit_rad_s_compat * kd_cmd if hasattr(p, "c_d_a_per_unit_rad_s_compat") else p.k_t_nm_per_a * p.c_d_a_per_unit_rads * kd_cmd
            eff = p.nominal_effort_limit_peak if use_peak_effort else p.nominal_effort_limit_cont
        if config.thumb_differential and thumb_ctrl_space == "tendon" and jn in THUMB_DIFF_PAIR:
            mode = 0 if jn == THUMB_DIFF_PAIR[0] else 1
            tname = f"thumb_diff_{mode}"
            ET.SubElement(
                act_el,
                "general",
                name=f"act_{tname}",
                tendon=tname,
                biastype="affine",
                gainprm=f"{kp_si:.6f} 0 0",
                biasprm=f"0 {-kp_si:.6f} {-kd_si:.6f}",
                forcelimited="true",
                forcerange=f"{-eff:.6f} {eff:.6f}",
            )
        else:
            ET.SubElement(
                act_el,
                "general",
                name=f"{jn}_actuator",
                joint=jn,
                biastype="affine",
                gainprm=f"{kp_si:.6f} 0 0",
                biasprm=f"0 {-kp_si:.6f} {-kd_si:.6f}",
                forcelimited="true",
                forcerange=f"{-eff:.6f} {eff:.6f}",
            )

    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    return out_path


def compute_isaaclab_si_params(
    config: UnifiedConfig,
    *,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
) -> dict[str, Any]:
    """Compute true SI (`N*m`, `kg*m^2`, `N*m/rad`) 21-DoF Isaac Lab / PhysX actuator parameter map."""
    if not (math.isfinite(sim_dt) and sim_dt > 0.0):
        raise ValueError(f"sim_dt must be finite and positive, got {sim_dt}")
    if not (math.isfinite(kp_cmd) and kp_cmd >= 0.0 and math.isfinite(kd_cmd) and kd_cmd >= 0.0):
        raise ValueError(f"kp_cmd and kd_cmd must be finite and nonnegative, got kp={kp_cmd}, kd={kd_cmd}")
    payload: dict[str, Any] = {
        "format": "revo3-unified-fusion-isaaclab-si-v2",
        "side": config.side,
        "units": "SI (N*m, kg*m^2, N*m/rad, N*m*s/rad)",
        "reference_mit_gains": {"kp_cmd": float(kp_cmd), "kd_cmd": float(kd_cmd)},
        "sim_dt_s": float(sim_dt),
        "thumb_differential": {
            "enabled": bool(config.thumb_differential),
            "joints": list(THUMB_DIFF_PAIR),
            "T_matrix": config.thumb_T,
            "note": "Use make_revo3_unified_greybox_cfg() for exact GPU 45-deg differential, passive skin spring, & i^2*t.",
        },
        "armature": {},
        "stiffness_nm_per_rad": {},
        "damping_nms_per_rad": {},
        "viscous_b_mech_nms_per_rad": {},
        "friction_nm": {},
        "effort_limit_cont_nm": {},
        "effort_limit_peak_nm": {},
        "k_t_nm_per_a": {},
        "kp_scale_nm_per_unit_rad": {},
        "kd_scale_nms_per_unit_rad": {},
        "c_p_a_per_unit_rad": {},
        "c_d_a_per_unit_rads": {},
        "vel_mult": {},
        "delay_s": {},
        "current_obs_lead_s": {},
        "passive_spring_stiffness_nm_per_rad": {},
        "passive_spring_ref_rad": {},
        "passive_spring_quad_nm_per_rad2": {},
        "passive_spring_knee_rad": {},
        "load_friction_mu": {},
        "backlash_rad": {},
    }
    kp_ratio = float(kp_cmd) / 2.0
    kd_ratio = float(kd_cmd) / 0.2
    for jn in config.joint_names:
        p = config.joints[jn]
        dm = p.distilled_native_mjcf
        kp_s_si = (dm["stiffness_nm_per_rad"] / 2.0) if dm else (p.k_t_nm_per_a * p.c_p_a_per_unit_rad)
        kd_s_si = (dm["damping_nms_per_rad"] / 0.2) if dm else (p.k_t_nm_per_a * p.c_d_a_per_unit_rads)
        fric_v = dm["frictionloss_nm"] if dm else (0.5 * float(p.tau_c_pos_nm + p.tau_c_neg_nm))
        eff_pk = dm.get("effort_limit_peak_nm", p.nominal_effort_limit_peak) if dm else p.nominal_effort_limit_peak
        k_sp = dm["jnt_stiffness_nm_per_rad"] if dm else p.k_elast_nm_per_rad
        q_sp = dm["qpos_spring_rad"] if dm else p.q_rest_rad
        payload["armature"][jn] = round(float(p.armature), 7)
        payload["kp_scale_nm_per_unit_rad"][jn] = round(float(kp_s_si), 6)
        payload["kd_scale_nms_per_unit_rad"][jn] = round(float(kd_s_si), 6)
        payload["stiffness_nm_per_rad"][jn] = round(float(kp_s_si * kp_cmd), 6)
        payload["damping_nms_per_rad"][jn] = round(float(kd_s_si * kd_cmd), 6)
        payload["viscous_b_mech_nms_per_rad"][jn] = round(float(p.b_mech_nm_s_per_rad), 6)
        payload["friction_nm"][jn] = round(float(fric_v), 6)
        payload["effort_limit_cont_nm"][jn] = round(float(max(0.06, eff_pk * p.i_cont_ratio)), 6)
        payload["effort_limit_peak_nm"][jn] = round(float(eff_pk), 6)
        payload["k_t_nm_per_a"][jn] = round(float(p.k_t_nm_per_a), 6)
        payload["c_p_a_per_unit_rad"][jn] = round(float(p.c_p_a_per_unit_rad), 5)
        payload["c_d_a_per_unit_rads"][jn] = round(float(p.c_d_a_per_unit_rads), 5)
        payload["vel_mult"][jn] = round(float(p.vel_mult), 5)
        payload["delay_s"][jn] = round(float(p.delay_ms * 1e-3), 6)
        payload["current_obs_lead_s"][jn] = round(float(p.current_obs_lead_ms * 1e-3), 6)
        payload["passive_spring_stiffness_nm_per_rad"][jn] = round(float(k_sp), 6)
        payload["passive_spring_ref_rad"][jn] = round(float(q_sp), 5)
        payload["passive_spring_quad_nm_per_rad2"][jn] = round(float(p.k_elast_quad_nm_per_rad2), 6)
        payload["passive_spring_knee_rad"][jn] = round(float(p.q_knee_rad), 5)
        payload["load_friction_mu"][jn] = round(float(p.mu_load), 6)
        payload["backlash_rad"][jn] = round(float(p.backlash_rad), 6)

    delays = list(payload["delay_s"].values())
    mean_d = float(np.mean(delays))
    payload["delay_summary"] = {
        "mean_delay_s": round(mean_d, 6),
        "min_delay_steps": max(0, int(round(min(delays) / sim_dt))),
        "mean_delay_steps": max(0, int(round(mean_d / sim_dt))),
        "max_delay_steps": max(0, int(round(max(delays) / sim_dt))),
    }
    return payload


def export_isaaclab_usda(
    config: UnifiedConfig,
    out_usda: Path | str,
    *,
    base_usd: Path | str | None = None,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
    standalone: bool = False,
    use_peak_effort: bool = True,
) -> Path:
    """Export an OpenUSD `.usda` sublayer authoring true SI (`N*m`) PhysX joint, drive & passive-spring properties."""
    out_path = Path(out_usda).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_usd = default_usd_path(config.side) if base_usd is None else Path(base_usd).expanduser().resolve(strict=True)

    if standalone:
        dst_usd = out_path.parent / src_usd.name
        if src_usd != dst_usd:
            shutil.copy2(src_usd, dst_usd)
        src_tex = src_usd.parent / "textures"
        dst_tex = out_path.parent / "textures"
        if src_tex.is_dir() and src_tex.resolve() != ddir_resolve(dst_tex):
            shutil.copytree(src_tex, dst_tex, dirs_exist_ok=True)
        sublayer_rel = f"./{src_usd.name}"
    else:
        sublayer_rel = _safe_relpath_posix(src_usd, out_path.parent)

    params = compute_isaaclab_si_params(config, kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt)
    eff_key = "effort_limit_peak_nm" if use_peak_effort else "effort_limit_cont_nm"
    deg_scale = math.pi / 180.0
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "revo3_single"',
        '    doc = "REVO3-Unified-SysID identified OpenUSD overlay (SI N*m; UsdPhysicsDriveAPI angular stiffness/damping in N*m/deg = SI * pi/180)."',
        "    metersPerUnit = 1",
        "    subLayers = [",
        f"        @{sublayer_rel}@",
        "    ]",
        '    upAxis = "Z"',
        ")",
        "",
        'over "revo3_single"',
        "{",
        '    over "joints"',
        "    {",
    ]
    for jn in SDK_JOINT_NAMES:
        arm = params["armature"][jn]
        fric = params["friction_nm"][jn]
        stiff = params["stiffness_nm_per_rad"][jn]
        damp_tot = round(params["damping_nms_per_rad"][jn] + params["viscous_b_mech_nms_per_rad"][jn], 6)
        stiff_deg = round(stiff * deg_scale, 8)
        damp_deg = round(damp_tot * deg_scale, 8)
        max_f = params[eff_key][jn]
        k_sp = params["passive_spring_stiffness_nm_per_rad"][jn]
        q_sp = params["passive_spring_ref_rad"][jn]
        lo_d, hi_d = HW_LIMITS_DEG[jn]
        lines.extend([
            f'        over "{jn}" (',
            '            prepend apiSchemas = ["PhysxJointAPI"]',
            "        )",
            "        {",
            f"            float physics:lowerLimit = {lo_d}",
            f"            float physics:upperLimit = {hi_d}",
            f"            float physxJoint:armature = {arm}",
            f"            float physxJoint:jointFriction = {fric}",
            f"            float drive:angular:physics:stiffness = {stiff_deg}",
            f"            float drive:angular:physics:damping = {damp_deg}",
            f"            float drive:angular:physics:maxForce = {max_f}",
            f"            custom float revo3:driveStiffnessNmPerRad = {stiff}",
            f"            custom float revo3:driveDampingNmsPerRad = {damp_tot}",
            f"            custom float revo3:passiveSpringStiffnessNmPerRad = {k_sp}",
            f"            custom float revo3:passiveSpringRefRad = {q_sp}",
            "        }",
        ])
    lines.extend(["    }", "}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def ddir_resolve(p: Path) -> Path:
    return p.resolve()


_ISAACLAB_CFG_TEMPLATE = '''"""Auto-generated Isaac Lab ArticulationCfg for BrainCo REVO3 Ultra21 (Unified SI Fusion).

Zero hardcoded paths: all USD and JSON files resolve relative to this module.
All stiffness, damping, friction, armature, passive spring, and effort limits are in true SI [N*m, kg*m^2].

Usage inside Isaac Lab::

    from isaaclab_revo3_cfg import (
        make_revo3_unified_greybox_cfg, # Full GPU 45-deg thumb diff + passive skin spring + i^2*t + Back-EMF
        make_revo3_delayed_pd_cfg,      # Standard DelayedPDActuatorCfg (true SI N*m)
        make_revo3_implicit_cfg,        # High-throughput ImplicitActuatorCfg for RL
    )
    robot_cfg = make_revo3_unified_greybox_cfg(kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002)
"""
from __future__ import annotations

import json
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
USD_PATH = (_THIS_DIR / "{usda_name}").resolve()
PARAMS_JSON_PATH = (_THIS_DIR / "{params_json_name}").resolve()
UNIFIED_JSON_PATH = (_THIS_DIR / "{unified_json_name}").resolve()

IDENTIFIED_SI_PARAMS = json.loads(PARAMS_JSON_PATH.read_text(encoding="utf-8"))


def _si_gains(
    kp_cmd: float,
    kd_cmd: float,
    *,
    include_viscous_in_damping: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    stiffness = {{j: float(s) * float(kp_cmd) for j, s in IDENTIFIED_SI_PARAMS["kp_scale_nm_per_unit_rad"].items()}}
    damping = {{
        j: float(s) * float(kd_cmd)
        + (float(IDENTIFIED_SI_PARAMS["viscous_b_mech_nms_per_rad"][j]) if include_viscous_in_damping else 0.0)
        for j, s in IDENTIFIED_SI_PARAMS["kd_scale_nms_per_unit_rad"].items()
    }}
    return stiffness, damping


def _supports_field(cls, field_name: str) -> bool:
    fields = getattr(cls, "__dataclass_fields__", None)
    return bool(fields and field_name in fields)


def _filter_cfg_kwargs(cls, kwargs: dict) -> dict:
    fields = getattr(cls, "__dataclass_fields__", None)
    if not fields:
        return kwargs
    return {{k: v for k, v in kwargs.items() if k in fields}}


def _spawn_cfg(usd_path: Path | str | None = None):
    import isaaclab.sim as sim_utils

    path = USD_PATH if usd_path is None else Path(usd_path).expanduser().resolve()
    return sim_utils.UsdFileCfg(
        usd_path=str(path),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
            fix_root_link=True,
        ),
    )


def make_revo3_implicit_cfg(
    *,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    use_peak_effort: bool = True,
    usd_path: Path | str | None = None,
):
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    has_visc = _supports_field(ImplicitActuatorCfg, "viscous_friction")
    stiffness, damping = _si_gains(kp_cmd, kd_cmd, include_viscous_in_damping=not has_visc)
    eff = dict(IDENTIFIED_SI_PARAMS["effort_limit_peak_nm" if use_peak_effort else "effort_limit_cont_nm"])
    kw = _filter_cfg_kwargs(
        ImplicitActuatorCfg,
        dict(
            joint_names_expr=[".*_joint"],
            stiffness=stiffness,
            damping=damping,
            effort_limit_sim=eff,
            effort_limit=eff,
            armature=dict(IDENTIFIED_SI_PARAMS["armature"]),
            friction=dict(IDENTIFIED_SI_PARAMS["friction_nm"]),
            viscous_friction=dict(IDENTIFIED_SI_PARAMS["viscous_b_mech_nms_per_rad"]),
        ),
    )
    return ArticulationCfg(
        spawn=_spawn_cfg(usd_path),
        actuators={{"revo3_hand": ImplicitActuatorCfg(**kw)}},
    )


def make_revo3_delayed_pd_cfg(
    *,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
    use_peak_effort: bool = True,
    usd_path: Path | str | None = None,
):
    from isaaclab.actuators import DelayedPDActuatorCfg
    from isaaclab.assets import ArticulationCfg

    has_visc = _supports_field(DelayedPDActuatorCfg, "viscous_friction")
    stiffness, damping = _si_gains(kp_cmd, kd_cmd, include_viscous_in_damping=not has_visc)
    eff = dict(IDENTIFIED_SI_PARAMS["effort_limit_peak_nm" if use_peak_effort else "effort_limit_cont_nm"])
    delays = list(IDENTIFIED_SI_PARAMS["delay_s"].values())
    min_d = max(0, int(round(min(delays) / sim_dt)))
    max_d = max(min_d, int(round(max(delays) / sim_dt)))
    kw = _filter_cfg_kwargs(
        DelayedPDActuatorCfg,
        dict(
            joint_names_expr=[".*_joint"],
            stiffness=stiffness,
            damping=damping,
            effort_limit_sim=eff,
            effort_limit=eff,
            armature=dict(IDENTIFIED_SI_PARAMS["armature"]),
            friction=dict(IDENTIFIED_SI_PARAMS["friction_nm"]),
            viscous_friction=dict(IDENTIFIED_SI_PARAMS["viscous_b_mech_nms_per_rad"]),
            min_delay=min_d,
            max_delay=max_d,
        ),
    )
    return ArticulationCfg(
        spawn=_spawn_cfg(usd_path),
        actuators={{"revo3_hand": DelayedPDActuatorCfg(**kw)}},
    )


def make_revo3_unified_greybox_cfg(
    *,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
    include_passive_spring: bool = True,
    use_residual_head: bool = True,
    usd_path: Path | str | None = None,
):
    """Full GPU-batched grey-box Isaac Lab ArticulationCfg (45-deg thumb diff + passive skin spring + i^2*t + Back-EMF)."""
    from isaaclab.assets import ArticulationCfg
    from revo3_unified.isaaclab_actuator import Revo3UnifiedIsaacLabActuatorCfg

    # Internal motor current/Back-EMF/i^2*t saturation is already enforced inside Revo3UnifiedIsaacLabActuator;
    # set a generous outer PhysX safety ceiling so 2-motor differential, four-bar linkage Jacobian, and spring
    # torques are not double-clipped at single-motor peak, and zero out authored USD drives/friction.
    outer_eff = {{j: round(max(3.5, 4.0 * float(v)), 4) for j, v in IDENTIFIED_SI_PARAMS["effort_limit_peak_nm"].items()}}
    kw = _filter_cfg_kwargs(
        Revo3UnifiedIsaacLabActuatorCfg,
        dict(
            joint_names_expr=[".*_joint"],
            unified_json=str(UNIFIED_JSON_PATH),
            kp_cmd=float(kp_cmd),
            kd_cmd=float(kd_cmd),
            sim_dt=float(sim_dt),
            include_passive_spring=bool(include_passive_spring),
            use_residual_head=bool(use_residual_head),
            stiffness=0.0,
            damping=0.0,
            friction=0.0,
            viscous_friction=0.0,
            effort_limit_sim=outer_eff,
            effort_limit=outer_eff,
            armature=dict(IDENTIFIED_SI_PARAMS["armature"]),
        ),
    )
    return ArticulationCfg(
        spawn=_spawn_cfg(usd_path),
        actuators={{"revo3_hand": Revo3UnifiedIsaacLabActuatorCfg(**kw)}},
    )
'''


def distill_native_xml_params(
    config: UnifiedConfig,
    *,
    xml_path: Path | str | None = None,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
) -> dict[str, dict[str, float]]:
    """Distill optimal linear MJCF/PhysX parameters (`stiffness, damping, frictionloss, effort_limit, jnt_stiffness, qpos_spring`)
    so pure vanilla MuJoCo `mj_step(m, d)` (without custom grey-box runtime code) closely matches the full Grey-Box C kernel.
    """
    import tempfile

    if not (math.isfinite(sim_dt) and sim_dt > 0.0):
        raise ValueError(f"sim_dt must be finite and positive, got {sim_dt}")
    if not (math.isfinite(kp_cmd) and kp_cmd >= 0.0 and math.isfinite(kd_cmd) and kd_cmd >= 0.0):
        raise ValueError(f"kp_cmd and kd_cmd must be finite and nonnegative, got kp={kp_cmd}, kd={kd_cmd}")

    # 1. Build a rich 4.0s multi-regime synthetic reference trajectory (chirp + fast large step + fine step)
    t_cmd = np.arange(200, dtype=np.float64) * 0.02  # 4.0 s @ 50 Hz
    n_c = len(t_cmd)
    q_cmd = np.zeros((n_c, DOF), dtype=np.float64)
    for ji, jn in enumerate(config.joint_names):
        lo_r, hi_r = (math.radians(v) for v in HW_LIMITS_DEG[jn])
        mid = 0.5 * (lo_r + hi_r)
        amp = 0.36 * (hi_r - lo_r)
        # 0..2s chirp, 2..3s large step, 3..4s return + medium step
        chirp = mid + amp * np.sin(2.0 * np.pi * (0.45 + 0.55 * (t_cmd / 2.0)) * t_cmd)
        step_hi = mid + 0.85 * amp
        step_lo = mid - 0.70 * amp
        q_j = np.where(t_cmd < 2.0, chirp, np.where(t_cmd < 3.0, step_hi, step_lo))
        q_cmd[:, ji] = np.clip(q_j, lo_r + 0.01, hi_r - 0.01)
    dq_cmd = np.gradient(q_cmd, t_cmd, axis=0)

    m_gb = compile_revo3_model(xml_path, align_hw_limits=True, dt=sim_dt, gravity=config.gravity)
    idx_gb = build_model_index(m_gb, config.joint_names)
    vm_gb = UnifiedRevo3Model.from_config(config)
    q_init = q_cmd[0].copy()
    q_ref, _, _ = vm_gb.rollout_mujoco(
        m_gb, idx_gb, t_cmd, q_cmd, dq_cmd, kp_cmd, kd_cmd, t_cmd, q_init, use_residual_head=True,
    )

    with tempfile.TemporaryDirectory() as td:
        tmp_xml = Path(td) / "base_native.xml"
        export_mujoco_xml(config, tmp_xml, base_xml=xml_path, kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt, use_distilled=False)
        m_nat = mujoco.MjModel.from_xml_path(str(tmp_xml))
    m_nat.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    d_nat = mujoco.MjData(m_nat)

    n_sim = int(math.ceil((float(t_cmd[-1]) + sim_dt) / sim_dt)) + 1
    t_sim = np.arange(n_sim, dtype=np.float64) * sim_dt
    q_delayed = np.empty((n_sim, DOF), dtype=np.float64)
    dq_delayed = np.empty((n_sim, DOF), dtype=np.float64)
    vel_mults = np.array([config.joints[jn].vel_mult for jn in config.joint_names], dtype=np.float64)
    for ji, jn in enumerate(config.joint_names):
        tl = t_sim - config.joints[jn].delay_ms * 1e-3
        q_delayed[:, ji] = zoh_interval_average(t_cmd, q_cmd[:, ji], tl, sim_dt, float(q_cmd[0, ji]))
        dq_delayed[:, ji] = zoh_interval_average(t_cmd, dq_cmd[:, ji], tl, sim_dt, 0.0)

    is_tendon_ctrl = mujoco.mj_name2id(m_nat, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_thumb_diff_0") >= 0
    jids = [mujoco.mj_name2id(m_nat, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in config.joint_names]
    aids: list[int] = []
    for jn in config.joint_names:
        if is_tendon_ctrl and config.thumb_differential and jn in THUMB_DIFF_PAIR:
            t_idx = 0 if jn == THUMB_DIFF_PAIR[0] else 1
            aid = mujoco.mj_name2id(m_nat, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_thumb_diff_{t_idx}")
        else:
            aid = mujoco.mj_name2id(m_nat, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jn}_actuator")
        if aid < 0:
            raise ValueError(f"Missing actuator for joint {jn!r} in temporary distillation MJCF")
        aids.append(int(aid))
    qadrs = [int(m_nat.jnt_qposadr[j]) for j in jids]
    dofs = [int(m_nat.jnt_dofadr[j]) for j in jids]
    name_to_i = {jn: i for i, jn in enumerate(config.joint_names)}
    T_mat = np.asarray(config.thumb_T, dtype=np.float64)

    def _build_ctrl_matrix() -> np.ndarray:
        kp_cur = np.maximum(m_nat.actuator_gainprm[aids, 0], 1e-6)
        kd_cur = -m_nat.actuator_biasprm[aids, 2]
        ctrl_m = q_delayed + ((kd_cur * vel_mults) / kp_cur)[None, :] * dq_delayed
        if is_tendon_ctrl and config.thumb_differential:
            i0_d, i1_d = name_to_i[THUMB_DIFF_PAIR[0]], name_to_i[THUMB_DIFF_PAIR[1]]
            c0 = ctrl_m[:, i0_d].copy()
            c1 = ctrl_m[:, i1_d].copy()
            ctrl_m[:, i0_d] = T_mat[0, 0] * c0 + T_mat[0, 1] * c1
            ctrl_m[:, i1_d] = T_mat[1, 0] * c0 + T_mat[1, 1] * c1
        return ctrl_m

    def _sim_native_Active(act_is: list[int]) -> np.ndarray:
        ctrl_now = _build_ctrl_matrix()
        d_nat.qpos[:] = 0.0
        d_nat.qvel[:] = 0.0
        for j in range(DOF):
            d_nat.qpos[qadrs[j]] = q_init[j]
            d_nat.ctrl[aids[j]] = ctrl_now[0, j]
        mujoco.mj_forward(m_nat, d_nat)
        q_tr = np.empty((n_sim, len(act_is)), dtype=np.float64)
        for loc, j in enumerate(act_is):
            q_tr[0, loc] = d_nat.qpos[qadrs[j]]
        for s in range(1, n_sim):
            d_nat.ctrl[aids] = ctrl_now[s - 1]
            mujoco.mj_step(m_nat, d_nat)
            for loc, j in enumerate(act_is):
                q_tr[s, loc] = d_nat.qpos[qadrs[j]]
        out_c = np.empty((len(t_cmd), len(act_is)), dtype=np.float64)
        for loc in range(len(act_is)):
            out_c[:, loc] = np.interp(t_cmd, t_sim, q_tr[:, loc])
        return out_c

    distilled_map: dict[str, dict[str, float]] = {}
    # Distill per finger block (fast coordinate/Powell polish, ~0.4s total across 21 joints)
    for fg, fg_jnames in FINGER_JOINTS.items():
        if config.thumb_differential and fg == "thumb":
            # 1) Thumb differential pair (shared symmetric kp, kd, effort, tendon friction + per-joint spring)
            i0, i1 = name_to_i[THUMB_DIFF_PAIR[0]], name_to_i[THUMB_DIFF_PAIR[1]]
            p0, p1 = config.joints[THUMB_DIFF_PAIR[0]], config.joints[THUMB_DIFF_PAIR[1]]
            kp0 = p0.k_t_nm_per_a * p0.c_p_a_per_unit_rad * kp_cmd
            kd0 = p0.k_t_nm_per_a * p0.c_d_a_per_unit_rads * kd_cmd
            eff0 = p0.nominal_effort_limit_peak
            fr0 = 0.5 * (p0.tau_c_pos_nm + p0.tau_c_neg_nm)
            tid0 = mujoco.mj_name2id(m_nat, mujoco.mjtObj.mjOBJ_TENDON, "thumb_diff_0")
            tid1 = mujoco.mj_name2id(m_nat, mujoco.mjtObj.mjOBJ_TENDON, "thumb_diff_1")

            def _apply_td(u: np.ndarray) -> tuple[float, float, float, float]:
                kp_v = kp0 * float(u[0])
                kd_v = kd0 * float(u[1])
                ef_v = eff0 * float(u[2])
                fr_v = fr0 * float(u[3])
                for ii in (i0, i1):
                    m_nat.actuator_gainprm[aids[ii], 0] = kp_v
                    m_nat.actuator_biasprm[aids[ii], 1] = -kp_v
                    m_nat.actuator_biasprm[aids[ii], 2] = -kd_v
                    m_nat.actuator_forcerange[aids[ii], :] = (-ef_v, ef_v)
                if tid0 >= 0 and tid1 >= 0:
                    m_nat.tendon_frictionloss[tid0] = fr_v
                    m_nat.tendon_frictionloss[tid1] = fr_v
                return kp_v, kd_v, ef_v, fr_v

            def _loss_td(u: np.ndarray) -> float:
                _apply_td(u)
                qs = _sim_native_Active([i0, i1])
                err = qs[10:] - q_ref[10:, [i0, i1]]
                return float(np.sqrt(np.mean(err * err))) + 0.002 * float(np.sum((u - 1.0) ** 2))

            u_init = np.ones(4, dtype=np.float64)
            l_before = _loss_td(u_init)
            res = minimize(_loss_td, u_init, method="Powell", bounds=[(0.55, 1.45), (0.55, 2.20), (0.65, 1.40), (0.30, 2.20)], options={"maxiter": 1, "maxfev": 32, "ftol": 1e-4})
            u_best = np.clip(res.x, [0.55, 0.55, 0.65, 0.30], [1.45, 2.20, 1.40, 2.20]) if res.fun < l_before else u_init
            kp_v, kd_v, ef_v, fr_v = _apply_td(u_best)
            for jn, pj in ((THUMB_DIFF_PAIR[0], p0), (THUMB_DIFF_PAIR[1], p1)):
                dm = {
                    "stiffness_nm_per_rad": (kp_v * (2.0 / kp_cmd)) if kp_cmd > 1e-9 else (2.0 * pj.k_t_nm_per_a * pj.c_p_a_per_unit_rad),
                    "damping_nms_per_rad": (kd_v * (0.2 / kd_cmd)) if kd_cmd > 1e-9 else (0.2 * pj.k_t_nm_per_a * pj.c_d_a_per_unit_rads),
                    "frictionloss_nm": fr_v,
                    "effort_limit_peak_nm": ef_v,
                    "jnt_stiffness_nm_per_rad": float(pj.k_elast_nm_per_rad),
                    "qpos_spring_rad": float(pj.q_rest_rad),
                }
                pj.distilled_native_mjcf = dm
                distilled_map[jn] = dm
            rem_joints = [jn for jn in fg_jnames if jn not in THUMB_DIFF_PAIR]
        else:
            rem_joints = list(fg_jnames)

        for jn in rem_joints:
            ji = name_to_i[jn]
            pj = config.joints[jn]
            kp0 = pj.k_t_nm_per_a * pj.c_p_a_per_unit_rad * kp_cmd
            kd0 = pj.k_t_nm_per_a * pj.c_d_a_per_unit_rads * kd_cmd
            eff0 = pj.nominal_effort_limit_peak
            fr0 = max(1e-4, 0.5 * (pj.tau_c_pos_nm + pj.tau_c_neg_nm))
            # Exact analytical baseline at u=[1,1,1,1,1] so optimization strictly improves over analytical XML
            k_sp0 = max(1e-5, float(pj.k_elast_nm_per_rad))
            q_sp0 = float(pj.q_rest_rad)

            def _apply_1(u: np.ndarray) -> tuple[float, float, float, float, float]:
                kp_v = kp0 * float(u[0])
                kd_v = kd0 * float(u[1])
                ef_v = eff0 * float(u[2])
                fr_v = fr0 * float(u[3])
                ks_v = max(0.0, k_sp0 * float(u[4]))
                m_nat.actuator_gainprm[aids[ji], 0] = kp_v
                m_nat.actuator_biasprm[aids[ji], 1] = -kp_v
                m_nat.actuator_biasprm[aids[ji], 2] = -kd_v
                m_nat.actuator_forcerange[aids[ji], :] = (-ef_v, ef_v)
                m_nat.dof_frictionloss[dofs[ji]] = fr_v
                m_nat.jnt_stiffness[jids[ji]] = ks_v
                m_nat.qpos_spring[qadrs[ji]] = q_sp0
                return kp_v, kd_v, ef_v, fr_v, ks_v

            def _loss_1(u: np.ndarray) -> float:
                _apply_1(u)
                qs = _sim_native_Active([ji])
                err = qs[10:, 0] - q_ref[10:, ji]
                return float(np.sqrt(np.mean(err * err))) + 0.002 * float(np.sum((u - 1.0) ** 2))

            u_init = np.ones(5, dtype=np.float64)
            l_before = _loss_1(u_init)
            bnds = [(0.55, 1.45), (0.55, 2.40), (0.65, 1.40), (0.25, 2.20), (0.50, 1.80)]
            res = minimize(_loss_1, u_init, method="Powell", bounds=bnds, options={"maxiter": 1, "maxfev": 38, "ftol": 1e-4})
            u_best = np.clip(res.x, [b[0] for b in bnds], [b[1] for b in bnds]) if res.fun < l_before else u_init
            kp_v, kd_v, ef_v, fr_v, ks_v = _apply_1(u_best)
            dm = {
                "stiffness_nm_per_rad": (kp_v * (2.0 / kp_cmd)) if kp_cmd > 1e-9 else (2.0 * pj.k_t_nm_per_a * pj.c_p_a_per_unit_rad),
                "damping_nms_per_rad": (kd_v * (0.2 / kd_cmd)) if kd_cmd > 1e-9 else (0.2 * pj.k_t_nm_per_a * pj.c_d_a_per_unit_rads),
                "frictionloss_nm": fr_v,
                "effort_limit_peak_nm": ef_v,
                "jnt_stiffness_nm_per_rad": ks_v,
                "qpos_spring_rad": q_sp0,
            }
            pj.distilled_native_mjcf = dm
            distilled_map[jn] = dm

    return distilled_map


def _evaluate_native_xml_core(
    xml_path: Path,
    config: UnifiedConfig,
    segments: dict[str, dict[str, Any]],
    *,
    dt: float = 0.002,
    apply_transport_delay: bool = True,
    apply_velocity_ff: bool = True,
) -> dict[str, dict[str, Any]]:
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.opt.timestep = float(dt)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    d = mujoco.MjData(m)

    jids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in config.joint_names], dtype=np.int32)
    is_tendon_ctrl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_thumb_diff_0") >= 0
    aid_list: list[int] = []
    for n in config.joint_names:
        if is_tendon_ctrl and config.thumb_differential and n in THUMB_DIFF_PAIR:
            t_idx = 0 if n == THUMB_DIFF_PAIR[0] else 1
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_thumb_diff_{t_idx}")
        else:
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_actuator")
        if aid < 0:
            raise ValueError(f"Missing actuator for joint {n!r} in {xml_path}")
        aid_list.append(int(aid))
    aids = np.array(aid_list, dtype=np.int32)
    qadrs = np.array([m.jnt_qposadr[j] for j in jids], dtype=np.int32)
    dofs = np.array([m.jnt_dofadr[j] for j in jids], dtype=np.int32)
    name_to_i = {n: i for i, n in enumerate(config.joint_names)}
    vel_mults = np.array([config.joints[n].vel_mult for n in config.joint_names], dtype=np.float64)
    has_diff = (
        is_tendon_ctrl
        and config.thumb_differential
        and THUMB_DIFF_PAIR[0] in name_to_i
        and THUMB_DIFF_PAIR[1] in name_to_i
    )
    i0_diff = name_to_i[THUMB_DIFF_PAIR[0]] if has_diff else -1
    i1_diff = name_to_i[THUMB_DIFF_PAIR[1]] if has_diff else -1
    T_mat = np.asarray(config.thumb_T, dtype=np.float64)

    out: dict[str, dict[str, Any]] = {}
    for sname, seg in segments.items():
        ts = seg["t_state"]
        tc = seg["t_cmd"]
        t0_s = float(ts[0])
        t_rel = ts - t0_s
        tc_rel = tc - t0_s
        dq_fd = np.gradient(seg["q_meas"], ts, axis=0)
        act_ids = [name_to_i[jn] for jn in seg["active_joints"]]

        n_sim = int(math.ceil((float(max(t_rel[-1], tc_rel[-1])) + dt) / dt)) + 1
        t_sim = np.arange(n_sim, dtype=np.float64) * dt

        base_gain = m.actuator_gainprm[aids, 0].copy()
        base_kd = -m.actuator_biasprm[aids, 2].copy()

        ctrl_mat = np.empty((n_sim, DOF), dtype=np.float64)
        kp_mat = np.broadcast_to(np.asarray(seg["kp_cmd"], dtype=np.float64), seg["q_cmd"].shape)
        kd_mat = np.broadcast_to(np.asarray(seg["kd_cmd"], dtype=np.float64), seg["q_cmd"].shape)
        kpc_sim = np.empty((n_sim, len(act_ids)), dtype=np.float64)
        kdc_sim = np.empty((n_sim, len(act_ids)), dtype=np.float64)

        act_set = set(act_ids)
        loc_map = {j: loc for loc, j in enumerate(act_ids)}
        for loc, j in enumerate(act_ids):
            d_s = (config.joints[config.joint_names[j]].delay_ms * 1e-3) if apply_transport_delay else 0.0
            tl = t_sim - d_s
            kpc_sim[:, loc] = zoh_interval_average(tc_rel, kp_mat[:, j], tl, dt, float(kp_mat[0, j]))
            kdc_sim[:, loc] = zoh_interval_average(tc_rel, kd_mat[:, j], tl, dt, float(kd_mat[0, j]))

        for j in range(DOF):
            if j in act_set:
                d_s = (config.joints[config.joint_names[j]].delay_ms * 1e-3) if apply_transport_delay else 0.0
                tl = t_sim - d_s
                qc_j = zoh_interval_average(tc_rel, seg["q_cmd"][:, j], tl, dt, float(seg["q_cmd"][0, j]))
                if apply_velocity_ff:
                    dqc_j = zoh_interval_average(tc_rel, seg["dq_cmd"][:, j], tl, dt, 0.0)
                    loc = loc_map[j]
                    kp_s_vec = base_gain[j] * (kpc_sim[:, loc] / 2.0)
                    kd_s_vec = base_kd[j] * (kdc_sim[:, loc] / 0.2) * vel_mults[j]
                    qc_j = qc_j + np.where(kp_s_vec > 1e-6, (kd_s_vec / np.maximum(kp_s_vec, 1e-6)) * dqc_j, 0.0)
                ctrl_mat[:, j] = qc_j
            else:
                ctrl_mat[:, j] = float(seg["q_cmd"][0, j])

        if has_diff:
            c0 = ctrl_mat[:, i0_diff].copy()
            c1 = ctrl_mat[:, i1_diff].copy()
            ctrl_mat[:, i0_diff] = T_mat[0, 0] * c0 + T_mat[0, 1] * c1
            ctrl_mat[:, i1_diff] = T_mat[1, 0] * c0 + T_mat[1, 1] * c1

        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        q0 = np.clip(seg["q_meas"][0], m.jnt_range[jids, 0], m.jnt_range[jids, 1])
        d.qpos[qadrs] = q0
        d.qvel[dofs] = dq_fd[0]
        q0_ctrl = q0.copy()
        if has_diff:
            q0_0, q0_1 = float(q0_ctrl[i0_diff]), float(q0_ctrl[i1_diff])
            q0_ctrl[i0_diff] = T_mat[0, 0] * q0_0 + T_mat[0, 1] * q0_1
            q0_ctrl[i1_diff] = T_mat[1, 0] * q0_0 + T_mat[1, 1] * q0_1
        d.ctrl[aids] = q0_ctrl
        mujoco.mj_forward(m, d)

        q_sim = np.empty((n_sim, len(act_ids)), dtype=np.float64)
        dq_sim = np.empty((n_sim, len(act_ids)), dtype=np.float64)
        q_sim[0] = d.qpos[qadrs[act_ids]]
        dq_sim[0] = d.qvel[dofs[act_ids]]

        for s in range(1, n_sim):
            for loc, j in enumerate(act_ids):
                aid = int(aids[j])
                kp_s = base_gain[j] * (float(kpc_sim[s - 1, loc]) / 2.0)
                kd_s = base_kd[j] * (float(kdc_sim[s - 1, loc]) / 0.2)
                m.actuator_gainprm[aid, 0] = kp_s
                m.actuator_biasprm[aid, 1] = -kp_s
                m.actuator_biasprm[aid, 2] = -kd_s
            d.ctrl[aids] = ctrl_mat[s - 1]
            mujoco.mj_step(m, d)
            q_sim[s] = d.qpos[qadrs[act_ids]]
            dq_sim[s] = d.qvel[dofs[act_ids]]

        m.actuator_gainprm[aids, 0] = base_gain
        m.actuator_biasprm[aids, 1] = -base_gain
        m.actuator_biasprm[aids, 2] = -base_kd

        if not (np.all(np.isfinite(q_sim)) and np.all(np.isfinite(dq_sim))):
            nan_v = float("nan")
            out[sname] = {
                "rmse_deg": nan_v,
                "p95_deg": nan_v,
                "max_deg": nan_v,
                "dq_rmse_dps": nan_v,
                "current_rmse_ma": None,
                "current_r2": None,
                "per_joint": {
                    config.joint_names[j]: {
                        "rmse_deg": nan_v,
                        "p95_deg": nan_v,
                        "max_deg": nan_v,
                        "current_rmse_ma": None,
                    }
                    for j in act_ids
                },
            }
            continue

        q_ev = np.column_stack([np.interp(t_rel, t_sim, q_sim[:, loc]) for loc in range(len(act_ids))])
        dq_ev = np.column_stack([np.interp(t_rel, t_sim, dq_sim[:, loc]) for loc in range(len(act_ids))])
        v = t_rel >= 0.25
        eq_deg = np.rad2deg(q_ev[v] - seg["q_meas"][v][:, act_ids])
        edq_dps = np.rad2deg(dq_ev[v] - seg["dq_meas"][v][:, act_ids])

        out[sname] = {
            "rmse_deg": float(np.sqrt(np.mean(eq_deg**2))),
            "p95_deg": float(np.percentile(np.abs(eq_deg), 95)),
            "max_deg": float(np.max(np.abs(eq_deg))),
            "dq_rmse_dps": float(np.sqrt(np.mean(edq_dps**2))),
            "current_rmse_ma": None,
            "current_r2": None,
            "per_joint": {
                config.joint_names[j]: {
                    "rmse_deg": round(float(np.sqrt(np.mean(eq_deg[:, loc] ** 2))), 3),
                    "p95_deg": round(float(np.percentile(np.abs(eq_deg[:, loc]), 95)), 3),
                    "max_deg": round(float(np.max(np.abs(eq_deg[:, loc]))), 3),
                    "current_rmse_ma": None,
                }
                for loc, j in enumerate(act_ids)
            },
        }
    return out


def evaluate_native_xml_on_segments(
    xml_or_cfg: Path | str | UnifiedConfig,
    cfg_or_segments: UnifiedConfig | dict[str, dict[str, Any]],
    segments_opt: dict[str, dict[str, Any]] | None = None,
    *,
    dt: float = 0.002,
    apply_transport_delay: bool = True,
    apply_velocity_ff: bool = True,
    use_distilled: bool = False,
) -> dict[str, dict[str, Any]]:
    """Evaluate a pure standalone exported `revo3_right_unified.xml` using vanilla `mj_step(m, d)`.

    Supports both `evaluate_native_xml_on_segments(xml_path, cfg, segments, ...)` and
    `evaluate_native_xml_on_segments(cfg, segments, ...)`.
    """
    import tempfile

    if isinstance(xml_or_cfg, UnifiedConfig):
        config = xml_or_cfg
        assert isinstance(cfg_or_segments, dict)
        segments = cfg_or_segments
        with tempfile.TemporaryDirectory() as td:
            xp = export_mujoco_xml(
                config,
                Path(td) / f"revo3_{config.side}_unified.xml",
                sim_dt=dt,
                use_distilled=use_distilled,
            )
            return _evaluate_native_xml_core(
                xp, config, segments, dt=dt,
                apply_transport_delay=apply_transport_delay,
                apply_velocity_ff=apply_velocity_ff,
            )

    xp = Path(xml_or_cfg).expanduser().resolve()
    assert isinstance(cfg_or_segments, UnifiedConfig)
    assert segments_opt is not None
    return _evaluate_native_xml_core(
        xp, cfg_or_segments, segments_opt, dt=dt,
        apply_transport_delay=apply_transport_delay,
        apply_velocity_ff=apply_velocity_ff,
    )


def export_all_assets(
    config: UnifiedConfig,
    out_dir: Path | str,
    *,
    xml_path: Path | str | None = None,
    usd_path: Path | str | None = None,
    kp_cmd: float = 2.0,
    kd_cmd: float = 0.2,
    sim_dt: float = 0.002,
    standalone: bool = False,
    thumb_ctrl_space: str = "joint",
    use_peak_effort: bool = True,
    distill_native: bool = False,
) -> dict[str, Path]:
    """Export complete portable (or `--standalone`) MuJoCo + OpenUSD + Isaac Lab SI asset bundle."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    if distill_native:
        distill_native_xml_params(config, xml_path=xml_path, kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt)

    json_p = config.save(out / f"revo3_{config.side}_unified.json")
    xml_p = export_mujoco_xml(
        config, out / f"revo3_{config.side}_unified.xml",
        base_xml=xml_path, kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt,
        standalone=standalone, thumb_ctrl_space=thumb_ctrl_space,
        use_peak_effort=use_peak_effort, use_distilled=distill_native,
    )
    usda_p = export_isaaclab_usda(
        config, out / f"revo3_{config.side}_unified.usda",
        base_usd=usd_path, kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt,
        standalone=standalone, use_peak_effort=use_peak_effort,
    )
    si_params = compute_isaaclab_si_params(config, kp_cmd=kp_cmd, kd_cmd=kd_cmd, sim_dt=sim_dt)
    params_p = out / "isaaclab_actuator_params_si.json"
    params_p.write_text(json.dumps(si_params, indent=2) + "\n", encoding="utf-8")

    cfg_py_p = out / "isaaclab_revo3_cfg.py"
    cfg_py_p.write_text(
        _ISAACLAB_CFG_TEMPLATE.format(
            usda_name=usda_p.name,
            params_json_name=params_p.name,
            unified_json_name=json_p.name,
        ),
        encoding="utf-8",
    )
    return {
        "unified_json": json_p,
        "mujoco_xml": xml_p,
        "isaaclab_usda": usda_p,
        "isaaclab_params_json": params_p,
        "isaaclab_cfg_py": cfg_py_p,
    }
