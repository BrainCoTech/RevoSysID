"""Auto-generated Isaac Lab ArticulationCfg for BrainCo REVO3 Ultra21 (Unified SI Fusion).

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
USD_PATH = (_THIS_DIR / "revo3_right_unified.usda").resolve()
PARAMS_JSON_PATH = (_THIS_DIR / "isaaclab_actuator_params_si.json").resolve()
UNIFIED_JSON_PATH = (_THIS_DIR / "revo3_right_unified.json").resolve()

IDENTIFIED_SI_PARAMS = json.loads(PARAMS_JSON_PATH.read_text(encoding="utf-8"))


def _si_gains(
    kp_cmd: float,
    kd_cmd: float,
    *,
    include_viscous_in_damping: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    stiffness = {j: float(s) * float(kp_cmd) for j, s in IDENTIFIED_SI_PARAMS["kp_scale_nm_per_unit_rad"].items()}
    damping = {
        j: float(s) * float(kd_cmd)
        + (float(IDENTIFIED_SI_PARAMS["viscous_b_mech_nms_per_rad"][j]) if include_viscous_in_damping else 0.0)
        for j, s in IDENTIFIED_SI_PARAMS["kd_scale_nms_per_unit_rad"].items()
    }
    return stiffness, damping


def _supports_field(cls, field_name: str) -> bool:
    fields = getattr(cls, "__dataclass_fields__", None)
    return bool(fields and field_name in fields)


def _filter_cfg_kwargs(cls, kwargs: dict) -> dict:
    fields = getattr(cls, "__dataclass_fields__", None)
    if not fields:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in fields}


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
        actuators={"revo3_hand": ImplicitActuatorCfg(**kw)},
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
        actuators={"revo3_hand": DelayedPDActuatorCfg(**kw)},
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
    outer_eff = {j: round(max(3.5, 4.0 * float(v)), 4) for j, v in IDENTIFIED_SI_PARAMS["effort_limit_peak_nm"].items()}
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
        actuators={"revo3_hand": Revo3UnifiedIsaacLabActuatorCfg(**kw)},
    )
