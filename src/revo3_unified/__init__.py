"""Revo3-Unified-SysID: Optimal Fusion of Revo3-PACE++ and revo3-sysid for BrainCo REVO3 Ultra21."""
from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
    _qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if _qpa in ("offscreen", "minimal") or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
        os.environ["MUJOCO_GL"] = "egl"

from .constants import (
    DEFAULT_GRAVITY,
    DOF,
    FINGER_JOINTS,
    FINGER_ORDER,
    HW_LIMITS_DEG,
    MOTOR_FAMILY_KT_PRIOR,
    POLICY_JOINT_NAMES,
    SDK_JOINT_NAMES,
    T_DIFF_45,
    THUMB_DIFF_PAIR,
    motor_family_kt_prior,
)
from .data import is_bundled_npz_dataset, load_combined_datasets
from .device import (
    MIN_FIRMWARE_VERSION,
    MIN_FIRMWARE_VERSION_STR,
    is_firmware_supported,
    parse_firmware_version,
    validate_firmware_version,
)
from .dynamics import UnifiedConfig, UnifiedJointParams, UnifiedPosteriorDR, UnifiedRevo3Model, zoh_interval_average
from .exporter import (
    compute_isaaclab_si_params,
    distill_native_xml_params,
    evaluate_native_xml_on_segments,
    export_all_assets,
    export_isaaclab_usda,
    export_mujoco_xml,
    joint_ctrl_to_xml_ctrl,
)
from .fitter import evaluate_config_on_segments, fit_unified_21dof, run_fit_pipeline
from .isaaclab_actuator import Revo3UnifiedBatchedActuatorCore
from .model import build_model_index, compile_revo3_model
from .paths import (
    default_dataset_path,
    default_plans_dir,
    default_pretrained_dir,
    default_pretrained_json,
    default_usd_path,
    default_xml_path,
    repo_root,
)

__version__ = "1.3.5"

__all__ = [
    "DEFAULT_GRAVITY",
    "DOF",
    "FINGER_JOINTS",
    "FINGER_ORDER",
    "HW_LIMITS_DEG",
    "MIN_FIRMWARE_VERSION",
    "MIN_FIRMWARE_VERSION_STR",
    "MOTOR_FAMILY_KT_PRIOR",
    "POLICY_JOINT_NAMES",
    "SDK_JOINT_NAMES",
    "T_DIFF_45",
    "THUMB_DIFF_PAIR",
    "UnifiedConfig",
    "UnifiedJointParams",
    "UnifiedPosteriorDR",
    "UnifiedRevo3Model",
    "Revo3UnifiedBatchedActuatorCore",
    "build_model_index",
    "compile_revo3_model",
    "compute_isaaclab_si_params",
    "default_dataset_path",
    "default_plans_dir",
    "default_pretrained_dir",
    "default_pretrained_json",
    "default_usd_path",
    "default_xml_path",
    "distill_native_xml_params",
    "evaluate_config_on_segments",
    "evaluate_native_xml_on_segments",
    "export_all_assets",
    "export_isaaclab_usda",
    "export_mujoco_xml",
    "fit_unified_21dof",
    "is_firmware_supported",
    "joint_ctrl_to_xml_ctrl",
    "load_combined_datasets",
    "motor_family_kt_prior",
    "parse_firmware_version",
    "repo_root",
    "run_fit_pipeline",
    "validate_firmware_version",
    "zoh_interval_average",
]
