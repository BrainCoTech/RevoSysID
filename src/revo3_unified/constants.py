"""Canonical 21-DoF joint definitions, hardware limits, transmission matrices, and SI physical priors."""
from __future__ import annotations

import math
import numpy as np

DOF = 21

FINGER_ORDER: tuple[str, ...] = ("little", "ring", "middle", "index", "thumb")

# Canonical MuJoCo / URDF / Policy joint order (matches `assets/revo3_right/revo3_right.xml`)
POLICY_JOINT_NAMES: tuple[str, ...] = (
    "right_middle_MPR_joint",
    "right_middle_MCP_joint",
    "right_middle_PIP_joint",
    "right_middle_DIP_joint",
    "right_thumb_CMP_joint",
    "right_thumb_CMR_joint",
    "right_thumb_MCP_joint",
    "right_thumb_PIP_joint",
    "right_thumb_DIP_joint",
    "right_index_MPR_joint",
    "right_index_MCP_joint",
    "right_index_PIP_joint",
    "right_index_DIP_joint",
    "right_ring_MPR_joint",
    "right_ring_MCP_joint",
    "right_ring_PIP_joint",
    "right_ring_DIP_joint",
    "right_little_MPR_joint",
    "right_little_MCP_joint",
    "right_little_PIP_joint",
    "right_little_DIP_joint",
)

# Physical Revo3Ultra21 RS-485 SDK motor index order (M0..M20, matches `revo3-sysid` captures)
SDK_JOINT_NAMES: tuple[str, ...] = (
    "right_little_MPR_joint",   # M0
    "right_little_MCP_joint",   # M1
    "right_little_PIP_joint",   # M2
    "right_little_DIP_joint",   # M3
    "right_ring_MPR_joint",     # M4
    "right_ring_MCP_joint",     # M5
    "right_ring_PIP_joint",     # M6
    "right_ring_DIP_joint",     # M7
    "right_middle_MPR_joint",   # M8
    "right_middle_MCP_joint",   # M9
    "right_middle_PIP_joint",   # M10
    "right_middle_DIP_joint",   # M11
    "right_index_MPR_joint",    # M12
    "right_index_MCP_joint",    # M13
    "right_index_PIP_joint",    # M14
    "right_index_DIP_joint",    # M15
    "right_thumb_MCP_joint",    # M16
    "right_thumb_PIP_joint",    # M17
    "right_thumb_DIP_joint",    # M18
    "right_thumb_CMP_joint",    # M19 (45-deg differential pair)
    "right_thumb_CMR_joint",    # M20 (45-deg differential pair)
)

FINGER_JOINTS: dict[str, tuple[str, ...]] = {
    "little": (
        "right_little_MPR_joint",
        "right_little_MCP_joint",
        "right_little_PIP_joint",
        "right_little_DIP_joint",
    ),
    "ring": (
        "right_ring_MPR_joint",
        "right_ring_MCP_joint",
        "right_ring_PIP_joint",
        "right_ring_DIP_joint",
    ),
    "middle": (
        "right_middle_MPR_joint",
        "right_middle_MCP_joint",
        "right_middle_PIP_joint",
        "right_middle_DIP_joint",
    ),
    "index": (
        "right_index_MPR_joint",
        "right_index_MCP_joint",
        "right_index_PIP_joint",
        "right_index_DIP_joint",
    ),
    "thumb": (
        "right_thumb_CMP_joint",
        "right_thumb_CMR_joint",
        "right_thumb_MCP_joint",
        "right_thumb_PIP_joint",
        "right_thumb_DIP_joint",
    ),
}

THUMB_DIFF_PAIR: tuple[str, str] = ("right_thumb_CMP_joint", "right_thumb_CMR_joint")

# Verified firmware EEPROM joint limits [deg] for BrainCo REVO3 Ultra21 Right Hand
HW_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "right_little_MPR_joint": (-30.0, 10.0),
    "right_little_MCP_joint": (-5.0, 90.0),
    "right_little_PIP_joint": (-10.0, 90.0),
    "right_little_DIP_joint": (-20.0, 90.0),
    "right_ring_MPR_joint": (-25.0, 20.0),
    "right_ring_MCP_joint": (-5.0, 90.0),
    "right_ring_PIP_joint": (-10.0, 90.0),
    "right_ring_DIP_joint": (-20.0, 90.0),
    "right_middle_MPR_joint": (-20.0, 25.0),
    "right_middle_MCP_joint": (-5.0, 90.0),
    "right_middle_PIP_joint": (-10.0, 90.0),
    "right_middle_DIP_joint": (-20.0, 90.0),
    "right_index_MPR_joint": (-10.0, 30.0),
    "right_index_MCP_joint": (-5.0, 90.0),
    "right_index_PIP_joint": (-10.0, 90.0),
    "right_index_DIP_joint": (-20.0, 90.0),
    "right_thumb_CMP_joint": (0.0, 110.0),
    "right_thumb_CMR_joint": (0.0, 105.0),
    "right_thumb_MCP_joint": (0.0, 75.0),
    "right_thumb_PIP_joint": (-10.0, 90.0),
    "right_thumb_DIP_joint": (-20.0, 90.0),
}

# Orthonormal 45-degree differential transformation between joint (CMP, CMR) and dual motor modes (+, -)
T_DIFF_45 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / math.sqrt(2.0)

# Palm-up flat bench orientation: +X_base points upward (+Z_world), so gravity is [-9.81, 0, 0]
DEFAULT_GRAVITY = np.array([-9.81, 0.0, 0.0], dtype=np.float64)

# Motor-family torque constant priors: (nominal K_t [N*m/A], log-std tightness)
# Prevents scale-valley drift on gravity-blind MPR abduction axes in unloaded free-space trajectories.
MOTOR_FAMILY_KT_PRIOR: dict[str, tuple[float, float]] = {
    "MPR": (1.10, 0.28),
    "MCP": (1.25, 0.38),
    "PIP": (1.05, 0.38),
    "DIP": (1.00, 0.38),
    "CMP": (1.15, 0.35),
    "CMR": (1.15, 0.35),
}


def motor_family_kt_prior(joint_name: str) -> tuple[float, float]:
    for tag, val in MOTOR_FAMILY_KT_PRIOR.items():
        if f"_{tag}_" in joint_name:
            return val
    return (1.10, 0.40)


def sdk_to_policy_indices(policy_names: tuple[str, ...] | list[str] = POLICY_JOINT_NAMES) -> np.ndarray:
    """Index array `idx` such that `arr_sdk[:, idx]` is in `policy_names` order."""
    return np.array([SDK_JOINT_NAMES.index(n) for n in policy_names], dtype=np.int32)


def policy_to_sdk_indices(policy_names: tuple[str, ...] | list[str] = POLICY_JOINT_NAMES) -> np.ndarray:
    """Index array `idx` such that `arr_policy[:, idx]` is in `SDK_JOINT_NAMES` order."""
    return np.array([policy_names.index(n) for n in SDK_JOINT_NAMES], dtype=np.int32)
