"""Safe dry-run-by-default hardware campaign validator & 50 Hz orthogonal-gain collector."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .constants import DOF, HW_LIMITS_DEG, SDK_JOINT_NAMES
from .paths import default_plans_dir

# Recommended 7 orthogonal (Kp, Kd) gain pairs breaking active-Kd / passive-damping collinearity:
# 6 training gains spanning Kd/Kp in [0.0125 .. 0.133] + 1 strictly held-out gain (Kp=2.0, Kd=0.20)
ORTHOGONAL_GAIN_SCHEDULE: tuple[dict[str, Any], ...] = (
    {"kp": 0.5, "kd": 0.05, "gain_role": "train"},
    {"kp": 1.0, "kd": 0.10, "gain_role": "train"},
    {"kp": 1.5, "kd": 0.20, "gain_role": "train"},
    {"kp": 3.0, "kd": 0.10, "gain_role": "train"},
    {"kp": 3.5, "kd": 0.20, "gain_role": "train"},
    {"kp": 4.0, "kd": 0.05, "gain_role": "train"},
    {"kp": 2.0, "kd": 0.20, "gain_role": "holdout"},
)

QUICK_GAIN_SCHEDULE: tuple[dict[str, Any], ...] = (
    {"kp": 1.0, "kd": 0.10, "gain_role": "train"},
    {"kp": 3.0, "kd": 0.10, "gain_role": "train"},
    {"kp": 1.8, "kd": 0.36, "gain_role": "holdout"},
)


def verify_plans_dry_run(plans_dir: Path | str | None = None, *, mode: str = "full") -> dict[str, Any]:
    """Validate bundled collision-screened excitation plans against hardware joint limits (zero hardware I/O)."""
    pdir = default_plans_dir() if plans_dir is None else Path(plans_dir).expanduser().resolve()
    screen_path = pdir / "screen_report.json"
    screen_data = json.loads(screen_path.read_text(encoding="utf-8")) if screen_path.is_file() else {}

    plan_files = [
        ("planC", pdir / "plan_C_fingers_J00_J15.npz"),
        ("planD", pdir / "plan_D_thumb_J16_J18.npz"),
        ("planT", pdir / "plan_T_diff_unified.npz"),
    ]
    lows = np.deg2rad([HW_LIMITS_DEG[n][0] for n in SDK_JOINT_NAMES])
    highs = np.deg2rad([HW_LIMITS_DEG[n][1] for n in SDK_JOINT_NAMES])

    reports = {}
    for ptag, pfile in plan_files:
        if not pfile.is_file():
            raise FileNotFoundError(f"Missing excitation plan: {pfile}")
        sha = hashlib.sha256(pfile.read_bytes()).hexdigest()[:12]
        with np.load(str(pfile), allow_pickle=True) as z:
            q = np.asarray(z["q"], dtype=np.float64)
            rate_hz = float(z["rate_hz"]) if "rate_hz" in z else 50.0
            pair_start = int(z["pair_start"]) if "pair_start" in z else 0
        q_exc = q[pair_start:]
        if q_exc.shape[1] != DOF:
            raise ValueError(f"Plan {pfile.name} has {q_exc.shape[1]} DoFs (expected {DOF})")
        # Allow 0.5 deg tolerance for floating point rounding near boundaries
        tol = np.deg2rad(0.5)
        within_limits = bool(np.all(q_exc >= lows[None, :] - tol) and np.all(q_exc <= highs[None, :] + tol))
        sc_entry = screen_data.get(pfile.name, {})
        reports[ptag] = {
            "file": pfile.name,
            "sha256": sha,
            "frames": int(len(q_exc)),
            "rate_hz": rate_hz,
            "duration_s": round(len(q_exc) / rate_hz, 2),
            "within_hw_limits": within_limits,
            "collision_screen_passed": bool(sc_entry.get("passed", False)),
        }

    schedule = ORTHOGONAL_GAIN_SCHEDULE if mode == "full" else QUICK_GAIN_SCHEDULE
    return {
        "mode": mode,
        "plans_dir": str(pdir),
        "gain_schedule": list(schedule),
        "total_captures": len(schedule) * len(plan_files),
        "plans": reports,
    }
