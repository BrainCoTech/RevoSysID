"""Safe dry-run-by-default hardware campaign validator & 50 Hz orthogonal-gain collector.

Built directly on ``Revo3Controller.stream_trajectory()`` with drift-free phase-locked
50 Hz scheduling, native ``max_feedback_current`` & tracking-error watchdogs, and
independent post-stop software-stop latch readback.

Emits a ``manifest.json`` capture directory directly consumable by ``revo3-unified fit``.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .constants import DOF, HW_LIMITS_DEG, SDK_JOINT_NAMES
from .controller import Revo3Controller
from .device import JOINT_NAMES, Revo3Device
from .paths import default_plans_dir

# Recommended 7 orthogonal (Kp, Kd) gain pairs breaking active-Kd / passive-damping collinearity:
# 6 training gains spanning Kd/Kp in [0.0125 .. 0.133] + 1 strictly held-out gain (Kp=2.0, Kd=0.20)
ORTHOGONAL_GAIN_SCHEDULE: tuple[dict[str, Any], ...] = (
    {"kp": 0.5, "kd": 0.05, "gain_role": "train"},
    {"kp": 1.0, "kd": 0.10, "gain_role": "train"},
    {"kp": 1.5, "kd": 0.20, "gain_role": "train"},
    {"kp": 2.0, "kd": 0.20, "gain_role": "heldout_gain"},
    {"kp": 3.0, "kd": 0.10, "gain_role": "train"},
    {"kp": 3.5, "kd": 0.20, "gain_role": "train"},
    {"kp": 4.0, "kd": 0.05, "gain_role": "train"},
)

QUICK_GAIN_SCHEDULE: tuple[dict[str, Any], ...] = (
    {"kp": 1.0, "kd": 0.10, "gain_role": "train"},
    {"kp": 2.0, "kd": 0.20, "gain_role": "heldout_gain"},
    {"kp": 3.5, "kd": 0.20, "gain_role": "train"},
)

GAIN_PROTOCOLS: dict[str, list[tuple[float, float, str]]] = {
    "full": [(g["kp"], g["kd"], g["gain_role"]) for g in ORTHOGONAL_GAIN_SCHEDULE],
    "quick": [(g["kp"], g["kd"], g["gain_role"]) for g in QUICK_GAIN_SCHEDULE],
}

PLAN_FILES: list[tuple[str, str, str | None]] = [
    ("planC", "plan_C_fingers_J00_J15.npz", None),
    ("planD", "plan_D_thumb_J16_J18.npz", "transition_fingers_to_thumb.npz"),
    ("planT", "plan_T_diff_unified.npz", None),
]


def smooth5(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def smooth5_rate(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return 30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4


def build_quintic_blend(q_start: np.ndarray, q_end: np.ndarray, duration_s: float, rate_hz: float):
    if not math.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError(f"rate_hz must be finite and positive, got {rate_hz}")
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError(f"duration_s must be finite and nonnegative, got {duration_s}")
    dur = max(float(duration_s), 1.0 / float(rate_hz))
    n = max(2, int(round(dur * rate_hz)))
    u = np.arange(n, dtype=float) / (n - 1)
    s = smooth5(u)[:, None]
    ds = smooth5_rate(u)[:, None] / dur
    q = q_start[None, :] + s * (q_end - q_start)[None, :]
    v = ds * (q_end - q_start)[None, :]
    return q, v


def verify_plans_dry_run(plans_dir: Path | str | None = None, *, mode: str = "full") -> dict[str, Any]:
    """Validate bundled collision-screened excitation & transition plans against hardware joint limits (zero hardware I/O).

    Raises ValueError / FileNotFoundError if `screen_report.json` is missing, any plan fails collision
    screening, frame count mismatches `checked`, or any frame exceeds firmware `HW_LIMITS_DEG`.
    """
    pdir = default_plans_dir() if plans_dir is None else Path(plans_dir).expanduser().resolve()
    screen_path = pdir / "screen_report.json"
    if not screen_path.is_file():
        raise FileNotFoundError(f"Missing mandatory collision screen report: {screen_path}")
    screen_data = json.loads(screen_path.read_text(encoding="utf-8"))

    plan_files = [
        ("planC", pdir / "plan_C_fingers_J00_J15.npz"),
        ("planD", pdir / "plan_D_thumb_J16_J18.npz"),
        ("planT", pdir / "plan_T_diff_unified.npz"),
    ]
    transition_files = [
        ("trans_f2t", pdir / "transition_fingers_to_thumb.npz"),
        ("trans_t2f", pdir / "transition_thumb_to_fingers.npz"),
    ]
    lows = np.deg2rad([HW_LIMITS_DEG[n][0] for n in SDK_JOINT_NAMES])
    highs = np.deg2rad([HW_LIMITS_DEG[n][1] for n in SDK_JOINT_NAMES])
    tol = np.deg2rad(0.5)

    reports = {}
    for ptag, pfile in plan_files + transition_files:
        if not pfile.is_file():
            raise FileNotFoundError(f"Missing trajectory plan: {pfile}")
        full_sha = hashlib.sha256(pfile.read_bytes()).hexdigest()
        sha = full_sha[:12]
        with np.load(str(pfile), allow_pickle=True) as z:
            q = np.asarray(z["q"], dtype=np.float64)
            v = np.asarray(z["v"], dtype=np.float64) if "v" in z else None
            rate_hz = float(z["rate_hz"]) if "rate_hz" in z else 50.0
            pair_start = int(z["pair_start"]) if "pair_start" in z else 0
        if not math.isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError(f"Plan {pfile.name} rate_hz must be finite and positive, got {rate_hz}")
        if q.ndim != 2 or q.shape[1] != DOF or len(q) == 0 or not np.all(np.isfinite(q)):
            raise ValueError(f"Plan {pfile.name} must be a non-empty finite (N, {DOF}) array")
        if pair_start < 0 or pair_start >= len(q):
            raise ValueError(f"Plan {pfile.name} pair_start ({pair_start}) out of bounds for length {len(q)}")
        q_exc = q[pair_start:]
        if v is not None and (v.shape != q.shape or not np.all(np.isfinite(v))):
            raise ValueError(f"Plan {pfile.name} velocity array 'v' must match 'q' shape and be finite")
        within_limits = bool(np.all(q >= lows[None, :] - tol) and np.all(q <= highs[None, :] + tol))
        if not within_limits:
            raise ValueError(f"Plan {pfile.name} exceeds REVO3 firmware joint limits HW_LIMITS_DEG!")
        sc_entry = screen_data.get(pfile.name, {})
        if not isinstance(sc_entry, dict):
            raise ValueError(f"Plan {pfile.name} missing valid collision screen entry in {screen_path}")
        expected_sha = sc_entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) < 12 or not full_sha.startswith(expected_sha):
            raise ValueError(f"Plan {pfile.name} missing or mismatched sha256 vs screen_report.json ({sha} vs {expected_sha!r})")
        screen_ok = bool(
            sc_entry.get("passed") is True
            and not sc_entry.get("blocked")
            and int(sc_entry.get("checked", -1)) == len(q_exc)
        )
        if not screen_ok:
            raise ValueError(f"Plan {pfile.name} failed or mismatched collision screen in {screen_path}")
        if not ptag.startswith("trans_"):
            reports[ptag] = {
                "file": pfile.name,
                "sha256": sha,
                "frames": int(len(q_exc)),
                "rate_hz": rate_hz,
                "duration_s": round(len(q_exc) / rate_hz, 2),
                "within_hw_limits": within_limits,
                "collision_screen_passed": screen_ok,
            }

    schedule = ORTHOGONAL_GAIN_SCHEDULE if mode == "full" else QUICK_GAIN_SCHEDULE
    return {
        "mode": mode,
        "plans_dir": str(pdir),
        "gain_schedule": list(schedule),
        "total_captures": len(schedule) * len(plan_files),
        "plans": reports,
    }


async def collect_plan(
    plan_npz: Path | str,
    *,
    out_dir: Path | str | None = None,
    screen_report: Path | str | None = None,
    kp: float = 2.0,
    kd: float = 0.2,
    port: str | None = None,
    slave_id: int = 127,
    serial: str | None = None,
    max_tracking_error_deg: float = 18.0,
    max_feedback_current_a: float = 0.85,
    health_interval_s: float = 0.5,
    config_check_every: int = 0,
    blend_s: float = 3.0,
    settle_s: float = 1.0,
    transition_npz: Path | str | None = None,
    recover_stop: bool = False,
    expected_side: str | None = "right",
    allow_unscreened: bool = False,
    run: bool = False,
) -> Path | None:
    """Validate collision screening and execute (or dry-run) a tick-synchronized REVO3 capture."""
    plan_path = Path(plan_npz).expanduser().resolve(strict=True)
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()

    if screen_report is None and not allow_unscreened:
        default_sp = plan_path.parent / "screen_report.json"
        if default_sp.is_file():
            screen_report = default_sp
        else:
            raise FileNotFoundError(f"Missing mandatory screen_report.json for {plan_path}")

    screen_entry = None
    sc = {}
    if screen_report is not None:
        sp = Path(screen_report).expanduser().resolve(strict=True)
        sc = json.loads(sp.read_text(encoding="utf-8"))
        screen_entry = sc.get(plan_path.name)
        if not isinstance(screen_entry, dict) or (screen_entry.get("passed") is not True) or screen_entry.get("blocked"):
            raise RuntimeError(f"Plan {plan_path.name} did NOT pass collision screen {sp}")

    with np.load(plan_path, allow_pickle=True) as z:
        q_ref = np.asarray(z["q"], dtype=float)
        v_ref = np.asarray(z["v"], dtype=float)
        splits = z["split"].astype(str)
        stages = z["stage"].astype(str)
        rate_hz = float(z["rate_hz"]) if "rate_hz" in z else 50.0
        pair_start = int(z["pair_start"]) if "pair_start" in z else 0

    if not math.isfinite(rate_hz) or rate_hz <= 0.0:
        raise ValueError(f"Plan {plan_path.name} rate_hz must be finite and positive, got {rate_hz}")
    hw_lo = np.deg2rad([HW_LIMITS_DEG[n][0] for n in SDK_JOINT_NAMES])
    hw_hi = np.deg2rad([HW_LIMITS_DEG[n][1] for n in SDK_JOINT_NAMES])
    tol_pre = np.deg2rad(0.5)
    if (
        q_ref.ndim != 2
        or q_ref.shape[1] != DOF
        or pair_start < 0
        or len(q_ref) <= pair_start
        or not np.all(np.isfinite(q_ref))
        or v_ref.shape != q_ref.shape
        or not np.all(np.isfinite(v_ref))
        or len(splits) != len(q_ref)
        or len(stages) != len(q_ref)
    ):
        raise ValueError(f"Plan {plan_path.name} has invalid shape, metadata length, or non-finite position/velocity targets")
    if np.any(q_ref < hw_lo[None, :] - tol_pre) or np.any(q_ref > hw_hi[None, :] + tol_pre):
        raise ValueError(f"Plan {plan_path.name} exceeds canonical HW_LIMITS_DEG before arming!")
    if screen_entry is not None:
        exp_sha = screen_entry.get("sha256")
        if not allow_unscreened:
            if not isinstance(exp_sha, str) or len(exp_sha) < 12 or not plan_sha.startswith(exp_sha):
                raise ValueError(f"Plan {plan_path.name} missing or mismatched sha256 vs screen_report.json ({plan_sha[:12]} vs {exp_sha!r})")
        elif exp_sha is not None and (not isinstance(exp_sha, str) or not exp_sha or not plan_sha.startswith(exp_sha)):
            raise ValueError(f"Plan {plan_path.name} sha256 mismatch vs screen_report.json ({plan_sha[:12]} vs {exp_sha})")
        if int(screen_entry.get("checked", -1)) != (len(q_ref) - pair_start):
            raise RuntimeError(f"Plan {plan_path.name} frame count does not match collision screen checked count")

    q_tr_pre = None
    if transition_npz is not None:
        tr_p = Path(transition_npz).expanduser().resolve(strict=True)
        tr_sha = hashlib.sha256(tr_p.read_bytes()).hexdigest()
        tr_entry = sc.get(tr_p.name) if sc else None
        if sc:
            if not isinstance(tr_entry, dict) or (tr_entry.get("passed") is not True) or tr_entry.get("blocked"):
                raise RuntimeError(f"Transition {tr_p.name} did NOT pass collision screen")
        with np.load(tr_p, allow_pickle=True) as tz:
            q_tr_pre = np.asarray(tz["q"], dtype=float)
            v_tr_pre = np.asarray(tz["v"], dtype=float) if "v" in tz else None
        if q_tr_pre.ndim != 2 or q_tr_pre.shape[1] != DOF or len(q_tr_pre) == 0 or not np.all(np.isfinite(q_tr_pre)):
            raise ValueError(f"Transition {tr_p.name} has invalid shape or non-finite position targets")
        if v_tr_pre is not None and (v_tr_pre.shape != q_tr_pre.shape or not np.all(np.isfinite(v_tr_pre))):
            raise ValueError(f"Transition {tr_p.name} has invalid or non-finite velocity targets")
        if np.any(q_tr_pre < hw_lo[None, :] - tol_pre) or np.any(q_tr_pre > hw_hi[None, :] + tol_pre):
            raise ValueError(f"Transition {tr_p.name} exceeds canonical HW_LIMITS_DEG before arming!")
        if sc and tr_entry is not None:
            tr_exp_sha = tr_entry.get("sha256")
            if not allow_unscreened:
                if not isinstance(tr_exp_sha, str) or len(tr_exp_sha) < 12 or not tr_sha.startswith(tr_exp_sha):
                    raise ValueError(f"Transition {tr_p.name} missing or mismatched sha256 vs screen_report.json")
            elif tr_exp_sha is not None and (not isinstance(tr_exp_sha, str) or not tr_exp_sha or not tr_sha.startswith(tr_exp_sha)):
                raise ValueError(f"Transition {tr_p.name} sha256 mismatch vs screen_report.json")
            if int(tr_entry.get("checked", -1)) != len(q_tr_pre):
                raise RuntimeError(f"Transition {tr_p.name} frame count does not match collision screen checked count")

    print(f"Plan: {plan_path.name} (sha256={plan_sha[:12]}...)", flush=True)
    print(f"  Excitation frames: {len(q_ref) - pair_start} @ {rate_hz:.1f} Hz ({(len(q_ref) - pair_start)/rate_hz:.1f} s)", flush=True)
    print(f"  Gains: Kp={kp}, Kd={kd} | Guards: max_err={max_tracking_error_deg} deg, max_|I|={max_feedback_current_a} A", flush=True)
    if screen_entry is not None:
        print(f"  Collision screen: passed={screen_entry['passed']}, checked={screen_entry['checked']}, blocked={len(screen_entry['blocked'])}", flush=True)

    if not run:
        print("  [DRY-RUN] Verified plan & safety metadata. No hardware opened. Pass --run to execute.", flush=True)
        return None

    if out_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        kp_tag = f"kp{kp:g}_kd{kd:g}".replace(".", "p")
        out_path = Path.cwd() / "captures" / f"capture_{plan_path.stem}_{kp_tag}_{stamp}"
    else:
        out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    hand = Revo3Controller(
        port=port,
        slave_id=slave_id,
        serial=serial,
        mode="impedance",
        legacy_mit="auto",
        recover_stop=recover_stop,
        kp=kp,
        kd=kd,
        rate_hz=rate_hz,
        max_tracking_error=np.deg2rad(max_tracking_error_deg),
        max_feedback_current=max_feedback_current_a,
        health_interval_s=health_interval_s,
        config_check_every=config_check_every,
    )

    completed = False
    controller_error = None
    rec_data = None
    entry_mode = None
    sp_stream = None
    st_stream = None

    def _pre_arm_validate(dev: Revo3Device) -> None:
        if expected_side is not None:
            actual_side = str(dev.info.get("side") or "").lower()
            if actual_side and actual_side != expected_side.lower():
                raise RuntimeError(f"Expected {expected_side!r} REVO3 hand, but connected device side is {actual_side!r}")
        lows_d, highs_d = dev.limits[:, 0], dev.limits[:, 1]
        if np.any(q_ref < lows_d[None, :]) or np.any(q_ref > highs_d[None, :]):
            raise ValueError("Planned trajectory exceeds live device joint limits before arming!")
        if q_tr_pre is not None and (np.any(q_tr_pre < lows_d[None, :]) or np.any(q_tr_pre > highs_d[None, :])):
            raise ValueError("Transition trajectory exceeds live device joint limits before arming!")

    await hand.start(pre_arm_check=_pre_arm_validate)
    try:
        q0 = hand.initial_target_qpos.copy()

        q_exc = q_ref[pair_start:]
        v_exc = v_ref[pair_start:]
        q_start_exc = q_exc[0]

        q_blocks, v_blocks, sp_blocks, st_blocks = [], [], [], []
        if q_tr_pre is not None:
            q_tr = q_tr_pre
            qb, vb = build_quintic_blend(q0, q_tr[0], min(2.5, blend_s), rate_hz)
            vt_tr = np.gradient(q_tr, 1.0 / rate_hz, axis=0)
            vt_tr[0] = vt_tr[-1] = 0.0
            qb2, vb2 = build_quintic_blend(q_tr[-1], q_start_exc, 1.0, rate_hz)
            q_blocks.extend([qb, q_tr, qb2])
            v_blocks.extend([vb, vt_tr, vb2])
            for arr, stn in ((qb, "entry_blend"), (q_tr, "staged_transition"), (qb2, "align_start")):
                sp_blocks.append(np.full(len(arr), "approach", dtype="<U12"))
                st_blocks.append(np.full(len(arr), stn, dtype="<U18"))
            entry_mode = f"staged_transition ({Path(transition_npz).name})"
        else:
            qb, vb = build_quintic_blend(q0, q_start_exc, blend_s, rate_hz)
            q_blocks.append(qb)
            v_blocks.append(vb)
            sp_blocks.append(np.full(len(qb), "approach", dtype="<U12"))
            st_blocks.append(np.full(len(qb), "entry_blend", dtype="<U18"))
            max_diff = float(np.max(np.abs(np.rad2deg(q0 - q_start_exc))))
            entry_mode = f"direct_quintic_blend (max_diff={max_diff:.2f} deg)"

        settle_n = max(1, int(round(settle_s * rate_hz)))
        q_blocks.append(np.repeat(q_start_exc[None, :], settle_n, axis=0))
        v_blocks.append(np.zeros((settle_n, DOF), dtype=float))
        sp_blocks.append(np.full(settle_n, "approach", dtype="<U12"))
        st_blocks.append(np.full(settle_n, "settle", dtype="<U18"))

        q_blocks.append(q_exc)
        v_blocks.append(v_exc)
        sp_blocks.append(splits[pair_start:].astype("<U12"))
        st_blocks.append(stages[pair_start:].astype("<U18"))

        q_stream = np.vstack(q_blocks)
        v_stream = np.vstack(v_blocks)
        sp_stream = np.concatenate(sp_blocks)
        st_stream = np.concatenate(st_blocks)
        print(f"  Entry: {entry_mode} | total tick-locked stream={len(q_stream)} frames ({len(q_stream)/rate_hz:.1f} s)", flush=True)

        hand.start_recording(seconds=len(q_stream) / rate_hz + 10.0)
        await hand.stream_trajectory(q_stream, v_stream)
        completed = True
        rec_data = hand.stop_recording()
    except Exception as exc:
        controller_error = repr(exc)
        try:
            rec_data = hand.stop_recording()
        except Exception:
            pass
    finally:
        await hand.stop()

    after_health = None
    after_q_deg = None
    stop_readback_error = None
    dev = Revo3Device(port=port, slave_id=slave_id, serial=serial, legacy_mit="auto")
    try:
        await dev.connect()
        try:
            after_health = await dev.health(include_config=True)
            after_state = await dev.read()
            after_q_deg = np.rad2deg(after_state["qpos"]).tolist()
        finally:
            await dev.close()
    except Exception as exc:
        stop_readback_error = repr(exc)

    if rec_data is not None and len(rec_data["tick_ns"]) > 0 and sp_stream is not None:
        ridx = rec_data["ref_index"]
        valid_r = np.clip(ridx, 0, len(sp_stream) - 1)
        out_split = np.where(ridx >= 0, sp_stream[valid_r], "idle")
        out_stage = np.where(ridx >= 0, st_stream[valid_r], "idle")
        np.savez_compressed(
            out_path / "feedback.npz",
            **rec_data,
            side=np.array(str(hand.device_info.get("side", "right")).lower()),
            joint_names=np.asarray(JOINT_NAMES),
            split=out_split,
            stage=out_stage,
        )

    source_info = dict(
        plan_file=plan_path.name,
        plan_sha256=plan_sha,
        entry_mode=entry_mode,
        screen=screen_entry,
        device=hand.device_info,
        rate_hz=rate_hz,
        kp=kp,
        kd=kd,
        max_tracking_error_deg=max_tracking_error_deg,
        max_feedback_current_a=max_feedback_current_a,
        health_interval_s=health_interval_s,
        config_check_every=config_check_every,
    )
    (out_path / "source.json").write_text(json.dumps(source_info, indent=2) + "\n", encoding="utf-8")
    run_info = dict(
        completed=completed,
        controller_error=controller_error,
        stop_readback_error=stop_readback_error,
        frames=0 if rec_data is None else int(len(rec_data["tick_ns"])),
        stats=dict(hand.stats),
        after_stop=after_health,
        after_stop_q_deg=after_q_deg,
    )
    (out_path / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    stop_flag = None if after_health is None else after_health.get("software_stop_enabled")
    print(f"  Saved capture -> {out_path} | completed={completed} | frames={run_info['frames']} | overruns={hand.stats.get('overruns')} | software_stop={stop_flag}", flush=True)
    if not completed:
        raise RuntimeError(f"Capture aborted: {controller_error}")
    if stop_readback_error is not None or stop_flag is not True:
        raise RuntimeError(f"Independent post-capture software_stop readback failed (latched={stop_flag}, err={stop_readback_error})")
    return out_path


async def collect_campaign(
    out_dir: Path | str,
    *,
    mode: str = "full",
    plans_dir: Path | str | None = None,
    port: str | None = None,
    slave_id: int = 127,
    serial: str | None = None,
    recover_stop: bool = False,
    cooldown_s: float = 2.0,
    run: bool = False,
) -> Path:
    """Run a complete 21-DOF multi-gain capture campaign and emit manifest.json.

    Uses ``mode="full"`` (7 gains x 3 plans = 21 runs, ~24 min) or ``mode="quick"``
    (3 gains x 3 plans = 9 runs, ~11 min). Dry-run by default unless ``run=True``.
    """
    if mode not in GAIN_PROTOCOLS:
        raise ValueError(f"Unknown mode {mode!r}; choose from {tuple(GAIN_PROTOCOLS)}")
    pdir = default_plans_dir() if plans_dir is None else Path(plans_dir).expanduser().resolve()
    verify_plans_dry_run(pdir, mode=mode)
    screen = pdir / "screen_report.json"
    out_root = Path(out_dir).expanduser().resolve()
    gains = GAIN_PROTOCOLS[mode]

    print(f"=== REVO3 21-DOF Capture Campaign (mode={mode}, {len(gains)} gains x 3 plans = {len(gains) * 3} runs) ===", flush=True)
    print(f"  Plans directory : {pdir}", flush=True)
    print(f"  Output directory: {out_root}", flush=True)
    print(f"  Hardware mode   : {'LIVE EXECUTION (--run)' if run else 'DRY-RUN (safe verification only)'}\n", flush=True)

    captures = []
    idx = 0
    for kp, kd, role in gains:
        gain_tag = f"kp{kp:g}_kd{kd:g}".replace(".", "p")
        for plan_tag, plan_fname, trans_fname in PLAN_FILES:
            idx += 1
            cap_id = f"{plan_tag}_{gain_tag}"
            cap_dir = out_root / cap_id
            plan_path = pdir / plan_fname
            trans_path = (pdir / trans_fname) if (trans_fname is not None and idx > 1) else None
            if plan_tag == "planC" and idx > 1:
                trans_path = pdir / "transition_thumb_to_fingers.npz"
            err_guard = 22.0 if (plan_tag == "planT" and kp >= 3.0) else (20.0 if kp <= 0.5 else 18.0)
            i_guard = 0.90 if plan_tag == "planT" else 0.85

            print(f"[{idx:02d}/{len(gains)*3:02d}] {cap_id} ({role})", flush=True)
            res = await collect_plan(
                plan_path,
                out_dir=cap_dir,
                screen_report=screen,
                kp=kp,
                kd=kd,
                port=port,
                slave_id=slave_id,
                serial=serial,
                max_tracking_error_deg=err_guard,
                max_feedback_current_a=i_guard,
                transition_npz=trans_path,
                recover_stop=(recover_stop or idx > 1),
                run=run,
            )
            if run and res is not None:
                captures.append(dict(
                    id=cap_id,
                    plan=plan_tag,
                    kp=kp,
                    kd=kd,
                    gain_role=role,
                    path=cap_id,
                ))
                if cooldown_s > 0:
                    await asyncio.sleep(cooldown_s)

    if run:
        out_root.mkdir(parents=True, exist_ok=True)
        manifest_path = out_root / "manifest.json"
        manifest = dict(
            format="revo3-unified-dataset-v1",
            mode=mode,
            created_at=dt.datetime.now().isoformat(timespec="seconds"),
            captures=captures,
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"\nCampaign complete! Saved manifest -> {manifest_path}", flush=True)
        print(f"Next step: revo3-unified fit --dataset {out_root} --out outputs/my_hand --standalone", flush=True)
        return manifest_path
    else:
        print("\n[DRY-RUN COMPLETE] All trajectories verified against collision screen.", flush=True)
        print("To run on a real REVO3 hand, re-run with --run (and --recover-stop if software stop is latched).", flush=True)
        return out_root
