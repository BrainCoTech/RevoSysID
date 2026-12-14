"""Unified dataset loader supporting BOTH 160 Hz NPZ suites and 50 Hz multi-gain manifest captures."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import zipfile

import numpy as np

from .constants import FINGER_JOINTS, FINGER_ORDER, POLICY_JOINT_NAMES, SDK_JOINT_NAMES, sdk_to_policy_indices


def load_npz_dataset(npz_path: Path | str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load a PACE++-style multi-regime `.npz` dataset into canonical segment dictionaries."""
    path = Path(npz_path).expanduser().resolve(strict=True)
    with np.load(str(path), allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"].item()))
        segs: dict[str, dict[str, Any]] = {}
        for sname in meta["segment_names"]:
            sm = meta["segment_meta"][sname]
            segs[sname] = {
                "name": sname,
                "finger": sm["finger"],
                "split": sm["split"],
                "hz": float(sm.get("hz", 20.0)),
                "active_joints": list(sm["active_joints"]),
                "t_cmd": np.asarray(d[f"{sname}__t_cmd"], dtype=np.float64),
                "q_cmd": np.asarray(d[f"{sname}__q_cmd"], dtype=np.float64),
                "dq_cmd": np.asarray(d[f"{sname}__dq_cmd"], dtype=np.float64),
                "kp_cmd": np.asarray(d[f"{sname}__kp_cmd"], dtype=np.float64),
                "kd_cmd": np.asarray(d[f"{sname}__kd_cmd"], dtype=np.float64),
                "t_state": np.asarray(d[f"{sname}__t_state"], dtype=np.float64),
                "q_meas": np.asarray(d[f"{sname}__q_meas"], dtype=np.float64),
                "dq_meas": np.asarray(d[f"{sname}__dq_meas"], dtype=np.float64),
                "effort_a": np.asarray(d[f"{sname}__effort_a"], dtype=np.float64),
            }
    return meta, segs


def slice_segment_window(
    seg: dict[str, Any],
    t_lo: float,
    t_hi: float,
    *,
    new_name: str,
    new_split: str,
) -> dict[str, Any]:
    """Extract a causally self-contained sub-window `[t_lo, t_hi]` with zero frame overlap."""
    ts = seg["t_state"]
    tc = seg["t_cmd"]
    smask = (ts >= t_lo) & (ts <= t_hi)
    cmask = (tc >= t_lo - 0.12) & (tc <= t_hi + 0.05)
    t0 = float(ts[smask][0])
    return {
        "name": new_name,
        "finger": seg["finger"],
        "split": new_split,
        "hz": seg["hz"],
        "active_joints": list(seg["active_joints"]),
        "t_cmd": (tc[cmask] - t0).copy(),
        "q_cmd": seg["q_cmd"][cmask].copy(),
        "dq_cmd": seg["dq_cmd"][cmask].copy(),
        "kp_cmd": seg["kp_cmd"][cmask].copy(),
        "kd_cmd": seg["kd_cmd"][cmask].copy(),
        "t_state": (ts[smask] - t0).copy(),
        "q_meas": seg["q_meas"][smask].copy(),
        "dq_meas": seg["dq_meas"][smask].copy(),
        "effort_a": seg["effort_a"][smask].copy(),
    }


def ensure_disjoint_holdout_splits(segments: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Construct strictly disjoint Train vs 4 Unseen Holdout/OOD splits (0% frame overlap)."""
    if all(f"{f}_holdout" in segments for f in FINGER_ORDER):
        return segments

    out: dict[str, dict[str, Any]] = {}
    for finger in FINGER_ORDER:
        s1 = f"{finger}_quasistatic_backlash"
        if s1 in segments:
            t_max = float(segments[s1]["t_state"][-1])
            out[s1] = slice_segment_window(segments[s1], 0.0, 16.2, new_name=s1, new_split="fit_quasistatic")
            out[f"{finger}_ood_backlash"] = slice_segment_window(
                segments[s1], 16.5, t_max, new_name=f"{finger}_ood_backlash", new_split="ood_backlash"
            )
        s2 = f"{finger}_chirp_multisine"
        if s2 in segments:
            t_max = float(segments[s2]["t_state"][-1])
            out[s2] = slice_segment_window(segments[s2], 0.0, 16.2, new_name=s2, new_split="fit_chirp")
            out[f"{finger}_holdout"] = slice_segment_window(
                segments[s2], 16.5, t_max, new_name=f"{finger}_holdout", new_split="holdout"
            )
        s3 = f"{finger}_steps_saturation"
        if s3 in segments:
            t_max = float(segments[s3]["t_state"][-1])
            out[s3] = slice_segment_window(segments[s3], 0.0, 12.0, new_name=s3, new_split="fit_steps")
            out[f"{finger}_ood_steps"] = slice_segment_window(
                segments[s3], 12.25, t_max, new_name=f"{finger}_ood_steps", new_split="ood_steps"
            )
        s4 = f"{finger}_multigain"
        if s4 in segments:
            t_max = float(segments[s4]["t_state"][-1])
            out[s4] = slice_segment_window(segments[s4], 0.0, 11.8, new_name=s4, new_split="fit_multigain")
            out[f"{finger}_ood_damped_gain"] = slice_segment_window(
                segments[s4], 12.05, t_max, new_name=f"{finger}_ood_damped_gain", new_split="ood_damped_gain"
            )
    for k, v in segments.items():
        if k not in out and not any(
            k == f"{f}_{suf}"
            for f in FINGER_ORDER
            for suf in ("quasistatic_backlash", "chirp_multisine", "steps_saturation", "multigain")
        ):
            out[k] = v
    return out


def _load_capture_dir(cap_dir: Path) -> dict[str, np.ndarray]:
    """Load a 50 Hz capture folder (`feedback.npz` or `raw_pace_order.npz`) into SDK-ordered arrays."""
    fb_path = cap_dir / "feedback.npz"
    raw_path = cap_dir / "raw_pace_order.npz"
    if fb_path.is_file():
        with np.load(str(fb_path), allow_pickle=True) as z:
            keys = set(z.keys())
            if "state_host_ns" in keys:
                # Native Revo3Controller / collector.py schema (plus tolerant fallbacks for minimal user feedback.npz)
                st_ns = np.asarray(z["state_host_ns"], dtype=np.int64)
                if "command_sent" in keys:
                    sent = np.asarray(z["command_sent"], dtype=bool)
                elif "cmd_sent" in keys:
                    sent = np.asarray(z["cmd_sent"], dtype=bool)
                else:
                    sent = np.ones(len(st_ns), dtype=bool)
                if not np.any(sent):
                    raise ValueError(f"No sent commands recorded in {fb_path}")
                raw_sr = z["send_return_ns"] if "send_return_ns" in keys else (z["cmd_sent_ns"] if "cmd_sent_ns" in keys else st_ns)
                sr_ns = np.asarray(raw_sr, dtype=np.int64)[sent]
                t0 = min(int(st_ns[0]), int(sr_ns[0]))
                t_fb = (st_ns - t0).astype(np.float64) * 1e-9
                ct = (sr_ns - t0).astype(np.float64) * 1e-9
                q = np.asarray(z["q"], dtype=np.float64)
                if "qd" in keys:
                    v = np.asarray(z["qd"], dtype=np.float64)
                elif "v" in keys:
                    v = np.asarray(z["v"], dtype=np.float64)
                else:
                    v = np.gradient(q, t_fb, axis=0) if len(t_fb) > 1 else np.zeros_like(q)
                eff = np.asarray(z["effort"], dtype=np.float64) if "effort" in keys else np.zeros_like(q)
                qt = np.asarray(z["q_cmd"], dtype=np.float64)[sent] if "q_cmd" in keys else q[sent].copy()
                vt = np.asarray(z["qd_cmd"], dtype=np.float64)[sent] if "qd_cmd" in keys else np.zeros_like(qt)
                kp = np.asarray(z["kp"], dtype=np.float64)[sent] if "kp" in keys else np.full_like(qt, 2.0)
                kd = np.asarray(z["kd"], dtype=np.float64)[sent] if "kd" in keys else np.full_like(qt, 0.2)
            else:
                # Alternate normalized feedback.npz schema
                t_fb = np.asarray(z["time_ns"], dtype=np.float64) * 1e-9
                ct = np.asarray(z["command_ended_ns"], dtype=np.float64) * 1e-9
                t0 = min(float(t_fb[0]), float(ct[0]))
                t_fb = t_fb - t0
                ct = ct - t0
                q = np.asarray(z["qpos"], dtype=np.float64)
                v = np.asarray(z["qvel"], dtype=np.float64)
                eff = np.asarray(z["effort"], dtype=np.float64)
                qt = np.asarray(z["target_qpos"], dtype=np.float64)
                vt = np.asarray(z["target_qvel"], dtype=np.float64)
                kp = np.asarray(z["kp"], dtype=np.float64)
                kd = np.asarray(z["kd"], dtype=np.float64)
            if "split" in keys:
                split = z["split"].astype(str)
            elif len(t_fb) >= 100:
                n_fit = int(round(0.80 * len(t_fb)))
                split = np.array(["fit"] * n_fit + ["validation"] * (len(t_fb) - n_fit), dtype="<U12")
            else:
                split = np.full(len(t_fb), "fit")
            stage = z["stage"].astype(str) if "stage" in keys else np.full(len(t_fb), "main")
    elif raw_path.is_file():
        with np.load(str(raw_path), allow_pickle=True) as z:
            keys = set(z.keys())
            t_fb = np.asarray(z["feedback_time_s"], dtype=np.float64)
            ct = np.asarray(z["command_return_time_s"], dtype=np.float64)
            t0 = min(float(t_fb[0]), float(ct[0]))
            t_fb = t_fb - t0
            ct = ct - t0
            if "joint_names" in keys:
                raw_jnames = [str(x) for x in z["joint_names"].tolist()]
                if set(raw_jnames) != set(SDK_JOINT_NAMES) or len(raw_jnames) != len(SDK_JOINT_NAMES):
                    raise ValueError(f"Unexpected joint_names in {raw_path}: {raw_jnames}")
                to_sdk = np.array([raw_jnames.index(n) for n in SDK_JOINT_NAMES], dtype=np.int32)
            else:
                to_sdk = np.arange(len(SDK_JOINT_NAMES), dtype=np.int32)
            q = np.asarray(z["q_measured_rad"], dtype=np.float64)[:, to_sdk]
            v = np.asarray(z["qd_measured_rad_s"], dtype=np.float64)[:, to_sdk]
            eff = np.asarray(z["current_a"], dtype=np.float64)[:, to_sdk]
            qt = np.asarray(z["q_target_rad"], dtype=np.float64)[:, to_sdk]
            vt = np.asarray(z["qd_target_rad_s"], dtype=np.float64)[:, to_sdk]
            kp = np.asarray(z["command_kp_sdk"], dtype=np.float64)[:, to_sdk]
            kd = np.asarray(z["command_kd_sdk"], dtype=np.float64)[:, to_sdk]
            if "split" in keys:
                split = z["split"].astype(str)
            elif len(t_fb) >= 100:
                n_fit = int(round(0.80 * len(t_fb)))
                split = np.array(["fit"] * n_fit + ["validation"] * (len(t_fb) - n_fit), dtype="<U12")
            else:
                split = np.full(len(t_fb), "fit")
            stage = z["command_stage"].astype(str) if ("command_stage" in keys and len(z["command_stage"]) == len(t_fb)) else np.full(len(t_fb), "main")
    else:
        raise FileNotFoundError(f"No feedback.npz or raw_pace_order.npz found in {cap_dir}")
    return dict(t_fb=t_fb, ct=ct, q=q, v=v, effort=eff, qt=qt, vt=vt, kp=kp, kd=kd, split=split, stage=stage)


def is_bundled_npz_dataset(path: Path | str) -> bool:
    """Return True if `path` is a multi-regime `.npz` dataset archive containing `meta_json` (not raw `feedback.npz`)."""
    p = Path(path).expanduser().resolve()
    if not (p.is_file() and p.suffix == ".npz"):
        return False
    try:
        with zipfile.ZipFile(p, "r") as zf:
            return "meta_json.npy" in zf.namelist()
    except Exception:
        return False


def _infer_single_capture_manifest(cap_dir: Path, cap_d: dict[str, np.ndarray]) -> dict[str, Any]:
    """Synthesize a 1-capture manifest dict for a standalone capture directory (`feedback.npz` without `manifest.json`)."""
    src_p = cap_dir / "source.json"
    src_data: dict[str, Any] = {}
    if src_p.is_file():
        try:
            src_data = json.loads(src_p.read_text(encoding="utf-8"))
        except Exception:
            src_data = {}

    name_low = (str(src_data.get("plan") or "") + " " + cap_dir.name).lower()
    if "plant" in name_low or "plan_t" in name_low or "diff" in name_low:
        plan = "planT"
    elif "pland" in name_low or "plan_d" in name_low or "j16_j18" in name_low:
        plan = "planD"
    elif "planc" in name_low or "plan_c" in name_low or "j00_j15" in name_low:
        plan = "planC"
    else:
        std_sdk = np.std(cap_d["qt"], axis=0) if len(cap_d["qt"]) > 1 else np.zeros(21)
        sum_c = float(np.sum(std_sdk[:16]))
        sum_d = float(np.sum(std_sdk[16:19]))
        sum_t = float(np.sum(std_sdk[19:21]))
        plan = "planT" if (sum_t >= max(sum_c, sum_d) and sum_t > 1e-3) else ("planD" if sum_d > sum_c else "planC")

    kp_arr = cap_d.get("kp")
    kd_arr = cap_d.get("kd")
    kp_v = float(src_data.get("kp") or (float(np.median(kp_arr)) if kp_arr is not None and kp_arr.size and np.all(np.isfinite(kp_arr)) else 2.0))
    kd_v = float(src_data.get("kd") or (float(np.median(kd_arr)) if kd_arr is not None and kd_arr.size and np.all(np.isfinite(kd_arr)) else 0.2))
    serial = str((src_data.get("device") or {}).get("serial") or cap_dir.name)
    return {
        "serial_number": serial,
        "captures": [
            {
                "id": cap_dir.name,
                "path": str(cap_dir),
                "plan": plan,
                "gain_role": "train",
                "kp": kp_v,
                "kd": kd_v,
            }
        ],
    }


def extract_manifest_serial(manifest_or_dir: Path | str) -> str:
    """Resolve true hardware serial number from manifest.json or capture `source.json` metadata."""
    p = Path(manifest_or_dir).expanduser().resolve()
    if p.is_file() and p.name in ("feedback.npz", "raw_pace_order.npz"):
        p = p.parent
    mpath = p / "manifest.json" if p.is_dir() else p
    if mpath.is_file():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            if manifest.get("serial_number"):
                return str(manifest["serial_number"])
            for cap in manifest.get("captures", []):
                cpath = Path(cap["path"])
                if not cpath.is_absolute():
                    cpath = (mpath.parent / cpath).resolve()
                src_p = cpath / "source.json"
                if src_p.is_file():
                    sdata = json.loads(src_p.read_text(encoding="utf-8"))
                    sn = (sdata.get("device") or {}).get("serial")
                    if sn:
                        return str(sn)
        except Exception:
            pass
    if p.is_dir() and (p / "source.json").is_file():
        try:
            sdata = json.loads((p / "source.json").read_text(encoding="utf-8"))
            sn = (sdata.get("device") or {}).get("serial")
            if sn:
                return str(sn)
        except Exception:
            pass
    return mpath.parent.name if mpath.name == "manifest.json" else p.name


def load_manifest_dataset(
    manifest_or_dir: Path | str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Load a `revo3-sysid` 50 Hz multi-gain campaign manifest (or single capture directory / `feedback.npz`) into `(fit_by_finger, val_by_finger, holdout_gain_by_finger)`."""
    p = Path(manifest_or_dir).expanduser().resolve()
    if p.is_file() and p.name in ("feedback.npz", "raw_pace_order.npz"):
        p = p.parent
    mpath = p / "manifest.json" if p.is_dir() else p
    if mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    elif p.is_dir() and ((p / "feedback.npz").is_file() or (p / "raw_pace_order.npz").is_file()):
        manifest = _infer_single_capture_manifest(p, _load_capture_dir(p))
    else:
        raise FileNotFoundError(f"Expected manifest.json or feedback.npz capture directory at {p}")
    s2p = sdk_to_policy_indices(POLICY_JOINT_NAMES)

    fit_by_finger: dict[str, list[dict[str, Any]]] = {f: [] for f in FINGER_ORDER}
    val_by_finger: dict[str, list[dict[str, Any]]] = {f: [] for f in FINGER_ORDER}
    ho_by_finger: dict[str, list[dict[str, Any]]] = {f: [] for f in FINGER_ORDER}

    plan_to_fingers = {
        "planC": ("little", "ring", "middle", "index"),
        "planD": ("thumb",),
        "planT": ("thumb",),
    }

    def _extract_contigs(cap_d: dict[str, np.ndarray], mask: np.ndarray, kp_v: float, kd_v: float, finger: str, plan: str, cid: str, sp_tag: str) -> list[dict[str, Any]]:
        idx = np.flatnonzero(mask)
        if len(idx) < 20:
            return []
        t_fb = cap_d["t_fb"]
        breaks = [0]
        for k in range(1, len(idx)):
            if idx[k] != idx[k - 1] + 1 or (t_fb[idx[k]] - t_fb[idx[k - 1]]) > 0.10:
                breaks.append(k)
        breaks.append(len(idx))
        out = []
        for fi, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
            seg = idx[a:b]
            if len(seg) < 20:
                continue
            ts = t_fb[seg]
            c_lo = max(0, int(np.searchsorted(cap_d["ct"], ts[0] - 0.10, side="right")) - 1)
            c_hi = min(len(cap_d["ct"]), int(np.searchsorted(cap_d["ct"], ts[-1] + 0.05, side="right")) + 1)
            if c_hi - c_lo < 2:
                continue
            ct = cap_d["ct"][c_lo:c_hi]
            active_j = (
                ["right_thumb_CMP_joint", "right_thumb_CMR_joint"]
                if (finger == "thumb" and plan == "planT")
                else (
                    ["right_thumb_MCP_joint", "right_thumb_PIP_joint", "right_thumb_DIP_joint"]
                    if (finger == "thumb" and plan == "planD")
                    else list(FINGER_JOINTS[finger])
                )
            )
            kp_raw = cap_d["kp"][c_lo:c_hi]
            kd_raw = cap_d["kd"][c_lo:c_hi]
            kp_seg = (
                kp_raw[:, s2p].copy()
                if (kp_raw.shape == (len(ct), len(s2p)) and np.all(np.isfinite(kp_raw)))
                else np.full((len(ct), 21), kp_v, dtype=np.float64)
            )
            kd_seg = (
                kd_raw[:, s2p].copy()
                if (kd_raw.shape == (len(ct), len(s2p)) and np.all(np.isfinite(kd_raw)))
                else np.full((len(ct), 21), kd_v, dtype=np.float64)
            )
            out.append({
                "name": f"{plan}_{cid}_{finger}_{sp_tag}{fi}",
                "plan": plan,
                "finger": finger,
                "split": sp_tag,
                "hz": 50.0,
                "active_joints": active_j,
                "t_cmd": ct.copy(),
                "q_cmd": cap_d["qt"][c_lo:c_hi][:, s2p].copy(),
                "dq_cmd": cap_d["vt"][c_lo:c_hi][:, s2p].copy(),
                "kp_cmd": kp_seg,
                "kd_cmd": kd_seg,
                "t_state": ts.copy(),
                "q_meas": cap_d["q"][seg][:, s2p].copy(),
                "dq_meas": cap_d["v"][seg][:, s2p].copy(),
                "effort_a": cap_d["effort"][seg][:, s2p].copy(),
            })
        return out

    for cap in manifest["captures"]:
        cpath = Path(cap["path"])
        if not cpath.is_absolute():
            cpath = (mpath.parent / cpath).resolve()
        cap_d = _load_capture_dir(cpath)
        plan = cap["plan"]
        role = cap.get("gain_role", "train")
        kp_v, kd_v = float(cap["kp"]), float(cap["kd"])
        cid = str(cap["id"])
        for fg in plan_to_fingers[plan]:
            if role == "train":
                fit_by_finger[fg].extend(_extract_contigs(cap_d, cap_d["split"] == "fit", kp_v, kd_v, fg, plan, cid, "fit_chirp"))
                val_by_finger[fg].extend(_extract_contigs(cap_d, cap_d["split"] == "validation", kp_v, kd_v, fg, plan, cid, "validation"))
            else:
                ho_by_finger[fg].extend(_extract_contigs(cap_d, np.isin(cap_d["split"], ["fit", "validation"]), kp_v, kd_v, fg, plan, cid, "holdout_gain"))
    return fit_by_finger, val_by_finger, ho_by_finger


def load_combined_datasets(
    dataset_paths: Path | str | list[Path | str] | tuple[Path | str, ...],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], str]:
    """Load and fuse one or multiple `.npz` and/or 50 Hz `manifest.json` datasets per finger.

    Returns:
        `(fit_by_finger, all_eval_segments, serial_number)`
    """
    paths = [dataset_paths] if isinstance(dataset_paths, (Path, str)) else list(dataset_paths)
    fit_by_finger: dict[str, list[dict[str, Any]]] = {fg: [] for fg in FINGER_ORDER}
    all_eval_segs: dict[str, dict[str, Any]] = {}
    serial = "unknown"

    for di, p_raw in enumerate(paths):
        ds = Path(p_raw).expanduser().resolve()
        prefix = f"ds{di}_" if len(paths) > 1 else ""
        if is_bundled_npz_dataset(ds):
            meta, raw = load_npz_dataset(ds)
            if serial == "unknown":
                serial = str(meta.get("serial_number", ds.stem))
            segs = ensure_disjoint_holdout_splits(raw)
            for sk, sv in segs.items():
                key = sk if sk not in all_eval_segs else f"{prefix}{sk}"
                all_eval_segs[key] = sv
            for fg in FINGER_ORDER:
                for sname in (
                    f"{fg}_quasistatic_backlash",
                    f"{fg}_chirp_multisine",
                    f"{fg}_steps_saturation",
                    f"{fg}_multigain",
                    f"{fg}_highrate50hz_velff",
                ):
                    if sname in segs:
                        fit_by_finger[fg].append(segs[sname])
        else:
            if serial == "unknown":
                serial = extract_manifest_serial(ds)
            fb, vb, hb = load_manifest_dataset(ds)
            for fg in FINGER_ORDER:
                fit_by_finger[fg].extend(fb[fg])
                for s in vb[fg] + hb[fg]:
                    key = s["name"] if s["name"] not in all_eval_segs else f"{prefix}{s['name']}"
                    all_eval_segs[key] = s

    return fit_by_finger, all_eval_segs, serial


def summarize_split_metrics(eval_dict: dict[str, dict[str, Any]], seg_names: list[str]) -> dict[str, Any]:
    """Aggregate per-segment evaluation dictionaries into a summary block with divergence & optional None current handling."""
    present = [eval_dict[s] for s in seg_names if s in eval_dict]
    if not present:
        return {}
    n_div = sum(1 for v in present if not math.isfinite(float(v["rmse_deg"])))
    valid = [v for v in present if math.isfinite(float(v["rmse_deg"]))]
    if not valid:
        return {
            "rmse_deg": float("nan"),
            "p95_deg": float("nan"),
            "max_deg": float("nan"),
            "dq_rmse_dps": float("nan"),
            "current_rmse_ma": None,
            "current_r2": None,
            "diverged_segments": n_div,
        }
    has_curr = all(v.get("current_rmse_ma") is not None and v.get("current_r2") is not None for v in valid)
    out: dict[str, Any] = {
        "rmse_deg": round(float(np.sqrt(np.mean([v["rmse_deg"] ** 2 for v in valid]))), 3),
        "p95_deg": round(float(np.mean([v["p95_deg"] for v in valid])), 3),
        "max_deg": round(float(np.max([v["max_deg"] for v in valid])), 3),
        "dq_rmse_dps": round(float(np.sqrt(np.mean([v["dq_rmse_dps"] ** 2 for v in valid]))), 2),
        "current_rmse_ma": round(float(np.sqrt(np.mean([v["current_rmse_ma"] ** 2 for v in valid]))), 1) if has_curr else None,
        "current_r2": round(float(np.mean([v["current_r2"] for v in valid])), 4) if has_curr else None,
    }
    if n_div > 0:
        out["diverged_segments"] = int(n_div)
    return out
