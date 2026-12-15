#!/usr/bin/env python3
"""示例 5：客户自定义真机数据格式预检工具（运行 fit 前先校验，避免单位/关节顺序/时间戳错误）。

用法:
  python examples/05_check_custom_dataset.py data/revo3_right_multiregime_v2.npz
  python examples/05_check_custom_dataset.py captures/my_hand_2026xxxx
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from revo3_unified.constants import DOF, FINGER_ORDER
from revo3_unified.data import is_bundled_npz_dataset, load_manifest_dataset, load_npz_dataset


def _check_segment(name: str, seg: dict) -> list[str]:
    issues: list[str] = []
    for k in ("t_cmd", "q_cmd", "dq_cmd", "kp_cmd", "kd_cmd", "t_state", "q_meas", "dq_meas", "effort_a"):
        if k not in seg:
            issues.append(f"[{name}] 缺少字段 {k}")
            return issues
        arr = np.asarray(seg[k], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            issues.append(f"[{name}] 字段 {k} 包含 NaN/Inf")

    q_meas = np.asarray(seg["q_meas"], dtype=np.float64)
    q_cmd = np.asarray(seg["q_cmd"], dtype=np.float64)
    kp_cmd = np.asarray(seg["kp_cmd"], dtype=np.float64)
    kd_cmd = np.asarray(seg["kd_cmd"], dtype=np.float64)
    effort = np.asarray(seg["effort_a"], dtype=np.float64)
    t_state = np.asarray(seg["t_state"], dtype=np.float64)
    t_cmd = np.asarray(seg["t_cmd"], dtype=np.float64)

    if q_meas.ndim != 2 or q_meas.shape[1] != DOF:
        issues.append(f"[{name}] q_meas 维度应为 (N, {DOF})，实际为 {q_meas.shape}")
    if q_cmd.ndim != 2 or q_cmd.shape[1] != DOF:
        issues.append(f"[{name}] q_cmd 维度应为 (K, {DOF})，实际为 {q_cmd.shape}")
    if len(t_state) < 20:
        issues.append(f"[{name}] 帧数过少 ({len(t_state)} < 20)")
    elif np.any(np.diff(t_state) <= 0):
        issues.append(f"[{name}] t_state 不是严格单调递增的时间戳（单位需为秒 s）")
    if len(t_cmd) < 2:
        issues.append(f"[{name}] t_cmd 指令帧数过少 ({len(t_cmd)} < 2)")
    elif np.any(np.diff(t_cmd) < 0):
        issues.append(f"[{name}] t_cmd 存在时间倒退（单位需为秒 s）")
    if np.any(kp_cmd < 0) or np.any(kd_cmd < 0):
        issues.append(f"[{name}] kp_cmd / kd_cmd 不能为负数")

    # 常见单位错误检测：角度误用 deg 而非 rad，电流误用 mA 而非 A
    if np.max(np.abs(q_meas)) > 3.5:
        issues.append(f"[{name}] max(|q_meas|)={np.max(np.abs(q_meas)):.2f} > 3.5，疑似误用了角度(deg)而非弧度(rad)！")
    if np.max(np.abs(effort)) > 15.0:
        issues.append(f"[{name}] max(|effort_a|)={np.max(np.abs(effort)):.1f} > 15，疑似误用了毫安(mA)而非安培(A)！")
    return issues


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="检查自定义 REVO3 数据集是否符合 revo3-unified fit 要求")
    parser.add_argument(
        "dataset",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1] / "data" / "revo3_right_multiregime_v2.npz"),
        help="要检查的 .npz 文件路径或包含 manifest.json 的采集目录",
    )
    args = parser.parse_args()
    p = Path(args.dataset).expanduser().resolve()

    all_issues: list[str] = []
    if is_bundled_npz_dataset(p):
        meta, segs = load_npz_dataset(p)
        print(f"检测到 160Hz/多工况 NPZ 数据集: {p.name}")
        print(f"  设备序列号: {meta.get('serial_number', 'unknown')} | 轨迹段数: {len(segs)}")
        for sname, seg in segs.items():
            all_issues.extend(_check_segment(sname, seg))
    else:
        fit_f, val_f, ho_f = load_manifest_dataset(p)
        print(f"检测到 50Hz 采集数据 (manifest.json 或单次 feedback.npz): {p}")
        for fg in FINGER_ORDER:
            print(f"  - {fg:7s}: train={len(fit_f[fg])} 段 | val={len(val_f[fg])} 段 | holdout_gain={len(ho_f[fg])} 段")
            for seg in fit_f[fg] + val_f[fg] + ho_f[fg]:
                all_issues.extend(_check_segment(seg["name"], seg))

    if all_issues:
        print(f"\n[校验未通过] 共发现 {len(all_issues)} 处问题：")
        for msg in all_issues[:20]:
            print(f"  - {msg}")
        return 1

    print("\n[校验通过] 数据维度、时间戳与 SI 单位 (rad, rad/s, A) 均正常，可直接执行：")
    print(f"  revo3-unified fit --dataset \"{p}\" --out outputs/my_hand --standalone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
