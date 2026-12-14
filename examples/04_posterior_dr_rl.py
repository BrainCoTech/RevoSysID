#!/usr/bin/env python3
"""示例 4：拉普拉斯后验域随机化 (Posterior DR) 参数加载与实时采样示范（用于 Sim-to-Real RL）。"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

from revo3_unified import UnifiedPosteriorDR, default_pretrained_json


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pre_npz = Path(__file__).resolve().parents[1] / "ready_to_use_assets" / "posterior_dr_1024.npz"
    if pre_npz.is_file():
        print(f"1) 加载预生成的后验 DR 参数包: {pre_npz.name}")
        with np.load(str(pre_npz), allow_pickle=False) as z:
            print(f"   包含字段: {list(z.keys())}")
            for k in ("stiffness", "damping", "frictionloss", "armature", "effort_limit", "jnt_stiffness", "delay_ms"):
                arr = z[k]
                print(f"   - {k:14s}: shape={arr.shape} | mean={arr.mean():.4f}, std={arr.std():.4f}, "
                      f"range=[{arr.min():.4f}, {arr.max():.4f}]")

    print("\n2) 在代码中按需动态采样（可调节 sigma_scale 控制随机化保守/激进程度）：")
    dr = UnifiedPosteriorDR.from_json(default_pretrained_json())
    samples = dr.sample_envs(num_envs=256, sigma_scale=1.0, seed=2026)
    print("   已实时采样 256 个并行环境 × 21 自由度：")
    print(f"   - 有效刚度 stiffness     [N·m/rad]  : [{samples['stiffness'].min():.3f}, {samples['stiffness'].max():.3f}]")
    print(f"   - 有效阻尼 damping       [N·m·s/rad]: [{samples['damping'].min():.4f}, {samples['damping'].max():.4f}]")
    print(f"   - 库仑摩擦 frictionloss  [N·m]      : [{samples['frictionloss'].min():.5f}, {samples['frictionloss'].max():.5f}]")
    print(f"   - 等效电枢 armature      [kg·m²]    : [{samples['armature'].min():.5f}, {samples['armature'].max():.5f}]")
    print(f"   - 通信时延 delay_ms      [ms]       : [{samples['delay_ms'].min():.2f}, {samples['delay_ms'].max():.2f}]")
    print("\n提示：将上述 (num_envs, 21) 数组在环境 reset 时写入 MuJoCo/Isaac Lab 的关节刚度/阻尼/摩擦/延时即可，")
    print("      相比盲目拍脑袋调大 DR 范围，拉普拉斯后验 DR 严格保留了参数间的真实物理相关性（如 K_t 与电枢惯量）。")


if __name__ == "__main__":
    main()
