#!/usr/bin/env python3
"""示例 3：Isaac Lab / Isaac Sim 接入示范与批处理 SI 执行器核验证（无需预先启动 Isaac Sim 即可测试）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from revo3_unified import DOF, Revo3UnifiedBatchedActuatorCore, UnifiedConfig


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assets_dir = Path(__file__).resolve().parents[1] / "ready_to_use_assets"
    params_path = assets_dir / "isaaclab_actuator_params_si.json"
    cfg_json = assets_dir / "revo3_right_unified.json"

    si = json.loads(params_path.read_text(encoding="utf-8"))
    print(f"=== Isaac Lab 真 SI (N·m) 资产检查: {assets_dir} ===")
    print(f"  OpenUSD 叠加层 : {(assets_dir / 'revo3_right_unified.usda').name}")
    print(f"  底层几何 USD   : {(assets_dir / 'revo3_right.usd').name}")
    print(f"  默认延时汇总   : mean={si['delay_summary']['mean_delay_s']*1e3:.1f} ms "
          f"({si['delay_summary']['mean_delay_steps']} 步 @ dt=2ms)")

    # 演示批处理执行器核心 (num_envs=64, 21 DoF) —— 与 Isaac Lab 完整灰盒模式底层共享同一算法
    cfg = UnifiedConfig.load(cfg_json)
    num_envs = 64
    core = Revo3UnifiedBatchedActuatorCore(cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=num_envs)
    q = np.zeros((num_envs, DOF), dtype=np.float64)
    dq = np.zeros((num_envs, DOF), dtype=np.float64)
    q_des = np.full((num_envs, DOF), 0.30, dtype=np.float64)
    dq_des = np.zeros((num_envs, DOF), dtype=np.float64)

    # 连续推进 15 步（覆盖 ~20 ms 通信延时环形缓冲区）
    tau = None
    for _ in range(15):
        tau = core.step(q_des, dq_des, q, dq)

    assert tau is not None
    print(f"  批处理执行器核输出: shape={tau.shape}, 单位=N·m, 平均驱动力矩={float(np.mean(tau)):.4f} N·m")

    # 检查 isaaclab_revo3_cfg.py 可导入（仅在安装 Isaac Lab 环境下才调用 make_revo3_*_cfg）
    sys.path.insert(0, str(assets_dir))
    import isaaclab_revo3_cfg  # noqa: F401

    print("\n=== 在你的 Isaac Lab 工程中的 3 种接入方式（直接复制即可） ===")
    print("""
import sys
sys.path.append("/path/to/ready_to_use_assets")
from isaaclab_revo3_cfg import (
    make_revo3_delayed_pd_cfg,       # [推荐] 标准 RL 训练（带真实 SI 刚度/阻尼/限幅/延时）
    make_revo3_implicit_cfg,         # [高吞吐] 轻量隐式执行器（超大并行 env 数）
    make_revo3_unified_greybox_cfg,  # [最高保真] 含 45° 拇指差速 + Stribeck + 齿隙 + i²t 热限流
)

robot_cfg = make_revo3_delayed_pd_cfg(kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002)
""")


if __name__ == "__main__":
    main()
