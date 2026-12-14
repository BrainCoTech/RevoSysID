#!/usr/bin/env python3
"""示例 1：原生 MuJoCo 加载开箱即用独立资产（零 Python 回调，1:1 关节顺序控制）。

运行方式:
  python examples/01_mujoco_quickstart.py            # 无头运行并打印关节跟踪结果
  python examples/01_mujoco_quickstart.py --viewer   # 打开 MuJoCo 3D 窗口实时查看手指运动（需有图形界面）
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="REVO3 Ultra21 原生 MuJoCo 快速上手示例")
    parser.add_argument(
        "--xml",
        default=str(Path(__file__).resolve().parents[1] / "ready_to_use_assets" / "revo3_right_unified.xml"),
        help="独立导出的 MuJoCo XML 路径",
    )
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 交互式 3D 查看器")
    args = parser.parse_args()

    xml_path = Path(args.xml).expanduser().resolve()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    print(f"成功加载 REVO3 Ultra21 MuJoCo 模型: {xml_path}")
    print(f"  自由度 njnt={model.njnt} | 执行器 nu={model.nu} | 45°拇指差速肌腱 ntendon={model.ntendon} | dt={model.opt.timestep*1e3:.1f} ms")
    print("\n=== 控制向量 data.ctrl[0..20] 与关节 1:1 对应表（单位：rad） ===")
    for i in range(model.nu):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        lo_deg, hi_deg = np.rad2deg(model.jnt_range[i])
        print(f"  ctrl[{i:2d}] -> {jname:26s} (actuator={aname:30s}) range=[{lo_deg:5.1f}°, {hi_deg:5.1f}°]")

    # 选取食指 PIP 与大拇指 CMP 做 2.0 秒正弦跟踪演示
    i_pip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_index_PIP_joint")
    i_cmp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_thumb_CMP_joint")

    def set_targets(t_s: float) -> None:
        data.ctrl[:] = 0.0
        data.ctrl[i_pip] = 0.45 * (1.0 - math.cos(2.0 * math.pi * 0.8 * t_s))
        data.ctrl[i_cmp] = 0.35 * (1.0 - math.cos(2.0 * math.pi * 0.6 * t_s))

    if args.viewer:
        from mujoco import viewer as mj_viewer

        print("\n正在打开 MuJoCo 3D 查看器（关闭窗口退出）...")
        with mj_viewer.launch_passive(model, data) as viewer:
            t0 = time.perf_counter()
            while viewer.is_running():
                step_start = time.perf_counter()
                set_targets(data.time)
                mujoco.mj_step(model, data)
                viewer.sync()
                rem = model.opt.timestep - (time.perf_counter() - step_start)
                if rem > 0:
                    time.sleep(rem)
                if time.perf_counter() - t0 > 30.0:
                    break
        return

    # 无头仿真 2.0 秒
    n_steps = int(round(2.0 / model.opt.timestep))
    t0 = time.perf_counter()
    pip_err_deg = []
    cmp_err_deg = []
    for _ in range(n_steps):
        set_targets(data.time)
        mujoco.mj_step(model, data)
        pip_err_deg.append(math.degrees(data.qpos[i_pip] - data.ctrl[i_pip]))
        cmp_err_deg.append(math.degrees(data.qpos[i_cmp] - data.ctrl[i_cmp]))
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    print(f"\n无头运行 2.0 s ({n_steps} 步) 完成，耗时 {elapsed_ms:.1f} ms")
    print(f"  食指 PIP 最终角度: {math.degrees(data.qpos[i_pip]):.2f}° (峰值目标 {math.degrees(0.90):.1f}°)")
    print(f"  拇指 CMP 最终角度: {math.degrees(data.qpos[i_cmp]):.2f}° (峰值目标 {math.degrees(0.70):.1f}°)")
    print(f"  RMS 闭环动态跟踪滞后: PIP={np.sqrt(np.mean(np.square(pip_err_deg))):.2f}°, CMP={np.sqrt(np.mean(np.square(cmp_err_deg))):.2f}°")


if __name__ == "__main__":
    main()
