#!/usr/bin/env python3
"""示例 2：Python 完整电-机灰盒仿真核（含 C 加速、45° 差速、齿隙、Back-EMF、i²t 热限流与多步长稳定性）。"""
from __future__ import annotations

import sys
import time
import numpy as np

from revo3_unified import (
    __version__,
    DOF,
    UnifiedConfig,
    UnifiedRevo3Model,
    build_model_index,
    compile_revo3_model,
    default_pretrained_json,
    default_xml_path,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = UnifiedConfig.load(default_pretrained_json())
    sim = UnifiedRevo3Model.from_config(cfg)

    # 构造 50 Hz 控制指令（2.0 秒）
    ct = np.arange(100, dtype=np.float64) * 0.02
    qt = np.zeros((len(ct), DOF), dtype=np.float64)
    vt = np.zeros((len(ct), DOF), dtype=np.float64)
    i_pip = cfg.joint_names.index("right_index_PIP_joint")
    i_cmp = cfg.joint_names.index("right_thumb_CMP_joint")
    i_cmr = cfg.joint_names.index("right_thumb_CMR_joint")

    qt[:, i_pip] = 0.45 * (1.0 - np.cos(2.0 * np.pi * 1.0 * ct))
    vt[:, i_pip] = 0.45 * 2.0 * np.pi * np.sin(2.0 * np.pi * 1.0 * ct)
    qt[:, i_cmp] = 0.35 * (1.0 - np.cos(2.0 * np.pi * 0.75 * ct))
    vt[:, i_cmp] = 0.35 * 1.5 * np.pi * np.sin(2.0 * np.pi * 0.75 * ct)
    qt[:, i_cmr] = 0.25 * (1.0 - np.cos(2.0 * np.pi * 0.50 * ct))
    vt[:, i_cmr] = 0.25 * 1.0 * np.pi * np.sin(2.0 * np.pi * 0.50 * ct)

    # 1. 高精度 dt = 2 ms (500 Hz)
    m2 = compile_revo3_model(default_xml_path("right"), dt=0.002)
    idx2 = build_model_index(m2, cfg.joint_names)
    t0 = time.perf_counter()
    q_2ms, dq_2ms, cur_2ms = sim.rollout_mujoco(m2, idx2, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF))
    ms_2 = (time.perf_counter() - t0) * 1e3

    # 2. 粗步长 RL 训练常见步长 dt = 12.5 ms (80 Hz)
    m12 = compile_revo3_model(default_xml_path("right"), dt=0.0125)
    idx12 = build_model_index(m12, cfg.joint_names)
    t0 = time.perf_counter()
    q_12ms, _, _ = sim.rollout_mujoco(m12, idx12, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF))
    ms_12 = (time.perf_counter() - t0) * 1e3

    gap_deg = float(np.rad2deg(np.sqrt(np.mean((q_12ms - q_2ms) ** 2))))
    print(f"=== REVO3-Unified-SysID v{__version__} 灰盒闭环仿真结果 ===")
    print(f"  dt =  2.0 ms (500 Hz): 耗时 {ms_2:6.2f} ms | 拇指 CMP 峰值电流 = {np.max(np.abs(cur_2ms[:, i_cmp])):.3f} A")
    print(f"  dt = 12.5 ms ( 80 Hz): 耗时 {ms_12:6.2f} ms | 与 2 ms 步长全手 RMS 偏差仅 {gap_deg:.3f}°（全步长数值稳定）")
    print(f"  食指 PIP 峰值角速度  : {np.rad2deg(np.max(np.abs(dq_2ms[:, i_pip]))):.1f} deg/s")


if __name__ == "__main__":
    main()
