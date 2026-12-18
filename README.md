# BrainCo REVO3 Ultra21 系统辨识、三维连通与仿真资产套件（Ubuntu AppImage / tar.gz & Windows 版 v1.3.5）

> 面向 **Ubuntu 22.04 / 24.04（x86_64 / aarch64）** 与 **Windows 10 / 11（x64）** 的跨平台一体化交付套件（适用于 **21 自由度右手**；真机连接要求 **REVO3 控制器固件版本 ≥ 0.1.5**；左手模型、限位与采集轨迹暂不包含）。
> 基于 BrainCo 官方 `RevoSysID v1.3.5` 统一电-机灰盒内核构建，集成 **PySide6 原生桌面端三维双姿态（期望轨迹 + 真机反馈）工作台**、**5 步中文 Web 引导上位机**、**RS-485 5Mbps 连通监控与强制急停回读链路**、**预编译多核 C 加速辨识引擎（Ubuntu `.so` / Windows `.dll`）**、**独立预标定 MuJoCo / Isaac Lab / OpenUSD 资产**与 **拉普拉斯后验域随机化（Posterior DR）**。

---

## 一、30 秒选择你的使用路径

| 你的目标 | 推荐路径 | Ubuntu 执行 | Windows 执行 |
| :--- | :--- | :--- | :--- |
| **免安装直接打开三维连通与双姿态可视化工作台** | **路径 O：独立桌面发行包** | 直接运行单文件 `chmod +x RevoSysID-*.AppImage && ./RevoSysID-*.AppImage`（或解压 `.tar.gz` → `./RevoSysID-Qt`） | 解压 `RevoSysID-Windows-*.zip` → 双击 `RevoSysID-Qt.bat` |
| **只想直接跑 MuJoCo / Isaac Lab 仿真或 RL 训练（无真机）** | **路径 A：直接拷贝独立资产** | 直接拷贝 [`ready_to_use_assets/`](./ready_to_use_assets/) 即可，无需安装 | 直接拷贝 [`ready_to_use_assets/`](./ready_to_use_assets/) 即可，无需安装 |
| **源码环境连接真机：三维实时监控 / 闭环轨迹跟踪 / 采数回放** | **路径 B：PySide6 原生桌面端** | `./install.sh --with-hardware` → `./start_qt_gui.sh` | `install.bat --with-hardware` → `start_qt_gui.bat` |
| **给手里的 REVO3 重新做 50Hz 安全采数与三阶段辨识** | **路径 C：Web 向导或 CLI** | `./start_gui.sh` 或 `revo3-unified fit ...` | `start_gui.bat` 或 `revo3-unified fit ...` |

---

## 二、交付包目录结构

```text
RevoSysID-Source-v1.3.5/
├── README.md                            # 使用说明（安装/仿真接入/真机采数/CLI/常见问题）
├── LICENSE                              # MIT 开源许可
├── install.sh / install.bat             # Linux / Windows 一键安装脚本（--sim-only / --with-hardware / --no-qt / --cn-mirror）
├── start_qt_gui.sh / start_qt_gui.bat   # 一键启动 PySide6 原生桌面三维连通与双姿态工作台
├── start_gui.sh / start_gui.bat         # 一键启动中文 5 步 Web 向导（默认仅监听 127.0.0.1，SSH 会话自动关闭浏览器）
│
├── ready_to_use_assets/                 # 【开箱即用】预导出独立 MuJoCo + Isaac Lab + 后验 DR 资产包
│   ├── revo3_right_unified.xml          #   MuJoCo 真 SI 闭环模型（含 45° 拇指差速肌腱，ctrl[0..20] 1:1 映射）
│   ├── meshes/ & textures/              #   全套视觉与凸分解碰撞网格
│   ├── revo3_right_unified.usda         #   Isaac Sim / Isaac Lab OpenUSD 叠加层（真 SI N·m 参数）
│   ├── revo3_right.usd                  #   底层几何 OpenUSD 资产
│   ├── isaaclab_revo3_cfg.py            #   Isaac Lab ArticulationCfg 构建器（DelayedPD / Implicit / 完整灰盒）
│   ├── isaaclab_actuator_params_si.json #   每关节真 SI 参数表（刚度/阻尼/摩擦/电枢惯量/力矩限幅/时延）
│   ├── revo3_right_unified.json         #   完整 21-DoF 电-机灰盒与拉普拉斯后验 DR 配置
│   ├── posterior_dr_1024.npz            #   预采样 1024 组相关后验 DR 环境参数（可直接喂给 RL）
│   └── benchmark_report.json            #   出厂实测留出精度验证报告
│
├── examples/                            # 5 个可直接运行的最小示例脚本
│   ├── 01_mujoco_quickstart.py          #   原生 MuJoCo 加载 + 21 关节映射打印（支持 --viewer）
│   ├── 02_greybox_sim_quickstart.py     #   Python 完整灰盒仿真（C 核加速 + 2ms vs 12.5ms 80Hz RL 对比）
│   ├── 03_isaaclab_integration.py       #   Isaac Lab 三模式接入示范 + 批处理 SI 执行器核测试
│   ├── 04_posterior_dr_rl.py            #   加载/动态采样拉普拉斯后验 DR 参数
│   └── 05_check_custom_dataset.py       #   自定义真机数据格式预检（查维度/时间轴/rad/A 单位）
│
├── src/revo3_unified/                   # 核心源码（v1.3.5 物理引擎 + RS-485 安全采集 + Qt/Web 上位机）
├── assets/ · plans/ · data/ · pretrained/ · packaging/ · tests/
```

---

## 三、Linux 环境安装（1 分钟）

**系统要求**：Ubuntu 22.04 / 24.04（x86_64 或 aarch64），Python ≥ 3.10，推荐安装 `gcc`（`sudo apt install -y build-essential`）以自动启用原生 C 加速核。

```bash
tar -xzf RevoSysID-Source-v1.3.5.tar.gz
cd RevoSysID-Source-v1.3.5

# 1）纯仿真 / 离线辨识 / 资产导出（无需真机 SDK）
./install.sh --sim-only

# 2）若需要连接 REVO3 真机采数（同时安装 bc-revo3-sdk>=2.3.2；真机控制器固件要求 >= 0.1.5）
./install.sh --with-hardware

# 国内网络可追加 --cn-mirror 启用清华 PyPI 镜像加速：
# ./install.sh --with-hardware --cn-mirror
```

> **发行包说明**：
> - 上述命令适用于 **源码包** `RevoSysID-Source-v1.3.5.tar.gz`（Windows 解压后在目录中执行 `install.bat --sim-only` 或 `install.bat --with-hardware`）。
> - 若下载的是 **免安装独立桌面包**（`RevoSysID-Ubuntu-x86_64-v1.3.5.AppImage`、`RevoSysID-Ubuntu-x86_64-v1.3.5.tar.gz` 或 `RevoSysID-Windows-x86_64-v1.3.5.zip`），请按上方 **路径 O** 直接启动，无需运行 `install.sh` / `install.bat`。

> **Linux 串口权限提示（仅连接真机时需要，一次性配置）**：
> 若扫描串口报 `Permission denied: /dev/ttyUSB0`，执行以下命令后重新登录终端：
> ```bash
> sudo usermod -aG dialout $USER
> ```

安装脚本会自动运行 `revo3-unified demo` 零硬件自检。激活环境后即可直接运行全部示例：

```bash
source .venv/bin/activate
python examples/01_mujoco_quickstart.py
python examples/02_greybox_sim_quickstart.py
python examples/03_isaaclab_integration.py
python examples/04_posterior_dr_rl.py
python examples/05_check_custom_dataset.py
```

---

## 四、仿真资产直接接入（路径 A）

将 `ready_to_use_assets/` 整个目录复制到你的项目中即可脱离本仓库独立使用：

### 1. MuJoCo（零 Python 回调，原生 `mj_step`）

```python
import mujoco

model = mujoco.MjModel.from_xml_path("ready_to_use_assets/revo3_right_unified.xml")
data = mujoco.MjData(model)

# data.ctrl[0..20] 与 21 个关节 1:1 严格对齐，单位为弧度 [rad]
data.ctrl[:] = 0.0
mujoco.mj_step(model, data)
```

### 2. Isaac Lab / Isaac Sim

```python
import sys
sys.path.append("ready_to_use_assets")

from isaaclab_revo3_cfg import (
    make_revo3_delayed_pd_cfg,       # 标准 RL 训练推荐（真 SI 刚度/阻尼/限幅 + 实测通信延时）
    make_revo3_implicit_cfg,         # 超大并行环境数高吞吐模式
    make_revo3_unified_greybox_cfg,  # 最高保真灰盒执行器（45° 拇指差速 + 齿隙 + i²t 热限流）
)

robot_cfg = make_revo3_delayed_pd_cfg(kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002)
```

> 仅使用 MuJoCo XML 或 Isaac Lab `DelayedPD` / `Implicit` 模式时，拷贝整个 `ready_to_use_assets/` 目录即可；若启用 `make_revo3_unified_greybox_cfg` 完整灰盒执行器，还需在 Isaac Lab 对应的 Python 环境中进入本包根目录执行 `python -m pip install -e .`。

---

## 五、真机采数、辨识与中文 Web 上位机（路径 C）

### 方式 1：浏览器 5 步中文引导上位机（最推荐）

```bash
./start_gui.sh
```

- **本机桌面 Linux**：自动打开 `http://127.0.0.1:8765`。
- **远程 SSH Linux 服务器**：默认仅安全监听本机 `127.0.0.1` 并自动关闭拉起浏览器（不会擅自暴露到公网/局域网），请在本地电脑执行 `ssh -L 8765:127.0.0.1:8765 <user>@<服务器IP>` 后打开本地浏览器 `http://127.0.0.1:8765`。
- **真机固件准入要求**：仅支持 **REVO3 Ultra21 右手**且控制器固件版本为 **`0.1.5` 及之后版本（`>= 0.1.5`）**。
- **Step 5 模型选择与导出核对**：成功辨识后自动选中本次「最近辨识」结果（若拟合失败或模型文件已移走，需手动重新选择有效模型，不会静默回退到出厂模型）。
- 界面内置顶部常驻红色 **`■ E-STOP 软件急停`** 按钮，且实机采数前强制要求先通过 **Dry-Run 预检**。

### 方式 2：纯命令行工具（`revo3-unified`）

```bash
source .venv/bin/activate

revo3-unified demo                                               # 零硬件自检
revo3-unified scan                                               # 只读扫描 RS-485 总线设备
revo3-unified status                                             # 只读查看 21 关节角度/电流/故障码
revo3-unified estop                                              # 立即下发硬件 software_stop 急停

revo3-unified collect --mode quick --out captures/my_hand        # Dry-Run 碰撞与限位强校验（不动电机）
revo3-unified collect --mode quick --out captures/my_hand --run  # 真机快速安全采数（3组正交增益，约11分钟）
revo3-unified collect --mode full  --out captures/my_hand --run  # 真机完整安全采数（7组正交增益，约25分钟）

revo3-unified fit --dataset captures/my_hand --out outputs/my_hand --standalone   # 3阶段自动辨识并导出
revo3-unified eval --config outputs/my_hand/revo3_right_unified.json --dataset captures/my_hand --dts 0.002 0.0125 --compare-native-xml
revo3-unified export --config outputs/my_hand/revo3_right_unified.json --out outputs/my_assets --kp-cmd 2.0 --kd-cmd 0.2 --sim-dt 0.002 --standalone
revo3-unified sample-dr --config outputs/my_hand/revo3_right_unified.json --num-envs 1024 --out outputs/dr.npz
```

> **安全红线**：真机运动前请务必将灵巧手稳固夹持在台架上、确保五指全行程无任何障碍物，并保持物理断电开关触手可及。`collect` 命令默认处于 **Dry-Run** 状态，仅显式传入 `--run` 时才会驱动电机。

---

## 六、出厂预标定右手精度参考（随包基准集）

下表对应随包出厂右手模型（序列号 `REVO3-UT2-R01`，[`ready_to_use_assets/revo3_right_unified.json`](./ready_to_use_assets/revo3_right_unified.json)）在随包多工况数据集 `data/revo3_right_multiregime_v2.npz` 上的关节位置 RMSE（°），与 [`ready_to_use_assets/benchmark_report.json`](./ready_to_use_assets/benchmark_report.json) 一致：

| 测试集 / 评估模式 | `dt = 2 ms` | `dt = 12.5 ms`（80 Hz） | 说明 |
| :--- | :---: | :---: | :--- |
| 五指未见宽频留出（灰盒） | **1.018°** | **1.142°** | 同增益下留出的时间片段（`unseen_holdout_5finger`） |
| 大拇指 45° 差速 `CMP / CMR`（灰盒） | **0.785°** | — | `thumb_holdout` 逐关节 `CMP 0.755° / CMR 0.815°`（RMS `0.786°`） |
| OOD 快速阶跃（灰盒） | **0.897°** | **1.002°** | 高动态冲击与限幅保护（`unseen_ood_fast_steps`） |
| OOD 高阻尼增益（灰盒） | **1.398°** | **1.562°** | `Kp=1.8, Kd=0.36` 跨控制增益泛化（`unseen_ood_damped_gain`） |
| OOD 微幅回程差（灰盒） | **0.578°** | **0.610°** | Play 滞环齿隙与 Stribeck 静摩擦（`unseen_ood_backlash`） |
| 原生 MuJoCo XML（含外部时延/速度前馈） | **0.963°** | **1.143°** | 五指留出集施加传输时延与速度前馈（`native_xml_delayed`） |
| 原生 MuJoCo XML（无外部时延直接运行） | **1.710°** | **2.024°** | 五指留出集未施加外部时延（`native_xml_nodelay`） |

可使用以下命令本地复核（换用新设备、重新拟合或更换数据集后误差会相应变化）：

```bash
revo3-unified eval --config pretrained/revo3_right_v1/revo3_right_unified.json --dataset data/revo3_right_multiregime_v2.npz --dts 0.002 0.0125 --compare-native-xml
```

---

## 七、常见问题速查（FAQ）

| 现象 / 报错 | 解决方法 |
| :--- | :--- |
| 拷贝 XML / USDA 后报找不到 `meshes/*.STL` 或 `revo3_right.usd` | 直接拷贝整个 `ready_to_use_assets/` 目录，或导出时加 `--standalone` |
| 扫描串口报 `Permission denied: /dev/ttyUSB0` | 执行 `sudo usermod -aG dialout $USER` 后重新登录终端 |
| `./install.sh` 报 `python3 -m venv` 失败 | 执行 `sudo apt update && sudo apt install -y python3-venv` 后重跑 |
| 自检显示 `Python fallback`（仿真/辨识较慢） | 执行 `sudo apt install -y build-essential` 后重跑 `revo3-unified demo` 自动编译 C 核 |
| 实机采数提示 `software stop is latched` | 确认手指净空后追加 `--recover-stop`（Web 界面勾选安全确认后默认自动恢复） |
| 连接真机提示 `Unsupported REVO3 firmware` | 本套件限制控制器固件版本为 **`>= 0.1.5`**，请将灵巧手控制器固件升级至 `0.1.5` 或更新版本 |
| 关节序号映射不明确 | 运行 `python examples/01_mujoco_quickstart.py` 会完整打印 `ctrl[0..20]` 对应关节名与限位 |

---

## 八、运行自动化验收测试

```bash
./install.sh --sim-only --dev
source .venv/bin/activate
pytest -v
```

---

## 九、开源许可

本交付包基于 [BrainCoTech/RevoSysID](https://github.com/BrainCoTech/RevoSysID) 构建，遵循 [MIT License](./LICENSE)。
