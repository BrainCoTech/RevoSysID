#!/usr/bin/env bash
set -euo pipefail

# BrainCo REVO3-Unified-SysID v1.3.3 — Linux 一键安装脚本 (Ubuntu 22.04 / 24.04)
#
# 用法:
#   ./install.sh                    # 默认安装（含 PySide6 三维桌面工作台 + 仿真/离线辨识）
#   ./install.sh --with-hardware    # 完整安装：含 BrainCo REVO3 硬件 SDK (bc-revo3-sdk>=2.3.2) + PySide6
#   ./install.sh --sim-only         # 仅核心命令行仿真与辨识（不装 PySide6 与硬件 SDK）
#   ./install.sh --dev              # 附带 pytest 测试套件
#   ./install.sh --cn-mirror        # 使用清华 PyPI 镜像加速国内下载（可与其他参数组合）

WITH_HW=0
WITH_QT=1
WITH_DEV=0
USE_CN_MIRROR=0

for arg in "$@"; do
  case "$arg" in
    --sim-only)       WITH_HW=0 ; WITH_QT=0 ;;
    --with-hardware)  WITH_HW=1 ; WITH_QT=1 ;;
    --no-qt)          WITH_QT=0 ;;
    --dev)            WITH_DEV=1 ;;
    --cn-mirror)      USE_CN_MIRROR=1 ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] 未知参数: $arg" >&2
      echo "可用参数: --sim-only | --with-hardware | --no-qt | --dev | --cn-mirror" >&2
      exit 2
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "================================================================"
echo "  BrainCo REVO3-Unified-SysID v1.3.3 · Linux 安装向导"
echo "  安装目录: $ROOT_DIR"
echo "================================================================"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "[WARN] 当前系统为 $(uname -s)。本交付包面向 Linux (Ubuntu 22.04/24.04) 设计。"
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] 未找到 python3，请先安装 Python >= 3.10："
  echo "  sudo apt update && sudo apt install -y python3 python3-venv python3-pip"
  exit 1
fi

PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 10)))')"
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PY_OK" != "1" ]]; then
  echo "[ERROR] 检测到 Python $PY_VER，需要 Python >= 3.10。"
  exit 1
fi

if command -v gcc >/dev/null 2>&1; then
  echo "[检查] gcc 已就绪: $(gcc --version | head -n 1)（将自动启用原生 C 加速核）"
else
  echo "[提示] 未检测到 gcc，仿真将自动回退到纯 Python 核。推荐安装以获得 10x+ 提速："
  echo "       sudo apt update && sudo apt install -y build-essential"
fi

EXTRAS_LIST=()
if [[ "$WITH_QT" == "1" ]]; then EXTRAS_LIST+=("qt"); fi
if [[ "$WITH_HW" == "1" ]]; then EXTRAS_LIST+=("hardware"); fi
if [[ "$WITH_DEV" == "1" ]]; then EXTRAS_LIST+=("dev"); fi

if [[ "${#EXTRAS_LIST[@]}" -gt 0 ]]; then
  IFS=, ; EXTRAS=".[${EXTRAS_LIST[*]}]" ; unset IFS
else
  EXTRAS="."
fi

PIP_INDEX_ARGS=()
if [[ "$USE_CN_MIRROR" == "1" ]]; then
  PIP_INDEX_ARGS=("-i" "https://pypi.tuna.tsinghua.edu.cn/simple")
  echo "[检查] 已启用清华 PyPI 镜像加速。"
fi

echo ""
if command -v uv >/dev/null 2>&1; then
  echo "[1/3] 检测到 uv ($(uv --version))，正在创建独立虚拟环境 .venv ..."
  rm -rf .venv
  uv venv .venv --python python3
  echo "[2/3] 正在安装依赖 ($EXTRAS) ..."
  uv pip install --python .venv/bin/python "${PIP_INDEX_ARGS[@]}" -e "$EXTRAS"
else
  echo "[1/3] 正在使用 python3 ($PY_VER) 创建独立虚拟环境 .venv ..."
  rm -rf .venv
  if ! python3 -m venv .venv; then
    rm -rf .venv
    echo ""
    echo "[ERROR] python3 -m venv 失败（Ubuntu 常见原因：缺少 python${PY_VER}-venv）。"
    echo "请执行以下命令之一后重新运行 ./install.sh："
    echo "  方案 A (推荐，无需 sudo): curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "  方案 B (apt 安装):       sudo apt update && sudo apt install -y python${PY_VER}-venv"
    exit 1
  fi
  echo "[2/3] 正在安装依赖 ($EXTRAS) ..."
  .venv/bin/python -m pip install "${PIP_INDEX_ARGS[@]}" --upgrade pip
  .venv/bin/pip install "${PIP_INDEX_ARGS[@]}" -e "$EXTRAS"
fi

echo ""
echo "[3/3] 正在运行零硬件全栈自检 (revo3-unified demo) ..."
.venv/bin/revo3-unified demo

if [[ "$WITH_HW" == "1" ]] && [[ "$(uname -s)" == "Linux" ]]; then
  if ! id -nG "$USER" | tr ' ' '\n' | grep -qx "dialout"; then
    echo ""
    echo "[串口权限提示] 当前用户 ($USER) 尚未加入 dialout 组，连接 USB 转 RS-485 可能报 Permission denied。"
    echo "  请执行一次授权并重新登录终端："
    echo "    sudo usermod -aG dialout $USER"
  fi
fi

echo ""
echo "================================================================"
echo "  安装完成！后续常用命令："
echo "    source .venv/bin/activate"
echo "    ./start_qt_gui.sh                    # 启动 PySide6 原生桌面三维连通与双姿态工作台"
echo "    ./start_gui.sh                       # 启动中文 5 步浏览器引导上位机"
echo "    python examples/01_mujoco_quickstart.py   # 运行 MuJoCo 快速示例"
echo "    revo3-unified --help                 # 查看全部命令行工具"
echo "================================================================"
