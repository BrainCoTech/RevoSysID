#!/usr/bin/env bash
set -euo pipefail

# BrainCo REVO3-Unified-SysID v1.3.0 — 一键启动 PySide6 原生桌面三维连通与双姿态工作台
#
# 用法:
#   ./start_qt_gui.sh                          # 启动三维灵巧手连通与期望/真机双姿态界面
#   ./start_qt_gui.sh --port /dev/ttyUSB0      # 指定 RS-485 串口
#   ./start_qt_gui.sh --dataset <feedback.npz> # 预加载真机采数文件进行三维回放对比

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -x "$ROOT_DIR/bin/RevoSysID-Qt" ]]; then
  exec "$ROOT_DIR/bin/RevoSysID-Qt" "$@"
fi

if [[ ! -x ".venv/bin/revo3-unified-qt" ]]; then
  echo "[ERROR] 尚未创建虚拟环境或未安装 PySide6，请先执行："
  echo "  ./install.sh --with-hardware"
  exit 1
fi

exec .venv/bin/revo3-unified-qt "$@"
