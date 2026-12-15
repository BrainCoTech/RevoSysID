#!/usr/bin/env bash
set -euo pipefail

# BrainCo REVO3-Unified-SysID v1.3.4 — 一键启动 5 步中文浏览器引导上位机
#
# 用法:
#   ./start_gui.sh                     # 默认仅安全监听本机 127.0.0.1（默认端口 8765）
#   ./start_gui.sh --port 9000         # 自定义端口
#   ./start_gui.sh --host 0.0.0.0      # 显式允许局域网访问

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -x ".venv/bin/revo3-unified" ]]; then
  echo "[ERROR] 尚未创建虚拟环境 .venv，请先运行安装脚本："
  echo "  ./install.sh --sim-only       # 离线辨识与 Web 向导"
  echo "  ./install.sh --with-hardware  # 含真机采数 SDK"
  exit 1
fi

# CLI 默认仅监听 127.0.0.1；SSH 远程登录仅关闭自动拉起本机浏览器，不擅自暴露 0.0.0.0。
if [[ -n "${SSH_CONNECTION:-}" || -n "${SSH_TTY:-}" ]]; then
  echo "[提示] SSH 会话默认仅监听本机 127.0.0.1，请使用 SSH 端口转发 (ssh -L 8765:127.0.0.1:8765 user@server) 访问 Web 向导。"
  set -- --no-browser "$@"
fi

exec .venv/bin/revo3-unified gui "$@"
