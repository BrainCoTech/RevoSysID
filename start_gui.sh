#!/usr/bin/env bash
set -euo pipefail

# BrainCo REVO3-Unified-SysID v1.3.3 — 一键启动 5 步中文浏览器引导上位机
#
# 用法:
#   ./start_gui.sh                     # 自动检测本机或 SSH 远程模式（默认端口 8765）
#   ./start_gui.sh --port 9000         # 自定义端口
#   ./start_gui.sh --host 0.0.0.0      # 显式允许局域网访问

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -x ".venv/bin/revo3-unified" ]]; then
  echo "[ERROR] 尚未创建虚拟环境 .venv，请先运行安装脚本："
  echo "  ./install.sh                  # 纯仿真模式"
  echo "  ./install.sh --with-hardware  # 含真机采数 SDK"
  exit 1
fi

EXTRA_ARGS=()
HAS_HOST=0
for arg in "$@"; do
  if [[ "$arg" == "--host" || "$arg" == --host=* ]]; then
    HAS_HOST=1
  fi
done

# 若通过 SSH 登录到无桌面的 Linux 服务器，自动切换为 0.0.0.0 且不尝试拉起本机浏览器
if [[ -n "${SSH_CONNECTION:-}" ]] && [[ "$HAS_HOST" == "0" ]]; then
  EXTRA_ARGS+=("--host" "0.0.0.0" "--no-browser")
  echo "[提示] 检测到当前为 SSH 远程会话，已自动开启远程访问模式 (--host 0.0.0.0 --no-browser)。"
  echo "      可在本地电脑终端建立隧道：ssh -L 8765:127.0.0.1:8765 <user>@<服务器IP>"
  echo "      然后在本地浏览器打开：http://127.0.0.1:8765"
  echo ""
fi

exec .venv/bin/revo3-unified gui "${EXTRA_ARGS[@]}" "$@"
