"""PyInstaller entry script for standalone REVO3-Unified-SysID desktop application (`RevoSysID-Qt`).

Supports:
  - Default GUI launch: `RevoSysID-Qt [--port ...] [--dataset ...]`
  - Headless 3D smoke test: `RevoSysID-Qt --self-test [--snapshot out.png]`
  - Full CLI subcommands: `RevoSysID-Qt --cli <demo|gui|scan|status|estop|recover|collect|fit|eval|export|sample-dr>`
  - Internal subprocess module dispatch (prevents frozen fork-bombs): `RevoSysID-Qt --internal-mod <module> [args...]`
"""
from __future__ import annotations

import multiprocessing
import os
import runpy
import sys


def _main() -> int:
    multiprocessing.freeze_support()
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
        qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
        if qpa in ("offscreen", "minimal") or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
            os.environ["MUJOCO_GL"] = "egl"
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == "--internal-mod":
        mod_name = args[1]
        sys.argv = [mod_name, *args[2:]]
        runpy.run_module(mod_name, run_name="__main__", alter_sys=True)
        return 0
    from revo3_unified.qt_gui import main as qt_main

    return int(qt_main(args))


if __name__ == "__main__":
    raise SystemExit(_main())
