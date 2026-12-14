"""Allow running `python -m revo3_unified` and PyInstaller `--internal-mod` subprocess dispatch."""
from __future__ import annotations

import runpy
import sys


def _entry(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) >= 2 and args[0] == "--internal-mod":
        mod_name = args[1]
        sys.argv = [mod_name, *args[2:]]
        runpy.run_module(mod_name, run_name="__main__", alter_sys=True)
        return 0
    from .cli import main

    return int(main(args))


if __name__ == "__main__":
    raise SystemExit(_entry())
