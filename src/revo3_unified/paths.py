"""Portable, zero-hardcoded-path resource resolution for `revo3-unified-sysid`."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile


def package_dir() -> Path:
    """Return the installed `revo3_unified` package directory."""
    return Path(__file__).resolve().parent


def repo_root() -> Path:
    """Return the root directory of `revo3-unified-sysid` (source checkout or PyInstaller bundle)."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass).resolve())
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir)
        candidates.append(exe_dir / "_internal")
    candidates.append(Path(__file__).resolve().parents[2])
    for cand in candidates:
        if (cand / "assets").is_dir():
            return cand
    return candidates[-1]


def user_cache_dir(app_name: str = "revo3-unified-sysid") -> Path:
    """Return an OS-appropriate writable user cache directory (Linux, macOS, Windows)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    out = base / app_name
    out.mkdir(parents=True, exist_ok=True)
    return out


def _is_dir_truly_writable(path: Path) -> bool:
    """Verify write access via an atomic temp file (avoids Windows `os.access` false positives on Program Files)."""
    try:
        if not path.is_dir():
            return False
        with tempfile.NamedTemporaryFile(dir=str(path), prefix=".revo3_wprobe_", delete=True):
            return True
    except OSError:
        return False


def default_writable_work_root(explicit: Path | str | None = None) -> Path:
    """Return a writable workspace directory for captures/outputs/screenshots (AppImage & Program Files safe)."""
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    cwd = Path.cwd().resolve()
    cwd_s = cwd.as_posix()
    cwd_low = cwd_s.lower()
    is_sys_dir = (
        cwd == cwd.parent
        or cwd_s.startswith("/tmp/.mount_")
        or "/apptranslocation/" in cwd_low
        or "/windows/system32" in cwd_low
        or "/program files" in cwd_low
    )
    if is_sys_dir or not _is_dir_truly_writable(cwd):
        fb = (Path.home() / "RevoSysID_Workspace").resolve()
        fb.mkdir(parents=True, exist_ok=True)
        return fb
    return cwd


def build_internal_module_cmd(module_name: str, *args: str, unbuffered: bool = False) -> list[str]:
    """Build a subprocess command to invoke an internal Python module in both normal and PyInstaller-frozen modes."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--internal-mod", module_name, *(str(a) for a in args)]
    prefix = [sys.executable]
    if unbuffered:
        prefix.append("-u")
    return [*prefix, "-m", module_name, *(str(a) for a in args)]


def default_xml_path(side: str = "right") -> Path:
    if side != "right":
        raise ValueError(f"Currently only 'right' hand assets are bundled (got {side!r}).")
    return (repo_root() / "assets" / "revo3_right" / "revo3_right.xml").resolve()


def default_usd_path(side: str = "right") -> Path:
    if side != "right":
        raise ValueError(f"Currently only 'right' hand USD assets are bundled (got {side!r}).")
    return (repo_root() / "assets" / "revo3_right" / "revo3_right.usd").resolve()


def default_plans_dir() -> Path:
    return (repo_root() / "plans").resolve()


def default_dataset_path() -> Path:
    return (repo_root() / "data" / "revo3_right_multiregime_v2.npz").resolve()


def default_pretrained_dir() -> Path:
    return (repo_root() / "pretrained" / "revo3_right_v1").resolve()


def default_pretrained_json() -> Path:
    return (default_pretrained_dir() / "revo3_right_unified.json").resolve()
