"""Cross-platform release builder for BrainCo REVO3-Unified-SysID (Ubuntu .tar.gz & Windows .zip).

Steps performed:
  1. Pre-compile portable native C rollout kernel (`unified_kernel_prebuilt.so` / `.dll`) into `src/revo3_unified/`.
  2. Package standalone PyInstaller desktop application (`RevoSysID-Qt` / `RevoSysID-Qt.exe`) bundling Python,
     PySide6 (trimmed of WebEngine/Qml bloat), MuJoCo, `bc_revo3_sdk`, MJCF/USD assets, collision-screened plans,
     pretrained unified model, and reference dataset.
  3. Assemble clean distribution folder `dist/RevoSysID-<Platform>-<Arch>-v<Version>/` with launchers,
     `ready_to_use_assets/`, `examples/`, and `README.md`.
  4. Smoke-test the frozen standalone binary (`--self-test` + `--cli demo`) in an isolated temp directory.
  5. Compress `.tar.gz` (Linux/macOS) or `.zip` (Windows) and emit `.sha256` checksum.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import mujoco  # noqa: E402
from revo3_unified import __version__  # noqa: E402
from revo3_unified._c_kernel import _native_ext, compile_c_kernel_to  # noqa: E402


def _platform_tag() -> str:
    if sys.platform == "win32":
        os_name = "Windows"
    elif sys.platform == "darwin":
        os_name = "macOS"
    else:
        os_name = "Ubuntu"
    mach = platform.machine().lower()
    arch = "x86_64" if mach in ("x86_64", "amd64") else ("arm64" if mach in ("aarch64", "arm64") else mach)
    return f"{os_name}-{arch}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_standalone_release(*, out_dir: Path, skip_smoke_test: bool = False) -> Path:
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = _platform_tag()
    pkg_name = f"RevoSysID-{tag}-v{__version__}"
    ext = _native_ext()

    # 1. Pre-compile portable C kernel so end users do not need gcc / Visual Studio installed
    prebuilt_path = REPO_ROOT / "src" / "revo3_unified" / f"unified_kernel_prebuilt{ext}"
    print(f"[1/5] Pre-compiling portable native C kernel -> {prebuilt_path.name} ...", flush=True)
    compile_c_kernel_to(prebuilt_path, mujoco, portable=True)

    # 2. Run PyInstaller standalone build
    build_work = out_dir / "_pyi_build"
    pyi_dist = out_dir / "_pyi_dist"
    for d in (build_work, pyi_dist):
        if d.exists():
            shutil.rmtree(d)

    sep = ";" if os.name == "nt" else ":"
    data_mappings = [
        (REPO_ROOT / "assets", "assets"),
        (REPO_ROOT / "plans", "plans"),
        (REPO_ROOT / "pretrained", "pretrained"),
        (REPO_ROOT / "data", "data"),
        (REPO_ROOT / "src" / "revo3_unified" / "gui_static", "revo3_unified/gui_static"),
    ]
    pyi_cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "RevoSysID-Qt",
        "--distpath",
        str(pyi_dist),
        "--workpath",
        str(build_work),
        "--specpath",
        str(build_work),
        "--paths",
        str(REPO_ROOT / "src"),
        "--add-binary",
        f"{prebuilt_path}{sep}revo3_unified",
        "--collect-binaries",
        "mujoco",
        "--collect-data",
        "mujoco",
        "--hidden-import",
        "mujoco.egl",
        "--hidden-import",
        "mujoco.glfw",
        "--hidden-import",
        "mujoco.osmesa",
        "--hidden-import",
        "mujoco.cgl",
        "--hidden-import",
        "revo3_unified._hw_worker",
        "--hidden-import",
        "revo3_unified.cli",
        "--hidden-import",
        "revo3_unified.gui_server",
        "--hidden-import",
        "revo3_unified.qt_gui",
        "--hidden-import",
        "revo3_unified.qt_renderer",
    ]
    if sys.platform == "win32":
        pyi_cmd.extend(["--hidden-import", "mujoco.wgl"])
    if importlib.util.find_spec("glfw") is not None:
        pyi_cmd.extend(["--collect-binaries", "glfw", "--collect-submodules", "glfw"])
    if importlib.util.find_spec("OpenGL") is not None:
        pyi_cmd.extend(["--collect-submodules", "OpenGL.platform"])
    if importlib.util.find_spec("bc_revo3_sdk") is not None:
        pyi_cmd.extend(["--collect-all", "bc_revo3_sdk"])

    if sys.platform.startswith("linux"):
        for xcb_cand in (
            Path("/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0"),
            Path("/usr/lib/aarch64-linux-gnu/libxcb-cursor.so.0"),
        ):
            if xcb_cand.is_file():
                pyi_cmd.extend(["--add-binary", f"{xcb_cand.resolve()}{sep}."])
                break

    for src_p, dst_rel in data_mappings:
        if src_p.exists():
            pyi_cmd.extend(["--add-data", f"{src_p}{sep}{dst_rel}"])

    # Exclude unused heavy Qt6 sub-frameworks (WebEngine/Pdf/Qml/Multimedia/3D) & dev packages
    for excl in (
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtDesigner",
        "matplotlib",
        "pytest",
        "IPython",
    ):
        pyi_cmd.extend(["--exclude-module", excl])

    entry_script = REPO_ROOT / "packaging" / "pyinstaller_entry.py"
    pyi_cmd.append(str(entry_script))

    print(f"[2/5] Building standalone PyInstaller bundle ({pkg_name}) ...", flush=True)
    subprocess.run(pyi_cmd, cwd=str(REPO_ROOT), check=True)

    # 3. Assemble final user-friendly release folder
    stage_root = out_dir / pkg_name
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True)

    shutil.move(str(pyi_dist / "RevoSysID-Qt"), str(stage_root / "bin"))
    for doc_name in ("README.md", "LICENSE"):
        src_doc = REPO_ROOT / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, stage_root / doc_name)

    for extra_dir in ("ready_to_use_assets", "examples"):
        src_ed = REPO_ROOT / extra_dir
        if src_ed.is_dir():
            shutil.copytree(src_ed, stage_root / extra_dir)

    if os.name == "nt":
        (stage_root / "RevoSysID-Qt.bat").write_text(
            '@echo off\r\ncd /d "%~dp0"\r\n"%~dp0bin\\RevoSysID-Qt.exe" %*\r\n',
            encoding="utf-8",
        )
        (stage_root / "RevoSysID-WebGUI.bat").write_text(
            '@echo off\r\ncd /d "%~dp0"\r\n"%~dp0bin\\RevoSysID-Qt.exe" --cli gui %*\r\n',
            encoding="utf-8",
        )
        (stage_root / "RevoSysID-CLI.bat").write_text(
            '@echo off\r\ncd /d "%~dp0"\r\n"%~dp0bin\\RevoSysID-Qt.exe" --cli %*\r\n',
            encoding="utf-8",
        )
        frozen_exe = stage_root / "bin" / "RevoSysID-Qt.exe"
    else:
        qt_sh = stage_root / "RevoSysID-Qt"
        qt_sh.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\nDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\nexec "$DIR/bin/RevoSysID-Qt" "$@"\n',
            encoding="utf-8",
        )
        qt_sh.chmod(0o755)

        web_sh = stage_root / "RevoSysID-WebGUI"
        web_sh.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\nDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\nexec "$DIR/bin/RevoSysID-Qt" --cli gui "$@"\n',
            encoding="utf-8",
        )
        web_sh.chmod(0o755)

        cli_sh = stage_root / "revo3-unified"
        cli_sh.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\nDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\nexec "$DIR/bin/RevoSysID-Qt" --cli "$@"\n',
            encoding="utf-8",
        )
        cli_sh.chmod(0o755)
        frozen_exe = stage_root / "bin" / "RevoSysID-Qt"

    # 4. Smoke-test frozen binary outside virtualenv
    if not skip_smoke_test:
        print(f"[3/5] Smoke-testing standalone executable: {frozen_exe} ...", flush=True)
        clean_env = os.environ.copy()
        clean_env.pop("PYTHONPATH", None)
        clean_env.pop("PYTHONHOME", None)
        clean_env["QT_QPA_PLATFORM"] = "offscreen"
        clean_env["PYTHONUTF8"] = "1"
        clean_env["PYTHONIOENCODING"] = "utf-8"

        with tempfile.TemporaryDirectory() as td:
            p_demo = subprocess.run(
                [str(frozen_exe), "--cli", "demo"],
                cwd=td,
                env=clean_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            if p_demo.returncode != 0:
                raise RuntimeError(f"Frozen --cli demo failed:\nSTDOUT:\n{p_demo.stdout}\nSTDERR:\n{p_demo.stderr}")
            print(p_demo.stdout.strip(), flush=True)

            snap_png = Path(td) / "smoke_qt.png"
            p_qt = subprocess.run(
                [str(frozen_exe), "--self-test", "--snapshot", str(snap_png)],
                cwd=td,
                env=clean_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            if p_qt.returncode != 0:
                raise RuntimeError(f"Frozen --self-test failed:\nSTDOUT:\n{p_qt.stdout}\nSTDERR:\n{p_qt.stderr}")
            qt_info = json.loads(p_qt.stdout.strip().splitlines()[-1])
            print(f"  Frozen Qt 3D self-test: {qt_info}", flush=True)

            # Also verify `--internal-mod` subprocess dispatch works inside frozen binary
            p_mod = subprocess.run(
                [str(frozen_exe), "--internal-mod", "revo3_unified._hw_worker", "--help"],
                cwd=td,
                env=clean_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if p_mod.returncode != 0:
                raise RuntimeError(f"Frozen --internal-mod dispatch failed:\n{p_mod.stderr}")

    # 5. Archive package
    print("[4/5] Creating release archive ...", flush=True)
    if os.name == "nt":
        archive_path = out_dir / f"{pkg_name}.zip"
        if archive_path.exists():
            archive_path.unlink()
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for f in sorted(stage_root.rglob("*")):
                if f.is_file():
                    arc = f"{pkg_name}/{f.relative_to(stage_root).as_posix()}"
                    zf.write(f, arcname=arc)
    else:
        archive_path = out_dir / f"{pkg_name}.tar.gz"
        if archive_path.exists():
            archive_path.unlink()
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(stage_root, arcname=pkg_name)

    sha = _sha256_file(archive_path)
    sha_file = Path(f"{archive_path}.sha256")
    sha_file.write_text(f"{sha}  {archive_path.name}\n", encoding="utf-8")

    # Clean temporary PyInstaller build trees
    for d in (build_work, pyi_dist):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"[5/5] Release ready: {archive_path} ({size_mb:.1f} MB) | sha256={sha[:16]}...", flush=True)
    return archive_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Build standalone REVO3-Unified-SysID desktop release")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "dist"))
    ap.add_argument("--skip-smoke-test", action="store_true")
    args = ap.parse_args()
    build_standalone_release(out_dir=Path(args.out_dir), skip_smoke_test=args.skip_smoke_test)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
