@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

REM BrainCo REVO3-Unified-SysID v1.3.5 — Windows 10/11 一键安装脚本
REM 用法:
REM   install.bat                   默认安装 (含 PySide6 三维桌面界面)
REM   install.bat --with-hardware   同时安装 BrainCo REVO3 硬件 SDK (bc-revo3-sdk)
REM   install.bat --sim-only        仅安装核心命令行仿真与辨识 (不含 PySide6 与 SDK)
REM   install.bat --no-qt           不安装 PySide6
REM   install.bat --dev             附带 pytest 测试套件
REM   install.bat --cn-mirror       使用清华 PyPI 镜像加速

cd /d "%~dp0"

set WITH_HW=0
set WITH_QT=1
set WITH_DEV=0
set PIP_MIRROR=

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--with-hardware" (set "WITH_HW=1" & set "WITH_QT=1" & shift & goto parse_args)
if /i "%~1"=="--sim-only" (set "WITH_HW=0" & set "WITH_QT=0" & shift & goto parse_args)
if /i "%~1"=="--no-qt" (set "WITH_QT=0" & shift & goto parse_args)
if /i "%~1"=="--dev" (set "WITH_DEV=1" & shift & goto parse_args)
if /i "%~1"=="--cn-mirror" (set "PIP_MIRROR=-i https://pypi.tuna.tsinghua.edu.cn/simple" & shift & goto parse_args)
if /i "%~1"=="-h" goto show_help
if /i "%~1"=="--help" goto show_help
echo [ERROR] 未知参数: %~1
exit /b 2

:show_help
echo 用法: install.bat [--sim-only ^| --with-hardware ^| --no-qt ^| --dev ^| --cn-mirror]
exit /b 0
:args_done

echo ================================================================
echo   BrainCo REVO3-Unified-SysID v1.3.5 - Windows 安装向导
echo   目录: %CD%
echo ================================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] 未找到 python，请先安装 Python 3.10 - 3.12 ^(勾选 Add Python to PATH^)。
    exit /b 1
)

set EXTRAS=
if "%WITH_QT%"=="1" set EXTRAS=qt
if "%WITH_HW%"=="1" (
    if "!EXTRAS!"=="" (set EXTRAS=hardware) else (set EXTRAS=!EXTRAS!,hardware)
)
if "%WITH_DEV%"=="1" (
    if "!EXTRAS!"=="" (set EXTRAS=dev) else (set EXTRAS=!EXTRAS!,dev)
)
if "!EXTRAS!"=="" (set PKG_SPEC=.) else (set PKG_SPEC=.[!EXTRAS!])

if exist .venv rmdir /s /q .venv
echo [1/3] 正在创建独立虚拟环境 .venv ...
python -m venv .venv
if errorlevel 1 (
    echo [ERROR] 创建虚拟环境失败，请检查 Python 安装完整性。
    exit /b 1
)

echo [2/3] 正在安装依赖 ^(!PKG_SPEC!^) ...
.venv\Scripts\python.exe -m pip install %PIP_MIRROR% --upgrade pip
.venv\Scripts\pip.exe install %PIP_MIRROR% -e "!PKG_SPEC!"
if errorlevel 1 (
    echo [ERROR] 依赖安装失败。国内网络可尝试: install.bat --with-hardware --cn-mirror
    exit /b 1
)

echo [3/3] 正在运行零硬件全栈自检 ^(revo3-unified demo^) ...
.venv\Scripts\revo3-unified.exe demo
if errorlevel 1 exit /b 1

echo ================================================================
echo   安装完成！可直接双击或命令行运行：
if "%WITH_QT%"=="1" echo     start_qt_gui.bat    启动 PySide6 三维灵巧手连通与双姿态工作台
echo     start_gui.bat       启动中文 5 步浏览器引导上位机
echo ================================================================
