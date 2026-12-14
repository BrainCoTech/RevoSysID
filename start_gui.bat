@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if exist "%~dp0bin\RevoSysID-Qt.exe" (
    "%~dp0bin\RevoSysID-Qt.exe" --cli gui %*
    exit /b %ERRORLEVEL%
)

if not exist ".venv\Scripts\revo3-unified.exe" (
    echo [ERROR] 尚未安装运行环境，请先运行: install.bat --with-hardware
    pause
    exit /b 1
)

".venv\Scripts\revo3-unified.exe" gui %*
