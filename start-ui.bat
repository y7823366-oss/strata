@echo off
setlocal
title Strata Engine UI
set "ROOT=%~dp0"
cd /d "%ROOT%"

set "PY="
where python >nul 2>&1 && set "PY=python"
if "%PY%"=="" (where py >nul 2>&1 && set "PY=py -3")
if "%PY%"=="" (
    echo [ERROR] Python 3 not found on PATH. Install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

%PY% -c "import rich" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Installing 'rich' for the Terminal UI...
    %PY% -m pip install --quiet rich
)

%PY% "%ROOT%strata-ui.py" %*
if errorlevel 1 pause
