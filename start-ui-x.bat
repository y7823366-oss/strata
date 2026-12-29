@echo off
setlocal
title Strata-X Web Control Room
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

%PY% "%ROOT%strata-x\strata-x.py" %*
if errorlevel 1 pause
