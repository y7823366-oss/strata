@echo off
cd /d "%~dp0"
if not exist "bin\strata-vision.dll" (
    echo [MouseAgent] Building native vision DLL first...
    call build-vision.bat
)
python strata_mouse.py --auto-start %*
