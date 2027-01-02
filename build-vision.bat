@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not exist bin mkdir bin

set "CXX=g++"
where g++ >nul 2>&1
if errorlevel 1 (
    if exist "C:\msys64\ucrt64\bin\g++.exe" set "CXX=C:\msys64\ucrt64\bin\g++.exe"
)

echo [Vision] Building bin\strata-vision.dll (C++20 UIA + SendInput)...
"%CXX%" -std=c++20 -O3 -march=native -shared -static -static-libgcc -static-libstdc++ ^
    mouse_agent\vision_native.cpp -o bin\strata-vision.dll ^
    -lole32 -loleaut32 -luuid -luser32 -lgdi32 -lpsapi
if errorlevel 1 (
    echo [Vision] FAILED to build strata-vision.dll
    exit /b 1
)
echo [Vision] OK: bin\strata-vision.dll

set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
set "FWDIR=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319"
set "WINRT_DLL=%FWDIR%\System.Runtime.WindowsRuntime.dll"
set "PF86=%ProgramFiles(x86)%"
set "WINMD="
for /f "delims=" %%F in ('dir /b /s /o-n "%PF86%\Windows Kits\10\UnionMetadata\Windows.winmd" 2^>nul') do (
    if not defined WINMD set "WINMD=%%F"
)

if not exist "%CSC%" goto :skip_ocr
if not exist "%WINRT_DLL%" goto :skip_ocr
if not defined WINMD goto :skip_ocr

echo [OCR] Building bin\strata-ocr.exe (WinRT Windows.Media.Ocr)...
"%CSC%" /nologo /optimize+ /platform:x64 /target:exe /out:bin\strata-ocr.exe ^
    /r:System.Drawing.dll ^
    /r:"%FWDIR%\System.Runtime.dll" ^
    /r:"%FWDIR%\System.Threading.Tasks.dll" ^
    /r:"%FWDIR%\System.Runtime.InteropServices.WindowsRuntime.dll" ^
    /r:"%WINRT_DLL%" ^
    /r:"%WINMD%" ^
    mouse_agent\ocr_worker.cs
if errorlevel 1 (
    echo [OCR] FAILED to build strata-ocr.exe
    exit /b 1
)
echo [OCR] OK: bin\strata-ocr.exe
goto :done_ocr

:skip_ocr
echo [OCR] WARN: Windows SDK Windows.winmd not found; skipping strata-ocr.exe

:done_ocr
echo [Vision] All builds complete.
exit /b 0
