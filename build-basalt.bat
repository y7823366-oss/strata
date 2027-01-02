@echo off
setlocal
cd /d "%~dp0"

set "GPP="
where g++.exe >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    for /f "delims=" %%i in ('where g++.exe') do if not defined GPP set "GPP=%%i"
)
if not defined GPP if exist "C:\msys64\ucrt64\bin\g++.exe" set "GPP=C:\msys64\ucrt64\bin\g++.exe"
if not defined GPP if exist "C:\msys64\mingw64\bin\g++.exe" set "GPP=C:\msys64\mingw64\bin\g++.exe"

if not defined GPP (
    echo [ERROR] g++ C++20 compiler not found. Install MSYS2 ucrt64 mingw-w64-ucrt-x86_64-gcc.
    exit /b 1
)

for %%d in ("%GPP%") do set "PATH=%%~dpd;%PATH%"
if not exist "bin" mkdir "bin"

echo [Basalt] Compiling standalone AVX-512 VNNI engine -> bin\strata-basalt.exe ...
"%GPP%" -O3 -march=native -std=c++20 -static "basalt_cpu\basalt_server.cpp" -o "bin\strata-basalt.exe" -lws2_32
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Build failed!
    exit /b 1
)
echo [Basalt] Build OK: bin\strata-basalt.exe
