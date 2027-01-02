#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CXX_BIN="${CXX:-g++}"
if ! command -v "$CXX_BIN" >/dev/null 2>&1; then
    echo "[ERROR] C++20 compiler ($CXX_BIN) not found." >&2
    exit 1
fi

mkdir -p bin
echo "[Basalt] Compiling standalone AVX-512 VNNI engine -> bin/strata-basalt ..."
"$CXX_BIN" -O3 -march=native -std=c++20 -pthread basalt_cpu/basalt_server.cpp -o bin/strata-basalt
echo "[Basalt] Build OK: bin/strata-basalt"
