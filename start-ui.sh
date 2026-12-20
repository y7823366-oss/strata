#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v python3 >/dev/null 2>&1; then
  PY="python3"
elif command -v python >/dev/null 2>&1; then
  PY="python"
else
  echo "[ERROR] Python 3 not found. Please install Python 3.10+."
  exit 1
fi

if ! "$PY" -c "import rich" >/dev/null 2>&1; then
  echo "[SETUP] Installing 'rich' for the Terminal UI..."
  "$PY" -m pip install --quiet rich
fi

exec "$PY" "$ROOT/strata-ui.py" "$@"
