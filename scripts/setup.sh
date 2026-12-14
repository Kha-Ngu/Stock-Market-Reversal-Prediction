#!/usr/bin/env bash
# Run from anywhere: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=""
for candidate in python3.12 python3.11 python3.13 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; assert sys.version_info[:2] in ((3,11),(3,12),(3,13))' >/dev/null 2>&1; then
      PYTHON="$candidate"; break
    fi
  fi
done
if [[ -z "$PYTHON" ]]; then
  echo 'ERROR: Install Python 3.11, 3.12, or 3.13, then rerun this script.' >&2
  exit 1
fi
echo "Using $($PYTHON --version)"
if [[ -x .venv/bin/python ]]; then
  if ! .venv/bin/python -c 'import sys;assert sys.version_info[:2] in ((3,11),(3,12),(3,13))' >/dev/null 2>&1; then
    echo 'ERROR: Existing .venv has the wrong Python version. Rename/remove .venv only, then rerun setup.' >&2
    exit 1
  fi
fi
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import numpy,pandas,sklearn,matplotlib; print("Setup OK: core imports succeeded")'
echo 'Environment installed. Next: .venv/bin/python run.py verify --full'
