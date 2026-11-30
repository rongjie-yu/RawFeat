#!/usr/bin/env bash
# Read-only unit tests and preflight check; no optimizer updates.
set -euo pipefail
cd "$(dirname "$0")/.."
RAWFEAT_PY="${RAWFEAT_PYTHON:-$(command -v python3)}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$RAWFEAT_PY" -m pytest -q tests
"$RAWFEAT_PY" -m rawfeat.cli preflight --config "${RAWFEAT_CONFIG:-configs/formal.yaml}"
