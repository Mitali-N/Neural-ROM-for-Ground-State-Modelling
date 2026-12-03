#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p work/matplotlib work/pycache
export MPLCONFIGDIR="$PROJECT_DIR/work/matplotlib"
export PYTHONPYCACHEPREFIX="$PROJECT_DIR/work/pycache"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
"$PROJECT_DIR/work/phase1_venv/bin/python" outputs/generalization_extension_v1/studies.py "${1:-density}" "${2:-audit}"
