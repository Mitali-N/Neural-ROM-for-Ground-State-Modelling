#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p work/matplotlib work/pycache
export MPLCONFIGDIR="$PROJECT_DIR/work/matplotlib"
export PYTHONPYCACHEPREFIX="$PROJECT_DIR/work/pycache"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" == "pilot" ]]; then
  "$PROJECT_DIR/work/phase1_venv/bin/python" outputs/larger_systems_v1/study.py "$@"
else
  "$PROJECT_DIR/work/phase1_venv/bin/python" outputs/larger_systems_v1/pipeline.py "$@"
fi
