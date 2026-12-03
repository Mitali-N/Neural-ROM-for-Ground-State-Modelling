#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/work/matplotlib" PYTHONPYCACHEPREFIX="$PWD/work/pycache"
exec work/phase1_venv/bin/python outputs/hybrid_latent_v1/run.py "${1:-audit}"
