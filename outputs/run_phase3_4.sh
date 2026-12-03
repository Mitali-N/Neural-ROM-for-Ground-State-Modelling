#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p work/matplotlib work/pycache
export MPLCONFIGDIR="$PROJECT_DIR/work/matplotlib"
export PYTHONPYCACHEPREFIX="$PROJECT_DIR/work/pycache"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
PROJECT_PYTHON="$PROJECT_DIR/work/phase1_venv/bin/python"

case "${1:-}" in
  step10) "$PROJECT_PYTHON" outputs/phase3_step10_trivial_baselines.py ;;
  step11) "$PROJECT_PYTHON" outputs/phase3_step11_linear_solver.py ;;
  step12) "$PROJECT_PYTHON" outputs/phase3_step12_direct_predictor.py ;;
  step13) "$PROJECT_PYTHON" outputs/phase4_step13_train_autoencoders.py ;;
  step14) "$PROJECT_PYTHON" outputs/phase4_step14_manifold_diagnostic.py ;;
  step15) "$PROJECT_PYTHON" outputs/phase4_step15_latent_initialization.py ;;
  audit) "$PROJECT_PYTHON" outputs/phase3_4_audit.py ;;
  all)
    "$PROJECT_PYTHON" outputs/phase3_step10_trivial_baselines.py
    "$PROJECT_PYTHON" outputs/phase3_step11_linear_solver.py
    "$PROJECT_PYTHON" outputs/phase3_step12_direct_predictor.py
    "$PROJECT_PYTHON" outputs/phase4_step13_train_autoencoders.py
    "$PROJECT_PYTHON" outputs/phase4_step14_manifold_diagnostic.py
    "$PROJECT_PYTHON" outputs/phase4_step15_latent_initialization.py
    "$PROJECT_PYTHON" outputs/phase3_4_audit.py
    ;;
  *) echo "Usage: bash outputs/run_phase3_4.sh {step10|step11|step12|step13|step14|step15|audit|all}" >&2; exit 2 ;;
esac
