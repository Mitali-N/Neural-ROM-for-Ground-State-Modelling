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
  step16) "$PROJECT_PYTHON" outputs/phase5_step16_objective_check.py ;;
  step17) "$PROJECT_PYTHON" outputs/phase5_step17_validate_optimizer.py ;;
  step18) "$PROJECT_PYTHON" outputs/phase5_step18_freeze_predict.py ;;
  analyze) "$PROJECT_PYTHON" outputs/phase6_steps19_22_analyze.py ;;
  plots) "$PROJECT_PYTHON" outputs/phase6_step21_make_plots.py ;;
  audit) "$PROJECT_PYTHON" outputs/phase5_6_audit.py ;;
  *) echo "Usage: bash outputs/run_phase5_6.sh {step16|step17|step18|analyze|plots|audit}" >&2; exit 2 ;;
esac
