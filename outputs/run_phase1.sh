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
if [[ ! -x "$PROJECT_PYTHON" ]]; then
  echo "Missing project environment: $PROJECT_PYTHON" >&2
  echo "Follow the setup instructions in outputs/Phase_1_Step_4_Environment_README.md" >&2
  exit 1
fi

case "${1:-}" in
  generate-pilot)
    "$PROJECT_PYTHON" outputs/phase1_step2_geometry.py
    "$PROJECT_PYTHON" outputs/phase1_step3_split.py --plot
    "$PROJECT_PYTHON" outputs/phase1_step3_fci_pilot.py
    ;;
  check)
    "$PROJECT_PYTHON" outputs/phase1_step4_check.py
    ;;
  single-reference)
    "$PROJECT_PYTHON" outputs/phase2_step5_single_reference.py
    ;;
  energy-check)
    "$PROJECT_PYTHON" outputs/phase2_step6_energy_check.py
    ;;
  align-states)
    "$PROJECT_PYTHON" outputs/phase2_step7_align_states.py
    ;;
  generate-dataset)
    "$PROJECT_PYTHON" outputs/phase2_step8_generate_dataset.py
    ;;
  verify-dataset)
    "$PROJECT_PYTHON" outputs/phase2_step8_verify_dataset.py
    ;;
  prepare-splits)
    "$PROJECT_PYTHON" outputs/phase2_step9_prepare_splits.py
    ;;
  *)
    echo "Usage: bash outputs/run_phase1.sh {generate-pilot|check|single-reference|energy-check|align-states|generate-dataset|verify-dataset|prepare-splits}" >&2
    exit 2
    ;;
esac
