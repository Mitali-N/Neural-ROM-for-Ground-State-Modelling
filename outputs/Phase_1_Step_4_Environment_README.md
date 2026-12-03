# Phase 1 Step 4: Reproducible Reference Environment

The reference-calculation environment is set up and checked on this Mac. The experiment choices live in [h4_experiment_config.json](h4_experiment_config.json), and the exact installed Python package versions are in [requirements_reference.txt](requirements_reference.txt). The environment currently supports geometry generation, the fixed split, the nine-point FCI pilot, and an independent consistency check. The full 71-state reference dataset and neural training commands will be added in later steps.

## Set up the environment on this Mac

Open Terminal in the project directory and run:

```bash
cd /Users/mitali/Documents/Codex/2026-11-16/okay-i-m-gonna-need-some
UV_CACHE_DIR=work/uv_cache /Users/mitali/.local/bin/uv venv work/phase1_venv --python /usr/bin/python3
UV_CACHE_DIR=work/uv_cache /Users/mitali/.local/bin/uv pip sync outputs/requirements_reference.txt --python work/phase1_venv/bin/python
```

These commands use the local Python 3.9.6 interpreter and install packages only in `work/phase1_venv`. PySCF 2.15.0, NumPy 2.0.2, SciPy 1.13.1, and Matplotlib 3.9.4 are among the pinned versions. The reference run is CPU-only. Versions and timing hardware should be recorded again if the experiment moves to another machine.

## Generate and inspect the pilot data

```bash
bash outputs/run_phase1.sh generate-pilot
bash outputs/run_phase1.sh check
```

The first command writes the labeled-geometry plot, the 71-row split CSV and plot, and the nine-point FCI pilot CSV and plot in `outputs/`. The second command checks all 18 installed package versions, every split row, atom labels and constant area, pilot gap and spin values, and a fresh FCI energy at \(q=1.40\). It should end with **`Reference environment check passed`**.

The pilot calculation uses two FCI roots in the \((N_\alpha,N_\beta)=(2,2)\) sector. It builds one- and two-electron integrals in the labeled atomic-orbital basis, applies symmetric orthogonalization, and includes nuclear repulsion in the reported total energies. The calculation does not yet save the complete 71-geometry wavefunction dataset.

## Files that define this step

| File | Purpose |
| --- | --- |
| [h4_experiment_config.json](h4_experiment_config.json) | Single source for geometry, basis, electron counts, split blocks, dimensions, and seeds |
| [requirements_reference.txt](requirements_reference.txt) | Exact package versions from the working reference environment |
| [run_phase1.sh](run_phase1.sh) | Short commands for pilot generation and checks |
| [phase1_step4_check.py](phase1_step4_check.py) | Reproducible environment and data consistency check |
| [Phase 1 Step 3 Experimental Specification](Phase_1_Step_3_Experimental_Specification.md) | Scientific protocol and interpretation of the pilot |

## Your manual check

1. Run the two commands above. Save the final lines or any error message.
2. Open [the pilot plot](Phase_1_Step_3_FCI_Pilot.png) and [the split plot](Phase_1_Step_3_Geometry_Split.png). Confirm the data they show match the Step 3 specification.
3. Open the config file and locate the basis, electron counts, area, geometry range, test blocks, dimensions, and seeds. Those are the settings we will use for the next steps.

**Caveat:** This lock file reproduces the environment on the current macOS ARM64 setup. Another operating system or Python version may need a separately resolved lock file. Phase 3 and 4 neural models were subsequently implemented in NumPy using this same environment; no additional framework dependency was needed.

**Step status:** Completed and checked locally. Your terminal run is the remaining manual check.
