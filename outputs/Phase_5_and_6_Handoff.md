# H₄ ground-state project: Phases 5 and 6 handoff

Phases 5 and 6 are complete. Run commands from the project directory using the existing virtual environment. The held-out prediction step is deliberately **one-shot** and already ran; use the audit command to inspect it. The reports below are written for your manual review and explain each step's statement, evidence, check, and caveat.

## Main result

At the primary **two-coordinate** comparison, the median across three seeds of the 18-geometry mean absolute energy error is **0.000235 mHa** for latent energy optimization, **0.003801 mHa** for direct neural prediction, and **0.036386 mHa** for the linear r=2 solver. The latent method's worst fidelity across the three seeds is **0.999999633**. Thus the specific r=2 accuracy hypothesis is supported on this held-out rectangle split. The **linear r=4 solver reaches 0.000001086 mHa** and r=8 reaches numerical precision, so nonlinear compression is not generally superior for this geometry family. Latent r=2 is slower than linear r=2 at inference, and the dataset and model preparation costs must be counted.

These figures come from [the per-seed test summary](Phase_6_Step_19_Test_Summary.csv). Read [the per-geometry table](Phase_6_Step_19_Test_Per_Geometry.csv) for the exact q values and any localized failures.

## Step-by-step manual walkthrough

| Step | Statement and generated result | Your check | Caveat to address |
| --- | --- | --- | --- |
| 16 | [Normalized latent objective](Phase_5_Step_16_Objective_Report.md), [gradient audit](Phase_5_Step_16_Objective_Audit.csv), and `h4_latent_energy.py` implement the variational energy and analytic derivative. | Run `bash outputs/run_phase5_6.sh step16`; compare finite-difference derivatives and independent state scores. | A gradient check does not establish global optimization. Decoder norm is guarded. |
| 17 | [Optimizer report](Phase_5_Step_17_Optimizer_Report.md), [settings](Phase_5_Step_17_Selected_Optimizer.json), [validation diagnostics](Phase_5_Step_17_Validation.csv), and [traces](Phase_5_Step_17_Traces.csv) select one interpolated start with L-BFGS-B. | Run `bash outputs/run_phase5_6.sh step17`; inspect q=1.36, 1.40, 1.44 traces and the failed-attempt column. | Local minima remain possible. Three starts did not materially improve validation accuracy. |
| 18 | [Frozen protocol](Phase_5_Step_18_Frozen_Protocol.json), [inference log](Phase_5_Step_18_Test_Inference.csv), and [saved predictions](Phase_5_Step_18_Test_Predictions.npz) capture the first held-out run. | Read the protocol and run `bash outputs/run_phase5_6.sh audit`; inspect the test-input NPZ keys. | Test FCI labels were first opened in Step 19. The freeze file records a shape-only execution repair before predictions were saved. Do not reselect models from the test scores. |
| 19 | [Accuracy report](Phase_6_Step_19_Accuracy_Report.md) and both test CSVs calculate variational error, block-relative error, and fidelity at all 18 q values. | Check a saved state against its Hamiltonian, verify all 270 variational gaps are nonnegative and fidelities are in [0,1]. | Fidelity is basis dependent and may be unstable near degeneracy; the first-excitation gap is recorded per q. |
| 20 | [Cost report](Phase_6_Step_20_Cost_Report.md) and [cost CSV](Phase_6_Step_20_Cost_Summary.csv) separate FCI data generation, SVD/neural training, H construction, and inference. | Compare the timing columns and decide whether you are comparing state generation or an energy-scored workflow. | On H₄, tiny submillisecond timings are noisy; no large-system speedup follows. |
| 21 | [Plot report](Phase_6_Step_21_Plots_Report.md), [main curves](Phase_6_Step_21_Main_Curves.png), and [dimension/cost figure](Phase_6_Step_21_Dimension_and_Cost.png) show held-out regions and train-q markers. | Open both PNGs; check axes, units, gap between test blocks, and the log error axis. | Seed medians can conceal an outlier; use the per-geometry CSV. |
| 22 | [Robustness report](Phase_6_Step_22_Robustness_Report.md) examines all three seeds, r=2/4/8, and the largest individual errors. | Check whether the r=2 conclusion persists across seeds, then inspect q≈1.19–1.21. | This path is easy for r≥4 linear reduction. Any harder geometry family is a separate, explicitly exploratory study. |

## Commands

```bash
cd /Users/mitali/Documents/Codex/2026-11-16/okay-i-m-gonna-need-some
bash outputs/run_phase5_6.sh audit
bash outputs/run_phase5_6.sh step16
bash outputs/run_phase5_6.sh step17
```

To regenerate scored tables and both final figures from the frozen predictions, run:

```bash
bash outputs/run_phase5_6.sh analyze
bash outputs/run_phase5_6.sh plots
bash outputs/run_phase5_6.sh audit
```

The `step18` command intentionally refuses a second held-out inference run after its prediction archive exists. The audit validates the 20 hashed frozen inputs, prediction shapes and norms, scored rows, and sampled optimizer traces. Repeating Step 17 may slightly change recorded wall-clock times, but should reproduce energies.

## Interpretation to carry into Phase 7

The evidence supports a **dimension-constrained accuracy benefit** for the learned nonlinear manifold at r=2 on this split, with high state fidelity. It does **not** show a universal advantage over linear reduction: by r=4 the linear method is effectively exact, and its per-geometry solve is faster. The direct network is also inexpensive for state-only inference. Report the test result as one fixed-family, fixed-basis experiment, not a claim about larger molecular systems. A next scientific extension would be a separately labeled near-square or bond-stretching family, after the present result is written up.
