# Phase 5 Step 17: Validation optimizer

SciPy L-BFGS-B uses the analytic derivative, 200 maximum iterations, gradient tolerance $10^{-9}$, and relative function tolerance $10^{-12}$. We compared the interpolated training-code start with a fixed three-start policy (original and ±0.05 in latent coordinate 1). Within each policy the lowest molecular energy wins; FCI coefficients are never used to pick a start.

| Start policy | Primary r=2 validation mean error (mHa) | Median solve time (ms) |
| --- | ---: | ---: |
| Single | 0.000127773 | 0.290 |
| Three | 0.000127773 | 1.030 |

Selected: **single** by the [predeclared rule in the settings](Phase_5_Step_17_Selected_Optimizer.json). Across selected validation solves, 0 optimizer attempts reported unsuccessful termination; maximum energy spread among fixed starts was 0 mHa. Full [per-geometry diagnostics](Phase_5_Step_17_Validation.csv) and [iteration traces](Phase_5_Step_17_Traces.csv) are saved.

## Your manual check

Run `bash outputs/run_phase5_6.sh step17`. Inspect the traces for q=1.36, 1.40, and 1.44: energy should fall or stay flat. Check whether a failed termination still gives a variationally valid state. Repeating this command should reproduce energies to numerical precision.

**Caveat:** L-BFGS-B success is a convergence diagnostic, not proof of the global minimum. Start sensitivity is recorded even if small. Test references remain sealed.
