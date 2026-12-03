# Training-density comparison

These are nested sets with identical endpoint coverage and fixed validation/test data. They measure sample density, not the benefit of training on new exterior geometries. The original test benchmark has already been examined, so this is an exploratory comparison. Checkpoint selection uses validation only; all sample sizes are reported. The architecture and maximum-update budget stay fixed, so a plateau cannot distinguish representation, optimizer and data limitations. Seed ranges describe initialization variability, not uncertainty across random dataset draws.

- interpolation: latent r=2 errors for N=32,64,128 are 0.0008165674, 0.0009308408, 0.0007727211 mHa; N=128/N=32 ratio is 0.946.
- near_square: latent r=2 errors for N=32,64,128 are 6.443031, 6.597766, 6.283116 mHa; N=128/N=32 ratio is 0.975.
- stretched: latent r=2 errors for N=32,64,128 are 0.428225, 0.4387218, 0.3780591 mHa; N=128/N=32 ratio is 0.883.

## Step 1 — Define geometry and split

Nested q training sets over [1.30,1.45] and [1.55,1.70]; validation/test identical to extrapolation_v1. New points use deterministic farthest-point refinement with >=0.001 q separation from reserved points. Fixed range and endpoints; only density grows.

Read `design.json` and `geometry_split.csv` for every coordinate and subset membership. The labels run counterclockwise around a centered xy-plane rectangle. The electronic model remains H₄/STO-3G, all four electrons and four spatial orbitals, Nα=Nβ=2, no spatial symmetry restriction; labeled symmetric Löwdin AOs and real 36-component determinant coefficients.

**Manual check:** verify no reserved geometry belongs to a training set, inspect sample counts and plot the two side lengths. For density, confirm the N=32 set is contained in N=64, which is contained in N=128. The exterior region called `stretched` in the density CSV is the earlier fixed-area elongated region; only the 2D study stretches both dimensions.

## Step 2 — Prepare references and fit models

All networks are trained from fresh weights for each count and seed. Autoencoders use 36–16–r–16–36, r=2,4,8; direct networks use 1–16–36. Tanh hidden activations, linear bottleneck/output, final L2 normalization. Training loss is half the mean squared coefficient-vector distance plus (1e-7/2) times summed squared weights; bias is unpenalized. Full-batch Adam uses lr=0.003, β=(0.9,0.999), ε=1e-8, no scheduler, at most 10,000 AE / 8,000 direct updates. Validate every 50 updates; patience 30 checks with minimum improvement 1e-10. Restore the selected validation checkpoint. Seeds are 11,23,37. Initialization is Gaussian with standard deviation √(2/(fan_in+fan_out)), zero biases.

Training states are sign aligned along a geometry-distance spanning tree fitted separately to each training subset. Validation signs are aligned only to training states. Geometry means/stds and uncentered SVD bases are training-only. No test FCI vector is encoded for prediction. The same fixed architecture and stopping policy apply to every training size; actual epochs and training seconds are in `training_runs.csv`.

**Manual check:** inspect `preprocessing_checks.csv` for gauge edge overlaps and `training_history.csv` for validation convergence. Nearly orthogonal adjacent states or model underfitting would require further study. A greater N does not guarantee improvement under the same fixed capacity and optimizer budget.

## Step 3 — Freeze and predict

`frozen.json` records source, input, preprocessing and model hashes before predictions. For 1D, initialization interpolates training codes within range and uses the nearest endpoint outside. For 2D, it averages the four nearest training codes with inverse-square standardized geometry-distance weights inside the training box and uses the nearest code outside. The decoder remains fixed while L-BFGS-B minimizes the new H expectation: one start, maxiter=200, gtol=1e-9, ftol=1e-12, analytic gradient, no latent bounds or test-to-test warm starts. Initialization is a deliberate conservative baseline; future studies can compare triangulation or geometry-to-latent networks.

Linear baselines diagonalize U_rᵀHU_r at r=2,4,8. Direct prediction maps standardized coordinates to a normalized state without energy minimization. This comparison matches nominal reduced coordinate count between linear and latent methods, not effective expressiveness or wall time. The direct baseline has no latent dimension.

**Manual check:** compare `prediction_receipt.json` with `reference_receipt.json`: new reference generation follows saved predictions. The density benchmark's labels were known in the previous experiment, but are never read by this training/prediction code. Do not describe it as a new untouched test benchmark.

## Step 4 — Compare results

Each mean is over a region for one seed; the table reports the median of those means and the full seed range. Worst fidelity is the minimum over the region and all seeds. Linear baselines are deterministic. Do not average all regions together; their sizes and difficulty differ.

| Training N | Region | Method | r | Median seed MAE (mHa) | Seed MAE range (mHa) | Worst fidelity |
| ---: | --- | --- | ---: | ---: | --- | ---: |
| 32 | interpolation | latent | 2 | 0.00081656741 | 0.0007335229–0.001037378 | 0.999995965 |
| 32 | interpolation | linear | 2 | 0.00080661614 | 0.0008066161–0.0008066161 | 0.999995797 |
| 32 | interpolation | direct | — | 0.00027516872 | 0.0001779183–0.0003659165 | 0.999999506 |
| 32 | near_square | latent | 2 | 6.4430309 | 6.10995–6.660547 | 0.871379495 |
| 32 | near_square | linear | 2 | 6.6446806 | 6.644681–6.644681 | 0.873878189 |
| 32 | near_square | direct | — | 3.1767845 | 2.009473–5.416016 | 0.873184795 |
| 32 | stretched | latent | 2 | 0.42822501 | 0.3759797–0.4357906 | 0.999289907 |
| 32 | stretched | linear | 2 | 0.43590208 | 0.4359021–0.4359021 | 0.999292390 |
| 32 | stretched | direct | — | 5.111038 | 4.024264–5.713894 | 0.985286255 |
| 64 | interpolation | latent | 2 | 0.00093084078 | 0.0007193674–0.001400673 | 0.999996409 |
| 64 | interpolation | linear | 2 | 0.0007656716 | 0.0007656716–0.0007656716 | 0.999996003 |
| 64 | interpolation | direct | — | 0.00022733774 | 0.0001643064–0.0002476143 | 0.999999460 |
| 64 | near_square | latent | 2 | 6.5977664 | 6.263744–6.722548 | 0.869557387 |
| 64 | near_square | linear | 2 | 6.6689554 | 6.668955–6.668955 | 0.873423967 |
| 64 | near_square | direct | — | 3.1000363 | 1.888235–6.073625 | 0.857634378 |
| 64 | stretched | latent | 2 | 0.43872175 | 0.3869483–0.4435687 | 0.999287223 |
| 64 | stretched | linear | 2 | 0.43279549 | 0.4327955–0.4327955 | 0.999296821 |
| 64 | stretched | direct | — | 5.0560327 | 2.683587–5.699115 | 0.985277705 |
| 128 | interpolation | latent | 2 | 0.00077272111 | 0.0006303844–0.0009191734 | 0.999996540 |
| 128 | interpolation | linear | 2 | 0.00070520735 | 0.0007052074–0.0007052074 | 0.999996401 |
| 128 | interpolation | direct | — | 0.00014578393 | 9.825584e-05–0.0002928142 | 0.999999535 |
| 128 | near_square | latent | 2 | 6.2831158 | 6.129376–6.729843 | 0.871011413 |
| 128 | near_square | linear | 2 | 6.7089805 | 6.70898–6.70898 | 0.872698309 |
| 128 | near_square | direct | — | 3.0063208 | 1.782018–6.205323 | 0.855787611 |
| 128 | stretched | latent | 2 | 0.37805906 | 0.3775688–0.4357124 | 0.999291999 |
| 128 | stretched | linear | 2 | 0.42887153 | 0.4288715–0.4288715 | 0.999302545 |
| 128 | stretched | direct | — | 4.4076075 | 2.714616–7.268898 | 0.982109606 |

![Learning curves](learning_curves.png)

![Dimension sensitivity](dimension_comparison.png)

All dimensions are in `summary_by_region.csv`; all seeds in `summary_by_seed.csv`; all geometries in `per_geometry.csv`. Initial decoded states are scored too, allowing an ablation of the online variational refinement. Log figures floor numerical zeros only for display. In the 2D accuracy map, all methods share the same color scale.

## Step 5 — Numerical checks and limitations

There are 4 unsuccessful latent optimizer terminations, retained in the summaries; inspect `inference.csv` for flags/messages/gradients and `optimization_traces.csv` for traces. Success does not establish a global latent minimum. The smallest test excitation gap is 25.99566 mHa. Ground-eigenspace fidelity uses a 1e-8 Ha tolerance and is saved alongside single-state fidelity. Maximum independent FCI state residual is 7.067e-15 Ha. FCI eigenvalues are checked against explicit-H diagonalization; trial energies obey the variational bound within 1e-8 Ha.

This remains a small fixed-basis problem. The coefficient and explicit-H representation scales poorly to larger molecules; no scalable speedup is established. Models are not constrained to total spin zero beyond fixed M_S=0. The real coefficient sign convention is a representation choice across geometries, not a claim that moving orbital functions are identical. More data, wider geometry coverage, larger neural capacity and different optimizer budgets are distinct interventions.

## Step 6 — Runtime and manual commands

`environment.json` records NumPy/PySCF/SciPy/Python and CPU environment. `training_runs.csv` records one-time training; `preprocessing_checks.csv` records SVD time. Inference timing includes initialization and solve/state construction but excludes disk I/O and H building. `test_inputs.npz` records integral plus explicit-H construction seconds per geometry (inherited for density). Direct prediction needs H only for scoring. The fixed number of full-batch updates does not imply fixed total compute across N.

```bash
bash outputs/generalization_extension_v1/run_studies.sh density audit
bash outputs/generalization_extension_v1/run_studies.sh density score
bash outputs/generalization_extension_v1/run_studies.sh density plots
bash outputs/generalization_extension_v1/run_studies.sh density report
```

Use `density all` only in a fresh study version: prepare → train/freeze → predict → score → plots → report → audit. Existing designs and predictions have one-shot guards. Review commands reuse saved predictions. Any retuning after these results must be a new explicitly exploratory study.
