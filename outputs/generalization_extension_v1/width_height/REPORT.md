# Independent width–height family

Width and height vary independently; area is no longer fixed. Training uses 112 points from an 11×11 moderate grid, with a central 3×3 validation block (9 points). Tests use 64 interior cell centers, 10 near-square points and 25 geometries with both sides stretched. All rectangles have width >= height, avoiding duplicate geometries related by a 90-degree rotation. Near-square tests lie outside the width support; stretched tests lie outside both coordinate ranges. This is a new 2D modeling task; its numerical errors are not directly comparable with 1D as an isolated effect of more training data.


## Step 1 — Define geometry and split

Independent width [1.30,1.80] and height [0.80,1.30] Angstrom grid, step 0.05. Central 3x3 block reserved for validation. Test: 8x8 interior cell centers; 10 canonical near-square points outside width range; 5x5 both-axes-stretched points. All widths >= heights, so no rotated width/height duplicates.

Read `design.json` and `geometry_split.csv` for every coordinate and subset membership. The labels run counterclockwise around a centered xy-plane rectangle. The electronic model remains H₄/STO-3G, all four electrons and four spatial orbitals, Nα=Nβ=2, no spatial symmetry restriction; labeled symmetric Löwdin AOs and real 36-component determinant coefficients.

**Manual check:** verify no reserved geometry belongs to a training set, inspect sample counts and plot the two side lengths. For density, confirm the N=32 set is contained in N=64, which is contained in N=128. The exterior region called `stretched` in the density CSV is the earlier fixed-area elongated region; only the 2D study stretches both dimensions.

## Step 2 — Prepare references and fit models

All networks are trained from fresh weights for each count and seed. Autoencoders use 36–16–r–16–36, r=2,4,8; direct networks use 2–16–36. Tanh hidden activations, linear bottleneck/output, final L2 normalization. Training loss is half the mean squared coefficient-vector distance plus (1e-7/2) times summed squared weights; bias is unpenalized. Full-batch Adam uses lr=0.003, β=(0.9,0.999), ε=1e-8, no scheduler, at most 10,000 AE / 8,000 direct updates. Validate every 50 updates; patience 30 checks with minimum improvement 1e-10. Restore the selected validation checkpoint. Seeds are 11,23,37. Initialization is Gaussian with standard deviation √(2/(fan_in+fan_out)), zero biases.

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
| 112 | interpolation | latent | 2 | 0.039838464 | 0.03560844–0.04423406 | 0.999872854 |
| 112 | interpolation | linear | 2 | 0.65809756 | 0.6580976–0.6580976 | 0.994902110 |
| 112 | interpolation | direct | — | 0.0096238839 | 0.004819244–0.01040565 | 0.999962230 |
| 112 | near_square | latent | 2 | 0.81315069 | 0.6992078–0.8496499 | 0.997501447 |
| 112 | near_square | linear | 2 | 11.54783 | 11.54783–11.54783 | 0.897236522 |
| 112 | near_square | direct | — | 0.78368897 | 0.4999438–1.065462 | 0.986488081 |
| 112 | stretched | latent | 2 | 3.4717178 | 3.4216–3.554816 | 0.954359991 |
| 112 | stretched | linear | 2 | 23.798035 | 23.79804–23.79804 | 0.903785359 |
| 112 | stretched | direct | — | 4.9747944 | 4.245664–5.075464 | 0.966328308 |

![Geometry split](geometry_split.png)

![Accuracy map](accuracy_map.png)

![Dimension sensitivity](dimension_comparison.png)

All dimensions are in `summary_by_region.csv`; all seeds in `summary_by_seed.csv`; all geometries in `per_geometry.csv`. Initial decoded states are scored too, allowing an ablation of the online variational refinement. Log figures floor numerical zeros only for display. In the 2D accuracy map, all methods share the same color scale.

## Step 5 — Numerical checks and limitations

There are 1 unsuccessful latent optimizer terminations, retained in the summaries; inspect `inference.csv` for flags/messages/gradients and `optimization_traces.csv` for traces. Success does not establish a global latent minimum. The smallest test excitation gap is 20.77991 mHa. Ground-eigenspace fidelity uses a 1e-8 Ha tolerance and is saved alongside single-state fidelity. Maximum independent FCI state residual is 5.969e-15 Ha. FCI eigenvalues are checked against explicit-H diagonalization; trial energies obey the variational bound within 1e-8 Ha.

This remains a small fixed-basis problem. The coefficient and explicit-H representation scales poorly to larger molecules; no scalable speedup is established. Models are not constrained to total spin zero beyond fixed M_S=0. The real coefficient sign convention is a representation choice across geometries, not a claim that moving orbital functions are identical. More data, wider geometry coverage, larger neural capacity and different optimizer budgets are distinct interventions.

## Step 6 — Runtime and manual commands

`environment.json` records NumPy/PySCF/SciPy/Python and CPU environment. `training_runs.csv` records one-time training; `preprocessing_checks.csv` records SVD time. Inference timing includes initialization and solve/state construction but excludes disk I/O and H building. `test_inputs.npz` records integral plus explicit-H construction seconds per geometry (inherited for density). Direct prediction needs H only for scoring. The fixed number of full-batch updates does not imply fixed total compute across N.

```bash
bash outputs/generalization_extension_v1/run_studies.sh width_height audit
bash outputs/generalization_extension_v1/run_studies.sh width_height score
bash outputs/generalization_extension_v1/run_studies.sh width_height plots
bash outputs/generalization_extension_v1/run_studies.sh width_height report
```

Use `width_height all` only in a fresh study version: prepare → train/freeze → predict → score → plots → report → audit. Existing designs and predictions have one-shot guards. Review commands reuse saved predictions. Any retuning after these results must be a new explicitly exploratory study.
