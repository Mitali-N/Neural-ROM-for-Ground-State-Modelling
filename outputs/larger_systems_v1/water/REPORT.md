# water: larger active-space benchmark

## 1. Setup and sampling

All **10 electrons and 7 spatial STO-3G orbitals** are active, giving **441 determinants** at Nα=Nβ. There is no frozen core (including water), virtual truncation, point-group block or explicit total-spin projection. AO labels, fixed global axes, symmetric Löwdin orthogonalization and alpha-major/beta-minor CI ordering define the real coefficient representation.

Parameter: **equal O-H bond length (Angstrom); fixed H-O-H angle 104.5 degrees**. There are 28 training geometries in [0.8,1.2] Å, five reserved interior validation points, and 22 test points (eight off-grid interpolation, five compressed, nine stretched). Exact values are in `geometry_split.csv` and `design.json`. H₄ and H₆ chains use identical spacings and model settings; water is a different chemical task.

**Manual check:** confirm the binomial determinant count, inspect the labeled coordinates and verify exterior test points are outside training/validation. These are full finite-basis active spaces, not CASSCF-optimized or frozen-core CAS calculations.

## 2. Pilot and FCI verification

The initial forced-Davidson pilot matched energies but failed a strict residual check; tighter iterative tolerance stagnated. Before training we selected full-space PySCF diagonalization for D≤500, preserving the 1e-8 Ha residual threshold. `../pilot.json` records successful timings and random-vector checks against integral-based H contractions. The H₄ control also matches the earlier explicit fermionic-operator construction. Matrix assembly uses PySCF full-sector `pspace`, adding nuclear repulsion once; constructing test H does not generate test FCI labels.

Reference eigenvalues are cross-checked with SciPy, norms and residuals. These checks share PySCF integrals and some library routines and do not measure basis-set error. Maximum test residual: 1.399e-13 Ha; minimum gap: 47.6634 mHa.

## 3. Offline and online models

Fresh AE architecture D–32–r–32–D, r=2,4,8, tanh hidden activations, linear bottleneck/output, final L2 normalization. Direct baseline: 1–32–D. Seeds 11,23,37. The common width 32 applies to the new H₄ control too and differs from the original rectangle study's width 16.

Full-batch Adam uses 28 examples, lr 0.003, β=(0.9,0.999), ε=1e-8, no scheduler; L2 weight penalty 1e-7 excluding biases. Loss: half the mean squared normalized coefficient distance plus weight penalty, without energy supervision. Maximum updates: 10,000 AE / 8,000 direct. Validate every 50 updates; patience 30 checks, minimum improvement 1e-10; restore the selected validation checkpoint. Gaussian weight std √(2/(fan_in+fan_out)), zero biases. `training_runs.csv` gives actual steps, parameter counts and times.

Gauge alignment, standardization and uncentered SVD use training states only. Latent starts interpolate training encodings inside range and use an endpoint encoding outside. Single-start L-BFGS-B: maxiter=200, gtol=1e-9, ftol=1e-12; analytic gradient; no bounds or test warm starts. Linear baselines solve U_rᵀHU_r; direct prediction uses standardized geometry. All models and source hashes are frozen before inference. **Test FCI states are generated only after predictions are saved.**

**Manual check:** read `frozen.json`, `prediction_receipt.json`, `reference_receipt.json` and the training curves CSV. The encoder never receives a test FCI state for prediction.

## 4. Results and robustness

Means are calculated within a region for each seed, then summarized by their median. Worst fidelity is over all geometries and seeds. All failures remain included.

| Region | Method | r | Median seed MAE (mHa) | Seed MAE range | Worst fidelity |
| --- | --- | ---: | ---: | --- | ---: |
| interpolation | latent | 2 | 0.004489114 | 0.0025621–0.0053569 | 0.999996830 |
| interpolation | linear | 2 | 0.2148099 | 0.21481–0.21481 | 0.999730300 |
| interpolation | direct | — | 0.004225497 | 0.0017368–0.0088862 | 0.999997769 |
| interpolation | latent | 4 | 0.002607446 | 0.0023922–0.0027401 | 0.999996768 |
| interpolation | linear | 4 | 1.84536e-05 | 1.8454e-05–1.8454e-05 | 0.999999982 |
| interpolation | latent | 8 | 0.002555527 | 0.0023445–0.0038308 | 0.999997023 |
| interpolation | linear | 8 | 3.197442e-11 | 3.1974e-11–3.1974e-11 | 1.000000000 |
| compressed | latent | 2 | 0.4924252 | 0.45451–0.49554 | 0.999731262 |
| compressed | linear | 2 | 6.94453 | 6.9445–6.9445 | 0.996043127 |
| compressed | direct | — | 0.3579112 | 0.27549–0.38087 | 0.999795133 |
| compressed | latent | 4 | 0.465757 | 0.44572–0.48885 | 0.999728220 |
| compressed | linear | 4 | 0.01872467 | 0.018725–0.018725 | 0.999987251 |
| compressed | latent | 8 | 0.4877725 | 0.44114–0.64111 | 0.999731994 |
| compressed | linear | 8 | 9.133885e-07 | 9.1339e-07–9.1339e-07 | 0.999999998 |
| stretched | latent | 2 | 6.472532 | 6.1097–6.9408 | 0.973541705 |
| stretched | linear | 2 | 26.86653 | 26.867–26.867 | 0.913445018 |
| stretched | direct | — | 12.61763 | 11.284–24.848 | 0.965588937 |
| stretched | latent | 4 | 6.304393 | 6.1025–6.9926 | 0.972171570 |
| stretched | linear | 4 | 1.082632 | 1.0826–1.0826 | 0.994650607 |
| stretched | latent | 8 | 6.431419 | 6.2101–7.1646 | 0.974309136 |
| stretched | linear | 8 | 0.006162119 | 0.0061621–0.0061621 | 0.999918703 |

![Accuracy](accuracy.png)

![Reduced dimension sensitivity](dimensions.png)

`per_geometry.csv` retains initial-state scores, variational gaps, fidelity and flags; `summary_by_seed.csv` retains seed variability. There are **0 unsuccessful optimizer terminations out of 198 latent solves**. Optimizer success does not prove global optimality. Ground-eigenspace fidelity uses a 1e-8 Ha tolerance when a single eigenvector could be ambiguous.

**Manual check:** compare linear r=4/r=8 before claiming a nonlinear advantage; inspect both energy and fidelity, particularly on stretched structures. Validation reconstruction and reference-free prediction are different tasks.

## 5. Correlation, cost and limitations

`reference_diagnostics.csv` includes natural-occupation index Σ nᵢ(2−nᵢ), ground spin, gaps, residuals and FCI times. The index is zero for an ideal closed-shell determinant; it is a diagnostic of fractional spatial occupations, not correlation energy. Test range: 0.068753–2.2815. Full occupations are in `test_references.npz`.

Each dense H requires 1.484 MiB. Timing files distinguish H construction, FCI plus verification, offline training and per-geometry inference. Inference excludes file loading and H construction. Dense D-vector decoders and D×D matrices remain poor asymptotic representations; no end-to-end FCI speedup or large-system advantage is assumed. Fixed model capacity, training budget and geometry range all affect results, so molecule-to-molecule differences cannot be attributed only to dimension. Each molecule has separate trained networks.

## 6. Commands

```bash
bash outputs/larger_systems_v1/run.sh water audit
bash outputs/larger_systems_v1/run.sh water score
bash outputs/larger_systems_v1/run.sh water plots
bash outputs/larger_systems_v1/run.sh water report
```

These review commands reuse frozen predictions. `water all` is for a fresh study only; existing designs and predictions have guards. `run.sh suite` executes all three systems in order. Earlier project artifacts remain unchanged.
