# h6_chain: larger active-space benchmark

## 1. Setup and sampling

All **6 electrons and 6 spatial STO-3G orbitals** are active, giving **400 determinants** at Nα=Nβ. There is no frozen core (including water), virtual truncation, point-group block or explicit total-spin projection. AO labels, fixed global axes, symmetric Löwdin orthogonalization and alpha-major/beta-minor CI ordering define the real coefficient representation.

Parameter: **equal nearest-neighbor H-H spacing (Angstrom); linear chain**. There are 28 training geometries in [1.1,1.9] Å, five reserved interior validation points, and 22 test points (eight off-grid interpolation, five compressed, nine stretched). Exact values are in `geometry_split.csv` and `design.json`. H₄ and H₆ chains use identical spacings and model settings; water is a different chemical task.

**Manual check:** confirm the binomial determinant count, inspect the labeled coordinates and verify exterior test points are outside training/validation. These are full finite-basis active spaces, not CASSCF-optimized or frozen-core CAS calculations.

## 2. Pilot and FCI verification

The initial forced-Davidson pilot matched energies but failed a strict residual check; tighter iterative tolerance stagnated. Before training we selected full-space PySCF diagonalization for D≤500, preserving the 1e-8 Ha residual threshold. `../pilot.json` records successful timings and random-vector checks against integral-based H contractions. The H₄ control also matches the earlier explicit fermionic-operator construction. Matrix assembly uses PySCF full-sector `pspace`, adding nuclear repulsion once; constructing test H does not generate test FCI labels.

Reference eigenvalues are cross-checked with SciPy, norms and residuals. These checks share PySCF integrals and some library routines and do not measure basis-set error. Maximum test residual: 1.064e-14 Ha; minimum gap: 3.08835 mHa.

## 3. Offline and online models

Fresh AE architecture D–32–r–32–D, r=2,4,8, tanh hidden activations, linear bottleneck/output, final L2 normalization. Direct baseline: 1–32–D. Seeds 11,23,37. The common width 32 applies to the new H₄ control too and differs from the original rectangle study's width 16.

Full-batch Adam uses 28 examples, lr 0.003, β=(0.9,0.999), ε=1e-8, no scheduler; L2 weight penalty 1e-7 excluding biases. Loss: half the mean squared normalized coefficient distance plus weight penalty, without energy supervision. Maximum updates: 10,000 AE / 8,000 direct. Validate every 50 updates; patience 30 checks, minimum improvement 1e-10; restore the selected validation checkpoint. Gaussian weight std √(2/(fan_in+fan_out)), zero biases. `training_runs.csv` gives actual steps, parameter counts and times.

Gauge alignment, standardization and uncentered SVD use training states only. Latent starts interpolate training encodings inside range and use an endpoint encoding outside. Single-start L-BFGS-B: maxiter=200, gtol=1e-9, ftol=1e-12; analytic gradient; no bounds or test warm starts. Linear baselines solve U_rᵀHU_r; direct prediction uses standardized geometry. All models and source hashes are frozen before inference. **Test FCI states are generated only after predictions are saved.**

**Manual check:** read `frozen.json`, `prediction_receipt.json`, `reference_receipt.json` and the training curves CSV. The encoder never receives a test FCI state for prediction.

## 4. Results and robustness

Means are calculated within a region for each seed, then summarized by their median. Worst fidelity is over all geometries and seeds. All failures remain included.

| Region | Method | r | Median seed MAE (mHa) | Seed MAE range | Worst fidelity |
| --- | --- | ---: | ---: | --- | ---: |
| interpolation | latent | 2 | 0.004162882 | 0.0039517–0.0043746 | 0.999988585 |
| interpolation | linear | 2 | 0.5005512 | 0.50055–0.50055 | 0.998853826 |
| interpolation | direct | — | 0.0002787192 | 0.00017918–0.0003006 | 0.999999436 |
| interpolation | latent | 4 | 0.003930392 | 0.0020661–0.0040949 | 0.999988859 |
| interpolation | linear | 4 | 7.667451e-05 | 7.6675e-05–7.6675e-05 | 0.999999796 |
| interpolation | latent | 8 | 0.003928067 | 0.0038805–0.0042117 | 0.999988558 |
| interpolation | linear | 8 | 1.39333e-11 | 1.3933e-11–1.3933e-11 | 1.000000000 |
| compressed | latent | 2 | 0.5266643 | 0.51587–0.54604 | 0.999314433 |
| compressed | linear | 2 | 10.09097 | 10.091–10.091 | 0.990634774 |
| compressed | direct | — | 0.1392932 | 0.11577–0.18154 | 0.999762693 |
| compressed | latent | 4 | 0.522356 | 0.30945–0.52608 | 0.999315406 |
| compressed | linear | 4 | 0.06752069 | 0.067521–0.067521 | 0.999863467 |
| compressed | latent | 8 | 0.5096175 | 0.50409–0.54378 | 0.999293965 |
| compressed | linear | 8 | 2.365348e-05 | 2.3653e-05–2.3653e-05 | 0.999999949 |
| stretched | latent | 2 | 0.8453504 | 0.82417–0.86403 | 0.997891567 |
| stretched | linear | 2 | 13.4269 | 13.427–13.427 | 0.965229579 |
| stretched | direct | — | 0.549374 | 0.45322–0.67972 | 0.997676908 |
| stretched | latent | 4 | 0.8014706 | 0.45593–0.8508 | 0.997938520 |
| stretched | linear | 4 | 0.08321276 | 0.083213–0.083213 | 0.999750714 |
| stretched | latent | 8 | 0.7901355 | 0.77001–0.85237 | 0.997923264 |
| stretched | linear | 8 | 1.963181e-05 | 1.9632e-05–1.9632e-05 | 0.999999908 |

![Accuracy](accuracy.png)

![Reduced dimension sensitivity](dimensions.png)

`per_geometry.csv` retains initial-state scores, variational gaps, fidelity and flags; `summary_by_seed.csv` retains seed variability. There are **1 unsuccessful optimizer terminations out of 198 latent solves**. Optimizer success does not prove global optimality. Ground-eigenspace fidelity uses a 1e-8 Ha tolerance when a single eigenvector could be ambiguous.

**Manual check:** compare linear r=4/r=8 before claiming a nonlinear advantage; inspect both energy and fidelity, particularly on stretched structures. Validation reconstruction and reference-free prediction are different tasks.

## 5. Correlation, cost and limitations

`reference_diagnostics.csv` includes natural-occupation index Σ nᵢ(2−nᵢ), ground spin, gaps, residuals and FCI times. The index is zero for an ideal closed-shell determinant; it is a diagnostic of fractional spatial occupations, not correlation energy. Test range: 0.54972–5.7008. Full occupations are in `test_references.npz`.

Each dense H requires 1.221 MiB. Timing files distinguish H construction, FCI plus verification, offline training and per-geometry inference. Inference excludes file loading and H construction. Dense D-vector decoders and D×D matrices remain poor asymptotic representations; no end-to-end FCI speedup or large-system advantage is assumed. Fixed model capacity, training budget and geometry range all affect results, so molecule-to-molecule differences cannot be attributed only to dimension. Each molecule has separate trained networks.

## 6. Commands

```bash
bash outputs/larger_systems_v1/run.sh h6_chain audit
bash outputs/larger_systems_v1/run.sh h6_chain score
bash outputs/larger_systems_v1/run.sh h6_chain plots
bash outputs/larger_systems_v1/run.sh h6_chain report
```

These review commands reuse frozen predictions. `h6_chain all` is for a fresh study only; existing designs and predictions have guards. `run.sh suite` executes all three systems in order. Earlier project artifacts remain unchanged.
