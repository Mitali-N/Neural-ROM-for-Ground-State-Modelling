# h4_chain: larger active-space benchmark

## 1. Setup and sampling

All **4 electrons and 4 spatial STO-3G orbitals** are active, giving **36 determinants** at Nα=Nβ. There is no frozen core (including water), virtual truncation, point-group block or explicit total-spin projection. AO labels, fixed global axes, symmetric Löwdin orthogonalization and alpha-major/beta-minor CI ordering define the real coefficient representation.

Parameter: **equal nearest-neighbor H-H spacing (Angstrom); linear chain**. There are 28 training geometries in [1.1,1.9] Å, five reserved interior validation points, and 22 test points (eight off-grid interpolation, five compressed, nine stretched). Exact values are in `geometry_split.csv` and `design.json`. H₄ and H₆ chains use identical spacings and model settings; water is a different chemical task.

**Manual check:** confirm the binomial determinant count, inspect the labeled coordinates and verify exterior test points are outside training/validation. These are full finite-basis active spaces, not CASSCF-optimized or frozen-core CAS calculations.

## 2. Pilot and FCI verification

The initial forced-Davidson pilot matched energies but failed a strict residual check; tighter iterative tolerance stagnated. Before training we selected full-space PySCF diagonalization for D≤500, preserving the 1e-8 Ha residual threshold. `../pilot.json` records successful timings and random-vector checks against integral-based H contractions. The H₄ control also matches the earlier explicit fermionic-operator construction. Matrix assembly uses PySCF full-sector `pspace`, adding nuclear repulsion once; constructing test H does not generate test FCI labels.

Reference eigenvalues are cross-checked with SciPy, norms and residuals. These checks share PySCF integrals and some library routines and do not measure basis-set error. Maximum test residual: 5.275e-15 Ha; minimum gap: 4.13769 mHa.

## 3. Offline and online models

Fresh AE architecture D–32–r–32–D, r=2,4,8, tanh hidden activations, linear bottleneck/output, final L2 normalization. Direct baseline: 1–32–D. Seeds 11,23,37. The common width 32 applies to the new H₄ control too and differs from the original rectangle study's width 16.

Full-batch Adam uses 28 examples, lr 0.003, β=(0.9,0.999), ε=1e-8, no scheduler; L2 weight penalty 1e-7 excluding biases. Loss: half the mean squared normalized coefficient distance plus weight penalty, without energy supervision. Maximum updates: 10,000 AE / 8,000 direct. Validate every 50 updates; patience 30 checks, minimum improvement 1e-10; restore the selected validation checkpoint. Gaussian weight std √(2/(fan_in+fan_out)), zero biases. `training_runs.csv` gives actual steps, parameter counts and times.

Gauge alignment, standardization and uncentered SVD use training states only. Latent starts interpolate training encodings inside range and use an endpoint encoding outside. Single-start L-BFGS-B: maxiter=200, gtol=1e-9, ftol=1e-12; analytic gradient; no bounds or test warm starts. Linear baselines solve U_rᵀHU_r; direct prediction uses standardized geometry. All models and source hashes are frozen before inference. **Test FCI states are generated only after predictions are saved.**

**Manual check:** read `frozen.json`, `prediction_receipt.json`, `reference_receipt.json` and the training curves CSV. The encoder never receives a test FCI state for prediction.

## 4. Results and robustness

Means are calculated within a region for each seed, then summarized by their median. Worst fidelity is over all geometries and seeds. All failures remain included.

| Region | Method | r | Median seed MAE (mHa) | Seed MAE range | Worst fidelity |
| --- | --- | ---: | ---: | --- | ---: |
| interpolation | latent | 2 | 0.0006367526 | 0.0005935–0.00067904 | 0.999997156 |
| interpolation | linear | 2 | 0.1580312 | 0.15803–0.15803 | 0.999652997 |
| interpolation | direct | — | 0.0001961917 | 0.00018511–0.00047303 | 0.999998024 |
| interpolation | latent | 4 | 0.0006135487 | 0.00051526–0.00062088 | 0.999997173 |
| interpolation | linear | 4 | 1.314519e-05 | 1.3145e-05–1.3145e-05 | 0.999999967 |
| interpolation | latent | 8 | 0.0006875112 | 0.00054948–0.00079268 | 0.999996761 |
| interpolation | linear | 8 | 1.221245e-12 | 1.2212e-12–1.2212e-12 | 1.000000000 |
| compressed | latent | 2 | 0.1588788 | 0.15664–0.16321 | 0.999751753 |
| compressed | linear | 2 | 3.57882 | 3.5788–3.5788 | 0.996882094 |
| compressed | direct | — | 0.07724251 | 0.037422–0.087509 | 0.999862701 |
| compressed | latent | 4 | 0.1550441 | 0.13287–0.15871 | 0.999750704 |
| compressed | linear | 4 | 0.01210888 | 0.012109–0.012109 | 0.999983688 |
| compressed | latent | 8 | 0.1514213 | 0.13935–0.18387 | 0.999743004 |
| compressed | linear | 8 | 1.39455e-06 | 1.3946e-06–1.3946e-06 | 0.999999998 |
| stretched | latent | 2 | 0.09573879 | 0.079477–0.11105 | 0.999660372 |
| stretched | linear | 2 | 4.628771 | 4.6288–4.6288 | 0.988601664 |
| stretched | direct | — | 0.3778114 | 0.27954–0.46786 | 0.997470453 |
| stretched | latent | 4 | 0.08650353 | 0.074211–0.0918 | 0.999703474 |
| stretched | linear | 4 | 0.01459019 | 0.01459–0.01459 | 0.999942670 |
| stretched | latent | 8 | 0.08168181 | 0.073811–0.081956 | 0.999700335 |
| stretched | linear | 8 | 8.175453e-07 | 8.1755e-07–8.1755e-07 | 0.999999996 |

![Accuracy](accuracy.png)

![Reduced dimension sensitivity](dimensions.png)

`per_geometry.csv` retains initial-state scores, variational gaps, fidelity and flags; `summary_by_seed.csv` retains seed variability. There are **1 unsuccessful optimizer terminations out of 198 latent solves**. Optimizer success does not prove global optimality. Ground-eigenspace fidelity uses a 1e-8 Ha tolerance when a single eigenvector could be ambiguous.

**Manual check:** compare linear r=4/r=8 before claiming a nonlinear advantage; inspect both energy and fidelity, particularly on stretched structures. Validation reconstruction and reference-free prediction are different tasks.

## 5. Correlation, cost and limitations

`reference_diagnostics.csv` includes natural-occupation index Σ nᵢ(2−nᵢ), ground spin, gaps, residuals and FCI times. The index is zero for an ideal closed-shell determinant; it is a diagnostic of fractional spatial occupations, not correlation energy. Test range: 0.35583–3.7995. Full occupations are in `test_references.npz`.

Each dense H requires 0.010 MiB. Timing files distinguish H construction, FCI plus verification, offline training and per-geometry inference. Inference excludes file loading and H construction. Dense D-vector decoders and D×D matrices remain poor asymptotic representations; no end-to-end FCI speedup or large-system advantage is assumed. Fixed model capacity, training budget and geometry range all affect results, so molecule-to-molecule differences cannot be attributed only to dimension. Each molecule has separate trained networks.

## 6. Commands

```bash
bash outputs/larger_systems_v1/run.sh h4_chain audit
bash outputs/larger_systems_v1/run.sh h4_chain score
bash outputs/larger_systems_v1/run.sh h4_chain plots
bash outputs/larger_systems_v1/run.sh h4_chain report
```

These review commands reuse frozen predictions. `h4_chain all` is for a fresh study only; existing designs and predictions have guards. `run.sh suite` executes all three systems in order. Earlier project artifacts remain unchanged.
