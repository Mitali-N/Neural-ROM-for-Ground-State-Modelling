# H₄ extrapolation experiment v1

<!-- interpretation-start -->
## Main finding

The stronger test exposes a transfer limitation. At r=2, latent optimization is highly accurate inside the training range (0.000817 mHa), but its median seed mean error rises to 6.443 mHa near the square and 0.428 mHa in the elongated region. Worst r=2 latent fidelity drops to 0.87138 near the square, versus 0.99929 in the elongated region.

On near-square configurations, direct prediction has lower mean error (3.177 mHa) than latent optimization, while the r=2 linear solver is similar to the latent method (6.645 mHa). On elongated configurations, latent optimization greatly improves on direct prediction (5.111 mHa), but is close to the linear r=2 solver (0.436 mHa). The small near-square median advantage over linear r=2 is not consistent across every seed. With r=4, the linear errors are only 0.00767 mHa near-square and 0.000157 mHa elongated; r=8 is at numerical precision. This experiment does not support a broad nonlinear advantage.

Energy optimization still helps: it reduces the endpoint-initialized r=2 mean errors from 17.14 to 6.44 mHa near-square and from 2.83 to 0.428 mHa elongated. This demonstrates useful physics-based refinement while showing that low interpolation error does not guarantee extrapolation. The test alone does not separate manifold approximation error from the possibility of latent local minima.

The sole unsuccessful optimizer termination occurred at q=2.16, r=2, seed=11 (line-search termination, final gradient norm about 9.51e-9). Its result is retained and flagged. No restart or test-based tuning was used to replace it. The FCI ground state is nondegenerate at the 1e-8 Ha diagnostic tolerance throughout this test, so the observed fidelity loss is not an arbitrary choice within an exactly degenerate ground eigenspace.

The final accuracy figure breaks the interpolation control into its two sampled segments. This display refinement and interpretation were added after scoring; the frozen scientific source, prediction states, and metrics are unchanged. `finish_review.py` reproduces these reporting additions.
<!-- interpretation-end -->


This is an exploratory follow-up to the original interpolation study, with fresh neural weights and a new training-only SVD. Existing models and results were not reused for predictions. The original hyperparameters informed this design, so it is not an independent preregistered replication.

## 1. Geometry and split

All geometries remain planar H₄ rectangles with area 1.44 Å², width √(1.44q) and height √(1.44/q). Atom labels and Löwdin orbital/determinant conventions match the original experiment. STO-3G, all four electrons and four orbitals, Nα=Nβ=2; spatial symmetry is disabled. Learned states are not explicitly constrained to total spin zero.

- **Training:** 32 q values in 1.30–1.70, spacing 0.01, excluding 1.46–1.54.
- **Validation:** 9 q values in 1.46–1.54, spacing 0.01. Checkpoint selection only.
- **Interpolation control:** 12 off-grid test q values: 1.345–1.395 and 1.605–1.655, spacing 0.01.
- **Near-square extrapolation:** 21 test q values, 1.00–1.20, spacing 0.01.
- **Elongated extrapolation:** 31 test q values, 1.80–2.40, spacing 0.02.

There are 105 distinct geometries and 64 test geometries in total. The exterior test regions are absent from both training and validation. The original study already used contiguous held-out blocks, but they were inside the training range; here the exterior regions lie beyond that range. The interpolation control supplies a comparison using exactly the same fitted models.

![Geometry split](geometry_split.png)

**Manual check:** inspect `geometry_split.csv`; confirm no test q is in training/validation and both exterior regions are outside [1.30,1.70]. At q=1 the rectangle is a 1.2 Å square; at q=2.4 the sides are about 1.859 and 0.775 Å. Increasing q at fixed area is shape elongation with transverse compression, not uniform dissociation.

## 2. Training and frozen prediction

Fresh 36–16–r–16–36 autoencoders use r=2,4,8 and seeds 11,23,37, tanh hidden layers, linear bottleneck/output, and final L2 normalization. Full-batch Adam uses 32 examples, learning rate 0.003, L2 weight penalty 1e-7, at most 10,000 updates, validation every 50 updates, patience 30 checks, improvement threshold 1e-10. Checkpoints minimize validation coefficient reconstruction loss. Direct baselines use 1–16–36 and at most 8,000 updates. The geometry scaler and uncentered SVD are fitted on training data alone.

Latent initialization interpolates training encodings inside their range and uses the nearest endpoint code outside it. The decoder stays fixed; SciPy L-BFGS-B optimizes z with one start, maxiter=200, gtol=1e-9, ftol=1e-12, and no latent bounds. There is no warm-start chain between test geometries. Linear baselines solve the projected Hamiltonian at r=2,4,8; direct prediction uses standardized q without energy optimization.

The protocol and model/source hashes were saved in `frozen_protocol.json` before predictions. Test inputs contain coordinates, integrals and H only. **Test FCI references were generated only after all predictions were saved and hashed.** See `prediction_receipt.json` and `reference_receipt.json` for ordering. Test FCI energies and states cannot influence model fitting, initialization or stopping. Later score/plot regeneration reuses the saved states.

**Manual check:** run `bash outputs/extrapolation_v1/run_experiment.sh audit`. Read `training_runs.csv` for every selected checkpoint and training time. Model counts are 9 autoencoders plus 3 direct networks; direct prediction has no latent dimension.

## 3. Results by region

Means are computed over each region for each seed, then summarized by the median across the three seeds. Linear results are deterministic. Worst fidelity is the minimum over all q and seeds in that row. These regions have different sample counts, so do not pool them as a headline metric.

| Region | Method | r | Median seed mean error (mHa) | Seed mean-error range (mHa) | Worst fidelity |
| --- | --- | ---: | ---: | --- | ---: |
| interpolation | latent | 2 | 0.00081656741 | 0.00073352294–0.0010373782 | 0.9999959650 |
| interpolation | linear | 2 | 0.00080661614 | 0.00080661614–0.00080661614 | 0.9999957969 |
| interpolation | direct | — | 0.00027516872 | 0.00017791831–0.00036591647 | 0.9999995064 |
| interpolation | linear | 4 | 1.4667156e-09 | 1.4667156e-09–1.4667156e-09 | 1.0000000000 |
| interpolation | linear | 8 | 3.1826393e-12 | 3.1826393e-12–3.1826393e-12 | 1.0000000000 |
| near_square | latent | 2 | 6.4430309 | 6.1099496–6.6605468 | 0.8713794947 |
| near_square | linear | 2 | 6.6446806 | 6.6446806–6.6446806 | 0.8738781893 |
| near_square | direct | — | 3.1767845 | 2.0094727–5.4160161 | 0.8731847955 |
| near_square | linear | 4 | 0.0076687539 | 0.0076687539–0.0076687539 | 0.9999663985 |
| near_square | linear | 8 | 3.7747583e-12 | 3.7747583e-12–3.7747583e-12 | 1.0000000000 |
| elongated | latent | 2 | 0.42822501 | 0.37597966–0.43579056 | 0.9992899075 |
| elongated | linear | 2 | 0.43590208 | 0.43590208–0.43590208 | 0.9992923901 |
| elongated | direct | — | 5.111038 | 4.0242638–5.7138942 | 0.9852862550 |
| elongated | linear | 4 | 0.00015700759 | 0.00015700759–0.00015700759 | 0.9999996681 |
| elongated | linear | 8 | 2.7075116e-12 | 2.7075116e-12–2.7075116e-12 | 1.0000000000 |

![Accuracy by region](accuracy_by_region.png)

The figure shows seed medians and full seed ranges. Infidelity is 1−F; values near numerical zero are floored only for log plotting. `per_geometry.csv` retains signed gaps, fidelity, initial-state scores, q, region and optimizer diagnostics. `summary_by_seed.csv` and `summary_by_region.csv` include all r values.

## 4. What variational optimization adds

The initial decoded state uses only the training code rule. Both columns below are median seed mean errors at r=2 on the same test geometries.

| Region | Initial decoded state mean error (mHa) | After optimization (mHa) |
| --- | ---: | ---: |
| interpolation | 0.0010879859 | 0.00081656741 |
| near_square | 17.143554 | 6.4430309 |
| elongated | 2.8292688 | 0.42822501 |

No decoder reconstruction from a test FCI input is used as a predictive result. Optimization improvement measures the value of the new Hamiltonian within the fixed learned manifold; it does not establish a globally optimal latent solution.

## 5. Dimension sensitivity and numerical checks

![Dimension comparison](dimension_comparison.png)

All three dimensions and all seeds are retained, including failures. There were **1 unsuccessful latent optimizer terminations out of 576**; see `inference.csv` for messages and gradient norms. An optimizer success flag is not a global-minimum certificate. The smallest FCI excitation gap across these test geometries is **25.995655 mHa**. We also save overlap with the ground eigenspace defined by an energy tolerance of 1e-8 Ha, so near-degenerate references are not assessed solely against an arbitrary eigenvector. Maximum independent eigenstate residual is **7.067e-15 Ha**. Reference energies agree with explicit-matrix diagonalization within 1e-9 Ha.

**Manual check:** inspect worst q values, seed spread, and optimizer failures before interpreting a mean. The full optimizer traces are in `optimization_traces.csv`. Compare r=2 against r=4 and r=8 linear spaces before claiming a nonlinear advantage.

## 6. Timing, limitations, and reproduction

`training_runs.csv` records one-time model training seconds; `environment.json` records environment and preparation time. `inference.csv` records initialization/solve/state reconstruction timing for every prediction, excluding disk I/O and H construction. `test_inputs.npz` stores per-q `hamiltonian_seconds`, which includes integrals, orthogonalization, and the explicit 36×36 Hamiltonian assembly. This fixes the ambiguity in the older cost report, whose separate construction timing measured integrals only. Direct state prediction does not require H; energy evaluation does. Tiny inference timings are noisy.

This tests extrapolation along one geometric coordinate within the same molecule, basis and coefficient convention. It does not establish transfer to other molecules, nonrectangular geometries, larger Hilbert spaces or quantum hardware. FCI is exact within STO-3G. The dense coefficient/Hamiltonian representation does not scale to large systems. Previous H₄ experiments informed the inherited choices; no test-based retuning was performed in this run.

The entry point is `bash outputs/extrapolation_v1/run_experiment.sh all` for a fresh study directory. It runs prepare → train/freeze → predict → score → plots → report → audit. Existing predictions are protected by one-shot guards. To review this completed run:

```bash
bash outputs/extrapolation_v1/run_experiment.sh audit
bash outputs/extrapolation_v1/run_experiment.sh score
bash outputs/extrapolation_v1/run_experiment.sh plots
bash outputs/extrapolation_v1/run_experiment.sh report
```

The last three commands regenerate tables/figures/report from the frozen predictions without training or prediction. To change the design or retune after seeing results, create a new experiment version and label it exploratory.
