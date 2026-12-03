# Hybrid quantum–classical latent optimization: simulator pilot

## Main findings

- Exact-energy hybrid latent MAE is **0.00670 / 0.180 / 0.581 mHa** for interpolation / compressed / stretched chains. It improves the initial circuit errors of **0.00750 / 6.80 / 12.99 mHa**.
- The original unbounded classical AE solver is better: **0.000593 / 0.1566 / 0.0795 mHa**. A matched-box classical solver gives **0.000593 / 0.1566 / 0.4583 mHa**. Four stretched geometries hit the box boundary in both constrained methods, so the larger gap to the original classical solver is not solely circuit approximation error.
- The unrestricted, warm-started 52-angle circuit gets nearly to FCI in ideal simulation, using median 121.5–383 objective calls versus 6–8 for two-coordinate latent optimization. Those calls use exact reverse-mode simulator gradients; they are not hardware shot-cost estimates. Two full-angle runs hit their iteration limit and remain included.
- Finite-shot SPSA improves exterior states only slightly. Its paired noiseless control behaves similarly, identifying the uncalibrated step schedule as the main limitation of this particular run. Independent ungrouped Pauli measurements cost **1.18 billion or 18.92 billion simulated shots per run** at the two budgets. No hardware efficiency or quantum advantage is demonstrated.
- Audits cover **110 exact predictions and 18 finite-shot predictions**, plus 18 matched-direction noiseless diagnostic controls. Original project artifacts and the frozen models remain unchanged.

This is a local ideal-circuit and finite-shot simulation, not hardware execution. We reuse the previously evaluated H4-chain benchmark and one frozen AE (r=2, seed=11). No test FCI coefficients are inputs to circuit fitting, initialization, exact optimization, or finite-shot optimization. References are read only for scoring; this is not a new untouched test set.

## 1. Implemented circuit and learned bridge

Eight Jordan–Wigner occupation qubits represent H4/STO-3G (4e,4o); alpha orbitals are qubits 0–3 and beta orbitals 4–7. Fixed Nalpha=Nbeta=2 gives 36 simulated amplitudes. This sector simulation is exactly equivalent to the eight-qubit circuit and is NOT a six-qubit compression. Every gate is exp[theta(T−T†)], a fermionic single/double excitation with anticommutation signs. Two fixed layers have 8 singles and 18 doubles each: 52 independently parameterized excitation gates. Electron number and Ms are conserved, not necessarily total S². Native one/two-qubit gate decomposition, device connectivity, gate noise and readout noise are not modeled.

The input computational determinant is 10100101 (q7…q0), chosen using training-state weights. It is not a Hartree–Fock reference. The learned map is 2–32–52 (tanh/linear), trained end-to-end through the circuit with fidelity loss to the frozen AE decoder, plus 1e-8 L2 weight regularization. This learns circuit angles rather than preparing the original coefficient vector directly.

The 28 training encodings are augmented by 128 synthetic latent points drawn uniformly in a normalized [-2,2]^2 box; their target states come from the existing AE, not extra FCI. The five molecular validation encodings plus 64 independent latent samples select checkpoints. Normalized latent axes use midpoint and half-range of training codes only. Adam: 3,000 steps, full batch, lr=.003, betas .9/.999, eps=1e-8; then up to 1,000 L-BFGS steps. The lowest validation infidelity checkpoint across stages is frozen.

Distillation took 8.34 s. Selected validation mean infidelity = 3.64414e-05; worst validation fidelity = 0.99971260. This measures circuit imitation of the AE, not accuracy against FCI.

![Distillation](distillation.png)

## 2. Exact-energy online experiment

All 22 test geometries are predicted: eight interpolation, five compressed, nine stretched. The exact-energy hybrid varies only two normalized latent coordinates within [-2,2]^2, keeping the learned circuit decoder frozen. Initial codes interpolate training encodings, with endpoints outside the training interval. The full-angle comparator starts from the SAME initial circuit and releases its 52 angles. Two classical AE solvers use the same initial code, one with the same box and one unbounded. Exact simulator gradients use reverse propagation; these are not hardware-gradient measurement costs. Energies are cross-checked against the physical Jordan–Wigner Pauli Hamiltonian.

| Method | Region | MAE (mHa) | Worst fidelity | Median objective calls | Failed terminations |
|---|---|---:|---:|---:|---:|
| circuit_initial | interpolation | 0.00749653 | 0.99998834 | 1 | 0 |
| circuit_initial | compressed | 6.79626 | 0.99135303 | 1 | 0 |
| circuit_initial | stretched | 12.99 | 0.95315621 | 1 | 0 |
| classical_latent_box | interpolation | 0.000593497 | 0.99999753 | 6 | 0 |
| classical_latent_box | compressed | 0.156639 | 0.99976330 | 8 | 0 |
| classical_latent_box | stretched | 0.458251 | 0.99687593 | 8 | 0 |
| classical_latent_unbounded | interpolation | 0.000593497 | 0.99999753 | 6 | 0 |
| classical_latent_unbounded | compressed | 0.156639 | 0.99976330 | 8 | 0 |
| classical_latent_unbounded | stretched | 0.0794771 | 0.99975363 | 8 | 0 |
| hybrid_latent_exact | interpolation | 0.00670491 | 0.99998904 | 6 | 0 |
| hybrid_latent_exact | compressed | 0.180217 | 0.99974500 | 8 | 0 |
| hybrid_latent_exact | stretched | 0.581476 | 0.99613731 | 8 | 0 |
| warm_start_full_vqe | interpolation | 3.31304e-08 | 1.00000000 | 121.5 | 0 |
| warm_start_full_vqe | compressed | 2.47843e-08 | 1.00000000 | 127 | 0 |
| warm_start_full_vqe | stretched | 1.18245e-06 | 0.99999944 | 383 | 2 |

![Exact results](exact_results.png)

Online circuit-vs-AE fidelity at the final latent coordinates is saved in results.csv. It separates circuit imitation error from the original AE approximation, but small fidelity error can still affect energy. Bound hits and failed optimizer terminations are retained. The unrestricted circuit comparator can leave the distilled manifold, so a lower final error does not establish efficient latent optimization.

## 3. Finite-shot hybrid search

Three fixed test spacings (1.4125, 0.95 and 2.4 Å) are run with three sampling seeds at two shot budgets. Each nonidentity Pauli term is measured independently, without grouping: binomial ±1 outcomes sampled from its exact Born probabilities. The identity/nuclear constant is exact. This models measurement sampling only. SPSA uses 200 iterations, two energy measurements per iteration, a_k=.04/(k+21)^.602, c_k=.12/(k+1)^.101 and box clipping. The last 20 iterates are averaged; the final state is independently measured. Exact energies and FCI never choose updates or the final iterate.

| Spacing (Å) | Shots/term | Median true error (mHa) | Range (mHa) | Median final SE (mHa) | Total shots/run |
|---:|---:|---:|---|---:|---:|
| 1.4125 | 8192 | 0.00864777 | 0.00824709–0.00887724 | 5.454 | 1182597120 |
| 1.4125 | 131072 | 0.00854476 | 0.0083936–0.00859218 | 1.363 | 18921553920 |
| 0.95 | 8192 | 5.79056 | 5.73665–5.87557 | 8.204 | 1182597120 |
| 0.95 | 131072 | 5.86085 | 5.85134–5.8882 | 2.051 | 18921553920 |
| 2.4 | 8192 | 25.6701 | 25.6557–25.6716 | 3.132 | 1182597120 |
| 2.4 | 131072 | 25.6441 | 25.5958–25.6661 | 0.7829 | 18921553920 |

![Shot results](shot_results.png)

True final errors are evaluated AFTER search in the simulator; they are not measurement estimates accessible to the optimizer. Measured estimates and their theoretical standard errors are also saved, and may fluctuate below the FCI energy. The physical-state energy remains variational. Large shot totals are counted analytically; binomial draws simulate many shots efficiently on a CPU, so simulation runtime is not hardware runtime.

## 4. Interpretation and limitations

This first experiment tests a learned circuit manifold and noisy energy feedback, rather than just renaming classical coefficient optimization. Its accuracy depends on the original AE, circuit expressiveness, distillation fidelity, the latent search box and optimization. It does not establish quantum advantage or improvement over optimally initialized conventional VQE. There is one AE/circuit training seed; the three shot seeds assess sampling variability only. The original shot study uses a different optimizer from the exact-gradient study. A post-scoring, matched-direction noiseless SPSA control below separates sampling effects from this fixed optimizer schedule; no trained model or original result was changed.

A circuit can imitate the AE imperfectly yet attain a lower energy than the AE at some geometries because the two learned manifolds differ. Conversely, good offline imitation need not preserve tiny online energy errors. Compare the bounded classical control before attributing differences solely to the quantum circuit. Increasing shots cannot correct a deficient manifold or poor SPSA convergence.

## 5. Verification and manual checks

Gate exponentials, full 256-amplitude embedding, excitation gradients, decoder gradients, sector conservation and the shot sampler are checked. Maximum angle-gradient discrepancy: 5.494e-10; Hamiltonian-vs-Pauli discrepancy: 4.441e-15. See checks.json and audit.json.

1. Inspect design.json for the gate order, seeds, exact search and shot schedules. circuit_spec.json lists the elementary fermionic excitation operators.
2. Compare training_summary.json and distillation.png to see the offline imitation limit.
3. Compare exact_results.png with results.csv, especially box-boundary hits and circuit_vs_ae_fidelity.
4. Compare measured and exact final energy in shot_results.csv; do not treat the sampled energy as an exact variational bound.
5. Re-run audit using the command below; all source/model hashes and saved metrics are checked.

```bash
bash outputs/hybrid_latent_v1/run.sh audit
```

Full regeneration requires a fresh version directory because prepare/train/predict/shot stages have guards. score regenerates tables and figures from frozen predictions.

Fermionic excitation gates are standard circuit building blocks; this implementation uses exact exponentials rather than native gate compilation. Background: [Yordanov et al., Efficient quantum circuits for quantum computational chemistry](https://doi.org/10.1103/PhysRevA.102.062612).

## 6. Post-scoring optimizer control and reporting corrections

The fixed-budget SPSA run was repeated with exact energies and exactly the same perturbation directions as each saved noisy run. Shot traces were independently replayed to verify the pairing. This is a diagnostic added after inspecting outcomes, not test-based retuning or replacement of the original shot results.

| Spacing (Å) | Paired shot budget | Noiseless SPSA median error (mHa) | Noisy SPSA median error (mHa) |
|---:|---:|---:|---:|
| 1.4125 | 8192 | 0.00842887 | 0.00864777 |
| 1.4125 | 131072 | 0.00842822 | 0.00854476 |
| 0.95 | 8192 | 5.8572 | 5.79056 |
| 0.95 | 131072 | 5.87153 | 5.86085 |
| 2.4 | 8192 | 25.6712 | 25.6701 |
| 2.4 | 131072 | 25.6354 | 25.6441 |

The noiseless SPSA control also remains close to the initial state on exterior geometries. The main limitation of this finite-shot pilot is therefore the conservative, uncalibrated SPSA schedule under a fixed 200-iteration budget, not demonstrated measurement-noise dominance. More shots alone did not materially improve the true final state. A separately versioned experiment should calibrate the schedule using validation geometries, compare matched optimizer budgets, and consider measurement grouping. These are proposed improvements, not completed results.

The correct molecular validation count is **five**, hence 69 circuit-distillation validation states (5 + 64 synthetic). The frozen design prose mistakenly says nine; the actual saved arrays and computation always used five. The original benchmark still has 28 training / 5 validation / 22 test geometries. The distillation L-BFGS stage reached its 1,000-iteration budget (not convergence); its validation-selected checkpoint is retained. Two full-angle online solves reached their iteration limits; their results remain in the summaries.

The installed NumPy/BLAS path emitted divide/overflow/invalid matmul warnings despite finite outputs. Independent BLAS-free einsum checks reproduce all saved exact energies and learned-map circuit states to numerical precision, and the finite-shot trajectories replay exactly; see additional_checks.json. No warning was used to discard or replace a result.

For full review regeneration, run `bash outputs/hybrid_latent_v1/run.sh score`, followed by `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=work/matplotlib PYTHONPYCACHEPREFIX=work/pycache work/phase1_venv/bin/python outputs/hybrid_latent_v1/review.py`. The latter restores these reporting corrections and the diagnostic.
