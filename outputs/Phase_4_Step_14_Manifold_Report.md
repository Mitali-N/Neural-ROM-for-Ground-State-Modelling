# Phase 4 Step 14: Learned-Manifold Diagnostics

This is a **representation test**, not a prediction test. At each validation geometry, the autoencoder is handed the true FCI state, encodes it, and decodes a normalized reconstruction. The linear comparison is the normalized orthogonal projection of that same FCI state onto the training-only \(r\)-dimensional SVD subspace. Both are oracle diagnostics because both start from the reference state; neither can be used as the headline new-geometry predictor.

| r | Linear projection mean energy error (mHa) | AE median across seeds (range) (mHa) | Linear median fidelity | AE median across seeds fidelity |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.140264250 | 0.000576861 (0.000186503–0.000725867) | 0.999866452304 | 0.999999393539 |
| 4 | 0.000000326 | 0.000131382 (0.000094136–0.000383229) | 0.999999999788 | 0.999999919692 |
| 8 | 0.000000000 | 0.000171885 (0.000164749–0.000197902) | 1.000000000000 | 0.999999853269 |

![Oracle representation comparison](Phase_4_Step_14_Manifold_Comparison.png)

The [per-geometry table](Phase_4_Step_14_Oracle_Validation.csv) includes all three autoencoder seeds, their fidelities and energies, and the first excitation gap. Validation gaps run from **171.783 to 208.120 mHa**, so there is no near-zero gap in this held-out block. Step 7 also found no abrupt coefficient jump there. Any local reconstruction deterioration is therefore more plausibly a model/training limitation than an unresolved state crossing, though this is an inference rather than a proof.

For each \(r\), the Step 11 projected linear energy solver was checked to have energy no higher than the corresponding oracle linear projection. That is required by its variational minimization over the same subspace.

## Your manual check

1. Read the word **oracle** carefully: validation FCI states were provided to both representation methods here.
2. Compare the linear and nonlinear results at the same \(r\). Which method represents this smooth H₄ state family more compactly?
3. Look at the per-geometry table for an outlier and compare its q with the excitation gap.

**Caveat:** The encoder's output need not be the best possible latent point on the decoder manifold, so this measures the trained encode/decode system rather than the mathematical optimum over all latent coordinates. Energy minimization at a new geometry is a later step and may improve on these reconstructions.

**Step status:** Oracle manifold diagnostic completed on validation; no test references used.
