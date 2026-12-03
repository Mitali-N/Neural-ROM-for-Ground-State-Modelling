# Phase 4 Step 13: Nonlinear Wavefunction Autoencoders

Autoencoders were trained to compress each **36-component, unit-normalized FCI state** into a latent vector of dimension \(r=2,4,8\), then decode it back to a normalized state. Each uses a 16-unit tanh hidden layer on both sides of a linear bottleneck and is fitted on the 44 training states. The decoder's final normalization keeps reconstructed trial states physical as unit vectors. Training uses full-batch Adam and validation-based checkpoint selection.

**Training schedule:** Before any test evaluation, validation curves showed late improvement and occasional spikes at learning rate 0.01. Both neural methods were rerun with learning rate 0.003 and longer fixed schedules. The final autoencoder runs use learning rate 0.003 for at most 10000 steps, with validation every 50 steps.

The analytic autoencoder gradient passed a finite-difference check with worst relative difference **9.545e-07**. All three fixed seeds were trained at every \(r\):

| r | Seed | Best step | Training coefficient loss | Validation coefficient loss | Validation reconstruction energy error (mHa) | Median reconstruction fidelity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 11 | 8300 | 7.229e-07 | 2.975e-07 | 0.000726 | 0.999999394 |
| 2 | 23 | 10000 | 4.781e-07 | 4.223e-07 | 0.000577 | 0.999999117 |
| 2 | 37 | 6150 | 2.152e-07 | 1.277e-07 | 0.000187 | 0.999999732 |
| 4 | 11 | 9100 | 1.118e-07 | 4.340e-08 | 0.000131 | 0.999999920 |
| 4 | 23 | 9600 | 1.026e-06 | 1.521e-07 | 0.000383 | 0.999999696 |
| 4 | 37 | 9900 | 5.978e-08 | 2.928e-08 | 0.000094 | 0.999999942 |
| 8 | 11 | 9750 | 9.657e-08 | 7.167e-08 | 0.000198 | 0.999999853 |
| 8 | 23 | 8850 | 1.364e-07 | 7.848e-08 | 0.000172 | 0.999999843 |
| 8 | 37 | 9750 | 3.851e-07 | 5.531e-08 | 0.000165 | 0.999999898 |

![Autoencoder training curves](Phase_4_Step_13_Training_Curves.png)

The [run table](Phase_4_Step_13_Autoencoder_Runs.csv) includes training time and minimum fidelity. The [training history](Phase_4_Step_13_Training_History.csv) contains the loss curves, and all nine weight files are saved under `outputs/models/`.

The loss curves retain occasional short spikes during Adam training. The reported models are the **lowest-validation-loss checkpoints**, saved before any later spike. This remaining optimizer sensitivity is one reason to report all seeds.

## Your manual check

1. Compare training and validation coefficient losses. Watch for a validation curve that turns upward while training continues to improve.
2. Check the spread across seeds and dimensions. Do not infer superiority from one best seed.
3. Distinguish reconstruction from prediction: for validation, the encoder receives the **reference FCI state**. These numbers diagnose the learned manifold and are not the reference-free held-out method.

**Caveat:** A low coefficient loss does not by itself prove low energy error, so both are shown. The tiny dataset can make training sensitive to initialization. Step 14 compares these reconstruction diagnostics with linear spaces at the same nominal \(r\), and Step 15 builds a reference-free latent starting point.

**Step status:** All preselected autoencoders trained and checked on validation.
