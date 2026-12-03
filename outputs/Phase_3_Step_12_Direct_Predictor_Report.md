# Phase 3 Step 12: Direct Geometry-to-State Predictor

A small neural network maps standardized geometry \(q\) directly to a **normalized 36-coefficient state**. It is trained on the 44 aligned training states with full-batch Adam and validation-based early stopping. This method does not use the new Hamiltonian to *produce* its prediction; the Hamiltonian is used afterward to evaluate the predicted energy. The implementation uses NumPy from the pinned reference environment, so no extra neural framework is required.

**Training schedule:** Before any test evaluation, validation curves showed late improvement and occasional spikes at learning rate 0.01. Both neural methods were rerun with learning rate 0.003 and longer fixed schedules. The final direct runs use learning rate 0.003 for at most 8000 steps, with validation every 50 steps.

Before training, analytic gradients were compared with finite differences; the worst relative difference was **4.687e-08**. Two predeclared hidden widths and all three predeclared seeds were evaluated:

| Hidden width | Seed | Best training step | Validation coefficient loss | Validation mean energy error (mHa) | Median fidelity | Training time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 11 | 7350 | 1.216e-06 | 0.001959 | 0.999997522 | 0.52 |
| 8 | 23 | 2100 | 2.506e-06 | 0.005172 | 0.999995181 | 0.23 |
| 8 | 37 | 7450 | 7.211e-07 | 0.001248 | 0.999998499 | 0.51 |
| 16 | 11 | 6150 | 3.035e-07 | 0.000644 | 0.999999455 | 0.56 |
| 16 | 23 | 7800 | 5.066e-07 | 0.000910 | 0.999999004 | 0.59 |
| 16 | 37 | 7700 | 4.066e-07 | 0.000618 | 0.999999162 | 0.59 |

The selected hidden width is **16**, using the lowest *mean validation coefficient loss across all three seeds*. All three models at that width are retained; no best seed is singled out. See the [selection record](Phase_3_Step_12_Direct_Selected.json), [run table](Phase_3_Step_12_Direct_Runs.csv), [per-geometry results](Phase_3_Step_12_Direct_Validation.csv), and saved weights under `outputs/models/`.

![Direct predictor validation results](Phase_3_Step_12_Direct_Validation.png)

## Your manual check

1. Compare training and validation coefficient loss in the run table. A large gap suggests overfitting.
2. Inspect the spread across seeds in the plot; one unusually good seed should not determine the conclusion.
3. Compare the selected predictor's energy error with the Step 10 and Step 11 validation baselines.

**Caveat:** A direct coefficient predictor can have good state fidelity but still miss small energy differences, or vice versa. The displayed validation results are for model development only. No test FCI reference was loaded or used for architecture selection.

**Step status:** Direct predictor trained, checked, and selected using validation only.
