# Phase 3 Step 10: Simple Prediction Baselines

Two deliberately simple methods were evaluated on the **nine validation geometries only**. Both copy coefficient values from the labeled Löwdin basis convention into the target geometry's coefficient coordinates, then normalize the predicted state. The nearest-state method selects the closest training q. Coefficient interpolation takes the weighted average of the two bracketing training states. Neither method uses the target FCI state to predict.

| Method | Mean energy error (mHa) | Maximum error (mHa) | Median fidelity | Minimum fidelity | Median prediction time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nearest training state | 0.079062 | 0.231799 | 0.999917921 | 0.999633873 | 0.0038 |
| Coefficient interpolation | 0.001017 | 0.001712 | 0.999997861 | 0.999996693 | 0.0046 |

![Simple validation baselines](Phase_3_Step_10_Validation_Baselines.png)

The [per-geometry CSV](Phase_3_Step_10_Validation_Baselines.csv) shows all nine errors and fidelities. These are validation results for developing the methods; the test FCI answers remain unused. The tiny timing values measure only state construction, not Hamiltonian assembly or metric evaluation, and should be interpreted cautiously.

## Your manual check

1. Confirm the plotted validation q values lie only in the 1.36–1.44 validation block.
2. Compare the two methods. Interpolation should usually improve on copying a single state when the coefficient curve is smooth.
3. Notice whether either simple method is already very accurate. If so, later models need to earn their complexity.

**Caveat:** This coefficient interpolation is a diagnostic baseline, not a physics-based solver. Because the one-particle orbitals move with the atoms, combining their coefficient arrays is an approximation based on our chosen smooth orbital convention.

**Step status:** Validation baselines computed; review the plot and table.
