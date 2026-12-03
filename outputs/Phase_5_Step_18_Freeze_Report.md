# Phase 5 Step 18: Frozen held-out prediction

The full protocol was written to [the frozen JSON](Phase_5_Step_18_Frozen_Protocol.json) **before** the held-out inference loop. It fixes models, all three seeds, dimensions, initialization, L-BFGS-B settings, scoring definition, and SHA-256 hashes. The inference script reads only the Step 9 test-input view, which has no FCI states or energies. 270 prediction states were saved in [the test prediction archive](Phase_5_Step_18_Test_Predictions.npz); [the inference log](Phase_5_Step_18_Test_Inference.csv) records timing and optimizer diagnostics. This command refuses to rerun when the frozen protocol or prediction archive exists.

## Your manual check

Read the JSON, inspect the test input archive's keys, and compare the code hash manifest with the files. `bash outputs/run_phase5_6.sh step18` should now stop with a one-shot guard, preserving the original result.

**Caveat:** Any model or protocol change after this point is exploratory and must be labeled as such. Step 19 opens FCI test references only for scoring the already saved states.
