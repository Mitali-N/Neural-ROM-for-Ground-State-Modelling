# Phase 2 Step 9: Geometry Split and Leakage Audit

The frozen 71-geometry dataset has been separated into **44 training references**, **9 validation references**, and **18 test inputs**. The [training view](Phase_2_Step_9_Training_View.npz) and [validation view](Phase_2_Step_9_Validation_View.npz) contain FCI states and energies. The [test-input view](Phase_2_Step_9_Test_Inputs.npz) contains geometries and Hamiltonians only; it has **no FCI state or energy**. Test references remain in the master dataset for final scoring after model choices are frozen.

## Held-out blocks are inside the training range

| Split | Held-out q block | Nearest training q below | Nearest training q above |
| --- | --- | ---: | ---: |
| Validation | 1.36–1.44 | 1.35 | 1.45 |
| Test | 1.16–1.24 | 1.15 | 1.25 |
| Test | 1.55–1.63 | 1.54 | 1.64 |

No q value appears in more than one split. All validation and test blocks have training geometries on both sides, so the primary comparison measures interpolation. The largest distance from a test geometry to its nearest training geometry is 0.05 in q. The [split plot](Phase_1_Step_3_Geometry_Split.png) shows these blocks visually.

## Training-only preprocessing

The geometry input is standardized using only training q values: mean **1.48272727**, population standard deviation **0.22133237**. The same fixed transform is applied to validation and test q values. Wavefunction coefficient vectors receive no per-feature scaling; each remains unit normalized.

An uncentered SVD basis was computed from the **44 training FCI vectors only** and stored in the training view. Its cumulative squared singular-value fraction on training states is:

| Reduced dimension r | Training squared-norm fraction captured | Uncaptured fraction |
| ---: | ---: | ---: |
| 2 | 0.999880746225 | 1.193e-04 |
| 4 | 0.999999999657 | 3.426e-10 |
| 8 | 1.000000000000 | 0.000e+00 |

The displayed zero for \(r=8\) is at floating-point reporting precision; it is not a proof of mathematically exact reconstruction.

This training-only number is a representation diagnostic, **not** held-out energy or fidelity performance. The linear reduced-space energy solver will be evaluated in Step 11 using validation and then test data under the frozen protocol.

The [preprocessing record](Phase_2_Step_9_Train_Only_Preprocessing.json) stores the scaler, source and view hashes, and exact row indices.

## Your manual check

1. Look at the split plot and the block table above. Each held-out interval should have green training points on both sides.
2. Inspect the test-input file's stated contents: q, standardized q, coordinates, and Hamiltonian. It should contain no FCI labels.
3. Confirm that the geometry scaler and SVD say **training only**. Model selection can use validation references, while final test references are reserved for scoring.

**Caveat:** The q grid is dense and the state family is smooth. Even with contiguous held-out blocks, this is an interpolation test within one geometry family; extrapolation and arbitrary H₄ shapes are separate questions. The high training SVD capture may make the linear method a strong baseline.

**Step status:** Split audited, separate views saved, and training-only preprocessing recorded. Your visual check remains.
