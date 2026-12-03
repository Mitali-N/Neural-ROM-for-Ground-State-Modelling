# Phase 3 Step 11: Linear Reduced-Space Energy Solver

The linear trial space is the span of the first \(r\) columns of the **uncentered SVD basis fitted on training FCI states only** in Step 9. At each validation geometry, the new Hamiltonian is projected into that space, its lowest eigenpair is solved, and the resulting 36-component state is normalized. This is a physics-based reduced solver: it minimizes energy over the selected linear subspace.

| r | Training squared norm captured | Validation mean energy error (mHa) | Maximum error (mHa) | Median fidelity | Minimum fidelity | Median solve time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.999880746225 | 0.128813252 | 0.166783365 | 0.999847003607 | 0.999790757896 | 0.0228 |
| 4 | 0.999999999657 | 0.000000321 | 0.000000494 | 0.999999999783 | 0.999999999665 | 0.0396 |
| 8 | 1.000000000000 | 0.000000000 | 0.000000000 | 1.000000000000 | 1.000000000000 | 0.0852 |

![Linear reduced-space validation results](Phase_3_Step_11_Linear_Validation.png)

The [per-geometry CSV](Phase_3_Step_11_Linear_Validation.csv) includes all nine validation predictions at every \(r\). No test FCI references were read. The timing column covers matrix projection, the small eigenproblem, and state reconstruction; it excludes one-time SVD fitting and Hamiltonian generation.

## Your manual check

1. Confirm that increasing \(r\) does not raise the minimum energy beyond numerical tolerance. Larger subspaces contain smaller ones, so their variational minimum should be no worse.
2. Compare energy error and fidelity. A small energy error need not guarantee the state is equally accurate.
3. Compare this solver with Step 10 coefficient interpolation. The linear solver uses the **new Hamiltonian**; interpolation does not.

**Caveat:** Equal \(r\) will later mean the same nominal reduced coordinate count for linear and nonlinear methods, not equal expressiveness. Validation results guide model choices; final test results remain sealed until the complete prediction protocol is fixed.

**Step status:** Linear reduced-space solver implemented and evaluated on validation.
