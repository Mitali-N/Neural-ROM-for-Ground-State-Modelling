# Phase 6 Step 19: Held-out accuracy

All 18 held-out geometries were scored against the saved Step 18 states. The matrix and reference coefficients use the same labeled orthonormal AO/determinant basis at each q. Absolute energy error is the variational gap in mHa. Relative energy error is the absolute error in the energy difference from the first q in each of the two nine-point test blocks; the anchor itself has zero relative error.

| Method | Reduced r | Median across seeds of mean absolute error (mHa) | Median across seeds of mean block-relative error (mHa) | Median seed median fidelity | Worst seed minimum fidelity |
| --- | ---: | ---: | ---: | ---: | ---: |
| linear | 2 | 0.036386477 | 0.035429417 | 0.999991838468 | 0.999767083245 |
| direct | — | 0.003801188 | 0.000424106 | 0.999996750551 | 0.999988867895 |
| latent | 2 | 0.000235146 | 0.000057531 | 0.999999836506 | 0.999999632792 |

See [each geometry and seed](Phase_6_Step_19_Test_Per_Geometry.csv) and [each seed summary](Phase_6_Step_19_Test_Summary.csv). The smallest first excitation gap on the test set is 76.190401 mHa. A small gap can make single-state fidelity fragile; energy and overlap must be read together.

## Your manual check

Run `bash outputs/run_phase5_6.sh analyze`. Compare one row's energy to `state.T @ H @ state`, check all fidelities are in [0,1], and confirm all variational gaps are nonnegative. Inspect the full per-geometry CSV before quoting an average.

**Caveat:** Three seeds quantify training variability, but only one geometry family and two contiguous held-out blocks were tested.
