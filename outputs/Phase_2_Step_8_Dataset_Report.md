# Phase 2 Step 8: Complete H₄ Reference Dataset

The complete **71-geometry** H₄ STO-3G FCI reference sweep has been generated using the frozen Phase 1 configuration. Each geometry has labeled coordinates, orthonormal-basis one- and two-electron integrals, nuclear repulsion, a 36 × 36 total Hamiltonian, the first two FCI energies, and raw and consistently signed ground-state coefficients. The [dataset](Phase_2_Step_8_Reference_Dataset_v1.npz) and [metadata](Phase_2_Step_8_Reference_Dataset_v1_Metadata.json) are versioned; the [summary CSV](Phase_2_Step_8_Reference_Summary.csv) gives one readable row per geometry.

## Quality summary

| Check | Result |
| --- | ---: |
| Geometry count | 71 |
| Train / validation / test | 44 / 9 / 18 |
| Ground-energy range | -2.190603894 to -1.988561196 Ha |
| First-gap range | 49.801 to 349.894 mHa |
| FCI roots converged | 142 / 142 |
| Largest independent expectation-energy error | 4.441e-15 Ha |
| Largest eigenstate residual | 5.890e-15 Ha |
| Largest Hamiltonian Hermiticity error | 3.458e-15 Ha |
| Largest orthonormality error | 4.635e-15 |
| Largest absolute ground-state ⟨S²⟩ | 2.083e-28 |
| Missing or nonfinite values | 0 |

![Full FCI energy and excitation-gap curves](Phase_2_Step_8_Reference_Curves.png)

Every saved ground state passed the explicit-Hamiltonian energy and eigenstate-residual check from Step 6. The coefficient sign convention matches Step 7. The smooth curves show no obvious failed calculation or isolated spike on this grid.

## Earlier pilot comparison

These are the three values to compare with the [Step 3 pilot CSV](Phase_1_Step_3_FCI_Pilot.csv). All energies below are **total ground energies in hartree**.

| q | Pilot energy (Ha) | Full-sweep energy (Ha) | Difference (Ha) |
| ---: | ---: | ---: | ---: |
| 1.10 | -1.988561195538 | -1.988561195538 | 0.000e+00 |
| 1.40 | -2.097514042618 | -2.097514042618 | 0.000e+00 |
| 1.80 | -2.190603894197 | -2.190603894197 | 0.000e+00 |


## Your manual check

1. Look at the plot for sudden isolated jumps in the energy or gap. The red points are test geometries and yellow points are validation geometries; neither will be used for fitting.
2. Open the summary CSV and inspect the rows at q=1.10, 1.40, and 1.80. Their energies should agree with the earlier pilot; the error and residual columns should be close to zero.
3. Run `bash outputs/run_phase1.sh verify-dataset` to reproduce three geometries using PySCF's standard RHF-to-FCI route and compare against the saved data.

**Caveat:** FCI is exact only within STO-3G. The 36 × 36 matrices are small enough to store explicitly here; that storage pattern will not scale to large molecular spaces. A new geometry's Hamiltonian is available to the energy-minimizing methods, including at test points. The test **FCI states and energies** are included solely for scoring and must not enter model fitting, initialization, or hyperparameter selection.

**Step status:** Dataset generated and validated programmatically; your plot and row review remain.
