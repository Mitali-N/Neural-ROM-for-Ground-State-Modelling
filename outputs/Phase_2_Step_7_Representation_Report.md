# Phase 2 Step 7: Comparable Wavefunction Coefficients

Each H₄ FCI state is expressed in the same *convention*: STO-3G atomic orbitals follow the fixed H1–H4 labels, and symmetric Löwdin orthogonalization produces four orthonormal orbitals at each geometry. The 36 FCI coefficients use PySCF's fixed alpha-string × beta-string order. Because the atomic orbitals move with the nuclei, the actual orbital functions differ between geometries; this convention makes their **coefficient arrays** comparable for learning.

An FCI eigenvector has an arbitrary overall sign. To choose one sign convention, the first training state's largest-magnitude coefficient is made positive. Each later training state is oriented to have positive coefficient-space dot product with the previous aligned **training** state. Validation and test reference vectors are oriented to their nearest aligned training state only after the training gauge is fixed. They do not influence training-state signs, model inputs, or model selection.

## Full-grid diagnostics

| Quantity | Result |
| --- | ---: |
| Geometries checked | 71 |
| Training / validation / test | 44 / 9 / 18 |
| Minimum adjacent coefficient similarity | 0.99949842, between q=1.10 and 1.11 |
| Largest single coefficient step | 0.00788823, between q=1.10 and 1.11 |
| FCI raw-vector sign flips corrected | 0 of 71 |
| Minimum ground-to-first-state gap | 49.801 mHa |
| Minimum AO-overlap eigenvalue | 0.374218 |
| Maximum orthonormality error | 4.635e-15 |
| Maximum deviation of state norm from 1 | 4.441e-16 |
| Held-out sign-flip invariance check | Passed |

![Major FCI coefficients and adjacent similarity](Phase_2_Step_7_Coefficient_Continuity.png)

Some of the six plotted coefficient curves overlap because the rectangular system has symmetry-related determinant coefficients.

The [aligned-state data](Phase_2_Step_7_Aligned_States.npz) contains raw and aligned 6 × 6 coefficient arrays, geometry labels, split labels, sign multipliers, training anchors, and diagnostic values. **Only the training rows are eligible for model fitting.**

## Your manual check

1. Follow the six coefficient curves. They should vary smoothly rather than jump from a positive value to its negative at one point.
2. Inspect the shaded test and validation intervals. Their reference vectors are shown for diagnosis only; they must stay out of training and hyperparameter selection.
3. Check the minimum adjacent similarity and largest coefficient step above. A sudden outlier would require investigating orbital ordering, sign, or a real state change before training.

**Caveat:** Adjacent coefficient similarity compares arrays in different geometry-dependent orbital bases. It is a continuity diagnostic, **not** a physical overlap or the held-out state-fidelity metric. Fidelity at a test geometry will compare prediction and FCI reference in the same basis at that *same* geometry. Near an exact degeneracy, choosing one eigenvector smoothly may become impossible; this grid has a nonzero first gap, which helps.

**Step status:** Representation and sign convention implemented; review the plot before proceeding.
