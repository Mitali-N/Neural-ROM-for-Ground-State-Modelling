# Phase 1 Step 1: Hypothesis and Results Template

## Research question

At molecular geometries excluded from training, does minimizing the energy of an H₄ state within a learned nonlinear latent space give more accurate ground-state predictions than (1) minimizing energy in a linear reduced space and (2) directly predicting the state from geometry?

## Working hypothesis

For held-out H₄ geometries within the training range, latent-space energy minimization will yield a lower typical absolute ground-state energy error than both a linear reduced-space solver and a direct geometry-to-state neural predictor. Its predicted states will also have high fidelity with the full configuration interaction (FCI) reference states. We will compare the nonlinear and linear methods across the same nominal reduced dimensions, evaluate every method on the same held-out geometries, and measure both one-time preparation cost and per-geometry prediction time. This tests accuracy and transfer within the selected H₄ geometry family; any claim of computational savings must be supported separately by the timing results.

## What would count as support or refutation?

- **Supports the accuracy hypothesis:** Across the held-out set, latent optimization has the lowest mean absolute energy error of the three methods, its median state fidelity is at least 0.99, and the result is reasonably stable across training seeds. The per-geometry results should not hide a large failure at one geometry.
- **Does not support the accuracy hypothesis:** A baseline matches or beats its energy error, or latent optimization obtains low energy error while its states have poor fidelity. We will still report any partial success, such as better energy but worse fidelity.
- **Supports an efficiency claim:** The relevant runtime comparison also favors latent optimization after clearly separating one-time training from prediction at each new geometry. High accuracy alone does not establish a speedup.
- **Interpretation near degeneracy:** If two low-energy states become nearly degenerate, fidelity to one chosen FCI eigenvector can become unstable. We will report the energy gap and interpret those points separately rather than silently discarding them.

The **0.99 median fidelity threshold is the descriptive project criterion** for the first comparison. The held-out geometry list and primary energy summary were fixed in the [Step 3 experimental specification](Phase_1_Step_3_Experimental_Specification.md) before model training.

## Metric definitions

For each held-out geometry \(R_i\), let \(E_0(R_i)\) and \(\psi_0(R_i)\) be the FCI reference energy and normalized ground state. For a method's normalized prediction \(\hat\psi(R_i)\):

- **Absolute energy error:** \(|\langle\hat\psi|H(R_i)|\hat\psi\rangle-E_0(R_i)|\), reported in millihartree (mHa). The table shows the mean and maximum across held-out geometries.
- **State fidelity:** \(|\langle\psi_0(R_i)|\hat\psi(R_i)\rangle|^2\), computed with both states in the same orbital and determinant basis at \(R_i\). The table shows the median and minimum.
- **Prediction time:** Wall-clock time to produce one state at a held-out geometry, including its required optimization. Report the median across held-out geometries and state exactly whether Hamiltonian construction is included.
- **Preparation time:** Total time to generate training references and fit the method. Report training-data generation separately if it is shared by all methods.

## Main results table template

| Method | Reduced dimension | Mean energy error (mHa) ↓ | Maximum energy error (mHa) ↓ | Median fidelity ↑ | Minimum fidelity ↑ | Median prediction time per geometry (s) ↓ | Method preparation time (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear reduced-space energy solver | r = ___ | ___ | ___ | ___ | ___ | ___ | ___ |
| Direct geometry-to-state neural predictor | Not applicable | ___ | ___ | ___ | ___ | ___ | ___ |
| Nonlinear latent-space energy minimization | r = ___ | ___ | ___ | ___ | ___ | ___ | ___ |

**Shared training-reference generation time:** ___ s. **Hardware:** ___. **Number of held-out geometries:** ___. **Number of neural training seeds:** ___. **Hamiltonian construction included in prediction time?** ___.

For the linear and nonlinear methods, repeat the table or plot the metrics for several values of \(r\). The direct predictor has no reduced search space, so its architecture and parameter count will be documented separately.

## Phase 1 Step 1 manual check

- [ ] I can explain why test geometries must be excluded from training and model selection.
- [ ] I can distinguish “lowest energy error” from “high state fidelity”; neither automatically guarantees the other.
- [ ] I agree that a slower but more accurate method supports an accuracy claim, not an efficiency claim.
- [ ] I understand that a negative or mixed result still answers the research question.

**Step status:** Criteria and data split fixed in Phase 1 Step 3, before model training.
