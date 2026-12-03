# Phase 4 Step 15: Reference-Free Latent Initialization

At a new geometry, the autoencoder's encoder cannot receive the unknown FCI state. Three starting rules were therefore evaluated using **only the new q and training states/codes**: copy the nearest training code, linearly interpolate the two bracketing training codes, or interpolate the two training coefficient vectors and encode that normalized interpolation. The decoded starting state is normalized before energy evaluation. Validation FCI states are used only to compare these rules and choose one; no target FCI state enters the starting-point function.

The primary compression dimension is **\(r=2\)**, the smallest predeclared dimension. The smoother, nearly saturated \(r=4\) and \(r=8\) cases remain required sensitivity results. Rule selection used the **median across all three fixed seeds of mean validation starting-energy error at \(r=2\)**:

| Starting rule | Median across seeds of mean energy error (mHa) | Median across seeds of median fidelity |
| --- | ---: | ---: |
| nearest training code | 0.079844 | 0.999903643 |
| interpolated training codes | 0.001068 | 0.999998671 |
| encode interpolated training state | 0.001097 | 0.999998632 |

**Selected rule:** `interpolated_training_codes`. It is frozen in the [selected protocol](Phase_4_Step_15_Selected_Protocol.json) for later test-time energy minimization. All dimensions, seeds, rules, and geometries appear in the [per-geometry CSV](Phase_4_Step_15_Initialization_Validation.csv) and [summary CSV](Phase_4_Step_15_Initialization_Summary.csv). The chosen validation starting vectors and decoded states are saved in [the start-state file](Phase_4_Step_15_Selected_Validation_Starts.npz).

The two interpolation-based rules are very close on validation. This selection is a reproducible procedural choice, **not** evidence that latent-coordinate interpolation is meaningfully superior. The same frozen rule will be used at \(r=2,4,8\) in the later optimization comparison.

![Reference-free latent starting-point comparison](Phase_4_Step_15_Initialization_Comparison.png)

## Your manual check

1. Trace the selected rule in [h4_latent_initialization.py](h4_latent_initialization.py): it receives q, training q, training states, and their encoded coordinates. It never receives a validation or test FCI state.
2. Compare this report with Step 14. Oracle reconstruction should usually be better than a reference-free start because the oracle encoder receives the answer.
3. Look at variability across seeds in the summary CSV. The selected rule is fixed for the later optimization; a lucky single seed was not selected.

**Caveat:** These are **starting** energies, not energy-minimized predictions. A poor initial state can sometimes improve through latent optimization, but nonlinear optimization can also get stuck. Step 17 will log convergence and sensitivity to initialization. No test Hamiltonian or test reference was used to choose this rule.

**Step status:** Reference-free initialization rule selected on validation and frozen for Phase 5.
