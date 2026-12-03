# H₄ Ground State Modeling Project: Step by Step Plan

**Project question.** Can a learned nonlinear latent space represent H₄ full configuration interaction (FCI) ground states across molecular geometries, and can energy minimization within that space predict states at unseen geometries more accurately or efficiently than a linear reduced-space solver or direct neural prediction?

**Working estimate.** Allow 6–8 weeks at roughly 8–10 hours per week, including learning, debugging, plots, and writing. The first complete comparison is the priority; additional geometries and model tuning come afterward.

**How to use this plan.** Each step states the purpose, the work we can do together, the check you should perform yourself, and the caveat to address before moving on. Save the code, settings, plots, and your answers to the manual checks in one project folder. “You check” means you should be able to explain the result, not that you must write the code alone.

## Phase 1: Define the experiment (about 3–5 hours)

### 1. Write the exact research question and success criteria

- **Statement:** Test whether latent-space energy minimization improves *held-out geometry* accuracy at the same state-space dimension as a linear method, and report its computational cost.
- **We do:** Write a one-paragraph hypothesis and a results table template with energy error, state fidelity, and runtime for all three methods.
- **You check:** Can you say what outcome would support the hypothesis, and what outcome would refute it? Accept that a well-supported negative result is a valid project result.
- **Caveat to address:** “Better” needs a specific metric and test set. Do not decide it after seeing the results.

### 2. Fix a manageable H₄ geometry family

- **Statement:** Use one controlled geometry parameter for the first study, such as changing the aspect ratio of a planar H₄ rectangle while keeping the center and a chosen size convention fixed.
- **We do:** Write a function that returns four labeled H coordinates for each parameter value; draw several examples and record the allowed range.
- **You check:** Inspect the diagrams: atom labels stay consistent, no atoms collide, and the geometry actually changes as intended.
- **Caveat to address:** Some H₄ geometries have near-degenerate states. They are scientifically interesting but can complicate training and fidelity; identify them rather than silently removing them.

### 3. Freeze the first experimental specification

- **Statement:** Make the initial comparison reproducible before tuning models.
- **We do:** Record the basis set (start with STO-3G), electron count, spin sector, geometry range, number of samples, train/validation/test geometry lists, latent dimensions, metrics, random seeds, and hardware.
- **You check:** Read the specification and confirm it is small enough to finish. Mark any choices your course or supervisor requires.
- **Caveat to address:** In STO-3G, H₄ has only four spatial orbitals and 36 alpha/beta determinant coefficients in the usual 2-alpha, 2-beta representation. A linear method may already be excellent; this is a proof-of-concept comparison, not evidence of large-system speedup.

## Phase 2: Build and validate reference data (about 1–2 weeks)

### 4. Set up the code environment

- **Statement:** Make every result regenerable from a clean environment.
- **We do:** Create a small Python project with pinned dependencies, a configuration file, one command to generate data, and one command to run the analysis. PySCF can supply the electronic structure calculations.
- **You check:** Run the setup instructions on your machine and tell me exactly where they fail, if they fail. Save the Python and package versions.
- **Caveat to address:** Platform-specific PySCF or numerical-library installation issues can consume time. Resolve these before model development.

### 5. Compute one reference H₄ state by hand-guided inspection

- **Statement:** Verify a single FCI calculation before making a dataset.
- **We do:** Run Hartree–Fock and FCI for one benign geometry; save total energy, one- and two-electron integrals, nuclear repulsion, and the FCI coefficient vector.
- **You check:** Confirm units are stated (geometry in ångström or bohr; energy in hartree), the FCI calculation converged, the vector has the expected shape and unit norm, and FCI energy is no higher than the Hartree–Fock energy within numerical tolerance.
- **Caveat to address:** Energy formulas may include or omit nuclear repulsion. Use one convention everywhere and label it clearly.

### 6. Verify the Hamiltonian and energy evaluator

- **Statement:** The energy function used by all models must reproduce the reference solver.
- **We do:** Build or expose a Hamiltonian action in the chosen determinant basis, and calculate the normalized expectation value of the saved FCI state.
- **You check:** Compare that expectation value with the FCI energy at the same geometry. They should agree to numerical precision after accounting for nuclear repulsion.
- **Caveat to address:** Index ordering, spin conventions, and integral transformations are common sources of plausible-looking wrong energies. Stop here if the agreement fails.

### 7. Choose a comparable coefficient representation across geometries

- **Statement:** A network cannot learn smoothly from coefficient vectors whose orbital basis jumps unpredictably between geometries.
- **We do:** Use a documented orbital convention tied to the labeled atoms, such as consistently ordered orthogonalized atomic orbitals, and transform both FCI coefficients and Hamiltonians into it. Track and fix the arbitrary global sign of each real wavefunction against a nearby reference.
- **You check:** Plot major coefficients versus geometry. Look for sudden sign flips or swaps that have no corresponding change in energy. Review any abrupt region with me.
- **Caveat to address:** Canonical molecular orbitals can reorder or change sign, especially near degeneracies. A global sign fix alone cannot repair orbital mixing. If the representation remains discontinuous, narrow the geometry range or implement explicit orbital alignment before training.

### 8. Generate and inspect the full reference sweep

- **Statement:** Produce a trustworthy energy curve and wavefunction dataset.
- **We do:** Compute a modest, evenly spaced sweep; save geometries, Hamiltonians or Hamiltonian actions, energies, aligned coefficient vectors, convergence flags, and metadata in a versioned format.
- **You check:** Inspect the energy-versus-geometry plot and a table of any failed or suspicious calculations. Pick three geometries and rerun them independently to confirm reproducibility.
- **Caveat to address:** A sharp but real physical feature should not be smoothed away as “bad data.” Investigate unexpected spikes using denser sampling and solver diagnostics.

### 9. Split by geometry before fitting anything

- **Statement:** Measure transfer to unseen geometries rather than memorization of training points.
- **We do:** Reserve held-out geometries, including gaps *inside* the training range for interpolation. If time permits, add a separate small extrapolation set outside it. Fit normalization and dimensionality reduction using training data only.
- **You check:** Review a plot that marks train, validation, and test locations. Verify no test geometry appears in training or model selection.
- **Caveat to address:** Randomly splitting nearly identical neighboring geometries can make the task look easier than it is. Report interpolation and extrapolation separately.

## Phase 3: Establish simple baselines (about 1 week)

### 10. Add trivial prediction baselines

- **Statement:** Know what a sophisticated model must beat.
- **We do:** Evaluate the nearest training-state prediction and, where meaningful, simple interpolation of aligned coefficients; normalize predicted states before scoring.
- **You check:** Confirm these baselines use only training geometries and that their error generally grows farther from known points.
- **Caveat to address:** If these methods are already near exact, the chosen geometry task may be too easy to demonstrate an advantage.

### 11. Build the linear reduced-space solver

- **Statement:** Compare nonlinear energy minimization with a physics-based linear method at the same reduced dimension.
- **We do:** Obtain a low-dimensional basis from training states (for example, SVD/PCA), project each test Hamiltonian into that basis, and solve the small eigenproblem. Try the same dimensions intended for the autoencoder.
- **You check:** Verify the reduced-state norm is one and its energy is no lower than the full FCI ground-state energy beyond tolerance. Review an error-versus-dimension plot.
- **Caveat to address:** Centering and normalization affect whether a PCA space is physically appropriate; document the exact subspace construction. Timing must include basis construction when assessing total project cost.

### 12. Build the direct neural predictor

- **Statement:** Test whether learning geometry-to-state prediction alone explains any gains.
- **We do:** Train a small network from geometry parameter to normalized coefficient vector, with validation-based stopping and multiple random seeds. Score its state and energy without test-time optimization.
- **You check:** Compare training and validation errors. If training error falls but validation error rises, record overfitting rather than simply enlarging the network.
- **Caveat to address:** Match the data, preprocessing, and approximate parameter budget as fairly as practical; report differences that cannot be matched.

## Phase 4: Train the nonlinear representation (about 1 week)

### 13. Train a small autoencoder

- **Statement:** Learn a low-dimensional nonlinear map from latent coordinates to normalized FCI states.
- **We do:** Train an encoder and decoder on training states only. Start with a small multilayer network and several latent dimensions; use a loss that respects the physically irrelevant global sign (or consistently aligned signs).
- **You check:** Inspect training and validation reconstruction fidelity and energy error. Confirm the decoded vectors are normalized before energy evaluation.
- **Caveat to address:** Low coefficient mean-squared error does not guarantee low energy error, and vice versa. Report both. A powerful decoder can memorize a small dataset, so use held-out geometries and several seeds.

### 14. Check the learned manifold before optimization

- **Statement:** Establish whether the decoder actually represents the relevant states.
- **We do:** Decode encoded training and validation reference states, plot their energies and fidelities, and compare with the linear space at the same latent dimension.
- **You check:** Identify where reconstruction deteriorates and whether those points coincide with near-degeneracies or representation jumps.
- **Caveat to address:** This is an *oracle encoding* diagnostic: it uses the reference state at evaluation time and is not a deployable predictor. Label it as an upper-bound-style diagnostic, not a test method.

### 15. Define a reference-free latent initialization rule

- **Statement:** At a new geometry, optimization must start without seeing its FCI state.
- **We do:** Initialize latent coordinates from the nearest training geometry, interpolation of training encodings, or a small geometry-to-latent network. Choose the rule on validation geometries and freeze it before testing.
- **You check:** Trace the inputs for one held-out prediction and confirm its FCI coefficients are never used.
- **Caveat to address:** Starting optimization from the encoded *test* FCI state would leak the answer and invalidate the headline result.

## Phase 5: Optimize energy in latent space (about 1–2 weeks)

### 16. Implement the normalized energy objective

- **Statement:** For each new geometry, minimize the expectation value of its Hamiltonian over decoded, normalized states.
- **We do:** Implement \(E_\theta(z;R)=\langle\psi_\theta(z)|H(R)|\psi_\theta(z)\rangle/\langle\psi_\theta(z)|\psi_\theta(z)\rangle\), including nuclear repulsion consistently. Verify gradients numerically at a few latent points.
- **You check:** At fixed geometry, compare the objective evaluated on a known state with the independent energy evaluator. Confirm no normalized trial state scores below FCI beyond numerical tolerance.
- **Caveat to address:** The denominator must not approach zero; normalize robustly or explicitly constrain the decoder output. A below-FCI result is a bug or inconsistent Hamiltonian, not a scientific breakthrough.

### 17. Run and diagnose the optimizer

- **Statement:** Find a good latent state with a reproducible procedure.
- **We do:** Choose an optimizer, stopping tolerance, iteration cap, and a small fixed set of initializations using validation data. Log start and final energy, gradient norm, iterations, and failures.
- **You check:** Inspect several optimization traces. Confirm energy generally decreases and rerunning with the same seed reproduces the answer.
- **Caveat to address:** The nonlinear objective can have local minima. Report initialization sensitivity and failure rate; do not quietly select the best run using test-set FCI information.

### 18. Freeze the full prediction protocol

- **Statement:** All model selection ends before the final test evaluation.
- **We do:** Record architecture, latent dimension, training seed policy, initialization, optimizer settings, and scoring code. Then run the held-out test once for the main result.
- **You check:** Read the configuration and confirm any later changes are marked as exploratory, not substituted into the preregistered-style result.
- **Caveat to address:** Repeatedly tuning on test geometries makes the final errors optimistic. Keep a clear validation/test distinction.

## Phase 6: Compare methods and investigate failures (about 1 week)

### 19. Calculate the three main accuracy measures

- **Statement:** Report energy and wavefunction accuracy on exactly the same held-out geometries.
- **We do:** Calculate absolute energy error (hartree and millihartree), error in relative energy along the curve, and fidelity \(|\langle\psi_\mathrm{FCI}|\psi_\mathrm{pred}\rangle|^2\) at each geometry in the same orbital/determinant basis.
- **You check:** Inspect a per-geometry table, not just averages. Confirm fidelities lie between zero and one and energy errors are nonnegative within numerical tolerance.
- **Caveat to address:** State overlap is meaningful only when reference and prediction use the same basis at that geometry. Near exact degeneracy, an individual eigenvector can change sharply; compare the relevant low-energy subspace or discuss why fidelity is unstable there.

### 20. Compare computational cost honestly

- **Statement:** Separate one-time preparation cost from per-geometry prediction cost.
- **We do:** Time FCI data generation, linear basis construction, neural training, and held-out inference/optimization on the same hardware. Report both total and marginal costs, with repeated timing runs where practical.
- **You check:** Confirm timing boundaries include all steps needed at a new geometry, including integrals/Hamiltonian construction if they are included for one method.
- **Caveat to address:** On tiny H₄, direct FCI may be faster than neural training or optimization. Do not claim speedup for larger systems from this experiment alone.

### 21. Make the essential plots

- **Statement:** Let readers see where each method succeeds and fails.
- **We do:** Produce (1) reference and predicted energy curves, (2) absolute energy error versus geometry, (3) fidelity versus geometry, (4) error versus reduced dimension, and (5) cost summary. Mark train and test geometries.
- **You check:** Can you read axes, units, legend, and held-out locations without consulting the code? Flag any plot that could conceal a bad region behind an average.
- **Caveat to address:** Plotting only relative energy can hide an overall energy offset; show absolute errors too.

### 22. Perform a limited robustness study

- **Statement:** Distinguish a repeatable finding from one lucky training run.
- **We do:** Repeat neural runs with at least three seeds, vary one or two latent dimensions, and inspect difficult geometries. If the first geometry family is too easy, add one predeclared harder subset.
- **You check:** Look at the spread across seeds and ask whether the main conclusion changes. Approve any added geometry subset as an explicitly exploratory analysis.
- **Caveat to address:** More experiments are useful only if the original comparison is complete and reproducible. Do not let an open-ended search consume the writing period.

## Phase 7: Explain and submit the work (about 1–2 weeks)

### 23. Write the method and limitations plainly

- **Statement:** A reader should be able to reproduce the comparison and understand its boundaries.
- **We do:** Draft the introduction, geometry and electronic-structure setup, basis alignment, data split, three methods, objective, metrics, and timing method. Include equations and a pipeline diagram only where they help.
- **You check:** Explain aloud why coefficient alignment, state normalization, and no test-state leakage matter. If any sentence overstates what H₄ demonstrates, revise it.
- **Caveat to address:** This is inspired by CROM’s use of a learned low-dimensional representation; it is not a reproduction of CROM’s PDE method. State the connection and the differences accurately.

### 24. Write the results around the actual evidence

- **Statement:** The conclusion should answer the project question, including a negative or mixed answer.
- **We do:** Create a concise results table and discuss where linear reduction, direct prediction, and latent optimization each work. Tie claims to held-out plots and variability across seeds.
- **You check:** For each conclusion, point to a specific figure or number. Separate observed results from possible explanations.
- **Caveat to address:** A better energy with poor state fidelity is possible, especially near degeneracy. Do not describe the wavefunction as accurate based on energy alone.

### 25. Reproduce and package the final result

- **Statement:** The submitted project should run from its documented inputs and match the reported outputs.
- **We do:** Run the project from a clean environment or fresh folder, regenerate key figures and tables, remove unused files, and include a README with commands, versions, data description, and expected runtime.
- **You check:** Follow the README yourself. Open every final figure and verify the report’s numbers against the generated table. Confirm any course-specific submission format and deadline.
- **Caveat to address:** Keep source code, data provenance, and trained-model settings; a notebook that only runs with hidden local state is not reproducible.

## Decision gates

1. **After step 6:** If the independent energy evaluation does not match FCI, fix the Hamiltonian pipeline before collecting more data.
2. **After step 8:** If wavefunction coefficients show unexplained jumps, fix the orbital representation or reduce the geometry scope before training.
3. **After step 11:** If a very small linear space is already essentially exact, preserve that result and adjust the research question toward *whether nonlinear compression adds value at stricter dimensions or harder geometries*.
4. **After step 14:** If autoencoder validation reconstruction is poor, improve the representation or model before attempting energy minimization.
5. **After step 17:** If latent optimization is unreliable, report its failures and initialization dependence. A reliable negative result is more useful than a selected best case.

## Suggested weekly checkpoints

| Week | Checkpoint |
| --- | --- |
| 1 | Steps 1–6: specification and one validated FCI calculation |
| 2 | Steps 7–9: aligned reference sweep and frozen data split |
| 3 | Steps 10–12: trivial, linear, and direct neural baselines |
| 4 | Steps 13–15: trained autoencoder and reference-free initialization |
| 5 | Steps 16–18: working, frozen latent optimization protocol |
| 6 | Steps 19–22: main results, timing, and focused robustness checks |
| 7–8 | Steps 23–25: report, reproduction, and submission buffer |

## First session together

We should start with **steps 1–3**: agree on the geometry parameter, the available computing environment, and the required deliverable or course deadline. Then I can build the minimal PySCF calculation for **steps 4–6**, and you can inspect the first energy and state before we scale up.

## Reference starting points

- [PySCF configuration interaction and FCI guide](https://pyscf.org/user/ci.html)
- [PySCF quickstart and user-defined Hamiltonian example](https://pyscf.org/quickstart)
- [CROM paper](https://arxiv.org/abs/2206.02607)
