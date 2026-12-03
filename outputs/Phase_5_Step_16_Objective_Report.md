# Phase 5 Step 16: Normalized energy objective

For decoder raw vector $v_\theta(z)$, the total molecular energy is $E(z)=v^T H v/(v^T v)$. The stored 36×36 Hamiltonian already includes nuclear repulsion exactly once. The analytic derivative starts with $\partial E/\partial v=2(Hv-Ev)/(v^Tv)$ and backpropagates through the decoder. A raw norm below $10^{-10}$ causes an error.

At 54 validation-only points (three dimensions, three seeds, three geometries, two offsets), maximum componentwise finite-difference disagreement was **8.13e-10 Ha** and maximum disagreement with the independent normalized-state scorer was **7.55e-15 Ha**. Every trial energy was at or above the FCI value within the scorer's $10^{-8}$ Ha tolerance.

## Your manual check

Run `bash outputs/run_phase5_6.sh step16`. Inspect [the audit CSV](Phase_5_Step_16_Objective_Audit.csv) and compare one objective value against the corresponding decoder state in `h4_model_metrics.py`. A negative variational gap would signal an inconsistent basis or Hamiltonian.

**Caveat:** A good gradient check verifies the local derivative, not optimizer convergence. Test references remain sealed.
