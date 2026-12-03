# Phase 3 and 4 Handoff: Baselines and Learned H₄ Representation

**Status:** Steps 10–15 are implemented and checked on the frozen **validation block \(q=1.36\)–\(1.44\)**. Training used only the 44 training references. Validation references guided checkpoint, architecture, and initialization choices. **No test FCI state or energy was used.** The test-input file contains only geometry and Hamiltonian data, and the final [audit](phase3_4_audit.py) passed.

## What each step produced

| Step | Result | Report and manual check |
| --- | --- | --- |
| 10: Simple baselines | Nearest-state validation mean energy error **0.0791 mHa**; coefficient interpolation **0.00102 mHa** | [Step 10 report](Phase_3_Step_10_Baseline_Report.md) |
| 11: Linear energy solver | At \(r=2\), validation mean error **0.1288 mHa**; at \(r=4\), **0.000000321 mHa** | [Step 11 report](Phase_3_Step_11_Linear_Solver_Report.md) |
| 12: Direct predictor | Hidden width **16** selected across three seeds; their validation mean errors are **0.00062–0.00091 mHa** | [Step 12 report](Phase_3_Step_12_Direct_Predictor_Report.md) |
| 13: Autoencoders | Nine models trained at \(r=2,4,8\) and seeds 11, 23, 37; normalized reconstructions saved | [Step 13 report](Phase_4_Step_13_Autoencoder_Report.md) |
| 14: Oracle manifold check | At \(r=2\), AE median reconstruction error across seeds **0.000577 mHa**, versus linear oracle projection **0.1403 mHa** | [Step 14 report](Phase_4_Step_14_Manifold_Report.md) |
| 15: Latent start | **Interpolation of training latent codes** selected; primary \(r=2\) starting error **0.00107 mHa** on validation | [Step 15 report](Phase_4_Step_15_Initialization_Report.md) |

The Step 14 AE numbers are **oracle reconstructions**: the encoder was given the validation FCI state. They show representation quality, not reference-free prediction. Step 15 uses only training states and the new geometry to construct a starting latent vector. Phase 5 will minimize the new Hamiltonian's energy from that start.

## Decisions now fixed for Phase 5

- **Primary latent dimension:** \(r=2\), the smallest predeclared dimension and the main compression test. Results at \(r=4\) and \(r=8\) remain required sensitivity comparisons.
- **Direct predictor:** hidden width 16, retaining all three fixed seeds. The [selection record](Phase_3_Step_12_Direct_Selected.json) names the saved models.
- **Latent initialization:** interpolate the two bracketing **training encodings** in q. The [selected protocol](Phase_4_Step_15_Selected_Protocol.json) applies this rule at all three \(r\) values.
- **Training schedule:** documented in [h4_neural_config.json](h4_neural_config.json). It was revised using validation curves before any test evaluation because the initial neural runs were still improving and had larger loss spikes.

The two interpolation-based latent starts differ only slightly on validation; the selected rule is a reproducible choice, not a demonstrated advantage. The autoencoder loss curves still have occasional spikes, so the best validation checkpoint is saved and all seeds remain in the analysis.

## How to rerun and review

From the project directory, rerun every step in order and then audit the outputs:

```bash
bash outputs/run_phase3_4.sh all
```

Or inspect one step at a time with `step10`, `step11`, `step12`, `step13`, `step14`, or `step15` in place of `all`. To check the existing outputs without retraining, run:

```bash
bash outputs/run_phase3_4.sh audit
```

The audit checks that every reported q belongs to validation, that the test-input view has no FCI labels, and that saved neural models reload with unit-norm outputs. Detailed per-geometry CSV files, figures, model weights, and manual review questions are linked from each step's report. Start with the plots in Steps 10, 11, 14, and 15; then inspect Step 13's training curves and Step 12's seed spread.

## Interpretation before moving on

This is a **smooth, one-parameter H₄ family**. Simple coefficient interpolation is already accurate, and the linear solver becomes nearly exact by \(r=4\). The nonlinear decoder has a clear *representation* advantage at \(r=2\) when it is handed the reference state. The remaining question is whether **reference-free energy minimization** can turn that compact representation into better predictions at unseen geometries, with acceptable runtime. Validation \(q=1.36\)–\(1.44\) is only one held-out block; final test blocks near \(q=1.2\) and \(q=1.6\) may behave differently.

**Next work:** Phase 5, Step 16: implement and gradient-check the normalized latent energy objective, using the frozen models and initialization rule. Then optimize on validation, freeze the full procedure, and only afterward evaluate the test references.
