"""Select a reference-free latent initialization rule on validation only.

Run: bash outputs/run_phase3_4.sh step15
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h4_latent_initialization import RULES, latent_start
from h4_model_metrics import score_state, summarize
from h4_neural import StateNetwork
from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
TRAIN = HERE / "Phase_2_Step_9_Training_View.npz"
VALIDATION = HERE / "Phase_2_Step_9_Validation_View.npz"
NEURAL_CONFIG = json.loads((HERE / "h4_neural_config.json").read_text())
CSV_PATH = HERE / "Phase_4_Step_15_Initialization_Validation.csv"
SUMMARY_PATH = HERE / "Phase_4_Step_15_Initialization_Summary.csv"
SELECTED_PATH = HERE / "Phase_4_Step_15_Selected_Protocol.json"
STATES_PATH = HERE / "Phase_4_Step_15_Selected_Validation_Starts.npz"
PLOT_PATH = HERE / "Phase_4_Step_15_Initialization_Comparison.png"
REPORT_PATH = HERE / "Phase_4_Step_15_Initialization_Report.md"


def main() -> None:
    with np.load(TRAIN, allow_pickle=False) as train:
        train_q = train["aspect_ratio_q"]
        train_states = train["aligned_fci_ground_coefficients"].reshape(len(train_q), -1)
    with np.load(VALIDATION, allow_pickle=False) as validation:
        q = validation["aspect_ratio_q"]
        hamiltonians = validation["total_hamiltonian_hartree"]
        references = validation["aligned_fci_ground_coefficients"].reshape(len(q), -1)
        energies = validation["fci_ground_energy_hartree"]

    dimensions = CONFIG["models"]["reduced_dimensions"]
    seeds = CONFIG["models"]["training_seeds"]
    width = NEURAL_CONFIG["autoencoder"]["hidden_width"]
    primary_r = min(dimensions)  # Maximum compression; selected before test.
    rows = []
    summaries = []
    selected_starts = []
    for r in dimensions:
        for seed in seeds:
            model = StateNetwork.load(HERE / "models" /
                                      f"ae_r{r}_h{width}_seed{seed}.npz")
            training_codes = model.encode(train_states)
            for rule in RULES:
                rule_rows = []
                for index, value in enumerate(q):
                    z = latent_start(rule, float(value), model, train_q,
                                     train_states, training_codes)
                    prediction = model.decode(z[None, :])[0]
                    metrics = score_state(hamiltonians[index], references[index],
                                          energies[index], prediction)
                    row = {"r": r, "seed": seed, "rule": rule,
                           "q": f"{value:.2f}", **metrics}
                    rows.append(row)
                    rule_rows.append(row)
                result = summarize(rule_rows)
                summaries.append({"r": r, "seed": seed, "rule": rule,
                                  **result})

    # The same rule is chosen across all three seeds at the primary r=2.
    scores = {rule: float(np.median([
        item["mean_energy_error_millihartree"] for item in summaries
        if item["r"] == primary_r and item["rule"] == rule
    ])) for rule in RULES}
    selected_rule = min(scores, key=scores.get)
    for seed in seeds:
        model = StateNetwork.load(HERE / "models" /
                                  f"ae_r{primary_r}_h{width}_seed{seed}.npz")
        training_codes = model.encode(train_states)
        for value in q:
            z = latent_start(selected_rule, float(value), model, train_q,
                             train_states, training_codes)
            selected_starts.append((seed, float(value), z, model.decode(z[None, :])[0]))

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    np.savez_compressed(
        STATES_PATH,
        primary_r=np.array(primary_r),
        selected_rule=np.array(selected_rule),
        seed=np.array([item[0] for item in selected_starts]),
        aspect_ratio_q=np.array([item[1] for item in selected_starts]),
        initial_latent_coordinates=np.array([item[2] for item in selected_starts]),
        initial_decoded_states=np.array([item[3] for item in selected_starts]),
    )
    selected = {
        "primary_latent_dimension": primary_r,
        "primary_dimension_reason": "smallest predeclared r, giving the strongest compression; r=4 and r=8 remain required sensitivity comparisons",
        "selected_initialization_rule": selected_rule,
        "apply_selected_rule_to_dimensions": dimensions,
        "selection_metric": "median across the three fixed seeds of mean validation energy error before latent optimization at r=2",
        "validation_rule_scores_millihartree": scores,
        "training_seeds": seeds,
        "test_fci_references_used": False,
        "rule_module": "h4_latent_initialization.py",
    }
    SELECTED_PATH.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for rule in RULES:
        medians = []
        for index in range(len(q)):
            errors = [row["absolute_energy_error_millihartree"] for row in rows
                      if row["r"] == primary_r and row["rule"] == rule
                      and float(row["q"]) == round(float(q[index]), 2)]
            medians.append(float(np.median(errors)))
        ax.plot(q, medians, "o-", label=rule.replace("_", " "))
    ax.set_xlabel("Rectangle aspect ratio q")
    ax.set_ylabel("Median starting energy error (mHa)")
    ax.set_yscale("log")
    ax.set_title(f"Step 15: reference-free latent starts at r={primary_r}")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    table = ""
    for rule in RULES:
        per_seed = [item for item in summaries if item["r"] == primary_r
                    and item["rule"] == rule]
        med_fidelity = float(np.median([item["median_fidelity"] for item in per_seed]))
        table += (f"| {rule.replace('_', ' ')} | {scores[rule]:.6f} | "
                  f"{med_fidelity:.9f} |\n")
    report = f"""# Phase 4 Step 15: Reference-Free Latent Initialization

At a new geometry, the autoencoder's encoder cannot receive the unknown FCI state. Three starting rules were therefore evaluated using **only the new q and training states/codes**: copy the nearest training code, linearly interpolate the two bracketing training codes, or interpolate the two training coefficient vectors and encode that normalized interpolation. The decoded starting state is normalized before energy evaluation. Validation FCI states are used only to compare these rules and choose one; no target FCI state enters the starting-point function.

The primary compression dimension is **\(r={primary_r}\)**, the smallest predeclared dimension. The smoother, nearly saturated \(r=4\) and \(r=8\) cases remain required sensitivity results. Rule selection used the **median across all three fixed seeds of mean validation starting-energy error at \(r=2\)**:

| Starting rule | Median across seeds of mean energy error (mHa) | Median across seeds of median fidelity |
| --- | ---: | ---: |
{table}
**Selected rule:** `{selected_rule}`. It is frozen in the [selected protocol](Phase_4_Step_15_Selected_Protocol.json) for later test-time energy minimization. All dimensions, seeds, rules, and geometries appear in the [per-geometry CSV](Phase_4_Step_15_Initialization_Validation.csv) and [summary CSV](Phase_4_Step_15_Initialization_Summary.csv). The chosen validation starting vectors and decoded states are saved in [the start-state file](Phase_4_Step_15_Selected_Validation_Starts.npz).

The two interpolation-based rules are very close on validation. This selection is a reproducible procedural choice, **not** evidence that latent-coordinate interpolation is meaningfully superior. The same frozen rule will be used at \(r=2,4,8\) in the later optimization comparison.

![Reference-free latent starting-point comparison](Phase_4_Step_15_Initialization_Comparison.png)

## Your manual check

1. Trace the selected rule in [h4_latent_initialization.py](h4_latent_initialization.py): it receives q, training q, training states, and their encoded coordinates. It never receives a validation or test FCI state.
2. Compare this report with Step 14. Oracle reconstruction should usually be better than a reference-free start because the oracle encoder receives the answer.
3. Look at variability across seeds in the summary CSV. The selected rule is fixed for the later optimization; a lucky single seed was not selected.

**Caveat:** These are **starting** energies, not energy-minimized predictions. A poor initial state can sometimes improve through latent optimization, but nonlinear optimization can also get stuck. Step 17 will log convergence and sensitivity to initialization. No test Hamiltonian or test reference was used to choose this rule.

**Step status:** Reference-free initialization rule selected on validation and frozen for Phase 5.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Selected {selected_rule} at primary r={primary_r}")
    for rule, value in scores.items():
        print(f"{rule}: median-seed validation starting MAE {value:.6f} mHa")
    print(f"Saved {SELECTED_PATH}, {CSV_PATH}, {SUMMARY_PATH}, {PLOT_PATH}, and {REPORT_PATH}")


if __name__ == "__main__":
    main()
