"""Compare oracle autoencoder reconstructions with linear projections.

Run: bash outputs/run_phase3_4.sh step14
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h4_model_metrics import normalize_state, score_state, summarize
from h4_neural import StateNetwork
from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
TRAIN = HERE / "Phase_2_Step_9_Training_View.npz"
VALIDATION = HERE / "Phase_2_Step_9_Validation_View.npz"
LINEAR_CSV = HERE / "Phase_3_Step_11_Linear_Validation.csv"
NEURAL_CONFIG = json.loads((HERE / "h4_neural_config.json").read_text())
CSV_PATH = HERE / "Phase_4_Step_14_Oracle_Validation.csv"
PLOT_PATH = HERE / "Phase_4_Step_14_Manifold_Comparison.png"
REPORT_PATH = HERE / "Phase_4_Step_14_Manifold_Report.md"


def linear_projection(basis: np.ndarray, state: np.ndarray) -> np.ndarray:
    coordinates = np.einsum("ia,i->a", basis, state, optimize=False)
    return normalize_state(np.einsum("ia,a->i", basis, coordinates,
                                     optimize=False))


def main() -> None:
    with np.load(TRAIN, allow_pickle=False) as train:
        basis = train["uncentered_svd_basis"]
        train_states = train["aligned_fci_ground_coefficients"].reshape(44, -1)
        train_hamiltonians = train["total_hamiltonian_hartree"]
        train_energies = train["fci_ground_energy_hartree"]
    with np.load(VALIDATION, allow_pickle=False) as validation:
        q = validation["aspect_ratio_q"]
        states = validation["aligned_fci_ground_coefficients"].reshape(len(q), -1)
        hamiltonians = validation["total_hamiltonian_hartree"]
        energies = validation["fci_ground_energy_hartree"]
    gaps = np.array([np.linalg.eigvalsh(h)[1] - np.linalg.eigvalsh(h)[0]
                     for h in hamiltonians])
    dimensions = CONFIG["models"]["reduced_dimensions"]
    seeds = CONFIG["models"]["training_seeds"]
    width = NEURAL_CONFIG["autoencoder"]["hidden_width"]

    with LINEAR_CSV.open(newline="", encoding="utf-8") as file:
        linear_solver_rows = list(csv.DictReader(file))

    rows = []
    summary_rows = []
    for r in dimensions:
        subspace = basis[:, :r]
        linear_metrics = []
        for index, value in enumerate(q):
            projected = linear_projection(subspace, states[index])
            metrics = score_state(hamiltonians[index], states[index],
                                  energies[index], projected)
            linear_metrics.append(metrics)
            rows.append({"method": "linear_oracle_projection", "r": r,
                         "seed": "", "q": f"{value:.2f}",
                         "first_gap_millihartree": 1000 * gaps[index], **metrics})
            solver_energy = next(float(row["predicted_energy_hartree"])
                                 for row in linear_solver_rows
                                 if int(row["reduced_dimension"]) == r
                                 and float(row["q"]) == round(float(value), 2))
            if solver_energy > metrics["predicted_energy_hartree"] + 1e-8:
                raise RuntimeError("Linear variational solver worse than oracle projection")
        linear_summary = summarize(linear_metrics)

        ae_summaries = []
        for seed in seeds:
            model = StateNetwork.load(HERE / "models" /
                                      f"ae_r{r}_h{width}_seed{seed}.npz")
            train_predictions = model.predict(train_states)
            train_metrics = [score_state(train_hamiltonians[i], train_states[i],
                                         train_energies[i], train_predictions[i])
                             for i in range(len(train_states))]
            predictions = model.predict(states)  # Oracle: encoder sees FCI states.
            validation_metrics = []
            for index, value in enumerate(q):
                metrics = score_state(hamiltonians[index], states[index],
                                      energies[index], predictions[index])
                validation_metrics.append(metrics)
                rows.append({"method": "autoencoder_oracle_reconstruction",
                             "r": r, "seed": seed, "q": f"{value:.2f}",
                             "first_gap_millihartree": 1000 * gaps[index], **metrics})
            ae_summaries.append({"seed": seed, **summarize(validation_metrics),
                                 "training_mean_energy_error_millihartree":
                                 summarize(train_metrics)["mean_energy_error_millihartree"]})
        summary_rows.append({
            "r": r,
            "linear_projection_mean_energy_error_millihartree": linear_summary["mean_energy_error_millihartree"],
            "linear_projection_median_fidelity": linear_summary["median_fidelity"],
            "ae_median_across_seeds_mean_energy_error_millihartree": float(np.median(
                [item["mean_energy_error_millihartree"] for item in ae_summaries]
            )),
            "ae_range_mean_energy_error_millihartree": (
                min(item["mean_energy_error_millihartree"] for item in ae_summaries),
                max(item["mean_energy_error_millihartree"] for item in ae_summaries),
            ),
            "ae_median_across_seeds_median_fidelity": float(np.median(
                [item["median_fidelity"] for item in ae_summaries]
            )),
        })

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    x = np.arange(len(dimensions))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    linear_errors = [row["linear_projection_mean_energy_error_millihartree"]
                     for row in summary_rows]
    ae_errors = [row["ae_median_across_seeds_mean_energy_error_millihartree"]
                 for row in summary_rows]
    linear_infidelity = [1 - row["linear_projection_median_fidelity"]
                         for row in summary_rows]
    ae_infidelity = [1 - row["ae_median_across_seeds_median_fidelity"]
                     for row in summary_rows]
    axes[0].bar(x - 0.18, linear_errors, width=0.36, label="Linear projection")
    axes[0].bar(x + 0.18, ae_errors, width=0.36, label="AE encode/decode")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Mean validation energy error (mHa)")
    axes[1].bar(x - 0.18, np.maximum(linear_infidelity, 1e-16), width=0.36)
    axes[1].bar(x + 0.18, np.maximum(ae_infidelity, 1e-16), width=0.36)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Median validation infidelity (1 − fidelity)")
    for ax in axes:
        ax.set_xticks(x, [f"r={r}" for r in dimensions])
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Step 14: oracle representation diagnostics on validation")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    table = ""
    for row in summary_rows:
        low, high = row["ae_range_mean_energy_error_millihartree"]
        table += (f"| {row['r']} | "
                  f"{row['linear_projection_mean_energy_error_millihartree']:.9f} | "
                  f"{row['ae_median_across_seeds_mean_energy_error_millihartree']:.9f} "
                  f"({low:.9f}–{high:.9f}) | "
                  f"{row['linear_projection_median_fidelity']:.12f} | "
                  f"{row['ae_median_across_seeds_median_fidelity']:.12f} |\n")
    report = f"""# Phase 4 Step 14: Learned-Manifold Diagnostics

This is a **representation test**, not a prediction test. At each validation geometry, the autoencoder is handed the true FCI state, encodes it, and decodes a normalized reconstruction. The linear comparison is the normalized orthogonal projection of that same FCI state onto the training-only \(r\)-dimensional SVD subspace. Both are oracle diagnostics because both start from the reference state; neither can be used as the headline new-geometry predictor.

| r | Linear projection mean energy error (mHa) | AE median across seeds (range) (mHa) | Linear median fidelity | AE median across seeds fidelity |
| ---: | ---: | ---: | ---: | ---: |
{table}
![Oracle representation comparison](Phase_4_Step_14_Manifold_Comparison.png)

The [per-geometry table](Phase_4_Step_14_Oracle_Validation.csv) includes all three autoencoder seeds, their fidelities and energies, and the first excitation gap. Validation gaps run from **{1000*gaps.min():.3f} to {1000*gaps.max():.3f} mHa**, so there is no near-zero gap in this held-out block. Step 7 also found no abrupt coefficient jump there. Any local reconstruction deterioration is therefore more plausibly a model/training limitation than an unresolved state crossing, though this is an inference rather than a proof.

For each \(r\), the Step 11 projected linear energy solver was checked to have energy no higher than the corresponding oracle linear projection. That is required by its variational minimization over the same subspace.

## Your manual check

1. Read the word **oracle** carefully: validation FCI states were provided to both representation methods here.
2. Compare the linear and nonlinear results at the same \(r\). Which method represents this smooth H₄ state family more compactly?
3. Look at the per-geometry table for an outlier and compare its q with the excitation gap.

**Caveat:** The encoder's output need not be the best possible latent point on the decoder manifold, so this measures the trained encode/decode system rather than the mathematical optimum over all latent coordinates. Energy minimization at a new geometry is a later step and may improve on these reconstructions.

**Step status:** Oracle manifold diagnostic completed on validation; no test references used.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved {CSV_PATH}, {PLOT_PATH}, and {REPORT_PATH}")
    for row in summary_rows:
        print(f"r={row['r']}: linear oracle MAE="
              f"{row['linear_projection_mean_energy_error_millihartree']:.8f} mHa; "
              f"AE median MAE={row['ae_median_across_seeds_mean_energy_error_millihartree']:.8f} mHa")


if __name__ == "__main__":
    main()
