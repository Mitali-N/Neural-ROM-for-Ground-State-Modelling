"""Train geometry-to-state neural predictors on training geometries only.

Run: bash outputs/run_phase3_4.sh step12
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from h4_model_metrics import score_state, summarize
from h4_neural import StateNetwork, check_gradient, train_model
from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"
TRAIN = HERE / "Phase_2_Step_9_Training_View.npz"
VALIDATION = HERE / "Phase_2_Step_9_Validation_View.npz"
NEURAL_CONFIG = json.loads((HERE / "h4_neural_config.json").read_text())
CSV_PATH = HERE / "Phase_3_Step_12_Direct_Validation.csv"
RUNS_PATH = HERE / "Phase_3_Step_12_Direct_Runs.csv"
SELECTED_PATH = HERE / "Phase_3_Step_12_Direct_Selected.json"
PLOT_PATH = HERE / "Phase_3_Step_12_Direct_Validation.png"
REPORT_PATH = HERE / "Phase_3_Step_12_Direct_Predictor_Report.md"


def main() -> None:
    gradient_error = check_gradient()
    if gradient_error > 1e-5:
        raise RuntimeError(f"Neural gradient check failed: {gradient_error}")
    with np.load(TRAIN, allow_pickle=False) as train:
        train_x = train["standardized_q"][:, None]
        train_states = train["aligned_fci_ground_coefficients"].reshape(len(train_x), -1)
    with np.load(VALIDATION, allow_pickle=False) as validation:
        validation_q = validation["aspect_ratio_q"]
        validation_x = validation["standardized_q"][:, None]
        validation_states = validation["aligned_fci_ground_coefficients"].reshape(
            len(validation_q), -1
        )
        hamiltonians = validation["total_hamiltonian_hartree"]
        energies = validation["fci_ground_energy_hartree"]

    settings = NEURAL_CONFIG["direct_predictor"]
    seeds = CONFIG["models"]["training_seeds"]
    MODEL_DIR.mkdir(exist_ok=True)
    run_rows = []
    detail_rows = []
    for width in settings["hidden_widths"]:
        for seed in seeds:
            model = StateNetwork([1, width, 36], ["tanh", "linear"], seed)
            training = train_model(
                model, train_x, train_states, validation_x, validation_states,
                steps=settings["training_steps"],
                learning_rate=settings["learning_rate"],
                weight_decay=settings["weight_decay"],
                validation_every=settings["validation_every"],
                patience_checks=settings["patience_checks"],
            )
            model_path = MODEL_DIR / f"direct_h{width}_seed{seed}.npz"
            model.save(model_path, model_kind="direct_predictor", seed=seed,
                       hidden_width=width, best_step=training["best_step"])
            predictions = model.predict(validation_x)
            scored = []
            for index, q in enumerate(validation_q):
                metrics = score_state(hamiltonians[index], validation_states[index],
                                      energies[index], predictions[index])
                scored.append(metrics)
                detail_rows.append({"hidden_width": width, "seed": seed,
                                    "q": f"{q:.2f}", **metrics})
            summary = summarize(scored)
            run_rows.append({
                "hidden_width": width,
                "seed": seed,
                "best_step": training["best_step"],
                "final_step": training["final_step"],
                "training_time_seconds": training["elapsed_seconds"],
                "training_loss": model.loss(train_x, train_states),
                "validation_loss": training["best_validation_loss"],
                **summary,
                "model_file": model_path.name,
            })
            print(f"h={width}, seed={seed}: val loss={training['best_validation_loss']:.4e}, "
                  f"MAE={summary['mean_energy_error_millihartree']:.4f} mHa", flush=True)

    with RUNS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(run_rows[0].keys()))
        writer.writeheader()
        writer.writerows(run_rows)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    average_loss = {width: float(np.mean([
        row["validation_loss"] for row in run_rows if row["hidden_width"] == width
    ])) for width in settings["hidden_widths"]}
    selected_width = min(average_loss, key=average_loss.get)
    selected = {
        "selection_rule": "lowest mean validation coefficient reconstruction loss across the three fixed seeds",
        "selected_hidden_width": selected_width,
        "seeds_retained": seeds,
        "selected_model_files": [f"direct_h{selected_width}_seed{seed}.npz" for seed in seeds],
        "test_references_used": False,
    }
    SELECTED_PATH.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for seed in seeds:
        rows = [row for row in detail_rows if row["hidden_width"] == selected_width
                and row["seed"] == seed]
        axes[0].plot(validation_q,
                     [row["absolute_energy_error_millihartree"] for row in rows],
                     "o-", label=f"seed {seed}")
        axes[1].plot(validation_q, [row["fidelity"] for row in rows], "o-",
                     label=f"seed {seed}")
    axes[0].set_ylabel("Absolute energy error (mHa)")
    axes[1].set_ylabel("State fidelity")
    selected_fidelities = [row["fidelity"] for row in detail_rows
                           if row["hidden_width"] == selected_width]
    axes[1].set_ylim(min(selected_fidelities) - 2e-6, 1.000001)
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.6f"))
    axes[1].set_xlabel("Rectangle aspect ratio q")
    axes[0].legend(frameon=False, ncol=3)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(f"Step 12: direct neural prediction, selected hidden width {selected_width}")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    table = ""
    for row in run_rows:
        table += (f"| {row['hidden_width']} | {row['seed']} | {row['best_step']} | "
                  f"{row['validation_loss']:.3e} | "
                  f"{row['mean_energy_error_millihartree']:.6f} | "
                  f"{row['median_fidelity']:.9f} | "
                  f"{row['training_time_seconds']:.2f} |\n")
    report = f"""# Phase 3 Step 12: Direct Geometry-to-State Predictor

A small neural network maps standardized geometry \(q\) directly to a **normalized 36-coefficient state**. It is trained on the 44 aligned training states with full-batch Adam and validation-based early stopping. This method does not use the new Hamiltonian to *produce* its prediction; the Hamiltonian is used afterward to evaluate the predicted energy. The implementation uses NumPy from the pinned reference environment, so no extra neural framework is required.

**Training schedule:** {NEURAL_CONFIG['revision_note']} The final direct runs use learning rate {settings['learning_rate']} for at most {settings['training_steps']} steps, with validation every {settings['validation_every']} steps.

Before training, analytic gradients were compared with finite differences; the worst relative difference was **{gradient_error:.3e}**. Two predeclared hidden widths and all three predeclared seeds were evaluated:

| Hidden width | Seed | Best training step | Validation coefficient loss | Validation mean energy error (mHa) | Median fidelity | Training time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}
The selected hidden width is **{selected_width}**, using the lowest *mean validation coefficient loss across all three seeds*. All three models at that width are retained; no best seed is singled out. See the [selection record](Phase_3_Step_12_Direct_Selected.json), [run table](Phase_3_Step_12_Direct_Runs.csv), [per-geometry results](Phase_3_Step_12_Direct_Validation.csv), and saved weights under `outputs/models/`.

![Direct predictor validation results](Phase_3_Step_12_Direct_Validation.png)

## Your manual check

1. Compare training and validation coefficient loss in the run table. A large gap suggests overfitting.
2. Inspect the spread across seeds in the plot; one unusually good seed should not determine the conclusion.
3. Compare the selected predictor's energy error with the Step 10 and Step 11 validation baselines.

**Caveat:** A direct coefficient predictor can have good state fidelity but still miss small energy differences, or vice versa. The displayed validation results are for model development only. No test FCI reference was loaded or used for architecture selection.

**Step status:** Direct predictor trained, checked, and selected using validation only.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Selected hidden width {selected_width}; saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
