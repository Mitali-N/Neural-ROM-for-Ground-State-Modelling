"""Train normalized wavefunction autoencoders at r=2,4,8.

Run: bash outputs/run_phase3_4.sh step13
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h4_model_metrics import score_state, summarize
from h4_neural import StateNetwork, check_autoencoder_gradient, train_model
from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"
TRAIN = HERE / "Phase_2_Step_9_Training_View.npz"
VALIDATION = HERE / "Phase_2_Step_9_Validation_View.npz"
NEURAL_CONFIG = json.loads((HERE / "h4_neural_config.json").read_text())
RUNS_PATH = HERE / "Phase_4_Step_13_Autoencoder_Runs.csv"
HISTORY_PATH = HERE / "Phase_4_Step_13_Training_History.csv"
PLOT_PATH = HERE / "Phase_4_Step_13_Training_Curves.png"
REPORT_PATH = HERE / "Phase_4_Step_13_Autoencoder_Report.md"


def score_reconstruction(model: StateNetwork, states: np.ndarray,
                         hamiltonians: np.ndarray,
                         energies: np.ndarray) -> dict[str, float]:
    predictions = model.predict(states)
    rows = [score_state(hamiltonians[i], states[i], energies[i], predictions[i])
            for i in range(len(states))]
    return summarize(rows)


def main() -> None:
    gradient_error = check_autoencoder_gradient()
    if gradient_error > 1e-5:
        raise RuntimeError(f"Autoencoder gradient check failed: {gradient_error}")
    with np.load(TRAIN, allow_pickle=False) as train:
        train_states = train["aligned_fci_ground_coefficients"].reshape(44, -1)
        train_hamiltonians = train["total_hamiltonian_hartree"]
        train_energies = train["fci_ground_energy_hartree"]
    with np.load(VALIDATION, allow_pickle=False) as validation:
        validation_states = validation["aligned_fci_ground_coefficients"].reshape(9, -1)
        validation_hamiltonians = validation["total_hamiltonian_hartree"]
        validation_energies = validation["fci_ground_energy_hartree"]

    settings = NEURAL_CONFIG["autoencoder"]
    width = settings["hidden_width"]
    dimensions = CONFIG["models"]["reduced_dimensions"]
    seeds = CONFIG["models"]["training_seeds"]
    MODEL_DIR.mkdir(exist_ok=True)
    rows = []
    histories = []
    for r in dimensions:
        for seed in seeds:
            model = StateNetwork([36, width, r, width, 36],
                                 ["tanh", "linear", "tanh", "linear"], seed)
            training = train_model(
                model, train_states, train_states,
                validation_states, validation_states,
                steps=settings["training_steps"],
                learning_rate=settings["learning_rate"],
                weight_decay=settings["weight_decay"],
                validation_every=settings["validation_every"],
                patience_checks=settings["patience_checks"],
            )
            path = MODEL_DIR / f"ae_r{r}_h{width}_seed{seed}.npz"
            model.save(path, model_kind="autoencoder", latent_dimension=r,
                       hidden_width=width, seed=seed,
                       best_step=training["best_step"])
            train_metrics = score_reconstruction(model, train_states,
                                                 train_hamiltonians, train_energies)
            validation_metrics = score_reconstruction(
                model, validation_states, validation_hamiltonians, validation_energies
            )
            rows.append({
                "latent_dimension": r,
                "seed": seed,
                "best_step": training["best_step"],
                "final_step": training["final_step"],
                "training_time_seconds": training["elapsed_seconds"],
                "training_coefficient_loss": model.loss(train_states, train_states),
                "validation_coefficient_loss": training["best_validation_loss"],
                "training_mean_energy_error_millihartree": train_metrics["mean_energy_error_millihartree"],
                "validation_mean_energy_error_millihartree": validation_metrics["mean_energy_error_millihartree"],
                "validation_median_fidelity": validation_metrics["median_fidelity"],
                "validation_minimum_fidelity": validation_metrics["minimum_fidelity"],
                "model_file": path.name,
            })
            for step, train_loss, validation_loss in training["history"]:
                histories.append({"latent_dimension": r, "seed": seed,
                                  "step": int(step), "training_loss": train_loss,
                                  "validation_loss": validation_loss})
            print(f"r={r}, seed={seed}: val loss={training['best_validation_loss']:.3e}, "
                  f"oracle MAE={validation_metrics['mean_energy_error_millihartree']:.5f} mHa",
                  flush=True)

    with RUNS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(histories[0].keys()))
        writer.writeheader()
        writer.writerows(histories)

    fig, axes = plt.subplots(1, len(dimensions), figsize=(12, 3.5), sharey=True)
    for ax, r in zip(axes, dimensions):
        for seed in seeds:
            history = [row for row in histories if row["latent_dimension"] == r
                       and row["seed"] == seed]
            ax.plot([row["step"] for row in history],
                    [row["validation_loss"] for row in history],
                    label=f"seed {seed}")
        ax.set_yscale("log")
        ax.set_title(f"r={r}")
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Validation reconstruction loss")
    axes[-1].legend(fontsize=8, frameon=False)
    fig.suptitle("Step 13: autoencoder validation reconstruction")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    table = ""
    for row in rows:
        table += (f"| {row['latent_dimension']} | {row['seed']} | {row['best_step']} | "
                  f"{row['training_coefficient_loss']:.3e} | "
                  f"{row['validation_coefficient_loss']:.3e} | "
                  f"{row['validation_mean_energy_error_millihartree']:.6f} | "
                  f"{row['validation_median_fidelity']:.9f} |\n")
    report = f"""# Phase 4 Step 13: Nonlinear Wavefunction Autoencoders

Autoencoders were trained to compress each **36-component, unit-normalized FCI state** into a latent vector of dimension \(r=2,4,8\), then decode it back to a normalized state. Each uses a 16-unit tanh hidden layer on both sides of a linear bottleneck and is fitted on the 44 training states. The decoder's final normalization keeps reconstructed trial states physical as unit vectors. Training uses full-batch Adam and validation-based checkpoint selection.

**Training schedule:** {NEURAL_CONFIG['revision_note']} The final autoencoder runs use learning rate {settings['learning_rate']} for at most {settings['training_steps']} steps, with validation every {settings['validation_every']} steps.

The analytic autoencoder gradient passed a finite-difference check with worst relative difference **{gradient_error:.3e}**. All three fixed seeds were trained at every \(r\):

| r | Seed | Best step | Training coefficient loss | Validation coefficient loss | Validation reconstruction energy error (mHa) | Median reconstruction fidelity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}
![Autoencoder training curves](Phase_4_Step_13_Training_Curves.png)

The [run table](Phase_4_Step_13_Autoencoder_Runs.csv) includes training time and minimum fidelity. The [training history](Phase_4_Step_13_Training_History.csv) contains the loss curves, and all nine weight files are saved under `outputs/models/`.

The loss curves retain occasional short spikes during Adam training. The reported models are the **lowest-validation-loss checkpoints**, saved before any later spike. This remaining optimizer sensitivity is one reason to report all seeds.

## Your manual check

1. Compare training and validation coefficient losses. Watch for a validation curve that turns upward while training continues to improve.
2. Check the spread across seeds and dimensions. Do not infer superiority from one best seed.
3. Distinguish reconstruction from prediction: for validation, the encoder receives the **reference FCI state**. These numbers diagnose the learned manifold and are not the reference-free held-out method.

**Caveat:** A low coefficient loss does not by itself prove low energy error, so both are shown. The tiny dataset can make training sensitive to initialization. Step 14 compares these reconstruction diagnostics with linear spaces at the same nominal \(r\), and Step 15 builds a reference-free latent starting point.

**Step status:** All preselected autoencoders trained and checked on validation.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved {RUNS_PATH}, {HISTORY_PATH}, {PLOT_PATH}, and {REPORT_PATH}")


if __name__ == "__main__":
    main()
