"""Evaluate nearest-state and coefficient-interpolation baselines on validation.

Run: bash outputs/run_phase3_4.sh step10
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h4_model_metrics import normalize_state, score_state, summarize


HERE = Path(__file__).parent
TRAIN = HERE / "Phase_2_Step_9_Training_View.npz"
VALIDATION = HERE / "Phase_2_Step_9_Validation_View.npz"
CSV_PATH = HERE / "Phase_3_Step_10_Validation_Baselines.csv"
PLOT_PATH = HERE / "Phase_3_Step_10_Validation_Baselines.png"
REPORT_PATH = HERE / "Phase_3_Step_10_Baseline_Report.md"


def nearest_state(q: float, training_q: np.ndarray,
                  training_states: np.ndarray) -> np.ndarray:
    index = int(np.argmin(np.abs(training_q - q)))
    return normalize_state(training_states[index])


def interpolated_state(q: float, training_q: np.ndarray,
                       training_states: np.ndarray) -> np.ndarray:
    right = int(np.searchsorted(training_q, q, side="right"))
    if right == 0 or right == len(training_q):
        raise ValueError("Interpolation requires training points on both sides")
    left = right - 1
    fraction = (q - training_q[left]) / (training_q[right] - training_q[left])
    return normalize_state((1 - fraction) * training_states[left]
                           + fraction * training_states[right])


def main() -> None:
    with np.load(TRAIN, allow_pickle=False) as train:
        train_q = train["aspect_ratio_q"]
        train_states = train["aligned_fci_ground_coefficients"].reshape(len(train_q), -1)
    with np.load(VALIDATION, allow_pickle=False) as validation:
        validation_q = validation["aspect_ratio_q"]
        hamiltonians = validation["total_hamiltonian_hartree"]
        references = validation["aligned_fci_ground_coefficients"].reshape(len(validation_q), -1)
        reference_energies = validation["fci_ground_energy_hartree"]

    methods = {
        "nearest_training_state": nearest_state,
        "linear_coefficient_interpolation": interpolated_state,
    }
    all_rows = []
    summaries = {}
    for name, predict in methods.items():
        method_rows = []
        for index, q in enumerate(validation_q):
            started = time.perf_counter()
            prediction = predict(float(q), train_q, train_states)
            elapsed_ms = 1000 * (time.perf_counter() - started)
            metrics = score_state(hamiltonians[index], references[index],
                                  reference_energies[index], prediction)
            row = {"method": name, "q": f"{q:.2f}", **metrics,
                   "prediction_time_milliseconds": elapsed_ms}
            method_rows.append(row)
            all_rows.append(row)
        summaries[name] = {**summarize(method_rows),
                           "median_prediction_time_milliseconds": float(np.median(
                               [row["prediction_time_milliseconds"] for row in method_rows]
                           ))}

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name in methods:
        rows = [row for row in all_rows if row["method"] == name]
        label = "Nearest state" if name == "nearest_training_state" else "Coefficient interpolation"
        axes[0].plot(validation_q,
                     [row["absolute_energy_error_millihartree"] for row in rows],
                     "o-", label=label)
        axes[1].plot(validation_q, [row["fidelity"] for row in rows], "o-", label=label)
    axes[0].set_ylabel("Absolute energy error (mHa)")
    axes[1].set_ylabel("State fidelity")
    axes[1].set_xlabel("Rectangle aspect ratio q")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Step 10: simple baselines on validation geometries")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    table = ""
    for name, label in (("nearest_training_state", "Nearest training state"),
                        ("linear_coefficient_interpolation", "Coefficient interpolation")):
        result = summaries[name]
        table += (f"| {label} | {result['mean_energy_error_millihartree']:.6f} | "
                  f"{result['maximum_energy_error_millihartree']:.6f} | "
                  f"{result['median_fidelity']:.9f} | {result['minimum_fidelity']:.9f} | "
                  f"{result['median_prediction_time_milliseconds']:.4f} |\n")
    report = f"""# Phase 3 Step 10: Simple Prediction Baselines

Two deliberately simple methods were evaluated on the **nine validation geometries only**. Both copy coefficient values from the labeled Löwdin basis convention into the target geometry's coefficient coordinates, then normalize the predicted state. The nearest-state method selects the closest training q. Coefficient interpolation takes the weighted average of the two bracketing training states. Neither method uses the target FCI state to predict.

| Method | Mean energy error (mHa) | Maximum error (mHa) | Median fidelity | Minimum fidelity | Median prediction time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}
![Simple validation baselines](Phase_3_Step_10_Validation_Baselines.png)

The [per-geometry CSV](Phase_3_Step_10_Validation_Baselines.csv) shows all nine errors and fidelities. These are validation results for developing the methods; the test FCI answers remain unused. The tiny timing values measure only state construction, not Hamiltonian assembly or metric evaluation, and should be interpreted cautiously.

## Your manual check

1. Confirm the plotted validation q values lie only in the 1.36–1.44 validation block.
2. Compare the two methods. Interpolation should usually improve on copying a single state when the coefficient curve is smooth.
3. Notice whether either simple method is already very accurate. If so, later models need to earn their complexity.

**Caveat:** This coefficient interpolation is a diagnostic baseline, not a physics-based solver. Because the one-particle orbitals move with the atoms, combining their coefficient arrays is an approximation based on our chosen smooth orbital convention.

**Step status:** Validation baselines computed; review the plot and table.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved {CSV_PATH}, {PLOT_PATH}, and {REPORT_PATH}")
    for name, result in summaries.items():
        print(name, f"MAE={result['mean_energy_error_millihartree']:.6f} mHa, "
                    f"median fidelity={result['median_fidelity']:.9f}")


if __name__ == "__main__":
    main()
