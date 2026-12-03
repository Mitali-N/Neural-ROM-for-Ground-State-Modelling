"""Solve the molecular energy problem in training-only linear subspaces.

Run: bash outputs/run_phase3_4.sh step11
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
from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
TRAIN = HERE / "Phase_2_Step_9_Training_View.npz"
VALIDATION = HERE / "Phase_2_Step_9_Validation_View.npz"
CSV_PATH = HERE / "Phase_3_Step_11_Linear_Validation.csv"
PLOT_PATH = HERE / "Phase_3_Step_11_Linear_Validation.png"
REPORT_PATH = HERE / "Phase_3_Step_11_Linear_Solver_Report.md"


def solve_in_subspace(hamiltonian: np.ndarray,
                      orthonormal_basis: np.ndarray) -> np.ndarray:
    projected = np.einsum("ia,ij,jb->ab", orthonormal_basis, hamiltonian,
                          orthonormal_basis, optimize=False)
    projected = 0.5 * (projected + projected.T)
    _, eigenvectors = np.linalg.eigh(projected)
    state = np.einsum("ia,a->i", orthonormal_basis, eigenvectors[:, 0])
    return normalize_state(state)


def main() -> None:
    with np.load(TRAIN, allow_pickle=False) as train:
        training_states = train["aligned_fci_ground_coefficients"].reshape(44, -1)
        basis = train["uncentered_svd_basis"]
        singular_values = train["uncentered_svd_singular_values"]
    with np.load(VALIDATION, allow_pickle=False) as validation:
        q = validation["aspect_ratio_q"]
        hamiltonians = validation["total_hamiltonian_hartree"]
        references = validation["aligned_fci_ground_coefficients"].reshape(len(q), -1)
        energies = validation["fci_ground_energy_hartree"]

    basis_overlap = np.einsum("ia,ib->ab", basis, basis, optimize=False)
    if not np.allclose(basis_overlap, np.eye(basis.shape[1]), atol=1e-10):
        raise RuntimeError("Training SVD basis is not orthonormal")
    training_coordinates = np.einsum("ia,ji->ja", basis, training_states,
                                     optimize=False)
    reconstructed = np.einsum("ia,ja->ji", basis, training_coordinates,
                               optimize=False)
    if not np.allclose(reconstructed, training_states, atol=1e-9):
        raise RuntimeError("Stored SVD basis does not span training states")

    dimensions = CONFIG["models"]["reduced_dimensions"]
    all_rows = []
    summaries = {}
    for r in dimensions:
        subspace = basis[:, :r]
        rows = []
        for index, value in enumerate(q):
            started = time.perf_counter()
            prediction = solve_in_subspace(hamiltonians[index], subspace)
            elapsed_ms = 1000 * (time.perf_counter() - started)
            metrics = score_state(hamiltonians[index], references[index],
                                  energies[index], prediction)
            row = {"reduced_dimension": r, "q": f"{value:.2f}", **metrics,
                   "prediction_time_milliseconds": elapsed_ms}
            rows.append(row)
            all_rows.append(row)
        summaries[r] = {**summarize(rows),
                        "median_prediction_time_milliseconds": float(np.median(
                            [row["prediction_time_milliseconds"] for row in rows]
                        ))}
    for index in range(len(q)):
        method_energies = [all_rows[k * len(q) + index]["predicted_energy_hartree"]
                           for k in range(len(dimensions))]
        if np.any(np.diff(method_energies) > 1e-8):
            raise RuntimeError(f"Reduced energy rose with dimension at q={q[index]:.2f}")

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for r in dimensions:
        rows = [row for row in all_rows if row["reduced_dimension"] == r]
        axes[0].plot(q, [row["absolute_energy_error_millihartree"] for row in rows],
                     "o-", label=f"r={r}")
        axes[1].plot(q, [row["fidelity"] for row in rows], "o-", label=f"r={r}")
    axes[0].set_ylabel("Absolute energy error (mHa)")
    axes[1].set_ylabel("State fidelity")
    axes[1].set_xlabel("Rectangle aspect ratio q")
    axes[0].legend(frameon=False, ncol=3)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Step 11: projected linear solver on validation geometries")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    table = ""
    for r in dimensions:
        result = summaries[r]
        captured = float(np.sum(singular_values[:r] ** 2) /
                         np.sum(singular_values ** 2))
        table += (f"| {r} | {captured:.12f} | "
                  f"{result['mean_energy_error_millihartree']:.9f} | "
                  f"{result['maximum_energy_error_millihartree']:.9f} | "
                  f"{result['median_fidelity']:.12f} | "
                  f"{result['minimum_fidelity']:.12f} | "
                  f"{result['median_prediction_time_milliseconds']:.4f} |\n")
    report = f"""# Phase 3 Step 11: Linear Reduced-Space Energy Solver

The linear trial space is the span of the first \(r\) columns of the **uncentered SVD basis fitted on training FCI states only** in Step 9. At each validation geometry, the new Hamiltonian is projected into that space, its lowest eigenpair is solved, and the resulting 36-component state is normalized. This is a physics-based reduced solver: it minimizes energy over the selected linear subspace.

| r | Training squared norm captured | Validation mean energy error (mHa) | Maximum error (mHa) | Median fidelity | Minimum fidelity | Median solve time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}
![Linear reduced-space validation results](Phase_3_Step_11_Linear_Validation.png)

The [per-geometry CSV](Phase_3_Step_11_Linear_Validation.csv) includes all nine validation predictions at every \(r\). No test FCI references were read. The timing column covers matrix projection, the small eigenproblem, and state reconstruction; it excludes one-time SVD fitting and Hamiltonian generation.

## Your manual check

1. Confirm that increasing \(r\) does not raise the minimum energy beyond numerical tolerance. Larger subspaces contain smaller ones, so their variational minimum should be no worse.
2. Compare energy error and fidelity. A small energy error need not guarantee the state is equally accurate.
3. Compare this solver with Step 10 coefficient interpolation. The linear solver uses the **new Hamiltonian**; interpolation does not.

**Caveat:** Equal \(r\) will later mean the same nominal reduced coordinate count for linear and nonlinear methods, not equal expressiveness. Validation results guide model choices; final test results remain sealed until the complete prediction protocol is fixed.

**Step status:** Linear reduced-space solver implemented and evaluated on validation.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved {CSV_PATH}, {PLOT_PATH}, and {REPORT_PATH}")
    for r, result in summaries.items():
        print(f"r={r}: MAE={result['mean_energy_error_millihartree']:.9f} mHa, "
              f"median fidelity={result['median_fidelity']:.12f}")


if __name__ == "__main__":
    main()
