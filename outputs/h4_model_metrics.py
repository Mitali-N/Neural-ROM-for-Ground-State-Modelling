"""Common normalized-state metrics for the H4 model comparisons."""

from __future__ import annotations

import numpy as np


def normalize_state(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(state))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Prediction has zero or nonfinite norm")
    return state / norm


def score_state(hamiltonian: np.ndarray, reference_state: np.ndarray,
                reference_energy: float, prediction: np.ndarray) -> dict[str, float]:
    prediction = normalize_state(prediction)
    reference_state = normalize_state(reference_state)
    energy = float(np.einsum("i,ij,j->", prediction, hamiltonian, prediction))
    error = energy - float(reference_energy)
    if error < -1e-8:
        raise RuntimeError(f"Trial state energy below full FCI by {error:.3e} Ha")
    fidelity = float(abs(np.vdot(reference_state, prediction)) ** 2)
    if fidelity < -1e-10 or fidelity > 1 + 1e-10:
        raise RuntimeError(f"Invalid fidelity {fidelity}")
    return {
        "predicted_energy_hartree": energy,
        "absolute_energy_error_millihartree": abs(error) * 1000,
        "fidelity": min(1.0, max(0.0, fidelity)),
    }


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    errors = np.array([row["absolute_energy_error_millihartree"] for row in rows])
    fidelities = np.array([row["fidelity"] for row in rows])
    return {
        "mean_energy_error_millihartree": float(errors.mean()),
        "maximum_energy_error_millihartree": float(errors.max()),
        "median_fidelity": float(np.median(fidelities)),
        "minimum_fidelity": float(fidelities.min()),
    }
