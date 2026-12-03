"""Reference-free latent starting points from training geometries only."""

from __future__ import annotations

import numpy as np

from h4_model_metrics import normalize_state
from h4_neural import StateNetwork


RULES = (
    "nearest_training_code",
    "interpolated_training_codes",
    "encode_interpolated_training_state",
)


def latent_start(rule: str, q: float, model: StateNetwork,
                 training_q: np.ndarray, training_states: np.ndarray,
                 training_codes: np.ndarray) -> np.ndarray:
    """Return z using q and training data, never a target FCI state."""
    if rule not in RULES:
        raise ValueError(f"Unknown latent-start rule: {rule}")
    if not training_q[0] <= q <= training_q[-1]:
        raise ValueError("Latent interpolation requires q inside training range")
    if rule == "nearest_training_code":
        index = int(np.argmin(np.abs(training_q - q)))
        return training_codes[index].copy()

    right = int(np.searchsorted(training_q, q, side="right"))
    if right == 0 or right == len(training_q):
        raise ValueError("No training points on both sides of q")
    left = right - 1
    fraction = (q - training_q[left]) / (training_q[right] - training_q[left])
    if rule == "interpolated_training_codes":
        return ((1 - fraction) * training_codes[left]
                + fraction * training_codes[right])
    interpolated_state = normalize_state(
        (1 - fraction) * training_states[left]
        + fraction * training_states[right]
    )
    return model.encode(interpolated_state[None, :])[0]
