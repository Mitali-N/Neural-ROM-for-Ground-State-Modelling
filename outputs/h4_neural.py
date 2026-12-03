"""Small NumPy neural networks for direct prediction and H4 autoencoding.

The implementation is intentionally dependency-light and stores plain arrays
in NPZ files. All models output normalized 36-component real state vectors.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np


class StateNetwork:
    def __init__(self, dimensions: list[int], activations: list[str], seed: int):
        if len(activations) != len(dimensions) - 1:
            raise ValueError("Each layer needs one activation")
        if activations[-1] != "linear":
            raise ValueError("Output layer must be linear before normalization")
        self.dimensions = list(dimensions)
        self.activations = list(activations)
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(dimensions[:-1], dimensions[1:]):
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))

    def copy_parameters(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return ([weight.copy() for weight in self.weights],
                [bias.copy() for bias in self.biases])

    def set_parameters(self, parameters: tuple[list[np.ndarray], list[np.ndarray]]) -> None:
        self.weights = [weight.copy() for weight in parameters[0]]
        self.biases = [bias.copy() for bias in parameters[1]]

    def _forward_layers(self, inputs: np.ndarray, start: int, stop: int,
                        return_cache: bool = False):
        activations = [np.asarray(inputs, dtype=float)]
        for layer in range(start, stop):
            preactivation = np.einsum("bi,ij->bj", activations[-1],
                                      self.weights[layer], optimize=False) + self.biases[layer]
            result = (np.tanh(preactivation) if self.activations[layer] == "tanh"
                      else preactivation)
            activations.append(result)
        return activations if return_cache else activations[-1]

    @staticmethod
    def _normalize(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        if np.any(norms < 1e-10) or not np.all(np.isfinite(norms)):
            raise RuntimeError("Network produced a zero or nonfinite state")
        return raw / norms, norms

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        raw = self._forward_layers(np.atleast_2d(inputs), 0, len(self.weights))
        return self._normalize(raw)[0]

    def encode(self, states: np.ndarray) -> np.ndarray:
        if len(self.weights) != 4:
            raise ValueError("encode requires the four-layer autoencoder")
        return self._forward_layers(np.atleast_2d(states), 0, 2)

    def decode(self, latent: np.ndarray) -> np.ndarray:
        if len(self.weights) != 4:
            raise ValueError("decode requires the four-layer autoencoder")
        raw = self._forward_layers(np.atleast_2d(latent), 2, 4)
        return self._normalize(raw)[0]

    def loss(self, inputs: np.ndarray, targets: np.ndarray) -> float:
        predictions = self.predict(inputs)
        differences = predictions - targets
        return float(0.5 * np.mean(np.sum(differences ** 2, axis=1)))

    def loss_and_gradients(self, inputs: np.ndarray, targets: np.ndarray,
                           weight_decay: float = 0.0):
        inputs = np.atleast_2d(inputs)
        targets = np.atleast_2d(targets)
        activations = self._forward_layers(inputs, 0, len(self.weights),
                                           return_cache=True)
        predictions, norms = self._normalize(activations[-1])
        differences = predictions - targets
        batch_size = len(inputs)
        data_loss = 0.5 * np.mean(np.sum(differences ** 2, axis=1))
        loss = data_loss + 0.5 * weight_decay * sum(
            float(np.sum(weight ** 2)) for weight in self.weights
        )
        d_prediction = differences / batch_size
        tangent = d_prediction - predictions * np.sum(
            d_prediction * predictions, axis=1, keepdims=True
        )
        d_activation = tangent / norms
        grad_weights = [None] * len(self.weights)
        grad_biases = [None] * len(self.biases)
        for layer in reversed(range(len(self.weights))):
            if self.activations[layer] == "tanh":
                d_preactivation = d_activation * (1 - activations[layer + 1] ** 2)
            else:
                d_preactivation = d_activation
            grad_weights[layer] = (np.einsum("bi,bj->ij", activations[layer],
                                              d_preactivation, optimize=False)
                                   + weight_decay * self.weights[layer])
            grad_biases[layer] = np.sum(d_preactivation, axis=0)
            d_activation = np.einsum("bj,ij->bi", d_preactivation,
                                     self.weights[layer], optimize=False)
        return float(loss), grad_weights, grad_biases

    def save(self, path: Path, **metadata) -> None:
        arrays = {f"weight_{i}": weight for i, weight in enumerate(self.weights)}
        arrays.update({f"bias_{i}": bias for i, bias in enumerate(self.biases)})
        arrays["dimensions"] = np.asarray(self.dimensions, dtype=int)
        arrays["activations"] = np.asarray(self.activations)
        for name, value in metadata.items():
            arrays[name] = np.asarray(value)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "StateNetwork":
        with np.load(path, allow_pickle=False) as data:
            dimensions = data["dimensions"].tolist()
            activations = data["activations"].tolist()
            model = cls(dimensions, activations, seed=0)
            model.weights = [data[f"weight_{i}"].copy()
                             for i in range(len(activations))]
            model.biases = [data[f"bias_{i}"].copy()
                            for i in range(len(activations))]
        return model


def train_model(model: StateNetwork, train_inputs: np.ndarray,
                train_targets: np.ndarray, validation_inputs: np.ndarray,
                validation_targets: np.ndarray, *, steps: int,
                learning_rate: float, weight_decay: float,
                validation_every: int, patience_checks: int):
    """Full-batch Adam; restore the checkpoint with lowest validation loss."""
    started = time.perf_counter()
    parameters = model.weights + model.biases
    moments = [np.zeros_like(parameter) for parameter in parameters]
    variances = [np.zeros_like(parameter) for parameter in parameters]
    best_loss = float("inf")
    best_step = 0
    best_parameters = model.copy_parameters()
    checks_since_improvement = 0
    history = []
    for step in range(1, steps + 1):
        train_loss, grad_weights, grad_biases = model.loss_and_gradients(
            train_inputs, train_targets, weight_decay
        )
        gradients = grad_weights + grad_biases
        for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
            moments[index] = 0.9 * moments[index] + 0.1 * gradient
            variances[index] = 0.999 * variances[index] + 0.001 * gradient ** 2
            corrected_moment = moments[index] / (1 - 0.9 ** step)
            corrected_variance = variances[index] / (1 - 0.999 ** step)
            parameter -= learning_rate * corrected_moment / (np.sqrt(corrected_variance) + 1e-8)

        if step == 1 or step % validation_every == 0 or step == steps:
            validation_loss = model.loss(validation_inputs, validation_targets)
            history.append((step, train_loss, validation_loss))
            if validation_loss < best_loss - 1e-10:
                best_loss = validation_loss
                best_step = step
                best_parameters = model.copy_parameters()
                checks_since_improvement = 0
            else:
                checks_since_improvement += 1
            if checks_since_improvement >= patience_checks:
                break
    model.set_parameters(best_parameters)
    return {
        "best_validation_loss": best_loss,
        "best_step": best_step,
        "final_step": step,
        "elapsed_seconds": time.perf_counter() - started,
        "history": np.asarray(history),
    }


def check_gradient() -> float:
    """Return worst relative error against finite differences for a tiny net."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(5, 1))
    targets = rng.normal(size=(5, 4))
    targets /= np.linalg.norm(targets, axis=1, keepdims=True)
    model = StateNetwork([1, 3, 4], ["tanh", "linear"], seed=7)
    _, grad_weights, grad_biases = model.loss_and_gradients(x, targets)
    errors = []
    epsilon = 1e-6
    for parameter, gradient in zip(model.weights + model.biases,
                                   grad_weights + grad_biases):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus = model.loss(x, targets)
            parameter[index] = original - epsilon
            minus = model.loss(x, targets)
            parameter[index] = original
            numeric = (plus - minus) / (2 * epsilon)
            errors.append(abs(numeric - gradient[index]) /
                          max(1e-8, abs(numeric) + abs(gradient[index])))
    return float(max(errors))


def check_autoencoder_gradient() -> float:
    """Check gradients through the encoder, bottleneck, and decoder."""
    rng = np.random.default_rng(9)
    states = rng.normal(size=(5, 4))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    model = StateNetwork([4, 3, 2, 3, 4],
                         ["tanh", "linear", "tanh", "linear"], seed=12)
    _, grad_weights, grad_biases = model.loss_and_gradients(states, states)
    errors = []
    epsilon = 1e-6
    for parameter, gradient in zip(model.weights + model.biases,
                                   grad_weights + grad_biases):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus = model.loss(states, states)
            parameter[index] = original - epsilon
            minus = model.loss(states, states)
            parameter[index] = original
            numeric = (plus - minus) / (2 * epsilon)
            errors.append(abs(numeric - gradient[index]) /
                          max(1e-8, abs(numeric) + abs(gradient[index])))
    return float(max(errors))
