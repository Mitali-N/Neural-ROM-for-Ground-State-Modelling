"""Variational latent objective and reproducible L-BFGS-B solves."""

from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize


def energy_gradient(model, latent, hamiltonian):
    z = np.asarray(latent, dtype=float).reshape(-1)
    if len(model.weights) != 4 or len(z) != model.dimensions[2]:
        raise ValueError("Expected a four-layer autoencoder and matching latent size")
    hidden = np.tanh(np.einsum("i,ij->j", z, model.weights[2], optimize=False)
                     + model.biases[2])
    raw = np.einsum("i,ij->j", hidden, model.weights[3], optimize=False) + model.biases[3]
    norm2 = float(np.einsum("i,i->", raw, raw, optimize=False))
    if not np.isfinite(norm2) or norm2 < 1e-20:
        raise RuntimeError("Decoder output has vanishing or nonfinite norm")
    h = 0.5 * (hamiltonian + hamiltonian.T)
    hv = np.einsum("ij,j->i", h, raw, optimize=False)
    energy = float(np.einsum("i,i->", raw, hv, optimize=False) / norm2)
    d_raw = 2 * (hv - energy * raw) / norm2
    d_hidden = np.einsum("j,ij->i", d_raw, model.weights[3], optimize=False)
    d_pre = d_hidden * (1 - hidden ** 2)
    gradient = np.einsum("j,ij->i", d_pre, model.weights[2], optimize=False)
    return energy, gradient


def fixed_starts(z, policy):
    z = np.asarray(z, dtype=float).reshape(-1)
    if policy == "single":
        return [("interpolated", z.copy())]
    if policy == "three":
        direction = np.zeros_like(z)
        direction[0] = 0.05
        return [("interpolated", z.copy()), ("plus_005", z + direction),
                ("minus_005", z - direction)]
    raise ValueError(policy)


def optimize_latent(model, z, hamiltonian, policy="single", maxiter=200,
                    gtol=1e-9, ftol=1e-12):
    attempts = []
    for label, start in fixed_starts(z, policy):
        initial_energy, _ = energy_gradient(model, start, hamiltonian)
        trace = [initial_energy]
        began = time.perf_counter()
        result = minimize(lambda x: energy_gradient(model, x, hamiltonian), start,
                          jac=True, method="L-BFGS-B",
                          options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol},
                          callback=lambda x: trace.append(energy_gradient(model, x, hamiltonian)[0]))
        elapsed = time.perf_counter() - began
        final_energy, gradient = energy_gradient(model, result.x, hamiltonian)
        attempts.append({"start": label, "initial_energy": initial_energy,
                         "final_energy": final_energy, "gradient_norm": float(np.linalg.norm(gradient)),
                         "iterations": int(result.nit), "success": bool(result.success),
                         "message": str(result.message), "elapsed_seconds": elapsed,
                         "trace": trace, "latent": result.x.copy()})
    chosen = min(attempts, key=lambda a: a["final_energy"])
    return chosen, attempts
