"""Reconstruct the H4 many-electron Hamiltonian from the saved integrals.

Run: bash outputs/run_phase1.sh energy-check

This uses explicit fermionic creation and annihilation operations, rather than
PySCF's FCI energy evaluator. It reads the arrays saved in Step 5.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from pyscf.fci import cistring

from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
REFERENCE_PATH = HERE / "Phase_2_Step_5_Reference_q1p40.npz"
HAMILTONIAN_PATH = HERE / "Phase_2_Step_6_Hamiltonian_q1p40.npz"
REPORT_PATH = HERE / "Phase_2_Step_6_Energy_Check_Report.md"


def determinant_strings(norb: int, nelec: int) -> list[int]:
    """Return electron-occupation bitstrings in ascending integer order."""
    return sorted(sum(1 << orbital for orbital in occupied)
                  for occupied in itertools.combinations(range(norb), nelec))


def annihilate(bits: int, orbital: int) -> tuple[int, int] | None:
    """Apply a_orbital, returning the new bits and fermionic sign."""
    mask = 1 << orbital
    if not bits & mask:
        return None
    sign = -1 if bin(bits & (mask - 1)).count("1") % 2 else 1
    return bits ^ mask, sign


def create(bits: int, orbital: int) -> tuple[int, int] | None:
    """Apply a^dagger_orbital, returning the new bits and fermionic sign."""
    mask = 1 << orbital
    if bits & mask:
        return None
    sign = -1 if bin(bits & (mask - 1)).count("1") % 2 else 1
    return bits | mask, sign


def apply_operators(bits: int, operations: tuple[tuple[str, int], ...]) -> tuple[int, int] | None:
    """Apply operations in right-to-left action order."""
    sign = 1
    for kind, orbital in operations:
        result = create(bits, orbital) if kind == "create" else annihilate(bits, orbital)
        if result is None:
            return None
        bits, local_sign = result
        sign *= local_sign
    return bits, sign


def build_explicit_hamiltonian(h1: np.ndarray, eri: np.ndarray,
                               nalpha: int, nbeta: int,
                               nuclear_repulsion: float) -> tuple[np.ndarray, list[int], list[int]]:
    """Build H in the alpha-string × beta-string determinant basis.

    With chemist integrals (pq|rs), the electron-repulsion term is
    1/2 sum_pqrs,sum_sigma,tau (pq|rs)
        a†_(p,sigma) a†_(r,tau) a_(s,tau) a_(q,sigma).
    """
    norb = h1.shape[0]
    if h1.shape != (norb, norb) or eri.shape != (norb,) * 4:
        raise ValueError("Unexpected integral shapes")
    alpha_strings = determinant_strings(norb, nalpha)
    beta_strings = determinant_strings(norb, nbeta)
    basis = [alpha | (beta << norb)
             for alpha in alpha_strings for beta in beta_strings]
    address = {bits: i for i, bits in enumerate(basis)}
    hamiltonian = np.zeros((len(basis), len(basis)), dtype=float)

    for column, ket in enumerate(basis):
        for p, q in itertools.product(range(norb), repeat=2):
            coefficient = h1[p, q]
            for spin in (0, 1):
                result = apply_operators(
                    ket, (("annihilate", q + spin * norb),
                          ("create", p + spin * norb))
                )
                if result is not None:
                    bra, sign = result
                    hamiltonian[address[bra], column] += coefficient * sign

        for p, q, r, s in itertools.product(range(norb), repeat=4):
            coefficient = 0.5 * eri[p, q, r, s]
            if abs(coefficient) < 1e-15:
                continue
            for sigma, tau in itertools.product((0, 1), repeat=2):
                result = apply_operators(
                    ket,
                    (("annihilate", q + sigma * norb),
                     ("annihilate", s + tau * norb),
                     ("create", r + tau * norb),
                     ("create", p + sigma * norb)),
                )
                if result is not None:
                    bra, sign = result
                    hamiltonian[address[bra], column] += coefficient * sign

    hamiltonian += nuclear_repulsion * np.eye(len(basis))
    return hamiltonian, alpha_strings, beta_strings


def main() -> None:
    with np.load(REFERENCE_PATH, allow_pickle=False) as data:
        h1 = data["h1_orthonormal_hartree"]
        eri = data["eri_orthonormal_hartree"]
        nuclear_repulsion = float(data["nuclear_repulsion_hartree"])
        reference_energy = float(data["fci_total_energies_hartree"][0])
        first_excited_energy = float(data["fci_total_energies_hartree"][1])
        coefficients = data["fci_ground_coefficients"]

    norb = h1.shape[0]
    electronic = CONFIG["electronic_structure"]
    nalpha, nbeta = electronic["n_alpha"], electronic["n_beta"]
    hamiltonian, alpha_strings, beta_strings = build_explicit_hamiltonian(
        h1, eri, nalpha, nbeta, nuclear_repulsion
    )
    pyscf_alpha = list(cistring.make_strings(range(norb), nalpha))
    pyscf_beta = list(cistring.make_strings(range(norb), nbeta))
    if alpha_strings != pyscf_alpha or beta_strings != pyscf_beta:
        raise RuntimeError("Explicit determinant order differs from PySCF CI order")
    if coefficients.shape != (len(alpha_strings), len(beta_strings)):
        raise RuntimeError("FCI coefficient array shape differs from determinant basis")

    state = coefficients.ravel(order="C")
    norm = float(np.vdot(state, state).real)
    h_state = np.einsum("ij,j->i", hamiltonian, state)
    expectation = float(np.vdot(state, h_state).real / norm)
    hermiticity_error = float(np.linalg.norm(hamiltonian - hamiltonian.T, ord=np.inf))
    residual = float(np.linalg.norm(h_state - reference_energy * state))
    eigenvalues = np.linalg.eigvalsh(hamiltonian)
    energy_error = abs(expectation - reference_energy)
    ground_eigenvalue_error = abs(eigenvalues[0] - reference_energy)
    first_eigenvalue_error = abs(eigenvalues[1] - first_excited_energy)

    if not np.isclose(norm, 1.0, atol=1e-10):
        raise RuntimeError("Stored FCI state is not normalized")
    if hermiticity_error > 1e-10:
        raise RuntimeError("Explicit Hamiltonian is not Hermitian")
    if energy_error > 1e-9 or residual > 1e-8:
        raise RuntimeError("Stored FCI state does not match explicit Hamiltonian")
    if ground_eigenvalue_error > 1e-9 or first_eigenvalue_error > 1e-9:
        raise RuntimeError("Explicit Hamiltonian eigenvalues do not match FCI")

    np.savez_compressed(
        HAMILTONIAN_PATH,
        total_hamiltonian_hartree=hamiltonian,
        alpha_determinant_bitstrings=np.array(alpha_strings),
        beta_determinant_bitstrings=np.array(beta_strings),
        eigenvalues_hartree=eigenvalues,
    )
    report = rf"""# Phase 2 Step 6: Independent Energy Check

The saved one- and two-electron integrals from Step 5 were used to construct the full **36 × 36** many-electron Hamiltonian explicitly with fermionic creation and annihilation operators. Nuclear repulsion was added as a scalar times the identity. The saved FCI coefficient array was flattened in its documented alpha-string × beta-string order; that ordering was checked against PySCF's determinant-string list.

## Numerical comparison

| Check | Result |
| --- | ---: |
| Stored FCI total ground energy | {reference_energy:.15f} Ha |
| Explicit expectation value \(\langle\psi|H|\psi\rangle/\langle\psi|\psi\rangle\) | {expectation:.15f} Ha |
| Absolute energy difference | {energy_error:.3e} Ha |
| Lowest eigenvalue of explicit matrix | {eigenvalues[0]:.15f} Ha |
| First excited eigenvalue of explicit matrix | {eigenvalues[1]:.15f} Ha |
| Ground and first-excited eigenvalue differences | {ground_eigenvalue_error:.3e}, {first_eigenvalue_error:.3e} Ha |
| State norm squared | {norm:.15f} |
| Eigenstate residual \(\|H\psi-E_0\psi\|\) | {residual:.3e} Ha |
| Hamiltonian Hermiticity error, infinity norm | {hermiticity_error:.3e} Ha |

The [explicit Hamiltonian data](Phase_2_Step_6_Hamiltonian_q1p40.npz) stores the matrix, determinant bitstring order, and its eigenvalues. The [Step 5 data](Phase_2_Step_5_Reference_q1p40.npz) stores the integrals and FCI vector used here.

## Your manual check

1. Read the first two rows: the direct expectation value should agree with the FCI energy to numerical precision.
2. Check that the lowest explicit-matrix eigenvalue also agrees with FCI. This is a separate diagonalization of the constructed matrix.
3. Check that the residual and Hermiticity errors are tiny. A matching expectation value alone would not establish that the saved state is the ground eigenvector.
4. Confirm the energy convention: the electronic integrals and nuclear repulsion are combined *once* in the explicit matrix.

**Caveat:** Both calculations use the same STO-3G integrals and geometry. This verifies the Hamiltonian and coefficient ordering within that finite model; it does not measure basis-set error relative to the real molecule. The next full sweep will repeat these consistency checks across geometries.

**Step status:** Passed; your manual review remains.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"FCI reference energy: {reference_energy:.15f} Ha")
    print(f"Explicit expectation: {expectation:.15f} Ha")
    print(f"Absolute difference: {energy_error:.3e} Ha")
    print(f"Eigenstate residual: {residual:.3e} Ha")
    print(f"Saved {HAMILTONIAN_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
