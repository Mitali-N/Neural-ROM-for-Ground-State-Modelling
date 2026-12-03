"""Molecular integrals and FCI roots for the fixed H4 experiment."""

from __future__ import annotations

import numpy as np
from pyscf import fci, gto

from phase1_step2_geometry import CONFIG, h4_rectangle


ELECTRONIC = CONFIG["electronic_structure"]
NELEC = (ELECTRONIC["n_alpha"], ELECTRONIC["n_beta"])


def build_hamiltonian(q: float):
    """Return mol, AO overlap, Loewdin map, and orthonormal h1/h2 integrals.

    The two-electron array has chemist ordering (ij|kl). h1 and h2 are in
    hartree, while nuclear repulsion is available as mol.energy_nuc().
    """
    mol = gto.M(
        atom=list(h4_rectangle(q)),
        unit="Angstrom",
        basis=ELECTRONIC["basis"],
        charge=ELECTRONIC["charge"],
        spin=NELEC[0] - NELEC[1],
        symmetry=False,
        verbose=0,
    )
    overlap = mol.intor("int1e_ovlp")
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    if eigenvalues.min() < 1e-8:
        raise RuntimeError(f"Near-singular AO overlap at q={q}: {eigenvalues.min()}")
    loewdin = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    hcore_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    eri_ao = mol.intor("int2e")
    h1 = loewdin.T @ hcore_ao @ loewdin
    h2 = np.einsum("pi,qj,rk,sl,pqrs->ijkl", loewdin, loewdin,
                   loewdin, loewdin, eri_ao, optimize=True)
    return mol, overlap, loewdin, h1, h2


def solve_fci(mol, h1: np.ndarray, h2: np.ndarray):
    """Return total molecular energies, CI arrays, and ground-state S squared."""
    solver = fci.direct_spin1.FCI(mol)
    solver.nroots = ELECTRONIC["fci_roots"]
    solver.conv_tol = ELECTRONIC["fci_convergence_tolerance"]
    energies, states = solver.kernel(h1, h2, mol.nao_nr(), NELEC,
                                     ecore=mol.energy_nuc())
    if not np.all(np.asarray(solver.converged)):
        raise RuntimeError("FCI did not converge for all requested roots")
    energies = np.atleast_1d(np.asarray(energies, dtype=float))
    if energies.shape != (ELECTRONIC["fci_roots"],):
        raise RuntimeError(f"Unexpected FCI root count: {energies}")
    states = [np.asarray(state) for state in states]
    ground = states[0]
    if not np.isclose(np.linalg.norm(ground), 1.0, atol=1e-8):
        raise RuntimeError("FCI ground state is not normalized")
    s2, _ = solver.spin_square(ground, mol.nao_nr(), NELEC)
    return energies, states, float(s2)
