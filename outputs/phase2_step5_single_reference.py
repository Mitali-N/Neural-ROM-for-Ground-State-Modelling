"""Save one fully documented H4 STO-3G ground-state reference at q=1.40.

Run: bash outputs/run_phase1.sh single-reference
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pyscf
import scipy
from pyscf import scf

from h4_reference import ELECTRONIC, NELEC, build_hamiltonian, solve_fci
from phase1_step2_geometry import AREA_ANGSTROM2, h4_rectangle


HERE = Path(__file__).parent
DATA_PATH = HERE / "Phase_2_Step_5_Reference_q1p40.npz"
METADATA_PATH = HERE / "Phase_2_Step_5_Reference_q1p40_Metadata.json"
REPORT_PATH = HERE / "Phase_2_Step_5_Reference_q1p40_Report.md"


def main() -> None:
    q = float(ELECTRONIC["single_reference_q"])
    started = time.perf_counter()
    mol, overlap, loewdin, h1, h2 = build_hamiltonian(q)

    hf = scf.RHF(mol)
    hf.conv_tol = 1e-12
    hf.verbose = 0
    hf_energy = float(hf.kernel())
    if not hf.converged:
        raise RuntimeError("Hartree-Fock did not converge")

    fci_energies, fci_states, s2 = solve_fci(mol, h1, h2)
    ground = fci_states[0]
    norm = float(np.linalg.norm(ground))
    orthonormality_error = float(np.linalg.norm(
        loewdin.T @ overlap @ loewdin - np.eye(mol.nao_nr()), ord=np.inf
    ))
    if fci_energies[0] > hf_energy + 1e-9:
        raise RuntimeError("FCI energy is unexpectedly above Hartree-Fock energy")

    atoms = h4_rectangle(q)
    np.savez_compressed(
        DATA_PATH,
        aspect_ratio_q=np.array(q),
        atom_labels=np.array([label for label, _ in atoms]),
        xyz_angstrom=np.array([coords for _, coords in atoms]),
        ao_overlap=overlap,
        loewdin_ao_to_orthonormal=loewdin,
        h1_orthonormal_hartree=h1,
        eri_orthonormal_hartree=h2,
        nuclear_repulsion_hartree=np.array(mol.energy_nuc()),
        hf_total_energy_hartree=np.array(hf_energy),
        fci_total_energies_hartree=fci_energies,
        fci_ground_coefficients=ground,
    )

    metadata = {
        "aspect_ratio_q": q,
        "basis": ELECTRONIC["basis"],
        "charge": ELECTRONIC["charge"],
        "n_alpha": NELEC[0],
        "n_beta": NELEC[1],
        "coordinate_unit": "angstrom",
        "energy_unit": "hartree",
        "fci_coefficient_shape": list(ground.shape),
        "fci_coefficient_convention": "alpha determinant strings are rows; beta determinant strings are columns",
        "determinant_string_order": "PySCF direct_spin1 / cistring convention",
        "one_particle_basis": "symmetric (Loewdin) orthogonalization of labeled STO-3G atomic orbitals",
        "two_electron_integral_order": "chemist (ij|kl)",
        "energy_convention": "total molecular energy; h1 and h2 are electronic, nuclear repulsion is stored separately",
        "hf_converged": bool(hf.converged),
        "fci_roots_converged": True,
        "fci_ground_norm": norm,
        "ground_s2": s2,
        "orthonormality_infinity_norm_error": orthonormality_error,
        "elapsed_seconds": time.perf_counter() - started,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pyscf_version": pyscf.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    report = f"""# Phase 2 Step 5: One H₄ Reference State

**Geometry:** rectangular H₄ at \(q={q:.2f}\), with area {AREA_ANGSTROM2:.2f} Å². Coordinates are in ångström.

| Atom | x (Å) | y (Å) | z (Å) |
| --- | ---: | ---: | ---: |
"""
    for label, (x, y, z) in atoms:
        report += f"| {label} | {x:.6f} | {y:.6f} | {z:.6f} |\n"
    report += f"""
## Calculated results

| Quantity | Value |
| --- | ---: |
| Hartree–Fock total energy | {hf_energy:.12f} Ha |
| FCI ground total energy | {fci_energies[0]:.12f} Ha |
| FCI first excited total energy | {fci_energies[1]:.12f} Ha |
| First excitation gap | {1000*(fci_energies[1]-fci_energies[0]):.3f} mHa |
| Nuclear repulsion | {mol.energy_nuc():.12f} Ha |
| FCI ground coefficient array | {ground.shape[0]} × {ground.shape[1]} = {ground.size} coefficients |
| FCI ground-state norm | {norm:.12f} |
| Ground-state ⟨S²⟩ | {s2:.3e} |
| \(X^T S X-I\) infinity-norm error | {orthonormality_error:.3e} |

The [data file](Phase_2_Step_5_Reference_q1p40.npz) contains the coordinates, AO overlap matrix, Löwdin orthogonalization matrix, one- and two-electron integrals in the orthonormal basis, nuclear repulsion, both energies, and the FCI coefficient array. [Metadata](Phase_2_Step_5_Reference_q1p40_Metadata.json) records the array conventions and package versions.

## Your manual check

1. Confirm the four coordinates match the \(q=1.40\) rectangle: H1 and H4 are left, H2 and H3 are right, and no coordinates overlap.
2. Check that the energy unit is **hartree** and the coordinate unit is **ångström**. Nuclear repulsion is included in the reported total energies and stored separately from the electronic integrals.
3. Confirm the FCI energy is below the Hartree–Fock energy. FCI should be variationally no higher within this same basis.
4. Confirm the ground coefficient array is **6 × 6** and has norm **1**. The 36 entries correspond to \(\binom{{4}}{{2}}\) alpha and \(\binom{{4}}{{2}}\) beta determinant strings.

**Caveat:** The FCI result is exact only within the chosen STO-3G one-particle basis. The reported coefficient array is expressed in a particular orthonormal orbital convention; coefficients are not physically meaningful without that convention. Step 6 will independently evaluate this stored state's energy from the stored Hamiltonian data.

**Step status:** Computed and saved; your manual checks remain.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"HF total energy: {hf_energy:.12f} Ha")
    print(f"FCI ground total energy: {fci_energies[0]:.12f} Ha")
    print(f"FCI coefficient shape: {ground.shape}; norm: {norm:.12f}")
    print(f"Saved {DATA_PATH}, {METADATA_PATH}, and {REPORT_PATH}")


if __name__ == "__main__":
    main()
