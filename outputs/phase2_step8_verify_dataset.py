"""Independently rerun three saved H4 geometries with standard RHF-to-FCI.

Run: bash outputs/run_phase1.sh verify-dataset
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pyscf import fci, gto, scf

from phase1_step2_geometry import CONFIG, h4_rectangle


HERE = Path(__file__).parent
DATA_PATH = HERE / "Phase_2_Step_8_Reference_Dataset_v1.npz"
METADATA_PATH = HERE / "Phase_2_Step_8_Reference_Dataset_v1_Metadata.json"
REPORT_PATH = HERE / "Phase_2_Step_8_Independent_Verification.md"
CHECK_Q = (1.10, 1.50, 1.80)


def main() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if digest != metadata["dataset_sha256"]:
        raise RuntimeError("Dataset file hash differs from metadata")
    with np.load(DATA_PATH, allow_pickle=False) as data:
        q_grid = data["aspect_ratio_q"]
        saved_energies = data["fci_total_energies_hartree"][:, 0]
        if q_grid.shape != (71,) or data["total_hamiltonian_hartree"].shape != (71, 36, 36):
            raise RuntimeError("Unexpected dataset shapes")
        if not np.all(data["fci_roots_converged"]):
            raise RuntimeError("Dataset contains a nonconverged FCI calculation")
        if not np.all(np.isfinite(saved_energies)):
            raise RuntimeError("Dataset contains a nonfinite energy")

    rows = []
    for q in CHECK_Q:
        mol = gto.M(atom=list(h4_rectangle(q)),
                    basis=CONFIG["electronic_structure"]["basis"],
                    unit="Angstrom", charge=0, spin=0, symmetry=False,
                    verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.verbose = 0
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"RHF did not converge at q={q}")
        independent_energy = float(fci.FCI(mf).kernel()[0])
        index = int(np.flatnonzero(np.isclose(q_grid, q, atol=1e-12))[0])
        saved_energy = float(saved_energies[index])
        error = abs(independent_energy - saved_energy)
        if error > 1e-9:
            raise RuntimeError(f"Independent energy differs at q={q}: {error} Ha")
        rows.append((q, saved_energy, independent_energy, error))

    report = """# Phase 2 Step 8: Independent Dataset Verification

Three geometries were rerun using PySCF's standard restricted Hartree–Fock to FCI route, independent of the dataset script's labeled Löwdin integral transformation. The dataset SHA-256 hash was checked before the reruns.

| Aspect ratio q | Saved FCI energy (Ha) | Independent FCI energy (Ha) | Absolute difference (Ha) |
| ---: | ---: | ---: | ---: |
"""
    for q, saved, independent, error in rows:
        report += f"| {q:.2f} | {saved:.12f} | {independent:.12f} | {error:.3e} |\n"
    report += """
All three energies agree within the 1e-9 Ha verification tolerance. This cross-check covers the ends and middle of the geometry range; the full-grid saved-Hamiltonian consistency checks appear in the main Step 8 report.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    for q, _, _, error in rows:
        print(f"q={q:.2f}: independent FCI difference {error:.3e} Ha")
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
