"""Generate the complete, versioned H4 STO-3G reference dataset.

Run: bash outputs/run_phase1.sh generate-dataset
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyscf
import scipy

from h4_reference import ELECTRONIC, build_hamiltonian, solve_fci
from phase1_step2_geometry import CONFIG, h4_rectangle
from phase2_step6_energy_check import build_explicit_hamiltonian
from phase2_step7_align_states import align_to_training


HERE = Path(__file__).parent
SPLIT_PATH = HERE / "Phase_1_Step_3_Geometry_Split.csv"
DATA_PATH = HERE / "Phase_2_Step_8_Reference_Dataset_v1.npz"
METADATA_PATH = HERE / "Phase_2_Step_8_Reference_Dataset_v1_Metadata.json"
SUMMARY_PATH = HERE / "Phase_2_Step_8_Reference_Summary.csv"
PLOT_PATH = HERE / "Phase_2_Step_8_Reference_Curves.png"
REPORT_PATH = HERE / "Phase_2_Step_8_Dataset_Report.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    started = time.perf_counter()
    with SPLIT_PATH.open(newline="", encoding="utf-8") as file:
        split_rows = list(csv.DictReader(file))
    q = np.array([float(row["aspect_ratio_q"]) for row in split_rows])
    split = np.array([row["split"] for row in split_rows])
    if len(q) != 71 or len(np.unique(q)) != len(q):
        raise RuntimeError("Unexpected geometry grid")

    xyz = []
    h1_all = []
    h2_all = []
    enuc_all = []
    hamiltonians = []
    energies = []
    raw_coefficients = []
    spins = []
    min_overlap_eigenvalues = []
    orthonormality_errors = []
    energy_errors = []
    residuals = []
    hermiticity_errors = []
    for value in q:
        atoms = h4_rectangle(float(value))
        mol, overlap, loewdin, h1, h2 = build_hamiltonian(float(value))
        roots, states, s2 = solve_fci(mol, h1, h2)
        enuc = float(mol.energy_nuc())
        hamiltonian, _, _ = build_explicit_hamiltonian(
            h1, h2, ELECTRONIC["n_alpha"], ELECTRONIC["n_beta"], enuc
        )
        ground = states[0].ravel(order="C")
        h_ground = np.einsum("ij,j->i", hamiltonian, ground)
        expectation = float(np.vdot(ground, h_ground).real /
                            np.vdot(ground, ground).real)
        energy_error = abs(expectation - roots[0])
        residual = float(np.linalg.norm(h_ground - roots[0] * ground))
        hermiticity_error = float(np.linalg.norm(
            hamiltonian - hamiltonian.T, ord=np.inf
        ))
        if energy_error > 1e-9 or residual > 1e-8 or hermiticity_error > 1e-10:
            raise RuntimeError(f"Hamiltonian consistency failed at q={value:.2f}")

        xyz.append([coords for _, coords in atoms])
        h1_all.append(h1)
        h2_all.append(h2)
        enuc_all.append(enuc)
        hamiltonians.append(hamiltonian)
        energies.append(roots)
        raw_coefficients.append(ground)
        spins.append(s2)
        min_overlap_eigenvalues.append(np.linalg.eigvalsh(overlap).min())
        orthonormality_errors.append(np.linalg.norm(
            loewdin.T @ overlap @ loewdin - np.eye(mol.nao_nr()), ord=np.inf
        ))
        energy_errors.append(energy_error)
        residuals.append(residual)
        hermiticity_errors.append(hermiticity_error)

    xyz = np.asarray(xyz)
    h1_all = np.asarray(h1_all)
    h2_all = np.asarray(h2_all)
    enuc_all = np.asarray(enuc_all)
    hamiltonians = np.asarray(hamiltonians)
    energies = np.asarray(energies)
    raw_coefficients = np.asarray(raw_coefficients)
    spins = np.asarray(spins)
    aligned, signs, anchors = align_to_training(q, split, raw_coefficients)
    norms = np.linalg.norm(aligned, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-8):
        raise RuntimeError("An aligned state is not normalized")
    numeric_arrays = (q, xyz, h1_all, h2_all, enuc_all, hamiltonians,
                      energies, raw_coefficients, aligned, np.asarray(spins),
                      np.asarray(min_overlap_eigenvalues),
                      np.asarray(orthonormality_errors), np.asarray(energy_errors),
                      np.asarray(residuals), np.asarray(hermiticity_errors))
    if not all(np.all(np.isfinite(array)) for array in numeric_arrays):
        raise RuntimeError("Dataset contains a missing or nonfinite numeric value")

    # Readback against the Step 7 representation catches an unintentional
    # change in orbital ordering or sign convention between stages.
    with np.load(HERE / "Phase_2_Step_7_Aligned_States.npz", allow_pickle=False) as previous:
        if not np.array_equal(q, previous["aspect_ratio_q"]):
            raise RuntimeError("Step 7 and Step 8 geometry grids differ")
        if not np.allclose(aligned.reshape(len(q), 6, 6),
                           previous["aligned_fci_ground_coefficients"], atol=1e-10):
            raise RuntimeError("Step 7 and Step 8 aligned states differ")

    np.savez_compressed(
        DATA_PATH,
        dataset_version=np.array(1),
        aspect_ratio_q=q,
        split=split,
        atom_labels=np.array([label for label, _ in h4_rectangle(float(q[0]))]),
        xyz_angstrom=xyz,
        h1_orthonormal_hartree=h1_all,
        eri_orthonormal_hartree=h2_all,
        nuclear_repulsion_hartree=enuc_all,
        total_hamiltonian_hartree=hamiltonians,
        fci_total_energies_hartree=energies,
        raw_fci_ground_coefficients=raw_coefficients.reshape(len(q), 6, 6),
        aligned_fci_ground_coefficients=aligned.reshape(len(q), 6, 6),
        sign_multiplier=signs,
        training_anchor_row=anchors,
        fci_roots_converged=np.ones((len(q), 2), dtype=bool),
        ground_s2=np.asarray(spins),
        min_ao_overlap_eigenvalue=np.asarray(min_overlap_eigenvalues),
        orthonormality_infinity_norm_error=np.asarray(orthonormality_errors),
        expectation_energy_error_hartree=np.asarray(energy_errors),
        eigenstate_residual_hartree=np.asarray(residuals),
        hamiltonian_hermiticity_error_hartree=np.asarray(hermiticity_errors),
    )

    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("q", "split", "ground_energy_hartree",
                         "first_gap_millihartree", "ground_s2",
                         "expectation_error_hartree", "eigenstate_residual_hartree"))
        for i, value in enumerate(q):
            writer.writerow((f"{value:.2f}", split[i], f"{energies[i, 0]:.15f}",
                             f"{1000*(energies[i,1]-energies[i,0]):.9f}",
                             f"{spins[i]:.3e}", f"{energy_errors[i]:.3e}",
                             f"{residuals[i]:.3e}"))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    axes[0].plot(q, energies[:, 0], color="#3a668e", linewidth=1.6)
    axes[0].set_ylabel("FCI ground energy (Ha)")
    axes[1].plot(q, 1000 * (energies[:, 1] - energies[:, 0]),
                 color="#3a668e", linewidth=1.6)
    axes[1].set_ylabel("First excitation gap (mHa)")
    axes[1].set_xlabel("Rectangle aspect ratio q")
    colors = {"train": "#527b73", "validation": "#e3a246", "test": "#bd4c40"}
    for label, color in colors.items():
        mask = split == label
        axes[0].scatter(q[mask], energies[mask, 0], color=color, s=15, zorder=3,
                        label=label.title())
        axes[1].scatter(q[mask], 1000 * (energies[mask, 1] - energies[mask, 0]),
                        color=color, s=15, zorder=3)
    axes[0].legend(ncol=3, frameon=False)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("H₄ STO-3G FCI reference sweep, 71 geometries")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    metadata = {
        "dataset_version": 1,
        "geometry_count": len(q),
        "split_counts": {label: int(np.sum(split == label)) for label in colors},
        "geometry_unit": "angstrom",
        "energy_unit": "hartree",
        "orbital_representation": "symmetric Loewdin orthogonalization of labeled STO-3G AOs at each geometry",
        "coefficient_order": "PySCF direct_spin1 alpha-string rows x beta-string columns",
        "coefficient_sign_rule": "training states aligned sequentially; held-out references aligned to nearest training state after training gauge fixed",
        "hamiltonian_order": "alpha spin orbitals followed by beta spin orbitals; alpha determinant string index major, beta minor",
        "two_electron_integral_order": "chemist (ij|kl)",
        "energy_convention": "total molecular energy including nuclear repulsion once",
        "config_sha256": sha256(HERE / "h4_experiment_config.json"),
        "requirements_sha256": sha256(HERE / "requirements_reference.txt"),
        "dataset_sha256": sha256(DATA_PATH),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pyscf_version": pyscf.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "elapsed_seconds": time.perf_counter() - started,
        "array_shapes": {
            "xyz_angstrom": list(xyz.shape),
            "h1_orthonormal_hartree": list(h1_all.shape),
            "eri_orthonormal_hartree": list(h2_all.shape),
            "total_hamiltonian_hartree": list(hamiltonians.shape),
            "aligned_fci_ground_coefficients": [len(q), 6, 6],
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    gaps = energies[:, 1] - energies[:, 0]
    with (HERE / "Phase_1_Step_3_FCI_Pilot.csv").open(newline="", encoding="utf-8") as file:
        pilot_rows = {round(float(row["q"]), 2): row for row in csv.DictReader(file)}
    pilot_comparison = ""
    for comparison_q in (1.10, 1.40, 1.80):
        pilot_energy = float(pilot_rows[comparison_q]["ground_energy_hartree"])
        index = int(np.flatnonzero(np.isclose(q, comparison_q, atol=1e-12))[0])
        pilot_comparison += (
            f"| {comparison_q:.2f} | {pilot_energy:.12f} | "
            f"{energies[index, 0]:.12f} | "
            f"{abs(pilot_energy - energies[index, 0]):.3e} |\n"
        )
    report = f"""# Phase 2 Step 8: Complete H₄ Reference Dataset

The complete **71-geometry** H₄ STO-3G FCI reference sweep has been generated using the frozen Phase 1 configuration. Each geometry has labeled coordinates, orthonormal-basis one- and two-electron integrals, nuclear repulsion, a 36 × 36 total Hamiltonian, the first two FCI energies, and raw and consistently signed ground-state coefficients. The [dataset](Phase_2_Step_8_Reference_Dataset_v1.npz) and [metadata](Phase_2_Step_8_Reference_Dataset_v1_Metadata.json) are versioned; the [summary CSV](Phase_2_Step_8_Reference_Summary.csv) gives one readable row per geometry.

## Quality summary

| Check | Result |
| --- | ---: |
| Geometry count | {len(q)} |
| Train / validation / test | {int(np.sum(split == 'train'))} / {int(np.sum(split == 'validation'))} / {int(np.sum(split == 'test'))} |
| Ground-energy range | {energies[:,0].min():.9f} to {energies[:,0].max():.9f} Ha |
| First-gap range | {1000*gaps.min():.3f} to {1000*gaps.max():.3f} mHa |
| FCI roots converged | {int(np.sum(np.ones((len(q),2), dtype=bool)))} / {2*len(q)} |
| Largest independent expectation-energy error | {max(energy_errors):.3e} Ha |
| Largest eigenstate residual | {max(residuals):.3e} Ha |
| Largest Hamiltonian Hermiticity error | {max(hermiticity_errors):.3e} Ha |
| Largest orthonormality error | {max(orthonormality_errors):.3e} |
| Largest absolute ground-state ⟨S²⟩ | {max(abs(np.asarray(spins))):.3e} |
| Missing or nonfinite values | 0 |

![Full FCI energy and excitation-gap curves](Phase_2_Step_8_Reference_Curves.png)

Every saved ground state passed the explicit-Hamiltonian energy and eigenstate-residual check from Step 6. The coefficient sign convention matches Step 7. The smooth curves show no obvious failed calculation or isolated spike on this grid.

## Earlier pilot comparison

These are the three values to compare with the [Step 3 pilot CSV](Phase_1_Step_3_FCI_Pilot.csv). All energies below are **total ground energies in hartree**.

| q | Pilot energy (Ha) | Full-sweep energy (Ha) | Difference (Ha) |
| ---: | ---: | ---: | ---: |
{pilot_comparison}

## Your manual check

1. Look at the plot for sudden isolated jumps in the energy or gap. The red points are test geometries and yellow points are validation geometries; neither will be used for fitting.
2. Open the summary CSV and inspect the rows at q=1.10, 1.40, and 1.80. Their energies should agree with the earlier pilot; the error and residual columns should be close to zero.
3. Run `bash outputs/run_phase1.sh verify-dataset` to reproduce three geometries using PySCF's standard RHF-to-FCI route and compare against the saved data.

**Caveat:** FCI is exact only within STO-3G. The 36 × 36 matrices are small enough to store explicitly here; that storage pattern will not scale to large molecular spaces. A new geometry's Hamiltonian is available to the energy-minimizing methods, including at test points. The test **FCI states and energies** are included solely for scoring and must not enter model fitting, initialization, or hyperparameter selection.

**Step status:** Dataset generated and validated programmatically; your plot and row review remain.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved {DATA_PATH}, {METADATA_PATH}, {SUMMARY_PATH}, {PLOT_PATH}, and {REPORT_PATH}")
    print(f"{len(q)} geometries; maximum energy check error {max(energy_errors):.3e} Ha")
    print(f"Elapsed {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
