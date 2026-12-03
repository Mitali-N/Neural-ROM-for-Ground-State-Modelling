"""Make separate training, validation, and reference-free test views.

Run: bash outputs/run_phase1.sh prepare-splits
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
SOURCE = HERE / "Phase_2_Step_8_Reference_Dataset_v1.npz"
SOURCE_METADATA = HERE / "Phase_2_Step_8_Reference_Dataset_v1_Metadata.json"
TRAIN_PATH = HERE / "Phase_2_Step_9_Training_View.npz"
VALIDATION_PATH = HERE / "Phase_2_Step_9_Validation_View.npz"
TEST_INPUTS_PATH = HERE / "Phase_2_Step_9_Test_Inputs.npz"
PREPROCESSING_PATH = HERE / "Phase_2_Step_9_Train_Only_Preprocessing.json"
REPORT_PATH = HERE / "Phase_2_Step_9_Split_Audit_Report.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source_metadata = json.loads(SOURCE_METADATA.read_text(encoding="utf-8"))
    if sha256(SOURCE) != source_metadata["dataset_sha256"]:
        raise RuntimeError("Source dataset hash does not match its metadata")

    with np.load(SOURCE, allow_pickle=False) as data:
        q = data["aspect_ratio_q"]
        split = data["split"]
        xyz = data["xyz_angstrom"]
        hamiltonian = data["total_hamiltonian_hartree"]
        states = data["aligned_fci_ground_coefficients"]
        energies = data["fci_total_energies_hartree"][:, 0]

    indices = {label: np.flatnonzero(split == label)
               for label in ("train", "validation", "test")}
    if [len(indices[label]) for label in ("train", "validation", "test")] != [44, 9, 18]:
        raise RuntimeError("Unexpected training/validation/test counts")
    if sum(len(rows) for rows in indices.values()) != len(q):
        raise RuntimeError("Some geometry rows are unassigned")
    for left, right in (("train", "validation"), ("train", "test"),
                        ("validation", "test")):
        if np.intersect1d(q[indices[left]], q[indices[right]]).size:
            raise RuntimeError(f"{left} and {right} share a geometry")
    if len(np.unique(q)) != len(q):
        raise RuntimeError("Duplicate geometry parameter")

    train_q = q[indices["train"]]
    q_mean = float(train_q.mean())
    q_std = float(train_q.std(ddof=0))
    if q_std <= 0:
        raise RuntimeError("Training geometry standard deviation is zero")

    train_states = states[indices["train"]].reshape(len(train_q), -1)
    if not np.allclose(np.linalg.norm(train_states, axis=1), 1.0, atol=1e-8):
        raise RuntimeError("Training states are not normalized")
    # Uncentered SVD gives a genuine linear subspace through the origin.
    # It uses training states only; projected-Hamiltonian solves come in Step 11.
    u, singular_values, _ = np.linalg.svd(train_states.T, full_matrices=False)
    cumulative_fraction = np.cumsum(singular_values ** 2) / np.sum(singular_values ** 2)

    np.savez_compressed(
        TRAIN_PATH,
        aspect_ratio_q=train_q,
        standardized_q=(train_q - q_mean) / q_std,
        xyz_angstrom=xyz[indices["train"]],
        total_hamiltonian_hartree=hamiltonian[indices["train"]],
        aligned_fci_ground_coefficients=states[indices["train"]],
        fci_ground_energy_hartree=energies[indices["train"]],
        uncentered_svd_basis=u,
        uncentered_svd_singular_values=singular_values,
    )
    validation_q = q[indices["validation"]]
    np.savez_compressed(
        VALIDATION_PATH,
        aspect_ratio_q=validation_q,
        standardized_q=(validation_q - q_mean) / q_std,
        xyz_angstrom=xyz[indices["validation"]],
        total_hamiltonian_hartree=hamiltonian[indices["validation"]],
        aligned_fci_ground_coefficients=states[indices["validation"]],
        fci_ground_energy_hartree=energies[indices["validation"]],
    )
    test_q = q[indices["test"]]
    np.savez_compressed(
        TEST_INPUTS_PATH,
        aspect_ratio_q=test_q,
        standardized_q=(test_q - q_mean) / q_std,
        xyz_angstrom=xyz[indices["test"]],
        total_hamiltonian_hartree=hamiltonian[indices["test"]],
    )

    with np.load(TEST_INPUTS_PATH, allow_pickle=False) as test_data:
        if any("fci" in key.lower() or "reference" in key.lower()
               for key in test_data.files):
            raise RuntimeError("Test input view accidentally contains FCI references")

    blocks = []
    for label, ranges in (("validation", CONFIG["grid"]["validation_blocks_hundredths"]),
                          ("test", CONFIG["grid"]["test_blocks_hundredths"])):
        for low, high in ranges:
            below = train_q[train_q < low / 100]
            above = train_q[train_q > high / 100]
            if not len(below) or not len(above):
                raise RuntimeError(f"{label} block {low}-{high} is not bracketed by training")
            blocks.append((label, low / 100, high / 100, float(below.max()), float(above.min())))

    nearest_training_distances = np.min(np.abs(test_q[:, None] - train_q[None, :]), axis=1)
    preprocessing = {
        "source_dataset_sha256": source_metadata["dataset_sha256"],
        "geometry_scaler_fitted_on": "44 training aspect ratios only",
        "geometry_mean": q_mean,
        "geometry_standard_deviation": q_std,
        "geometry_transform": "(q - geometry_mean) / geometry_standard_deviation",
        "coefficient_scaling": "none; FCI states remain unit normalized",
        "linear_basis_fitted_on": "44 aligned training FCI states only",
        "linear_basis_method": "uncentered SVD of 36-by-44 state matrix",
        "training_rows": indices["train"].tolist(),
        "validation_rows": indices["validation"].tolist(),
        "test_rows": indices["test"].tolist(),
        "training_view_sha256": sha256(TRAIN_PATH),
        "validation_view_sha256": sha256(VALIDATION_PATH),
        "test_inputs_sha256": sha256(TEST_INPUTS_PATH),
    }
    PREPROCESSING_PATH.write_text(json.dumps(preprocessing, indent=2) + "\n",
                                  encoding="utf-8")

    block_rows = ""
    for label, low, high, left, right in blocks:
        block_rows += f"| {label.title()} | {low:.2f}–{high:.2f} | {left:.2f} | {right:.2f} |\n"
    svd_rows = ""
    for dimension in CONFIG["models"]["reduced_dimensions"]:
        fraction = float(cumulative_fraction[dimension - 1])
        svd_rows += f"| {dimension} | {fraction:.12f} | {max(0.0, 1-fraction):.3e} |\n"
    report = f"""# Phase 2 Step 9: Geometry Split and Leakage Audit

The frozen 71-geometry dataset has been separated into **44 training references**, **9 validation references**, and **18 test inputs**. The [training view](Phase_2_Step_9_Training_View.npz) and [validation view](Phase_2_Step_9_Validation_View.npz) contain FCI states and energies. The [test-input view](Phase_2_Step_9_Test_Inputs.npz) contains geometries and Hamiltonians only; it has **no FCI state or energy**. Test references remain in the master dataset for final scoring after model choices are frozen.

## Held-out blocks are inside the training range

| Split | Held-out q block | Nearest training q below | Nearest training q above |
| --- | --- | ---: | ---: |
{block_rows}
No q value appears in more than one split. All validation and test blocks have training geometries on both sides, so the primary comparison measures interpolation. The largest distance from a test geometry to its nearest training geometry is {nearest_training_distances.max():.2f} in q. The [split plot](Phase_1_Step_3_Geometry_Split.png) shows these blocks visually.

## Training-only preprocessing

The geometry input is standardized using only training q values: mean **{q_mean:.8f}**, population standard deviation **{q_std:.8f}**. The same fixed transform is applied to validation and test q values. Wavefunction coefficient vectors receive no per-feature scaling; each remains unit normalized.

An uncentered SVD basis was computed from the **44 training FCI vectors only** and stored in the training view. Its cumulative squared singular-value fraction on training states is:

| Reduced dimension r | Training squared-norm fraction captured | Uncaptured fraction |
| ---: | ---: | ---: |
{svd_rows}
The displayed zero for \(r=8\) is at floating-point reporting precision; it is not a proof of mathematically exact reconstruction.

This training-only number is a representation diagnostic, **not** held-out energy or fidelity performance. The linear reduced-space energy solver will be evaluated in Step 11 using validation and then test data under the frozen protocol.

The [preprocessing record](Phase_2_Step_9_Train_Only_Preprocessing.json) stores the scaler, source and view hashes, and exact row indices.

## Your manual check

1. Look at the split plot and the block table above. Each held-out interval should have green training points on both sides.
2. Inspect the test-input file's stated contents: q, standardized q, coordinates, and Hamiltonian. It should contain no FCI labels.
3. Confirm that the geometry scaler and SVD say **training only**. Model selection can use validation references, while final test references are reserved for scoring.

**Caveat:** The q grid is dense and the state family is smooth. Even with contiguous held-out blocks, this is an interpolation test within one geometry family; extrapolation and arbitrary H₄ shapes are separate questions. The high training SVD capture may make the linear method a strong baseline.

**Step status:** Split audited, separate views saved, and training-only preprocessing recorded. Your visual check remains.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved {TRAIN_PATH}, {VALIDATION_PATH}, {TEST_INPUTS_PATH}, "
          f"{PREPROCESSING_PATH}, and {REPORT_PATH}")
    print(f"Train/validation/test: {len(train_q)}/{len(validation_q)}/{len(test_q)}")
    print(f"Training q mean/std: {q_mean:.8f}/{q_std:.8f}")
    print(f"Maximum test-to-nearest-training q distance: {nearest_training_distances.max():.2f}")


if __name__ == "__main__":
    main()
