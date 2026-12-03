"""Put H4 FCI coefficient vectors into a consistent orbital and sign convention.

Run: bash outputs/run_phase1.sh align-states

The training gauge is built from training states only. Held-out reference signs
are chosen against the nearest already-aligned training state for diagnostics.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h4_reference import build_hamiltonian, solve_fci
from phase1_step2_geometry import CONFIG


HERE = Path(__file__).parent
SPLIT_PATH = HERE / "Phase_1_Step_3_Geometry_Split.csv"
DATA_PATH = HERE / "Phase_2_Step_7_Aligned_States.npz"
PLOT_PATH = HERE / "Phase_2_Step_7_Coefficient_Continuity.png"
REPORT_PATH = HERE / "Phase_2_Step_7_Representation_Report.md"


def align_to_training(q: np.ndarray, split: np.ndarray,
                      raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return aligned states, sign multipliers, and training anchor indices."""
    aligned = np.empty_like(raw)
    signs = np.zeros(len(q), dtype=int)
    anchors = np.full(len(q), -1, dtype=int)
    train_indices = np.flatnonzero(split == "train")
    if len(train_indices) == 0:
        raise ValueError("No training states")

    first = int(train_indices[0])
    largest = int(np.argmax(np.abs(raw[first])))
    signs[first] = 1 if raw[first, largest] >= 0 else -1
    aligned[first] = signs[first] * raw[first]
    anchors[first] = first
    previous = first
    for index in train_indices[1:]:
        index = int(index)
        signs[index] = 1 if np.dot(aligned[previous], raw[index]) >= 0 else -1
        aligned[index] = signs[index] * raw[index]
        anchors[index] = previous
        previous = index

    for index in np.flatnonzero(split != "train"):
        index = int(index)
        anchor = int(train_indices[np.argmin(np.abs(q[train_indices] - q[index]))])
        signs[index] = 1 if np.dot(aligned[anchor], raw[index]) >= 0 else -1
        aligned[index] = signs[index] * raw[index]
        anchors[index] = anchor
    return aligned, signs, anchors


def main() -> None:
    with SPLIT_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    q = np.array([float(row["aspect_ratio_q"]) for row in rows])
    split = np.array([row["split"] for row in rows])

    raw = []
    energies = []
    gaps = []
    spins = []
    min_overlap_eigenvalues = []
    orthonormality_errors = []
    for value in q:
        mol, overlap, loewdin, h1, h2 = build_hamiltonian(float(value))
        roots, states, s2 = solve_fci(mol, h1, h2)
        raw.append(states[0].ravel(order="C"))
        energies.append(roots[0])
        gaps.append(roots[1] - roots[0])
        spins.append(s2)
        min_overlap_eigenvalues.append(np.linalg.eigvalsh(overlap).min())
        orthonormality_errors.append(np.linalg.norm(
            loewdin.T @ overlap @ loewdin - np.eye(mol.nao_nr()), ord=np.inf
        ))
    raw = np.asarray(raw)
    aligned, signs, anchors = align_to_training(q, split, raw)
    flipped_held_out = raw.copy()
    flipped_held_out[split != "train"] *= -1
    realigned, _, _ = align_to_training(q, split, flipped_held_out)
    if not np.allclose(realigned, aligned, atol=1e-12):
        raise RuntimeError("Held-out eigenvector signs altered the aligned data")

    norms = np.linalg.norm(aligned, axis=1)
    adjacent_similarity = np.array([
        abs(np.vdot(aligned[i], aligned[i + 1])) ** 2
        for i in range(len(q) - 1)
    ])
    max_coefficient_step = np.max(np.abs(np.diff(aligned, axis=0)), axis=1)
    if not np.allclose(norms, 1.0, atol=1e-8):
        raise RuntimeError("A saved FCI state is not normalized")
    if min(gaps) <= 0:
        raise RuntimeError("Ground-to-first-state gap is nonpositive")

    np.savez_compressed(
        DATA_PATH,
        aspect_ratio_q=q,
        split=split,
        raw_fci_ground_coefficients=raw.reshape(len(q), 6, 6),
        aligned_fci_ground_coefficients=aligned.reshape(len(q), 6, 6),
        sign_multiplier=signs,
        training_anchor_row=anchors,
        ground_total_energy_hartree=np.asarray(energies),
        first_gap_hartree=np.asarray(gaps),
        ground_s2=np.asarray(spins),
        adjacent_coefficient_similarity=adjacent_similarity,
        min_ao_overlap_eigenvalue=np.asarray(min_overlap_eigenvalues),
        orthonormality_infinity_norm_error=np.asarray(orthonormality_errors),
    )

    train = split == "train"
    rms = np.sqrt(np.mean(aligned[train] ** 2, axis=0))
    major = np.argsort(rms)[-6:][::-1]
    from pyscf.fci import cistring

    strings = list(cistring.make_strings(range(4), 2))
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    for coefficient_index in major:
        alpha_index, beta_index = divmod(int(coefficient_index), 6)
        label = f"C[α={strings[alpha_index]:04b}, β={strings[beta_index]:04b}]"
        axes[0].plot(q, aligned[:, coefficient_index], label=label, linewidth=1.7)
    axes[0].set_ylabel("Aligned FCI coefficient")
    axes[0].legend(fontsize=8, ncol=2, frameon=False)
    axes[1].plot((q[:-1] + q[1:]) / 2, adjacent_similarity, color="#3a668e")
    axes[1].set_ylabel("Adjacent coefficient\nsimilarity")
    axes[1].set_xlabel("Rectangle aspect ratio q")
    axes[1].set_ylim(max(0.95, float(adjacent_similarity.min()) - 0.005), 1.0005)
    grid = CONFIG["grid"]
    shaded_blocks = (
        [(low, high, "#bd4c40") for low, high in grid["test_blocks_hundredths"]]
        + [(low, high, "#e3a246") for low, high in grid["validation_blocks_hundredths"]]
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        for low, high, color in shaded_blocks:
            ax.axvspan(low / 100 - 0.005, high / 100 + 0.005,
                       color=color, alpha=0.08)
    axes[0].set_title("H₄ FCI states in labeled Löwdin orbitals; shaded blocks are held out")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    min_similarity_index = int(np.argmin(adjacent_similarity))
    max_step_index = int(np.argmax(max_coefficient_step))
    sign_flips = int(np.sum(signs == -1))
    report = f"""# Phase 2 Step 7: Comparable Wavefunction Coefficients

Each H₄ FCI state is expressed in the same *convention*: STO-3G atomic orbitals follow the fixed H1–H4 labels, and symmetric Löwdin orthogonalization produces four orthonormal orbitals at each geometry. The 36 FCI coefficients use PySCF's fixed alpha-string × beta-string order. Because the atomic orbitals move with the nuclei, the actual orbital functions differ between geometries; this convention makes their **coefficient arrays** comparable for learning.

An FCI eigenvector has an arbitrary overall sign. To choose one sign convention, the first training state's largest-magnitude coefficient is made positive. Each later training state is oriented to have positive coefficient-space dot product with the previous aligned **training** state. Validation and test reference vectors are oriented to their nearest aligned training state only after the training gauge is fixed. They do not influence training-state signs, model inputs, or model selection.

## Full-grid diagnostics

| Quantity | Result |
| --- | ---: |
| Geometries checked | {len(q)} |
| Training / validation / test | {int(np.sum(split == 'train'))} / {int(np.sum(split == 'validation'))} / {int(np.sum(split == 'test'))} |
| Minimum adjacent coefficient similarity | {adjacent_similarity.min():.8f}, between q={q[min_similarity_index]:.2f} and {q[min_similarity_index+1]:.2f} |
| Largest single coefficient step | {max_coefficient_step.max():.8f}, between q={q[max_step_index]:.2f} and {q[max_step_index+1]:.2f} |
| FCI raw-vector sign flips corrected | {sign_flips} of {len(q)} |
| Minimum ground-to-first-state gap | {1000*min(gaps):.3f} mHa |
| Minimum AO-overlap eigenvalue | {min(min_overlap_eigenvalues):.6f} |
| Maximum orthonormality error | {max(orthonormality_errors):.3e} |
| Maximum deviation of state norm from 1 | {max(abs(norms - 1)):.3e} |
| Held-out sign-flip invariance check | Passed |

![Major FCI coefficients and adjacent similarity](Phase_2_Step_7_Coefficient_Continuity.png)

Some of the six plotted coefficient curves overlap because the rectangular system has symmetry-related determinant coefficients.

The [aligned-state data](Phase_2_Step_7_Aligned_States.npz) contains raw and aligned 6 × 6 coefficient arrays, geometry labels, split labels, sign multipliers, training anchors, and diagnostic values. **Only the training rows are eligible for model fitting.**

## Your manual check

1. Follow the six coefficient curves. They should vary smoothly rather than jump from a positive value to its negative at one point.
2. Inspect the shaded test and validation intervals. Their reference vectors are shown for diagnosis only; they must stay out of training and hyperparameter selection.
3. Check the minimum adjacent similarity and largest coefficient step above. A sudden outlier would require investigating orbital ordering, sign, or a real state change before training.

**Caveat:** Adjacent coefficient similarity compares arrays in different geometry-dependent orbital bases. It is a continuity diagnostic, **not** a physical overlap or the held-out state-fidelity metric. Fidelity at a test geometry will compare prediction and FCI reference in the same basis at that *same* geometry. Near an exact degeneracy, choosing one eigenvector smoothly may become impossible; this grid has a nonzero first gap, which helps.

**Step status:** Representation and sign convention implemented; review the plot before proceeding.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saved {DATA_PATH}, {PLOT_PATH}, and {REPORT_PATH}")
    print(f"Minimum adjacent coefficient similarity: {adjacent_similarity.min():.8f}")
    print(f"Largest single coefficient step: {max_coefficient_step.max():.8f}")
    print(f"Corrected raw-vector sign flips: {sign_flips}")


if __name__ == "__main__":
    main()
