"""FCI pilot for deciding whether the proposed H4 aspect-ratio range is useful.

Run from the project directory with PySCF, NumPy, and Matplotlib installed:
    python3 outputs/phase1_step3_fci_pilot.py

Writes a CSV and a PNG beside this script. This is a pilot calculation, not
the full reference dataset or a finalized orbital-alignment procedure.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from phase1_step2_geometry import CONFIG
from h4_reference import build_hamiltonian, solve_fci


RATIOS = tuple(CONFIG["geometry"]["pilot_aspect_ratios"])
CSV_PATH = Path(__file__).with_name("Phase_1_Step_3_FCI_Pilot.csv")
PLOT_PATH = Path(__file__).with_name("Phase_1_Step_3_FCI_Pilot.png")


def calculate(q: float) -> tuple[dict[str, float], np.ndarray]:
    mol, overlap, _, h1, h2 = build_hamiltonian(q)
    energies, states, s2 = solve_fci(mol, h1, h2)
    ground = states[0]

    row = {
        "q": q,
        "ground_energy_hartree": float(energies[0]),
        "first_excitation_gap_hartree": float(energies[1] - energies[0]),
        "ground_s2": float(s2),
        "min_ao_overlap_eigenvalue": float(np.linalg.eigvalsh(overlap).min()),
    }
    return row, ground.ravel()


def main() -> None:
    try:
        import pyscf
    except ImportError as error:
        raise SystemExit("PySCF is missing. Install it in the Python environment used to run this script.") from error

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    previous_state = None
    for q in RATIOS:
        row, state = calculate(q)
        row["adjacent_coefficient_similarity"] = (
            "" if previous_state is None
            else float(abs(np.vdot(previous_state, state)) ** 2)
        )
        previous_state = state
        rows.append(row)
        print(f"q={q:.2f}  E0={row['ground_energy_hartree']:.10f} Ha  "
              f"gap={row['first_excitation_gap_hartree']:.6f} Ha  "
              f"<S²>={row['ground_s2']:.5f}", flush=True)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    q = [row["q"] for row in rows]
    fig, axes = plt.subplots(4, 1, figsize=(7.5, 10), sharex=True)
    axes[0].plot(q, [row["ground_energy_hartree"] for row in rows], "o-")
    axes[0].set_ylabel("Ground energy (Ha)")
    axes[1].plot(q, [1000 * row["first_excitation_gap_hartree"] for row in rows], "o-")
    axes[1].set_ylabel("First gap (mHa)")
    axes[2].plot(q, [row["adjacent_coefficient_similarity"] or np.nan for row in rows], "o-")
    axes[2].set_ylabel("Adjacent coefficient\nsimilarity")
    axes[2].set_ylim(0, 1.05)
    axes[3].plot(q, [row["ground_s2"] for row in rows], "o-")
    axes[3].set_ylabel("Ground ⟨S²⟩")
    axes[3].set_ylim(-0.02, 0.12)
    axes[3].set_xlabel("Rectangle aspect ratio q")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle("H₄ STO-3G FCI pilot: range check")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)
    print(f"Saved {CSV_PATH} and {PLOT_PATH}")
    print(f"PySCF version: {pyscf.__version__}; NumPy version: {np.__version__}")


if __name__ == "__main__":
    main()
