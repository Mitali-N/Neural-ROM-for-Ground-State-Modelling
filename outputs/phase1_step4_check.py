"""Check the pinned reference environment and inspect the pilot data.

Run from the project directory with the project Python environment:
    python outputs/phase1_step4_check.py
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from importlib import metadata
from pathlib import Path

from phase1_step2_geometry import CONFIG, h4_rectangle
from phase1_step3_fci_pilot import calculate
from phase1_step3_split import split_for_hundredths


HERE = Path(__file__).parent


def check_versions() -> None:
    lines = (HERE / "requirements_reference.txt").read_text().splitlines()
    mismatches = []
    for line in lines:
        name, expected = line.split("==")
        actual = metadata.version(name)
        if actual != expected:
            mismatches.append(f"{name}: installed {actual}, expected {expected}")
    if mismatches:
        raise RuntimeError("Package version mismatch:\n" + "\n".join(mismatches))
    print(f"Package versions: all {len(lines)} match requirements_reference.txt")


def check_geometry_and_split() -> None:
    grid = CONFIG["grid"]
    values = list(range(grid["q_min_hundredths"], grid["q_max_hundredths"] + 1,
                        grid["q_step_hundredths"]))
    with (HERE / "Phase_1_Step_3_Geometry_Split.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(values):
        raise RuntimeError("Split CSV row count does not match config")
    for row, q100 in zip(rows, values):
        if row["aspect_ratio_q"] != f"{q100 / 100:.2f}":
            raise RuntimeError(f"Split CSV q mismatch at {q100}")
        if row["split"] != split_for_hundredths(q100):
            raise RuntimeError(f"Split CSV assignment mismatch at {q100}")
        atoms = h4_rectangle(q100 / 100)
        if [label for label, _ in atoms] != ["H1", "H2", "H3", "H4"]:
            raise RuntimeError(f"Atom labels changed at {q100}")
        width = atoms[1][1][0] - atoms[0][1][0]
        height = atoms[3][1][1] - atoms[0][1][1]
        if not math.isclose(width * height, CONFIG["geometry"]["area_angstrom2"],
                            rel_tol=1e-12):
            raise RuntimeError(f"Geometry area mismatch at {q100}")
    counts = Counter(row["split"] for row in rows)
    print(f"Geometry split: {counts['train']} train, {counts['validation']} validation, "
          f"{counts['test']} test; labels and area consistent")


def review_pilot() -> None:
    with (HERE / "Phase_1_Step_3_FCI_Pilot.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    expected_q = CONFIG["geometry"]["pilot_aspect_ratios"]
    if [float(row["q"]) for row in rows] != expected_q:
        raise RuntimeError("Pilot CSV q values do not match config")
    gaps = [float(row["first_excitation_gap_hartree"]) for row in rows]
    s2 = [abs(float(row["ground_s2"])) for row in rows]
    similarities = [float(row["adjacent_coefficient_similarity"])
                    for row in rows[1:]]
    if min(gaps) <= 0 or max(s2) > 1e-6:
        raise RuntimeError("Pilot has a nonpositive gap or unexpected ground-state spin")
    print(f"Pilot: {len(rows)} points; gap {min(gaps)*1000:.1f}–"
          f"{max(gaps)*1000:.1f} mHa; minimum adjacent coefficient "
          f"similarity {min(similarities):.4f}")

    # A fresh calculation checks that the installed package can reproduce one
    # saved reference result in the current environment.
    fresh, _ = calculate(1.40)
    saved = next(float(row["ground_energy_hartree"]) for row in rows
                 if float(row["q"]) == 1.40)
    difference = abs(fresh["ground_energy_hartree"] - saved)
    if difference > 1e-8:
        raise RuntimeError(f"Fresh FCI energy differs from pilot by {difference} Ha")
    print(f"Fresh q=1.40 FCI energy reproduces pilot within {difference:.2e} Ha")


if __name__ == "__main__":
    check_versions()
    check_geometry_and_split()
    review_pilot()
    print("Reference environment check passed")
