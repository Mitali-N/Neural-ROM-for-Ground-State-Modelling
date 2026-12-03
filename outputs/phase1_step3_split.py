"""Generate the fixed Phase 1 H4 geometry split.

Run from the project directory:
    python3 outputs/phase1_step3_split.py

The script uses integer hundredths to avoid floating-point endpoint errors.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path


OUTPUT = Path(__file__).with_name("Phase_1_Step_3_Geometry_Split.csv")
PLOT = Path(__file__).with_name("Phase_1_Step_3_Geometry_Split.png")
CONFIG = json.loads(Path(__file__).with_name("h4_experiment_config.json").read_text())
GRID = CONFIG["grid"]


def split_for_hundredths(q100: int) -> str:
    if any(low <= q100 <= high for low, high in GRID["test_blocks_hundredths"]):
        return "test"
    if any(low <= q100 <= high for low, high in GRID["validation_blocks_hundredths"]):
        return "validation"
    return "train"


def main() -> None:
    q_values = range(GRID["q_min_hundredths"], GRID["q_max_hundredths"] + 1,
                     GRID["q_step_hundredths"])
    counts = Counter(split_for_hundredths(q100) for q100 in q_values)
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("aspect_ratio_q", "split"))
        for q100 in q_values:
            writer.writerow((f"{q100 / 100:.2f}", split_for_hundredths(q100)))
    print(f"Saved {OUTPUT}")
    print(f"{sum(counts.values())} geometries: {counts['train']} train, "
          f"{counts['validation']} validation, {counts['test']} test")
    if "--plot" in sys.argv[1:]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {"train": "#527b73", "validation": "#e3a246", "test": "#bd4c40"}
        fig, ax = plt.subplots(figsize=(11, 2.4))
        for q100 in q_values:
            split = split_for_hundredths(q100)
            ax.scatter(q100 / 100, 0, marker="s", s=55, color=colors[split])
        for split, color in colors.items():
            ax.scatter([], [], marker="s", s=55, color=color, label=split.title())
        ax.set_xlim(GRID["q_min_hundredths"] / 100 - 0.02,
                    GRID["q_max_hundredths"] / 100 + 0.02)
        ax.set_ylim(-0.16, 0.25)
        ax.set_yticks([])
        ax.set_xlabel("Rectangle aspect ratio q")
        ax.set_title(f"Blocked interpolation split across {sum(counts.values())} H₄ geometries")
        ax.legend(ncol=3, frameon=False, loc="upper center")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(PLOT, dpi=180)
        plt.close(fig)
        print(f"Saved {PLOT}")


if __name__ == "__main__":
    main()
