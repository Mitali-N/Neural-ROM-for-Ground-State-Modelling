"""Generate a labeled, fixed-area family of planar H4 rectangles.

Run: python3 phase1_step2_geometry.py
Requires matplotlib only for the example plot; the geometry function uses the
Python standard library.
"""

from __future__ import annotations

import math
import json
from pathlib import Path


CONFIG = json.loads(Path(__file__).with_name("h4_experiment_config.json").read_text())
GEOMETRY = CONFIG["geometry"]
AREA_ANGSTROM2 = GEOMETRY["area_angstrom2"]
MIN_ASPECT_RATIO = GEOMETRY["aspect_ratio_min"]
MAX_ASPECT_RATIO = GEOMETRY["aspect_ratio_max"]
EXAMPLE_RATIOS = tuple(GEOMETRY["example_aspect_ratios"])


def h4_rectangle(aspect_ratio: float) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Return labeled (x, y, z) H coordinates in angstrom.

    aspect_ratio = width / height. The rectangle is centered at the origin,
    lies in the xy plane, and has the constant area set in the config file.
    Labels run counterclockwise from the bottom-left corner.
    """
    if not math.isfinite(aspect_ratio) or not MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
        raise ValueError(
            f"aspect_ratio must be finite and in "
            f"[{MIN_ASPECT_RATIO}, {MAX_ASPECT_RATIO}]"
        )

    width = math.sqrt(AREA_ANGSTROM2 * aspect_ratio)
    height = math.sqrt(AREA_ANGSTROM2 / aspect_ratio)
    x, y = width / 2, height / 2

    return (
        ("H1", (-x, -y, 0.0)),
        ("H2", ( x, -y, 0.0)),
        ("H3", ( x,  y, 0.0)),
        ("H4", (-x,  y, 0.0)),
    )


def save_example_plot(path: Path) -> None:
    """Save four labeled examples using a common, equal-coordinate scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(EXAMPLE_RATIOS), figsize=(12, 3.5), sharex=True, sharey=True)
    for ax, ratio in zip(axes, EXAMPLE_RATIOS):
        atoms = h4_rectangle(ratio)
        xy = [coords[:2] for _, coords in atoms]
        closed = xy + [xy[0]]
        ax.plot([p[0] for p in closed], [p[1] for p in closed], color="#3a668e", linewidth=1.5)
        ax.scatter([p[0] for p in xy], [p[1] for p in xy], color="#be4435", s=70, zorder=3)
        for label, (x, y, _) in atoms:
            vertical_offset = -14 if y < 0 else 9
            ax.annotate(label, (x, y), xytext=(0, vertical_offset),
                        textcoords="offset points", ha="center", fontsize=9)
        width = math.sqrt(AREA_ANGSTROM2 * ratio)
        height = math.sqrt(AREA_ANGSTROM2 / ratio)
        ax.set_title(f"q = {ratio:.2f}\n{width:.3f} × {height:.3f} Å", fontsize=10)
        ax.set_xlim(-0.95, 0.95)
        ax.set_ylim(-0.78, 0.78)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
        ax.set_xlabel("x (Å)")
    axes[0].set_ylabel("y (Å)")
    fig.suptitle(f"Planar H₄ rectangles: constant area {AREA_ANGSTROM2:.2f} Å²", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    for ratio in EXAMPLE_RATIOS:
        print(f"q = {ratio:.2f}")
        for label, coords in h4_rectangle(ratio):
            print(f"  {label}: ({coords[0]: .6f}, {coords[1]: .6f}, {coords[2]: .6f}) Å")
    plot_path = Path(__file__).with_name("Phase_1_Step_2_Geometries.png")
    save_example_plot(plot_path)
    print(f"Saved {plot_path}")
