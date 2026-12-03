# Phase 1 Step 2: H₄ Geometry Specification

## Chosen one-parameter family

Four labeled hydrogen atoms lie at the corners of a rectangle in the \(xy\) plane, centered at the origin. The parameter is the aspect ratio \(q=\text{width}/\text{height}\). We hold the rectangle's area at **1.44 Å²**, so

\[
\text{width}=\sqrt{1.44q}\ \text{Å},\qquad
\text{height}=\sqrt{1.44/q}\ \text{Å}.
\]

The **allowed range for the primary experiment is \(1.10\le q\le1.80\)**. It starts near, but does not include, the square \(q=1\), and keeps the shortest H–H side at or above about 0.894 Å. A nine-point FCI pilot accepted this range in the [Step 3 experimental specification](Phase_1_Step_3_Experimental_Specification.md).

The function is in [phase1_step2_geometry.py](phase1_step2_geometry.py). It returns these labels in the same order at every \(q\):

| Label | x | y | z |
| --- | --- | --- | --- |
| H1 | \(-w/2\) | \(-h/2\) | 0 |
| H2 | \(+w/2\) | \(-h/2\) | 0 |
| H3 | \(+w/2\) | \(+h/2\) | 0 |
| H4 | \(-w/2\) | \(+h/2\) | 0 |

All coordinates are in ångström. The labels travel counterclockwise from the lower-left corner. The connecting lines in the plot help show the shape; they do **not** represent chemical bonds that we have chosen in advance.

## Examples

| Aspect ratio \(q\) | Width (Å) | Height (Å) | Shortest H–H side (Å) |
| ---: | ---: | ---: | ---: |
| 1.10 | 1.259 | 1.144 | 1.144 |
| 1.35 | 1.394 | 1.033 | 1.033 |
| 1.60 | 1.518 | 0.949 | 0.949 |
| 1.80 | 1.610 | 0.894 | 0.894 |

![Four labeled H₄ rectangles](Phase_1_Step_2_Geometries.png)

## What to check yourself

- [ ] In the plot, H1 stays lower left, H2 lower right, H3 upper right, and H4 upper left at every parameter value.
- [ ] As \(q\) increases, the rectangle gets wider and shorter while its center and area stay fixed.
- [ ] No atoms overlap. The smallest side in this range is about 0.894 Å at \(q=1.80\).
- [ ] The chosen range makes sense for the first interpolation study. The exact square or a broader distortion would be a separate extension.

To regenerate the plot and print all four coordinate sets, run `python3 outputs/phase1_step2_geometry.py` from the project directory. The geometry function itself requires no third-party packages; plotting requires Matplotlib.

## Caveats to address in later steps

1. **The area is a design choice, not a physical constraint.** It limits one form of size variation while still changing individual H–H distances. We should document it in the report.
2. **The square can have special electronic behavior.** Excluding \(q=1\) avoids starting exactly there, but this range may still approach a small energy gap. When we calculate FCI states, we will inspect the lowest-state gap and wavefunction continuity before deciding whether to add the square as a separate stress test.
3. **Rotations and relabelings must not create duplicate data.** Using only \(q\ge1\) and one fixed label convention prevents the same rectangle from reappearing as a rotated copy with another parameter value.
4. **This is one-dimensional interpolation.** Success here would not establish transfer to arbitrary H₄ structures or larger molecules. A second geometry family would be a later extension.

**Step status:** Function and plot created; the range is accepted for the primary experiment after the Step 3 FCI pilot. Your visual check remains useful.
