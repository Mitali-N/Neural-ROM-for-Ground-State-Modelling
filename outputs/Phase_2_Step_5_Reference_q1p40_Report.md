# Phase 2 Step 5: One H₄ Reference State

**Geometry:** rectangular H₄ at \(q=1.40\), with area 1.44 Å². Coordinates are in ångström.

| Atom | x (Å) | y (Å) | z (Å) |
| --- | ---: | ---: | ---: |
| H1 | -0.709930 | -0.507093 | 0.000000 |
| H2 | 0.709930 | -0.507093 | 0.000000 |
| H3 | 0.709930 | 0.507093 | 0.000000 |
| H4 | -0.709930 | 0.507093 | 0.000000 |

## Calculated results

| Quantity | Value |
| --- | ---: |
| Hartree–Fock total energy | -2.013282647437 Ha |
| FCI ground total energy | -2.097514042618 Ha |
| FCI first excited total energy | -1.907347677938 Ha |
| First excitation gap | 190.166 mHa |
| Nuclear repulsion | 2.395497493390 Ha |
| FCI ground coefficient array | 6 × 6 = 36 coefficients |
| FCI ground-state norm | 1.000000000000 |
| Ground-state ⟨S²⟩ | 9.565e-30 |
| \(X^T S X-I\) infinity-norm error | 2.345e-15 |

The [data file](Phase_2_Step_5_Reference_q1p40.npz) contains the coordinates, AO overlap matrix, Löwdin orthogonalization matrix, one- and two-electron integrals in the orthonormal basis, nuclear repulsion, both energies, and the FCI coefficient array. [Metadata](Phase_2_Step_5_Reference_q1p40_Metadata.json) records the array conventions and package versions.

## Your manual check

1. Confirm the four coordinates match the \(q=1.40\) rectangle: H1 and H4 are left, H2 and H3 are right, and no coordinates overlap.
2. Check that the energy unit is **hartree** and the coordinate unit is **ångström**. Nuclear repulsion is included in the reported total energies and stored separately from the electronic integrals.
3. Confirm the FCI energy is below the Hartree–Fock energy. FCI should be variationally no higher within this same basis.
4. Confirm the ground coefficient array is **6 × 6** and has norm **1**. The 36 entries correspond to \(inom{4}{2}\) alpha and \(inom{4}{2}\) beta determinant strings.

**Caveat:** The FCI result is exact only within the chosen STO-3G one-particle basis. The reported coefficient array is expressed in a particular orthonormal orbital convention; coefficients are not physically meaningful without that convention. Step 6 will independently evaluate this stored state's energy from the stored Hamiltonian data.

**Step status:** Computed and saved; your manual checks remain.
