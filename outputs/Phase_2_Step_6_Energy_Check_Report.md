# Phase 2 Step 6: Independent Energy Check

The saved one- and two-electron integrals from Step 5 were used to construct the full **36 × 36** many-electron Hamiltonian explicitly with fermionic creation and annihilation operators. Nuclear repulsion was added as a scalar times the identity. The saved FCI coefficient array was flattened in its documented alpha-string × beta-string order; that ordering was checked against PySCF's determinant-string list.

## Numerical comparison

| Check | Result |
| --- | ---: |
| Stored FCI total ground energy | -2.097514042617907 Ha |
| Explicit expectation value \(\langle\psi|H|\psi\rangle/\langle\psi|\psi\rangle\) | -2.097514042617908 Ha |
| Absolute energy difference | 8.882e-16 Ha |
| Lowest eigenvalue of explicit matrix | -2.097514042617909 Ha |
| First excited eigenvalue of explicit matrix | -1.907347677938043 Ha |
| Ground and first-excited eigenvalue differences | 1.776e-15, 0.000e+00 Ha |
| State norm squared | 0.999999999999999 |
| Eigenstate residual \(\|H\psi-E_0\psi\|\) | 3.428e-15 Ha |
| Hamiltonian Hermiticity error, infinity norm | 2.534e-15 Ha |

The [explicit Hamiltonian data](Phase_2_Step_6_Hamiltonian_q1p40.npz) stores the matrix, determinant bitstring order, and its eigenvalues. The [Step 5 data](Phase_2_Step_5_Reference_q1p40.npz) stores the integrals and FCI vector used here.

## Your manual check

1. Read the first two rows: the direct expectation value should agree with the FCI energy to numerical precision.
2. Check that the lowest explicit-matrix eigenvalue also agrees with FCI. This is a separate diagonalization of the constructed matrix.
3. Check that the residual and Hermiticity errors are tiny. A matching expectation value alone would not establish that the saved state is the ground eigenvector.
4. Confirm the energy convention: the electronic integrals and nuclear repulsion are combined *once* in the explicit matrix.

**Caveat:** Both calculations use the same STO-3G integrals and geometry. This verifies the Hamiltonian and coefficient ordering within that finite model; it does not measure basis-set error relative to the real molecule. The next full sweep will repeat these consistency checks across geometries.

**Step status:** Passed; your manual review remains.
