# Phase 2 Step 8: Independent Dataset Verification

Three geometries were rerun using PySCF's standard restricted Hartree–Fock to FCI route, independent of the dataset script's labeled Löwdin integral transformation. The dataset SHA-256 hash was checked before the reruns.

| Aspect ratio q | Saved FCI energy (Ha) | Independent FCI energy (Ha) | Absolute difference (Ha) |
| ---: | ---: | ---: | ---: |
| 1.10 | -1.988561195538 | -1.988561195538 | 3.553e-15 |
| 1.50 | -2.126497819783 | -2.126497819783 | 8.882e-16 |
| 1.80 | -2.190603894197 | -2.190603894197 | 5.329e-15 |

All three energies agree within the 1e-9 Ha verification tolerance. This cross-check covers the ends and middle of the geometry range; the full-grid saved-Hamiltonian consistency checks appear in the main Step 8 report.
