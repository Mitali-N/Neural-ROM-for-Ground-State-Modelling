# Larger molecules and active spaces: handoff

Completed staged H₄-chain control, H₆-chain and water symmetric-stretch benchmarks. All electrons and STO-3G orbitals are active, increasing fixed-M_S determinant counts from 36 to 400 and 441. This evaluates separately trained low-dimensional manifolds within each molecule, not one network transferring between molecules. No old result was replaced.

The successful pilot timings and Hamiltonian-action checks are in `pilot.json`. The initial iterative FCI pilot failed strict eigenvector checks; we resolved this before training by selecting full-space diagonalization at D≤500. No reference tolerance was weakened. The new matrix builder uses PySCF full-sector pspace rather than Python fermionic loops.

## Our method, r=2

All errors are mHa, averaged over a test region per seed and then summarized by the median across seeds.

| System | Active space | CI dimension | Interpolation MAE | Compressed MAE | Stretched MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| h4_chain | (4e, 4o) | 36 | 0.0006367526 | 0.1588788 | 0.09573879 |
| h6_chain | (6e, 6o) | 400 | 0.004162882 | 0.5266643 | 0.8453504 |
| water | (10e, 7o) | 441 | 0.004489114 | 0.4924252 | 6.472532 |

![Cross-system comparison](cross_system_comparison.png)

## Detailed evidence and manual checks

- [H₄-chain matched control](h4_chain/REPORT.md).
- [H₆-chain full (6e,6o) study](h6_chain/REPORT.md).
- [Water full (10e,7o) study](water/REPORT.md).
- [All methods, dimensions, regions](cross_system_results.csv).
- [Measured preparation and prediction costs](cost_comparison.csv).

Each report gives the exact split, network/loss/optimizer, r=2/4/8 and three-seed results, fidelity, initialization ablation, optimizer failures, FCI gaps and natural occupations, timings and reproduction commands. Every system has 28 training, five validation and 22 test geometries. Test references are generated after saved predictions. Hidden width 32 is common to all new systems, including H₄; earlier rectangle studies used width 16.

```bash
bash outputs/larger_systems_v1/run.sh h4_chain audit
bash outputs/larger_systems_v1/run.sh h6_chain audit
bash outputs/larger_systems_v1/run.sh water audit
bash outputs/larger_systems_v1/run.sh comparison
```

Review energy and fidelity together, inspect each seed and compare linear r=4/r=8 before claiming nonlinear superiority. H₄/H₆ chains share spacings and settings; water changes chemistry and geometry ranges, so it is not a pure scaling comparison. With fixed neural capacity and training budget, results do not isolate manifold expressiveness from optimization limitations. Full FCI is still inexpensive here; a speedup is not assumed.

## Boundary of this stage

No LiH, BeH₂, H₈ or expanded-basis results are claimed. These are full-active-space calculations, not a sweep of frozen-core CAS truncations within one molecule. Dense D-vector decoders and D×D Hamiltonians remain the scaling bottleneck, and the implementation caps D at 500. H₈/STO-3G would have 4,900 M_S=0 determinants and about 183 MiB per dense H; BeH₂/STO-3G has 1,225 and about 11.4 MiB. A further stage needs a new pilot and preferably matrix-free Hamiltonian action or a structured wavefunction representation. No large-system or quantum speedup is established.
