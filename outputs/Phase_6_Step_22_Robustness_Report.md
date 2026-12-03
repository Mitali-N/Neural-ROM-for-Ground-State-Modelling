# Phase 6 Step 22: Limited robustness study

The predeclared three training seeds (11, 23, 37) and reduced dimensions (2, 4, 8) were all evaluated on the original held-out blocks. Their per-seed metrics are in the Step 19 summary. Seed ranges of mean absolute error (mHa):

- latent_r2: 0.000192663 to 0.000292834; median 0.000235146
- latent_r4: 0.000158402 to 0.000307441; median 0.000221497
- latent_r8: 0.000163560 to 0.000278392; median 0.000209000
- direct_r0: 0.002131004 to 0.003999592; median 0.003801188

Largest primary latent r=2 individual errors:

- q=1.20, seed=11: 0.000426843 mHa, fidelity 0.999999707327
- q=1.21, seed=11: 0.000425515 mHa, fidelity 0.999999709664
- q=1.19, seed=23: 0.000416560 mHa, fidelity 0.999999632792
- q=1.19, seed=11: 0.000414069 mHa, fidelity 0.999999714331
- q=1.20, seed=23: 0.000413465 mHa, fidelity 0.999999643108

The r=4 and r=8 linear spaces already approach numerical exactness, so this family is easy for linear reduction. A near-square or bond-stretched family would be a separate exploratory experiment; it must not replace this frozen comparison.

## Your manual check

Run `bash outputs/run_phase5_6.sh analyze`, compare the three r=2 seed rows, and inspect the listed hard geometries in the per-geometry CSV. Ask whether the scientific conclusion changes across seeds.

**Caveat:** More dimensions can change optimization difficulty as well as representation capacity. A different geometry family is needed before claiming transfer beyond this rectangle path.
