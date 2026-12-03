# Phase 6 Step 20: Computational cost

The stored 71-geometry reference dataset took **2.213 s** to generate, including integrals, FCI, and matrix assembly, on the original machine. This is a one-time labeled-data cost shared by all learned methods. The 44-state uncentered SVD took **3.076 ms** in this fresh measurement. Median selected-model training times were **0.588 s** (direct) and **1.355 s** (r=2 autoencoder), across three seeds.

On this machine (macOS-26.6.2-arm64-arm-64bit, Python 3.9.6), fresh H₄ integral construction took median **1.450 ms** over the 18 test geometries. The [cost CSV](Phase_6_Step_20_Cost_Summary.csv) separates this from median inference. Direct neural state prediction needs only q; energy scoring needs a Hamiltonian, so its quoted inference excludes H construction. Both energy-minimizing methods require H at a new geometry. Timing includes latent initialization and optimization or linear projection/eigensolve, but excludes model-file loading and plotting. Tiny submillisecond timings are noisy and should be treated as order-of-magnitude indicators.

## Your manual check

Run `bash outputs/run_phase5_6.sh analyze` and compare the cost CSV's separate columns. Check the inference log for iteration counts and failed solves. Do not compare direct-only state generation with energy-scored methods without noting H construction.

**Caveat:** This tiny H₄ benchmark cannot establish a speedup over FCI or a scaling advantage for larger molecules. The reported reference-generation time came from the dataset run; model and integral times come from their respective runs on the same environment.
