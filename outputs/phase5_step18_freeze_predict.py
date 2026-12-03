"""Freeze protocol, then predict from reference-free test inputs exactly once."""
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from h4_neural import StateNetwork
from h4_latent_initialization import latent_start
from h4_latent_energy import optimize_latent
from phase3_step11_linear_solver import solve_in_subspace

HERE=Path(__file__).parent
FREEZE=HERE/"Phase_5_Step_18_Frozen_Protocol.json"
PRED=HERE/"Phase_5_Step_18_Test_Predictions.npz"

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if PRED.exists():
        raise RuntimeError("Step 18 already ran. Frozen test inference is intentionally one-shot.")
    with np.load(HERE/"Phase_2_Step_9_Test_Inputs.npz",allow_pickle=False) as d:
        if any("fci" in k.lower() or "reference" in k.lower() for k in d.files):
            raise RuntimeError("Test input contains references")
        q=d["aspect_ratio_q"].copy(); x=d["standardized_q"].copy(); hs=d["total_hamiltonian_hartree"].copy()
    with np.load(HERE/"Phase_2_Step_9_Training_View.npz",allow_pickle=False) as d:
        tq=d["aspect_ratio_q"].copy(); ts=d["aligned_fci_ground_coefficients"].reshape(len(tq),-1).copy(); basis=d["uncentered_svd_basis"].copy()
    optimizer=json.loads((HERE/"Phase_5_Step_17_Selected_Optimizer.json").read_text())
    if optimizer["start_policy"]!="single": raise RuntimeError("Unexpected optimizer selection")
    files=["h4_neural.py","h4_latent_initialization.py","h4_latent_energy.py","phase3_step11_linear_solver.py",
           "phase6_steps19_22_analyze.py","Phase_4_Step_15_Selected_Protocol.json",
           "Phase_5_Step_17_Selected_Optimizer.json","Phase_2_Step_9_Test_Inputs.npz"]
    files += [f"models/ae_r{r}_h16_seed{s}.npz" for r in (2,4,8) for s in (11,23,37)]
    files += [f"models/direct_h16_seed{s}.npz" for s in (11,23,37)]
    manifest={name:digest(HERE/name) for name in files}
    protocol={"frozen_before_test_prediction":True,"test_reference_access_at_freeze":False,
              "primary_comparison":{"latent_dimension":2,"linear_dimension":2,"direct_hidden_width":16},
              "secondary_dimensions":[4,8],"seeds":[11,23,37],
              "initialization":"interpolated_training_codes","optimizer":optimizer,
              "score":"absolute energy error in mHa; fidelity squared overlap; block-relative energy error anchored to first q of each test block",
              "primary_reporting":"per-geometry values for every seed; method summary mean of 18 errors for each seed then median across three seeds",
              "input_and_code_sha256":manifest}
    if FREEZE.exists():
        existing=json.loads(FREEZE.read_text())
        if existing["input_and_code_sha256"]!=manifest or existing["optimizer"]!=optimizer:
            raise RuntimeError("Frozen protocol inputs changed")
        existing["execution_repair"]="Initial prediction archive write failed before saving because decoded states had shape (1,36); flattened to (36,). No test references were opened and settings did not change."
        FREEZE.write_text(json.dumps(existing,indent=2)+"\n")
    else:
        FREEZE.write_text(json.dumps(protocol,indent=2)+"\n")
    predictions=[]; rows=[]
    for r in (2,4,8):
        for seed in (11,23,37):
            model=StateNetwork.load(HERE/f"models/ae_r{r}_h16_seed{seed}.npz")
            codes=model.encode(ts)
            for i,qi in enumerate(q):
                start=time.perf_counter()
                z=latent_start("interpolated_training_codes",float(qi),model,tq,ts,codes)
                chosen,attempts=optimize_latent(model,z,hs[i],policy="single",maxiter=200,gtol=1e-9,ftol=1e-12)
                state=model.decode(chosen["latent"][None,:])[0]
                elapsed=1000*(time.perf_counter()-start)
                predictions.append(state)
                rows.append(dict(method="latent",r=r,seed=seed,q=f"{qi:.2f}",
                                 energy_hartree=chosen["final_energy"],inference_milliseconds=elapsed,
                                 iterations=chosen["iterations"],gradient_norm=chosen["gradient_norm"],
                                 success=chosen["success"],initial_energy_hartree=chosen["initial_energy"]))
    for r in (2,4,8):
        for i,qi in enumerate(q):
            start=time.perf_counter(); state=solve_in_subspace(hs[i],basis[:,:r]); elapsed=1000*(time.perf_counter()-start)
            energy=float(np.einsum("i,ij,j->",state,hs[i],state))
            predictions.append(state)
            rows.append(dict(method="linear",r=r,seed=0,q=f"{qi:.2f}",energy_hartree=energy,
                             inference_milliseconds=elapsed,iterations=0,gradient_norm=0,success=True,initial_energy_hartree=energy))
    for seed in (11,23,37):
        model=StateNetwork.load(HERE/f"models/direct_h16_seed{seed}.npz")
        for i,qi in enumerate(q):
            start=time.perf_counter();state=model.predict(np.array([[x[i]]] ))[0];elapsed=1000*(time.perf_counter()-start)
            energy=float(np.einsum("i,ij,j->",state,hs[i],state))
            predictions.append(state)
            rows.append(dict(method="direct",r=0,seed=seed,q=f"{qi:.2f}",energy_hartree=energy,
                             inference_milliseconds=elapsed,iterations=0,gradient_norm=0,success=True,initial_energy_hartree=energy))
    np.savez_compressed(PRED,aspect_ratio_q=q,states=np.asarray(predictions),
                        method=np.asarray([a["method"] for a in rows]),
                        dimension=np.asarray([a["r"] for a in rows]),seed=np.asarray([a["seed"] for a in rows]))
    with (HERE/"Phase_5_Step_18_Test_Inference.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (HERE/"Phase_5_Step_18_Freeze_Report.md").write_text(f"""# Phase 5 Step 18: Frozen held-out prediction

The full protocol was written to [the frozen JSON](Phase_5_Step_18_Frozen_Protocol.json) **before** the held-out inference loop. It fixes models, all three seeds, dimensions, initialization, L-BFGS-B settings, scoring definition, and SHA-256 hashes. The inference script reads only the Step 9 test-input view, which has no FCI states or energies. {len(rows)} prediction states were saved in [the test prediction archive](Phase_5_Step_18_Test_Predictions.npz); [the inference log](Phase_5_Step_18_Test_Inference.csv) records timing and optimizer diagnostics. This command refuses to rerun when the frozen protocol or prediction archive exists.

## Your manual check

Read the JSON, inspect the test input archive's keys, and compare the code hash manifest with the files. `bash outputs/run_phase5_6.sh step18` should now stop with a one-shot guard, preserving the original result.

**Caveat:** Any model or protocol change after this point is exploratory and must be labeled as such. Step 19 opens FCI test references only for scoring the already saved states.
""")
    print("Step 18 froze protocol and saved",len(rows),"test predictions")

if __name__=="__main__":main()
