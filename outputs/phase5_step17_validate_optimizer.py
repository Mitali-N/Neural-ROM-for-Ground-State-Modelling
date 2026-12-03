"""Step 17: compare fixed start policies using validation references only."""
import csv
import json
from pathlib import Path
import numpy as np
from h4_neural import StateNetwork
from h4_latent_initialization import latent_start
from h4_latent_energy import optimize_latent
from h4_model_metrics import score_state

HERE=Path(__file__).parent

def main():
    with np.load(HERE/"Phase_2_Step_9_Training_View.npz") as d:
        tq=d["aspect_ratio_q"]; ts=d["aligned_fci_ground_coefficients"].reshape(len(tq),-1)
    with np.load(HERE/"Phase_2_Step_9_Validation_View.npz") as d:
        q=d["aspect_ratio_q"]; hs=d["total_hamiltonian_hartree"]
        refs=d["aligned_fci_ground_coefficients"].reshape(len(q),-1); es=d["fci_ground_energy_hartree"]
    rows=[]; traces=[]
    for r in (2,4,8):
        for seed in (11,23,37):
            model=StateNetwork.load(HERE/f"models/ae_r{r}_h16_seed{seed}.npz")
            codes=model.encode(ts)
            for i,qi in enumerate(q):
                z=latent_start("interpolated_training_codes",float(qi),model,tq,ts,codes)
                for policy in ("single","three"):
                    chosen,attempts=optimize_latent(model,z,hs[i],policy=policy)
                    scored=score_state(hs[i],refs[i],es[i],model.decode(chosen["latent"][None,:]))
                    rows.append(dict(r=r,seed=seed,q=f"{qi:.2f}",policy=policy,
                                     start_energy_hartree=attempts[0]["initial_energy"],
                                     final_energy_hartree=chosen["final_energy"],
                                     energy_error_millihartree=scored["absolute_energy_error_millihartree"],
                                     fidelity=scored["fidelity"],selected_start=chosen["start"],
                                     iterations=chosen["iterations"],gradient_norm=chosen["gradient_norm"],
                                     unsuccessful_attempts=sum(not a["success"] for a in attempts),
                                     total_time_milliseconds=1000*sum(a["elapsed_seconds"] for a in attempts),
                                     start_spread_millihartree=1000*(max(a["final_energy"] for a in attempts)-min(a["final_energy"] for a in attempts))))
                    if r==2 and seed==11 and i in (0,4,8):
                        for a in attempts:
                            for k,e in enumerate(a["trace"]):
                                traces.append(dict(q=f"{qi:.2f}",policy=policy,start=a["start"],iteration=k,energy_hartree=e))
    with (HERE/"Phase_5_Step_17_Validation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (HERE/"Phase_5_Step_17_Traces.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=traces[0]);w.writeheader();w.writerows(traces)
    # Select on primary dimension r=2; a tie favors cheaper single start.
    summary={}
    for policy in ("single","three"):
        chosen=[a for a in rows if a["r"]==2 and a["policy"]==policy]
        summary[policy]={"mean_error_millihartree":float(np.mean([a["energy_error_millihartree"] for a in chosen])),
                         "median_time_milliseconds":float(np.median([a["total_time_milliseconds"] for a in chosen]))}
    improvement=summary["single"]["mean_error_millihartree"]-summary["three"]["mean_error_millihartree"]
    policy="three" if improvement>1e-6 else "single"
    selected={"optimizer":"L-BFGS-B","maxiter":200,"gtol":1e-9,"ftol":1e-12,
              "start_policy":policy,"start_displacement":0.05 if policy=="three" else 0,
              "selection_rule":"three starts only if r=2 validation mean energy error improves by more than 1e-6 mHa; otherwise single",
              "validation_summary":summary,"test_references_used":False}
    (HERE/"Phase_5_Step_17_Selected_Optimizer.json").write_text(json.dumps(selected,indent=2)+"\n")
    selected_rows=[a for a in rows if a["policy"]==policy]
    fail=sum(a["unsuccessful_attempts"] for a in selected_rows)
    spread=max(a["start_spread_millihartree"] for a in selected_rows)
    (HERE/"Phase_5_Step_17_Optimizer_Report.md").write_text(f"""# Phase 5 Step 17: Validation optimizer

SciPy L-BFGS-B uses the analytic derivative, 200 maximum iterations, gradient tolerance $10^{{-9}}$, and relative function tolerance $10^{{-12}}$. We compared the interpolated training-code start with a fixed three-start policy (original and ±0.05 in latent coordinate 1). Within each policy the lowest molecular energy wins; FCI coefficients are never used to pick a start.

| Start policy | Primary r=2 validation mean error (mHa) | Median solve time (ms) |
| --- | ---: | ---: |
| Single | {summary['single']['mean_error_millihartree']:.9f} | {summary['single']['median_time_milliseconds']:.3f} |
| Three | {summary['three']['mean_error_millihartree']:.9f} | {summary['three']['median_time_milliseconds']:.3f} |

Selected: **{policy}** by the [predeclared rule in the settings](Phase_5_Step_17_Selected_Optimizer.json). Across selected validation solves, {fail} optimizer attempts reported unsuccessful termination; maximum energy spread among fixed starts was {spread:.6g} mHa. Full [per-geometry diagnostics](Phase_5_Step_17_Validation.csv) and [iteration traces](Phase_5_Step_17_Traces.csv) are saved.

## Your manual check

Run `bash outputs/run_phase5_6.sh step17`. Inspect the traces for q=1.36, 1.40, and 1.44: energy should fall or stay flat. Check whether a failed termination still gives a variationally valid state. Repeating this command should reproduce energies to numerical precision.

**Caveat:** L-BFGS-B success is a convergence diagnostic, not proof of the global minimum. Start sensitivity is recorded even if small. Test references remain sealed.
""")
    print("Step 17 selected",policy,"validation summary",summary,"failures",fail)

if __name__=="__main__":main()
