"""Score frozen predictions; report accuracy, cost, plots, robustness."""
import csv
import json
import platform
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from h4_model_metrics import score_state
from h4_reference import build_hamiltonian

HERE=Path(__file__).parent

def read_csv(name):
    with (HERE/name).open(newline="") as f:return list(csv.DictReader(f))

def save_csv(name,rows):
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    if not (HERE/"Phase_5_Step_18_Frozen_Protocol.json").exists(): raise RuntimeError("Freeze first")
    with np.load(HERE/"Phase_5_Step_18_Test_Predictions.npz",allow_pickle=False) as d:
        states=d["states"].copy(); methods=d["method"].copy(); dims=d["dimension"].copy(); seeds=d["seed"].copy()
    inference=read_csv("Phase_5_Step_18_Test_Inference.csv")
    if len(states)!=len(inference):raise RuntimeError("Prediction count mismatch")
    # The first access to held-out FCI labels occurs here, after the frozen prediction archive exists.
    with np.load(HERE/"Phase_2_Step_8_Reference_Dataset_v1.npz",allow_pickle=False) as d:
        take=np.flatnonzero(d["split"]=="test")
        q=d["aspect_ratio_q"][take].copy(); hs=d["total_hamiltonian_hartree"][take].copy()
        refs=d["aligned_fci_ground_coefficients"][take].reshape(len(take),-1).copy()
        energies=d["fci_total_energies_hartree"][take].copy()
    lookup={round(float(v),2):i for i,v in enumerate(q)}
    if len(lookup)!=18:raise RuntimeError("Unexpected test geometries")
    rows=[]
    for k,log in enumerate(inference):
        method=str(methods[k]); r=int(dims[k]); seed=int(seeds[k]); qi=float(log["q"])
        if method!=log["method"] or r!=int(log["r"]) or seed!=int(log["seed"]):raise RuntimeError("Prediction ordering mismatch")
        i=lookup[round(qi,2)]
        metrics=score_state(hs[i],refs[i],energies[i,0],states[k])
        if abs(metrics["predicted_energy_hartree"]-float(log["energy_hartree"]))>1e-9:raise RuntimeError("Energy mismatch")
        rows.append(dict(method=method,r=r,seed=seed,q=f"{qi:.2f}",
                         reference_energy_hartree=float(energies[i,0]),
                         predicted_energy_hartree=metrics["predicted_energy_hartree"],
                         absolute_energy_error_millihartree=metrics["absolute_energy_error_millihartree"],
                         fidelity=metrics["fidelity"],first_excitation_gap_millihartree=1000*(energies[i,1]-energies[i,0]),
                         inference_milliseconds=float(log["inference_milliseconds"])))
    for method in ("latent","linear","direct"):
        for r in ((2,4,8) if method!="direct" else (0,)):
            for seed in ((11,23,37) if method!="linear" else (0,)):
                group=sorted([a for a in rows if a["method"]==method and a["r"]==r and a["seed"]==seed],key=lambda a:float(a["q"]))
                for block in (group[:9],group[9:]):
                    ref0=block[0]["reference_energy_hartree"]; pred0=block[0]["predicted_energy_hartree"]
                    for a in block:a["relative_energy_error_millihartree"]=1000*abs((a["predicted_energy_hartree"]-pred0)-(a["reference_energy_hartree"]-ref0))
    save_csv("Phase_6_Step_19_Test_Per_Geometry.csv",rows)
    summary=[]
    for method in ("latent","linear","direct"):
        for r in ((2,4,8) if method!="direct" else (0,)):
            for seed in ((11,23,37) if method!="linear" else (0,)):
                group=[a for a in rows if a["method"]==method and a["r"]==r and a["seed"]==seed]
                summary.append(dict(method=method,r=r,seed=seed,
                                    mean_absolute_energy_error_millihartree=float(np.mean([a["absolute_energy_error_millihartree"] for a in group])),
                                    max_absolute_energy_error_millihartree=float(np.max([a["absolute_energy_error_millihartree"] for a in group])),
                                    mean_relative_energy_error_millihartree=float(np.mean([a["relative_energy_error_millihartree"] for a in group])),
                                    median_fidelity=float(np.median([a["fidelity"] for a in group])),
                                    minimum_fidelity=float(np.min([a["fidelity"] for a in group])),
                                    median_inference_milliseconds=float(np.median([a["inference_milliseconds"] for a in group]))))
    save_csv("Phase_6_Step_19_Test_Summary.csv",summary)
    # Main comparison: same nominal two-dimensional reduced space, seed spread retained.
    def meanerr(method,r):return [a["mean_absolute_energy_error_millihartree"] for a in summary if a["method"]==method and a["r"]==r]
    result_lines=[]
    for method,r in (("linear",2),("direct",0),("latent",2)):
        subset=[a for a in summary if a["method"]==method and a["r"]==r]
        result_lines.append(f"| {method} | {r if r else '—'} | {np.median([a['mean_absolute_energy_error_millihartree'] for a in subset]):.9f} | {np.median([a['mean_relative_energy_error_millihartree'] for a in subset]):.9f} | {np.median([a['median_fidelity'] for a in subset]):.12f} | {np.min([a['minimum_fidelity'] for a in subset]):.12f} |")
    min_gap=float(np.min(1000*(energies[:,1]-energies[:,0])))
    (HERE/"Phase_6_Step_19_Accuracy_Report.md").write_text("# Phase 6 Step 19: Held-out accuracy\n\n"
        "All 18 held-out geometries were scored against the saved Step 18 states. The matrix and reference coefficients use the same labeled orthonormal AO/determinant basis at each q. Absolute energy error is the variational gap in mHa. Relative energy error is the absolute error in the energy difference from the first q in each of the two nine-point test blocks; the anchor itself has zero relative error.\n\n"
        "| Method | Reduced r | Median across seeds of mean absolute error (mHa) | Median across seeds of mean block-relative error (mHa) | Median seed median fidelity | Worst seed minimum fidelity |\n| --- | ---: | ---: | ---: | ---: | ---: |\n"
        +"\n".join(result_lines)+"\n\n"
        "See [each geometry and seed](Phase_6_Step_19_Test_Per_Geometry.csv) and [each seed summary](Phase_6_Step_19_Test_Summary.csv). The smallest first excitation gap on the test set is "
        +f"{min_gap:.6f} mHa. A small gap can make single-state fidelity fragile; energy and overlap must be read together.\n\n"
        "## Your manual check\n\nRun `bash outputs/run_phase5_6.sh analyze`. Compare one row's energy to `state.T @ H @ state`, check all fidelities are in [0,1], and confirm all variational gaps are nonnegative. Inspect the full per-geometry CSV before quoting an average.\n\n"
        "**Caveat:** Three seeds quantify training variability, but only one geometry family and two contiguous held-out blocks were tested.\n")
    # Step 20: time actual integral construction separately; stored H means inference times exclude this common cost.
    build_times=[]
    for qi in q:
        began=time.perf_counter();build_hamiltonian(float(qi));build_times.append(1000*(time.perf_counter()-began))
    train_states=[]
    with np.load(HERE/"Phase_2_Step_9_Training_View.npz",allow_pickle=False) as d:train_states=d["aligned_fci_ground_coefficients"].reshape(44,-1).copy()
    began=time.perf_counter();np.linalg.svd(train_states.T,full_matrices=False);svd_ms=1000*(time.perf_counter()-began)
    direct_runs=read_csv("Phase_3_Step_12_Direct_Runs.csv");ae_runs=read_csv("Phase_4_Step_13_Autoencoder_Runs.csv")
    direct_train=[float(a["training_time_seconds"]) for a in direct_runs if int(a["hidden_width"])==16]
    ae_train=[float(a["training_time_seconds"]) for a in ae_runs if int(a["latent_dimension"])==2]
    fci_seconds=json.loads((HERE/"Phase_2_Step_8_Reference_Dataset_v1_Metadata.json").read_text())["elapsed_seconds"]
    costs=[]
    for method,r,training in (("linear",2,svd_ms/1000),("direct",0,np.median(direct_train)),("latent",2,np.median(ae_train))):
        subset=[a for a in summary if a["method"]==method and a["r"]==r]
        marginal=np.median([a["median_inference_milliseconds"] for a in subset])
        costs.append(dict(method=method,r=r,one_time_training_seconds=training,
                          median_inference_milliseconds=marginal,
                          median_hamiltonian_construction_milliseconds=float(np.median(build_times)) if method!="direct" else 0,
                          marginal_with_hamiltonian_milliseconds=marginal+(float(np.median(build_times)) if method!="direct" else 0)))
    save_csv("Phase_6_Step_20_Cost_Summary.csv",costs)
    (HERE/"Phase_6_Step_20_Cost_Report.md").write_text(f"""# Phase 6 Step 20: Computational cost

The stored 71-geometry reference dataset took **{fci_seconds:.3f} s** to generate, including integrals, FCI, and matrix assembly, on the original machine. This is a one-time labeled-data cost shared by all learned methods. The 44-state uncentered SVD took **{svd_ms:.3f} ms** in this fresh measurement. Median selected-model training times were **{np.median(direct_train):.3f} s** (direct) and **{np.median(ae_train):.3f} s** (r=2 autoencoder), across three seeds.

On this machine ({platform.platform()}, Python {platform.python_version()}), fresh H₄ integral construction took median **{np.median(build_times):.3f} ms** over the 18 test geometries. The [cost CSV](Phase_6_Step_20_Cost_Summary.csv) separates this from median inference. Direct neural state prediction needs only q; energy scoring needs a Hamiltonian, so its quoted inference excludes H construction. Both energy-minimizing methods require H at a new geometry. Timing includes latent initialization and optimization or linear projection/eigensolve, but excludes model-file loading and plotting. Tiny submillisecond timings are noisy and should be treated as order-of-magnitude indicators.

## Your manual check

Run `bash outputs/run_phase5_6.sh analyze` and compare the cost CSV's separate columns. Check the inference log for iteration counts and failed solves. Do not compare direct-only state generation with energy-scored methods without noting H construction.

**Caveat:** This tiny H₄ benchmark cannot establish a speedup over FCI or a scaling advantage for larger molecules. The reported reference-generation time came from the dataset run; model and integral times come from their respective runs on the same environment.
""")
    # Step 21: essential plots, seed medians at each q, test blocks shaded.
    q_all=np.array(sorted(set(q))); fig,axes=plt.subplots(3,1,figsize=(9,10),sharex=True)
    ref_curve=np.array([energies[lookup[round(float(v),2)],0] for v in q_all])
    axes[0].plot(q_all,ref_curve,"k-",label="FCI reference",linewidth=2)
    colors={"linear":"#225ea8","direct":"#f16913","latent":"#238b45"}
    for method,r in (("linear",2),("direct",0),("latent",2)):
        groups=[[a for a in rows if a["method"]==method and a["r"]==r and a["q"]==f"{v:.2f}"] for v in q_all]
        axes[0].plot(q_all,[np.median([a["predicted_energy_hartree"] for a in g]) for g in groups],"o--",label=method,color=colors[method],markersize=3)
        axes[1].plot(q_all,[np.median([a["absolute_energy_error_millihartree"] for a in g]) for g in groups],"o-",label=method,color=colors[method],markersize=3)
        axes[2].plot(q_all,[np.median([a["fidelity"] for a in g]) for g in groups],"o-",label=method,color=colors[method],markersize=3)
    axes[0].set_ylabel("Total energy (Ha)");axes[1].set_ylabel("Absolute error (mHa)");axes[2].set_ylabel("State fidelity");axes[2].set_xlabel("Aspect ratio q")
    for ax in axes:
        ax.grid(alpha=.2);ax.axvspan(1.155,1.245,color="#eeeeee");ax.axvspan(1.545,1.635,color="#eeeeee")
    axes[0].legend(ncol=4,fontsize=8);fig.suptitle("Held-out blocks (gray): primary r=2 comparison; neural seed medians")
    fig.tight_layout();fig.savefig(HERE/"Phase_6_Step_21_Main_Curves.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in ("linear","latent"):
        vals=[np.median(meanerr(method,r)) for r in (2,4,8)]
        axes[0].plot((2,4,8),np.maximum(vals,1e-12),"o-",label=method,color=colors[method])
    axes[0].set_yscale("log");axes[0].set_xlabel("Reduced dimension r");axes[0].set_ylabel("Test mean absolute error (mHa)");axes[0].legend()
    axes[1].bar([x["method"] for x in costs],[x["marginal_with_hamiltonian_milliseconds"] for x in costs],color=[colors[x["method"]] for x in costs])
    axes[1].set_ylabel("Median marginal time incl. required H (ms)")
    for ax in axes:ax.grid(axis="y",alpha=.2)
    fig.tight_layout();fig.savefig(HERE/"Phase_6_Step_21_Dimension_and_Cost.png",dpi=180);plt.close(fig)
    with np.load(HERE/"Phase_2_Step_8_Reference_Dataset_v1.npz",allow_pickle=False) as d:
        trainq=d["aspect_ratio_q"][d["split"]=="train"]
    (HERE/"Phase_6_Step_21_Plots_Report.md").write_text("# Phase 6 Step 21: Essential plots\n\n"
        "[Main held-out curves](Phase_6_Step_21_Main_Curves.png) show total energy, absolute energy error, and fidelity against q. Gray spans mark the two test blocks. Neural lines are medians across three seeds; individual seeds remain in the Step 19 CSV. [Dimension and cost](Phase_6_Step_21_Dimension_and_Cost.png) compares r=2,4,8 and median marginal cost. The training q values bracket both gray spans; there are " + str(len(trainq)) + " training geometries.\n\n"
        "## Your manual check\n\nOpen both PNGs. Confirm axis units, log scale on the dimension plot, and that small errors in the total-energy panel are visible in the absolute-error panel. Read the per-geometry CSV for seed outliers hidden by medians.\n\n"
        "**Caveat:** A log error axis floors exact numerical zeros for display. The CSV has unrounded values.\n")
    # Step 22: already predeclared three seeds and three dimensions; identify the difficult q.
    seed_spread={}
    for method,r in (("latent",2),("latent",4),("latent",8),("direct",0)):
        vals=meanerr(method,r);seed_spread[f"{method}_r{r}"]=dict(min=min(vals),median=float(np.median(vals)),max=max(vals))
    hardest=sorted([a for a in rows if a["method"]=="latent" and a["r"]==2],key=lambda a:a["absolute_energy_error_millihartree"],reverse=True)[:5]
    (HERE/"Phase_6_Step_22_Robustness_Report.md").write_text("# Phase 6 Step 22: Limited robustness study\n\n"
        "The predeclared three training seeds (11, 23, 37) and reduced dimensions (2, 4, 8) were all evaluated on the original held-out blocks. Their per-seed metrics are in the Step 19 summary. Seed ranges of mean absolute error (mHa):\n\n"
        +"\n".join(f"- {k}: {v['min']:.9f} to {v['max']:.9f}; median {v['median']:.9f}" for k,v in seed_spread.items())
        +"\n\nLargest primary latent r=2 individual errors:\n\n"
        +"\n".join(f"- q={a['q']}, seed={a['seed']}: {a['absolute_energy_error_millihartree']:.9f} mHa, fidelity {a['fidelity']:.12f}" for a in hardest)
        +"\n\nThe r=4 and r=8 linear spaces already approach numerical exactness, so this family is easy for linear reduction. A near-square or bond-stretched family would be a separate exploratory experiment; it must not replace this frozen comparison.\n\n"
        "## Your manual check\n\nRun `bash outputs/run_phase5_6.sh analyze`, compare the three r=2 seed rows, and inspect the listed hard geometries in the per-geometry CSV. Ask whether the scientific conclusion changes across seeds.\n\n"
        "**Caveat:** More dimensions can change optimization difficulty as well as representation capacity. A different geometry family is needed before claiming transfer beyond this rectangle path.\n")
    print("Step 19-22 complete; primary median mean errors mHa:", {f"{m}_r{r}":float(np.median(meanerr(m,r))) for m,r in (("linear",2),("direct",0),("latent",2))})

if __name__=="__main__":main()
