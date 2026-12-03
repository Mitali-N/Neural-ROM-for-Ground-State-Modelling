"""Frozen, reference-isolated pipeline for the larger-molecule benchmarks."""
from __future__ import annotations
import argparse
import json
import sys
import time
import platform
from pathlib import Path
import numpy as np
import scipy
import pyscf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from engine import SYSTEMS,inputs,reference

HERE=Path(__file__).resolve().parent
OUTPUTS=HERE.parent
sys.path.insert(0,str(OUTPUTS/"generalization_extension_v1"))
from studies import digest,now,write_json,csv_write,csv_read,load,pack,train_gauge,aligned_validation
from h4_neural import StateNetwork,train_model,check_autoencoder_gradient
from h4_latent_energy import optimize_latent,energy_gradient
from phase3_step11_linear_solver import solve_in_subspace

SEEDS=(11,23,37)
DIMS=(2,4,8)
REGIONS=("interpolation","compressed","stretched")

def prepare(system):
    folder=HERE/system
    if (folder/"design.json").exists():raise RuntimeError("Existing design; use a new version")
    measured=next(a for a in json.loads((HERE/"pilot.json").read_text()) if a["system"]==system)
    assert measured["status"]=="passed" and measured["dimension"]<=500
    assert measured["fci_seconds"]<10 and measured["estimated_10000_updates_seconds"]<120
    folder.mkdir(exist_ok=True)
    write_json(folder/"original_hashes.json",{str(p.relative_to(OUTPUTS)):digest(p) for p in OUTPUTS.rglob("*") if p.is_file() and HERE not in p.parents})
    if system!="water":
        dev=np.arange(44,77)/40;mask=np.isin(np.arange(44,77),np.arange(58,63))
        control=np.arange(89,146,8)/80;short=np.arange(36,41)/40;long=np.arange(40,49)/20
        parameter="equal nearest-neighbor H-H spacing (Angstrom); linear chain"
    else:
        dev=np.arange(64,97)/80;mask=np.isin(np.arange(64,97),np.arange(78,83))
        control=np.arange(129,186,8)/160;short=np.arange(56,61)/80;long=np.arange(26,35)/20
        parameter="equal O-H bond length (Angstrom); fixed H-O-H angle 104.5 degrees"
    tr,va=dev[~mask],dev[mask];test=np.r_[control,short,long]
    regions=np.array(["interpolation"]*len(control)+["compressed"]*len(short)+["stretched"]*len(long))
    assert (len(tr),len(va),len(test))==(28,5,22) and len(set(np.round(np.r_[dev,test],8)))==55
    design=dict(system=system,created_utc=now(),basis="STO-3G",active_space=SYSTEMS[system],all_orbitals_active=True,frozen_core=False,
                sector="Nalpha=Nbeta=Ne/2; no spatial symmetry or total-spin projection",parameter=parameter,
                train=tr.tolist(),validation=va.tolist(),test=test.tolist(),regions=regions.tolist(),dimensions=list(DIMS),seeds=list(SEEDS),primary_r=2,hidden_width=32,
                architecture="D-32-r-32-D tanh/linear/tanh/linear plus final L2 norm; direct 1-32-D",
                training=dict(ae_steps=10000,direct_steps=8000,learning_rate=.003,weight_decay=1e-7,validation_every=50,patience_checks=30),
                search=dict(policy="single",maxiter=200,gtol=1e-9,ftol=1e-12),
                initialization="training-code interpolation inside range; endpoint code outside; no test warm starts",
                reference_solver="full-space PySCF FCI diagonalization at D<=500; strict residual/eigenvalue checks; pilot random-vector contraction and explicit H4 checks",
                selection="fixed hyperparameters; validation coefficient loss chooses checkpoints; no test tuning",
                test_policy="test FCI generated after predictions saved; separately trained networks per molecule")
    write_json(folder/"design.json",design);began=time.perf_counter()
    for name,values in (("train",tr),("validation",va)):
        items=[]
        for a in values:
            item=inputs(system,float(a));item.update(reference(item));items.append(item)
        np.savez_compressed(folder/f"{name}.npz",**pack(items))
    np.savez_compressed(folder/"test_inputs.npz",**pack([inputs(system,float(a)) for a in test]),region=regions)
    csv_write(folder/"geometry_split.csv",[dict(parameter=float(a),role=role,region=(str(regions[i]) if role=="test" else role)) for role,values in (("train",tr),("validation",va),("test",test)) for i,a in enumerate(values)])
    write_json(folder/"environment.json",dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pyscf=pyscf.__version__,device="CPU",threads=1,prepare_seconds=time.perf_counter()-began))
    print(system,"prepared: 28 train / 5 validation / 22 test",flush=True)

def train(system):
    folder=HERE/system
    if (folder/"frozen.json").exists():raise RuntimeError("Already frozen")
    design=json.loads((folder/"design.json").read_text());d=load(folder/"train.npz");v=load(folder/"validation.npz")
    x=d["parameter"][:,None];vx=v["parameter"][:,None]
    states,parents,min_overlap=train_gauge(x,d["state"]);val=aligned_validation(vx,x,states,v["state"])
    mean,std=float(x.mean()),float(x.std());dim=states.shape[1]
    began=time.perf_counter();basis,sv,_=np.linalg.svd(states.T,full_matrices=False);svd_seconds=time.perf_counter()-began
    np.savez_compressed(folder/"preprocessing.npz",q=x[:,0],states=states,parents=parents,basis=basis,singular_values=sv,mean=mean,std=std)
    assert check_autoencoder_gradient()<1e-5
    rows=[];history=[];max_gradient_error=0;modeldir=folder/"models";modeldir.mkdir(exist_ok=True)
    settings=design["training"];width=design["hidden_width"]
    for method,r in [("ae",r) for r in DIMS]+[("direct",0)]:
        for seed in SEEDS:
            model=StateNetwork([dim,width,r,width,dim] if method=="ae" else [1,width,dim],
                               ["tanh","linear","tanh","linear"] if method=="ae" else ["tanh","linear"],seed)
            tx,tv=(states,val) if method=="ae" else ((x-mean)/std,(vx-mean)/std)
            result=train_model(model,tx,states,tv,val,steps=settings[f"{method}_steps"],**{k:settings[k] for k in ("learning_rate","weight_decay","validation_every","patience_checks")})
            model.save(modeldir/f"{method}_r{r}_s{seed}.npz",seed=seed,best_step=result["best_step"])
            rows.append(dict(method=method,r=r,seed=seed,dimension=dim,parameters=sum(a.size for a in model.weights+model.biases),best_step=result["best_step"],final_step=result["final_step"],validation_loss=result["best_validation_loss"],training_seconds=result["elapsed_seconds"]))
            for step,loss,vl in result["history"]:history.append(dict(method=method,r=r,seed=seed,step=int(step),regularized_training_loss=loss,validation_loss=vl))
            if method=="ae":
                z=model.encode(states[:1])[0]+.02;H=v["H"][0];_,g=energy_gradient(model,z,H)
                numeric=np.array([(energy_gradient(model,z+1e-5*np.eye(r)[i],H)[0]-energy_gradient(model,z-1e-5*np.eye(r)[i],H)[0])/2e-5 for i in range(r)])
                error=float(np.max(abs(g-numeric)));assert error<1e-6;max_gradient_error=max(max_gradient_error,error)
            print(system,method,"r",r,"seed",seed,"validation",f"{result['best_validation_loss']:.3g}","seconds",f"{result['elapsed_seconds']:.2f}",flush=True)
    csv_write(folder/"training_runs.csv",rows);csv_write(folder/"training_history.csv",history)
    files=[Path(__file__),HERE/"engine.py",HERE/"pilot.json",folder/"design.json",folder/"train.npz",folder/"validation.npz",folder/"test_inputs.npz",folder/"preprocessing.npz"]+list(modeldir.glob("*.npz"))
    files+=[OUTPUTS/name for name in ("h4_neural.py","h4_latent_energy.py","generalization_extension_v1/studies.py","phase3_step11_linear_solver.py")]
    write_json(folder/"frozen.json",dict(frozen_utc=now(),minimum_training_gauge_overlap=min_overlap,svd_seconds=svd_seconds,max_gradient_error=max_gradient_error,hashes={str(p.relative_to(OUTPUTS)):digest(p) for p in files}))

def verify(folder):
    f=json.loads((folder/"frozen.json").read_text())
    for p,h in f["hashes"].items():assert digest(OUTPUTS/p)==h,p
    return f

def start_code(a,p,codes):return np.array([np.interp(a,p["q"],codes[:,j]) for j in range(codes.shape[1])])

def predict(system):
    folder=HERE/system;verify(folder)
    if (folder/"predictions.npz").exists() or (folder/"test_references.npz").exists():raise RuntimeError("Predictions already exist")
    d=load(folder/"test_inputs.npz");p=load(folder/"preprocessing.npz");config=json.loads((folder/"design.json").read_text())["search"]
    assert not any(k in d for k in ("state","energy","gap","ground_projector"))
    logs=[];states=[];starts=[];traces=[]
    for method,r,seed in [("latent",r,s) for r in DIMS for s in SEEDS]+[("linear",r,0) for r in DIMS]+[("direct",0,s) for s in SEEDS]:
        if method!="linear":model=StateNetwork.load(folder/f"models/{'ae' if method=='latent' else 'direct'}_r{r}_s{seed}.npz")
        if method=="latent":codes=model.encode(p["states"])
        for i,a in enumerate(d["parameter"]):
            began=time.perf_counter();H=d["H"][i]
            if method=="latent":
                z=start_code(a,p,codes);initial=model.decode(z[None,:])[0];chosen,_=optimize_latent(model,z,H,**config)
                psi=model.decode(chosen["latent"][None,:])[0];details={k:chosen[k] for k in ("success","message","iterations","gradient_norm")}
                for it,e in enumerate(chosen["trace"]):traces.append(dict(r=r,seed=seed,test_index=i,iteration=it,energy_Ha=e))
            elif method=="linear":
                psi=solve_in_subspace(H,p["basis"][:,:r]);initial=psi;details=dict(success=True,message="reduced eigensolve",iterations=0,gradient_norm=0)
            else:
                psi=model.predict(np.array([[(a-p["mean"])/p["std"]]]))[0];initial=psi;details=dict(success=True,message="direct prediction",iterations=0,gradient_norm=0)
            elapsed=time.perf_counter()-began;e=float(np.einsum("i,ij,j->",psi,H,psi));e0=float(np.einsum("i,ij,j->",initial,H,initial))
            assert np.all(np.isfinite(psi)) and abs(np.linalg.norm(psi)-1)<1e-10
            assert method!="latent" or e<=e0+1e-8
            logs.append(dict(system=system,method=method,r=r,seed=seed,test_index=i,parameter=a,region=str(d["region"][i]),energy_Ha=e,initial_energy_Ha=e0,inference_seconds=elapsed,**details))
            states.append(psi);starts.append(initial)
    np.savez_compressed(folder/"predictions.npz",states=np.array(states),initial_states=np.array(starts))
    csv_write(folder/"inference.csv",logs);csv_write(folder/"optimizer_traces.csv",traces)
    write_json(folder/"prediction_receipt.json",dict(saved_utc=now(),prediction_hash=digest(folder/"predictions.npz"),inference_hash=digest(folder/"inference.csv"),count=len(logs)))
    print(system,"saved",len(logs),"predictions before test FCI generation",flush=True)

def score(system):
    folder=HERE/system;verify(folder);receipt=json.loads((folder/"prediction_receipt.json").read_text())
    assert digest(folder/"predictions.npz")==receipt["prediction_hash"] and digest(folder/"inference.csv")==receipt["inference_hash"]
    d=load(folder/"test_inputs.npz")
    if not (folder/"test_references.npz").exists():
        refs=[reference({k:a[i] for k,a in d.items() if k!="region"}) for i in range(len(d["parameter"]))]
        np.savez_compressed(folder/"test_references.npz",**pack(refs))
        write_json(folder/"reference_receipt.json",dict(created_utc=now(),reference_hash=digest(folder/"test_references.npz")))
    refs=load(folder/"test_references.npz");pred=load(folder/"predictions.npz");rows=[]
    for k,log in enumerate(csv_read(folder/"inference.csv")):
        i=int(log["test_index"]);psi=pred["states"][k];initial=pred["initial_states"][k]
        delta=float(log["energy_Ha"])-refs["energy"][i];assert delta>=-1e-8
        fid=float(np.dot(psi,refs["state"][i])**2);sub=float(np.einsum("i,ij,j->",psi,refs["ground_projector"][i],psi));assert -1e-10<=fid<=1+1e-10
        rows.append(dict(**log,reference_energy_Ha=refs["energy"][i],signed_error_Ha=delta,error_mHa=1000*abs(delta),fidelity=float(np.clip(fid,0,1)),ground_subspace_fidelity=float(np.clip(sub,0,1)),gap_mHa=1000*refs["gap"][i],ground_multiplicity=int(refs["ground_multiplicity"][i]),fractional_occupation_index=refs["fractional_occupation_index"][i],initial_error_mHa=1000*abs(float(log["initial_energy_Ha"])-refs["energy"][i]),initial_fidelity=float(np.clip(np.dot(initial,refs["state"][i])**2,0,1))))
    csv_write(folder/"per_geometry.csv",rows);summaries=[]
    for method,r,seed,region in sorted({(a["method"],int(a["r"]),int(a["seed"]),a["region"]) for a in rows}):
        group=[a for a in rows if (a["method"],int(a["r"]),int(a["seed"]),a["region"])==(method,r,seed,region)]
        summaries.append(dict(system=system,method=method,r=r,seed=seed,region=region,MAE_mHa=float(np.mean([a["error_mHa"] for a in group])),max_error_mHa=max(a["error_mHa"] for a in group),min_fidelity=min(a["fidelity"] for a in group),initial_MAE_mHa=float(np.mean([a["initial_error_mHa"] for a in group])),median_inference_ms=float(np.median([float(a["inference_seconds"])*1000 for a in group])),unsuccessful=sum(a["success"]!="True" for a in group)))
    csv_write(folder/"summary_by_seed.csv",summaries);aggregate=[]
    for method,r,region in sorted({(a["method"],a["r"],a["region"]) for a in summaries}):
        group=[a for a in summaries if (a["method"],a["r"],a["region"])==(method,r,region)]
        aggregate.append(dict(system=system,dimension=SYSTEMS[system]["dimension"],method=method,r=r,region=region,median_MAE_mHa=float(np.median([a["MAE_mHa"] for a in group])),min_seed_MAE_mHa=min(a["MAE_mHa"] for a in group),max_seed_MAE_mHa=max(a["MAE_mHa"] for a in group),worst_fidelity=min(a["min_fidelity"] for a in group),max_error_mHa=max(a["max_error_mHa"] for a in group),initial_median_MAE_mHa=float(np.median([a["initial_MAE_mHa"] for a in group])),median_inference_ms=float(np.median([a["median_inference_ms"] for a in group])),unsuccessful=sum(a["unsuccessful"] for a in group)))
    csv_write(folder/"summary_by_region.csv",aggregate)
    csv_write(folder/"reference_diagnostics.csv",[dict(parameter=a,region=str(d["region"][i]),energy_Ha=refs["energy"][i],gap_mHa=1000*refs["gap"][i],s2=refs["s2"][i],fractional_occupation_index=refs["fractional_occupation_index"][i],residual=refs["residual"][i],fci_seconds=refs["fci_seconds"][i]) for i,a in enumerate(d["parameter"])])
    for a in aggregate:
        if a["method"]=="latent" and a["r"]==2:print(a,flush=True)

def plots(system):
    folder=HERE/system;rows=csv_read(folder/"per_geometry.csv");summary=csv_read(folder/"summary_by_region.csv")
    fig,axes=plt.subplots(2,3,figsize=(12,6.7));colors={"latent":"#238b45","linear":"#225ea8","direct":"#d77917"}
    for j,region in enumerate(REGIONS):
        for method,r in (("latent",2),("linear",2),("direct",0)):
            group=[a for a in rows if a["method"]==method and int(a["r"])==r and a["region"]==region];xx=np.array(sorted({float(a["parameter"]) for a in group}))
            for panel,key in ((0,"error_mHa"),(1,"fidelity")):
                values=[[float(a[key]) for a in group if float(a["parameter"])==x] for x in xx]
                if panel==1:values=[[1-v for v in vs] for vs in values]
                med=np.maximum([np.median(v) for v in values],1e-14);low=np.maximum([min(v) for v in values],1e-14);high=np.maximum([max(v) for v in values],1e-14)
                axes[panel,j].plot(xx,med,"o-",ms=3,color=colors[method],label=method);axes[panel,j].fill_between(xx,low,high,color=colors[method],alpha=.15)
                axes[panel,j].set_yscale("log");axes[panel,j].grid(alpha=.2)
        axes[0,j].set_title(region);axes[1,j].set_xlabel("O–H length (Å)" if system=="water" else "H–H spacing (Å)")
    axes[0,0].set_ylabel("Energy error (mHa)");axes[1,0].set_ylabel("Infidelity 1 − F");axes[0,0].legend();fig.suptitle(f"{system}: r=2; seed medians and ranges")
    fig.tight_layout();fig.savefig(folder/"accuracy.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for ax,region in zip(axes,REGIONS):
        for method in ("latent","linear"):
            vals=[float(next(a["median_MAE_mHa"] for a in summary if a["method"]==method and int(a["r"])==r and a["region"]==region)) for r in DIMS]
            ax.plot(DIMS,np.maximum(vals,1e-12),"o-",label=method,color=colors[method])
        ax.set_title(region);ax.set_yscale("log");ax.set_xlabel("Reduced dimension r");ax.grid(alpha=.2)
    axes[0].set_ylabel("Median seed MAE (mHa)");axes[0].legend();fig.tight_layout();fig.savefig(folder/"dimensions.png",dpi=180);plt.close(fig)

def report(system):
    folder=HERE/system;design=json.loads((folder/"design.json").read_text());ref=load(folder/"test_references.npz");summary=csv_read(folder/"summary_by_region.csv")
    table="| Region | Method | r | Median seed MAE (mHa) | Seed MAE range | Worst fidelity |\n| --- | --- | ---: | ---: | --- | ---: |\n"
    for region in REGIONS:
        for method,r in (("latent",2),("linear",2),("direct",0),("latent",4),("linear",4),("latent",8),("linear",8)):
            a=next(a for a in summary if a["region"]==region and a["method"]==method and int(a["r"])==r)
            table+=f"| {region} | {method} | {r or '—'} | {float(a['median_MAE_mHa']):.7g} | {float(a['min_seed_MAE_mHa']):.5g}–{float(a['max_seed_MAE_mHa']):.5g} | {float(a['worst_fidelity']):.9f} |\n"
    failed=sum(int(a["unsuccessful"]) for a in summary if a["method"]=="latent");spec=SYSTEMS[system]
    text=f"""# {system}: larger active-space benchmark

## 1. Setup and sampling

All **{spec['electrons']} electrons and {spec['orbitals']} spatial STO-3G orbitals** are active, giving **{spec['dimension']} determinants** at Nα=Nβ. There is no frozen core (including water), virtual truncation, point-group block or explicit total-spin projection. AO labels, fixed global axes, symmetric Löwdin orthogonalization and alpha-major/beta-minor CI ordering define the real coefficient representation.

Parameter: **{design['parameter']}**. There are 28 training geometries in [{min(design['train']):.4g},{max(design['train']):.4g}] Å, five reserved interior validation points, and 22 test points (eight off-grid interpolation, five compressed, nine stretched). Exact values are in `geometry_split.csv` and `design.json`. H₄ and H₆ chains use identical spacings and model settings; water is a different chemical task.

**Manual check:** confirm the binomial determinant count, inspect the labeled coordinates and verify exterior test points are outside training/validation. These are full finite-basis active spaces, not CASSCF-optimized or frozen-core CAS calculations.

## 2. Pilot and FCI verification

The initial forced-Davidson pilot matched energies but failed a strict residual check; tighter iterative tolerance stagnated. Before training we selected full-space PySCF diagonalization for D≤500, preserving the 1e-8 Ha residual threshold. `../pilot.json` records successful timings and random-vector checks against integral-based H contractions. The H₄ control also matches the earlier explicit fermionic-operator construction. Matrix assembly uses PySCF full-sector `pspace`, adding nuclear repulsion once; constructing test H does not generate test FCI labels.

Reference eigenvalues are cross-checked with SciPy, norms and residuals. These checks share PySCF integrals and some library routines and do not measure basis-set error. Maximum test residual: {float(ref['residual'].max()):.3e} Ha; minimum gap: {float(ref['gap'].min()*1000):.6g} mHa.

## 3. Offline and online models

Fresh AE architecture D–32–r–32–D, r=2,4,8, tanh hidden activations, linear bottleneck/output, final L2 normalization. Direct baseline: 1–32–D. Seeds 11,23,37. The common width 32 applies to the new H₄ control too and differs from the original rectangle study's width 16.

Full-batch Adam uses 28 examples, lr 0.003, β=(0.9,0.999), ε=1e-8, no scheduler; L2 weight penalty 1e-7 excluding biases. Loss: half the mean squared normalized coefficient distance plus weight penalty, without energy supervision. Maximum updates: 10,000 AE / 8,000 direct. Validate every 50 updates; patience 30 checks, minimum improvement 1e-10; restore the selected validation checkpoint. Gaussian weight std √(2/(fan_in+fan_out)), zero biases. `training_runs.csv` gives actual steps, parameter counts and times.

Gauge alignment, standardization and uncentered SVD use training states only. Latent starts interpolate training encodings inside range and use an endpoint encoding outside. Single-start L-BFGS-B: maxiter=200, gtol=1e-9, ftol=1e-12; analytic gradient; no bounds or test warm starts. Linear baselines solve U_rᵀHU_r; direct prediction uses standardized geometry. All models and source hashes are frozen before inference. **Test FCI states are generated only after predictions are saved.**

**Manual check:** read `frozen.json`, `prediction_receipt.json`, `reference_receipt.json` and the training curves CSV. The encoder never receives a test FCI state for prediction.

## 4. Results and robustness

Means are calculated within a region for each seed, then summarized by their median. Worst fidelity is over all geometries and seeds. All failures remain included.

{table}
![Accuracy](accuracy.png)

![Reduced dimension sensitivity](dimensions.png)

`per_geometry.csv` retains initial-state scores, variational gaps, fidelity and flags; `summary_by_seed.csv` retains seed variability. There are **{failed} unsuccessful optimizer terminations out of 198 latent solves**. Optimizer success does not prove global optimality. Ground-eigenspace fidelity uses a 1e-8 Ha tolerance when a single eigenvector could be ambiguous.

**Manual check:** compare linear r=4/r=8 before claiming a nonlinear advantage; inspect both energy and fidelity, particularly on stretched structures. Validation reconstruction and reference-free prediction are different tasks.

## 5. Correlation, cost and limitations

`reference_diagnostics.csv` includes natural-occupation index Σ nᵢ(2−nᵢ), ground spin, gaps, residuals and FCI times. The index is zero for an ideal closed-shell determinant; it is a diagnostic of fractional spatial occupations, not correlation energy. Test range: {float(ref['fractional_occupation_index'].min()):.5g}–{float(ref['fractional_occupation_index'].max()):.5g}. Full occupations are in `test_references.npz`.

Each dense H requires {spec['dimension']**2*8/2**20:.3f} MiB. Timing files distinguish H construction, FCI plus verification, offline training and per-geometry inference. Inference excludes file loading and H construction. Dense D-vector decoders and D×D matrices remain poor asymptotic representations; no end-to-end FCI speedup or large-system advantage is assumed. Fixed model capacity, training budget and geometry range all affect results, so molecule-to-molecule differences cannot be attributed only to dimension. Each molecule has separate trained networks.

## 6. Commands

```bash
bash outputs/larger_systems_v1/run.sh {system} audit
bash outputs/larger_systems_v1/run.sh {system} score
bash outputs/larger_systems_v1/run.sh {system} plots
bash outputs/larger_systems_v1/run.sh {system} report
```

These review commands reuse frozen predictions. `{system} all` is for a fresh study only; existing designs and predictions have guards. `run.sh suite` executes all three systems in order. Earlier project artifacts remain unchanged.
"""
    (folder/"REPORT.md").write_text(text)

def audit(system):
    folder=HERE/system;verify(folder);old=json.loads((folder/"original_hashes.json").read_text())
    for p,h in old.items():assert digest(OUTPUTS/p)==h,p
    tr=load(folder/"train.npz");v=load(folder/"validation.npz");d=load(folder/"test_inputs.npz")
    sets=[set(a["parameter"]) for a in (tr,v,d)];assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    assert not any(k in d for k in ("state","energy","gap","ground_projector"))
    assert np.all(d["parameter"][d["region"]=="compressed"]<tr["parameter"].min()) and np.all(d["parameter"][d["region"]=="stretched"]>tr["parameter"].max())
    pr=json.loads((folder/"prediction_receipt.json").read_text());rr=json.loads((folder/"reference_receipt.json").read_text())
    assert pr["saved_utc"]<rr["created_utc"] and digest(folder/"predictions.npz")==pr["prediction_hash"]
    assert digest(folder/"inference.csv")==pr["inference_hash"] and digest(folder/"test_references.npz")==rr["reference_hash"]
    pred=load(folder/"predictions.npz");refs=load(folder/"test_references.npz");logs=csv_read(folder/"inference.csv");scores=csv_read(folder/"per_geometry.csv")
    assert pred["states"].shape==(330,SYSTEMS[system]["dimension"]) and len(logs)==len(scores)==330
    assert np.allclose(np.linalg.norm(pred["states"],axis=1),1,atol=1e-10,rtol=0)
    for k,row in enumerate(logs):
        i=int(row["test_index"]);psi=pred["states"][k];e=float(np.einsum("i,ij,j->",psi,d["H"][i],psi))
        assert abs(e-float(row["energy_Ha"]))<1e-10 and e>=refs["energy"][i]-1e-8
        assert abs(abs(e-refs["energy"][i])*1000-float(scores[k]["error_mHa"]))<1e-8
        assert abs(np.dot(psi,refs["state"][i])**2-float(scores[k]["fidelity"]))<1e-10
    p=load(folder/"preprocessing.npz");m=StateNetwork.load(folder/"models/ae_r2_s11.npz")
    z=start_code(d["parameter"][0],p,m.encode(p["states"]));result,_=optimize_latent(m,z,d["H"][0])
    assert abs(result["final_energy"]-float(logs[0]["energy_Ha"]))<1e-10
    result=dict(status="passed",system=system,predictions=330,original_files_preserved=len(old),frozen_hashes=True,disjoint_splits=True,test_references_after_predictions=True,metrics_recomputed=True,latent_reproduction=True)
    write_json(folder/"audit.json",result);print(json.dumps(result,indent=2),flush=True)

def comparison():
    rows=[];costs=[]
    for system in SYSTEMS:
        folder=HERE/system;rows+=csv_read(folder/"summary_by_region.csv")
        training=csv_read(folder/"training_runs.csv");test=load(folder/"test_inputs.npz");refs=load(folder/"test_references.npz")
        for method,r in (("latent",2),("linear",2),("direct",0)):
            models=[a for a in training if a["method"]==("ae" if method=="latent" else method) and int(a["r"])==r]
            logs=[a for a in csv_read(folder/"inference.csv") if a["method"]==method and int(a["r"])==r]
            costs.append(dict(system=system,dimension=SYSTEMS[system]["dimension"],method=method,r=r,median_training_seconds=float(np.median([float(a["training_seconds"]) for a in models])) if models else json.loads((folder/"frozen.json").read_text())["svd_seconds"],median_inference_ms=float(np.median([float(a["inference_seconds"])*1000 for a in logs])),median_H_build_ms=float(np.median(test["hamiltonian_seconds"])*1000),median_FCI_with_verification_ms=float(np.median(refs["fci_seconds"])*1000)))
    csv_write(HERE/"cross_system_results.csv",rows);csv_write(HERE/"cost_comparison.csv",costs)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,region in zip(axes,REGIONS):
        for method,r in (("latent",2),("linear",2),("direct",0)):
            values=[float(next(a["median_MAE_mHa"] for a in rows if a["system"]==s and a["method"]==method and int(a["r"])==r and a["region"]==region)) for s in SYSTEMS]
            ax.plot(range(3),values,"o-",label=method)
        ax.set_xticks(range(3));ax.set_xticklabels(["H₄ chain\nD=36","H₆ chain\nD=400","H₂O\nD=441"]);ax.set_yscale("log");ax.set_title(region);ax.grid(alpha=.2)
    axes[0].set_ylabel("Median seed MAE (mHa)");axes[0].legend();fig.suptitle("Primary r=2 benchmarks; water changes chemistry and geometry task")
    fig.tight_layout();fig.savefig(HERE/"cross_system_comparison.png",dpi=180);plt.close(fig)
    table="| System | Active space | CI dimension | Interpolation MAE | Compressed MAE | Stretched MAE |\n| --- | --- | ---: | ---: | ---: | ---: |\n"
    for s,spec in SYSTEMS.items():
        vals=[float(next(a["median_MAE_mHa"] for a in rows if a["system"]==s and a["method"]=="latent" and int(a["r"])==2 and a["region"]==reg)) for reg in REGIONS]
        table+=f"| {s} | ({spec['electrons']}e, {spec['orbitals']}o) | {spec['dimension']} | {vals[0]:.7g} | {vals[1]:.7g} | {vals[2]:.7g} |\n"
    (HERE/"HANDOFF.md").write_text(f"""# Larger molecules and active spaces: handoff

Completed staged H₄-chain control, H₆-chain and water symmetric-stretch benchmarks. All electrons and STO-3G orbitals are active, increasing fixed-M_S determinant counts from 36 to 400 and 441. This evaluates separately trained low-dimensional manifolds within each molecule, not one network transferring between molecules. No old result was replaced.

The successful pilot timings and Hamiltonian-action checks are in `pilot.json`. The initial iterative FCI pilot failed strict eigenvector checks; we resolved this before training by selecting full-space diagonalization at D≤500. No reference tolerance was weakened. The new matrix builder uses PySCF full-sector pspace rather than Python fermionic loops.

## Our method, r=2

All errors are mHa, averaged over a test region per seed and then summarized by the median across seeds.

{table}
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
""")

def run(system,stage):
    for name in (["prepare","train","predict","score","plots","report","audit"] if stage=="all" else [stage]):globals()[name](system)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("target",choices=list(SYSTEMS)+["suite","comparison"])
    parser.add_argument("stage",nargs="?",default="audit",choices=["prepare","train","predict","score","plots","report","audit","all"])
    args=parser.parse_args()
    if args.target=="comparison":comparison()
    elif args.target=="suite":
        for system in SYSTEMS:run(system,"all")
        comparison()
    else:run(args.target,args.stage)
