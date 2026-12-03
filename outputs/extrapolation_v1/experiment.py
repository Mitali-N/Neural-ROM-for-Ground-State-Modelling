"""Isolated H4 extrapolation study. No test FCI is generated before prediction.

Run through run_experiment.sh so thread and cache settings are controlled.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import scipy
import pyscf
from pyscf import gto, fci
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
from h4_neural import StateNetwork, train_model, check_autoencoder_gradient
from h4_latent_energy import optimize_latent, energy_gradient
from phase2_step6_energy_check import build_explicit_hamiltonian
from phase2_step7_align_states import align_to_training
from phase3_step11_linear_solver import solve_in_subspace

SEEDS = (11, 23, 37)
DIMS = (2, 4, 8)
REGIONS = ("interpolation", "near_square", "elongated")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stamp():
    return datetime.now(timezone.utc).isoformat()

def write_json(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2) + "\n")

def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def read_csv(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))

def load(name):
    with np.load(HERE / name, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}

def coordinates(q):
    if not 1 <= q <= 2.4:
        raise ValueError("Geometry outside the predeclared extrapolation domain")
    w, h = np.sqrt(1.44*q), np.sqrt(1.44/q)
    return np.array([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]])

def inputs(q):
    """Construct integrals and explicit H without diagonalizing the many-body H."""
    began = time.perf_counter()
    xyz = coordinates(q)
    mol = gto.M(atom=[(f"H{i+1}", v) for i,v in enumerate(xyz)],
                unit="Angstrom", basis="sto-3g", charge=0, spin=0,
                symmetry=False, verbose=0)
    overlap = mol.intor("int1e_ovlp")
    values, vectors = np.linalg.eigh(overlap)
    assert values.min() > 1e-8
    lowdin = np.einsum("ik,jk,k->ij", vectors, vectors, values**-.5)
    orth_error = np.max(np.abs(np.einsum("pi,pq,qj->ij",lowdin,overlap,lowdin)-np.eye(4)))
    assert orth_error < 1e-10
    h1 = np.einsum("pi,pq,qj->ij",lowdin,mol.intor("int1e_kin")+mol.intor("int1e_nuc"),lowdin)
    eri = np.einsum("pi,qj,rk,sl,pqrs->ijkl",lowdin,lowdin,lowdin,lowdin,mol.intor("int2e"),optimize=False)
    enuc = float(mol.energy_nuc())
    H, _, _ = build_explicit_hamiltonian(h1, eri, 2, 2, enuc)
    assert np.max(np.abs(H-H.T)) < 1e-10
    return dict(q=q, xyz=xyz, h1=h1, eri=eri, enuc=enuc, H=H,
                hamiltonian_seconds=time.perf_counter()-began,
                overlap_min=values.min(), orth_error=orth_error)

def reference(item):
    """Independent PySCF FCI reference, checked against explicit matrix spectrum."""
    solver = fci.direct_spin1.FCI()
    solver.nroots=2
    solver.conv_tol=1e-11
    energies, states = solver.kernel(item["h1"], item["eri"], 4, (2,2), ecore=float(item["enuc"]))
    assert np.all(solver.converged)
    state = np.asarray(states[0]).reshape(36)
    evals, evecs = np.linalg.eigh(item["H"])
    assert np.max(np.abs(evals[:2]-energies)) < 1e-9
    residual = np.linalg.norm(np.einsum("ij,j->i",item["H"],state)-energies[0]*state)
    assert residual < 1e-8
    assert abs(np.linalg.norm(state)-1) < 1e-10
    s2 = float(solver.spin_square(states[0],4,(2,2))[0])
    # Use a ground-subspace diagnostic if an individual eigenstate is ambiguous.
    ground = evecs[:,evals-evals[0] < 1e-8]
    projector = np.einsum("ik,jk->ij",ground,ground)
    return dict(state=state, energy=float(energies[0]), gap=float(energies[1]-energies[0]),
                s2=s2, residual=residual, ground_projector=projector,
                ground_multiplicity=ground.shape[1])

def pack(items):
    return {k: np.asarray([a[k] for a in items]) for k in items[0]}

def prepare():
    if (HERE/"design.json").exists():
        raise RuntimeError("Study exists; use a new directory/version for a new design")
    # Whole extrapolation regions are absent from BOTH fitting and validation.
    core = np.arange(130,171)/100
    labels = np.where((core>=1.46)&(core<=1.54),"validation","train")
    control = np.r_[np.arange(1345,1396,10),np.arange(1605,1656,10)]/1000
    near = np.arange(100,121)/100
    far = np.arange(180,241,2)/100
    tq = np.r_[control,near,far]
    regions = np.array(["interpolation"]*len(control)+["near_square"]*len(near)+["elongated"]*len(far))
    assert (len(core[labels=="train"]),len(core[labels=="validation"]),len(tq)) == (32,9,64)
    assert len(np.unique(np.r_[core,tq]))==105
    protected={str(p.relative_to(PARENT)):sha(p) for p in PARENT.rglob("*") if p.is_file() and HERE not in p.parents}
    write_json("original_artifact_hashes.json",protected)
    design=dict(created_utc=stamp(),status="exploratory follow-up to original H4 study; fresh weights and split",
                geometry="fixed-area 1.44 Angstrom^2 rectangles; q=width/height; elongated is not uniform dissociation",
                train_q=core[labels=="train"].tolist(),validation_q=core[labels=="validation"].tolist(),
                test_q=tq.tolist(),test_regions=regions.tolist(),primary_r=2,secondary_r=[4,8],seeds=list(SEEDS),
                basis="STO-3G; all 4 electrons and 4 spatial orbitals; Nalpha=Nbeta=2; no spatial symmetry restriction",
                representation="labeled symmetric Lowdin AOs; real 36-component CI states; training-only sign gauge",
                architecture="AE 36-16-r-16-36; tanh/linear/tanh/linear; normalized output; direct 1-16-36",
                training=dict(learning_rate=.003,weight_decay=1e-7,validation_every=50,patience_checks=30,
                              ae_steps=10000,direct_steps=8000,batch_size=32),
                latent_search=dict(policy="single",maxiter=200,gtol=1e-9,ftol=1e-12),
                initialization="componentwise interpolation of training codes inside train range; nearest endpoint code outside; no warm-start from other tests",
                metrics="signed variational gap, absolute mHa error, fidelity and ground-subspace fidelity (1e-8 Ha threshold), initial-state ablation; region-specific seed summaries",
                selection="inherited hyperparameters; validation reconstruction loss selects checkpoints only; no choices based on new test references",
                test_label_policy="generate test FCI ONLY after predictions are saved and hashed")
    write_json("design.json",design)
    rows=[dict(q=float(q),role=str(label),region="moderate") for q,label in zip(core,labels)]
    rows += [dict(q=float(q),role="test",region=str(reg)) for q,reg in zip(tq,regions)]
    write_csv("geometry_split.csv",sorted(rows,key=lambda a:a["q"]))
    began=time.perf_counter()
    items=[]
    for q in core:
        item=inputs(float(q)); item.update(reference(item)); items.append(item)
    data=pack(items)
    aligned,signs,anchors=align_to_training(core,labels,data["state"])
    data["state"]=aligned
    np.savez_compressed(HERE/"development.npz",**data,split=labels,signs=signs,anchors=anchors)
    # No reference routine is called in this loop.
    test=pack([inputs(float(q)) for q in tq])
    np.savez_compressed(HERE/"test_inputs.npz",**test,region=regions)
    write_json("environment.json",dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
                scipy=scipy.__version__,pyscf=pyscf.__version__,device="CPU",OMP_NUM_THREADS=1,
                OPENBLAS_NUM_THREADS=1,prepare_seconds=time.perf_counter()-began))
    print("Prepared 32 training, 9 validation, 12 interpolation-control, 21 near-square, 31 elongated geometries",flush=True)

def train():
    if (HERE/"frozen_protocol.json").exists(): raise RuntimeError("Training already frozen")
    d=load("development.npz");tr=d["split"]=="train";va=~tr
    tq=d["q"][tr];ts=d["state"][tr]; vs=d["state"][va]
    assert check_autoencoder_gradient()<1e-5
    mean,std=float(tq.mean()),float(tq.std())
    began=time.perf_counter();basis,sv,_=np.linalg.svd(ts.T,full_matrices=False);svd_seconds=time.perf_counter()-began
    np.savez_compressed(HERE/"preprocessing.npz",q=tq,states=ts,basis=basis,singular_values=sv,q_mean=mean,q_std=std)
    modeldir=HERE/"models";modeldir.mkdir(exist_ok=True)
    config=json.loads((HERE/"design.json").read_text());settings=config["training"]
    rows=[];history=[];gradient_errors=[]
    for kind,r in [("ae",r) for r in DIMS]+[("direct",0)]:
        for seed in SEEDS:
            if kind=="ae":
                model=StateNetwork([36,16,r,16,36],["tanh","linear","tanh","linear"],seed)
                tx,vx=ts,vs
            else:
                model=StateNetwork([1,16,36],["tanh","linear"],seed)
                tx=((tq-mean)/std)[:,None];vx=((d["q"][va]-mean)/std)[:,None]
            result=train_model(model,tx,ts,vx,vs,steps=settings[f"{kind}_steps"],
                               **{k:settings[k] for k in ("learning_rate","weight_decay","validation_every","patience_checks")})
            model.save(modeldir/f"{kind}_r{r}_seed{seed}.npz",seed=seed,best_step=result["best_step"])
            rows.append(dict(kind=kind,r=r,seed=seed,best_step=result["best_step"],final_step=result["final_step"],
                             validation_loss=result["best_validation_loss"],training_seconds=result["elapsed_seconds"]))
            for step,loss,val in result["history"]:
                history.append(dict(kind=kind,r=r,seed=seed,step=int(step),regularized_training_loss=loss,validation_loss=val))
            if kind=="ae":
                z=model.encode(ts)[0]+.03
                H=d["H"][va][0];_,grad=energy_gradient(model,z,H)
                numeric=np.array([(energy_gradient(model,z+1e-6*np.eye(r)[i],H)[0]-energy_gradient(model,z-1e-6*np.eye(r)[i],H)[0])/2e-6 for i in range(r)])
                error=float(np.max(np.abs(grad-numeric)));assert error<1e-6
                gradient_errors.append(error)
            print(f"Trained {kind} r={r} seed={seed}; validation loss {result['best_validation_loss']:.3g}",flush=True)
    write_csv("training_runs.csv",rows);write_csv("training_history.csv",history)
    # Snapshot all inputs and source BEFORE any inference or test-reference creation.
    files=[HERE/"design.json",HERE/"development.npz",HERE/"test_inputs.npz",HERE/"preprocessing.npz",Path(__file__)]
    files+=list(modeldir.glob("*.npz"))
    files+=[PARENT/name for name in ("h4_neural.py","h4_latent_energy.py","phase3_step11_linear_solver.py", "phase2_step6_energy_check.py","phase2_step7_align_states.py")]
    write_json("frozen_protocol.json",dict(frozen_utc=stamp(),test_references_created=False,svd_seconds=svd_seconds,
                max_gradient_error=max(gradient_errors),files={str(p.relative_to(PARENT)):sha(p) for p in files}))

def verify_frozen():
    frozen=json.loads((HERE/"frozen_protocol.json").read_text())
    for rel,digest in frozen["files"].items():
        assert sha(PARENT/rel)==digest, f"Changed frozen input: {rel}"
    return frozen

def starting_code(q, model, preprocessing, codes):
    tq=preprocessing["q"]
    return np.array([np.interp(q,tq,codes[:,i]) for i in range(codes.shape[1])])

def predict():
    verify_frozen()
    if (HERE/"predictions.npz").exists() or (HERE/"test_references.npz").exists():
        raise RuntimeError("One-shot prediction already done; use audit or score to review")
    d=load("test_inputs.npz");p=load("preprocessing.npz")
    assert not any(k in d for k in ("state","energy","gap","ground_projector"))
    rows=[];states=[];initial=[];traces=[]
    config=json.loads((HERE/"design.json").read_text())["latent_search"]
    for method,r,seed in [("latent",r,s) for r in DIMS for s in SEEDS]+[("linear",r,0) for r in DIMS]+[("direct",0,s) for s in SEEDS]:
        if method!="linear":model=StateNetwork.load(HERE/f"models/{'ae' if method=='latent' else 'direct'}_r{r}_seed{seed}.npz")
        if method=="latent":codes=model.encode(p["states"])
        for i,q in enumerate(d["q"]):
            began=time.perf_counter();H=d["H"][i]
            if method=="latent":
                z=starting_code(q,model,p,codes);start=model.decode(z[None,:])[0]
                chosen,_=optimize_latent(model,z,H,**config)
                state=model.decode(chosen["latent"][None,:])[0]
                details={k:chosen[k] for k in ("success","message","iterations","gradient_norm")}
                for it,e in enumerate(chosen["trace"]):traces.append(dict(r=r,seed=seed,q=q,iteration=it,energy_hartree=e))
                latent_displacement=float(np.linalg.norm(chosen["latent"]-z))
            elif method=="linear":
                state=solve_in_subspace(H,p["basis"][:,:r]);start=state
                details=dict(success=True,message="dense reduced eigensolve",iterations=0,gradient_norm=0);latent_displacement=0
            else:
                state=model.predict(np.array([[(q-p["q_mean"])/p["q_std"]]]))[0];start=state
                details=dict(success=True,message="direct prediction",iterations=0,gradient_norm=0);latent_displacement=0
            elapsed=time.perf_counter()-began
            e=float(np.einsum("i,ij,j->",state,H,state));e0=float(np.einsum("i,ij,j->",start,H,start))
            assert np.all(np.isfinite(state)) and abs(np.linalg.norm(state)-1)<1e-10
            assert method!="latent" or e<=e0+1e-8
            rows.append(dict(method=method,r=r,seed=seed,test_index=i,q=float(q),region=str(d["region"][i]),
                             distance_outside_training_range=max(1.3-q,0,q-1.7),energy_hartree=e,initial_energy_hartree=e0,
                             inference_seconds=elapsed,latent_displacement=latent_displacement,**details))
            states.append(state);initial.append(start)
    np.savez_compressed(HERE/"predictions.npz",states=np.array(states),initial_states=np.array(initial))
    write_csv("inference.csv",rows);write_csv("optimization_traces.csv",traces)
    write_json("prediction_receipt.json",dict(saved_utc=stamp(),test_references_created=False,count=len(rows),
                predictions_sha256=sha(HERE/"predictions.npz"),inference_sha256=sha(HERE/"inference.csv")))
    print(f"Saved {len(rows)} predictions before generating any test FCI references",flush=True)

def score():
    verify_frozen()
    receipt=json.loads((HERE/"prediction_receipt.json").read_text())
    assert sha(HERE/"predictions.npz")==receipt["predictions_sha256"]
    assert sha(HERE/"inference.csv")==receipt["inference_sha256"]
    d=load("test_inputs.npz");pred=load("predictions.npz");logs=read_csv("inference.csv")
    if not (HERE/"test_references.npz").exists():
        refs=[];began=time.perf_counter()
        for i in range(len(d["q"])):
            refs.append(reference({k:v[i] for k,v in d.items() if k!="region"}))
        np.savez_compressed(HERE/"test_references.npz",**pack(refs))
        write_json("reference_receipt.json",dict(created_utc=stamp(),elapsed_seconds=time.perf_counter()-began,
                    reference_sha256=sha(HERE/"test_references.npz"),prediction_receipt_sha256=sha(HERE/"prediction_receipt.json")))
    ref=load("test_references.npz");rows=[]
    for k,log in enumerate(logs):
        i=int(log["test_index"]);state=pred["states"][k];start=pred["initial_states"][k]
        signed=float(log["energy_hartree"])-ref["energy"][i]
        assert signed>=-1e-8
        fidelity=float(np.dot(state,ref["state"][i])**2)
        subf=float(np.einsum("i,ij,j->",state,ref["ground_projector"][i],state))
        assert -1e-10<=fidelity<=1+1e-10 and -1e-10<=subf<=1+1e-10
        rows.append(dict(**log,reference_energy_hartree=ref["energy"][i],signed_error_hartree=signed,
                         absolute_error_mHa=abs(signed)*1000,fidelity=float(np.clip(fidelity,0,1)),
                         ground_subspace_fidelity=float(np.clip(subf,0,1)),gap_mHa=ref["gap"][i]*1000,
                         ground_multiplicity=int(ref["ground_multiplicity"][i]),
                         initial_error_mHa=1000*abs(float(log["initial_energy_hartree"])-ref["energy"][i]),
                         initial_fidelity=float(np.clip(np.dot(start,ref["state"][i])**2,0,1))))
    write_csv("per_geometry.csv",rows)
    summaries=[]
    for key in sorted({(a["method"],a["r"],a["seed"],a["region"]) for a in rows}):
        group=[a for a in rows if (a["method"],a["r"],a["seed"],a["region"])==key]
        summaries.append(dict(method=key[0],r=int(key[1]),seed=int(key[2]),region=key[3],n=len(group),
                              mean_error_mHa=float(np.mean([a["absolute_error_mHa"] for a in group])),
                              max_error_mHa=max(a["absolute_error_mHa"] for a in group),
                              minimum_fidelity=min(a["fidelity"] for a in group),
                              mean_initial_error_mHa=float(np.mean([a["initial_error_mHa"] for a in group])),
                              median_inference_ms=float(np.median([float(a["inference_seconds"])*1000 for a in group])),
                              unsuccessful_terminations=sum(a["success"]!="True" for a in group)))
    write_csv("summary_by_seed.csv",summaries)
    aggregate=[]
    for method,r,region in sorted({(a["method"],a["r"],a["region"]) for a in summaries}):
        group=[a for a in summaries if (a["method"],a["r"],a["region"])==(method,r,region)]
        aggregate.append(dict(method=method,r=r,region=region,
                              median_seed_MAE_mHa=float(np.median([a["mean_error_mHa"] for a in group])),
                              min_seed_MAE_mHa=min(a["mean_error_mHa"] for a in group),
                              max_seed_MAE_mHa=max(a["mean_error_mHa"] for a in group),
                              worst_fidelity=min(a["minimum_fidelity"] for a in group),
                              maximum_error_mHa=max(a["max_error_mHa"] for a in group),
                              median_seed_initial_MAE_mHa=float(np.median([a["mean_initial_error_mHa"] for a in group])),
                              unsuccessful_terminations=sum(a["unsuccessful_terminations"] for a in group)))
    write_csv("summary_by_region.csv",aggregate)
    for a in aggregate:
        if a["r"] in (0,2): print(a,flush=True)

def plots():
    rows=read_csv("per_geometry.csv");summaries=read_csv("summary_by_region.csv")
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    colors={"latent":"#238b45","linear":"#225ea8","direct":"#df7600"}
    for col,region in enumerate(REGIONS):
        for method,r in (("latent",2),("linear",2),("direct",0)):
            group=[a for a in rows if a["region"]==region and a["method"]==method and int(a["r"])==r]
            qs=sorted({float(a["q"]) for a in group})
            for panel,key in ((0,"absolute_error_mHa"),(1,"fidelity")):
                values=[[float(a[key]) for a in group if float(a["q"])==q] for q in qs]
                if panel==1:values=[[max(1-v,1e-15) for v in vals] for vals in values]
                med=np.maximum([np.median(v) for v in values],1e-12 if panel==0 else 1e-15)
                axes[panel,col].plot(qs,med,color=colors[method],label=method)
                axes[panel,col].fill_between(qs,np.maximum([min(v) for v in values],1e-15),np.maximum([max(v) for v in values],1e-15),alpha=.18,color=colors[method])
                axes[panel,col].set_yscale("log");axes[panel,col].grid(alpha=.2)
        axes[0,col].set_title(region.replace("_"," "));axes[1,col].set_xlabel("Aspect ratio q")
    axes[0,0].set_ylabel("Absolute energy error (mHa)");axes[1,0].set_ylabel("State infidelity 1 − F")
    axes[0,0].legend();fig.suptitle("Fresh models: r=2 comparison; lines = seed medians, bands = seed ranges")
    fig.tight_layout();fig.savefig(HERE/"accuracy_by_region.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for ax,region in zip(axes,REGIONS):
        for method in ("latent","linear"):
            vals=[next(float(a["median_seed_MAE_mHa"]) for a in summaries if a["method"]==method and int(a["r"])==r and a["region"]==region) for r in DIMS]
            ax.plot(DIMS,np.maximum(vals,1e-12),"o-",label=method,color=colors[method])
        ax.set_title(region.replace("_"," "));ax.set_yscale("log");ax.set_xlabel("Reduced dimension r");ax.grid(alpha=.2)
    axes[0].set_ylabel("Median seed mean error (mHa)");axes[0].legend()
    fig.tight_layout();fig.savefig(HERE/"dimension_comparison.png",dpi=180);plt.close(fig)
    split=read_csv("geometry_split.csv")
    fig,ax=plt.subplots(figsize=(11,3.2))
    for level,(label,color) in enumerate((("train","#276744"),("validation","#b98911"),("interpolation","#787878"),("near_square","#496db5"),("elongated","#ad534b"))):
        qs=[float(a["q"]) for a in split if (a["role"]==label if label in ("train","validation") else a["region"]==label)]
        ax.scatter(qs,[level]*len(qs),marker="|",s=100,color=color)
    ax.set_yticks(range(5));ax.set_yticklabels(["Train (32)","Validation (9)","Interpolation control (12)","Near-square test (21)","Elongated test (31)"])
    ax.axvspan(1.3,1.7,color="#dddddd",alpha=.4);ax.set_xlabel("q = width / height; shaded span is training support")
    ax.set_title("Whole exterior regions held out from training and validation")
    fig.tight_layout();fig.savefig(HERE/"geometry_split.png",dpi=180);plt.close(fig)

def report():
    aggregates=read_csv("summary_by_region.csv");ref=load("test_references.npz")
    table="| Region | Method | r | Median seed mean error (mHa) | Seed mean-error range (mHa) | Worst fidelity |\n| --- | --- | ---: | ---: | --- | ---: |\n"
    for region in REGIONS:
        for method,r in (("latent",2),("linear",2),("direct",0),("linear",4),("linear",8)):
            a=next(a for a in aggregates if a["region"]==region and a["method"]==method and int(a["r"])==r)
            table+=f"| {region} | {method} | {r or '—'} | {float(a['median_seed_MAE_mHa']):.8g} | {float(a['min_seed_MAE_mHa']):.8g}–{float(a['max_seed_MAE_mHa']):.8g} | {float(a['worst_fidelity']):.10f} |\n"
    ablation="| Region | Initial decoded state mean error (mHa) | After optimization (mHa) |\n| --- | ---: | ---: |\n"
    for region in REGIONS:
        a=next(a for a in aggregates if a["region"]==region and a["method"]=="latent" and int(a["r"])==2)
        ablation+=f"| {region} | {float(a['median_seed_initial_MAE_mHa']):.8g} | {float(a['median_seed_MAE_mHa']):.8g} |\n"
    failures=sum(int(a["unsuccessful_terminations"]) for a in aggregates if a["method"]=="latent")
    text=f"""# H₄ extrapolation experiment v1

This is an exploratory follow-up to the original interpolation study, with fresh neural weights and a new training-only SVD. Existing models and results were not reused for predictions. The original hyperparameters informed this design, so it is not an independent preregistered replication.

## 1. Geometry and split

All geometries remain planar H₄ rectangles with area 1.44 Å², width √(1.44q) and height √(1.44/q). Atom labels and Löwdin orbital/determinant conventions match the original experiment. STO-3G, all four electrons and four orbitals, Nα=Nβ=2; spatial symmetry is disabled. Learned states are not explicitly constrained to total spin zero.

- **Training:** 32 q values in 1.30–1.70, spacing 0.01, excluding 1.46–1.54.
- **Validation:** 9 q values in 1.46–1.54, spacing 0.01. Checkpoint selection only.
- **Interpolation control:** 12 off-grid test q values: 1.345–1.395 and 1.605–1.655, spacing 0.01.
- **Near-square extrapolation:** 21 test q values, 1.00–1.20, spacing 0.01.
- **Elongated extrapolation:** 31 test q values, 1.80–2.40, spacing 0.02.

There are 105 distinct geometries and 64 test geometries in total. The exterior test regions are absent from both training and validation. The original study already used contiguous held-out blocks, but they were inside the training range; here the exterior regions lie beyond that range. The interpolation control supplies a comparison using exactly the same fitted models.

![Geometry split](geometry_split.png)

**Manual check:** inspect `geometry_split.csv`; confirm no test q is in training/validation and both exterior regions are outside [1.30,1.70]. At q=1 the rectangle is a 1.2 Å square; at q=2.4 the sides are about 1.859 and 0.775 Å. Increasing q at fixed area is shape elongation with transverse compression, not uniform dissociation.

## 2. Training and frozen prediction

Fresh 36–16–r–16–36 autoencoders use r=2,4,8 and seeds 11,23,37, tanh hidden layers, linear bottleneck/output, and final L2 normalization. Full-batch Adam uses 32 examples, learning rate 0.003, L2 weight penalty 1e-7, at most 10,000 updates, validation every 50 updates, patience 30 checks, improvement threshold 1e-10. Checkpoints minimize validation coefficient reconstruction loss. Direct baselines use 1–16–36 and at most 8,000 updates. The geometry scaler and uncentered SVD are fitted on training data alone.

Latent initialization interpolates training encodings inside their range and uses the nearest endpoint code outside it. The decoder stays fixed; SciPy L-BFGS-B optimizes z with one start, maxiter=200, gtol=1e-9, ftol=1e-12, and no latent bounds. There is no warm-start chain between test geometries. Linear baselines solve the projected Hamiltonian at r=2,4,8; direct prediction uses standardized q without energy optimization.

The protocol and model/source hashes were saved in `frozen_protocol.json` before predictions. Test inputs contain coordinates, integrals and H only. **Test FCI references were generated only after all predictions were saved and hashed.** See `prediction_receipt.json` and `reference_receipt.json` for ordering. Test FCI energies and states cannot influence model fitting, initialization or stopping. Later score/plot regeneration reuses the saved states.

**Manual check:** run `bash outputs/extrapolation_v1/run_experiment.sh audit`. Read `training_runs.csv` for every selected checkpoint and training time. Model counts are 9 autoencoders plus 3 direct networks; direct prediction has no latent dimension.

## 3. Results by region

Means are computed over each region for each seed, then summarized by the median across the three seeds. Linear results are deterministic. Worst fidelity is the minimum over all q and seeds in that row. These regions have different sample counts, so do not pool them as a headline metric.

{table}
![Accuracy by region](accuracy_by_region.png)

The figure shows seed medians and full seed ranges. Infidelity is 1−F; values near numerical zero are floored only for log plotting. `per_geometry.csv` retains signed gaps, fidelity, initial-state scores, q, region and optimizer diagnostics. `summary_by_seed.csv` and `summary_by_region.csv` include all r values.

## 4. What variational optimization adds

The initial decoded state uses only the training code rule. Both columns below are median seed mean errors at r=2 on the same test geometries.

{ablation}
No decoder reconstruction from a test FCI input is used as a predictive result. Optimization improvement measures the value of the new Hamiltonian within the fixed learned manifold; it does not establish a globally optimal latent solution.

## 5. Dimension sensitivity and numerical checks

![Dimension comparison](dimension_comparison.png)

All three dimensions and all seeds are retained, including failures. There were **{failures} unsuccessful latent optimizer terminations out of 576**; see `inference.csv` for messages and gradient norms. An optimizer success flag is not a global-minimum certificate. The smallest FCI excitation gap across these test geometries is **{float(ref['gap'].min()*1000):.8g} mHa**. We also save overlap with the ground eigenspace defined by an energy tolerance of 1e-8 Ha, so near-degenerate references are not assessed solely against an arbitrary eigenvector. Maximum independent eigenstate residual is **{float(ref['residual'].max()):.3e} Ha**. Reference energies agree with explicit-matrix diagonalization within 1e-9 Ha.

**Manual check:** inspect worst q values, seed spread, and optimizer failures before interpreting a mean. The full optimizer traces are in `optimization_traces.csv`. Compare r=2 against r=4 and r=8 linear spaces before claiming a nonlinear advantage.

## 6. Timing, limitations, and reproduction

`training_runs.csv` records one-time model training seconds; `environment.json` records environment and preparation time. `inference.csv` records initialization/solve/state reconstruction timing for every prediction, excluding disk I/O and H construction. `test_inputs.npz` stores per-q `hamiltonian_seconds`, which includes integrals, orthogonalization, and the explicit 36×36 Hamiltonian assembly. This fixes the ambiguity in the older cost report, whose separate construction timing measured integrals only. Direct state prediction does not require H; energy evaluation does. Tiny inference timings are noisy.

This tests extrapolation along one geometric coordinate within the same molecule, basis and coefficient convention. It does not establish transfer to other molecules, nonrectangular geometries, larger Hilbert spaces or quantum hardware. FCI is exact within STO-3G. The dense coefficient/Hamiltonian representation does not scale to large systems. Previous H₄ experiments informed the inherited choices; no test-based retuning was performed in this run.

The entry point is `bash outputs/extrapolation_v1/run_experiment.sh all` for a fresh study directory. It runs prepare → train/freeze → predict → score → plots → report → audit. Existing predictions are protected by one-shot guards. To review this completed run:

```bash
bash outputs/extrapolation_v1/run_experiment.sh audit
bash outputs/extrapolation_v1/run_experiment.sh score
bash outputs/extrapolation_v1/run_experiment.sh plots
bash outputs/extrapolation_v1/run_experiment.sh report
```

The last three commands regenerate tables/figures/report from the frozen predictions without training or prediction. To change the design or retune after seeing results, create a new experiment version and label it exploratory.
"""
    (HERE/"REPORT.md").write_text(text)

def audit():
    verify_frozen()
    old=json.loads((HERE/"original_artifact_hashes.json").read_text())
    for rel,digest in old.items(): assert sha(PARENT/rel)==digest, f"Original artifact changed: {rel}"
    d=load("development.npz"); t=load("test_inputs.npz");p=load("preprocessing.npz");pred=load("predictions.npz")
    assert not set(d["q"])&set(t["q"])
    assert sum(d["split"]=="train")==32 and sum(d["split"]=="validation")==9
    assert not any(k in t for k in ("state","energy","gap","ground_projector"))
    assert np.all(t["q"][t["region"]=="near_square"]<p["q"].min())
    assert np.all(t["q"][t["region"]=="elongated"]>p["q"].max())
    assert np.all((t["q"][t["region"]=="interpolation"]>p["q"].min())&(t["q"][t["region"]=="interpolation"]<p["q"].max()))
    assert pred["states"].shape==(960,36)
    assert np.allclose(np.linalg.norm(pred["states"],axis=1),1,atol=1e-10)
    receipt=json.loads((HERE/"prediction_receipt.json").read_text())
    rr=json.loads((HERE/"reference_receipt.json").read_text())
    assert receipt["saved_utc"]<rr["created_utc"]
    assert sha(HERE/"predictions.npz")==receipt["predictions_sha256"]
    assert sha(HERE/"inference.csv")==receipt["inference_sha256"]
    assert sha(HERE/"test_references.npz")==rr["reference_sha256"]
    refs=load("test_references.npz");logs=read_csv("inference.csv");scored=read_csv("per_geometry.csv")
    assert len(logs)==len(scored)==960
    maximum_energy_mismatch=0
    for k,row in enumerate(logs):
        i=int(row["test_index"]);state=pred["states"][k]
        e=float(np.einsum("i,ij,j->",state,t["H"][i],state))
        maximum_energy_mismatch=max(maximum_energy_mismatch,abs(e-float(row["energy_hartree"])))
        assert e>=refs["energy"][i]-1e-8
        assert abs(abs(e-refs["energy"][i])*1000-float(scored[k]["absolute_error_mHa"]))<1e-8
        assert abs(np.dot(state,refs["state"][i])**2-float(scored[k]["fidelity"]))<1e-10
    assert maximum_energy_mismatch<1e-10
    # Independent rerun of one input-only latent prediction checks reproducibility.
    model=StateNetwork.load(HERE/"models/ae_r2_seed11.npz")
    z=starting_code(t["q"][0],model,p,model.encode(p["states"]))
    chosen,_=optimize_latent(model,z,t["H"][0])
    assert abs(chosen["final_energy"]-float(logs[0]["energy_hartree"]))<1e-10
    # Independent geometry/integral cross-check against the original builder in its supported range.
    from h4_reference import build_hamiltonian
    _,_,_,old_h1,old_eri=build_hamiltonian(1.4)
    item=inputs(1.4)
    assert np.allclose(old_h1,item["h1"],atol=1e-10,rtol=0)
    assert np.allclose(old_eri,item["eri"],atol=1e-10,rtol=0)
    result=dict(status="passed",protected_original_files=len(old),normalized_predictions=960,
                test_regions_outside_training=True,test_FCI_generated_after_predictions=True,
                maximum_energy_mismatch_Ha=maximum_energy_mismatch,
                independent_latent_reproduction="passed",original_integral_cross_check="passed")
    write_json("audit.json",result);print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["prepare","train","predict","score","plots","report","audit","all"])
    stage=parser.parse_args().stage
    for name in (["prepare","train","predict","score","plots","report","audit"] if stage=="all" else [stage]):
        globals()[name]()
