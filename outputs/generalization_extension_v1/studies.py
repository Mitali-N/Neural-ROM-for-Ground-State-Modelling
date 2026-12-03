"""Training-density and independent-width/height H4 studies; all labels isolated.

The frozen modeling protocol is shared; each study has its own immutable inputs,
models, predictions, scores, plots and report. See run_studies.sh.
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
from pyscf import gto
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent
sys.path.insert(0,str(OUTPUTS))
sys.path.insert(0,str(OUTPUTS/"extrapolation_v1"))
from h4_neural import StateNetwork, train_model, check_autoencoder_gradient
from h4_latent_energy import energy_gradient, optimize_latent
from phase3_step11_linear_solver import solve_in_subspace
from phase2_step6_energy_check import build_explicit_hamiltonian
from experiment import reference

SEEDS=(11,23,37)
DIMS=(2,4,8)
REGIONS=("interpolation","near_square","stretched")

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write_json(p,obj):p.write_text(json.dumps(obj,indent=2)+"\n")
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def pack(items):return {k:np.asarray([x[k] for x in items]) for k in items[0]}
def csv_write(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def csv_read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))

def geometry(w,h):
    if not (0.7<=h<=w<=2.5):raise ValueError("Expected canonical rectangle width >= height in supported range")
    return np.array([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]])

def integrals(w,h):
    began=time.perf_counter();xyz=geometry(w,h)
    mol=gto.M(atom=[(f"H{i+1}",v) for i,v in enumerate(xyz)],unit="Angstrom",basis="sto-3g",charge=0,spin=0,symmetry=False,verbose=0)
    overlap=mol.intor("int1e_ovlp");ev,U=np.linalg.eigh(overlap)
    assert ev.min()>1e-8
    X=np.einsum("ik,jk,k->ij",U,U,ev**-.5)
    assert np.max(np.abs(np.einsum("pi,pq,qj->ij",X,overlap,X)-np.eye(4)))<1e-10
    h1=np.einsum("pi,pq,qj->ij",X,mol.intor("int1e_kin")+mol.intor("int1e_nuc"),X)
    eri=np.einsum("pi,qj,rk,sl,pqrs->ijkl",X,X,X,X,mol.intor("int2e"),optimize=False)
    enuc=float(mol.energy_nuc());H,_,_=build_explicit_hamiltonian(h1,eri,2,2,enuc)
    assert np.max(np.abs(H-H.T))<1e-10
    return dict(width=w,height=h,xyz=xyz,h1=h1,eri=eri,enuc=enuc,H=H,
                hamiltonian_seconds=time.perf_counter()-began,overlap_min=ev.min())

def train_gauge(x,states):
    """Sign alignment along a geometry-distance minimum spanning tree; train only."""
    norm=(x-x.mean(axis=0))/x.std(axis=0)
    distance=np.sum((norm[:,None,:]-norm[None,:,:])**2,axis=2)
    aligned=states.copy();assigned=np.zeros(len(x),dtype=bool);assigned[0]=True
    if aligned[0,np.argmax(abs(aligned[0]))]<0:aligned[0]*=-1
    parents=np.full(len(x),-1,dtype=int);edge_overlaps=[]
    while not assigned.all():
        used=np.flatnonzero(assigned);left=np.flatnonzero(~assigned)
        a,b=np.unravel_index(np.argmin(distance[np.ix_(used,left)]),(len(used),len(left)))
        parent,child=int(used[a]),int(left[b]);dot=float(np.dot(aligned[parent],aligned[child]))
        if dot<0:aligned[child]*=-1
        edge_overlaps.append(abs(dot));parents[child]=parent;assigned[child]=True
    return aligned,parents,min(edge_overlaps)

def aligned_validation(x,train_x,train_states,raw):
    scale=train_x.std(axis=0);out=raw.copy()
    for i,v in enumerate(x):
        j=int(np.argmin(np.sum(((train_x-v)/scale)**2,axis=1)))
        if np.dot(train_states[j],out[i])<0:out[i]*=-1
    return out

def nested_density():
    """Deterministic geometry-only farthest-point refinement with 0.001 q guard."""
    original=json.loads((OUTPUTS/"extrapolation_v1/design.json").read_text())
    chosen=[int(round(q*10000)) for q in original["train_q"]]
    reserved=np.array([round(q*10000) for q in original["test_q"]+original["validation_q"]],dtype=int)
    candidates=np.r_[np.arange(13000,14501,5),np.arange(15500,17001,5)]
    candidates=candidates[np.min(abs(candidates[:,None]-reserved[None,:]),axis=1)>=10]
    subsets={32:chosen.copy()}
    while len(chosen)<128:
        distances=np.min(abs(candidates[:,None]-np.array(chosen)[None,:]),axis=1)
        best=int(candidates[np.argmax(distances)]);assert best not in chosen
        chosen.append(best)
        if len(chosen) in (64,128):subsets[len(chosen)]=chosen.copy()
    union=np.array(sorted(chosen))/10000
    return original,union,{str(n):[int(np.flatnonzero(np.isclose(union,v/10000,atol=1e-12,rtol=0))[0]) for v in sorted(vals)] for n,vals in subsets.items()}

def prepare(kind):
    folder=ROOT/kind
    if (folder/"design.json").exists():raise RuntimeError("Study already exists. Review or create a new version.")
    folder.mkdir(parents=True,exist_ok=True)
    protected={str(p.relative_to(OUTPUTS)):digest(p) for p in OUTPUTS.rglob("*") if p.is_file() and ROOT not in p.parents}
    write_json(folder/"original_hashes.json",protected)
    if kind=="density":
        old,union,subsets=nested_density()
        tx=union[:,None];vx=np.array(old["validation_q"])[:,None]
        test_x=np.array(old["test_q"])[:,None]
        regions=np.array(["stretched" if r=="elongated" else r for r in old["test_regions"]])
        train_wh=np.column_stack([np.sqrt(1.44*union),np.sqrt(1.44/union)])
        val_wh=np.column_stack([np.sqrt(1.44*vx[:,0]),np.sqrt(1.44/vx[:,0])])
        counts=[32,64,128]
        split_note="Nested q training sets over [1.30,1.45] and [1.55,1.70]; validation/test identical to extrapolation_v1. New points use deterministic farthest-point refinement with >=0.001 q separation from reserved points. Fixed range and endpoints; only density grows."
    else:
        grid=np.array([(w/100,h/100) for w in range(130,181,5) for h in range(80,131,5)])
        validation=(grid[:,0]>=1.5-1e-9)&(grid[:,0]<=1.6+1e-9)&(grid[:,1]>=1-1e-9)&(grid[:,1]<=1.1+1e-9)
        tx=grid[~validation];vx=grid[validation];train_wh=tx;val_wh=vx
        control=np.array([(w/1000,h/1000) for w in range(1375,1726,50) for h in range(875,1226,50)])
        near=np.array([(w/100,h/100) for w in range(110,126,5) for h in range(110,126,5) if w>=h])
        stretch=np.array([(w/100,h/100) for w in range(190,231,10) for h in range(140,181,10)])
        test_x=np.vstack([control,near,stretch]);regions=np.array(["interpolation"]*len(control)+["near_square"]*len(near)+["stretched"]*len(stretch))
        counts=[len(tx)];subsets={str(len(tx)):list(range(len(tx)))}
        split_note="Independent width [1.30,1.80] and height [0.80,1.30] Angstrom grid, step 0.05. Central 3x3 block reserved for validation. Test: 8x8 interior cell centers; 10 canonical near-square points outside width range; 5x5 both-axes-stretched points. All widths >= heights, so no rotated width/height duplicates."
    design=dict(kind=kind,created_utc=now(),status="exploratory follow-up; settings inherited, new models trained from scratch",
                split_note=split_note,counts=counts,subsets=subsets,train_parameters=tx.tolist(),validation_parameters=vx.tolist(),
                test_parameters=test_x.tolist(),test_regions=regions.tolist(),seeds=list(SEEDS),dimensions=list(DIMS),primary_r=2,
                training=dict(learning_rate=.003,weight_decay=1e-7,validation_every=50,patience_checks=30,ae_steps=10000,direct_steps=8000),
                search=dict(policy="single",maxiter=200,gtol=1e-9,ftol=1e-12),
                ae="36-16-r-16-36 tanh/linear/tanh/linear plus output L2 norm; loss coefficient squared distance/2 plus weight penalty",
                direct=f"{tx.shape[1]}-16-36 tanh/linear plus output L2 norm; same coefficient loss",
                init="1D: training-code interpolation, nearest endpoint outside. 2D: inverse-square-distance weighting of 4 nearest standardized training geometries inside bounding box, nearest training code outside. No test warm-starts.",
                reference_policy="density uses a previously evaluated fixed benchmark; neither test references nor test scores enter fitting. width-height test references generated only after saving predictions.",
                metrics="regionwise mean absolute energy error mHa per seed, seed median/range; fidelity and ground-eigenspace fidelity; initial-state ablation; no test-based model or sample-size selection",
                compute_policy="same maximum updates and early-stopping rule across counts, not equal wall time; report actual steps and timing")
    write_json(folder/"design.json",design)
    began=time.perf_counter()
    for name,params,wh in (("training_pool",tx,train_wh),("validation",vx,val_wh)):
        items=[]
        for w,h in wh:
            item=integrals(float(w),float(h));item.update(reference(item));items.append(item)
        np.savez_compressed(folder/f"{name}.npz",**pack(items),parameters=params)
    if kind=="density":
        prior=load(OUTPUTS/"extrapolation_v1/test_inputs.npz")
        # Copy input arrays only; deliberately never read the old test reference archive.
        test=dict(H=prior["H"],h1=prior["h1"],eri=prior["eri"],enuc=prior["enuc"],xyz=prior["xyz"],
                  width=np.sqrt(1.44*test_x[:,0]),height=np.sqrt(1.44/test_x[:,0]),hamiltonian_seconds=prior["hamiltonian_seconds"])
    else:test=pack([integrals(float(w),float(h)) for w,h in test_x])
    np.savez_compressed(folder/"test_inputs.npz",**test,parameters=test_x,region=regions)
    rows=[]
    for role,params in (("training_pool",tx),("validation",vx),("test",test_x)):
        for i,v in enumerate(params):
            w,h=(np.sqrt(1.44*v[0]),np.sqrt(1.44/v[0])) if kind=="density" else v
            rows.append(dict(role=role,index=i,region=str(regions[i]) if role=="test" else role,
                             width_A=w,height_A=h,q=w/h,in_n32=(i in subsets.get("32",[])) if role=="training_pool" else False,
                             in_n64=(i in subsets.get("64",[])) if role=="training_pool" else False))
    csv_write(folder/"geometry_split.csv",rows)
    write_json(folder/"environment.json",dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pyscf=pyscf.__version__,device="CPU",threads=1,preparation_seconds=time.perf_counter()-began))
    print(kind,"prepared; training counts",counts,"validation",len(vx),"test",len(test_x),flush=True)

def train(kind):
    folder=ROOT/kind;design=json.loads((folder/"design.json").read_text())
    if (folder/"frozen.json").exists():raise RuntimeError("Frozen models already exist")
    pool=load(folder/"training_pool.npz");val=load(folder/"validation.npz")
    assert check_autoencoder_gradient()<1e-5
    settings=design["training"];rows=[];hist=[];preprows=[];max_gradient_error=0
    modeldir=folder/"models";modeldir.mkdir(exist_ok=True)
    for n in design["counts"]:
        indices=design["subsets"][str(n)];x=pool["parameters"][indices];ts,parents,edge_min=train_gauge(x,pool["state"][indices])
        vs=aligned_validation(val["parameters"],x,ts,val["state"])
        mean,std=x.mean(axis=0),x.std(axis=0)
        began=time.perf_counter();basis,sv,_=np.linalg.svd(ts.T,full_matrices=False);svd_seconds=time.perf_counter()-began
        np.savez_compressed(folder/f"preprocessing_n{n}.npz",parameters=x,states=ts,mean=mean,std=std,basis=basis,singular_values=sv,parents=parents)
        preprows.append(dict(n=n,svd_seconds=svd_seconds,minimum_gauge_edge_overlap=edge_min))
        for method,r in [("ae",r) for r in DIMS]+[("direct",0)]:
            for seed in SEEDS:
                model=StateNetwork([36,16,r,16,36] if method=="ae" else [x.shape[1],16,36],
                                   ["tanh","linear","tanh","linear"] if method=="ae" else ["tanh","linear"],seed)
                tx,vx=(ts,vs) if method=="ae" else ((x-mean)/std,(val["parameters"]-mean)/std)
                result=train_model(model,tx,ts,vx,vs,steps=settings[f"{method}_steps"],**{k:settings[k] for k in ("learning_rate","weight_decay","validation_every","patience_checks")})
                model.save(modeldir/f"{method}_n{n}_r{r}_s{seed}.npz",seed=seed,best_step=result["best_step"])
                rows.append(dict(method=method,n=n,r=r,seed=seed,best_step=result["best_step"],final_step=result["final_step"],validation_loss=result["best_validation_loss"],training_seconds=result["elapsed_seconds"]))
                for step,loss,vl in result["history"]:hist.append(dict(method=method,n=n,r=r,seed=seed,step=int(step),training_loss=loss,validation_loss=vl))
                if method=="ae":
                    z=model.encode(ts[:1])[0]+.03;H=val["H"][0];_,g=energy_gradient(model,z,H)
                    numeric=np.array([(energy_gradient(model,z+1e-6*np.eye(r)[i],H)[0]-energy_gradient(model,z-1e-6*np.eye(r)[i],H)[0])/2e-6 for i in range(r)])
                    error=float(np.max(abs(g-numeric)));assert error<1e-6;max_gradient_error=max(max_gradient_error,error)
                print(kind,"n",n,method,"r",r,"seed",seed,"val loss",f"{result['best_validation_loss']:.3g}",flush=True)
    csv_write(folder/"training_runs.csv",rows);csv_write(folder/"training_history.csv",hist);csv_write(folder/"preprocessing_checks.csv",preprows)
    files=[Path(__file__),folder/"design.json",folder/"training_pool.npz",folder/"validation.npz",folder/"test_inputs.npz"]
    files+=list(modeldir.glob("*.npz"))+list(folder.glob("preprocessing_n*.npz"))
    files+=[OUTPUTS/name for name in ("h4_neural.py","h4_latent_energy.py","phase2_step6_energy_check.py","phase3_step11_linear_solver.py","extrapolation_v1/experiment.py")]
    write_json(folder/"frozen.json",dict(frozen_utc=now(),max_gradient_error=max_gradient_error,test_references_generated=False,hashes={str(p.relative_to(OUTPUTS)):digest(p) for p in files}))

def verify(folder):
    obj=json.loads((folder/"frozen.json").read_text())
    for name,expected in obj["hashes"].items():assert digest(OUTPUTS/name)==expected,name
    return obj

def initial_code(v,p,codes):
    x=p["parameters"]
    if x.shape[1]==1:
        return np.array([np.interp(v[0],x[:,0],codes[:,j]) for j in range(codes.shape[1])])
    distances=np.sum(((x-v)/p["std"])**2,axis=1);order=np.argsort(distances,kind="stable")
    if distances[order[0]]<1e-20 or np.any(v<x.min(axis=0)) or np.any(v>x.max(axis=0)):return codes[order[0]].copy()
    nearest=order[:4];weights=1/distances[nearest];weights/=weights.sum()
    return np.einsum("i,ij->j",weights,codes[nearest])

def predict(kind):
    folder=ROOT/kind;verify(folder)
    if (folder/"predictions.npz").exists() or (folder/"test_references.npz").exists():raise RuntimeError("Prediction already exists")
    d=load(folder/"test_inputs.npz");design=json.loads((folder/"design.json").read_text())
    assert not any(k in d for k in ("state","energy","gap","ground_projector"))
    logs=[];states=[];starts=[];traces=[]
    for n in design["counts"]:
        p=load(folder/f"preprocessing_n{n}.npz")
        for method,r,seed in [("latent",r,s) for r in DIMS for s in SEEDS]+[("linear",r,0) for r in DIMS]+[("direct",0,s) for s in SEEDS]:
            if method!="linear":model=StateNetwork.load(folder/f"models/{'ae' if method=='latent' else 'direct'}_n{n}_r{r}_s{seed}.npz")
            if method=="latent":codes=model.encode(p["states"])
            for i,v in enumerate(d["parameters"]):
                H=d["H"][i];began=time.perf_counter()
                if method=="latent":
                    z=initial_code(v,p,codes);start=model.decode(z[None,:])[0]
                    chosen,_=optimize_latent(model,z,H,**design["search"]);state=model.decode(chosen["latent"][None,:])[0]
                    details={k:chosen[k] for k in ("success","message","iterations","gradient_norm")}
                    for it,e in enumerate(chosen["trace"]):traces.append(dict(n=n,r=r,seed=seed,test_index=i,iteration=it,energy_Ha=e))
                elif method=="linear":
                    state=solve_in_subspace(H,p["basis"][:,:r]);start=state
                    details=dict(success=True,message="dense reduced eigensolve",iterations=0,gradient_norm=0)
                else:
                    state=model.predict(((v-p["mean"])/p["std"])[None,:])[0];start=state
                    details=dict(success=True,message="direct prediction",iterations=0,gradient_norm=0)
                elapsed=time.perf_counter()-began;e=float(np.einsum("i,ij,j->",state,H,state));e0=float(np.einsum("i,ij,j->",start,H,start))
                assert np.all(np.isfinite(state)) and abs(np.linalg.norm(state)-1)<1e-10
                assert method!="latent" or e<=e0+1e-8
                logs.append(dict(method=method,n=n,r=r,seed=seed,test_index=i,region=str(d["region"][i]),width_A=d["width"][i],height_A=d["height"][i],
                                 q=d["width"][i]/d["height"][i],energy_Ha=e,initial_energy_Ha=e0,inference_seconds=elapsed,**details))
                states.append(state);starts.append(start)
    np.savez_compressed(folder/"predictions.npz",states=np.array(states),initial_states=np.array(starts))
    csv_write(folder/"inference.csv",logs);csv_write(folder/"optimization_traces.csv",traces)
    write_json(folder/"prediction_receipt.json",dict(saved_utc=now(),count=len(logs),prediction_hash=digest(folder/"predictions.npz"),log_hash=digest(folder/"inference.csv")))
    print(kind,"saved",len(logs),"predictions before scoring",flush=True)

def score(kind):
    folder=ROOT/kind;verify(folder);receipt=json.loads((folder/"prediction_receipt.json").read_text())
    assert digest(folder/"predictions.npz")==receipt["prediction_hash"] and digest(folder/"inference.csv")==receipt["log_hash"]
    d=load(folder/"test_inputs.npz")
    if not (folder/"test_references.npz").exists():
        began=time.perf_counter();refs=[]
        for i in range(len(d["parameters"])):refs.append(reference({k:d[k][i] for k in ("h1","eri","enuc","H")}))
        np.savez_compressed(folder/"test_references.npz",**pack(refs))
        write_json(folder/"reference_receipt.json",dict(created_utc=now(),reference_hash=digest(folder/"test_references.npz"),reference_seconds=time.perf_counter()-began))
    ref=load(folder/"test_references.npz");pred=load(folder/"predictions.npz");logs=csv_read(folder/"inference.csv");rows=[]
    for k,log in enumerate(logs):
        i=int(log["test_index"]);state=pred["states"][k];start=pred["initial_states"][k]
        signed=float(log["energy_Ha"])-ref["energy"][i];assert signed>=-1e-8
        f=float(np.dot(state,ref["state"][i])**2);subf=float(np.einsum("i,ij,j->",state,ref["ground_projector"][i],state))
        assert -1e-10<=f<=1+1e-10 and -1e-10<=subf<=1+1e-10
        rows.append(dict(**log,reference_energy_Ha=ref["energy"][i],signed_error_Ha=signed,error_mHa=abs(signed)*1000,
                         fidelity=float(np.clip(f,0,1)),ground_subspace_fidelity=float(np.clip(subf,0,1)),gap_mHa=ref["gap"][i]*1000,
                         ground_multiplicity=int(ref["ground_multiplicity"][i]),initial_error_mHa=abs(float(log["initial_energy_Ha"])-ref["energy"][i])*1000,
                         initial_fidelity=float(np.clip(np.dot(start,ref["state"][i])**2,0,1))))
    csv_write(folder/"per_geometry.csv",rows);groups={}
    for a in rows:groups.setdefault((a["method"],int(a["n"]),int(a["r"]),int(a["seed"]),a["region"]),[]).append(a)
    summary=[]
    for (method,n,r,seed,region),group in groups.items():
        summary.append(dict(method=method,n=n,r=r,seed=seed,region=region,count=len(group),MAE_mHa=float(np.mean([a["error_mHa"] for a in group])),
                            max_error_mHa=max(a["error_mHa"] for a in group),min_fidelity=min(a["fidelity"] for a in group),
                            initial_MAE_mHa=float(np.mean([a["initial_error_mHa"] for a in group])),
                            median_inference_ms=float(np.median([float(a["inference_seconds"])*1000 for a in group])),
                            unsuccessful=sum(a["success"]!="True" for a in group)))
    csv_write(folder/"summary_by_seed.csv",summary);aggregate=[]
    for method,n,r,region in sorted({(a["method"],a["n"],a["r"],a["region"]) for a in summary}):
        group=[a for a in summary if (a["method"],a["n"],a["r"],a["region"])==(method,n,r,region)]
        aggregate.append(dict(method=method,n=n,r=r,region=region,median_MAE_mHa=float(np.median([a["MAE_mHa"] for a in group])),
                              min_seed_MAE_mHa=min(a["MAE_mHa"] for a in group),max_seed_MAE_mHa=max(a["MAE_mHa"] for a in group),
                              worst_fidelity=min(a["min_fidelity"] for a in group),max_error_mHa=max(a["max_error_mHa"] for a in group),
                              initial_median_MAE_mHa=float(np.median([a["initial_MAE_mHa"] for a in group])),unsuccessful=sum(a["unsuccessful"] for a in group)))
    csv_write(folder/"summary_by_region.csv",aggregate)
    for a in aggregate:
        if a["r"]==2 and a["method"]=="latent":print(kind,a,flush=True)

def plots(kind):
    folder=ROOT/kind;summary=csv_read(folder/"summary_by_region.csv");design=json.loads((folder/"design.json").read_text())
    colors={"latent":"#238b45","linear":"#225ea8","direct":"#d77917"}
    if kind=="density":
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,region in zip(axes,REGIONS):
            for method,r in (("latent",2),("linear",2),("direct",0)):
                group=sorted([a for a in summary if a["method"]==method and int(a["r"])==r and a["region"]==region],key=lambda a:int(a["n"]))
                ns=[int(a["n"]) for a in group]
                ax.plot(ns,[float(a["median_MAE_mHa"]) for a in group],"o-",color=colors[method],label=method)
                ax.fill_between(ns,[float(a["min_seed_MAE_mHa"]) for a in group],[float(a["max_seed_MAE_mHa"]) for a in group],color=colors[method],alpha=.15)
            ax.set_yscale("log");ax.set_xticks(design["counts"]);ax.set_xlabel("Training geometries");ax.set_title(region.replace("_"," "));ax.grid(alpha=.2)
        axes[0].set_ylabel("Median seed mean absolute error (mHa)");axes[0].legend()
        fig.suptitle("Training density at fixed geometry coverage; primary r=2 comparison")
        fig.tight_layout();fig.savefig(folder/"learning_curves.png",dpi=180);plt.close(fig)
    else:
        d=load(folder/"test_inputs.npz");pool=load(folder/"training_pool.npz");val=load(folder/"validation.npz")
        fig,ax=plt.subplots(figsize=(8,6))
        ax.scatter(pool["width"],pool["height"],s=15,color="#555555",label="train (112)")
        ax.scatter(val["width"],val["height"],s=35,color="#ddae32",label="validation (9)")
        for reg,color in zip(REGIONS,("#228855","#4488bb","#cc6677")):
            mask=d["region"]==reg;ax.scatter(d["width"][mask],d["height"][mask],s=25,marker="x",color=color,label=f"{reg.replace('_',' ')} ({sum(mask)})")
        ax.plot([1.1,1.8],[1.1,1.8],"k:",lw=1,label="square: width = height")
        ax.set_xlabel("Width (Å)");ax.set_ylabel("Height (Å)");ax.set_title("Independent rectangle dimensions: train, validation and tests");ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(folder/"geometry_split.png",dpi=180);plt.close(fig)
        from matplotlib.colors import LogNorm
        rows=csv_read(folder/"per_geometry.csv")
        fig,axes=plt.subplots(1,3,figsize=(13,4.3),sharex=True,sharey=True)
        errors=[]
        for method,r in (("latent",2),("linear",2),("direct",0)):
            errors.append(np.array([np.median([float(a["error_mHa"]) for a in rows if a["method"]==method and int(a["r"])==r and int(a["test_index"])==i]) for i in range(len(d["parameters"]))]))
        low=max(1e-8,min(float(e.min()) for e in errors));high=max(float(e.max()) for e in errors)
        for ax,(method,e) in zip(axes,zip(("latent r=2","linear r=2","direct"),errors)):
            im=ax.scatter(d["width"],d["height"],c=np.maximum(e,low),norm=LogNorm(low,high),cmap="viridis",marker="s",s=35)
            ax.plot([1.3,1.8,1.8,1.3,1.3],[.8,.8,1.3,1.3,.8],"k--",lw=1)
            ax.set_title(method);ax.set_xlabel("Width (Å)")
        axes[0].set_ylabel("Height (Å)")
        fig.subplots_adjust(right=.87,wspace=.1,bottom=.15,top=.85)
        bar=fig.add_axes([.89,.18,.015,.62]);fig.colorbar(im,cax=bar,label="Median seed error (mHa)")
        fig.suptitle("Test accuracy; dashed box = training range; shared color scale")
        fig.savefig(folder/"accuracy_map.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,region in zip(axes,REGIONS):
        for method in ("latent","linear"):
            for n in design["counts"]:
                vals=[float(next(a["median_MAE_mHa"] for a in summary if a["method"]==method and int(a["n"])==n and int(a["r"])==r and a["region"]==region)) for r in DIMS]
                ax.plot(DIMS,np.maximum(vals,1e-12),"o-",label=f"{method}, N={n}")
        ax.set_yscale("log");ax.set_xlabel("Reduced dimension r");ax.set_title(region.replace("_"," "));ax.grid(alpha=.2)
    axes[0].set_ylabel("Median seed mean error (mHa)");axes[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(folder/"dimension_comparison.png",dpi=180);plt.close(fig)

def report(kind):
    folder=ROOT/kind;design=json.loads((folder/"design.json").read_text());summary=csv_read(folder/"summary_by_region.csv");refs=load(folder/"test_references.npz")
    table="| Training N | Region | Method | r | Median seed MAE (mHa) | Seed MAE range (mHa) | Worst fidelity |\n| ---: | --- | --- | ---: | ---: | --- | ---: |\n"
    for n in design["counts"]:
        for region in REGIONS:
            for method,r in (("latent",2),("linear",2),("direct",0)):
                a=next(a for a in summary if a["method"]==method and int(a["n"])==n and int(a["r"])==r and a["region"]==region)
                table+=f"| {n} | {region} | {method} | {r or '—'} | {float(a['median_MAE_mHa']):.8g} | {float(a['min_seed_MAE_mHa']):.7g}–{float(a['max_seed_MAE_mHa']):.7g} | {float(a['worst_fidelity']):.9f} |\n"
    failures=sum(int(a["unsuccessful"]) for a in summary if a["method"]=="latent")
    title="Training-density comparison" if kind=="density" else "Independent width–height family"
    interpretation=""
    if kind=="density":
        for region in REGIONS:
            vals=[float(next(a["median_MAE_mHa"] for a in summary if a["method"]=="latent" and int(a["r"])==2 and int(a["n"])==n and a["region"]==region)) for n in design["counts"]]
            interpretation+=f"- {region}: latent r=2 errors for N=32,64,128 are {', '.join(f'{v:.7g}' for v in vals)} mHa; N=128/N=32 ratio is {vals[-1]/vals[0]:.3g}.\n"
        explanation="These are nested sets with identical endpoint coverage and fixed validation/test data. They measure sample density, not the benefit of training on new exterior geometries. The original test benchmark has already been examined, so this is an exploratory comparison. Checkpoint selection uses validation only; all sample sizes are reported. The architecture and maximum-update budget stay fixed, so a plateau cannot distinguish representation, optimizer and data limitations. Seed ranges describe initialization variability, not uncertainty across random dataset draws."
        figures="![Learning curves](learning_curves.png)"
    else:
        explanation="Width and height vary independently; area is no longer fixed. Training uses 112 points from an 11×11 moderate grid, with a central 3×3 validation block (9 points). Tests use 64 interior cell centers, 10 near-square points and 25 geometries with both sides stretched. All rectangles have width >= height, avoiding duplicate geometries related by a 90-degree rotation. Near-square tests lie outside the width support; stretched tests lie outside both coordinate ranges. This is a new 2D modeling task; its numerical errors are not directly comparable with 1D as an isolated effect of more training data."
        figures="![Geometry split](geometry_split.png)\n\n![Accuracy map](accuracy_map.png)"
    text=f"""# {title}

{explanation}

{interpretation}
## Step 1 — Define geometry and split

{design['split_note']}

Read `design.json` and `geometry_split.csv` for every coordinate and subset membership. The labels run counterclockwise around a centered xy-plane rectangle. The electronic model remains H₄/STO-3G, all four electrons and four spatial orbitals, Nα=Nβ=2, no spatial symmetry restriction; labeled symmetric Löwdin AOs and real 36-component determinant coefficients.

**Manual check:** verify no reserved geometry belongs to a training set, inspect sample counts and plot the two side lengths. For density, confirm the N=32 set is contained in N=64, which is contained in N=128. The exterior region called `stretched` in the density CSV is the earlier fixed-area elongated region; only the 2D study stretches both dimensions.

## Step 2 — Prepare references and fit models

All networks are trained from fresh weights for each count and seed. Autoencoders use 36–16–r–16–36, r=2,4,8; direct networks use {1 if kind=='density' else 2}–16–36. Tanh hidden activations, linear bottleneck/output, final L2 normalization. Training loss is half the mean squared coefficient-vector distance plus (1e-7/2) times summed squared weights; bias is unpenalized. Full-batch Adam uses lr=0.003, β=(0.9,0.999), ε=1e-8, no scheduler, at most 10,000 AE / 8,000 direct updates. Validate every 50 updates; patience 30 checks with minimum improvement 1e-10. Restore the selected validation checkpoint. Seeds are 11,23,37. Initialization is Gaussian with standard deviation √(2/(fan_in+fan_out)), zero biases.

Training states are sign aligned along a geometry-distance spanning tree fitted separately to each training subset. Validation signs are aligned only to training states. Geometry means/stds and uncentered SVD bases are training-only. No test FCI vector is encoded for prediction. The same fixed architecture and stopping policy apply to every training size; actual epochs and training seconds are in `training_runs.csv`.

**Manual check:** inspect `preprocessing_checks.csv` for gauge edge overlaps and `training_history.csv` for validation convergence. Nearly orthogonal adjacent states or model underfitting would require further study. A greater N does not guarantee improvement under the same fixed capacity and optimizer budget.

## Step 3 — Freeze and predict

`frozen.json` records source, input, preprocessing and model hashes before predictions. For 1D, initialization interpolates training codes within range and uses the nearest endpoint outside. For 2D, it averages the four nearest training codes with inverse-square standardized geometry-distance weights inside the training box and uses the nearest code outside. The decoder remains fixed while L-BFGS-B minimizes the new H expectation: one start, maxiter=200, gtol=1e-9, ftol=1e-12, analytic gradient, no latent bounds or test-to-test warm starts. Initialization is a deliberate conservative baseline; future studies can compare triangulation or geometry-to-latent networks.

Linear baselines diagonalize U_rᵀHU_r at r=2,4,8. Direct prediction maps standardized coordinates to a normalized state without energy minimization. This comparison matches nominal reduced coordinate count between linear and latent methods, not effective expressiveness or wall time. The direct baseline has no latent dimension.

**Manual check:** compare `prediction_receipt.json` with `reference_receipt.json`: new reference generation follows saved predictions. The density benchmark's labels were known in the previous experiment, but are never read by this training/prediction code. Do not describe it as a new untouched test benchmark.

## Step 4 — Compare results

Each mean is over a region for one seed; the table reports the median of those means and the full seed range. Worst fidelity is the minimum over the region and all seeds. Linear baselines are deterministic. Do not average all regions together; their sizes and difficulty differ.

{table}
{figures}

![Dimension sensitivity](dimension_comparison.png)

All dimensions are in `summary_by_region.csv`; all seeds in `summary_by_seed.csv`; all geometries in `per_geometry.csv`. Initial decoded states are scored too, allowing an ablation of the online variational refinement. Log figures floor numerical zeros only for display. In the 2D accuracy map, all methods share the same color scale.

## Step 5 — Numerical checks and limitations

There are {failures} unsuccessful latent optimizer terminations, retained in the summaries; inspect `inference.csv` for flags/messages/gradients and `optimization_traces.csv` for traces. Success does not establish a global latent minimum. The smallest test excitation gap is {float(refs['gap'].min()*1000):.7g} mHa. Ground-eigenspace fidelity uses a 1e-8 Ha tolerance and is saved alongside single-state fidelity. Maximum independent FCI state residual is {float(refs['residual'].max()):.3e} Ha. FCI eigenvalues are checked against explicit-H diagonalization; trial energies obey the variational bound within 1e-8 Ha.

This remains a small fixed-basis problem. The coefficient and explicit-H representation scales poorly to larger molecules; no scalable speedup is established. Models are not constrained to total spin zero beyond fixed M_S=0. The real coefficient sign convention is a representation choice across geometries, not a claim that moving orbital functions are identical. More data, wider geometry coverage, larger neural capacity and different optimizer budgets are distinct interventions.

## Step 6 — Runtime and manual commands

`environment.json` records NumPy/PySCF/SciPy/Python and CPU environment. `training_runs.csv` records one-time training; `preprocessing_checks.csv` records SVD time. Inference timing includes initialization and solve/state construction but excludes disk I/O and H building. `test_inputs.npz` records integral plus explicit-H construction seconds per geometry (inherited for density). Direct prediction needs H only for scoring. The fixed number of full-batch updates does not imply fixed total compute across N.

```bash
bash outputs/generalization_extension_v1/run_studies.sh {kind} audit
bash outputs/generalization_extension_v1/run_studies.sh {kind} score
bash outputs/generalization_extension_v1/run_studies.sh {kind} plots
bash outputs/generalization_extension_v1/run_studies.sh {kind} report
```

Use `{kind} all` only in a fresh study version: prepare → train/freeze → predict → score → plots → report → audit. Existing designs and predictions have one-shot guards. Review commands reuse saved predictions. Any retuning after these results must be a new explicitly exploratory study.
"""
    (folder/"REPORT.md").write_text(text)

def audit(kind):
    folder=ROOT/kind;verify(folder);design=json.loads((folder/"design.json").read_text())
    original=json.loads((folder/"original_hashes.json").read_text())
    for name,expected in original.items():assert digest(OUTPUTS/name)==expected,name
    pool=load(folder/"training_pool.npz");val=load(folder/"validation.npz");test=load(folder/"test_inputs.npz")
    sets=[{tuple(np.round(v,9)) for v in data["parameters"]} for data in (pool,val,test)]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    if kind=="density":
        assert set(design["subsets"]["32"])<set(design["subsets"]["64"])<set(design["subsets"]["128"])
        previous=load(OUTPUTS/"extrapolation_v1/test_inputs.npz")
        assert np.array_equal(test["parameters"][:,0],previous["q"])
        assert np.array_equal(test["H"],previous["H"])
    else:
        assert (len(pool["parameters"]),len(val["parameters"]),len(test["parameters"]))==(112,9,99)
        assert np.all(pool["width"]>=pool["height"]) and np.all(test["width"]>=test["height"])
    for n in design["counts"]:
        p=load(folder/f"preprocessing_n{n}.npz");x=p["parameters"]
        assert len(x)==n and np.allclose(p["mean"],x.mean(axis=0)) and np.allclose(p["std"],x.std(axis=0))
        inside=np.all((test["parameters"]>=x.min(axis=0))&(test["parameters"]<=x.max(axis=0)),axis=1)
        assert np.all(inside[test["region"]=="interpolation"]) and not np.any(inside[test["region"]!="interpolation"])
    assert not any(k in test for k in ("state","energy","gap","ground_projector"))
    pr=json.loads((folder/"prediction_receipt.json").read_text());rr=json.loads((folder/"reference_receipt.json").read_text())
    assert pr["saved_utc"]<rr["created_utc"]
    assert digest(folder/"predictions.npz")==pr["prediction_hash"] and digest(folder/"inference.csv")==pr["log_hash"]
    assert digest(folder/"test_references.npz")==rr["reference_hash"]
    pred=load(folder/"predictions.npz");refs=load(folder/"test_references.npz");logs=csv_read(folder/"inference.csv");scores=csv_read(folder/"per_geometry.csv")
    expected=len(test["parameters"])*15*len(design["counts"])
    assert len(logs)==len(scores)==expected and pred["states"].shape==(expected,36)
    assert np.allclose(np.linalg.norm(pred["states"],axis=1),1,atol=1e-10,rtol=0)
    for k,row in enumerate(logs):
        i=int(row["test_index"]);state=pred["states"][k];e=float(np.einsum("i,ij,j->",state,test["H"][i],state))
        assert abs(e-float(row["energy_Ha"]))<1e-10 and e>=refs["energy"][i]-1e-8
        assert abs(abs(e-refs["energy"][i])*1000-float(scores[k]["error_mHa"]))<1e-8
        assert abs(np.dot(state,refs["state"][i])**2-float(scores[k]["fidelity"]))<1e-10
    # Reproduce one prediction from inputs and verify the first latent gradient.
    n=design["counts"][0];p=load(folder/f"preprocessing_n{n}.npz")
    m=StateNetwork.load(folder/f"models/ae_n{n}_r2_s11.npz");z=initial_code(test["parameters"][0],p,m.encode(p["states"]))
    chosen,_=optimize_latent(m,z,test["H"][0],**design["search"])
    assert abs(chosen["final_energy"]-float(logs[0]["energy_Ha"]))<1e-10
    # Coordinate mapping reduces to the existing one-parameter builder at fixed area.
    from h4_reference import build_hamiltonian
    _,_,_,h1,eri=build_hamiltonian(1.4);new=integrals(float(np.sqrt(1.44*1.4)),float(np.sqrt(1.44/1.4)))
    assert np.allclose(new["h1"],h1,atol=1e-10,rtol=0) and np.allclose(new["eri"],eri,atol=1e-10,rtol=0)
    result=dict(status="passed",study=kind,predictions=expected,protected_files=len(original),disjoint_splits=True,exterior_regions_outside_training=True,
                prediction_and_reference_hashes=True,all_metrics_independently_recomputed=True,latent_reproduction=True,geometry_integral_crosscheck=True)
    write_json(folder/"audit.json",result);print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("kind",choices=["density","width_height"])
    parser.add_argument("stage",choices=["prepare","train","predict","score","plots","report","audit","all"])
    args=parser.parse_args()
    for stage in (["prepare","train","predict","score","plots","report","audit"] if args.stage=="all" else [args.stage]):globals()[stage](args.kind)
