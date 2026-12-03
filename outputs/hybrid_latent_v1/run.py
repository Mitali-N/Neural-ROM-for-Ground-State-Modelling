"""Pilot: frozen AE -> learned excitation-circuit decoder -> latent VQE.
Commands: prepare, train, predict, shots, score, audit, all.
No test reference file is opened until score; this benchmark is previously known.
"""
import sys,time,json,csv,hashlib,platform,argparse
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.linalg import expm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUTPUTS=HERE.parent
sys.path.insert(0,str(OUTPUTS))
from h4_neural import StateNetwork
from h4_latent_energy import energy_gradient
from circuit import Circuit,AngleDecoder,Measurements,hamiltonian_paulis,BASIS,apply
SOURCE=OUTPUTS/'larger_systems_v1/h4_chain'

def load(p):
    with np.load(p,allow_pickle=False) as d:return {k:d[k].copy() for k in d.files}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):p.write_text(json.dumps(o,indent=2))
def csvwrite(p,rows):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def csvread(p):return list(csv.DictReader(p.open()))
def timestamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def ae():return StateNetwork.load(SOURCE/'models/ae_r2_s11.npz')
def objects():
    d=load(HERE/'distillation.npz');return d,Circuit(int(d['reference'])),AngleDecoder.load(HERE/'angle_decoder.npz')
def verify():
    frozen=json.loads((HERE/'frozen.json').read_text())
    for p,h in frozen['hashes'].items():assert digest(OUTPUTS/p)==h,p

def prepare():
    assert not (HERE/'design.json').exists(),'Use a new version for a different design'
    p=load(SOURCE/'preprocessing.npz');val=load(SOURCE/'validation.npz');model=ae();codes=model.encode(p['states']);center=(codes.min(0)+codes.max(0))/2;scale=(codes.max(0)-codes.min(0))/2
    assert np.all(scale>1e-6)
    rng=np.random.default_rng(105)
    u=np.r_[(codes-center)/scale,rng.uniform(-2,2,(128,2))]
    vu=np.r_[(model.encode(val['state'])-center)/scale,rng.uniform(-2,2,(64,2))]
    target=model.decode(center+u*scale);vt=model.decode(center+vu*scale)
    reference=int(np.argmax(np.mean(p['states']**2,axis=0)))
    np.savez_compressed(HERE/'distillation.npz',u=u,target=target,vu=vu,validation_target=vt,center=center,scale=scale,codes=codes,q=p['q'],reference=reference)
    circuit=Circuit(reference);decoder=AngleDecoder(circuit.nparams)
    design=dict(created_utc=timestamp(),status='exploratory simulator pilot; existing benchmark previously inspected',system='H4 straight chain / STO-3G (4e,4o), Nalpha=Nbeta=2',qubits=8,encoding='Jordan-Wigner, alpha q0..3 beta q4..7, little-endian occupation bits',source_model='larger_systems_v1/h4_chain/models/ae_r2_s11.npz',latent_dimension=2,source_model_seed=11,circuit_seed=71,
    gates=circuit.nparams,layers=2,gates_per_layer=26,gate_definition='exp(theta*(T-Tdagger)); 8 spin-preserving singles + 18 doubles per layer, fixed order, occupied labels [0,1,4,5], virtual [2,3,6,7]',reference_index=reference,reference_bits=format(int(BASIS[reference]),'08b'),reference_policy='computational determinant with largest mean training coefficient squared; not Hartree-Fock',total_spin='Ms preserved; S^2 not explicitly constrained',
    decoder='2-32-52 tanh/linear; no angle normalization',distillation='28 encoded training states + 128 uniform latent-box points; validation 9 encoded validation states + 64 independent box points; targets from frozen AE only',distillation_loss='mean(1-|overlap|^2)+0.5e-8 sum(weights^2)',distillation_box=[-2,2],latent_search_box=[-2,2],training=dict(adam_steps=3000,lr=.003,validation_every=50,lbfgs_steps=1000,lbfgs_validation_every=10),online=dict(latent_maxiter=200,full_vqe_maxiter=400,gtol=1e-9,ftol=1e-12),
    shots=dict(geometries=[1.4125,.95,2.4],shots_per_nonidentity_pauli=[8192,131072],seeds=[11,23,37],optimizer='SPSA; 200 iterations; a_k=.04/(k+21)^.602; c_k=.12/(k+1)^.101; clip u to [-2,2]; final mean of last20 iterates',selection='No exact energies or FCI used for finite-shot updates or final-iterate selection; independent final measurement'),
    limitations=['exact excitation-gate simulator, not native gate transpilation','no gate/readout noise','no hardware execution','one pretrained AE seed and one circuit-decoder seed','full-angle warm start uses same circuit; no claim against best conventional VQE initialization'])
    write(HERE/'design.json',design)
    # Independent tests: matrix exponential, full 8-qubit embedding, gradients.
    theta=rng.normal(0,.2,circuit.nparams);state=circuit.forward(theta)[0];full=np.zeros(256);full[BASIS[reference]]=1
    maxgate=0.
    for angle,(i,j,s),ops in zip(theta,circuit.gates,circuit.spec):
        A=np.zeros((36,36));A[j,i]=s;A[i,j]=-s
        trial=rng.normal(size=36);v=trial.copy();v[i]=np.cos(angle)*trial[i]-np.sin(angle)*s*trial[j];v[j]=np.sin(angle)*s*trial[i]+np.cos(angle)*trial[j]
        maxgate=max(maxgate,float(np.max(abs(v-expm(angle*A)@trial))))
        before=full.copy()
        for b in range(256):
            r=apply(b,ops)
            if r is not None:
                out,sign=r;full[b]=np.cos(angle)*before[b]-np.sin(angle)*sign*before[out];full[out]=np.sin(angle)*sign*before[b]+np.cos(angle)*before[out]
    assert np.max(abs(full[BASIS]-state))<1e-12 and abs(np.sum(full**2)-1)<1e-12
    mask=np.ones(256,bool);mask[BASIS]=False;assert np.max(abs(full[mask]))<1e-12
    H=val['H'][0];E,g=circuit.energy_grad(theta,H)
    errors=[]
    for k in range(circuit.nparams):
        delta=np.eye(circuit.nparams)[k]*1e-6
        errors.append(abs((circuit.energy_grad(theta+delta,H)[0]-circuit.energy_grad(theta-delta,H)[0])/2e-6-g[k]))
    terms=hamiltonian_paulis(val['h1'][0],val['eri'][0],val['enuc'][0]);meas=Measurements(terms);herr=float(np.max(abs(meas.dense()-H)))
    assert max(errors)<1e-7 and maxgate<1e-12 and herr<1e-9
    # Verify unbiased Pauli shot sampler against a fixed random circuit state.
    samples=np.array([meas.sample(state,2048,rng)[0] for _ in range(2000)]);_,se=meas.sample(state,2048,rng)
    assert abs(samples.mean()-E)<5*se/np.sqrt(len(samples))
    checks=dict(gate_expm_max_error=maxgate,full8_vs_sector_error=float(np.max(abs(full[BASIS]-state))),angle_gradient_error=max(errors),pauli_vs_saved_H_error=herr,nonidentity_paulis=len(meas.coeffs),shot_empirical_std=float(samples.std()),shot_predicted_std=se,shot_mean_bias=float(samples.mean()-E),status='passed')
    write(HERE/'checks.json',checks)
    write(HERE/'source_hashes.json',{str(f.relative_to(OUTPUTS)):digest(f) for f in [SOURCE/'models/ae_r2_s11.npz',SOURCE/'preprocessing.npz',SOURCE/'validation.npz',SOURCE/'test_inputs.npz',OUTPUTS/'h4_neural.py',OUTPUTS/'h4_latent_energy.py']})
    write(HERE/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),device='CPU',simulation='custom NumPy exact fermionic-excitation statevector + independent Pauli binomial sampling',threads=1))
    print('Prepared',circuit.nparams,'gates;',len(u),'distillation training states;',len(vu),'validation states; checks passed',flush=True)

def train():
    assert not (HERE/'frozen.json').exists()
    d=load(HERE/'distillation.npz');circuit=Circuit(int(d['reference']));m=AngleDecoder(circuit.nparams)
    x,y,vx,vy=d['u'],d['target'],d['vu'],d['validation_target'];wd=1e-8;history=[];best=[float('inf'),None,0];began=time.perf_counter()
    def lossgrad():
        angles,h=m.forward(x);states,cache=circuit.forward(angles,True);overlap=np.sum(states*y,axis=1);loss=np.mean(1-overlap**2)
        da=circuit.backward(angles,cache,-2*overlap[:,None]*y/len(y));gr,_=m.backward(x,h,da)
        for j in (0,2):loss+=.5*wd*np.sum(m.params[j]**2);gr[j]+=wd*m.params[j]
        return float(loss),gr
    def check(step,stage,loss):
        state=circuit.forward(m.forward(vx)[0]);fid=np.sum(state*vy,axis=1)**2;vl=float(np.mean(1-fid));history.append(dict(stage=stage,step=step,train_loss=loss,validation_infidelity=vl,worst_validation_fidelity=float(fid.min())))
        if vl<best[0]:best[:]=[vl,[a.copy() for a in m.params],step]
        if step%500==0:print(stage,step,'validation infidelity',f'{vl:.5g}','elapsed',round(time.perf_counter()-began,1),flush=True)
    loss,gr=lossgrad();maxerr=0
    for pi,idx in [(0,(0,0)),(1,(2,)),(2,(4,7)),(3,(10,))]:
        old=m.params[pi][idx];m.params[pi][idx]=old+1e-6;ep=lossgrad()[0];m.params[pi][idx]=old-1e-6;em=lossgrad()[0];m.params[pi][idx]=old;maxerr=max(maxerr,abs((ep-em)/2e-6-gr[pi][idx]))
    assert maxerr<1e-6
    moments=[np.zeros_like(a) for a in m.params];vars=[a.copy() for a in moments]
    for step in range(1,3001):
        loss,gr=lossgrad()
        for i,(p,g) in enumerate(zip(m.params,gr)):
            moments[i]=.9*moments[i]+.1*g;vars[i]=.999*vars[i]+.001*g*g;p-=.003*(moments[i]/(1-.9**step))/(np.sqrt(vars[i]/(1-.999**step))+1e-8)
        if step==1 or step%50==0:check(step,'Adam',loss)
    m.params=[a.copy() for a in best[1]];shapes=[a.shape for a in m.params];sizes=[a.size for a in m.params];cuts=np.cumsum([0]+sizes)
    def unpack(flat):m.params=[flat[cuts[i]:cuts[i+1]].reshape(shapes[i]).copy() for i in range(4)]
    def obj(flat):unpack(flat);loss,gr=lossgrad();return loss,np.concatenate([a.ravel() for a in gr])
    counter=[0]
    def callback(flat):
        counter[0]+=1
        if counter[0]%10==0:unpack(flat);check(counter[0],'L-BFGS',lossgrad()[0])
    result=minimize(obj,np.concatenate([a.ravel() for a in m.params]),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=1000,gtol=1e-9,ftol=1e-13,maxcor=20))
    unpack(result.x);check(counter[0],'L-BFGS',lossgrad()[0]);m.params=best[1];m.save(HERE/'angle_decoder.npz')
    csvwrite(HERE/'training_history.csv',history)
    fid=np.sum(circuit.forward(m.forward(vx)[0])*vy,axis=1)**2
    report=dict(training_seconds=time.perf_counter()-began,best_validation_infidelity=best[0],worst_validation_fidelity=float(fid.min()),decoder_gradient_error=maxerr,lbfgs_success=bool(result.success),lbfgs_message=str(result.message),selected_checkpoint='lowest validation distillation infidelity across both optimizer stages')
    write(HERE/'training_summary.json',report)
    hashes=json.loads((HERE/'source_hashes.json').read_text())
    for p in [HERE/'circuit.py',Path(__file__),HERE/'angle_decoder.npz',HERE/'distillation.npz',HERE/'design.json']:hashes[str(p.relative_to(OUTPUTS))]=digest(p)
    write(HERE/'frozen.json',dict(frozen_utc=timestamp(),hashes=hashes));print('Frozen circuit-angle decoder',report,flush=True)

def latent_obj(u,m,circuit,H):
    u=np.atleast_2d(u);angles,h=m.forward(u);v,cache=circuit.forward(angles,True);Hv=np.einsum('ij,bj->bi',H,v);E=float(np.sum(v*Hv));da=circuit.backward(angles,cache,2*Hv);_,du=m.backward(u,h,da);return E,du[0]

def predict():
    verify();assert not (HERE/'predictions.npz').exists();d,c,m=objects();model=ae();test=load(SOURCE/'test_inputs.npz');rows=[];states=[];params=[];traces=[]
    assert 'state' not in test and 'energy' not in test
    paulis=[]
    for i,a in enumerate(test['parameter']):
        H=test['H'][i];terms=hamiltonian_paulis(test['h1'][i],test['eri'][i],test['enuc'][i]);measurement=Measurements(terms);assert np.max(abs(measurement.dense()-H))<1e-9;paulis.append(terms)
        z0=np.array([np.interp(a,d['q'],d['codes'][:,j]) for j in range(2)]);u0=(z0-d['center'])/d['scale'];alpha0=m.forward(u0)[0][0]
        for method in ['circuit_initial','hybrid_latent_exact','warm_start_full_vqe','classical_latent_box','classical_latent_unbounded']:
            began=time.perf_counter();count=[0];trace=[]
            if method.startswith('classical'):
                def obj(u):
                    count[0]+=1;E,g=energy_gradient(model,d['center']+u*d['scale'],H);trace.append(E);return E,g*d['scale']
                start=u0;bounds=[(-2,2)]*2 if method.endswith('box') else None
            elif method=='warm_start_full_vqe':
                def obj(alpha):count[0]+=1;E,g=c.energy_grad(alpha,H);trace.append(E);return E,g
                start=alpha0;bounds=None
            else:
                def obj(u):count[0]+=1;E,g=latent_obj(u,m,c,H);trace.append(E);return E,g
                start=u0;bounds=[(-2,2)]*2
            if method=='circuit_initial':p=start;success=True;nit=0;message='training-code initializer';obj(p)
            else:
                result=minimize(obj,start,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=400 if method=='warm_start_full_vqe' else 200,gtol=1e-9,ftol=1e-12));p=result.x;success=bool(result.success);nit=int(result.nit);message=str(result.message)
            if method.startswith('classical'):state=model.decode(d['center']+p*d['scale'])[0]
            elif method=='warm_start_full_vqe':state=c.forward(p)[0]
            else:state=c.forward(m.forward(p)[0])[0]
            E=measurement.exact(state);assert abs(E-state@H@state)<1e-9 and abs(state@state-1)<1e-10
            if not method.startswith('classical'):
                if method=='warm_start_full_vqe':fidelity_to_ae=float('nan')
                else:fidelity_to_ae=float((state@model.decode(d['center']+p*d['scale'])[0])**2)
            else:fidelity_to_ae=1.
            rows.append(dict(method=method,test_index=i,spacing_A=float(a),region=str(test['region'][i]),energy_Ha=E,seconds=time.perf_counter()-began,objective_calls=count[0],iterations=nit,success=success,message=message,circuit_vs_ae_fidelity=fidelity_to_ae,pauli_terms=len(measurement.coeffs),at_box_boundary=bool(np.any(abs(p)>=1.99999)) if len(p)==2 and bounds else False))
            states.append(state);params.append(np.pad(p,(0,52-len(p)),constant_values=np.nan))
            for it,e in enumerate(trace):traces.append(dict(method=method,test_index=i,evaluation=it,energy_Ha=e))
        print('Predicted',i+1,'/',len(test['parameter']),'spacing',a,flush=True)
    np.savez_compressed(HERE/'predictions.npz',states=states,parameters=params);csvwrite(HERE/'inference.csv',rows);csvwrite(HERE/'exact_traces.csv',traces);write(HERE/'pauli_hamiltonians.json',paulis)
    write(HERE/'prediction_receipt.json',dict(saved_utc=timestamp(),states_hash=digest(HERE/'predictions.npz'),inference_hash=digest(HERE/'inference.csv')))

def shots():
    verify();assert not (HERE/'shot_predictions.npz').exists();d,c,m=objects();test=load(SOURCE/'test_inputs.npz');paulis=json.loads((HERE/'pauli_hamiltonians.json').read_text());rows=[];states=[];traces=[]
    for a in [1.4125,.95,2.4]:
        i=int(np.argmin(abs(test['parameter']-a)));assert abs(test['parameter'][i]-a)<1e-8
        measure=Measurements(paulis[i]);z0=np.array([np.interp(a,d['q'],d['codes'][:,j]) for j in range(2)]);u0=(z0-d['center'])/d['scale']
        for budget in [8192,131072]:
            for seed in [11,23,37]:
                began=time.perf_counter();rng=np.random.default_rng(seed+100*i+budget);u=u0.copy();tail=[]
                for k in range(200):
                    delta=rng.choice([-1,1],2);ck=.12/(k+1)**.101;ak=.04/(k+21)**.602
                    up=np.clip(u+ck*delta,-2,2);um=np.clip(u-ck*delta,-2,2)
                    ep,_=measure.sample(c.forward(m.forward(up)[0])[0],budget,rng);em,_=measure.sample(c.forward(m.forward(um)[0])[0],budget,rng)
                    g=(ep-em)/(2*ck)*delta;u=np.clip(u-ak*g,-2,2);tail.append(u.copy())
                    traces.append(dict(test_index=i,shots_per_term=budget,seed=seed,iteration=k+1,u0=u[0],u1=u[1],plus_estimate_Ha=ep,minus_estimate_Ha=em))
                u=np.mean(tail[-20:],axis=0);state=c.forward(m.forward(u)[0])[0];estimate,se=measure.sample(state,budget,rng)
                rows.append(dict(method='hybrid_latent_shots',test_index=i,spacing_A=a,region=str(test['region'][i]),shots_per_term=budget,seed=seed,iterations=200,energy_evaluations=401,pauli_terms=len(measure.coeffs),total_shots=401*budget*len(measure.coeffs),final_estimate_Ha=estimate,final_standard_error_Ha=se,seconds=time.perf_counter()-began));states.append(state)
                print('Shot search',a,budget,seed,'completed',flush=True)
    np.savez_compressed(HERE/'shot_predictions.npz',states=states);csvwrite(HERE/'shot_inference.csv',rows);csvwrite(HERE/'shot_traces.csv',traces)
    write(HERE/'shot_receipt.json',dict(saved_utc=timestamp(),states_hash=digest(HERE/'shot_predictions.npz'),inference_hash=digest(HERE/'shot_inference.csv')))

def score():
    verify();test=load(SOURCE/'test_inputs.npz');refs=load(SOURCE/'test_references.npz');pred=load(HERE/'predictions.npz');rows=csvread(HERE/'inference.csv')
    for row,state in zip(rows,pred['states']):
        i=int(row['test_index']);row.update(error_mHa=1000*abs(float(row['energy_Ha'])-refs['energy'][i]),fidelity=float((state@refs['state'][i])**2));assert float(row['energy_Ha'])>=refs['energy'][i]-1e-8
    csvwrite(HERE/'results.csv',rows);summaries=[]
    for method in sorted(set(r['method'] for r in rows)):
        for region in ['interpolation','compressed','stretched']:
            rs=[r for r in rows if r['method']==method and r['region']==region]
            summaries.append(dict(method=method,region=region,MAE_mHa=float(np.mean([r['error_mHa'] for r in rs])),max_error_mHa=max(r['error_mHa'] for r in rs),worst_fidelity=min(r['fidelity'] for r in rs),median_seconds=float(np.median([float(r['seconds']) for r in rs])),median_objective_calls=float(np.median([float(r['objective_calls']) for r in rs])),unsuccessful=sum(r['success']=='False' for r in rs),at_box_boundary=sum(r['at_box_boundary']=='True' for r in rs)))
    csvwrite(HERE/'summary.csv',summaries)
    shotrows=csvread(HERE/'shot_inference.csv');sp=load(HERE/'shot_predictions.npz')['states']
    for row,state in zip(shotrows,sp):
        i=int(row['test_index']);true=float(state@test['H'][i]@state);row.update(exact_final_energy_Ha=true,true_error_mHa=1000*abs(true-refs['energy'][i]),fidelity=float((state@refs['state'][i])**2),measured_signed_error_mHa=1000*(float(row['final_estimate_Ha'])-refs['energy'][i]))
    csvwrite(HERE/'shot_results.csv',shotrows)
    fig,ax=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    styles={'circuit_initial':('Initial circuit','gray'),'hybrid_latent_exact':('Hybrid latent','tab:blue'),'warm_start_full_vqe':('Full-angle warm VQE','tab:green'),'classical_latent_box':('Classical latent, box','tab:orange'),'classical_latent_unbounded':('Classical latent, unbounded','tab:red')}
    for a,region in zip(ax,['interpolation','compressed','stretched']):
        for method,(label,color) in styles.items():
            rs=sorted([r for r in rows if r['method']==method and r['region']==region],key=lambda r:float(r['spacing_A']))
            a.plot([float(r['spacing_A']) for r in rs],np.maximum([r['error_mHa'] for r in rs],1e-9),'.-',label=label,color=color)
        a.set(yscale='log',xlabel='H–H spacing (Å)',title=region);a.grid(alpha=.2)
    ax[0].set_ylabel('Exact state energy error (mHa)');ax[0].legend(fontsize=7);fig.savefig(HERE/'exact_results.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for a,spacing in zip(ax,[1.4125,.95,2.4]):
        rs=[r for r in shotrows if float(r['spacing_A'])==spacing]
        for j,b in enumerate([8192,131072]):a.scatter([j]*3,[r['true_error_mHa'] for r in rs if int(r['shots_per_term'])==b],label=str(b))
        idx=int(rs[0]['test_index'])
        for method,(label,color) in styles.items():
            if method in ['hybrid_latent_exact','circuit_initial']:
                r=next(r for r in rows if int(r['test_index'])==idx and r['method']==method);a.axhline(r['error_mHa'],label=label,color=color,ls='--')
        a.set(xticks=[0,1],xticklabels=['8,192','131,072'],xlabel='Shots per Pauli term / evaluation',title=f'a = {spacing:g} Å',yscale='log');a.grid(alpha=.2)
    ax[0].set_ylabel('True final state error (mHa)');ax[0].legend(fontsize=7);fig.savefig(HERE/'shot_results.png',dpi=180);plt.close(fig)
    hist=csvread(HERE/'training_history.csv');fig,ax=plt.subplots(figsize=(7,3.5),constrained_layout=True);ax.semilogy([i for i in range(len(hist))],[float(r['validation_infidelity']) for r in hist]);ax.set(xlabel='Validation checkpoint (Adam then L-BFGS)',ylabel='Mean circuit/AE infidelity');ax.grid(alpha=.2);fig.savefig(HERE/'distillation.png',dpi=180);plt.close(fig)
    training=json.loads((HERE/'training_summary.json').read_text());checks=json.loads((HERE/'checks.json').read_text());design=json.loads((HERE/'design.json').read_text())
    lines=['# Hybrid quantum–classical latent optimization: simulator pilot','',
    'This is a local ideal-circuit and finite-shot simulation, not hardware execution. We reuse the previously evaluated H4-chain benchmark and one frozen AE (r=2, seed=11). No test FCI coefficients are inputs to circuit fitting, initialization, exact optimization, or finite-shot optimization. References are read only for scoring; this is not a new untouched test set.','',
    '## 1. Implemented circuit and learned bridge','',
    'Eight Jordan–Wigner occupation qubits represent H4/STO-3G (4e,4o); alpha orbitals are qubits 0–3 and beta orbitals 4–7. Fixed Nalpha=Nbeta=2 gives 36 simulated amplitudes. This sector simulation is exactly equivalent to the eight-qubit circuit and is NOT a six-qubit compression. Every gate is exp[theta(T−T†)], a fermionic single/double excitation with anticommutation signs. Two fixed layers have 8 singles and 18 doubles each: 52 independently parameterized excitation gates. Electron number and Ms are conserved, not necessarily total S². Native one/two-qubit gate decomposition, device connectivity, gate noise and readout noise are not modeled.','',
    f'The input computational determinant is {design["reference_bits"]} (q7…q0), chosen using training-state weights. It is not a Hartree–Fock reference. The learned map is 2–32–52 (tanh/linear), trained end-to-end through the circuit with fidelity loss to the frozen AE decoder, plus 1e-8 L2 weight regularization. This learns circuit angles rather than preparing the original coefficient vector directly.','',
    'The 28 training encodings are augmented by 128 synthetic latent points drawn uniformly in a normalized [-2,2]^2 box; their target states come from the existing AE, not extra FCI. The nine molecular validation encodings plus 64 independent latent samples select checkpoints. Normalized latent axes use midpoint and half-range of training codes only. Adam: 3,000 steps, full batch, lr=.003, betas .9/.999, eps=1e-8; then up to 1,000 L-BFGS steps. The lowest validation infidelity checkpoint across stages is frozen.','',
    f'Distillation took {training["training_seconds"]:.2f} s. Selected validation mean infidelity = {training["best_validation_infidelity"]:.6g}; worst validation fidelity = {training["worst_validation_fidelity"]:.8f}. This measures circuit imitation of the AE, not accuracy against FCI.','',
    '![Distillation](distillation.png)','',
    '## 2. Exact-energy online experiment','',
    'All 22 test geometries are predicted: eight interpolation, five compressed, nine stretched. The exact-energy hybrid varies only two normalized latent coordinates within [-2,2]^2, keeping the learned circuit decoder frozen. Initial codes interpolate training encodings, with endpoints outside the training interval. The full-angle comparator starts from the SAME initial circuit and releases its 52 angles. Two classical AE solvers use the same initial code, one with the same box and one unbounded. Exact simulator gradients use reverse propagation; these are not hardware-gradient measurement costs. Energies are cross-checked against the physical Jordan–Wigner Pauli Hamiltonian.','',
    '| Method | Region | MAE (mHa) | Worst fidelity | Median objective calls | Failed terminations |','|---|---|---:|---:|---:|---:|']
    for r in summaries:lines.append(f'| {r["method"]} | {r["region"]} | {r["MAE_mHa"]:.6g} | {r["worst_fidelity"]:.8f} | {r["median_objective_calls"]:g} | {r["unsuccessful"]} |')
    lines+=['','![Exact results](exact_results.png)','','Online circuit-vs-AE fidelity at the final latent coordinates is saved in results.csv. It separates circuit imitation error from the original AE approximation, but small fidelity error can still affect energy. Bound hits and failed optimizer terminations are retained. The unrestricted circuit comparator can leave the distilled manifold, so a lower final error does not establish efficient latent optimization.','',
    '## 3. Finite-shot hybrid search','',
    'Three fixed test spacings (1.4125, 0.95 and 2.4 Å) are run with three sampling seeds at two shot budgets. Each nonidentity Pauli term is measured independently, without grouping: binomial ±1 outcomes sampled from its exact Born probabilities. The identity/nuclear constant is exact. This models measurement sampling only. SPSA uses 200 iterations, two energy measurements per iteration, a_k=.04/(k+21)^.602, c_k=.12/(k+1)^.101 and box clipping. The last 20 iterates are averaged; the final state is independently measured. Exact energies and FCI never choose updates or the final iterate.','',
    '| Spacing (Å) | Shots/term | Median true error (mHa) | Range (mHa) | Median final SE (mHa) | Total shots/run |','|---:|---:|---:|---|---:|---:|']
    for a in [1.4125,.95,2.4]:
        for b in [8192,131072]:
            rs=[r for r in shotrows if float(r['spacing_A'])==a and int(r['shots_per_term'])==b];errs=[r['true_error_mHa'] for r in rs]
            lines.append(f'| {a} | {b} | {np.median(errs):.6g} | {min(errs):.6g}–{max(errs):.6g} | {1000*np.median([float(r["final_standard_error_Ha"]) for r in rs]):.4g} | {rs[0]["total_shots"]} |')
    lines+=['','![Shot results](shot_results.png)','','True final errors are evaluated AFTER search in the simulator; they are not measurement estimates accessible to the optimizer. Measured estimates and their theoretical standard errors are also saved, and may fluctuate below the FCI energy. The physical-state energy remains variational. Large shot totals are counted analytically; binomial draws simulate many shots efficiently on a CPU, so simulation runtime is not hardware runtime.','',
    '## 4. Interpretation and limitations','',
    'This first experiment tests a learned circuit manifold and noisy energy feedback, rather than just renaming classical coefficient optimization. Its accuracy depends on the original AE, circuit expressiveness, distillation fidelity, the latent search box and optimization. It does not establish quantum advantage or improvement over optimally initialized conventional VQE. There is one AE/circuit training seed; the three shot seeds assess sampling variability only. The shot study uses a different optimizer from the exact-gradient study, so differences combine noise and optimizer effects.','',
    'A circuit can imitate the AE imperfectly yet attain a lower energy than the AE at some geometries because the two learned manifolds differ. Conversely, good offline imitation need not preserve tiny online energy errors. Compare the bounded classical control before attributing differences solely to the quantum circuit. Increasing shots cannot correct a deficient manifold or poor SPSA convergence.','',
    '## 5. Verification and manual checks','',
    f'Gate exponentials, full 256-amplitude embedding, excitation gradients, decoder gradients, sector conservation and the shot sampler are checked. Maximum angle-gradient discrepancy: {checks["angle_gradient_error"]:.3e}; Hamiltonian-vs-Pauli discrepancy: {checks["pauli_vs_saved_H_error"]:.3e}. See checks.json and audit.json.','',
    '1. Inspect design.json for the gate order, seeds, exact search and shot schedules. circuit_spec.json lists the elementary fermionic excitation operators.','2. Compare training_summary.json and distillation.png to see the offline imitation limit.','3. Compare exact_results.png with results.csv, especially box-boundary hits and circuit_vs_ae_fidelity.','4. Compare measured and exact final energy in shot_results.csv; do not treat the sampled energy as an exact variational bound.','5. Re-run audit using the command below; all source/model hashes and saved metrics are checked.','',
    '```bash','bash outputs/hybrid_latent_v1/run.sh audit','```','',
    'Full regeneration requires a fresh version directory because prepare/train/predict/shot stages have guards. score regenerates tables and figures from frozen predictions.','',
    'Fermionic excitation gates are standard circuit building blocks; this implementation uses exact exponentials rather than native gate compilation. Background: [Yordanov et al., Efficient quantum circuits for quantum computational chemistry](https://doi.org/10.1103/PhysRevA.102.062612).']
    (HERE/'REPORT.md').write_text('\n'.join(lines));write(HERE/'scoring_receipt.json',dict(scored_utc=timestamp(),reference_source=str(SOURCE/'test_references.npz')))
    print('Scored exact and finite-shot predictions',flush=True)

def audit():
    verify();test=load(SOURCE/'test_inputs.npz');refs=load(SOURCE/'test_references.npz');pred=load(HERE/'predictions.npz');rows=csvread(HERE/'results.csv');receipt=json.loads((HERE/'prediction_receipt.json').read_text());assert digest(HERE/'predictions.npz')==receipt['states_hash'];assert digest(HERE/'inference.csv')==receipt['inference_hash']
    d,c,m=objects();maxerr=0
    for r,state,p in zip(rows,pred['states'],pred['parameters']):
        i=int(r['test_index']);assert abs(state@state-1)<1e-10;energy=float(state@test['H'][i]@state);maxerr=max(maxerr,abs(energy-float(r['energy_Ha'])));assert abs(1000*abs(energy-refs['energy'][i])-float(r['error_mHa']))<1e-6
        if r['method'] in ['circuit_initial','hybrid_latent_exact']:assert np.max(abs(c.forward(m.forward(p[:2])[0])[0]-state))<1e-10
        if r['method']=='warm_start_full_vqe':assert np.max(abs(c.forward(p)[0]-state))<1e-10
    sr=json.loads((HERE/'shot_receipt.json').read_text());assert digest(HERE/'shot_predictions.npz')==sr['states_hash'];assert digest(HERE/'shot_inference.csv')==sr['inference_hash'];shotrows=csvread(HERE/'shot_results.csv');ss=load(HERE/'shot_predictions.npz')['states']
    for r,state in zip(shotrows,ss):
        i=int(r['test_index']);assert abs(state@state-1)<1e-10;E=state@test['H'][i]@state;assert abs(E-float(r['exact_final_energy_Ha']))<1e-10;assert int(r['total_shots'])==int(r['shots_per_term'])*int(r['pauli_terms'])*401
    report=dict(status='passed',exact_predictions=len(rows),finite_shot_predictions=len(ss),max_energy_recomputation_error=maxerr,frozen_hashes=True,shot_budgets_recomputed=True,circuit_states_reproduced=True);write(HERE/'audit.json',report);print(report,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','predict','shots','score','audit','all']);args=parser.parse_args()
    for stage in (['prepare','train','predict','shots','score','audit'] if args.stage=='all' else [args.stage]):
        globals()[stage]()
        if stage=='prepare':write(HERE/'circuit_spec.json',Circuit(int(load(HERE/'distillation.npz')['reference'])).spec)
