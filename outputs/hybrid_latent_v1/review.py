"""Reporting corrections and post-scoring diagnostic, without changing frozen runs.
Replays saved finite-shot runs and uses their identical SPSA directions for a
noiseless-energy control. This is labeled post-scoring, not a tuned replacement.
"""
from pathlib import Path
import numpy as np
import json,zipfile
import run as r
from circuit import Measurements

def main():
    r.verify();d,c,m=r.objects();test=r.load(r.SOURCE/'test_inputs.npz');refs=r.load(r.SOURCE/'test_references.npz')
    W,b,V,bias=m.params
    def angles(u):
        h=np.tanh(np.einsum('bi,ij->bj',np.atleast_2d(u),W,optimize=False)+b)
        return np.einsum('bi,ij->bj',h,V,optimize=False)+bias
    # Recompute every saved quantum state/energy with BLAS-free contractions.
    pred=r.load(r.HERE/'predictions.npz');logs=r.csvread(r.HERE/'inference.csv');err=0.;stateerr=0.
    for row,state,param in zip(logs,pred['states'],pred['parameters']):
        i=int(row['test_index']);energy=float(np.einsum('i,ij,j->',state,test['H'][i],state,optimize=False));assert np.isfinite(energy);err=max(err,abs(energy-float(row['energy_Ha'])))
        if row['method'] in ['circuit_initial','hybrid_latent_exact']:
            alternative=c.forward(angles(param[:2]))[0];stateerr=max(stateerr,float(np.max(abs(state-alternative))))
    assert err<1e-9 and stateerr<1e-10
    cases=r.csvread(r.HERE/'shot_inference.csv');savedtraces=r.csvread(r.HERE/'shot_traces.csv');terms=json.loads((r.HERE/'pauli_hamiltonians.json').read_text());out=[];states=[];maxreplay=0.
    for case in cases:
        i=int(case['test_index']);budget=int(case['shots_per_term']);seed=int(case['seed']);a=float(case['spacing_A']);H=test['H'][i];measure=Measurements(terms[i])
        z0=np.array([np.interp(a,d['q'],d['codes'][:,j]) for j in range(2)]);u=(z0-d['center'])/d['scale'];un=u.copy();rng=np.random.default_rng(seed+100*i+budget);tail=[]
        traces=[x for x in savedtraces if int(x['test_index'])==i and int(x['shots_per_term'])==budget and int(x['seed'])==seed]
        for k,tr in enumerate(traces):
            delta=rng.choice([-1,1],2);ck=.12/(k+1)**.101;ak=.04/(k+21)**.602
            # Reproduce the sampler RNG consumption exactly; use the original map.
            plus=c.forward(m.forward(np.clip(u+ck*delta,-2,2))[0])[0];minus=c.forward(m.forward(np.clip(u-ck*delta,-2,2))[0])[0]
            ep,_=measure.sample(plus,budget,rng);em,_=measure.sample(minus,budget,rng)
            maxreplay=max(maxreplay,abs(ep-float(tr['plus_estimate_Ha'])),abs(em-float(tr['minus_estimate_Ha'])))
            u=np.clip(u-ak*(ep-em)/(2*ck)*delta,-2,2)
            assert max(abs(u-np.array([float(tr['u0']),float(tr['u1'])])))<1e-10
            pn=c.forward(angles(np.clip(un+ck*delta,-2,2)))[0];mn=c.forward(angles(np.clip(un-ck*delta,-2,2)))[0]
            epn=np.einsum('i,ij,j->',pn,H,pn,optimize=False);emn=np.einsum('i,ij,j->',mn,H,mn,optimize=False)
            un=np.clip(un-ak*(epn-emn)/(2*ck)*delta,-2,2);tail.append(un.copy())
        state=c.forward(angles(np.mean(tail[-20:],axis=0)))[0];energy=float(np.einsum('i,ij,j->',state,H,state,optimize=False));states.append(state)
        out.append(dict(test_index=i,spacing_A=a,paired_shots_per_term=budget,seed=seed,exact_final_energy_Ha=energy,true_error_mHa=1000*abs(energy-refs['energy'][i]),fidelity=float(np.einsum('i,i->',state,refs['state'][i])**2)))
    assert maxreplay<1e-10
    r.csvwrite(r.HERE/'noiseless_spsa_control.csv',out);np.savez_compressed(r.HERE/'noiseless_spsa_states.npz',states=states)
    checks=dict(status='passed',BLAS_free_energy_error=err,BLAS_free_decoder_state_error=stateerr,shot_trace_replay_max_error=maxreplay,actual_distillation_training=len(d['u']),actual_distillation_validation=len(d['vu']),note='Original NumPy/BLAS matmul operations emitted floating-point RuntimeWarnings despite finite, consistent outputs. Independent einsum recomputation verifies outputs without relying on those matmul operations.')
    r.write(r.HERE/'additional_checks.json',checks)
    report=(r.HERE/'REPORT.md').read_text().replace('The nine molecular validation encodings plus 64','The five molecular validation encodings plus 64')
    report=report.replace('The shot study uses a different optimizer from the exact-gradient study, so differences combine noise and optimizer effects.','The original shot study uses a different optimizer from the exact-gradient study. A post-scoring, matched-direction noiseless SPSA control below separates sampling effects from this fixed optimizer schedule; no trained model or original result was changed.')
    report+='\n\n## 6. Post-scoring optimizer control and reporting corrections\n\n'
    report+='The fixed-budget SPSA run was repeated with exact energies and exactly the same perturbation directions as each saved noisy run. Shot traces were independently replayed to verify the pairing. This is a diagnostic added after inspecting outcomes, not test-based retuning or replacement of the original shot results.\n\n'
    report+='| Spacing (Å) | Paired shot budget | Noiseless SPSA median error (mHa) | Noisy SPSA median error (mHa) |\n|---:|---:|---:|---:|\n'
    measured=r.csvread(r.HERE/'shot_results.csv')
    for a in [1.4125,.95,2.4]:
        for budget in [8192,131072]:
            clean=[x['true_error_mHa'] for x in out if x['spacing_A']==a and x['paired_shots_per_term']==budget]
            noisy=[float(x['true_error_mHa']) for x in measured if float(x['spacing_A'])==a and int(x['shots_per_term'])==budget]
            report+=f'| {a} | {budget} | {np.median(clean):.6g} | {np.median(noisy):.6g} |\n'
    report+='\nThe noiseless SPSA control also remains close to the initial state on exterior geometries. The main limitation of this finite-shot pilot is therefore the conservative, uncalibrated SPSA schedule under a fixed 200-iteration budget, not demonstrated measurement-noise dominance. More shots alone did not materially improve the true final state. A separately versioned experiment should calibrate the schedule using validation geometries, compare matched optimizer budgets, and consider measurement grouping. These are proposed improvements, not completed results.\n\n'
    report+='The correct molecular validation count is **five**, hence 69 circuit-distillation validation states (5 + 64 synthetic). The frozen design prose mistakenly says nine; the actual saved arrays and computation always used five. The original benchmark still has 28 training / 5 validation / 22 test geometries. The distillation L-BFGS stage reached its 1,000-iteration budget (not convergence); its validation-selected checkpoint is retained. Two full-angle online solves reached their iteration limits; their results remain in the summaries.\n\n'
    report+='The installed NumPy/BLAS path emitted divide/overflow/invalid matmul warnings despite finite outputs. Independent BLAS-free einsum checks reproduce all saved exact energies and learned-map circuit states to numerical precision, and the finite-shot trajectories replay exactly; see additional_checks.json. No warning was used to discard or replace a result.\n\n'
    report+='For full review regeneration, run `bash outputs/hybrid_latent_v1/run.sh score`, followed by `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=work/matplotlib PYTHONPYCACHEPREFIX=work/pycache work/phase1_venv/bin/python outputs/hybrid_latent_v1/review.py`. The latter restores these reporting corrections and the diagnostic.\n'
    (r.HERE/'REPORT.md').write_text(report)
    print(checks)
    print('Matched noiseless SPSA control:')
    for a in [1.4125,.95,2.4]:print(a,np.median([x['true_error_mHa'] for x in out if x['spacing_A']==a]))
if __name__=='__main__':main()
