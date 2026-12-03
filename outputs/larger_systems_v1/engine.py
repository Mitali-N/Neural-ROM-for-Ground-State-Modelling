"""Labeled Lowdin-AO Hamiltonians for all-electron STO-3G scaling benchmarks."""
from __future__ import annotations
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from pyscf import gto, fci

OUTPUTS=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(OUTPUTS))
from h4_neural import StateNetwork,train_model

SYSTEMS={"h4_chain":dict(electrons=4,orbitals=4,dimension=36),
         "h6_chain":dict(electrons=6,orbitals=6,dimension=400),
         "water":dict(electrons=10,orbitals=7,dimension=441)}

def atoms(system,a):
    if system in ("h4_chain","h6_chain"):
        n=SYSTEMS[system]["electrons"]
        return [(f"H{i+1}",(0.,0.,(i-(n-1)/2)*a)) for i in range(n)]
    if system=="water":
        theta=math.radians(104.5)/2
        return [("O",(0.,0.,0.)),("H1",(a*math.sin(theta),0.,a*math.cos(theta))),
                ("H2",(-a*math.sin(theta),0.,a*math.cos(theta)))]
    raise ValueError(system)

def inputs(system,a):
    began=time.perf_counter();spec=SYSTEMS[system]
    mol=gto.M(atom=atoms(system,a),unit="Angstrom",basis="sto-3g",charge=0,spin=0,symmetry=False,verbose=0)
    n=mol.nao_nr();ne=(spec["electrons"]//2,)*2
    assert n==spec["orbitals"] and mol.nelectron==spec["electrons"]
    S=mol.intor("int1e_ovlp");ev,U=np.linalg.eigh(S);assert ev.min()>1e-8
    X=np.einsum("ik,jk,k->ij",U,U,ev**-.5)
    assert np.max(abs(np.einsum("pi,pq,qj->ij",X,S,X)-np.eye(n)))<1e-10
    h1=np.einsum("pi,pq,qj->ij",X,mol.intor("int1e_kin")+mol.intor("int1e_nuc"),X)
    eri=mol.intor("int2e")
    # Sequential AO transformations avoid an O(n^8) all-at-once einsum.
    for pattern in ("pi,pqrs->iqrs","qj,iqrs->ijrs","rk,ijrs->ijks","sl,ijks->ijkl"):
        eri=np.einsum(pattern,X,eri,optimize=False)
    enuc=float(mol.energy_nuc());dim=math.comb(n,ne[0])*math.comb(n,ne[1])
    assert dim==spec["dimension"] and dim<=500
    # Full determinant Hamiltonian assembled by PySCF's Slater-Condon routine.
    # This constructs H only; it does not compute eigenstates or energies.
    addr,sub=fci.direct_spin1.pspace(h1,eri,n,ne,np=dim)
    assert len(addr)==dim and len(set(addr))==dim
    H=np.zeros((dim,dim));H[np.ix_(addr,addr)]=sub;H+=enuc*np.eye(dim)
    assert np.max(abs(H-H.T))<1e-10
    return dict(parameter=float(a),H=H,h1=h1,eri=eri,enuc=enuc,norb=n,nalpha=ne[0],nbeta=ne[1],
                overlap_min=float(ev.min()),xyz=np.array([v for _,v in atoms(system,a)]),
                ao_labels=np.array(mol.ao_labels()),hamiltonian_seconds=time.perf_counter()-began)

def reference(item):
    began=time.perf_counter();n=int(item["norb"]);ne=(int(item["nalpha"]),int(item["nbeta"]))
    solver=fci.direct_spin1.FCI();solver.nroots=2;solver.conv_tol=1e-11
    # At <=500 determinants, full-space diagonalization is cheap and avoids
    # Davidson stagnation in very small residuals. This is an explicit pilot
    # decision, not a relaxation of the eigenstate verification tolerance.
    solver.pspace_size=item["H"].shape[0];solver.davidson_only=False
    energies,states=solver.kernel(item["h1"],item["eri"],n,ne,ecore=float(item["enuc"]))
    assert np.all(solver.converged),"FCI did not converge"
    psi=np.asarray(states[0]).reshape(-1)
    values,vectors=eigh(item["H"],subset_by_index=[0,3])
    assert np.max(abs(values[:2]-energies))<1e-8
    residual=float(np.linalg.norm(np.einsum("ij,j->i",item["H"],psi)-energies[0]*psi))
    assert residual<1e-8 and abs(np.linalg.norm(psi)-1)<1e-9, f"FCI residual {residual:.3e}, norb={n}"
    occ=np.linalg.eigvalsh(solver.make_rdm1(states[0],n,ne))[::-1]
    assert abs(occ.sum()-sum(ne))<1e-8
    ground=vectors[:,values-values[0]<1e-8]
    assert values[-1]-values[0]>1e-8,"Increase low-energy subspace diagnostic roots"
    projector=np.einsum("ik,jk->ij",ground,ground)
    return dict(state=psi,energy=float(energies[0]),gap=float(energies[1]-energies[0]),
                s2=float(solver.spin_square(states[0],n,ne)[0]),residual=residual,
                natural_occupations=occ,fractional_occupation_index=float(np.sum(occ*(2-occ))),
                ground_projector=projector,ground_multiplicity=ground.shape[1],fci_seconds=time.perf_counter()-began)

def pilot(system):
    a=1.5 if system!="water" else 1.
    item=inputs(system,a);ref=reference(item);n=int(item["norb"]);ne=(int(item["nalpha"]),int(item["nbeta"]))
    rng=np.random.default_rng(104);trial=rng.normal(size=len(ref["state"]));trial/=np.linalg.norm(trial)
    h2=fci.direct_spin1.absorb_h1e(item["h1"],item["eri"],n,ne,.5)
    applied=fci.direct_spin1.contract_2e(h2,trial.reshape(math.comb(n,ne[0]),-1),n,ne).reshape(-1)+item["enuc"]*trial
    difference=float(np.max(abs(applied-np.einsum("ij,j->i",item["H"],trial))))
    assert difference<1e-9
    if system=="h4_chain":
        from phase2_step6_energy_check import build_explicit_hamiltonian
        explicit,_,_=build_explicit_hamiltonian(item["h1"],item["eri"],ne[0],ne[1],item["enuc"])
        assert np.max(abs(explicit-item["H"]))<1e-9
    ts=np.tile(ref["state"],(28,1));model=StateNetwork([len(trial),32,2,32,len(trial)],["tanh","linear","tanh","linear"],11)
    timing=train_model(model,ts,ts,ts[:5],ts[:5],steps=100,learning_rate=.003,weight_decay=1e-7,validation_every=50,patience_checks=30)
    return dict(system=system,**SYSTEMS[system],parameter=a,hamiltonian_seconds=item["hamiltonian_seconds"],
                fci_seconds=ref["fci_seconds"],FCI_energy_Ha=ref["energy"],gap_mHa=1000*ref["gap"],s2=ref["s2"],
                eigenstate_residual=ref["residual"],matrix_vs_contraction_error=difference,
                dense_matrix_MiB=item["H"].nbytes/2**20,training_100_updates_seconds=timing["elapsed_seconds"],
                estimated_10000_updates_seconds=100*timing["elapsed_seconds"],status="passed")
