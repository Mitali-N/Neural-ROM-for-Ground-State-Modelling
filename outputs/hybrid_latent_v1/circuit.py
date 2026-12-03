"""Exact simulator for spin-preserving fermionic-excitation circuits on 8 qubits.

Sector arrays are an exact simulation shortcut, not a six-qubit encoding.
U(theta)=exp[theta(T-T^dagger)]; gate angles use this convention.
"""
import itertools
import numpy as np
from scipy.linalg import expm

STRINGS=sorted(sum(1<<i for i in c) for c in itertools.combinations(range(4),2))
BASIS=np.array([a|(b<<4) for a in STRINGS for b in STRINGS])
ADDRESS={int(b):i for i,b in enumerate(BASIS)}

def apply(bits,ops):
    sign=1
    for kind,q in ops:
        occupied=(bits>>q)&1
        if (kind=='a' and not occupied) or (kind=='c' and occupied):return None
        sign*=(-1)**(bin(bits&((1<<q)-1)).count("1"));bits^=1<<q
    return bits,sign

def gates(layers=2):
    # Occupied/virtual labels define the excitation list, not an assumed HF basis.
    occupied=[0,1,4,5];virtual=[2,3,6,7];spec=[]
    for i in occupied:
        for a in virtual:
            if i//4==a//4:spec.append((('a',i),('c',a)))
    for i,j in itertools.combinations(occupied,2):
        for a,b in itertools.combinations(virtual,2):
            if sum(q//4 for q in (i,j))==sum(q//4 for q in (a,b)):
                spec.append((('a',i),('a',j),('c',b),('c',a)))
    result=[]
    for ops in spec*layers:
        pairs=[]
        for col,b in enumerate(BASIS):
            r=apply(int(b),ops)
            if r is not None:pairs.append((col,ADDRESS[r[0]],r[1]))
        ii,jj,ss=np.array(pairs).T
        assert len(set(ii)|set(jj))==2*len(ii)
        result.append((ii,jj,ss))
    return result,spec*layers

class Circuit:
    def __init__(self,reference, layers=2):
        self.gates,self.spec=gates(layers);self.reference=int(reference);self.nparams=len(self.gates)
    def forward(self,angles,cache=False):
        angles=np.atleast_2d(angles);v=np.zeros((len(angles),36));v[:,self.reference]=1
        states=[v.copy()] if cache else None
        for k,(i,j,s) in enumerate(self.gates):
            c=np.cos(angles[:,k,None]);t=np.sin(angles[:,k,None])*s
            vi=v[:,i].copy();vj=v[:,j].copy();v[:,i]=c*vi-t*vj;v[:,j]=t*vi+c*vj
            if cache:states.append(v.copy())
        return (v,states) if cache else v
    def backward(self,angles,states,adjoint):
        angles=np.atleast_2d(angles);v=adjoint.copy();gr=np.empty_like(angles)
        for k in reversed(range(self.nparams)):
            i,j,s=self.gates[k];out=states[k+1]
            gr[:,k]=np.sum(-v[:,i]*out[:,j]*s+v[:,j]*out[:,i]*s,axis=1)
            c=np.cos(angles[:,k,None]);t=np.sin(angles[:,k,None])*s
            vi=v[:,i].copy();vj=v[:,j].copy();v[:,i]=c*vi+t*vj;v[:,j]=-t*vi+c*vj
        return gr
    def energy_grad(self,angles,H):
        angles=np.atleast_2d(angles);v,states=self.forward(angles,True);Hv=np.einsum('ij,bj->bi',H,v)
        return float(np.sum(v*Hv)),self.backward(angles,states,2*Hv)[0]

class AngleDecoder:
    def __init__(self,p,seed=71):
        rng=np.random.default_rng(seed)
        self.params=[rng.normal(0,.35,(2,32)),np.zeros(32),rng.normal(0,.03,(32,p)),rng.normal(0,.05,p)]
    def forward(self,u):
        u=np.atleast_2d(u);W,b,V,c=self.params;h=np.tanh(u@W+b);return h@V+c,h
    def backward(self,u,h,da):
        W,b,V,c=self.params;dh=(da@V.T)*(1-h*h)
        return [u.T@dh,dh.sum(0),h.T@da,da.sum(0)],dh@W.T
    def save(self,path,**extra):np.savez_compressed(path,**{f'p{i}':p for i,p in enumerate(self.params)},**extra)
    @classmethod
    def load(cls,path):
        d=np.load(path);m=cls(d['p3'].size);m.params=[d[f'p{i}'].copy() for i in range(4)];return m

# Jordan-Wigner Pauli algebra. String order is q0,...,q7 (little-endian bits).
MUL={('X','Y'):('Z',1j),('Y','X'):('Z',-1j),('Y','Z'):('X',1j),('Z','Y'):('X',-1j),('Z','X'):('Y',1j),('X','Z'):('Y',-1j)}
def pmul(a,b):
    d={}
    for p,c in a.items():
        for q,v in b.items():
            chars=[];phase=1
            for x,y in zip(p,q):
                if x=='I':chars.append(y)
                elif y=='I':chars.append(x)
                elif x==y:chars.append('I')
                else:z,f=MUL[x,y];chars.append(z);phase*=f
            k=''.join(chars);d[k]=d.get(k,0)+c*v*phase
    return d

def ladder(q,dagger):
    a=['I']*8;a[:q]=['Z']*q;a[q]='X';b=a.copy();b[q]='Y'
    return {''.join(a):.5,''.join(b):-.5j if dagger else .5j}

def hamiltonian_paulis(h1,eri,enuc):
    terms={'I'*8:complex(enuc)}
    def add(coef,ops):
        if abs(coef)<1e-13:return
        d={'I'*8:1}
        for q,dag in ops:d=pmul(d,ladder(q,dag))
        for p,c in d.items():terms[p]=terms.get(p,0)+coef*c
    for p,q in itertools.product(range(4),repeat=2):
        for spin in (0,4):add(h1[p,q],[(p+spin,True),(q+spin,False)])
    for p,q,r,s in itertools.product(range(4),repeat=4):
        for a,b in itertools.product((0,4),repeat=2):
            add(.5*eri[p,q,r,s],[(p+a,True),(r+b,True),(s+b,False),(q+a,False)])
    assert max(abs(c.imag) for c in terms.values())<1e-10
    return {p:float(c.real) for p,c in sorted(terms.items()) if abs(c.real)>1e-12}

class Measurements:
    def __init__(self,terms):
        self.offset=terms.get('I'*8,0);self.labels=[p for p in terms if p!='I'*8];self.coeffs=np.array([terms[p] for p in self.labels]);self.matrices=[]
        for p in self.labels:
            x=sum(1<<i for i,c in enumerate(p) if c in 'XY');z=sum(1<<i for i,c in enumerate(p) if c in 'ZY');ny=p.count('Y')
            mat=np.zeros((36,36),complex)
            for k,b in enumerate(BASIS):
                out=int(b)^x
                if out in ADDRESS:mat[ADDRESS[out],k]=(1j**ny)*(-1)**(bin(int(b)&z).count("1"))
            assert np.max(abs(mat.imag))<1e-12
            self.matrices.append(mat.real)
        self.matrices=np.array(self.matrices)
    def means(self,state):return np.clip(np.einsum('i,tij,j->t',state,self.matrices,state),-1,1)
    def exact(self,state):return float(self.offset+self.coeffs@self.means(state))
    def sample(self,state,shots,rng):
        means=self.means(state);out=2*rng.binomial(shots,(1+means)/2)/shots-1
        return float(self.offset+self.coeffs@out),float(np.sqrt(np.sum(self.coeffs**2*(1-means**2))/shots))
    def dense(self):return self.offset*np.eye(36)+np.einsum('t,tij->ij',self.coeffs,self.matrices)
