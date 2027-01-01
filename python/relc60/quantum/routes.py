"""The photoionization routes on a simulated register, each compared with the exact continuum.
1   VQE orbital, exact continuum waves
2a  time evolution of r|orbital>, Fourier transform (Trotter steps of 0.2 a.u.)
2b  the same signal, first few hundred steps, Krylov subspace diagonalisation
2c  variational linear response (response2c.py)
3   quantum equation of motion for the atom coupled to the C60 plasmon"""
import math
import numpy as np
from scipy.linalg import eig
from ..response import *
from .register import *
from .vqa import *
from . import response2c
from .levels import Problem, potentials

def shell_index(o, name): return [i for i,a in enumerate(o.sh) if a['name']==name][0]
def exact(o, name, omega, G=None, F=None, k2=None):
    """LDA cross section (Mb) of a shell with exact continuum waves; G, F replace its orbital; k2 picks one channel"""
    i=shell_index(o,name); a=o.sh[i]; G0,F0,_=o.orb[i]; G=G0 if G is None else G; F=F0 if F is None else F; m=min(o.gr.n,len(G)); w=(o.gr.w*o.gr.r)[:m]; s=np.zeros(len(omega))
    for k in ([k2] if k2 else partners(a['k'])):
        for j,om in enumerate(omega):
            if a['E']+om>2e-3:
                g,f=continuum(o.gr,o.U[i],k,a['E']+om,o.c); s[j]+=MB*prefac(a,k)*om*np.sum(w*(g[:m]*G[:m]+f[:m]*F[:m]))**2
    return s
def route1(o, name, omega, n=4, block=False, shift=3., state_vector=None):
    """cross section from the lowest register state: the noiseless VQE state, or a given one"""
    i=shell_index(o,name); p=Problem(o,o.sh[i]['k'],n,block,shift)
    x=levels(p.H,n,{4:5,5:9}[n],1)[1][0] if state_vector is None else state_vector
    return exact(o,name,omega,*p.orbital(x)),p,x
def channel(o, name, k2, n=6, Rbox=60.):
    """register for one dipole channel: Hamiltonian, Trotter step, start vector r|orbital>, prefactor"""
    i=shell_index(o,name); a=o.sh[i]; D=Register(o.gr,o.VL,k2,n,Rbox,o.c,54.); D.ham(o.U[i]); return D,D.vec(o.orb[i][0],o.orb[i][1]),a
def signal(D, b, steps, dt=.2, every=2):
    """<b|S^(m*every)|b>/<b|b> for m = 0..steps-1: what Hadamard tests measure"""
    x=(b/np.linalg.norm(b))[None]; ph,A,B=correl(D.step(dt),x,x,0); return series(ph,A,B,np.arange(steps)*every)[:,0,0]
def route2a(o, name, k2, omega, n=6, Rbox=60., T=2400., tau=.4, shots_per_point=None, seed=0):
    D,b,a=channel(o,name,k2,n,Rbox); C=signal(D,b,int(T/tau)+1); thr,fl=2e-6,1e-7
    if shots_per_point: C=shots(C,int(shots_per_point),np.random.default_rng(seed)); thr,fl=1e-3,3/np.sqrt(shots_per_point*len(C))
    e,w=fourier_lines(C,tau,thr,floor=fl); return sigma_lines(e,w,b@b,a['E'],prefac(a,k2),omega)
def route2b(o, name, k2, omega, n=6, Rbox=60., K=300, tau=.4, shots_per_point=None, seed=0):
    D,b,a=channel(o,name,k2,n,Rbox); C=signal(D,b,K+2); cut,wm=1e-11,1e-7
    if shots_per_point: C=shots(C,int(shots_per_point),np.random.default_rng(seed)); C[0]=1; cut,wm=2/np.sqrt(shots_per_point),1e-5
    e,w=krylov_lines(C,tau,K,cut,wm); return sigma_lines(e,w,b@b,a['E'],prefac(a,k2),omega)
def route2c(o, name, k2, omega, fwhm_eV=2., n=5, Rbox=30.):
    """list of response2c results (value, exact, condition ...) at the photon energies omega"""
    D,b,a=channel(o,name,k2,n,Rbox); b=b/np.linalg.norm(b); out=[]; x0=None
    for om in omega: r=response2c.solve(D.H,b,a['E'],om,fwhm_eV/HA,n,x0=x0); x0=r['angles']; out.append(r)
    return out
def particle_hole(sy):
    """15 block-Lanczos particle-hole pseudo-states of Xe 5p3/2 and 5p1/2: energies, dipoles, 5p3/2 weights"""
    g=sy.gr; Rsp=Response(sy)
    e=[];d=[];rho=[];hole=[]
    for ih,sh in enumerate(('Xe5p+','Xe5p-')):
        i=[j for j,a in enumerate(sy.sh) if a['name']==sh][0]; a=sy.sh[i]; Ga,Fa,_=sy.orb[i]
        for k2 in partners(a['k']):
            D=Register(g,sy.VL,k2,6,60.,sy.c,sy.Z); D.ham(sy.U[i]); E,v=np.linalg.eigh(D.H)
            G=v.T@D.G[:,:g.n];F=v.T@D.F[:,:g.n]
            occ=[(o[0],o[1]) for b,o in zip(sy.sh,sy.orb) if b['k']==k2]
            po=sum(((G*g.w)@o[0]+(F*g.w)@o[1])**2 for o in occ); keep=(po<.5)&(E<3.)
            s=math.sqrt(a['q']/(2*abs(a['k']))*c1sq(a['k'],k2))
            for n in np.where(keep)[0]:
                p=G[n]*Ga+F[n]*Fa; rho.append(s*p[Rsp.ix]*Rsp.wt); e.append(E[n]-a['E']); d.append(s*np.sum(g.w*g.r*p)/math.sqrt(3)); hole.append(ih)
    e=np.array(e);d=np.array(d);rho=np.array(rho);hole=np.array(hole)
    h=np.diag(e)+rho@Rsp.K@rho.T
    # block Lanczos seeded with the dipole states of the two holes
    Q=np.zeros((len(e),0)); B=np.array([np.where(hole==0,d,0),np.where(hole==1,d,0)]).T
    while Q.shape[1]<15:
        for _ in range(2): B=B-Q@(Q.T@B)
        q,_=np.linalg.qr(B); Q=np.concatenate([Q,q],1)[:,:15]; B=h@q
    hs=Q.T@h@Q; en,U=np.linalg.eigh(hs); return en,U.T@(Q.T@d),(U.T@(Q.T*np.where(hole==0,1,0))*(Q@U).T).sum(1)
def route3(en, dx, O, DP, R=6.7):
    """qEOM on 5 qubits: Xe particle-hole states (4 qubits) coupled to one C60 plasmon mode (1 qubit, energy O, dipole DP).
    Returns exact, qEOM on the VQE ground state, qEOM on the uncorrelated state, and Tamm-Dancoff lines (energy, |dipole|^2)."""
    N=16; H1=np.zeros((N,N)); H1[range(1,16),range(1,16)]=en; Z1=np.zeros((N,N)); Z1[0,1:]=Z1[1:,0]=dx
    I=np.eye(N); sx=np.array([[0,1.],[1,0]]); num=np.diag([0,1.]); H=np.kron(np.eye(2),H1)+O*np.kron(num,I)+DP/R**3*np.kron(sx,Z1); mu=np.kron(np.eye(2),Z1)+DP*np.kron(sx,I)
    E,V=np.linalg.eigh(H); el,xl,_,_=levels(H,5,5,1,starts=10); ge,gs=el[0],xl[0]; ex=[(E[n]-E[0],(V[:,0]@mu@V[:,n])**2,(V[:,0]@np.kron(np.eye(2),Z1)@V[:,n])**2) for n in range(1,32)]
    Gs=[]
    for n in range(1,16): a=np.zeros((N,N)); a[n,0]=1; Gs.append(np.kron(np.eye(2),a))
    Gs.append(np.kron(np.array([[0,0],[1,0.]]),I)); cm=lambda a,b:a@b-b@a
    dc=lambda A,B,C:(cm(cm(A,B),C)+cm(A,cm(B,C)))/2
    def qeom(psi,tda=False):
        n=len(Gs); ev=lambda O_:psi@O_@psi
        M=np.array([[ev(dc(a.T,H,b)) for b in Gs] for a in Gs]);V_=np.array([[ev(cm(a.T,b)) for b in Gs] for a in Gs])
        if tda: w,X=eig(M,V_); X=np.concatenate([X,0*X])
        else:
            Q=np.array([[-ev(dc(a.T,H,b.T)) for b in Gs] for a in Gs]);W=np.array([[-ev(cm(a.T,b.T)) for b in Gs] for a in Gs])
            w,X=eig(np.block([[M,Q],[Q,M]]),np.block([[V_,W],[-W,-V_]]))
        L=[]
        for j in range(len(w)):
            if not np.isfinite(w[j]) or w[j].real<1e-3: continue
            O_=sum(X[a,j].real*Gs[a]-X[n+a,j].real*Gs[a].T for a in range(n)); nn=ev(cm(O_.T,O_))
            if nn>1e-8: L.append((w[j].real,ev(cm(mu,O_))**2/nn))
        return sorted(L)
    hf=np.zeros(32);hf[0]=1
    return dict(E0=E[0],Evqe=ge,exact=ex,qeom=qeom(gs),qeom_hf=qeom(hf),tda=qeom(hf,True))
