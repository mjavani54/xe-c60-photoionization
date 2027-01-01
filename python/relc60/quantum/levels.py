"""Valence energy levels with VQE and VQD: one electron in the self-consistent Dirac LDA+SIC potential of the shell
of interest, the core frozen (projected out), on a register of n qubits.
Basis: free atom or ion: its N lowest valence states of the LDA potential without SIC, in a box of 30 bohr;
atom in C60: N/2 such states of the free atom or ion and the N/2 lowest states of the empty cage."""
import numpy as np
from types import SimpleNamespace
from .register import *
from .vqa import *
from ..run import make_system, read_input
ECORE=-3.5; RB=30.
KAP={-1:('s1/2','Xe5s'),1:('p1/2','Xe5p-'),-2:('p3/2','Xe5p+'),2:('d3/2','Xe4d-'),-3:('d5/2','Xe4d+')}
CIRCUIT={4:5,5:9}                                # CNOT ladders of the RealAmplitudes circuit

def potentials(inp):
    """everything the level study needs, from an input file (atom must be Xe)"""
    par=read_input(inp); p=par['system']; o=SimpleNamespace(c=p['c'],cage=p['cage'])
    b=make_system(par); a=b
    if p['cage']:
        par['system']={**p,'cage':False,'cage_holes':0.}; a=make_system(par)
        par['system']={**p,'atom':'','holes':0.,'cage_holes':0.}; o.VC=make_system(par).VL
    o.gr=b.gr; o.VA=a.VL; o.VL=b.VL; o.sh=b.sh; o.orb=b.orb; o.U=b.U; return o
def core(o, k, U, E0=ECORE):
    """core states (energy below E0) of potential U"""
    s=[]; sy=System('Xe',gr=o.gr,c=o.c)
    for nod in range(6):
        e,G,F=sy.solve(U,dict(k=k,nod=nod))
        if not np.isfinite(e) or e>E0: break
        s.append((e,G,F))
    return s
class Problem:
    """matrix of one partial wave: s.H (2^n x 2^n), s.X (2^n x functions on the grid), s.ref exact box levels"""
    def __init__(s, o, k, n, block=False, shift=10., nref=4, cut=1e-6):
        N=1<<n; sh=KAP[k][1]; i=[j for j,a in enumerate(o.sh) if a['name']==sh][0]; U=o.U[i]; s.i=i; s.k=k; s.n=n
        s.R=Register(o.gr,U,k,3,RB,o.c,54.,ECORE); s.ref=s.R.E[:nref]; g=s.R.g; s.g=g; Ue=extend(U,o.gr,g)
        A=[Register(o.gr,o.VA,k,n-1 if o.cage else n,RB,o.c,54.,ECORE)]
        if o.cage: A.append(Register(o.gr,o.VC,k,n-1,RB,o.c,0.,ECORE))
        G=np.concatenate([a.G for a in A]);F=np.concatenate([a.F for a in A])
        hG=np.concatenate([a.E[:,None]*a.G+(Ue-a.Vref)*a.G for a in A]); hF=np.concatenate([a.E[:,None]*a.F+(Ue-a.Vref)*a.F for a in A])
        for e,Gc,Fc in core(o,k,U):                      # project the core out of the functions and of h times the functions
            m=min(g.n,o.gr.n); z=np.zeros(max(0,g.n-m)); Gc=np.concatenate([Gc[:m],z]); Fc=np.concatenate([Fc[:m],z])
            v=(G*g.w)@Gc+(F*g.w)@Fc; G=G-np.outer(v,Gc); F=F-np.outer(v,Fc); u=(hG*g.w)@Gc+(hF*g.w)@Fc; hG=hG-np.outer(u,Gc); hF=hF-np.outer(u,Fc)
        S=(G*g.w)@G.T+(F*g.w)@F.T; H=(G*g.w)@hG.T+(F*g.w)@hF.T; H=(H+H.T)/2
        w,Q=np.linalg.eigh(S); keep=w>cut*w.max(); T=Q[:,keep]/np.sqrt(w[keep]); s.dim=keep.sum(); M=T.T@H@T; s.X_G=np.zeros((N,g.n)); s.X_F=np.zeros((N,g.n))
        s.X_G[:s.dim]=T.T@G; s.X_F[:s.dim]=T.T@F
        s.H=np.diag(np.full(N,10.)); s.H[:s.dim,:s.dim]=M; s.H=(s.H+s.H.T)/2; s.blocked=[]
        if block:
            m=min(g.n,o.gr.n)
            for a,(Gc,Fc,e) in zip(o.sh,o.orb):
                if a['site']=='C' and a['k']==k:
                    c=(s.X_G[:,:m]*g.w[:m])@Gc[:m]+(s.X_F[:,:m]*g.w[:m])@Fc[:m]; s.H+=shift*np.outer(c,c); s.blocked.append(e)
    def orbital(s, x): return x@s.X_G,x@s.X_F
    def cavity(s, x, r0=5.283):
        G,F=s.orbital(x); return float(np.sum((s.g.w*(G*G+F*F))[s.g.r<r0]))

def solve(o, k, n, block=False, shift=3., nlev=4):
    """VQE + VQD for partial wave kappa = k on n qubits; returns a dictionary of results"""
    p=Problem(o,k,n,block and bool(o.cage),shift); L=CIRCUIT[n]; ev=np.linalg.eigvalsh(p.H)[:nlev]; E,X,TR,TH=levels(p.H,n,L,nlev,trace=True)
    P=pauli(p.H,n)
    return dict(problem=p,wave=KAP[k][0],E_vqe=E,E_matrix=ev,E_exact=p.ref[:nlev],states=X,trace=TR[0],angles=TH,pauli_terms=len(P),
                settings=len(groups(P)),norm=sum(abs(c) for q,c in P.items() if set(q)!={'I'}),cavity=[p.cavity(x) for x in X],rotations=n*(L+1),cnots=(n-1)*L)
