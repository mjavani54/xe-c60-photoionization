
"""levels: valence energy levels of Xe and its ions, free and in C60, with VQE and VQD.
One electron in the self-consistent Dirac LDA+SIC potential of the shell of interest; the Xe core is frozen (projected out).
Basis: free systems: the N lowest states above the core of the LDA potential without SIC;
caged systems: N/2 such states of the free atom or ion + N/2 lowest states of the empty cage."""
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle, time, json
from qphoto import *
from run_classical import SYS,GR
from vqa import *
from types import SimpleNamespace as Parts
ECORE=-3.5; RB=30.
KAP={-1:('s1/2','Xe5s'),1:('p1/2','Xe5p-'),-2:('p3/2','Xe5p+'),2:('d3/2','Xe4d-'),-3:('d5/2','Xe4d+')}
CIR={4:5,5:9}                                    # ladders of the RealAmplitudes circuit
def potentials(name):
    """run the ground states; returns the pickleable parts the study needs"""
    cage,qA,qC,c=SYS[name]; gr=Grid(**GR); o=Parts(); o.name=name; o.c=c; o.gr=gr; o.cage=cage
    if cage: a,e,b=confined('Xe',gr,qA=qA,qC=qC,c=c); o.VC=e.VL
    else: a=b=System('Xe',gr=gr,qA=qA,c=c).scf(verbose=False)
    o.VA=a.VL; o.sh=b.sh; o.orb=b.orb; o.U=b.U; o.VL=b.VL; return o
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
def study(name):
    t0=time.time(); f=f'data/pot_{name}.pkl'
    o=potentials(name); pickle.dump(o,open(f,'wb')); print(name,'potentials',round(time.time()-t0),'s',flush=True); rows=[]
    for k in KAP:
        for block in ([False,True] if o.cage and k in(-1,1,-2) else [False]):
            for n in (4,5):
                p=Problem(o,k,n,block); ev,vec=np.linalg.eigh(p.H); E,X,_,_=levels(p.H,n,CIR[n]); P=pauli(p.H,n); one=sum(abs(c) for q,c in P.items() if set(q)!={'I'})
                for j in range(4):
                    rows.append(dict(system=name,wave=KAP[k][0],kappa=k,blocked=block,qubits=n,functions=int(p.dim),level=j+1,E_exact_Ha=float(p.ref[j]),E_diag_Ha=float(ev[j]),E_vqe_Ha=float(E[j]),
                        cavity=p.cavity(vec[:,j]),pauli_terms=len(P),settings=len(groups(P)),norm_Ha=float(one),scf_Ha=float(o.sh[p.i]['E'])))
                print(name,KAP[k][0],'blocked' if block else '',n,p.dim,'eV',np.round(E*HA,3),'basis err',np.array2string(ev[:4]-p.ref,precision=1) if not block else '','vqe err %.1e'%abs(E-ev[:4]).max(),'cav',[round(p.cavity(vec[:,j]),3) for j in range(4)],len(P),len(groups(P)),round(one,2),round(time.time()-t0),flush=True)
    json.dump(rows,open(f'data/levels_{name}.json','w'))
if __name__=='__main__':
    for n in sys.argv[1:]: study(n)
