
"""Route 1: relativistic Xe 5p orbitals by VQE (noiseless), then exact continuum; gate counts of the time-evolution step."""
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, time, json, pickle
from scipy.optimize import minimize
from qphoto import *
from run_classical import build
def ansatz(th, n, L):
    """RealAmplitudes, reverse-linear CNOT ladder; th: (batch, n*(L+1)); returns (batch, 2^n); qubit 0 = least significant"""
    B=th.shape[0]; psi=np.zeros((B,)+(2,)*n); psi[(slice(None),)+(0,)*n]=1
    ax=lambda q:n-q
    def ry(psi,q,t):
        p=np.moveaxis(psi,ax(q),-1); c=np.cos(t/2).reshape((B,)+(1,)*(n-1)); s=np.sin(t/2).reshape((B,)+(1,)*(n-1))
        return np.moveaxis(np.stack([c*p[...,0]-s*p[...,1],s*p[...,0]+c*p[...,1]],-1),-1,ax(q))
    for l in range(L+1):
        for q in range(n): psi=ry(psi,q,th[:,l*n+q])
        if l<L:
            for q in range(n-2,-1,-1):       # CNOT q -> q+1
                p=np.moveaxis(psi,(ax(q),ax(q+1)),(0,1)).copy(); p[1]=p[1][::-1].copy(); psi=np.moveaxis(p,(0,1),(ax(q),ax(q+1)))
    return psi.reshape(B,-1)
def vqe(H, n, L, starts=8, seed=0):
    P=n*(L+1); I=np.eye(P)*np.pi/2; best=None; rg=np.random.default_rng(seed)
    def fg(x):
        v=ansatz(np.concatenate([x[None],x+I,x-I]),n,L); e=np.einsum('bi,ij,bj->b',v,H,v); return e[0],(e[1:P+1]-e[P+1:])/2
    for _ in range(starts):
        r=minimize(fg,rg.uniform(-np.pi,np.pi,P),jac=True,method='L-BFGS-B',options=dict(maxiter=6000,maxfun=9000,ftol=1e-16,gtol=1e-9))
        if best is None or r.fun<best.fun: best=r
    return best.fun, ansatz(best.x[None],n,L)[0]
def npauli(H,n):
    """number of Pauli strings with non-zero coefficient (fast Walsh-Hadamard over each X mask)"""
    N=2**n; i=np.arange(N); cnt=0; one=0.
    W=np.array([[(-1)**bin(a&b).count('1') for a in range(N)] for b in range(N)])
    for x in range(N):
        c=W@H[i,i^x]/N; cnt+=int((abs(c)>1e-10).sum()); one+=abs(c).sum()-(abs(c[0]) if x==0 else 0)
    return cnt,one
if __name__=='__main__':
    out=[]
    for name in ('Xe','Xe+','Xe@C60'):
        sy=build(name,False)
        for sh in ('Xe5p+','Xe5p-'):
            i=[j for j,a in enumerate(sy.sh) if a['name']==sh][0]; a=sy.sh[i]; k=a['k']; Ga,Fa,_=sy.orb[i]
            w=np.arange(-a['E']*HA+1,60,1.); 
            def sig(G,F):
                t=np.zeros(len(w))
                for k2 in partners(k):
                    for j,x in enumerate(w):
                        g,f=continuum(sy.gr,sy.U[i],k2,a['E']+x/HA,sy.c,sy.Z); t[j]+=MB*prefac(a,k2)*x/HA*np.sum(sy.gr.w*sy.gr.r*(G*g+F*f))**2
                return t
            ref=sig(Ga,Fa)
            for n,L in ((3,3),(4,5),(5,9)):
                t0=time.time(); D=Register(sy.gr,sy.VL,k,n,20.,sy.c,sy.Z); H=D.ham(sy.U[i]).copy()
                # Pauli blocking: occupied C60 states of this kappa are pushed up
                n0=sy.gr.n; m=min(n0,D.g.n)
                ov=lambda o: (D.G[:,:m]*sy.gr.w[:m])@o[0][:m]+(D.F[:,:m]*sy.gr.w[:m])@o[1][:m]
                for b,o in zip(sy.sh,sy.orb):
                    if b['site']=='C' and b['k']==k: c=ov(o); H+=10*np.outer(c,c)
                ex,v=np.linalg.eigh(H); e,x=vqe(H,n,L); G=np.zeros(n0);F=np.zeros(n0); G[:m]=(x@D.G)[:m];F[:m]=(x@D.F)[:m]
                s=sig(G,F); nm=np.sqrt(np.sum(sy.gr.w*(G*G+F*F))); p,one=npauli(H,n)
                r=dict(system=name,shell=sh,qubits=n,params=n*(L+1),cnots=L*(n-1),E_exact_eV=a['E']*HA,E_vqe_eV=e*HA,vqe_minus_diag_Ha=e-ex[0],
                       sigma_err_median=float(np.median(abs(s/ref-1))),sigma_err_max=float(np.max(abs(s/ref-1))),pauli_terms=p,pauli_norm_Ha=one)
                out.append(r); print({q:(round(z,6) if isinstance(z,float) and abs(z)>1e-5 else z) for q,z in r.items()},round(time.time()-t0,1),flush=True)
    json.dump(out,open('data/route1.json','w'))
