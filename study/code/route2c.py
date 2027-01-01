
"""Route 2c: variational linear response. Solve (H-E-w-i*eta)|x> = |b> with a hardware-efficient RZ RY ansatz
on 5 qubits, |b> = r|5p3/2> in the d5/2 channel; compare Im<b|x> with the exact solution of the same system."""
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from levels import *
from numba import njit
@njit(cache=True)
def _gate(psi,q,a,b,inv):
    """RZ(b) RY(a) on qubit q, or its inverse"""
    d=1<<q; c=np.cos(a/2); s=np.sin(a/2); z=np.exp(-0.5j*b)
    for i in range(len(psi)):
        if not i&d:
            x=psi[i];y=psi[i|d]
            if inv: x=x*np.conj(z);y=y*z; psi[i]=c*x+s*y; psi[i|d]=-s*x+c*y
            else: psi[i]=z*(c*x-s*y); psi[i|d]=np.conj(z)*(s*x+c*y)
@njit(cache=True)
def _lad(psi,n,inv):
    for j in range(n-1):
        q=j if inv else n-2-j; c=1<<q; t=1<<(q+1)
        for i in range(len(psi)):
            if (i&c) and not (i&t): a=psi[i]; psi[i]=psi[i|t]; psi[i|t]=a
@njit(cache=True)
def cstate(th,n,L):
    psi=np.zeros(1<<n,dtype=np.complex128); psi[0]=1
    for l in range(L+1):
        for q in range(n): _gate(psi,q,th[2*(l*n+q)],th[2*(l*n+q)+1],False)
        if l<L: _lad(psi,n,False)
    return psi
@njit(cache=True)
def cost(th,n,L,A,b):
    """1 - |<b|A|u>|^2/<Au|Au> and its gradient (adjoint method)"""
    u=cstate(th,n,L); y=A@u; ov=np.vdot(b,y); nn=np.vdot(y,y).real; f=1-abs(ov)**2/nn
    lam=A.conj().T@(-(ov/nn)*b+(abs(ov)**2/nn**2)*y)       # df = 2 Re <lam|du>
    g=np.zeros(len(th)); psi=u.copy()
    for l in range(L,-1,-1):
        for q in range(n-1,-1,-1):
            k=2*(l*n+q); d=1<<q; s=0.
            for i in range(len(psi)):                        # d/db : -i Z/2 after the gate
                z=1. if not i&d else -1.; s+=(np.conj(lam[i])*(-0.5j*z)*psi[i]).real
            g[k+1]=2*s
            _gate(psi,q,0.,th[k+1],True); _gate(lam,q,0.,th[k+1],True); s=0.
            for i in range(len(psi)):                        # d/da : -i Y/2
                if not i&d: s+=(np.conj(lam[i])*(-0.5)*psi[i|d]+np.conj(lam[i|d])*0.5*psi[i]).real
            g[k]=2*s
            _gate(psi,q,th[k],0.,True); _gate(lam,q,th[k],0.,True)
        if l>0: _lad(psi,n,True); _lad(lam,n,True)
    return f,g
def run(name,n=5,L=6,RBOX=30.):
    o=pickle.load(open(f'data/pot_{name}.pkl','rb')); i=[j for j,a in enumerate(o.sh) if a['name']=='Xe5p+'][0]; a=o.sh[i]; D=Register(o.gr,o.VL,-3,n,RBOX,o.c,54.); H=D.ham(o.U[i])
    b=D.vec(o.orb[i][0],o.orb[i][1]); b=(b/np.linalg.norm(b)).astype(complex); rg=np.random.default_rng(0); out=[]
    for fw in (2.,.5):
        x0=None
        for w in np.arange(20. if name=='Xe' else 25.,66.,5.)[:10]:
            A=(H-(a['E']+(w+.5j*fw)/HA)*np.eye(1<<n)).astype(complex); ex=np.linalg.solve(A,b); best=None; t=time.time(); nev=0
            for st in ([x0] if x0 is not None else [])+[rg.uniform(-np.pi,np.pi,2*n*(L+1)) for _ in range(3)]:
                r=minimize(lambda z: cost(z,n,L,A,b),st,jac=True,method='L-BFGS-B',options=dict(maxiter=3000,maxfun=6000,ftol=1e-15,gtol=1e-9)); nev+=r.nfev
                if best is None or r.fun<best.fun: best=r
            x0=best.x; u=cstate(best.x,n,L); y=A@u; x=np.vdot(y,b)/np.vdot(y,y)*u; e=np.vdot(b,x).imag/np.vdot(b,ex).imag-1
            sv=np.linalg.svd(A,compute_uv=False); out.append(dict(system=name,qubits=n,fwhm_eV=fw,photon_eV=float(w),condition=float(sv[0]/sv[-1]),cost=float(best.fun),rel_error=float(e),evaluations=nev,seconds=time.time()-t))
            print({k:(round(v,5) if isinstance(v,float) else v) for k,v in out[-1].items()},flush=True)
    json.dump(out,open(f'data/route2c_{name}_{n}.json','w'))
if __name__=='__main__':
    t=np.random.default_rng(0).normal(size=30); M=np.random.default_rng(1).normal(size=(8,8))+1j*np.random.default_rng(2).normal(size=(8,8)); v=M[0].copy(); f,g=cost(t,3,4,M,v)
    h=1e-6; num=np.array([(cost(t+h*e,3,4,M,v)[0]-cost(t-h*e,3,4,M,v)[0])/(2*h) for e in np.eye(30)]); print('gradient check',abs(num-g).max())
    run(sys.argv[1],int(sys.argv[2]))
