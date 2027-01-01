"""Route 2c: variational linear response. (H - E - w - i*eta)|x> = |b> is solved with a hardware-efficient RZ RY ansatz
by minimising 1 - |<b|A|u>|^2/<Au|Au>."""
import numpy as np
from numba import njit
from scipy.optimize import minimize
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

def solve(H, b, E0, omega, fwhm, n, L=6, x0=None, starts=3, seed=0):
    """variational solution at photon energy omega (hartree) for broadening fwhm (hartree): Im<b|x> against the exact value"""
    A=(H-(E0+omega+.5j*fwhm)*np.eye(1<<n)).astype(complex); b=np.asarray(b,complex); ex=np.linalg.solve(A,b); rg=np.random.default_rng(seed); best=None
    for st in ([x0] if x0 is not None else [])+[rg.uniform(-np.pi,np.pi,2*n*(L+1)) for _ in range(starts)]:
        r=minimize(lambda z: cost(z,n,L,A,b),st,jac=True,method='L-BFGS-B',options=dict(maxiter=3000,maxfun=6000,ftol=1e-15,gtol=1e-9))
        if best is None or r.fun<best.fun: best=r
    u=cstate(best.x,n,L); y=A@u; x=np.vdot(y,b)/np.vdot(y,y)*u; sv=np.linalg.svd(A,compute_uv=False)
    return dict(value=np.vdot(b,x).imag,exact=np.vdot(b,ex).imag,cost=best.fun,condition=sv[0]/sv[-1],angles=best.x)
