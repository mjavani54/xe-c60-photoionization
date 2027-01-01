
"""vqa: variational quantum algorithms on a simulated register: RealAmplitudes ansatz with adjoint gradients,
VQE, VQD, Pauli decomposition, qubit-wise commuting measurement groups, sampled energies and SPSA."""
import numpy as np
from numba import njit
from scipy.optimize import minimize

@njit(cache=True)
def _ry(psi, q, t):
    c=np.cos(t/2); s=np.sin(t/2); d=1<<q
    for i in range(len(psi)):
        if not i&d:
            a=psi[i]; b=psi[i|d]; psi[i]=c*a-s*b; psi[i|d]=s*a+c*b
@njit(cache=True)
def _ladder(psi, n, inv):
    """CNOT q -> q+1 for q = n-2 ... 0 (reverse-linear ladder of Qiskit); inv: the inverse order"""
    for j in range(n-1):
        q=j if inv else n-2-j; c=1<<q; t=1<<(q+1)
        for i in range(len(psi)):
            if (i&c) and not (i&t): a=psi[i]; psi[i]=psi[i|t]; psi[i|t]=a
@njit(cache=True)
def state(th, n, L):
    """RealAmplitudes(n, reps=L) applied to |0...0>; qubit 0 is the least significant bit"""
    psi=np.zeros(1<<n); psi[0]=1.
    for l in range(L+1):
        for q in range(n): _ry(psi,q,th[l*n+q])
        if l<L: _ladder(psi,n,False)
    return psi
@njit(cache=True)
def energy_grad(th, n, L, H):
    """<psi|H|psi> and its exact gradient by back-propagation through the circuit"""
    psi=state(th,n,L); lam=H@psi; e=psi@lam; g=np.zeros(len(th))
    for l in range(L,-1,-1):
        for q in range(n-1,-1,-1):
            d=1<<q; _ry(psi,q,-th[l*n+q]); s=0.; k=l*n+q; c=np.cos(th[k]/2)/2; si=np.sin(th[k]/2)/2
            for i in range(len(psi)):
                if not i&d: s+=lam[i]*(-si*psi[i]-c*psi[i|d])+lam[i|d]*(c*psi[i]-si*psi[i|d])
            g[k]=2*s; _ry(lam,q,-th[k])
        if l>0: _ladder(psi,n,True); _ladder(lam,n,True)
    return e,g
def levels(H, n, L, nlev=4, starts=8, seed=0, beta=None, trace=False):
    """VQE (level 1) and VQD (levels 2..nlev, overlap penalty beta) -> energies, states, L-BFGS traces"""
    ev=np.linalg.eigvalsh(H); beta=beta or 1.5*(ev[nlev-1]-ev[0])+1.; rg=np.random.default_rng(seed); E=[];X=[];TR=[];TH=[]
    for k in range(nlev):
        A=H+beta*sum(np.outer(x,x) for x in X) if X else H.copy(); best=None
        for s in range(starts):
            tr=[]
            f=lambda x: energy_grad(x,n,L,A)
            r=minimize(f,rg.uniform(-np.pi,np.pi,n*(L+1)),jac=True,method='L-BFGS-B',callback=(lambda x: tr.append(energy_grad(x,n,L,A)[0])) if trace else None,
                       options=dict(maxiter=5000,maxfun=20000,ftol=1e-16,gtol=1e-11,maxcor=20))
            if best is None or r.fun<best[0]: best=(r.fun,r.x,tr)
            if best[0]-ev[k]<1e-13 and s>=1 and not trace: break
        x=state(best[1],n,L); X.append(x); E.append(x@H@x); TR.append(np.array(best[2])); TH.append(best[1])
    return np.array(E),np.array(X),TR,np.array(TH)

def pauli(H, n, cut=1e-14):
    """H = sum c_P P; returns {label: c}, label[0] = most significant qubit"""
    N=1<<n; i=np.arange(N); par=np.array([[bin(a&b).count('1')&1 for a in range(N)] for b in range(N)]); W=1-2*par; out={}
    for x in range(N):
        c=W@H[i,i^x]/N                       # coefficient of X^x Z^z up to the phase i^(x.z)
        for z in range(N):
            ny=bin(x&z).count('1'); v=c[z]*(1j**(-ny) if ny%2==0 else 0); v=np.real(v)*1.
            if abs(v)>cut: out[''.join('IXZY'[((x>>q)&1)+2*((z>>q)&1)] for q in range(n-1,-1,-1))]=v
    return out
MAT={'I':np.eye(2),'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1,-1])}
def pauli_matrix(P):
    m=0
    for s,c in P.items():
        a=np.eye(1)
        for ch in s: a=np.kron(a,MAT[ch])
        m=m+c*a
    return m
def groups(P):
    """greedy qubit-wise commuting sets, largest coefficients first"""
    G=[]
    for s in sorted(P,key=lambda s:-abs(P[s])):
        if set(s)=={'I'}: continue
        for g in G:
            if all(a=='I' or b=='I' or a==b for a,b in zip(s,g[0])):
                g[0]=''.join(b if a=='I' else a for a,b in zip(s,g[0])); g[1].append(s); break
        else: G.append([s,[s]])
    return G
class Sampler:
    """energy estimates from N shots per measurement setting (multinomial sampling of the exact probabilities)"""
    def __init__(s, H, n):
        s.P=pauli(H,n); s.G=groups(s.P); s.c0=s.P.get('I'*n,0.); N=1<<n; h=np.array([[1,1],[1,-1]])/np.sqrt(2)
        rot={'I':np.eye(2),'Z':np.eye(2),'X':h,'Y':h@np.diag([1,-1j])}; s.R=[];s.h=[]
        for b,terms in s.G:
            r=np.eye(1)
            for ch in b: r=np.kron(r,rot[ch])
            s.R.append(r); v=np.zeros(N)
            for t in terms:
                m=int(''.join('0' if ch=='I' else '1' for ch in t),2); v+=s.P[t]*np.array([1-2*(bin(x&m).count('1')&1) for x in range(N)])
            s.h.append(v)
        s.R=np.array(s.R); s.h=np.array(s.h); s.norm=sum(abs(c) for t,c in s.P.items() if set(t)!={'I'})
    def exact_var(s, psi):
        p=abs(s.R@psi)**2; return ((p*s.h**2).sum(1)-(p*s.h).sum(1)**2).sum()
    def energy(s, psi, shots, rg):
        p=abs(s.R@psi)**2; p/=p.sum(1,keepdims=True); f=rg.multinomial(shots,p)/shots; return s.c0+(f*s.h).sum()
def spsa(S, n, L, shots, rg, iters=1500, x0=None, a=None, c=0.1):
    """Spall's gains (0.602, 0.101); a calibrated so that the first steps move each angle by about 0.2"""
    x=rg.uniform(-np.pi,np.pi,n*(L+1)) if x0 is None else x0.copy(); A=0.1*iters
    if a is None:
        g=[]
        for _ in range(25):
            d=rg.choice([-1.,1.],len(x)); g.append(abs(S.energy(state(x+c*d,n,L),shots,rg)-S.energy(state(x-c*d,n,L),shots,rg))/(2*c))
        a=0.2*(A+1)**0.602/np.mean(g)
    for k in range(iters):
        ck=c/(k+1)**0.101; d=rg.choice([-1.,1.],len(x))
        y=(S.energy(state(x+ck*d,n,L),shots,rg)-S.energy(state(x-ck*d,n,L),shots,rg))/(2*ck)
        x=x-a/(k+1+A)**0.602*y*d
    return x
