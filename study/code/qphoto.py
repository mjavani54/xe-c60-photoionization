
"""qphoto: photoionization of relativistic shells with (simulated) quantum algorithms.
Register of n qubits = N=2^n states of an energy-compressed relativistic basis:
the N lowest positive-energy Dirac box states of a common reference potential, one basis
state per bit string. H = E + W m W^t (shell-specific part of the potential, projected exactly);
one Trotter step = two diagonal phases + two rotations W."""
import numpy as np, math
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh
from rresponse import *

def extend(V, g0, g1):
    if g1.n<=g0.n: return V[:g1.n].copy()
    v=np.empty(g1.n); v[:g0.n]=V; v[g0.n:]=V[-1]*g0.r[-1]/g1.r[g0.n:]; return v
def pad(f, g1): return np.concatenate([f,np.zeros(g1.n-len(f))])

class Register:
    def __init__(s, g0, Vref, k, n, Rbox, c, Z, Ecore=-1.5):
        s.g=g=Grid(r0=g0.r0,rmax=Rbox,a=0.02,b=0.03); s.g0=g0; s.k=k; s.N=N=2**n; s.n=n; s.R=g.r[-1]; s.c=c
        V=extend(Vref,g0,g); s.Vref=V
        G=np.zeros((N,g.n));F=np.zeros((N,g.n)); E=np.zeros(N)
        zz=float(Z); a=np.zeros(g.n);b=np.zeros(g.n)
        nod=out(g.r,g.rp,V,k,Ecore,c,zz,False,g.n-1,a,b)      # states below Ecore are frozen core
        Emax=1.2*(math.pi*(N+12)/s.R)**2/2+5; lo=Ecore
        for m in range(N):
            a=np.zeros(g.n);b=np.zeros(g.n)
            e=box_energy(g.r,g.rp,V,k,nod+m,lo,Emax,c,zz,False,a,b); lo=e
            if e<0.02:
                for d,tol in ((1e-3,1e-11),(1e-5,1e-11),(1e-7,1e-10),(1e-2,1e-9)):     # nearly degenerate cavity and shell states need a tighter bracket
                    eb=bound(g.r,g.rp,g.w,V,k,nod+m,e,c,zz,False,True,e-d,e+d,tol,a,b)
                    if np.isfinite(eb): break
                if not np.isfinite(eb):                                   # deep state: the wall is irrelevant
                    eb=bound(g.r,g.rp,g.w,V,k,nod+m,e,c,zz,False,False,e-1e-2,e+1e-2,1e-10,a,b)
                e=eb
            if not np.isfinite(e): raise RuntimeError(f'kappa {k}: state {m} lost')
            q=1/math.sqrt(np.sum(g.w*(a*a+b*b))); G[m]=a*q;F[m]=b*q;E[m]=e
        s.E=E;s.G=G;s.F=F; w=g.w
        s.ortho=np.max(abs((G*w)@G.T+(F*w)@F.T-np.eye(N)))
    def ham(s, V):
        """H = diag(E) + W diag(m) W^t in the box basis; W,m from the projected dV = V - Vref"""
        dV=extend(V,s.g0,s.g)-s.Vref; w=s.g.w*dV; M=(s.G*w)@s.G.T+(s.F*w)@s.F.T
        s.m,s.W=np.linalg.eigh((M+M.T)/2); s.H=np.diag(s.E)+(M+M.T)/2; return s.H
    def vec(s, Ga, Fa, f=None):
        """f(r)|a> on the register; f sampled on the full grid g0 (default r)"""
        f=s.g0.r if f is None else f; n0=min(s.g0.n,s.g.n); w=(s.g0.w*f)[:n0]
        return ((s.G[:,:n0]*w)@Ga[:n0]+(s.F[:,:n0]*w)@Fa[:n0])
    def step(s, dt):
        """one symmetric Trotter step: phases(E) W phases(m) W^t phases(E)"""
        h=np.exp(-0.5j*dt*s.E); return h[:,None]*((s.W*np.exp(-1j*dt*s.m))@s.W.T)*h

def correl(S, L, Rv, M):
    """<L_i|S^m|R_j>, m=0..M-1, via the eigenvectors of the unitary symmetric step"""
    from scipy.linalg import schur
    T_,v=schur(S,output='complex'); ph=np.angle(np.diag(T_))
    a=L.conj()@v; b=v.conj().T@Rv.T
    return ph,a,b
def series(ph,a,b,m):
    """returns array (len(m), nL, nR)"""
    out=np.empty((len(m),a.shape[0],b.shape[1]),complex)
    for i in range(0,len(m),4000):
        P=np.exp(1j*np.outer(m[i:i+4000],ph)); out[i:i+4000]=np.einsum('mk,ik,kj->mij',P,a,b,optimize=True)
    return out

def shots(C, N, rng):
    f=lambda x: 2*rng.binomial(N,np.clip((1+x)/2,0,1))/N-1
    return f(C.real)+1j*f(C.imag)

def fourier_lines(C, tau, thr, nmax=64, Emin=-1.6, Emax=6., floor=1e-7, stride=1):
    """route 2a: lines of C(t)=sum w exp(-iEt). Blackman-Harris window (side lobes < 1e-4 of a line),
    the at most nmax (= register dimension) strongest peaks, weights by linear least squares"""
    n=len(C); t=np.arange(n)*tau; x=np.pi*np.arange(n)/n
    win=.35875+.48829*np.cos(x)+.14128*np.cos(2*x)+.01168*np.cos(3*x); L=2**18; y=C*win; y[0]*=.5
    S=np.fft.ifft(y,L)*L; w=2*np.pi*np.fft.fftfreq(L,tau); o=np.argsort(w); w=w[o]; S=S[o].real/win.sum()
    m=(w>Emin)&(w<Emax); w=w[m];S=S[m]
    pk=np.where((S[1:-1]>S[:-2])&(S[1:-1]>S[2:])&(S[1:-1]>thr*S.max()))[0]+1
    pk=np.sort(pk[np.argsort(-S[pk])[:nmax]])
    d=(S[pk+1]-S[pk-1])/(2*(2*S[pk]-S[pk+1]-S[pk-1])); e=w[pk]+d*(w[1]-w[0])
    wt=fit(C,t,e,stride); k=(wt if C.ndim==1 else wt)>floor
    return e[k],fit(C,t,e[k],stride)
def fit(C,t,e,stride=1):
    q=slice(None,None,stride); win=1.
    A=np.zeros((len(e),len(e)),complex); B=np.zeros((len(e),)+C.shape[1:],complex); tt=t[q];cc=C[q]
    for i in range(0,len(tt),4000):
        P=np.exp(-1j*np.outer(tt[i:i+4000],e)); A+=P.conj().T@P; B+=np.tensordot(P.conj().T,cc[i:i+4000],1)
    x=np.linalg.solve(A+1e-12*len(tt)*np.eye(len(e)),B.reshape(len(e),-1)).reshape(B.shape); return x.real if C.ndim==1 else x

def krylov_lines(C, tau, K, cut, wmin):
    """route 2b: C at 0..K+1 -> Ritz energies and weights"""
    c=lambda j: np.where(j>=0,C[abs(j)],np.conj(C[abs(j)]))
    i=np.arange(K+1); J=i[None,:]-i[:,None]; S0=c(J);S1=c(J+1); S0=(S0+S0.conj().T)/2
    s,u=np.linalg.eigh(S0); m=s>cut*s.max(); X=u[:,m]/np.sqrt(s[m])
    lam,v=np.linalg.eig(X.conj().T@S1@X); V=X@v; nn=np.einsum('ij,ij->j',V.conj(),S0@V).real
    ov=C[:K+1]@V if False else (S0[0]@V)
    w=abs(ov)**2/nn; e=-np.angle(lam)/tau; m=(w>wmin); o=np.argsort(e[m]); return e[m][o],w[m][o]

def density(e, f, x):
    """line strengths f at energies e -> continuous strength per energy at x (monotone cumulative fit)"""
    if len(e)<3: return np.zeros_like(x)      # too few lines survived the shot noise
    o=np.argsort(e); e=e[o];f=np.maximum(f[o],0); mid=0.5*(e[1:]+e[:-1])
    lo=e[0]-(mid[0]-e[0]); hi=e[-1]+(e[-1]-mid[-1]); E=np.concatenate([[lo],mid,[hi]]); cu=np.concatenate([[0],np.cumsum(f)])
    p=PchipInterpolator(E,cu,extrapolate=False).derivative()(x); return np.nan_to_num(p)

def lorentz(w, y, fwhm):
    """convolve y(w) (any grid) with a Lorentzian, normalised on the window"""
    d=np.gradient(w); K=(fwhm/2)/((w[:,None]-w[None,:])**2+(fwhm/2)**2)*d; return (K@y)/K.sum(1)

def sigma_lines(e, wt, norm2, ea, pre, om, Emin=0.):
    """unbroadened cross section in Mb at photon energies om from continuum lines (E>Emin)"""
    m=e>Emin
    return MB*pre*om*density(e[m],wt[m]*norm2,om+ea)
def prefac(a,k2,c=None): return 4*np.pi**2/(3*C0)*a['q']/(2*abs(a['k']))*c1sq(a['k'],k2)
