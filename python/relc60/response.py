
"""Relativistic TDLDA (RTDLDA) photoionization of the systems in dirac.py.
Port of fortran/response.f90 with NumPy matrix algebra."""
import numpy as np, math
from numba import njit
from .dirac import *

@njit(cache=True)
def step_c(r, rp, V, k, E, c, i0, i1, d, G, F):
    """complex AM5 integration from i0 (4 starting points i0, i0+d, ..) to i1 in direction d=+-1"""
    g=np.zeros(4,dtype=np.complex128); f=np.zeros(4,dtype=np.complex128)
    for j in range(4):
        i=i0+d*j
        g[j]=rp[i]*(-k/r[i]*G[i]+(E-V[i]+2*c*c)/c*F[i]); f[j]=rp[i]*(k/r[i]*F[i]-(E-V[i])/c*G[i])
    b=d*251/720; i=i0+4*d
    while (i1-i)*d>=0:
        sg=G[i-d]+d*(646*g[3]-264*g[2]+106*g[1]-19*g[0])/720
        sf=F[i-d]+d*(646*f[3]-264*f[2]+106*f[1]-19*f[0])/720
        a=b*rp[i]*k/r[i]; u=b*rp[i]*(E-V[i]+2*c*c)/c; v=-b*rp[i]*(E-V[i])/c
        D=(1+a)*(1-a)-u*v
        G[i]=((1-a)*sg+u*sf)/D; F[i]=((1+a)*sf+v*sg)/D
        g[0]=g[1];g[1]=g[2];g[2]=g[3]; f[0]=f[1];f[1]=f[2];f[2]=f[3]
        g[3]=rp[i]*(-k/r[i]*G[i]+(E-V[i]+2*c*c)/c*F[i]); f[3]=rp[i]*(k/r[i]*F[i]-(E-V[i])/c*G[i])
        i+=d

def milne(r, V, k, E, c):
    """local wave number of G with second-order WKB correction, and its derivative (on the few points given)"""
    p2=((E-V)**2/c**2+2*(E-V))-k*(k+1)/r**2+0j
    p=np.sqrt(p2); p=np.where(p.imag<0,-p,p)
    s=p**-0.5; d2=np.gradient(np.gradient(s,r),r)
    w=np.sqrt(p2+p**0.5*d2); w=np.where(w.imag<0,-w,w)
    return w, np.gradient(w,r)

def regular(gr, V, k, E, c, Z, iend):
    G=np.zeros(gr.n,complex);F=np.zeros(gr.n,complex); r=gr.r
    x=r[:4]/r[0]; e=E-V[0]
    if k<0:
        l=-k-1; G[:4]=x**(l+1); F[:4]=-e/(c*(2*l+3))*r[:4]*G[:4]
    else: F[:4]=x**k; G[:4]=(e+2*c*c)/(c*(2*k+1))*r[:4]*F[:4]
    step_c(r,gr.rp,V,k,complex(E),c,0,iend,1,G,F)
    return G,F

def outgoing(gr, V, k, E, c, istart, iend):
    G=np.zeros(gr.n,complex);F=np.zeros(gr.n,complex); r=gr.r
    sl=slice(istart-12,istart+1); w,wp=milne(r[sl],V[sl],k,E,c)
    ph=np.concatenate([[0],np.cumsum(0.5*(w[1:]+w[:-1])*np.diff(r[sl]))]); ph=ph-ph[-1]
    g=w**-0.5*np.exp(1j*ph); gp=(1j*w-wp/(2*w))*g
    f=c*(gp+k/r[sl]*g)/(E-V[sl]+2*c*c)
    G[istart-3:istart+1]=g[-4:]; F[istart-3:istart+1]=f[-4:]
    step_c(r,gr.rp,V,k,complex(E),c,istart,iend,-1,G,F)
    return G,F

def continuum_phase(gr, V, k, E, c):
    """energy-normalised real continuum spinor and its phase at infinity, up to a part common to all kappa
    (the centrifugal tail beyond the grid is integrated)"""
    G,F=regular(gr,V,k,E,c,0.,gr.n-1); G=G.real;F=F.real; r=gr.r
    i=gr.n-8; sl=slice(i-6,i+7); w,wp=milne(r[sl],V[sl],k,E,c); w=w[6].real; wp=wp[6].real
    gp=F[i]*(E-V[i]+2*c*c)/c-k/r[i]*G[i]
    A2=w*G[i]**2+(gp+wp/(2*w)*G[i])**2/w
    ph=math.atan2(w*G[i],gp+wp/(2*w)*G[i]); nt=200; h=1/r[i]/nt; t=np.arange(nt+1)*h; zz=V[i]*r[i]
    p2=(E-zz*t)**2/c**2+2*(E-zz*t); f=-k*(k+1)/(np.sqrt(p2-k*(k+1)*t*t)+np.sqrt(p2)); sw=np.where(np.arange(nt+1)%2,4.,2.); sw[[0,-1]]=1
    N=math.sqrt(2/math.pi*(1+E/(2*c*c))/A2)
    return G*N,F*N,ph+np.sum(sw*f)*h/3
def continuum(gr, V, k, E, c, Z=0.):
    """energy-normalised real continuum spinor"""
    return continuum_phase(gr,V,k,E,c)[:2]

def c1sq(k1,k2):
    """<k1||C1||k2>^2"""
    l1=k1 if k1>0 else -k1-1; l2=k2 if k2>0 else -k2-1
    if (l1+l2)%2==0: return 0.
    j1=abs(k1)-.5; j2=abs(k2)-.5
    if abs(j1-j2)>1: return 0.
    J=max(j1,j2)
    if j1==j2: t=0.25/(j1*(j1+1)*(2*j1+1))
    else: t=(J*J-.25)/(J*(2*J+1)*(2*J-1))
    return (2*j1+1)*(2*j2+1)*t

def partners(k): return [x for x in (-k,k+1,k-1) if x!=0 and c1sq(k,x)>0]

def ylm(l, m, x):
    """spherical harmonic at azimuth 0, x = cos(theta)"""
    a=abs(m)
    if a>l: return 0.
    p=math.sqrt(1/(4*math.pi)); p1=0.
    for i in range(1,a+1): p=-p*math.sqrt((2*i+1)/(2*i))*math.sqrt(max(1-x*x,0.))
    for i in range(a+1,l+1): p2=p1; p1=p; p=math.sqrt((4*i*i-1)/(i*i-a*a))*(x*p1-math.sqrt(((i-1)**2-a*a)/(4*(i-1)**2-1))*p2)
    return -p if m<0 and a%2 else p
def cg(k, tm, ts):
    """<l m-s 1/2 s | j m> for kappa = k, tm = 2m, ts = 2s"""
    l=k if k>0 else -k-1; m=tm/2
    if abs(tm)>2*abs(k)-1: return 0.
    return math.sqrt((l+ts*m+.5)/(2*l+1)) if k<0 else -ts*math.sqrt((l-ts*m+.5)/(2*l+1))
def costheta(k1, k2, tm):
    """<k1 m| cos(theta) |k2 m>"""
    l1=k1 if k1>0 else -k1-1; l2=k2 if k2>0 else -k2-1; lg=max(l1,l2); t=0.
    if abs(l1-l2)!=1: return 0.
    for ts in (-1,1):
        mu=(tm-ts)//2
        if abs(mu)<=min(l1,l2): t+=cg(k1,tm,ts)*cg(k2,tm,ts)*math.sqrt((lg*lg-mu*mu)/((2*lg+1)*(2*lg-1)))
    return t
def asymmetry(k, T):
    """photoelectron asymmetry beta of shell kappa = k; T = {kappa': radial amplitude * exp(i phase)}"""
    y=[]
    for x in (1.,0.):
        s=0.
        for tm in range(-(2*abs(k)-1),2*abs(k),2):
            for ts in (-1,1): s+=abs(sum(t*costheta(q,k,tm)*cg(q,tm,ts)*ylm(q if q>0 else -q-1,(tm-ts)//2,x) for q,t in T.items()))**2
        y.append(s)
    return y[0]/((y[0]+2*y[1])/3)-1

class Response:
    def __init__(s, sy, dec=2, rlow=1e-3, ecut=45., eta=0.1/HA):
        s.sy=sy; gr=sy.gr; s.gr=gr; s.eta=eta
        s.i0=np.searchsorted(gr.r,rlow); s.ix=np.arange(s.i0,gr.n,dec); s.x=gr.r[s.ix]; s.wt=gr.rp[s.ix]*dec
        s.wt[0]*=.5; s.wt[-1]*=.5
        r=s.x; rho=sy.rad[s.ix]/(4*np.pi*r**2)
        fx=vxc_GL(rho)[1] if sy.xc=='GL' else None
        mn=np.minimum.outer(r,r); mx=np.maximum.outer(r,r)
        s.K=(mn/mx**2)/3; s.K[np.diag_indices(len(r))]+=fx/(4*np.pi*r**2)/s.wt
        s.act=[i for i,a in enumerate(sy.sh) if a['E']>-ecut]
        s.sup={}
        for i in s.act:
            G,F,e=sy.orb[i]; cum=np.cumsum((gr.w*(G*G+F*F))[::-1])[::-1]
            s.sup[i]=min(gr.n-1,np.searchsorted(-cum,-1e-15))
        # Pauli principle: with orbital-dependent potentials the occupied->occupied terms of chi0 do not
        # cancel, so they are removed. occ[k2] = occupations of the lowest states of kappa=k2
        occ={}
        for a in sorted(sy.sh,key=lambda a:a['E']): occ.setdefault(a['k'],[]).append(a['q']/(2*abs(a['k'])))
        s.pauli={}
        for i in s.act:
            for k2 in partners(sy.sh[i]['k']):
                L=[]
                for nb,f in enumerate(occ.get(k2,[])):
                    e,G,F=sy.solve(sy.U[i],dict(k=k2,nod=nb))
                    if np.isfinite(e): L.append((f,e,(sy.orb[i][0]*G+sy.orb[i][1]*F)[s.ix]))
                s.pauli[i,k2]=L
    def chi(s, om, only=None):
        gr=s.gr; c=s.sy.c; n=len(s.ix); P=[];Q=[];B=[];D=[]
        for i in s.act:
            a=s.sy.sh[i]; Ga,Fa,e=s.sy.orb[i]; V=s.sy.U[i]; k=a['k']
            for k2 in partners(k):
                cf=a['q']/(2*abs(k))*c1sq(k,k2)
                for sg in (1,-1):
                    E=e+sg*(om+1j*s.eta)
                    isup=s.sup[i]
                    if E.real<0:
                        kap=math.sqrt(2*abs(E.real)); ist=min(gr.n-1,np.searchsorted(gr.r,gr.r[isup]+20/kap)); ist=max(ist,isup)
                    else: ist=gr.n-1
                    g1,f1=regular(gr,V,k2,E,c,s.sy.Z,ist); g2,f2=outgoing(gr,V,k2,E,c,ist,s.i0-1)
                    m=(s.i0+ist)//2; im=np.searchsorted(gr.r,min(gr.r[isup],2.0)); im=min(max(im,s.i0+5),ist-5)
                    W=c*(g1[im]*f2[im]-f1[im]*g2[im])
                    p=(Ga*g1+Fa*f1)[s.ix]; q=(Ga*g2+Fa*f2)[s.ix]
                    sc=np.max(abs(p)); P.append(p/sc); Q.append(q*(sc*cf/W))
                    for f,eb,ab in s.pauli[i,k2]: B.append(ab); D.append(-f*cf/(E-eb))
        P=np.array(P);Q=np.array(Q)
        M=P.T@Q          # valid for row index r< , column r>
        U=np.triu(M); X=U+np.triu(M,1).T
        if B: B=np.array(B); X=X+B.T@(np.array(D)[:,None]*B)
        return X
    def field(s, om):
        X=s.chi(om); r=s.x
        A=np.eye(len(r))-(s.K*s.wt)@(X*s.wt)
        phi=np.linalg.solve(A,r.astype(complex))
        rho=(X*s.wt)@phi
        tot=-4*np.pi*om/C0/3*np.sum(s.wt*r*rho).imag
        lda=-4*np.pi*om/C0/3*np.sum(s.wt*r*((X*s.wt)@r)).imag
        return phi,tot,lda
    def shell(s, i, om, phi):
        """shell i: (LDA, RTDLDA) cross sections in Mb and (LDA, RTDLDA) asymmetry beta"""
        a=s.sy.sh[i]; Ga,Fa,e=s.sy.orb[i]; E=e+om; sig=np.zeros(2); T=[{},{}]
        if E<=1e-3: return sig,np.zeros(2)
        for k2 in partners(a['k']):
            G,F,ph=continuum_phase(s.gr,s.sy.U[i],k2,E,s.sy.c); d=Ga*G+Fa*F
            pre=4*np.pi**2*om/(3*C0)*a['q']/(2*abs(a['k']))*c1sq(a['k'],k2)*MB
            t=(np.sum(s.gr.w*d*s.gr.r)+0j, np.sum(s.wt*d[s.ix]*phi))
            for j in (0,1): sig[j]+=pre*abs(t[j])**2; T[j][k2]=t[j]*np.exp(1j*ph)
        return sig,np.array([asymmetry(a['k'],T[0]),asymmetry(a['k'],T[1])])
    def partial(s, i, om, phi=None):
        """cross sections (a.u.) of shell i into each kappa': LDA and, if phi given, TDLDA"""
        a=s.sy.sh[i]; Ga,Fa,e=s.sy.orb[i]; E=e+om; out={}
        if E<=1e-3: return out
        for k2 in partners(a['k']):
            G,F=continuum(s.gr,s.sy.U[i],k2,E,s.sy.c,s.sy.Z)
            d=(Ga*G+Fa*F)
            pre=4*np.pi**2*om/(3*C0)*a['q']/(2*abs(a['k']))*c1sq(a['k'],k2)
            b=pre*np.sum(s.gr.w*d*s.gr.r)**2
            t=pre*abs(np.sum(s.wt*d[s.ix]*phi))**2 if phi is not None else np.nan
            out[k2]=(b,t)
        return out

MB=28.0028
import multiprocessing as mp
_R=None;_sh=None
def _one(w):
    om=w/HA; phi,tot,lda=_R.field(om)
    return dict(w=w,phi=phi,tot=tot*MB,lda=lda*MB,part={i:_R.partial(i,om,phi) for i in _sh})
def scan(R, w_eV, shells, nproc=4):
    """fields and partial cross sections at photon energies w_eV; returns a list of dicts"""
    global _R,_sh; _R=R; _sh=shells
    with mp.get_context('fork').Pool(nproc) as p: return p.map(_one,w_eV,chunksize=4)
def summed(out,i,k):
    """k=0 LDA, 1 TDLDA; Mb"""
    return np.array([sum(x[k] for x in o['part'][i].values())*MB if o['part'][i] else 0. for o in out])
def confined(sym, gr, jel={}, verbose=False, qA={}, qC=None, ctl={}, **kw):
    """free atom, empty cage, and the atom inside the cage started from their orbitals"""
    a=System(sym,gr=gr,qA=qA,**kw).scf(verbose=verbose,**ctl); c=System(None,cage=True,gr=gr,jel=jel,**kw).scf(verbose=verbose,**ctl)
    b=System(sym,cage=True,gr=gr,jel=jel,qA=qA,qC=qC,**kw)
    for x,y in zip(b.sh,a.sh+c.sh): x['nod']=y['nod']
    b.scf(start=[o for o in a.orb+c.orb],verbose=verbose,**ctl); return a,c,b
