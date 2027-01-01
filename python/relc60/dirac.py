
"""Relativistic (Dirac) LDA+SIC ground states of spherical atoms, of jellium C60, and of atoms inside it.
Numba port of fortran/dirac_solver.f90: the same algorithm step by step, so both give the same numbers.
Atomic units. Radial spinor (G,F), density G^2+F^2. E excludes the rest energy.
 G' = -k/r G + (E-V+2c^2)/c F ;  F' = k/r F - (E-V)/c G
"""
import numpy as np, math
from numba import njit, prange
C0 = 137.035999
HA = 27.211386

class Grid:
    """x = ln(r/r0)/a + (r-r0)/b, uniform in x with unit step"""
    def __init__(s, r0=1e-6, rmax=40., a=0.02, b=0.03):
        # a: log step near nucleus; b: linear step far away
        n = int(math.log(rmax/r0)/a + (rmax-r0)/b)+1
        n += (n+1)%2
        x = np.arange(n, dtype=float)
        lr = np.log(r0)+a*x*0.5
        r = np.exp(np.minimum(lr, math.log(rmax)))
        for _ in range(200):
            f = np.log(r/r0)/a+(r-r0)/b-x
            d = 1/(a*r)+1/b
            rn = r-f/d
            rn = np.where(rn<=0, r/2, rn)
            if np.max(abs(rn/r-1))<1e-14: r=rn; break
            r = rn
        s.r=r; s.rp=1/(1/(a*r)+1/b); s.n=n; s.r0=r0
        w=np.ones(n)
        # Gregory end corrections
        w[:4]=[3/8,7/6,23/24,1]; w[-4:]=[1,23/24,7/6,3/8]
        s.w=w*s.rp

@njit(cache=True)
def _start_out(r, V0, k, E, c, Z, point, G, F):
    # leading small-r behaviour, first 4 points
    for i in range(4):
        x=r[i]/r[0]
        if point:
            g=math.sqrt(k*k-(Z/c)**2)
            G[i]=x**g
            F[i]=x**g*(c*(g+k)/Z) if k<0 else x**g*(c*(g+k)/Z)
        else:
            e=(E-V0)
            if k<0:
                l=-k-1
                G[i]=x**(l+1); F[i]=-e/(c*(2*l+3))*r[i]*G[i]
            else:
                F[i]=x**k; G[i]=(e+2*c*c)/(c*(2*k+1))*r[i]*F[i]

@njit(cache=True)
def out(r, rp, V, k, E, c, Z, point, iend, G, F):
    """outward Adams-Moulton (5th order) to index iend; returns nodes of G"""
    _start_out(r,V[0],k,E,c,Z,point,G,F)
    g=np.zeros(4,dtype=G.dtype); f=np.zeros(4,dtype=G.dtype)
    for i in range(4):
        g[i]=rp[i]*(-k/r[i]*G[i]+(E-V[i]+2*c*c)/c*F[i])
        f[i]=rp[i]*(k/r[i]*F[i]-(E-V[i])/c*G[i])
    b=251/720; nod=0
    for i in range(4,iend+1):
        sg=G[i-1]+(646*g[3]-264*g[2]+106*g[1]-19*g[0])/720
        sf=F[i-1]+(646*f[3]-264*f[2]+106*f[1]-19*f[0])/720
        a=b*rp[i]*k/r[i]; u=b*rp[i]*(E-V[i]+2*c*c)/c; v=-b*rp[i]*(E-V[i])/c
        # (1+a)G - u F = sg ; -v G + (1-a) F = sf
        d=(1+a)*(1-a)-u*v
        G[i]=((1-a)*sg+u*sf)/d; F[i]=((1+a)*sf+v*sg)/d
        g[0]=g[1];g[1]=g[2];g[2]=g[3]; f[0]=f[1];f[1]=f[2];f[2]=f[3]
        g[3]=rp[i]*(-k/r[i]*G[i]+(E-V[i]+2*c*c)/c*F[i])
        f[3]=rp[i]*(k/r[i]*F[i]-(E-V[i])/c*G[i])
        if G[i]*G[i-1]<0: nod+=1
    return nod

@njit(cache=True)
def inw(r, rp, V, k, E, c, istart, iend, G, F):
    """inward from istart (last 4 points must be set at istart-3..istart) to iend"""
    g=np.zeros(4,dtype=G.dtype); f=np.zeros(4,dtype=G.dtype)
    for j in range(4):
        i=istart-j
        g[j]=rp[i]*(-k/r[i]*G[i]+(E-V[i]+2*c*c)/c*F[i])
        f[j]=rp[i]*(k/r[i]*F[i]-(E-V[i])/c*G[i])
    b=-251/720
    for i in range(istart-4,iend-1,-1):
        sg=G[i+1]-(646*g[3]-264*g[2]+106*g[1]-19*g[0])/720
        sf=F[i+1]-(646*f[3]-264*f[2]+106*f[1]-19*f[0])/720
        a=b*rp[i]*k/r[i]; u=b*rp[i]*(E-V[i]+2*c*c)/c; v=-b*rp[i]*(E-V[i])/c
        d=(1+a)*(1-a)-u*v
        G[i]=((1-a)*sg+u*sf)/d; F[i]=((1+a)*sf+v*sg)/d
        g[0]=g[1];g[1]=g[2];g[2]=g[3]; f[0]=f[1];f[1]=f[2];f[2]=f[3]
        g[3]=rp[i]*(-k/r[i]*G[i]+(E-V[i]+2*c*c)/c*F[i])
        f[3]=rp[i]*(k/r[i]*F[i]-(E-V[i])/c*G[i])

@njit(cache=True)
def _box_start(r, V, k, E, c, i1, box, G, F):
    """last four points: box (G=0 at i1, straight continuation) or decaying WKB"""
    if box:
        # Taylor from G=0,F=1 using RK4 on local frozen potential
        G[i1]=0; F[i1]=1.0
        for j in range(1,4):
            i=i1-j; h=r[i]-r[i+1]; m=0.5*(r[i]+r[i+1]); g0=G[i+1]; f0=F[i+1]
            Va=V[i+1]; Vb=V[i]; Vm=0.5*(Va+Vb)
            k1g=-k/r[i+1]*g0+(E-Va+2*c*c)/c*f0; k1f=k/r[i+1]*f0-(E-Va)/c*g0
            g=g0+h/2*k1g; f=f0+h/2*k1f
            k2g=-k/m*g+(E-Vm+2*c*c)/c*f; k2f=k/m*f-(E-Vm)/c*g
            g=g0+h/2*k2g; f=f0+h/2*k2f
            k3g=-k/m*g+(E-Vm+2*c*c)/c*f; k3f=k/m*f-(E-Vm)/c*g
            g=g0+h*k3g; f=f0+h*k3f
            k4g=-k/r[i]*g+(E-Vb+2*c*c)/c*f; k4f=k/r[i]*f-(E-Vb)/c*g
            G[i]=g0+h/6*(k1g+2*k2g+2*k3g+k4g); F[i]=f0+h/6*(k1f+2*k2f+2*k3f+k4f)
    else:
        l=k if k>0 else -k-1
        s=0.0; qo=0.0
        for i in range(i1-3,i1+1):
            q=2*(V[i]-E)+l*(l+1)/r[i]**2
            q=math.sqrt(max(q,1e-8))
            if i>i1-3: s+=0.5*(q+qo)*(r[i]-r[i-1])
            qo=q
            G[i]=math.exp(-s)
            F[i]=c*(-q+k/r[i])*G[i]/(E-V[i]+2*c*c)

@njit(cache=True)
def bound(r, rp, w, V, k, nod, E, c, Z, point, box, Emin, Emax, tol, G, F):
    """state with nod nodes in G. returns E (nan if not found). Normalised G,F in place."""
    n=len(r); l=k if k>0 else -k-1
    lo=Emin; hi=Emax
    if not (E>lo and E<hi): E=0.5*(lo+hi)
    G2=np.zeros(n); F2=np.zeros(n)
    for it in range(300):
        # outer classical turning point
        im=-1
        i1=n-1
        for i in range(n-1,10,-1):
            if V[i]+l*(l+1)/(2*r[i]**2) < E:
                im=i; break
        if im<0:
            lo=E; E=0.5*(lo+hi); continue
        if not box:
            # truncate the tail where decayed by exp(-40)
            s=0.0; i1=n-1
            for i in range(im,n):
                q=2*(V[i]-E)+l*(l+1)/r[i]**2
                if q>0: s+=math.sqrt(q)*rp[i]
                if s>40: i1=i; break
        if it==100: lo=Emin; hi=Emax; E=0.5*(lo+hi); continue
        if it>100: im-=60      # the turning point sits on the edge of the jellium shell: match further in
        if box and im>i1-40: im=int(i1*0.97)
        if im>i1-10: im=i1-10
        if im<12: im=12
        nd=out(r,rp,V,k,E,c,Z,point,im,G,F)
        _box_start(r,V,k,E,c,i1,box,G2,F2)
        inw(r,rp,V,k,E,c,i1,im,G2,F2)
        nd2=0
        for i in range(im+1,i1):
            if G2[i]*G2[i+1]<0: nd2+=1
        nd+=nd2
        if nd>nod:
            hi=E; E=0.5*(lo+hi)
            if hi-lo<1e-14*max(1.0,abs(E)):
                if it>100: return np.nan
                lo=Emin; hi=Emax; continue
            continue
        if nd<nod:
            lo=E; E=0.5*(lo+hi)
            if hi-lo<1e-14*max(1.0,abs(E)):
                if it>100: return np.nan
                lo=Emin; hi=Emax; continue
            continue
        q=G[im]/G2[im]
        s=0.0
        for i in range(im+1): s+=w[i]*(G[i]**2+F[i]**2)
        s-=0.5*rp[im]*(G[im]**2+F[im]**2)*0
        for i in range(im+1,i1+1):
            G[i]=G2[i]*q; F[i]=F2[i]*q
            s+=w[i]*(G[i]**2+F[i]**2)
        for i in range(i1+1,n): G[i]=0; F[i]=0
        dE=c*G[im]*(F[im]-F2[im]*q)/s
        # sign convention: dE is the first order correction
        if dE>0: lo=E
        else: hi=E
        En=E+dE
        if abs(dE)<tol*max(1.0,abs(E)):
            s=1/math.sqrt(s)
            for i in range(n): G[i]*=s; F[i]*=s
            return En
        if En<=lo or En>=hi: En=0.5*(lo+hi)
        E=En
    return np.nan

@njit(cache=True)
def box_energy(r, rp, V, k, nod, lo, hi, c, Z, point, G, F):
    """energy of the state with nod nodes inside the box, G(r_max)=0, by bisection on the node count
    of the outward solution, finished with a secant search; G,F hold the outward solution"""
    n=len(r)
    while hi-lo>1e-3*max(abs(lo),.05):
        E=.5*(lo+hi); nd=out(r,rp,V,k,E,c,Z,point,n-1,G,F)
        if nd>nod: hi=E
        else: lo=E
    for it in range(80):
        E=.5*(lo+hi); nd=out(r,rp,V,k,E,c,Z,point,n-1,G,F)
        if nd>nod: hi=E
        else: lo=E
        if hi-lo<1e-13*max(abs(E),1e-2): break
    return E

def vxc_GL(rho):
    """Gunnarsson-Lundqvist as in Madjet et al. (2008); returns v, dv/drho"""
    rho=np.maximum(rho,1e-30)
    x=(4*np.pi*rho/3)**(1/3)
    v=-(3*rho/np.pi)**(1/3)-0.0333*np.log(1+11.4*x)
    dv=-(3/np.pi)**(1/3)/3*rho**(-2/3)-0.0333*11.4*x/(3*rho)/(1+11.4*x)
    return v,dv

def vxc_VWN(rho, rel=None):
    rho=np.maximum(rho,1e-30); rs=(3/(4*np.pi*rho))**(1/3)
    vx=-(3*rho/np.pi)**(1/3)
    if rel:   # MacDonald-Vosko
        be=(3*np.pi**2*rho)**(1/3)/rel; mu=np.sqrt(1+be**2)
        R=np.where(be>1e-3, -0.5+1.5*np.log(be+mu)/(be*mu), 1-2*be**2/3)
        vx=vx*R
    A,x0,b,c_=0.0310907,-0.10498,3.72744,12.9352
    x=np.sqrt(rs); X=lambda t:t*t+b*t+c_; Q=math.sqrt(4*c_-b*b)
    ec=A*(np.log(x*x/X(x))+2*b/Q*np.arctan(Q/(2*x+b))-b*x0/X(x0)*(np.log((x-x0)**2/X(x))+2*(b+2*x0)/Q*np.arctan(Q/(2*x+b))))
    # d ec/d rs
    dec=A*((2/x-(2*x+b)/X(x)-4*b/(Q*Q+(2*x+b)**2))-b*x0/X(x0)*(2/(x-x0)-(2*x+b)/X(x)-4*(b+2*x0)/(Q*Q+(2*x+b)**2)))/(2*x)
    return vx+ec-rs/3*dec, None

def vh(gr, d):
    """Hartree potential of radial density d(r) (integrates to N), 4th-order cumulative"""
    r,rp=gr.r,gr.rp
    def cum(f):
        g=f*rp; s=np.zeros_like(g)
        inc=np.zeros_like(g)
        inc[2:-1]=(-g[:-3]+13*g[1:-2]+13*g[2:-1]-g[3:])/24
        inc[1]=(9*g[0]+19*g[1]-5*g[2]+g[3])/24
        inc[-1]=(9*g[-1]+19*g[-2]-5*g[-3]+g[-4])/24
        return np.cumsum(inc)
    a=cum(d); b=cum(d/r)
    return a/r+b[-1]-b

XE=[('1s',-1),('2s',-1),('2p-',1),('2p+',-2),('3s',-1),('3p-',1),('3p+',-2),('3d-',2),('3d+',-3),
    ('4s',-1),('4p-',1),('4p+',-2),('4d-',2),('4d+',-3),('5s',-1),('5p-',1),('5p+',-2)]
RN=XE[:14]+[('4f-',3),('4f+',-4)]+XE[14:]+[('5d-',2),('5d+',-3),('6s',-1),('6p-',1),('6p+',-2)]
KR=XE[:9]+[('4s',-1),('4p-',1),('4p+',-2)]
AR=XE[:7]
CONF={'H':(1,1.008,[('1s',-1)]),'Ar':(18,39.95,AR),'Kr':(36,83.8,KR),'Xe':(54,131.29,XE),
      'Hg':(80,200.6,RN[:19]+[('5d-',2),('5d+',-3),('6s',-1)]),'Rn':(86,222.,RN)}
ORB={'s':0,'p':1,'d':2,'f':3,'g':4,'h':5,'i':6}

def atom_shells(sym):
    Z,A,sh=CONF[sym]; o=[]
    for nm,k in sh:
        l=k if k>0 else -k-1; n=int(nm[0]); q=2*abs(k)
        if sym=='H': q=1
        o.append(dict(name=sym+nm,k=k,l=l,nod=None,n=n,q=float(q),site='A'))
    return Z,A,o
def cage_shells():
    """sigma l=0..9 (l=9: 18 e), pi l=0..5 (l=5: 10 e)"""
    o=[]
    for band,lm,qlast in (('s',9,18.),('p',5,10.)):
        for l in range(lm+1):
            q=qlast if l==lm else 2.*(2*l+1)
            for k in ([-1] if l==0 else [l,-l-1]):
                o.append(dict(name=f'C{band}{l}'+('' if l==0 else '-+'[k<0]),k=k,l=l,band=band,q=q*2*abs(k)/(2*(2*l+1)),site='C'))
    return o

def jellium(gr, R=6.7, D=2.8345, Q=240., v0=0.79):
    a,b=R-D/2,R+D/2; r=gr.r
    rho=Q/(4*np.pi/3*(b**3-a**3))
    v=np.where(r<a,-2*np.pi*rho*(b*b-a*a),
      np.where(r<b,-2*np.pi*rho*(b*b-r*r/3-2*a**3/(3*r)),-Q/r))
    # cell-averaged step so that the edges do not depend on where grid points fall
    st=lambda e: np.clip((r-e)/gr.rp+0.5,0,1)
    return v-v0*(st(a)-st(b))

class System:
    def __init__(s, sym=None, cage=False, gr=None, c=C0, sic=True, xc='GL', point=False, relx=False, jel={}, qA={}, qC=None):
        s.gr=gr or Grid(); s.c=c; s.sic=sic; s.xc=xc; s.point=point; s.relx=relx
        r=s.gr.r; s.vext=np.zeros_like(r); s.sh=[]; s.Z=0; s.sym=sym; s.cage=cage
        if sym:
            Z,A,sh=atom_shells(sym); s.Z=Z; s.sh+=sh
            if point: s.vnuc=-Z/r
            else:
                Rn=1.2e-5*A**(1/3)/0.529177*math.sqrt(1.0)
                s.vnuc=np.where(r<Rn,-Z/(2*Rn)*(3-(r/Rn)**2),-Z/r)
            s.vext+=s.vnuc
        if cage:
            s.vjel=jellium(s.gr,**jel); s.vext+=s.vjel; s.sh+=cage_shells()
        for a in s.sh:
            if a['name'] in qA: a['q']=float(qA[a['name']])      # e.g. {'Xe5p+':3} for Xe+
            if qC is not None and a['name'].startswith('Cp5'): a['q']*=qC/10.   # electrons left in the C60 HOMO
        s.assign_nodes()
    def assign_nodes(s):
        for a in s.sh:
            if a['site']=='A': a['nod']=a['n']-a['l']-1
        return
    def pots(s,rad):
        v=vh(s.gr,rad); rho=rad/(4*np.pi*s.gr.r**2)
        x=vxc_GL(rho)[0] if s.xc=='GL' else vxc_VWN(rho,s.c if s.relx else None)[0]
        return v+x
    def solve(s, V, a, E0=None, nod=None, box=False, Emax=-1e-4):
        n=s.gr.n; G=np.zeros(n);F=np.zeros(n)
        Emin=max(V.min()*1.0, -s.Z**2*0.75-6)
        E=bound(s.gr.r,s.gr.rp,s.gr.w,V,a['k'],a['nod'] if nod is None else nod,E0 if E0 is not None else -1.,s.c,float(s.Z),s.point,box,Emin,Emax,1e-11,G,F)
        return E,G,F

    def scf(s, start=None, maxit=200, tol=1e-11, mix=0.35, verbose=False, hist=8):
        """start: list of (G,F,E) per shell; default screened-hydrogenic Thomas-Fermi-like potential"""
        gr=s.gr; r=gr.r; w=gr.w; ns=len(s.sh); q=np.array([a['q'] for a in s.sh])
        if start is None:
            Zt=max(s.Z,1); b=0.8853*Zt**(-1/3)
            if s.sym and not s.cage:
                x=r/b; phi=1/(1+0.6*np.sqrt(x)+0.4*x)**3 if s.Z>1 else np.zeros_like(r)
                v=s.vnuc*(np.maximum((s.Z-1)*phi+1,1)/s.Z)
            else:
                rad=np.where(abs(r-6.7)<1.6,1.0,0.)*r**2; rad*=240/np.sum(w*rad); v=s.pots(rad)+s.vext
            U=np.array([v for _ in range(ns)])
            for a in s.sh:
                if a['site']=='C': a['nod']=0 if a['band']=='s' else 1
            orb=[None]*ns
        else:
            orb=list(start); U=s._upot(orb,q)
        Xs=[];Rs=[]; E=np.zeros(ns)
        for it in range(maxit):
            Eo=E.copy(); new=[]
            for i,a in enumerate(s.sh):
                old=orb[i]
                e,G,F=s.solve(U[i],a,None if old is None else old[2])
                if start is not None:
                    # atom inside the cage: follow each orbital by overlap with its free parent
                    rf=start[i]; ovl=lambda G2,F2: np.sum(w*(G2*rf[0]+F2*rf[1]))**2
                    best=(ovl(G,F) if np.isfinite(e) else -1.,a['nod'],e,G,F)
                    if best[0]<0.9:
                        for nn in range(0,10):
                            if nn==a['nod']: continue
                            e2,G2,F2=s.solve(U[i],a,None,nod=nn)
                            if np.isfinite(e2) and ovl(G2,F2)>best[0]: best=(ovl(G2,F2),nn,e2,G2,F2)
                    ov,a['nod'],e,G,F=best; a['ovl']=ov
                if not np.isfinite(e):
                    if old is None: raise RuntimeError('no state '+a['name'])
                    G,F,e=old[0],old[1],old[2]
                if np.sum(w*G*(old[0] if old else G))<0: G=-G;F=-F
                new.append((G,F,e)); E[i]=e
            if start is not None:
                # orbital-dependent SIC potentials do not give orthogonal states:
                # remove the atomic orbitals of the same kappa from each cage orbital
                for i,a in enumerate(s.sh):
                    if a['site']!='C': continue
                    G,F,e=new[i]
                    for jj,b_ in enumerate(s.sh):
                        if b_['site']=='A' and b_['k']==a['k']:
                            o_=np.sum(w*(G*new[jj][0]+F*new[jj][1])); G=G-o_*new[jj][0]; F=F-o_*new[jj][1]
                    nn_=np.sqrt(np.sum(w*(G*G+F*F))); new[i]=(G/nn_,F/nn_,e); a['orth']=1-nn_**2
            orb=new
            Un=s._upot(orb,q); R=(Un-U)
            dE=np.max(abs(E-Eo)); wt=np.sqrt(gr.rp*r*r/(1+r**4*0+r*r))
            Xs.append(U.copy()); Rs.append(R); 
            if len(Xs)>hist: Xs.pop(0);Rs.pop(0)
            m=len(Rs)
            if m>1 and it>=4:
                D=[(Rs[-1]-Rs[k])*wt for k in range(m-1)]
                A=np.array([[np.sum(x*y) for y in D] for x in D]); bb=np.array([np.sum(x*(R*wt)) for x in D])
                A+=1e-12*np.trace(A)*np.eye(m-1)
                th=np.linalg.solve(A,bb)
                Xb=Xs[-1]+sum(t*(Xs[k]-Xs[-1]) for k,t in enumerate(th)); Rb=R+sum(t*(Rs[k]-R) for k,t in enumerate(th))
            else: Xb,Rb=U,R
            U=Xb+mix*Rb
            if dE<tol and it>3: break
        s.orb=orb; s.E=E; s.U=U; s.its=it+1; s.dE=dE
        s.rad=sum(qq*(G*G+F*F) for qq,(G,F,e) in zip(q,orb)); s.VL=s.pots(s.rad)+s.vext
        for a,e in zip(s.sh,E): a['E']=e
        if verbose: print(f'SCF {s.sym} cage={s.cage}: {s.its} it, dE={dE:.1e}, N={np.sum(w*s.rad):.8f}')
        return s
    def _upot(s,orb,q):
        rad=sum(qq*(G*G+F*F) for qq,(G,F,e) in zip(q,orb)); VL=s.pots(rad)+s.vext
        if not s.sic: return np.array([VL]*len(orb))
        return np.array([VL-s.pots(G*G+F*F) for (G,F,e) in orb])
