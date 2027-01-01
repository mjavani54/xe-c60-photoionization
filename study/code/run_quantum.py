
"""Quantum routes 2a (time domain), 2b (Krylov) and the cage/RPA field for Xe systems. 6 qubits, 60-bohr box."""
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle, time
from qphoto import *
from run_classical import build, WV
NQ,RB=6,60.; DT,TAU,TT=.2,.4,2400.; KK=300
CH=[('Xe5p+',k) for k in partners(-2)]+[('Xe5p-',k) for k in partners(1)]+[('Xe4d+',k) for k in partners(-3)]+[('Xe4d-',k) for k in partners(2)]
def exact_lda(sy,i,k2,w):
    a=sy.sh[i];Ga,Fa,e=sy.orb[i]; o=np.zeros(len(w))
    for j,x in enumerate(w):
        if e+x/HA>2e-3:
            G,F=continuum(sy.gr,sy.U[i],k2,e+x/HA,sy.c,sy.Z); o[j]=MB*prefac(a,k2)*x/HA*np.sum(sy.gr.w*sy.gr.r*(Ga*G+Fa*F))**2
    return o
def run(name, noise=()):
    sy=build(name,False); d=pickle.load(open(f'data/{name}.pkl','rb')); res={}; regs={}
    for sh,k2 in CH:
        t0=time.time(); i=[j for j,a in enumerate(sy.sh) if a['name']==sh][0]; a=sy.sh[i]; Ga,Fa,_=sy.orb[i]; pre=prefac(a,k2); ea=a['E']
        if k2 not in regs: regs[k2]=Register(sy.gr,sy.VL,k2,NQ,RB,sy.c,sy.Z)
        D=regs[k2]; D.ham(sy.U[i]); E,v=np.linalg.eigh(D.H); S=D.step(DT); q=int(round(TAU/DT))
        lo=max(9.,-ea*HA+.3); hi=(60. if '5p' in sh else 160.); m=(WV>=lo)&(WV<=hi); w=WV[m]; om=w/HA
        r=dict(w=w,E=ea,q=a['q'])
        r['lda_exact']=np.array([p[i][k2][0]*MB if k2 in p[i] else 0. for p in d['part']])[m]
        r['tdlda_exact']=np.array([p[i][k2][1]*MB if k2 in p[i] else 0. for p in d['part']])[m]
        b=D.vec(Ga,Fa); n2=b@b; bb=(b/np.sqrt(n2))[None]
        r['lda_basis']=sigma_lines(E,(v.T@b)**2,1.,ea,pre,om)
        ph,A,B=correl(S,bb,bb,0); M=int(TT/TAU)+1; C=series(ph,A,B,np.arange(M)*q)[:,0,0]
        e,wt=fourier_lines(C,TAU,2e-6); r['lda_2a']=sigma_lines(e,wt,n2,ea,pre,om); r['lines_2a']=(e,wt)
        e,wt=krylov_lines(C,TAU,KK,1e-11,1e-7); r['lda_2b']=sigma_lines(e,wt,n2,ea,pre,om)
        for N in noise:
            for route in ('2a','2b'):
                L=[]
                for seed in range(3):
                    rg=np.random.default_rng(seed)
                    if route=='2a': Cn=shots(C,int(N),rg); e,wt=fourier_lines(Cn,TAU,1e-3,floor=3/np.sqrt(N*M))
                    else: Cn=shots(C[:KK+2],int(N),rg); Cn[0]=1; e,wt=krylov_lines(Cn,TAU,KK,2/np.sqrt(N),1e-5)
                    L.append(sigma_lines(e,wt,n2,ea,pre,om))
                r[f'lda_{route}_{N:.0e}']=np.array(L)
        # many-electron field phi(r,w): compress phi(w)|a> to 8 principal register states
        g=sy.gr; f=np.array([np.interp(g.r,d['x'],p.real,left=0)+1j*np.interp(g.r,d['x'],p.imag,left=0) for p in d['phi'][m]])
        s0=g.r<d['x'][0]; f[:,s0]=g.r[s0]*(d['phi'][m][:,0]/d['x'][0])[:,None]
        Vop=((D.G[:,:g.n]*g.w)*Ga+(D.F[:,:g.n]*g.w)*Fa); Bw=Vop@f.T                 # N x n_w
        r['tdlda_basis']=np.array([sigma_lines(E,abs(v.T@Bw[:,j])**2,1.,ea,pre,om[j:j+1])[0] for j in range(len(w))])
        u,s,vh=np.linalg.svd(np.concatenate([Bw.real,Bw.imag],1),full_matrices=False); rk=8; U8=u[:,:rk]; c=U8.T@Bw
        r['svd_err']=float(np.sqrt((s[rk:]**2).sum()/(s**2).sum()))
        ph,A,B=correl(S,U8.T,U8.T,0); C=series(ph,A,B,np.arange(M)*q)
        e,_=fourier_lines(np.einsum('mii->m',C)/rk,TAU,2e-6); W=fit(C,np.arange(M)*TAU,e)    # lines x 8 x 8
        wn=np.einsum('iw,jw,nij->wn',c.conj(),c,W).real
        r['tdlda_q']=np.array([sigma_lines(e,wn[j],1.,ea,pre,om[j:j+1])[0] for j in range(len(w))])
        x=lambda a_,b_: float(np.median(abs(a_-b_))/np.median(b_))
        res[sh,k2]=r; print(name,sh,k2,f"n2={n2:.3f} LDA: basis/exact {x(r['lda_basis'],r['lda_exact']):.4f} 2a/basis {x(r['lda_2a'],r['lda_basis']):.5f} 2b/basis {x(r['lda_2b'],r['lda_basis']):.5f} | field: basis/exact {x(r['tdlda_basis'],r['tdlda_exact']):.4f} q/basis {x(r['tdlda_q'],r['tdlda_basis']):.4f} svd {r['svd_err']:.4f} {time.time()-t0:.1f}s",flush=True)
    pickle.dump(res,open(f'data/q_{name}.pkl','wb'))
if __name__=='__main__':
    n=sys.argv[1]; run(n,noise=(1e3,1e4,1e5,1e6,1e7) if len(sys.argv)>2 else ())
