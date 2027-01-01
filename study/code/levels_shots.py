
"""Shot noise: spread of sampled VQE energies, SPSA on sampled energies, and what the noisy orbitals do to the
5p cross section (route 1 of the photoionization study). 4 qubits."""
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from levels import *
CASES={'Xe 5p3/2':('Xe',-2,False),'Xe 4d5/2':('Xe',-3,False),'Xe+ 5p3/2':('Xe+',-2,False),'Xe@C60 5p3/2':('Xe@C60',-2,10.),'Xe+@C60 5p3/2':('Xe+@C60',-2,10.),
       'Xe@C60 5p3/2 shift 3':('Xe@C60',-2,3.),'Xe+@C60 5p3/2 shift 3':('Xe+@C60',-2,3.)}   # last entry: blocking shift (Ha) or False
def sigma(o, p, x, w):
    """LDA cross section (Mb) of register state x with exact continuum waves"""
    G,F=p.orbital(x); a=o.sh[p.i]; gr=o.gr; m=min(gr.n,p.g.n); t=np.zeros(len(w))
    for k2 in partners(p.k):
        for j,e in enumerate(w):
            g,f=continuum(gr,o.U[p.i],k2,a['E']+e/HA,o.c,54.); t[j]+=MB*prefac(a,k2)*e/HA*np.sum((gr.w*gr.r*g)[:m]*G[:m]+(gr.w*gr.r*f)[:m]*F[:m])**2
    return t
def run(case):
    name,k,block=CASES[case]; o=pickle.load(open(f'data/pot_{name}.pkl','rb')); n=4; L=CIR[n]; p=Problem(o,k,n,bool(block),shift=float(block)); ev,vec=np.linalg.eigh(p.H)
    E,X,tr,TH=levels(p.H,n,L,4,trace=True); S=Sampler(p.H,n); out=dict(case=case,norm=S.norm,settings=len(S.G),trace=[list(map(float,t-e)) for t,e in zip(tr,[ev[0]]*4)],E=list(map(float,ev[:4])),exact_1shot_sd=float(np.sqrt(S.exact_var(X[0]))),runs=[])
    if block:
        for sh in (1.,3.,10.): 
            q=Problem(o,k,n,True,shift=sh); s=Sampler(q.H,n); e,v=np.linalg.eigh(q.H); out[f'shift_{sh:g}']=dict(E=float(e[0]),norm=s.norm,sd=float(np.sqrt(s.exact_var(v[:,0]))))
    a=-o.sh[p.i]['E']*HA; w=np.arange(max(a+2,14. if '5p' in case else 80.),60. if '5p' in case else 140.,2.); G0,F0,_=o.orb[p.i]; ref=np.zeros(len(w))
    for k2 in partners(k):
        for j,e in enumerate(w):
            g,f=continuum(o.gr,o.U[p.i],k2,o.sh[p.i]['E']+e/HA,o.c,54.); ref[j]+=MB*prefac(o.sh[p.i],k2)*e/HA*np.sum(o.gr.w*o.gr.r*(g*G0+f*F0))**2
    s0=sigma(o,p,vec[:,0],w); out['w']=list(w); out['sigma_noiseless']=list(s0); out['sigma_exact']=list(ref); out['noiseless_median']=float(np.median(abs(s0/ref-1)))
    rg=np.random.default_rng(1); mix=[]
    for ep in (1e-6,1e-5,1e-4,1e-3,1e-2):
        r=[]; ra=[]
        for _ in range(20):
            c=rg.normal(size=p.dim-1); x=np.sqrt(1-ep)*vec[:,0]+np.sqrt(ep)*vec[:,1:p.dim]@(c/np.linalg.norm(c)); sg=sigma(o,p,x,w); r.append(np.median(abs(sg/s0-1))); ra.append(np.sum(abs(sg-s0))/np.sum(s0))
        mix.append((ep,float(np.median(r)),float(min(r)),float(max(r)),float(np.median(ra)),float(min(ra)),float(max(ra))))
    out['infidelity_curve']=mix; print(case,'norm',round(S.norm,2),'mix',[(m[0],round(100*m[1],2),round(100*m[4],2)) for m in mix],flush=True)
    for N in (10**3,10**4,10**5,10**6):
        es=np.array([S.energy(X[0],N,rg) for _ in range(200)]); R=[]
        for seed in range(3):
            x=state(spsa(S,n,L,N,np.random.default_rng(100+seed)),n,L); sg=sigma(o,p,x,w); R.append(dict(area_err=float(np.sum(abs(sg-s0))/np.sum(s0)),err=float(x@p.H@x-ev[0]),infid=float(1-(x@vec[:,0])**2),sigma_err=float(np.median(abs(sigma(o,p,x,w)/s0-1)))))
        out['runs'].append(dict(shots=N,sd=float(es.std(ddof=1)),bias=float(es.mean()-ev[0]),spsa=R))
        print(case,N,'sd %.2f mHa'%(1e3*es.std(ddof=1)),'bias %.2f'%(1e3*(es.mean()-ev[0])),[(round(1e3*r['err'],3),'%.1e'%r['infid'],round(100*r['sigma_err'],1),round(100*r['area_err'],1)) for r in R],flush=True)
    json.dump(out,open('data/shots_'+case.replace(' ','_').replace('/','')+'.json','w'))
if __name__=='__main__': run(sys.argv[1])
