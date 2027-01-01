"""SPSA on sampled energies, many independent runs per case (levels_shots.py and levels_shots_warm.py have three each).
Same matrices, circuit, optimizer and seeds: run 1 to 3 here are the three runs of those scripts on the same machine.
Needs data/pot_*.pkl from levels.py. usage: python code/spsa_many.py [runs, default 200] ; writes results_new/xe_spsa_many_runs.csv"""
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import csv
from multiprocessing import Pool
from levels_shots import *
WARM=['Xe 5p3/2','Xe 4d5/2','Xe+ 5p3/2','Xe@C60 5p3/2','Xe+@C60 5p3/2','Xe@C60 5p3/2 shift 3','Xe+@C60 5p3/2 shift 3']
SHOTS=(10**3,10**4,10**5,10**6); N4,L4=4,CIR[4]; _C={}
def setup(case):
    """matrix, sampler, exact state, and the dipole amplitudes of the 16 basis functions at each photon energy"""
    if case in _C: return _C[case]
    name,k,block=CASES[case]; o=pickle.load(open(f'data/pot_{name}.pkl','rb')); p=Problem(o,k,N4,bool(block),shift=float(block)); ev,vec=np.linalg.eigh(p.H)
    a=o.sh[p.i]; gr=o.gr; m=min(gr.n,p.g.n); w=np.arange(max(-a['E']*HA+2,14. if '5p' in case else 80.),60. if '5p' in case else 140.,2.); D=[]
    for k2 in partners(k):
        for e in w:
            g,f=continuum(gr,o.U[p.i],k2,a['E']+e/HA,o.c,54.); D.append(np.sqrt(MB*prefac(a,k2)*e/HA)*((p.X_G[:,:m]*(gr.w*gr.r*g)[:m]).sum(1)+(p.X_F[:,:m]*(gr.w*gr.r*f)[:m]).sum(1)))
    D=np.array(D); sg=lambda x: ((D@x)**2).reshape(-1,len(w)).sum(0); _C[case]=(p,Sampler(p.H,N4),ev[0],vec[:,0],sg); return _C[case]
def one(job):
    case,start,N,run=job; p,S,e0,v0,sg=setup(case)
    if start=='random': x=spsa(S,N4,L4,N,np.random.default_rng(100+run))
    else:
        j=int(np.argmin(np.diag(p.H))); x0=np.zeros(N4*(L4+1)); rg=np.random.default_rng(200+run); c=.1; g=[]
        for q in range(N4):
            if j>>q&1: x0[L4*N4+q]=np.pi
        for _ in range(25): d=rg.choice([-1.,1.],len(x0)); g.append(abs(S.energy(state(x0+c*d,N4,L4),N,rg)-S.energy(state(x0-c*d,N4,L4),N,rg))/(2*c))
        x=spsa(S,N4,L4,N,rg,x0=x0,a=0.02*151**0.602/np.mean(g))
    x=state(x,N4,L4); s0=sg(v0); s=sg(x); name,_,block=CASES[case]
    return [name,case.split()[1],block or '',start,N,run+1,float(x@p.H@x-e0),float(1-(x@v0)**2),float(np.median(abs(s/s0-1))),float(abs(s-s0).sum()/s0.sum())]
if __name__=='__main__':
    R=int(sys.argv[1]) if len(sys.argv)>1 else 200; t0=time.time()
    jobs=[(c,s,N,r) for s,cs in (('random',list(CASES)),('lowest basis state',WARM)) for c in cs for N in SHOTS for r in range(R)]
    with Pool() as P: rows=P.map(one,jobs,chunksize=max(1,min(25,R)))
    os.makedirs('results_new',exist_ok=True)
    with open('results_new/xe_spsa_many_runs.csv','w',newline='') as f:
        c=csv.writer(f); c.writerow(['system','orbital','blocking_shift_Ha','start','shots_per_setting','run','energy_error_Ha','infidelity','median_rel_cross_section_error','summed_abs_cross_section_error']); c.writerows([[f'{v:.6g}' if isinstance(v,float) else v for v in r] for r in rows])
    print(len(rows),'runs in',round(time.time()-t0),'s')
