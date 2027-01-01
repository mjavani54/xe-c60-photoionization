
"""SPSA again, started from the computational-basis state of lowest energy (the diagonal of H is known classically;
for the free atom this is the LDA orbital) with first steps of 0.02 rad in place of 0.2 rad."""
import sys; sys.path.insert(0,'code')
from levels_shots import *
def go(case):
    name,k,block=CASES[case]; o=pickle.load(open(f'data/pot_{name}.pkl','rb')); n=4; L=CIR[n]; p=Problem(o,k,n,block); ev,vec=np.linalg.eigh(p.H); S=Sampler(p.H,n)
    j=int(np.argmin(np.diag(p.H))); x0=np.zeros(n*(L+1)); th=[t for t in range(1)]
    for q in range(n):
        if j>>q&1: x0[L*n+q]=np.pi
    assert abs(state(x0,n,L)[j])>1-1e-12
    a=-o.sh[p.i]['E']*HA; w=np.arange(max(a+2,14. if '5p' in case else 80.),60. if '5p' in case else 140.,2.); s0=sigma(o,p,vec[:,0],w); out=dict(case=case,start_err=float(p.H[j,j]-ev[0]),start_infid=float(1-vec[j,0]**2),start_sigma=float(np.median(abs(sigma(o,p,np.eye(16)[j],w)/s0-1))),runs=[])
    print(case,'start err %.2f mHa infid %.1e sigma %.1f%%'%(1e3*out['start_err'],out['start_infid'],100*out['start_sigma']))
    for N in (10**3,10**4,10**5,10**6):
        R=[]
        for seed in range(3):
            rg=np.random.default_rng(200+seed); c=.1; g=[]
            for _ in range(25):
                d=rg.choice([-1.,1.],len(x0)); g.append(abs(S.energy(state(x0+c*d,n,L),N,rg)-S.energy(state(x0-c*d,n,L),N,rg))/(2*c))
            x=state(spsa(S,n,L,N,rg,x0=x0,a=0.02*151**0.602/np.mean(g)),n,L); sg=sigma(o,p,x,w); R.append(dict(area_err=float(np.sum(abs(sg-s0))/np.sum(s0)),err=float(x@p.H@x-ev[0]),infid=float(1-(x@vec[:,0])**2),sigma_err=float(np.median(abs(sigma(o,p,x,w)/s0-1)))))
        out['runs'].append(dict(shots=N,spsa=R)); print(case,N,[(round(1e3*r['err'],3),'%.1e'%r['infid'],round(100*r['sigma_err'],1)) for r in R],flush=True)
    json.dump(out,open('data/warm_'+case.replace(' ','_').replace('/','')+'.json','w'))
go(sys.argv[1])
