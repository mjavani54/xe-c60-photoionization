"""Route 2c repeated with 10 independent sets of random starting angles per system (same systems, energies and
optimizer settings as route2c.py). usage: python code/route2c_seeds.py ; needs data/pot_*.pkl from levels.py;
writes results_new/xe_route2c_10starts.csv"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from route2c import *
import csv
from multiprocessing import Pool
def one(job,n=5,L=6,RBOX=30.):
    name,seed=job; o=pickle.load(open(f'data/pot_{name}.pkl','rb')); i=[j for j,a in enumerate(o.sh) if a['name']=='Xe5p+'][0]; a=o.sh[i]
    D=Register(o.gr,o.VL,-3,n,RBOX,o.c,54.); H=D.ham(o.U[i]); b=D.vec(o.orb[i][0],o.orb[i][1]); b=(b/np.linalg.norm(b)).astype(complex); rg=np.random.default_rng(1000+seed); out=[]
    for fw in (2.,.5):
        x0=None
        for w in np.arange(20. if name=='Xe' else 25.,66.,5.)[:10]:
            A=(H-(a['E']+(w+.5j*fw)/HA)*np.eye(1<<n)).astype(complex); ex=np.linalg.solve(A,b); best=None
            for st in ([x0] if x0 is not None else [])+[rg.uniform(-np.pi,np.pi,2*n*(L+1)) for _ in range(3)]:
                r=minimize(lambda z: cost(z,n,L,A,b),st,jac=True,method='L-BFGS-B',options=dict(maxiter=3000,maxfun=6000,ftol=1e-15,gtol=1e-9))
                if best is None or r.fun<best.fun: best=r
            x0=best.x; u=cstate(best.x,n,L); y=A@u; x=np.vdot(y,b)/np.vdot(y,y)*u; e=np.vdot(b,x).imag/np.vdot(b,ex).imag-1; sv=np.linalg.svd(A,compute_uv=False)
            out.append(dict(system=name,fwhm_eV=fw,photon_eV=float(w),start_set=seed,condition=float(sv[0]/sv[-1]),cost=float(best.fun),rel_error=float(e),exact_response=float(np.vdot(b,ex).imag)))
    return out
if __name__=='__main__':
    os.makedirs('results_new',exist_ok=True)
    with Pool(4) as p: rows=sum(p.map(one,[(n,s) for n in ('Xe','Xe+','Xe@C60','Xe+@C60') for s in range(10)],chunksize=1),[])
    with open('results_new/xe_route2c_10starts.csv','w',newline='') as f:
        c=csv.DictWriter(f,rows[0].keys()); c.writeheader(); c.writerows(rows)
