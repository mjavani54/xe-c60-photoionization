"""How the one-electron cross section depends on the number of qubits and on the box radius (rows "register" of
results/quantum_accuracy.csv). Needs data/Xe.pkl and data/Xe@C60.pkl. usage: python code/register_size.py ; writes data/register_size.pkl"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from run_quantum import *
if __name__=='__main__':
    res={}
    for name in ('Xe','Xe@C60'):
        sy=build(name,False); d=pickle.load(open(f'data/{name}.pkl','rb'))
        for RBOX in (15.,30.,60.):
            for n in (4,5,6,7):
                regs={}
                for sh,k2 in CH:
                    i=[j for j,a in enumerate(sy.sh) if a['name']==sh][0]; a=sy.sh[i]; ea=a['E']
                    if k2 not in regs: regs[k2]=Register(sy.gr,sy.VL,k2,n,RBOX,sy.c,sy.Z)
                    D=regs[k2]; E,v=np.linalg.eigh(D.ham(sy.U[i])); lo=max(9.,-ea*HA+.3); hi=(60. if '5p' in sh else 160.); m=(WV>=lo)&(WV<=hi); w=WV[m]
                    b=D.vec(sy.orb[i][0],sy.orb[i][1]); ex=np.array([p[i][k2][0]*MB if k2 in p[i] else 0. for p in d['part']])[m]
                    res[name,RBOX,n,sh,k2]=(w,ex,sigma_lines(E,(v.T@b)**2,1.,ea,prefac(a,k2),w/HA))
                print(name,RBOX,n,flush=True)
    pickle.dump(res,open('data/register_size.pkl','wb'))
