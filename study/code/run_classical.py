
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle, time
from rresponse import *
GR=dict(r0=1e-6,rmax=40,a=0.02,b=0.03)
SYS={ # name: (cage, occupations of the atom, electrons in the C60 HOMO, c)
 'Xe':(0,{},None,C0),'Xe+':(0,{'Xe5p+':3},None,C0),'Xe_nr':(0,{},None,1e5),
 'Xe@C60':(1,{},None,C0),'Xe+@C60':(1,{'Xe5p+':3},None,C0),'Xe@C60+':(1,{},9,C0),'Xe@C60_nr':(1,{},None,1e5)}
def build(name,verbose=True):
    cage,qA,qC,c=SYS[name]; gr=Grid(**GR)
    if cage: return confined('Xe',gr,qA=qA,qC=qC,c=c,verbose=verbose)[2]
    return System('Xe',gr=gr,qA=qA,c=c).scf(verbose=verbose)
WV=np.concatenate([np.arange(9.,60.,0.1),np.arange(60.,160.1,0.5)])
SHELLS=['Xe5p+','Xe5p-','Xe5s','Xe4d+','Xe4d-']
if __name__=='__main__':
    os.makedirs('data',exist_ok=True)
    for n in (sys.argv[1:] or SYS):
        t=time.time(); sy=build(n); R=Response(sy,eta=0.1/HA)
        ids=[i for i,a in enumerate(sy.sh) if a['name'] in SHELLS]
        out=scan(R,WV,ids)
        pickle.dump(dict(w=WV,x=R.x,ids=ids,names=[sy.sh[i]['name'] for i in ids],E=[a['E'] for a in sy.sh],allnames=[a['name'] for a in sy.sh],
             q=[a['q'] for a in sy.sh],phi=np.array([o['phi'] for o in out]).astype(np.complex64),tot=np.array([o['tot'] for o in out]),lda=np.array([o['lda'] for o in out]),
             part=[o['part'] for o in out]),open(f'data/{n}.pkl','wb'))
        print(n,{a['name']:round(a['E']*HA,3) for a in sy.sh if a['name'] in SHELLS+['Cp5+','Cs9+']},'maxorth',max([a.get('orth',0) for a in sy.sh]),round(time.time()-t),'s',flush=True)
