"""Total cross sections: the full RTDLDA response (all active electrons, cage included) and every open Xe subshell.
Settings of run_classical.py (eta = 0.1 eV), with 4p added. usage: python code/totals.py names..."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from run_classical import *
WV=np.concatenate([np.arange(9.,90.,0.1),np.arange(90.,160.1,0.5)])   # finer than run_classical.py from 60 to 90 eV
SH=SHELLS+['Xe4p+','Xe4p-']
for n in sys.argv[1:]:
    t=time.time()
    sy=System(None,cage=True,gr=Grid(**GR),c=C0).scf(verbose=False) if n=='C60' else build(n,False)
    R=Response(sy,eta=0.1/HA); ids=[i for i,a in enumerate(sy.sh) if a['name'] in SH]; out=scan(R,WV,ids)
    pickle.dump(dict(w=WV,tot=np.array([o['tot'] for o in out]),lda=np.array([o['lda'] for o in out]),names=[sy.sh[i]['name'] for i in ids],E=[sy.sh[i]['E']*HA for i in ids],
        part={sy.sh[i]['name']:summed(out,i,1) for i in ids},allE={a['name']:a['E']*HA for a in sy.sh}),open(f'data/tot_{n}.pkl','wb')); print(n,round(time.time()-t),'s',flush=True)
