
"""Route 3: Xe 5p3/2 and 5p1/2 particle-hole states (15 block-Lanczos pseudo-states, 4 qubits) + one C60 plasmon mode (1 qubit)."""
import os,sys; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle, json, time
from scipy.optimize import curve_fit
from scipy.linalg import eig
from qphoto import *
from run_classical import build, WV
from route1_vqe import vqe, npauli
def model(relativistic=True, name='Xe@C60', plasmon=None):
    sy=build(name if relativistic else name+'_nr',False); g=sy.gr; Rsp=Response(sy); x=Rsp.x
    e=[];d=[];rho=[];hole=[]
    for ih,sh in enumerate(('Xe5p+','Xe5p-')):
        i=[j for j,a in enumerate(sy.sh) if a['name']==sh][0]; a=sy.sh[i]; Ga,Fa,_=sy.orb[i]
        for k2 in partners(a['k']):
            D=Register(g,sy.VL,k2,6,60.,sy.c,sy.Z); D.ham(sy.U[i]); E,v=np.linalg.eigh(D.H)
            G=v.T@D.G[:,:g.n];F=v.T@D.F[:,:g.n]
            occ=[(o[0],o[1]) for b,o in zip(sy.sh,sy.orb) if b['k']==k2]
            po=sum(((G*g.w)@o[0]+(F*g.w)@o[1])**2 for o in occ); keep=(po<.5)&(E<3.)
            s=math.sqrt(a['q']/(2*abs(a['k']))*c1sq(a['k'],k2))
            for n in np.where(keep)[0]:
                p=G[n]*Ga+F[n]*Fa; rho.append(s*p[Rsp.ix]*Rsp.wt); e.append(E[n]-a['E']); d.append(s*np.sum(g.w*g.r*p)/math.sqrt(3)); hole.append(ih)
    e=np.array(e);d=np.array(d);rho=np.array(rho);hole=np.array(hole)
    h=np.diag(e)+rho@Rsp.K@rho.T
    # block Lanczos seeded with the dipole states of the two holes
    Q=np.zeros((len(e),0)); B=np.array([np.where(hole==0,d,0),np.where(hole==1,d,0)]).T
    while Q.shape[1]<15:
        for _ in range(2): B=B-Q@(Q.T@B)
        q,_=np.linalg.qr(B); Q=np.concatenate([Q,q],1)[:,:15]; B=h@q
    hs=Q.T@h@Q; en,U=np.linalg.eigh(hs); return sy,en,U.T@(Q.T@d),(U.T@(Q.T*np.where(hole==0,1,0))*(Q@U).T).sum(1),Rsp
def plasmon_fit(name='Xe@C60'):
    d=pickle.load(open(f'data/{name}.pkl','rb')); sy=build(name,False); i=[j for j,a in enumerate(sy.sh) if a['name']=='Xe5p+'][0]
    r=np.interp(d['x'],sy.gr.r,sy.orb[i][0]**2)*np.gradient(d['x']); m=(d['w']<=60); w=d['w'][m]; y=(d['phi'][m]/d['x'])@r/r.sum()
    from scipy.signal import medfilt
    y=medfilt(y.real,31)+1j*medfilt(y.imag,31); om=w/HA
    f=lambda om,A,O,g: 1-A/(O*O-om*om-1j*g*om); ff=lambda o,A,O,g: np.concatenate([f(om,A,O,g).real,f(om,A,O,g).imag])
    p,_=curve_fit(ff,om,np.concatenate([y.real,y.imag]),p0=[.25,.6,.2]); return p,w,y,f(om,*p)
def analyse(en,dx,O,DP,R=6.7):
    N=16; H1=np.zeros((N,N)); H1[range(1,16),range(1,16)]=en; Z1=np.zeros((N,N)); Z1[0,1:]=Z1[1:,0]=dx
    I=np.eye(N); sx=np.array([[0,1.],[1,0]]); num=np.diag([0,1.]); H=np.kron(np.eye(2),H1)+O*np.kron(num,I)+DP/R**3*np.kron(sx,Z1); mu=np.kron(np.eye(2),Z1)+DP*np.kron(sx,I)
    E,V=np.linalg.eigh(H); ge,gs=vqe(H,5,5,starts=10); ex=[(E[n]-E[0],(V[:,0]@mu@V[:,n])**2,(V[:,0]@np.kron(np.eye(2),Z1)@V[:,n])**2) for n in range(1,32)]
    Gs=[]
    for n in range(1,16): a=np.zeros((N,N)); a[n,0]=1; Gs.append(np.kron(np.eye(2),a))
    Gs.append(np.kron(np.array([[0,0],[1,0.]]),I)); cm=lambda a,b:a@b-b@a
    dc=lambda A,B,C:(cm(cm(A,B),C)+cm(A,cm(B,C)))/2
    def qeom(psi,tda=False):
        n=len(Gs); ev=lambda O_:psi@O_@psi
        M=np.array([[ev(dc(a.T,H,b)) for b in Gs] for a in Gs]);V_=np.array([[ev(cm(a.T,b)) for b in Gs] for a in Gs])
        if tda: w,X=eig(M,V_); X=np.concatenate([X,0*X])
        else:
            Q=np.array([[-ev(dc(a.T,H,b.T)) for b in Gs] for a in Gs]);W=np.array([[-ev(cm(a.T,b.T)) for b in Gs] for a in Gs])
            w,X=eig(np.block([[M,Q],[Q,M]]),np.block([[V_,W],[-W,-V_]]))
        L=[]
        for j in range(len(w)):
            if not np.isfinite(w[j]) or w[j].real<1e-3: continue
            O_=sum(X[a,j].real*Gs[a]-X[n+a,j].real*Gs[a].T for a in range(n)); nn=ev(cm(O_.T,O_))
            if nn>1e-8: L.append((w[j].real,ev(cm(mu,O_))**2/nn))
        return sorted(L)
    hf=np.zeros(32);hf[0]=1
    return dict(E0=E[0],Evqe=ge,exact=ex,qeom=qeom(gs),qeom_hf=qeom(hf),tda=qeom(hf,True),pauli=npauli(H,5))
if __name__=='__main__':
    p,w,y,f=plasmon_fit(); A,O,g=p; Fp=A*6.7**3; DP=math.sqrt(Fp/(2*O)); print('plasmon: Omega %.2f eV, F=%.1f, D=%.2f, gamma %.2f eV'%(O*HA,Fp,DP,g*HA))
    res=dict(plasmon=dict(Omega=O*HA,F=Fp,D=DP,gamma=g*HA))
    for tag,rel in (('relativistic',True),('nonrelativistic',False)):
        sy,en,dx,w32,R_=model(rel); r=analyse(en,dx,O,DP); fr=analyse(en,dx,O,0.); 
        print(tag,'E0 exact %.6f vqe-exact %.1e Ha'%(r['E0'],r['Evqe']-r['E0']),'pauli',r['pauli'])
        print(' levels eV',np.round(en*HA,2),' d^2',np.round(dx**2,3),' 5p3/2 weight',np.round(w32,2))
        bright=[(a*HA,b) for a,b,_ in r['exact'] if b>1e-3][:12]
        near=lambda L,e:min(L,key=lambda t:abs(t[0]*HA-e))
        tab=[]
        for e_,s_ in bright:
            q=near(r['qeom'],e_);h_=near(r['qeom_hf'],e_);t_=near(r['tda'],e_); fr_=near([x[:2] for x in fr['exact']],e_)
            tab.append((e_,s_,q[0]*HA,q[1],h_[0]*HA,h_[1],t_[0]*HA,t_[1],fr_[0]*HA,fr_[1])); print('  exact %.3f %.4f | qEOM(VQE) %.3f %.4f | qEOM(HF) %.3f %.4f | TDA %.3f %.4f | no plasmon %.3f %.4f'%tab[-1])
        res[tag]=dict(en=(en*HA).tolist(),d2=(dx**2).tolist(),w32=w32.tolist(),E0=float(r['E0']),dE=float(r['Evqe']-r['E0']),table=tab,pauli=[int(r['pauli'][0]),float(r['pauli'][1])])
    json.dump(res,open('data/route3.json','w'))
