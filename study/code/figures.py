"""Draw the nine figures of the study from results/ and data/ in a plain style.
usage: python code/figures.py ; writes figures_new/. The published versions are in figures/.
Figures 3, 5, 6, 7, 8 and 9 need only the tables and JSON files that come with the repository. Figures 1, 2 and 4 also need the
calculation files data/*.pkl of run_classical.py, run_quantum.py and levels.py; they are skipped when these are missing."""
import csv, json, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qphoto import lorentz, HA
from export_tables import load, partial, quantum, P5, D4
OUT='figures_new'; T={'Xe':'Xe','Xe+':'Xe$^+$','Xe_nr':'Xe, no relativity','Xe@C60':'Xe@C$_{60}$','Xe+@C60':'Xe$^+$@C$_{60}$','Xe@C60+':'Xe@C$_{60}^+$'}
STY={'Xe':('#0072B2','o','-'),'Xe+':('#56B4E9','v','-.'),'Xe@C60':('#D55E00','^','-'),'Xe+@C60':('#7B4F9D','D',':')}
# Xe 4d cross section (eV, Mb) measured by Becker et al., Phys. Rev. A 39, 3902 (1989), Table I
EXPT=np.array([[72.5,3.9],[75.,5.2],[77.5,7.7],[81.,9.6],[85.,13.6],[90.,18.3],[94.5,20.8],[100.,22.1],[110.,17.8],[120.,11.4],[124.,9.2],[130.,6.2],[134.,4.4],[140.,2.98],[145.,1.74],[150.,1.19],[155.,.74],[160.,.75]])
plt.rcParams.update({'font.size':9,'legend.fontsize':7,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
def table(f): return list(csv.DictReader(open(f'results/{f}.csv')))
def columns(f): r=table(f); return {k:np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0]}
def save(fig,name): os.makedirs(OUT,exist_ok=True); fig.savefig(f'{OUT}/{name}.png'); plt.close(fig); print('wrote',f'{OUT}/{name}.png')
def S(n,shells,x,k=1): d=load(n); return np.interp(x,d['w'],sum(lorentz(d['w'],partial(d,s,k),.4) for s in shells))
def Q(n,shells,x): g,y=quantum(load('q_'+n),shells); return np.interp(x,g,lorentz(g,y,.4))
def fig1():
    fig,ax=plt.subplots(1,3,figsize=(7.2,3),layout='constrained')
    for n,a,c,ls in (('Xe',14.5,'k','-'),('Xe_nr',14.5,'C0','--'),('Xe+',23.8,'C1','-.')): e=np.arange(a,60,.1); ax[0].semilogy(e,S(n,P5,e),c=c,ls=ls,label=T[n])
    x=np.arange(16,59,3.); ax[0].plot(x,Q('Xe',P5,x),'ko',mfc='w',ms=4,label='Xe, quantum')
    g=np.arange(74.5,160,.25); ax[1].plot(g,S('Xe',D4,g),'k'); ax[1].plot(g,S('Xe_nr',D4,g),'C0--'); ax[1].plot(g,S('Xe',D4,g,0),'C2:',label='no many-electron field')
    ax[1].plot(*EXPT.T,'C3D',ms=4,label='experiment'); x=np.arange(76,159,6.); ax[1].plot(x,Q('Xe',D4,x),'ko',mfc='w',ms=4); ax[1].set_ylim(0,32)
    for ss,a,b,l,c in ((P5,15.5,60,'5p$_{3/2}$ : 5p$_{1/2}$','C0'),(D4,76,142,'4d$_{5/2}$ : 4d$_{3/2}$','C2')): x=np.arange(a,b,.25); ax[2].plot(x,S('Xe',ss[:1],x)/S('Xe',ss[1:],x),c,label=l)
    for a,t in zip(ax,('5p','4d','Ratio of spin-orbit partners')): a.set_title(t); a.set_xlabel('Photon energy (eV)'); a.legend()
    ax[0].set_ylabel('Cross section (Mb)'); save(fig,'fig1_free_xe')
def fig2():
    fig,ax=plt.subplots(1,3,figsize=(7.2,3),layout='constrained')
    for n,lo,ls,ref in (('Xe',14.5,':',None),('Xe@C60',12.5,'-','Xe'),('Xe+@C60',18.7,'-.','Xe+'),('Xe@C60+',15.6,'--','Xe')):
        e=np.arange(lo,60,.1); l,=ax[0].semilogy(e,S(n,P5,e),ls,label=T[n]); c=l.get_color(); x=np.arange(lo+.5,59,6); g=np.arange(84,142,.25)
        if ref: ax[0].plot(x,Q(n,P5,x),'o',mfc='w',mec=c,ms=4); ax[2].plot(g,S(n,D4,g)/S(ref,D4,g),ls,color=c)
        if n!='Xe@C60+': ax[1].plot(g,S(n,D4,g),ls,color=c)
    for a,t in zip(ax,('5p','4d','4d, caged / free')): a.set_title(t); a.set_xlabel('Photon energy (eV)')
    ax[0].set_ylabel('Cross section (Mb)'); ax[0].legend(); save(fig,'fig2_xe_c60')
def fig3():
    R=table('quantum_accuracy'); fig,ax=plt.subplots(1,3,figsize=(7.2,3.6),layout='constrained')
    for n in ('Xe','Xe@C60'):
        for s in ('5p','4d'):
            for box,k in (('30',':'),('60','-')):
                p=[(int(r['qubits']),float(r['median_error_percent'])) for r in R if (r['test'],r['system'],r['subshell'],r['box_bohr'])==('register',n,s,box) and float(r['fraction_of_energies_covered'])>.99]; ax[0].semilogy(*zip(*p),'o'+k,label=f'{T[n]} {s}, {box} bohr')
            for a,t in ((ax[1],'2a'),(ax[2],'2b')):
                p=[(float(r['shots_per_time_point']),float(r['median_error_percent'])) for r in R if (r['test'],r['system'],r['subshell'])==('shots_'+t,n,s)]; a.loglog(*zip(*p),'o-',label=f'{T[n]} {s}'); a.set_title('Route '+t); a.set_xlabel('Shots per time point')
    ax[0].set_xlabel('Qubits'); ax[0].set_xticks([5,6,7]); ax[0].set_ylabel('Median error (%)'); fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower left',ncols=4,title='Left panel'); ax[1].legend(); save(fig,'fig3_quantum_accuracy')
def fig4():
    fig,ax=plt.subplots(1,2,figsize=(7.2,3),layout='constrained')
    for n,ls in (('Xe','--'),('Xe@C60','-')):
        o=load('pot_'+n); ix={a['name']:i for i,a in enumerate(o.sh)}; ax[0].plot(o.gr.r,o.U[ix['Xe5p+']]*HA,'k'+ls,label=T[n])
        for s,l,c in (('Xe4d+','4d$_{5/2}$','C2'),('Xe5s','5s$_{1/2}$','C4'),('Xe5p+','5p$_{3/2}$','C3')): G,F,_=o.orb[ix[s]]; ax[1].plot(o.gr.r,G**2+F**2,c+ls,label=l if n!='Xe' else None)
    ax[0].set(xlim=(0,16),ylim=(-60,4),xlabel='Radius (bohr)',ylabel='Potential felt by 5p$_{3/2}$ (eV)'); ax[1].set(xlim=(0,8),xlabel='Radius (bohr)',ylabel='Radial density (1/bohr)'); ax[0].legend(); ax[1].legend(); save(fig,'fig4_xe_potential')
def fig5():
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained'); R=table('xe_levels'); names=['Xe_nr','Xe','Xe+','Xe@C60','Xe+@C60']
    for j,n in enumerate(names):
        for w,c,m,dx in (('s1/2','C4','o',0),('p1/2','C0','s',-.1),('p3/2','C3','^',.1)):
            r=[x for x in R if (x['system'],x['wave'],x['qubits'],x['level'],x['blocked'])==(n,w,'5','1',str('@' in n))][0]; y=float(r['scf_Ha'])*HA
            ax[0].plot([j-.33,j+.33],[y,y],c='.4',lw=1); ax[0].plot(j+dx,float(r['E_vqe_Ha'])*HA,m,c=c,ms=5,label=w if j==0 else None)
    ax[0].set_xticks(range(5),[T[n].replace(', ',',\n') for n in names],fontsize=7); ax[0].set_ylabel('Level energy (eV)'); ax[0].legend(title='VQE, 5 qubits')
    for f,l,c,ls in (('Xe_5p32','Xe 5p$_{3/2}$','#0072B2','-'),('Xe_4d52','Xe 4d$_{5/2}$','#009E73','--'),('Xe+_5p32',T['Xe+']+' 5p$_{3/2}$','#56B4E9','-.'),('Xe@C60_5p32',T['Xe@C60']+' 5p$_{3/2}$','#D55E00','-'),('Xe+@C60_5p32',T['Xe+@C60']+' 5p$_{3/2}$','#7B4F9D',':')):
        ax[1].semilogy(np.maximum(json.load(open(f'data/shots_{f}.json'))['trace'][0],1e-15),c=c,ls=ls,label=l)
    ax[1].set(xlabel='L-BFGS iteration',ylabel='Energy error (hartree)'); ax[1].legend(); save(fig,'fig5_xe_levels')
def shot_rows(n,orb='5p3/2'): return [r for r in table('xe_shots') if r['system']==n and r['orbital']==orb and r['start']=='random' and ('@' not in n or float(r['blocking_shift_Ha'])==3)]
def many_rows(n,orb='5p3/2'):
    """200 SPSA runs per point from random starting angles; caged levels with the 3 Ha blocking shift"""
    return [x for x in table('xe_spsa_many_runs') if x['system']==n and x['orbital']==orb and x['start']=='random' and (float(x['blocking_shift_Ha'])==3 if '@' in n else True)]
def wilson(k,n,z=1.96):
    """95 % confidence interval of a share k/n"""
    p=k/n; c=(p+z*z/2/n)/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return max(c-h,0.),min(c+h,1.)
def fig6():
    fig,ax=plt.subplots(1,3,figsize=(7.2,3.2),layout='constrained')
    for j,(n,orb,c,m,ls) in enumerate([(n,'5p3/2',*STY[n]) for n in STY]+[('Xe','4d5/2','#009E73','s','--')]):
        sp={float(x['shots_per_setting']):1e3*float(x['spread_of_200_estimates_Ha']) for x in shot_rows(n,orb)}; k=sorted(sp); ax[0].loglog(k,[sp[i] for i in k],c=c,marker=m,ls=ls,ms=4,label=f'{T[n]} {orb}')
        R=many_rows(n,orb); N=sorted({float(x['shots_per_setting']) for x in R}); e=np.array([[1e3*float(x['energy_error_Ha']) for x in R if float(x['shots_per_setting'])==i] for i in N]); x=np.array(N)*10**(.07*(j-2)); q=np.percentile(e,[25,50,75],axis=1)
        ax[1].errorbar(x,q[1],yerr=[q[1]-q[0],q[2]-q[1]],c=c,marker=m,ls=ls,ms=4,lw=1); w=100*(e<=1.6).mean(1); ci=100*np.array([wilson(i,e.shape[1]) for i in (e<=1.6).sum(1)])
        ax[2].errorbar(x,w,yerr=[np.maximum(w-ci[:,0],0),np.maximum(ci[:,1]-w,0)],c=c,marker=m,ls=ls,ms=4,lw=1)
    for a in ax: a.set_xscale('log'); a.set_xlabel('Shots per measurement setting')
    ax[1].set_yscale('log'); [a.axhline(1.6,c='.4',ls='--',lw=.8) for a in ax[:2]]
    ax[0].set_ylabel('Spread of the sampled energy (mHa)'); ax[1].set_ylabel('Energy error after SPSA (mHa)'); ax[2].set_ylabel('Runs within 1.6 mHa (%)'); fig.legend(loc='outside lower center',ncol=5); save(fig,'fig6_xe_shots')
def fig7():
    fig,ax=plt.subplots(1,3,figsize=(7.2,3),layout='constrained'); R=table('xe_route2c_10starts')
    for j,(n,(c,m,ls)) in enumerate(STY.items()):
        cu=np.array(json.load(open(f"data/shots_{n}_5p32{'_shift_3' if '@' in n else ''}.json"))['infidelity_curve']); ax[0].loglog(cu[:,0],100*cu[:,4],c=c,ls=ls); r=[x for x in many_rows(n) if float(x['shots_per_setting'])==1e6]
        ax[0].plot([float(x['infidelity']) for x in r],[100*float(x['summed_abs_cross_section_error']) for x in r],m,c=c,mfc='none',ms=2.4,mew=.5)
        for a,f in ((ax[1],2.),(ax[2],.5)):
            e=sorted({float(x['photon_eV']) for x in R if x['system']==n}); y=[[100*abs(float(x['rel_error'])) for x in R if x['system']==n and float(x['fwhm_eV'])==f and float(x['photon_eV'])==w] for w in e]; md=np.median(y,1)
            a.errorbar(np.array(e)+(j-1.5)*.95,md,yerr=[md-np.min(y,1),np.max(y,1)-md],c=c,marker=m,ms=3.6,ls='',lw=.8,label=T[n])
    ax[0].axhline(5,c='.4',ls='--',lw=.8); ax[0].set(xlabel='Infidelity of the orbital',ylabel='Cross-section error (%)',title='Route 1')
    for a,t in ((ax[1],'Route 2c, 2 eV width'),(ax[2],'Route 2c, 0.5 eV width')): a.set(yscale='log',ylim=(5e-6,1e2),xlabel='Photon energy (eV)',title=t); a.axhline(1,c='.4',ls='--',lw=.8)
    ax[1].set_ylabel('Solver error (%)'); ax[1].legend(); save(fig,'fig7_xe_routes')
TH={'5p':{'Xe':13.84,'Xe+':22.94,'Xe@C60':11.74,'Xe+@C60':18.03},'5s':{'Xe':25.40,'Xe+':34.85,'Xe@C60':23.46,'Xe+@C60':30.56},'4d':{'Xe':72.73,'Xe+':82.79,'Xe@C60':70.94,'Xe+@C60':78.54}}   # thresholds, eV
def fig8():
    c=columns('cross_sections'); E=c['photon_energy_eV']; fig,ax=plt.subplots(3,2,figsize=(7.2,8.4),sharex='row',sharey='row',layout='constrained')
    for i,(s,hi,step) in enumerate((('5p',60,4),('5s',70,0),('4d',142,6))):
        for j,pair in enumerate((('Xe','Xe@C60'),('Xe+','Xe+@C60'))):
            a=ax[i,j]; a.set_title(f'{T[pair[0]]}, {s} electrons')
            for n,col,ls,l in zip(pair,('#222222','#D55E00'),('--','-'),('free','inside C$_{60}$')):
                y=c[f'{n}:5s:classical'] if s=='5s' else c[f'{n}:{s}+:classical']+c[f'{n}:{s}-:classical']; m=(E>=TH[s][n]+.8)&(E<=hi); a.plot(E[m],y[m],c=col,ls=ls,label=l)
                if step: q=c[f'{n}:{s}_total:quantum_2a']; x=np.arange(E[m&np.isfinite(q)].min(),hi,step); k=[abs(E-e).argmin() for e in x]; a.plot(E[k],q[k],'s' if '@' not in n else 'o',mfc='w',mec=col,ms=4.5,label=l+', quantum')
            if s=='4d': a.set_ylim(0,31); a.set_xlabel('Photon energy (eV)')
            else: a.set_yscale('log')
        ax[i,0].set_ylabel('Cross section (Mb)')
    ax[0,0].legend(); save(fig,'fig8_xe_cross_sections')
def fig9():
    c=columns('xe_total_cross_sections'); x=c['photon_energy_eV']; fig,ax=plt.subplots(2,2,figsize=(7.2,6.4),sharex=True,sharey='row',layout='constrained'); f=lambda n: c[n+':all_electrons_absorption_Mb']; e=lambda n: c[n+':Xe_electrons_5p+5s+4d_Mb']
    for j,n in enumerate(('Xe','Xe+')):
        ax[0,j].semilogy(x,e(n),'k--',label='free'); ax[0,j].semilogy(x,e(n+'@C60'),c='#D55E00',label='inside C$_{60}$'); ax[0,j].set_title(T[n]+' electrons only')
        ax[1,j].semilogy(x,f('C60')+f(n),c='#0072B2',ls=':',label='empty C$_{60}$ + free '+T[n]); ax[1,j].semilogy(x,f(n+'@C60'),c='#D55E00',label=T[n+'@C60']); ax[1,j].set_title(T[n]+' and C$_{60}$ electrons'); ax[1,j].set_xlabel('Photon energy (eV)')
        for a in ax[:,j]: a.legend()
    ax[0,0].set_ylabel('Photoionization (Mb)'); ax[1,0].set_ylabel('Photoabsorption (Mb)'); save(fig,'fig9_xe_total_cross_sections')
if __name__=='__main__':
    for f in (fig1,fig2,fig3,fig4,fig5,fig6,fig7,fig8,fig9):
        try: f()
        except FileNotFoundError as e: plt.close('all'); print('skipped',f.__name__+': missing',e.filename)
