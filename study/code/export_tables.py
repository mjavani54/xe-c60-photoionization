"""Collect the raw results in data/ into the CSV tables of the study.
usage: python code/export_tables.py [folder]    (default: results_new, so that the published tables in results/ stay as they are)
A table whose raw files are missing is skipped with a message."""
import csv, glob, json, os, pickle, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from qphoto import lorentz, MB
OUT=sys.argv[1] if len(sys.argv)>1 else 'results_new'
P5,D4=['Xe5p+','Xe5p-'],['Xe4d+','Xe4d-']; SH=P5+D4+['Xe5s']; FW=.4       # Lorentzian full width, eV
SYST=['Xe','Xe+','Xe_nr','Xe@C60','Xe+@C60','Xe@C60+','Xe@C60_nr']
load=lambda f: pickle.load(open(f'data/{f}.pkl','rb'))
num=lambda v: '' if isinstance(v,float) and np.isnan(v) else f'{v:.5g}' if isinstance(v,(float,np.floating)) else v
def write(name,head,rows):
    os.makedirs(OUT,exist_ok=True)
    with open(f'{OUT}/{name}','w',newline='') as f: c=csv.writer(f); c.writerow(head); c.writerows([[num(v) for v in r] for r in rows])
    print('wrote',f'{OUT}/{name}',len(rows),'rows')
def partial(d,sh,k=1):
    """cross section (Mb) of one subshell; k = 0 independent electrons, 1 with the many-electron field"""
    i=d['ids'][d['names'].index(sh)]; return np.array([sum(x[k] for x in p[i].values())*MB if p[i] else 0. for p in d['part']])
def quantum(q,shells,field='tdlda_q'):
    """sum of the quantum channels of some subshells on the union of their photon energies"""
    g=np.unique(np.concatenate([v['w'] for (s,_),v in q.items() if s in shells])); y=np.zeros(len(g))
    for (s,_),v in q.items():
        if s in shells: y+=np.interp(g,v['w'],v[field],left=0)
    return g,y
def cross_sections():
    x=np.concatenate([np.arange(13.,60.01,.25),np.arange(70.,160.01,.5)]); head=['photon_energy_eV']; col=[x]
    for n in SYST:
        d=load(n)
        for s in SH: head.append(f'{n}:{s[2:]}:classical'); col.append(np.interp(x,d['w'],lorentz(d['w'],partial(d,s),FW)))
        if os.path.exists(f'data/q_{n}.pkl'):
            q=load('q_'+n)
            for t,ss in (('5p',P5),('4d',D4)): g,y=quantum(q,ss); head.append(f'{n}:{t}_total:quantum_2a'); col.append(np.interp(x,g,lorentz(g,y,FW),left=np.nan,right=np.nan))
    write('cross_sections.csv',head,np.array(col).T.tolist())
def total_cross_sections():
    x=np.round(np.arange(12,142.01,.25),2); wf=np.arange(9,160.01,.1); head=['photon_energy_eV']; col=[x]; sel=np.arange(len(wf))
    def broad(w,y):
        y=np.interp(wf,w,y); dw=np.gradient(wf); K=(FW/2)/((x[:,None]-wf)**2+(FW/2)**2)*dw; return (K@y)/K.sum(1)
    for n in ('Xe','Xe+','Xe@C60','Xe+@C60','C60'):
        t=load('tot_'+n)
        if n!='C60':
            y=broad(t['w'],sum(v for k,v in t['part'].items() if '4p' not in k)); y[x<-t['allE']['Xe5p-']+.8]=np.nan
            head.append(n+':Xe_electrons_5p+5s+4d_Mb'); col.append(y)
        head.append(n+':all_electrons_absorption_Mb'); col.append(broad(t['w'],t['tot']))
    write('xe_total_cross_sections.csv',head,np.array(col).T.tolist())
def accuracy_table():
    """relative errors of the summed 5p or 4d cross section, in percent, at all energies more than 1 eV above the start of the
    deeper channel. register: finite register against exact continuum; shots: noisy against noiseless register (three seeds);
    both one-electron and unbroadened. many_electron_2a: with the screened field, against the exact channels, 0.4 eV broadening."""
    rows=[]; med=lambda a,b,m: 100*abs(a/b-1)[m]
    def window(q,ss): g=quantum(q,ss,'w')[0]; return g,g>max(v['w'][0] for (s,_),v in q.items() if s in ss)+1+1e-6
    if os.path.exists('data/register_size.pkl'):
        res=load('register_size')
        for n in ('Xe','Xe@C60'):
            for t,ss in (('5p',P5),('4d',D4)):
                for box in (15.,30.,60.):
                    for nq in (4,5,6,7):
                        q={k[3:]:dict(w=v[0],exact=v[1],reg=v[2]) for k,v in res.items() if k[:3]==(n,box,nq)}; g,m=window(q,ss); a,b=quantum(q,ss,'reg')[1],quantum(q,ss,'exact')[1]
                        rows.append(['register',n,t,nq,int(box),'',np.median(med(a,b,m)),'','',np.mean(a[m]>0)])
    for n in ('Xe','Xe@C60'):
        q=load('q_'+n)
        for t,ss in (('5p',P5),('4d',D4)):
            g,m=window(q,ss); b=quantum(q,ss,'lda_basis')[1]
            for r in ('2a','2b'):
                for N in (1e3,1e4,1e5,1e6,1e7):
                    f=f'lda_{r}_{N:.0e}'
                    if f not in next(iter(q.values())): continue
                    x=[np.median(med(quantum({k:{**v,f:v[f][i]} for k,v in q.items()},ss,f)[1],b,m)) for i in range(3)]; rows.append(['shots_'+r,n,t,6,60,int(N),np.mean(x),min(x),max(x),1])
    for n in ('Xe','Xe+','Xe@C60','Xe+@C60','Xe@C60+'):
        q=load('q_'+n)
        for t,ss in (('5p',P5),('4d',D4)):
            g,m=window(q,ss); e=med(lorentz(g,quantum(q,ss)[1],FW),lorentz(g,quantum(q,ss,'tdlda_exact')[1],FW),m); rows.append(['many_electron_2a',n,t,6,60,'noiseless',np.median(e),'',e.max(),1])
    write('quantum_accuracy.csv',['test','system','subshell','qubits','box_bohr','shots_per_time_point','median_error_percent','min_percent','max_percent','fraction_of_energies_covered'],rows)
def levels_table():
    rows=[]
    for n in ('Xe','Xe+','Xe@C60','Xe+@C60','Xe@C60+','Xe_nr','Xe@C60_nr'): rows+=json.load(open(f'data/levels_{n}.json'))
    k=list(rows[0]); w=lambda v: f'{v:.12g}' if isinstance(v,float) else v
    # blocked matrices: the lowest state is the Xe level, compared with the self-consistent level; the others have no reference
    for r in rows:
        if r['blocked']: r['E_exact_Ha']=r['scf_Ha'] if r['level']==1 else None
    write('xe_levels.csv',k+['vqe_minus_diag','diag_minus_exact'],[['' if r[c] is None else w(r[c]) for c in k]+[w(r['E_vqe_Ha']-r['E_diag_Ha']),'' if r['E_exact_Ha'] is None else w(r['E_diag_Ha']-r['E_exact_Ha'])] for r in rows])
def shots_table():
    rows=[]
    for f in sorted(glob.glob('data/shots_*.json'))+sorted(glob.glob('data/warm_*.json')):
        d=json.load(open(f)); n,orb=d['case'].split()[:2]; warm='warm_' in f; shift=(3. if 'shift 3' in d['case'] else 10.) if '@' in n else ''
        ref=json.load(open(f.replace('warm_','shots_')))
        for r in d['runs']:
            sd=[z['sd'] for z in ref['runs'] if z['shots']==r['shots']][0]
            for i,s in enumerate(r['spsa']): rows.append([n,orb,shift,'lowest basis state' if warm else 'random',ref['norm'],ref['settings'],r['shots'],sd,i+1,s['err'],s['infid'],s['sigma_err'],s['area_err']])
    write('xe_shots.csv',['system','orbital','blocking_shift_Ha','start','norm_Ha','settings','shots_per_setting','spread_of_200_estimates_Ha','run','spsa_energy_error_Ha','infidelity','median_rel_cross_section_error','summed_abs_cross_section_error'],rows)
if __name__=='__main__':
    for f in (cross_sections,total_cross_sections,accuracy_table,levels_table,shots_table):
        try: f()
        except FileNotFoundError as e: print('skipped',f.__name__+': missing',e.filename)
