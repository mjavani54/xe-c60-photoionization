"""One interface to both programs: the same input file and the same output files with backend='python' or 'fortran'."""
import os, re, struct, subprocess, multiprocessing as mp
from pathlib import Path
import numpy as np
from .dirac import Grid, System, HA, C0
from .response import Response, confined

DEFAULTS = {
    'system': dict(atom='Xe', holes=0., cage=False, cage_holes=0., c=C0),
    'grid': dict(r0=1e-6, rmax=40., a=0.02, b=0.03),
    'scf_control': dict(tol=1e-11, mix=0.35, maxit=200),
    'photo': dict(emin=14., emax=60., de=1., eta_ev=0.1, ecut=45., rlow=1e-3, dec=2, shells=[]),
}
OUTER = {'H': 'H1s', 'Ar': 'Ar3p+', 'Kr': 'Kr4p+', 'Xe': 'Xe5p+', '': ''}


def read_input(path):
    """read a Fortran namelist input file; groups and values left out keep their defaults"""
    text = re.sub(r'!.*', '', Path(path).read_text())
    par = {g: dict(v) for g, v in DEFAULTS.items()}
    for name, body in re.findall(r'&(\w+)(.*?)\n\s*/', text, re.S):
        for key, val in re.findall(r"(\w+)\s*=\s*((?:'[^']*'|[^=\n'])*?(?=\s*,?\s*\w+\s*=|\s*$|\n))", body.replace('\r', ''), re.S):
            v = [x.strip().strip("'").strip() for x in val.strip().rstrip(',').split(',')]
            old = par[name.lower()][key.lower()]
            if isinstance(old, bool): new = v[0].lower().strip('.').startswith('t')
            elif isinstance(old, list): new = v
            elif isinstance(old, str): new = v[0]
            else: new = type(old)(float(v[0].lower().replace('d', 'e')))
            par[name.lower()][key.lower()] = new
    return par


def write_input(path, **groups):
    """write an input file, for example write_input('a.nml', system=dict(atom='Xe', cage=True))"""
    f = lambda v: ('.true.' if v else '.false.') if isinstance(v, bool) else repr(v) if isinstance(v, (int, float, str)) else ', '.join(repr(x) for x in v)
    out = ''
    for g, d in DEFAULTS.items():
        d = {**d, **groups.get(g, {})}
        out += f'&{g}\n' + ''.join(f'  {k} = {f(v)}\n' for k, v in d.items() if v != []) + '/\n'
    Path(path).write_text(out)
    return path


def make_system(par):
    """the self-consistent ground state as a System object"""
    p = par['system']; gr = Grid(**par['grid']); k = par['scf_control']; atom = p['atom'] or None
    qA = {OUTER[p['atom']]: {'H': 1., 'Ar': 4., 'Kr': 4., 'Xe': 4.}[p['atom']]-p['holes']} if atom and p['holes'] else {}
    if atom and p['cage']:
        return confined(atom, gr, qA=qA, qC=10.-p['cage_holes'] if p['cage_holes'] else None, c=p['c'], ctl=k)[2]
    return System(atom, cage=p['cage'], gr=gr, qA=qA, qC=10.-p['cage_holes'] if p['cage_holes'] else None, c=p['c']).scf(**k)


def write_state(sy, out):
    out = Path(out); g = sy.gr
    with open(out/'ground_state.bin', 'wb') as f:
        f.write(struct.pack('<iidd', g.n, len(sy.sh), sy.c, float(sy.Z)))
        for x in (g.r, g.rp, g.w, sy.VL, sy.rad): f.write(np.asarray(x, '<f8').tobytes())
        for a, U, (G, F, e) in zip(sy.sh, sy.U, sy.orb):
            f.write(a['name'].ljust(8).encode()+struct.pack('<iiiidd', a['k'], a['nod'], a['site'] == 'C', 0, a['q'], a['E']))
            for x in (U, G, F): f.write(np.asarray(x, '<f8').tobytes())
    with open(out/'levels.dat', 'w') as f:
        f.write('# shell kappa nodes occupation energy_hartree energy_eV\n')
        for a in sy.sh: f.write(f"{a['name']:8s}{a['k']:5d}{a['nod']:5d}{a['q']:10.4f}{a['E']:24.14f}{a['E']*HA:24.14f}\n")
    np.savetxt(out/'potential.dat', np.c_[g.r, sy.VL, sy.rad], fmt='%24.16e', header='r_bohr lda_potential_hartree radial_density')


def read_state(out):
    """System object from ground_state.bin, whichever program wrote it"""
    b = (Path(out)/'ground_state.bin').read_bytes(); n, ns, c, Z = struct.unpack_from('<iidd', b); o = 24
    def arr():
        nonlocal o
        x = np.frombuffer(b, '<f8', n, o).copy(); o += 8*n; return x
    sy = System.__new__(System); g = Grid.__new__(Grid); g.n = n; g.r, g.rp, g.w = arr(), arr(), arr(); g.r0 = g.r[0]
    sy.gr, sy.c, sy.Z, sy.xc, sy.point, sy.sic = g, c, Z, 'GL', False, True; sy.VL, sy.rad = arr(), arr(); sy.sh, sy.U, sy.orb = [], [], []
    for _ in range(ns):
        nm = b[o:o+8].decode().strip(); k, nod, cage, _, q, E = struct.unpack_from('<iiiidd', b, o+8); o += 40
        sy.U.append(arr()); G, F = arr(), arr(); sy.orb.append((G, F, E))
        sy.sh.append(dict(name=nm, k=k, l=k if k > 0 else -k-1, nod=nod, q=q, E=E, site='C' if cage else 'A'))
    sy.U = np.array(sy.U); sy.E = np.array([a['E'] for a in sy.sh]); return sy


_JOB = None
def _energy(w):
    R, ids = _JOB; phi, tot, lda = R.field(w/HA); row = [w, tot*28.0028, lda*28.0028]
    for i in ids: sig, beta = R.shell(i, w/HA, phi); row += [*sig, *beta]
    return row


def fortran_folder():
    d = os.environ.get('RELC60_FORTRAN') or Path(__file__).resolve().parents[2]/'fortran'
    return Path(d)


def build_fortran():
    """compile the Fortran programs with make (needs gfortran)"""
    subprocess.run(['make', '-C', str(fortran_folder())], check=True, capture_output=True)


def _fortran(program, inp, out):
    exe = fortran_folder()/program
    if not exe.exists(): build_fortran()
    env = {**os.environ, 'OMP_STACKSIZE': os.environ.get('OMP_STACKSIZE', '64M')}
    subprocess.run([str(exe), str(inp), str(out)], check=True, env=env, capture_output=True)


def run_ground_state(inp, out, backend='python'):
    """self-consistent ground state; writes levels.dat, potential.dat, ground_state.bin to the folder out"""
    Path(out).mkdir(parents=True, exist_ok=True)
    if backend == 'fortran': _fortran('ground_state', inp, out)
    elif backend == 'python': write_state(make_system(read_input(inp)), out)
    else: raise ValueError(backend)
    return read_levels(out)


def run_photoionization(inp, out, backend='python', processes=None):
    """cross sections and asymmetry parameters from the ground state in the folder out; writes cross_sections.dat"""
    global _JOB
    if backend == 'fortran': _fortran('photoionization', inp, out)
    elif backend == 'python':
        p = read_input(inp)['photo']; sy = read_state(out)
        R = Response(sy, dec=p['dec'], rlow=p['rlow'], ecut=p['ecut'], eta=p['eta_ev']/HA)
        ids = [i for s in p['shells'] for i, a in enumerate(sy.sh) if a['name'] == s]
        w = p['emin']+np.arange(int((p['emax']-p['emin'])/p['de']+1e-6)+1)*p['de']; _JOB = (R, ids); np_ = processes or os.cpu_count()
        if np_ > 1:
            with mp.get_context('fork').Pool(np_) as pool: rows = pool.map(_energy, w)
        else: rows = [_energy(x) for x in w]
        head = 'photon_eV total_rtdlda_Mb total_lda_Mb '+' '.join(f"{sy.sh[i]['name']}_{t}" for i in ids for t in ('lda', 'rtdlda', 'beta_lda', 'beta_rtdlda'))
        np.savetxt(Path(out)/'cross_sections.dat', rows, fmt='%24.15e', header=head)
    else: raise ValueError(backend)
    return read_cross_sections(out)


def read_levels(out):
    """{shell: energy in hartree}"""
    return {l.split()[0]: float(l.split()[4]) for l in open(Path(out)/'levels.dat') if not l.startswith('#')}


def read_cross_sections(out):
    """{column name: array}"""
    f = Path(out)/'cross_sections.dat'; names = open(f).readline().strip('# \n').split()
    return dict(zip(names, np.atleast_2d(np.loadtxt(f)).T))
