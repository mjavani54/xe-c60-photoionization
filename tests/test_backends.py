"""Fortran and Python must agree, and both must reproduce stored and analytic results."""
import numpy as np, pytest, shutil
from pathlib import Path
import relc60 as r
from relc60.response import partners, continuum_phase
INP = Path(__file__).parents[1]/'examples'/'inputs'
needs_fortran = pytest.mark.skipif(shutil.which('gfortran') is None, reason='gfortran not installed')


@pytest.fixture(scope='session', autouse=True)
def compiled():
    if shutil.which('gfortran'): r.build_fortran()


def both(tmp, base, **photo):
    par = r.read_input(INP/base); par['photo'].update(photo); f = r.write_input(tmp/'in.nml', **par); out = {}
    for b in ('python', 'fortran'): out[b] = (r.run_ground_state(f, tmp/b, b), r.run_photoionization(f, tmp/b, b))
    return out


@needs_fortran
@pytest.mark.parametrize('name', ['xe', 'xe_plus', 'xe_c60', 'xe_plus_c60', 'xe_c60_plus'])
def test_backends_agree(tmp_path, name):
    o = both(tmp_path, name+'.nml', emin=18., emax=90., de=24.); (L, X), (M, Y) = o['python'], o['fortran']
    assert L.keys() == M.keys() and max(abs(L[k]-M[k]) for k in L) < 1e-10        # hartree
    for k in X: assert np.allclose(X[k], Y[k], rtol=1e-8, atol=1e-8 if 'beta' in k else 0), k


@needs_fortran
def test_fortran_reads_python_state(tmp_path):
    par = r.read_input(INP/'xe.nml'); par['photo'].update(emin=30., emax=30.); f = r.write_input(tmp_path/'a.nml', **par)
    r.run_ground_state(f, tmp_path, 'python'); x = r.run_photoionization(f, tmp_path, 'fortran'); y = r.run_photoionization(f, tmp_path, 'python')
    assert np.allclose(x['Xe5p+_rtdlda'], y['Xe5p+_rtdlda'], rtol=1e-9)


def test_hydrogen(tmp_path):
    f = r.write_input(tmp_path/'h.nml', system=dict(atom='H'))
    c = r.dirac.C0; exact = c*c*(np.sqrt(1-1/c**2)-1)                              # Dirac 1s, point nucleus
    assert abs(r.run_ground_state(f, tmp_path)['H1s']-exact) < 2e-9


def test_xenon_levels(tmp_path):
    L = r.run_ground_state(INP/'xe.nml', tmp_path)
    for k, v in {'Xe5p+': -12.328, 'Xe5p-': -13.838, 'Xe5s': -25.397, 'Xe4d+': -70.580, 'Xe4d-': -72.728}.items(): assert abs(L[k]*r.HA-v) < 2e-3


def test_beta_nonrelativistic_limit(tmp_path):
    """c = 1e5: beta of Ar 3p equals the Cooper-Zare formula with the same radial integrals and phases, and 3s gives 2"""
    f = r.write_input(tmp_path/'ar.nml', system=dict(atom='Ar', c=1e5), photo=dict(emin=30., emax=50., de=10., shells=['Ar3p+', 'Ar3p-', 'Ar3s']))
    r.run_ground_state(f, tmp_path); X = r.run_photoionization(f, tmp_path, processes=1); sy = r.read_state(tmp_path)
    i = [j for j, a in enumerate(sy.sh) if a['name'] == 'Ar3p+'][0]; G, F, e = sy.orb[i]
    for j, w in enumerate((30., 40., 50.)):
        R, ph = {}, {}
        for l, k in ((0, -1), (2, -3)): g, f_, ph[l] = continuum_phase(sy.gr, sy.U[i], k, e+w/r.HA, sy.c); R[l] = np.sum(sy.gr.w*sy.gr.r*(G*g+F*f_))
        # Cooper-Zare for l = 1; the phases here hold -l*pi/2, which turns the sign of the interference term
        cz = (6*R[2]**2+12*R[2]*R[0]*np.cos(ph[2]-ph[0]))/(3*(R[0]**2+2*R[2]**2))
        assert abs(X['Ar3p+_beta_lda'][j]-cz) < 1e-5
        assert abs(X['Ar3p-_beta_lda'][j]-X['Ar3p+_beta_lda'][j]) < 1e-4
    ok = X['photon_eV'] > 35; assert np.allclose(X['Ar3s_beta_lda'][ok], 2, atol=1e-5)
