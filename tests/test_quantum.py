"""Checks of the simulated quantum part."""
import numpy as np, pytest
from pathlib import Path
from relc60 import HA
from relc60.response import partners
from relc60.quantum import vqa, routes, levels, response2c
INP = Path(__file__).parents[1]/'examples'/'inputs'


@pytest.fixture(scope='session')
def xe(): return levels.potentials(INP/'xe.nml')
@pytest.fixture(scope='session')
def caged(): return levels.potentials(INP/'xe_c60.nml')


def test_pauli_and_gradient():
    rg = np.random.default_rng(0); H = rg.normal(size=(16, 16)); H = H+H.T; t = rg.normal(size=24)
    assert abs(vqa.pauli_matrix(vqa.pauli(H, 4))-H).max() < 1e-12
    e, g = vqa.energy_grad(t, 4, 5, H); h = 1e-6
    num = [(vqa.energy_grad(t+h*x, 4, 5, H)[0]-vqa.energy_grad(t-h*x, 4, 5, H)[0])/(2*h) for x in np.eye(24)]
    assert np.allclose(num, g, atol=1e-7)


def test_ansatz_is_qiskits():
    lib = pytest.importorskip('qiskit.circuit.library'); from qiskit.quantum_info import Statevector
    t = np.random.default_rng(1).normal(size=24); q = lib.real_amplitudes(4, reps=5, entanglement='reverse_linear').assign_parameters(t)
    assert abs(Statevector(q).data-vqa.state(t, 4, 5)).max() < 1e-12


def test_levels_free(xe):
    r = levels.solve(xe, -2, 4)
    assert abs(r['E_vqe']-r['E_matrix']).max() < 1e-10            # VQE + VQD against diagonalisation
    assert abs(r['E_matrix']-r['E_exact']).max() < 2e-4            # 16 functions against the radial equation
    assert abs(r['E_exact'][0]*HA+12.328) < 2e-3


def test_blocking(caged):
    free = levels.solve(caged, -2, 4, block=False); r = levels.solve(caged, -2, 4, block=True)
    assert free['cavity'][0] < .5 and r['cavity'][0] > .9          # blocking makes 5p3/2 the ground state
    assert abs(r['E_vqe'][0]-caged.sh[r['problem'].i]['E']) < 3e-4


def test_routes(xe):
    om = np.arange(16., 50., 2.)/HA; ref = routes.exact(xe, 'Xe5p+', om)
    s1, _, _ = routes.route1(xe, 'Xe5p+', om, 5); assert np.median(abs(s1/ref-1)) < .02
    s2 = sum(routes.route2a(xe, 'Xe5p+', k, om) for k in partners(-2)); assert np.median(abs(s2/ref-1)) < .02
    s3 = sum(routes.route2b(xe, 'Xe5p+', k, om) for k in partners(-2)); assert np.median(abs(s3/ref-1)) < .02
    c = routes.route2c(xe, 'Xe5p+', -3, np.array([35., 45.])/HA)
    assert max(abs(x['value']/x['exact']-1) for x in c) < .01
