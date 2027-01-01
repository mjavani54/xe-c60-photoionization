# Photoionization of Xe and Xe⁺, free and inside C60, with quantum algorithms

All code behind the study "Relativistic photoionization of Xe and Xe⁺, free and inside C60, with quantum algorithms":
the Dirac equation for the atom and the cage, the many-electron cross sections, and the simulated quantum algorithms.

The repository has two parts:

| Part | Use it to |
|---|---|
| **`relc60` package** (`fortran/`, `python/`, `examples/`, `tests/`, `notebooks/`) | learn the method and run your own calculations; Fortran and Python versions give the same numbers |
| **`study/`** | repeat the study: the scripts that produced the published numbers, with their results and figures |

## Quick start

You need Python 3.10 or newer and the gfortran compiler. gfortran comes with `apt install gfortran` (Ubuntu) or `brew install gcc` (macOS).
On Windows, use WSL.

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
make -C fortran
pytest                         # 14 tests, about 2 minutes
```

Then open the tutorial. It runs in about 2 minutes:

```
pip install jupyterlab
jupyter lab notebooks/tutorial.ipynb
```

The tutorial covers the input file, the energy levels, the cross sections with and without the many-electron field, Fortran
against Python, grid convergence, and every quantum route. Its outputs are saved in the file, so you can also read it on GitHub without running it.

On a Mac, `-fopenmp` needs the real gfortran from Homebrew. If the Fortran photoionization program stops with a segmentation fault, set `OMP_STACKSIZE=64M`.

## Run one calculation

From Python, with either backend:

```python
from pathlib import Path
from relc60 import run_ground_state, run_photoionization
Path('out').mkdir(exist_ok=True)
E = run_ground_state('examples/inputs/xe_c60.nml', 'out', backend='fortran')     # hartree
X = run_photoionization('examples/inputs/xe_c60.nml', 'out', backend='fortran')  # cross sections in Mb
print(E['Xe5p+'], X['photon_eV'], X['Xe5p+_rtdlda'])
```

From the shell (the output folder must exist):

```
mkdir -p out
fortran/ground_state    examples/inputs/xe_c60.nml out
fortran/photoionization examples/inputs/xe_c60.nml out
```

There is one input file for each system in `examples/inputs/`:

| File | System |
|---|---|
| `xe.nml`, `xe_plus.nml` | free Xe and Xe⁺ |
| `xe_c60.nml` | Xe@C60 |
| `xe_plus_c60.nml` | Xe⁺@C60, hole on Xe |
| `xe_c60_plus.nml` | Xe@C60⁺, hole on the cage |

To change a system, edit a copy of its file. `atom` can also be `'H'`, `'Ar'`, `'Kr'`, or `''` for the empty cage.
`holes` and `cage_holes` remove electrons, and `c = 1.0e5` switches relativity off.
Both backends write `levels.dat`, `potential.dat`, `ground_state.bin` and `cross_sections.dat`.

Shell names: `Xe5p+` is 5p3/2 and `Xe5p-` is 5p1/2. Cage shells are `Cs0` to `Cs9+` (σ band) and `Cp0` to `Cp5+` (π band).

## Where each method is

| Method | Package file | Study script |
|---|---|---|
| Dirac equation, self-consistent field, C60 cage | `fortran/dirac_solver.f90`, `python/relc60/dirac.py` | `rdirac.py` |
| Many-electron response (relativistic time-dependent LDA) | `fortran/response.f90`, `python/relc60/response.py` | `rresponse.py` |
| Qubit basis and Hamiltonian | `python/relc60/quantum/register.py` | `qphoto.py` |
| VQE, VQD, Pauli terms, sampling, SPSA | `python/relc60/quantum/vqa.py`, `levels.py` | `vqa.py`, `levels.py`, `levels_shots.py`, `spsa_many.py` |
| Route 1: VQE orbital | `python/relc60/quantum/routes.py` | `route1_vqe.py` |
| Route 2a: time evolution; 2b: Krylov | `python/relc60/quantum/routes.py` | `run_quantum.py` |
| Route 2c: variational linear response | `python/relc60/quantum/response2c.py` | `route2c.py`, `route2c_seeds.py` |
| Route 3: quantum equation of motion with the plasmon | `python/relc60/quantum/routes.py` | `route3_qeom.py` |

To repeat the study itself, see [study/README.md](study/README.md).

## Limits

- All quantum circuits are simulated on a classical computer. Only shot noise is included, not gate errors, and no quantum advantage is claimed.
- The cage is a smooth spherical shell with the atom at its center. It has no carbon atoms and no vibrations.
- Xe⁺ is a spherical average over its open 5p shell.
- Above about 142 eV, 4p excitations make the cage-to-free ratios unreliable.
