"""relc60: relativistic photoionization of heavy atoms, free and inside C60, with matching Fortran and Python programs
and simulated quantum algorithms (relc60.quantum)."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')   # one energy per process is faster
from .run import (read_input, write_input, run_ground_state, run_photoionization, read_levels, read_cross_sections,
                  read_state, make_system, build_fortran)
from .dirac import HA, Grid, System
