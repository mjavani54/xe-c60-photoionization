# The study

These are the scripts that produced the numbers in the paper, kept as they were run. Only the scripts that collect tables and draw
figures were rewritten as one file each. The `relc60` package in the folder above is the cleaned version of the same methods; start there to learn them.

| Folder | Contents |
|---|---|
| `code/` | all scripts |
| `data/` | raw results of the quantum runs as JSON; large calculation files (`*.pkl`) also land here and are not stored in git |
| `results/` | published tables |
| `figures/` | published figures |

## Repeat everything

Install the package first (see the main README). Then, from this folder:

```
./run_all.sh                 # everything
./run_all.sh levels shots    # only some steps, in the given order
```

New tables go to `results_new/` and new figures to `figures_new/`, so the published ones stay unchanged. The JSON files in `data/` are
overwritten; `git checkout data` restores them.

| Step | Script | Makes | Time on 4 cores |
|---|---|---|---|
| `classical` | `run_classical.py` | self-consistent fields, partial cross sections | 9 min |
| `totals` | `totals.py` | total cross sections | 7 min |
| `quantum` | `run_quantum.py` | routes 2a and 2b, with shot noise for Xe and Xe@C60 | 1 min |
| `register` | `register_size.py` | error against number of qubits and box radius | 1 min |
| `route1` | `route1_vqe.py` | VQE orbitals on 3 to 5 qubits | 2 min |
| `route3` | `route3_qeom.py` | quantum equation of motion with the plasmon | 3 min |
| `levels` | `levels.py` | levels with VQE and VQD | 1 min |
| `shots` | `levels_shots.py`, `levels_shots_warm.py` | sampled energies and SPSA | 2 min |
| `route2c` | `route2c.py`, `route2c_seeds.py` | variational linear response, ten sets of random starts | 4 min |
| `tables` | `export_tables.py` | CSV files | seconds |
| `figures` | `figures.py` | the nine figures in a plain style | seconds |

Order matters: `quantum`, `register` and `route3` need `classical`; `shots` and `route2c` need `levels`.
Without any calculation, `python code/figures.py` already draws figures 3 and 5 to 9 from the stored results.
`python code/gate_count.py` prints the CNOT counts of routes 2a and 2b.

## How closely a rerun agrees

The whole study was rerun from a clean copy of this repository. Against the published tables:

- energy levels agree to 1e-10 relative, total cross sections to better than 1e-3;
- partial cross sections agree to better than 1e-3, except 5p and 5s of Xe@C60 near 51 eV, where a narrow resonance changes them by up to 0.6 %;
- errors of the quantum routes without shot noise agree to 0.2 % of their value;
- with shot noise, route 2b agrees to 0.6 %; single entries of route 2a moved by up to 40 % of their value at 1000 shots, because rounding can change the random draw.
- route 2c and the VQE orbitals of route 1 gave the same numbers.

**The SPSA results do not repeat run by run.** The signs of the orthogonalized basis functions depend on the linear-algebra library. The
Hamiltonian is equivalent, but its Pauli terms, and so the random draws, change (the 1-norm moves by up to 2 %). Each case has only three
runs, so medians and counts shift. Examples, published and rerun:

| Quantity | Published | Rerun |
|---|---|---|
| Spread of the energy, Xe 5p3/2, 10⁶ shots (mHa) | 0.41 | 0.41 |
| SPSA error, Xe 5p3/2, 10⁶ shots, median (mHa) | 0.18 | 0.39 |
| SPSA error, Xe⁺ 5p3/2, 10⁶ shots, median (mHa) | 0.73 | 1.99 |
| SPSA error, Xe@C60 5p3/2, shift 3 Ha, 10⁶ shots, median (mHa) | 3.12 | 2.59 |
| Caged runs within 1.6 mHa, shift 3 Ha | 2 of 24 | 5 of 24 |
| Xe 4d5/2 runs within 1.6 mHa, started from the lowest basis state | 6 of 12 | 2 of 12 |

The pattern holds: free 5p is easiest, the caged levels are harder, and 4d5/2 fails from random starts. Use many more runs before you quote a success rate.

## Tables

- `cross_sections.csv`: photon energy in eV, partial cross sections in Mb, broadened by 0.4 eV. `_nr` marks the nonrelativistic limit; `+` and `-` after a subshell mean j = l+1/2 and j = l-1/2; `quantum_2a` is route 2a on 6 qubits.
- `xe_total_cross_sections.csv`: sum of 5p, 5s and 4d, and the absorption of all electrons, cage included.
- `xe_levels.csv`: levels in hartree, exact and from VQE and VQD on 4 and 5 qubits.
- `xe_shots.csv`: spread of sampled energies and results of SPSA. Cross-section errors are fractions, not percent.
- `quantum_accuracy.csv`: errors of the quantum routes in percent.
- `xe_route2c_10starts.csv`: route 2c; `rel_error` is a fraction.

The measured 4d cross section drawn in figure 1 is from Becker et al., Phys. Rev. A 39, 3902 (1989), Table I.
