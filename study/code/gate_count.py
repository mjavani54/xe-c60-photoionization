"""CNOT count of one controlled Trotter step on 6 qubits + 1 ancilla (routes 2a and 2b), compiled with Qiskit.
S = phases(E/2) W phases(m) W^T phases(E/2); only the two diagonal factors need the control, and the half steps of
neighbouring steps merge. Needs qiskit. usage: python code/gate_count.py"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import DiagonalGate, UnitaryGate
cnots=lambda q: transpile(q,basis_gates=['cx','rz','sx','x'],optimization_level=1).count_ops().get('cx',0)
rg=np.random.default_rng(0); W,_=np.linalg.qr(rg.normal(size=(64,64)))          # a general real orthogonal matrix
q=QuantumCircuit(6); q.append(UnitaryGate(W),range(6)); rot=cnots(q)
q=QuantumCircuit(7); q.append(DiagonalGate(list(np.concatenate([np.ones(64),np.exp(1j*rg.uniform(0,6,64))]))),range(7)); dia=cnots(q)
step=2*rot+2*dia
print(f'rotation W: {rot} CNOTs; controlled diagonal: {dia}; one step: {step}')
print(f'route 2a, 12000 steps: {12000*step:.2g}; route 2b, 602 steps: {602*step:.2g}')
