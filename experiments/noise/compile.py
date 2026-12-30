"""Fit the circuits of experiments/qubits16 onto an IBM Heron chip and save them with that chip's error rates.

    python compile.py      # needs qiskit and qiskit-ibm-runtime -> results/circuits.json

Everything else in this folder reads circuits.json, so only this step needs Qiskit. The chip is FakeKingston, the calibration
snapshot of ibm_kingston that ships with qiskit-ibm-runtime. Nothing is sent to IBM.

The last entangling ring is not run on the chip, because it only relabels the measured bits. A CZ ring leaves every <Z> as
it is, and a CNOT ring turns each into a product of measured bits, which costs nothing to compute afterwards. `cz_full` is
the CZ circuit with that ring left in, as a check.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CIRCUITS = [(k, n) for k in ('cz', 'noent') for n in (4, 8, 16)] + [('cnot', 4), ('cnot', 8), ('cz_full', 16)]
TRIES = 100                 # layouts tried per circuit; the one with the lowest expected error is kept


def logical(kind, n):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    x, w = ParameterVector('x', n), ParameterVector('w', 2 * n)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(x[q], q)
    for q in range(n):
        qc.rx(w[q], q)
    if kind != 'noent':
        for q in range(n):
            (qc.cx if kind == 'cnot' else qc.cz)(q, (q + 1) % n)
    for q in range(n):
        qc.rx(w[n + q], q)
    if kind == 'cz_full':
        for q in range(n):
            qc.cz(q, (q + 1) % n)
    qc.measure_all()
    return qc, list(x) + list(w)


def expected_error(tq, target):
    """-log of the chance that no gate and no readout fails."""
    s = 0.
    for ins in tq.data:
        if ins.operation.name in ('sx', 'x', 'cz', 'measure'):
            s -= np.log1p(-min(target[ins.operation.name][tuple(tq.find_bit(q).index for q in ins.qubits)].error, .999))
    return s


def linear(angle, params):
    """An angle a + b * parameter as [a, index, b]; the index is null for a fixed angle."""
    if not getattr(angle, 'parameters', None):
        return [float(angle), None, 0.]
    (p,) = angle.parameters
    a, b = float(angle.bind({p: 0.})), float(angle.bind({p: 1.}))
    assert abs(float(angle.bind({p: 2.})) - (2 * b - a)) < 1e-9
    return [a, params.index(p), b - a]


def export(kind, n, backend):
    from qiskit import transpile
    target, props = backend.target, backend.properties()
    qc, params = logical(kind, n)
    tried = [transpile(qc, backend, optimization_level=3, seed_transpiler=s) for s in range(TRIES)]
    scores = [expected_error(t, target) for t in tried]
    tq = tried[int(np.argmin(scores))]
    ops, measured = [], {}
    for ins in tq.data:
        name, phys = ins.operation.name, tuple(tq.find_bit(q).index for q in ins.qubits)
        if name == 'measure':
            measured[tq.find_bit(ins.clbits[0]).index] = phys[0]
        elif name == 'rz':
            ops.append(['rz', phys, linear(ins.operation.params[0], params)])
        elif name != 'barrier':
            ops.append([name, phys, target[name][phys].duration, target[name][phys].error])
    used = sorted({p for o in ops for p in o[1]} | set(measured.values()))
    at = {p: i for i, p in enumerate(used)}
    return {'kind': kind, 'n': n, 'physical': used, 'measured': [at[measured[k]] for k in range(n)],
            'cz': sum(o[0] == 'cz' for o in ops), 'expected_error': round(min(scores), 4), 'median_expected_error': round(float(np.median(scores)), 4),
            'T1': [props.t1(p) for p in used], 'T2': [min(props.t2(p), 2 * props.t1(p)) for p in used],
            'p10': [props.qubit_property(p)['prob_meas1_prep0'][0] for p in used],
            'p01': [props.qubit_property(p)['prob_meas0_prep1'][0] for p in used],
            'ops': [[o[0], [at[p] for p in o[1]], *o[2:]] for o in ops]}


if __name__ == '__main__':
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    backend = FakeKingston()
    out = {'chip': backend.name, 'calibration': str(backend.properties().last_update_date), 'circuits': []}
    for kind, n in CIRCUITS:
        c = export(kind, n, backend)
        out['circuits'].append(c)
        print(kind, n, 'CZ gates', c['cz'], 'qubits used', len(c['physical']), 'expected error', c['expected_error'], '(median', c['median_expected_error'], ')', flush=True)
    with open(os.path.join(HERE, 'results', 'circuits.json'), 'w') as f:
        f.write(json.dumps(out).replace('{"kind"', '\n{"kind"').replace('"ops": ', '\n "ops": ') + '\n')
