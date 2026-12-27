"""Step 8 (noise): trained raw-pixel VQCs evaluated under an IBM Heron (ibm_kingston) noise model.

Why not simulate the routed physical circuit directly: the 8-qubit CNOT ring is not native on
heavy-hex, so the transpiled circuit touches 12 physical qubits (60 CZ for 24 CNOT), and a
12-qubit density-matrix run per test image (tens of thousands of images) is too slow here. Instead:

1. transpile the circuit once to FakeKingston (opt. level 3, fixed seed) to get the physical
   qubits, the routed CZ count and the circuit duration;
2. simulate the logical 8-qubit circuit (density matrix, qiskit-aer) with a noise model built from
   the calibration data of those physical qubits:
     * RY: depolarising with 2 x (sx error) + thermal relaxation over 2 sx pulses;
     * CNOT: 2-qubit depolarising with the routed cost, error 1 - (1 - mean CZ error)^(CZ / CNOT),
       + thermal relaxation over the same number of CZ pulses on both qubits;
     * idle: thermal relaxation (T1, T2 of each qubit) for the rest of each layer's duration;
     * readout: the qubit's assignment errors P(1|0), P(0|1).
   RZ is virtual on IBM hardware (no error).
3. scale: every error rate (gate errors, 1/T1, 1/T2, readout) multiplied by `scale`. Scale 2 is
   included because our ibm_kingston / ibm_fez runs (QML_Quantum_States, Dec 2026) lost about twice
   the signal per qubit pair that their calibration-based models predicted.

<Z_i> is estimated from `shots` shots and fed to the trained Linear(8, 4) readout. Also reported:
shot noise only (no device noise), a per-qubit readout rescaling of <Z_i>, and a per-qubit
gain correction of <Z_i> fitted on 200 validation images (as a calibration run would).

usage: [SHARD=k/W] python step8_noise.py <cfg> [shots]   (run_noise.sh runs one pinned shard per core)
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from step8_confirm import CONFIGS, OUT, job_data  # noqa: E402

N_CAL = 200
SCALES = [float(s) for s in os.environ.get('SCALES', '1,2').split(',')]


def build_circuit(n_features, n=8, layers=3, idle=False):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    m = -(-n_features // n)
    x = ParameterVector('x', n * m)
    w = ParameterVector('w', layers * n * 3)
    qc = QuantumCircuit(n)
    for l in range(layers):
        for q in range(n):
            for j in range(m):
                (qc.ry if j % 2 == 0 else qc.rz)(x[q * m + j], q)
        for q in range(n):
            phi, theta, omega = (w[(l * n + q) * 3 + k] for k in range(3))
            qc.rz(phi, q); qc.ry(theta, q); qc.rz(omega, q)
        for q in range(n):
            qc.cx(q, (q + 1) % n)
        if idle:
            for q in range(n):
                qc.id(q)
    qc.measure_all()
    return qc, x, w, m


def device_params(n_features, n=8, layers=3):
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    backend = FakeKingston()
    qc, _, _, m = build_circuit(n_features)
    tq = transpile(qc, backend, optimization_level=3, seed_transpiler=7)
    phys = [int(p) for p in tq.layout.final_index_layout()]
    used = set()
    for ins in tq.data:
        if ins.operation.name not in ('barrier', 'measure'):
            used |= {tq.find_bit(q).index for q in ins.qubits}
    props, target = backend.properties(), backend.target
    cz = [v.error for k, v in target['cz'].items() if k[0] in used and k[1] in used and v is not None]
    n_cz = tq.count_ops().get('cz', 0)
    meas = target['measure'][(phys[0],)].duration
    return {
        'backend': backend.name, 'physical_qubits': phys, 'active_qubits': sorted(used), 'cz_count': int(n_cz),
        'cz_per_cnot': n_cz / (n * layers), 'cz_error_mean': float(np.mean(cz)),
        'cz_time': target['cz'][next(iter(target['cz']))].duration,
        'sx_error': [target['sx'][(p,)].error for p in phys], 'sx_time': target['sx'][(phys[0],)].duration,
        'T1': [props.t1(p) for p in phys], 'T2': [props.t2(p) for p in phys],
        'p10': [props.qubit_property(p)['prob_meas1_prep0'][0] for p in phys],
        'p01': [props.qubit_property(p)['prob_meas0_prep1'][0] for p in phys],
        'duration_no_meas': tq.estimate_duration(target, 's') - meas, 'depth': tq.depth(), 'm': m,
    }


def noise_model(dp, scale, n=8, layers=3):
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error
    nm = NoiseModel(basis_gates=['ry', 'rz', 'cx', 'id'])
    T1 = [t / scale for t in dp['T1']]
    T2 = [min(t / scale, 2 * t1) for t, t1 in zip(dp['T2'], T1)]
    sx_t, cz_t, r = dp['sx_time'], dp['cz_time'], dp['cz_per_cnot']
    for q in range(n):
        # depolarising parameter = avg gate error * d / (d - 1)
        e = depolarizing_error(min(1, scale * 2 * dp['sx_error'][q] * 2), 1)
        nm.add_quantum_error(e.compose(thermal_relaxation_error(T1[q], T2[q], 2 * sx_t)), 'ry', [q])
        p10, p01 = min(0.5, scale * dp['p10'][q]), min(0.5, scale * dp['p01'][q])
        nm.add_readout_error(ReadoutError([[1 - p10, p10], [p01, 1 - p01]]), [q])
    p_cnot = 1 - (1 - dp['cz_error_mean']) ** r
    for q in range(n):
        a, b = q, (q + 1) % n
        e = depolarizing_error(min(1, scale * p_cnot * 4 / 3), 2)
        t = r * (cz_t + 2 * sx_t)
        tr = thermal_relaxation_error(T1[b], T2[b], t).expand(thermal_relaxation_error(T1[a], T2[a], t))
        nm.add_quantum_error(e.compose(tr), 'cx', [a, b])
    # idle: the rest of each layer's duration not covered by the qubit's own gates
    layer_t = dp['duration_no_meas'] / layers
    n_ry = (dp['m'] + 1) // 2 + 1
    own = n_ry * 2 * sx_t + 2 * r * (cz_t + 2 * sx_t)
    idle_t = max(0.0, layer_t - own)
    for q in range(n):
        nm.add_quantum_error(thermal_relaxation_error(T1[q], T2[q], idle_t), 'id', [q])
    return nm, {'p_cnot': p_cnot, 'idle_per_layer_s': idle_t, 'layer_s': layer_t}


def zexp_from_counts(counts, n, shots):
    z = np.zeros(n)
    for bits, c in counts.items():
        b = bits.replace(' ', '')[::-1]          # qiskit: qubit 0 is the rightmost bit
        for q in range(n):
            z[q] += c * (1 - 2 * int(b[q]))
    return z / shots


def main(cfg, shots=4096):
    from qiskit_aer import AerSimulator
    from qsim import FastVQC

    subset, size = CONFIGS[cfg]
    Fin = size * size
    dp = device_params(Fin)
    qc, xp, wp, m = build_circuit(Fin, idle=True)
    sims, extra = {}, {}
    for s in SCALES:
        nm, ex = noise_model(dp, s)
        sims[s] = AerSimulator(noise_model=nm, method='density_matrix', max_parallel_threads=1)
        extra[s] = ex
    ideal = AerSimulator(method='statevector', max_parallel_threads=1)
    ro = np.array([dp['p10'], dp['p01']]).T
    info = {'config': cfg, 'shots': shots, 'scales': SCALES, 'device': dp,
            'noise': {f'{k:g}': v for k, v in extra.items()}, 'rows': []}
    print(f"{cfg}: physical {dp['physical_qubits']} (active {len(dp['active_qubits'])})  CZ {dp['cz_count']}  "
          f"p_cnot {extra[SCALES[0]]['p_cnot']:.4f}  duration {dp['duration_no_meas']*1e6:.2f} us  "
          f"idle/layer {extra[SCALES[0]]['idle_per_layer_s']*1e6:.2f} us", flush=True)
    wdir = os.path.join(OUT, 'vqc_weights')
    seeds = sorted(int(f.split('_s')[1][:-3]) for f in os.listdir(wdir) if f.startswith(cfg + '_s'))
    lim = int(os.environ.get('LIMIT', 0))      # smoke tests only
    k, W = map(int, os.environ.get('SHARD', '0/1').split('/'))
    seeds = seeds[k::W]
    tag = '' if W == 1 else f'_part{k}'
    for seed in seeds:
        t0 = time.time()
        (_, _), (Xva, _), (Xte, yte) = job_data(subset, size, seed)
        if lim:
            sel = torch.randperm(len(yte), generator=torch.Generator().manual_seed(0))[:lim]
            Xte, yte = Xte[sel], yte[sel]
        Xcal = Xva[torch.randperm(len(Xva), generator=torch.Generator().manual_seed(seed))[:N_CAL]]
        model = FastVQC(Fin)
        model.load_state_dict(torch.load(os.path.join(wdir, f'{cfg}_s{seed}.pt')))
        model.eval()
        with torch.no_grad():
            z_exact = model.expz(Xte).numpy()
            z_cal_exact = model.expz(Xcal).numpy()
            w = model.weights.detach().numpy().reshape(-1)

        def circuits(X):
            with torch.no_grad():
                xs = (X * model.scale).numpy()
            pad = 8 * m - Fin
            if pad:
                xs = np.concatenate([xs, np.zeros((len(xs), pad))], 1)
            return [qc.assign_parameters({xp: list(xi), wp: list(w)}) for xi in xs]
        circs, cal = circuits(Xte), circuits(Xcal)

        def acc(z):
            with torch.no_grad():
                return (model.post(torch.tensor(z, dtype=torch.float32)).argmax(1) == yte).float().mean().item()

        def zs(res, k):
            return np.array([zexp_from_counts(res.get_counts(i), 8, shots) for i in range(k)])

        row = {'seed': seed, 'acc_exact': acc(z_exact)}
        row['acc_shots_only'] = acc(zs(ideal.run(circs, shots=shots, seed_simulator=seed).result(), len(circs)))
        for s in SCALES:
            z = zs(sims[s].run(circs, shots=shots, seed_simulator=seed).result(), len(circs))
            # gain correction: per-qubit least-squares slope noisy ~ exact on N_CAL validation images
            # (stands in for a calibration run; uses no test data)
            zc = zs(sims[s].run(cal, shots=shots, seed_simulator=seed + 1).result(), len(cal))
            gain = (zc * z_cal_exact).sum(0) / (z_cal_exact ** 2).sum(0)
            row[f'acc_noise_x{s:g}_gain_corrected'] = acc(np.clip(z / gain, -1, 1))
            r = np.clip(s * ro, 0, 0.5)
            z_mit = np.clip((z - (r[:, 1] - r[:, 0])) / (1 - r.sum(1)), -1, 1)
            row[f'acc_noise_x{s:g}'] = acc(z)
            row[f'acc_noise_x{s:g}_readout_corrected'] = acc(z_mit)
            row[f'z_ratio_x{s:g}'] = float(np.mean(np.abs(z)) / max(np.mean(np.abs(z_exact)), 1e-9))
        info['rows'].append(row)
        print(f"  seed {seed}: " + '  '.join(f"{k} {v*100:.2f}" if k.startswith('acc') else f"{k} {v:.2f}"
                                             for k, v in row.items() if k != 'seed') + f"  ({time.time()-t0:.0f}s)", flush=True)
        if not lim:
            json.dump(info, open(os.path.join(OUT, f'noise_{cfg}{tag}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4096)
