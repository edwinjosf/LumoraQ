"""Re-creation of Sebastianelli et al. (IEEE JSTARS 15, 565-580, 2022) from the authors' own code
(github.com/ESA-PhiLab/QNN4EO, JSTARS2021/), on 13-band EuroSAT and on RGB EuroSAT.

What is taken from the authors' code (JSTARS2021/quantum_classifiers/eurosat_classification/*.ipynb):
  * backbone: Conv(C,16,3) -> MaxPool2 -> ReLU -> Conv(16,32,3) -> MaxPool2 -> ReLU
              -> Conv(32,64,3) -> MaxPool2 -> ReLU -> flatten (2304 for 64x64 input)
  * fc4: Linear(2304 -> k) followed by pi * tanh, giving k rotation angles
  * circuits on 4 qubits, all angles come from fc4 (the circuits have no trainable weights of their own):
      q_realamp : H on all, RY(a0..a3), CX(1,0) CX(2,0) CX(3,0) CX(2,1) CX(3,1) CX(3,2), RY(a4..a7)   (k = 8)
      q_bell    : H(0), CX(1,0) CX(2,1) CX(3,2), RY(a0..a3), CX(3,2) CX(2,1) CX(1,0), H(0)            (k = 4)
      q_noent   : H on all, RY(a0..a3)                                                              (k = 4)
    output: the 16 basis-state probabilities -> ReLU -> fc5 Linear(16 -> 10)
  * classical models of the paper (JSTARS2021/classical_classifiers/CNN*.ipynb), on the same backbone:
      c_v1 : 2304 -> Dense 8 ReLU -> Dense 16 ReLU -> Dense 10       ("Classical v1")
      c_v2 : 2304 -> Dense 128 -> 64 -> 32 ReLU -> Dense 10           ("Classical v2", code version)
  * Adam, learning rate 2e-4, cross-entropy, 50 epochs (the paper's QCNN setting).
Added here:
  * c_match : the q_realamp model with the circuit replaced by Linear(8 -> 16): the counterpart that
              differs from the best quantum model only in the middle block.
Deliberate differences from the authors' code, applied to every model alike:
  * circuits are simulated exactly (state vector) instead of with 800 shots, and trained by backprop
    instead of a +-pi/4 finite difference;
  * logits go straight into cross-entropy (the authors apply softmax before CrossEntropyLoss);
  * mini-batches of 16 instead of single images; the classical models use Adam like the quantum
    ones (the authors trained them with SGD at lr 2e-4);
  * the fixed stratified 70/15/15 split of experiments/4class/common.py, best-validation epoch, test
    used once (the authors report on a re-shuffled 20 % validation set with no separate test set).

usage: python recreate.py <bands: ms|rgb> <epochs> <seed> [models...]
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '4class'))
from common import CLASSES, load_all, split_indices  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MS_CACHE = os.environ.get('EUROSAT_MS_CACHE', os.path.join(ROOT, 'data', 'eurosat_ms_uint16.npz'))
MS_SHARED = MS_CACHE[:-4] + '_shared.npy'      # written by share_ms_cache.py; parallel runs share one copy in memory
OUT = os.environ.get('SEB_OUT', os.path.join(HERE, 'results'))
torch.set_num_threads(int(os.environ.get('THREADS', os.cpu_count())))

MODELS = ['q_realamp', 'q_bell', 'q_noent', 'c_match', 'c_v1', 'c_v2']


# ----------------------------------------------------------------------- exact 4-qubit simulator
# state: real tensor [B, 2, 2, 2, 2], axes (q3, q2, q1, q0), so flattening gives index sum_i q_i 2^i
# (Qiskit's bit order); H, RY and CNOT are real, so real amplitudes suffice.
def _axis(q):
    return 4 - q


def ry(s, q, th):
    a = _axis(q)
    s = s.movedim(a, -1)
    c, n = torch.cos(th / 2), torch.sin(th / 2)
    shp = (-1,) + (1,) * (s.dim() - 2)
    c, n = c.view(shp), n.view(shp)
    s = torch.stack((c * s[..., 0] - n * s[..., 1], n * s[..., 0] + c * s[..., 1]), -1)
    return s.movedim(-1, a)


def h(s, q):
    a = _axis(q)
    s = s.movedim(a, -1)
    r = 2 ** -0.5
    s = torch.stack((r * (s[..., 0] + s[..., 1]), r * (s[..., 0] - s[..., 1])), -1)
    return s.movedim(-1, a)


def cx(s, c, t):
    ac, at = _axis(c), _axis(t)
    s0, s1 = s.select(ac, 0), s.select(ac, 1)
    at1 = at if at < ac else at - 1          # target axis after removing the control axis
    s1 = s1.flip(at1)
    return torch.stack((s0, s1), ac)


def circuit(kind, a):
    b = a.shape[0]
    s = torch.zeros(b, 2, 2, 2, 2, dtype=a.dtype)
    s[:, 0, 0, 0, 0] = 1
    if kind == 'q_realamp':
        for q in range(4):
            s = h(s, q)
        for q in range(4):
            s = ry(s, q, a[:, q])
        for c, t in [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)]:
            s = cx(s, c, t)
        for q in range(4):
            s = ry(s, q, a[:, 4 + q])
    elif kind == 'q_bell':
        s = h(s, 0)
        for c, t in [(1, 0), (2, 1), (3, 2)]:
            s = cx(s, c, t)
        for q in range(4):
            s = ry(s, q, a[:, q])
        for c, t in [(3, 2), (2, 1), (1, 0)]:
            s = cx(s, c, t)
        s = h(s, 0)
    elif kind == 'q_noent':
        for q in range(4):
            s = h(s, q)
        for q in range(4):
            s = ry(s, q, a[:, q])
    else:
        raise ValueError(kind)
    return s.reshape(b, 16) ** 2              # basis-state probabilities


# ----------------------------------------------------------------------- models
class Net(nn.Module):
    def __init__(self, kind, in_ch):
        super().__init__()
        self.kind = kind
        self.conv1 = nn.Conv2d(in_ch, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.conv3 = nn.Conv2d(32, 64, 3)
        if kind in ('q_realamp', 'c_match'):
            self.fc4 = nn.Linear(2304, 8)
        elif kind in ('q_bell', 'q_noent'):
            self.fc4 = nn.Linear(2304, 4)
        if kind == 'c_match':
            self.mid = nn.Linear(8, 16)
        if kind.startswith('q_') or kind == 'c_match':
            self.fc5 = nn.Linear(16, 10)
        elif kind == 'c_v1':
            self.head = nn.Sequential(nn.Linear(2304, 8), nn.ReLU(), nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 10))
        elif kind == 'c_v2':
            self.head = nn.Sequential(nn.Linear(2304, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                      nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = F.relu(F.max_pool2d(self.conv3(x), 2))
        x = x.flatten(1)
        if self.kind in ('c_v1', 'c_v2'):
            return self.head(x)
        a = np.pi * torch.tanh(self.fc4(x))
        z = circuit(self.kind, a) if self.kind.startswith('q_') else self.mid(a)
        return self.fc5(F.relu(z))


# ----------------------------------------------------------------------- data
def load(bands):
    if bands == 'rgb':
        X, y = load_all()                      # uint8 [N,3,64,64] from the RGB jpgs, as the authors used
        tr, va, te = split_indices(y)
        mean, std = torch.zeros(1, 3, 1, 1), torch.full((1, 3, 1, 1), 255.0)    # authors: x / 255
    else:
        if os.path.exists(MS_SHARED):
            X = torch.from_numpy(np.load(MS_SHARED, mmap_mode='c'))
            y = torch.from_numpy(np.load(MS_SHARED[:-4] + '_y.npy'))
        else:
            d = np.load(MS_CACHE)
            X, y = torch.from_numpy(d['X'].astype(np.int16)), torch.from_numpy(d['y'])  # max value < 2^15
        tr, va, te = split_indices(y)
        sub = X[tr[::10]].float()
        mean = sub.mean((0, 2, 3), keepdim=True)
        std = sub.std((0, 2, 3), keepdim=True)
    return X, y, (tr, va, te), mean, std


def prep(xb, mean, std):
    return (xb.float() - mean) / std


@torch.no_grad()
def evaluate(net, X, y, idx, mean, std, bs=500):
    net.eval()
    pred = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        pred.append(net(prep(X[j], mean, std)).argmax(1))
    pred = torch.cat(pred)
    return pred, (pred == y[idx]).float().mean().item()


def per_class(pred, true):
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(true.tolist(), pred.tolist()):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return cm, f1


def run(kind, bands, epochs, seed, data):
    X, y, (tr, va, te), mean, std = data
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(kind, X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    g = torch.Generator().manual_seed(seed)
    trt = torch.from_numpy(tr)
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        order = trt[torch.randperm(len(trt), generator=g)]
        tot = 0.0
        for i in range(0, len(order), 16):
            j = order[i:i + 16]
            loss = F.cross_entropy(net(prep(X[j], mean, std)), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        _, vacc = evaluate(net, X, y, va, mean, std)
        hist.append({'epoch': ep + 1, 'train_loss': tot / len(order), 'val_acc': vacc})
        if vacc > best:
            best, best_ep = vacc, ep + 1
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        print(f'{bands} {kind} s{seed} ep {ep + 1}: loss {tot / len(order):.4f} val {vacc:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    net.load_state_dict(best_state)
    pred, tacc = evaluate(net, X, y, te, mean, std)
    cm, f1 = per_class(pred, y[te])
    return {'model': kind, 'bands': bands, 'seed': seed, 'epochs': epochs, 'best_epoch': best_ep,
            'val_acc': best, 'test_acc': tacc, 'f1_per_class': dict(zip(CLASSES, f1.round(4).tolist())),
            'confusion': cm.tolist(), 'trainable_params': sum(p.numel() for p in net.parameters()),
            'seconds': time.time() - t0, 'history': hist}


def main():
    bands, epochs, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    models = sys.argv[4:] or MODELS
    os.makedirs(OUT, exist_ok=True)
    data = None
    for kind in models:
        path = os.path.join(OUT, f'{bands}_{kind}_e{epochs}_s{seed}.json')
        if os.path.exists(path):
            continue
        data = data or load(bands)
        r = run(kind, bands, epochs, seed, data)
        with open(path, 'w') as f:
            json.dump(r, f, indent=1)
        print(f'DONE {bands} {kind} seed {seed}: val {r["val_acc"]:.4f} TEST {r["test_acc"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
