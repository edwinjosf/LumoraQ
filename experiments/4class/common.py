"""Shared code for the 4-class EuroSAT experiments.

Clean evaluation protocol:
  * one fixed, seeded, stratified 70/15/15 split over all 27k images (SPLIT_SEED),
    so every model (10-class backbone, 4-class hybrids, baselines) sees the same
    train images and never the val/test images;
  * augmentation (flips, 90-degree rotations, light brightness jitter) only on train;
  * frozen backbones are kept in eval mode, so BatchNorm statistics never move.
"""
import json
import os
import time

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DIR = os.environ.get('EUROSAT_DIR', os.path.join(ROOT, 'data', 'eurosat', '2750'))
CACHE = os.environ.get('EUROSAT_CACHE', os.path.join(ROOT, 'data', 'eurosat_uint8.npz'))
OUT_DIR = os.path.join(os.path.dirname(__file__), 'results')
CKPT_DIR = os.path.join(ROOT, 'checkpoints', '4class')
SPLIT_SEED = 1234

CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

torch.set_num_threads(int(os.environ.get('THREADS', os.cpu_count())))


# --------------------------------------------------------------------------- data
def load_all():
    """Return (X uint8 [N,3,64,64], y int64 [N]) for all 10 classes, cached as npz."""
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return torch.from_numpy(d['X']), torch.from_numpy(d['y'])
    xs, ys = [], []
    for ci, c in enumerate(CLASSES):
        files = sorted(os.listdir(os.path.join(DATA_DIR, c)))
        for f in files:
            im = Image.open(os.path.join(DATA_DIR, c, f)).convert('RGB').resize((64, 64))
            xs.append(np.asarray(im).transpose(2, 0, 1))
            ys.append(ci)
    X, y = np.stack(xs).astype(np.uint8), np.array(ys, dtype=np.int64)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, X=X, y=y)
    return torch.from_numpy(X), torch.from_numpy(y)


def split_indices(y):
    """Fixed stratified 70/15/15 split (same for every experiment)."""
    g = np.random.RandomState(SPLIT_SEED)
    tr, va, te = [], [], []
    y = y.numpy()
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0]
        g.shuffle(idx)
        n_tr, n_va = int(0.7 * len(idx)), int(0.15 * len(idx))
        tr += list(idx[:n_tr]); va += list(idx[n_tr:n_tr + n_va]); te += list(idx[n_tr + n_va:])
    return np.array(tr), np.array(va), np.array(te)


def subset(X, y, idx, classes):
    """Keep only `classes` (list of names) and relabel 0..k-1."""
    ids = [CLASSES.index(c) for c in classes]
    m = np.isin(y[idx].numpy(), ids)
    sel = idx[m]
    remap = torch.full((len(CLASSES),), -1, dtype=torch.long)
    for k, c in enumerate(ids):
        remap[c] = k
    return X[sel], remap[y[sel]]


def normalize(xb):
    return (xb.float() / 255.0 - 0.5) / 0.5


def augment(xb):
    """Train-only augmentation on a uint8 batch: dihedral flips/rotations + brightness."""
    if torch.rand(1) < 0.5:
        xb = xb.flip(3)
    if torch.rand(1) < 0.5:
        xb = xb.flip(2)
    k = int(torch.randint(0, 4, (1,)))
    xb = torch.rot90(xb, k, (2, 3))
    x = normalize(xb)
    scale = 1 + 0.2 * (torch.rand(x.shape[0], 1, 1, 1) - 0.5)
    return x * scale


def batches(X, y, bs, shuffle, gen=None):
    n = len(y)
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        j = order[i:i + bs]
        yield X[j], y[j]


# --------------------------------------------------------------------------- models
class Backbone(nn.Module):
    """StrongCNN feature extractor (conv blocks + Linear(16384,256) + ReLU)."""
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(64 * 16 * 16, 256)

    def forward(self, x):
        x = self.block2(self.block1(x)).flatten(1)
        return F.relu(self.fc(self.drop(x)))


class CNNClassifier(nn.Module):
    """StrongCNN = Backbone + Linear(256, n_classes)."""
    def __init__(self, n_classes):
        super().__init__()
        self.backbone = Backbone()
        self.head = nn.Linear(256, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


def make_qlayer(n_qubits, n_layers, ansatz):
    dev = qml.device('default.qubit', wires=n_qubits)
    wires = range(n_qubits)

    if ansatz == 'basic':
        shapes = {'weights': (n_layers, n_qubits)}

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def circ(inputs, weights):
            qml.AngleEmbedding(inputs, wires=wires, rotation='Y')
            qml.BasicEntanglerLayers(weights, wires=wires)
            return [qml.expval(qml.PauliZ(i)) for i in wires]
    elif ansatz == 'strong':
        shapes = {'weights': (n_layers, n_qubits, 3)}

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def circ(inputs, weights):
            qml.AngleEmbedding(inputs, wires=wires, rotation='Y')
            qml.StronglyEntanglingLayers(weights, wires=wires)
            return [qml.expval(qml.PauliZ(i)) for i in wires]
    elif ansatz == 'reupload':
        # data re-uploading: embedding repeated before every trainable layer
        shapes = {'weights': (n_layers, 1, n_qubits, 3)}

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def circ(inputs, weights):
            for l in range(n_layers):
                qml.AngleEmbedding(inputs, wires=wires, rotation='Y')
                qml.StronglyEntanglingLayers(weights[l], wires=wires)
            return [qml.expval(qml.PauliZ(i)) for i in wires]
    else:
        raise ValueError(ansatz)
    return qml.qnn.TorchLayer(circ, shapes)


class QuantumHead(nn.Module):
    """256 -> Linear -> 8 angles -> 8-qubit VQC -> <Z_i> -> readout."""
    def __init__(self, n_classes, n_qubits=8, n_layers=2, ansatz='basic', readout='linear'):
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(256, n_qubits), nn.BatchNorm1d(n_qubits), nn.Tanh())
        self.q = make_qlayer(n_qubits, n_layers, ansatz)
        self.readout = readout
        if readout == 'linear':
            self.post = nn.Linear(n_qubits, n_classes)
        else:  # 'direct': logits are scaled <Z> of the first n_classes qubits
            self.n_classes = n_classes
            self.scale = nn.Parameter(torch.tensor(5.0))

    def forward(self, f):
        a = self.pre(f) * np.pi / 2           # angles in [-pi/2, pi/2]
        z = self.q(a)                          # batched (parameter broadcasting)
        if z.dim() == 1:
            z = z.unsqueeze(0)
        z = z.float()
        if self.readout == 'linear':
            return self.post(z)
        return self.scale * z[:, :self.n_classes]


class ClassicalHead(nn.Module):
    """Same bottleneck as QuantumHead, with the VQC replaced by a tiny classical layer."""
    def __init__(self, n_classes, width=8):
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(256, width), nn.BatchNorm1d(width), nn.Tanh())
        self.mid = nn.Sequential(nn.Linear(width, width), nn.Tanh())
        self.post = nn.Linear(width, n_classes)

    def forward(self, f):
        return self.post(self.mid(self.pre(f)))


class Hybrid(nn.Module):
    def __init__(self, head, backbone_state=None, freeze=True):
        super().__init__()
        self.backbone = Backbone()
        if backbone_state is not None:
            self.backbone.load_state_dict(backbone_state)
        self.freeze = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = head

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()   # keep BN stats + dropout fixed when frozen
        return self

    def forward(self, x):
        return self.head(self.backbone(x))


def n_params(m, trainable=True):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable))


# --------------------------------------------------------------------------- training
@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(normalize(X[i:i + bs])).argmax(1))
    return torch.cat(out)


@torch.no_grad()
def features(backbone, X, bs=512):
    backbone.eval()
    return torch.cat([backbone(normalize(X[i:i + bs])) for i in range(0, len(X), bs)])


def fit(model, train, val, epochs, param_groups, bs=128, seed=0, patience=None,
        warmup=1, log=print, label_smoothing=0.0):
    """AdamW + linear warmup + cosine decay; keeps the best-val-accuracy weights."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    Xtr, ytr = train
    Xva, yva = val
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    steps_per_epoch = (len(ytr) + bs - 1) // bs
    total = epochs * steps_per_epoch
    wsteps = warmup * steps_per_epoch

    def lr_lambda(s):
        if s < wsteps:
            return (s + 1) / wsteps
        p = (s - wsteps) / max(1, total - wsteps)
        return 0.5 * (1 + np.cos(np.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best, best_state, hist, since = -1, None, [], 0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tl = 0.0
        for xb, yb in batches(Xtr, ytr, bs, True, gen):
            loss = F.cross_entropy(model(augment(xb)), yb, label_smoothing=label_smoothing)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(yb)
        va = (predict(model, Xva) == yva).float().mean().item()
        hist.append({'epoch': ep + 1, 'train_loss': tl / len(ytr), 'val_acc': va})
        log(f'  ep {ep + 1:3d}  loss {tl / len(ytr):.4f}  val {va:.4f}  ({time.time() - t0:.0f}s)')
        if va > best:
            best, since = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if patience and since >= patience:
                break
    model.load_state_dict(best_state)
    return best, hist


def save_json(obj, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name), 'w') as f:
        json.dump(obj, f, indent=2)
