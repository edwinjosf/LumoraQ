"""Rerun of the headline table (README) with the corrected pipeline in src/.

    python experiments/headline/rerun.py baseline      # BaselineCNN, notebook 01 settings
    python experiments/headline/rerun.py strong        # StrongCNN, notebook 02 settings
    python experiments/headline/rerun.py heads         # 4- and 8-qubit hybrids, 5 seeds

Settings are those of the notebooks (15 epochs, batch 32, Adam). The best validation
epoch is kept and the test set is used once per model.

`heads` needs the StrongCNN checkpoint from `strong`. The backbone is frozen, so its
features are computed once per training epoch, with fresh augmentation each epoch, and
shared by all heads and seeds. Dropout, the VQC head and its optimiser are as in
src.models.HybridModel.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from src.dataset import SPLIT_SEED, get_dataloaders, get_datasets  # noqa: E402
from src.models import STRONG_CNN_NAME, BaselineCNN, HybridModel, StrongCNN  # noqa: E402
from src.train import CHECKPOINT_DIR, train  # noqa: E402
from src.utils import set_seed  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
EPOCHS = 15
HEAD_SEEDS = [0, 1, 2, 3, 4]
torch.set_num_threads(int(os.environ.get('THREADS', os.cpu_count())))


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), 'w') as f:
        json.dump({'split_seed': SPLIT_SEED, 'epochs': EPOCHS, **obj}, f, indent=2)


def report(y, pred, classes):
    return classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0)


def run_cnn(model_cls, name, lr, augment, out):
    set_seed(42)
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=32, augment=augment)
    model = model_cls()
    history = train(model, train_loader, val_loader, epochs=EPOCHS, lr=lr, save_name=name)
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, f'{name}_best.pth')))
    model.eval()
    pred, y = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            pred += model(images).argmax(1).tolist()
            y += labels.tolist()
    rep = report(y, pred, test_loader.dataset.dataset.classes)
    print(f'{name}: val {max(history["val_acc"]):.4f}  TEST {rep["accuracy"]:.4f}', flush=True)
    save(out, {'seed': 42, 'val_acc': max(history['val_acc']), 'test_acc': rep['accuracy'],
               'history': history, 'report': rep})


class Head(nn.Module):
    """The trainable part of HybridModel, fed with cached backbone features."""
    def __init__(self, n_qubits):
        super().__init__()
        hybrid = HybridModel(n_qubits=n_qubits)
        self.dropout, self.vqc = hybrid.dropout, hybrid.vqc

    def forward(self, f):
        return self.vqc(self.dropout(f))


@torch.no_grad()
def features(net, data):
    f, y = [], []
    for images, labels in DataLoader(data, batch_size=256, num_workers=2):
        x = net.features(images).flatten(1)
        f.append(torch.relu(net.fc(x)))
        y.append(labels)
    return torch.cat(f), torch.cat(y)


def run_head(job):
    """Train one head on the cached features and test its best validation epoch."""
    q, seed, cache, classes = job
    torch.set_num_threads(1)
    d = torch.load(cache)
    set_seed(seed)
    head = Head(q)
    opt = torch.optim.Adam(head.parameters(), lr=0.0005)
    best, state, val_hist = -1.0, None, []
    for ftr in d['train']:
        head.train()
        for idx in torch.randperm(len(ftr)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(head(ftr[idx]), d['ytr'][idx]).backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val = (head(d['val']).argmax(1) == d['yva']).float().mean().item()
        val_hist.append(val)
        if val > best:
            best = val
            state = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    with torch.no_grad():
        pred = head(d['test']).argmax(1)
    rep = report(d['yte'].numpy(), pred.numpy(), classes)
    print(f'{q} qubits, seed {seed}: val {best:.4f}  TEST {rep["accuracy"]:.4f}', flush=True)
    return {'n_qubits': q, 'seed': seed, 'val_acc': best, 'test_acc': rep['accuracy'],
            'trainable_params': sum(p.numel() for p in head.parameters()),
            'val_history': val_hist, 'report': rep}


def run_heads():
    train_set, val_set, test_set = get_datasets(augment=True)
    classes = test_set.dataset.classes
    set_seed(42)
    net = HybridModel().eval()
    d = {}
    d['val'], d['yva'] = features(net, val_set)
    d['test'], d['yte'] = features(net, test_set)
    d['train'] = []
    for ep in range(EPOCHS):
        f, d['ytr'] = features(net, train_set)
        d['train'].append(f)
        print(f'features, epoch {ep + 1}/{EPOCHS}', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        cache = os.path.join(tmp, 'features.pt')
        torch.save(d, cache)
        jobs = [(q, s, cache, classes) for q in (8, 4) for s in HEAD_SEEDS]
        with torch.multiprocessing.get_context('spawn').Pool(os.cpu_count()) as pool:
            runs = pool.map(run_head, jobs, chunksize=1)
    for q in (4, 8):
        rows = [r for r in runs if r['n_qubits'] == q]
        acc = [r['test_acc'] for r in rows]
        print(f'{q} qubits: TEST {np.mean(acc):.4f} +- {np.std(acc):.4f}')
        save(f'hybrid_{q}q.json', {'n_qubits': q, 'test_mean': float(np.mean(acc)),
                                   'test_std': float(np.std(acc)), 'runs': rows})


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'baseline':
        run_cnn(BaselineCNN, f'baseline_cnn_split{SPLIT_SEED}', 0.001, False, 'baseline_cnn.json')
    elif stage == 'strong':
        run_cnn(StrongCNN, STRONG_CNN_NAME, 0.0005, True, 'strong_cnn.json')
    else:
        run_heads()
