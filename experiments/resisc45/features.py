"""Train the backbone of experiments/qubits16 on RESISC45 and cache its training and validation features.

Same model and recipe as there (30 epochs, AdamW 1e-3, warmup + cosine, best validation epoch), with 45 classes.
Test images are not touched. Writes checkpoints/resisc45/{backbone,features}.pt and results/backbone.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '4class')]
from common import CNNClassifier, augment, normalize  # noqa: E402
from data import load  # noqa: E402

CKPT = os.path.join(HERE, '..', '..', 'checkpoints', 'resisc45')
EPOCHS, BS, LR = 30, 128, 1e-3
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


@torch.no_grad()
def run(f, X):
    return torch.cat([f(normalize(X[i:i + 512]).contiguous().to(DEV)).cpu() for i in range(0, len(X), 512)])


def main():
    torch.manual_seed(0)
    X, y, split = load()
    X, y, tr, va = torch.from_numpy(X), torch.from_numpy(y), split['train'], split['val']
    net = CNNClassifier(45).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    steps = (len(tr) + BS - 1) // BS
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else
                                              0.5 * (1 + np.cos(np.pi * (s - steps) / ((EPOCHS - 1) * steps))))
    best, state, hist = -1., None, []
    for ep in range(EPOCHS):
        net.train(); t = time.time()
        for j in np.array_split(tr[torch.randperm(len(tr)).numpy()], steps):
            loss = F.cross_entropy(net(augment(X[j]).contiguous().to(DEV)), y[j].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        acc = (run(net, X[va]).argmax(1) == y[va]).float().mean().item()
        hist.append(acc)
        if acc > best:
            best, state = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f'epoch {ep + 1:2d}  val {acc:.4f}  ({time.time() - t:.0f}s)', flush=True)
    net.load_state_dict(state); net.eval()
    train_acc = (run(net, X[tr]).argmax(1) == y[tr]).float().mean().item()
    os.makedirs(CKPT, exist_ok=True)
    torch.save(state, os.path.join(CKPT, 'backbone.pt'))
    views = [torch.rot90(v, k, (2, 3)) for v in (X[tr], X[tr].flip(3)) for k in range(4)]
    torch.save({'train': torch.stack([run(net.backbone, v) for v in views]), 'ytr': y[tr],
                'val': run(net.backbone, X[va]), 'yva': y[va]}, os.path.join(CKPT, 'features.pt'))
    with open(os.path.join(HERE, 'results', 'backbone.json'), 'w') as f:
        json.dump({'epochs': EPOCHS, 'val_acc': best, 'train_acc': train_acc, 'val_history': hist, 'device': DEV,
                   'torch': torch.__version__}, f, indent=1)
    print(f'best val {best:.4f}, train {train_acc:.4f}, features saved')


if __name__ == '__main__':
    main()
