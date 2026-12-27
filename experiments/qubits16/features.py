"""Train the 10-class backbone and cache its features. Run once, before anything else.

Same model, split, augmentation and recipe as experiments/4class/step1_backbone.py (30 epochs,
AdamW 1e-3, warmup + cosine, best validation epoch). That script's checkpoint is not in the
repository, and running it would overwrite the 4-class study's results.

Writes checkpoints/qubits16/{backbone,features}.pt. Training features are stored for 8 fixed
views (4 rotations x flip), as in the 4-class study.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '4class'))
from common import CNNClassifier, augment, load_all, normalize, split_indices  # noqa: E402

CKPT = os.path.join(HERE, '..', '..', 'checkpoints', 'qubits16')
EPOCHS, BS, LR = 30, 128, 1e-3
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


@torch.no_grad()
def run(f, X):
    return torch.cat([f(normalize(X[i:i + 512]).contiguous().to(DEV)).cpu() for i in range(0, len(X), 512)])


def main():
    torch.manual_seed(0)
    X, y = load_all()
    tr, va, te = split_indices(y)
    net = CNNClassifier(10).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    steps = (len(tr) + BS - 1) // BS
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else
                                              0.5 * (1 + np.cos(np.pi * (s - steps) / ((EPOCHS - 1) * steps))))
    best, state = -1., None
    for ep in range(EPOCHS):
        net.train(); t = time.time()
        for j in np.array_split(tr[torch.randperm(len(tr)).numpy()], steps):
            loss = F.cross_entropy(net(augment(X[j]).contiguous().to(DEV)), y[j].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        acc = (run(net, X[va]).argmax(1) == y[va]).float().mean().item()
        if acc > best:
            best, state = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f'epoch {ep + 1:2d}  val {acc:.4f}  ({time.time() - t:.0f}s)', flush=True)
    net.load_state_dict(state); net.eval()
    os.makedirs(CKPT, exist_ok=True)
    torch.save(state, os.path.join(CKPT, 'backbone.pt'))
    views = [torch.rot90(v, k, (2, 3)) for v in (X[tr], X[tr].flip(3)) for k in range(4)]
    torch.save({'train': torch.stack([run(net.backbone, v) for v in views]), 'ytr': y[tr],
                'val': run(net.backbone, X[va]), 'yva': y[va],
                'test': run(net.backbone, X[te]), 'yte': y[te]}, os.path.join(CKPT, 'features.pt'))
    with open(os.path.join(HERE, 'results', 'backbone.json'), 'w') as f:
        json.dump({'epochs': EPOCHS, 'val_acc': best, 'device': DEV, 'torch': torch.__version__}, f, indent=1)
    print(f'best val {best:.4f}, features saved')


if __name__ == '__main__':
    main()
