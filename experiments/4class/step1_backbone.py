"""Step 1: train a 10-class StrongCNN on the clean split, then rank all 210 4-class subsets.

The ranking uses VALIDATION data only: for each subset we restrict the CNN's 10-class
logits to those 4 classes and measure val accuracy. Test data is not touched here
except to report the 10-class reference accuracy.
"""
import itertools
import os
import sys

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from common import (CLASSES, CKPT_DIR, CNNClassifier, fit, load_all, normalize, save_json,
                    split_indices)

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 30

X, y = load_all()
tr, va, te = split_indices(y)
print('split sizes', len(tr), len(va), len(te))

model = CNNClassifier(10)
best, hist = fit(model, (X[tr], y[tr]), (X[va], y[va]), EPOCHS,
                 [{'params': model.parameters(), 'lr': 1e-3}], bs=128, seed=0)
os.makedirs(CKPT_DIR, exist_ok=True)
torch.save(model.state_dict(), os.path.join(CKPT_DIR, 'cnn10_clean.pth'))


@torch.no_grad()
def logits(Xs):
    model.eval()
    return torch.cat([model(normalize(Xs[i:i + 512])) for i in range(0, len(Xs), 512)])


Lva, Lte = logits(X[va]), logits(X[te])
val_acc = (Lva.argmax(1) == y[va]).float().mean().item()
test_acc = (Lte.argmax(1) == y[te]).float().mean().item()
print(f'10-class StrongCNN  val {val_acc:.4f}  test {test_acc:.4f}')
cm = confusion_matrix(y[va].numpy(), Lva.argmax(1).numpy()).tolist()

rank = []
yv = y[va].numpy()
for combo in itertools.combinations(range(10), 4):
    m = np.isin(yv, combo)
    sub = Lva[m][:, list(combo)].argmax(1).numpy()
    acc = (np.array(combo)[sub] == yv[m]).mean()
    rank.append({'classes': [CLASSES[c] for c in combo], 'val_acc_restricted': float(acc)})
rank.sort(key=lambda r: -r['val_acc_restricted'])
picked = {'easy': rank[0]['classes'],
          'median': rank[len(rank) // 2]['classes'],
          'hard': rank[-1]['classes']}
print('top 5:'); [print(' ', r) for r in rank[:5]]
print('picked:', picked)
save_json({'epochs': EPOCHS, 'val_acc_10class': val_acc, 'test_acc_10class': test_acc,
           'best_val': best, 'history': hist, 'val_confusion_matrix': cm, 'classes': CLASSES},
          'step1_cnn10.json')
save_json({'picked': picked, 'ranking': rank}, 'step1_subset_ranking.json')
