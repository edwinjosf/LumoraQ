"""How much the June 2026 results were affected by the old, unseeded split.

    python experiments/headline/audit_june.py <dir with the released .pth files>

The old code called random_split after the notebook had already used the global random
generator, so every notebook drew its own split. Replaying the same calls gives those
splits back. The class counts stored in results/*.json confirm the match.
"""
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from src import models  # noqa: E402
from src.dataset import DATA_DIR, datasets, get_transforms  # noqa: E402

N = 27000
SIZES = [18900, 4050, 4050]
REL = sys.argv[1]
STRONG = os.path.join(REL, 'strong_cnn_best.pth')
models.CHECKPOINT_PATH = STRONG


def old_split():
    return [np.array(s.indices) for s in random_split(range(N), SIZES)]


def replay(notebook):
    torch.manual_seed(42)
    if notebook == '03':
        models.StrongCNN()
    if notebook in ('04', '05'):
        model = models.HybridModel(n_qubits={'04': 4, '05': 8}[notebook])
        model(torch.randn(2, 3, 64, 64))
    return old_split()


@torch.no_grad()
def correct(model, augment, idx):
    data = datasets.EuroSAT(root=DATA_DIR, download=True, transform=get_transforms(augment))
    pred = [model(x).argmax(1) for x, _ in DataLoader(Subset(data, idx.tolist()), 256, num_workers=2)]
    return torch.cat(pred).numpy() == np.array(data.targets)[idx]


def recorded(name):
    r = json.load(open(os.path.join(ROOT, 'results', name)))
    return r['accuracy'], [int(v['support']) for k, v in r.items()
                           if isinstance(v, dict) and 'avg' not in k]


y = np.array(datasets.EuroSAT(root=DATA_DIR, download=True).targets)
trained_on, val, own_test = replay('02')
out = {}
for nb, name in (('03', 'strong_cnn_results.json'),
                 ('04', 'vqc_4q_fulldataset_results_v2.json'),
                 ('05', 'vqc_8q_fulldataset_results.json'),
                 ('05', 'vqc_8q_fulldataset_results_v2.json')):
    test = replay(nb)[2]
    acc, support = recorded(name)
    out[name] = {'notebook': nb, 'recorded_accuracy': acc,
                 'split_recovered': np.bincount(y[test], minlength=10).tolist() == support,
                 'test_images_in_backbone_training': float(np.isin(test, trained_on).mean())}
    print(name, out[name], flush=True)

cnn = models.StrongCNN()
cnn.load_state_dict(torch.load(STRONG, map_location='cpu'))
cnn.eval()
test = replay('03')[2]
ok, seen = correct(cnn, False, test), np.isin(test, trained_on)
out['strong_cnn'] = {'notebook_03_test': float(ok.mean()),
                     'only_images_not_trained_on': float(ok[~seen].mean()),
                     'own_test_split': float(correct(cnn, False, own_test).mean()),
                     'own_val_split': float(correct(cnn, False, val).mean()),
                     'own_val_split_augmented': float(correct(cnn, True, val).mean())}
print('strong_cnn', out['strong_cnn'], flush=True)
out['qubits_in_released_checkpoints'] = {
    f: torch.load(os.path.join(REL, f), map_location='cpu')['vqc.pre.0.weight'].shape[0]
    for f in ('hybrid_vqc_fulldataset_best.pth', 'hybrid_vqc_8q_fulldataset_best.pth')}
print(out['qubits_in_released_checkpoints'])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'audit_june.json'), 'w'), indent=2)
