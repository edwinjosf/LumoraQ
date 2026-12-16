"""Step 3: final multi-seed runs, evaluated ONCE on the held-out test split.

usage: python step3_final.py <subset> <mode> <model> <seeds...>
  subset: easy | median | hard          (from step1_subset_ranking.json)
  mode:   frozen | finetune             (finetune = end-to-end, backbone lr 1e-4)
  model:  quantum | classical8 | cnn    (quantum uses the best val config from step 2;
                                         cnn = StrongCNN with a plain Linear(256,4) head)
"""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from common import (CKPT_DIR, OUT_DIR, Backbone, ClassicalHead, Hybrid, QuantumHead, fit,
                    features, load_all, n_params, predict, save_json, split_indices, subset)
from step2_sweep import feature_bank, train_head

FT_EPOCHS = int(os.environ.get('FT_EPOCHS', 12))


READOUT = os.environ.get('READOUT')   # optional post-hoc restriction, e.g. READOUT=linear
OUTTAG = os.environ.get('OUTTAG', '')  # e.g. _rebuilt: keeps earlier result files


def best_cfg(sweep, name, head):
    rows = [r for r in sweep[name]['rows'] if r['head'] == head]
    if READOUT and head == 'quantum':
        rows = [r for r in rows if r['readout'] == READOUT]
    return max(rows, key=lambda r: r['val_acc'])


def build_head(model, cfg):
    if model == 'quantum':
        return QuantumHead(4, 8, cfg['layers'], cfg['ansatz'], cfg['readout'])
    if model == 'classical8':
        return ClassicalHead(4)
    return torch.nn.Linear(256, 4)


def main(name, mode, model, seeds):
    X, y = load_all()
    tr, va, te = split_indices(y)
    picked = json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))['picked']
    sweep = {name: json.load(open(os.path.join(OUT_DIR, f'step2_sweep_{name}.json')))}
    classes = picked[name]
    sd = torch.load(os.path.join(CKPT_DIR, 'cnn10_clean.pth'))
    bb_state = {k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')}
    Xtr, ytr = subset(X, y, tr, classes)
    Xva, yva = subset(X, y, va, classes)
    Xte, yte = subset(X, y, te, classes)
    cfg = best_cfg(sweep, name, 'quantum' if model == 'quantum' else 'classical8')
    lr = cfg['lr'] if model != 'cnn' else 3e-3
    print(f'{name} {classes} {mode} {model} cfg={cfg}', flush=True)

    if mode == 'frozen':
        bb = Backbone(); bb.load_state_dict(bb_state)
        Ftr, Fva, Fte = feature_bank(bb, Xtr), features(bb, Xva), features(bb, Xte)

    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        head = build_head(model, cfg)
        if mode == 'frozen':
            val, hist = train_head(head, Ftr, ytr, Fva, yva, lr, seed=seed)
            head.eval()
            with torch.no_grad():
                pred = head(Fte).argmax(1)
            n_tr = n_params(head)
            save_model = head
        else:
            net = Hybrid(head, bb_state, freeze=False)
            groups = [{'params': net.backbone.parameters(), 'lr': 1e-4},
                      {'params': net.head.parameters(), 'lr': min(lr, 3e-3)}]
            val, hist = fit(net, (Xtr, ytr), (Xva, yva), FT_EPOCHS, groups, seed=seed)
            pred = predict(net, Xte)
            n_tr = n_params(net)
            save_model = net
        acc = (pred == yte).float().mean().item()
        print(f'  seed {seed}: val {val:.4f}  TEST {acc:.4f}', flush=True)
        os.makedirs(CKPT_DIR, exist_ok=True)
        torch.save(save_model.state_dict(), os.path.join(CKPT_DIR, f'{name}_{mode}_{model}{READOUT or ""}{OUTTAG}_s{seed}.pth'))
        runs.append({'seed': seed, 'val_acc': val, 'test_acc': acc, 'trainable_params': n_tr,
                     'confusion_matrix': confusion_matrix(yte.numpy(), pred.numpy()).tolist(),
                     'report': classification_report(yte.numpy(), pred.numpy(), target_names=classes,
                                                     output_dict=True, digits=4),
                     'history': hist})
    accs = [r['test_acc'] for r in runs]
    summary = {'subset': name, 'classes': classes, 'mode': mode, 'model': model,
               'config': cfg if model != 'cnn' else {'lr': lr}, 'n_test': len(yte),
               'test_mean': float(np.mean(accs)), 'test_std': float(np.std(accs)), 'runs': runs}
    print(f'  => TEST {np.mean(accs):.4f} ± {np.std(accs):.4f}', flush=True)
    tag = f'_{READOUT}' if (READOUT and model == 'quantum') else ''
    summary['posthoc_readout_restriction'] = READOUT if tag else None
    save_json(summary, f'final_{name}_{mode}_{model}{tag}{OUTTAG}.json')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]] or [0, 1, 2, 3, 4])
