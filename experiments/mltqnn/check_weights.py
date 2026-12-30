"""Run the authors' three saved EuroSAT networks in this code, on 800 images per class that are never used as test images here.

    python check_weights.py <folder "experiments/wandb" of github.com/zhu-xlab/MLTQNN>     (needs h5py; reads the files as data and runs none of their code)

Their repository has no licence, so neither their code nor their weights are included here.
"""
import glob
import json
import os
import sys

import h5py
import torch

import data
from model import Net
from train import score

HERE = os.path.dirname(os.path.abspath(__file__))


def convert(f):
    g = {}
    f.visititems(lambda n, d: g.__setitem__(n.removesuffix(':0'), torch.tensor(d[()])) if isinstance(d, h5py.Dataset) else None)
    net = Net('quantum')
    conv = lambda k: k.reshape(-1, k.shape[-1])
    s = {'block.conv': g['pqc/conv'][0], 'block.loc': g['pqc/loc_p'][0]}
    for ours, theirs in (('e1.l', 'encoder/conv2d'), ('e2.l', 'encoder/conv2d_1')):
        s[ours + '.weight'], s[ours + '.bias'] = conv(g[theirs + '/kernel']).T, g[theirs + '/bias']
    for ours, theirs in (('d1', 'decoder/conv2d_transpose'), ('d2', 'decoder/conv2d_transpose_1')):
        s[ours + '.l.weight'], s[ours + '.b'] = conv(g[theirs + '/kernel']), g[theirs + '/bias']
    for ours, theirs in (('code', 'encoder/dense'), ('d0', 'decoder/decoder/dense_1'), ('out', 'classifier/classifier')):
        s[ours + '.weight'], s[ours + '.bias'] = g[theirs + '/kernel'].T, g[theirs + '/bias']
    net.load_state_dict(s)
    return net


if __name__ == '__main__':
    X, y, part = data.load()
    i = torch.where(part == 1)[0]
    x, t, out = data.Images(X[i]), y[i], []
    for d in sorted(glob.glob(os.path.join(sys.argv[1], '*eurosat*'))):
        log = json.load(open(os.path.join(d, 'files', 'wandb-summary.json')))
        with h5py.File(os.path.join(d, 'files', 'model-best.h5'), 'r') as f:
            v = score(convert(f), x, t, 0.)
        out.append({'run': os.path.basename(d).split('-', 2)[2], 'their_test_acc': log['test_best_acc'], 'acc_here': round(v['acc'], 4),
                    'their_val_mse_last_epoch': round(log['val_reconstruction_loss'], 4), 'mse_here': round(v['mse'], 4)})
        print(out[-1])
    json.dump(out, open(os.path.join(HERE, 'results', 'check_weights.json'), 'w'), indent=1)
