"""EuroSAT RGB cache, the project's fixed 70/15/15 split, and low-label draws."""
import os

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DIR = os.environ.get('EUROSAT_DIR', os.path.join(ROOT, 'data', 'eurosat', '2750'))
CACHE_DIR = os.environ.get('LOWLABEL_CACHE', os.path.join(ROOT, 'data', 'lowlabel'))
SPLIT_SEED = 1234                              # same split as experiments/4class
CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']


def load_images():
    p = os.path.join(CACHE_DIR, 'rgb.npz')
    if os.path.exists(p):
        d = np.load(p)
        return d['X'], d['y']
    xs, ys = [], []
    for ci, c in enumerate(CLASSES):
        for f in sorted(os.listdir(os.path.join(DATA_DIR, c))):
            im = Image.open(os.path.join(DATA_DIR, c, f)).convert('RGB')
            xs.append(np.asarray(im).transpose(2, 0, 1))
            ys.append(ci)
    X, y = np.stack(xs), np.array(ys, dtype=np.int64)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(p, X=X, y=y)
    return X, y


def load_labels():
    return np.load(os.path.join(CACHE_DIR, 'rgb.npz'))['y']


def split_indices(y):
    g = np.random.RandomState(SPLIT_SEED)
    tr, va, te = [], [], []
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0]
        g.shuffle(idx)
        n_tr, n_va = int(0.7 * len(idx)), int(0.15 * len(idx))
        tr += list(idx[:n_tr]); va += list(idx[n_tr:n_tr + n_va]); te += list(idx[n_tr + n_va:])
    return np.array(tr), np.array(va), np.array(te)


def low_label_draw(y, train_idx, fraction, seed):
    """Stratified random `fraction` of the training split; smaller fractions are nested."""
    g = np.random.RandomState(50_000 + seed)
    out = []
    for c in range(len(CLASSES)):
        idx = train_idx[y[train_idx] == c].copy()
        g.shuffle(idx)
        out.append(idx[:int(round(fraction * len(idx)))])
    return np.concatenate(out)
