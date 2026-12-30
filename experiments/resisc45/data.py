"""RESISC45 (Cheng et al. 2017): 31,500 aerial images, 45 classes, resized from 256 to 64 pixels for the backbone of the EuroSAT studies.

The split is the public one of torchgeo (18,900 / 6,300 / 6,300).

usage: python data.py <folder with NWPU-RESISC45.zip and resisc45-{train,val,test}.txt>     -> data/resisc45_uint8.npz
"""
import io
import os
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'resisc45_uint8.npz')


def class_of(name):
    return re.sub(r'_\d+\.jpg$', '', name)


def main(src):
    z = zipfile.ZipFile(os.path.join(src, 'NWPU-RESISC45.zip'))
    raw = {os.path.basename(n): z.read(n) for n in z.namelist() if n.endswith('.jpg')}
    names = sorted(raw)
    classes = sorted({class_of(n) for n in names})
    assert len(names) == 31500 and len(classes) == 45

    def small(n):
        im = Image.open(io.BytesIO(raw[n])).convert('RGB')
        assert im.size == (256, 256)
        return np.asarray(im.resize((64, 64), Image.BICUBIC)).transpose(2, 0, 1)

    with ThreadPoolExecutor(6) as pool:
        X = np.stack(list(pool.map(small, names)))
    where, split = {n: i for i, n in enumerate(names)}, {}
    for part in ('train', 'val', 'test'):
        with open(os.path.join(src, f'resisc45-{part}.txt')) as f:
            split[part] = np.array([where[line.strip()] for line in f if line.strip()])
    assert sorted(np.concatenate(list(split.values()))) == list(range(31500))
    np.savez(CACHE, X=X, y=np.array([classes.index(class_of(n)) for n in names]), classes=np.array(classes), **split)
    print(X.shape, {k: len(v) for k, v in split.items()})


def load():
    d = np.load(CACHE)
    return d['X'], d['y'], {k: d[k] for k in ('train', 'val', 'test')}


if __name__ == '__main__':
    main(sys.argv[1])
