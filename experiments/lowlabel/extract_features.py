"""Cache frozen ResNet50 features for every EuroSAT image: python extract_features.py he 64"""
import os
import sys
import time

import numpy as np
import torch

from backbone import ResNet50Features
from data import CACHE_DIR, load_images

weights, size = sys.argv[1], int(sys.argv[2])
X, _ = load_images()
net = ResNet50Features(weights, size).eval().to(memory_format=torch.channels_last)
bs = 256 if size <= 64 else 64
out, t0 = [], time.time()
with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
    for i in range(0, len(X), bs):
        out.append(net(torch.from_numpy(X[i:i + bs])).float().numpy())
        if i // bs % 20 == 0:
            print(i, f'{time.time() - t0:.0f}s', flush=True)
np.save(os.path.join(CACHE_DIR, f'feat_{weights}_{size}.npy'), np.concatenate(out))
print('done', f'{time.time() - t0:.0f}s')
