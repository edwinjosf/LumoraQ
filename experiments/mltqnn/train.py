"""One training run with the paper's recipe: Adam, batches of 50, at most 200 epochs, stop after 10 epochs without a lower validation loss, keep the best epoch."""
import copy
import time

import torch
import torch.nn.functional as F

from model import Net

BATCH, EPOCHS, PATIENCE = 50, 200, 10


def losses(net, p, y, alpha):
    s, r = net(p)
    ce, mse = F.cross_entropy(s, y), F.mse_loss(r, p)
    return ce + alpha * mse, ce, mse, s


@torch.no_grad()
def score(net, x, y, alpha, n=200):
    tot = torch.zeros(4)
    for i in range(0, len(x), n):
        l, ce, mse, s = losses(net, x[i:i + n], y[i:i + n], alpha)
        tot += torch.stack([l, ce, mse, (s.argmax(1) == y[i:i + n]).float().mean()]) * len(s) / len(x)
    return dict(zip(('loss', 'ce', 'mse', 'acc'), tot.tolist()))


def fit(block, seed, lr, alpha, train, val, epochs=EPOCHS):
    """train, val: (data.Images, labels). Returns the network at its lowest validation loss, and a log."""
    torch.manual_seed(seed)
    net = Net(block)                                                    # the shared layers get the same start for every block, except the classifier
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr, eps=1e-7, fused=True)
    order = torch.Generator().manual_seed(seed)
    best, keep, curve, t = {'loss': float('inf')}, None, [], time.time()
    for e in range(epochs):
        idx = torch.randperm(len(train[0]), generator=order)
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            loss = losses(net, train[0][b], train[1][b], alpha)[0]
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        v = score(net, *val, alpha)
        curve.append(round(v['acc'], 4))
        if v['loss'] < best['loss']:
            best, keep = {**v, 'epoch': e}, copy.deepcopy(net.state_dict())
        elif e - best.get('epoch', 0) >= PATIENCE:                      # also stops a run whose loss is not a number
            break
    if keep is not None:
        net.load_state_dict(keep)
    return net, {'epochs': e + 1, 'best_epoch': best.get('epoch'), 'val_loss': best['loss'], 'val_acc': best.get('acc'), 'val_mse': best.get('mse'),
                 'seconds': round(time.time() - t, 1), 'curve': curve}
