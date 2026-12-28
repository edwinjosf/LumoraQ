"""Quantum and classical classification heads, trained many at a time.

Every parameter carries a leading model axis M, so one pass trains M independent heads (different
label draws and/or hyper-parameters) in a single batched computation. Models never interact.

All bottleneck heads share the layout
    f (2048) -> Linear -> BatchNorm -> n values -> middle block -> Linear -> 10
and differ only in the middle block. BatchNorm keeps the n values in the range where tanh is not
saturated; without it the circuit heads train poorly.

  vqc8 / vqc4    angles pi/2 tanh(.), RY encoding, 3 StronglyEntanglingLayers, <Z_i>  (72 / 36 weights)
  noent8         vqc8 with every CNOT removed                                        (72 weights)
  basic8         RY encoding, 2 BasicEntanglerLayers (RX + CNOT ring), <Z_i>         (16 weights)
  reup8          vqc8 with the RY encoding repeated before each layer                (72 weights)
  tanh8 / tanh4  tanh, then dense layer(s) with tanh                                 (72 / 36 weights)
  relu8          the same dense layer as tanh8 with ReLU activations                 (72 weights)
  none8          tanh only, no middle block                                          (0 weights)
  fc             no bottleneck: one Linear(2048, 10)

Circuits are simulated exactly. Wire 0 is the most significant bit, as in PennyLane.
"""
import math

import torch

HEADS = ['vqc8', 'vqc4', 'noent8', 'basic8', 'reup8', 'tanh8', 'tanh4', 'relu8', 'none8', 'fc']
N_IN, N_OUT = 2048, 10


def _rot(w):
    """PennyLane Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi); w (..., 3) -> (..., 2, 2)."""
    phi, theta, omega = w.unbind(-1)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    a, b = (phi + omega) / 2, (phi - omega) / 2
    re = torch.stack([c * torch.cos(a), -s * torch.cos(b), s * torch.cos(b), c * torch.cos(a)], -1)
    im = torch.stack([-c * torch.sin(a), -s * torch.sin(b), -s * torch.sin(b), c * torch.sin(a)], -1)
    return torch.complex(re, im).unflatten(-1, (2, 2))


def _rx(t):
    c, s, z = torch.cos(t / 2), torch.sin(t / 2), torch.zeros_like(t)
    return torch.complex(torch.stack([c, z, z, c], -1),
                         torch.stack([z, -s, -s, z], -1)).unflatten(-1, (2, 2))


def _ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([c, -s, s, c], -1).unflatten(-1, (2, 2))


def _kron_all(g):
    """g (..., k, 2, 2) -> Kronecker product over the k gates, (..., 2^k, 2^k)."""
    out = g[..., 0, :, :]
    for q in range(1, g.shape[-3]):
        h = g[..., q, :, :]
        out = (out[..., :, None, :, None] * h[..., None, :, None, :]).flatten(-4, -3).flatten(-2, -1)
    return out


def _apply_local(psi, gates):
    """Apply one gate per qubit. psi (M, B, 2^n); gates (M, 1 or B, n, 2, 2)."""
    n = gates.shape[-3]
    h = n // 2
    left, right = _kron_all(gates[..., :h, :, :]), _kron_all(gates[..., h:, :, :])
    v = psi.unflatten(-1, (2 ** h, 2 ** (n - h)))
    return (left @ v @ right.transpose(-1, -2)).flatten(-2)


def _ring_perm(n, r):
    """p with (U psi)[i] = psi[p[i]] for CNOT(i, i + r mod n), i = 0..n-1 in order."""
    idx = torch.arange(2 ** n)
    shift = n - 1 - torch.arange(n)
    bits = (idx[:, None] >> shift) & 1
    for i in range(n):
        bits[:, (i + r) % n] ^= bits[:, i]
    p = torch.empty_like(idx)
    p[(bits << shift).sum(1)] = idx
    return p


class Circuit:
    def __init__(self, n, layers, kind):
        self.n, self.layers, self.kind = n, layers, kind
        self.shape = (layers, n) if kind in ('basic', 'ry') else (layers, n, 3)
        idx = torch.arange(2 ** n)
        self.signs = (1 - 2 * ((idx[:, None] >> (n - 1 - torch.arange(n))) & 1)).float()
        # PennyLane's default ranges: l mod (n - 1) + 1 for strong layers, 1 for basic ones
        self.perms = [_ring_perm(n, 1 if kind in ('basic', 'reup', 'ry') else l % (n - 1) + 1)
                      for l in range(layers)]

    def __call__(self, angles, w):
        """angles (M, B, n), w (M, *shape) -> <Z_i> (M, B, n)."""
        enc = torch.stack([torch.cos(angles / 2), torch.sin(angles / 2)], -1)
        psi = enc[..., 0, :]
        for q in range(1, self.n):
            psi = (psi[..., :, None] * enc[..., q, None, :]).flatten(-2)
        psi = psi.to(torch.complex64)
        for l in range(self.layers):
            if l and self.kind == 'reup':
                psi = _apply_local(psi, _ry(angles).to(torch.complex64))
            if self.kind == 'basic':
                g = _rx(w[:, l])
            elif self.kind == 'ry':
                g = _ry(w[:, l]).to(torch.complex64)
            else:
                g = _rot(w[:, l])
            psi = _apply_local(psi, g[:, None])
            if self.kind != 'noent':
                psi = psi[..., self.perms[l]]
        return (psi.real ** 2 + psi.imag ** 2) @ self.signs


CIRCUITS = {'vqc8': (8, 3, 'strong'), 'vqc4': (4, 3, 'strong'), 'noent8': (8, 3, 'noent'),
            'basic8': (8, 2, 'basic'), 'reup8': (8, 3, 'reup')}


class Heads:
    """M independent heads of one kind; seeds[m] fixes the initial weights of model m."""

    def __init__(self, kind, seeds):
        self.kind = kind
        self.width = None if kind == 'fc' else int(kind[-1])
        self.circuit = Circuit(*CIRCUITS[kind]) if kind in CIRCUITS else None
        models = [self._init(s) for s in seeds]
        self.params = {k: torch.stack([m[k] for m in models]).requires_grad_() for k in models[0]}
        self.training = True
        self.mean = torch.zeros(len(models), 1, self.width or 1)
        self.var = torch.ones(len(models), 1, self.width or 1)

    def _init(self, seed):
        g = torch.Generator().manual_seed(7_000 + int(seed))
        p = {}

        def linear(name, i, o, bias=True):      # nn.Linear's default initialisation
            b = 1 / math.sqrt(i)
            p[name + '.w'] = (torch.rand(o, i, generator=g) * 2 - 1) * b
            if bias:
                p[name + '.b'] = (torch.rand(o, generator=g) * 2 - 1) * b

        if self.kind == 'fc':
            linear('post', N_IN, N_OUT)
            return p
        n = self.width
        linear('pre', N_IN, n)
        linear('post', n, N_OUT)
        p['bn_g'], p['bn_b'] = torch.ones(n), torch.zeros(n)
        if self.circuit:
            p['q'] = torch.rand(self.circuit.shape, generator=g) * 2 * math.pi
        elif self.kind in ('tanh8', 'relu8'):
            linear('mid', n, n)
        elif self.kind == 'tanh4':
            linear('mid', n, n)
            linear('mid2', n, n, bias=False)
        return p

    def n_weights(self):
        return sum(v[0].numel() for v in self.params.values())

    def _batch_norm(self, z):
        if self.training:
            mean, var = z.mean(1, keepdim=True), z.var(1, keepdim=True, unbiased=False)
            with torch.no_grad():
                self.mean.lerp_(mean, 0.1)
                self.var.lerp_(z.var(1, keepdim=True), 0.1)
        else:
            mean, var = self.mean, self.var
        return (z - mean) / (var + 1e-5).sqrt() * self.params['bn_g'][:, None] + self.params['bn_b'][:, None]

    def forward(self, f):
        """f (M, B, 2048) or (B, 2048) -> logits (M, B, 10)."""
        P = self.params

        def lin(name, x):
            y = x @ P[name + '.w'].transpose(1, 2)
            return y + P[name + '.b'][:, None] if name + '.b' in P else y

        if self.kind == 'fc':
            return lin('post', f)
        z = self._batch_norm(lin('pre', f))
        if self.circuit:
            z = self.circuit(torch.tanh(z) * math.pi / 2, P['q'])
        elif self.kind == 'relu8':
            z = torch.relu(lin('mid', torch.relu(z)))
        else:
            z = torch.tanh(z)
            for name in ('mid', 'mid2'):
                if name + '.w' in P:
                    z = torch.tanh(lin(name, z))
        return lin('post', z)


class BatchedAdamW:
    """AdamW with a learning rate and weight decay per model (decay on weight matrices only).

    `mult` is a per-model factor on the learning rate of everything after the 2048 -> n projection.
    """

    def __init__(self, params, lr, wd, mult):
        self.params, self.lr, self.wd, self.mult, self.t = params, lr, wd, mult, 0
        self.after = set() if 'pre.w' not in params else {k for k in params if not k.startswith('pre')}
        self.m = {k: torch.zeros_like(v) for k, v in params.items()}
        self.v = {k: torch.zeros_like(v) for k, v in params.items()}

    @torch.no_grad()
    def step(self, lr_scale=1.0):
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for k, p in self.params.items():
            g, view = p.grad, (-1,) + (1,) * (p.dim() - 1)
            lr = self.lr.view(view) * lr_scale
            if k in self.after:
                lr = lr * self.mult.view(view)
            if k.endswith('.w'):
                p.mul_(1 - lr * self.wd.view(view))
            self.m[k].mul_(0.9).add_(g, alpha=0.1)
            self.v[k].mul_(0.999).addcmul_(g, g, value=0.001)
            p.sub_(lr * (self.m[k] / c1) / ((self.v[k] / c2).sqrt() + 1e-8))
            p.grad = None


def train_heads(kind, F, y, idx, seeds, lr, wd, mult, epochs=50, bs=32, cosine=False):
    """Train M heads; idx (M, N) are each model's labelled images. Returns the trained Heads."""
    M, N = idx.shape
    heads = Heads(kind, seeds)
    opt = BatchedAdamW(heads.params, lr, wd, mult)
    gens = [torch.Generator().manual_seed(90_000 + int(s)) for s in seeds]
    steps, t = epochs * math.ceil(N / bs), 0
    for _ in range(epochs):
        order = torch.stack([torch.randperm(N, generator=g) for g in gens])
        shuffled = idx.gather(1, order)
        for i in range(0, N, bs):
            j = shuffled[:, i:i + bs]
            logits = heads.forward(F[j])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y[j].flatten(),
                                                     reduction='sum') / j.shape[1]
            loss.backward()
            opt.step(0.5 * (1 + math.cos(math.pi * t / steps)) if cosine else 1.0)
            t += 1
    heads.training = False
    return heads


@torch.no_grad()
def accuracy(heads, F, y, idx, bs=1024):
    """Accuracy of each model on images idx: (N,) shared by all models, or (M, N) one set each."""
    ok = 0
    for i in range(0, idx.shape[-1], bs):
        j = idx[..., i:i + bs]
        ok = ok + (heads.forward(F[j]).argmax(-1) == y[j]).sum(-1)
    return (ok / idx.shape[-1]).numpy()
