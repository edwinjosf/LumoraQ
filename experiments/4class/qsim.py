"""Small exact state-vector simulator (torch, batched) for the raw-pixel re-uploading VQC.

Same circuit as step7_rawpixels.VQC (PennyLane default.qubit), but 20-50x faster on CPU,
so we can afford 20+ seeds, several class subsets and image sizes.

Circuit on n qubits, L layers. Feature k (of F) goes to qubit k // m, m = ceil(F / n);
within a qubit its features are applied as RY, RZ, RY, RZ, ... (for F = 16, n = 8 this is
exactly RY(x_2q) RZ(x_2q+1) of step 7). Each layer: data block, then one
StronglyEntanglingLayers layer (Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi) on every
qubit, then CNOT(i, i+1 mod n) for i = 0..n-1). Readout <Z_i> -> Linear(n, classes).
Wire 0 is the most significant bit (PennyLane convention).
"""
import math

import torch
import torch.nn as nn

CDT = torch.complex64


def ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(CDT)


def rz(t):
    e = torch.exp(-0.5j * t.to(CDT))
    z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


def rot(phi, theta, omega):
    return rz(omega) @ ry(theta) @ rz(phi)


def cnot_ring_perm(n):
    """Index permutation p with (U psi)[i] = psi[p[i]] for CNOT(0,1) CNOT(1,2) ... CNOT(n-1,0)."""
    N = 2 ** n
    idx = torch.arange(N)
    bits = ((idx[:, None] >> (n - 1 - torch.arange(n))) & 1).clone()
    # apply gates to basis labels in order; we track where each basis state goes
    b = bits.clone()
    for i in range(n):
        c, t = i, (i + 1) % n
        b[:, t] ^= b[:, c]
    dest = (b * (2 ** (n - 1 - torch.arange(n)))).sum(1)   # basis i -> dest[i]
    p = torch.empty(N, dtype=torch.long)
    p[dest] = idx
    return p


def apply_1q(psi, U, q, n):
    """psi (B, 2^n); U (B, 2, 2) or (2, 2) acting on qubit q."""
    B = psi.shape[0]
    v = psi.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
    v0, v1 = v[:, :, 0], v[:, :, 1]
    if U.dim() == 2:
        U = U.unsqueeze(0)
    u = U.reshape(-1, 4, 1, 1)
    w0 = u[:, 0] * v0 + u[:, 1] * v1
    w1 = u[:, 2] * v0 + u[:, 3] * v1
    return torch.stack([w0, w1], 2).reshape(B, -1)


def z_signs(n):
    idx = torch.arange(2 ** n)
    bits = (idx[:, None] >> (n - 1 - torch.arange(n))) & 1
    return (1 - 2 * bits).float()        # (2^n, n)


class FastVQC(nn.Module):
    def __init__(self, n_features, n_qubits=8, layers=3, n_classes=4):
        super().__init__()
        self.F, self.n, self.L = n_features, n_qubits, layers
        self.m = math.ceil(n_features / n_qubits)
        self.scale = nn.Parameter(torch.ones(n_features))
        self.weights = nn.Parameter(torch.rand(layers, n_qubits, 3) * 2 * math.pi)  # PennyLane TorchLayer init
        self.post = nn.Linear(n_qubits, n_classes)
        self.register_buffer('perm', cnot_ring_perm(n_qubits))
        self.register_buffer('zs', z_signs(n_qubits))

    def data_gates(self, x):
        """Per-sample, per-qubit 2x2 data unitary, (B, n, 2, 2)."""
        B = x.shape[0]
        xs = x * self.scale
        pad = self.n * self.m - self.F
        if pad:
            xs = torch.cat([xs, xs.new_zeros(B, pad)], 1)
        xs = xs.reshape(B, self.n, self.m)
        U = None
        for j in range(self.m):
            g = ry(xs[..., j]) if j % 2 == 0 else rz(xs[..., j])
            U = g if U is None else g @ U
        return U

    def layer_unitary(self, l):
        w = self.weights[l]
        U = None
        for q in range(self.n):
            R = rot(w[q, 0], w[q, 1], w[q, 2])
            U = R if U is None else torch.kron(U, R)
        return U[self.perm]          # CNOT ring after the rotations

    def expz(self, x):
        B = x.shape[0]
        D = self.data_gates(x)
        psi = D[:, 0, :, 0]                      # first data block acts on |0...0>: product state
        for q in range(1, self.n):
            psi = (psi.unsqueeze(2) * D[:, q, :, 0].unsqueeze(1)).reshape(B, -1)
        for l in range(self.L):
            if l:
                for q in range(self.n):
                    psi = apply_1q(psi, D[:, q], q, self.n)
            psi = psi @ self.layer_unitary(l).T  # dense 2^n x 2^n: fastest on CPU for n = 8
        p = psi.real ** 2 + psi.imag ** 2
        return p @ self.zs

    def forward(self, x):
        return self.post(self.expz(x))
