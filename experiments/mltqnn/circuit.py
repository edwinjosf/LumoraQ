"""The 12-qubit circuit of Fan et al. (arXiv 2601.22195), computed exactly. Written from the paper and a reading of their code.

Qubits: 0-2 column and 3-5 row of a picture part, 6-8 its nine values, 9 the kernel, 10-11 the read-out. All trained gates act on a few qubits at a time:
qubits 6-9 only control them, and the position qubits fall into the pairs a = (3, 0), b = (4, 1), c = (5, 2). So the trained part is one small matrix per
setting of qubits 6-9, computed once per batch. test_mltqnn.py compares the result with a gate-by-gate simulation of all 12 qubits.
"""
import torch

C = torch.complex64
H = torch.tensor([[1., 1.], [1., -1.]]) / 2 ** .5
H3 = torch.kron(torch.kron(H, H), H).to(C)
H2 = torch.kron(H, H).to(C)
BITS = torch.tensor([[v >> 2 & 1, v >> 1 & 1, v & 1] for v in range(8)])
RING = torch.tensor([1., 1, 1, -1, 1, -1, -1, -1])              # CZ on every pair of three qubits
# order of their 64 outputs: qubits 8, 7, 6 as the bits of the channel number, with the minus state first
CHANNEL = torch.tensor([4 * (1 - (e & 1)) + 2 * (1 - (e >> 1 & 1)) + 1 - (e >> 2 & 1) for e in range(8)])


def rot(p):
    """Rx, then Ry, then Rz. [..., 3] angles -> [..., 2, 2]"""
    a, b, c = (p / 2).unbind(-1)
    ca, sa, cb, sb = a.cos(), a.sin(), b.cos(), b.sin()
    z = torch.complex(c.cos(), -c.sin())
    m = [z * torch.complex(cb * ca, sb * sa), z * torch.complex(-sb * ca, -cb * sa),
         z.conj() * torch.complex(sb * ca, -cb * sa), z.conj() * torch.complex(cb * ca, -sb * sa)]
    return torch.stack(m, -1).unflatten(-1, (2, 2))


def pair(p):
    """Rotations on two qubits, [6] angles -> [4, 4]"""
    u = rot(p.reshape(2, 3))
    return torch.kron(u[0].contiguous(), u[1].contiguous())


def trained(conv, loc, controlled=True):
    """The trained gates. Returns M[v, k, a', b', q10, a, b], with <-| already applied to qubit 11, and the matrix on c."""
    e = torch.eye(4, dtype=C)
    start = torch.zeros(2, 2, dtype=C); start[0, 0] = 1
    T = torch.einsum('xa,yb,rs->xyrsab', e, e, start).expand(8, 2, 4, 4, 2, 2, 4, 4)
    onc = e
    for j in range(3):
        L = [pair(loc[18 * j + 6 * i:18 * j + 6 * i + 6]) for i in range(3)]
        U = rot(conv[48 * j:48 * j + 48].reshape(2, 2, 4, 3))               # layer, kernel, position, 2, 2
        T = torch.einsum('xz,vkzyrsab->vkxyrsab', L[0], T)
        if controlled:
            on = torch.einsum('kxrt,vkxytsab->vkxyrsab', U[0], T)
            T = torch.where(BITS[:, j].bool().view(8, 1, 1, 1, 1, 1, 1, 1), on, T)
        T = torch.einsum('yz,vkxzrsab->vkxyrsab', L[1], T)
        if controlled:
            on = torch.einsum('kyst,vkxytab->vkxysab', U[1], T[:, :, :, :, 1])
            T = torch.stack([T[:, :, :, :, 0], on], 4)
        onc = L[2] @ onc
    return (T[:, :, :, :, :, 0] - T[:, :, :, :, :, 1]) / 2 ** .5, onc


def load_image(z, ring=True):
    """Amplitudes [B, c, b, a, v] of the nine data qubits. z: [B, 8, 8, 9] angles, rows first.

    Their CZ ring follows every one of the 64 picture parts without a control, so it cancels in even columns and stays in odd ones."""
    B = z.shape[0]
    u = rot(z.reshape(B, 64, 3, 3))[..., 0]
    s = torch.einsum('npi,npj,npk->npijk', u[:, :, 0], u[:, :, 1], u[:, :, 2]).reshape(B, 64, 8) / 8
    if ring:
        s = torch.stack([s[:, ::2], s[:, 1::2] * RING], 2).reshape(B, 64, 8)
    # position bits: 5 4 3 2 1 0 -> (5 2) (4 1) (3 0)
    return s.reshape(B, 2, 2, 2, 2, 2, 2, 8).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, 4, 4, 4, 8)


def features(z, conv, loc, entangling=True):
    """Their 64 outputs: 128 times the probability of each pattern of qubits 2, 5, 9, 6, 7, 8 in the X basis, with qubit 11 in the minus state.

    entangling=False leaves out the CZ ring and all controlled trained gates. What entanglement remains comes from loading the picture."""
    M, onc = trained(conv, loc, entangling)
    s = torch.einsum('dc,ncbav->ndbav', H2 @ onc, load_image(z, entangling))
    B = s.shape[0]
    # for each v: [B * 4, b a] @ [b a, k a' b' r]
    s = s.permute(4, 0, 1, 2, 3).reshape(8, B * 4, 16)
    m = M.permute(0, 6, 5, 1, 2, 3, 4).reshape(8, 16, 64)
    A = (s @ m).reshape(8, B, 4, 2, 32)
    A = torch.stack([A[:, :, :, 0] + A[:, :, :, 1], A[:, :, :, 0] - A[:, :, :, 1]], 3) / 2       # kernel qubit: started in |+>, read in the X basis
    A = (H3 @ A.reshape(8, -1)).reshape(8, B, 4, 2, 32)
    p = (A.real ** 2 + A.imag ** 2).sum(-1)                                                  # [v, B, c, k]
    return 128 * p[CHANNEL].permute(1, 2, 3, 0).reshape(B, 64)
