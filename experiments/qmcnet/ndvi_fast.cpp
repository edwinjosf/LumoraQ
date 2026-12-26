// Fast forward pass and adjoint gradient of the 8-qubit NDVI circuit (see NDVICircuit in circuits.py).
// Each layer is ISWAP(0,7), G1 RX(x), CNOT ring, G2 RX(x), with one 2x2 matrix G per qubit.
// 16 samples are simulated side by side in one AVX-512 (or two AVX2) registers.
// Build: g++ -O3 -march=native -ffast-math -shared -fPIC ndvi_fast.cpp -o libndvi.so
#include <cmath>
#include <cstring>

constexpr int W = 16, N = 8, D = 256;
typedef float V __attribute__((vector_size(W * sizeof(float))));
struct State { V re[D], im[D]; };
struct Gate { V re[2][2], im[2][2]; };
static const V zero = {};

static inline int bit(int i, int q) { return (i >> (N - 1 - q)) & 1; }

struct Tables {
    int ring[D], unring[D], swapped[D];
    bool differ[D];
    Tables() {
        for (int i = 0; i < D; i++) {
            int b = i;
            for (int q = 0; q < N; q++)
                if (bit(b, q)) b ^= 1 << (N - 1 - (q + 1) % N);
            unring[i] = b;          // basis state i is sent to b
            ring[b] = i;
            differ[i] = bit(i, 0) != bit(i, 7);
            swapped[i] = differ[i] ? i ^ (1 | 1 << 7) : i;
        }
    }
};
static const Tables T;

static void permute(State &s, const int *p) {
    static thread_local State t;
    for (int i = 0; i < D; i++) { t.re[i] = s.re[p[i]]; t.im[i] = s.im[p[i]]; }
    s = t;
}

static void iswap(State &s, float sign) {      // sign -1 gives the inverse
    static thread_local State t;
    for (int i = 0; i < D; i++) {
        int j = T.swapped[i];
        if (T.differ[i]) { t.re[i] = -sign * s.im[j]; t.im[i] = sign * s.re[j]; }
        else { t.re[i] = s.re[j]; t.im[i] = s.im[j]; }
    }
    s = t;
}

static void apply(State &s, const Gate &u, int q) {
    const int h = 1 << (N - 1 - q);
    const V ar = u.re[0][0], ai = u.im[0][0], br = u.re[0][1], bi = u.im[0][1];
    const V cr = u.re[1][0], ci = u.im[1][0], dr = u.re[1][1], di = u.im[1][1];
    for (int b = 0; b < D; b += 2 * h)
        for (int i = b; i < b + h; i++) {
            V xr = s.re[i], xi = s.im[i], yr = s.re[i + h], yi = s.im[i + h];
            s.re[i] = ar * xr - ai * xi + br * yr - bi * yi;
            s.im[i] = ar * xi + ai * xr + br * yi + bi * yr;
            s.re[i + h] = cr * xr - ci * xi + dr * yr - di * yi;
            s.im[i + h] = cr * xi + ci * xr + dr * yi + di * yr;
        }
}

static Gate dagger(const Gate &u) {
    Gate g;
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) { g.re[a][b] = u.re[b][a]; g.im[a][b] = -u.im[b][a]; }
    return g;
}

// g points at 8 floats: re, im of G00, G01, G10, G11. Returns G RX(x), or G X RX(x) if flip.
static Gate with_rx(const float *g, V c, V s, bool flip) {
    Gate u;
    for (int a = 0; a < 2; a++) {
        V r0 = zero + g[4 * a], i0 = zero + g[4 * a + 1], r1 = zero + g[4 * a + 2], i1 = zero + g[4 * a + 3];
        if (flip) { V t = r0; r0 = r1; r1 = t; t = i0; i0 = i1; i1 = t; }
        // columns of RX: (c, -is), (-is, c)
        u.re[a][0] = r0 * c + i1 * s; u.im[a][0] = i0 * c - r1 * s;
        u.re[a][1] = r1 * c + i0 * s; u.im[a][1] = i1 * c - r0 * s;
    }
    return u;
}

static void trig(const float *x, int n, V *c, V *s) {
    for (int q = 0; q < N; q++)
        for (int k = 0; k < W; k++) {
            float a = k < n ? 0.5f * x[k * N + q] : 0.f;
            c[q][k] = std::cos(a); s[q][k] = std::sin(a);
        }
}

// Undo gate U = G RX(x) on qubit q and add its gradients.
static void back(State &psi, State &lam, const float *g, int q, V c, V s, V &gx, V *gg) {
    Gate ud = dagger(with_rx(g, c, s, false));
    apply(psi, ud, q);
    V kr[2][2] = {}, ki[2][2] = {};                         // K_ab = sum conj(lam_a) psi_b
    const int h = 1 << (N - 1 - q);
    for (int b = 0; b < D; b += 2 * h)
        for (int i = b; i < b + h; i++)
            for (int a = 0; a < 2; a++) for (int d = 0; d < 2; d++) {
                V lr = lam.re[i + a * h], li = lam.im[i + a * h], pr = psi.re[i + d * h], pi = psi.im[i + d * h];
                kr[a][d] += lr * pr + li * pi;
                ki[a][d] += lr * pi - li * pr;
            }
    Gate f = with_rx(g, c, s, true);
    for (int a = 0; a < 2; a++) {
        for (int d = 0; d < 2; d++) gx += f.re[a][d] * ki[a][d] + f.im[a][d] * kr[a][d];
        // K RX^T, conjugated and doubled: torch's convention for complex gradients
        gg[4 * a + 0] += 2 * (kr[a][0] * c + ki[a][1] * s);
        gg[4 * a + 1] -= 2 * (ki[a][0] * c - kr[a][1] * s);
        gg[4 * a + 2] += 2 * (kr[a][1] * c + ki[a][0] * s);
        gg[4 * a + 3] -= 2 * (ki[a][1] * c - kr[a][0] * s);
    }
    apply(lam, ud, q);
}

// x (n, 8); g (3, 2, 8, 2, 2) complex; psi0 (256) complex; z (n, 8); fin: ceil(n / 16) states of scratch.
extern "C" void ndvi_forward(int n, const float *x, const float *g, const float *psi0, float *z, float *fin) {
    for (int o = 0; o < n; o += W) {
        const int m = n - o < W ? n - o : W;
        static thread_local State s;
        V c[N], sn[N];
        trig(x + o * N, m, c, sn);
        for (int i = 0; i < D; i++) { s.re[i] = zero + psi0[2 * i]; s.im[i] = zero + psi0[2 * i + 1]; }
        for (int l = 0; l < 3; l++) {
            if (l) iswap(s, 1);
            for (int q = 0; q < N; q++) apply(s, with_rx(g + 8 * (16 * l + q), c[q], sn[q], false), q);
            permute(s, T.ring);
            for (int q = 0; q < N; q++) apply(s, with_rx(g + 8 * (16 * l + 8 + q), c[q], sn[q], false), q);
        }
        V e[N] = {};
        for (int i = 0; i < D; i++) {
            V p = s.re[i] * s.re[i] + s.im[i] * s.im[i];
            for (int q = 0; q < N; q++) { if (bit(i, q)) e[q] -= p; else e[q] += p; }
        }
        for (int k = 0; k < m; k++) for (int q = 0; q < N; q++) z[(o + k) * N + q] = e[q][k];
        std::memcpy(fin + (size_t)(o / W) * D * 2 * W, &s, sizeof(State));
    }
}

// v (n, 8) is dL/dz. Writes gx (n, 8) and gg (3, 2, 8, 2, 2) complex.
extern "C" void ndvi_backward(int n, const float *x, const float *g, const float *fin, const float *v, float *gx, float *gg) {
    static thread_local V acc[3 * 16 * 8];
    std::memset(acc, 0, sizeof(acc));
    for (int o = 0; o < n; o += W) {
        const int m = n - o < W ? n - o : W;
        static thread_local State s, lam;
        V c[N], sn[N], w[N], dx[N] = {};
        trig(x + o * N, m, c, sn);
        for (int q = 0; q < N; q++) for (int k = 0; k < W; k++) w[q][k] = k < m ? v[(o + k) * N + q] : 0.f;
        std::memcpy(&s, fin + (size_t)(o / W) * D * 2 * W, sizeof(State));
        for (int i = 0; i < D; i++) {
            V t = zero;
            for (int q = 0; q < N; q++) { if (bit(i, q)) t -= w[q]; else t += w[q]; }
            lam.re[i] = t * s.re[i]; lam.im[i] = t * s.im[i];
        }
        for (int l = 2; l >= 0; l--) {
            for (int q = N - 1; q >= 0; q--) { int k = 16 * l + 8 + q; back(s, lam, g + 8 * k, q, c[q], sn[q], dx[q], acc + 8 * k); }
            permute(s, T.unring); permute(lam, T.unring);
            for (int q = N - 1; q >= 0; q--) { int k = 16 * l + q; back(s, lam, g + 8 * k, q, c[q], sn[q], dx[q], acc + 8 * k); }
            if (l) { iswap(s, -1); iswap(lam, -1); }
        }
        for (int k = 0; k < m; k++) for (int q = 0; q < N; q++) gx[(o + k) * N + q] = dx[q][k];
    }
    for (int j = 0; j < 3 * 16 * 8; j++) { float t = 0; for (int k = 0; k < W; k++) t += acc[j][k]; gg[j] = t; }
}
