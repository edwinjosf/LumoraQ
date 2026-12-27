// Batch norm for channels-last images whose channel count is a multiple of 16, joined with an optional
// leaky ReLU and an optional 2 x 2 average pool. Same result as the PyTorch layers, in about a third of the time.
// x: bfloat16 [n, h, w, c]. Outputs are float32, the gradient for x is bfloat16.
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <vector>
typedef __m512 V;
static inline V load(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
static inline V act(V z, V s) { return _mm512_mask_mul_ps(z, _mm512_cmp_ps_mask(z, _mm512_setzero_ps(), _CMP_LT_OQ), z, s); }

extern "C" {

// mean and biased variance per channel
void bn_stats(const uint16_t* x, long n, long h, long w, long c, float* mean, float* var) {
    long L = c / 16, m = h * w;
    std::vector<double> s(c, 0.), q(c, 0.);
    alignas(64) float t[16];
    std::vector<V> a(L), b(L);
    for (long i = 0; i < n; i++) {
        for (long l = 0; l < L; l++) a[l] = b[l] = _mm512_setzero_ps();
        for (long p = 0; p < m; p++, x += c)
            for (long l = 0; l < L; l++) {
                V v = load(x + 16 * l);
                a[l] = _mm512_add_ps(a[l], v); b[l] = _mm512_fmadd_ps(v, v, b[l]);
            }
        for (long l = 0; l < L; l++) {
            _mm512_store_ps(t, a[l]); for (int j = 0; j < 16; j++) s[16 * l + j] += t[j];
            _mm512_store_ps(t, b[l]); for (int j = 0; j < 16; j++) q[16 * l + j] += t[j];
        }
    }
    double N = double(n) * m;
    for (long j = 0; j < c; j++) { mean[j] = s[j] / N; var[j] = q[j] / N - (s[j] / N) * (s[j] / N); }
}

// y = pool(act(k * x + d)); pool is 1 or 2, slope 1 means no activation
void bn_forward(const uint16_t* x, long n, long h, long w, long c, const float* k, const float* d, float slope, long pool, float* y) {
    V s = _mm512_set1_ps(slope), f = _mm512_set1_ps(.25f);
    if (pool == 1) {
        for (long p = 0; p < n * h * w; p++, x += c, y += c)
            for (long j = 0; j < c; j += 16)
                _mm512_storeu_ps(y + j, act(_mm512_fmadd_ps(load(x + j), _mm512_loadu_ps(k + j), _mm512_loadu_ps(d + j)), s));
        return;
    }
    for (long i = 0; i < n; i++) for (long r = 0; r < h; r += 2) for (long u = 0; u < w; u += 2, y += c) {
        const uint16_t* a = x + ((i * h + r) * w + u) * c;
        for (long j = 0; j < c; j += 16) {
            V K = _mm512_loadu_ps(k + j), D = _mm512_loadu_ps(d + j), t = _mm512_setzero_ps();
            for (long e : {0L, c, w * c, w * c + c}) t = _mm512_add_ps(t, act(_mm512_fmadd_ps(load(a + e + j), K, D), s));
            _mm512_storeu_ps(y + j, _mm512_mul_ps(t, f));
        }
    }
}

// g: gradient of the output. k = gamma / std, d = beta - mean * k. Returns gx, dgamma and dbeta.
void bn_backward(const uint16_t* x, const float* g, long n, long h, long w, long c, const float* mean, const float* std,
                 const float* k, const float* d, float slope, long pool, uint16_t* gx, float* dgamma, float* dbeta) {
    long L = c / 16;
    V one = _mm512_set1_ps(pool == 2 ? .25f : 1.f), low = _mm512_set1_ps(pool == 2 ? .25f * slope : slope), zero = _mm512_setzero_ps();
    std::vector<double> sb(c, 0.), sg(c, 0.);
    std::vector<V> a(L), b(L);
    alignas(64) float t[16];
    auto dz = [&](V v, long j, V G) {               // gradient at the batch-norm output
        V z = _mm512_fmadd_ps(v, _mm512_loadu_ps(k + j), _mm512_loadu_ps(d + j));
        return _mm512_mul_ps(G, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(z, zero, _CMP_LE_OQ), one, low));
    };
    for (long i = 0; i < n; i++) {
        for (long l = 0; l < L; l++) a[l] = b[l] = zero;
        for (long r = 0; r < h; r++) for (long u = 0; u < w; u++) {
            const uint16_t* X = x + ((i * h + r) * w + u) * c;
            const float* G = g + ((i * (h / pool) + r / pool) * (w / pool) + u / pool) * c;
            for (long l = 0; l < L; l++) {
                V v = load(X + 16 * l), e = dz(v, 16 * l, _mm512_loadu_ps(G + 16 * l));
                a[l] = _mm512_add_ps(a[l], e); b[l] = _mm512_fmadd_ps(e, _mm512_sub_ps(v, _mm512_loadu_ps(mean + 16 * l)), b[l]);
            }
        }
        for (long l = 0; l < L; l++) {
            _mm512_store_ps(t, a[l]); for (int j = 0; j < 16; j++) sb[16 * l + j] += t[j];
            _mm512_store_ps(t, b[l]); for (int j = 0; j < 16; j++) sg[16 * l + j] += t[j];
        }
    }
    double N = double(n) * h * w;
    std::vector<float> p(c), q(c);                  // gx = k * (dz - p - q * x)
    for (long j = 0; j < c; j++) {
        double gam = sg[j] / std[j];
        dgamma[j] = gam; dbeta[j] = sb[j];
        q[j] = gam / N / std[j]; p[j] = sb[j] / N - q[j] * mean[j];
    }
    for (long i = 0; i < n; i++) for (long r = 0; r < h; r++) for (long u = 0; u < w; u++) {
        long o = ((i * h + r) * w + u) * c;
        const float* G = g + ((i * (h / pool) + r / pool) * (w / pool) + u / pool) * c;
        for (long j = 0; j < c; j += 16) {
            V v = load(x + o + j), e = dz(v, j, _mm512_loadu_ps(G + j));
            e = _mm512_sub_ps(e, _mm512_fmadd_ps(v, _mm512_loadu_ps(q.data() + j), _mm512_loadu_ps(p.data() + j)));
            _mm256_storeu_si256((__m256i*)(gx + o + j), (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(e, _mm512_loadu_ps(k + j))));
        }
    }
}
}
