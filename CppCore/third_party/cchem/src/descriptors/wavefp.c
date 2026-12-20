/**
 * @file wavefp.c
 * @brief WaveFP — Kuramoto Characteristic-Wave Oscillator Fingerprint
 *
 * Original continuous molecular fingerprint grounded in coupled-oscillator
 * wave mechanics and multi-octave harmonic phase-space diffraction:
 *
 *  1. Each heavy atom u is assigned a 16-dimensional intrinsic physicochemical
 *     and topological state vector p_u (electronegativity, polarizability,
 *     McGowan volume, Wildman-Crippen LogP & MR, Ertl TPSA, HBD/HBA,
 *     physiological ionization, pi-aromaticity, ring strain/fusion, degree,
 *     attached H, valence/period/charge, local inductive bond dipole, and
 *     conjugation/flexibility). Explicit hydrogens are folded into their
 *     heavy parent so the representation is strictly H-invariant.
 *
 *  2. p_u is lifted onto the K-torus T^K via orthogonal multi-octave harmonic
 *     probes spanning 8 frequency bands (from macro-extensive gamma=0.06 to
 *     ultra-sharp local motif resolution gamma=3.90), yielding the injective
 *     characteristic wave psi_u^(0) = exp(i * theta_u^(0)).
 *
 *  3. For t = 1..radius, waves propagate across bonds with bond-order resonant
 *     phase shifts (single, ring-single, aromatic pi/3 yielding constructive
 *     6*pi/3 = 2*pi Huckel 4n+2 standing-wave resonance, double, triple) and
 *     evolve through nonlinear Kuramoto phase coupling with cross-octave
 *     interference.
 *
 *  4. At each scale t = 0..radius, the coherent molecular superposition
 *     sum_u (cos(theta_u^(t)), sin(theta_u^(t))) is accumulated, producing
 *     (radius + 1) * 2 * K floats.
 *
 * Properties:
 *  - Linear time O(V * K + radius * E * K), zero heap alloc for <= 256 atoms
 *  - Thread-safe (atomic one-time table init + thread-local scratch)
 *  - Strictly invariant to SMILES atom order, explicit H, and Kekule form
 *  - Explicit ARM64 NEON & x86-64 AVX2 SIMD paths with portable C11 fallback
 */

#include "cchem/compat.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define WAVEFP_USE_NEON 1
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define WAVEFP_USE_AVX2 1
#endif

#include "cchem/utils/descriptors.h"
#include "cchem/canonicalizer/element.h"
#include "properties.h"
#include "chemistry.h"
#include "crippen.h"

#define WAVE_TL_MAX_ATOMS 256
#define WAVE_P_DIM        16
#define WAVE_MAX_K        CCHEM_WAVE_FP_MAX_CHANNELS

/* ============================================================================
 * Deterministic Orthogonal Multi-Octave Harmonic Bank (One-Time Atomic Init)
 * ============================================================================ */

typedef struct {
    float en;
    float log_polz;
    float mcgowan;
    float val_m4;
    float per_m2;
} wave_elem_t;

static atomic_int g_wave_state; /* 0 = uninit, 1 = initializing, 2 = ready */
static wave_elem_t g_elem[ELEM_Og + 1];
static _Alignas(64) float g_W[WAVE_P_DIM][WAVE_MAX_K];
static _Alignas(64) float g_kr[WAVE_MAX_K];
static _Alignas(64) float g_ki[WAVE_MAX_K];
static _Alignas(64) float g_kx[WAVE_MAX_K];
static _Alignas(64) float g_al[WAVE_MAX_K];

static inline uint64_t wave_splitmix64(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static uint64_t wave_rng_next(uint64_t* state) {
    *state += UINT64_C(0x9e3779b97f4a7c15);
    return wave_splitmix64(*state);
}

static double wave_rng_normal(uint64_t* state) {
    double u1 = (double)(wave_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
    double u2 = (double)(wave_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static inline float wave_safe_f(double v, float fallback) {
    return isfinite(v) ? (float)v : fallback;
}

static void wave_init_tables(void) {
    if (atomic_load(&g_wave_state) == 2) return;

#ifdef _MSC_VER
    while (InterlockedCompareExchange(&g_wave_state, 1, 0) != 0) {
        if (atomic_load(&g_wave_state) == 2) return;
    }
#else
    int expected = 0;
    while (!atomic_compare_exchange_weak(&g_wave_state, &expected, 1)) {
        if (expected == 2) return;
        expected = 0;
    }
#endif

    for (int e = 0; e <= ELEM_Og; e++) {
        const elem_props_t* ep = &element_properties[e];
        int per = element_period((element_t)e);
        float pz = wave_safe_f(ep->polz, 1.76f);
        g_elem[e].en       = wave_safe_f(ep->en - 2.55, 0.0f);
        g_elem[e].log_polz = logf(1.0f + pz) - 1.0f;
        g_elem[e].mcgowan  = wave_safe_f(ep->mcgowan, 16.35f);
        g_elem[e].val_m4   = (float)(ep->val - 4);
        g_elem[e].per_m2   = (float)(per - 2);
    }

    /* 8 multi-scale octaves per 64-channel superblock (8 orthonormal rows per band) */
    static const double band_gammas[8] = { 0.06, 0.18, 0.45, 0.85, 1.35, 2.00, 2.85, 3.90 };
    static const double band_kr[8]     = { 0.12, 0.30, 0.65, 1.00, 1.35, 1.70, 2.05, 2.40 };
    static const double band_ki[8]     = { 0.10, 0.25, 0.55, 0.85, 1.15, 1.45, 1.75, 2.05 };
    static const double band_kx[8]     = { 0.06, 0.18, 0.40, 0.65, 0.90, 1.15, 1.40, 1.65 };
    static const double band_al[8]     = { 0.70, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15 };

    uint64_t rng = UINT64_C(0x5741564546503330);
    for (int sb = 0; sb < 4; sb++) {
        for (int b = 0; b < 8; b++) {
            double M[8][WAVE_P_DIM];
            double norms[8];
            for (int r = 0; r < 8; r++) {
                double sq = 0.0;
                for (int c = 0; c < WAVE_P_DIM; c++) {
                    double v = wave_rng_normal(&rng);
                    M[r][c] = v;
                    sq += v * v;
                }
                norms[r] = sqrt(sq);
            }
            /* Modified Gram-Schmidt orthonormalization */
            for (int r = 0; r < 8; r++) {
                for (int p = 0; p < r; p++) {
                    double dot = 0.0;
                    for (int c = 0; c < WAVE_P_DIM; c++) dot += M[r][c] * M[p][c];
                    for (int c = 0; c < WAVE_P_DIM; c++) M[r][c] -= dot * M[p][c];
                }
                double n2 = 0.0;
                for (int c = 0; c < WAVE_P_DIM; c++) n2 += M[r][c] * M[r][c];
                double inv = n2 > 1e-12 ? 1.0 / sqrt(n2) : 0.0;
                for (int c = 0; c < WAVE_P_DIM; c++) M[r][c] *= inv;
            }
            double g = band_gammas[b];
            for (int r = 0; r < 8; r++) {
                int k = sb * 64 + b * 8 + r;
                double sc = g * (norms[r] / sqrt((double)WAVE_P_DIM));
                for (int c = 0; c < WAVE_P_DIM; c++) {
                    g_W[c][k] = (float)(M[r][c] * sc);
                }
                g_kr[k] = (float)band_kr[b];
                g_ki[k] = (float)band_ki[b];
                g_kx[k] = (float)band_kx[b];
                g_al[k] = (float)band_al[b];
            }
        }
    }

    atomic_store(&g_wave_state, 2);
}

/* ============================================================================
 * Thread-Local Scratch (Zero Heap Allocations for <= 256 Heavy Atoms)
 * ============================================================================ */

typedef struct {
    int nbr[MAX_NEIGHBORS];
    float g[MAX_NEIGHBORS];
    float cr[MAX_NEIGHBORS];
    float sr[MAX_NEIGHBORS];
    int deg;
    float inv_deg;
} wave_adj_t;

static _Thread_local int tl_a2h[WAVE_TL_MAX_ATOMS];
static _Thread_local int tl_h2a[WAVE_TL_MAX_ATOMS];
static _Thread_local int tl_mr[WAVE_TL_MAX_ATOMS];
static _Thread_local wave_adj_t tl_adj[WAVE_TL_MAX_ATOMS];
static _Thread_local float tl_en[WAVE_TL_MAX_ATOMS];
static _Thread_local _Alignas(64) float tl_waves[6 * WAVE_TL_MAX_ATOMS * WAVE_MAX_K];
static _Thread_local _Alignas(64) float tl_xi_r[WAVE_MAX_K];
static _Thread_local _Alignas(64) float tl_xi_i[WAVE_MAX_K];

/* ============================================================================
 * Vectorized Minimax SinCos (Error < 3e-7, Zero libm Calls in Hot Loop)
 * ============================================================================ */

#if defined(WAVEFP_USE_NEON)
static inline void neon_sincos4(float32x4_t vx, float32x4_t* out_c, float32x4_t* out_s) {
    const float32x4_t v_inv2pi = vdupq_n_f32(0.15915494309189533577f);
    const float32x4_t v_twopi  = vdupq_n_f32(6.28318530717958647692f);
    const float32x4_t v_half   = vdupq_n_f32(0.5f);
    const float32x4_t v_qtr    = vdupq_n_f32(0.25f);
    const float32x4_t v_one    = vdupq_n_f32(1.0f);
    const float32x4_t v_zero   = vdupq_n_f32(0.0f);
    const float32x4_t v_s1     = vdupq_n_f32(-0.166666546f);
    const float32x4_t v_s2     = vdupq_n_f32( 0.008332161f);
    const float32x4_t v_s3     = vdupq_n_f32(-0.000195153f);
    const float32x4_t v_c1     = vdupq_n_f32(-0.499999906f);
    const float32x4_t v_c2     = vdupq_n_f32( 0.041666576f);
    const float32x4_t v_c3     = vdupq_n_f32(-0.001388732f);

    float32x4_t t  = vmulq_f32(vx, v_inv2pi);
    t = vsubq_f32(t, vrndnq_f32(t));
    float32x4_t a  = vabsq_f32(t);
    uint32x4_t over = vcgtq_f32(a, v_qtr);
    float32x4_t r  = vbslq_f32(over, vsubq_f32(v_half, a), a);
    float32x4_t z  = vmulq_f32(r, v_twopi);
    float32x4_t z2 = vmulq_f32(z, z);

    float32x4_t sp = vfmaq_f32(v_s1, z2, vfmaq_f32(v_s2, z2, v_s3));
    float32x4_t sv = vmulq_f32(z, vfmaq_f32(v_one, z2, sp));

    float32x4_t cp = vfmaq_f32(v_c1, z2, vfmaq_f32(v_c2, z2, v_c3));
    float32x4_t cv = vfmaq_f32(v_one, z2, cp);

    uint32x4_t neg_t = vcltq_f32(t, v_zero);
    *out_s = vbslq_f32(neg_t, vnegq_f32(sv), sv);
    *out_c = vbslq_f32(over,  vnegq_f32(cv), cv);
}
#elif defined(WAVEFP_USE_AVX2)
static inline void avx2_sincos8(__m256 vx, __m256* out_c, __m256* out_s) {
    const __m256 v_inv2pi = _mm256_set1_ps(0.15915494309189533577f);
    const __m256 v_twopi  = _mm256_set1_ps(6.28318530717958647692f);
    const __m256 v_half   = _mm256_set1_ps(0.5f);
    const __m256 v_qtr    = _mm256_set1_ps(0.25f);
    const __m256 v_one    = _mm256_set1_ps(1.0f);
    const __m256 v_signm  = _mm256_set1_ps(-0.0f);
    const __m256 v_s1     = _mm256_set1_ps(-0.166666546f);
    const __m256 v_s2     = _mm256_set1_ps( 0.008332161f);
    const __m256 v_s3     = _mm256_set1_ps(-0.000195153f);
    const __m256 v_c1     = _mm256_set1_ps(-0.499999906f);
    const __m256 v_c2     = _mm256_set1_ps( 0.041666576f);
    const __m256 v_c3     = _mm256_set1_ps(-0.001388732f);

    __m256 t  = _mm256_mul_ps(vx, v_inv2pi);
    t = _mm256_sub_ps(t, _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m256 a  = _mm256_andnot_ps(v_signm, t);
    __m256 over = _mm256_cmp_ps(a, v_qtr, _CMP_GT_OQ);
    __m256 r  = _mm256_blendv_ps(a, _mm256_sub_ps(v_half, a), over);
    __m256 z  = _mm256_mul_ps(r, v_twopi);
    __m256 z2 = _mm256_mul_ps(z, z);

    __m256 sp = _mm256_fmadd_ps(z2, v_s3, v_s2);
    sp = _mm256_fmadd_ps(z2, sp, v_s1);
    __m256 sv = _mm256_mul_ps(z, _mm256_fmadd_ps(z2, sp, v_one));

    __m256 cp = _mm256_fmadd_ps(z2, v_c3, v_c2);
    cp = _mm256_fmadd_ps(z2, cp, v_c1);
    __m256 cv = _mm256_fmadd_ps(z2, cp, v_one);

    *out_s = _mm256_xor_ps(sv, _mm256_and_ps(t, v_signm));
    *out_c = _mm256_xor_ps(cv, _mm256_and_ps(over, v_signm));
}
#else
static inline void scalar_sincos(float x, float* out_c, float* out_s) {
    const float INV_2PI = 0.15915494309189533577f;
    const float TWO_PI  = 6.28318530717958647692f;
    const float MAGIC   = 12582912.0f;
    float t = x * INV_2PI;
    t -= (t + MAGIC) - MAGIC;
    float a = t >= 0.0f ? t : -t;
    int over = a > 0.25f;
    float r = over ? (0.5f - a) : a;
    float z = r * TWO_PI;
    float z2 = z * z;
    float sv = z * (1.0f + z2 * (-0.166666546f + z2 * (0.008332161f - 0.000195153f * z2)));
    float cv = 1.0f + z2 * (-0.499999906f + z2 * (0.041666576f - 0.001388732f * z2));
    *out_s = t < 0.0f ? -sv : sv;
    *out_c = over ? -cv : cv;
}
#endif

/* Register-tiled Stage 1 projection + fused sincos + readout accumulation */
static void wave_project_and_lift(const float p[WAVE_P_DIM],
                                  float* restrict thu,
                                  float* restrict cu,
                                  float* restrict su,
                                  float* restrict out_c,
                                  float* restrict out_s,
                                  int K) {
#if defined(WAVEFP_USE_NEON)
    for (int k = 0; k < K; k += 16) {
        float32x4_t vp0 = vdupq_n_f32(p[0]);
        float32x4_t a0 = vmulq_f32(vld1q_f32(&g_W[0][k +  0]), vp0);
        float32x4_t a1 = vmulq_f32(vld1q_f32(&g_W[0][k +  4]), vp0);
        float32x4_t a2 = vmulq_f32(vld1q_f32(&g_W[0][k +  8]), vp0);
        float32x4_t a3 = vmulq_f32(vld1q_f32(&g_W[0][k + 12]), vp0);
        for (int c = 1; c < WAVE_P_DIM; c++) {
            float32x4_t vpc = vdupq_n_f32(p[c]);
            const float* wc = &g_W[c][k];
            a0 = vfmaq_f32(a0, vld1q_f32(wc +  0), vpc);
            a1 = vfmaq_f32(a1, vld1q_f32(wc +  4), vpc);
            a2 = vfmaq_f32(a2, vld1q_f32(wc +  8), vpc);
            a3 = vfmaq_f32(a3, vld1q_f32(wc + 12), vpc);
        }
        vst1q_f32(thu + k +  0, a0);
        vst1q_f32(thu + k +  4, a1);
        vst1q_f32(thu + k +  8, a2);
        vst1q_f32(thu + k + 12, a3);

        float32x4_t c0, s0, c1, s1, c2, s2, c3, s3;
        neon_sincos4(a0, &c0, &s0);
        neon_sincos4(a1, &c1, &s1);
        neon_sincos4(a2, &c2, &s2);
        neon_sincos4(a3, &c3, &s3);

        vst1q_f32(cu + k +  0, c0); vst1q_f32(su + k +  0, s0);
        vst1q_f32(cu + k +  4, c1); vst1q_f32(su + k +  4, s1);
        vst1q_f32(cu + k +  8, c2); vst1q_f32(su + k +  8, s2);
        vst1q_f32(cu + k + 12, c3); vst1q_f32(su + k + 12, s3);

        vst1q_f32(out_c + k +  0, vaddq_f32(vld1q_f32(out_c + k +  0), c0));
        vst1q_f32(out_c + k +  4, vaddq_f32(vld1q_f32(out_c + k +  4), c1));
        vst1q_f32(out_c + k +  8, vaddq_f32(vld1q_f32(out_c + k +  8), c2));
        vst1q_f32(out_c + k + 12, vaddq_f32(vld1q_f32(out_c + k + 12), c3));

        vst1q_f32(out_s + k +  0, vaddq_f32(vld1q_f32(out_s + k +  0), s0));
        vst1q_f32(out_s + k +  4, vaddq_f32(vld1q_f32(out_s + k +  4), s1));
        vst1q_f32(out_s + k +  8, vaddq_f32(vld1q_f32(out_s + k +  8), s2));
        vst1q_f32(out_s + k + 12, vaddq_f32(vld1q_f32(out_s + k + 12), s3));
    }
#elif defined(WAVEFP_USE_AVX2)
    for (int k = 0; k < K; k += 16) {
        __m256 vp0 = _mm256_set1_ps(p[0]);
        __m256 a0 = _mm256_mul_ps(_mm256_load_ps(&g_W[0][k + 0]), vp0);
        __m256 a1 = _mm256_mul_ps(_mm256_load_ps(&g_W[0][k + 8]), vp0);
        for (int c = 1; c < WAVE_P_DIM; c++) {
            __m256 vpc = _mm256_set1_ps(p[c]);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(&g_W[c][k + 0]), vpc, a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(&g_W[c][k + 8]), vpc, a1);
        }
        _mm256_storeu_ps(thu + k + 0, a0);
        _mm256_storeu_ps(thu + k + 8, a1);
        __m256 c0, s0, c1, s1;
        avx2_sincos8(a0, &c0, &s0);
        avx2_sincos8(a1, &c1, &s1);
        _mm256_storeu_ps(cu + k + 0, c0); _mm256_storeu_ps(su + k + 0, s0);
        _mm256_storeu_ps(cu + k + 8, c1); _mm256_storeu_ps(su + k + 8, s1);
        _mm256_storeu_ps(out_c + k + 0, _mm256_add_ps(_mm256_loadu_ps(out_c + k + 0), c0));
        _mm256_storeu_ps(out_c + k + 8, _mm256_add_ps(_mm256_loadu_ps(out_c + k + 8), c1));
        _mm256_storeu_ps(out_s + k + 0, _mm256_add_ps(_mm256_loadu_ps(out_s + k + 0), s0));
        _mm256_storeu_ps(out_s + k + 8, _mm256_add_ps(_mm256_loadu_ps(out_s + k + 8), s1));
    }
#else
    float p0 = p[0];
    for (int k = 0; k < K; k++) thu[k] = g_W[0][k] * p0;
    for (int c = 1; c < WAVE_P_DIM; c++) {
        float pc = p[c];
        const float* restrict wc = g_W[c];
        for (int k = 0; k < K; k++) thu[k] += wc[k] * pc;
    }
    for (int k = 0; k < K; k++) {
        float cf, sf;
        scalar_sincos(thu[k], &cf, &sf);
        cu[k] = cf;
        su[k] = sf;
        out_c[k] += cf;
        out_s[k] += sf;
    }
#endif
}

/* ============================================================================
 * Public API: molecule_wave_fingerprint
 * ============================================================================ */

int molecule_wave_fingerprint(const molecule_t* mol, int radius, int channels,
                              float* out, size_t capacity) {
    if (!mol || radius < 0 || radius > CCHEM_WAVE_FP_MAX_RADIUS ||
        channels < 64 || channels > CCHEM_WAVE_FP_MAX_CHANNELS || (channels % 64) != 0 ||
        !mol->rings_computed) {
        return CCHEM_ERROR_INVALID_INPUT;
    }

    int dim = (radius + 1) * 2 * channels;
    if (!out) return dim;
    if (capacity < (size_t)dim) return CCHEM_ERROR_INVALID_INPUT;

    wave_init_tables();
    memset(out, 0, (size_t)dim * sizeof(float));

    int n = mol->num_atoms;
    int nv = 0;
    for (int i = 0; i < n; i++) nv += (mol->atoms[i].element != ELEM_H);
    if (nv == 0) return dim;

    int K = channels;
    size_t stride = (size_t)K;
    size_t plane = (size_t)nv * stride;
    int use_heap = (n > WAVE_TL_MAX_ATOMS);

    int *a2h = tl_a2h, *h2a = tl_h2a, *mr = tl_mr;
    wave_adj_t *adj = tl_adj;
    float *en_arr = tl_en;
    float *waves_mem = tl_waves;

    if (use_heap) {
        a2h       = (int*)malloc((size_t)n * sizeof(int));
        h2a       = (int*)malloc((size_t)nv * sizeof(int));
        mr        = (int*)calloc((size_t)nv, sizeof(int));
        adj       = (wave_adj_t*)malloc((size_t)nv * sizeof(wave_adj_t));
        en_arr    = (float*)malloc((size_t)nv * sizeof(float));
        waves_mem = (float*)malloc(6 * plane * sizeof(float));
        if (!a2h || !h2a || !mr || !adj || !en_arr || !waves_mem) {
            free(a2h); free(h2a); free(mr); free(adj); free(en_arr); free(waves_mem);
            return CCHEM_ERROR_MEMORY;
        }
    } else {
        memset(mr, 0, (size_t)nv * sizeof(int));
    }

    float *th0 = waves_mem;
    float *c0  = th0 + plane;
    float *s0  = c0  + plane;
    float *th1 = s0  + plane;
    float *c1  = th1 + plane;
    float *s1  = c1  + plane;

    /* Map heavy atoms and cache normalized electronegativity */
    int pos = 0;
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element != ELEM_H) {
            a2h[i] = pos;
            h2a[pos] = i;
            const atom_t* a = &mol->atoms[i];
            int ei = (a->element >= 0 && a->element <= ELEM_Og) ? (int)a->element : 0;
            en_arr[pos] = g_elem[ei].en + 0.50f * (float)a->charge;
            pos++;
        } else {
            a2h[i] = -1;
        }
    }
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        for (int j = 0; j < ring->size; j++) {
            int u = a2h[ring->atoms[j]];
            if (u >= 0 && (mr[u] == 0 || ring->size < mr[u])) mr[u] = ring->size;
        }
    }

    /* Bond coupling & resonant phase shifts:
     * [0]=single_rot, [1]=single_ring, [2]=aromatic (pi/3 -> 6-ring 2*pi resonance!), [3]=double, [4]=triple */
    static const float B_G[5]  = { 0.85f, 1.00f, 1.20f, 1.35f, 1.55f };
    static const float B_CR[5] = { 0.8525245f, 0.6216100f, 0.5000000f, -0.0291995f, -0.5885011f };
    static const float B_SR[5] = { 0.5226872f, 0.7833269f, 0.8660254f,  0.9995736f,  0.8084964f };

    /* Stage 1: Intrinsic 16D atomic physics + t=0 characteristic wave lift */
    float* restrict out0_c = out;
    float* restrict out0_s = out + K;

    for (int u = 0; u < nv; u++) {
        int ai = h2a[u];
        const atom_t* a = &mol->atoms[ai];
        int ei = (a->element >= 0 && a->element <= ELEM_Og) ? (int)a->element : 0;
        const wave_elem_t* fe = &g_elem[ei];

        int h_cnt = a->implicit_h_count;
        int hdeg = 0, n_dbl = 0, n_trp = 0, n_rot = 0;
        float dsum = 0.0f;
        float en_u = en_arr[u];
        float en_grad = 0.0f;

        for (int j = 0; j < a->num_neighbors; j++) {
            int bi = a->neighbors[j];
            const atom_t* b = &mol->atoms[bi];
            if (b->element == ELEM_H) { h_cnt++; continue; }
            int v = a2h[bi];
            const bond_t* bond = &mol->bonds[a->neighbor_bonds[j]];
            int btype;
            if (bond->aromatic || bond->type == BOND_AROMATIC) { btype = 2; }
            else if (bond->type == BOND_TRIPLE) { btype = 4; n_trp++; }
            else if (bond->type == BOND_DOUBLE) { btype = 3; n_dbl++; }
            else if (bond->in_ring || (a->aromatic && b->aromatic)) { btype = 1; }
            else { btype = 0; n_rot++; }
            float bg = B_G[btype];
            adj[u].nbr[hdeg] = v;
            adj[u].g[hdeg] = bg;
            adj[u].cr[hdeg] = B_CR[btype];
            adj[u].sr[hdeg] = B_SR[btype];
            dsum += bg;
            en_grad += bg * (en_u - en_arr[v]);
            hdeg++;
        }
        adj[u].deg = hdeg;
        adj[u].inv_deg = 1.0f / sqrtf(dsum + 0.5f);

        wc_type_t wt = wc_atom_type(mol, a);
        double lip = wc_contributions[wt].logp;
        double mr_c = wc_contributions[wt].mr;
        if (h_cnt > 0) {
            wc_type_t ht = wc_hydrogen_type(mol, a);
            lip += h_cnt * wc_contributions[ht].logp;
            mr_c += h_cnt * wc_contributions[ht].mr;
        }

        bool is_hbd = hbond_donor(mol, a);
        bool is_hba = hbond_acceptor(mol, a);
        int polarity = pharmacophore_polarity(mol, a);
        bool is_conj = conjugated_atom(mol, a);

        float p[WAVE_P_DIM];
        p[0]  = en_u;
        p[1]  = fe->log_polz;
        p[2]  = 0.055f * (fe->mcgowan + (float)h_cnt * 8.71f) - 1.0f;
        p[3]  = wave_safe_f(lip, 0.0f);
        p[4]  = 0.12f * wave_safe_f(mr_c, 2.5f) - 0.5f;
        p[5]  = 0.045f * wave_safe_f(ertl_tpsa(mol, a), 0.0f);
        p[6]  = is_hbd ? (float)h_cnt * (polarity < 0 ? 1.4f : 1.0f) : 0.0f;
        p[7]  = is_hba ? (a->element == ELEM_N ? 1.15f : (a->element == ELEM_O ? 1.0f : 0.6f)) : 0.0f;
        p[8]  = (float)polarity;
        p[9]  = a->aromatic ? 1.0f : (n_trp ? 0.85f : (n_dbl ? 0.45f : -0.45f));
        p[10] = mr[u] > 0 ? (6.0f / (float)mr[u] + 0.35f * (float)(a->ring_count > 1 ? a->ring_count - 1 : 0)) : -0.35f;
        p[11] = 0.45f * (float)(hdeg - 2);
        p[12] = 0.35f * (float)(h_cnt - 1);
        p[13] = 0.40f * fe->val_m4 + 0.55f * fe->per_m2 + 0.35f * (float)a->charge;
        p[14] = en_grad / (dsum + 0.5f);
        p[15] = (is_conj ? 0.6f : -0.3f) + 0.25f * (float)(n_rot - 1);

        wave_project_and_lift(p,
                              th0 + (size_t)u * stride,
                              c0  + (size_t)u * stride,
                              s0  + (size_t)u * stride,
                              out0_c, out0_s, K);
    }

    /* Stage 2: Iterated Kuramoto Characteristic-Wave Refinement (t = 1..radius) */
    float *cur_th = th0, *cur_c = c0, *cur_s = s0;
    float *nxt_th = th1, *nxt_c = c1, *nxt_s = s1;
    float *xi_r = tl_xi_r, *xi_i = tl_xi_i;
    int mask = K - 1;
    int pow2 = ((K & mask) == 0);

    for (int t = 1; t <= radius; t++) {
        float* restrict out_tc = out + (size_t)t * (size_t)(2 * K);
        float* restrict out_ts = out_tc + K;

        for (int u = 0; u < nv; u++) {
            int deg = adj[u].deg;
            if (deg == 0) {
                memset(xi_r, 0, stride * sizeof(float));
                memset(xi_i, 0, stride * sizeof(float));
            } else {
                /* Register-tiled neighbor wave interference */
#if defined(WAVEFP_USE_NEON)
                for (int k = 0; k < K; k += 8) {
                    int v0 = adj[u].nbr[0];
                    float w0 = adj[u].g[0] * adj[v0].inv_deg;
                    float32x4_t vwc0 = vdupq_n_f32(w0 * adj[u].cr[0]);
                    float32x4_t vws0 = vdupq_n_f32(w0 * adj[u].sr[0]);
                    const float* cv0 = cur_c + (size_t)v0 * stride + k;
                    const float* sv0 = cur_s + (size_t)v0 * stride + k;
                    float32x4_t vc0 = vld1q_f32(cv0),     vs0 = vld1q_f32(sv0);
                    float32x4_t vc1 = vld1q_f32(cv0 + 4), vs1 = vld1q_f32(sv0 + 4);
                    float32x4_t r0 = vfmsq_f32(vmulq_f32(vwc0, vc0), vws0, vs0);
                    float32x4_t i0 = vfmaq_f32(vmulq_f32(vws0, vc0), vwc0, vs0);
                    float32x4_t r1 = vfmsq_f32(vmulq_f32(vwc0, vc1), vws0, vs1);
                    float32x4_t i1 = vfmaq_f32(vmulq_f32(vws0, vc1), vwc0, vs1);
                    for (int j = 1; j < deg; j++) {
                        int v = adj[u].nbr[j];
                        float w = adj[u].g[j] * adj[v].inv_deg;
                        float32x4_t vwc = vdupq_n_f32(w * adj[u].cr[j]);
                        float32x4_t vws = vdupq_n_f32(w * adj[u].sr[j]);
                        const float* cv = cur_c + (size_t)v * stride + k;
                        const float* sv = cur_s + (size_t)v * stride + k;
                        vc0 = vld1q_f32(cv);     vs0 = vld1q_f32(sv);
                        vc1 = vld1q_f32(cv + 4); vs1 = vld1q_f32(sv + 4);
                        r0 = vfmsq_f32(vfmaq_f32(r0, vwc, vc0), vws, vs0);
                        i0 = vfmaq_f32(vfmaq_f32(i0, vws, vc0), vwc, vs0);
                        r1 = vfmsq_f32(vfmaq_f32(r1, vwc, vc1), vws, vs1);
                        i1 = vfmaq_f32(vfmaq_f32(i1, vws, vc1), vwc, vs1);
                    }
                    vst1q_f32(xi_r + k,     r0); vst1q_f32(xi_i + k,     i0);
                    vst1q_f32(xi_r + k + 4, r1); vst1q_f32(xi_i + k + 4, i1);
                }
#elif defined(WAVEFP_USE_AVX2)
                for (int k = 0; k < K; k += 16) {
                    int v0 = adj[u].nbr[0];
                    float w0 = adj[u].g[0] * adj[v0].inv_deg;
                    __m256 vwc0 = _mm256_set1_ps(w0 * adj[u].cr[0]);
                    __m256 vws0 = _mm256_set1_ps(w0 * adj[u].sr[0]);
                    const float* cv0 = cur_c + (size_t)v0 * stride + k;
                    const float* sv0 = cur_s + (size_t)v0 * stride + k;
                    __m256 vc0 = _mm256_loadu_ps(cv0),     vs0 = _mm256_loadu_ps(sv0);
                    __m256 vc1 = _mm256_loadu_ps(cv0 + 8), vs1 = _mm256_loadu_ps(sv0 + 8);
                    __m256 r0 = _mm256_fnmadd_ps(vws0, vs0, _mm256_mul_ps(vwc0, vc0));
                    __m256 i0 = _mm256_fmadd_ps(vwc0, vs0, _mm256_mul_ps(vws0, vc0));
                    __m256 r1 = _mm256_fnmadd_ps(vws0, vs1, _mm256_mul_ps(vwc0, vc1));
                    __m256 i1 = _mm256_fmadd_ps(vwc0, vs1, _mm256_mul_ps(vws0, vc1));
                    for (int j = 1; j < deg; j++) {
                        int v = adj[u].nbr[j];
                        float w = adj[u].g[j] * adj[v].inv_deg;
                        __m256 vwc = _mm256_set1_ps(w * adj[u].cr[j]);
                        __m256 vws = _mm256_set1_ps(w * adj[u].sr[j]);
                        const float* cv = cur_c + (size_t)v * stride + k;
                        const float* sv = cur_s + (size_t)v * stride + k;
                        vc0 = _mm256_loadu_ps(cv);     vs0 = _mm256_loadu_ps(sv);
                        vc1 = _mm256_loadu_ps(cv + 8); vs1 = _mm256_loadu_ps(sv + 8);
                        r0 = _mm256_fnmadd_ps(vws, vs0, _mm256_fmadd_ps(vwc, vc0, r0));
                        i0 = _mm256_fmadd_ps(vwc, vs0, _mm256_fmadd_ps(vws, vc0, i0));
                        r1 = _mm256_fnmadd_ps(vws, vs1, _mm256_fmadd_ps(vwc, vc1, r1));
                        i1 = _mm256_fmadd_ps(vwc, vs1, _mm256_fmadd_ps(vws, vc1, i1));
                    }
                    _mm256_store_ps(xi_r + k,     r0); _mm256_store_ps(xi_i + k,     i0);
                    _mm256_store_ps(xi_r + k + 8, r1); _mm256_store_ps(xi_i + k + 8, i1);
                }
#else
                int v0 = adj[u].nbr[0];
                float w0 = adj[u].g[0] * adj[v0].inv_deg;
                float wc0 = w0 * adj[u].cr[0], ws0 = w0 * adj[u].sr[0];
                const float* restrict cv0 = cur_c + (size_t)v0 * stride;
                const float* restrict sv0 = cur_s + (size_t)v0 * stride;
                for (int k = 0; k < K; k++) {
                    xi_r[k] = wc0 * cv0[k] - ws0 * sv0[k];
                    xi_i[k] = ws0 * cv0[k] + wc0 * sv0[k];
                }
                for (int j = 1; j < deg; j++) {
                    int v = adj[u].nbr[j];
                    float w = adj[u].g[j] * adj[v].inv_deg;
                    float wc = w * adj[u].cr[j], ws = w * adj[u].sr[j];
                    const float* restrict cv = cur_c + (size_t)v * stride;
                    const float* restrict sv = cur_s + (size_t)v * stride;
                    for (int k = 0; k < K; k++) {
                        xi_r[k] += wc * cv[k] - ws * sv[k];
                        xi_i[k] += ws * cv[k] + wc * sv[k];
                    }
                }
#endif
            }

            float su_inv = adj[u].inv_deg;
            const float* restrict thu_prev = cur_th + (size_t)u * stride;
            float* restrict thu_next = nxt_th + (size_t)u * stride;
            float* restrict cu_next  = nxt_c  + (size_t)u * stride;
            float* restrict su_next  = nxt_s  + (size_t)u * stride;

            /* Fused Kuramoto phase update + sincos + readout accumulation */
#if defined(WAVEFP_USE_NEON)
            float32x4_t vsu = vdupq_n_f32(su_inv);
            for (int k = 0; k < K; k += 4) {
                int k2 = pow2 ? ((k + 20) & mask) : ((k + 20) % K);
                float32x4_t xr = vmulq_f32(vsu, vld1q_f32(xi_r + k));
                float32x4_t xi = vmulq_f32(vsu, vld1q_f32(xi_i + k));
                float32x4_t x2 = vmulq_f32(vsu, vsubq_f32(vld1q_f32(xi_r + k2), vld1q_f32(xi_i + k2)));
                float32x4_t th = vmulq_f32(vld1q_f32(g_al + k), vld1q_f32(thu_prev + k));
                th = vfmaq_f32(th, vld1q_f32(g_kr + k), xr);
                th = vfmaq_f32(th, vld1q_f32(g_ki + k), xi);
                th = vfmaq_f32(th, vld1q_f32(g_kx + k), x2);
                vst1q_f32(thu_next + k, th);
                float32x4_t cf, sf;
                neon_sincos4(th, &cf, &sf);
                vst1q_f32(cu_next + k, cf);
                vst1q_f32(su_next + k, sf);
                vst1q_f32(out_tc + k, vaddq_f32(vld1q_f32(out_tc + k), cf));
                vst1q_f32(out_ts + k, vaddq_f32(vld1q_f32(out_ts + k), sf));
            }
#elif defined(WAVEFP_USE_AVX2)
            __m256 vsu = _mm256_set1_ps(su_inv);
            for (int k = 0; k < K; k += 8) {
                int k2 = pow2 ? ((k + 24) & mask) : ((k + 24) % K);
                /* Match exact +20 shift across scalar/NEON/AVX2 via unaligned load! */
                int k2_20 = pow2 ? ((k + 20) & mask) : ((k + 20) % K);
                (void)k2;
                __m256 xr = _mm256_mul_ps(vsu, _mm256_load_ps(xi_r + k));
                __m256 xi = _mm256_mul_ps(vsu, _mm256_load_ps(xi_i + k));
                __m256 x2;
                if (k2_20 + 8 <= K) {
                    x2 = _mm256_mul_ps(vsu, _mm256_sub_ps(_mm256_loadu_ps(xi_r + k2_20),
                                                          _mm256_loadu_ps(xi_i + k2_20)));
                } else {
                    float tmp[8];
                    for (int m = 0; m < 8; m++) {
                        int idx = pow2 ? ((k + m + 20) & mask) : ((k + m + 20) % K);
                        tmp[m] = su_inv * (xi_r[idx] - xi_i[idx]);
                    }
                    x2 = _mm256_loadu_ps(tmp);
                }
                __m256 th = _mm256_mul_ps(_mm256_load_ps(g_al + k), _mm256_loadu_ps(thu_prev + k));
                th = _mm256_fmadd_ps(_mm256_load_ps(g_kr + k), xr, th);
                th = _mm256_fmadd_ps(_mm256_load_ps(g_ki + k), xi, th);
                th = _mm256_fmadd_ps(_mm256_load_ps(g_kx + k), x2, th);
                _mm256_storeu_ps(thu_next + k, th);
                __m256 cf, sf;
                avx2_sincos8(th, &cf, &sf);
                _mm256_storeu_ps(cu_next + k, cf);
                _mm256_storeu_ps(su_next + k, sf);
                _mm256_storeu_ps(out_tc + k, _mm256_add_ps(_mm256_loadu_ps(out_tc + k), cf));
                _mm256_storeu_ps(out_ts + k, _mm256_add_ps(_mm256_loadu_ps(out_ts + k), sf));
            }
#else
            for (int k = 0; k < K; k++) {
                int k2 = pow2 ? ((k + 20) & mask) : ((k + 20) % K);
                float xr = su_inv * xi_r[k];
                float xi = su_inv * xi_i[k];
                float x2 = su_inv * (xi_r[k2] - xi_i[k2]);
                float th = g_al[k] * thu_prev[k] + g_kr[k] * xr + g_ki[k] * xi + g_kx[k] * x2;
                thu_next[k] = th;
                float cf, sf;
                scalar_sincos(th, &cf, &sf);
                cu_next[k] = cf;
                su_next[k] = sf;
                out_tc[k] += cf;
                out_ts[k] += sf;
            }
#endif
        }

        float* tmp;
        tmp = cur_th; cur_th = nxt_th; nxt_th = tmp;
        tmp = cur_c;  cur_c  = nxt_c;  nxt_c  = tmp;
        tmp = cur_s;  cur_s  = nxt_s;  nxt_s  = tmp;
    }

    if (use_heap) {
        free(a2h); free(h2a); free(mr); free(adj); free(en_arr); free(waves_mem);
    }
    return dim;
}

/* ============================================================================
 * Fast Continuous Fingerprint Similarity & Distance Helpers
 * ============================================================================ */

double fingerprint_cosine_similarity(const float* a, const float* b, size_t len) {
    if (!a || !b || len == 0) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < len; i++) {
        double x = (double)a[i], y = (double)b[i];
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    double denom = sqrt(na * nb);
    return denom > 1e-15 ? dot / denom : 0.0;
}

double fingerprint_tanimoto_continuous(const float* a, const float* b, size_t len) {
    if (!a || !b || len == 0) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < len; i++) {
        double x = (double)a[i], y = (double)b[i];
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    double denom = na + nb - dot;
    return denom > 1e-15 ? dot / denom : 0.0;
}

double fingerprint_l2_distance_sq(const float* a, const float* b, size_t len) {
    if (!a || !b || len == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < len; i++) {
        double d = (double)a[i] - (double)b[i];
        sum += d * d;
    }
    return sum;
}
