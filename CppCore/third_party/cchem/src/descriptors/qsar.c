/* Native inference for the three models fitted by benchmarks/qsar/train.py.
 * The input order, per-model standardization, weights and environment
 * dictionaries are exported together. C inference needs no ML runtime. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cchem/canonicalizer/invariant.h"
#include "qsar.h"
#include "qsar_features.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define QSAR_HAVE_NEON 1
#else
#define QSAR_HAVE_NEON 0
#endif

#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))
enum { COLUMNS = LENGTH(qsar_columns), WIDTH = COLUMNS + EMBED, MAX_HEAVY = 100, RADIUS = 2 };

typedef struct {
    uint64_t id;
    float linear;
    int rank;
} environment_t;

typedef struct {
    const float* projection;
    int n_projected;
    float w1[FIRST * WIDTH], b1[FIRST];
    float w2[SECOND * FIRST], b2[SECOND];
    float w3[SECOND], b3;
} network_t;

typedef struct {
    const environment_t* environments;
    int count;
    double mean[COLUMNS], dev[COLUMNS];
    double shift, scale, blend, intercept;
    float linear[COLUMNS];
    network_t networks[MEMBERS];
} model_t;

#include "logp_weights.h"
#include "logd74_weights.h"
#include "logs_weights.h"

typedef struct {
    uint64_t ids[MAX_HEAVY * (RADIUS + 1)];
    int count;
    double raw[COLUMNS];
} features_t;

/* The local training tables contain single-fragment organic molecules.
 * Do not silently neutralize or choose a fragment for an out-of-domain row. */
static bool supported(const molecule_t* mol, const model_t* model) {
    if (mol->num_fragments != 1 || !mol->rings_computed) return false;
    if (model == &logp_model && molecule_calc_charge(mol) != 0) return false;
    int carbon = 0, heavy = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->isotope || abs(a->charge) > 1) return false;
        /* Count the delocalized bond on aromatic sites as well. Bracketed
         * atoms can be radicals even when their valence is below the
         * parser's upper limit. Training excludes open-shell molecules. */
        int v = atom_bond_valence(a, mol) + a->implicit_h_count;
        int neutral = v - a->charge;
        switch (a->element) {
            case ELEM_H:
                if (a->charge || a->num_neighbors != 1) return false;
                continue;
            case ELEM_C:
                if (v != 4 - abs(a->charge)) return false;
                carbon++;
                break;
            case ELEM_N: if (neutral != 3) return false; break;
            case ELEM_O: if (neutral != 2) return false; break;
            case ELEM_F: case ELEM_Cl: case ELEM_Br:
                if (neutral != 1) return false;
                break;
            case ELEM_P:
                if (neutral != 3 && neutral != 5) return false;
                break;
            case ELEM_S:
                if (neutral != 2 && neutral != 4 && neutral != 6) return false;
                break;
            case ELEM_I:
                if (neutral != 1 && neutral != 3 && neutral != 5) return false;
                break;
            default: return false;
        }
        if (++heavy > MAX_HEAVY) return false;
    }
    return carbon > 0;
}

static cchem_status_t extract(const molecule_t* mol, features_t* f) {
    static _Thread_local const descriptor_def_t* cached_defs[COLUMNS];
    static _Thread_local bool defs_resolved = false;

    /* Resolve 216 feature descriptors once per thread (re-verify cheap pointer
     * against slot 0 in case registry was cleaned up and re-initialized). */
    if (!defs_resolved || cached_defs[0] != descriptor_get(qsar_columns[0])) {
        defs_resolved = false;
        for (int i = 0; i < COLUMNS; i++) {
            const descriptor_def_t* d = descriptor_get(qsar_columns[i]);
            /* Never call the fitted models recursively, even if a generated
             * feature list is accidentally edited. */
            if (!d || d->compute == qsar_logp || d->compute == qsar_logd74 || d->compute == qsar_logs)
                return CCHEM_ERROR_INVALID_INPUT;
            cached_defs[i] = d;
        }
        defs_resolved = true;
    }

    descriptor_value_t values[COLUMNS];
    cchem_status_t status = CCHEM_OK;
    if (descriptor_cache_generation() != 0) {
        /* Reuse the active outer batch token on the same molecule so we neither
         * miss already-populated caches nor evict them for subsequent modules. */
        for (int i = 0; i < COLUMNS; i++) {
            status = cached_defs[i]->compute(mol, &values[i]);
            if (status != CCHEM_OK) return status;
        }
    } else {
        status = descriptors_compute_resolved(mol, cached_defs, COLUMNS, values);
        if (status != CCHEM_OK) return status;
    }

    for (int i = 0; i < COLUMNS; i++) {
        f->raw[i] = cached_defs[i]->value_type == DESC_VALUE_INT ? (double)values[i].i : values[i].d;
        if (!isfinite(f->raw[i])) return CCHEM_ERROR_INVALID_INPUT;
    }
    f->count = molecule_circular_fingerprint(mol, RADIUS, f->ids, LENGTH(f->ids));
    return f->count < 0 ? (cchem_status_t)f->count : CCHEM_OK;
}

/* Branchless binary search (compiles to ARM csel, eliminating ~14 branch
 * mispredictions per circular environment lookup against L2-resident tables). */
static const environment_t* lookup(const model_t* model, uint64_t id) {
    const environment_t* base = model->environments;
    int len = model->count;
    if (len <= 0) return NULL;
    while (len > 1) {
        int half = len >> 1;
        base = (base[half].id <= id) ? (base + half) : base;
        len -= half;
    }
    return base->id == id ? base : NULL;
}

static double dot(const float* weights, const double* x, int n) {
    int i = 0;
    double sum = 0.0;
#if QSAR_HAVE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 3 < n; i += 4) {
        float32x4_t wf = vld1q_f32(weights + i);
        acc0 = vfmaq_f64(acc0, vcvt_f64_f32(vget_low_f32(wf)), vld1q_f64(x + i));
        acc1 = vfmaq_f64(acc1, vcvt_high_f64_f32(wf),          vld1q_f64(x + i + 2));
    }
    sum = vaddvq_f64(vaddq_f64(acc0, acc1));
#endif
    for (; i < n; i++) sum += (double)weights[i] * x[i];
    return sum;
}

#if QSAR_HAVE_NEON
/* Full-precision (< 2e-14 rel err) 2-wide NEON exp(x) via Cody-Waite + degree-11 Taylor */
static inline float64x2_t v_exp_f64(float64x2_t x) {
    const float64x2_t lo_clamp = vdupq_n_f64(-700.0);
    const float64x2_t hi_clamp = vdupq_n_f64(700.0);
    x = vminq_f64(vmaxq_f64(x, lo_clamp), hi_clamp);

    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi  = vdupq_n_f64(6.93147180369123816490e-1);
    const float64x2_t ln2_lo  = vdupq_n_f64(1.90821492927058770002e-10);

    float64x2_t n_f = vrndnq_f64(vmulq_f64(x, inv_ln2));
    float64x2_t r = vfmsq_f64(vfmsq_f64(x, n_f, ln2_hi), n_f, ln2_lo);

    /* Degree-11 Taylor polynomial for exp(r), |r| <= 0.3466 -> trunc error < 6e-15 */
    float64x2_t p = vdupq_n_f64(1.0 / 39916800.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),  p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),   p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),    p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),     p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),     p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),      p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),       p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5),             p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0),             p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0),             p, r);

    int64x2_t n_i = vcvtq_s64_f64(n_f);
    int64x2_t exp_bits = vshlq_n_s64(vaddq_s64(n_i, vdupq_n_s64(1023)), 52);
    return vmulq_f64(p, vreinterpretq_f64_s64(exp_bits));
}

static inline float64x2_t v_silu_f64(float64x2_t x) {
    float64x2_t denom = vaddq_f64(vdupq_n_f64(1.0), v_exp_f64(vnegq_f64(x)));
    return vdivq_f64(x, denom);
}

/* Lockstep 4-wide NEON SiLU: interleaves two float64x2_t Cody-Waite + degree-11
 * Taylor exp(-z) and vdivq_f64 chains to hide FMA and division latency (< 2e-14 err). */
static inline void v_silu_f64x4(float64x2_t z0, float64x2_t z1,
                                float64x2_t* o0, float64x2_t* o1) {
    const float64x2_t lo_clamp = vdupq_n_f64(-700.0);
    const float64x2_t hi_clamp = vdupq_n_f64(700.0);
    float64x2_t x0 = vminq_f64(vmaxq_f64(vnegq_f64(z0), lo_clamp), hi_clamp);
    float64x2_t x1 = vminq_f64(vmaxq_f64(vnegq_f64(z1), lo_clamp), hi_clamp);

    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi  = vdupq_n_f64(6.93147180369123816490e-1);
    const float64x2_t ln2_lo  = vdupq_n_f64(1.90821492927058770002e-10);

    float64x2_t nf0 = vrndnq_f64(vmulq_f64(x0, inv_ln2));
    float64x2_t nf1 = vrndnq_f64(vmulq_f64(x1, inv_ln2));
    float64x2_t r0 = vfmsq_f64(vfmsq_f64(x0, nf0, ln2_hi), nf0, ln2_lo);
    float64x2_t r1 = vfmsq_f64(vfmsq_f64(x1, nf1, ln2_hi), nf1, ln2_lo);

    float64x2_t c11 = vdupq_n_f64(1.0 / 39916800.0);
    float64x2_t c10 = vdupq_n_f64(1.0 / 3628800.0);
    float64x2_t c9  = vdupq_n_f64(1.0 / 362880.0);
    float64x2_t c8  = vdupq_n_f64(1.0 / 40320.0);
    float64x2_t c7  = vdupq_n_f64(1.0 / 5040.0);
    float64x2_t c6  = vdupq_n_f64(1.0 / 720.0);
    float64x2_t c5  = vdupq_n_f64(1.0 / 120.0);
    float64x2_t c4  = vdupq_n_f64(1.0 / 24.0);
    float64x2_t c3  = vdupq_n_f64(1.0 / 6.0);
    float64x2_t c2  = vdupq_n_f64(0.5);
    float64x2_t one = vdupq_n_f64(1.0);

    float64x2_t p0 = vfmaq_f64(c10, c11, r0), p1 = vfmaq_f64(c10, c11, r1);
    p0 = vfmaq_f64(c9,  p0, r0); p1 = vfmaq_f64(c9,  p1, r1);
    p0 = vfmaq_f64(c8,  p0, r0); p1 = vfmaq_f64(c8,  p1, r1);
    p0 = vfmaq_f64(c7,  p0, r0); p1 = vfmaq_f64(c7,  p1, r1);
    p0 = vfmaq_f64(c6,  p0, r0); p1 = vfmaq_f64(c6,  p1, r1);
    p0 = vfmaq_f64(c5,  p0, r0); p1 = vfmaq_f64(c5,  p1, r1);
    p0 = vfmaq_f64(c4,  p0, r0); p1 = vfmaq_f64(c4,  p1, r1);
    p0 = vfmaq_f64(c3,  p0, r0); p1 = vfmaq_f64(c3,  p1, r1);
    p0 = vfmaq_f64(c2,  p0, r0); p1 = vfmaq_f64(c2,  p1, r1);
    p0 = vfmaq_f64(one, p0, r0); p1 = vfmaq_f64(one, p1, r1);
    p0 = vfmaq_f64(one, p0, r0); p1 = vfmaq_f64(one, p1, r1);

    int64x2_t bias = vdupq_n_s64(1023);
    int64x2_t eb0 = vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(nf0), bias), 52);
    int64x2_t eb1 = vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(nf1), bias), 52);
    float64x2_t e0 = vmulq_f64(p0, vreinterpretq_f64_s64(eb0));
    float64x2_t e1 = vmulq_f64(p1, vreinterpretq_f64_s64(eb1));

    *o0 = vdivq_f64(z0, vaddq_f64(one, e0));
    *o1 = vdivq_f64(z1, vaddq_f64(one, e1));
}

/* 4-row-blocked zero-stall NEON matvec + bias + 4-wide lockstep SiLU:
 * 1 FMA per accumulator per 4-col iteration avoids back-to-back FMA stalls. */
static void dense_silu_neon(const float* restrict w, const float* restrict bias,
                            const double* restrict x, int rows, int cols,
                            double* restrict out) {
    int i = 0;
    for (; i + 3 < rows; i += 4) {
        const float* w0 = w + (size_t)i * (size_t)cols;
        const float* w1 = w0 + cols;
        const float* w2 = w1 + cols;
        const float* w3 = w2 + cols;
        float64x2_t a00 = vdupq_n_f64(0.0), a01 = vdupq_n_f64(0.0);
        float64x2_t a10 = vdupq_n_f64(0.0), a11 = vdupq_n_f64(0.0);
        float64x2_t a20 = vdupq_n_f64(0.0), a21 = vdupq_n_f64(0.0);
        float64x2_t a30 = vdupq_n_f64(0.0), a31 = vdupq_n_f64(0.0);
        int k = 0;
        for (; k + 3 < cols; k += 4) {
            float64x2_t x0 = vld1q_f64(x + k);
            float64x2_t x1 = vld1q_f64(x + k + 2);
            float32x4_t f0 = vld1q_f32(w0 + k);
            float32x4_t f1 = vld1q_f32(w1 + k);
            float32x4_t f2 = vld1q_f32(w2 + k);
            float32x4_t f3 = vld1q_f32(w3 + k);
            a00 = vfmaq_f64(a00, vcvt_f64_f32(vget_low_f32(f0)), x0);
            a01 = vfmaq_f64(a01, vcvt_high_f64_f32(f0),          x1);
            a10 = vfmaq_f64(a10, vcvt_f64_f32(vget_low_f32(f1)), x0);
            a11 = vfmaq_f64(a11, vcvt_high_f64_f32(f1),          x1);
            a20 = vfmaq_f64(a20, vcvt_f64_f32(vget_low_f32(f2)), x0);
            a21 = vfmaq_f64(a21, vcvt_high_f64_f32(f2),          x1);
            a30 = vfmaq_f64(a30, vcvt_f64_f32(vget_low_f32(f3)), x0);
            a31 = vfmaq_f64(a31, vcvt_high_f64_f32(f3),          x1);
        }
        double s0 = (double)bias[i]     + vaddvq_f64(vaddq_f64(a00, a01));
        double s1 = (double)bias[i + 1] + vaddvq_f64(vaddq_f64(a10, a11));
        double s2 = (double)bias[i + 2] + vaddvq_f64(vaddq_f64(a20, a21));
        double s3 = (double)bias[i + 3] + vaddvq_f64(vaddq_f64(a30, a31));
        for (; k < cols; k++) {
            double xk = x[k];
            s0 += (double)w0[k] * xk;
            s1 += (double)w1[k] * xk;
            s2 += (double)w2[k] * xk;
            s3 += (double)w3[k] * xk;
        }
        float64x2_t z01 = vsetq_lane_f64(s1, vdupq_n_f64(s0), 1);
        float64x2_t z23 = vsetq_lane_f64(s3, vdupq_n_f64(s2), 1);
        float64x2_t o01, o23;
        v_silu_f64x4(z01, z23, &o01, &o23);
        vst1q_f64(out + i,     o01);
        vst1q_f64(out + i + 2, o23);
    }
    for (; i < rows; i++) {
        double z = (double)bias[i] + dot(w + (size_t)i * (size_t)cols, x, cols);
        out[i] = z / (1.0 + exp(-z));
    }
}

/* Fused 3-member Layer-1 NEON GEMM: reads shared standardized x[0..COLUMNS-1]
 * ONCE across all 3 ensemble members (12 independent FMA accumulators), then
 * adds each member's 4D circular-environment projection and applies lockstep SiLU. */
static void dense_layer1_3members_neon(const network_t nets[3],
                                       const double* restrict x_shared,
                                       const double projected[3][EMBED],
                                       double out[3][FIRST]) {
    float64x2_t p0a = vld1q_f64(projected[0]),     p0b = vld1q_f64(projected[0] + 2);
    float64x2_t p1a = vld1q_f64(projected[1]),     p1b = vld1q_f64(projected[1] + 2);
    float64x2_t p2a = vld1q_f64(projected[2]),     p2b = vld1q_f64(projected[2] + 2);
    for (int i = 0; i < FIRST; i += 2) {
        const float* r00 = nets[0].w1 + (size_t)i * WIDTH;
        const float* r01 = r00 + WIDTH;
        const float* r10 = nets[1].w1 + (size_t)i * WIDTH;
        const float* r11 = r10 + WIDTH;
        const float* r20 = nets[2].w1 + (size_t)i * WIDTH;
        const float* r21 = r20 + WIDTH;

        float64x2_t a00 = vdupq_n_f64(0.0), b00 = vdupq_n_f64(0.0);
        float64x2_t a01 = vdupq_n_f64(0.0), b01 = vdupq_n_f64(0.0);
        float64x2_t a10 = vdupq_n_f64(0.0), b10 = vdupq_n_f64(0.0);
        float64x2_t a11 = vdupq_n_f64(0.0), b11 = vdupq_n_f64(0.0);
        float64x2_t a20 = vdupq_n_f64(0.0), b20 = vdupq_n_f64(0.0);
        float64x2_t a21 = vdupq_n_f64(0.0), b21 = vdupq_n_f64(0.0);

        for (int k = 0; k < COLUMNS; k += 4) {
            float64x2_t x0 = vld1q_f64(x_shared + k);
            float64x2_t x1 = vld1q_f64(x_shared + k + 2);
            float32x4_t f00 = vld1q_f32(r00 + k), f01 = vld1q_f32(r01 + k);
            float32x4_t f10 = vld1q_f32(r10 + k), f11 = vld1q_f32(r11 + k);
            float32x4_t f20 = vld1q_f32(r20 + k), f21 = vld1q_f32(r21 + k);
            a00 = vfmaq_f64(a00, vcvt_f64_f32(vget_low_f32(f00)), x0);
            b00 = vfmaq_f64(b00, vcvt_high_f64_f32(f00),          x1);
            a01 = vfmaq_f64(a01, vcvt_f64_f32(vget_low_f32(f01)), x0);
            b01 = vfmaq_f64(b01, vcvt_high_f64_f32(f01),          x1);
            a10 = vfmaq_f64(a10, vcvt_f64_f32(vget_low_f32(f10)), x0);
            b10 = vfmaq_f64(b10, vcvt_high_f64_f32(f10),          x1);
            a11 = vfmaq_f64(a11, vcvt_f64_f32(vget_low_f32(f11)), x0);
            b11 = vfmaq_f64(b11, vcvt_high_f64_f32(f11),          x1);
            a20 = vfmaq_f64(a20, vcvt_f64_f32(vget_low_f32(f20)), x0);
            b20 = vfmaq_f64(b20, vcvt_high_f64_f32(f20),          x1);
            a21 = vfmaq_f64(a21, vcvt_f64_f32(vget_low_f32(f21)), x0);
            b21 = vfmaq_f64(b21, vcvt_high_f64_f32(f21),          x1);
        }
        /* Add 4D environment projection (columns 216..219) per member */
        float32x4_t e00 = vld1q_f32(r00 + COLUMNS), e01 = vld1q_f32(r01 + COLUMNS);
        float32x4_t e10 = vld1q_f32(r10 + COLUMNS), e11 = vld1q_f32(r11 + COLUMNS);
        float32x4_t e20 = vld1q_f32(r20 + COLUMNS), e21 = vld1q_f32(r21 + COLUMNS);
        a00 = vfmaq_f64(a00, vcvt_f64_f32(vget_low_f32(e00)), p0a);
        b00 = vfmaq_f64(b00, vcvt_high_f64_f32(e00),          p0b);
        a01 = vfmaq_f64(a01, vcvt_f64_f32(vget_low_f32(e01)), p0a);
        b01 = vfmaq_f64(b01, vcvt_high_f64_f32(e01),          p0b);
        a10 = vfmaq_f64(a10, vcvt_f64_f32(vget_low_f32(e10)), p1a);
        b10 = vfmaq_f64(b10, vcvt_high_f64_f32(e10),          p1b);
        a11 = vfmaq_f64(a11, vcvt_f64_f32(vget_low_f32(e11)), p1a);
        b11 = vfmaq_f64(b11, vcvt_high_f64_f32(e11),          p1b);
        a20 = vfmaq_f64(a20, vcvt_f64_f32(vget_low_f32(e20)), p2a);
        b20 = vfmaq_f64(b20, vcvt_high_f64_f32(e20),          p2b);
        a21 = vfmaq_f64(a21, vcvt_f64_f32(vget_low_f32(e21)), p2a);
        b21 = vfmaq_f64(b21, vcvt_high_f64_f32(e21),          p2b);

        double s00 = (double)nets[0].b1[i]     + vaddvq_f64(vaddq_f64(a00, b00));
        double s01 = (double)nets[0].b1[i + 1] + vaddvq_f64(vaddq_f64(a01, b01));
        double s10 = (double)nets[1].b1[i]     + vaddvq_f64(vaddq_f64(a10, b10));
        double s11 = (double)nets[1].b1[i + 1] + vaddvq_f64(vaddq_f64(a11, b11));
        double s20 = (double)nets[2].b1[i]     + vaddvq_f64(vaddq_f64(a20, b20));
        double s21 = (double)nets[2].b1[i + 1] + vaddvq_f64(vaddq_f64(a21, b21));

        float64x2_t z0 = vsetq_lane_f64(s01, vdupq_n_f64(s00), 1);
        float64x2_t z1 = vsetq_lane_f64(s11, vdupq_n_f64(s10), 1);
        float64x2_t z2 = vsetq_lane_f64(s21, vdupq_n_f64(s20), 1);
        float64x2_t o0, o1;
        v_silu_f64x4(z0, z1, &o0, &o1);
        vst1q_f64(out[0] + i, o0);
        vst1q_f64(out[1] + i, o1);
        vst1q_f64(out[2] + i, v_silu_f64(z2));
    }
}
#else
static double silu(double x) {
    return x / (1.0 + exp(-x));
}
#endif

static double forward(const network_t* net, const double* x) {
    double a[FIRST], b[SECOND];
#if QSAR_HAVE_NEON
    dense_silu_neon(net->w1, net->b1, x, FIRST, WIDTH, a);
    dense_silu_neon(net->w2, net->b2, a, SECOND, FIRST, b);
#else
    for (int i = 0; i < FIRST; i++)
        a[i] = silu(net->b1[i] + dot(net->w1 + i * WIDTH, x, WIDTH));
    for (int i = 0; i < SECOND; i++)
        b[i] = silu(net->b2[i] + dot(net->w2 + i * FIRST, a, FIRST));
#endif
    return (double)net->b3 + dot(net->w3, b, SECOND);
}

static double predict(const model_t* model, const features_t* f) {
    double x[WIDTH], projected[MEMBERS][EMBED] = {{0}};
    int i = 0;
#if QSAR_HAVE_NEON
    float64x2_t vlo = vdupq_n_f64(-8.0);
    float64x2_t vhi = vdupq_n_f64(8.0);
    for (; i + 1 < COLUMNS; i += 2) {
        float64x2_t raw  = vld1q_f64(f->raw + i);
        float64x2_t mean = vld1q_f64(model->mean + i);
        float64x2_t dev  = vld1q_f64(model->dev + i);
        float64x2_t z = vdivq_f64(vsubq_f64(raw, mean), dev);
        vst1q_f64(x + i, vminq_f64(vmaxq_f64(z, vlo), vhi));
    }
#endif
    for (; i < COLUMNS; i++) {
        double z = (f->raw[i] - model->mean[i]) / model->dev[i];
        x[i] = fmin(8, fmax(-8, z));
    }
    double linear = model->intercept + dot(model->linear, x, COLUMNS);
    for (int idx = 0; idx < f->count; idx++) {
        const environment_t* env = lookup(model, f->ids[idx]);
        if (!env) continue;
        linear += env->linear;
        for (int j = 0; j < MEMBERS; j++) {
            const network_t* net = &model->networks[j];
            if (env->rank >= net->n_projected) continue;
            const float* proj = net->projection + (size_t)env->rank * EMBED;
#if QSAR_HAVE_NEON
            /* EMBED == 4: 2x float64x2_t vector add */
            float32x4_t pf = vld1q_f32(proj);
            vst1q_f64(projected[j],     vaddq_f64(vld1q_f64(projected[j]),     vcvt_f64_f32(vget_low_f32(pf))));
            vst1q_f64(projected[j] + 2, vaddq_f64(vld1q_f64(projected[j] + 2), vcvt_high_f64_f32(pf)));
#else
            for (int k = 0; k < EMBED; k++)
                projected[j][k] += proj[k];
#endif
        }
    }
    double neural = 0;
#if QSAR_HAVE_NEON
    if (MEMBERS == 3 && (COLUMNS % 4) == 0 && (FIRST % 2) == 0 && EMBED == 4) {
        double a[3][FIRST], b[SECOND];
        dense_layer1_3members_neon(model->networks, x, projected, a);
        for (int j = 0; j < 3; j++) {
            const network_t* net = &model->networks[j];
            dense_silu_neon(net->w2, net->b2, a[j], SECOND, FIRST, b);
            neural += (double)net->b3 + dot(net->w3, b, SECOND);
        }
    } else
#endif
    {
        for (int j = 0; j < MEMBERS; j++) {
            memcpy(x + COLUMNS, projected[j], sizeof(projected[j]));
            neural += forward(&model->networks[j], x);
        }
    }
    neural = model->shift + model->scale * (neural / MEMBERS);
    /* Only logP fits residuals from the analytical Crippen estimate. */
    double base = model == &logp_model ? f->raw[0] : 0;
    return base + (1 - model->blend) * neural + model->blend * linear;
}

static cchem_status_t compute(const molecule_t* mol, const model_t* model, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->d = NAN;
    if (!supported(mol, model)) return CCHEM_OK;
    static _Thread_local features_t features;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;
    uint64_t batch = descriptor_cache_generation();
    if (!batch || generation != batch || owner != mol) {
        generation = 0;
        cchem_status_t status = extract(mol, &features);
        if (status != CCHEM_OK) return status;
        owner = mol;
        generation = batch;
    }
    value->d = predict(model, &features);
    return CCHEM_OK;
}

cchem_status_t qsar_logp(const molecule_t* mol, descriptor_value_t* value) {
    return compute(mol, &logp_model, value);
}

cchem_status_t qsar_logd74(const molecule_t* mol, descriptor_value_t* value) {
    return compute(mol, &logd74_model, value);
}

cchem_status_t qsar_logs(const molecule_t* mol, descriptor_value_t* value) {
    return compute(mol, &logs_model, value);
}
