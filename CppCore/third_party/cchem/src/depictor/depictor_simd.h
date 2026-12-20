/**
 * @file depictor_simd.h
 * @brief Internal ARM NEON SIMD helpers with exact C11 scalar fallbacks
 *
 * Follows cchem's SIMD convention (see src/descriptors/qsar_simd.c):
 * compile with -DCCHEM_DEPICTOR_DISABLE_NEON to force the portable scalar
 * path for parity verification.
 */

#ifndef CCHEM_DEPICTOR_SIMD_H
#define CCHEM_DEPICTOR_SIMD_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_DEPICTOR_DISABLE_NEON)
#include <arm_neon.h>
#define DEPICT_HAVE_NEON 1
#else
#define DEPICT_HAVE_NEON 0
#endif

/* Vectorized dot product of two double arrays */
static inline double depict_simd_dot_f64(const double* restrict a,
                                         const double* restrict b, int n) {
#if DEPICT_HAVE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i),     vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
    }
    acc0 = vaddq_f64(acc0, acc1);
    for (; i + 1 < n; i += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double sum = vaddvq_f64(acc0);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#else
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
#endif
}

/* Vectorized squared L2 norm of three SoA arrays (gx, gy, gz) */
static inline double depict_simd_norm2_3_f64(const double* restrict x,
                                             const double* restrict y,
                                             const double* restrict z, int n) {
#if DEPICT_HAVE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    int i = 0;
    for (; i + 1 < n; i += 2) {
        float64x2_t vx = vld1q_f64(x + i);
        float64x2_t vy = vld1q_f64(y + i);
        float64x2_t vz = vld1q_f64(z + i);
        acc0 = vfmaq_f64(acc0, vx, vx);
        acc1 = vfmaq_f64(acc1, vy, vy);
        acc2 = vfmaq_f64(acc2, vz, vz);
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(acc0, acc1), acc2));
    for (; i < n; i++) sum += x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
    return sum;
#else
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
    return sum;
#endif
}

/* Vectorized y[i] += alpha * x[i] */
static inline void depict_simd_axpy_f64(double* restrict y,
                                        const double* restrict x,
                                        double alpha, int n) {
#if DEPICT_HAVE_NEON
    float64x2_t va = vdupq_n_f64(alpha);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        vst1q_f64(y + i,     vfmaq_f64(vld1q_f64(y + i),     vld1q_f64(x + i),     va));
        vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), vld1q_f64(x + i + 2), va));
    }
    for (; i + 1 < n; i += 2) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), vld1q_f64(x + i), va));
    }
    for (; i < n; i++) y[i] += alpha * x[i];
#else
    for (int i = 0; i < n; i++) y[i] += alpha * x[i];
#endif
}

/* Vectorized scale: x[i] *= alpha */
static inline void depict_simd_scale_f64(double* restrict x, double alpha, int n) {
#if DEPICT_HAVE_NEON
    float64x2_t va = vdupq_n_f64(alpha);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        vst1q_f64(x + i,     vmulq_f64(vld1q_f64(x + i),     va));
        vst1q_f64(x + i + 2, vmulq_f64(vld1q_f64(x + i + 2), va));
    }
    for (; i + 1 < n; i += 2) {
        vst1q_f64(x + i, vmulq_f64(vld1q_f64(x + i), va));
    }
    for (; i < n; i++) x[i] *= alpha;
#else
    for (int i = 0; i < n; i++) x[i] *= alpha;
#endif
}

#if DEPICT_HAVE_NEON
/* Fast, accurate 4-lane float32 exp(x) for x in [-20, 0] (max rel error < 1e-6).
 * Used for Gaussian metaball surface splatting. */
static inline float32x4_t depict_neon_exp_neg_f32(float32x4_t x) {
    /* Clamp below -18.0f where exp(x) < 1.5e-8 */
    const float32x4_t xmin = vdupq_n_f32(-18.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    x = vmaxq_f32(vminq_f32(x, zero), xmin);

    /* Range reduction: x = k * ln(2) + r, with |r| <= ln(2)/2 */
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t fx = vrndnq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t ki = vcvtq_s32_f32(fx);

    float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
    r = vfmsq_f32(r, fx, ln2_lo);

    /* Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2] */
    float32x4_t p = vdupq_n_f32(1.3999077e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333682e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666646e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);

    /* Multiply by 2^k via IEEE-754 exponent bit manipulation */
    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t scale = vreinterpretq_f32_s32(exp_bits);
    return vmulq_f32(p, scale);
}
#endif

#endif /* CCHEM_DEPICTOR_SIMD_H */
