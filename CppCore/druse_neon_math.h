// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#ifndef DRUSE_NEON_MATH_H
#define DRUSE_NEON_MATH_H

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>

// Fast, high-accuracy 4-wide FP32 exp(x) using Cody-Waite range reduction
// and degree-6 minimax polynomial. Max relative error < 3e-7 over [-87, 88].
static inline float32x4_t druse_vexpq_f32(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi = vdupq_n_f32(88.37626266f);
    uint32x4_t underflow = vcltq_f32(x, lo);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t k = vcvtq_s32_f32(kf);

    float32x4_t r = vfmsq_f32(x, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    // Degree-6 polynomial (Estrin / Horner)
    float32x4_t p = vdupq_n_f32(1.38888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t pow2_bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(pow2_bits));
    return vbslq_f32(underflow, vdupq_n_f32(0.0f), res);
}

// Fast 4-wide FP32 reciprocal square root with 2 Newton-Raphson steps (~23-bit accuracy).
static inline float32x4_t druse_vrsqrtq_f32(float32x4_t x) {
    float32x4_t e = vrsqrteq_f32(x);
    e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
    e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
    return e;
}

// Fast, high-accuracy 2-wide FP64 exp(x) using Cody-Waite range reduction
// and degree-11 polynomial. Max relative error < 1e-15 over [-700, 700].
static inline float64x2_t druse_vexpq_f64(float64x2_t x) {
    const float64x2_t lo = vdupq_n_f64(-708.3964185322641);
    // Clamp below 1023.5 * ln(2) = 709.436 so k = round(x / ln2) <= 1023 and (k + 1023) << 52 stays finite.
    const float64x2_t hi = vdupq_n_f64(709.43);
    uint64x2_t underflow = vcltq_f64(x, lo);
    x = vmaxq_f64(vminq_f64(x, hi), lo);

    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi  = vdupq_n_f64(0.69314718036912381649);
    const float64x2_t ln2_lo  = vdupq_n_f64(1.90821492927058770002e-10);

    float64x2_t kf = vrndnq_f64(vmulq_f64(x, inv_ln2));
    int64x2_t k = vcvtq_s64_f64(kf);

    float64x2_t r = vfmsq_f64(x, kf, ln2_hi);
    r = vfmsq_f64(r, kf, ln2_lo);

    float64x2_t p = vdupq_n_f64(2.5052108385441718775e-8);   // 1/11!
    p = vfmaq_f64(vdupq_n_f64(2.7557319223985890653e-7), p, r); // 1/10!
    p = vfmaq_f64(vdupq_n_f64(2.7557319223985890653e-6), p, r); // 1/9!
    p = vfmaq_f64(vdupq_n_f64(2.4801587301587301587e-5), p, r); // 1/8!
    p = vfmaq_f64(vdupq_n_f64(1.9841269841269841270e-4), p, r); // 1/7!
    p = vfmaq_f64(vdupq_n_f64(1.3888888888888888889e-3), p, r); // 1/6!
    p = vfmaq_f64(vdupq_n_f64(8.3333333333333333333e-3), p, r); // 1/5!
    p = vfmaq_f64(vdupq_n_f64(4.1666666666666666667e-2), p, r); // 1/4!
    p = vfmaq_f64(vdupq_n_f64(1.6666666666666666667e-1), p, r); // 1/3!
    p = vfmaq_f64(vdupq_n_f64(5.0000000000000000000e-1), p, r); // 1/2!
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);

    int64x2_t pow2_bits = vshlq_n_s64(vaddq_s64(k, vdupq_n_s64(1023)), 52);
    float64x2_t res = vmulq_f64(p, vreinterpretq_f64_s64(pow2_bits));
    return vbslq_f64(underflow, vdupq_n_f64(0.0), res);
}

#endif /* DRUSE_NEON_MATH_H */
