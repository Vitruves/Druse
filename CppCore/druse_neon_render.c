// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_neon.h"
#include "druse_neon_math.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 1. Parallel 2-pass ARM64 NEON Exclusive Prefix Sum (uint32_t)
// ============================================================================

typedef struct {
    const uint32_t *counts;
    uint32_t *outOffsets;
    uint32_t *blockSums;
    size_t count;
    size_t chunkSize;
} ScanCtx;

static void scan_sum_chunk(void *vctx, size_t b) {
    const ScanCtx *ctx = (const ScanCtx *)vctx;
    size_t start = b * ctx->chunkSize;
    size_t end = start + ctx->chunkSize;
    if (end > ctx->count) end = ctx->count;

    const uint32_t *p = ctx->counts + start;
    size_t n = end - start;

    uint32x4_t s0 = vdupq_n_u32(0);
    uint32x4_t s1 = vdupq_n_u32(0);
    uint32x4_t s2 = vdupq_n_u32(0);
    uint32x4_t s3 = vdupq_n_u32(0);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vaddq_u32(s0, vld1q_u32(p + i));
        s1 = vaddq_u32(s1, vld1q_u32(p + i + 4));
        s2 = vaddq_u32(s2, vld1q_u32(p + i + 8));
        s3 = vaddq_u32(s3, vld1q_u32(p + i + 12));
    }
    s0 = vaddq_u32(vaddq_u32(s0, s1), vaddq_u32(s2, s3));
    for (; i + 4 <= n; i += 4) {
        s0 = vaddq_u32(s0, vld1q_u32(p + i));
    }
    uint32_t total = vaddvq_u32(s0);
    for (; i < n; ++i) {
        total += p[i];
    }
    ctx->blockSums[b] = total;
}

static inline void neon_exclusive_scan_range(
    const uint32_t * __restrict counts,
    uint32_t * __restrict out,
    size_t n,
    uint32_t carry
) {
    const uint32x4_t zero = vdupq_n_u32(0);
    uint32x4_t vcarry = vdupq_n_u32(carry);

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32x4_t v = vld1q_u32(counts + i);
        // Inclusive scan within 4 lanes via Hillis-Steele shifts:
        // s1 = [v0, v0+v1, v1+v2, v2+v3]
        uint32x4_t s1 = vaddq_u32(v, vextq_u32(zero, v, 3));
        // incl = [v0, v0+v1, v0+v1+v2, v0+v1+v2+v3]
        uint32x4_t incl = vaddq_u32(s1, vextq_u32(zero, s1, 2));
        // excl = [0, v0, v0+v1, v0+v1+v2] + carry
        uint32x4_t excl = vaddq_u32(vextq_u32(zero, incl, 3), vcarry);
        vst1q_u32(out + i, excl);
        // Broadcast new carry = carry + incl[3]
        vcarry = vaddq_u32(vcarry, vdupq_laneq_u32(incl, 3));
    }

    uint32_t running = vgetq_lane_u32(vcarry, 0);
    for (; i < n; ++i) {
        out[i] = running;
        running += counts[i];
    }
}

static void scan_write_chunk(void *vctx, size_t b) {
    const ScanCtx *ctx = (const ScanCtx *)vctx;
    size_t start = b * ctx->chunkSize;
    size_t end = start + ctx->chunkSize;
    if (end > ctx->count) end = ctx->count;
    neon_exclusive_scan_range(ctx->counts + start, ctx->outOffsets + start, end - start, ctx->blockSums[b]);
}

uint32_t druse_neon_exclusive_scan_u32(
    const uint32_t *counts,
    uint32_t *outOffsets,
    size_t count
) {
    if (count == 0) return 0;

    // Small arrays: single-threaded NEON scan avoids GCD dispatch overhead
    if (count < 65536) {
        neon_exclusive_scan_range(counts, outOffsets, count, 0);
        return outOffsets[count - 1] + counts[count - 1];
    }

    // Parallel 2-pass scan across GCD workers (chunked to fit L2 cache nicely)
    size_t nChunks = 32;
    size_t chunkSize = (count + nChunks - 1) / nChunks;
    chunkSize = (chunkSize + 15) & ~(size_t)15;
    nChunks = (count + chunkSize - 1) / chunkSize;

    uint32_t blockSums[64];
    ScanCtx ctx = { counts, outOffsets, blockSums, count, chunkSize };

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(nChunks, q, &ctx, scan_sum_chunk);

    uint32_t total = 0;
    for (size_t b = 0; b < nChunks; ++b) {
        uint32_t s = blockSums[b];
        blockSums[b] = total;
        total += s;
    }

    dispatch_apply_f(nChunks, q, &ctx, scan_write_chunk);
    return total;
}

// ============================================================================
// 2. Parallel ARM64 NEON Surface Metric Coloring (ESP & Hydrophobicity)
// ============================================================================

typedef struct {
    uint8_t *base;
    size_t stride;
    size_t colorOffset;
    const float *values;
    size_t count;
    float scaleNeg;
    float scalePos;
    float baseR, baseG, baseB;
    float negDR, negDG, negDB;
    float posDR, posDG, posDB;
    float alpha;
    size_t chunkSize;
} SurfaceColorCtx;

static void color_surface_chunk(void *vctx, size_t chunkIdx) {
    const SurfaceColorCtx *ctx = (const SurfaceColorCtx *)vctx;
    size_t start = chunkIdx * ctx->chunkSize;
    size_t end = start + ctx->chunkSize;
    if (end > ctx->count) end = ctx->count;

    const float *vals = ctx->values;
    uint8_t *dst = ctx->base + ctx->colorOffset;
    const size_t stride = ctx->stride;

    const float32x4_t vZero    = vdupq_n_f32(0.0f);
    const float32x4_t vOne     = vdupq_n_f32(1.0f);
    const float32x4_t vInvNeg  = vdupq_n_f32(-1.0f / ctx->scaleNeg);
    const float32x4_t vInvPos  = vdupq_n_f32(1.0f / ctx->scalePos);
    const float32x4_t vBaseR   = vdupq_n_f32(ctx->baseR);
    const float32x4_t vBaseG   = vdupq_n_f32(ctx->baseG);
    const float32x4_t vBaseB   = vdupq_n_f32(ctx->baseB);
    const float32x4_t vNegDR   = vdupq_n_f32(ctx->negDR);
    const float32x4_t vNegDG   = vdupq_n_f32(ctx->negDG);
    const float32x4_t vNegDB   = vdupq_n_f32(ctx->negDB);
    const float32x4_t vPosDR   = vdupq_n_f32(ctx->posDR);
    const float32x4_t vPosDG   = vdupq_n_f32(ctx->posDG);
    const float32x4_t vPosDB   = vdupq_n_f32(ctx->posDB);
    const float32x4_t vAlpha   = vdupq_n_f32(ctx->alpha);

    size_t i = start;
    for (; i + 4 <= end; i += 4) {
        float32x4_t v = vld1q_f32(vals + i);
        uint32x4_t isNeg = vcltq_f32(v, vZero);

        float32x4_t tNeg = vminq_f32(vmaxq_f32(vmulq_f32(v, vInvNeg), vZero), vOne);
        float32x4_t tPos = vminq_f32(vmaxq_f32(vmulq_f32(v, vInvPos), vZero), vOne);
        float32x4_t t    = vbslq_f32(isNeg, tNeg, tPos);

        float32x4_t dR = vbslq_f32(isNeg, vNegDR, vPosDR);
        float32x4_t dG = vbslq_f32(isNeg, vNegDG, vPosDG);
        float32x4_t dB = vbslq_f32(isNeg, vNegDB, vPosDB);

        float32x4_t r = vfmaq_f32(vBaseR, dR, t);
        float32x4_t g = vfmaq_f32(vBaseG, dG, t);
        float32x4_t b = vfmaq_f32(vBaseB, dB, t);

        // Transpose 4x4 (r, g, b, a) into 4 RGBA float32x4_t vectors
        float32x4x2_t rg = vzipq_f32(r, g);
        float32x4x2_t ba = vzipq_f32(b, vAlpha);
        float32x4_t c0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(rg.val[0]), vreinterpretq_f64_f32(ba.val[0])));
        float32x4_t c1 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(rg.val[0]), vreinterpretq_f64_f32(ba.val[0])));
        float32x4_t c2 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(rg.val[1]), vreinterpretq_f64_f32(ba.val[1])));
        float32x4_t c3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(rg.val[1]), vreinterpretq_f64_f32(ba.val[1])));

        uint8_t *p = dst + i * stride;
        vst1q_f32((float *)(p),              c0);
        vst1q_f32((float *)(p + stride),     c1);
        vst1q_f32((float *)(p + 2 * stride), c2);
        vst1q_f32((float *)(p + 3 * stride), c3);
    }

    for (; i < end; ++i) {
        float v = vals[i];
        float t, dR, dG, dB;
        if (v < 0.0f) {
            t = -v / ctx->scaleNeg;
            dR = ctx->negDR; dG = ctx->negDG; dB = ctx->negDB;
        } else {
            t = v / ctx->scalePos;
            dR = ctx->posDR; dG = ctx->posDG; dB = ctx->posDB;
        }
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        float *c = (float *)(dst + i * stride);
        c[0] = ctx->baseR + dR * t;
        c[1] = ctx->baseG + dG * t;
        c[2] = ctx->baseB + dB * t;
        c[3] = ctx->alpha;
    }
}

static void dispatch_surface_color(SurfaceColorCtx *ctx) {
    if (ctx->count == 0) return;
    if (ctx->count < 16384) {
        ctx->chunkSize = ctx->count;
        color_surface_chunk(ctx, 0);
        return;
    }
    size_t nChunks = 16;
    ctx->chunkSize = ((ctx->count + nChunks - 1) / nChunks + 3) & ~(size_t)3;
    nChunks = (ctx->count + ctx->chunkSize - 1) / ctx->chunkSize;
    dispatch_apply_f(nChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ctx, color_surface_chunk);
}

void druse_neon_color_surface_esp(
    void *vertexBase,
    size_t vertexStride,
    size_t colorOffset,
    const float *values,
    size_t count,
    float maxAbs
) {
    SurfaceColorCtx ctx = {
        .base = (uint8_t *)vertexBase,
        .stride = vertexStride,
        .colorOffset = colorOffset,
        .values = values,
        .count = count,
        .scaleNeg = maxAbs,
        .scalePos = maxAbs,
        .baseR = 0.98f, .baseG = 0.98f, .baseB = 0.98f,
        .negDR = 0.90f - 0.98f, .negDG = 0.16f - 0.98f, .negDB = 0.16f - 0.98f,
        .posDR = 0.14f - 0.98f, .posDG = 0.26f - 0.98f, .posDB = 0.92f - 0.98f,
        .alpha = 0.85f,
        .chunkSize = count
    };
    dispatch_surface_color(&ctx);
}

void druse_neon_color_surface_hydrophobicity(
    void *vertexBase,
    size_t vertexStride,
    size_t colorOffset,
    const float *values,
    size_t count,
    float negativeScale,
    float positiveScale
) {
    SurfaceColorCtx ctx = {
        .base = (uint8_t *)vertexBase,
        .stride = vertexStride,
        .colorOffset = colorOffset,
        .values = values,
        .count = count,
        .scaleNeg = negativeScale,
        .scalePos = positiveScale,
        .baseR = 0.96f, .baseG = 0.97f, .baseB = 0.98f,
        .negDR = 0.16f - 0.96f, .negDG = 0.45f - 0.97f, .negDB = 0.84f - 0.98f,
        .posDR = 0.86f - 0.96f, .posDG = 0.64f - 0.97f, .posDB = 0.18f - 0.98f,
        .alpha = 0.85f,
        .chunkSize = count
    };
    dispatch_surface_color(&ctx);
}

// ============================================================================
// 3. ARM64 NEON Ribbon Mesh Generation (Catmull-Rom + Parallel Transport + Extrude)
// ============================================================================

// Matches struct RibbonVertex in Metal/ShaderTypes.h (64 bytes, 16-byte aligned)
typedef struct __attribute__((aligned(16))) {
    float pos[4];     // simd_float3 (16 bytes)
    float norm[4];    // simd_float3 (16 bytes)
    float color[4];   // simd_float4 (16 bytes)
    float tex[2];     // simd_float2 (8 bytes)
    uint32_t flags;   // uint32_t    (4 bytes)
    uint32_t _pad;    // padding     (4 bytes)
} DruseRibbonVertex;

_Static_assert(sizeof(DruseRibbonVertex) == 64, "DruseRibbonVertex must be 64 bytes");

// SS enum encoding matching Swift caller: 0=coil, 1=helix, 2=sheet, 3=turn
static const float kSSHalfW[4] = { 0.15f, 1.0f, 1.0f, 0.15f };
static const float kSSHalfH[4] = { 0.15f, 0.2f, 0.1f, 0.15f };
static const float kSSColor[4][4] = {
    { 0.55f, 0.55f, 0.55f, 1.0f }, // coil
    { 0.90f, 0.20f, 0.30f, 1.0f }, // helix
    { 0.95f, 0.85f, 0.15f, 1.0f }, // sheet
    { 0.30f, 0.80f, 0.90f, 1.0f }  // turn
};

size_t druse_neon_generate_ribbon(
    const float * __restrict caXYZ,
    const uint8_t * __restrict ssTypes,
    const uint8_t * __restrict selected,
    size_t n,
    int subs,
    int radialSegs,
    void * __restrict outVertices,
    uint32_t * __restrict outIndices
) {
    if (n < 2 || subs <= 0 || radialSegs <= 0) return 0;

    const size_t splineCount = (n - 1) * (size_t)subs + 1;
    const size_t ringSize = (size_t)radialSegs + 1;

    // Precompute Catmull-Rom basis weights w0..w3 and derivative weights dw0..dw3 for 0..<subs
    float *w0 = (float *)malloc((size_t)subs * 8 * sizeof(float));
    if (!w0) return 0;
    float *w1  = w0 + subs;
    float *w2  = w0 + 2 * subs;
    float *w3  = w0 + 3 * subs;
    float *dw0 = w0 + 4 * subs;
    float *dw1 = w0 + 5 * subs;
    float *dw2 = w0 + 6 * subs;
    float *dw3 = w0 + 7 * subs;

    for (int s = 0; s < subs; ++s) {
        float t = (float)s / (float)subs;
        float t2 = t * t;
        float t3 = t2 * t;
        w0[s]  = 0.5f * (-t + 2.0f * t2 - t3);
        w1[s]  = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
        w2[s]  = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
        w3[s]  = 0.5f * (-t2 + t3);

        dw0[s] = 0.5f * (-1.0f + 4.0f * t - 3.0f * t2);
        dw1[s] = 0.5f * (-10.0f * t + 9.0f * t2);
        dw2[s] = 0.5f * (1.0f + 8.0f * t - 9.0f * t2);
        dw3[s] = 0.5f * (-2.0f * t + 3.0f * t2);
    }

    // Precompute ring cos/sin and texU
    float *cosTab = (float *)malloc(ringSize * 3 * sizeof(float));
    if (!cosTab) { free(w0); return 0; }
    float *sinTab = cosTab + ringSize;
    float *uTab   = cosTab + 2 * ringSize;
    const float twoPiOverR = (2.0f * (float)M_PI) / (float)radialSegs;
    for (size_t j = 0; j < ringSize; ++j) {
        float theta = (float)j * twoPiOverR;
        cosTab[j] = cosf(theta);
        sinTab[j] = sinf(theta);
        uTab[j]   = (float)j / (float)radialSegs;
    }

    // Allocate compact SoA spline buffers (positions, tangents, normals)
    float *spX = (float *)malloc(splineCount * 10 * sizeof(float));
    uint8_t *spSS = (uint8_t *)malloc(splineCount * 2);
    if (!spX || !spSS) {
        free(w0); free(cosTab); free(spX); free(spSS);
        return 0;
    }
    float *spY   = spX + splineCount;
    float *spZ   = spX + 2 * splineCount;
    float *tgX   = spX + 3 * splineCount;
    float *tgY   = spX + 4 * splineCount;
    float *tgZ   = spX + 5 * splineCount;
    float *nmX   = spX + 6 * splineCount;
    float *nmY   = spX + 7 * splineCount;
    float *nmZ   = spX + 8 * splineCount;
    float *arrow = spX + 9 * splineCount;
    uint8_t *spSel = spSS + splineCount;

    // Step 1: NEON-vectorized Catmull-Rom position & tangent evaluation
    for (size_t seg = 0; seg < n - 1; ++seg) {
        size_t i0 = (seg > 0) ? seg - 1 : 0;
        size_t i1 = seg;
        size_t i2 = seg + 1;
        size_t i3 = (seg + 2 < n) ? seg + 2 : n - 1;

        float p0x = caXYZ[3 * i0],     p0y = caXYZ[3 * i0 + 1], p0z = caXYZ[3 * i0 + 2];
        float p1x = caXYZ[3 * i1],     p1y = caXYZ[3 * i1 + 1], p1z = caXYZ[3 * i1 + 2];
        float p2x = caXYZ[3 * i2],     p2y = caXYZ[3 * i2 + 1], p2z = caXYZ[3 * i2 + 2];
        float p3x = caXYZ[3 * i3],     p3y = caXYZ[3 * i3 + 1], p3z = caXYZ[3 * i3 + 2];

        uint8_t ss = ssTypes[i1] & 3;
        uint8_t isSel = selected ? ((selected[i1] | selected[i2]) ? 1 : 0) : 0;
        int isLastSheet = (ss == 2) && (seg == n - 2 || (ssTypes[i2] & 3) != 2);

        size_t base = seg * (size_t)subs;

        float32x4_t vp0x = vdupq_n_f32(p0x), vp0y = vdupq_n_f32(p0y), vp0z = vdupq_n_f32(p0z);
        float32x4_t vp1x = vdupq_n_f32(p1x), vp1y = vdupq_n_f32(p1y), vp1z = vdupq_n_f32(p1z);
        float32x4_t vp2x = vdupq_n_f32(p2x), vp2y = vdupq_n_f32(p2y), vp2z = vdupq_n_f32(p2z);
        float32x4_t vp3x = vdupq_n_f32(p3x), vp3y = vdupq_n_f32(p3y), vp3z = vdupq_n_f32(p3z);

        int s = 0;
        for (; s + 4 <= subs; s += 4) {
            float32x4_t vw0 = vld1q_f32(w0 + s), vw1 = vld1q_f32(w1 + s);
            float32x4_t vw2 = vld1q_f32(w2 + s), vw3 = vld1q_f32(w3 + s);

            float32x4_t px = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vw0, vp0x), vw1, vp1x), vw2, vp2x), vw3, vp3x);
            float32x4_t py = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vw0, vp0y), vw1, vp1y), vw2, vp2y), vw3, vp3y);
            float32x4_t pz = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vw0, vp0z), vw1, vp1z), vw2, vp2z), vw3, vp3z);

            vst1q_f32(spX + base + s, px);
            vst1q_f32(spY + base + s, py);
            vst1q_f32(spZ + base + s, pz);

            float32x4_t vd0 = vld1q_f32(dw0 + s), vd1 = vld1q_f32(dw1 + s);
            float32x4_t vd2 = vld1q_f32(dw2 + s), vd3 = vld1q_f32(dw3 + s);

            float32x4_t tx = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vd0, vp0x), vd1, vp1x), vd2, vp2x), vd3, vp3x);
            float32x4_t ty = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vd0, vp0y), vd1, vp1y), vd2, vp2y), vd3, vp3y);
            float32x4_t tz = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vd0, vp0z), vd1, vp1z), vd2, vp2z), vd3, vp3z);

            float32x4_t len2 = vfmaq_f32(vfmaq_f32(vmulq_f32(tx, tx), ty, ty), tz, tz);
            uint32x4_t valid = vcgtq_f32(len2, vdupq_n_f32(1e-8f));
            float32x4_t invL = vdivq_f32(vdupq_n_f32(1.0f), vsqrtq_f32(vmaxq_f32(len2, vdupq_n_f32(1e-12f))));

            tx = vbslq_f32(valid, vmulq_f32(tx, invL), vdupq_n_f32(0.0f));
            ty = vbslq_f32(valid, vmulq_f32(ty, invL), vdupq_n_f32(0.0f));
            tz = vbslq_f32(valid, vmulq_f32(tz, invL), vdupq_n_f32(1.0f));

            vst1q_f32(tgX + base + s, tx);
            vst1q_f32(tgY + base + s, ty);
            vst1q_f32(tgZ + base + s, tz);
        }
        for (; s < subs; ++s) {
            spX[base + s] = w0[s]*p0x + w1[s]*p1x + w2[s]*p2x + w3[s]*p3x;
            spY[base + s] = w0[s]*p0y + w1[s]*p1y + w2[s]*p2y + w3[s]*p3y;
            spZ[base + s] = w0[s]*p0z + w1[s]*p1z + w2[s]*p2z + w3[s]*p3z;
            float tx = dw0[s]*p0x + dw1[s]*p1x + dw2[s]*p2x + dw3[s]*p3x;
            float ty = dw0[s]*p0y + dw1[s]*p1y + dw2[s]*p2y + dw3[s]*p3y;
            float tz = dw0[s]*p0z + dw1[s]*p1z + dw2[s]*p2z + dw3[s]*p3z;
            float len = sqrtf(tx*tx + ty*ty + tz*tz);
            if (len > 0.0001f) {
                float inv = 1.0f / len;
                tgX[base + s] = tx * inv; tgY[base + s] = ty * inv; tgZ[base + s] = tz * inv;
            } else {
                tgX[base + s] = 0.0f; tgY[base + s] = 0.0f; tgZ[base + s] = 1.0f;
            }
        }
        float invSubs = 1.0f / (float)subs;
        for (int k = 0; k < subs; ++k) {
            spSS[base + k] = ss;
            spSel[base + k] = isSel;
            arrow[base + k] = isLastSheet ? ((float)k * invSubs) : 0.0f;
        }
    }

    // Last spline point
    size_t last = splineCount - 1;
    spX[last] = caXYZ[3 * (n - 1)];
    spY[last] = caXYZ[3 * (n - 1) + 1];
    spZ[last] = caXYZ[3 * (n - 1) + 2];
    tgX[last] = tgX[last - 1];
    tgY[last] = tgY[last - 1];
    tgZ[last] = tgZ[last - 1];
    spSS[last] = ssTypes[n - 1] & 3;
    spSel[last] = selected ? (selected[n - 1] ? 1 : 0) : 0;
    // Complete arrowhead taper to a closed point when the chain/segment terminates in a beta sheet.
    arrow[last] = ((ssTypes[n - 2] & 3) == 2 && spSS[last] == 2) ? 1.0f : 0.0f;

    // Step 2: Trig-free parallel transport frames
    // Initial normal = normalize(cross(t0, up))
    {
        float t0x = tgX[0], t0y = tgY[0], t0z = tgZ[0];
        float upx, upy, upz;
        if (fabsf(t0y) < 0.9f) { upx = 0.0f; upy = 1.0f; upz = 0.0f; }
        else                   { upx = 1.0f; upy = 0.0f; upz = 0.0f; }
        float nx = t0y * upz - t0z * upy;
        float ny = t0z * upx - t0x * upz;
        float nz = t0x * upy - t0y * upx;
        float inv = 1.0f / sqrtf(nx*nx + ny*ny + nz*nz);
        nmX[0] = nx * inv; nmY[0] = ny * inv; nmZ[0] = nz * inv;
    }

    // Minimal rotation from unit tPrev to unit tCurr using exact Rodriguez / quaternion
    // without acosf/sinf/cosf:
    // Let c = dot(tPrev, tCurr), v = cross(tPrev, tCurr).
    // For c > -0.99999f, q = normalize(1 + c, v) rotates tPrev -> tCurr exactly!
    for (size_t i = 1; i < splineCount; ++i) {
        float px = tgX[i - 1], py = tgY[i - 1], pz = tgZ[i - 1];
        float cx = tgX[i],     cy = tgY[i],     cz = tgZ[i];

        float bx = py * cz - pz * cy;
        float by = pz * cx - px * cz;
        float bz = px * cy - py * cx;
        float bLen2 = bx*bx + by*by + bz*bz;

        float nx = nmX[i - 1], ny = nmY[i - 1], nz = nmZ[i - 1];

        if (bLen2 >= 1e-8f) {
            float d = px * cx + py * cy + pz * cz;
            if (d > -0.9999f) {
                float qw = 1.0f + d;
                float qInv = 1.0f / sqrtf(qw*qw + bLen2);
                qw *= qInv;
                float qx = bx * qInv, qy = by * qInv, qz = bz * qInv;
                // Rotate n by unit quaternion (qw, qx, qy, qz):
                // uv = cross(q.xyz, n); uuv = cross(q.xyz, uv); n' = n + 2*(qw*uv + uuv)
                float uvx = qy * nz - qz * ny;
                float uvy = qz * nx - qx * nz;
                float uvz = qx * ny - qy * nx;
                float uuvx = qy * uvz - qz * uvy;
                float uuvy = qz * uvx - qx * uvz;
                float uuvz = qx * uvy - qy * uvx;
                nx += 2.0f * (qw * uvx + uuvx);
                ny += 2.0f * (qw * uvy + uuvy);
                nz += 2.0f * (qw * uvz + uuvz);
            } else {
                // 180-degree flip fallback (exact match with axis-angle)
                float bInv = 1.0f / sqrtf(bLen2);
                float ax = bx * bInv, ay = by * bInv, az = bz * bInv;
                float dn = 2.0f * (ax * nx + ay * ny + az * nz);
                nx = dn * ax - nx;
                ny = dn * ay - ny;
                nz = dn * az - nz;
            }
        }

        // Re-orthogonalize against tCurr
        float proj = nx * cx + ny * cy + nz * cz;
        float rx = nx - proj * cx;
        float ry = ny - proj * cy;
        float rz = nz - proj * cz;
        float rLen2 = rx*rx + ry*ry + rz*rz;
        if (rLen2 > 1e-8f) {
            float rInv = 1.0f / sqrtf(rLen2);
            nmX[i] = rx * rInv; nmY[i] = ry * rInv; nmZ[i] = rz * rInv;
        } else {
            nmX[i] = nmX[i - 1]; nmY[i] = nmY[i - 1]; nmZ[i] = nmZ[i - 1];
        }
    }

    // Step 3 & 4: NEON-vectorized cross-section extrusion + index generation (parallelized for large ribbons)
    typedef struct {
        const float *spX, *spY, *spZ;
        const float *tgX, *tgY, *tgZ;
        const float *nmX, *nmY, *nmZ;
        const float *arrow;
        const uint8_t *spSS, *spSel;
        const float *cosTab, *sinTab, *uTab;
        DruseRibbonVertex *verts;
        uint32_t *indices;
        size_t splineCount;
        size_t ringSize;
        int radialSegs;
        float invSplineSpan;
        size_t chunkSize;
    } RibbonExtrudeCtx;

    RibbonExtrudeCtx ectx = {
        spX, spY, spZ, tgX, tgY, tgZ, nmX, nmY, nmZ, arrow, spSS, spSel,
        cosTab, sinTab, uTab, (DruseRibbonVertex *)outVertices, outIndices,
        splineCount, ringSize, radialSegs,
        1.0f / (float)(splineCount > 1 ? splineCount - 1 : 1),
        splineCount
    };

    void (^extrudeRange)(size_t, size_t) = ^(size_t iStart, size_t iEnd) {
        const uint32_t rs32 = (uint32_t)ectx.ringSize;
        const uint32_t rsegs = (uint32_t)ectx.radialSegs;
        for (size_t i = iStart; i < iEnd; ++i) {
            float px = ectx.spX[i], py = ectx.spY[i], pz = ectx.spZ[i];
            float tx = ectx.tgX[i], ty = ectx.tgY[i], tz = ectx.tgZ[i];
            float nx = ectx.nmX[i], ny = ectx.nmY[i], nz = ectx.nmZ[i];
            float bx = ty * nz - tz * ny;
            float by = tz * nx - tx * nz;
            float bz = tx * ny - ty * nx;

            uint8_t ss = ectx.spSS[i];
            float halfW = kSSHalfW[ss];
            float halfH = kSSHalfH[ss];
            if (ss == 2 && ectx.arrow[i] > 0.001f) {
                float at = ectx.arrow[i];
                halfW *= 1.5f * (1.0f - at);
                float hScale = 1.0f - at * 0.5f;
                halfH *= (hScale > 0.2f ? hScale : 0.2f);
            }

            float invW = 1.0f / (halfW > 0.001f ? halfW : 0.001f);
            float invH = 1.0f / (halfH > 0.001f ? halfH : 0.001f);
            float texV = (float)i * ectx.invSplineSpan;
            uint32_t flag = (uint32_t)ectx.spSel[i];
            float32x4_t vCol = vld1q_f32(kSSColor[ss]);

            DruseRibbonVertex *ringOut = ectx.verts + i * ectx.ringSize;

            float32x4_t vpx = vdupq_n_f32(px), vpy = vdupq_n_f32(py), vpz = vdupq_n_f32(pz);
            float32x4_t vnx = vdupq_n_f32(nx), vny = vdupq_n_f32(ny), vnz = vdupq_n_f32(nz);
            float32x4_t vbx = vdupq_n_f32(bx), vby = vdupq_n_f32(by), vbz = vdupq_n_f32(bz);
            float32x4_t vHW = vdupq_n_f32(halfW), vHH = vdupq_n_f32(halfH);
            float32x4_t vIW = vdupq_n_f32(invW),  vIH = vdupq_n_f32(invH);

            size_t j = 0;
            for (; j + 4 <= ectx.ringSize; j += 4) {
                float32x4_t vc = vld1q_f32(ectx.cosTab + j);
                float32x4_t vs = vld1q_f32(ectx.sinTab + j);

                float32x4_t lx = vmulq_f32(vc, vHW);
                float32x4_t ly = vmulq_f32(vs, vHH);

                float32x4_t sx = vfmaq_f32(vfmaq_f32(vpx, vnx, lx), vbx, ly);
                float32x4_t sy = vfmaq_f32(vfmaq_f32(vpy, vny, lx), vby, ly);
                float32x4_t sz = vfmaq_f32(vfmaq_f32(vpz, vnz, lx), vbz, ly);

                float32x4_t enx = vmulq_f32(vc, vIW);
                float32x4_t eny = vmulq_f32(vs, vIH);

                float32x4_t lnx = vfmaq_f32(vmulq_f32(vnx, enx), vbx, eny);
                float32x4_t lny = vfmaq_f32(vmulq_f32(vny, enx), vby, eny);
                float32x4_t lnz = vfmaq_f32(vmulq_f32(vnz, enx), vbz, eny);

                float32x4_t nLen2 = vfmaq_f32(vfmaq_f32(vmulq_f32(lnx, lnx), lny, lny), lnz, lnz);
                float32x4_t nInv  = druse_vrsqrtq_f32(vmaxq_f32(nLen2, vdupq_n_f32(1e-12f)));
                lnx = vmulq_f32(lnx, nInv);
                lny = vmulq_f32(lny, nInv);
                lnz = vmulq_f32(lnz, nInv);

                float sxa[4], sya[4], sza[4], nxa[4], nya[4], nza[4];
                vst1q_f32(sxa, sx); vst1q_f32(sya, sy); vst1q_f32(sza, sz);
                vst1q_f32(nxa, lnx); vst1q_f32(nya, lny); vst1q_f32(nza, lnz);

                for (int lane = 0; lane < 4; ++lane) {
                    DruseRibbonVertex *v = ringOut + j + (size_t)lane;
                    v->pos[0] = sxa[lane]; v->pos[1] = sya[lane]; v->pos[2] = sza[lane]; v->pos[3] = 0.0f;
                    v->norm[0] = nxa[lane]; v->norm[1] = nya[lane]; v->norm[2] = nza[lane]; v->norm[3] = 0.0f;
                    vst1q_f32(v->color, vCol);
                    v->tex[0] = ectx.uTab[j + (size_t)lane];
                    v->tex[1] = texV;
                    v->flags = flag;
                    v->_pad = 0;
                }
            }
            for (; j < ectx.ringSize; ++j) {
                float c = ectx.cosTab[j], s = ectx.sinTab[j];
                float lx = c * halfW, ly = s * halfH;
                DruseRibbonVertex *v = ringOut + j;
                v->pos[0] = px + nx * lx + bx * ly;
                v->pos[1] = py + ny * lx + by * ly;
                v->pos[2] = pz + nz * lx + bz * ly;
                v->pos[3] = 0.0f;
                float enx = c * invW, eny = s * invH;
                float lnx = nx * enx + bx * eny;
                float lny = ny * enx + by * eny;
                float lnz = nz * enx + bz * eny;
                float nInv = 1.0f / sqrtf(lnx*lnx + lny*lny + lnz*lnz);
                v->norm[0] = lnx * nInv; v->norm[1] = lny * nInv; v->norm[2] = lnz * nInv; v->norm[3] = 0.0f;
                vst1q_f32(v->color, vCol);
                v->tex[0] = ectx.uTab[j];
                v->tex[1] = texV;
                v->flags = flag;
                v->_pad = 0;
            }

            if (i + 1 < ectx.splineCount) {
                uint32_t *idxOut = ectx.indices + i * (size_t)rsegs * 6;
                uint32_t ringA = (uint32_t)i * rs32;
                uint32_t ringB = ringA + rs32;
                for (uint32_t jj = 0; jj < rsegs; ++jj) {
                    uint32_t a0 = ringA + jj;
                    uint32_t a1 = a0 + 1;
                    uint32_t b0 = ringB + jj;
                    uint32_t b1 = b0 + 1;
                    idxOut[0] = a0; idxOut[1] = b0; idxOut[2] = a1;
                    idxOut[3] = a1; idxOut[4] = b0; idxOut[5] = b1;
                    idxOut += 6;
                }
            }
        }
    };

    if (splineCount >= 2048) {
        size_t nChunks = 8;
        size_t chunk = (splineCount + nChunks - 1) / nChunks;
        dispatch_apply(nChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            size_t s = c * chunk;
            if (s >= splineCount) return;
            size_t e = s + chunk;
            if (e > splineCount) e = splineCount;
            extrudeRange(s, e);
        });
    } else {
        extrudeRange(0, splineCount);
    }

    free(w0);
    free(cosTab);
    free(spX);
    free(spSS);

    return splineCount * ringSize;
}

// ============================================================================
// 4. 4-wide NEON Marquee Screen Projection & Ray-Sphere Picking
// ============================================================================

size_t druse_neon_points_in_rect(
    const float * __restrict posXYZ,
    size_t strideFloats,
    size_t count,
    const float * __restrict m,
    float viewportW,
    float viewportH,
    float rectMinX,
    float rectMinY,
    float rectMaxX,
    float rectMaxY,
    int32_t * __restrict outIndices
) {
    if (count == 0) return 0;

    // Column-major 4x4: col 0 = m[0..3], col 1 = m[4..7], col 2 = m[8..11], col 3 = m[12..15]
    const float32x4_t m00 = vdupq_n_f32(m[0]),  m10 = vdupq_n_f32(m[4]),  m20 = vdupq_n_f32(m[8]),  m30 = vdupq_n_f32(m[12]);
    const float32x4_t m01 = vdupq_n_f32(m[1]),  m11 = vdupq_n_f32(m[5]),  m21 = vdupq_n_f32(m[9]),  m31 = vdupq_n_f32(m[13]);
    const float32x4_t m03 = vdupq_n_f32(m[3]),  m13 = vdupq_n_f32(m[7]),  m23 = vdupq_n_f32(m[11]), m33 = vdupq_n_f32(m[15]);

    const float32x4_t vHalfW = vdupq_n_f32(0.5f * viewportW);
    const float32x4_t vHalfH = vdupq_n_f32(0.5f * viewportH);
    const float32x4_t vZero  = vdupq_n_f32(0.0f);
    const float32x4_t vMinX  = vdupq_n_f32(rectMinX);
    const float32x4_t vMaxX  = vdupq_n_f32(rectMaxX);
    const float32x4_t vMinY  = vdupq_n_f32(rectMinY);
    const float32x4_t vMaxY  = vdupq_n_f32(rectMaxY);

    size_t outN = 0;
    size_t i = 0;

    for (; i + 4 <= count; i += 4) {
        float32x4_t px, py, pz;
        if (strideFloats == 3) {
            float32x4x3_t xyz = vld3q_f32(posXYZ + i * 3);
            px = xyz.val[0]; py = xyz.val[1]; pz = xyz.val[2];
        } else if (strideFloats == 4) {
            float32x4x4_t xyzw = vld4q_f32(posXYZ + i * 4);
            px = xyzw.val[0]; py = xyzw.val[1]; pz = xyzw.val[2];
        } else {
            const float *p0 = posXYZ + (i + 0) * strideFloats;
            const float *p1 = posXYZ + (i + 1) * strideFloats;
            const float *p2 = posXYZ + (i + 2) * strideFloats;
            const float *p3 = posXYZ + (i + 3) * strideFloats;
            float xa[4] = { p0[0], p1[0], p2[0], p3[0] };
            float ya[4] = { p0[1], p1[1], p2[1], p3[1] };
            float za[4] = { p0[2], p1[2], p2[2], p3[2] };
            px = vld1q_f32(xa); py = vld1q_f32(ya); pz = vld1q_f32(za);
        }

        float32x4_t cw = vfmaq_f32(vfmaq_f32(vfmaq_f32(m33, m03, px), m13, py), m23, pz);
        uint32x4_t inFront = vcgtq_f32(cw, vZero);
        if (vmaxvq_u32(inFront) == 0) continue;

        float32x4_t cx = vfmaq_f32(vfmaq_f32(vfmaq_f32(m30, m00, px), m10, py), m20, pz);
        float32x4_t cy = vfmaq_f32(vfmaq_f32(vfmaq_f32(m31, m01, px), m11, py), m21, pz);

        float32x4_t invW = vdivq_f32(vdupq_n_f32(1.0f), cw);
        float32x4_t ndcX = vmulq_f32(cx, invW);
        float32x4_t ndcY = vmulq_f32(cy, invW);

        // sx = (ndcX + 1) * 0.5 * W, sy = (1 - ndcY) * 0.5 * H
        float32x4_t sx = vfmaq_f32(vHalfW, ndcX, vHalfW);
        float32x4_t sy = vfmsq_f32(vHalfH, ndcY, vHalfH);

        uint32x4_t inside = vandq_u32(
            vandq_u32(inFront, vandq_u32(vcgeq_f32(sx, vMinX), vcleq_f32(sx, vMaxX))),
            vandq_u32(vcgeq_f32(sy, vMinY), vcleq_f32(sy, vMaxY))
        );

        if (vmaxvq_u32(inside) != 0) {
            uint32_t mask[4];
            vst1q_u32(mask, inside);
            for (int lane = 0; lane < 4; ++lane) {
                if (mask[lane]) outIndices[outN++] = (int32_t)(i + (size_t)lane);
            }
        }
    }

    for (; i < count; ++i) {
        const float *p = posXYZ + i * strideFloats;
        float x = p[0], y = p[1], z = p[2];
        float cw = m[3]*x + m[7]*y + m[11]*z + m[15];
        if (cw <= 0.0f) continue;
        float cx = m[0]*x + m[4]*y + m[8]*z + m[12];
        float cy = m[1]*x + m[5]*y + m[9]*z + m[13];
        float sx = (cx / cw * 0.5f + 0.5f) * viewportW;
        float sy = (1.0f - (cy / cw * 0.5f + 0.5f)) * viewportH;
        if (sx >= rectMinX && sx <= rectMaxX && sy >= rectMinY && sy <= rectMaxY) {
            outIndices[outN++] = (int32_t)i;
        }
    }

    return outN;
}

int32_t druse_neon_ray_spheres_closest(
    const float * __restrict centersXYZ,
    size_t strideFloats,
    size_t count,
    float rayOx, float rayOy, float rayOz,
    float rayDx, float rayDy, float rayDz,
    float radius
) {
    if (count == 0) return -1;

    const float a = rayDx*rayDx + rayDy*rayDy + rayDz*rayDz;
    if (a <= 0.0f) return -1;
    const float inv2a = 1.0f / (2.0f * a);
    const float fourA = 4.0f * a;
    const float r2 = radius * radius;

    const float32x4_t vOx = vdupq_n_f32(rayOx), vOy = vdupq_n_f32(rayOy), vOz = vdupq_n_f32(rayOz);
    const float32x4_t vDx = vdupq_n_f32(rayDx), vDy = vdupq_n_f32(rayDy), vDz = vdupq_n_f32(rayDz);
    const float32x4_t vTwo = vdupq_n_f32(2.0f);
    const float32x4_t vFourA = vdupq_n_f32(fourA);
    const float32x4_t vInv2a = vdupq_n_f32(inv2a);
    const float32x4_t vR2 = vdupq_n_f32(r2);
    const float32x4_t vZero = vdupq_n_f32(0.0f);

    float bestT = INFINITY;
    int32_t bestIdx = -1;
    size_t i = 0;

    for (; i + 4 <= count; i += 4) {
        float32x4_t cx, cy, cz;
        if (strideFloats == 3) {
            float32x4x3_t xyz = vld3q_f32(centersXYZ + i * 3);
            cx = xyz.val[0]; cy = xyz.val[1]; cz = xyz.val[2];
        } else if (strideFloats == 4) {
            float32x4x4_t xyzw = vld4q_f32(centersXYZ + i * 4);
            cx = xyzw.val[0]; cy = xyzw.val[1]; cz = xyzw.val[2];
        } else {
            const float *p0 = centersXYZ + (i + 0) * strideFloats;
            const float *p1 = centersXYZ + (i + 1) * strideFloats;
            const float *p2 = centersXYZ + (i + 2) * strideFloats;
            const float *p3 = centersXYZ + (i + 3) * strideFloats;
            float xa[4] = { p0[0], p1[0], p2[0], p3[0] };
            float ya[4] = { p0[1], p1[1], p2[1], p3[1] };
            float za[4] = { p0[2], p1[2], p2[2], p3[2] };
            cx = vld1q_f32(xa); cy = vld1q_f32(ya); cz = vld1q_f32(za);
        }

        float32x4_t ocx = vsubq_f32(vOx, cx);
        float32x4_t ocy = vsubq_f32(vOy, cy);
        float32x4_t ocz = vsubq_f32(vOz, cz);

        float32x4_t b = vmulq_f32(vTwo, vfmaq_f32(vfmaq_f32(vmulq_f32(ocx, vDx), ocy, vDy), ocz, vDz));
        float32x4_t c = vsubq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(ocx, ocx), ocy, ocy), ocz, ocz), vR2);
        float32x4_t disc = vfmsq_f32(vmulq_f32(b, b), vFourA, c);

        uint32x4_t hit = vcgeq_f32(disc, vZero);
        if (vmaxvq_u32(hit) != 0) {
            float32x4_t t = vmulq_f32(vsubq_f32(vnegq_f32(b), vsqrtq_f32(vmaxq_f32(disc, vZero))), vInv2a);
            float ta[4];
            uint32_t ha[4];
            vst1q_f32(ta, t);
            vst1q_u32(ha, hit);
            for (int lane = 0; lane < 4; ++lane) {
                if (ha[lane] && ta[lane] > 0.0f && ta[lane] < bestT) {
                    bestT = ta[lane];
                    bestIdx = (int32_t)(i + (size_t)lane);
                }
            }
        }
    }

    for (; i < count; ++i) {
        const float *p = centersXYZ + i * strideFloats;
        float ocx = rayOx - p[0], ocy = rayOy - p[1], ocz = rayOz - p[2];
        float b = 2.0f * (ocx*rayDx + ocy*rayDy + ocz*rayDz);
        float c = (ocx*ocx + ocy*ocy + ocz*ocz) - r2;
        float disc = b*b - fourA*c;
        if (disc >= 0.0f) {
            float t = (-b - sqrtf(disc)) * inv2a;
            if (t > 0.0f && t < bestT) {
                bestT = t;
                bestIdx = (int32_t)i;
            }
        }
    }

    return bestIdx;
}

size_t druse_neon_points_in_rect_clipped(
    const float * __restrict posXYZ,
    size_t strideFloats,
    size_t count,
    const float * __restrict m,
    const float * __restrict viewZRow,
    float minDepth,
    float maxDepth,
    float viewportW,
    float viewportH,
    float rectMinX,
    float rectMinY,
    float rectMaxX,
    float rectMaxY,
    int32_t * __restrict outIndices
) {
    if (count == 0) return 0;

    const float32x4_t m00 = vdupq_n_f32(m[0]),  m10 = vdupq_n_f32(m[4]),  m20 = vdupq_n_f32(m[8]),  m30 = vdupq_n_f32(m[12]);
    const float32x4_t m01 = vdupq_n_f32(m[1]),  m11 = vdupq_n_f32(m[5]),  m21 = vdupq_n_f32(m[9]),  m31 = vdupq_n_f32(m[13]);
    const float32x4_t m03 = vdupq_n_f32(m[3]),  m13 = vdupq_n_f32(m[7]),  m23 = vdupq_n_f32(m[11]), m33 = vdupq_n_f32(m[15]);

    const float32x4_t vz0 = vdupq_n_f32(-viewZRow[0]);
    const float32x4_t vz1 = vdupq_n_f32(-viewZRow[1]);
    const float32x4_t vz2 = vdupq_n_f32(-viewZRow[2]);
    const float32x4_t vz3 = vdupq_n_f32(-viewZRow[3]);
    const float32x4_t vMinD = vdupq_n_f32(minDepth);
    const float32x4_t vMaxD = vdupq_n_f32(maxDepth);

    const float32x4_t vHalfW = vdupq_n_f32(0.5f * viewportW);
    const float32x4_t vHalfH = vdupq_n_f32(0.5f * viewportH);
    const float32x4_t vZero  = vdupq_n_f32(0.0f);
    const float32x4_t vMinX  = vdupq_n_f32(rectMinX);
    const float32x4_t vMaxX  = vdupq_n_f32(rectMaxX);
    const float32x4_t vMinY  = vdupq_n_f32(rectMinY);
    const float32x4_t vMaxY  = vdupq_n_f32(rectMaxY);

    size_t outN = 0;
    size_t i = 0;

    for (; i + 4 <= count; i += 4) {
        float32x4_t px, py, pz;
        if (strideFloats == 3) {
            float32x4x3_t xyz = vld3q_f32(posXYZ + i * 3);
            px = xyz.val[0]; py = xyz.val[1]; pz = xyz.val[2];
        } else if (strideFloats == 4) {
            float32x4x4_t xyzw = vld4q_f32(posXYZ + i * 4);
            px = xyzw.val[0]; py = xyzw.val[1]; pz = xyzw.val[2];
        } else {
            const float *p0 = posXYZ + (i + 0) * strideFloats;
            const float *p1 = posXYZ + (i + 1) * strideFloats;
            const float *p2 = posXYZ + (i + 2) * strideFloats;
            const float *p3 = posXYZ + (i + 3) * strideFloats;
            float xa[4] = { p0[0], p1[0], p2[0], p3[0] };
            float ya[4] = { p0[1], p1[1], p2[1], p3[1] };
            float za[4] = { p0[2], p1[2], p2[2], p3[2] };
            px = vld1q_f32(xa); py = vld1q_f32(ya); pz = vld1q_f32(za);
        }

        float32x4_t depth = vfmaq_f32(vfmaq_f32(vfmaq_f32(vz3, vz0, px), vz1, py), vz2, pz);
        uint32x4_t inDepth = vandq_u32(vcgeq_f32(depth, vMinD), vcleq_f32(depth, vMaxD));
        float32x4_t cw = vfmaq_f32(vfmaq_f32(vfmaq_f32(m33, m03, px), m13, py), m23, pz);
        uint32x4_t valid = vandq_u32(inDepth, vcgtq_f32(cw, vZero));
        if (vmaxvq_u32(valid) == 0) continue;

        float32x4_t cx = vfmaq_f32(vfmaq_f32(vfmaq_f32(m30, m00, px), m10, py), m20, pz);
        float32x4_t cy = vfmaq_f32(vfmaq_f32(vfmaq_f32(m31, m01, px), m11, py), m21, pz);

        float32x4_t invW = vdivq_f32(vdupq_n_f32(1.0f), cw);
        float32x4_t ndcX = vmulq_f32(cx, invW);
        float32x4_t ndcY = vmulq_f32(cy, invW);

        float32x4_t sx = vfmaq_f32(vHalfW, ndcX, vHalfW);
        float32x4_t sy = vfmsq_f32(vHalfH, ndcY, vHalfH);

        uint32x4_t inside = vandq_u32(
            vandq_u32(valid, vandq_u32(vcgeq_f32(sx, vMinX), vcleq_f32(sx, vMaxX))),
            vandq_u32(vcgeq_f32(sy, vMinY), vcleq_f32(sy, vMaxY))
        );

        if (vmaxvq_u32(inside) != 0) {
            uint32_t mask[4];
            vst1q_u32(mask, inside);
            for (int lane = 0; lane < 4; ++lane) {
                if (mask[lane]) outIndices[outN++] = (int32_t)(i + (size_t)lane);
            }
        }
    }

    for (; i < count; ++i) {
        const float *p = posXYZ + i * strideFloats;
        float x = p[0], y = p[1], z = p[2];
        float depth = -(viewZRow[0]*x + viewZRow[1]*y + viewZRow[2]*z + viewZRow[3]);
        if (depth < minDepth || depth > maxDepth) continue;
        float cw = m[3]*x + m[7]*y + m[11]*z + m[15];
        if (cw <= 0.0f) continue;
        float cx = m[0]*x + m[4]*y + m[8]*z + m[12];
        float cy = m[1]*x + m[5]*y + m[9]*z + m[13];
        float sx = (cx / cw * 0.5f + 0.5f) * viewportW;
        float sy = (1.0f - (cy / cw * 0.5f + 0.5f)) * viewportH;
        if (sx >= rectMinX && sx <= rectMaxX && sy >= rectMinY && sy <= rectMaxY) {
            outIndices[outN++] = (int32_t)i;
        }
    }

    return outN;
}

int32_t druse_neon_ray_spheres_closest_clipped(
    const float * __restrict centersXYZ,
    size_t strideFloats,
    size_t count,
    float rayOx, float rayOy, float rayOz,
    float rayDx, float rayDy, float rayDz,
    float radius,
    const float * __restrict viewZRow,
    float minDepth,
    float maxDepth
) {
    if (count == 0) return -1;

    const float a = rayDx*rayDx + rayDy*rayDy + rayDz*rayDz;
    if (a <= 0.0f) return -1;
    const float inv2a = 1.0f / (2.0f * a);
    const float fourA = 4.0f * a;
    const float r2 = radius * radius;

    const float32x4_t vOx = vdupq_n_f32(rayOx), vOy = vdupq_n_f32(rayOy), vOz = vdupq_n_f32(rayOz);
    const float32x4_t vDx = vdupq_n_f32(rayDx), vDy = vdupq_n_f32(rayDy), vDz = vdupq_n_f32(rayDz);
    const float32x4_t vz0 = vdupq_n_f32(-viewZRow[0]);
    const float32x4_t vz1 = vdupq_n_f32(-viewZRow[1]);
    const float32x4_t vz2 = vdupq_n_f32(-viewZRow[2]);
    const float32x4_t vz3 = vdupq_n_f32(-viewZRow[3]);
    const float32x4_t vMinD = vdupq_n_f32(minDepth);
    const float32x4_t vMaxD = vdupq_n_f32(maxDepth);
    const float32x4_t vTwo = vdupq_n_f32(2.0f);
    const float32x4_t vFourA = vdupq_n_f32(fourA);
    const float32x4_t vInv2a = vdupq_n_f32(inv2a);
    const float32x4_t vR2 = vdupq_n_f32(r2);
    const float32x4_t vZero = vdupq_n_f32(0.0f);

    float bestT = INFINITY;
    int32_t bestIdx = -1;
    size_t i = 0;

    for (; i + 4 <= count; i += 4) {
        float32x4_t cx, cy, cz;
        if (strideFloats == 3) {
            float32x4x3_t xyz = vld3q_f32(centersXYZ + i * 3);
            cx = xyz.val[0]; cy = xyz.val[1]; cz = xyz.val[2];
        } else if (strideFloats == 4) {
            float32x4x4_t xyzw = vld4q_f32(centersXYZ + i * 4);
            cx = xyzw.val[0]; cy = xyzw.val[1]; cz = xyzw.val[2];
        } else {
            const float *p0 = centersXYZ + (i + 0) * strideFloats;
            const float *p1 = centersXYZ + (i + 1) * strideFloats;
            const float *p2 = centersXYZ + (i + 2) * strideFloats;
            const float *p3 = centersXYZ + (i + 3) * strideFloats;
            float xa[4] = { p0[0], p1[0], p2[0], p3[0] };
            float ya[4] = { p0[1], p1[1], p2[1], p3[1] };
            float za[4] = { p0[2], p1[2], p2[2], p3[2] };
            cx = vld1q_f32(xa); cy = vld1q_f32(ya); cz = vld1q_f32(za);
        }

        float32x4_t depth = vfmaq_f32(vfmaq_f32(vfmaq_f32(vz3, vz0, cx), vz1, cy), vz2, cz);
        uint32x4_t inDepth = vandq_u32(vcgeq_f32(depth, vMinD), vcleq_f32(depth, vMaxD));
        if (vmaxvq_u32(inDepth) == 0) continue;

        float32x4_t ocx = vsubq_f32(vOx, cx);
        float32x4_t ocy = vsubq_f32(vOy, cy);
        float32x4_t ocz = vsubq_f32(vOz, cz);

        float32x4_t b = vmulq_f32(vTwo, vfmaq_f32(vfmaq_f32(vmulq_f32(ocx, vDx), ocy, vDy), ocz, vDz));
        float32x4_t c = vsubq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(ocx, ocx), ocy, ocy), ocz, ocz), vR2);
        float32x4_t disc = vfmsq_f32(vmulq_f32(b, b), vFourA, c);

        uint32x4_t hit = vandq_u32(inDepth, vcgeq_f32(disc, vZero));
        if (vmaxvq_u32(hit) != 0) {
            float32x4_t t = vmulq_f32(vsubq_f32(vnegq_f32(b), vsqrtq_f32(vmaxq_f32(disc, vZero))), vInv2a);
            float ta[4];
            uint32_t ha[4];
            vst1q_f32(ta, t);
            vst1q_u32(ha, hit);
            for (int lane = 0; lane < 4; ++lane) {
                if (ha[lane] && ta[lane] > 0.0f && ta[lane] < bestT) {
                    bestT = ta[lane];
                    bestIdx = (int32_t)(i + (size_t)lane);
                }
            }
        }
    }

    for (; i < count; ++i) {
        const float *p = centersXYZ + i * strideFloats;
        float depth = -(viewZRow[0]*p[0] + viewZRow[1]*p[1] + viewZRow[2]*p[2] + viewZRow[3]);
        if (depth < minDepth || depth > maxDepth) continue;
        float ocx = rayOx - p[0], ocy = rayOy - p[1], ocz = rayOz - p[2];
        float b = 2.0f * (ocx*rayDx + ocy*rayDy + ocz*rayDz);
        float c = (ocx*ocx + ocy*ocy + ocz*ocz) - r2;
        float disc = b*b - fourA*c;
        if (disc >= 0.0f) {
            float t = (-b - sqrtf(disc)) * inv2a;
            if (t > 0.0f && t < bestT) {
                bestT = t;
                bestIdx = (int32_t)i;
            }
        }
    }

    return bestIdx;
}
