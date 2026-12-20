// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include "FastDG.h"
using namespace metal;

// ============================================================================
// MARK: - FastDG: 4D->3D Parallel Multi-Conformer Distance Geometry on Metal
// ============================================================================
// One 128-thread threadgroup embeds one complete 3D conformer in threadgroup SRAM.
// Stage 1: 4D Distance Geometry + chiral/planar volume optimization (atoms smoothly
//          untangle rings and invert mirror traps through the 4th coordinate w).
// Stage 2: Smooth 4th-dimension collapse (w -> 0) + tight 3D geometry polishing.

constant float kDGGradScale = 4096.0f;

static inline float dgRand(uint seed, uint seq) {
    uint state = seed * 747796405u + seq * 2891336453u + 1u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word >> 8u) * (1.0f / 16777216.0f);
}

static inline float dgSum(uint tid, uint width, threadgroup float *scratch, float v) {
    float r = simd_sum(v);
    if ((tid & 31u) == 0u) scratch[tid >> 5u] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tid & 31u;
    float t = lane < (width >> 5u) ? scratch[lane] : 0.0f;
    float total = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

static inline void dgAddGrad4(threadgroup atomic_int *accum, uint idx, float4 g) {
    if (!all(isfinite(g))) return;
    float4 c = clamp(g, float4(-512.0f), float4(512.0f));
    int4 q = int4(rint(c * kDGGradScale));
    atomic_fetch_add_explicit(accum + 4u * idx + 0u, q.x, memory_order_relaxed);
    atomic_fetch_add_explicit(accum + 4u * idx + 1u, q.y, memory_order_relaxed);
    atomic_fetch_add_explicit(accum + 4u * idx + 2u, q.z, memory_order_relaxed);
    atomic_fetch_add_explicit(accum + 4u * idx + 3u, q.w, memory_order_relaxed);
}

static inline float4 dgLoadGrad4(threadgroup atomic_int *accum, uint idx) {
    int4 q;
    q.x = atomic_load_explicit(accum + 4u * idx + 0u, memory_order_relaxed);
    q.y = atomic_load_explicit(accum + 4u * idx + 1u, memory_order_relaxed);
    q.z = atomic_load_explicit(accum + 4u * idx + 2u, memory_order_relaxed);
    q.w = atomic_load_explicit(accum + 4u * idx + 3u, memory_order_relaxed);
    return float4(q) * (1.0f / kDGGradScale);
}

static inline float dgEvalEnergyAndGrad(
    uint tid,
    uint width,
    constant DGParams &p,
    device const DGDistBound *distBounds,
    device const DGChiralBound *chiralBounds,
    threadgroup float4 *x,
    threadgroup atomic_int *accum,
    threadgroup float *scratch,
    float wCollapseK,
    float chiralScale)
{
    for (uint i = tid; i < 4u * p.atoms; i += width) {
        atomic_store_explicit(accum + i, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float e = 0.0f;

    // 1. Crippen–Havel smooth squared-distance bounds in 4D
    for (uint k = tid; k < p.distCount; k += width) {
        DGDistBound b = distBounds[k];
        float4 d = x[b.i] - x[b.j];
        float d2 = dot(d, d);
        if (d2 > b.hi2 && b.hi2 > 1e-6f) {
            float invU2 = 1.0f / b.hi2;
            float v = (d2 - b.hi2) * invU2;
            e += b.weight * v * v;
            float coeff = 4.0f * b.weight * v * invU2;
            float4 g = coeff * d;
            dgAddGrad4(accum, b.i, g);
            dgAddGrad4(accum, b.j, -g);
        } else if (d2 < b.lo2 && b.lo2 > 1e-6f) {
            float denom = b.lo2 + d2;
            float invDen = 1.0f / max(denom, 1e-6f);
            float v = (b.lo2 - d2) * invDen;
            e += b.weight * v * v;
            float coeff = -8.0f * b.weight * b.lo2 * (b.lo2 - d2) * invDen * invDen * invDen;
            float4 g = coeff * d;
            dgAddGrad4(accum, b.i, g);
            dgAddGrad4(accum, b.j, -g);
        }
    }

    // 2. Signed 3D chiral & planar volume constraints
    if (chiralScale > 0.0f) {
        for (uint k = tid; k < p.chiralCount; k += width) {
            DGChiralBound c = chiralBounds[k];
            float3 ra = x[c.a].xyz - x[c.d].xyz;
            float3 rb = x[c.b].xyz - x[c.d].xyz;
            float3 rc = x[c.c].xyz - x[c.d].xyz;
            float vol = dot(ra, cross(rb, rc));
            float diff = 0.0f;
            if (vol < c.loVol) diff = vol - c.loVol;
            else if (vol > c.hiVol) diff = vol - c.hiVol;
            if (diff != 0.0f) {
                float w = c.weight * chiralScale;
                e += w * diff * diff;
                float dEdV = 2.0f * w * diff;
                float3 ga = dEdV * cross(rb, rc);
                float3 gb = dEdV * cross(rc, ra);
                float3 gc = dEdV * cross(ra, rb);
                float3 gd = -(ga + gb + gc);
                dgAddGrad4(accum, c.a, float4(ga, 0.0f));
                dgAddGrad4(accum, c.b, float4(gb, 0.0f));
                dgAddGrad4(accum, c.c, float4(gc, 0.0f));
                dgAddGrad4(accum, c.d, float4(gd, 0.0f));
            }
        }
    }

    // 3. 4th-dimension collapse penalty
    if (wCollapseK > 0.0f) {
        for (uint i = tid; i < p.atoms; i += width) {
            float wVal = x[i].w;
            e += wCollapseK * wVal * wVal;
            dgAddGrad4(accum, i, float4(0.0f, 0.0f, 0.0f, 2.0f * wCollapseK * wVal));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    return dgSum(tid, width, scratch, e);
}

// Helper: run Polak-Ribière+ Nonlinear Conjugate Gradient with Armijo backtracking
// line search for a fixed (wCollapseK, chiralScale) stage. Guaranteed monotonically
// decreasing energy; converges reliably across 5..128 atom multi-ring molecules.
// Because width == DG_MAX_ATOMS >= p.atoms, each thread owns at most 1 atom (`i = tid`),
// keeping `xSaved`, `g`, and `dir` purely in registers and cutting threadgroup SRAM 3x.
static inline float dgRunCG(
    uint tid,
    uint width,
    constant DGParams &p,
    device const DGDistBound *distBounds,
    device const DGChiralBound *chiralBounds,
    threadgroup float4 *x,
    threadgroup atomic_int *accum,
    threadgroup float *scratch,
    uint maxIters,
    float wCollapseK,
    float chiralScale,
    bool lock3D)
{
    bool present = tid < p.atoms;
    float e = dgEvalEnergyAndGrad(tid, width, p, distBounds, chiralBounds, x, accum, scratch, wCollapseK, chiralScale);
    float4 g = present ? dgLoadGrad4(accum, tid) : float4(0.0f);
    if (lock3D) g.w = 0.0f;
    float4 dir = -g;
    float ggPrev = dgSum(tid, width, scratch, present ? dot(g, g) : 0.0f);
    float alphaInit = 0.06f;

    for (uint iter = 0; iter < maxIters; ++iter) {
        if (e < 1e-4f || ggPrev < 1e-8f) break;

        // Compute directional derivative g·dir and max component step scaling
        float4 xSaved = present ? x[tid] : float4(0.0f);
        if (lock3D) dir.w = 0.0f;
        float localGdotD = present ? dot(g, dir) : 0.0f;
        float localMaxD = present ? length(dir) : 0.0f;
        float gDotD = dgSum(tid, width, scratch, localGdotD);
        // Threadgroup max of localMaxD via simd_max + scratch
        float mSimd = simd_max(localMaxD);
        if ((tid & 31u) == 0u) scratch[tid >> 5u] = mSimd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maxD = simd_max((tid & 31u) < (width >> 5u) ? scratch[tid & 31u] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reset to steepest descent if not a descent direction
        if (gDotD >= 0.0f || !isfinite(gDotD)) {
            dir = -g;
            if (lock3D) dir.w = 0.0f;
            localGdotD = present ? dot(g, dir) : 0.0f;
            localMaxD = present ? length(dir) : 0.0f;
            gDotD = dgSum(tid, width, scratch, localGdotD);
            mSimd = simd_max(localMaxD);
            if ((tid & 31u) == 0u) scratch[tid >> 5u] = mSimd;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            maxD = simd_max((tid & 31u) < (width >> 5u) ? scratch[tid & 31u] : 0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gDotD >= 0.0f || maxD < 1e-8f) break;
        }

        // Cap initial step so no atom moves more than 0.65 Å in one trial
        float step = min(alphaInit, 0.65f / max(maxD, 1e-6f));
        float eNew = e;
        bool accepted = false;

        for (uint ls = 0; ls < 7u; ++ls) {
            if (present) {
                float4 nx = xSaved + step * dir;
                if (lock3D) nx.w = 0.0f;
                x[tid] = nx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            eNew = dgEvalEnergyAndGrad(tid, width, p, distBounds, chiralBounds, x, accum, scratch, wCollapseK, chiralScale);
            if (isfinite(eNew) && eNew <= e + 1e-4f * step * gDotD) {
                accepted = true;
                break;
            }
            step *= 0.45f;
        }

        if (!accepted) {
            // Restore saved coordinates and reset search direction next iteration
            if (present) x[tid] = xSaved;
            dir = -g;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            alphaInit = max(step, 1e-4f);
            continue;
        }

        e = eNew;
        alphaInit = min(step * 1.45f, 0.35f);

        // Load new gradient and compute Polak-Ribière+ beta
        float4 gi = present ? dgLoadGrad4(accum, tid) : float4(0.0f);
        if (lock3D) gi.w = 0.0f;
        float4 gp = g;
        g = gi;
        float ggNew = dgSum(tid, width, scratch, present ? dot(gi, gi) : 0.0f);
        float num = dgSum(tid, width, scratch, present ? dot(gi, gi - gp) : 0.0f);
        float beta = (ggPrev > 1e-12f) ? clamp(num / ggPrev, 0.0f, 3.0f) : 0.0f;
        if ((iter & 31u) == 31u) beta = 0.0f; // periodic restart
        ggPrev = ggNew;

        dir = -g + beta * dir;
        if (lock3D) dir.w = 0.0f;
    }
    return e;
}

kernel void fastDGEmbed(
    constant DGParams &p                      [[buffer(0)]],
    device const DGDistBound *distBounds      [[buffer(1)]],
    device const DGChiralBound *chiralBounds  [[buffer(2)]],
    device float3 *outCoords                  [[buffer(3)]],
    device float *outResiduals                [[buffer(4)]],
    uint confIdx                              [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint width                                [[threads_per_threadgroup]])
{
    if (confIdx >= p.numConfs || p.atoms > DG_MAX_ATOMS || width < p.atoms) return;

    threadgroup float4 x[DG_MAX_ATOMS];
    threadgroup atomic_int accum[4u * DG_MAX_ATOMS];
    threadgroup float scratch[8];

    // Stratified deterministic 4D initialization per conformer
    uint seed = p.baseSeed + confIdx * 2654435761u;
    float R = max(p.initRadius, 2.0f);
    for (uint i = tid; i < p.atoms; i += width) {
        float rx = (dgRand(seed, 4u * i + 0u) * 2.0f - 1.0f) * R;
        float ry = (dgRand(seed, 4u * i + 1u) * 2.0f - 1.0f) * R;
        float rz = (dgRand(seed, 4u * i + 2u) * 2.0f - 1.0f) * R;
        float rw = (dgRand(seed, 4u * i + 3u) * 2.0f - 1.0f) * (R * 0.45f);
        x[i] = float4(rx, ry, rz, rw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1a: 4D global untangling (soft 4th-dim tether + chiral guidance)
    uint s1a = max(p.stage1Iters / 2u, 20u);
    uint s1b = max(p.stage1Iters - s1a, 20u);
    dgRunCG(tid, width, p, distBounds, chiralBounds, x, accum, scratch,
            s1a, 0.05f, 0.5f, false);

    // Stage 1b: 4D contraction toward 3D hyperplane with full chiral/planar weight
    dgRunCG(tid, width, p, distBounds, chiralBounds, x, accum, scratch,
            s1b, 0.45f, 1.0f, false);

    // Project w -> 0 cleanly before 3D polishing
    for (uint i = tid; i < p.atoms; i += width) {
        x[i].w = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Tight 3D polishing (w locked to 0)
    float finalE = dgRunCG(tid, width, p, distBounds, chiralBounds, x, accum, scratch,
                           p.stage2Iters, 0.0f, 1.5f, true);

    // Center coordinates at origin and write out
    float3 sumPos = float3(0.0f);
    for (uint i = tid; i < p.atoms; i += width) sumPos += x[i].xyz;
    float cx = dgSum(tid, width, scratch, sumPos.x) / float(max(p.atoms, 1u));
    float cy = dgSum(tid, width, scratch, sumPos.y) / float(max(p.atoms, 1u));
    float cz = dgSum(tid, width, scratch, sumPos.z) / float(max(p.atoms, 1u));
    float3 center = float3(cx, cy, cz);

    device float3 *dst = outCoords + confIdx * p.atoms;
    for (uint i = tid; i < p.atoms; i += width) {
        dst[i] = x[i].xyz - center;
    }
    if (tid == 0u) {
        outResiduals[confIdx] = finalE;
    }
}
