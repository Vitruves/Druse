// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
#include "MMFF94.h"
using namespace metal;
#define MMFF_GROUPS (MMFF_MAX_ATOMS / 32)
// One 128-thread workgroup minimizes one hydrogen-complete conformer.
// Fixed-point accumulation makes per-atom gradient sums independent of the
// order of atomic updates. Reserve a sign bit and one bit for carry.
constant float ffScale = 32768.f;
struct MMFFGroup {
    uint tid, width;
    threadgroup float *sums;
    threadgroup atomic_int *accum;
    threadgroup float3 *x;
};
struct MMFFData {
    constant MMFFCounts *params;
    device const MMFFBond *bonds;
    device const MMFFAngle *angles;
    device const MMFFTorsion *torsions;
    device const MMFFBend *bends;
    device const MMFFPair *pairs;
};
// All lanes must see exactly the same sum and line search decision.
static inline float ffSum(MMFFGroup tg, float v) {
    float r = simd_sum(v);
    if ((tg.tid & 31u) == 0) tg.sums[tg.tid >> 5u] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tg.tid & 31u;
    float t = lane < (tg.width >> 5u) ? tg.sums[lane] : 0.f;
    float a = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return a;
}
static inline void addGradient(MMFFGroup tg, uint id, float3 v) {
    if (!all(isfinite(v)) || any(abs(v) > 32768.f)) {
        atomic_store_explicit(tg.accum + 3 * MMFF_MAX_ATOMS, 1, memory_order_relaxed);
        return;
    }
    int3 q = int3(rint(v * ffScale));
    int3 old;
    old.x = atomic_fetch_add_explicit(tg.accum + 3 * id, q.x, memory_order_relaxed);
    old.y = atomic_fetch_add_explicit(tg.accum + 3 * id + 1, q.y, memory_order_relaxed);
    old.z = atomic_fetch_add_explicit(tg.accum + 3 * id + 2, q.z, memory_order_relaxed);
    if (any(old > int3(1073741823)) || any(old < int3(-1073741823)))
        atomic_store_explicit(tg.accum + 3 * MMFF_MAX_ATOMS, 1, memory_order_relaxed);
}
static inline float3 getGradient(MMFFGroup tg, uint id) {
    int3 q;
    q.x = atomic_load_explicit(tg.accum + 3 * id, memory_order_relaxed);
    q.y = atomic_load_explicit(tg.accum + 3 * id + 1, memory_order_relaxed);
    q.z = atomic_load_explicit(tg.accum + 3 * id + 2, memory_order_relaxed);
    return float3(q) * (1.f / ffScale);
}
static inline float safeInvNorm(float3 v) { return rsqrt(max(dot(v, v), 1.e-14f)); }
// Cross product with FMA residuals for near-collinear bond vectors.
static inline float3 balanced(float3 a, float3 b) {
    float3 t = a.zxy * b.yzx;
    return fma(a.yzx, b.zxy, -t) - fma(a.zxy, b.yzx, -t);
}
static inline float ffEnergy(MMFFGroup tg, MMFFData f) {
    constant MMFFCounts &p = *f.params;
    for (uint i = tg.tid; i < 3 * p.atoms; i += tg.width)
        atomic_store_explicit(tg.accum + i, 0, memory_order_relaxed);
    if (tg.tid == 0) atomic_store_explicit(tg.accum + 3 * MMFF_MAX_ATOMS, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = 0;
    // MMFF94 bond stretch and its analytic gradient.
    for (uint a = tg.tid; a < p.bonds; a += tg.width) {
        MMFFBond b = f.bonds[a];
        float3 v = tg.x[b.a] - tg.x[b.b];
        float r = length(v);
        float d = r - b.length;
        e += .5f * b.k * d * d * (1.f + d * (-2.f + (7.f / 3.f) * d));
        float3 g = v * (b.k * d * (1.f + d * (-3.f + (14.f / 3.f) * d)) / r);
        addGradient(tg, b.a, g);
        addGradient(tg, b.b, -g);
    }
    // Angle and stretch-bend share the same lengths and unit vectors.
    for (uint a = tg.tid; a < p.angles; a += tg.width) {
        MMFFAngle b = f.angles[a];
        float3 x = tg.x[b.i] - tg.x[b.j], y = tg.x[b.k] - tg.x[b.j];
        float r = length(x), s = length(y);
        float3 u = x / r, v = y / s;
        float c = clamp(dot(u, v), -1.f, 1.f);
        float3 n = balanced(x, y);
        float delta = atan2(length(n), dot(x, y)) - b.target;
        float str = b.stretch1 * (r - b.r1) + b.stretch2 * (s - b.r2);
        e += b.linear ? b.stiffness * (1.f + c) : (.5f * b.stiffness * delta * (1.f - .4f * delta) + str) * delta;
        float dc = b.stiffness * delta * (1.f - .6f * delta) + str;
        float3 w = n * safeInvNorm(n);
        float3 g1 = b.linear ? b.stiffness / r * (v - c * u) : (dc / r) * cross(u, w) + (b.stretch1 * delta) * u;
        float3 g2 = b.linear ? b.stiffness / s * (u - c * v) : (dc / s) * cross(w, v) + (b.stretch2 * delta) * v;
        addGradient(tg, b.i, g1);
        addGradient(tg, b.k, g2);
        addGradient(tg, b.j, -g1 - g2);
    }
    // The torsion series is a cubic polynomial in cos(phi).
    for (uint a = tg.tid; a < p.torsions; a += tg.width) {
        MMFFTorsion b = f.torsions[a];
        float3 x = tg.x[b.i] - tg.x[b.j], y = tg.x[b.k] - tg.x[b.j], z = tg.x[b.l] - tg.x[b.k];
        float3 p1 = balanced(x, y), p2 = balanced(z, y);
        float inv1 = safeInvNorm(p1), inv2 = safeInvNorm(p2);
        float3 u = p1 * inv1, v = p2 * inv2;
        float c = clamp(dot(u, v), -1.f, 1.f);
        e += .5f * (b.v1 * (1.f + c) + 2.f * b.v2 * (1.f - c * c) + b.v3 * (1.f + c * (4.f * c * c - 3.f)));
        float dc = .5f * (b.v1 - 4.f * b.v2 * c + b.v3 * (12.f * c * c - 3.f));
        float3 a1 = (dc * inv1) * (v - c * u), a2 = (dc * inv2) * (u - c * v);
        float3 gx = cross(y, a1), gy = cross(a1, x) + cross(a2, z), gz = cross(y, a2);
        addGradient(tg, b.i, gx);
        addGradient(tg, b.j, -gx - gy);
        addGradient(tg, b.k, gy - gz);
        addGradient(tg, b.l, gz);
    }
    // Out-of-plane bending.
    for (uint a = tg.tid; a < p.bends; a += tg.width) {
        MMFFBend b = f.bends[a];
        float3 x = tg.x[b.i] - tg.x[b.j], y = tg.x[b.k] - tg.x[b.j], z = tg.x[b.l] - tg.x[b.j];
        float3 n = balanced(x, y);
        float inv1 = safeInvNorm(n), inv2 = safeInvNorm(z);
        float3 u = n * inv1, v = z * inv2;
        float s = clamp(dot(u, v), -1.f, 1.f);
        float phi = asin(s);
        e += .5f * b.stiffness * phi * phi;
        float ds = b.stiffness * phi * rsqrt(max(1.e-12f, 1.f - s * s));
        float3 dn = (ds * inv1) * (v - s * u);
        float3 gx = cross(y, dn), gy = cross(dn, x), gz = (ds * inv2) * (u - s * v);
        addGradient(tg, b.i, gx);
        addGradient(tg, b.j, -gx - gy - gz);
        addGradient(tg, b.k, gy);
        addGradient(tg, b.l, gz);
    }
    // Buffered 14-7 van der Waals and buffered Coulomb. The electrostatic
    // coefficient already incorporates dielectric and 1-4 scaling.
    for (uint a = tg.tid; a < p.pairs; a += tg.width) {
        MMFFPair b = f.pairs[a];
        float3 v = tg.x[b.i] - tg.x[b.j];
        float r = length(v);
        float invR = 1.f / r;
        float invRad = 1.f / b.radius;
        float t = r * invRad;
        float t2 = t * t, t6 = t2 * t2 * t2;
        float invT07 = 1.f / (t + .07f);
        float A = 1.07f * invT07, A2 = A * A;
        float a7 = b.epsilon * A2 * A2 * A2 * A;
        float B = 1.f / (t * t6 + .12f);
        float vdW = a7 * (1.12f * B - 2.f);
        float invR05 = 1.f / (r + .05f);
        float elec = b.electrostatic * invR05;
        e += vdW + elec;
        float wr = -7.f * (vdW * invT07 + a7 * 1.12f * t6 * B * B) * invRad;
        float3 g = v * ((wr - elec * invR05) * invR);
        addGradient(tg, b.i, g);
        addGradient(tg, b.j, -g);
    }
    float energy = ffSum(tg, e);
    if (atomic_load_explicit(tg.accum + 3 * MMFF_MAX_ATOMS, memory_order_relaxed)) return NAN;
    return energy;
}
#define MMFF_HISTORY 8
// Multiply in shared memory. The preconditioner is symmetric.
static inline float3 filterVec(MMFFGroup tg, device const float *pre, float3 v, uint n) {
    uint i = tg.tid;
    if (i < n) tg.x[i] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 result = 0;
    if (i < n)
        for (uint j = 0; j < n; j++) result += pre[i + n * j] * tg.x[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}
kernel void minimizeMMFF94(constant MMFFCounts &p [[buffer(0)]], device const MMFFBond *b [[buffer(1)]],
                           device const MMFFAngle *a [[buffer(2)]], device const MMFFTorsion *t [[buffer(3)]],
                           device const MMFFBend *o [[buffer(4)]], device const MMFFPair *v [[buffer(5)]],
                           device const float3 *initial [[buffer(6)]], device float3 *output [[buffer(7)]],
                           device float *result [[buffer(8)]], uint pose [[threadgroup_position_in_grid]],
                           uint id [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]],
                           device const float *pre [[buffer(9)]], uint num [[threadgroups_per_grid]]) {
    threadgroup float sums[MMFF_GROUPS];
    threadgroup atomic_int accum[MMFF_MAX_ATOMS * 3 + 1];
    threadgroup float3 xyz[MMFF_MAX_ATOMS];
    MMFFGroup tg = {id, width, sums, accum, xyz};
    MMFFData data = {&p, b, a, t, o, v};
    uint start = p.atoms * pose;
    bool present = id < p.atoms;
    float3 x = present ? initial[start + id] : float3(0);
    if (present) xyz[id] = x;
    float e = ffEnergy(tg, data);
    float3 g = present ? getGradient(tg, id) : float3(0);
    float norm2 = ffSum(tg, dot(g, g));
    // Unrolled 8-deep shift-register L-BFGS history avoids dynamic stack array indexing.
    float3 s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float3 y0 = 0, y1 = 0, y2 = 0, y3 = 0, y4 = 0, y5 = 0, y6 = 0, y7 = 0;
    float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;
    int count = 0;
    float initialEnergy = e;
    // Brief damped steepest-descent warm-start when starting from unminimized DG coordinates
    // with high initial gradient norm, bringing gradients cleanly into L-BFGS's quadratic basin.
    if (isfinite(e) && norm2 > 1.e5f && norm2 <= 1.e8f * float(p.atoms)) {
        for (uint preStep = 0; preStep < 10u && isfinite(e) && norm2 > 5.e4f; preStep++) {
            float gMax = max(length(g), 1.f);
            float3 trial = x - (0.04f / gMax) * g;
            if (present) xyz[id] = trial;
            float cand = ffEnergy(tg, data);
            if (!isfinite(cand) || cand > e) {
                if (present) xyz[id] = x;
                break;
            }
            x = trial;
            e = cand;
            g = present ? getGradient(tg, id) : float3(0);
            norm2 = ffSum(tg, dot(g, g));
        }
    }
    float gamma = .001f;
    // Only genuinely singular / overlapping geometries fall back to RDKit CPU.
    if (norm2 > 1.e8f * float(p.atoms)) e = NAN;
    for (uint step = 0; step < p.iterations && isfinite(e) && norm2 > 2.5e-4f * float(p.atoms); step++) {
        // L-BFGS two-loop recursion. Start with local moves before
        // coupling bonded atoms through the inverse graph stiffness.
        float3 q = g;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        if (count >= 1) { a0 = r0 * ffSum(tg, dot(s0, q)); q -= a0 * y0; }
        if (count >= 2) { a1 = r1 * ffSum(tg, dot(s1, q)); q -= a1 * y1; }
        if (count >= 3) { a2 = r2 * ffSum(tg, dot(s2, q)); q -= a2 * y2; }
        if (count >= 4) { a3 = r3 * ffSum(tg, dot(s3, q)); q -= a3 * y3; }
        if (count >= 5) { a4 = r4 * ffSum(tg, dot(s4, q)); q -= a4 * y4; }
        if (count >= 6) { a5 = r5 * ffSum(tg, dot(s5, q)); q -= a5 * y5; }
        if (count >= 7) { a6 = r6 * ffSum(tg, dot(s6, q)); q -= a6 * y6; }
        if (count >= 8) { a7 = r7 * ffSum(tg, dot(s7, q)); q -= a7 * y7; }
        q = gamma * (step < 12u ? q : filterVec(tg, pre, q, p.atoms));
        if (count >= 8) { q += s7 * (a7 - r7 * ffSum(tg, dot(y7, q))); }
        if (count >= 7) { q += s6 * (a6 - r6 * ffSum(tg, dot(y6, q))); }
        if (count >= 6) { q += s5 * (a5 - r5 * ffSum(tg, dot(y5, q))); }
        if (count >= 5) { q += s4 * (a4 - r4 * ffSum(tg, dot(y4, q))); }
        if (count >= 4) { q += s3 * (a3 - r3 * ffSum(tg, dot(y3, q))); }
        if (count >= 3) { q += s2 * (a2 - r2 * ffSum(tg, dot(y2, q))); }
        if (count >= 2) { q += s1 * (a1 - r1 * ffSum(tg, dot(y1, q))); }
        if (count >= 1) { q += s0 * (a0 - r0 * ffSum(tg, dot(y0, q))); }
        float slope = -ffSum(tg, dot(g, q));
        if (!(slope < 0.f)) break;
        float rate = min(1.f, rsqrt(max(ffSum(tg, dot(q, q)), 1.e-16f)));
        // Armijo backtracking, allowing a few ulps for reductions in FP32.
        float accepted = INFINITY;
        float3 trial = x;
        for (int h = 0; h < 10; h++) {
            trial = x - rate * q;
            if (present) xyz[id] = trial;
            float candidate = ffEnergy(tg, data);

            if (isfinite(candidate) && candidate - e <= max(2.e-5f, abs(e) * 4.e-7f) + .0001f * slope * rate) {
                accepted = candidate;
                break;
            }
            rate *= .5f;
        }
        if (!isfinite(accepted)) break;
        float3 grad = present ? getGradient(tg, id) : float3(0);
        float3 s = trial - x, y = grad - g;
        float3 z = step + 1u < 12u ? y : filterVec(tg, pre, y, p.atoms);
        float sy = ffSum(tg, dot(s, y)), yy = ffSum(tg, dot(y, z));
        if (sy > 1.e-12f && yy > 1.e-12f) {
            s7 = s6; y7 = y6; r7 = r6;
            s6 = s5; y6 = y5; r6 = r5;
            s5 = s4; y5 = y4; r5 = r4;
            s4 = s3; y4 = y3; r4 = r3;
            s3 = s2; y3 = y2; r3 = r2;
            s2 = s1; y2 = y1; r2 = r1;
            s1 = s0; y1 = y0; r1 = r0;
            s0 = s;  y0 = y;  r0 = 1.f / sy;
            gamma = clamp(sy / yy, 1.e-6f, .2f);
            count = min(MMFF_HISTORY, count + 1);
        }
        if (ffSum(tg, dot(s, s)) < 1.e-12f) break;

        e = accepted;
        x = trial;
        g = grad;
        norm2 = ffSum(tg, dot(g, g));
    }
    if (id == 0) {
        result[pose] = e;
        result[pose + num] = sqrt(norm2 / p.atoms);
        result[pose + num * 2] = initialEnergy;
    }
    if (present) output[start + id] = x;
}
