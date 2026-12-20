// SPDX-License-Identifier: Apache-2.0
#include "Compensated.h"
#include "PocketMinimize.h"
using namespace metal;

// All lanes must make identical line-search decisions. The first SIMD group
// reduces the partials, then publishes one value to the whole threadgroup.
struct Workers {
    uint index, width;
    threadgroup Wide<float2> *partial;

    Wide<float2> sum(Wide<float2> value) const thread {
        auto subtotal = reduceSIMD(value);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (index % 32 == 0) partial[index / 32] = subtotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (index < 32) {
            auto total = reduceSIMD(index < width / 32 ? partial[index] : Wide<float2>{0, 0});
            if (index == 0) partial[0] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return partial[0];
    }

    Scalar inner(device const Vector *a, device const Vector *b, uint n) const thread {
        Scalar local = {0, 0};
        for (uint i = index; i < n; i += width) local = local + innerProduct(a[i], b[i]);
        auto total = sum({float2(local.hi, 0), float2(local.lo, 0)});
        return {total.hi.x, total.lo.x};
    }
};

inline Wide<float2> pack(Scalar x, Scalar y) {
    return {float2(x.hi, y.hi), float2(x.lo, y.lo)};
}

// Low parts are the residuals of the corresponding decimal constants.
constant Scalar coulombFactor = {138.935456f, 6.77734363e-7f};
constant Scalar stepGrowth = {2.1f, 9.53674316e-8f};
constant Scalar one = {1, 0};
constant Scalar nmPerAngstrom = {0.1f, -1.4901161193847656e-9f};

// One Newton correction using the full product residual (1 - x * r * r).
inline Scalar inverseRoot(Scalar x) {
    float r = rsqrt(x.hi);
    float t = x.hi * r;
    float e = fma(-t, r, 1.0f) - (fma(x.hi, r, -t) + x.lo * r) * r;
    return corrected(r, 0.5f * r * e);
}

// One group owns a complete minimization. x contains displacements in nm.
// Receptor references are the original float coordinates in Å. Form small
// differences before converting units so translation does not erase small steps.
kernel void minimizePocket(
    device const float4 *reference [[buffer(0)]],
    device const float4 *protein [[buffer(1)]],
    constant float3 *allSites [[buffer(2)]],
    constant float4 *allLigands [[buffer(3)]],
    device const uint *offsets [[buffer(4)]],
    device const PocketEdge *edges [[buffer(5)]],
    constant PocketParams *poses [[buffer(6)]],
    device Vector *workspace [[buffer(7)]],
    device PocketResult *results [[buffer(8)]],
    uint pose [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]])
{
    threadgroup Wide<float2> partial[32];
    Workers group = {tid, width, partial};
    constant PocketParams &params = poses[pose];
    device PocketResult &result = results[pose];
    if (!isfinite(params.initialNormSquared)) {
        if (tid == 0) result = PocketResult{PocketInvalid, 0, 0, 0};
        return;
    }
    constant float3 *sites = allSites + params.siteOffset;
    constant float4 *ligand = allLigands + params.siteOffset;
    uint n = params.atoms;
    device Vector *x = workspace + pose * n * pocketVectors;
    device Vector *g = x + n;
    device Vector *trial = g + n;
    device Vector *grad = trial + n;
    device Vector *dir = grad + n;
    device Vector *s = dir + n;
    device Vector *y = s + pocketHistory * n;
    Scalar ys[pocketHistory], alpha[pocketHistory];
    float eps2 = 100.0f / max(1.0f, params.initialNormSquared / float(n + params.sites));
    Scalar energy = {}, slope = {}, step = one;
    uint accepted = 0, calls = 0, retries = 0;
    uint status = PocketInvalid;
    for (uint i = tid; i < n; i += width) trial[i] = Vector{0, 0};

    while (true) {
        // Other lanes need the trial displacement for each bonded neighbor.
        threadgroup_barrier(mem_flags::mem_device);
        Scalar interaction = {}, internal = {}, norm = {};
        float change = 0;
        for (uint i = tid; i < n; i += width) {
            float4 ref = reference[i];
            Vector dx = trial[i];
            Vector forceGrad = dx * Scalar{ref.w, 0};
            internal = internal + innerProduct(dx, dx) * Scalar{0.5f * ref.w, 0};
            for (uint k = offsets[i]; k < offsets[i+1]; ++k) {
                PocketEdge edge = edges[k];
                uint j = edge.neighbor;
                Vector d = exactSum(ref.xyz, -reference[j].xyz) * nmPerAngstrom + (dx - trial[j]);
                Scalar r2 = innerProduct(d, d);
                Scalar inv = r2.hi > 0 ? inverseRoot(r2) : Scalar{0, 0};
                Scalar r = r2 * inv;
                Scalar stretch = r - Scalar{edge.length, 0};
                // Both endpoints visit the bond.
                internal = internal + stretch * stretch * Scalar{0.25f * edge.stiffness, 0};
                if (r.hi > 0) forceGrad = forceGrad + d * (stretch * Scalar{edge.stiffness, 0} * inv);
            }
            Vector pos = Vector{ref.xyz, 0} * nmPerAngstrom + dx;
            float4 p = protein[i];
            Scalar charge = coulombFactor * Scalar{p.x, 0};
            for (uint j = 0; j < params.sites; ++j) {
                Vector delta = pos - Vector{sites[j], 0};
                float4 l = ligand[j];
                Scalar invR = inverseRoot(innerProduct(delta, delta));
                Scalar coulomb = charge * Scalar{l.x, 0} * invR;
                Scalar u = exactSum(0.5f*p.y, 0.5f*l.y) * invR;
                Scalar u2 = u * u, u6 = u2 * u2 * u2;
                Scalar lj = Scalar{4*p.z, 4*p.w} * Scalar{l.z, l.w} * u6;
                interaction = interaction + coulomb + lj * (u6 - one);
                Scalar derivative = Scalar{6, 0} * lj * (one - u6 - u6) - coulomb;
                forceGrad = forceGrad + delta * (derivative * invR * invR);
            }
            grad[i] = forceGrad;
            norm = norm + innerProduct(forceGrad, forceGrad);
            change += dot(dx.hi, 0.2f * ref.xyz + dx.hi);
        }
        // Finish reading neighboring trial positions before any lane updates them.
        threadgroup_barrier(mem_flags::mem_device);
        ++calls;
        auto energies = group.sum(pack(interaction, internal));
        auto norms = group.sum(pack(norm, Scalar{change, 0}));
        Scalar next = Scalar{energies.hi.x, energies.lo.x} + Scalar{energies.hi.y, energies.lo.y};
        if (!all(isfinite(norms.hi)) || !isfinite(next.hi)) break;

        // Backtracking with strong Wolfe conditions, as in OpenMM Reference.
        if (calls > 1) {
            Scalar trialSlope = group.inner(grad, dir, n);
            if (!isfinite(trialSlope.hi)) break;
            bool sufficient = (next - energy).hi <= 1e-4f * (step * slope).hi;
            if (!sufficient || abs(trialSlope.hi) > -0.9f * slope.hi) {
                if (++retries >= 40 || step.hi < 1e-20f || step.hi > 1e20f) {
                    status = PocketLineSearchFailed;
                    break;
                }
                step = step * (sufficient && trialSlope.hi < 0.9f * slope.hi ? stepGrowth : Scalar{0.5f, 0});
                for (uint i = tid; i < n; i += width) trial[i] = x[i] + dir[i] * step;
                continue;
            }
            ++accepted;
        }
        if (norms.hi.x <= eps2 * max(1.0f, params.initialNormSquared + norms.hi.y)) {
            for (uint i = tid; i < n; i += width) x[i] = trial[i];
            if (tid == 0) {
                result.interaction = energies.hi.x;
                result.residual = energies.lo.x;
            }
            status = PocketSuccess;
            break;
        }
        if (accepted >= params.iterations) {
            status = PocketIterationLimit;
            break;
        }
        energy = next;
        retries = 0;
        step = one;
        if (accepted == 0) {
            Scalar scale = Scalar{-1, 0} / root({norms.hi.x, norms.lo.x});
            for (uint i = tid; i < n; i += width) dir[i] = grad[i] * scale;
        } else {
            // L-BFGS recursion over six (displacement, gradient change) pairs.
            uint slot = (accepted - 1) % pocketHistory;
            uint used = min(accepted, uint(pocketHistory));
            Wide<float2> curvature = {};
            for (uint i = tid; i < n; i += width) {
                Vector ds = trial[i] - x[i], dy = grad[i] - g[i];
                s[slot*n+i] = ds;
                y[slot*n+i] = dy;
                curvature = curvature + pack(innerProduct(ds, dy), innerProduct(dy, dy));
                dir[i] = Vector{0, 0} - grad[i];
            }
            curvature = group.sum(curvature);
            if (any(curvature.hi <= 0) || !all(isfinite(curvature.hi))) {
                status = PocketBadCurvature;
                break;
            }
            ys[slot] = Scalar{curvature.hi.x, curvature.lo.x};
            for (uint k = 0; k < used; ++k) {
                uint h = (slot + pocketHistory - k) % pocketHistory;
                alpha[h] = group.inner(s + h*n, dir, n) / ys[h];
                for (uint i = tid; i < n; i += width) dir[i] = dir[i] - y[h*n+i] * alpha[h];
            }
            Scalar scale = ys[slot] / Scalar{curvature.hi.y, curvature.lo.y};
            for (uint i = tid; i < n; i += width) dir[i] = dir[i] * scale;
            for (uint k = used; k > 0; --k) {
                uint h = (slot + pocketHistory + 1 - k) % pocketHistory;
                Scalar beta = group.inner(y + h*n, dir, n) / ys[h];
                for (uint i = tid; i < n; i += width) dir[i] = dir[i] + s[h*n+i] * (alpha[h] - beta);
            }
        }
        slope = group.inner(grad, dir, n);
        if (!isfinite(slope.hi) || slope.hi >= 0) {
            status = PocketBadCurvature;
            break;
        }
        for (uint i = tid; i < n; i += width) {
            x[i] = trial[i];
            g[i] = grad[i];
            trial[i] = x[i] + dir[i];
        }
    }
    if (tid == 0) {
        result.status = status;
        result.calls = calls;
    }
}

// Training only. Split the *relaxed* force-group energy by ligand atom.
// The sum must agree with the independently returned solver energy. These
// values are labels and are never accessible from the feature kernels.
// Use the solver's strict math mode and compensated reductions here. When
// thousands of charged sites cancel, FP32 accumulation can lose the entire
// contribution from a weakly charged residue.
kernel void drusML1RelaxedLabels(
    device const float3 *relaxed [[buffer(0)]],  // [pose, protein atom], Å
    device const float3 *protein [[buffer(1)]],  // charge, sigma (nm), sqrt(epsilon)
    device const float3 *sites [[buffer(2)]],    // [pose, ligand atom], nm
    constant float3 *ligand [[buffer(3)]],
    constant uint2 &counts [[buffer(4)]],
    device float *labels [[buffer(5)]],
    uint index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint base = (index / counts.x) * counts.y;
    float3 a = ligand[index % counts.x];
    float3 p = sites[index];
    Scalar energy = {};
    for (uint j = lane; j < counts.y; j += 32u) {
        float3 b = protein[j];
        // Form the coordinate difference in Å before rounding to nm.
        float3 delta = fma(p, -10.0f, relaxed[base + j]) * .1f;
        float ir = rsqrt(dot(delta, delta));
        float ratio = .5f * (a.y + b.y) * ir;
        float cube = ratio * ratio * ratio;
        float u6 = cube * cube;
        energy = energy + exactSum(138.935456f * a.x * b.x * ir, 4.f * a.z * b.z * u6 * (u6 - 1.f));
    }
    energy = reduceSIMD(energy);
    if (lane == 0) labels[index] = energy.hi * .239005736f;
}
