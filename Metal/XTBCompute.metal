// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include "ShaderTypes.h"
#include "../CppCore/druse_xtb_pairs.h"
using namespace metal;

// One SIMD group per atom. The result is (gradient.xyz, energy). Each
// unordered pair contributes half its energy to each row. A row owns all its
// writes, including the chain-rule passes, so no floating-point atomics or
// N² intermediate buffers are needed. Swift sums row energies in double.

constant uint kXTBTile = 128u;

kernel void xtb_compute_cn(
    device const GFN2CNAtom *atoms [[buffer(0)]],
    constant GFN2PairParams &params [[buffer(1)]],
    device float *cn [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint i = tid / width;
    const GFN2CNAtom a = atoms[i];
    const uint tileSpan = min(tgSize, kXTBTile);
    threadgroup float3 tgPos[kXTBTile];
    threadgroup float  tgCov[kXTBTile];
    float sum = 0;
    for (uint base = 0; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        if (lid < count) {
            tgPos[lid] = atoms[base + lid].position;
            tgCov[lid] = atoms[base + lid].covRadius;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < count; k += width) {
            const float r = distance(a.position, tgPos[k]);
            sum += xtb::coordination(r, a.covRadius + tgCov[k]).value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    if (lane == 0) cn[i] = sum;
}

kernel void xtb_d4_dispersion(
    device const GFN2CNAtom *atoms [[buffer(0)]],
    constant GFN2PairParams &params [[buffer(1)]],
    device float *dEdCN [[buffer(2)]],
    device float4 *result [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint i = tid / width;
    const GFN2CNAtom a = atoms[i];
    const uint tileSpan = min(tgSize, kXTBTile);
    threadgroup float3 tgPos[kXTBTile];
    threadgroup float2 tgC6Q[kXTBTile];
    float4 sum = 0;
    for (uint base = 0; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        if (lid < count) {
            GFN2CNAtom b = atoms[base + lid];
            tgPos[lid] = b.position;
            tgC6Q[lid] = float2(b.weightedC6Root, b.qDipole);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < count; k += width) {
            const float3 diff = a.position - tgPos[k];
            const float r2 = dot(diff, diff);
            if (r2 < 1e-12f) continue;
            const auto pair = xtb::dispersion(r2, a.weightedC6Root * tgC6Q[k].x, a.qDipole * tgC6Q[k].y);
            sum.w += pair.energy;
            if (params.computeGrad) sum.xyz += pair.radial * diff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        if (params.computeGrad) dEdCN[i] = -a.cnDelta * sum.w;
        result[i] = float4(sum.xyz, 0.5f * sum.w);
    }
}

kernel void xtb_cn_gradient(
    device const GFN2CNAtom *atoms [[buffer(0)]],
    constant GFN2PairParams &params [[buffer(1)]],
    device const float *dEdCN [[buffer(2)]],
    device float4 *result [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint i = tid / width;
    const GFN2CNAtom a = atoms[i];
    const float dEdCNi = dEdCN[i];
    const uint tileSpan = min(tgSize, kXTBTile);
    threadgroup float3 tgPos[kXTBTile];
    threadgroup float2 tgCovD[kXTBTile];
    float3 sum = 0;
    for (uint base = 0; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        if (lid < count) {
            tgPos[lid] = atoms[base + lid].position;
            tgCovD[lid] = float2(atoms[base + lid].covRadius, dEdCN[base + lid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < count; k += width) {
            const float3 diff = a.position - tgPos[k];
            const float r = length(diff);
            if (r < 1e-6f) continue;
            const float dCN = xtb::coordination(r, a.covRadius + tgCovD[k].x).derivative;
            sum += (dEdCNi + tgCovD[k].y) * (dCN / r) * diff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    if (lane == 0) result[i].xyz += sum;
}

kernel void xtb_repulsion(
    device const GFN2RepAtom *atoms [[buffer(0)]],
    constant GFN2PairParams &params [[buffer(1)]],
    device float4 *result [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint i = tid / width;
    const GFN2RepAtom a = atoms[i];
    const uint tileSpan = min(tgSize, kXTBTile);
    threadgroup float3 tgPos[kXTBTile];
    threadgroup float2 tgZA[kXTBTile];
    threadgroup uint8_t tgLight[kXTBTile];
    float4 sum = 0;
    for (uint base = 0; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        if (lid < count) {
            GFN2RepAtom b = atoms[base + lid];
            tgPos[lid] = b.position;
            tgZA[lid] = float2(b.zeff, b.arep);
            tgLight[lid] = uint8_t(b.isLight != 0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < count; k += width) {
            const float3 diff = a.position - tgPos[k];
            const float r2 = dot(diff, diff);
            if (r2 < 1e-12f) continue;
            const auto pair = xtb::repulsion(r2, a.zeff * tgZA[k].x, a.arep * tgZA[k].y, a.isLight && tgLight[k]);
            sum.w += pair.energy;
            if (params.computeGrad) sum.xyz += pair.radial * diff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    if (lane == 0) result[i] = float4(sum.xyz, 0.5f * sum.w);
}

// OBC-II descreening and Gaussian burial share a single distance calculation.
struct BornState {
    float radius;
    float derivative;
    float area;
};

kernel void xtb_born_radii(
    device const GFN2BornAtom *atoms [[buffer(0)]],
    constant GFN2PairParams &params [[buffer(1)]],
    device BornState *state [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint i = tid / width;
    const GFN2BornAtom a = atoms[i];
    const float probe = a.vdwRadius + params.probeRadius;
    const float offset = params.bornOffset;
    const uint tileSpan = min(tgSize, kXTBTile);
    threadgroup float3 tgPos[kXTBTile];
    threadgroup float  tgVdw[kXTBTile];
    float2 sum = 0;
    for (uint base = 0; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        if (lid < count) {
            tgPos[lid] = atoms[base + lid].position;
            tgVdw[lid] = atoms[base + lid].vdwRadius;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < count; k += width) {
            if (i == base + k) continue;
            const float r = distance(a.position, tgPos[k]);
            sum.x += xtb::descreen(r, a.vdwRadius - offset, (tgVdw[k] - offset) * params.bornScale).value;
            sum.y += max(0.0f, 1.0f - r / (probe + tgVdw[k] + params.probeRadius));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        const auto born = xtb::born(a.vdwRadius, offset, sum.x);
        const float area = 4*M_PI_F * probe*probe * exp(-0.5f * sum.y);
        state[i] = {born.value, born.derivative, area};
    }
}

// Direct Still forces, SASA energy and derivative via each Born radius.
kernel void xtb_born_energy(
    device const GFN2BornAtom *atoms [[buffer(0)]],
    constant GFN2PairParams &params [[buffer(1)]],
    device float *dEdSum [[buffer(2)]],
    device float4 *result [[buffer(3)]],
    device const BornState *state [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint i = tid / width;
    const GFN2BornAtom a = atoms[i];
    const float radI = state[i].radius;
    const float qPrefI = params.keps * a.charge;
    const uint tileSpan = min(tgSize, kXTBTile);
    threadgroup float3 tgPos[kXTBTile];
    threadgroup float2 tgQB[kXTBTile];
    float4 sum = 0;
    float dEdB = 0;
    for (uint base = 0; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        if (lid < count) {
            tgPos[lid] = atoms[base + lid].position;
            tgQB[lid] = float2(atoms[base + lid].charge, state[base + lid].radius);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < count; k += width) {
            const float3 diff = a.position - tgPos[k];
            const auto pair = xtb::still(dot(diff, diff), radI * tgQB[k].y, qPrefI * tgQB[k].x);
            sum.w += pair.energy;
            if (params.computeGrad) {
                sum.xyz += pair.radial * diff;
                dEdB += pair.dProduct * tgQB[k].y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    dEdB = simd_sum(dEdB);
    if (lane == 0) {
        if (params.computeGrad) dEdSum[i] = dEdB * state[i].derivative;
        result[i] = float4(sum.xyz, 0.5f * sum.w + params.gamma * state[i].area);
    }
}

kernel void xtb_born_gradient(
    device const GFN2BornAtom *atoms [[buffer(0)]],
    constant GFN2PairParams &params [[buffer(1)]],
    device const float *dEdSum [[buffer(2)]],
    device float4 *result [[buffer(3)]],
    device const BornState *state [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    const uint i = tid / width;
    const GFN2BornAtom a = atoms[i];
    const float ra = a.vdwRadius - params.bornOffset;
    const float dEdSumI = dEdSum[i];
    const float areaI = state[i].area;
    const uint tileSpan = min(tgSize, kXTBTile);
    threadgroup float3 tgPos[kXTBTile];
    threadgroup float3 tgVDA[kXTBTile]; // vdwRadius, dEdSum, area
    float3 sum = 0;
    for (uint base = 0; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        if (lid < count) {
            tgPos[lid] = atoms[base + lid].position;
            tgVDA[lid] = float3(atoms[base + lid].vdwRadius, dEdSum[base + lid], state[base + lid].area);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < count; k += width) {
            const float3 diff = a.position - tgPos[k];
            const float r = length(diff);
            if (r < 1e-8f) continue;
            const float rb = tgVDA[k].x - params.bornOffset;
            const float limit = a.vdwRadius + tgVDA[k].x + 2 * params.probeRadius;
            float dE = dEdSumI * xtb::descreen(r, ra, rb * params.bornScale).derivative
                     + tgVDA[k].y * xtb::descreen(r, rb, ra * params.bornScale).derivative;
            if (r < limit) dE += 0.5f * params.gamma * (areaI + tgVDA[k].z) / limit;
            sum += (dE / r) * diff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = simd_sum(sum);
    if (lane == 0) result[i].xyz += sum;
}
