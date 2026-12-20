// SPDX-License-Identifier: Apache-2.0
#include "ShaderTypes.h"
#include <metal_stdlib>
using namespace metal;

// Deterministic known-site consensus. The contact correction and the site
// prior affect only pose selection. The original Vina energies stay intact.
constant float siteRT = 0.0019872f * 298.15f;

static inline float3 unitOrZero(float3 v) {
    return v * rsqrt(max(dot(v, v), 1e-10f));
}

static inline bool siteHBond(uint a, uint b) {
    return ((a & VSR_ACCEPTOR) && (b & VSR_DONOR)) ||
           ((b & VSR_ACCEPTOR) && (a & VSR_DONOR));
}

static inline float siteGaussian(float x) { return exp(-x * x); }

// Estimate the receptor's outward bond direction from its immediate
// heavy-atom neighbours. Only polar atoms participate in angular terms.
kernel void vinaSiteReceptor(
    device const VinaSiteReceptor *atoms [[buffer(0)]],
    constant VinaSiteParams &params [[buffer(1)]],
    device float3 *directions [[buffer(2)]],
    uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (!(atoms[i].flags & VSR_POLAR)) return;
    float3 outward = 0;
    for (uint j = lane; j < params.receptorCount; j += 32u) {
        float3 v = atoms[i].position - atoms[j].position;
        float d2 = dot(v, v);
        if (d2 < 1.92f * 1.92f && d2 > 0.01f) outward += v;
    }
    float3 result = unitOrZero(simd_sum(outward));
    if (lane == 0) directions[i] = result;
}

// One SIMD group per ligand atom. Cap each contribution to avoid rewarding
// several partners for the same polar site. Counts are in units of RT.
kernel void vinaSiteContacts(
    device const VinaSiteReceptor *receptor [[buffer(0)]],
    constant VinaSiteParams &params [[buffer(1)]],
    device const float3 *directions [[buffer(2)]],
    device const float3 *positions [[buffer(3)]],
    constant VinaSiteLigand *ligand [[buffer(4)]],
    device float *corrections [[buffer(5)]],
    uint index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint i = index % params.ligandCount;
    VinaSiteLigand atom = ligand[i];
    uint flags = atom.flags;
    if (!(flags & (VSR_POLAR | VSR_NEGATIVE | VSR_POSITIVE))) {
        if (lane == 0) corrections[index] = 0;
        return;
    }
    device const float3 *xyz = positions + index - i;
    float3 p = xyz[i], outward = 0;
    for (uint word = 0; word < 4; ++word) {
        uint bits = atom.neighbors[word];
        while (bits) {
            uint j = (word << 5u) + ctz(bits);
            bits &= bits - 1u;
            outward += p - xyz[j];
        }
    }
    outward = unitOrZero(outward);

    float best = 0, misaligned = 0, salt = 0, metal = 0;
    for (uint j = lane; j < params.receptorCount; j += 32u) {
        uint other = receptor[j].flags;
        if (!(other & (VSR_POLAR | VSR_NEGATIVE | VSR_POSITIVE | VSR_METAL))) continue;
        float3 v = receptor[j].position - p;
        float d2 = dot(v, v);
        if (d2 >= 25.f) continue;
        float d = sqrt(d2);
        if ((flags & VSR_POLAR) && (other & VSR_POLAR) && siteHBond(flags, other)) {
            float3 u = v / max(d, .01f);
            float prox = siteGaussian((d - 2.85f) / .45f);
            float aligned = prox * saturate((dot(u, outward) + .1f) * 1.6f)
                                 * saturate((.1f - dot(u, directions[j])) * 1.6f);
            best = max(best, aligned);
            misaligned += prox - aligned;
        }
        if ((flags & VSR_POLAR) && (other & VSR_METAL)) {
            metal += siteGaussian((d - 2.3f) / .42f);
        }
        float w = saturate(4.f - d);
        if (((flags & VSR_POSITIVE) && (other & VSR_NEGATIVE)) ||
            ((flags & VSR_NEGATIVE) && (other & VSR_POSITIVE))) salt += w;
        if (((flags & VSR_POSITIVE) && (other & VSR_POSITIVE)) ||
            ((flags & VSR_NEGATIVE) && (other & VSR_NEGATIVE))) salt -= w;
    }
    float correction = .5f * (saturate(simd_sum(misaligned)) - simd_max(best))
        - clamp(simd_sum(salt), -1.f, 1.f) - saturate(simd_sum(metal));
    if (lane == 0) corrections[index] = correction;
}

static inline float weightedCenterDistance(float4 value, float fallback) {
    return value.w > 0 ? length(value.xyz) / max(.01f, value.w) : fallback + 2.0f;
}

// One group per pose. Each lane owns whole residues, so the closest atom
// determines a continuous weight for the entire residue. No crystal
// coordinates, pocket atom list or target identifiers enter this kernel.
kernel void vinaSiteGeometry(
    device const VinaSiteReceptor *receptor [[buffer(0)]],
    constant VinaSiteParams &params [[buffer(1)]],
    device const uint2 *residueRanges [[buffer(2)]],
    device const float3 *positions [[buffer(3)]],
    device const float *corrections [[buffer(4)]],
    device const float *energies [[buffer(5)]],
    device float2 *terms [[buffer(6)]],
    uint pose [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nLig = min(params.ligandCount, 128u);
    device const float3 *xyz = positions + pose * params.ligandCount;
    threadgroup float3 tg_xyz[128];
    float3 centroid = 0;
    float correction = 0;
    for (uint j = lane; j < nLig; j += 32u) {
        float3 p = xyz[j];
        tg_xyz[j] = p;
        centroid += p;
        correction += corrections[pose * params.ligandCount + j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    centroid = simd_sum(centroid) / float(nLig);
    correction = simd_sum(correction) * siteRT * params.normalization;

    float laneMaxR2 = 0.0f;
    for (uint j = lane; j < nLig; j += 32u) {
        laneMaxR2 = max(laneMaxR2, distance_squared(tg_xyz[j], centroid));
    }
    float atomCullR = sqrt(simd_max(laneMaxR2)) + 11.0f;
    float atomCullR2 = atomCullR * atomCullR;

    float4 near = 0, far = 0;
    for (uint r = lane; r < params.residueCount; r += 32u) {
        uint2 range = residueRanges[r];
        if (receptor[range.x].flags & VSR_HETERO) continue;
        float4 group = 0;
        float closest = 121.0f;
        for (uint k = range.x; k < range.y; ++k) {
            float3 p = receptor[k].position;
            group += float4(p, 1);
            if (distance_squared(p, centroid) >= atomCullR2) continue;
            float d2 = 121.f;
            for (uint j = 0; j < nLig; ++j) {
                d2 = min(d2, distance_squared(p, tg_xyz[j]));
            }
            closest = min(closest, d2);
        }
        if (closest < 121.0f) {
            float d = sqrt(closest);
            near += saturate((9.f - d) * .25f) * group;
            far += saturate((11.f - d) * .2f) * group;
        }
    }
    float d = length(centroid);
    float radius = .5f * (weightedCenterDistance(simd_sum(near), d)
                        + weightedCenterDistance(simd_sum(far), d));
    // Heavy-tailed site prior. Its derivative decreases for distant sites,
    // where the supplied center is a poor description of the binding region.
    float penalty = 1.5f * siteRT * log(1.f + radius * radius);
    if (lane == 0) terms[pose] = float2(energies[pose] + correction, penalty);
}

// Boltzmann-weighted overlap of unaligned candidate poses. Half of the
// ordering cost comes from the pose itself, half from the whole basin.
// Online log-sum-exp remains stable even for an isolated high-energy mode.
kernel void vinaSiteRank(
    device const float3 *positions [[buffer(0)]],
    constant VinaSiteParams &params [[buffer(1)]],
    device const float2 *terms [[buffer(2)]],
    device float *costs [[buffer(3)]],
    uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = min(params.ligandCount, 128u);
    threadgroup float3 tg_posI[128];
    for (uint a = lane; a < n; a += 32u) {
        tg_posI[a] = positions[i * n + a];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float inv4N = 1.f / (4.f * float(n));
    float invRT = 1.f / siteRT;
    float largest = -MAXFLOAT, mass = 0;
    for (uint j = lane; j < params.poseCount; j += 32u) {
        device const float3 *posJ = positions + j * n;
        float squared = 0;
        for (uint a = 0; a < n; a++) {
            squared += distance_squared(tg_posI[a], posJ[a]);
        }
        float vote = -terms[j].x * invRT - squared * inv4N;
        float peak = max(largest, vote);
        mass = mass * exp(largest - peak) + exp(vote - peak);
        largest = peak;
    }
    float peak = simd_max(largest);
    float basin = -siteRT * (peak + log(simd_sum(mass * exp(largest - peak))));
    if (lane == 0) costs[i] = .5f * (terms[i].x + basin) + terms[i].y;
}
