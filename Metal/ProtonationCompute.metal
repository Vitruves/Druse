// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

// ============================================================================
// MARK: - Protonation Burial & Desolvation Kernel (PROPKA Phase 2)
// ============================================================================
//
// Dispatches 1 threadgroup (128 threads = 4 SIMD groups) per ionizable site
// (or structural metal ion). Each thread strides across all heavy atoms,
// accumulates Neumaier-compensated 1/r^4 desolvation volume and buried atom
// counts, then reduces across the threadgroup via SIMD shuffles.
//
// Reference: Protonation.desolvationContribution / numVolume (CPU reference).
// ============================================================================

kernel void computeProtonationBurialAndDesolvation(
    device const ProtonationSiteQuery  *sites      [[buffer(0)]],
    device const ProtonationHeavyAtom  *heavyAtoms [[buffer(1)]],
    device ProtonationSiteResult       *results    [[buffer(2)]],
    constant ProtonationParams         &params     [[buffer(3)]],
    uint tgIdx     [[threadgroup_position_in_grid]],
    uint lid       [[thread_index_in_threadgroup]],
    uint tgSize    [[threads_per_threadgroup]],
    uint simdLane  [[thread_index_in_simdgroup]],
    uint simdGroup [[simdgroup_index_in_threadgroup]]
) {
    if (tgIdx >= params.numSites) return;

    ProtonationSiteQuery site = sites[tgIdx];
    float3 center = site.center;
    int siteResId = site.residueId;

    float desolvCutSq = params.desolvCutoffSq;
    float buriedCutSq = params.buriedCutoffSq;
    float minDistFourth = params.minDistFourth;

    // Neumaier compensated sum for high-precision volume accumulation in float32
    float volSum = 0.0f;
    float volComp = 0.0f;
    uint buriedStrict = 0u;
    uint buriedIncl = 0u;

    for (uint a = lid; a < params.numHeavyAtoms; a += tgSize) {
        ProtonationHeavyAtom atom = heavyAtoms[a];
        if (atom.residueId == siteResId) continue;

        float3 d = atom.position - center;
        float r2 = dot(d, d);
        if (r2 < desolvCutSq) {
            float r4 = max(minDistFourth, r2 * r2);
            float term = atom.vdwVolume / r4;
            float t = volSum + term;
            if (fabs(volSum) >= fabs(term)) {
                volComp += (volSum - t) + term;
            } else {
                volComp += (term - t) + volSum;
            }
            volSum = t;
        }
        if (r2 < buriedCutSq) {
            buriedStrict += 1u;
            buriedIncl += 1u;
        } else if (r2 == buriedCutSq) {
            buriedIncl += 1u;
        }
    }

    // Two-level reduction: SIMD-group shuffle then 4-element threadgroup sum
    float sgVol = simd_sum(volSum + volComp);
    uint sgStrict = simd_sum(buriedStrict);
    uint sgIncl = simd_sum(buriedIncl);

    threadgroup float tgVol[8];
    threadgroup uint  tgStrict[8];
    threadgroup uint  tgIncl[8];

    uint numSimdGroups = (tgSize + 31u) / 32u;
    if (simdLane == 0u) {
        tgVol[simdGroup] = sgVol;
        tgStrict[simdGroup] = sgStrict;
        tgIncl[simdGroup] = sgIncl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float totalVol = 0.0f;
        uint totalStrict = 0u;
        uint totalIncl = 0u;
        for (uint s = 0u; s < numSimdGroups; s++) {
            totalVol += tgVol[s];
            totalStrict += tgStrict[s];
            totalIncl += tgIncl[s];
        }
        ProtonationSiteResult out;
        out.desolvVolume = totalVol;
        out.buriedStrict = totalStrict;
        out.buriedInclusive = totalIncl;
        out._pad0 = 0u;
        results[tgIdx] = out;
    }
}
