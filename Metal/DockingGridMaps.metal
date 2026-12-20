// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "DockingCommon.h"

// MARK: - Grid Map Computation (Vina-style)
// ============================================================================

kernel void computeReceptorGrids(
    device half *stericMap [[buffer(0)]],
    constant GridProteinAtom *proteinAtoms [[buffer(1)]],
    constant GridParams &params [[buffer(2)]],
    device half *hydrophobicMap [[buffer(3)]],
    device half *hbondMap [[buffer(4)]],
    device half *electrostaticMap [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tgPos [[threadgroup_position_in_grid]],
    uint3 tgSize [[threads_per_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdGroup [[simdgroup_index_in_threadgroup]])
{
    if (params.totalPoints == 0) return;
    bool active = (gid.x < params.dims.x) && (gid.y < params.dims.y) && (gid.z < params.dims.z);
    uint nx = params.dims.x;
    uint ny = params.dims.y;
    uint pointIdx = active ? (gid.z * nx * ny + gid.y * nx + gid.x) : 0u;
    float3 gridPos = params.origin + float3(gid) * params.spacing;

    uint3 minCoord = tgPos * tgSize;
    uint3 maxCoord = min(minCoord + tgSize - 1u, params.dims - 1u);
    float3 tgMin = params.origin + float3(minCoord) * params.spacing;
    float3 tgMax = params.origin + float3(maxCoord) * params.spacing;

    float steric = 0.0f, hydrophobic = 0.0f, hbond = 0.0f, potential = 0.0f;
    threadgroup float3 positions[kAtomTileSize];
    threadgroup float radii[kAtomTileSize];
    threadgroup float charges[kAtomTileSize];
    threadgroup int types[kAtomTileSize];
    threadgroup uint sgCounts[4];

    for (uint base = 0; base < params.numProteinAtoms; base += kAtomTileSize) {
        uint count = min(kAtomTileSize, params.numProteinAtoms - base);
        float3 pPos = float3(0.0f);
        float pRad = 0.0f, pChg = 0.0f;
        int pType = -1;
        bool keep = false;
        if (lid < count) {
            uint atomIdx = base + lid;
            pPos = proteinAtoms[atomIdx].position;
            float3 clamped = clamp(pPos, tgMin, tgMax);
            if (distance_squared(pPos, clamped) <= 144.0f) {
                keep = true;
                pRad = proteinAtoms[atomIdx].vdwRadius;
                pChg = proteinAtoms[atomIdx].charge;
                pType = proteinAtoms[atomIdx].vinaType;
            }
        }

        uint kVal = keep ? 1u : 0u;
        uint lanePrefix = simd_prefix_exclusive_sum(kVal);
        if (simdLane == 31u) sgCounts[simdGroup] = lanePrefix + kVal;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sgOffset = 0u;
        for (uint s = 0u; s < simdGroup; s++) sgOffset += sgCounts[s];
        uint keptCount = sgCounts[0] + sgCounts[1] + sgCounts[2] + sgCounts[3];

        if (keep) {
            uint dst = sgOffset + lanePrefix;
            positions[dst] = pPos;
            radii[dst] = pRad;
            charges[dst] = pChg;
            types[dst] = pType;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active && keptCount > 0u) {
            for (uint index = 0; index < keptCount; index++) {
                float r2 = distance_squared(gridPos, positions[index]);
                if (r2 > 144.0f) continue;
                float radius = sqrt(r2);
                float coulombRadius = max(radius, 0.8f);
                potential += 332.0f * charges[index] / (4.0f * coulombRadius * coulombRadius);
                if (r2 > 64.0f) continue;
                float gap = max(radius, 0.1f) - (radii[index] + kProbeRadius);
                float nearGauss = gap * 2.0f;
                float farGauss = (gap - 3.0f) * 0.5f;
                float overlap = min(gap, 0.0f);
                steric += wGauss1 * exp(-(nearGauss * nearGauss))
                        + wGauss2 * exp(-(farGauss * farGauss)) + wRepulsion * (overlap * overlap);
                if (xsIsHydrophobic(types[index]))
                    hydrophobic += wHydrophobic * clamp(1.5f - gap, 0.0f, 1.0f);
                if (xsIsDonor(types[index]) || xsIsAcceptor(types[index]))
                    hbond += wHBond * clamp(-gap / 0.7f, 0.0f, 1.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        stericMap[pointIdx] = half(clamp(steric, -100.0f, 100.0f));
        hydrophobicMap[pointIdx] = half(clamp(hydrophobic, -100.0f, 100.0f));
        hbondMap[pointIdx] = half(clamp(hbond, -100.0f, 100.0f));
        electrostaticMap[pointIdx] = half(clamp(potential, -50.0f, 50.0f));
    }
}

/// Compute exact AutoDock Vina affinity maps for the requested ligand XS types.
/// Each map stores the full upstream Vina pairwise potential summed over protein atoms.
/// Dispatched with 3D threadgroups (8×4×4 = 128 threads, 4 SIMD groups) so each threadgroup
/// covers a compact 3D brick and culls protein atoms against the brick's exact AABB before
/// looping over points and atom types.
constant uint kMaxBatchAffinityTypes = 24u;

kernel void computeVinaAffinityMaps(
    device half                *affinityMaps  [[buffer(0)]],
    constant GridProteinAtom   *proteinAtoms  [[buffer(1)]],
    constant GridParams        &params        [[buffer(2)]],
    constant int32_t           *affinityTypes [[buffer(3)]],
    uint3                       gid           [[thread_position_in_grid]],
    uint                        lid           [[thread_index_in_threadgroup]],
    uint3                       tgPos         [[threadgroup_position_in_grid]],
    uint3                       tgSize        [[threads_per_threadgroup]],
    uint                        simdLane      [[thread_index_in_simdgroup]],
    uint                        simdGroup     [[simdgroup_index_in_threadgroup]])
{
    if (params.numAffinityTypes == 0 || params.totalPoints == 0) return;  // uniform across the dispatch
    // Threads past the grid extent must not return early: they still help load and compact
    // protein tiles and reach every threadgroup barrier.
    bool active = (gid.x < params.dims.x) && (gid.y < params.dims.y) && (gid.z < params.dims.z);
    uint nx = params.dims.x;
    uint ny = params.dims.y;
    uint pointIdx = active ? (gid.z * nx * ny + gid.y * nx + gid.x) : 0u;
    float3 gridPos = params.origin + float3(gid) * params.spacing;

    // Exact AABB of all valid grid nodes owned by this 3D threadgroup.
    uint3 minCoord = tgPos * tgSize;
    uint3 maxCoord = min(minCoord + tgSize - 1u, params.dims - 1u);
    float3 tgMin = params.origin + float3(minCoord) * params.spacing;
    float3 tgMax = params.origin + float3(maxCoord) * params.spacing;

    uint nTypes = min(params.numAffinityTypes, kMaxBatchAffinityTypes);
    // SoA compacted tile of protein atoms within 8 Å of this threadgroup's AABB.
    threadgroup float3 tilePositions[kAtomTileSize];
    threadgroup int    tileVinaTypes[kAtomTileSize];
    threadgroup uint   sgCounts[4];

    // Fixed-size batches let Metal unroll the hot type loop and keep the sums in
    // registers. Each map still sees the protein atoms in exactly the same order.
    constexpr uint batchWidth = 8u;
    for (uint first = 0u; first < nTypes; first += batchWidth) {
        float probeRadii[batchWidth];
        uint  probeFlags[batchWidth];
        bool  probeValid[batchWidth];
        float totalE[batchWidth];
        #pragma unroll
        for (uint t = 0; t < batchWidth; t++) {
            int pt = first + t < nTypes ? affinityTypes[first + t] : -1;
            bool ok = xsTypeSupported(pt);
            probeValid[t] = ok;
            probeRadii[t] = ok ? kVinaXSRadii[pt] : 0.0f;
            probeFlags[t] = ok ? kVinaXSFlags[pt] : 0u;
            totalE[t] = 0.0f;
        }

        for (uint base = 0; base < params.numProteinAtoms; base += kAtomTileSize) {
            uint tileCount = min(kAtomTileSize, params.numProteinAtoms - base);
            float3 pPos = float3(0.0f);
            int pType = -1;
            bool keep = false;
            if (lid < tileCount) {
                uint atomIdx = base + lid;
                pPos = proteinAtoms[atomIdx].position;
                pType = proteinAtoms[atomIdx].vinaType;
                if (xsTypeSupported(pType)) {
                    float3 clamped = clamp(pPos, tgMin, tgMax);
                    keep = distance_squared(pPos, clamped) < 64.0f;
                }
            }

            // Lock-free 4-SIMDgroup prefix-sum compaction into tilePositions[0..<keptCount].
            uint kVal = keep ? 1u : 0u;
            uint lanePrefix = simd_prefix_exclusive_sum(kVal);
            if (simdLane == 31u) {
                sgCounts[simdGroup] = lanePrefix + kVal;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sgOffset = 0u;
            for (uint s = 0u; s < simdGroup; s++) sgOffset += sgCounts[s];
            uint keptCount = sgCounts[0] + sgCounts[1] + sgCounts[2] + sgCounts[3];

            if (keep) {
                uint dst = sgOffset + lanePrefix;
                tilePositions[dst] = pPos;
                tileVinaTypes[dst] = pType;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active && keptCount > 0u) {
                for (uint i = 0; i < keptCount; i++) {
                    float r2 = distance_squared(gridPos, tilePositions[i]);
                    if (r2 >= 64.0f) continue;
                    float r = max(sqrt(r2), 0.1f);
                    int pT = tileVinaTypes[i];
                    float pRad = kVinaXSRadii[pT];
                    uint pF = kVinaXSFlags[pT];
                    #pragma unroll
                    for (uint t = 0; t < batchWidth; t++) {
                        if (!probeValid[t]) continue;
                        float d = r - (probeRadii[t] + pRad);
                        float dOverHalf = d * 2.0f;
                        float dMinus3Over2 = (d - 3.0f) * 0.5f;
                        float e = wGauss1 * exp(-(dOverHalf * dOverHalf))
                                + wGauss2 * exp(-(dMinus3Over2 * dMinus3Over2));
                        if (d < 0.0f) e += wRepulsion * d * d;
                        uint f1 = probeFlags[t];
                        if ((f1 & pF & kXSHydrophobic) != 0u) {
                            e += wHydrophobic * slopeStep(1.5f, 0.5f, d);
                        }
                        if (xsHBondPossibleFlags(f1, pF)) {
                            e += wHBond * slopeStep(0.0f, -0.7f, d);
                        }
                        totalE[t] += e;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            #pragma unroll
            for (uint t = 0; t < batchWidth; t++) {
                if (first + t < nTypes) {
                    affinityMaps[(first + t) * params.totalPoints + pointIdx] = half(clamp(totalE[t], -100.0f, 10000.0f));
                }
            }
        }
    }
}
