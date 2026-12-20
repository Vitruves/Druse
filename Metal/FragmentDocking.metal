// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

// ============================================================================
// MARK: - Fragment-Based Incremental Construction Docking
//
// Algorithm:
// 1. Place anchor fragment at many positions/orientations in the pocket
// 2. Score each anchor placement against Vina affinity grids
// 3. Prune to top-K (beam width) placements
// 4. For each surviving placement, grow next fragment by sampling torsion angles
// 5. Score partial ligand, prune again
// 6. Repeat until all fragments placed
// ============================================================================

// Reuse Vina scoring helpers from DockingCompute.metal (linked in same Metal library)
// These are available because all .metal files in the target compile into one library:
//   vinaPairEnergy, trilinearInterpolate, sampleTypedAffinityMap, etc.

// ---- RNG (same as DockingCompute) ----
inline float fragRandom(thread uint &seed, uint offset) {
    seed = seed * 1103515245u + 12345u + offset;
    return float(seed & 0x7FFFFFFFu) / float(0x7FFFFFFF);
}

inline float3 fragRandomInsideUnitSphere(thread uint &seed, uint base) {
    float3 v;
    for (int attempt = 0; attempt < 8; attempt++) {
        v = float3(
            fragRandom(seed, base + attempt * 3u) * 2.0f - 1.0f,
            fragRandom(seed, base + attempt * 3u + 1u) * 2.0f - 1.0f,
            fragRandom(seed, base + attempt * 3u + 2u) * 2.0f - 1.0f
        );
        if (length_squared(v) <= 1.0f) return v;
    }
    return normalize(v) * 0.5f;
}

// Shoemake uniform random quaternion
inline float4 fragRandomQuaternion(thread uint &seed, uint base) {
    float u1 = fragRandom(seed, base);
    float u2 = fragRandom(seed, base + 1u) * 2.0f * M_PI_F;
    float u3 = fragRandom(seed, base + 2u) * 2.0f * M_PI_F;
    float sq1 = sqrt(1.0f - u1);
    float sq2 = sqrt(u1);
    return float4(sq1 * sin(u2), sq1 * cos(u2), sq2 * sin(u3), sq2 * cos(u3));
}

// Quaternion to 3x3 rotation matrix (amortizes quaternion arithmetic across all fragment atoms)
inline float3x3 fragQuatToMat3(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return float3x3(
        float3(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy)),
        float3(2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)),
        float3(2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy))
    );
}

// Quaternion rotation of a vector
inline float3 quatRotate(float4 q, float3 v) {
    float3 u = q.xyz;
    float s = q.w;
    return 2.0f * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0f * s * cross(u, v);
}

inline float fragSampleAffinity(
    device const half      *affinityMaps,
    device const int32_t   *typeIndexLookup,
    int                     ligType,
    float3                  gc,
    constant GridParams    &gridParams)
{
    if (ligType < 0 || ligType >= 32) return 0.0f;
    int mapIdx = typeIndexLookup[ligType];
    if (mapIdx < 0) return 0.0f;

    uint nx = gridParams.dims.x;
    uint slice = nx * gridParams.dims.y;
    uint ix = uint(gc.x); uint iy = uint(gc.y); uint iz = uint(gc.z);
    float fx = gc.x - float(ix); float fy = gc.y - float(iy); float fz = gc.z - float(iz);

    uint b00 = uint(mapIdx) * gridParams.totalPoints + iz * slice + iy * nx + ix;
    uint b10 = b00 + nx;
    uint b01 = b00 + slice;
    uint b11 = b01 + nx;

    float c00 = mix(float(affinityMaps[b00]), float(affinityMaps[b00 + 1u]), fx);
    float c10 = mix(float(affinityMaps[b10]), float(affinityMaps[b10 + 1u]), fx);
    float c01 = mix(float(affinityMaps[b01]), float(affinityMaps[b01 + 1u]), fx);
    float c11 = mix(float(affinityMaps[b11]), float(affinityMaps[b11 + 1u]), fx);
    return mix(mix(c00, c10, fy), mix(c01, c11, fy), fz);
}

// ============================================================================
// MARK: - Anchor Placement Initialization
// ============================================================================

/// Generate random anchor fragment placements within the search box.
/// One thread per placement. Writes to FragmentPlacement buffer.
kernel void initAnchorPlacements(
    device FragmentPlacement      *placements     [[buffer(0)]],
    constant GridParams           &gridParams     [[buffer(1)]],
    constant FragmentSearchParams &searchParams   [[buffer(2)]],
    uint                           tid            [[thread_position_in_grid]])
{
    if (tid >= searchParams.numAnchorSamples) return;

    uint seed = tid * 271828u + 314159u + searchParams.runSeed;

    float3 center = gridParams.searchCenter;
    float3 halfExtent = gridParams.searchHalfExtent;

    device FragmentPlacement &p = placements[tid];

    // Random position within pocket search box (70% near center, 30% full box)
    float spreadFactor = (fragRandom(seed, 0) < 0.7f) ? 0.5f : 1.0f;
    float3 offset = fragRandomInsideUnitSphere(seed, 10) * halfExtent * spreadFactor;
    p.translation = center + offset;

    // Random orientation (uniform over SO(3))
    p.rotation = fragRandomQuaternion(seed, 20);

    p.energy = 1e10f;
    p.connectingTorsion = 0.0f;
    p.parentPlacementIdx = -1;
    // The host sets currentFragment to the anchor fragment for the initial placement pass.
    p.fragmentIdx = int(searchParams.currentFragment < searchParams.numFragments ? searchParams.currentFragment : 0u);
    p.valid = 1;
}

// ============================================================================
// MARK: - Fragment Scoring Against Vina Grids
// ============================================================================

/// Score anchor fragment placements against precomputed Vina affinity maps.
/// Each placement is scored by transforming fragment atoms and interpolating grid maps.
kernel void scoreFragmentPlacements(
    device FragmentPlacement        *placements     [[buffer(0)]],
    constant FragmentAtom           *fragAtoms      [[buffer(1)]],
    constant FragmentDef            *fragDefs       [[buffer(2)]],
    device const half               *affinityMaps   [[buffer(3)]],
    device const int32_t            *typeIndexLookup [[buffer(4)]],
    constant GridParams             &gridParams     [[buffer(5)]],
    constant FragmentSearchParams   &searchParams   [[buffer(6)]],
    uint                             tid            [[thread_position_in_grid]])
{
    uint numPlacements = searchParams.numPlacements;
    if (tid >= numPlacements) return;

    device FragmentPlacement &pl = placements[tid];
    if (!pl.valid) { pl.energy = 1e10f; return; }

    uint fragIdx = pl.fragmentIdx;
    constant FragmentDef &frag = fragDefs[fragIdx];

    float3 trans = pl.translation;
    float3x3 rotMat = fragQuatToMat3(pl.rotation);
    float invSpacing = 1.0f / gridParams.spacing;
    float3 dimsMinus1 = float3(gridParams.dims) - 1.0f;

    float totalEnergy = 0.0f;
    float outOfGridPenalty = 0.0f;

    for (uint a = 0; a < frag.atomCount && a < MAX_FRAGMENT_ATOMS; a++) {
        constant FragmentAtom &atom = fragAtoms[frag.atomStart + a];

        // Transform atom position: rotate fragment-local coords, then translate
        float3 worldPos = rotMat * (atom.position - frag.centroid) + trans;

        // Check grid bounds
        float3 gc = (worldPos - gridParams.origin) * invSpacing;
        if (gc.x < 0.0f || gc.y < 0.0f || gc.z < 0.0f ||
            gc.x >= dimsMinus1.x || gc.y >= dimsMinus1.y || gc.z >= dimsMinus1.z) {
            float3 excess = max(-gc, max(gc - dimsMinus1, float3(0.0f)));
            outOfGridPenalty += dot(excess, excess);
            continue;
        }

        totalEnergy += fragSampleAffinity(affinityMaps, typeIndexLookup, atom.vinaType, gc, gridParams);
    }

    pl.energy = totalEnergy + 10.0f * outOfGridPenalty;
}

// ============================================================================
// MARK: - Beam Pruning
// ============================================================================

constant float kFragDiversityRMSD2 = 1.5f * 1.5f;

/// Squared-RMSD diversity test against cached world positions of `last` (no sqrt, 1 mat3/atom).
inline bool fragPlacementTooClose(
    FragmentPlacement a,
    threadgroup const float3 *lastPos,
    constant FragmentAtom *fragAtoms,
    constant FragmentDef  &frag,
    float3 lastTranslation)
{
    uint count = min(frag.atomCount, MAX_FRAGMENT_ATOMS);
    if (count == 0u) return distance_squared(a.translation, lastTranslation) < kFragDiversityRMSD2;
    float3x3 rotA = fragQuatToMat3(a.rotation);
    float3 transA = a.translation;
    float limitSq = kFragDiversityRMSD2 * float(count);
    float sumSq = 0.0f;
    for (uint k = 0; k < count; k++) {
        float3 pa = rotA * (fragAtoms[frag.atomStart + k].position - frag.centroid) + transA;
        sumSq += distance_squared(pa, lastPos[k]);
        if (sumSq >= limitSq) return false;
    }
    return true;
}

/// One threadgroup selects a beam. Each thread owns a fixed subset of the
/// input, rejecting neighbors of the last winner before the next reduction.
/// This is equivalent to sorted greedy selection, with input order breaking ties.
kernel void pruneFragmentBeam(
    device FragmentPlacement      *placements    [[buffer(0)]],
    constant FragmentSearchParams &params        [[buffer(1)]],
    constant FragmentAtom         *atoms         [[buffer(2)]],
    constant FragmentDef          *defs          [[buffer(3)]],
    device FragmentPlacement      *beam          [[buffer(4)]],
    uint tid    [[thread_index_in_threadgroup]],
    uint width  [[threads_per_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint group  [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]])
{
    const uint n = params.numPlacements;
    const uint limit = min(params.beamWidth, n);
    constant FragmentDef &current = defs[params.currentFragment];
    const uint atomCount = min(current.atomCount, MAX_FRAGMENT_ATOMS);
    threadgroup float minima[8];
    threadgroup uint indices[8];
    threadgroup FragmentPlacement last;
    threadgroup float3 lastPos[MAX_FRAGMENT_ATOMS];
    threadgroup uint winner;
    float cutoff = 1e10f;
    uint kept = 0;
    for (; kept < limit; ++kept) {
        float energy = 1e10f;
        uint idx = n;
        for (uint i = tid; i < n; i += width) {
            if (placements[i].valid == 0) continue;
            const float e = placements[i].energy;
            if (e > cutoff) continue;
            if (kept && (i == winner || fragPlacementTooClose(placements[i], lastPos, atoms, current, last.translation))) {
                placements[i].valid = 0;
                continue;
            }
            if (e < energy) {
                energy = e;
                idx = i;
            }
        }
        float low = simd_min(energy);
        uint first = simd_min(energy == low ? idx : n);
        if (lane == 0u) {
            minima[group] = low;
            indices[group] = first;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float best = minima[0];
            winner = indices[0];
            for (uint j = 1; j < groups; ++j) {
                if (minima[j] < best || (minima[j] == best && indices[j] < winner)) {
                    winner = indices[j];
                    best = minima[j];
                }
            }
            if (winner < n) {
                last = placements[winner];
                beam[kept] = last;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (winner == n) break;
        // Cooperatively precompute winner's world atom positions once in threadgroup SRAM.
        float3x3 lastRot = fragQuatToMat3(last.rotation);
        float3 lastTrans = last.translation;
        for (uint k = tid; k < atomCount; k += width) {
            lastPos[k] = lastRot * (atoms[current.atomStart + k].position - current.centroid) + lastTrans;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kept == 0u) cutoff = last.energy + params.pruneThreshold;
    }
    for (uint i = kept + tid; i < limit; i += width) {
        beam[i].energy = 1e10f;
        beam[i].valid = 0;
    }
}

// ============================================================================
// MARK: - Fragment Growth (1 Threadgroup per Parent Placement)
// ============================================================================

/// Grow the next fragment from each surviving parent placement by sampling torsion angles.
/// Dispatched as `numPlacements` threadgroups (1 TG per parent): ancestor coordinates are
/// transformed ONCE into threadgroup SRAM and shared across all torsion samples, eliminating
/// both 36-360x redundant ancestor transforms and the 2 KB/thread `childPos[128]` stack spill.
kernel void growFragment(
    device FragmentPlacement        *outputPlacements [[buffer(0)]],
    device const FragmentPlacement  *parentPlacements [[buffer(1)]],
    constant FragmentAtom           *fragAtoms        [[buffer(2)]],
    constant FragmentDef            *fragDefs         [[buffer(3)]],
    device const uchar              *allowedPairs     [[buffer(4)]],
    device const half               *affinityMaps     [[buffer(5)]],
    device const int32_t            *typeIndexLookup  [[buffer(6)]],
    constant GridParams             &gridParams       [[buffer(7)]],
    constant FragmentSearchParams   &searchParams     [[buffer(8)]],
    device const FragmentPlacement  *beamHistory      [[buffer(9)]],
    uint                             parentIdx        [[threadgroup_position_in_grid]],
    uint                             lid              [[thread_index_in_threadgroup]],
    uint                             tgWidth          [[threads_per_threadgroup]])
{
    uint numParents = searchParams.numPlacements;
    uint torsionSamples = searchParams.torsionSamples;
    if (parentIdx >= numParents) return;

    device const FragmentPlacement &parent = parentPlacements[parentIdx];
    uint childFragIdx = searchParams.currentFragment;
    constant FragmentDef &childFrag = fragDefs[childFragIdx];

    threadgroup FragmentPlacement tg_frame;
    threadgroup float3 tg_ancPos[MAX_FRAGMENT_ATOMS];
    threadgroup float tg_ancRad[MAX_FRAGMENT_ATOMS];
    threadgroup ushort tg_ancGlobal[MAX_FRAGMENT_ATOMS];
    threadgroup uint tg_ancTotal;
    threadgroup uint tg_valid;

    if (lid == 0u) {
        tg_valid = 0u;
        tg_ancTotal = 0u;
        if (parent.valid) {
            int parentFragIdx = childFrag.parentFragmentIdx;
            FragmentPlacement frame = parent;
            bool traced = parentFragIdx >= 0 && uint(parentFragIdx) < childFragIdx;
            for (uint level = childFragIdx - 1u; traced && int(level) > parentFragIdx; level--) {
                int idx = frame.parentPlacementIdx;
                if (idx < 0 || uint(idx) >= searchParams.beamWidth) { traced = false; break; }
                frame = beamHistory[(level - 1u) * searchParams.beamWidth + uint(idx)];
            }
            if (traced) {
                tg_frame = frame;
                tg_valid = 1u;
                // Walk all placed ancestor fragments ONCE and cache world coords in TG SRAM.
                uint count = 0u;
                FragmentPlacement anc = parent;
                for (int level = int(childFragIdx) - 1; level >= 0; level--) {
                    uint ancFragIdx = uint(anc.fragmentIdx);
                    if (ancFragIdx < searchParams.numFragments) {
                        constant FragmentDef &ancFrag = fragDefs[ancFragIdx];
                        uint ancCount = min(ancFrag.atomCount, MAX_FRAGMENT_ATOMS);
                        float3x3 ancRot = fragQuatToMat3(anc.rotation);
                        float3 ancTrans = anc.translation;
                        for (uint b = 0; b < ancCount && count < MAX_FRAGMENT_ATOMS; b++) {
                            constant FragmentAtom &ancAtom = fragAtoms[ancFrag.atomStart + b];
                            tg_ancPos[count] = ancRot * (ancAtom.position - ancFrag.centroid) + ancTrans;
                            tg_ancRad[count] = ancAtom.vdwRadius;
                            tg_ancGlobal[count] = ushort(ancAtom.globalAtomIndex);
                            count++;
                        }
                    }
                    if (level == 0) break;
                    int nextIdx = anc.parentPlacementIdx;
                    if (nextIdx < 0 || uint(nextIdx) >= searchParams.beamWidth) break;
                    anc = beamHistory[uint(level - 1) * searchParams.beamWidth + uint(nextIdx)];
                }
                tg_ancTotal = count;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_valid == 0u) {
        for (uint torsionSample = lid; torsionSample < torsionSamples; torsionSample += tgWidth) {
            uint tid = parentIdx * torsionSamples + torsionSample;
            outputPlacements[tid].valid = 0;
            outputPlacements[tid].energy = 1e10f;
        }
        return;
    }

    constant FragmentDef &parentFrag = fragDefs[childFrag.parentFragmentIdx];
    FragmentPlacement frame = tg_frame;
    float4 pq = frame.rotation;
    float3 bondVec = childFrag.bondChildAtom - childFrag.bondParentAtom;
    float bondLen = length(bondVec);
    float3 worldAxis = (bondLen > 1e-4f) ? quatRotate(pq, bondVec / bondLen) : float3(0.0f);
    float3 baseTrans = frame.translation + quatRotate(pq, childFrag.bondChildAtom - parentFrag.centroid);
    float3 childPivotOffset = childFrag.centroid - childFrag.bondChildAtom;
    uint childAtomCount = min(childFrag.atomCount, MAX_FRAGMENT_ATOMS);
    uint totalAnc = tg_ancTotal;
    float invSpacing = 1.0f / gridParams.spacing;
    float3 dimsMinus1 = float3(gridParams.dims) - 1.0f;

    for (uint torsionSample = lid; torsionSample < torsionSamples; torsionSample += tgWidth) {
        uint tid = parentIdx * torsionSamples + torsionSample;
        device FragmentPlacement &child = outputPlacements[tid];

        uint seed = tid * 482711u + searchParams.currentFragment * 937373u + searchParams.runSeed;
        float baseTorsion = -M_PI_F + 2.0f * M_PI_F * (float(torsionSample) + 0.5f) / float(torsionSamples);
        float jitter = (fragRandom(seed, 0) - 0.5f) * (2.0f * M_PI_F / float(torsionSamples));
        float torsionAngle = baseTorsion + jitter;

        float4 rq = pq;
        if (bondLen > 1e-4f) {
            float halfAngle = torsionAngle * 0.5f;
            float cosH;
            float sinH = sincos(halfAngle, cosH);
            float4 tq = float4(worldAxis * sinH, cosH);
            rq = normalize(float4(
                tq.w*pq.x + tq.x*pq.w + tq.y*pq.z - tq.z*pq.y,
                tq.w*pq.y - tq.x*pq.z + tq.y*pq.w + tq.z*pq.x,
                tq.w*pq.z + tq.x*pq.y - tq.y*pq.x + tq.z*pq.w,
                tq.w*pq.w - tq.x*pq.x - tq.y*pq.y - tq.z*pq.z
            ));
        }
        float3x3 childRot = fragQuatToMat3(rq);
        float3 childTrans = baseTrans + childRot * childPivotOffset;

        child.rotation = rq;
        child.translation = childTrans;
        child.connectingTorsion = bondLen > 1e-4f ? torsionAngle : 0.0f;
        child.parentPlacementIdx = int(parentIdx);
        child.fragmentIdx = int(childFragIdx);
        child.valid = 1;

        float energy = parent.energy;
        float outOfGridPenalty = 0.0f;
        float intraClash = 0.0f;

        for (uint a = 0; a < childAtomCount; a++) {
            constant FragmentAtom &cAtom = fragAtoms[childFrag.atomStart + a];
            float3 worldPos = childRot * (cAtom.position - childFrag.centroid) + childTrans;

            float3 gc = (worldPos - gridParams.origin) * invSpacing;
            if (gc.x < 0.0f || gc.y < 0.0f || gc.z < 0.0f ||
                gc.x >= dimsMinus1.x || gc.y >= dimsMinus1.y || gc.z >= dimsMinus1.z) {
                float3 excess = max(-gc, max(gc - dimsMinus1, float3(0.0f)));
                outOfGridPenalty += dot(excess, excess);
            } else {
                energy += fragSampleAffinity(affinityMaps, typeIndexLookup, cAtom.vinaType, gc, gridParams);
            }

            // Intramolecular clash against cached TG ancestor atoms (check r2 before allowedPairs).
            uint cRow = uint(cAtom.globalAtomIndex) * searchParams.numLigandAtoms;
            float cRad = cAtom.vdwRadius;
            for (uint b = 0; b < totalAnc; b++) {
                float rSum = (cRad + tg_ancRad[b]) * 0.85f;
                float r2 = distance_squared(worldPos, tg_ancPos[b]);
                if (r2 >= rSum * rSum) continue;
                if (!allowedPairs[cRow + uint(tg_ancGlobal[b])]) continue;
                float d = sqrt(max(r2, 1e-6f)) - rSum;
                intraClash += 0.840245f * d * d;
            }
        }

        child.energy = energy + intraClash + 10.0f * outOfGridPenalty;
    }
}
