// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

#include "DockingCommon.h"

// ============================================================================
// MARK: - Flexible Sidechain Docking (Receptor Flexibility)
//
// This shader provides GPU-accelerated induced-fit docking by simultaneously
// optimizing ligand pose AND selected protein sidechain chi angles.
//
// Design:
//   - The affinity grid maps contain the flexible sidechain atoms at their reference
//     (chi = 0) positions, so flex scoring adds the pairwise Vina delta
//     E(ligand, rotated flex) - E(ligand, reference flex).
//   - Pairwise terms use the same XS typing and Vina functional form as the grid maps
//     (DockingCommon.h), and are inside the Vina N_rot normalization like every other
//     intermolecular term.
//   - Chi angles are part of the DockPose chromosome and mutated by the GA/MC.
//   - Local search includes chi angle gradient descent.
//
// Buffer layout for flex-aware kernels:
//   0: poses (DockPose[])
//   1: ligandAtoms (DockLigandAtom[])
//   2: flexAtoms (FlexSidechainAtom[])
//   3: flexTorsionEdges (FlexTorsionEdge[])
//   4: flexMovingIndices (int32_t[])
//   5: flexParams (FlexParams)
//   6: gaParams (GAParams)
// ============================================================================

inline float flexWrapAngle(float v) {
    return v - 2.0f * M_PI_F * floor((v + M_PI_F) / (2.0f * M_PI_F));
}

/// Cooperatively transform ligand atoms into threadgroup SRAM across 32 SIMD lanes.
static inline void flexTransformLigandSIMD(
    threadgroup float3      *tg_ligPos,
    constant DockLigandAtom *ligandAtoms,
    uint                     nLig,
    device const DockPose   &pose,
    constant TorsionEdge    *torsionEdges,
    constant int32_t        *movingIndices,
    uint                     nTorsions,
    uint                     lane)
{
    float3x3 rotMat = quatToMat3(pose.rotation);
    float3 trans = pose.translation;
    for (uint a = lane; a < nLig; a += 32u) {
        tg_ligPos[a] = rotMat * ligandAtoms[a].position + trans;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < nTorsions; t++) {
        float angle = pose.torsions[t];
        if (abs(angle) < 1e-6f) continue;
        TorsionEdge edge = torsionEdges[t];
        if (edge.movingCount <= 0 || edge.atom1 < 0 || uint(edge.atom1) >= nLig ||
            edge.atom2 < 0 || uint(edge.atom2) >= nLig) continue;
        float3 pivot = tg_ligPos[edge.atom1];
        float3 axisVec = tg_ligPos[edge.atom2] - pivot;
        float axisLen2 = dot(axisVec, axisVec);
        if (axisLen2 < 1e-12f) continue;
        float3 axis = axisVec * rsqrt(axisLen2);
        float cosA;
        float sinA = sincos(angle, cosA);
        float oneMinusCos = 1.0f - cosA;
        for (int i = int(lane); i < edge.movingCount; i += 32) {
            int atomIdx = movingIndices[edge.movingStart + i];
            if (atomIdx < 0 || uint(atomIdx) >= nLig) continue;
            float3 v = tg_ligPos[atomIdx] - pivot;
            tg_ligPos[atomIdx] = pivot + v * cosA + cross(axis, v) * sinA + axis * (dot(axis, v) * oneMinusCos);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Cooperatively apply chi angle rotations to flexible sidechain atoms into threadgroup SRAM.
static inline void flexPositionAtomsSIMD(
    threadgroup float3         *tg_flexPos,
    constant FlexSidechainAtom *flexAtoms,
    uint                        numFlexAtoms,
    constant FlexTorsionEdge   *flexEdges,
    constant int32_t           *flexMovingIndices,
    float                       laneChi,
    uint                        numFlexTorsions,
    uint                        lane)
{
    for (uint i = lane; i < numFlexAtoms; i += 32u) {
        tg_flexPos[i] = float3(flexAtoms[i].referencePosition);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < numFlexTorsions; t++) {
        constant FlexTorsionEdge &edge = flexEdges[t];
        int chiSlot = edge.chiSlot;
        if (chiSlot < 0 || chiSlot >= 24) continue;
        if (edge.pivotAtom < 0 || uint(edge.pivotAtom) >= numFlexAtoms ||
            edge.axisAtom < 0 || uint(edge.axisAtom) >= numFlexAtoms) continue;

        float angle = simd_broadcast(laneChi, ushort(chiSlot));
        if (abs(angle) < 1e-6f) continue;

        float3 pivot = tg_flexPos[edge.pivotAtom];
        float3 axisVec = tg_flexPos[edge.axisAtom] - pivot;
        float axisLen2 = dot(axisVec, axisVec);
        if (axisLen2 < 1e-12f) continue;
        float3 axis = axisVec * rsqrt(axisLen2);

        float cosA;
        float sinA = sincos(angle, cosA);
        float oneMinusCos = 1.0f - cosA;

        uint start = uint(max(edge.movingStart, 0));
        uint count = uint(max(edge.movingCount, 0));
        for (uint k = lane; k < count; k += 32u) {
            int atomIdx = flexMovingIndices[start + k];
            if (atomIdx < 0 || uint(atomIdx) >= numFlexAtoms) continue;
            float3 rel = tg_flexPos[atomIdx] - pivot;
            tg_flexPos[atomIdx] = pivot + rel * cosA + cross(axis, rel) * sinA + axis * (dot(axis, rel) * oneMinusCos);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Pairwise Vina energy between the ligand and flex atoms (SIMD-cooperative, r2 < 64 early reject).
static inline float flexLigandPairEnergySIMD(
    threadgroup const float3   *tg_ligPos,
    constant DockLigandAtom    *ligandAtoms,
    uint                        numLigAtoms,
    threadgroup const float3   *tg_flexPos,
    constant FlexSidechainAtom *flexAtoms,
    uint                        numFlexAtoms,
    uint                        lane)
{
    float laneTotal = 0.0f;
    for (uint fa = lane; fa < numFlexAtoms; fa += 32u) {
        int flexType = flexAtoms[fa].vinaType;
        if (flexType < 0) continue;
        float3 fp = tg_flexPos[fa];
        for (uint la = 0; la < numLigAtoms; la++) {
            float r2 = distance_squared(fp, tg_ligPos[la]);
            if (r2 >= 64.0f) continue;
            laneTotal += vinaPairEnergy(flexType, ligandAtoms[la].vinaType, sqrt(r2));
        }
    }
    return simd_sum(laneTotal);
}

/// Delta Vina energy from rotating flex sidechains vs reference (SIMD-cooperative).
static inline float scoreFlexLigandDeltaSIMD(
    threadgroup const float3   *tg_ligPos,
    constant DockLigandAtom    *ligandAtoms,
    uint                        numLigAtoms,
    threadgroup const float3   *tg_flexPos,
    constant FlexSidechainAtom *flexAtoms,
    uint                        numFlexAtoms,
    uint                        lane)
{
    float laneDelta = 0.0f;
    for (uint fa = lane; fa < numFlexAtoms; fa += 32u) {
        int flexType = flexAtoms[fa].vinaType;
        if (flexType < 0) continue;
        float3 rotatedPos = tg_flexPos[fa];
        float3 refPos = float3(flexAtoms[fa].referencePosition);
        if (distance_squared(rotatedPos, refPos) < 1e-12f) continue;
        for (uint la = 0; la < numLigAtoms; la++) {
            int ligType = ligandAtoms[la].vinaType;
            float3 lp = tg_ligPos[la];
            float r2Rot = distance_squared(rotatedPos, lp);
            float r2Ref = distance_squared(refPos, lp);
            if (r2Rot < 64.0f) laneDelta += vinaPairEnergy(flexType, ligType, sqrt(r2Rot));
            if (r2Ref < 64.0f) laneDelta -= vinaPairEnergy(flexType, ligType, sqrt(r2Ref));
        }
    }
    return simd_sum(laneDelta);
}

/// Gradient dE/dpos of the flex-ligand pair energy on each flex atom (SIMD-cooperative).
static inline void flexLigandGradientSIMD(
    threadgroup const float3   *tg_ligPos,
    constant DockLigandAtom    *ligandAtoms,
    uint                        numLigAtoms,
    threadgroup const float3   *tg_flexPos,
    threadgroup float3         *tg_flexGrad,
    constant FlexSidechainAtom *flexAtoms,
    uint                        numFlexAtoms,
    float                       ligScale,
    uint                        lane)
{
    for (uint fa = lane; fa < numFlexAtoms; fa += 32u) {
        int flexType = flexAtoms[fa].vinaType;
        if (flexType < 0) {
            tg_flexGrad[fa] = float3(0.0f);
            continue;
        }
        float3 fp = tg_flexPos[fa];
        float3 gAcc = float3(0.0f);
        for (uint la = 0; la < numLigAtoms; la++) {
            float3 diff = fp - tg_ligPos[la];
            float r2 = dot(diff, diff);
            if (r2 < 1e-12f || r2 >= 64.0f) continue;
            float invR = rsqrt(r2);
            float r = r2 * invR;
            float dEdr;
            vinaPairEnergyWithDeriv(flexType, ligandAtoms[la].vinaType, r, dEdr);
            gAcc += (dEdr * invR) * diff;
        }
        tg_flexGrad[fa] = gAcc * ligScale;
    }
}

// ============================================================================
// MARK: - Flex-vs-Rigid Clash & Rotamer Prior Helpers
// ============================================================================

constant float kFlexRotamerPriorK  = 0.15f; // kcal/mol/rad² gentle harmonic prior toward native chi=0
constant float kFlexClashWeight    = 1.0f;  // weight for flex-vs-rigid-receptor steric clash penalty
constant float kFlexTrustAngle     = 0.35f; // rad, trust-region cap per chi step in localSearchFlex

static inline float flexReceptorClashEnergySIMD(
    threadgroup const float3   *tg_flexPos,
    constant FlexSidechainAtom *flexAtoms,
    uint                        numFlexAtoms,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gridParams,
    bool                        excludedFromGrid,
    uint                        lane)
{
    if (gridParams.numAffinityTypes == 0u) return 0.0f;
    float laneClash = 0.0f;
    for (uint fa = lane; fa < numFlexAtoms; fa += 32u) {
        int flexType = flexAtoms[fa].vinaType;
        if (flexType < 0) continue;
        float3 fp = tg_flexPos[fa];
        if (!insideGrid(fp, gridParams)) continue;
        float gRot = sampleTypedAffinityMap(affinityMaps, typeIndexLookup, flexType, fp, gridParams);
        if (excludedFromGrid) {
            if (gRot > 0.0f) laneClash += gRot;
        } else {
            float3 refPos = float3(flexAtoms[fa].referencePosition);
            if (distance_squared(fp, refPos) > 1.0f && gRot > 0.0f) {
                float gRef = insideGrid(refPos, gridParams)
                    ? max(sampleTypedAffinityMap(affinityMaps, typeIndexLookup, flexType, refPos, gridParams), 0.0f)
                    : 0.0f;
                laneClash += max(gRot - gRef, 0.0f);
            }
        }
    }
    return kFlexClashWeight * simd_sum(laneClash);
}

static inline void flexReceptorClashGradSIMD(
    threadgroup const float3   *tg_flexPos,
    threadgroup float3         *tg_flexGrad,
    constant FlexSidechainAtom *flexAtoms,
    uint                        numFlexAtoms,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gridParams,
    bool                        excludedFromGrid,
    uint                        lane)
{
    if (gridParams.numAffinityTypes == 0u) return;
    for (uint fa = lane; fa < numFlexAtoms; fa += 32u) {
        int flexType = flexAtoms[fa].vinaType;
        if (flexType < 0) continue;
        float3 fp = tg_flexPos[fa];
        if (!insideGrid(fp, gridParams)) continue;
        float3 grad;
        float gRot = sampleTypedAffinityMapWithGrad(affinityMaps, typeIndexLookup, flexType, fp, gridParams, grad);
        if (excludedFromGrid) {
            if (gRot > 0.0f) tg_flexGrad[fa] += kFlexClashWeight * grad;
        } else {
            float3 refPos = float3(flexAtoms[fa].referencePosition);
            if (distance_squared(fp, refPos) > 1.0f && gRot > 0.0f) {
                float gRef = insideGrid(refPos, gridParams)
                    ? max(sampleTypedAffinityMap(affinityMaps, typeIndexLookup, flexType, refPos, gridParams), 0.0f)
                    : 0.0f;
                if (gRot > gRef) tg_flexGrad[fa] += kFlexClashWeight * grad;
            }
        }
    }
}

static inline float flexRotamerPriorEnergySIMD(
    float laneChi, constant FlexTorsionEdge *flexEdges, uint nFlexTor, uint lane)
{
    bool hasSlot = false;
    ushort idx = 0u;
    if (lane < nFlexTor) {
        int slot = flexEdges[lane].chiSlot;
        if (slot >= 0 && slot < 24) {
            hasSlot = true;
            idx = ushort(slot);
        }
    }
    // Use simd_shuffle (non-uniform lane index) outside divergent branch.
    float a = simd_shuffle(laneChi, idx);
    float prior = hasSlot ? (0.5f * kFlexRotamerPriorK * a * a) : 0.0f;
    return simd_sum(prior);
}

// ============================================================================
// MARK: - Flex-Aware Scoring Kernel (SIMD-Cooperative: 32 lanes / pose)
// ============================================================================

/// Adds flexible sidechain contribution to poses that have already been scored
/// against the grid. Dispatch `populationSize` threadgroups of 32 threads.
kernel void scoreFlexSidechains(
    device DockPose             *poses           [[buffer(0)]],
    constant DockLigandAtom     *ligandAtoms     [[buffer(1)]],
    constant FlexSidechainAtom  *flexAtoms       [[buffer(2)]],
    constant FlexTorsionEdge    *flexEdges       [[buffer(3)]],
    constant int32_t            *flexMoving      [[buffer(4)]],
    constant FlexParams         &flexParams      [[buffer(5)]],
    constant GAParams           &gaParams        [[buffer(6)]],
    constant TorsionEdge        *torsionEdges    [[buffer(7)]],
    constant int32_t            *movingIndices   [[buffer(8)]],
    device const half           *affinityMaps    [[buffer(9)]],
    device const int32_t        *typeIndexLookup [[buffer(10)]],
    constant GridParams         &gridParams      [[buffer(11)]],
    uint                         tgIdx           [[threadgroup_position_in_grid]],
    uint                         lane            [[thread_index_in_threadgroup]])
{
    if (tgIdx >= gaParams.populationSize) return;
    if (flexParams.numFlexAtoms == 0 || flexParams.numFlexResidues == 0) return;

    device DockPose &pose = poses[tgIdx];
    uint nLig = min(gaParams.numLigandAtoms, 128u);
    uint nFlex = min(flexParams.numFlexAtoms, 64u);
    uint nFlexTor = min(flexParams.numFlexTorsions, 24u);
    uint nTorsions = min(gaParams.numTorsions, 32u);

    threadgroup float3 tg_ligPos[128];
    threadgroup float3 tg_flexPos[64];

    float laneChi = (lane < 24u) ? pose.chiAngles[lane] : 0.0f;

    flexTransformLigandSIMD(tg_ligPos, ligandAtoms, nLig, pose, torsionEdges, movingIndices, nTorsions, lane);
    flexPositionAtomsSIMD(tg_flexPos, flexAtoms, nFlex, flexEdges, flexMoving, laneChi, nFlexTor, lane);

    bool excluded = flexParams.excludedFromGrid != 0u;
    float flexLigE = excluded
        ? flexLigandPairEnergySIMD(tg_ligPos, ligandAtoms, nLig, tg_flexPos, flexAtoms, nFlex, lane)
        : scoreFlexLigandDeltaSIMD(tg_ligPos, ligandAtoms, nLig, tg_flexPos, flexAtoms, nFlex, lane);

    float clashE = flexReceptorClashEnergySIMD(
        tg_flexPos, flexAtoms, nFlex, affinityMaps, typeIndexLookup, gridParams, excluded, lane);
    float priorE = flexRotamerPriorEnergySIMD(laneChi, flexEdges, nFlexTor, lane);

    if (lane == 0u) {
        pose.energy += flexParams.flexWeight * vinaRotNormalization(float(nTorsions)) * flexLigE + clashE + priorE;
    }
}

// ============================================================================
// MARK: - GA Evolution for Chi Angles
// ============================================================================

/// Mutate chi angles alongside ligand torsions, preserving elites and mixing runSeed.
/// This kernel runs AFTER the main gaEvolve/mcPerturb kernel and modifies
/// only the chi angle portion of non-elite offspring poses.
kernel void evolveChiAngles(
    device DockPose         *offspring   [[buffer(0)]],
    device const DockPose   *population  [[buffer(1)]],
    constant GAParams       &gaParams    [[buffer(2)]],
    constant FlexParams     &flexParams  [[buffer(3)]],
    uint                     tid         [[thread_position_in_grid]],
    uint                     lid         [[thread_index_in_threadgroup]],
    uint                     tgSize      [[threads_per_threadgroup]])
{
    uint popSize = gaParams.populationSize;
    bool active = (tid < popSize) && (flexParams.numFlexResidues > 0u);

    // Cooperative tiled elite rank check (matches gaEvolve so elites keep their chi angles intact)
    float myE = (tid < popSize && isfinite(population[tid].energy) && population[tid].energy < 1e9f)
        ? population[tid].energy : 1e30f;
    uint rank = 0u;
    threadgroup float tileE[256];
    uint tileSpan = min(tgSize, 256u);
    for (uint base = 0u; base < popSize; base += tileSpan) {
        uint count = min(tileSpan, popSize - base);
        if (lid < count) {
            float e = population[base + lid].energy;
            tileE[lid] = (isfinite(e) && e < 1e9f) ? e : 1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint j = 0u; j < count; j++) {
                float e = tileE[j];
                uint idx = base + j;
                if (e < myE || (e == myE && idx < tid)) rank++;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    uint nChi = min(uint(flexParams.numFlexTorsions), 24u);
    device DockPose &child = offspring[tid];
    child.numChiAngles = int(nChi);

    // Preserve elite poses untouched
    uint numElite = max(popSize / 50u, 1u);
    if (rank < numElite) return;

    uint seed = tid * 2654435761u + gaParams.generation * 1664525u + gaParams.runSeed * 747796405u + 1013904223u;
    float chiStep = flexParams.chiStep > 0.0f ? flexParams.chiStep : 0.6f;
    for (uint c = 0; c < nChi; c++) {
        if (gpuRandom(seed, c * 2u) < gaParams.mutationRate) {
            float delta = (gpuRandom(seed, c * 2u + 1u) * 2.0f - 1.0f) * chiStep;
            child.chiAngles[c] = flexWrapAngle(child.chiAngles[c] + delta);
        }
    }
}

// ============================================================================
// MARK: - Flex-Aware Local Search (SIMD-Cooperative: 32 lanes / pose)
// ============================================================================

/// Local search with analytical chi angle gradients, flex-vs-rigid clash avoidance,
/// rotamer harmonic prior, and clamped trust-region steps.
/// Dispatch `populationSize` threadgroups of 32 threads (eliminates 4.3 KB/thread stack spill
/// and skips redundant gradient recomputation on rejected backtracking steps).
kernel void localSearchFlex(
    device DockPose             *poses           [[buffer(0)]],
    constant DockLigandAtom     *ligandAtoms     [[buffer(1)]],
    constant FlexSidechainAtom  *flexAtoms       [[buffer(2)]],
    constant FlexTorsionEdge    *flexEdges       [[buffer(3)]],
    constant int32_t            *flexMoving      [[buffer(4)]],
    constant FlexParams         &flexParams      [[buffer(5)]],
    constant GAParams           &gaParams        [[buffer(6)]],
    constant TorsionEdge        *torsionEdges    [[buffer(7)]],
    constant int32_t            *movingIndices   [[buffer(8)]],
    device const half           *affinityMaps    [[buffer(9)]],
    device const int32_t        *typeIndexLookup [[buffer(10)]],
    constant GridParams         &gridParams      [[buffer(11)]],
    constant uint32_t           *intraPairs      [[buffer(12)]],
    uint                         tgIdx           [[threadgroup_position_in_grid]],
    uint                         lane            [[thread_index_in_threadgroup]])
{
    if (tgIdx >= gaParams.populationSize) return;
    if (flexParams.numFlexAtoms == 0 || flexParams.numFlexResidues == 0) return;

    device DockPose &pose = poses[tgIdx];
    uint nLig = min(gaParams.numLigandAtoms, 128u);
    uint nFlex = min(flexParams.numFlexAtoms, 64u);
    uint nFlexTor = min(flexParams.numFlexTorsions, 24u);
    uint nTorsions = min(gaParams.numTorsions, 32u);
    bool excluded = flexParams.excludedFromGrid != 0u;
    float ligScale = flexParams.flexWeight * vinaRotNormalization(float(nTorsions));

    threadgroup float3 tg_ligPos[128];
    threadgroup float3 tg_flexPos[64];
    threadgroup float3 tg_flexGrad[64];

    float laneChi = (lane < 24u) ? pose.chiAngles[lane] : 0.0f;
    float stepSize = 0.25f;
    uint maxSteps = min(gaParams.localSearchSteps, 15u);

    flexTransformLigandSIMD(tg_ligPos, ligandAtoms, nLig, pose, torsionEdges, movingIndices, nTorsions, lane);
    flexPositionAtomsSIMD(tg_flexPos, flexAtoms, nFlex, flexEdges, flexMoving, laneChi, nFlexTor, lane);

    float initialE = ligScale * flexLigandPairEnergySIMD(tg_ligPos, ligandAtoms, nLig, tg_flexPos, flexAtoms, nFlex, lane)
                   + flexReceptorClashEnergySIMD(tg_flexPos, flexAtoms, nFlex, affinityMaps, typeIndexLookup, gridParams, excluded, lane)
                   + flexRotamerPriorEnergySIMD(laneChi, flexEdges, nFlexTor, lane);
    float currentE = initialE;

    float laneGradChi = 0.0f; // indexed by chiSlot (lane < 24)
    float maxAbsGrad = 0.0f;
    bool gradValid = false;

    for (uint step = 0; step < maxSteps; step++) {
        if (!gradValid) {
            flexLigandGradientSIMD(tg_ligPos, ligandAtoms, nLig, tg_flexPos, tg_flexGrad, flexAtoms, nFlex, ligScale, lane);
            flexReceptorClashGradSIMD(tg_flexPos, tg_flexGrad, flexAtoms, nFlex, affinityMaps, typeIndexLookup, gridParams, excluded, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            laneGradChi = 0.0f;
            for (uint c = 0; c < nFlexTor; c++) {
                constant FlexTorsionEdge &edge = flexEdges[c];
                int slot = edge.chiSlot;
                if (slot < 0 || slot >= 24) continue;
                if (edge.pivotAtom < 0 || uint(edge.pivotAtom) >= nFlex ||
                    edge.axisAtom < 0 || uint(edge.axisAtom) >= nFlex) continue;

                float3 pivot = tg_flexPos[edge.pivotAtom];
                float3 axisVec = tg_flexPos[edge.axisAtom] - pivot;
                float axisLen2 = dot(axisVec, axisVec);
                if (axisLen2 < 1e-12f) continue;
                float3 axis = axisVec * rsqrt(axisLen2);

                float laneTorque = 0.0f;
                uint start = uint(max(edge.movingStart, 0));
                uint count = uint(max(edge.movingCount, 0));
                for (uint k = lane; k < count; k += 32u) {
                    int atomIdx = flexMoving[start + k];
                    if (atomIdx < 0 || uint(atomIdx) >= nFlex) continue;
                    laneTorque += dot(cross(tg_flexPos[atomIdx] - pivot, tg_flexGrad[atomIdx]), axis);
                }
                float totalTorque = simd_sum(laneTorque);
                if (lane == uint(slot)) {
                    laneGradChi = totalTorque + kFlexRotamerPriorK * laneChi;
                }
            }
            maxAbsGrad = simd_max(abs(laneGradChi));
            gradValid = true;
        }

        if (maxAbsGrad < 1e-6f) break;

        float effScale = stepSize;
        if (effScale * maxAbsGrad > kFlexTrustAngle) {
            effScale = kFlexTrustAngle / maxAbsGrad;
        }

        float oldChi = laneChi;
        if (lane < 24u && laneGradChi != 0.0f) {
            float delta = clamp(-effScale * laneGradChi, -kFlexTrustAngle, kFlexTrustAngle);
            laneChi = flexWrapAngle(oldChi + delta);
        }

        flexPositionAtomsSIMD(tg_flexPos, flexAtoms, nFlex, flexEdges, flexMoving, laneChi, nFlexTor, lane);
        float newE = ligScale * flexLigandPairEnergySIMD(tg_ligPos, ligandAtoms, nLig, tg_flexPos, flexAtoms, nFlex, lane)
                   + flexReceptorClashEnergySIMD(tg_flexPos, flexAtoms, nFlex, affinityMaps, typeIndexLookup, gridParams, excluded, lane)
                   + flexRotamerPriorEnergySIMD(laneChi, flexEdges, nFlexTor, lane);

        if (newE < currentE) {
            currentE = newE;
            stepSize = min(stepSize * 1.2f, 0.5f);
            gradValid = false;
        } else {
            laneChi = oldChi;
            stepSize *= 0.5f;
            if (stepSize < 0.001f) break;
            // Keep gradValid = true so the next smaller step reuses the exact same gradient!
        }
    }

    if (lane < 24u) {
        pose.chiAngles[lane] = laneChi;
    }
    if (lane == 0u) {
        pose.energy += (currentE - initialE);
    }
}
