// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// FASPREnergyCompute.metal — GPU kernels for FASPR sidechain packing energy
//
// Two kernels for GPU-accelerated VDW energy evaluation:
//   faspr_self_energy: rotamer sidechain vs backbone atoms (one thread per rotamer)
//   faspr_pair_energy: rotamer vs rotamer atoms (one thread per pair)
//
// VDW model: CHARMM19 LJ 6-12 with linear repulsion cap at 10 kcal/mol.
// Same formula as FASPR SelfEnergy::VDWEnergyAtomAndAtom().
//
// Units: Angstrom, kcal/mol throughout.
// ============================================================================

#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

// ============================================================================
// MARK: - VDW Energy Helper
// ============================================================================

/// Compute VDW energy from normalized distance dstar = dist / rij.
/// LJ 6-12 with linear repulsion cap.
inline float faspr_vdw_energy(float dstar, float eij,
                               float vdwRepCut, float dstarMinCut, float dstarMaxCut) {
    if (dstar > dstarMaxCut) return 0.0f;
    if (dstar > 1.0f) {
        float inv = 1.0f / dstar;
        float inv2 = inv * inv;
        float inv6 = inv2 * inv2 * inv2;
        float inv12 = inv6 * inv6;
        return 4.0f * eij * (inv12 - inv6);
    }
    if (dstar > dstarMinCut) {
        return vdwRepCut * (dstar - 1.0f) / (dstarMinCut - 1.0f);
    }
    return vdwRepCut;
}

#define FASPR_TILE_SIZE 128u

// ============================================================================
// MARK: - Self-Energy Kernel (Tiled Backbone + Early Squared-Distance Cull)
// ============================================================================

/// Compute VDW energy between one rotamer's sidechain atoms and all backbone atoms.
/// Dispatched in threadgroups of FASPR_TILE_SIZE (128) threads so backbone atoms
/// are cooperatively tiled in threadgroup memory.
kernel void faspr_self_energy(
    device const FASPRGPUAtom  *rotamerAtoms   [[buffer(0)]],
    device const FASPRGPUAtom  *backboneAtoms  [[buffer(1)]],
    device const uint          *offsets        [[buffer(2)]],  // rotamerCount+1 entries
    constant FASPRSelfParams   &params         [[buffer(3)]],
    device float               *energies       [[buffer(4)]],
    uint tid      [[thread_position_in_grid]],
    uint localTid [[thread_position_in_threadgroup]])
{
    const bool active = (tid < params.rotamerCount);
    const uint bbCount = params.backboneAtomCount;
    const uint scStart = active ? offsets[tid] : 0u;
    const uint scEnd   = active ? offsets[tid + 1] : 0u;
    const float dstarMax = params.dstarMaxCut;
    const float dstarMax2 = dstarMax * dstarMax;

    float totalE = 0.0f;

    threadgroup float3 tgPos[FASPR_TILE_SIZE];
    threadgroup float  tgRad[FASPR_TILE_SIZE];
    threadgroup float  tgSqrtDep[FASPR_TILE_SIZE];

    for (uint tileBase = 0; tileBase < bbCount; tileBase += FASPR_TILE_SIZE) {
        const uint loadIdx = tileBase + localTid;
        if (loadIdx < bbCount) {
            FASPRGPUAtom bb = backboneAtoms[loadIdx];
            tgPos[localTid] = bb.position;
            tgRad[localTid] = bb.radius;
            tgSqrtDep[localTid] = sqrt(max(bb.depth, 0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            const uint tileCount = min(FASPR_TILE_SIZE, bbCount - tileBase);
            for (uint s = scStart; s < scEnd; s++) {
                const float3 posS = rotamerAtoms[s].position;
                const float  radS = rotamerAtoms[s].radius;
                const float  sqrtDepS = sqrt(max(rotamerAtoms[s].depth, 0.0f));

                for (uint b = 0; b < tileCount; b++) {
                    const float3 diff = posS - tgPos[b];
                    const float dist2 = dot(diff, diff);
                    const float rij = radS + tgRad[b];
                    if (dist2 > dstarMax2 * rij * rij) continue;

                    const float dstar = sqrt(dist2) / rij;
                    const float eij = sqrtDepS * tgSqrtDep[b];

                    totalE += faspr_vdw_energy(dstar, eij,
                                               params.vdwRepCut, params.dstarMinCut, dstarMax);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        energies[tid] = totalE;
    }
}

// ============================================================================
// MARK: - Pair-Energy Kernel (Early Squared-Distance Cull)
// ============================================================================

/// Compute VDW energy between two rotamers' sidechain atoms.
/// One thread per (rot1, rot2) pair. Grid size = rot1Count * rot2Count.
kernel void faspr_pair_energy(
    device const FASPRGPUAtom  *site1Atoms     [[buffer(0)]],
    device const FASPRGPUAtom  *site2Atoms     [[buffer(1)]],
    device const uint          *offsets1       [[buffer(2)]],
    device const uint          *offsets2       [[buffer(3)]],
    constant FASPRPairParams   &params         [[buffer(4)]],
    device float               *energies       [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint totalPairs = params.rot1Count * params.rot2Count;
    if (tid >= totalPairs) return;

    const uint r1 = tid / params.rot2Count;
    const uint r2 = tid % params.rot2Count;
    const float dstarMax = params.dstarMaxCut;
    const float dstarMax2 = dstarMax * dstarMax;

    float totalE = 0.0f;

    const uint s1Start = offsets1[r1];
    const uint s1End   = offsets1[r1 + 1];
    const uint s2Start = offsets2[r2];
    const uint s2End   = offsets2[r2 + 1];

    for (uint i = s1Start; i < s1End; i++) {
        const float3 posI = site1Atoms[i].position;
        const float  radI = site1Atoms[i].radius;
        const float  depI = site1Atoms[i].depth;

        for (uint j = s2Start; j < s2End; j++) {
            const float3 diff = posI - site2Atoms[j].position;
            const float dist2 = dot(diff, diff);
            const float rij = radI + site2Atoms[j].radius;
            if (dist2 > dstarMax2 * rij * rij) continue;

            const float dist = sqrt(dist2);
            const float eij = sqrt(depI * site2Atoms[j].depth);
            const float dstar = dist / rij;

            totalE += faspr_vdw_energy(dstar, eij,
                                       params.vdwRepCut, params.dstarMinCut, dstarMax);
        }
    }

    energies[tid] = totalE;
}

// ============================================================================
// MARK: - Batched Self & Pair Energy Kernels (Single Command Buffer)
// ============================================================================

struct FASPRBatchSelfJob {
    uint  offsetStart;     // starting index in rotamerOffsets (has rotamerCount + 1 entries)
    uint  rotamerCount;
    uint  backboneOffset;  // starting index in backboneAtoms
    uint  backboneCount;
    uint  energyOffset;    // starting index in energies output
    float vdwRepCut;
    float dstarMinCut;
    float dstarMaxCut;
};

struct FASPRBatchPairJob {
    uint  offset1Start;    // starting index in offsets1
    uint  offset2Start;    // starting index in offsets2
    uint  rot1Count;
    uint  rot2Count;
    uint  energyOffset;    // starting index in energies output
    float vdwRepCut;
    float dstarMinCut;
    float dstarMaxCut;
};

/// Batched self-energy: 1 threadgroup of FASPR_TILE_SIZE (128) threads per site job.
kernel void faspr_self_energy_batch(
    device const FASPRGPUAtom      *rotamerAtoms  [[buffer(0)]],
    device const FASPRGPUAtom      *backboneAtoms [[buffer(1)]],
    device const uint              *offsets       [[buffer(2)]],
    device const FASPRBatchSelfJob *jobs          [[buffer(3)]],
    device float                   *energies      [[buffer(4)]],
    uint jobIdx   [[threadgroup_position_in_grid]],
    uint localTid [[thread_position_in_threadgroup]])
{
    const FASPRBatchSelfJob job = jobs[jobIdx];
    const float dstarMax = job.dstarMaxCut;
    const float dstarMax2 = dstarMax * dstarMax;

    threadgroup float3 tgPos[FASPR_TILE_SIZE];
    threadgroup float  tgRad[FASPR_TILE_SIZE];
    threadgroup float  tgSqrtDep[FASPR_TILE_SIZE];

    // Process rotamers in chunks of FASPR_TILE_SIZE so every thread cooperates on backbone tiling
    for (uint rBase = 0; rBase < job.rotamerCount; rBase += FASPR_TILE_SIZE) {
        const uint r = rBase + localTid;
        const bool active = (r < job.rotamerCount);
        const uint scStart = active ? offsets[job.offsetStart + r] : 0u;
        const uint scEnd   = active ? offsets[job.offsetStart + r + 1] : 0u;
        float totalE = 0.0f;

        for (uint tileBase = 0; tileBase < job.backboneCount; tileBase += FASPR_TILE_SIZE) {
            const uint loadIdx = tileBase + localTid;
            if (loadIdx < job.backboneCount) {
                FASPRGPUAtom bb = backboneAtoms[job.backboneOffset + loadIdx];
                tgPos[localTid] = bb.position;
                tgRad[localTid] = bb.radius;
                tgSqrtDep[localTid] = sqrt(max(bb.depth, 0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                const uint tileCount = min(FASPR_TILE_SIZE, job.backboneCount - tileBase);
                for (uint s = scStart; s < scEnd; s++) {
                    const float3 posS = rotamerAtoms[s].position;
                    const float  radS = rotamerAtoms[s].radius;
                    const float  sqrtDepS = sqrt(max(rotamerAtoms[s].depth, 0.0f));

                    for (uint b = 0; b < tileCount; b++) {
                        const float3 diff = posS - tgPos[b];
                        const float dist2 = dot(diff, diff);
                        const float rij = radS + tgRad[b];
                        if (dist2 > dstarMax2 * rij * rij) continue;

                        const float eij = sqrtDepS * tgSqrtDep[b];
                        totalE += faspr_vdw_energy(sqrt(dist2) / rij, eij,
                                                   job.vdwRepCut, job.dstarMinCut, dstarMax);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            energies[job.energyOffset + r] = totalE;
        }
    }
}

/// Batched pair-energy: 1 threadgroup of FASPR_TILE_SIZE (128) threads per site-pair job.
kernel void faspr_pair_energy_batch(
    device const FASPRGPUAtom      *site1Atoms [[buffer(0)]],
    device const FASPRGPUAtom      *site2Atoms [[buffer(1)]],
    device const uint              *offsets1   [[buffer(2)]],
    device const uint              *offsets2   [[buffer(3)]],
    device const FASPRBatchPairJob *jobs       [[buffer(4)]],
    device float                   *energies   [[buffer(5)]],
    uint jobIdx   [[threadgroup_position_in_grid]],
    uint localTid [[thread_position_in_threadgroup]])
{
    const FASPRBatchPairJob job = jobs[jobIdx];
    const uint totalPairs = job.rot1Count * job.rot2Count;
    const float dstarMax = job.dstarMaxCut;
    const float dstarMax2 = dstarMax * dstarMax;

    for (uint p = localTid; p < totalPairs; p += FASPR_TILE_SIZE) {
        const uint r1 = p / job.rot2Count;
        const uint r2 = p % job.rot2Count;
        const uint s1Start = offsets1[job.offset1Start + r1];
        const uint s1End   = offsets1[job.offset1Start + r1 + 1];
        const uint s2Start = offsets2[job.offset2Start + r2];
        const uint s2End   = offsets2[job.offset2Start + r2 + 1];

        float totalE = 0.0f;
        for (uint i = s1Start; i < s1End; i++) {
            const float3 posI = site1Atoms[i].position;
            const float  radI = site1Atoms[i].radius;
            const float  depI = site1Atoms[i].depth;

            for (uint j = s2Start; j < s2End; j++) {
                const float3 diff = posI - site2Atoms[j].position;
                const float dist2 = dot(diff, diff);
                const float rij = radI + site2Atoms[j].radius;
                if (dist2 > dstarMax2 * rij * rij) continue;

                const float dist = sqrt(dist2);
                const float eij = sqrt(depI * site2Atoms[j].depth);
                totalE += faspr_vdw_energy(dist / rij, eij,
                                           job.vdwRepCut, job.dstarMinCut, dstarMax);
            }
        }
        energies[job.energyOffset + p] = totalE;
    }
}
