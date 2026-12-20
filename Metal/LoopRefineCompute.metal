// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// LoopRefineCompute.metal — GPU-accelerated loop refinement kernels
//
// Offloads force field energy + gradient evaluation for missing residue loops:
//   - Harmonic bond energy + gradient
//   - Harmonic angle energy + gradient
//   - Periodic torsion energy + gradient
//   - Steric repulsion (loop vs. non-loop, LJ repulsive)
//   - Positional restraints (freeze non-loop atoms)
//
// Each kernel uses one thread per atom. Same pattern as XTBCompute.metal:
// per-atom partials accumulated without atomics, summed on CPU.
//
// Units: Angstrom, kcal/mol throughout (no unit conversion at GPU boundary).
// ============================================================================

#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;


// ============================================================================
// MARK: - CSR Loop-Only Kernels + GPU Steepest-Descent Step
// ============================================================================
//
// Dispatches 1 thread per loop atom (li in 0..<loopAtomCount) instead of all N
// protein atoms, and uses per-atom CSR incident lists for bonds/angles/torsions
// to eliminate O(N * M) scans. All 4 force terms + loop_sd_step run back-to-back
// for 20-50 steps inside a single MTLCommandBuffer.

struct LoopCSRParams {
    uint  atomCount;
    uint  loopAtomCount;
    float stericCutoff;
    uint  computeGrad;
};

struct LoopSDStepParams {
    uint  loopAtomCount;
    float stepSize;
    float maxDisp;
    uint  _pad0;
};

/// Bond energy + gradient for loop atoms via CSR incident bond lists.
/// Assigns energies[li] and gradients[li] (starts each step clean, no memset needed).
kernel void loop_bond_energy_csr(
    device const LoopRefineAtom *atoms       [[buffer(0)]],
    device const LoopRefineBond *bonds       [[buffer(1)]],
    device const uint           *loopIndices [[buffer(2)]],
    device const uint           *csrOffsets  [[buffer(3)]],
    device const uint           *csrIndices  [[buffer(4)]],
    constant LoopCSRParams      &params      [[buffer(5)]],
    device float                *energies    [[buffer(6)]],
    device float3               *gradients   [[buffer(7)]],
    uint li [[thread_position_in_grid]])
{
    if (li >= params.loopAtomCount) return;

    const uint tid = loopIndices[li];
    const float3 pi = atoms[tid].position;
    float ei = 0.0f;
    float3 gi = float3(0.0f);

    const uint start = csrOffsets[li];
    const uint end   = csrOffsets[li + 1];
    for (uint k = start; k < end; k++) {
        const LoopRefineBond bond = bonds[csrIndices[k]];
        const uint other = (bond.atom1 == tid) ? bond.atom2 : bond.atom1;
        const float3 diff = pi - atoms[other].position;
        const float r = length(diff);
        if (r < 1e-6f) continue;

        const float dr = r - bond.length;
        // Count each loop-loop bond once (lower index) and each loop-anchor bond once
        if (tid < other || atoms[other].isLoop == 0) {
            ei += 0.5f * bond.k * dr * dr;
        }
        if (params.computeGrad) {
            gi += (bond.k * dr / r) * diff;
        }
    }

    energies[li] = ei;
    if (params.computeGrad) {
        gradients[li] = gi;
    }
}

/// Angle energy + gradient for loop atoms via CSR incident angle lists.
kernel void loop_angle_energy_csr(
    device const LoopRefineAtom  *atoms       [[buffer(0)]],
    device const LoopRefineAngle *angles      [[buffer(1)]],
    device const uint            *loopIndices [[buffer(2)]],
    device const uint            *csrOffsets  [[buffer(3)]],
    device const uint            *csrIndices  [[buffer(4)]],
    constant LoopCSRParams       &params      [[buffer(5)]],
    device float                 *energies    [[buffer(6)]],
    device float3                *gradients   [[buffer(7)]],
    uint li [[thread_position_in_grid]])
{
    if (li >= params.loopAtomCount) return;

    const uint tid = loopIndices[li];
    float ei = 0.0f;
    float3 gi = float3(0.0f);

    const uint start = csrOffsets[li];
    const uint end   = csrOffsets[li + 1];
    for (uint idx = start; idx < end; idx++) {
        const LoopRefineAngle ang = angles[csrIndices[idx]];
        const uint a1 = ang.atom1;
        const uint a2 = ang.atom2;
        const uint a3 = ang.atom3;

        const bool isA1 = (a1 == tid);
        const bool isA2 = (a2 == tid);
        const bool isA3 = (a3 == tid);

        const float3 p1 = atoms[a1].position;
        const float3 p2 = atoms[a2].position;
        const float3 p3 = atoms[a3].position;

        const float3 v21 = p1 - p2;
        const float3 v23 = p3 - p2;
        const float r21 = length(v21);
        const float r23 = length(v23);
        if (r21 < 1e-6f || r23 < 1e-6f) continue;

        const float cosTheta = clamp(dot(v21, v23) / (r21 * r23), -1.0f, 1.0f);
        const float theta = acos(cosTheta);
        const float dTheta = theta - ang.angle;

        const bool ownEnergy = isA2 || (atoms[a2].isLoop == 0 && (isA1 || (isA3 && atoms[a1].isLoop == 0)));
        if (ownEnergy) {
            ei += 0.5f * ang.k * dTheta * dTheta;
        }

        if (params.computeGrad) {
            const float sinTheta = sin(theta);
            if (sinTheta < 1e-6f) continue;

            const float dEdTheta = ang.k * dTheta;
            const float3 n21 = v21 / r21;
            const float3 n23 = v23 / r23;
            const float3 dTdp1 = (cosTheta * n21 - n23) / (r21 * sinTheta);
            const float3 dTdp3 = (cosTheta * n23 - n21) / (r23 * sinTheta);

            if (isA1) gi += dEdTheta * dTdp1;
            if (isA3) gi += dEdTheta * dTdp3;
            if (isA2) gi -= dEdTheta * (dTdp1 + dTdp3);
        }
    }

    energies[li] += ei;
    if (params.computeGrad) {
        gradients[li] += gi;
    }
}

/// Torsion energy + gradient for loop atoms via CSR incident torsion lists.
kernel void loop_torsion_energy_csr(
    device const LoopRefineAtom    *atoms       [[buffer(0)]],
    device const LoopRefineTorsion *torsions    [[buffer(1)]],
    device const uint              *loopIndices [[buffer(2)]],
    device const uint              *csrOffsets  [[buffer(3)]],
    device const uint              *csrIndices  [[buffer(4)]],
    constant LoopCSRParams         &params      [[buffer(5)]],
    device float                   *energies    [[buffer(6)]],
    device float3                  *gradients   [[buffer(7)]],
    uint li [[thread_position_in_grid]])
{
    if (li >= params.loopAtomCount) return;

    const uint tid = loopIndices[li];
    float ei = 0.0f;
    float3 gi = float3(0.0f);

    const uint start = csrOffsets[li];
    const uint end   = csrOffsets[li + 1];
    for (uint idx = start; idx < end; idx++) {
        const LoopRefineTorsion tor = torsions[csrIndices[idx]];
        const uint i = tor.atom1;
        const uint j = tor.atom2;
        const uint k = tor.atom3;
        const uint l = tor.atom4;

        const bool isI = (i == tid);
        const bool isJ = (j == tid);
        const bool isK = (k == tid);
        const bool isL = (l == tid);

        const float3 p0 = atoms[i].position;
        const float3 p1 = atoms[j].position;
        const float3 p2 = atoms[k].position;
        const float3 p3 = atoms[l].position;

        const float3 b1 = p1 - p0;
        const float3 b2 = p2 - p1;
        const float3 b3 = p3 - p2;

        const float3 n1 = cross(b1, b2);
        const float3 n2 = cross(b2, b3);
        const float ln1sq = dot(n1, n1);
        const float ln2sq = dot(n2, n2);
        const float lb2 = length(b2);
        if (ln1sq < 1e-16f || ln2sq < 1e-16f || lb2 < 1e-8f) continue;

        const float phi = atan2(lb2 * dot(b1, n2), dot(n1, n2));
        const float n_f = float(tor.periodicity);

        const bool ownEnergy = isJ || (atoms[j].isLoop == 0 && (isK || (atoms[k].isLoop == 0 && (isI || (isL && atoms[i].isLoop == 0)))));
        if (ownEnergy) {
            ei += tor.k * (1.0f + cos(n_f * phi - tor.phase));
        }

        if (params.computeGrad) {
            const float dEdPhi = -tor.k * n_f * sin(n_f * phi - tor.phase);
            const float3 dPhidI = -n1 * (lb2 / ln1sq);
            const float3 dPhidL =  n2 * (lb2 / ln2sq);
            const float invLb2sq = 1.0f / (lb2 * lb2);
            const float r1 = dot(b1, b2) * invLb2sq;
            const float r2 = dot(b3, b2) * invLb2sq;
            const float3 dPhidJ = -(1.0f + r1) * dPhidI + r2 * dPhidL;
            const float3 dPhidK =  r1 * dPhidI - (1.0f + r2) * dPhidL;

            if (isI) gi += dEdPhi * dPhidI;
            if (isJ) gi += dEdPhi * dPhidJ;
            if (isK) gi += dEdPhi * dPhidK;
            if (isL) gi += dEdPhi * dPhidL;
        }
    }

    energies[li] += ei;
    if (params.computeGrad) {
        gradients[li] += gi;
    }
}

/// Steric repulsion (loop vs non-loop and loop vs loop) for loop atoms only,
/// skipping 1-2 and 1-3 bonded exclusions and applying C1 soft-core clamping below 0.55 * sigma_ij.
/// Cooperatively tiles and AABB-culls protein atoms in threadgroup SRAM, skipping >95%
/// of distant receptor atoms before entering the per-loop-atom pair loop.
kernel void loop_steric_csr(
    device const LoopRefineAtom *atoms             [[buffer(0)]],
    device const uint           *loopIndices       [[buffer(1)]],
    constant LoopCSRParams      &params            [[buffer(2)]],
    device float                *energies          [[buffer(3)]],
    device float3               *gradients         [[buffer(4)]],
    device const uint           *exclusionOffsets  [[buffer(5)]],
    device const uint           *exclusionPartners [[buffer(6)]],
    uint li        [[thread_position_in_grid]],
    uint lid       [[thread_index_in_threadgroup]],
    uint tgSize    [[threads_per_threadgroup]],
    uint simdLane  [[thread_index_in_simdgroup]],
    uint simdGroup [[simdgroup_index_in_threadgroup]])
{
    const bool active = (li < params.loopAtomCount);
    const uint tid = active ? loopIndices[li] : 0u;
    const float3 pi = active ? atoms[tid].position : float3(0.0f);
    const float si = active ? atoms[tid].sigma : 0.0f;
    const float sqrtEpsI = active ? sqrt(max(atoms[tid].epsilon, 0.0f)) : 0.0f;
    const float cutoff2 = params.stericCutoff * params.stericCutoff;
    uint exclCursor = active ? exclusionOffsets[li] : 0u;
    const uint exclEnd = active ? exclusionOffsets[li + 1] : 0u;

    // Compute exact threadgroup AABB of active loop atoms.
    float3 myMin = active ? pi : float3( 1e30f);
    float3 myMax = active ? pi : float3(-1e30f);
    float3 sgMin = simd_min(myMin);
    float3 sgMax = simd_max(myMax);
    threadgroup float3 tgMinArr[8];
    threadgroup float3 tgMaxArr[8];
    const uint nSG = (tgSize + 31u) >> 5u;
    if (simdLane == 0u && simdGroup < 8u) {
        tgMinArr[simdGroup] = sgMin;
        tgMaxArr[simdGroup] = sgMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 tgMin = tgMinArr[0];
    float3 tgMax = tgMaxArr[0];
    for (uint s = 1u; s < min(nSG, 8u); s++) {
        tgMin = min(tgMin, tgMinArr[s]);
        tgMax = max(tgMax, tgMaxArr[s]);
    }

    constexpr uint kLoopTile = 128u;
    const uint tileSpan = min(tgSize, kLoopTile);
    threadgroup float3 tgPos[kLoopTile];
    threadgroup float  tgSig[kLoopTile];
    threadgroup float  tgSqrtEps[kLoopTile];
    threadgroup uint   tgIdx[kLoopTile];
    threadgroup uint   tgIsLoop[kLoopTile];
    threadgroup uint   sgCounts[8];

    float ei = 0.0f;
    float3 gi = float3(0.0f);

    for (uint base = 0u; base < params.atomCount; base += tileSpan) {
        const uint count = min(tileSpan, params.atomCount - base);
        float3 pPos = float3(0.0f);
        float pSig = 0.0f, pSqrtEps = 0.0f;
        uint pIsLoop = 0u;
        bool keep = false;
        if (lid < count) {
            const LoopRefineAtom aj = atoms[base + lid];
            pPos = aj.position;
            float3 clamped = clamp(pPos, tgMin, tgMax);
            if (distance_squared(pPos, clamped) <= cutoff2) {
                keep = true;
                pSig = aj.sigma;
                pSqrtEps = sqrt(max(aj.epsilon, 0.0f));
                pIsLoop = aj.isLoop;
            }
        }
        uint kVal = keep ? 1u : 0u;
        uint lanePrefix = simd_prefix_exclusive_sum(kVal);
        uint sgSum = simd_sum(kVal);
        if (simdLane == 0u && simdGroup < 8u) sgCounts[simdGroup] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sgOffset = 0u;
        for (uint s = 0u; s < simdGroup; s++) sgOffset += sgCounts[s];
        uint keptCount = 0u;
        for (uint s = 0u; s < min(nSG, 8u); s++) keptCount += sgCounts[s];

        if (keep) {
            uint dst = sgOffset + lanePrefix;
            tgPos[dst] = pPos;
            tgSig[dst] = pSig;
            tgSqrtEps[dst] = pSqrtEps;
            tgIdx[dst] = base + lid;
            tgIsLoop[dst] = pIsLoop;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active && keptCount > 0u) {
            for (uint k = 0u; k < keptCount; k++) {
                const uint j = tgIdx[k];
                if (j == tid) continue;

                // Advance CSR exclusion cursor (tgIdx preserves strictly increasing j).
                while (exclCursor < exclEnd && exclusionPartners[exclCursor] < j) exclCursor++;
                if (exclCursor < exclEnd && exclusionPartners[exclCursor] == j) continue;

                const float3 diff = pi - tgPos[k];
                const float r2 = dot(diff, diff);
                if (r2 > cutoff2) continue;

                const float sigma_ij = 0.5f * (si + tgSig[k]);
                const float eps_ij = sqrtEpsI * tgSqrtEps[k];
                if (sigma_ij < 1e-6f || eps_ij < 1e-12f) continue;

                const float r = sqrt(max(r2, 1e-12f));
                const float rClamp = 0.55f * sigma_ij;
                float e_rep;
                float dEdr;
                if (r >= rClamp) {
                    const float inv_r2 = 1.0f / r2;
                    const float sr2 = (sigma_ij * sigma_ij) * inv_r2;
                    const float sr6 = sr2 * sr2 * sr2;
                    const float sr12 = sr6 * sr6;
                    e_rep = eps_ij * sr12;
                    dEdr = -12.0f * eps_ij * sr12 / r;
                } else {
                    const float inv_rc = 1.0f / rClamp;
                    const float sr = sigma_ij * inv_rc;
                    const float sr2 = sr * sr;
                    const float sr6 = sr2 * sr2 * sr2;
                    const float sr12 = sr6 * sr6;
                    const float e_c = eps_ij * sr12;
                    const float slope_c = -12.0f * eps_ij * sr12 * inv_rc;
                    e_rep = e_c + slope_c * (r - rClamp);
                    dEdr = slope_c;
                }

                if (tgIsLoop[k] == 0u || tid < j) {
                    ei += e_rep;
                }
                if (params.computeGrad && r > 1e-6f) {
                    gi += (dEdr / r) * diff;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    energies[li] += ei;
    if (params.computeGrad) {
        gradients[li] += gi;
    }
}

/// GPU steepest-descent position update for loop atoms (allows 20-50 steps per command buffer).
kernel void loop_sd_step(
    device LoopRefineAtom     *atoms       [[buffer(0)]],
    device const uint         *loopIndices [[buffer(1)]],
    device const float3       *gradients   [[buffer(2)]],
    constant LoopSDStepParams &sdParams    [[buffer(3)]],
    uint li [[thread_position_in_grid]])
{
    if (li >= sdParams.loopAtomCount) return;

    const uint tid = loopIndices[li];
    const float3 grad = gradients[li];
    const float gradLen = length(grad);
    if (gradLen > 1e-6f) {
        const float scale = min(sdParams.stepSize, sdParams.maxDisp / gradLen);
        atoms[tid].position -= grad * scale;
    }
}
