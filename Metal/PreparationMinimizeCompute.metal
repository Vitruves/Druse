// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// PreparationMinimizeCompute.metal — GPU-accelerated preparation minimization
//
// Computes pairwise VDW energy (LJ 6-12) and region-based positional restraints
// for structure preparation minimization:
//   - Pairwise Lennard-Jones 6-12 with Lorentz-Berthelot mixing rules
//   - Bonded exclusions from a host-built list: 1-2 and 1-3 pairs are skipped,
//     1-4 pairs are scaled (as in AMBER-style force fields)
//   - Harmonic positional restraints per region (backbone, sidechain, reconstructed, H)
//
// One thread per atom. Per-atom partials accumulated without atomics, summed on CPU.
//
// Units: Angstrom, kcal/mol throughout (no unit conversion at GPU boundary).
// ============================================================================

#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

// ============================================================================
// MARK: - VDW Energy + Positional Restraints (Tiled + Smooth Switch + Soft-Core)
// ============================================================================

#define PREP_TILE_SIZE 128u

/// Compute pairwise LJ 6-12 energy and harmonic positional restraint per atom.
///   - 128-atom threadgroup tiling for coalesced global loads
///   - C1 soft-core linear extrapolation below r = 0.55 * sigma_ij (prevents r→0 overflow)
///   - C2 quintic smooth switching over [stericCutoff - 2.0, stericCutoff] (6–8 Å)
///   - CSR bonded exclusions (1-2/1-3 skipped, 1-4 scaled)
///   - Harmonic positional restraints per region (backbone, existing, reconstructed, H)
kernel void prep_vdw_restraint(
    device const PrepMinAtom    *atoms             [[buffer(0)]],
    device const PrepMinAtom    *refAtoms          [[buffer(1)]],
    constant PrepMinParams      &params            [[buffer(2)]],
    device float                *energies          [[buffer(3)]],
    device float3               *gradients         [[buffer(4)]],
    device const uint           *exclusionOffsets  [[buffer(5)]],
    device const uint           *exclusionPartners [[buffer(6)]],
    device const float          *exclusionScales   [[buffer(7)]],
    uint tid       [[thread_position_in_grid]],
    uint localTid  [[thread_index_in_threadgroup]],
    uint tgSize    [[threads_per_threadgroup]],
    uint simdLane  [[thread_index_in_simdgroup]],
    uint simdGroup [[simdgroup_index_in_threadgroup]])
{
    const uint atomCount = params.atomCount;
    const bool active = (tid < atomCount);

    float ei = 0.0f;
    float3 gi = float3(0.0f);
    float3 pi = float3(0.0f);
    float sigma_i = 0.0f;
    float sqrtEps_i = 0.0f;
    uint exclCursor = 0;
    uint exclEnd = 0;

    if (active) {
        PrepMinAtom ai = atoms[tid];
        pi = ai.position;
        sigma_i = ai.sigma;
        sqrtEps_i = sqrt(max(ai.epsilon, 0.0f));
        exclCursor = exclusionOffsets[tid];
        exclEnd = exclusionOffsets[tid + 1];
    }

    const float rOff = params.stericCutoff;
    const float rOn  = max(0.0f, rOff - 2.0f);
    const float cutoff2 = rOff * rOff;
    const float invSwitchSpan = (rOff > rOn) ? (1.0f / (rOff - rOn)) : 0.0f;
    const bool computeGrad = (params.computeGrad != 0);

    // Exact threadgroup AABB of active atoms for SIMD-compacted tile culling.
    float3 myMin = active ? pi : float3( 1e30f);
    float3 myMax = active ? pi : float3(-1e30f);
    float3 sgMin = simd_min(myMin);
    float3 sgMax = simd_max(myMax);
    threadgroup float3 tgMinArr[8];
    threadgroup float3 tgMaxArr[8];
    const uint nSG = min((tgSize + 31u) >> 5u, 8u);
    if (simdLane == 0u && simdGroup < 8u) {
        tgMinArr[simdGroup] = sgMin;
        tgMaxArr[simdGroup] = sgMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 tgMin = tgMinArr[0];
    float3 tgMax = tgMaxArr[0];
    for (uint s = 1u; s < nSG; s++) {
        tgMin = min(tgMin, tgMinArr[s]);
        tgMax = max(tgMax, tgMaxArr[s]);
    }

    threadgroup float3 tgPos[PREP_TILE_SIZE];
    threadgroup float  tgSig[PREP_TILE_SIZE];
    threadgroup float  tgSqrtEps[PREP_TILE_SIZE];
    threadgroup uint   tgIdx[PREP_TILE_SIZE];
    threadgroup uint   sgCounts[8];

    const uint tileSpan = min(tgSize, PREP_TILE_SIZE);

    // --- AABB-Culled & Compacted Tiled Pairwise LJ 6-12 ---
    for (uint tileBase = 0; tileBase < atomCount; tileBase += tileSpan) {
        const uint loadIdx = tileBase + localTid;
        float3 jPos = float3(0.0f);
        float jSig = 0.0f, jSqrtEps = 0.0f;
        bool keep = false;
        if (localTid < tileSpan && loadIdx < atomCount) {
            PrepMinAtom aj = atoms[loadIdx];
            jPos = aj.position;
            float3 clamped = clamp(jPos, tgMin, tgMax);
            if (distance_squared(jPos, clamped) < cutoff2) {
                keep = true;
                jSig = aj.sigma;
                jSqrtEps = sqrt(max(aj.epsilon, 0.0f));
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
        for (uint s = 0u; s < nSG; s++) keptCount += sgCounts[s];

        if (keep) {
            uint dst = sgOffset + lanePrefix;
            tgPos[dst] = jPos;
            tgSig[dst] = jSig;
            tgSqrtEps[dst] = jSqrtEps;
            tgIdx[dst] = loadIdx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active && keptCount > 0u) {
            for (uint k = 0; k < keptCount; k++) {
                const uint j = tgIdx[k];
                if (j == tid) continue;

                const float3 diff = pi - tgPos[k];
                const float r2 = dot(diff, diff);
                if (r2 >= cutoff2) continue;

                // Advance CSR exclusion cursor lazily (tgIdx[k] preserves strictly increasing j order).
                float pairScale = 1.0f;
                while (exclCursor < exclEnd && exclusionPartners[exclCursor] < j) exclCursor++;
                if (exclCursor < exclEnd && exclusionPartners[exclCursor] == j) {
                    pairScale = exclusionScales[exclCursor];
                    if (pairScale <= 0.0f) continue;
                }

                const float sigma_ij = 0.5f * (sigma_i + tgSig[k]);
                const float epsilon_ij = pairScale * (sqrtEps_i * tgSqrtEps[k]);
                if (epsilon_ij < 1e-12f || sigma_ij < 1e-6f) continue;

                const float r = sqrt(max(r2, 1e-12f));
                const float rClamp = 0.55f * sigma_ij;

                float e_lj;
                float dEdr_lj;
                if (r >= rClamp) {
                    const float inv_r2 = 1.0f / r2;
                    const float ratio2 = (sigma_ij * sigma_ij) * inv_r2;
                    const float ratio6 = ratio2 * ratio2 * ratio2;
                    const float ratio12 = ratio6 * ratio6;
                    e_lj = 4.0f * epsilon_ij * (ratio12 - ratio6);
                    dEdr_lj = 4.0f * epsilon_ij * (-12.0f * ratio12 + 6.0f * ratio6) / r;
                } else {
                    const float inv_rc = 1.0f / rClamp;
                    const float ratio = sigma_ij * inv_rc;
                    const float ratio2 = ratio * ratio;
                    const float ratio6 = ratio2 * ratio2 * ratio2;
                    const float ratio12 = ratio6 * ratio6;
                    const float e_c = 4.0f * epsilon_ij * (ratio12 - ratio6);
                    const float slope_c = 4.0f * epsilon_ij * (-12.0f * ratio12 + 6.0f * ratio6) * inv_rc;
                    e_lj = e_c + slope_c * (r - rClamp);
                    dEdr_lj = slope_c;
                }

                float e_final = e_lj;
                float dEdr_final = dEdr_lj;
                if (r > rOn && invSwitchSpan > 0.0f) {
                    const float u = (r - rOn) * invSwitchSpan;
                    const float u2 = u * u;
                    const float u3 = u2 * u;
                    const float sw = 1.0f + u3 * (-10.0f + u * (15.0f - 6.0f * u));
                    const float dsw_dr = u2 * (-30.0f + u * (60.0f - 30.0f * u)) * invSwitchSpan;
                    e_final = sw * e_lj;
                    dEdr_final = sw * dEdr_lj + dsw_dr * e_lj;
                }

                if (tid < j) {
                    ei += e_final;
                }
                if (computeGrad && r > 1e-6f) {
                    gi += (dEdr_final / r) * diff;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    // --- Positional restraint ---
    const uint region = atoms[tid].region;
    float k_restraint = 0.0f;
    if (region == 0) {
        k_restraint = params.restraintK_backbone;
    } else if (region == 1) {
        k_restraint = params.restraintK_existing;
    } else if (region == 2) {
        k_restraint = params.restraintK_reconstructed;
    }
    // region == 3 (hydrogen): k_restraint stays 0

    if (k_restraint > 0.0f) {
        const float3 refPos = refAtoms[tid].position;
        const float3 disp = pi - refPos;
        const float dist2 = dot(disp, disp);

        ei += 0.5f * k_restraint * dist2;

        if (computeGrad) {
            gi += k_restraint * disp;
        }
    }

    // --- Write outputs ---
    energies[tid] = ei;
    if (computeGrad) {
        gradients[tid] = gi;
    }
}
