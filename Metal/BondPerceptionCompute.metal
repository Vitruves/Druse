// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

// ============================================================================
// MARK: - Spatial-Grid Bond Perception Kernel
// ============================================================================
//
// Each thread handles one atom `i` in the cell-sorted array, checks all
// atoms `j` in the 3×3×3 neighborhood cells with `origIdx[j] > origIdx[i]`,
// and atomically appends bonds satisfying:
//   minDistance < dist < (covRad[i] + covRad[j]) * tolerance
//
// Matches BondPerception.perceiveBondsCPU exactly.
// ============================================================================

kernel void perceiveBondsSpatial(
    device const BondPerceptionAtom *atoms     [[buffer(0)]],
    device const uint32_t           *cellStart [[buffer(1)]],
    device const uint32_t           *cellCount [[buffer(2)]],
    device BondPerceptionPair       *outBonds  [[buffer(3)]],
    device atomic_uint              *bondCount [[buffer(4)]],
    constant BondPerceptionParams   &params    [[buffer(5)]],
    uint tid      [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]
) {
    const bool active = (tid < params.numAtoms);
    uint localPartner[16];
    uint localCount = 0u;
    uint origA = 0u;

    if (active) {
        BondPerceptionAtom atomA = atoms[tid];
        float3 posA = atomA.position;
        float radA = atomA.covalentRadius;
        origA = atomA.originalIndex;
        float tol = params.tolerance;
        float minDistSq = params.minDistSq;

        int nx = int(params.gridDims.x);
        int ny = int(params.gridDims.y);
        int nz = int(params.gridDims.z);
        // Use the exact CPU-assigned cell index stored in _pad0 to eliminate FP boundary mismatch.
        uint myCellIdx = atomA._pad0;
        int nxy = nx * ny;
        int cz = clamp(int(myCellIdx) / max(nxy, 1), 0, nz - 1);
        int rem = int(myCellIdx) - cz * nxy;
        int cy = clamp(rem / max(nx, 1), 0, ny - 1);
        int cx = clamp(rem - cy * nx, 0, nx - 1);

        int x0 = max(0, cx - 1), x1 = min(nx - 1, cx + 1);
        int y0 = max(0, cy - 1), y1 = min(ny - 1, cy + 1);
        int z0 = max(0, cz - 1), z1 = min(nz - 1, cz + 1);

        // Forward half-stencil: visit each unordered adjacent cell pair once (cellIdx >= myCellIdx)
        // and each same-cell pair once (idxB > tid), cutting cell/atom work ~2x.
        for (int gz = z0; gz <= z1; gz++) {
            int zOff = gz * ny;
            for (int gy = y0; gy <= y1; gy++) {
                int yzOff = (zOff + gy) * nx;
                for (int gx = x0; gx <= x1; gx++) {
                    uint cellIdx = uint(yzOff + gx);
                    if (cellIdx < myCellIdx) continue;
                    uint start = cellStart[cellIdx];
                    uint count = cellCount[cellIdx];
                    uint kStart = (cellIdx == myCellIdx) ? (tid - start + 1u) : 0u;
                    for (uint k = kStart; k < count; k++) {
                        BondPerceptionAtom atomB = atoms[start + k];
                        float3 diff = posA - atomB.position;
                        float r2 = dot(diff, diff);
                        if (r2 <= minDistSq) continue;

                        float thresh = (radA + atomB.covalentRadius) * tol;
                        if (r2 < thresh * thresh) {
                            uint origB = atomB.originalIndex;
                            if (localCount < 16u) {
                                localPartner[localCount++] = origB;
                            } else {
                                uint slot = atomic_fetch_add_explicit(bondCount, 1u, memory_order_relaxed);
                                if (slot < params.maxBonds) {
                                    BondPerceptionPair pair;
                                    pair.atomIndex1 = min(origA, origB);
                                    pair.atomIndex2 = max(origA, origB);
                                    outBonds[slot] = pair;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Aggregate per-SIMDgroup bond writes into ONE global atomic (32x less atomic contention).
    uint laneOffset = simd_prefix_exclusive_sum(localCount);
    uint sgTotal = simd_sum(localCount);
    uint sgBase = 0u;
    if (sgTotal > 0u) {
        if (simdLane == 0u) {
            sgBase = atomic_fetch_add_explicit(bondCount, sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        for (uint k = 0u; k < localCount; k++) {
            uint slot = sgBase + laneOffset + k;
            if (slot < params.maxBonds) {
                uint origB = localPartner[k];
                BondPerceptionPair pair;
                pair.atomIndex1 = min(origA, origB);
                pair.atomIndex2 = max(origA, origB);
                outBonds[slot] = pair;
            }
        }
    }
}
