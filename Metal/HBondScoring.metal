// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

// ============================================================================
// MARK: - H-Bond Network Scoring Kernel
// ============================================================================
//
// Scores candidate atom positions (from moveable group states) against the
// fixed protein environment. One thread per candidate atom.
//
// Implements a simplified Reduce-style scoring:
//   - H-bond:  favorable when donor H approaches acceptor within distance range
//   - Bump:    penalty for VDW overlap (steric clash)
//   - Contact: weak favorable for van der Waals contact (Gaussian decay)
//
// Reference: Word et al., J Mol Biol 1999
// ============================================================================

kernel void scoreHBondCandidates(
    device const HBondCandidateAtom *candidates [[buffer(0)]],
    device const HBondEnvAtom *envAtoms         [[buffer(1)]],
    device HBondAtomScore *scores               [[buffer(2)]],
    constant HBondScoringParams &params         [[buffer(3)]],
    device const uint32_t *cellStart            [[buffer(4)]],
    device const uint32_t *cellCount            [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.numCandidates) return;

    HBondCandidateAtom candidate = candidates[tid];
    float3 cPos = candidate.position;
    float cRad = candidate.vdwRadius;
    uint cFlags = candidate.flags;
    int cCharge = candidate.formalCharge;
    int cResidueId = candidate.residueId;

    bool cIsDonor    = (cFlags & HBNET_FLAG_DONOR) != 0;
    bool cIsAcceptor = (cFlags & HBNET_FLAG_ACCEPTOR) != 0;
    bool cIsHydrogen = (cFlags & HBNET_FLAG_HYDROGEN) != 0;
    bool cIsCharged  = (cFlags & HBNET_FLAG_CHARGED) != 0;

    float bumpAccum = 0.0f;
    float hbondAccum = 0.0f;
    float contactAccum = 0.0f;
    bool hasBadBump = false;

    int nx = int(params.gridDims.x);
    int ny = int(params.gridDims.y);
    int nz = int(params.gridDims.z);
    float3 rel = (cPos - params.gridOrigin) * params.invCellSize;
    int cx = clamp(int(floor(rel.x)), 0, nx - 1);
    int cy = clamp(int(floor(rel.y)), 0, ny - 1);
    int cz = clamp(int(floor(rel.z)), 0, nz - 1);

    int x0 = max(0, cx - 1), x1 = min(nx - 1, cx + 1);
    int y0 = max(0, cy - 1), y1 = min(ny - 1, cy + 1);
    int z0 = max(0, cz - 1), z1 = min(nz - 1, cz + 1);
    float invGapScale = 1.0f / params.gapScale;

    for (int gz = z0; gz <= z1; gz++) {
        int zOff = gz * ny;
        for (int gy = y0; gy <= y1; gy++) {
            int yzOff = (zOff + gy) * nx;
            for (int gx = x0; gx <= x1; gx++) {
                uint cellIdx = uint(yzOff + gx);
                uint start = cellStart[cellIdx];
                uint count = cellCount[cellIdx];
                for (uint k = 0; k < count; k++) {
                    HBondEnvAtom envAtom = envAtoms[start + k];
                    // Skip same-residue atoms (matches findSameResidueEnvIndices on CPU)
                    if (cResidueId >= 0 && envAtom.residueId == cResidueId) continue;

                    float3 ePos = envAtom.position;
                    float sumRadii = cRad + envAtom.vdwRadius;
                    float maxDist = sumRadii + 1.0f;
                    float r2 = distance_squared(cPos, ePos);
                    if (r2 > maxDist * maxDist) continue;

                    float d = sqrt(r2);
                    // Gap: positive = separated, negative = overlap
                    float gap = d - sumRadii;

                    uint eFlags = envAtom.flags;
                    int eCharge = envAtom.formalCharge;

                    // Only polar hydrogens carry HBNET_FLAG_DONOR, and only lone-pair atoms carry
                    // HBNET_FLAG_ACCEPTOR, so H...H and nonpolar C-H...A never match.
                    bool eIsDonor    = (eFlags & HBNET_FLAG_DONOR) != 0;
                    bool eIsAcceptor = (eFlags & HBNET_FLAG_ACCEPTOR) != 0;
                    bool eIsHydrogen = (eFlags & HBNET_FLAG_HYDROGEN) != 0;
                    bool eIsCharged  = (eFlags & HBNET_FLAG_CHARGED) != 0;

                    bool isaHB = false;
                    if ((cIsDonor && eIsAcceptor) || (cIsAcceptor && eIsDonor) ||
                        (cIsHydrogen && cIsDonor && eIsAcceptor) || (eIsHydrogen && eIsDonor && cIsAcceptor)) {
                        bool sameSign = (cCharge > 0 && eCharge > 0) || (cCharge < 0 && eCharge < 0);
                        if (!sameSign) {
                            isaHB = true;
                        }
                    }

                    bool bothCharged = cIsCharged && eIsCharged && (cCharge * eCharge < 0);
                    float hbMindist = bothCharged ? params.minChargedHBGap : params.minRegHBGap;

                    if (gap > 0.0f) {
                        float scaledGap = gap * invGapScale;
                        contactAccum += exp(-scaledGap * scaledGap);
                    } else if (isaHB) {
                        if (gap < -hbMindist) {
                            float adjustedGap = gap + hbMindist;
                            float overlap = -0.5f * adjustedGap;
                            bumpAccum -= params.bumpWeight * overlap;
                            if (-adjustedGap >= params.badBumpGapCut) {
                                hasBadBump = true;
                            }
                        } else {
                            float overlap = -0.5f * gap;
                            hbondAccum += params.hbondWeight * overlap;
                        }
                    } else {
                        float overlap = -0.5f * gap;
                        bumpAccum -= params.bumpWeight * overlap;
                        if (-gap >= params.badBumpGapCut) {
                            hasBadBump = true;
                        }
                    }
                }
            }
        }
    }

    // Write per-atom scores
    HBondAtomScore result;
    result.totalScore = bumpAccum + hbondAccum + contactAccum;
    result.bumpScore = bumpAccum;
    result.hbondScore = hbondAccum;
    result.contactScore = contactAccum;
    result.hasBadBump = hasBadBump ? 1u : 0u;
    result._pad0 = 0;
    result._pad1 = 0;
    result._pad2 = 0;
    scores[tid] = result;
}
