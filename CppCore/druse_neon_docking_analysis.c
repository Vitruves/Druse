// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_neon.h"
#include "druse_neon_math.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 1. PLIF Pairwise Extraction (4-wide NEON SoA)
// ============================================================================

void druse_neon_plif_extract(
    const float * __restrict px, const float * __restrict py, const float * __restrict pz,
    const uint16_t * __restrict pFlags, const int32_t * __restrict pResIdx, size_t nProt,
    const float * __restrict lx, const float * __restrict ly, const float * __restrict lz,
    const uint16_t * __restrict lFlags, size_t nLig,
    uint16_t * __restrict outResMask, size_t nRes
) {
    if (nRes > 0) memset(outResMask, 0, nRes * sizeof(uint16_t));
    if (nProt == 0 || nLig == 0) return;

    const float32x4_t vCut25 = vdupq_n_f32(25.0f);

    for (size_t li = 0; li < nLig; ++li) {
        const float32x4_t vlx = vdupq_n_f32(lx[li]);
        const float32x4_t vly = vdupq_n_f32(ly[li]);
        const float32x4_t vlz = vdupq_n_f32(lz[li]);
        const uint16_t lf = lFlags[li];

        const int lNOS   = (lf & DRUSE_PLIF_L_NOS) != 0;
        const int lNOF   = (lf & DRUSE_PLIF_L_NOF) != 0;
        const int lPos   = (lf & DRUSE_PLIF_L_POS) != 0;
        const int lNeg   = (lf & DRUSE_PLIF_L_NEG) != 0;
        const int lHal   = (lf & DRUSE_PLIF_L_HAL) != 0;
        const int lHydro = (lf & DRUSE_PLIF_L_HYDRO) != 0;
        const int lC     = (lf & DRUSE_PLIF_L_C) != 0;

        size_t pi = 0;
        for (; pi + 4 <= nProt; pi += 4) {
            float32x4_t dx = vsubq_f32(vld1q_f32(px + pi), vlx);
            float32x4_t dy = vsubq_f32(vld1q_f32(py + pi), vly);
            float32x4_t dz = vsubq_f32(vld1q_f32(pz + pi), vlz);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);

            uint32x4_t inCut = vcleq_f32(d2, vCut25);
            if (vmaxvq_u32(inCut) == 0) continue;

            float d2a[4];
            vst1q_f32(d2a, d2);
            for (int lane = 0; lane < 4; ++lane) {
                float d = d2a[lane];
                if (d > 25.0f) continue;
                size_t k = pi + (size_t)lane;
                uint16_t pf = pFlags[k];
                uint16_t bits = 0;

                if (d <= 7.84f && (pf & DRUSE_PLIF_P_METAL) && lNOS) {
                    bits |= DRUSE_PLIF_BIT_METAL;
                }
                if (d >= 4.84f && d <= 12.25f && (pf & DRUSE_PLIF_P_NO) && lNOF) {
                    if (pf & DRUSE_PLIF_P_BB_N)   bits |= DRUSE_PLIF_BIT_BB_DONOR;
                    if (pf & DRUSE_PLIF_P_BB_O)   bits |= DRUSE_PLIF_BIT_BB_ACC;
                    if (pf & DRUSE_PLIF_P_SC_N)   bits |= DRUSE_PLIF_BIT_SC_DONOR;
                    if (pf & DRUSE_PLIF_P_SC_ACC) bits |= DRUSE_PLIF_BIT_SC_ACC;
                }
                if (d <= 17.64f) {
                    if (((pf & DRUSE_PLIF_P_POS) && lNeg) || ((pf & DRUSE_PLIF_P_NEG) && lPos)) {
                        bits |= DRUSE_PLIF_BIT_IONIC;
                    }
                }
                if (d <= 13.69f && lHal && (pf & DRUSE_PLIF_P_NOS)) {
                    bits |= DRUSE_PLIF_BIT_HALOGEN;
                }
                if (d <= 16.0f && lHydro && (pf & DRUSE_PLIF_P_CS)) {
                    bits |= DRUSE_PLIF_BIT_HYDRO;
                }
                if (d <= 23.04f && lC && (pf & DRUSE_PLIF_P_POS)) {
                    bits |= DRUSE_PLIF_BIT_PICATION;
                }

                if (bits) {
                    int32_t r = pResIdx[k];
                    if (r >= 0 && (size_t)r < nRes) outResMask[r] |= bits;
                }
            }
        }
        for (; pi < nProt; ++pi) {
            float dx = px[pi] - lx[li], dy = py[pi] - ly[li], dz = pz[pi] - lz[li];
            float d = dx*dx + dy*dy + dz*dz;
            if (d > 25.0f) continue;
            uint16_t pf = pFlags[pi];
            uint16_t bits = 0;
            if (d <= 7.84f && (pf & DRUSE_PLIF_P_METAL) && lNOS) bits |= DRUSE_PLIF_BIT_METAL;
            if (d >= 4.84f && d <= 12.25f && (pf & DRUSE_PLIF_P_NO) && lNOF) {
                if (pf & DRUSE_PLIF_P_BB_N)   bits |= DRUSE_PLIF_BIT_BB_DONOR;
                if (pf & DRUSE_PLIF_P_BB_O)   bits |= DRUSE_PLIF_BIT_BB_ACC;
                if (pf & DRUSE_PLIF_P_SC_N)   bits |= DRUSE_PLIF_BIT_SC_DONOR;
                if (pf & DRUSE_PLIF_P_SC_ACC) bits |= DRUSE_PLIF_BIT_SC_ACC;
            }
            if (d <= 17.64f) {
                if (((pf & DRUSE_PLIF_P_POS) && lNeg) || ((pf & DRUSE_PLIF_P_NEG) && lPos))
                    bits |= DRUSE_PLIF_BIT_IONIC;
            }
            if (d <= 13.69f && lHal && (pf & DRUSE_PLIF_P_NOS)) bits |= DRUSE_PLIF_BIT_HALOGEN;
            if (d <= 16.0f && lHydro && (pf & DRUSE_PLIF_P_CS)) bits |= DRUSE_PLIF_BIT_HYDRO;
            if (d <= 23.04f && lC && (pf & DRUSE_PLIF_P_POS))   bits |= DRUSE_PLIF_BIT_PICATION;
            if (bits) {
                int32_t r = pResIdx[pi];
                if (r >= 0 && (size_t)r < nRes) outResMask[r] |= bits;
            }
        }
    }
}

// ============================================================================
// 2. 128-bit ARM64 NEON Bitset Tanimoto & Greedy Leader Clustering
// ============================================================================

float druse_neon_bitset_tanimoto(
    const uint64_t * __restrict a,
    const uint64_t * __restrict b,
    size_t nWords
) {
    uint32_t inter = 0;
    uint32_t uni = 0;

    const uint8_t *ab = (const uint8_t *)a;
    const uint8_t *bb = (const uint8_t *)b;
    size_t nBytes = nWords * 8;
    size_t i = 0;

    // Accumulate popcounts in uint16x8_t (safe up to 255 * 255 bytes per block)
    uint32x4_t accI = vdupq_n_u32(0);
    uint32x4_t accU = vdupq_n_u32(0);

    for (; i + 16 <= nBytes; i += 16) {
        uint8x16_t va = vld1q_u8(ab + i);
        uint8x16_t vb = vld1q_u8(bb + i);
        uint8x16_t ci = vcntq_u8(vandq_u8(va, vb));
        uint8x16_t cu = vcntq_u8(vorrq_u8(va, vb));
        accI = vpadalq_u16(accI, vpaddlq_u8(ci));
        accU = vpadalq_u16(accU, vpaddlq_u8(cu));
    }
    inter = vaddvq_u32(accI);
    uni   = vaddvq_u32(accU);

    for (size_t w = i / 8; w < nWords; ++w) {
        inter += (uint32_t)__builtin_popcountll(a[w] & b[w]);
        uni   += (uint32_t)__builtin_popcountll(a[w] | b[w]);
    }

    if (uni == 0) return 1.0f;
    return (float)inter / (float)uni;
}

size_t druse_neon_plif_cluster(
    const uint64_t * __restrict bitsets,
    size_t nPoses,
    size_t nWords,
    float threshold,
    int32_t * __restrict outClusterID,
    int32_t * __restrict outLeaderIdx
) {
    if (nPoses == 0) return 0;
    size_t nClusters = 0;

    for (size_t i = 0; i < nPoses; ++i) {
        const uint64_t *fp = bitsets + i * nWords;
        int32_t assigned = -1;
        for (size_t c = 0; c < nClusters; ++c) {
            const uint64_t *rep = bitsets + (size_t)outLeaderIdx[c] * nWords;
            if (druse_neon_bitset_tanimoto(fp, rep, nWords) >= threshold) {
                assigned = (int32_t)c;
                break;
            }
        }
        if (assigned >= 0) {
            outClusterID[i] = assigned;
        } else {
            outClusterID[i] = (int32_t)nClusters;
            outLeaderIdx[nClusters] = (int32_t)i;
            nClusters++;
        }
    }
    return nClusters;
}

// ============================================================================
// 3. 4-wide NEON Shrake-Rupley SASA + Shape Complementarity
// ============================================================================

void druse_neon_pose_sasa_sc(
    const float * __restrict lx, const float * __restrict ly, const float * __restrict lz, const float * __restrict lRad, size_t nLig,
    const float * __restrict px, const float * __restrict py, const float * __restrict pz, const float * __restrict pRad, size_t nProt,
    const float * __restrict dirX, const float * __restrict dirY, const float * __restrict dirZ, size_t nDirs,
    float probeRadius,
    float * __restrict outLigFreeSASA,
    float * __restrict outLigComplexSASA,
    int32_t * __restrict outTotalExposedDots,
    int32_t * __restrict outComplementaryDots
) {
    if (nLig == 0 || nDirs == 0) {
        *outTotalExposedDots = 0;
        *outComplementaryDots = 0;
        return;
    }

    // Precompute squared extended radii (r + probe)^2 and gap radii (r + 0.2)
    float *lExt2 = (float *)malloc(nLig * sizeof(float));
    float *pExt2 = (float *)malloc((nProt > 0 ? nProt : 1) * 2 * sizeof(float));
    if (!lExt2 || !pExt2) {
        free(lExt2); free(pExt2);
        return;
    }
    float *pGapR = pExt2 + nProt;

    for (size_t i = 0; i < nLig; ++i) {
        float r = lRad[i] + probeRadius;
        lExt2[i] = r * r;
    }
    for (size_t k = 0; k < nProt; ++k) {
        float r = pRad[k] + probeRadius;
        pExt2[k] = r * r;
        pGapR[k] = pRad[k] + 0.2f;
    }

    int32_t totalExposed = 0;
    int32_t complementary = 0;
    const float fourPiOverDirs = (4.0f * (float)M_PI) / (float)nDirs;

    for (size_t i = 0; i < nLig; ++i) {
        const float ax = lx[i], ay = ly[i], az = lz[i];
        const float ri = lRad[i] + probeRadius;
        const float dotArea = fourPiOverDirs * ri * ri;
        int32_t freeCount = 0;
        int32_t complexCount = 0;

        for (size_t d = 0; d < nDirs; ++d) {
            const float sx = ax + dirX[d] * ri;
            const float sy = ay + dirY[d] * ri;
            const float sz = az + dirZ[d] * ri;

            const float32x4_t vsx = vdupq_n_f32(sx);
            const float32x4_t vsy = vdupq_n_f32(sy);
            const float32x4_t vsz = vdupq_n_f32(sz);

            // Check self-occlusion by other ligand atoms (4-wide NEON)
            int ligOcc = 0;
            size_t j = 0;
            for (; j + 4 <= nLig; j += 4) {
                float32x4_t dx = vsubq_f32(vsx, vld1q_f32(lx + j));
                float32x4_t dy = vsubq_f32(vsy, vld1q_f32(ly + j));
                float32x4_t dz = vsubq_f32(vsz, vld1q_f32(lz + j));
                float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                uint32x4_t occ = vcltq_f32(d2, vld1q_f32(lExt2 + j));
                if (i >= j && i < j + 4) {
                    // Clear self lane
                    uint32_t m[4];
                    vst1q_u32(m, occ);
                    m[i - j] = 0;
                    if (m[0] | m[1] | m[2] | m[3]) { ligOcc = 1; break; }
                } else if (vmaxvq_u32(occ) != 0) {
                    ligOcc = 1; break;
                }
            }
            if (!ligOcc) {
                for (; j < nLig; ++j) {
                    if (j == i) continue;
                    float dx = sx - lx[j], dy = sy - ly[j], dz = sz - lz[j];
                    if (dx*dx + dy*dy + dz*dz < lExt2[j]) { ligOcc = 1; break; }
                }
            }
            if (ligOcc) continue;

            freeCount++;
            totalExposed++;

            // Protein occlusion + minSurfGap (4-wide NEON)
            uint32x4_t vProtOcc = vdupq_n_u32(0);
            float32x4_t vMinGap = vdupq_n_f32(1e30f);
            size_t k = 0;
            for (; k + 4 <= nProt; k += 4) {
                float32x4_t dx = vsubq_f32(vsx, vld1q_f32(px + k));
                float32x4_t dy = vsubq_f32(vsy, vld1q_f32(py + k));
                float32x4_t dz = vsubq_f32(vsz, vld1q_f32(pz + k));
                float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                vProtOcc = vorrq_u32(vProtOcc, vcltq_f32(d2, vld1q_f32(pExt2 + k)));
                float32x4_t gap = vsubq_f32(vsqrtq_f32(d2), vld1q_f32(pGapR + k));
                vMinGap = vminq_f32(vMinGap, gap);
            }
            int protOcc = (vmaxvq_u32(vProtOcc) != 0);
            float minGap = vminvq_f32(vMinGap);
            for (; k < nProt; ++k) {
                float dx = sx - px[k], dy = sy - py[k], dz = sz - pz[k];
                float d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < pExt2[k]) protOcc = 1;
                float gap = sqrtf(d2) - pGapR[k];
                if (gap < minGap) minGap = gap;
            }

            if (!protOcc) complexCount++;
            if (minGap >= -0.35f && minGap <= 1.85f) complementary++;
        }

        outLigFreeSASA[i]    = (float)freeCount * dotArea;
        outLigComplexSASA[i] = (float)complexCount * dotArea;
    }

    *outTotalExposedDots  = totalExposed;
    *outComplementaryDots = complementary;
    free(lExt2);
    free(pExt2);
}

// ============================================================================
// 4. 4-wide NEON Pairwise Energy Decomposition
// ============================================================================

void druse_neon_pose_energy_decomp(
    const float * __restrict px, const float * __restrict py, const float * __restrict pz,
    const float * __restrict pRad, const float * __restrict pCharge, const uint16_t * __restrict pFlags, const int32_t * __restrict pResIdx, size_t nProt,
    const float * __restrict lx, const float * __restrict ly, const float * __restrict lz,
    const float * __restrict lRad, const float * __restrict lCharge, const float * __restrict lBuried, const uint16_t * __restrict lFlags, size_t nLig,
    float dielectricScale,
    size_t nRes,
    float * __restrict outResSteric,
    float * __restrict outResHydro,
    float * __restrict outResHBond,
    float * __restrict outResElec,
    float * __restrict outResSpecial,
    float * __restrict outResClosestDist,
    uint8_t * __restrict outResTouched,
    float * __restrict outLigSteric,
    float * __restrict outLigHydro,
    float * __restrict outLigPolar,
    uint8_t * __restrict outLigPolarSat,
    uint8_t * __restrict outProtPolarSat
) {
    if (nRes > 0) {
        memset(outResSteric,  0, nRes * sizeof(float));
        memset(outResHydro,   0, nRes * sizeof(float));
        memset(outResHBond,   0, nRes * sizeof(float));
        memset(outResElec,    0, nRes * sizeof(float));
        memset(outResSpecial, 0, nRes * sizeof(float));
        memset(outResTouched, 0, nRes * sizeof(uint8_t));
        for (size_t r = 0; r < nRes; ++r) outResClosestDist[r] = 1e30f;
    }
    if (nLig > 0) {
        memset(outLigSteric,   0, nLig * sizeof(float));
        memset(outLigHydro,    0, nLig * sizeof(float));
        memset(outLigPolar,    0, nLig * sizeof(float));
        memset(outLigPolarSat, 0, nLig * sizeof(uint8_t));
    }
    if (nProt > 0) {
        memset(outProtPolarSat, 0, nProt * sizeof(uint8_t));
    }
    if (nProt == 0 || nLig == 0) return;

    const float32x4_t vCut64 = vdupq_n_f32(64.0f);
    const float32x4_t vMinD2 = vdupq_n_f32(0.04f);
    const float32x4_t vZero  = vdupq_n_f32(0.0f);
    const float32x4_t vInv05 = vdupq_n_f32(2.0f);     // 1 / 0.5
    const float32x4_t vInv20 = vdupq_n_f32(0.5f);     // 1 / 2.0
    const float32x4_t vInv08 = vdupq_n_f32(1.25f);    // 1 / 0.8
    const float32x4_t vThree = vdupq_n_f32(3.0f);
    const float32x4_t vW1    = vdupq_n_f32(-0.035579f * 0.70f);
    const float32x4_t vW2    = vdupq_n_f32(-0.005156f * 0.70f);
    const float32x4_t vW3    = vdupq_n_f32(-0.045f * 0.30f);
    const float32x4_t vWRep  = vdupq_n_f32(0.840245f * 0.70f + 0.80f * 0.30f);

    for (size_t pk = 0; pk < nProt; ++pk) {
        const float ppx = px[pk], ppy = py[pk], ppz = pz[pk];
        const float pr = pRad[pk];
        const float pq = pCharge[pk];
        const uint16_t pf = pFlags[pk];
        const int32_t rIdx = pResIdx[pk];
        if (rIdx < 0 || (size_t)rIdx >= nRes) continue;

        const float32x4_t vpx = vdupq_n_f32(ppx);
        const float32x4_t vpy = vdupq_n_f32(ppy);
        const float32x4_t vpz = vdupq_n_f32(ppz);
        const float32x4_t vpr = vdupq_n_f32(pr);

        const int pDonor = (pf & DRUSE_PEB_P_DONOR) != 0;
        const int pAcc   = (pf & DRUSE_PEB_P_ACC) != 0;
        const int pHydro = (pf & DRUSE_PEB_P_HYDRO) != 0;
        const int pPos   = (pf & DRUSE_PEB_P_POS) != 0;
        const int pNeg   = (pf & DRUSE_PEB_P_NEG) != 0;
        const int pMetal = (pf & DRUSE_PEB_P_METAL) != 0;
        const int pON    = (pf & DRUSE_PEB_P_ON) != 0;
        const int pArom  = (pf & DRUSE_PEB_P_AROM) != 0;
        const int pHasQ  = fabsf(pq) > 0.05f;

        float32x4_t vRSteric = vdupq_n_f32(0.0f);
        float32x4_t vRHydro  = vdupq_n_f32(0.0f);
        float32x4_t vRClosest = vdupq_n_f32(outResClosestDist[rIdx]);
        uint32x4_t  vRTouched = vdupq_n_u32(0);
        float rSteric = 0.0f, rHydro = 0.0f, rHBond = 0.0f, rElec = 0.0f, rSpec = 0.0f;
        float rClosest = outResClosestDist[rIdx];
        uint8_t rTouched = outResTouched[rIdx];
        uint8_t protSat = outProtPolarSat[pk];

        const float32x4_t vCut185 = vdupq_n_f32(18.49f); // 4.3^2 (max range of H-bond/SB/metal/hal/arom)
        const float32x4_t vOne5   = vdupq_n_f32(1.5f);
        const float32x4_t vHalf   = vdupq_n_f32(0.5f);
        const float32x4_t vOne    = vdupq_n_f32(1.0f);
        const float32x4_t vWHydro = vdupq_n_f32(-0.035069f);
        const float32x4_t vBig    = vdupq_n_f32(1e30f);

        size_t li = 0;
        for (; li + 4 <= nLig; li += 4) {
            float32x4_t dx = vsubq_f32(vpx, vld1q_f32(lx + li));
            float32x4_t dy = vsubq_f32(vpy, vld1q_f32(ly + li));
            float32x4_t dz = vsubq_f32(vpz, vld1q_f32(lz + li));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            uint32x4_t inCut = vcleq_f32(d2, vCut64);
            if (vmaxvq_u32(inCut) == 0) continue;

            vRTouched = vorrq_u32(vRTouched, inCut);
            float32x4_t dist  = vsqrtq_f32(vmaxq_f32(d2, vMinD2));
            vRClosest = vminq_f32(vRClosest, vbslq_f32(inCut, dist, vBig));

            float32x4_t rSum  = vaddq_f32(vpr, vld1q_f32(lRad + li));
            float32x4_t dSurf = vsubq_f32(dist, rSum);

            // Vectorized 3-Gaussian + quadratic repulsion steric term (stays 100% in NEON)
            float32x4_t u1 = vmulq_f32(dSurf, vInv05);
            float32x4_t u2 = vmulq_f32(vsubq_f32(dSurf, vThree), vInv20);
            float32x4_t u3 = vmulq_f32(dSurf, vInv08);
            float32x4_t g1 = druse_vexpq_f32(vnegq_f32(vmulq_f32(u1, u1)));
            float32x4_t g2 = druse_vexpq_f32(vnegq_f32(vmulq_f32(u2, u2)));
            float32x4_t g3 = druse_vexpq_f32(vnegq_f32(vmulq_f32(u3, u3)));
            float32x4_t rep = vbslq_f32(vcltq_f32(dSurf, vZero), vmulq_f32(dSurf, dSurf), vZero);

            float32x4_t eStericV = vbslq_f32(inCut,
                vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vWRep, rep), vW1, g1), vW2, g2), vW3, g3),
                vZero);
            vRSteric = vaddq_f32(vRSteric, eStericV);
            vst1q_f32(outLigSteric + li, vaddq_f32(vld1q_f32(outLigSteric + li), eStericV));

            // Vectorized Hydrophobic term (when protein atom is hydrophobic)
            if (pHydro) {
                uint32x4_t lf32 = vmovl_u16(vld1_u16(lFlags + li));
                uint32x4_t lHydMask = vtstq_u32(lf32, vdupq_n_u32(DRUSE_PEB_L_HYDRO));
                uint32x4_t hydAct = vandq_u32(inCut, vandq_u32(lHydMask, vcltq_f32(dSurf, vOne5)));
                if (vmaxvq_u32(hydAct) != 0) {
                    float32x4_t h = vbslq_f32(vcleq_f32(dSurf, vHalf), vOne, vmaxq_f32(vZero, vsubq_f32(vOne5, dSurf)));
                    float32x4_t eHydV = vbslq_f32(hydAct, vmulq_f32(vWHydro, h), vZero);
                    vRHydro = vaddq_f32(vRHydro, eHydV);
                    vst1q_f32(outLigHydro + li, vaddq_f32(vld1q_f32(outLigHydro + li), eHydV));
                }
            }

            // Vectorized screened Coulomb electrostatics (up to 8 Å)
            if (pHasQ) {
                float32x4_t ql = vld1q_f32(lCharge + li);
                uint32x4_t qAct = vandq_u32(inCut, vcgtq_f32(vabsq_f32(ql), vdupq_n_f32(0.05f)));
                if (vmaxvq_u32(qAct) != 0) {
                    float32x4_t epsR = vmaxq_f32(vdupq_n_f32(4.0f), vmulq_f32(vdupq_n_f32(4.0f), dist));
                    float32x4_t c = vmulq_f32(
                        vdivq_f32(vmulq_f32(vdupq_n_f32(332.0637f * pq * dielectricScale), ql), vmulq_f32(epsR, dist)),
                        vOne
                    );
                    c = vmaxq_f32(vdupq_n_f32(-3.5f), vminq_f32(vdupq_n_f32(3.5f), c));
                    c = vbslq_f32(qAct, c, vZero);
                    rElec += vaddvq_f32(c);
                    vst1q_f32(outLigPolar + li, vaddq_f32(vld1q_f32(outLigPolar + li), c));
                }
            }

            // Short-range polar/special (H-bond / salt bridge / metal / halogen / aromatic <= 4.3 Å)
            if ((pDonor | pAcc | pPos | pNeg | pMetal | pON | pArom) && vmaxvq_u32(vcleq_f32(d2, vCut185)) != 0) {
                float d2a[4], dista[4], dsurfa[4];
                vst1q_f32(d2a, d2);
                vst1q_f32(dista, dist);
                vst1q_f32(dsurfa, dSurf);

                for (int lane = 0; lane < 4; ++lane) {
                    if (d2a[lane] > 18.49f) continue;
                    size_t j = li + (size_t)lane;
                    float d = dista[lane];
                    float ds = dsurfa[lane];
                    uint16_t lf = lFlags[j];

                    float eHBond = 0.0f;
                    if (((pDonor && (lf & DRUSE_PEB_L_ACC)) || (pAcc && (lf & DRUSE_PEB_L_DONOR))) && d >= 2.1f && d <= 3.6f) {
                        float hbRamp = ds <= -0.7f ? 1.0f : (ds >= 0.0f ? 0.0f : (-ds / 0.7f));
                        eHBond = -0.587439f * hbRamp * (0.60f + 1.25f * lBuried[j]);
                        if (d <= 3.5f) { outLigPolarSat[j] = 1; protSat = 1; }
                    }

                    float eSB = 0.0f;
                    if (d <= 4.2f && ((pPos && (lf & DRUSE_PEB_L_NEG)) || (pNeg && (lf & DRUSE_PEB_L_POS)))) {
                        float sb = d <= 3.0f ? 1.0f : (4.2f - d) / 1.2f;
                        if (sb > 0.0f) eSB = -1.35f * sb;
                        outLigPolarSat[j] = 1;
                        protSat = 1;
                    }

                    float eSpec = 0.0f;
                    if (pMetal && d <= 2.9f && (lf & DRUSE_PEB_L_NOS)) {
                        float mf = 1.0f - fabsf(d - 2.15f) / 0.85f;
                        if (mf > 0.0f) eSpec += -2.40f * mf;
                        outLigPolarSat[j] = 1;
                        protSat = 1;
                    } else if (pON && d <= 3.6f && (lf & (DRUSE_PEB_L_CL | DRUSE_PEB_L_BR | DRUSE_PEB_L_I))) {
                        float xf = (3.6f - d) / 0.8f;
                        if (xf > 0.0f) {
                            float w = (lf & DRUSE_PEB_L_I) ? -0.95f : ((lf & DRUSE_PEB_L_BR) ? -0.65f : -0.35f);
                            eSpec += w * xf;
                        }
                    } else if (pArom && (lf & DRUSE_PEB_L_C) && d <= 4.3f) {
                        float af = (4.3f - d) / 1.3f;
                        if (af > 0.0f) eSpec += -0.045f * af;
                    }

                    rHBond += eHBond;
                    rElec  += eSB;
                    rSpec  += eSpec;
                    outLigPolar[j] += (eHBond + eSB + eSpec);
                }
            }
        }

        rSteric += vaddvq_f32(vRSteric);
        rHydro  += vaddvq_f32(vRHydro);
        float cMin = vminvq_f32(vRClosest);
        if (cMin < rClosest) rClosest = cMin;
        if (vmaxvq_u32(vRTouched) != 0) rTouched = 1;

        // Scalar tail
        for (; li < nLig; ++li) {
            float dx = ppx - lx[li], dy = ppy - ly[li], dz = ppz - lz[li];
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 > 64.0f) continue;
            float d = sqrtf(d2 > 0.04f ? d2 : 0.04f);
            float ds = d - (pr + lRad[li]);
            uint16_t lf = lFlags[li];

            rTouched = 1;
            if (d < rClosest) rClosest = d;

            float u1 = ds * 2.0f, u2 = (ds - 3.0f) * 0.5f, u3 = ds * 1.25f;
            float g1 = expf(-u1 * u1), g2 = expf(-u2 * u2), g3 = expf(-u3 * u3);
            float rep = ds < 0.0f ? ds * ds : 0.0f;
            float eSteric = (-0.035579f * g1 - 0.005156f * g2 + 0.840245f * rep) * 0.70f
                          + (-0.045f * g3 + 0.80f * rep) * 0.30f;

            float eHydro = 0.0f;
            if (pHydro && (lf & DRUSE_PEB_L_HYDRO) && ds < 1.5f) {
                float h = ds <= 0.5f ? 1.0f : (1.5f - ds);
                if (h > 0.0f) eHydro = -0.035069f * h;
            }
            float eHBond = 0.0f;
            if (((pDonor && (lf & DRUSE_PEB_L_ACC)) || (pAcc && (lf & DRUSE_PEB_L_DONOR))) && d >= 2.1f && d <= 3.6f) {
                float hbRamp = ds <= -0.7f ? 1.0f : (ds >= 0.0f ? 0.0f : (-ds / 0.7f));
                eHBond = -0.587439f * hbRamp * (0.60f + 1.25f * lBuried[li]);
                if (d <= 3.5f) { outLigPolarSat[li] = 1; protSat = 1; }
            }
            float eElec = 0.0f;
            float ql = lCharge[li];
            if (pHasQ && fabsf(ql) > 0.05f) {
                float epsR = 4.0f * d; if (epsR < 4.0f) epsR = 4.0f;
                float c = (332.0637f * ql * pq / (epsR * d)) * dielectricScale;
                if (c < -3.5f) c = -3.5f; if (c > 3.5f) c = 3.5f;
                eElec = c;
            }
            if (d <= 4.2f && ((pPos && (lf & DRUSE_PEB_L_NEG)) || (pNeg && (lf & DRUSE_PEB_L_POS)))) {
                float sb = d <= 3.0f ? 1.0f : (4.2f - d) / 1.2f;
                if (sb > 0.0f) eElec += -1.35f * sb;
                outLigPolarSat[li] = 1; protSat = 1;
            }
            float eSpec = 0.0f;
            if (pMetal && d <= 2.9f && (lf & DRUSE_PEB_L_NOS)) {
                float mf = 1.0f - fabsf(d - 2.15f) / 0.85f;
                if (mf > 0.0f) eSpec += -2.40f * mf;
                outLigPolarSat[li] = 1; protSat = 1;
            } else if (pON && d <= 3.6f && (lf & (DRUSE_PEB_L_CL | DRUSE_PEB_L_BR | DRUSE_PEB_L_I))) {
                float xf = (3.6f - d) / 0.8f;
                if (xf > 0.0f) {
                    float w = (lf & DRUSE_PEB_L_I) ? -0.95f : ((lf & DRUSE_PEB_L_BR) ? -0.65f : -0.35f);
                    eSpec += w * xf;
                }
            } else if (pArom && (lf & DRUSE_PEB_L_C) && d <= 4.3f) {
                float af = (4.3f - d) / 1.3f;
                if (af > 0.0f) eSpec += -0.045f * af;
            }

            rSteric += eSteric; rHydro += eHydro; rHBond += eHBond; rElec += eElec; rSpec += eSpec;
            outLigSteric[li] += eSteric; outLigHydro[li] += eHydro; outLigPolar[li] += (eHBond + eElec + eSpec);
        }

        outResSteric[rIdx]      += rSteric;
        outResHydro[rIdx]       += rHydro;
        outResHBond[rIdx]       += rHBond;
        outResElec[rIdx]        += rElec;
        outResSpecial[rIdx]     += rSpec;
        outResClosestDist[rIdx]  = rClosest;
        outResTouched[rIdx]      = rTouched;
        outProtPolarSat[pk]      = protSat;
    }
}

// ============================================================================
// 5. 4-wide NEON BUPA 46-Ray Burial Check
// ============================================================================

void druse_neon_bupa_burial(
    float ax, float ay, float az, float aRad, int32_t skipProtIdx,
    const float * __restrict px, const float * __restrict py, const float * __restrict pz, const float * __restrict pRad, size_t nProt,
    const float * __restrict lx, const float * __restrict ly, const float * __restrict lz, const float * __restrict lRad, size_t nLig,
    const float * __restrict dirX, const float * __restrict dirY, const float * __restrict dirZ, size_t nDirs,
    float probeRadius,
    int32_t * __restrict outFreeExposed,
    int32_t * __restrict outComplexExposed
) {
    float *pExt2 = (float *)malloc((nProt > 0 ? nProt : 1) * sizeof(float));
    float *lExt2 = (float *)malloc((nLig > 0 ? nLig : 1) * sizeof(float));
    if (!pExt2 || !lExt2) { free(pExt2); free(lExt2); return; }
    for (size_t k = 0; k < nProt; ++k) { float r = pRad[k] + probeRadius; pExt2[k] = r * r; }
    for (size_t j = 0; j < nLig;  ++j) { float r = lRad[j] + probeRadius; lExt2[j] = r * r; }

    const float rSurf = aRad + probeRadius;
    int32_t freeExp = 0, compExp = 0;

    for (size_t d = 0; d < nDirs; ++d) {
        float sx = ax + dirX[d] * rSurf;
        float sy = ay + dirY[d] * rSurf;
        float sz = az + dirZ[d] * rSurf;
        float32x4_t vsx = vdupq_n_f32(sx), vsy = vdupq_n_f32(sy), vsz = vdupq_n_f32(sz);

        int pOcc = 0;
        size_t k = 0;
        for (; k + 4 <= nProt; k += 4) {
            float32x4_t dx = vsubq_f32(vsx, vld1q_f32(px + k));
            float32x4_t dy = vsubq_f32(vsy, vld1q_f32(py + k));
            float32x4_t dz = vsubq_f32(vsz, vld1q_f32(pz + k));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            uint32x4_t occ = vcltq_f32(d2, vld1q_f32(pExt2 + k));
            if (skipProtIdx >= (int32_t)k && skipProtIdx < (int32_t)(k + 4)) {
                uint32_t m[4]; vst1q_u32(m, occ);
                m[skipProtIdx - (int32_t)k] = 0;
                if (m[0] | m[1] | m[2] | m[3]) { pOcc = 1; break; }
            } else if (vmaxvq_u32(occ) != 0) {
                pOcc = 1; break;
            }
        }
        if (!pOcc) {
            for (; k < nProt; ++k) {
                if ((int32_t)k == skipProtIdx) continue;
                float dx = sx - px[k], dy = sy - py[k], dz = sz - pz[k];
                if (dx*dx + dy*dy + dz*dz < pExt2[k]) { pOcc = 1; break; }
            }
        }
        if (pOcc) continue;
        freeExp++;

        int lOcc = 0;
        size_t j = 0;
        for (; j + 4 <= nLig; j += 4) {
            float32x4_t dx = vsubq_f32(vsx, vld1q_f32(lx + j));
            float32x4_t dy = vsubq_f32(vsy, vld1q_f32(ly + j));
            float32x4_t dz = vsubq_f32(vsz, vld1q_f32(lz + j));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            if (vmaxvq_u32(vcltq_f32(d2, vld1q_f32(lExt2 + j))) != 0) { lOcc = 1; break; }
        }
        if (!lOcc) {
            for (; j < nLig; ++j) {
                float dx = sx - lx[j], dy = sy - ly[j], dz = sz - lz[j];
                if (dx*dx + dy*dy + dz*dz < lExt2[j]) { lOcc = 1; break; }
            }
        }
        if (!lOcc) compExp++;
    }

    *outFreeExposed = freeExp;
    *outComplexExposed = compExp;
    free(pExt2);
    free(lExt2);
}

// ============================================================================
// 6. 4-wide NEON Batch PoseBusters Clash Check
// ============================================================================

void druse_neon_validate_clash_batch(
    const float * __restrict px, const float * __restrict py, const float * __restrict pz, size_t nProt,
    const float * __restrict posesXYZ, size_t nPoses, size_t nLig,
    const float * __restrict ligVdw,
    const int32_t * __restrict nbPairA, const int32_t * __restrict nbPairB, size_t nPairs,
    float * __restrict outMinProtDist,
    float * __restrict outMinIntDist,
    uint8_t * __restrict outIntClashOK
) {
    if (nPoses == 0 || nLig == 0) return;

    // 1. Compute union AABB across all poses + 5.0 Å margin and cull protein once
    float uMinX = 1e30f, uMinY = 1e30f, uMinZ = 1e30f;
    float uMaxX = -1e30f, uMaxY = -1e30f, uMaxZ = -1e30f;
    size_t totalPts = nPoses * nLig;
    for (size_t i = 0; i < totalPts; ++i) {
        float x = posesXYZ[3*i], y = posesXYZ[3*i+1], z = posesXYZ[3*i+2];
        if (x < uMinX) uMinX = x; if (x > uMaxX) uMaxX = x;
        if (y < uMinY) uMinY = y; if (y > uMaxY) uMaxY = y;
        if (z < uMinZ) uMinZ = z; if (z > uMaxZ) uMaxZ = z;
    }
    uMinX -= 5.0f; uMinY -= 5.0f; uMinZ -= 5.0f;
    uMaxX += 5.0f; uMaxY += 5.0f; uMaxZ += 5.0f;

    float *cpx = (float *)malloc((nProt > 0 ? nProt : 1) * 3 * sizeof(float));
    float *pairThresh2 = (float *)malloc((nPairs > 0 ? nPairs : 1) * sizeof(float));
    if (!cpx || !pairThresh2) { free(cpx); free(pairThresh2); return; }
    float *cpy = cpx + nProt;
    float *cpz = cpx + 2 * nProt;

    size_t nCulled = 0;
    for (size_t k = 0; k < nProt; ++k) {
        float x = px[k], y = py[k], z = pz[k];
        if (x >= uMinX && x <= uMaxX && y >= uMinY && y <= uMaxY && z >= uMinZ && z <= uMaxZ) {
            cpx[nCulled] = x; cpy[nCulled] = y; cpz[nCulled] = z;
            nCulled++;
        }
    }

    for (size_t p = 0; p < nPairs; ++p) {
        float th = 0.7f * (ligVdw[nbPairA[p]] + ligVdw[nbPairB[p]]);
        pairThresh2[p] = th * th;
    }

    // 2. Evaluate each pose
    for (size_t pose = 0; pose < nPoses; ++pose) {
        const float *pts = posesXYZ + pose * nLig * 3;

        // Per-pose AABB for exact equivalence with per-pose 5 Å cull
        float loX = pts[0], loY = pts[1], loZ = pts[2];
        float hiX = loX, hiY = loY, hiZ = loZ;
        for (size_t i = 1; i < nLig; ++i) {
            float x = pts[3*i], y = pts[3*i+1], z = pts[3*i+2];
            if (x < loX) loX = x; if (x > hiX) hiX = x;
            if (y < loY) loY = y; if (y > hiY) hiY = y;
            if (z < loZ) loZ = z; if (z > hiZ) hiZ = z;
        }
        loX -= 5.0f; loY -= 5.0f; loZ -= 5.0f;
        hiX += 5.0f; hiY += 5.0f; hiZ += 5.0f;

        // Internal clash (4 pairs at a time)
        float minInt2 = 1e30f;
        uint8_t intOK = 1;
        size_t pi = 0;
        float32x4_t vMinInt2 = vdupq_n_f32(1e30f);
        uint32x4_t vFail = vdupq_n_u32(0);
        for (; pi + 4 <= nPairs; pi += 4) {
            float dxa[4], dya[4], dza[4];
            for (int lane = 0; lane < 4; ++lane) {
                int32_t a = nbPairA[pi + (size_t)lane], b = nbPairB[pi + (size_t)lane];
                dxa[lane] = pts[3*a]   - pts[3*b];
                dya[lane] = pts[3*a+1] - pts[3*b+1];
                dza[lane] = pts[3*a+2] - pts[3*b+2];
            }
            float32x4_t dx = vld1q_f32(dxa), dy = vld1q_f32(dya), dz = vld1q_f32(dza);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            vMinInt2 = vminq_f32(vMinInt2, d2);
            vFail = vorrq_u32(vFail, vcltq_f32(d2, vld1q_f32(pairThresh2 + pi)));
        }
        minInt2 = vminvq_f32(vMinInt2);
        if (vmaxvq_u32(vFail) != 0) intOK = 0;
        for (; pi < nPairs; ++pi) {
            int32_t a = nbPairA[pi], b = nbPairB[pi];
            float dx = pts[3*a] - pts[3*b], dy = pts[3*a+1] - pts[3*b+1], dz = pts[3*a+2] - pts[3*b+2];
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < minInt2) minInt2 = d2;
            if (d2 < pairThresh2[pi]) intOK = 0;
        }
        outMinIntDist[pose] = (nPairs > 0) ? sqrtf(minInt2) : 3.4028235e38f;
        outIntClashOK[pose] = intOK;

        // Protein clash (4 culled protein atoms at a time, zero inner sqrt)
        float32x4_t vMinProt2 = vdupq_n_f32(1e30f);
        const float32x4_t vLoX = vdupq_n_f32(loX), vHiX = vdupq_n_f32(hiX);
        const float32x4_t vLoY = vdupq_n_f32(loY), vHiY = vdupq_n_f32(hiY);
        const float32x4_t vLoZ = vdupq_n_f32(loZ), vHiZ = vdupq_n_f32(hiZ);
        const float32x4_t vBig = vdupq_n_f32(1e30f);

        size_t k = 0;
        for (; k + 4 <= nCulled; k += 4) {
            float32x4_t vx = vld1q_f32(cpx + k);
            float32x4_t vy = vld1q_f32(cpy + k);
            float32x4_t vz = vld1q_f32(cpz + k);
            uint32x4_t inBox = vandq_u32(
                vandq_u32(vcgeq_f32(vx, vLoX), vcleq_f32(vx, vHiX)),
                vandq_u32(vandq_u32(vcgeq_f32(vy, vLoY), vcleq_f32(vy, vHiY)),
                          vandq_u32(vcgeq_f32(vz, vLoZ), vcleq_f32(vz, vHiZ)))
            );
            if (vmaxvq_u32(inBox) == 0) continue;
            for (size_t li = 0; li < nLig; ++li) {
                float32x4_t dx = vsubq_f32(vx, vdupq_n_f32(pts[3*li]));
                float32x4_t dy = vsubq_f32(vy, vdupq_n_f32(pts[3*li+1]));
                float32x4_t dz = vsubq_f32(vz, vdupq_n_f32(pts[3*li+2]));
                float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                d2 = vbslq_f32(inBox, d2, vBig);
                vMinProt2 = vminq_f32(vMinProt2, d2);
            }
        }
        float minProt2 = vminvq_f32(vMinProt2);
        for (; k < nCulled; ++k) {
            float x = cpx[k], y = cpy[k], z = cpz[k];
            if (x < loX || x > hiX || y < loY || y > hiY || z < loZ || z > hiZ) continue;
            for (size_t li = 0; li < nLig; ++li) {
                float dx = x - pts[3*li], dy = y - pts[3*li+1], dz = z - pts[3*li+2];
                float d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < minProt2) minProt2 = d2;
            }
        }
        outMinProtDist[pose] = (minProt2 < 1e29f) ? sqrtf(minProt2) : 3.4028235e38f;
    }

    free(cpx);
    free(pairThresh2);
}
