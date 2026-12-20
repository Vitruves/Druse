// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_neon.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 1. FASPR Goldstein DEE & Split DEE (ARM64 NEON with alive-rotamer compaction)
// ============================================================================

// Helper: compute min_{t in alive} (rowS[t] - rowR[t]) over dense alive column indices
static inline float neon_min_diff_indexed(
    const float * __restrict rowS,
    const float * __restrict rowR,
    const int32_t * __restrict aliveIdx,
    int32_t nAlive
) {
    if (nAlive == 0) return 1e8f;
    float32x4_t vMin = vdupq_n_f32(1e8f);
    int32_t k = 0;
    for (; k + 4 <= nAlive; k += 4) {
        int32_t t0 = aliveIdx[k], t1 = aliveIdx[k+1], t2 = aliveIdx[k+2], t3 = aliveIdx[k+3];
        float sa[4] = { rowS[t0], rowS[t1], rowS[t2], rowS[t3] };
        float ra[4] = { rowR[t0], rowR[t1], rowR[t2], rowR[t3] };
        vMin = vminq_f32(vMin, vsubq_f32(vld1q_f32(sa), vld1q_f32(ra)));
    }
    float best = vminvq_f32(vMin);
    for (; k < nAlive; ++k) {
        int32_t t = aliveIdx[k];
        float d = rowS[t] - rowR[t];
        if (d < best) best = d;
    }
    return best;
}

// Fast path when ALL rotamers of neighbor site j are alive (contiguous 4-wide NEON)
static inline float neon_min_diff_contig(
    const float * __restrict rowS,
    const float * __restrict rowR,
    int32_t nCols
) {
    if (nCols == 0) return 1e8f;
    float32x4_t vMin = vdupq_n_f32(1e8f);
    int32_t t = 0;
    for (; t + 4 <= nCols; t += 4) {
        vMin = vminq_f32(vMin, vsubq_f32(vld1q_f32(rowS + t), vld1q_f32(rowR + t)));
    }
    float best = vminvq_f32(vMin);
    for (; t < nCols; ++t) {
        float d = rowS[t] - rowR[t];
        if (d < best) best = d;
    }
    return best;
}

int32_t druse_neon_faspr_dee_goldstein(
    size_t nSites,
    const int32_t * __restrict nrots,
    const int32_t * __restrict selfOffsets,
    float * __restrict selfData,
    const int32_t * __restrict nbOffsets,
    const int32_t * __restrict nbSite,
    const int64_t * __restrict pairOffsets,
    const float * __restrict pairData,
    float deadEnergy,
    float deadMark,
    float deeThreshold
) {
    if (nSites == 0) return 0;

    // Build alive rotamer lists per site (updated in place when rotamers are eliminated)
    int32_t totalRots = selfOffsets[nSites];
    int32_t *aliveLists = (int32_t *)malloc((size_t)(totalRots > 0 ? totalRots : 1) * sizeof(int32_t));
    int32_t *aliveCount = (int32_t *)malloc(nSites * sizeof(int32_t));
    if (!aliveLists || !aliveCount) { free(aliveLists); free(aliveCount); return 0; }

    for (size_t i = 0; i < nSites; ++i) {
        int32_t off = selfOffsets[i];
        int32_t nr = nrots[i];
        int32_t cnt = 0;
        for (int32_t r = 0; r < nr; ++r) {
            if (selfData[off + r] <= deadEnergy) aliveLists[off + cnt++] = r;
        }
        aliveCount[i] = cnt;
    }

    int32_t elimination = 0;

    for (size_t i = 0; i < nSites; ++i) {
        int32_t offI = selfOffsets[i];
        float *selfI = selfData + offI;
        int32_t eStart = nbOffsets[i], eEnd = nbOffsets[i + 1];
        int32_t nrI = nrots[i];

        for (int32_t s = 0; s < nrI; ++s) {
            if (selfI[s] > deadEnergy) continue;
            float eSelfS = selfI[s];

            for (int32_t r = 0; r < nrI; ++r) {
                if (r == s || selfI[r] > deadEnergy) continue;
                float ex = eSelfS - selfI[r];

                for (int32_t e = eStart; e < eEnd; ++e) {
                    int32_t jp = nbSite[e];
                    int32_t nrJ = nrots[jp];
                    const float *pairIJ = pairData + pairOffsets[e];
                    const float *rowS = pairIJ + (size_t)s * (size_t)nrJ;
                    const float *rowR = pairIJ + (size_t)r * (size_t)nrJ;

                    int32_t nAliveJ = aliveCount[jp];
                    if (nAliveJ == nrJ) {
                        ex += neon_min_diff_contig(rowS, rowR, nrJ);
                    } else {
                        ex += neon_min_diff_indexed(rowS, rowR, aliveLists + selfOffsets[jp], nAliveJ);
                    }
                }

                if (ex > deeThreshold) {
                    selfI[s] = deadMark;
                    elimination++;
                    // Refresh alive list for site i so subsequent neighbor sites see it dead immediately
                    int32_t cnt = 0;
                    for (int32_t k = 0; k < nrI; ++k) {
                        if (selfI[k] <= deadEnergy) aliveLists[offI + cnt++] = k;
                    }
                    aliveCount[i] = cnt;
                    break;
                }
            }
        }
    }

    free(aliveLists);
    free(aliveCount);
    return elimination;
}

int32_t druse_neon_faspr_dee_split(
    size_t nSites,
    const int32_t * __restrict nrots,
    const int32_t * __restrict selfOffsets,
    float * __restrict selfData,
    const int32_t * __restrict nbOffsets,
    const int32_t * __restrict nbSite,
    const int64_t * __restrict pairOffsets,
    const float * __restrict pairData,
    float deadEnergy,
    float deadMark,
    float deeThreshold
) {
    if (nSites == 0) return 0;

    int32_t totalRots = selfOffsets[nSites];
    int32_t maxRots = 1, maxDeg = 1;
    for (size_t i = 0; i < nSites; ++i) {
        if (nrots[i] > maxRots) maxRots = nrots[i];
        int32_t deg = nbOffsets[i + 1] - nbOffsets[i];
        if (deg > maxDeg) maxDeg = deg;
    }

    int32_t *aliveLists = (int32_t *)malloc((size_t)(totalRots > 0 ? totalRots : 1) * sizeof(int32_t));
    int32_t *aliveCount = (int32_t *)malloc(nSites * sizeof(int32_t));
    float *storeYjr = (float *)malloc((size_t)maxRots * (size_t)maxDeg * sizeof(float));
    float *sumYjr   = (float *)malloc((size_t)maxRots * sizeof(float));
    uint32_t *elim  = (uint32_t *)malloc((size_t)(maxRots + 4) * sizeof(uint32_t));
    if (!aliveLists || !aliveCount || !storeYjr || !sumYjr || !elim) {
        free(aliveLists); free(aliveCount); free(storeYjr); free(sumYjr); free(elim);
        return 0;
    }

    for (size_t i = 0; i < nSites; ++i) {
        int32_t off = selfOffsets[i];
        int32_t nr = nrots[i];
        int32_t cnt = 0;
        for (int32_t r = 0; r < nr; ++r) {
            if (selfData[off + r] <= deadEnergy) aliveLists[off + cnt++] = r;
        }
        aliveCount[i] = cnt;
    }

    int32_t elimination = 0;
    const float32x4_t vThresh = vdupq_n_f32(deeThreshold);

    for (size_t i = 0; i < nSites; ++i) {
        int32_t offI = selfOffsets[i];
        float *selfI = selfData + offI;
        int32_t eStart = nbOffsets[i], eEnd = nbOffsets[i + 1];
        int32_t deg = eEnd - eStart;
        if (deg == 0) continue;
        int32_t nrI = nrots[i];

        for (int32_t s = 0; s < nrI; ++s) {
            if (selfI[s] > deadEnergy) continue;
            float eSelfS = selfI[s];

            // Precompute storeYjr[r * deg + n] and sumYjr[r] = sum_n storeYjr[r, n]
            for (int32_t r = 0; r < nrI; ++r) {
                if (r == s || selfI[r] > deadEnergy) continue;
                float totalY = 0.0f;
                float *yRow = storeYjr + (size_t)r * (size_t)deg;
                for (int32_t n = 0; n < deg; ++n) {
                    int32_t e = eStart + n;
                    int32_t jp = nbSite[e];
                    int32_t nrJ = nrots[jp];
                    const float *pairIJ = pairData + pairOffsets[e];
                    const float *rowS = pairIJ + (size_t)s * (size_t)nrJ;
                    const float *rowR = pairIJ + (size_t)r * (size_t)nrJ;
                    int32_t nAliveJ = aliveCount[jp];
                    float ey = (nAliveJ == nrJ)
                        ? neon_min_diff_contig(rowS, rowR, nrJ)
                        : neon_min_diff_indexed(rowS, rowR, aliveLists + selfOffsets[jp], nAliveJ);
                    yRow[n] = ey;
                    totalY += ey;
                }
                sumYjr[r] = totalY;
            }

            // Try splitting on each neighbor k
            for (int32_t kn = 0; kn < deg; ++kn) {
                int32_t eK = eStart + kn;
                int32_t kp = nbSite[eK];
                int32_t nrK = nrots[kp];
                const float *pairIK = pairData + pairOffsets[eK];
                const float *rowKS = pairIK + (size_t)s * (size_t)nrK;
                const float *selfK = selfData + selfOffsets[kp];

                // Dead rotamers of neighbor kp cannot appear in any valid solution,
                // so pre-mark them as vacuously eliminated (1u) and require every
                // alive rotamer of kp to be covered by at least one competitor r.
                if (aliveCount[kp] <= 0) continue;
                for (int32_t v = 0; v < nrK; ++v) {
                    elim[v] = (selfK[v] > deadEnergy) ? 1u : 0u;
                }

                for (int32_t r = 0; r < nrI; ++r) {
                    if (r == s || selfI[r] > deadEnergy) continue;
                    // ex = (selfI[s] - selfI[r]) + sum_{n != kn} storeYjr[r, n]
                    // Compute direct sum to preserve exact FP rounding parity
                    float ex = eSelfS - selfI[r];
                    const float *yRow = storeYjr + (size_t)r * (size_t)deg;
                    for (int32_t n = 0; n < deg; ++n) {
                        if (n != kn) ex += yRow[n];
                    }
                    const float *rowKR = pairIK + (size_t)r * (size_t)nrK;
                    float32x4_t vEx = vdupq_n_f32(ex);

                    int32_t v = 0;
                    for (; v + 4 <= nrK; v += 4) {
                        float32x4_t val = vaddq_f32(vEx, vsubq_f32(vld1q_f32(rowKS + v), vld1q_f32(rowKR + v)));
                        uint32x4_t hit = vcgtq_f32(val, vThresh);
                        vst1q_u32(elim + v, vorrq_u32(vld1q_u32(elim + v), hit));
                    }
                    for (; v < nrK; ++v) {
                        if (selfK[v] <= deadEnergy && (ex + rowKS[v] - rowKR[v] > deeThreshold)) {
                            elim[v] = 1u;
                        }
                    }
                }

                // Check if all v in 0..<nrK are eliminated
                int allElim = 1;
                int32_t v = 0;
                uint32x4_t vAnd = vdupq_n_u32(0xFFFFFFFFu);
                for (; v + 4 <= nrK; v += 4) {
                    uint32x4_t nz = vtstq_u32(vld1q_u32(elim + v), vdupq_n_u32(0xFFFFFFFFu));
                    vAnd = vandq_u32(vAnd, nz);
                }
                if (vminvq_u32(vAnd) == 0) allElim = 0;
                for (; allElim && v < nrK; ++v) {
                    if (elim[v] == 0) allElim = 0;
                }

                if (allElim) {
                    selfI[s] = deadMark;
                    elimination++;
                    int32_t cnt = 0;
                    for (int32_t k = 0; k < nrI; ++k) {
                        if (selfI[k] <= deadEnergy) aliveLists[offI + cnt++] = k;
                    }
                    aliveCount[i] = cnt;
                    break;
                }
            }
        }
    }

    free(aliveLists);
    free(aliveCount);
    free(storeYjr);
    free(sumYjr);
    free(elim);
    return elimination;
}

// ============================================================================
// 2. FASPR Graph Edge Decomposition (ARM64 NEON)
// ============================================================================

int32_t druse_neon_faspr_edge_decomp(
    const float * __restrict pairMat,
    int32_t nM,
    int32_t nN,
    const float * __restrict selfK,
    const float * __restrict selfL,
    float deadEnergy,
    float threshold,
    float * __restrict outAk,
    float * __restrict outBl
) {
    int32_t *aliveM = (int32_t *)malloc((size_t)(nM > 0 ? nM : 1) * sizeof(int32_t));
    int32_t *aliveN = (int32_t *)malloc((size_t)(nN > 0 ? nN : 1) * sizeof(int32_t));
    if (!aliveM || !aliveN) { free(aliveM); free(aliveN); return 0; }

    int32_t cntM = 0, cntN = 0;
    for (int32_t m = 0; m < nM; ++m) if (selfK[m] <= deadEnergy) aliveM[cntM++] = m;
    for (int32_t n = 0; n < nN; ++n) if (selfL[n] <= deadEnergy) aliveN[cntN++] = n;
    if (cntM == 0 || cntN == 0) { free(aliveM); free(aliveN); return 0; }

    // Pack alive submatrix into contiguous [cntM x padN] for pure 4-wide NEON
    int32_t padN = (cntN + 3) & ~3;
    float *sub = (float *)calloc((size_t)cntM * (size_t)padN, sizeof(float));
    float *rowMean = (float *)malloc((size_t)cntM * sizeof(float));
    float *colMean = (float *)calloc((size_t)padN, sizeof(float));
    if (!sub || !rowMean || !colMean) {
        free(aliveM); free(aliveN); free(sub); free(rowMean); free(colMean);
        return 0;
    }

    float totalSum = 0.0f;
    for (int32_t im = 0; im < cntM; ++im) {
        const float *src = pairMat + (size_t)aliveM[im] * (size_t)nN;
        float *dst = sub + (size_t)im * (size_t)padN;
        for (int32_t in = 0; in < cntN; ++in) dst[in] = src[aliveN[in]];

        // Sum row & accumulate col sums with NEON
        float32x4_t vRow = vdupq_n_f32(0.0f);
        for (int32_t j = 0; j < padN; j += 4) {
            float32x4_t v = vld1q_f32(dst + j);
            vRow = vaddq_f32(vRow, v);
            vst1q_f32(colMean + j, vaddq_f32(vld1q_f32(colMean + j), v));
        }
        float rs = vaddvq_f32(vRow);
        rowMean[im] = rs;
        totalSum += rs;
    }

    float abar = totalSum / (2.0f * (float)cntM * (float)cntN);
    float invCntN = 1.0f / (float)cntN;
    float invCntM = 1.0f / (float)cntM;

    for (int32_t im = 0; im < cntM; ++im) rowMean[im] = rowMean[im] * invCntN - abar;
    for (int32_t in = 0; in < cntN; ++in) colMean[in] = colMean[in] * invCntM - abar;

    // Max deviation in 4-wide NEON
    float32x4_t vMaxDev = vdupq_n_f32(-1e8f);
    float maxDev = -1e8f;
    int32_t fullVecN = cntN & ~3;

    for (int32_t im = 0; im < cntM; ++im) {
        const float *row = sub + (size_t)im * (size_t)padN;
        float ak = rowMean[im];
        float32x4_t vAk = vdupq_n_f32(ak);
        int32_t j = 0;
        for (; j < fullVecN; j += 4) {
            float32x4_t dev = vabsq_f32(vsubq_f32(vsubq_f32(vld1q_f32(row + j), vAk), vld1q_f32(colMean + j)));
            vMaxDev = vmaxq_f32(vMaxDev, dev);
        }
        for (; j < cntN; ++j) {
            float d = fabsf(row[j] - ak - colMean[j]);
            if (d > maxDev) maxDev = d;
        }
    }
    float vmax = vmaxvq_f32(vMaxDev);
    if (vmax > maxDev) maxDev = vmax;

    int32_t decomposed = 0;
    if (maxDev <= threshold) {
        decomposed = 1;
        for (int32_t m = 0; m < nM; ++m) outAk[m] = 0.0f;
        for (int32_t n = 0; n < nN; ++n) outBl[n] = 0.0f;
        for (int32_t im = 0; im < cntM; ++im) outAk[aliveM[im]] = rowMean[im];
        for (int32_t in = 0; in < cntN; ++in) outBl[aliveN[in]] = colMean[in];
    }

    free(aliveM); free(aliveN); free(sub); free(rowMean); free(colMean);
    return decomposed;
}

// ============================================================================
// 3. FASPR CHARMM19 LJ 6-12 VDW with H-bond / S-S Overrides (4-wide NEON)
// ============================================================================

static inline int faspr_has_override(int t) {
    return (t >= 9 && t <= 17 && t != 12);
}

// Returns 0 = none, 1 = H-bond override (2.6..3.2 -> 2.8), 2 = S-S override (1.73..2.53 -> 2.03)
static inline int faspr_override_kind(int ta, int tb) {
    int i1 = ta < tb ? ta : tb;
    int i2 = ta < tb ? tb : ta;
    if ((i1 == 9 || i1 == 10) && (i2 == 11 || (i2 >= 13 && i2 <= 16))) return 1;
    if (i1 == 11 && i2 == 16) return 1;
    if ((i1 >= 13 && i1 <= 16) && i2 == 16) return 1;
    if (i1 == 17 && i2 == 17) return 2;
    return 0;
}

float druse_neon_faspr_vdw_pair_sum(
    const float * __restrict ax, const float * __restrict ay, const float * __restrict az,
    const float * __restrict aRad, const float * __restrict aDep, const int32_t * __restrict aType, size_t nA,
    const float * __restrict bx, const float * __restrict by, const float * __restrict bz,
    const float * __restrict bRad, const float * __restrict bDep, const int32_t * __restrict bType, size_t nB,
    int32_t onlyOverrideA
) {
    if (nA == 0 || nB == 0) return 0.0f;

    const float32x4_t vMaxCut  = vdupq_n_f32(1.90f);
    const float32x4_t vMinCut  = vdupq_n_f32(0.015f);
    const float32x4_t vOne     = vdupq_n_f32(1.0f);
    const float32x4_t vZero    = vdupq_n_f32(0.0f);
    const float32x4_t vFour    = vdupq_n_f32(4.0f);
    const float32x4_t vRepCut  = vdupq_n_f32(10.0f);
    const float32x4_t vLinSlope = vdupq_n_f32(10.0f / (0.015f - 1.0f));
    const float32x4_t vHBLo    = vdupq_n_f32(2.6f);
    const float32x4_t vHBHi    = vdupq_n_f32(3.2f);
    const float32x4_t vHBOpt   = vdupq_n_f32(2.8f);
    const float32x4_t vSSLo    = vdupq_n_f32(1.73f);
    const float32x4_t vSSHi    = vdupq_n_f32(2.53f);
    const float32x4_t vSSOpt   = vdupq_n_f32(2.03f);
    // Max possible combined radius in FASPR is ~4.5 Å, 1.9 * 4.5 = 8.55 Å -> d2 <= 74.0
    const float32x4_t vQuickCut2 = vdupq_n_f32(74.0f);

    float totalE = 0.0f;

    for (size_t i = 0; i < nA; ++i) {
        int ta = aType[i];
        int aCanOvr = faspr_has_override(ta);
        if (onlyOverrideA && !aCanOvr) continue;

        float32x4_t vax = vdupq_n_f32(ax[i]);
        float32x4_t vay = vdupq_n_f32(ay[i]);
        float32x4_t vaz = vdupq_n_f32(az[i]);
        float32x4_t var = vdupq_n_f32(aRad[i]);
        float32x4_t vad = vdupq_n_f32(aDep[i]);

        float32x4_t vAcc = vdupq_n_f32(0.0f);
        size_t j = 0;
        for (; j + 4 <= nB; j += 4) {
            float32x4_t dx = vsubq_f32(vax, vld1q_f32(bx + j));
            float32x4_t dy = vsubq_f32(vay, vld1q_f32(by + j));
            float32x4_t dz = vsubq_f32(vaz, vld1q_f32(bz + j));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);

            if (vmaxvq_u32(vcleq_f32(d2, vQuickCut2)) == 0) continue;

            float32x4_t dist = vsqrtq_f32(d2);
            float32x4_t rij = vaddq_f32(var, vld1q_f32(bRad + j));

            if (aCanOvr) {
                int k0 = faspr_override_kind(ta, bType[j]);
                int k1 = faspr_override_kind(ta, bType[j+1]);
                int k2 = faspr_override_kind(ta, bType[j+2]);
                int k3 = faspr_override_kind(ta, bType[j+3]);
                if (k0 | k1 | k2 | k3) {
                    uint32_t hbM[4] = { k0==1 ? ~0u : 0u, k1==1 ? ~0u : 0u, k2==1 ? ~0u : 0u, k3==1 ? ~0u : 0u };
                    uint32_t ssM[4] = { k0==2 ? ~0u : 0u, k1==2 ? ~0u : 0u, k2==2 ? ~0u : 0u, k3==2 ? ~0u : 0u };
                    uint32x4_t isHB = vandq_u32(vld1q_u32(hbM), vandq_u32(vcgtq_f32(dist, vHBLo), vcltq_f32(dist, vHBHi)));
                    uint32x4_t isSS = vandq_u32(vld1q_u32(ssM), vandq_u32(vcgtq_f32(dist, vSSLo), vcltq_f32(dist, vSSHi)));
                    rij = vbslq_f32(isHB, vHBOpt, rij);
                    rij = vbslq_f32(isSS, vSSOpt, rij);
                }
            }

            float32x4_t dstar = vdivq_f32(dist, rij);
            uint32x4_t inRange = vcleq_f32(dstar, vMaxCut);
            if (vmaxvq_u32(inRange) == 0) continue;

            float32x4_t eps = vsqrtq_f32(vmulq_f32(vad, vld1q_f32(bDep + j)));

            // LJ 6-12 branch (dstar > 1.0)
            float32x4_t inv = vdivq_f32(vOne, vmaxq_f32(dstar, vMinCut));
            float32x4_t inv2 = vmulq_f32(inv, inv);
            float32x4_t inv6 = vmulq_f32(vmulq_f32(inv2, inv2), inv2);
            float32x4_t eLJ = vmulq_f32(vmulq_f32(vFour, eps), vsubq_f32(vmulq_f32(inv6, inv6), inv6));

            // Linear ramp branch (dstarMinCut < dstar <= 1.0)
            float32x4_t eLin = vmulq_f32(vsubq_f32(dstar, vOne), vLinSlope);

            // Select: dstar > 1.0 ? eLJ : (dstar > 0.015 ? eLin : 10.0)
            float32x4_t eRep = vbslq_f32(vcgtq_f32(dstar, vMinCut), eLin, vRepCut);
            float32x4_t e = vbslq_f32(vcgtq_f32(dstar, vOne), eLJ, eRep);
            vAcc = vaddq_f32(vAcc, vbslq_f32(inRange, e, vZero));
        }

        totalE += vaddvq_f32(vAcc);
        for (; j < nB; ++j) {
            float dx = ax[i] - bx[j], dy = ay[i] - by[j], dz = az[i] - bz[j];
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 > 74.0f) continue;
            float dist = sqrtf(d2);
            float rij = aRad[i] + bRad[j];
            if (aCanOvr) {
                int kind = faspr_override_kind(ta, bType[j]);
                if (kind == 1 && dist > 2.6f && dist < 3.2f) rij = 2.8f;
                else if (kind == 2 && dist > 1.73f && dist < 2.53f) rij = 2.03f;
            }
            float dstar = dist / rij;
            if (dstar > 1.90f) continue;
            if (dstar > 1.0f) {
                float inv = 1.0f / dstar;
                float inv2 = inv * inv;
                float inv6 = inv2 * inv2 * inv2;
                float eps = sqrtf(aDep[i] * bDep[j]);
                totalE += 4.0f * eps * (inv6 * inv6 - inv6);
            } else if (dstar > 0.015f) {
                totalE += 10.0f * (dstar - 1.0f) / (0.015f - 1.0f);
            } else {
                totalE += 10.0f;
            }
        }
    }

    return totalE;
}
