// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_neon.h"
#include "druse_neon_math.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 1. HBondNetworkOptimizer Pairwise Interaction Score (4-wide NEON)
// ============================================================================

#define HB_DONOR    1u
#define HB_ACCEPTOR 2u
#define HB_HYDROGEN 4u
#define HB_CHARGED  8u

float druse_neon_hbond_pairwise_score(
    const float * __restrict ax, const float * __restrict ay, const float * __restrict az,
    const float * __restrict aRad, const uint32_t * __restrict aFlags, const float * __restrict aCharge, size_t nA,
    const float * __restrict bx, const float * __restrict by, const float * __restrict bz,
    const float * __restrict bRad, const uint32_t * __restrict bFlags, const float * __restrict bCharge, size_t nB
) {
    if (nA == 0 || nB == 0) return 0.0f;

    const float32x4_t vOne      = vdupq_n_f32(1.0f);
    const float32x4_t vZero     = vdupq_n_f32(0.0f);
    const float32x4_t vInvScale = vdupq_n_f32(4.0f);   // 1.0 / 0.25
    const float32x4_t vHalfBump = vdupq_n_f32(5.0f);   // bumpWeight(10) * 0.5
    const float32x4_t vHalfHB   = vdupq_n_f32(-2.0f);  // hbondWeight(4) * (-0.5)
    const float32x4_t vMinReg   = vdupq_n_f32(0.6f);
    const float32x4_t vMinChg   = vdupq_n_f32(0.8f);
    const uint32x4_t  vDonorBit = vdupq_n_u32(HB_DONOR);
    const uint32x4_t  vAccBit   = vdupq_n_u32(HB_ACCEPTOR);
    const uint32x4_t  vChgBit   = vdupq_n_u32(HB_CHARGED);

    float32x4_t vTotal = vdupq_n_f32(0.0f);
    float scalarTail = 0.0f;

    for (size_t i = 0; i < nA; ++i) {
        const float32x4_t vax = vdupq_n_f32(ax[i]);
        const float32x4_t vay = vdupq_n_f32(ay[i]);
        const float32x4_t vaz = vdupq_n_f32(az[i]);
        const float32x4_t var = vdupq_n_f32(aRad[i]);
        const float aq = aCharge[i];
        const float32x4_t vaq = vdupq_n_f32(aq);
        const uint32_t af = aFlags[i];
        const int aDon = (af & HB_DONOR) != 0;
        const int aAcc = (af & HB_ACCEPTOR) != 0;
        const int aChg = (af & HB_CHARGED) != 0;

        size_t j = 0;
        for (; j + 4 <= nB; j += 4) {
            float32x4_t dx = vsubq_f32(vax, vld1q_f32(bx + j));
            float32x4_t dy = vsubq_f32(vay, vld1q_f32(by + j));
            float32x4_t dz = vsubq_f32(vaz, vld1q_f32(bz + j));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            float32x4_t sumR = vaddq_f32(var, vld1q_f32(bRad + j));
            float32x4_t cut = vaddq_f32(sumR, vOne);
            uint32x4_t inRange = vcleq_f32(d2, vmulq_f32(cut, cut));
            if (vmaxvq_u32(inRange) == 0) continue;

            float32x4_t d = vsqrtq_f32(d2);
            float32x4_t gap = vsubq_f32(d, sumR);
            uint32x4_t posGap = vcgtq_f32(gap, vZero);

            // Positive gap: exp(-(gap / 0.25)^2)
            float32x4_t sc = vmulq_f32(gap, vInvScale);
            float32x4_t ePos = druse_vexpq_f32(vnegq_f32(vmulq_f32(sc, sc)));

            // Negative/zero gap: check H-bond & charge flags
            uint32x4_t bf = vld1q_u32(bFlags + j);
            float32x4_t bq = vld1q_f32(bCharge + j);
            uint32x4_t bDon = vtstq_u32(bf, vDonorBit);
            uint32x4_t bAcc = vtstq_u32(bf, vAccBit);
            uint32x4_t bChg = vtstq_u32(bf, vChgBit);

            uint32x4_t daMatch = vdupq_n_u32(0);
            if (aDon) daMatch = vorrq_u32(daMatch, bAcc);
            if (aAcc) daMatch = vorrq_u32(daMatch, bDon);

            uint32x4_t sameSign = vorrq_u32(
                vandq_u32(vcgtq_f32(vaq, vZero), vcgtq_f32(bq, vZero)),
                vandq_u32(vcltq_f32(vaq, vZero), vcltq_f32(bq, vZero))
            );
            uint32x4_t isHB = vbicq_u32(daMatch, sameSign);

            uint32x4_t bothChg = aChg ? vandq_u32(bChg, vcltq_f32(vmulq_f32(vaq, bq), vZero)) : vdupq_n_u32(0);
            float32x4_t hbMin = vbslq_f32(bothChg, vMinChg, vMinReg);

            // If isaHB: gap < -hbMin ? +5.0 * (gap + hbMin) : -2.0 * gap
            // Else: +5.0 * gap  (note: -bumpWeight*(-0.5*gap) = +5.0*gap since gap <= 0!)
            float32x4_t eBump = vmulq_f32(vHalfBump, gap);
            float32x4_t eHBGood = vmulq_f32(vHalfHB, gap);
            float32x4_t eHBClash = vmulq_f32(vHalfBump, vaddq_f32(gap, hbMin));
            float32x4_t eHB = vbslq_f32(vcltq_f32(gap, vnegq_f32(hbMin)), eHBClash, eHBGood);
            float32x4_t eNeg = vbslq_f32(isHB, eHB, eBump);

            float32x4_t e = vbslq_f32(posGap, ePos, eNeg);
            vTotal = vaddq_f32(vTotal, vbslq_f32(inRange, e, vZero));
        }

        for (; j < nB; ++j) {
            float dx = ax[i]-bx[j], dy = ay[i]-by[j], dz = az[i]-bz[j];
            float d = sqrtf(dx*dx + dy*dy + dz*dz);
            float sumR = aRad[i] + bRad[j];
            if (d > sumR + 1.0f) continue;
            float gap = d - sumR;
            uint32_t bf = bFlags[j];
            float bq = bCharge[j];
            int bDon = (bf & HB_DONOR) != 0, bAcc = (bf & HB_ACCEPTOR) != 0, bChg = (bf & HB_CHARGED) != 0;
            int isHB = 0;
            if ((aDon && bAcc) || (aAcc && bDon)) {
                int sameSign = (aq > 0.0f && bq > 0.0f) || (aq < 0.0f && bq < 0.0f);
                if (!sameSign) isHB = 1;
            }
            float hbMin = (aChg && bChg && aq * bq < 0.0f) ? 0.8f : 0.6f;
            if (gap > 0.0f) {
                float sc = gap * 4.0f;
                scalarTail += expf(-sc * sc);
            } else if (isHB) {
                if (gap < -hbMin) scalarTail -= 10.0f * (-0.5f * (gap + hbMin));
                else              scalarTail += 4.0f * (-0.5f * gap);
            } else {
                scalarTail -= 10.0f * (-0.5f * gap);
            }
        }
    }

    return vaddvq_f32(vTotal) + scalarTail;
}

// ============================================================================
// 2. HBondNetworkOptimizer Vectorized Exhaustive Search (nGroups <= 4)
// ============================================================================

static inline void neon_scan_last_dim(
    float partialScore,
    const float * __restrict lastV,
    const float * __restrict r0,
    const float * __restrict r1,
    const float * __restrict r2,
    int32_t lastCount,
    float *bestScore,
    int32_t *bestLastState
) {
    float32x4_t vBase = vdupq_n_f32(partialScore);
    float32x4_t vMax  = vdupq_n_f32(*bestScore);
    int32_t s = 0;
    int improved = 0;

    for (; s + 4 <= lastCount; s += 4) {
        float32x4_t sc = vaddq_f32(vBase, vld1q_f32(lastV + s));
        if (r0) sc = vaddq_f32(sc, vld1q_f32(r0 + s));
        if (r1) sc = vaddq_f32(sc, vld1q_f32(r1 + s));
        if (r2) sc = vaddq_f32(sc, vld1q_f32(r2 + s));

        uint32x4_t gt = vcgtq_f32(sc, vMax);
        if (vmaxvq_u32(gt) != 0) {
            float sca[4];
            vst1q_f32(sca, sc);
            for (int l = 0; l < 4; ++l) {
                if (sca[l] > *bestScore) {
                    *bestScore = sca[l];
                    *bestLastState = s + l;
                    improved = 1;
                }
            }
            if (improved) vMax = vdupq_n_f32(*bestScore);
        }
    }
    for (; s < lastCount; ++s) {
        float sc = partialScore + lastV[s];
        if (r0) sc += r0[s];
        if (r1) sc += r1[s];
        if (r2) sc += r2[s];
        if (sc > *bestScore) {
            *bestScore = sc;
            *bestLastState = s;
        }
    }
}

void druse_neon_hbond_exhaustive(
    int32_t nGroups,
    const int32_t * __restrict stateCounts,
    const int32_t * __restrict vScoreOffsets,
    const float * __restrict vScoresData,
    const int32_t * __restrict pairOffsets,
    const float * __restrict pairData,
    int32_t * __restrict outBest
) {
    if (nGroups <= 0 || nGroups > 4) return;
    for (int i = 0; i < nGroups; ++i) outBest[i] = 0;

    float bestScore = -INFINITY;

    if (nGroups == 1) {
        const float *v0 = vScoresData + vScoreOffsets[0];
        int32_t b0 = 0;
        neon_scan_last_dim(0.0f, v0, NULL, NULL, NULL, stateCounts[0], &bestScore, &b0);
        outBest[0] = b0;
        return;
    }

    const float *v0 = vScoresData + vScoreOffsets[0];
    const float *v1 = vScoresData + vScoreOffsets[1];
    int32_t p01 = pairOffsets[0 * nGroups + 1];
    const float *m01 = (p01 >= 0) ? (pairData + p01) : NULL;

    if (nGroups == 2) {
        int32_t n0 = stateCounts[0], n1 = stateCounts[1];
        for (int32_t s0 = 0; s0 < n0; ++s0) {
            const float *r0 = m01 ? (m01 + s0 * n1) : NULL;
            float prevBest = bestScore;
            int32_t b1 = 0;
            neon_scan_last_dim(v0[s0], v1, r0, NULL, NULL, n1, &bestScore, &b1);
            if (bestScore > prevBest) { outBest[0] = s0; outBest[1] = b1; }
        }
        return;
    }

    const float *v2 = vScoresData + vScoreOffsets[2];
    int32_t p02 = pairOffsets[0 * nGroups + 2];
    int32_t p12 = pairOffsets[1 * nGroups + 2];
    const float *m02 = (p02 >= 0) ? (pairData + p02) : NULL;
    const float *m12 = (p12 >= 0) ? (pairData + p12) : NULL;

    if (nGroups == 3) {
        int32_t n0 = stateCounts[0], n1 = stateCounts[1], n2 = stateCounts[2];
        for (int32_t s0 = 0; s0 < n0; ++s0) {
            float sc0 = v0[s0];
            const float *r01 = m01 ? (m01 + s0 * n1) : NULL;
            const float *r02 = m02 ? (m02 + s0 * n2) : NULL;
            for (int32_t s1 = 0; s1 < n1; ++s1) {
                float sc1 = sc0 + v1[s1] + (r01 ? r01[s1] : 0.0f);
                const float *r12 = m12 ? (m12 + s1 * n2) : NULL;
                float prevBest = bestScore;
                int32_t b2 = 0;
                neon_scan_last_dim(sc1, v2, r02, r12, NULL, n2, &bestScore, &b2);
                if (bestScore > prevBest) { outBest[0] = s0; outBest[1] = s1; outBest[2] = b2; }
            }
        }
        return;
    }

    // nGroups == 4
    const float *v3 = vScoresData + vScoreOffsets[3];
    int32_t p03 = pairOffsets[0 * 4 + 3];
    int32_t p13 = pairOffsets[1 * 4 + 3];
    int32_t p23 = pairOffsets[2 * 4 + 3];
    const float *m03 = (p03 >= 0) ? (pairData + p03) : NULL;
    const float *m13 = (p13 >= 0) ? (pairData + p13) : NULL;
    const float *m23 = (p23 >= 0) ? (pairData + p23) : NULL;

    int32_t n0 = stateCounts[0], n1 = stateCounts[1], n2 = stateCounts[2], n3 = stateCounts[3];
    for (int32_t s0 = 0; s0 < n0; ++s0) {
        float sc0 = v0[s0];
        const float *r01 = m01 ? (m01 + s0 * n1) : NULL;
        const float *r02 = m02 ? (m02 + s0 * n2) : NULL;
        const float *r03 = m03 ? (m03 + s0 * n3) : NULL;
        for (int32_t s1 = 0; s1 < n1; ++s1) {
            float sc1 = sc0 + v1[s1] + (r01 ? r01[s1] : 0.0f);
            const float *r12 = m12 ? (m12 + s1 * n2) : NULL;
            const float *r13 = m13 ? (m13 + s1 * n3) : NULL;
            for (int32_t s2 = 0; s2 < n2; ++s2) {
                float sc2 = sc1 + v2[s2] + (r02 ? r02[s2] : 0.0f) + (r12 ? r12[s2] : 0.0f);
                const float *r23 = m23 ? (m23 + s2 * n3) : NULL;
                float prevBest = bestScore;
                int32_t b3 = 0;
                neon_scan_last_dim(sc2, v3, r03, r13, r23, n3, &bestScore, &b3);
                if (bestScore > prevBest) {
                    outBest[0] = s0; outBest[1] = s1; outBest[2] = s2; outBest[3] = b3;
                }
            }
        }
    }
}

// ============================================================================
// 3. PROPKA Burial & Desolvation Batch (4-wide NEON, zero powf(d, 4))
// ============================================================================

void druse_neon_propka_desolv_burial(
    const float * __restrict ax, const float * __restrict ay, const float * __restrict az,
    const float * __restrict aVol, size_t nAtoms,
    const float * __restrict sx, const float * __restrict sy, const float * __restrict sz, size_t nSites,
    const int32_t * __restrict siteSkipOff, const int32_t * __restrict siteSkipAtoms,
    float desolvCutoff, float buriedCutoff, float minDist,
    float * __restrict outDesolvVol,
    int32_t * __restrict outBuriedStrict,
    int32_t * __restrict outBuriedInclusive
) {
    if (nSites == 0) return;

    const float desolvCut2 = desolvCutoff * desolvCutoff;
    const float buriedCut2 = buriedCutoff * buriedCutoff;
    const float minD4      = (minDist * minDist) * (minDist * minDist);

    const float32x4_t vDesCut2 = vdupq_n_f32(desolvCut2);
    const float32x4_t vBurCut2 = vdupq_n_f32(buriedCut2);
    const float32x4_t vMinD4   = vdupq_n_f32(minD4);
    const float32x4_t vZero    = vdupq_n_f32(0.0f);

    for (size_t s = 0; s < nSites; ++s) {
        const float cx = sx[s], cy = sy[s], cz = sz[s];
        const float32x4_t vcx = vdupq_n_f32(cx);
        const float32x4_t vcy = vdupq_n_f32(cy);
        const float32x4_t vcz = vdupq_n_f32(cz);

        float32x4_t vVol  = vdupq_n_f32(0.0f);
        int32x4_t   vBurS = vdupq_n_s32(0);
        int32x4_t   vBurI = vdupq_n_s32(0);

        size_t i = 0;
        for (; i + 4 <= nAtoms; i += 4) {
            float32x4_t dx = vsubq_f32(vld1q_f32(ax + i), vcx);
            float32x4_t dy = vsubq_f32(vld1q_f32(ay + i), vcy);
            float32x4_t dz = vsubq_f32(vld1q_f32(az + i), vcz);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);

            uint32x4_t inDes  = vcltq_f32(d2, vDesCut2);
            uint32x4_t inBurS = vcltq_f32(d2, vBurCut2);
            uint32x4_t inBurI = vcleq_f32(d2, vBurCut2);
            if (vmaxvq_u32(vorrq_u32(inDes, inBurI)) == 0) continue;

            float32x4_t d4 = vmaxq_f32(vMinD4, vmulq_f32(d2, d2));
            float32x4_t term = vdivq_f32(vld1q_f32(aVol + i), d4);
            vVol = vaddq_f32(vVol, vbslq_f32(inDes, term, vZero));

            vBurS = vsubq_s32(vBurS, vreinterpretq_s32_u32(inBurS));
            vBurI = vsubq_s32(vBurI, vreinterpretq_s32_u32(inBurI));
        }

        float vol = vaddvq_f32(vVol);
        int32_t burS = vaddvq_s32(vBurS);
        int32_t burI = vaddvq_s32(vBurI);

        for (; i < nAtoms; ++i) {
            float dx = ax[i]-cx, dy = ay[i]-cy, dz = az[i]-cz;
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < desolvCut2) {
                float d4 = d2 * d2;
                if (d4 < minD4) d4 = minD4;
                vol += aVol[i] / d4;
            }
            if (d2 < buriedCut2)  burS++;
            if (d2 <= buriedCut2) burI++;
        }

        // Subtract own-residue atoms (typically only 5-15 atoms per site!)
        int32_t kStart = siteSkipOff[s], kEnd = siteSkipOff[s + 1];
        for (int32_t k = kStart; k < kEnd; ++k) {
            int32_t idx = siteSkipAtoms[k];
            if (idx < 0 || (size_t)idx >= nAtoms) continue;
            float dx = ax[idx]-cx, dy = ay[idx]-cy, dz = az[idx]-cz;
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < desolvCut2) {
                float d4 = d2 * d2;
                if (d4 < minD4) d4 = minD4;
                vol -= aVol[idx] / d4;
            }
            if (d2 < buriedCut2)  burS--;
            if (d2 <= buriedCut2) burI--;
        }

        outDesolvVol[s]       = vol > 0.0f ? vol : 0.0f;
        outBuriedStrict[s]    = burS > 0 ? burS : 0;
        outBuriedInclusive[s] = burI > 0 ? burI : 0;
    }
}

// ============================================================================
// 4. L-BFGS 4x-Unrolled NEON Vector Ops & Harmonic Bonds
// ============================================================================

float druse_neon_vec_dot(const float * __restrict a, const float * __restrict b, size_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= n; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(s0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void druse_neon_vec_axpy(float alpha, const float * __restrict x, float * __restrict y, size_t n) {
    float32x4_t va = vdupq_n_f32(alpha);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(y + i,      vfmaq_f32(vld1q_f32(y + i),      va, vld1q_f32(x + i)));
        vst1q_f32(y + i + 4,  vfmaq_f32(vld1q_f32(y + i + 4),  va, vld1q_f32(x + i + 4)));
        vst1q_f32(y + i + 8,  vfmaq_f32(vld1q_f32(y + i + 8),  va, vld1q_f32(x + i + 8)));
        vst1q_f32(y + i + 12, vfmaq_f32(vld1q_f32(y + i + 12), va, vld1q_f32(x + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void druse_neon_vec_sub(const float * __restrict a, const float * __restrict b, float * __restrict out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out + i,      vsubq_f32(vld1q_f32(a + i),      vld1q_f32(b + i)));
        vst1q_f32(out + i + 4,  vsubq_f32(vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4)));
        vst1q_f32(out + i + 8,  vsubq_f32(vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8)));
        vst1q_f32(out + i + 12, vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; ++i) out[i] = a[i] - b[i];
}

void druse_neon_vec_neg(float * __restrict a, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(a + i,      vnegq_f32(vld1q_f32(a + i)));
        vst1q_f32(a + i + 4,  vnegq_f32(vld1q_f32(a + i + 4)));
        vst1q_f32(a + i + 8,  vnegq_f32(vld1q_f32(a + i + 8)));
        vst1q_f32(a + i + 12, vnegq_f32(vld1q_f32(a + i + 12)));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(a + i, vnegq_f32(vld1q_f32(a + i)));
    for (; i < n; ++i) a[i] = -a[i];
}

void druse_neon_vec_scale(float alpha, float * __restrict a, size_t n) {
    float32x4_t va = vdupq_n_f32(alpha);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(a + i,      vmulq_f32(vld1q_f32(a + i),      va));
        vst1q_f32(a + i + 4,  vmulq_f32(vld1q_f32(a + i + 4),  va));
        vst1q_f32(a + i + 8,  vmulq_f32(vld1q_f32(a + i + 8),  va));
        vst1q_f32(a + i + 12, vmulq_f32(vld1q_f32(a + i + 12), va));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(a + i, vmulq_f32(vld1q_f32(a + i), va));
    for (; i < n; ++i) a[i] *= alpha;
}

void druse_neon_vec_add_scaled(const float * __restrict x0, float step, const float * __restrict d, float * __restrict out, size_t n) {
    float32x4_t vs = vdupq_n_f32(step);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out + i,      vfmaq_f32(vld1q_f32(x0 + i),      vs, vld1q_f32(d + i)));
        vst1q_f32(out + i + 4,  vfmaq_f32(vld1q_f32(x0 + i + 4),  vs, vld1q_f32(d + i + 4)));
        vst1q_f32(out + i + 8,  vfmaq_f32(vld1q_f32(x0 + i + 8),  vs, vld1q_f32(d + i + 8)));
        vst1q_f32(out + i + 12, vfmaq_f32(vld1q_f32(x0 + i + 12), vs, vld1q_f32(d + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vfmaq_f32(vld1q_f32(x0 + i), vs, vld1q_f32(d + i)));
    }
    for (; i < n; ++i) out[i] = x0[i] + step * d[i];
}

float druse_neon_harmonic_bonds(
    const float * __restrict pos,
    const int32_t * __restrict atom1, const int32_t * __restrict atom2,
    const float * __restrict eqLen, const float * __restrict kForce,
    size_t nBonds,
    float * __restrict grad
) {
    float32x4_t vE = vdupq_n_f32(0.0f);
    const float32x4_t vHalf = vdupq_n_f32(0.5f);
    const float32x4_t vEps2 = vdupq_n_f32(1e-12f);
    const float32x4_t vZero = vdupq_n_f32(0.0f);

    size_t b = 0;
    for (; b + 4 <= nBonds; b += 4) {
        float dxa[4], dya[4], dza[4];
        int32_t i1[4], i2[4];
        for (int l = 0; l < 4; ++l) {
            i1[l] = atom1[b + (size_t)l] * 3;
            i2[l] = atom2[b + (size_t)l] * 3;
            dxa[l] = pos[i1[l]]   - pos[i2[l]];
            dya[l] = pos[i1[l]+1] - pos[i2[l]+1];
            dza[l] = pos[i1[l]+2] - pos[i2[l]+2];
        }
        float32x4_t dx = vld1q_f32(dxa), dy = vld1q_f32(dya), dz = vld1q_f32(dza);
        float32x4_t r2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
        uint32x4_t ok  = vcgtq_f32(r2, vEps2);
        float32x4_t r  = vsqrtq_f32(vmaxq_f32(r2, vEps2));
        float32x4_t dr = vsubq_f32(r, vld1q_f32(eqLen + b));
        float32x4_t kf = vld1q_f32(kForce + b);

        float32x4_t e  = vmulq_f32(vHalf, vmulq_f32(kf, vmulq_f32(dr, dr)));
        vE = vaddq_f32(vE, vbslq_f32(ok, e, vZero));

        float32x4_t dEdr = vbslq_f32(ok, vdivq_f32(vmulq_f32(kf, dr), r), vZero);
        float gx[4], gy[4], gz[4];
        vst1q_f32(gx, vmulq_f32(dEdr, dx));
        vst1q_f32(gy, vmulq_f32(dEdr, dy));
        vst1q_f32(gz, vmulq_f32(dEdr, dz));

        for (int l = 0; l < 4; ++l) {
            grad[i1[l]]   += gx[l]; grad[i1[l]+1] += gy[l]; grad[i1[l]+2] += gz[l];
            grad[i2[l]]   -= gx[l]; grad[i2[l]+1] -= gy[l]; grad[i2[l]+2] -= gz[l];
        }
    }

    float totalE = vaddvq_f32(vE);
    for (; b < nBonds; ++b) {
        int32_t i1 = atom1[b] * 3, i2 = atom2[b] * 3;
        float dx = pos[i1] - pos[i2], dy = pos[i1+1] - pos[i2+1], dz = pos[i1+2] - pos[i2+2];
        float r = sqrtf(dx*dx + dy*dy + dz*dz);
        if (r <= 1e-6f) continue;
        float dr = r - eqLen[b];
        float kf = kForce[b];
        totalE += 0.5f * kf * dr * dr;
        float dEdr = kf * dr / r;
        grad[i1]   += dEdr * dx; grad[i1+1] += dEdr * dy; grad[i1+2] += dEdr * dz;
        grad[i2]   -= dEdr * dx; grad[i2+1] -= dEdr * dy; grad[i2+2] -= dEdr * dz;
    }
    return totalE;
}

// ============================================================================
// 5. Flat CSR 3D Uniform Grid + 4-wide NEON Bond Perception (zero sqrt)
// ============================================================================

size_t druse_neon_perceive_bonds(
    const float * __restrict ax, const float * __restrict ay, const float * __restrict az,
    const float * __restrict covRad, size_t nAtoms,
    float tolerance, float minDistance,
    int32_t * __restrict outA, int32_t * __restrict outB, size_t maxBonds
) {
    if (nAtoms < 2) return 0;

    const float minD2 = minDistance * minDistance;
    const float cellSize = 5.0f;
    const float invCell = 1.0f / cellSize;

    // Filter finite atoms & compute bounding box
    float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
    float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;
    size_t nFinite = 0;
    for (size_t i = 0; i < nAtoms; ++i) {
        if (!isfinite(ax[i]) || !isfinite(ay[i]) || !isfinite(az[i])) continue;
        if (ax[i] < minX) minX = ax[i]; if (ax[i] > maxX) maxX = ax[i];
        if (ay[i] < minY) minY = ay[i]; if (ay[i] > maxY) maxY = ay[i];
        if (az[i] < minZ) minZ = az[i]; if (az[i] > maxZ) maxZ = az[i];
        nFinite++;
    }
    if (nFinite < 2) return 0;

    double spanX = ((double)maxX - (double)minX) * (double)invCell;
    double spanY = ((double)maxY - (double)minY) * (double)invCell;
    double spanZ = ((double)maxZ - (double)minZ) * (double)invCell;
    int32_t nx = 0, ny = 0, nz = 0;
    size_t nCells = (size_t)524289;
    if (isfinite(spanX) && isfinite(spanY) && isfinite(spanZ) &&
        spanX >= 0.0 && spanY >= 0.0 && spanZ >= 0.0 &&
        spanX < 65536.0 && spanY < 65536.0 && spanZ < 65536.0) {
        nx = (int32_t)floor(spanX) + 1;
        ny = (int32_t)floor(spanY) + 1;
        nz = (int32_t)floor(spanZ) + 1;
        double totalCells = (double)nx * (double)ny * (double)nz;
        if (totalCells <= 524288.0) {
            nCells = (size_t)nx * (size_t)ny * (size_t)nz;
        }
    }

    // For small molecules (<= 160 atoms) or huge degenerate box, direct O(N^2) NEON is faster than building a grid
    if (nAtoms <= 160 || nCells > 524288) {
        size_t nBonds = 0;
        const float32x4_t vMinD2 = vdupq_n_f32(minD2);
        const float32x4_t vTol   = vdupq_n_f32(tolerance);
        for (size_t i = 0; i < nAtoms; ++i) {
            if (!isfinite(ax[i]) || !isfinite(ay[i]) || !isfinite(az[i])) continue;
            float32x4_t vax = vdupq_n_f32(ax[i]), vay = vdupq_n_f32(ay[i]), vaz = vdupq_n_f32(az[i]);
            float32x4_t var = vdupq_n_f32(covRad[i]);
            size_t j = i + 1;
            for (; j + 4 <= nAtoms; j += 4) {
                float32x4_t dx = vsubq_f32(vax, vld1q_f32(ax + j));
                float32x4_t dy = vsubq_f32(vay, vld1q_f32(ay + j));
                float32x4_t dz = vsubq_f32(vaz, vld1q_f32(az + j));
                float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                float32x4_t th = vmulq_f32(vaddq_f32(var, vld1q_f32(covRad + j)), vTol);
                uint32x4_t hit = vandq_u32(vcgtq_f32(d2, vMinD2), vcltq_f32(d2, vmulq_f32(th, th)));
                if (vmaxvq_u32(hit) != 0) {
                    uint32_t m[4]; vst1q_u32(m, hit);
                    for (int l = 0; l < 4; ++l) {
                        if (m[l]) {
                            if (nBonds < maxBonds) { outA[nBonds] = (int32_t)i; outB[nBonds] = (int32_t)(j + (size_t)l); }
                            nBonds++;
                        }
                    }
                }
            }
            for (; j < nAtoms; ++j) {
                if (!isfinite(ax[j]) || !isfinite(ay[j]) || !isfinite(az[j])) continue;
                float dx = ax[i]-ax[j], dy = ay[i]-ay[j], dz = az[i]-az[j];
                float d2 = dx*dx + dy*dy + dz*dz;
                float th = (covRad[i] + covRad[j]) * tolerance;
                if (d2 > minD2 && d2 < th * th) {
                    if (nBonds < maxBonds) { outA[nBonds] = (int32_t)i; outB[nBonds] = (int32_t)j; }
                    nBonds++;
                }
            }
        }
        return nBonds;
    }

    // Counting-sort finite atoms into CSR 3D uniform grid (SoA sorted by cell)
    int32_t *cellStart  = (int32_t *)calloc(nCells + 1, sizeof(int32_t));
    int32_t *cellCursor = (int32_t *)malloc(nCells * sizeof(int32_t));
    int32_t *atomCell   = (int32_t *)malloc(nAtoms * sizeof(int32_t));
    float   *sx         = (float *)malloc(nFinite * 4 * sizeof(float));
    int32_t *sOrig      = (int32_t *)malloc(nFinite * sizeof(int32_t));
    if (!cellStart || !cellCursor || !atomCell || !sx || !sOrig) {
        free(cellStart); free(cellCursor); free(atomCell); free(sx); free(sOrig);
        return 0;
    }
    float *sy = sx + nFinite, *sz = sx + 2 * nFinite, *sr = sx + 3 * nFinite;

    for (size_t i = 0; i < nAtoms; ++i) {
        if (!isfinite(ax[i]) || !isfinite(ay[i]) || !isfinite(az[i])) { atomCell[i] = -1; continue; }
        int32_t cx = (int32_t)floorf((ax[i] - minX) * invCell);
        int32_t cy = (int32_t)floorf((ay[i] - minY) * invCell);
        int32_t cz = (int32_t)floorf((az[i] - minZ) * invCell);
        if (cx < 0) cx = 0; else if (cx >= nx) cx = nx - 1;
        if (cy < 0) cy = 0; else if (cy >= ny) cy = ny - 1;
        if (cz < 0) cz = 0; else if (cz >= nz) cz = nz - 1;
        int32_t cid = (cz * ny + cy) * nx + cx;
        atomCell[i] = cid;
        cellStart[cid + 1]++;
    }
    for (size_t c = 0; c < nCells; ++c) {
        cellStart[c + 1] += cellStart[c];
        cellCursor[c] = cellStart[c];
    }
    for (size_t i = 0; i < nAtoms; ++i) {
        int32_t cid = atomCell[i];
        if (cid < 0) continue;
        int32_t dst = cellCursor[cid]++;
        sx[dst] = ax[i]; sy[dst] = ay[i]; sz[dst] = az[i]; sr[dst] = covRad[i];
        sOrig[dst] = (int32_t)i;
    }

    size_t nBonds = 0;
    const float32x4_t vMinD2 = vdupq_n_f32(minD2);
    const float32x4_t vTol   = vdupq_n_f32(tolerance);

    for (size_t i = 0; i < nAtoms; ++i) {
        if (atomCell[i] < 0) continue;
        int32_t cx0 = (int32_t)floorf((ax[i] - minX) * invCell);
        int32_t cy0 = (int32_t)floorf((ay[i] - minY) * invCell);
        int32_t cz0 = (int32_t)floorf((az[i] - minZ) * invCell);
        int32_t xLo = cx0 > 0 ? cx0 - 1 : 0, xHi = cx0 + 1 < nx ? cx0 + 1 : nx - 1;
        int32_t yLo = cy0 > 0 ? cy0 - 1 : 0, yHi = cy0 + 1 < ny ? cy0 + 1 : ny - 1;
        int32_t zLo = cz0 > 0 ? cz0 - 1 : 0, zHi = cz0 + 1 < nz ? cz0 + 1 : nz - 1;

        float32x4_t vax = vdupq_n_f32(ax[i]), vay = vdupq_n_f32(ay[i]), vaz = vdupq_n_f32(az[i]);
        float32x4_t var = vdupq_n_f32(covRad[i]);
        int32x4_t   vI  = vdupq_n_s32((int32_t)i);

        for (int32_t cz = zLo; cz <= zHi; ++cz) {
            int32_t zOff = cz * ny;
            for (int32_t cy = yLo; cy <= yHi; ++cy) {
                int32_t rowStart = cellStart[(zOff + cy) * nx + xLo];
                int32_t rowEnd   = cellStart[(zOff + cy) * nx + xHi + 1];
                int32_t k = rowStart;
                for (; k + 4 <= rowEnd; k += 4) {
                    uint32x4_t gtI = vcgtq_s32(vld1q_s32(sOrig + k), vI);
                    if (vmaxvq_u32(gtI) == 0) continue;
                    float32x4_t dx = vsubq_f32(vax, vld1q_f32(sx + k));
                    float32x4_t dy = vsubq_f32(vay, vld1q_f32(sy + k));
                    float32x4_t dz = vsubq_f32(vaz, vld1q_f32(sz + k));
                    float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    float32x4_t th = vmulq_f32(vaddq_f32(var, vld1q_f32(sr + k)), vTol);
                    uint32x4_t hit = vandq_u32(gtI, vandq_u32(vcgtq_f32(d2, vMinD2), vcltq_f32(d2, vmulq_f32(th, th))));
                    if (vmaxvq_u32(hit) != 0) {
                        uint32_t m[4]; vst1q_u32(m, hit);
                        for (int l = 0; l < 4; ++l) {
                            if (m[l]) {
                                if (nBonds < maxBonds) { outA[nBonds] = (int32_t)i; outB[nBonds] = sOrig[k + l]; }
                                nBonds++;
                            }
                        }
                    }
                }
                for (; k < rowEnd; ++k) {
                    int32_t j = sOrig[k];
                    if (j <= (int32_t)i) continue;
                    float dx = ax[i]-sx[k], dy = ay[i]-sy[k], dz = az[i]-sz[k];
                    float d2 = dx*dx + dy*dy + dz*dz;
                    float th = (covRad[i] + sr[k]) * tolerance;
                    if (d2 > minD2 && d2 < th * th) {
                        if (nBonds < maxBonds) { outA[nBonds] = (int32_t)i; outB[nBonds] = j; }
                        nBonds++;
                    }
                }
            }
        }
    }

    free(cellStart); free(cellCursor); free(atomCell); free(sx); free(sOrig);
    return nBonds;
}

// ============================================================================
// 6. EEM & QEq Matrix Assembly (4-wide NEON)
// ============================================================================

void druse_neon_eem_matrix(
    const float * __restrict x, const float * __restrict y, const float * __restrict z,
    const float * __restrict eta, const float * __restrict chi, size_t n,
    float kappa, float totalCharge,
    float * __restrict A, float * __restrict b
) {
    const size_t dim = n + 1;
    const float32x4_t vKappa = vdupq_n_f32(kappa);
    const float32x4_t vMinR  = vdupq_n_f32(0.1f);

    for (size_t i = 0; i < n; ++i) {
        A[i * dim + i] = eta[i];
        b[i] = -chi[i];
        A[i * dim + n] = -1.0f;
        A[n * dim + i] = -1.0f;

        float32x4_t vxi = vdupq_n_f32(x[i]), vyi = vdupq_n_f32(y[i]), vzi = vdupq_n_f32(z[i]);
        float *colI = A + i * dim;
        size_t j = i + 1;
        for (; j + 4 <= n; j += 4) {
            float32x4_t dx = vsubq_f32(vxi, vld1q_f32(x + j));
            float32x4_t dy = vsubq_f32(vyi, vld1q_f32(y + j));
            float32x4_t dz = vsubq_f32(vzi, vld1q_f32(z + j));
            float32x4_t r  = vmaxq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz)), vMinR);
            float32x4_t jij = vdivq_f32(vKappa, r);
            vst1q_f32(colI + j, jij);
            float ja[4]; vst1q_f32(ja, jij);
            A[(j+0)*dim + i] = ja[0];
            A[(j+1)*dim + i] = ja[1];
            A[(j+2)*dim + i] = ja[2];
            A[(j+3)*dim + i] = ja[3];
        }
        for (; j < n; ++j) {
            float dx = x[i]-x[j], dy = y[i]-y[j], dz = z[i]-z[j];
            float r = sqrtf(dx*dx + dy*dy + dz*dz);
            if (r < 0.1f) r = 0.1f;
            float jij = kappa / r;
            colI[j] = jij;
            A[j * dim + i] = jij;
        }
    }
    A[n * dim + n] = 0.0f;
    b[n] = -totalCharge;
}

void druse_neon_qeq_matrix(
    const float * __restrict x, const float * __restrict y, const float * __restrict z,
    const float * __restrict J0, const float * __restrict chi, size_t n,
    float coulombConst, float totalCharge,
    float * __restrict A, float * __restrict b
) {
    const size_t dim = n + 1;
    float *halfInvJ = (float *)malloc(n * sizeof(float));
    if (!halfInvJ) return;
    for (size_t i = 0; i < n; ++i) halfInvJ[i] = 0.5f * coulombConst / J0[i];

    const float32x4_t vK = vdupq_n_f32(coulombConst);

    for (size_t i = 0; i < n; ++i) {
        A[i * dim + i] = J0[i];
        b[i] = -chi[i];
        A[i * dim + n] = -1.0f;
        A[n * dim + i] = -1.0f;

        float32x4_t vxi = vdupq_n_f32(x[i]), vyi = vdupq_n_f32(y[i]), vzi = vdupq_n_f32(z[i]);
        float32x4_t vAi = vdupq_n_f32(halfInvJ[i]);
        float *colI = A + i * dim;
        size_t j = i + 1;
        for (; j + 4 <= n; j += 4) {
            float32x4_t dx = vsubq_f32(vxi, vld1q_f32(x + j));
            float32x4_t dy = vsubq_f32(vyi, vld1q_f32(y + j));
            float32x4_t dz = vsubq_f32(vzi, vld1q_f32(z + j));
            float32x4_t r2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            float32x4_t a  = vaddq_f32(vAi, vld1q_f32(halfInvJ + j));
            float32x4_t jij = vdivq_f32(vK, vsqrtq_f32(vfmaq_f32(r2, a, a)));
            vst1q_f32(colI + j, jij);
            float ja[4]; vst1q_f32(ja, jij);
            A[(j+0)*dim + i] = ja[0];
            A[(j+1)*dim + i] = ja[1];
            A[(j+2)*dim + i] = ja[2];
            A[(j+3)*dim + i] = ja[3];
        }
        for (; j < n; ++j) {
            float dx = x[i]-x[j], dy = y[i]-y[j], dz = z[i]-z[j];
            float r2 = dx*dx + dy*dy + dz*dz;
            float a = halfInvJ[i] + halfInvJ[j];
            float jij = coulombConst / sqrtf(r2 + a * a);
            colI[j] = jij;
            A[j * dim + i] = jij;
        }
    }
    A[n * dim + n] = 0.0f;
    b[n] = -totalCharge;
    free(halfInvJ);
}

// ============================================================================
// 7. 4-wide NEON Exit-Vector Cone Clearance
// ============================================================================

float druse_neon_cone_clearance(
    float ox, float oy, float oz,
    const float * __restrict rayX, const float * __restrict rayY, const float * __restrict rayZ, size_t nRays,
    const float * __restrict px, const float * __restrict py, const float * __restrict pz, const float * __restrict pMinSep2, size_t nProt,
    const float * __restrict lx, const float * __restrict ly, const float * __restrict lz, size_t nLigFilter,
    float startDist, float maxDist, float step
) {
    const float32x4_t vLigCut2 = vdupq_n_f32(2.2f * 2.2f);
    float bestClear = 0.0f;

    for (size_t r = 0; r < nRays; ++r) {
        float rx = rayX[r], ry = rayY[r], rz = rayZ[r];
        float clearDist = 0.0f;
        for (float d = startDist; d <= maxDist; d += step) {
            float sx = ox + rx * d, sy = oy + ry * d, sz = oz + rz * d;
            float32x4_t vsx = vdupq_n_f32(sx), vsy = vdupq_n_f32(sy), vsz = vdupq_n_f32(sz);

            int hit = 0;
            size_t k = 0;
            for (; k + 4 <= nProt; k += 4) {
                float32x4_t dx = vsubq_f32(vsx, vld1q_f32(px + k));
                float32x4_t dy = vsubq_f32(vsy, vld1q_f32(py + k));
                float32x4_t dz = vsubq_f32(vsz, vld1q_f32(pz + k));
                float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                if (vmaxvq_u32(vcltq_f32(d2, vld1q_f32(pMinSep2 + k))) != 0) { hit = 1; break; }
            }
            if (!hit) {
                for (; k < nProt; ++k) {
                    float dx = sx - px[k], dy = sy - py[k], dz = sz - pz[k];
                    if (dx*dx + dy*dy + dz*dz < pMinSep2[k]) { hit = 1; break; }
                }
            }
            if (!hit) {
                size_t j = 0;
                for (; j + 4 <= nLigFilter; j += 4) {
                    float32x4_t dx = vsubq_f32(vsx, vld1q_f32(lx + j));
                    float32x4_t dy = vsubq_f32(vsy, vld1q_f32(ly + j));
                    float32x4_t dz = vsubq_f32(vsz, vld1q_f32(lz + j));
                    float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    if (vmaxvq_u32(vcltq_f32(d2, vLigCut2)) != 0) { hit = 1; break; }
                }
                if (!hit) {
                    for (; j < nLigFilter; ++j) {
                        float dx = sx - lx[j], dy = sy - ly[j], dz = sz - lz[j];
                        if (dx*dx + dy*dy + dz*dz < 4.84f) { hit = 1; break; }
                    }
                }
            }
            if (hit) break;
            clearDist = d;
        }
        if (clearDist > bestClear) bestClear = clearDist;
    }
    return bestClear;
}
