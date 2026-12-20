// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_neon.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 1. Symmetry-Aware NEON Leader Clustering Squared Distances
// ============================================================================

static inline float neon_sqdist_soa(
    const float * __restrict ax, const float * __restrict ay, const float * __restrict az,
    const float * __restrict bx, const float * __restrict by, const float * __restrict bz,
    size_t n,
    float limit
) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t dx = vsubq_f32(vld1q_f32(ax + i), vld1q_f32(bx + i));
        float32x4_t dy = vsubq_f32(vld1q_f32(ay + i), vld1q_f32(by + i));
        float32x4_t dz = vsubq_f32(vld1q_f32(az + i), vld1q_f32(bz + i));
        acc = vfmaq_f32(acc, dx, dx);
        acc = vfmaq_f32(acc, dy, dy);
        acc = vfmaq_f32(acc, dz, dz);
        if ((i & 12) == 12) {
            float partial = vaddvq_f32(acc);
            if (partial >= limit) return partial;
        }
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) {
        float dx = ax[i] - bx[i], dy = ay[i] - by[i], dz = az[i] - bz[i];
        sum += dx*dx + dy*dy + dz*dz;
        if (sum >= limit) return sum;
    }
    return sum;
}

float druse_neon_pair_sqdist_sym(
    const float * __restrict ax, const float * __restrict ay, const float * __restrict az,
    const float * __restrict bx, const float * __restrict by, const float * __restrict bz,
    size_t nAtoms,
    const int32_t * __restrict automorphisms, size_t nAut,
    float limit
) {
    if (nAtoms == 0) return INFINITY;
    if (!automorphisms || nAut <= 1) {
        return neon_sqdist_soa(ax, ay, az, bx, by, bz, nAtoms, limit);
    }
    float best = limit;
    for (size_t p = 0; p < nAut; ++p) {
        const int32_t *perm = automorphisms + p * nAtoms;
        float sum = 0.0f;
        size_t i = 0;
        for (; i + 4 <= nAtoms; i += 4) {
            int32_t j0 = perm[i], j1 = perm[i+1], j2 = perm[i+2], j3 = perm[i+3];
            float bpx[4] = { bx[j0], bx[j1], bx[j2], bx[j3] };
            float bpy[4] = { by[j0], by[j1], by[j2], by[j3] };
            float bpz[4] = { bz[j0], bz[j1], bz[j2], bz[j3] };
            float32x4_t dx = vsubq_f32(vld1q_f32(ax + i), vld1q_f32(bpx));
            float32x4_t dy = vsubq_f32(vld1q_f32(ay + i), vld1q_f32(bpy));
            float32x4_t dz = vsubq_f32(vld1q_f32(az + i), vld1q_f32(bpz));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            sum += vaddvq_f32(d2);
            if (sum >= best) break;
        }
        if (sum < best) {
            for (; i < nAtoms; ++i) {
                int32_t j = perm[i];
                float dx = ax[i] - bx[j], dy = ay[i] - by[j], dz = az[i] - bz[j];
                sum += dx*dx + dy*dy + dz*dz;
                if (sum >= best) break;
            }
            if (sum < best) best = sum;
        }
    }
    return best;
}

void druse_neon_leader_sqdist_batch(
    const float * __restrict posesSoAX, const float * __restrict posesSoAY, const float * __restrict posesSoAZ,
    size_t strideAtoms, size_t nAtoms,
    int32_t leaderIdx,
    const int32_t * __restrict candIndices, size_t nCands,
    const int32_t * __restrict automorphisms, size_t nAut,
    float limit,
    float * __restrict outSqDist
) {
    if (nCands == 0 || nAtoms == 0) return;

    const float *lax = posesSoAX + (size_t)leaderIdx * strideAtoms;
    const float *lay = posesSoAY + (size_t)leaderIdx * strideAtoms;
    const float *laz = posesSoAZ + (size_t)leaderIdx * strideAtoms;

    if (!automorphisms || nAut <= 1) {
        void (^runChunk)(size_t, size_t) = ^(size_t s, size_t e) {
            for (size_t c = s; c < e; ++c) {
                size_t off = (size_t)candIndices[c] * strideAtoms;
                outSqDist[c] = neon_sqdist_soa(lax, lay, laz,
                                               posesSoAX + off, posesSoAY + off, posesSoAZ + off,
                                               nAtoms, limit);
            }
        };
        if (nCands >= 1024) {
            size_t nChunks = 8;
            size_t chunk = (nCands + nChunks - 1) / nChunks;
            dispatch_apply(nChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
                size_t s = b * chunk;
                if (s >= nCands) return;
                size_t e = s + chunk;
                if (e > nCands) e = nCands;
                runChunk(s, e);
            });
        } else {
            runChunk(0, nCands);
        }
        return;
    }

    // Key optimization: pre-permute the LEADER pose by inverse permutation once!
    // Sum_i |a[i] - b[perm[i]]|^2 == Sum_j |a[invPerm[j]] - b[j]|^2!
    // Every candidate load is now 100% contiguous 4-wide NEON with ZERO gather!
    size_t padN = (nAtoms + 3) & ~(size_t)3;
    float *permLX = (float *)calloc(nAut * padN * 3, sizeof(float));
    if (!permLX) {
        for (size_t c = 0; c < nCands; ++c) {
            size_t off = (size_t)candIndices[c] * strideAtoms;
            outSqDist[c] = druse_neon_pair_sqdist_sym(
                lax, lay, laz, posesSoAX + off, posesSoAY + off, posesSoAZ + off,
                nAtoms, automorphisms, nAut, limit
            );
        }
        return;
    }
    float *permLY = permLX + nAut * padN;
    float *permLZ = permLX + 2 * nAut * padN;

    for (size_t p = 0; p < nAut; ++p) {
        const int32_t *perm = automorphisms + p * nAtoms;
        float *px = permLX + p * padN;
        float *py = permLY + p * padN;
        float *pz = permLZ + p * padN;
        for (size_t i = 0; i < nAtoms; ++i) {
            int32_t j = perm[i];
            px[j] = lax[i];
            py[j] = lay[i];
            pz[j] = laz[i];
        }
    }

    void (^runSymChunk)(size_t, size_t) = ^(size_t s, size_t e) {
        for (size_t c = s; c < e; ++c) {
            size_t off = (size_t)candIndices[c] * strideAtoms;
            const float *bx = posesSoAX + off;
            const float *by = posesSoAY + off;
            const float *bz = posesSoAZ + off;
            float best = limit;
            for (size_t p = 0; p < nAut; ++p) {
                float d = neon_sqdist_soa(permLX + p * padN, permLY + p * padN, permLZ + p * padN,
                                          bx, by, bz, nAtoms, best);
                if (d < best) best = d;
            }
            outSqDist[c] = best;
        }
    };

    if (nCands >= 512) {
        size_t nChunks = 8;
        size_t chunk = (nCands + nChunks - 1) / nChunks;
        dispatch_apply(nChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            size_t s = b * chunk;
            if (s >= nCands) return;
            size_t e = s + chunk;
            if (e > nCands) e = nCands;
            runSymChunk(s, e);
        });
    } else {
        runSymChunk(0, nCands);
    }

    free(permLX);
}

// ============================================================================
// 2. 4-wide NEON Alpha-Sphere Candidate Evaluation
// ============================================================================

void druse_neon_alpha_spheres_eval(
    const float * __restrict candX, const float * __restrict candY, const float * __restrict candZ, size_t nCands,
    const float * __restrict protX, const float * __restrict protY, const float * __restrict protZ,
    const uint8_t * __restrict protPolar, size_t nProt,
    float * __restrict outMinDist,
    int32_t * __restrict outPolarContacts,
    int32_t * __restrict outNonPolarContacts,
    int32_t * __restrict outBuriedContacts
) {
    if (nCands == 0) return;

    // Pre-convert uint8_t protPolar to uint32_t mask (0xFFFFFFFF or 0) for branchless NEON counting
    uint32_t *polMask = (uint32_t *)malloc((nProt > 0 ? nProt : 1) * sizeof(uint32_t));
    if (!polMask) return;
    for (size_t i = 0; i < nProt; ++i) polMask[i] = protPolar[i] ? 0xFFFFFFFFu : 0u;

    const float32x4_t vCut45 = vdupq_n_f32(20.25f);
    const float32x4_t vCut60 = vdupq_n_f32(36.0f);

    for (size_t c = 0; c < nCands; ++c) {
        const float32x4_t vcx = vdupq_n_f32(candX[c]);
        const float32x4_t vcy = vdupq_n_f32(candY[c]);
        const float32x4_t vcz = vdupq_n_f32(candZ[c]);

        float32x4_t vMinD2 = vdupq_n_f32(1e30f);
        int32x4_t vPol = vdupq_n_s32(0);
        int32x4_t vNonPol = vdupq_n_s32(0);
        int32x4_t vBur = vdupq_n_s32(0);

        size_t i = 0;
        for (; i + 4 <= nProt; i += 4) {
            float32x4_t dx = vsubq_f32(vcx, vld1q_f32(protX + i));
            float32x4_t dy = vsubq_f32(vcy, vld1q_f32(protY + i));
            float32x4_t dz = vsubq_f32(vcz, vld1q_f32(protZ + i));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);

            vMinD2 = vminq_f32(vMinD2, d2);

            uint32x4_t in45 = vcltq_f32(d2, vCut45);
            uint32x4_t in60 = vcltq_f32(d2, vCut60);
            uint32x4_t pm   = vld1q_u32(polMask + i);

            // Mask bits are -1 in s32, so subtracting adds +1 per true lane!
            vPol    = vsubq_s32(vPol,    vreinterpretq_s32_u32(vandq_u32(in45, pm)));
            vNonPol = vsubq_s32(vNonPol, vreinterpretq_s32_u32(vbicq_u32(in45, pm)));
            vBur    = vsubq_s32(vBur,    vreinterpretq_s32_u32(in60));
        }

        float minD2 = vminvq_f32(vMinD2);
        int32_t pol = vaddvq_s32(vPol);
        int32_t nonPol = vaddvq_s32(vNonPol);
        int32_t bur = vaddvq_s32(vBur);

        for (; i < nProt; ++i) {
            float dx = candX[c] - protX[i], dy = candY[c] - protY[i], dz = candZ[c] - protZ[i];
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < minD2) minD2 = d2;
            if (d2 < 20.25f) { if (protPolar[i]) pol++; else nonPol++; }
            if (d2 < 36.0f) bur++;
        }

        outMinDist[c]          = sqrtf(minD2);
        outPolarContacts[c]    = pol;
        outNonPolarContacts[c] = nonPol;
        outBuriedContacts[c]   = bur;
    }

    free(polMask);
}

// ============================================================================
// 3. Native ARM64 FP16 NEON Grid Diagnostics
// ============================================================================

void druse_neon_grid_stats_f16(
    const uint16_t * __restrict halfData,
    size_t count,
    float * __restrict outMin,
    float * __restrict outMax,
    double * __restrict outSum,
    size_t * __restrict outNonZero
) {
    if (count == 0) {
        *outMin = INFINITY; *outMax = -INFINITY; *outSum = 0.0; *outNonZero = 0;
        return;
    }

    const __fp16 *fp = (const __fp16 *)halfData;
    float32x4_t vMin = vdupq_n_f32(INFINITY);
    float32x4_t vMax = vdupq_n_f32(-INFINITY);
    const float32x4_t vEps = vdupq_n_f32(1e-6f);
    double sum = 0.0;
    size_t nonZero = 0;

    size_t i = 0;
    // Block sum in FP32 chunks of 4096 then fold into FP64 to avoid precision drift
    while (i + 8 <= count) {
        size_t blockEnd = i + 4096;
        if (blockEnd > count) blockEnd = count;
        float32x4_t bSum0 = vdupq_n_f32(0.0f);
        float32x4_t bSum1 = vdupq_n_f32(0.0f);
        uint32x4_t  bNZ   = vdupq_n_u32(0);

        for (; i + 8 <= blockEnd; i += 8) {
            float16x8_t h = vld1q_f16(fp + i);
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t hi = vcvt_f32_f16(vget_high_f16(h));

            vMin = vminq_f32(vMin, vminq_f32(lo, hi));
            vMax = vmaxq_f32(vMax, vmaxq_f32(lo, hi));
            bSum0 = vaddq_f32(bSum0, lo);
            bSum1 = vaddq_f32(bSum1, hi);

            uint32x4_t nz0 = vcgtq_f32(vabsq_f32(lo), vEps);
            uint32x4_t nz1 = vcgtq_f32(vabsq_f32(hi), vEps);
            bNZ = vsubq_u32(bNZ, nz0);
            bNZ = vsubq_u32(bNZ, nz1);
        }
        sum += (double)vaddvq_f32(bSum0) + (double)vaddvq_f32(bSum1);
        nonZero += (size_t)vaddvq_u32(bNZ);
    }

    float minV = vminvq_f32(vMin);
    float maxV = vmaxvq_f32(vMax);
    for (; i < count; ++i) {
        float v = (float)fp[i];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
        if (fabsf(v) > 1e-6f) nonZero++;
        sum += (double)v;
    }

    *outMin = minV;
    *outMax = maxV;
    *outSum = sum;
    *outNonZero = nonZero;
}

// ============================================================================
// 4. 4-wide NEON Burial Factor (zero sqrt)
// ============================================================================

float druse_neon_burial_factor(
    float cx, float cy, float cz,
    const float * __restrict posXYZ,
    size_t strideFloats,
    size_t count
) {
    const float32x4_t vcx = vdupq_n_f32(cx);
    const float32x4_t vcy = vdupq_n_f32(cy);
    const float32x4_t vcz = vdupq_n_f32(cz);
    const float32x4_t vLo = vdupq_n_f32(0.25f);  // 0.5^2
    const float32x4_t vHi = vdupq_n_f32(64.0f);  // 8.0^2

    int32x4_t vCnt = vdupq_n_s32(0);
    size_t i = 0;

    if (strideFloats == 4) {
        for (; i + 4 <= count; i += 4) {
            float32x4x4_t p = vld4q_f32(posXYZ + i * 4);
            float32x4_t dx = vsubq_f32(vcx, p.val[0]);
            float32x4_t dy = vsubq_f32(vcy, p.val[1]);
            float32x4_t dz = vsubq_f32(vcz, p.val[2]);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            uint32x4_t hit = vandq_u32(vcgtq_f32(d2, vLo), vcltq_f32(d2, vHi));
            vCnt = vsubq_s32(vCnt, vreinterpretq_s32_u32(hit));
        }
    } else if (strideFloats == 3) {
        for (; i + 4 <= count; i += 4) {
            float32x4x3_t p = vld3q_f32(posXYZ + i * 3);
            float32x4_t dx = vsubq_f32(vcx, p.val[0]);
            float32x4_t dy = vsubq_f32(vcy, p.val[1]);
            float32x4_t dz = vsubq_f32(vcz, p.val[2]);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            uint32x4_t hit = vandq_u32(vcgtq_f32(d2, vLo), vcltq_f32(d2, vHi));
            vCnt = vsubq_s32(vCnt, vreinterpretq_s32_u32(hit));
        }
    }

    int32_t cnt = vaddvq_s32(vCnt);
    for (; i < count; ++i) {
        const float *p = posXYZ + i * strideFloats;
        float dx = cx - p[0], dy = cy - p[1], dz = cz - p[2];
        float d2 = dx*dx + dy*dy + dz*dz;
        if (d2 > 0.25f && d2 < 64.0f) cnt++;
    }

    float f = (float)cnt / 70.0f;
    if (f < 0.15f) f = 0.15f;
    if (f > 1.0f)  f = 1.0f;
    return f;
}

// ============================================================================
// 5. Batch 4-wide NEON Drusina Contacting-Residue Site Priors
// ============================================================================

void druse_neon_drusina_site_priors(
    float pocketCx, float pocketCy, float pocketCz,
    float kT,
    const float * __restrict resAtomX, const float * __restrict resAtomY, const float * __restrict resAtomZ,
    const int32_t * __restrict resOffsets,
    const float * __restrict resCtrX, const float * __restrict resCtrY, const float * __restrict resCtrZ,
    const float * __restrict resRad,
    const float * __restrict resSumX, const float * __restrict resSumY, const float * __restrict resSumZ,
    const float * __restrict resCount,
    size_t nRes,
    const float * __restrict posesXYZ,
    size_t nPoses,
    size_t nLig,
    float * __restrict outPriors
) {
    if (nPoses == 0 || nLig == 0 || nRes == 0) {
        for (size_t p = 0; p < nPoses; ++p) outPriors[p] = 0.0f;
        return;
    }

    float *relX = (float *)malloc(nLig * 3 * sizeof(float));
    if (!relX) return;
    float *relY = relX + nLig;
    float *relZ = relX + 2 * nLig;

    for (size_t pose = 0; pose < nPoses; ++pose) {
        const float *pts = posesXYZ + pose * nLig * 3;
        float cx = 0.0f, cy = 0.0f, cz = 0.0f;
        for (size_t k = 0; k < nLig; ++k) {
            float rx = pts[3*k]   - pocketCx;
            float ry = pts[3*k+1] - pocketCy;
            float rz = pts[3*k+2] - pocketCz;
            relX[k] = rx; relY[k] = ry; relZ[k] = rz;
            cx += rx; cy += ry; cz += rz;
        }
        float invN = 1.0f / (float)nLig;
        cx *= invN; cy *= invN; cz *= invN;
        float dCent = sqrtf(cx*cx + cy*cy + cz*cz);

        float ligMaxR2 = 0.0f;
        for (size_t k = 0; k < nLig; ++k) {
            float dx = relX[k] - cx, dy = relY[k] - cy, dz = relZ[k] - cz;
            float r2 = dx*dx + dy*dy + dz*dz;
            if (r2 > ligMaxR2) ligMaxR2 = r2;
        }
        float ligRad = sqrtf(ligMaxR2);

        float nearSx = 0, nearSy = 0, nearSz = 0, nearW = 0;
        float farSx  = 0, farSy  = 0, farSz  = 0, farW  = 0;

        for (size_t r = 0; r < nRes; ++r) {
            float cdx = resCtrX[r] - cx, cdy = resCtrY[r] - cy, cdz = resCtrZ[r] - cz;
            float cullLim = resRad[r] + ligRad + 11.0f;
            if (cdx*cdx + cdy*cdy + cdz*cdz >= cullLim * cullLim) continue;

            int32_t aStart = resOffsets[r], aEnd = resOffsets[r + 1];
            float32x4_t vClosest2 = vdupq_n_f32(121.0f);
            float closest2 = 121.0f;

            for (int32_t a = aStart; a < aEnd; ++a) {
                float32x4_t vpx = vdupq_n_f32(resAtomX[a]);
                float32x4_t vpy = vdupq_n_f32(resAtomY[a]);
                float32x4_t vpz = vdupq_n_f32(resAtomZ[a]);
                size_t k = 0;
                for (; k + 4 <= nLig; k += 4) {
                    float32x4_t dx = vsubq_f32(vpx, vld1q_f32(relX + k));
                    float32x4_t dy = vsubq_f32(vpy, vld1q_f32(relY + k));
                    float32x4_t dz = vsubq_f32(vpz, vld1q_f32(relZ + k));
                    float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    vClosest2 = vminq_f32(vClosest2, d2);
                }
                for (; k < nLig; ++k) {
                    float dx = resAtomX[a] - relX[k], dy = resAtomY[a] - relY[k], dz = resAtomZ[a] - relZ[k];
                    float d2 = dx*dx + dy*dy + dz*dz;
                    if (d2 < closest2) closest2 = d2;
                }
            }
            float vmin = vminvq_f32(vClosest2);
            if (vmin < closest2) closest2 = vmin;
            if (closest2 >= 121.0f) continue;

            float d = sqrtf(closest2);
            float wn = (9.0f - d) * 0.25f;
            if (wn < 0.0f) wn = 0.0f; else if (wn > 1.0f) wn = 1.0f;
            float wf = (11.0f - d) * 0.20f;
            if (wf < 0.0f) wf = 0.0f; else if (wf > 1.0f) wf = 1.0f;

            if (wn > 0.0f) {
                nearSx += wn * resSumX[r]; nearSy += wn * resSumY[r]; nearSz += wn * resSumZ[r];
                nearW  += wn * resCount[r];
            }
            if (wf > 0.0f) {
                farSx += wf * resSumX[r]; farSy += wf * resSumY[r]; farSz += wf * resSumZ[r];
                farW  += wf * resCount[r];
            }
        }

        float rNear = (nearW > 0.0f) ? sqrtf(nearSx*nearSx + nearSy*nearSy + nearSz*nearSz) / (nearW > 0.01f ? nearW : 0.01f) : (dCent + 2.0f);
        float rFar  = (farW  > 0.0f) ? sqrtf(farSx*farSx + farSy*farSy + farSz*farSz) / (farW > 0.01f ? farW : 0.01f) : (dCent + 2.0f);
        float radius = 0.5f * (rNear + rFar);
        outPriors[pose] = 2.25f * kT * logf(1.0f + radius * radius);
    }

    free(relX);
}

// ============================================================================
// 6. Flat CSR 3D Uniform Grid + 4-wide NEON DBSCAN Clustering
// ============================================================================

int32_t druse_neon_dbscan_3d(
    const float * __restrict ptsXYZ,
    size_t strideFloats,
    size_t count,
    float eps,
    int32_t minPts,
    int32_t * __restrict outLabels
) {
    if (count == 0) return 0;
    const float invCell = 1.0f / (eps > 1e-6f ? eps : 1e-6f);
    const float eps2 = eps * eps;

    // Bounding box
    float minX = ptsXYZ[0], minY = ptsXYZ[1], minZ = ptsXYZ[2];
    float maxX = minX, maxY = minY, maxZ = minZ;
    for (size_t i = 1; i < count; ++i) {
        const float *p = ptsXYZ + i * strideFloats;
        if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
        if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
        if (p[2] < minZ) minZ = p[2]; if (p[2] > maxZ) maxZ = p[2];
    }

    double spanX = ((double)maxX - (double)minX) * (double)invCell;
    double spanY = ((double)maxY - (double)minY) * (double)invCell;
    double spanZ = ((double)maxZ - (double)minZ) * (double)invCell;
    int32_t nx = 0, ny = 0, nz = 0;
    size_t nCells = (size_t)1048577;
    if (isfinite(spanX) && isfinite(spanY) && isfinite(spanZ) &&
        spanX >= 0.0 && spanY >= 0.0 && spanZ >= 0.0 &&
        spanX < 65536.0 && spanY < 65536.0 && spanZ < 65536.0) {
        nx = (int32_t)floor(spanX) + 1;
        ny = (int32_t)floor(spanY) + 1;
        nz = (int32_t)floor(spanZ) + 1;
        double totalCells = (double)nx * (double)ny * (double)nz;
        if (totalCells <= 1048576.0) {
            nCells = (size_t)nx * (size_t)ny * (size_t)nz;
        }
    }

    // Guard against degenerate huge bounding boxes -> direct fallback capped at 1M cells
    int useDirectGrid = (nCells <= 1048576);
    if (!useDirectGrid) {
        // Fallback O(N^2) NEON for sparse huge extents (rare)
        float *sx = (float *)malloc(count * 3 * sizeof(float));
        int32_t *queue = (int32_t *)malloc(count * sizeof(int32_t));
        int32_t *nbBuf = (int32_t *)malloc(count * sizeof(int32_t));
        uint8_t *inQueue = (uint8_t *)calloc(count, 1);
        if (!sx || !queue || !nbBuf || !inQueue) {
            free(sx); free(queue); free(nbBuf); free(inQueue); return 0;
        }
        float *sy = sx + count, *sz = sx + 2 * count;
        for (size_t i = 0; i < count; ++i) {
            const float *p = ptsXYZ + i * strideFloats;
            sx[i] = p[0]; sy[i] = p[1]; sz[i] = p[2];
            outLabels[i] = -2;
        }
        int32_t clusterId = 0;
        const float32x4_t vEps2 = vdupq_n_f32(eps2);
        for (size_t i = 0; i < count; ++i) {
            if (outLabels[i] != -2) continue;
            size_t nNb = 0;
            float32x4_t vx = vdupq_n_f32(sx[i]), vy = vdupq_n_f32(sy[i]), vz = vdupq_n_f32(sz[i]);
            size_t j = 0;
            for (; j + 4 <= count; j += 4) {
                float32x4_t dx = vsubq_f32(vx, vld1q_f32(sx + j));
                float32x4_t dy = vsubq_f32(vy, vld1q_f32(sy + j));
                float32x4_t dz = vsubq_f32(vz, vld1q_f32(sz + j));
                uint32x4_t hit = vcleq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz), vEps2);
                if (vmaxvq_u32(hit) != 0) {
                    uint32_t m[4]; vst1q_u32(m, hit);
                    for (int l = 0; l < 4; ++l) if (m[l]) nbBuf[nNb++] = (int32_t)(j + (size_t)l);
                }
            }
            for (; j < count; ++j) {
                float dx = sx[i]-sx[j], dy = sy[i]-sy[j], dz = sz[i]-sz[j];
                if (dx*dx+dy*dy+dz*dz <= eps2) nbBuf[nNb++] = (int32_t)j;
            }
            if ((int32_t)nNb < minPts) { outLabels[i] = -1; continue; }
            int32_t cid = clusterId++;
            outLabels[i] = cid;
            inQueue[i] = 1;
            size_t qHead = 0, qTail = 0;
            for (size_t k = 0; k < nNb; ++k) {
                int32_t v = nbBuf[k];
                if (!inQueue[v]) { inQueue[v] = 1; queue[qTail++] = v; }
            }
            while (qHead < qTail) {
                int32_t u = queue[qHead++];
                if (outLabels[u] == -1) { outLabels[u] = cid; continue; }
                if (outLabels[u] != -2) continue;
                outLabels[u] = cid;
                size_t uNb = 0;
                float32x4_t ux = vdupq_n_f32(sx[u]), uy = vdupq_n_f32(sy[u]), uz = vdupq_n_f32(sz[u]);
                size_t jj = 0;
                for (; jj + 4 <= count; jj += 4) {
                    float32x4_t dx = vsubq_f32(ux, vld1q_f32(sx + jj));
                    float32x4_t dy = vsubq_f32(uy, vld1q_f32(sy + jj));
                    float32x4_t dz = vsubq_f32(uz, vld1q_f32(sz + jj));
                    uint32x4_t hit = vcleq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz), vEps2);
                    if (vmaxvq_u32(hit) != 0) {
                        uint32_t m[4]; vst1q_u32(m, hit);
                        for (int l = 0; l < 4; ++l) if (m[l]) nbBuf[uNb++] = (int32_t)(jj + (size_t)l);
                    }
                }
                for (; jj < count; ++jj) {
                    float dx = sx[u]-sx[jj], dy = sy[u]-sy[jj], dz = sz[u]-sz[jj];
                    if (dx*dx+dy*dy+dz*dz <= eps2) nbBuf[uNb++] = (int32_t)jj;
                }
                if ((int32_t)uNb >= minPts) {
                    for (size_t k = 0; k < uNb; ++k) {
                        int32_t v = nbBuf[k];
                        if (!inQueue[v] && (outLabels[v] == -2 || outLabels[v] == -1)) {
                            inQueue[v] = 1;
                            if (qTail < count) queue[qTail++] = v;
                        }
                    }
                }
            }
        }
        free(sx); free(queue); free(nbBuf); free(inQueue);
        return clusterId;
    }

    // Counting-sort points into CSR 3D uniform grid (SoA sorted by cell!)
    int32_t *cellStart = (int32_t *)calloc(nCells + 1, sizeof(int32_t));
    int32_t *cellCursor = (int32_t *)malloc(nCells * sizeof(int32_t));
    int32_t *ptCell = (int32_t *)malloc(count * sizeof(int32_t));
    int32_t *sortedOrig = (int32_t *)malloc(count * sizeof(int32_t));
    float *sx = (float *)malloc(count * 3 * sizeof(float));
    int32_t *queue = (int32_t *)malloc(count * sizeof(int32_t));
    int32_t *nbBuf = (int32_t *)malloc(count * sizeof(int32_t));
    uint8_t *inQueue = (uint8_t *)calloc(count, 1);

    if (!cellStart || !cellCursor || !ptCell || !sortedOrig || !sx || !queue || !nbBuf || !inQueue) {
        free(cellStart); free(cellCursor); free(ptCell); free(sortedOrig);
        free(sx); free(queue); free(nbBuf); free(inQueue);
        return 0;
    }
    float *sy = sx + count;
    float *sz = sx + 2 * count;

    for (size_t i = 0; i < count; ++i) {
        const float *p = ptsXYZ + i * strideFloats;
        int32_t cx = (int32_t)floorf((p[0] - minX) * invCell);
        int32_t cy = (int32_t)floorf((p[1] - minY) * invCell);
        int32_t cz = (int32_t)floorf((p[2] - minZ) * invCell);
        if (cx < 0) cx = 0; else if (cx >= nx) cx = nx - 1;
        if (cy < 0) cy = 0; else if (cy >= ny) cy = ny - 1;
        if (cz < 0) cz = 0; else if (cz >= nz) cz = nz - 1;
        int32_t cid = (cz * ny + cy) * nx + cx;
        ptCell[i] = cid;
        cellStart[cid + 1]++;
    }
    for (size_t c = 0; c < nCells; ++c) {
        cellStart[c + 1] += cellStart[c];
        cellCursor[c] = cellStart[c];
    }
    for (size_t i = 0; i < count; ++i) {
        int32_t cid = ptCell[i];
        int32_t dst = cellCursor[cid]++;
        const float *p = ptsXYZ + i * strideFloats;
        sx[dst] = p[0]; sy[dst] = p[1]; sz[dst] = p[2];
        sortedOrig[dst] = (int32_t)i;
        outLabels[i] = -2;
    }

    // Store sorted-index -> original-index labels in separate array or directly in outLabels[sortedOrig[s]]
    int32_t *origToSorted = ptCell; // reuse buffer
    for (size_t s = 0; s < count; ++s) origToSorted[sortedOrig[s]] = (int32_t)s;

    const float32x4_t vEps2 = vdupq_n_f32(eps2);
    int32_t clusterId = 0;

    // Query helper macro/block using 27-cell CSR scan with 4-wide NEON
    size_t (^findNeighbors)(int32_t) = ^(int32_t origIdx) {
        int32_t sIdx = origToSorted[origIdx];
        float px = sx[sIdx], py = sy[sIdx], pz = sz[sIdx];
        int32_t cx0 = (int32_t)floorf((px - minX) * invCell);
        int32_t cy0 = (int32_t)floorf((py - minY) * invCell);
        int32_t cz0 = (int32_t)floorf((pz - minZ) * invCell);
        int32_t xLo = cx0 > 0 ? cx0 - 1 : 0, xHi = cx0 + 1 < nx ? cx0 + 1 : nx - 1;
        int32_t yLo = cy0 > 0 ? cy0 - 1 : 0, yHi = cy0 + 1 < ny ? cy0 + 1 : ny - 1;
        int32_t zLo = cz0 > 0 ? cz0 - 1 : 0, zHi = cz0 + 1 < nz ? cz0 + 1 : nz - 1;

        float32x4_t vpx = vdupq_n_f32(px), vpy = vdupq_n_f32(py), vpz = vdupq_n_f32(pz);
        size_t nNb = 0;

        for (int32_t cz = zLo; cz <= zHi; ++cz) {
            int32_t zOff = cz * ny;
            for (int32_t cy = yLo; cy <= yHi; ++cy) {
                int32_t rowStart = cellStart[(zOff + cy) * nx + xLo];
                int32_t rowEnd   = cellStart[(zOff + cy) * nx + xHi + 1];
                int32_t k = rowStart;
                for (; k + 4 <= rowEnd; k += 4) {
                    float32x4_t dx = vsubq_f32(vpx, vld1q_f32(sx + k));
                    float32x4_t dy = vsubq_f32(vpy, vld1q_f32(sy + k));
                    float32x4_t dz = vsubq_f32(vpz, vld1q_f32(sz + k));
                    float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    uint32x4_t hit = vcleq_f32(d2, vEps2);
                    if (vmaxvq_u32(hit) != 0) {
                        uint32_t m[4]; vst1q_u32(m, hit);
                        for (int l = 0; l < 4; ++l) {
                            if (m[l]) nbBuf[nNb++] = sortedOrig[k + l];
                        }
                    }
                }
                for (; k < rowEnd; ++k) {
                    float dx = px - sx[k], dy = py - sy[k], dz = pz - sz[k];
                    if (dx*dx + dy*dy + dz*dz <= eps2) nbBuf[nNb++] = sortedOrig[k];
                }
            }
        }
        return nNb;
    };

    for (size_t i = 0; i < count; ++i) {
        if (outLabels[i] != -2) continue;
        size_t nNb = findNeighbors((int32_t)i);
        if ((int32_t)nNb < minPts) {
            outLabels[i] = -1;
            continue;
        }

        int32_t cid = clusterId++;
        outLabels[i] = cid;
        size_t qHead = 0, qTail = 0;
        for (size_t k = 0; k < nNb; ++k) {
            int32_t v = nbBuf[k];
            if (!inQueue[v] && v != (int32_t)i) {
                inQueue[v] = 1;
                queue[qTail++] = v;
            }
        }

        while (qHead < qTail) {
            int32_t j = queue[qHead++];
            if (outLabels[j] == -1) {
                outLabels[j] = cid;
            }
            if (outLabels[j] != -2) continue;
            outLabels[j] = cid;

            size_t jNb = findNeighbors(j);
            if ((int32_t)jNb >= minPts) {
                for (size_t k = 0; k < jNb; ++k) {
                    int32_t v = nbBuf[k];
                    if (!inQueue[v] && (outLabels[v] == -2 || outLabels[v] == -1)) {
                        inQueue[v] = 1;
                        queue[qTail++] = v;
                    }
                }
            }
        }
    }

    free(cellStart); free(cellCursor); free(ptCell); free(sortedOrig);
    free(sx); free(queue); free(nbBuf); free(inQueue);
    return clusterId;
}

// ============================================================================
// 7. 4-wide NEON Pocket Water H-Bond & Heavy Neighbor Analysis
// ============================================================================

void druse_neon_water_pocket_stats(
    const float * __restrict wx, const float * __restrict wy, const float * __restrict wz, size_t nWaters,
    const float * __restrict polX, const float * __restrict polY, const float * __restrict polZ, size_t nPolar,
    const float * __restrict hvyX, const float * __restrict hvyY, const float * __restrict hvyZ, size_t nHeavy,
    int32_t * __restrict outHBonds,
    int32_t * __restrict outNeighbors
) {
    const float32x4_t vHBLo = vdupq_n_f32(4.84f);   // 2.2^2
    const float32x4_t vHBHi = vdupq_n_f32(12.25f);  // 3.5^2
    const float32x4_t vNbHi = vdupq_n_f32(36.0f);   // 6.0^2

    for (size_t w = 0; w < nWaters; ++w) {
        float32x4_t vwx = vdupq_n_f32(wx[w]);
        float32x4_t vwy = vdupq_n_f32(wy[w]);
        float32x4_t vwz = vdupq_n_f32(wz[w]);

        int32x4_t vHB = vdupq_n_s32(0);
        size_t i = 0;
        for (; i + 4 <= nPolar; i += 4) {
            float32x4_t dx = vsubq_f32(vwx, vld1q_f32(polX + i));
            float32x4_t dy = vsubq_f32(vwy, vld1q_f32(polY + i));
            float32x4_t dz = vsubq_f32(vwz, vld1q_f32(polZ + i));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            uint32x4_t hit = vandq_u32(vcgeq_f32(d2, vHBLo), vcleq_f32(d2, vHBHi));
            vHB = vsubq_s32(vHB, vreinterpretq_s32_u32(hit));
        }
        int32_t hb = vaddvq_s32(vHB);
        for (; i < nPolar; ++i) {
            float dx = wx[w]-polX[i], dy = wy[w]-polY[i], dz = wz[w]-polZ[i];
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 >= 4.84f && d2 <= 12.25f) hb++;
        }

        int32x4_t vNb = vdupq_n_s32(0);
        size_t j = 0;
        for (; j + 4 <= nHeavy; j += 4) {
            float32x4_t dx = vsubq_f32(vwx, vld1q_f32(hvyX + j));
            float32x4_t dy = vsubq_f32(vwy, vld1q_f32(hvyY + j));
            float32x4_t dz = vsubq_f32(vwz, vld1q_f32(hvyZ + j));
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            vNb = vsubq_s32(vNb, vreinterpretq_s32_u32(vcleq_f32(d2, vNbHi)));
        }
        int32_t nb = vaddvq_s32(vNb);
        for (; j < nHeavy; ++j) {
            float dx = wx[w]-hvyX[j], dy = wy[w]-hvyY[j], dz = wz[w]-hvyZ[j];
            if (dx*dx + dy*dy + dz*dz <= 36.0f) nb++;
        }

        outHBonds[w] = hb;
        outNeighbors[w] = nb;
    }
}
