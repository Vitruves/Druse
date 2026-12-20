// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include "QSARHistGBDT.h"

using namespace metal;

static inline uint mix_hash(uint x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static inline bool extra_trees_keep_bin(uint tid, uint numBins, uint extraK, uint seed, uint nodeSlot, uint feat) {
    if (extraK == 0u || numBins <= 2u) return true;
    const uint maxSplit = numBins - 1u;
    if (extraK >= maxSplit) return true;
    uint base = mix_hash(seed ^ (nodeSlot * 2654435761u) ^ (feat * 2246822519u));
    for (uint k = 0u; k < extraK; ++k) {
        uint b = mix_hash(base + k * 0x9E3779B9u) % maxSplit;
        if (b == tid) return true;
    }
    return false;
}

static inline float xgb_leaf_score(float g, float h, float alpha, float lambda) {
    float ag = fabs(g) - alpha;
    if (ag <= 0.0f) return 0.0f;
    return (ag * ag) / (h + lambda);
}

static inline void evaluate_binary_split(
    float g0, float h0, uint c0,
    float gN, float hN, uint cN,
    QSARHistNodeSpan span,
    constant QSARHistParams &params,
    uint feat,
    thread QSARHistSplitCandidate &best
) {
    best.gain = -1.0f;
    best.bestBin = -1;
    best.featIdx = feat;
    best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;

    if (span.count < 2u * params.minSamplesLeaf) return;
    const float parentScore = xgb_leaf_score(span.sumG, span.sumH, params.regAlpha, params.regLambda);

    // Direction 1: NaN -> Left (default when cN == 0)
    {
        const uint lC = c0 + cN;
        const uint rC = span.count - lC;
        if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
            const float lG = g0 + gN;
            const float lH = h0 + hN;
            const float rG = span.sumG - lG;
            const float rH = span.sumH - lH;
            if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                const float gain = 0.5f * (
                    xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                    xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                    parentScore
                ) - params.minSplitGain;
                if (gain > best.gain && gain > 0.0f) {
                    best.gain = gain;
                    best.bestBin = 0;
                    best.leftCount = (lC & QSAR_SPLIT_COUNT_MASK) | QSAR_SPLIT_DEFAULT_LEFT_BIT;
                }
            }
        }
    }

    // Direction 2: NaN -> Right (only needed if missing values are present)
    if (cN > 0u) {
        const uint lC = c0;
        const uint rC = span.count - lC;
        if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
            const float lG = g0;
            const float lH = h0;
            const float rG = span.sumG - lG;
            const float rH = span.sumH - lH;
            if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                const float gain = 0.5f * (
                    xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                    xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                    parentScore
                ) - params.minSplitGain;
                if (gain > best.gain && gain > 0.0f) {
                    best.gain = gain;
                    best.bestBin = 0;
                    best.leftCount = (lC & QSAR_SPLIT_COUNT_MASK);
                }
            }
        }
    }
}

/// Parallel 256-thread SIMD prefix-sum + NaN-aware split argmax.
/// All 256 threads participate; thread 0 writes `outSplits[outIdx]`.
static inline void parallel_scan_and_emit(
    float myG, float myH, uint myC,
    float nanG, float nanH, uint nanC,
    uint numBins,
    QSARHistNodeSpan span,
    constant QSARHistParams &params,
    uint feat,
    uint nodeSlot,
    device QSARHistSplitCandidate *outSplits,
    uint outIdx,
    uint tid,
    uint lane,
    uint sg,
    uint sgSize,
    threadgroup float *sgSumG,
    threadgroup float *sgSumH,
    threadgroup uint *sgSumC,
    threadgroup float *sgBestGain,
    threadgroup int *sgBestBin,
    threadgroup uint *sgBestLeft
) {
    const uint nSG = (QSAR_HIST_MAX_BINS + sgSize - 1u) / sgSize;

    // Exclude NaN bin (255) and out-of-range bins from the ordered prefix sum
    const float vG = (tid < numBins) ? myG : 0.0f;
    const float vH = (tid < numBins) ? myH : 0.0f;
    const uint  vC = (tid < numBins) ? myC : 0u;

    float pG = simd_prefix_inclusive_sum(vG);
    float pH = simd_prefix_inclusive_sum(vH);
    uint  pC = simd_prefix_inclusive_sum(vC);

    if (lane == sgSize - 1u) {
        sgSumG[sg] = pG;
        sgSumH[sg] = pH;
        sgSumC[sg] = pC;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float tG = (lane < nSG) ? sgSumG[lane] : 0.0f;
        float tH = (lane < nSG) ? sgSumH[lane] : 0.0f;
        uint  tC = (lane < nSG) ? sgSumC[lane] : 0u;
        float exG = simd_prefix_exclusive_sum(tG);
        float exH = simd_prefix_exclusive_sum(tH);
        uint  exC = simd_prefix_exclusive_sum(tC);
        if (lane < nSG) {
            sgSumG[lane] = exG;
            sgSumH[lane] = exH;
            sgSumC[lane] = exC;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float leftG = pG + sgSumG[sg];
    const float leftH = pH + sgSumH[sg];
    const uint  leftC = pC + sgSumC[sg];

    float myGain = -1.0f;
    int myBin = -1;
    uint myPackedLeft = QSAR_SPLIT_DEFAULT_LEFT_BIT;

    if (numBins >= 2u && tid + 1u < numBins && span.count >= 2u * params.minSamplesLeaf &&
        extra_trees_keep_bin(tid, numBins, params.extraTrees, params.randSeed, nodeSlot, feat)) {
        const float parentScore = xgb_leaf_score(span.sumG, span.sumH, params.regAlpha, params.regLambda);

        // Direction 1: NaN -> Left
        {
            const uint lC = leftC + nanC;
            const uint rC = span.count - lC;
            if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
                const float lG = leftG + nanG;
                const float lH = leftH + nanH;
                const float rG = span.sumG - lG;
                const float rH = span.sumH - lH;
                if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                    const float gain = 0.5f * (
                        xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                        xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                        parentScore
                    ) - params.minSplitGain;
                    if (gain > myGain && gain > 0.0f) {
                        myGain = gain;
                        myBin = int(tid);
                        myPackedLeft = (lC & QSAR_SPLIT_COUNT_MASK) | QSAR_SPLIT_DEFAULT_LEFT_BIT;
                    }
                }
            }
        }

        // Direction 2: NaN -> Right
        if (nanC > 0u) {
            const uint lC = leftC;
            const uint rC = span.count - lC;
            if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
                const float lG = leftG;
                const float lH = leftH;
                const float rG = span.sumG - lG;
                const float rH = span.sumH - lH;
                if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                    const float gain = 0.5f * (
                        xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                        xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                        parentScore
                    ) - params.minSplitGain;
                    if (gain > myGain && gain > 0.0f) {
                        myGain = gain;
                        myBin = int(tid);
                        myPackedLeft = (lC & QSAR_SPLIT_COUNT_MASK);
                    }
                }
            }
        }
    }

    // Parallel SIMD argmax across 256 threads
    const float sgMax = simd_max(myGain);
    const uint winCand = (myBin >= 0 && myGain == sgMax) ? lane : 64u;
    const uint winLane = simd_min(winCand);
    if (lane == winLane && winLane < 64u) {
        sgBestGain[sg] = myGain;
        sgBestBin[sg] = myBin;
        sgBestLeft[sg] = myPackedLeft;
    } else if (lane == 0u && winLane >= 64u) {
        sgBestGain[sg] = -1.0f;
        sgBestBin[sg] = -1;
        sgBestLeft[sg] = QSAR_SPLIT_DEFAULT_LEFT_BIT;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        QSARHistSplitCandidate best;
        best.gain = -1.0f;
        best.bestBin = -1;
        best.featIdx = feat;
        best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;
        for (uint s = 0u; s < nSG; ++s) {
            if (sgBestBin[s] >= 0 && sgBestGain[s] > best.gain) {
                best.gain = sgBestGain[s];
                best.bestBin = sgBestBin[s];
                best.leftCount = sgBestLeft[s];
            }
        }
        outSplits[outIdx] = best;
    }
}

/// Kernel 1: GPU Histogram Builder + Exact NaN-aware XGBoost Split Finder.
/// - Binary features (numBins == 2, e.g. Morgan ECFP4/6 & MACCS): zero-atomic SIMD reduction!
/// - Continuous features (numBins <= 255 + bin 255 NaN): coalesced threadgroup histogram +
///   parallel 256-thread SIMD prefix-sum & argmax!
/// - Optionally writes histograms to `histPool` for sibling Histogram Subtraction.
kernel void qsarHistBestSplit(
    constant QSARHistParams &params           [[buffer(0)]],
    device const uint8_t *binnedX             [[buffer(1)]],
    device const uint32_t *rowIndices         [[buffer(2)]],
    device const float *grads                 [[buffer(3)]],
    device const float *hess                  [[buffer(4)]],
    device const uint32_t *candidateFeats     [[buffer(5)]],
    device const uint8_t *featureNumBins      [[buffer(6)]],
    device const QSARHistNodeSpan *nodeSpans  [[buffer(7)]],
    device QSARHistSplitCandidate *outSplits  [[buffer(8)]],
    device QSARHistBin *histPool              [[buffer(9)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]],
    uint sg                                   [[simdgroup_index_in_threadgroup]],
    uint sgSize                               [[threads_per_simdgroup]]
) {
    const uint candSlot = tgid.x;
    const uint nodeSlot = tgid.y;
    if (candSlot >= params.nCandidateFeats || nodeSlot >= params.nNodes) return;

    const uint feat = candidateFeats[candSlot];
    const QSARHistNodeSpan span = nodeSpans[nodeSlot];
    const uint numBins = uint(featureNumBins[feat]);
    const uint outIdx = nodeSlot * params.nCandidateFeats + candSlot;
    const uint nSG = (QSAR_HIST_MAX_BINS + sgSize - 1u) / sgSize;

    threadgroup float sgSumG[32];
    threadgroup float sgSumH[32];
    threadgroup uint  sgSumC[32];

    // -----------------------------------------------------------------------
    // FAST PATH: Binary feature (ECFP4/6 / MACCS) -> ZERO atomics!
    // -----------------------------------------------------------------------
    if (numBins == 2u) {
        float g0 = 0.0f, h0 = 0.0f;
        uint  c0 = 0u;
        float g1 = 0.0f, h1 = 0.0f;
        uint  c1 = 0u;
        float gN = 0.0f, hN = 0.0f;
        uint  cN = 0u;

        if (span.rowEnd > span.rowStart) {
            const ulong featOffset = ulong(feat) * ulong(params.nSamples);
            for (uint pos = span.rowStart + tid; pos < span.rowEnd; pos += QSAR_HIST_MAX_BINS) {
                const uint r = rowIndices[pos];
                const uint b = uint(binnedX[featOffset + ulong(r)]);
                const float gr = grads[r];
                const float hr = hess[r];
                if (b == 0u) {
                    g0 += gr; h0 += hr; c0 += 1u;
                } else if (b == 1u) {
                    g1 += gr; h1 += hr; c1 += 1u;
                } else {
                    gN += gr; hN += hr; cN += 1u;
                }
            }
        }

        // Reduce across simdgroup in registers
        g0 = simd_sum(g0); h0 = simd_sum(h0); c0 = simd_sum(c0);
        g1 = simd_sum(g1); h1 = simd_sum(h1); c1 = simd_sum(c1);
        gN = simd_sum(gN); hN = simd_sum(hN); cN = simd_sum(cN);

        threadgroup float sgG1[32], sgH1[32], sgGN[32], sgHN[32];
        threadgroup uint  sgC1[32], sgCN[32];

        if (lane == 0u) {
            sgSumG[sg] = g0; sgSumH[sg] = h0; sgSumC[sg] = c0;
            sgG1[sg] = g1;   sgH1[sg] = h1;   sgC1[sg] = c1;
            sgGN[sg] = gN;   sgHN[sg] = hN;   sgCN[sg] = cN;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float tg0 = 0.0f, th0 = 0.0f; uint tc0 = 0u;
            float tg1 = 0.0f, th1 = 0.0f; uint tc1 = 0u;
            float tgN = 0.0f, thN = 0.0f; uint tcN = 0u;
            for (uint s = 0u; s < nSG; ++s) {
                tg0 += sgSumG[s]; th0 += sgSumH[s]; tc0 += sgSumC[s];
                tg1 += sgG1[s];   th1 += sgH1[s];   tc1 += sgC1[s];
                tgN += sgGN[s];   thN += sgHN[s];   tcN += sgCN[s];
            }

            if (params.useHistPool != 0u) {
                const ulong poolBase = (ulong(span.histSlot) * ulong(params.histStrideFeats) + ulong(candSlot)) * ulong(QSAR_HIST_MAX_BINS);
                histPool[poolBase + 0u] = QSARHistBin{ tg0, th0, tc0, 0u };
                histPool[poolBase + 1u] = QSARHistBin{ tg1, th1, tc1, 0u };
                histPool[poolBase + QSAR_HIST_NAN_BIN] = QSARHistBin{ tgN, thN, tcN, 0u };
            }

            QSARHistSplitCandidate best;
            evaluate_binary_split(tg0, th0, tc0, tgN, thN, tcN, span, params, feat, best);
            outSplits[outIdx] = best;
        }
        return;
    }

    // -----------------------------------------------------------------------
    // CONTINUOUS PATH: <= 255 quantile bins + bin 255 for NaN
    // Uses 1-cycle hardware integer atomics (fixed-point scaled) -> zero CAS loops!
    // -----------------------------------------------------------------------
    threadgroup atomic_int  histG[QSAR_HIST_MAX_BINS];
    threadgroup atomic_int  histH[QSAR_HIST_MAX_BINS];
    threadgroup atomic_uint histC[QSAR_HIST_MAX_BINS];
    threadgroup float sgBestGain[32];
    threadgroup int   sgBestBin[32];
    threadgroup uint  sgBestLeft[32];

    atomic_store_explicit(&histG[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&histH[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&histC[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (numBins >= 2u && span.rowEnd > span.rowStart) {
        const ulong featOffset = ulong(feat) * ulong(params.nSamples);
        const float gScale = params.gradScale;
        const float hScale = params.hessScale;
        // 1-slot register coalescing + 1-cycle hardware atomic_int addition
        uint lastBin = 0xFFFFFFFFu;
        float accG = 0.0f;
        float accH = 0.0f;
        uint  accC = 0u;

        for (uint pos = span.rowStart + tid; pos < span.rowEnd; pos += QSAR_HIST_MAX_BINS) {
            const uint r = rowIndices[pos];
            const uint b = uint(binnedX[featOffset + ulong(r)]);
            const float gr = grads[r];
            const float hr = hess[r];
            if (b == lastBin) {
                accG += gr;
                accH += hr;
                accC += 1u;
            } else {
                if (accC > 0u) {
                    atomic_fetch_add_explicit(&histG[lastBin], int(rint(accG * gScale)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&histH[lastBin], int(rint(accH * hScale)), memory_order_relaxed);
                    atomic_fetch_add_explicit(&histC[lastBin], accC, memory_order_relaxed);
                }
                lastBin = b;
                accG = gr;
                accH = hr;
                accC = 1u;
            }
        }
        if (accC > 0u) {
            atomic_fetch_add_explicit(&histG[lastBin], int(rint(accG * gScale)), memory_order_relaxed);
            atomic_fetch_add_explicit(&histH[lastBin], int(rint(accH * hScale)), memory_order_relaxed);
            atomic_fetch_add_explicit(&histC[lastBin], accC, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float myG = float(atomic_load_explicit(&histG[tid], memory_order_relaxed)) * params.invGradScale;
    const float myH = max(0.0f, float(atomic_load_explicit(&histH[tid], memory_order_relaxed)) * params.invHessScale);
    const uint  myC = atomic_load_explicit(&histC[tid], memory_order_relaxed);

    if (params.useHistPool != 0u) {
        const ulong poolBase = (ulong(span.histSlot) * ulong(params.histStrideFeats) + ulong(candSlot)) * ulong(QSAR_HIST_MAX_BINS);
        histPool[poolBase + ulong(tid)] = QSARHistBin{ myG, myH, myC, 0u };
    }

    const float nanG = float(atomic_load_explicit(&histG[QSAR_HIST_NAN_BIN], memory_order_relaxed)) * params.invGradScale;
    const float nanH = max(0.0f, float(atomic_load_explicit(&histH[QSAR_HIST_NAN_BIN], memory_order_relaxed)) * params.invHessScale);
    const uint  nanC = atomic_load_explicit(&histC[QSAR_HIST_NAN_BIN], memory_order_relaxed);

    parallel_scan_and_emit(
        myG, myH, myC, nanG, nanH, nanC,
        numBins, span, params, feat, nodeSlot, outSplits, outIdx,
        tid, lane, sg, sgSize,
        sgSumG, sgSumH, sgSumC, sgBestGain, sgBestBin, sgBestLeft
    );
}

/// Kernel 2: In-Place Histogram Subtraction + Parallel Split Finder.
/// Computes hist[histSlot] = hist[parentSlot] - hist[siblingSlot] without reading binnedX/grads/hess!
/// Supports in-place subtraction (histSlot == parentSlot).
kernel void qsarHistSubtractAndSplit(
    constant QSARHistParams &params           [[buffer(0)]],
    device const uint32_t *candidateFeats     [[buffer(1)]],
    device const uint8_t *featureNumBins      [[buffer(2)]],
    device const QSARHistNodeSpan *nodeSpans  [[buffer(3)]],
    device QSARHistSplitCandidate *outSplits  [[buffer(4)]],
    device QSARHistBin *histPool              [[buffer(5)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]],
    uint sg                                   [[simdgroup_index_in_threadgroup]],
    uint sgSize                               [[threads_per_simdgroup]]
) {
    const uint candSlot = tgid.x;
    const uint nodeSlot = tgid.y;
    if (candSlot >= params.nCandidateFeats || nodeSlot >= params.nNodes) return;

    const uint feat = candidateFeats[candSlot];
    const QSARHistNodeSpan span = nodeSpans[nodeSlot];
    const uint numBins = uint(featureNumBins[feat]);
    const uint outIdx = nodeSlot * params.nCandidateFeats + candSlot;

    const ulong stride = ulong(params.histStrideFeats) * ulong(QSAR_HIST_MAX_BINS);
    const ulong featOff = ulong(candSlot) * ulong(QSAR_HIST_MAX_BINS);
    const ulong dstBase = ulong(span.histSlot) * stride + featOff;
    const ulong parBase = ulong(span.parentSlot) * stride + featOff;
    const ulong sibBase = ulong(span.siblingSlot) * stride + featOff;

    // Fast path for binary features: touch only bins 0, 1, 255
    if (numBins == 2u) {
        if (tid == 0u) {
            QSARHistBin b0 = histPool[parBase + 0u];
            QSARHistBin s0 = histPool[sibBase + 0u];
            b0.g -= s0.g; b0.h = max(0.0f, b0.h - s0.h); b0.c = (b0.c >= s0.c) ? (b0.c - s0.c) : 0u;
            histPool[dstBase + 0u] = b0;

            QSARHistBin b1 = histPool[parBase + 1u];
            QSARHistBin s1 = histPool[sibBase + 1u];
            b1.g -= s1.g; b1.h = max(0.0f, b1.h - s1.h); b1.c = (b1.c >= s1.c) ? (b1.c - s1.c) : 0u;
            histPool[dstBase + 1u] = b1;

            QSARHistBin bN = histPool[parBase + QSAR_HIST_NAN_BIN];
            QSARHistBin sN = histPool[sibBase + QSAR_HIST_NAN_BIN];
            bN.g -= sN.g; bN.h = max(0.0f, bN.h - sN.h); bN.c = (bN.c >= sN.c) ? (bN.c - sN.c) : 0u;
            histPool[dstBase + QSAR_HIST_NAN_BIN] = bN;

            QSARHistSplitCandidate best;
            evaluate_binary_split(b0.g, b0.h, b0.c, bN.g, bN.h, bN.c, span, params, feat, best);
            outSplits[outIdx] = best;
        }
        return;
    }

    threadgroup float sgSumG[32];
    threadgroup float sgSumH[32];
    threadgroup uint  sgSumC[32];
    threadgroup float sgBestGain[32];
    threadgroup int   sgBestBin[32];
    threadgroup uint  sgBestLeft[32];
    threadgroup float tgNanG;
    threadgroup float tgNanH;
    threadgroup uint  tgNanC;

    QSARHistBin pBin = histPool[parBase + ulong(tid)];
    QSARHistBin sBin = histPool[sibBase + ulong(tid)];

    const float myG = pBin.g - sBin.g;
    const float myH = max(0.0f, pBin.h - sBin.h);
    const uint  myC = (pBin.c >= sBin.c) ? (pBin.c - sBin.c) : 0u;

    // Lane 255 already holds the NaN bin (QSAR_HIST_NAN_BIN == 255): broadcast via
    // threadgroup SRAM instead of 256 global reads + a full mem_device barrier.
    if (tid == QSAR_HIST_NAN_BIN) {
        tgNanG = myG;
        tgNanH = myH;
        tgNanC = myC;
    }
    histPool[dstBase + ulong(tid)] = QSARHistBin{ myG, myH, myC, 0u };
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float nanG = tgNanG;
    const float nanH = tgNanH;
    const uint  nanC = tgNanC;

    parallel_scan_and_emit(
        myG, myH, myC, nanG, nanH, nanC,
        numBins, span, params, feat, nodeSlot, outSplits, outIdx,
        tid, lane, sg, sgSize,
        sgSumG, sgSumH, sgSumC, sgBestGain, sgBestBin, sgBestLeft
    );
}

/// Kernel 3: CatBoost-style Symmetric Oblivious Tree Level Split Finder.
/// Grid: (nCandidateFeats, 1, 1) threadgroups of 256 threads.
/// Sums split gains across ALL `params.nNodes` leaves at the current depth for every bin
/// in parallel, emitting one optimal `(feat, bestBin, defaultLeft)` per candidate feature.
kernel void qsarHistObliviousReduce(
    constant QSARHistParams &params           [[buffer(0)]],
    device const uint32_t *candidateFeats     [[buffer(1)]],
    device const uint8_t *featureNumBins      [[buffer(2)]],
    device const QSARHistNodeSpan *nodeSpans  [[buffer(3)]],
    device QSARHistSplitCandidate *outSplits  [[buffer(4)]],
    device const QSARHistBin *histPool        [[buffer(5)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]],
    uint sg                                   [[simdgroup_index_in_threadgroup]],
    uint sgSize                               [[threads_per_simdgroup]]
) {
    const uint candSlot = tgid.x;
    if (candSlot >= params.nCandidateFeats) return;

    const uint feat = candidateFeats[candSlot];
    const uint numBins = uint(featureNumBins[feat]);
    const uint nSG = (QSAR_HIST_MAX_BINS + sgSize - 1u) / sgSize;
    const ulong stride = ulong(params.histStrideFeats) * ulong(QSAR_HIST_MAX_BINS);
    const ulong featOff = ulong(candSlot) * ulong(QSAR_HIST_MAX_BINS);

    // Fast path for binary features (ECFP4/6 & MACCS): only 1 split (bin 0).
    // Parallelize across all `params.nNodes` leaves using all 256 threads + SIMD reductions
    // instead of running serially on tid == 0.
    if (numBins == 2u) {
        threadgroup float sgLeft[8];
        threadgroup float sgRight[8];
        threadgroup uint  sgFlags[8]; // bit 0: validLeft, bit 1: validRight, bit 2: anyNaN

        float laneLeft = 0.0f;
        float laneRight = 0.0f;
        uint laneFlags = 0u;

        for (uint m = tid; m < params.nNodes; m += QSAR_HIST_MAX_BINS) {
            const QSARHistNodeSpan span = nodeSpans[m];
            if (span.count < 2u * params.minSamplesLeaf) continue;
            const ulong base = ulong(span.histSlot) * stride + featOff;
            const QSARHistBin b0 = histPool[base + 0u];
            const QSARHistBin bN = histPool[base + QSAR_HIST_NAN_BIN];
            if (bN.c > 0u) laneFlags |= 4u;
            const float parentScore = xgb_leaf_score(span.sumG, span.sumH, params.regAlpha, params.regLambda);

            // NaN -> Left
            {
                const uint lC = b0.c + bN.c;
                const uint rC = span.count - lC;
                if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
                    const float lG = b0.g + bN.g;
                    const float lH = b0.h + bN.h;
                    const float rG = span.sumG - lG;
                    const float rH = span.sumH - lH;
                    if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                        const float g = 0.5f * (
                            xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                            xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                            parentScore
                        ) - params.minSplitGain;
                        if (g > 0.0f) {
                            laneLeft += g;
                            laneFlags |= 1u;
                            if (bN.c == 0u) {
                                laneRight += g;
                                laneFlags |= 2u;
                            }
                        }
                    }
                }
            }
            // NaN -> Right
            if (bN.c > 0u) {
                const uint lC = b0.c;
                const uint rC = span.count - lC;
                if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
                    const float lG = b0.g;
                    const float lH = b0.h;
                    const float rG = span.sumG - lG;
                    const float rH = span.sumH - lH;
                    if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                        const float g = 0.5f * (
                            xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                            xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                            parentScore
                        ) - params.minSplitGain;
                        if (g > 0.0f) { laneRight += g; laneFlags |= 2u; }
                    }
                }
            }
        }

        float sL = simd_sum(laneLeft);
        float sR = simd_sum(laneRight);
        uint  sF = simd_or(laneFlags);
        if (lane == 0u) {
            sgLeft[sg] = sL;
            sgRight[sg] = sR;
            sgFlags[sg] = sF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float totalLeft = 0.0f;
            float totalRight = 0.0f;
            uint flags = 0u;
            for (uint s = 0u; s < nSG; ++s) {
                totalLeft += sgLeft[s];
                totalRight += sgRight[s];
                flags |= sgFlags[s];
            }
            QSARHistSplitCandidate best;
            best.gain = -1.0f;
            best.bestBin = -1;
            best.featIdx = feat;
            best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;
            if ((flags & 1u) != 0u && totalLeft > 0.0f) {
                best.gain = totalLeft;
                best.bestBin = 0;
                best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;
            }
            if ((flags & 4u) != 0u && (flags & 2u) != 0u && totalRight > best.gain && totalRight > 0.0f) {
                best.gain = totalRight;
                best.bestBin = 0;
                best.leftCount = 0u;
            }
            outSplits[candSlot] = best;
        }
        return;
    }

    threadgroup float sgSumG[32];
    threadgroup float sgSumH[32];
    threadgroup uint  sgSumC[32];
    threadgroup float sgBestGain[32];
    threadgroup int   sgBestBin[32];
    threadgroup uint  sgBestLeft[32];

    float totalGainLeft = 0.0f;
    float totalGainRight = 0.0f;
    uint anyValidLeft = 0u;
    uint anyValidRight = 0u;
    uint anyNaN = 0u;

    const bool binAllowed = (numBins >= 2u && tid + 1u < numBins) &&
        extra_trees_keep_bin(tid, numBins, params.extraTrees, params.randSeed, 0u, feat);

    for (uint m = 0u; m < params.nNodes; ++m) {
        const QSARHistNodeSpan span = nodeSpans[m];
        if (span.count < 2u * params.minSamplesLeaf) continue;

        const ulong base = ulong(span.histSlot) * stride + featOff;
        const QSARHistBin cur = histPool[base + ulong(tid)];
        const QSARHistBin nanB = histPool[base + QSAR_HIST_NAN_BIN];
        if (nanB.c > 0u) anyNaN = 1u;

        const float vG = (tid < numBins) ? cur.g : 0.0f;
        const float vH = (tid < numBins) ? cur.h : 0.0f;
        const uint  vC = (tid < numBins) ? cur.c : 0u;

        float pG = simd_prefix_inclusive_sum(vG);
        float pH = simd_prefix_inclusive_sum(vH);
        uint  pC = simd_prefix_inclusive_sum(vC);

        if (lane == sgSize - 1u) {
            sgSumG[sg] = pG;
            sgSumH[sg] = pH;
            sgSumC[sg] = pC;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float tG = (lane < nSG) ? sgSumG[lane] : 0.0f;
            float tH = (lane < nSG) ? sgSumH[lane] : 0.0f;
            uint  tC = (lane < nSG) ? sgSumC[lane] : 0u;
            float exG = simd_prefix_exclusive_sum(tG);
            float exH = simd_prefix_exclusive_sum(tH);
            uint  exC = simd_prefix_exclusive_sum(tC);
            if (lane < nSG) {
                sgSumG[lane] = exG;
                sgSumH[lane] = exH;
                sgSumC[lane] = exC;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (binAllowed) {
            const float leftG = pG + sgSumG[sg];
            const float leftH = pH + sgSumH[sg];
            const uint  leftC = pC + sgSumC[sg];
            const float parentScore = xgb_leaf_score(span.sumG, span.sumH, params.regAlpha, params.regLambda);

            // NaN -> Left
            {
                const uint lC = leftC + nanB.c;
                const uint rC = span.count - lC;
                if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
                    const float lG = leftG + nanB.g;
                    const float lH = leftH + nanB.h;
                    const float rG = span.sumG - lG;
                    const float rH = span.sumH - lH;
                    if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                        const float g = 0.5f * (
                            xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                            xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                            parentScore
                        ) - params.minSplitGain;
                        if (g > 0.0f) {
                            totalGainLeft += g;
                            anyValidLeft = 1u;
                            if (nanB.c == 0u) {
                                totalGainRight += g;
                                anyValidRight = 1u;
                            }
                        }
                    }
                }
            }
            // NaN -> Right
            if (nanB.c > 0u) {
                const uint lC = leftC;
                const uint rC = span.count - lC;
                if (lC >= params.minSamplesLeaf && rC >= params.minSamplesLeaf) {
                    const float lG = leftG;
                    const float lH = leftH;
                    const float rG = span.sumG - lG;
                    const float rH = span.sumH - lH;
                    if (lH >= params.minChildWeight && rH >= params.minChildWeight) {
                        const float g = 0.5f * (
                            xgb_leaf_score(lG, lH, params.regAlpha, params.regLambda) +
                            xgb_leaf_score(rG, rH, params.regAlpha, params.regLambda) -
                            parentScore
                        ) - params.minSplitGain;
                        if (g > 0.0f) { totalGainRight += g; anyValidRight = 1u; }
                    }
                }
            }
        }
    }

    float myGain = -1.0f;
    int myBin = -1;
    uint myPacked = QSAR_SPLIT_DEFAULT_LEFT_BIT;
    if (binAllowed) {
        if (anyValidLeft != 0u && totalGainLeft > 0.0f) {
            myGain = totalGainLeft;
            myBin = int(tid);
            myPacked = QSAR_SPLIT_DEFAULT_LEFT_BIT;
        }
        if (anyNaN != 0u && anyValidRight != 0u && totalGainRight > myGain && totalGainRight > 0.0f) {
            myGain = totalGainRight;
            myBin = int(tid);
            myPacked = 0u;
        }
    }

    const float sgMax = simd_max(myGain);
    const uint winCand = (myBin >= 0 && myGain == sgMax) ? lane : 64u;
    const uint winLane = simd_min(winCand);
    if (lane == winLane && winLane < 64u) {
        sgBestGain[sg] = myGain;
        sgBestBin[sg] = myBin;
        sgBestLeft[sg] = myPacked;
    } else if (lane == 0u && winLane >= 64u) {
        sgBestGain[sg] = -1.0f;
        sgBestBin[sg] = -1;
        sgBestLeft[sg] = QSAR_SPLIT_DEFAULT_LEFT_BIT;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        QSARHistSplitCandidate best;
        best.gain = -1.0f;
        best.bestBin = -1;
        best.featIdx = feat;
        best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;
        for (uint s = 0u; s < nSG; ++s) {
            if (sgBestBin[s] >= 0 && sgBestGain[s] > best.gain) {
                best.gain = sgBestGain[s];
                best.bestBin = sgBestBin[s];
                best.leftCount = sgBestLeft[s];
            }
        }
        outSplits[candSlot] = best;
    }
}
