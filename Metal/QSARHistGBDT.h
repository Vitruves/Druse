// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#ifndef QSAR_HIST_GBDT_H
#define QSAR_HIST_GBDT_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#define QSAR_HIST_MAX_BINS 256
#define QSAR_HIST_MAX_VALID_BINS 255
#define QSAR_HIST_NAN_BIN 255

#define QSAR_SPLIT_DEFAULT_LEFT_BIT 0x80000000u
#define QSAR_SPLIT_COUNT_MASK       0x7FFFFFFFu

typedef struct {
    float g;
    float h;
    uint32_t c;
    uint32_t _pad;
} QSARHistBin;

typedef struct {
    uint32_t rowStart;       // inclusive index into rowIndices
    uint32_t rowEnd;         // exclusive index into rowIndices
    float sumG;
    float sumH;
    uint32_t count;
    uint32_t histSlot;       // destination histogram slot in pool (when useHistPool != 0)
    uint32_t parentSlot;     // parent histogram slot (used by subtract kernel; may equal histSlot for in-place)
    uint32_t siblingSlot;    // small-child histogram slot to subtract from parentSlot
} QSARHistNodeSpan;

typedef struct {
    uint32_t nSamples;
    uint32_t nCandidateFeats;
    uint32_t nNodes;
    uint32_t minSamplesLeaf;
    float regLambda;
    float regAlpha;
    float minSplitGain;
    float minChildWeight;
    uint32_t useHistPool;    // 1 = store/read per-node histograms in histPool
    uint32_t histStrideFeats;// feature stride in histPool (== nCandidateFeats for current tree)
    uint32_t extraTrees;     // 0 = exact quantile scan, >0 = LightGBM Extra-Trees K random bins
    uint32_t randSeed;       // per-wave RNG seed for Extra-Trees threshold sampling
    float gradScale;         // fixed-point scale for 1-cycle hardware atomic_int histograms
    float invGradScale;
    float hessScale;
    float invHessScale;
} QSARHistParams;

typedef struct {
    float gain;
    int32_t bestBin;         // split rule: bin <= bestBin goes left
    uint32_t featIdx;        // index into original feature matrix
    uint32_t leftCount;      // bit 31 = defaultLeft (NaN -> left), bits 0..30 = left sample count
} QSARHistSplitCandidate;

#endif /* QSAR_HIST_GBDT_H */
