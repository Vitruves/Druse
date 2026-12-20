// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#import <Metal/Metal.h>
#include "../Metal/QSARHistGBDT.h"
#include <algorithm>
#include <cstring>
#include <memory>

namespace {

struct QSARMetalPipeline {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> histSplit = nil;
    id<MTLComputePipelineState> histSubtract = nil;
    id<MTLComputePipelineState> histOblivious = nil;

    QSARMetalPipeline() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) return;
        queue = [device newCommandQueue];
        if (!queue) return;
        id<MTLLibrary> lib = [device newDefaultLibrary];
        if (!lib) return;

        NSError *err = nil;
        id<MTLFunction> fnBuild = [lib newFunctionWithName:@"qsarHistBestSplit"];
        if (fnBuild) {
            histSplit = [device newComputePipelineStateWithFunction:fnBuild error:&err];
        }
        id<MTLFunction> fnSub = [lib newFunctionWithName:@"qsarHistSubtractAndSplit"];
        if (fnSub) {
            histSubtract = [device newComputePipelineStateWithFunction:fnSub error:&err];
        }
        id<MTLFunction> fnObl = [lib newFunctionWithName:@"qsarHistObliviousReduce"];
        if (fnObl) {
            histOblivious = [device newComputePipelineStateWithFunction:fnObl error:&err];
        }
    }

    bool ready() const {
        return device != nil && queue != nil && histSplit != nil && histSubtract != nil && histOblivious != nil;
    }
};

QSARMetalPipeline &sharedQSARMetal() {
    static QSARMetalPipeline instance;
    return instance;
}

} // namespace

// ============================================================================
// MARK: - Zero-Copy Unified Memory GPU Histogram Session
// ============================================================================

struct DruseQSARMetalHistContext {
    id<MTLCommandQueue> queue = nil; // dedicated per-context queue for thread-safe concurrent CV folds!
    id<MTLBuffer> binnedXBuf = nil;
    id<MTLBuffer> numBinsBuf = nil;
    id<MTLBuffer> rowIndicesBuf = nil;
    id<MTLBuffer> gradsBuf = nil;
    id<MTLBuffer> hessBuf = nil;
    id<MTLBuffer> candFeatsBuf = nil;
    id<MTLBuffer> buildSpansBuf = nil;
    id<MTLBuffer> subSpansBuf = nil;
    id<MTLBuffer> levelSpansBuf = nil;
    id<MTLBuffer> buildSplitsBuf = nil;
    id<MTLBuffer> subSplitsBuf = nil;
    id<MTLBuffer> histPoolBuf = nil;

    uint32_t nSamples = 0;
    uint32_t nFeatures = 0;
    uint32_t maxNodesCapacity = 0;
    uint32_t maxSplitsCapacity = 0;
    uint32_t histPoolSlots = 0;
    uint32_t histPoolStrideFeats = 0;
};

extern "C" {

bool druse_qsar_metal_available(void) {
    return sharedQSARMetal().ready();
}

DruseQSARMetalHistContext* druse_qsar_metal_hist_create(
    const uint8_t *binnedXColMajor,
    const uint8_t *featureNumBins,
    uint32_t nSamples,
    uint32_t nFeatures,
    uint32_t maxPoolSlots,
    uint32_t maxCandFeats
) {
    auto &gpu = sharedQSARMetal();
    if (!gpu.ready() || !binnedXColMajor || !featureNumBins || nSamples == 0 || nFeatures == 0) {
        return nullptr;
    }

    auto *ctx = new DruseQSARMetalHistContext();
    // MTLCommandQueue is thread-safe; share the singleton queue across sessions/folds
    // instead of creating a fresh hardware command queue per CV fold or bag.
    ctx->queue = gpu.queue;
    ctx->nSamples = nSamples;
    ctx->nFeatures = nFeatures;

    const size_t xRawBytes = (size_t)nSamples * (size_t)nFeatures;
    const size_t xBytes = std::max<size_t>(16, xRawBytes);
    const size_t nBytes = std::max<size_t>(16, (size_t)nSamples * sizeof(float));
    const size_t idxBytes = std::max<size_t>(16, (size_t)nSamples * sizeof(uint32_t));
    const size_t fBytes = std::max<size_t>(16, (size_t)nFeatures * sizeof(uint32_t));
    const size_t binsRawBytes = (size_t)nFeatures;
    const size_t binsBytes = std::max<size_t>(16, binsRawBytes);

    ctx->binnedXBuf = [gpu.device newBufferWithLength:xBytes options:MTLResourceStorageModeShared];
    ctx->numBinsBuf = [gpu.device newBufferWithLength:binsBytes options:MTLResourceStorageModeShared];
    if (ctx->binnedXBuf && xRawBytes > 0) {
        std::memset(ctx->binnedXBuf.contents, 0, xBytes);
        std::memcpy(ctx->binnedXBuf.contents, binnedXColMajor, xRawBytes);
    }
    if (ctx->numBinsBuf && binsRawBytes > 0) {
        std::memset(ctx->numBinsBuf.contents, 0, binsBytes);
        std::memcpy(ctx->numBinsBuf.contents, featureNumBins, binsRawBytes);
    }
    ctx->rowIndicesBuf = [gpu.device newBufferWithLength:idxBytes options:MTLResourceStorageModeShared];
    ctx->gradsBuf = [gpu.device newBufferWithLength:nBytes options:MTLResourceStorageModeShared];
    ctx->hessBuf = [gpu.device newBufferWithLength:nBytes options:MTLResourceStorageModeShared];
    ctx->candFeatsBuf = [gpu.device newBufferWithLength:fBytes options:MTLResourceStorageModeShared];

    ctx->maxNodesCapacity = std::max<uint32_t>(64, maxPoolSlots);
    ctx->maxSplitsCapacity = std::max<uint32_t>(4096, ctx->maxNodesCapacity * std::max<uint32_t>(1, maxCandFeats));
    ctx->buildSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                                 options:MTLResourceStorageModeShared];
    ctx->subSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                               options:MTLResourceStorageModeShared];
    ctx->levelSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                                 options:MTLResourceStorageModeShared];
    ctx->buildSplitsBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxSplitsCapacity * sizeof(QSARHistSplitCandidate)
                                                  options:MTLResourceStorageModeShared];
    ctx->subSplitsBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxSplitsCapacity * sizeof(QSARHistSplitCandidate)
                                                options:MTLResourceStorageModeShared];

    // Allocate persistent GPU histogram pool if within 96 MB per-context budget (safe for 5 concurrent CV folds!)
    const uint32_t strideFeats = std::max<uint32_t>(1, std::min<uint32_t>(maxCandFeats, nFeatures));
    const size_t poolBytes = (size_t)maxPoolSlots * (size_t)strideFeats * (size_t)QSAR_HIST_MAX_BINS * sizeof(QSARHistBin);
    if (maxPoolSlots >= 2 && poolBytes <= 96ull * 1024ull * 1024ull) {
        ctx->histPoolBuf = [gpu.device newBufferWithLength:std::max<size_t>(64, poolBytes)
                                                   options:MTLResourceStorageModePrivate];
        if (ctx->histPoolBuf) {
            ctx->histPoolSlots = maxPoolSlots;
            ctx->histPoolStrideFeats = strideFeats;
        }
    }
    // Always provide a tiny dummy buffer if pool is disabled so buffer(9) is valid
    if (!ctx->histPoolBuf) {
        ctx->histPoolBuf = [gpu.device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
        ctx->histPoolSlots = 0;
        ctx->histPoolStrideFeats = 0;
    }

    if (!ctx->queue || !ctx->binnedXBuf || !ctx->numBinsBuf || !ctx->rowIndicesBuf ||
        !ctx->gradsBuf || !ctx->hessBuf || !ctx->candFeatsBuf ||
        !ctx->buildSpansBuf || !ctx->subSpansBuf || !ctx->levelSpansBuf ||
        !ctx->buildSplitsBuf || !ctx->subSplitsBuf || !ctx->histPoolBuf) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void druse_qsar_metal_hist_destroy(DruseQSARMetalHistContext *ctx) {
    delete ctx;
}

/// Clone a lightweight per-bag session sharing the immutable `binnedXBuf` and `numBinsBuf`
/// with a dedicated `MTLCommandQueue` and per-bag working buffers for concurrent bag training.
DruseQSARMetalHistContext* druse_qsar_metal_hist_clone_session(
    const DruseQSARMetalHistContext *shared,
    uint32_t maxPoolSlots,
    uint32_t maxCandFeats
) {
    auto &gpu = sharedQSARMetal();
    if (!shared || !gpu.ready() || !shared->binnedXBuf || !shared->numBinsBuf) {
        return nullptr;
    }

    auto *ctx = new DruseQSARMetalHistContext();
    ctx->queue = gpu.queue;
    ctx->nSamples = shared->nSamples;
    ctx->nFeatures = shared->nFeatures;
    ctx->binnedXBuf = shared->binnedXBuf; // ARC retained, read-only immutable!
    ctx->numBinsBuf = shared->numBinsBuf;

    const size_t nBytes = std::max<size_t>(16, (size_t)ctx->nSamples * sizeof(float));
    const size_t idxBytes = std::max<size_t>(16, (size_t)ctx->nSamples * sizeof(uint32_t));
    const size_t fBytes = std::max<size_t>(16, (size_t)ctx->nFeatures * sizeof(uint32_t));

    ctx->rowIndicesBuf = [gpu.device newBufferWithLength:idxBytes options:MTLResourceStorageModeShared];
    ctx->gradsBuf = [gpu.device newBufferWithLength:nBytes options:MTLResourceStorageModeShared];
    ctx->hessBuf = [gpu.device newBufferWithLength:nBytes options:MTLResourceStorageModeShared];
    ctx->candFeatsBuf = [gpu.device newBufferWithLength:fBytes options:MTLResourceStorageModeShared];

    ctx->maxNodesCapacity = std::max<uint32_t>(64, maxPoolSlots);
    ctx->maxSplitsCapacity = std::max<uint32_t>(4096, ctx->maxNodesCapacity * std::max<uint32_t>(1, maxCandFeats));
    ctx->buildSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                                 options:MTLResourceStorageModeShared];
    ctx->subSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                               options:MTLResourceStorageModeShared];
    ctx->levelSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                                 options:MTLResourceStorageModeShared];
    ctx->buildSplitsBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxSplitsCapacity * sizeof(QSARHistSplitCandidate)
                                                  options:MTLResourceStorageModeShared];
    ctx->subSplitsBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxSplitsCapacity * sizeof(QSARHistSplitCandidate)
                                                options:MTLResourceStorageModeShared];

    const uint32_t strideFeats = std::max<uint32_t>(1, std::min<uint32_t>(maxCandFeats, ctx->nFeatures));
    const size_t poolBytes = (size_t)maxPoolSlots * (size_t)strideFeats * (size_t)QSAR_HIST_MAX_BINS * sizeof(QSARHistBin);
    if (maxPoolSlots >= 2 && poolBytes <= 48ull * 1024ull * 1024ull) {
        ctx->histPoolBuf = [gpu.device newBufferWithLength:std::max<size_t>(64, poolBytes)
                                                   options:MTLResourceStorageModePrivate];
        if (ctx->histPoolBuf) {
            ctx->histPoolSlots = maxPoolSlots;
            ctx->histPoolStrideFeats = strideFeats;
        }
    }
    if (!ctx->histPoolBuf) {
        ctx->histPoolBuf = [gpu.device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
        ctx->histPoolSlots = 0;
        ctx->histPoolStrideFeats = 0;
    }

    if (!ctx->queue || !ctx->rowIndicesBuf || !ctx->gradsBuf || !ctx->hessBuf || !ctx->candFeatsBuf ||
        !ctx->buildSpansBuf || !ctx->subSpansBuf || !ctx->levelSpansBuf ||
        !ctx->buildSplitsBuf || !ctx->subSplitsBuf || !ctx->histPoolBuf) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

bool druse_qsar_metal_hist_supports_subtraction(const DruseQSARMetalHistContext *ctx) {
    return ctx && ctx->histPoolSlots >= 2 && ctx->histPoolStrideFeats > 0;
}

uint32_t druse_qsar_metal_hist_pool_slots(const DruseQSARMetalHistContext *ctx) {
    return ctx ? ctx->histPoolSlots : 0;
}

// Zero-copy direct pointers into Apple Silicon unified memory (MTLResourceStorageModeShared)
uint32_t* druse_qsar_metal_row_indices_ptr(DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<uint32_t*>(ctx->rowIndicesBuf.contents) : nullptr;
}
float* druse_qsar_metal_grads_ptr(DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<float*>(ctx->gradsBuf.contents) : nullptr;
}
float* druse_qsar_metal_hess_ptr(DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<float*>(ctx->hessBuf.contents) : nullptr;
}
uint32_t* druse_qsar_metal_cand_feats_ptr(DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<uint32_t*>(ctx->candFeatsBuf.contents) : nullptr;
}

bool druse_qsar_metal_ensure_wave_capacity(
    DruseQSARMetalHistContext *ctx,
    uint32_t maxNodes,
    uint32_t nCandFeats
) {
    auto &gpu = sharedQSARMetal();
    if (!ctx || !gpu.ready()) return false;
    if (maxNodes > ctx->maxNodesCapacity) {
        ctx->maxNodesCapacity = std::max<uint32_t>(maxNodes, 64);
        ctx->buildSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                                     options:MTLResourceStorageModeShared];
        ctx->subSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                                   options:MTLResourceStorageModeShared];
        ctx->levelSpansBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxNodesCapacity * sizeof(QSARHistNodeSpan)
                                                     options:MTLResourceStorageModeShared];
    }
    const uint32_t needSplits = std::max<uint32_t>(1, maxNodes) * std::max<uint32_t>(1, nCandFeats);
    if (needSplits > ctx->maxSplitsCapacity) {
        ctx->maxSplitsCapacity = std::max<uint32_t>(needSplits, 4096);
        ctx->buildSplitsBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxSplitsCapacity * sizeof(QSARHistSplitCandidate)
                                                      options:MTLResourceStorageModeShared];
        ctx->subSplitsBuf = [gpu.device newBufferWithLength:(size_t)ctx->maxSplitsCapacity * sizeof(QSARHistSplitCandidate)
                                                    options:MTLResourceStorageModeShared];
    }
    return ctx->buildSpansBuf && ctx->subSpansBuf && ctx->levelSpansBuf && ctx->buildSplitsBuf && ctx->subSplitsBuf;
}

QSARHistNodeSpan* druse_qsar_metal_build_spans_ptr(DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<QSARHistNodeSpan*>(ctx->buildSpansBuf.contents) : nullptr;
}
QSARHistNodeSpan* druse_qsar_metal_sub_spans_ptr(DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<QSARHistNodeSpan*>(ctx->subSpansBuf.contents) : nullptr;
}
QSARHistNodeSpan* druse_qsar_metal_level_spans_ptr(DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<QSARHistNodeSpan*>(ctx->levelSpansBuf.contents) : nullptr;
}
const QSARHistSplitCandidate* druse_qsar_metal_build_splits_ptr(const DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<const QSARHistSplitCandidate*>(ctx->buildSplitsBuf.contents) : nullptr;
}
const QSARHistSplitCandidate* druse_qsar_metal_sub_splits_ptr(const DruseQSARMetalHistContext *ctx) {
    return ctx ? static_cast<const QSARHistSplitCandidate*>(ctx->subSplitsBuf.contents) : nullptr;
}

/// Dispatches histogram-build (for small children), in-place histogram-subtraction
/// (for large siblings), and optionally Oblivious level reduction in a SINGLE MTLCommandBuffer!
bool druse_qsar_metal_hist_dispatch_wave(
    DruseQSARMetalHistContext *ctx,
    uint32_t nBuildNodes,
    uint32_t nSubNodes,
    uint32_t nObliviousLevelNodes,
    uint32_t nCandidateFeats,
    uint32_t minSamplesLeaf,
    float regLambda,
    float regAlpha,
    float minSplitGain,
    float minChildWeight,
    bool useHistPool,
    uint32_t extraTreesK,
    uint32_t randSeed,
    float precomputedMaxAbsG,
    float precomputedMaxAbsH
) {
    auto &gpu = sharedQSARMetal();
    if (!ctx || !gpu.ready() || nCandidateFeats == 0 || (nBuildNodes == 0 && nSubNodes == 0 && nObliviousLevelNodes == 0)) {
        return false;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (!cmd) return false;

        const uint32_t poolFlag = ((useHistPool || nObliviousLevelNodes > 0) &&
                                   ctx->histPoolSlots >= 2 &&
                                   nCandidateFeats <= ctx->histPoolStrideFeats) ? 1u : 0u;
        if (nObliviousLevelNodes > 0 && poolFlag == 0u) return false;

        // Compute dynamic fixed-point scales for 1-cycle hardware atomic_int histograms (zero overflow!)
        // When `precomputedMaxAbsG/H >= 0`, skip the O(N) per-wave CPU scan completely.
        float gradScale = 1.0f, invGradScale = 1.0f, hessScale = 1.0f, invHessScale = 1.0f;
        if (nBuildNodes > 0) {
            const QSARHistNodeSpan *bSpans = static_cast<const QSARHistNodeSpan*>(ctx->buildSpansBuf.contents);
            uint32_t maxCount = 1u;
            float maxAbsG = precomputedMaxAbsG;
            float maxAbsH = precomputedMaxAbsH;
            if (maxAbsG >= 0.0f && maxAbsH >= 0.0f) {
                for (uint32_t k = 0; k < nBuildNodes; ++k) {
                    if (bSpans[k].count > maxCount) maxCount = bSpans[k].count;
                }
            } else {
                const uint32_t *rows = static_cast<const uint32_t*>(ctx->rowIndicesBuf.contents);
                const float *gPtr = static_cast<const float*>(ctx->gradsBuf.contents);
                const float *hPtr = static_cast<const float*>(ctx->hessBuf.contents);
                maxAbsG = 0.0f;
                maxAbsH = 0.0f;
                for (uint32_t k = 0; k < nBuildNodes; ++k) {
                    if (bSpans[k].count > maxCount) maxCount = bSpans[k].count;
                    for (uint32_t pos = bSpans[k].rowStart; pos < bSpans[k].rowEnd; ++pos) {
                        uint32_t r = rows[pos];
                        float ag = gPtr[r] >= 0.0f ? gPtr[r] : -gPtr[r];
                        float ah = hPtr[r] >= 0.0f ? hPtr[r] : -hPtr[r];
                        if (ag > maxAbsG) maxAbsG = ag;
                        if (ah > maxAbsH) maxAbsH = ah;
                    }
                }
            }
            if (maxAbsG > 1e-9f) {
                gradScale = 536870912.0f / (maxAbsG * (float)maxCount);
                invGradScale = 1.0f / gradScale;
            } else {
                gradScale = 0.0f;
                invGradScale = 0.0f;
            }
            if (maxAbsH > 1e-9f) {
                hessScale = 536870912.0f / (maxAbsH * (float)maxCount);
                invHessScale = 1.0f / hessScale;
            } else {
                hessScale = 0.0f;
                invHessScale = 0.0f;
            }
        }

        // Encode all active passes into ONE MTLComputeCommandEncoder (Metal implicitly
        // orders dependent writes on the same serial compute encoder).
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;

        // Pass 1: Build histograms & find splits for buildNodes (root or smaller children)
        if (nBuildNodes > 0) {
            QSARHistParams params{};
            params.nSamples = ctx->nSamples;
            params.nCandidateFeats = nCandidateFeats;
            params.nNodes = nBuildNodes;
            params.minSamplesLeaf = minSamplesLeaf;
            params.regLambda = regLambda;
            params.regAlpha = regAlpha;
            params.minSplitGain = minSplitGain;
            params.minChildWeight = minChildWeight;
            params.useHistPool = poolFlag;
            params.histStrideFeats = ctx->histPoolStrideFeats;
            params.extraTrees = extraTreesK;
            params.randSeed = randSeed;
            params.gradScale = gradScale;
            params.invGradScale = invGradScale;
            params.hessScale = hessScale;
            params.invHessScale = invHessScale;

            [enc setComputePipelineState:gpu.histSplit];
            [enc setBytes:&params length:sizeof(params) atIndex:0];
            [enc setBuffer:ctx->binnedXBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->rowIndicesBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->gradsBuf offset:0 atIndex:3];
            [enc setBuffer:ctx->hessBuf offset:0 atIndex:4];
            [enc setBuffer:ctx->candFeatsBuf offset:0 atIndex:5];
            [enc setBuffer:ctx->numBinsBuf offset:0 atIndex:6];
            [enc setBuffer:ctx->buildSpansBuf offset:0 atIndex:7];
            [enc setBuffer:ctx->buildSplitsBuf offset:0 atIndex:8];
            [enc setBuffer:ctx->histPoolBuf offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(nCandidateFeats, nBuildNodes, 1)
                threadsPerThreadgroup:MTLSizeMake(QSAR_HIST_MAX_BINS, 1, 1)];
        }

        // Pass 2: In-place Histogram Subtraction & split finding for larger sibling nodes
        if (nSubNodes > 0 && poolFlag != 0u) {
            QSARHistParams params{};
            params.nSamples = ctx->nSamples;
            params.nCandidateFeats = nCandidateFeats;
            params.nNodes = nSubNodes;
            params.minSamplesLeaf = minSamplesLeaf;
            params.regLambda = regLambda;
            params.regAlpha = regAlpha;
            params.minSplitGain = minSplitGain;
            params.minChildWeight = minChildWeight;
            params.useHistPool = 1u;
            params.histStrideFeats = ctx->histPoolStrideFeats;
            params.extraTrees = extraTreesK;
            params.randSeed = randSeed ^ 0x517CC1B7u;

            [enc setComputePipelineState:gpu.histSubtract];
            [enc setBytes:&params length:sizeof(params) atIndex:0];
            [enc setBuffer:ctx->candFeatsBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->numBinsBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->subSpansBuf offset:0 atIndex:3];
            [enc setBuffer:ctx->subSplitsBuf offset:0 atIndex:4];
            [enc setBuffer:ctx->histPoolBuf offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nCandidateFeats, nSubNodes, 1)
                threadsPerThreadgroup:MTLSizeMake(QSAR_HIST_MAX_BINS, 1, 1)];
        }

        // Pass 3 (Oblivious Trees): Sum split gains across all `nObliviousLevelNodes` leaves
        // into `buildSplitsBuf[0..nCandidateFeats-1]` inside the exact same compute encoder!
        if (nObliviousLevelNodes > 0) {
            QSARHistParams params{};
            params.nSamples = ctx->nSamples;
            params.nCandidateFeats = nCandidateFeats;
            params.nNodes = nObliviousLevelNodes;
            params.minSamplesLeaf = minSamplesLeaf;
            params.regLambda = regLambda;
            params.regAlpha = regAlpha;
            params.minSplitGain = minSplitGain;
            params.minChildWeight = minChildWeight;
            params.useHistPool = 1u;
            params.histStrideFeats = ctx->histPoolStrideFeats;
            params.extraTrees = extraTreesK;
            params.randSeed = randSeed ^ 0x9E3779B9u;

            [enc setComputePipelineState:gpu.histOblivious];
            [enc setBytes:&params length:sizeof(params) atIndex:0];
            [enc setBuffer:ctx->candFeatsBuf offset:0 atIndex:1];
            [enc setBuffer:ctx->numBinsBuf offset:0 atIndex:2];
            [enc setBuffer:ctx->levelSpansBuf offset:0 atIndex:3];
            [enc setBuffer:ctx->buildSplitsBuf offset:0 atIndex:4];
            [enc setBuffer:ctx->histPoolBuf offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nCandidateFeats, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(QSAR_HIST_MAX_BINS, 1, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

} // extern "C"
