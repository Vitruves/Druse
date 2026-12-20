// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_qsar.h"
#include "../Metal/QSARHistGBDT.h"
#include <arm_neon.h>

#include <Eigen/Dense>
#include <GraphMol/GraphMol.h>
#include <GraphMol/SmilesParse/SmilesParse.h>
#include <GraphMol/Fingerprints/MorganFingerprints.h>
#include <GraphMol/Fingerprints/MACCS.h>
#include <DataStructs/ExplicitBitVect.h>
#include "druse_parallel.h"
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" {
bool druse_cchem_compute_row(
    const char *smiles,
    const int32_t *descriptorIndices,
    int32_t descriptorCount,
    bool sanitize,
    double *outRow
);
bool druse_cchem_compute_wave_autocorr_row(
    const char *smiles,
    int32_t waveRadius,
    int32_t waveChannels,
    bool includeAutocorr2D,
    bool sanitize,
    double *outRow
);
bool druse_cchem_compute_circular_fp_row(
    const char *smiles,
    int32_t pharmRadius,
    int32_t pharmBits,
    int32_t circRadius,
    int32_t circBits,
    bool sanitize,
    double *outRow
);
bool druse_cchem_compute_fused_row(
    const char *smiles,
    const int32_t *descriptorIndices,
    int32_t descriptorCount,
    int32_t waveRadius,
    int32_t waveChannels,
    bool includeAutocorr2D,
    int32_t pharmRadius,
    int32_t pharmBits,
    int32_t circRadius,
    int32_t circBits,
    bool sanitize,
    double *outDescriptors,
    double *outWaveAutocorr,
    double *outCircularFP
);
void druse_cchem_tl_cleanup(void);

struct DruseQSARMetalHistContext;
DruseQSARMetalHistContext* druse_qsar_metal_hist_create(
    const uint8_t *binnedXColMajor,
    const uint8_t *featureNumBins,
    uint32_t nSamples,
    uint32_t nFeatures,
    uint32_t maxPoolSlots,
    uint32_t maxCandFeats
);
void druse_qsar_metal_hist_destroy(DruseQSARMetalHistContext *ctx);
DruseQSARMetalHistContext* druse_qsar_metal_hist_clone_session(
    const DruseQSARMetalHistContext *shared,
    uint32_t maxPoolSlots,
    uint32_t maxCandFeats
);
bool druse_qsar_metal_hist_supports_subtraction(const DruseQSARMetalHistContext *ctx);
uint32_t druse_qsar_metal_hist_pool_slots(const DruseQSARMetalHistContext *ctx);
uint32_t* druse_qsar_metal_row_indices_ptr(DruseQSARMetalHistContext *ctx);
float* druse_qsar_metal_grads_ptr(DruseQSARMetalHistContext *ctx);
float* druse_qsar_metal_hess_ptr(DruseQSARMetalHistContext *ctx);
uint32_t* druse_qsar_metal_cand_feats_ptr(DruseQSARMetalHistContext *ctx);
bool druse_qsar_metal_ensure_wave_capacity(
    DruseQSARMetalHistContext *ctx,
    uint32_t maxNodes,
    uint32_t nCandFeats
);
QSARHistNodeSpan* druse_qsar_metal_build_spans_ptr(DruseQSARMetalHistContext *ctx);
QSARHistNodeSpan* druse_qsar_metal_sub_spans_ptr(DruseQSARMetalHistContext *ctx);
QSARHistNodeSpan* druse_qsar_metal_level_spans_ptr(DruseQSARMetalHistContext *ctx);
const QSARHistSplitCandidate* druse_qsar_metal_build_splits_ptr(const DruseQSARMetalHistContext *ctx);
const QSARHistSplitCandidate* druse_qsar_metal_sub_splits_ptr(const DruseQSARMetalHistContext *ctx);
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
);
}

// ============================================================================
// MARK: - Parallel Batch Descriptor Extraction (8 MB worker stacks)
// ============================================================================

namespace {

struct BatchDescWork {
    const char *const *smilesList;
    int32_t moleculeCount;
    const int32_t *descriptorIndices;
    int32_t descriptorCount;
    bool sanitize;
    double *outMatrix;
    uint8_t *outValidMask;
    std::atomic<int32_t> nextIndex{0};
};

void* batchDescWorkerEntry(void *arg) {
    auto *work = static_cast<BatchDescWork *>(arg);
    const int32_t chunk = 8;
    while (true) {
        int32_t start = work->nextIndex.fetch_add(chunk, std::memory_order_relaxed);
        if (start >= work->moleculeCount) break;
        int32_t end = std::min(start + chunk, work->moleculeCount);
        for (int32_t i = start; i < end; ++i) {
            double *row = work->outMatrix + (size_t)i * (size_t)work->descriptorCount;
            bool ok = druse_cchem_compute_row(
                work->smilesList[i],
                work->descriptorIndices,
                work->descriptorCount,
                work->sanitize,
                row
            );
            if (work->outValidMask) {
                work->outValidMask[i] = ok ? 1 : 0;
            }
        }
    }
    druse_cchem_tl_cleanup();
    return nullptr;
}

} // namespace

bool druse_qsar_compute_descriptors_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    const int32_t *descriptorIndices,
    int32_t descriptorCount,
    bool sanitize,
    double *outMatrix,
    uint8_t *outValidMask
) {
    if (!smilesList || moleculeCount <= 0 || descriptorCount <= 0 || !outMatrix) {
        return false;
    }

    // Ensure registry is initialized once before parallel workers touch it.
    (void)druse_qsar_descriptor_count();

    BatchDescWork work;
    work.smilesList = smilesList;
    work.moleculeCount = moleculeCount;
    work.descriptorIndices = descriptorIndices;
    work.descriptorCount = descriptorCount;
    work.sanitize = sanitize;
    work.outMatrix = outMatrix;
    work.outValidMask = outValidMask;

    // cchem's graph/BCUT/autocorrelation descriptors allocate ~1 MB temporary
    // matrices on the stack, which exceeds macOS's 512 KB cooperative/TBB
    // thread stack limit. Always execute on dedicated 8 MB stack pthreads.
    unsigned hw = std::thread::hardware_concurrency();
    int32_t maxThreads = std::max(1, std::min((int32_t)(hw > 1 ? hw - 1 : 1), 16));
    int32_t numThreads = std::max(1, std::min(maxThreads, (moleculeCount + 15) / 16));

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u);

    std::vector<pthread_t> threads(numThreads);
    int32_t spawned = 0;
    for (int32_t t = 0; t < numThreads; ++t) {
        if (pthread_create(&threads[t], &attr, batchDescWorkerEntry, &work) == 0) {
            ++spawned;
        }
    }
    pthread_attr_destroy(&attr);

    for (int32_t t = 0; t < spawned; ++t) {
        pthread_join(threads[t], nullptr);
    }

    // Fallback if pthread_create failed for all workers (should never happen)
    if (spawned == 0) {
        batchDescWorkerEntry(&work);
    }

    return true;
}

namespace {

struct BatchWaveACWork {
    const char *const *smilesList;
    int32_t moleculeCount;
    int32_t waveRadius;
    int32_t waveChannels;
    bool includeAutocorr2D;
    bool sanitize;
    int32_t totalFeatures;
    double *outMatrix;
    uint8_t *outValidMask;
    std::atomic<int32_t> nextIndex{0};
};

void* batchWaveACWorkerEntry(void *arg) {
    auto *work = static_cast<BatchWaveACWork *>(arg);
    const int32_t chunk = 32;
    while (true) {
        int32_t start = work->nextIndex.fetch_add(chunk, std::memory_order_relaxed);
        if (start >= work->moleculeCount) break;
        int32_t end = std::min(start + chunk, work->moleculeCount);
        for (int32_t i = start; i < end; ++i) {
            double *row = work->outMatrix + (size_t)i * (size_t)work->totalFeatures;
            bool ok = druse_cchem_compute_wave_autocorr_row(
                work->smilesList[i],
                work->waveRadius,
                work->waveChannels,
                work->includeAutocorr2D,
                work->sanitize,
                row
            );
            if (work->outValidMask) {
                work->outValidMask[i] = ok ? 1 : 0;
            }
        }
    }
    druse_cchem_tl_cleanup();
    return nullptr;
}

} // namespace

bool druse_qsar_compute_cchem_wave_autocorr_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    int32_t waveRadius,
    int32_t waveChannels,
    bool includeAutocorr2D,
    bool sanitize,
    double *outMatrix,
    uint8_t *outValidMask
) {
    const int32_t nWave = (waveRadius >= 0 && waveChannels > 0)
        ? (waveRadius + 1) * 2 * waveChannels : 0;
    const int32_t nAC = includeAutocorr2D ? 310 : 0;
    const int32_t totalFeatures = nWave + nAC;
    if (!smilesList || moleculeCount <= 0 || totalFeatures <= 0 || !outMatrix) {
        return false;
    }

    (void)druse_qsar_descriptor_count();

    BatchWaveACWork work;
    work.smilesList = smilesList;
    work.moleculeCount = moleculeCount;
    work.waveRadius = waveRadius;
    work.waveChannels = waveChannels;
    work.includeAutocorr2D = includeAutocorr2D;
    work.sanitize = sanitize;
    work.totalFeatures = totalFeatures;
    work.outMatrix = outMatrix;
    work.outValidMask = outValidMask;

    unsigned hw = std::thread::hardware_concurrency();
    int32_t maxThreads = std::max(1, std::min((int32_t)(hw > 1 ? hw - 1 : 1), 16));
    int32_t numThreads = std::max(1, std::min(maxThreads, (moleculeCount + 31) / 32));

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 4u * 1024u * 1024u);

    std::vector<pthread_t> threads(numThreads);
    int32_t spawned = 0;
    for (int32_t t = 0; t < numThreads; ++t) {
        if (pthread_create(&threads[t], &attr, batchWaveACWorkerEntry, &work) == 0) {
            ++spawned;
        }
    }
    pthread_attr_destroy(&attr);

    for (int32_t t = 0; t < spawned; ++t) {
        pthread_join(threads[t], nullptr);
    }
    if (spawned == 0) {
        batchWaveACWorkerEntry(&work);
    }
    return true;
}

namespace {

struct BatchCircularFPWork {
    const char *const *smilesList;
    int32_t moleculeCount;
    int32_t pharmRadius;
    int32_t pharmBits;
    int32_t circRadius;
    int32_t circBits;
    bool sanitize;
    int32_t totalFeatures;
    double *outMatrix;
    uint8_t *outValidMask;
    std::atomic<int32_t> nextIndex{0};
};

void* batchCircularFPWorkerEntry(void *arg) {
    auto *work = static_cast<BatchCircularFPWork *>(arg);
    const int32_t chunk = 32;
    while (true) {
        int32_t start = work->nextIndex.fetch_add(chunk, std::memory_order_relaxed);
        if (start >= work->moleculeCount) break;
        int32_t end = std::min(start + chunk, work->moleculeCount);
        for (int32_t i = start; i < end; ++i) {
            double *row = work->outMatrix + (size_t)i * (size_t)work->totalFeatures;
            bool ok = druse_cchem_compute_circular_fp_row(
                work->smilesList[i],
                work->pharmRadius,
                work->pharmBits,
                work->circRadius,
                work->circBits,
                work->sanitize,
                row
            );
            if (work->outValidMask) {
                work->outValidMask[i] = ok ? 1 : 0;
            }
        }
    }
    druse_cchem_tl_cleanup();
    return nullptr;
}

} // namespace

bool druse_qsar_compute_cchem_circular_fp_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    int32_t pharmRadius,
    int32_t pharmBits,
    int32_t circRadius,
    int32_t circBits,
    bool sanitize,
    double *outMatrix,
    uint8_t *outValidMask
) {
    const int32_t nPharm = (pharmRadius >= 0 && pharmBits > 0) ? pharmBits : 0;
    const int32_t nCirc  = (circRadius  >= 0 && circBits  > 0) ? circBits  : 0;
    const int32_t totalFeatures = nPharm + nCirc;
    if (!smilesList || moleculeCount <= 0 || totalFeatures <= 0 || !outMatrix) {
        return false;
    }

    (void)druse_qsar_descriptor_count();

    BatchCircularFPWork work;
    work.smilesList = smilesList;
    work.moleculeCount = moleculeCount;
    work.pharmRadius = pharmRadius;
    work.pharmBits = pharmBits;
    work.circRadius = circRadius;
    work.circBits = circBits;
    work.sanitize = sanitize;
    work.totalFeatures = totalFeatures;
    work.outMatrix = outMatrix;
    work.outValidMask = outValidMask;

    unsigned hw = std::thread::hardware_concurrency();
    int32_t maxThreads = std::max(1, std::min((int32_t)(hw > 1 ? hw - 1 : 1), 16));
    int32_t numThreads = std::max(1, std::min(maxThreads, (moleculeCount + 31) / 32));

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 4u * 1024u * 1024u);

    std::vector<pthread_t> threads(numThreads);
    int32_t spawned = 0;
    for (int32_t t = 0; t < numThreads; ++t) {
        if (pthread_create(&threads[t], &attr, batchCircularFPWorkerEntry, &work) == 0) {
            ++spawned;
        }
    }
    pthread_attr_destroy(&attr);

    for (int32_t t = 0; t < spawned; ++t) {
        pthread_join(threads[t], nullptr);
    }
    if (spawned == 0) {
        batchCircularFPWorkerEntry(&work);
    }
    return true;
}

namespace {

struct BatchFusedCchemWork {
    const char *const *smilesList;
    int32_t moleculeCount;
    const int32_t *descriptorIndices;
    int32_t descriptorCount;
    int32_t waveRadius;
    int32_t waveChannels;
    bool includeAutocorr2D;
    int32_t waveACTotal;
    int32_t pharmRadius;
    int32_t pharmBits;
    int32_t circRadius;
    int32_t circBits;
    int32_t circFPTotal;
    bool sanitize;
    double *outDescriptors;
    double *outWaveAutocorr;
    double *outCircularFP;
    uint8_t *outValidMask;
    int32_t chunk;
    std::atomic<int32_t> nextIndex{0};
};

void* batchFusedCchemWorkerEntry(void *arg) {
    auto *work = static_cast<BatchFusedCchemWork *>(arg);
    const int32_t chunk = work->chunk;
    while (true) {
        int32_t start = work->nextIndex.fetch_add(chunk, std::memory_order_relaxed);
        if (start >= work->moleculeCount) break;
        int32_t end = std::min(start + chunk, work->moleculeCount);
        for (int32_t i = start; i < end; ++i) {
            double *descRow = work->outDescriptors
                ? (work->outDescriptors + (size_t)i * (size_t)work->descriptorCount) : nullptr;
            double *waveRow = work->outWaveAutocorr
                ? (work->outWaveAutocorr + (size_t)i * (size_t)work->waveACTotal) : nullptr;
            double *circRow = work->outCircularFP
                ? (work->outCircularFP + (size_t)i * (size_t)work->circFPTotal) : nullptr;
            bool ok = druse_cchem_compute_fused_row(
                work->smilesList[i],
                work->descriptorIndices,
                work->descriptorCount,
                work->waveRadius,
                work->waveChannels,
                work->includeAutocorr2D,
                work->pharmRadius,
                work->pharmBits,
                work->circRadius,
                work->circBits,
                work->sanitize,
                descRow,
                waveRow,
                circRow
            );
            if (work->outValidMask) {
                work->outValidMask[i] = ok ? 1 : 0;
            }
        }
    }
    druse_cchem_tl_cleanup();
    return nullptr;
}

} // namespace

bool druse_qsar_compute_cchem_fused_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    const int32_t *descriptorIndices,
    int32_t descriptorCount,
    int32_t waveRadius,
    int32_t waveChannels,
    bool includeAutocorr2D,
    int32_t pharmRadius,
    int32_t pharmBits,
    int32_t circRadius,
    int32_t circBits,
    bool sanitize,
    double *outDescriptors,
    double *outWaveAutocorr,
    double *outCircularFP,
    uint8_t *outValidMask
) {
    const int32_t nDesc = (outDescriptors && descriptorCount > 0) ? descriptorCount : 0;
    const int32_t nWave = (outWaveAutocorr && waveRadius >= 0 && waveChannels > 0)
        ? (waveRadius + 1) * 2 * waveChannels : 0;
    const int32_t nAC   = (outWaveAutocorr && includeAutocorr2D) ? 310 : 0;
    const int32_t nWaveAC = nWave + nAC;
    const int32_t nPharm = (outCircularFP && pharmRadius >= 0 && pharmBits > 0) ? pharmBits : 0;
    const int32_t nCirc  = (outCircularFP && circRadius  >= 0 && circBits  > 0) ? circBits  : 0;
    const int32_t nCircFP = nPharm + nCirc;

    if (!smilesList || moleculeCount <= 0 || (nDesc <= 0 && nWaveAC <= 0 && nCircFP <= 0)) {
        return false;
    }

    (void)druse_qsar_descriptor_count();

    BatchFusedCchemWork work;
    work.smilesList = smilesList;
    work.moleculeCount = moleculeCount;
    work.descriptorIndices = descriptorIndices;
    work.descriptorCount = nDesc;
    work.waveRadius = waveRadius;
    work.waveChannels = waveChannels;
    work.includeAutocorr2D = includeAutocorr2D;
    work.waveACTotal = nWaveAC;
    work.pharmRadius = pharmRadius;
    work.pharmBits = pharmBits;
    work.circRadius = circRadius;
    work.circBits = circBits;
    work.circFPTotal = nCircFP;
    work.sanitize = sanitize;
    work.outDescriptors = (nDesc > 0) ? outDescriptors : nullptr;
    work.outWaveAutocorr = (nWaveAC > 0) ? outWaveAutocorr : nullptr;
    work.outCircularFP = (nCircFP > 0) ? outCircularFP : nullptr;
    work.outValidMask = outValidMask;
    work.chunk = (nDesc > 0) ? 8 : 24;

    unsigned hw = std::thread::hardware_concurrency();
    int32_t maxThreads = std::max(1, std::min((int32_t)(hw > 1 ? hw - 1 : 1), 16));
    int32_t numThreads = std::max(1, std::min(maxThreads, (moleculeCount + work.chunk - 1) / work.chunk));

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, (nDesc > 0 ? 8u : 4u) * 1024u * 1024u);

    std::vector<pthread_t> threads(numThreads);
    int32_t spawned = 0;
    for (int32_t t = 0; t < numThreads; ++t) {
        if (pthread_create(&threads[t], &attr, batchFusedCchemWorkerEntry, &work) == 0) {
            ++spawned;
        }
    }
    pthread_attr_destroy(&attr);

    for (int32_t t = 0; t < spawned; ++t) {
        pthread_join(threads[t], nullptr);
    }
    if (spawned == 0) {
        batchFusedCchemWorkerEntry(&work);
    }
    return true;
}

// ============================================================================
// MARK: - Parallel RDKit Structural Fingerprints (Morgan ECFP + MACCS 166)
// ============================================================================

bool druse_qsar_compute_fingerprints_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    int32_t morganRadius,
    int32_t morganBits,
    bool includeMACCS,
    double *outMatrix,
    uint8_t *outValidMask
) {
    const int32_t nMorgan = (morganRadius > 0 && morganBits > 0) ? morganBits : 0;
    const int32_t nMACCS = includeMACCS ? 166 : 0;
    const int32_t totalBits = nMorgan + nMACCS;
    if (!smilesList || moleculeCount <= 0 || totalBits <= 0 || !outMatrix) {
        return false;
    }

    druse::parallel_for(druse::BlockedRange<int32_t>(0, moleculeCount),
        [&](const druse::BlockedRange<int32_t> &r) {
            for (int32_t i = r.begin(); i < r.end(); ++i) {
                double *row = outMatrix + (size_t)i * (size_t)totalBits;
                std::fill(row, row + totalBits, std::numeric_limits<double>::quiet_NaN());

                const char *smi = smilesList[i];
                if (!smi || smi[0] == '\0') {
                    if (outValidMask) outValidMask[i] = 0;
                    continue;
                }

                bool ok = false;
                try {
                    std::unique_ptr<RDKit::ROMol> mol(RDKit::SmilesToMol(smi));
                    if (mol && mol->getNumAtoms() > 0) {
                        std::fill(row, row + totalBits, 0.0);
                        if (nMorgan > 0) {
                            std::unique_ptr<ExplicitBitVect> fp(
                                RDKit::MorganFingerprints::getFingerprintAsBitVect(
                                    *mol, (unsigned int)morganRadius, (unsigned int)nMorgan
                                )
                            );
                            if (fp) {
                                std::vector<int> onBits;
                                fp->getOnBits(onBits);
                                for (int b : onBits) {
                                    if (b >= 0 && b < nMorgan) row[b] = 1.0;
                                }
                            }
                        }
                        if (includeMACCS) {
                            std::unique_ptr<ExplicitBitVect> maccs(
                                RDKit::MACCSFingerprints::getFingerprintAsBitVect(*mol)
                            );
                            if (maccs) {
                                std::vector<int> onBits;
                                maccs->getOnBits(onBits);
                                // RDKit MACCS keys are 1-indexed in [1..166]
                                for (int b : onBits) {
                                    if (b >= 1 && b <= 166) row[nMorgan + (b - 1)] = 1.0;
                                }
                            }
                        }
                        ok = true;
                    }
                } catch (...) {
                    ok = false;
                }
                if (outValidMask) outValidMask[i] = ok ? 1 : 0;
            }
        });

    return true;
}

// ============================================================================
// MARK: - Internal Model Representation
// ============================================================================

namespace {

struct TreeNode {
    int32_t feature = -1;     // -1 for leaf
    double threshold = 0.0;
    int32_t left = -1;
    int32_t right = -1;
    double value = 0.0;
    bool defaultLeft = true;  // native missing-value (NaN) routing direction
    std::vector<std::pair<int32_t, double>> linearCoefs; // optional LightGBM linear leaf slopes
};

struct CARTTree {
    std::vector<TreeNode> nodes;

    double predict(const double *row) const {
        if (nodes.empty()) return 0.0;
        int32_t idx = 0;
        while (idx >= 0 && idx < (int32_t)nodes.size()) {
            const TreeNode &node = nodes[idx];
            if (node.feature < 0) {
                double val = node.value;
                for (const auto &lc : node.linearCoefs) {
                    double fv = row[lc.first];
                    if (std::isfinite(fv)) val += lc.second * fv;
                }
                return val;
            }
            double v = row[node.feature];
            if (!std::isfinite(v)) {
                idx = node.defaultLeft ? node.left : node.right;
            } else {
                idx = (v <= node.threshold) ? node.left : node.right;
            }
        }
        return 0.0;
    }

    double predictMatrixRow(const Eigen::MatrixXd &Z, int32_t row) const {
        if (nodes.empty()) return 0.0;
        int32_t idx = 0;
        while (idx >= 0 && idx < (int32_t)nodes.size()) {
            const TreeNode &node = nodes[idx];
            if (node.feature < 0) {
                double val = node.value;
                for (const auto &lc : node.linearCoefs) {
                    double fv = Z(row, lc.first);
                    if (std::isfinite(fv)) val += lc.second * fv;
                }
                return val;
            }
            double v = Z(row, node.feature);
            if (!std::isfinite(v)) {
                idx = node.defaultLeft ? node.left : node.right;
            } else {
                idx = (v <= node.threshold) ? node.left : node.right;
            }
        }
        return 0.0;
    }
};

struct Preprocessor {
    int32_t inputFeatures = 0;
    std::vector<int32_t> selectedIndices; // indices in [0, inputFeatures)
    std::vector<double> means;            // length == selectedIndices.size()
    std::vector<double> stds;             // length == selectedIndices.size()

    int32_t outputFeatures() const { return (int32_t)selectedIndices.size(); }

    void transformRow(const double *rawRow, int32_t rawLen, double *outRow, bool preserveNaN = false) const {
        const size_t p = selectedIndices.size();
        for (size_t j = 0; j < p; ++j) {
            int32_t src = selectedIndices[j];
            double v = (src >= 0 && src < rawLen) ? rawRow[src] : std::numeric_limits<double>::quiet_NaN();
            if (!std::isfinite(v)) {
                if (preserveNaN) {
                    outRow[j] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                v = means[j];
            }
            double z = (v - means[j]) / stds[j];
            if (!std::isfinite(z)) {
                outRow[j] = preserveNaN ? std::numeric_limits<double>::quiet_NaN() : 0.0;
                continue;
            }
            // Clamp extreme out-of-distribution values to stabilize linear predictions
            if (z > 25.0) z = 25.0;
            else if (z < -25.0) z = -25.0;
            outRow[j] = z;
        }
    }

    void transformSelectedRow(const double *selectedRawRow, int32_t selLen, double *outRow, bool preserveNaN = false) const {
        const size_t p = selectedIndices.size();
        for (size_t j = 0; j < p; ++j) {
            double v = ((int32_t)j < selLen) ? selectedRawRow[j] : std::numeric_limits<double>::quiet_NaN();
            if (!std::isfinite(v)) {
                if (preserveNaN) {
                    outRow[j] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                v = means[j];
            }
            double z = (v - means[j]) / stds[j];
            if (!std::isfinite(z)) {
                outRow[j] = preserveNaN ? std::numeric_limits<double>::quiet_NaN() : 0.0;
                continue;
            }
            if (z > 25.0) z = 25.0;
            else if (z < -25.0) z = -25.0;
            outRow[j] = z;
        }
    }

    Eigen::MatrixXd transformRows(
        const double *X,
        int32_t nFeatures,
        const std::vector<int32_t> &indices,
        bool preserveNaN = false
    ) const {
        const int32_t n = (int32_t)indices.size();
        const int32_t p = outputFeatures();
        Eigen::MatrixXd Z(n, p);
        std::vector<double> tmp(p);
        for (int32_t r = 0; r < n; ++r) {
            const double *src = X + (size_t)indices[r] * (size_t)nFeatures;
            transformRow(src, nFeatures, tmp.data(), preserveNaN);
            for (int32_t j = 0; j < p; ++j) {
                Z(r, j) = tmp[j];
            }
        }
        return Z;
    }
};

double computePearson(const double *a, const double *b, int32_t n) {
    if (n < 2) return 0.0;
    float64x2_t vSa = vdupq_n_f64(0.0), vSb = vdupq_n_f64(0.0);
    int32_t i = 0;
    for (; i + 2 <= n; i += 2) {
        vSa = vaddq_f64(vSa, vld1q_f64(a + i));
        vSb = vaddq_f64(vSb, vld1q_f64(b + i));
    }
    double ma = vaddvq_f64(vSa), mb = vaddvq_f64(vSb);
    for (; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;

    float64x2_t vMa = vdupq_n_f64(ma), vMb = vdupq_n_f64(mb);
    float64x2_t vNum = vdupq_n_f64(0.0), vDa = vdupq_n_f64(0.0), vDb = vdupq_n_f64(0.0);
    i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t xa = vsubq_f64(vld1q_f64(a + i), vMa);
        float64x2_t xb = vsubq_f64(vld1q_f64(b + i), vMb);
        vNum = vfmaq_f64(vNum, xa, xb);
        vDa  = vfmaq_f64(vDa,  xa, xa);
        vDb  = vfmaq_f64(vDb,  xb, xb);
    }
    double num = vaddvq_f64(vNum), da = vaddvq_f64(vDa), db = vaddvq_f64(vDb);
    for (; i < n; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    double denom = std::sqrt(da * db);
    return (denom > 1e-15) ? (num / denom) : 0.0;
}

std::vector<double> computeRanks(const std::vector<double> &v) {
    const size_t n = v.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) { return v[i] < v[j]; });
    std::vector<double> ranks(n, 0.0);
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && v[order[j]] == v[order[i]]) ++j;
        double avgRank = 0.5 * (double)(i + j - 1) + 1.0;
        for (size_t k = i; k < j; ++k) ranks[order[k]] = avgRank;
        i = j;
    }
    return ranks;
}

bool isBinaryTarget(const std::vector<double> &y) {
    bool hasZero = false, hasOne = false;
    for (double v : y) {
        if (std::fabs(v) < 1e-9) hasZero = true;
        else if (std::fabs(v - 1.0) < 1e-9) hasOne = true;
        else return false;
    }
    return hasZero && hasOne;
}

double computeROCAUC(const std::vector<double> &yTrue, const std::vector<double> &yScore) {
    const size_t n = yTrue.size();
    std::vector<double> ranks = computeRanks(yScore);
    double sumPosRanks = 0.0;
    double nPos = 0.0, nNeg = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (yTrue[i] > 0.5) {
            sumPosRanks += ranks[i];
            nPos += 1.0;
        } else {
            nNeg += 1.0;
        }
    }
    if (nPos <= 0.0 || nNeg <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    return (sumPosRanks - nPos * (nPos + 1.0) * 0.5) / (nPos * nNeg);
}

double computeYoudenThreshold(const std::vector<double> &yTrue, const std::vector<double> &yProb) {
    const size_t n = std::min(yTrue.size(), yProb.size());
    if (n < 10) return 0.5;
    int32_t totalPos = 0, totalNeg = 0;
    for (size_t i = 0; i < n; ++i) {
        if (yTrue[i] > 0.5) ++totalPos;
        else ++totalNeg;
    }
    if (totalPos < 3 || totalNeg < 3) return 0.5;

    // Scan 35 evenly spaced candidate thresholds in [0.15, 0.85]
    double bestThresh = 0.5;
    double bestJ = -2.0;
    for (int32_t s = 0; s <= 35; ++s) {
        double t = 0.15 + 0.02 * (double)s;
        int32_t tp = 0, tn = 0;
        for (size_t i = 0; i < n; ++i) {
            bool pos = yTrue[i] > 0.5;
            bool predPos = yProb[i] >= t;
            if (pos && predPos) ++tp;
            else if (!pos && !predPos) ++tn;
        }
        double tpr = (double)tp / (double)totalPos;
        double tnr = (double)tn / (double)totalNeg;
        double j = tpr + tnr - 1.0;
        // Slight preference for thresholds closer to 0.5 on exact ties
        if (j > bestJ + 1e-6 || (std::fabs(j - bestJ) <= 1e-6 && std::fabs(t - 0.5) < std::fabs(bestThresh - 0.5))) {
            bestJ = j;
            bestThresh = t;
        }
    }
    return bestThresh;
}

DruseQSARMetrics evaluateMetrics(
    const std::vector<double> &yTrue,
    const std::vector<double> &yPred,
    double decisionThreshold = 0.5
) {
    DruseQSARMetrics m{};
    m.r2 = std::numeric_limits<double>::quiet_NaN();
    m.rmse = std::numeric_limits<double>::quiet_NaN();
    m.mae = std::numeric_limits<double>::quiet_NaN();
    m.pearsonR = std::numeric_limits<double>::quiet_NaN();
    m.spearmanRho = std::numeric_limits<double>::quiet_NaN();
    m.rocAuc = std::numeric_limits<double>::quiet_NaN();
    m.balancedAccuracy = std::numeric_limits<double>::quiet_NaN();
    m.sampleCount = 0;

    std::vector<double> yt, yp;
    yt.reserve(yTrue.size());
    yp.reserve(yPred.size());
    for (size_t i = 0; i < yTrue.size() && i < yPred.size(); ++i) {
        if (std::isfinite(yTrue[i]) && std::isfinite(yPred[i])) {
            yt.push_back(yTrue[i]);
            yp.push_back(yPred[i]);
        }
    }

    const int32_t n = (int32_t)yt.size();
    m.sampleCount = n;
    if (n == 0) return m;

    double meanY = 0.0;
    for (double v : yt) meanY += v;
    meanY /= (double)n;

    double sse = 0.0, sst = 0.0, sae = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double err = yp[i] - yt[i];
        sse += err * err;
        sae += std::fabs(err);
        double dy = yt[i] - meanY;
        sst += dy * dy;
    }

    m.rmse = std::sqrt(sse / (double)n);
    m.mae = sae / (double)n;
    m.r2 = (sst > 1e-15) ? (1.0 - sse / sst) : 0.0;
    if (n >= 2) {
        m.pearsonR = computePearson(yt.data(), yp.data(), n);
        auto r1 = computeRanks(yt);
        auto r2 = computeRanks(yp);
        m.spearmanRho = computePearson(r1.data(), r2.data(), n);
    }

    if (isBinaryTarget(yt)) {
        m.rocAuc = computeROCAUC(yt, yp);
        const double thr = std::isfinite(decisionThreshold) ? std::clamp(decisionThreshold, 0.05, 0.95) : 0.5;
        int32_t tp = 0, tn = 0, fp = 0, fn = 0;
        for (int32_t i = 0; i < n; ++i) {
            bool pos = yt[i] > 0.5;
            bool predPos = yp[i] >= thr;
            if (pos && predPos) ++tp;
            else if (!pos && !predPos) ++tn;
            else if (!pos && predPos) ++fp;
            else ++fn;
        }
        double tpr = (tp + fn > 0) ? (double)tp / (double)(tp + fn) : 0.0;
        double tnr = (tn + fp > 0) ? (double)tn / (double)(tn + fp) : 0.0;
        m.balancedAccuracy = 0.5 * (tpr + tnr);
    }
    return m;
}

Preprocessor fitPreprocessor(
    const double *X,
    const double *y,
    int32_t nFeatures,
    const std::vector<int32_t> &trainIdx,
    const DruseQSARConfig &cfg
) {
    Preprocessor prep;
    prep.inputFeatures = nFeatures;

    const int32_t n = (int32_t)trainIdx.size();
    if (n <= 1 || nFeatures <= 0) return prep;

    const double varThresh = cfg.varianceThreshold > 0.0 ? cfg.varianceThreshold : 1e-12;
    const bool isTreeModel = (
        cfg.modelType == DRUSE_QSAR_XGBOOST_METAL ||
        cfg.modelType == DRUSE_QSAR_RANDOM_FOREST ||
        cfg.modelType == DRUSE_QSAR_GBDT
    );
    const int32_t minBinarySupport = std::max(2, std::min(6, n / 120));

    std::vector<double> yTrain(n);
    for (int32_t i = 0; i < n; ++i) yTrain[i] = y[trainIdx[i]];

    struct Candidate {
        int32_t col;
        double mean;
        double std;
        double absCorrY;
        bool isBinary;
        int32_t minoritySupport;
    };

    std::vector<Candidate> allCands(nFeatures);
    std::vector<uint8_t> keepFlag(nFeatures, 0);

    // Parallel column statistics & Pearson |r(x, y)| across all descriptors
    druse::parallel_for(druse::BlockedRange<int32_t>(0, nFeatures),
        [&](const druse::BlockedRange<int32_t> &rg) {
            std::vector<double> colBuf(n);
            for (int32_t j = rg.begin(); j < rg.end(); ++j) {
                double sum = 0.0;
                int32_t finiteCount = 0;
                int32_t onesCount = 0;
                int32_t zerosCount = 0;
                bool allBinary = true;
                for (int32_t i = 0; i < n; ++i) {
                    double v = X[(size_t)trainIdx[i] * (size_t)nFeatures + (size_t)j];
                    if (std::isfinite(v)) {
                        sum += v;
                        ++finiteCount;
                        if (allBinary) {
                            if (std::fabs(v) < 1e-12) ++zerosCount;
                            else if (std::fabs(v - 1.0) < 1e-12) ++onesCount;
                            else allBinary = false;
                        }
                    }
                }
                if (finiteCount < std::max(2, n / 2)) continue;
                double mean = sum / (double)finiteCount;

                double sq = 0.0;
                for (int32_t i = 0; i < n; ++i) {
                    double v = X[(size_t)trainIdx[i] * (size_t)nFeatures + (size_t)j];
                    if (!std::isfinite(v)) v = mean;
                    colBuf[i] = v;
                    double d = v - mean;
                    sq += d * d;
                }
                double var = sq / (double)n;
                if (!(var > varThresh) || !std::isfinite(var)) continue;

                double stdVal = std::sqrt(var);
                double r = std::fabs(computePearson(colBuf.data(), yTrain.data(), n));
                if (!std::isfinite(r)) r = 0.0;

                int32_t minSup = std::min(onesCount, zerosCount);
                allCands[j] = { j, mean, stdVal, r, allBinary, minSup };
                keepFlag[j] = 1;
            }
        });

    std::vector<Candidate> continuousCands;
    std::vector<Candidate> binaryCands;
    continuousCands.reserve(nFeatures);
    for (int32_t j = 0; j < nFeatures; ++j) {
        if (!keepFlag[j]) continue;
        const auto &c = allCands[j];
        if (c.isBinary && isTreeModel) {
            if (c.minoritySupport >= minBinarySupport) binaryCands.push_back(c);
        } else {
            continuousCands.push_back(c);
        }
    }

    // BLAS-vectorized collinearity pruning on continuous descriptors (Eigen GEMV)
    if (cfg.maxCorrelation > 0.0 && cfg.maxCorrelation < 0.9999 && continuousCands.size() > 1) {
        std::sort(continuousCands.begin(), continuousCands.end(),
            [](const Candidate &a, const Candidate &b) { return a.absCorrY > b.absCorrY; });

        const int32_t maxCap = (cfg.maxFeatures > 0)
            ? std::min<int32_t>(cfg.maxFeatures, (int32_t)continuousCands.size())
            : (int32_t)continuousCands.size();
        std::vector<Candidate> pruned;
        pruned.reserve((size_t)maxCap);
        Eigen::MatrixXd prunedMat(n, maxCap);
        Eigen::VectorXd z(n);
        int32_t prunedCount = 0;

        const double maxCorr = cfg.maxCorrelation;
        const double invN = 1.0 / (double)n;
        for (const auto &c : continuousCands) {
            for (int32_t i = 0; i < n; ++i) {
                double v = X[(size_t)trainIdx[i] * (size_t)nFeatures + (size_t)c.col];
                if (!std::isfinite(v)) v = c.mean;
                z[i] = (v - c.mean) / c.std;
            }
            bool redundant = false;
            if (prunedCount > 0) {
                Eigen::VectorXd corrs = (prunedMat.leftCols(prunedCount).transpose() * z) * invN;
                if (corrs.cwiseAbs().maxCoeff() > maxCorr) redundant = true;
            }
            if (!redundant) {
                pruned.push_back(c);
                prunedMat.col(prunedCount++) = z;
                if (prunedCount >= maxCap) break;
            }
        }
        continuousCands = std::move(pruned);
    } else if (cfg.maxFeatures > 0 && (int32_t)continuousCands.size() > cfg.maxFeatures) {
        std::partial_sort(
            continuousCands.begin(),
            continuousCands.begin() + cfg.maxFeatures,
            continuousCands.end(),
            [](const Candidate &a, const Candidate &b) { return a.absCorrY > b.absCorrY; }
        );
        continuousCands.resize(cfg.maxFeatures);
    }

    // In Hybrid mode (continuous + true binary fingerprints >= 128 bits), keep
    // continuous set concise (~250 max) when feature pruning is enabled so dense
    // continuous features don't drown out binary pharmacophore bits in tree colsample.
    // Do NOT trigger on a small number of {0, 1} descriptor indicator columns, or when
    // the caller explicitly disabled pruning (maxFeatures == 0 && maxCorrelation >= 0.9999).
    const bool pruningEnabled = (cfg.maxFeatures > 0) ||
                                (cfg.maxCorrelation > 0.0 && cfg.maxCorrelation < 0.9999);
    if (isTreeModel && pruningEnabled && binaryCands.size() >= 128 && !continuousCands.empty()) {
        const int32_t hybridContCap = (cfg.maxFeatures > 0) ? std::min(cfg.maxFeatures, 250) : 250;
        if ((int32_t)continuousCands.size() > hybridContCap) {
            std::partial_sort(
                continuousCands.begin(),
                continuousCands.begin() + hybridContCap,
                continuousCands.end(),
                [](const Candidate &a, const Candidate &b) { return a.absCorrY > b.absCorrY; }
            );
            continuousCands.resize(hybridContCap);
        }
    }

    // Merge surviving continuous and binary columns
    std::vector<Candidate> candidates;
    candidates.reserve(continuousCands.size() + binaryCands.size());
    candidates.insert(candidates.end(), continuousCands.begin(), continuousCands.end());
    candidates.insert(candidates.end(), binaryCands.begin(), binaryCands.end());

    // Sort back by original column index for deterministic ordering
    std::sort(candidates.begin(), candidates.end(),
        [](const Candidate &a, const Candidate &b) { return a.col < b.col; });

    prep.selectedIndices.reserve(candidates.size());
    prep.means.reserve(candidates.size());
    prep.stds.reserve(candidates.size());
    for (const auto &c : candidates) {
        prep.selectedIndices.push_back(c.col);
        prep.means.push_back(c.mean);
        prep.stds.push_back(c.std);
    }
    return prep;
}

// ============================================================================
// MARK: - Applicability Domain (Standardized k-NN Distance)
// ============================================================================

struct ApplicabilityDomain {
    int32_t k = 5;
    int32_t nFeatures = 0;
    double threshold = 1.0;
    std::vector<double> refData; // row-major [nRef x nFeatures]
    int32_t nRef = 0;

    void fit(const Eigen::MatrixXd &Z, uint32_t seed) {
        const int32_t n = (int32_t)Z.rows();
        const int32_t p = (int32_t)Z.cols();
        nFeatures = p;
        refData.clear();
        nRef = 0;
        if (n <= 1 || p <= 0) {
            threshold = 1.0;
            return;
        }

        // Subsample up to 512 reference points for O(1) fast inference
        const int32_t maxRef = 512;
        std::vector<int32_t> refIdx(n);
        std::iota(refIdx.begin(), refIdx.end(), 0);
        if (n > maxRef) {
            std::mt19937 rng(seed ^ 0xA5A55A5Au);
            std::shuffle(refIdx.begin(), refIdx.end(), rng);
            refIdx.resize(maxRef);
        }

        nRef = (int32_t)refIdx.size();
        k = std::min(5, std::max(1, nRef - 1));
        refData.resize((size_t)nRef * (size_t)p);
        for (int32_t i = 0; i < nRef; ++i) {
            for (int32_t j = 0; j < p; ++j) {
                refData[(size_t)i * (size_t)p + (size_t)j] = Z(refIdx[i], j);
            }
        }

        // Compute leave-one-out k-NN distances on the reference set using 4-row-tiled NEON f64
        std::vector<double> looDists(nRef, 0.0);
        const double invP = 1.0 / (double)p;
        auto sqDistNeon = [&](const double *ri, const double *rj) -> double {
            float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
            int32_t c = 0;
            for (; c + 4 <= p; c += 4) {
                float64x2_t d0 = vsubq_f64(vld1q_f64(ri + c),     vld1q_f64(rj + c));
                float64x2_t d1 = vsubq_f64(vld1q_f64(ri + c + 2), vld1q_f64(rj + c + 2));
                s0 = vfmaq_f64(s0, d0, d0);
                s1 = vfmaq_f64(s1, d1, d1);
            }
            s0 = vaddq_f64(s0, s1);
            for (; c + 2 <= p; c += 2) {
                float64x2_t d0 = vsubq_f64(vld1q_f64(ri + c), vld1q_f64(rj + c));
                s0 = vfmaq_f64(s0, d0, d0);
            }
            double sq = vaddvq_f64(s0);
            for (; c < p; ++c) { double diff = ri[c] - rj[c]; sq += diff * diff; }
            return sq;
        };
        std::vector<double> d;
        d.reserve(nRef - 1);
        for (int32_t i = 0; i < nRef; ++i) {
            d.clear();
            const double *ri = &refData[(size_t)i * (size_t)p];
            for (int32_t j = 0; j < nRef; ++j) {
                if (i == j) continue;
                const double *rj = &refData[(size_t)j * (size_t)p];
                d.push_back(std::sqrt(sqDistNeon(ri, rj) * invP));
            }
            std::nth_element(d.begin(), d.begin() + k, d.end());
            double meanK = 0.0;
            for (int32_t m = 0; m < k; ++m) meanK += d[m];
            looDists[i] = meanK / (double)k;
        }
        std::sort(looDists.begin(), looDists.end());
        size_t idx95 = (size_t)std::floor(0.95 * (double)(nRef - 1));
        if (idx95 >= looDists.size()) idx95 = looDists.size() - 1;
        threshold = std::max(1e-6, looDists[idx95]);
    }

    double distance(const double *zRow, bool excludeExactZero = false) const {
        if (nRef == 0 || nFeatures == 0) return 0.0;
        const int32_t p = nFeatures;
        const double invP = 1.0 / (double)p;

        // Stack-allocated distance buffer for nRef <= 512 (zero heap allocation per molecule)
        double stackD[512];
        std::vector<double> heapD;
        double *dBuf = stackD;
        if (nRef > 512) { heapD.resize((size_t)nRef); dBuf = heapD.data(); }
        int32_t dCount = 0;

        // 4-row-tiled NEON f64: reuse zRow in registers across 4 reference rows at once!
        int32_t i = 0;
        for (; i + 4 <= nRef; i += 4) {
            const double *r0 = &refData[(size_t)(i + 0) * (size_t)p];
            const double *r1 = &refData[(size_t)(i + 1) * (size_t)p];
            const double *r2 = &refData[(size_t)(i + 2) * (size_t)p];
            const double *r3 = &refData[(size_t)(i + 3) * (size_t)p];
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
            float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
            int32_t c = 0;
            for (; c + 2 <= p; c += 2) {
                float64x2_t vz = vld1q_f64(zRow + c);
                float64x2_t d0 = vsubq_f64(vz, vld1q_f64(r0 + c));
                float64x2_t d1 = vsubq_f64(vz, vld1q_f64(r1 + c));
                float64x2_t d2 = vsubq_f64(vz, vld1q_f64(r2 + c));
                float64x2_t d3 = vsubq_f64(vz, vld1q_f64(r3 + c));
                a0 = vfmaq_f64(a0, d0, d0);
                a1 = vfmaq_f64(a1, d1, d1);
                a2 = vfmaq_f64(a2, d2, d2);
                a3 = vfmaq_f64(a3, d3, d3);
            }
            double sq[4] = { vaddvq_f64(a0), vaddvq_f64(a1), vaddvq_f64(a2), vaddvq_f64(a3) };
            for (; c < p; ++c) {
                double z = zRow[c];
                double d0 = z - r0[c], d1 = z - r1[c], d2 = z - r2[c], d3 = z - r3[c];
                sq[0] += d0*d0; sq[1] += d1*d1; sq[2] += d2*d2; sq[3] += d3*d3;
            }
            for (int lane = 0; lane < 4; ++lane) {
                double dist = std::sqrt(sq[lane] * invP);
                if (excludeExactZero && dist < 1e-12) continue;
                dBuf[dCount++] = dist;
            }
        }
        for (; i < nRef; ++i) {
            const double *ri = &refData[(size_t)i * (size_t)p];
            float64x2_t acc = vdupq_n_f64(0.0);
            int32_t c = 0;
            for (; c + 2 <= p; c += 2) {
                float64x2_t diff = vsubq_f64(vld1q_f64(zRow + c), vld1q_f64(ri + c));
                acc = vfmaq_f64(acc, diff, diff);
            }
            double sq = vaddvq_f64(acc);
            for (; c < p; ++c) { double diff = zRow[c] - ri[c]; sq += diff * diff; }
            double dist = std::sqrt(sq * invP);
            if (excludeExactZero && dist < 1e-12) continue;
            dBuf[dCount++] = dist;
        }
        if (dCount == 0) return 0.0;
        int32_t kk = std::min(k, dCount);
        std::nth_element(dBuf, dBuf + kk, dBuf + dCount);
        double sum = 0.0;
        for (int32_t m = 0; m < kk; ++m) sum += dBuf[m];
        return sum / (double)kk;
    }
};

// ============================================================================
// MARK: - CART Tree Builder (for Random Forest & GBDT)
// ============================================================================

struct TreeFitParams {
    int32_t maxDepth = 8;
    int32_t minSamplesLeaf = 3;
    double regLambda = 0.0;      // 0 for RF variance reduction, >0 for GBDT L2 leaf regularization
    int32_t mtry = 1;
    bool isGBDT = false;
};

void buildTreeRecursive(
    const Eigen::MatrixXd &Z,
    const std::vector<double> &targets, // y for RF, negative residuals (-g) for GBDT
    const std::vector<int32_t> &rows,
    int32_t depth,
    const TreeFitParams &params,
    std::mt19937 &rng,
    std::vector<TreeNode> &nodes,
    std::vector<double> &featImportance,
    int32_t nodeIdx
) {
    const int32_t n = (int32_t)rows.size();
    const int32_t p = (int32_t)Z.cols();

    double sumT = 0.0;
    for (int32_t r : rows) sumT += targets[r];

    const double leafVal = params.isGBDT
        ? (sumT / ((double)n + params.regLambda))
        : (sumT / (double)n);

    nodes[nodeIdx].feature = -1;
    nodes[nodeIdx].value = leafVal;

    if (depth >= params.maxDepth || n < 2 * params.minSamplesLeaf) {
        return;
    }

    // Check if target is constant
    double minY = targets[rows[0]], maxY = targets[rows[0]];
    for (int32_t r : rows) {
        if (targets[r] < minY) minY = targets[r];
        if (targets[r] > maxY) maxY = targets[r];
    }
    if (maxY - minY < 1e-12) return;

    // Sample candidate features
    std::vector<int32_t> candidateFeats(p);
    std::iota(candidateFeats.begin(), candidateFeats.end(), 0);
    int32_t mtry = std::min(p, std::max(1, params.mtry));
    if (mtry < p) {
        for (int32_t i = 0; i < mtry; ++i) {
            std::uniform_int_distribution<int32_t> dist(i, p - 1);
            std::swap(candidateFeats[i], candidateFeats[dist(rng)]);
        }
        candidateFeats.resize(mtry);
    }

    const double lambda = params.isGBDT ? params.regLambda : 0.0;
    const double parentScore = (sumT * sumT) / ((double)n + lambda);

    int32_t bestFeat = -1;
    double bestThresh = 0.0;
    double bestGain = 1e-12;

    std::vector<std::pair<double, double>> vals(n);
    for (int32_t f : candidateFeats) {
        for (int32_t i = 0; i < n; ++i) {
            int32_t r = rows[i];
            vals[i] = { Z(r, f), targets[r] };
        }
        std::sort(vals.begin(), vals.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

        if (vals.back().first - vals.front().first < 1e-12) continue;

        double leftSum = 0.0;
        const int32_t step = (n > 256) ? std::max(1, n / 64) : 1;

        for (int32_t i = 0; i < n - params.minSamplesLeaf; ++i) {
            leftSum += vals[i].second;
            int32_t leftCount = i + 1;
            if (leftCount < params.minSamplesLeaf) continue;
            if (step > 1 && (i % step != 0) && (i != n - params.minSamplesLeaf - 1)) continue;
            if (vals[i].first == vals[i + 1].first) continue;

            int32_t rightCount = n - leftCount;
            double rightSum = sumT - leftSum;
            double score = (leftSum * leftSum) / ((double)leftCount + lambda)
                         + (rightSum * rightSum) / ((double)rightCount + lambda);
            double gain = score - parentScore;
            if (gain > bestGain) {
                bestGain = gain;
                bestFeat = f;
                bestThresh = 0.5 * (vals[i].first + vals[i + 1].first);
            }
        }
    }

    if (bestFeat < 0) return;

    std::vector<int32_t> leftRows, rightRows;
    leftRows.reserve(n);
    rightRows.reserve(n);
    for (int32_t r : rows) {
        if (Z(r, bestFeat) <= bestThresh) leftRows.push_back(r);
        else rightRows.push_back(r);
    }

    if ((int32_t)leftRows.size() < params.minSamplesLeaf ||
        (int32_t)rightRows.size() < params.minSamplesLeaf) {
        return;
    }

    featImportance[bestFeat] += bestGain;

    int32_t leftIdx = (int32_t)nodes.size();
    nodes.emplace_back();
    int32_t rightIdx = (int32_t)nodes.size();
    nodes.emplace_back();

    nodes[nodeIdx].feature = bestFeat;
    nodes[nodeIdx].threshold = bestThresh;
    nodes[nodeIdx].left = leftIdx;
    nodes[nodeIdx].right = rightIdx;

    buildTreeRecursive(Z, targets, leftRows, depth + 1, params, rng, nodes, featImportance, leftIdx);
    buildTreeRecursive(Z, targets, rightRows, depth + 1, params, rng, nodes, featImportance, rightIdx);
}

// ============================================================================
// MARK: - Core Fitted Estimator (operates on standardized Z)
// ============================================================================

struct FittedEstimator {
    int32_t modelType = DRUSE_QSAR_RIDGE;
    double intercept = 0.0;
    double learningRate = 0.1;         // GBDT / XGBoost Metal
    double residualRMSE = 0.0;         // for non-RF uncertainty estimate
    bool isLogistic = false;           // true for binary log-loss XGBoost Metal
    bool usedMetalGPU = false;
    int32_t bestIteration = 0;         // effective tree count after early stopping
    double decisionThreshold = 0.5;    // calibrated Youden threshold for binary targets

    // Linear / PLS weights in standardized space
    std::vector<double> weights;       // length p

    // Tree ensembles (RF, GBDT, or XGBoost Metal)
    std::vector<CARTTree> trees;

    // Optional LightGBM Exclusive Feature Bundling (EFB) projection for XGBoost Metal
    std::vector<int32_t> efbPassthrough;             // original feature indices kept as-is
    std::vector<std::vector<int32_t>> efbBundles;    // each bundle packs <= 16 sparse binary features
    std::vector<std::vector<double>> efbBitThresh;   // midpoint thresholds (standardized space) per bundled bit

    // Optional Smooth Tanimoto Kernel Ridge Blender (for binary fingerprints)
    struct TanimotoBlendModel {
        double blendWeight = 0.0;                    // 0 = inactive; in (0, 1] when active
        double intercept = 0.0;
        bool isLogistic = false;
        std::vector<int32_t> binCols;                // feature indices in Z (length B)
        std::vector<double> binThresh;               // midpoint thresholds in Z (length B)
        std::vector<double> dualWeights;             // length nSupport
        std::vector<int32_t> supportBitOffsets;      // CSR offsets (length nSupport + 1)
        std::vector<int32_t> supportOnBits;          // sparse active bit indices in [0, B)
        // Packed 128-bit-aligned support bitsets for ARM64 NEON vcntq_u8 inference (derived, not serialized)
        std::vector<uint64_t> supportPacked;
        std::vector<uint32_t> supportPop;
        size_t packedWords = 0;

        bool active() const { return blendWeight > 1e-6 && !dualWeights.empty() && !binCols.empty(); }

        void buildPackedCache() {
            const size_t nBits = binCols.size();
            const size_t nSup = dualWeights.size();
            if (nBits == 0 || nSup == 0 || supportBitOffsets.size() < nSup + 1) {
                supportPacked.clear(); supportPop.clear(); packedWords = 0;
                return;
            }
            packedWords = std::max<size_t>(2, ((nBits + 127) / 128) * 2);
            supportPacked.assign(nSup * packedWords, 0ULL);
            supportPop.resize(nSup);
            for (size_t s = 0; s < nSup; ++s) {
                int32_t beg = supportBitOffsets[s];
                int32_t end = supportBitOffsets[s + 1];
                supportPop[s] = (uint32_t)(end - beg);
                uint64_t *dst = supportPacked.data() + s * packedWords;
                for (int32_t k = beg; k < end; ++k) {
                    int32_t bit = supportOnBits[(size_t)k];
                    if (bit >= 0 && (size_t)bit < nBits) {
                        dst[(size_t)bit >> 6] |= (1ULL << (bit & 63));
                    }
                }
            }
        }

        double evalPackedQuery(const uint64_t *qWords, uint32_t qCount) const {
            const size_t nSup = dualWeights.size();
            const size_t nBytes = packedWords * 8;
            const uint8_t *qb = reinterpret_cast<const uint8_t *>(qWords);
            double pred = intercept;
            for (size_t s = 0; s < nSup; ++s) {
                const uint8_t *sb = reinterpret_cast<const uint8_t *>(supportPacked.data() + s * packedWords);
                uint32x4_t acc = vdupq_n_u32(0);
                for (size_t b = 0; b < nBytes; b += 16) {
                    uint8x16_t ci = vcntq_u8(vandq_u8(vld1q_u8(qb + b), vld1q_u8(sb + b)));
                    acc = vpadalq_u16(acc, vpaddlq_u8(ci));
                }
                uint32_t inter = vaddvq_u32(acc);
                if (inter > 0) {
                    double denom = (double)(qCount + supportPop[s] - inter);
                    pred += dualWeights[s] * ((double)inter / std::max(1.0, denom));
                }
            }
            if (isLogistic) {
                double prob = std::clamp(pred, 0.02, 0.98);
                return std::log(prob / (1.0 - prob));
            }
            return pred;
        }

        double predictRawRow(const double *zRow, int32_t p) const {
            const size_t nBits = binCols.size();
            const size_t nSup = dualWeights.size();
            if (nBits == 0 || nSup == 0) return intercept;

            if (packedWords > 0 && supportPacked.size() == nSup * packedWords) {
                uint64_t stackQ[64];
                std::vector<uint64_t> heapQ;
                uint64_t *qWords = stackQ;
                if (packedWords > 64) { heapQ.assign(packedWords, 0ULL); qWords = heapQ.data(); }
                else { std::memset(stackQ, 0, packedWords * sizeof(uint64_t)); }
                uint32_t qCount = 0;
                for (size_t b = 0; b < nBits; ++b) {
                    int32_t col = binCols[b];
                    if (col >= 0 && col < p && std::isfinite(zRow[col]) && zRow[col] > binThresh[b]) {
                        qWords[b >> 6] |= (1ULL << (b & 63));
                        ++qCount;
                    }
                }
                return evalPackedQuery(qWords, qCount);
            }

            std::vector<uint8_t> qBits(nBits, 0);
            uint32_t qCount = 0;
            for (size_t b = 0; b < nBits; ++b) {
                int32_t col = binCols[b];
                if (col >= 0 && col < p && std::isfinite(zRow[col]) && zRow[col] > binThresh[b]) {
                    qBits[b] = 1;
                    ++qCount;
                }
            }
            double pred = intercept;
            for (size_t s = 0; s < nSup; ++s) {
                int32_t beg = supportBitOffsets[s];
                int32_t end = supportBitOffsets[s + 1];
                uint32_t sCount = (uint32_t)(end - beg);
                uint32_t inter = 0;
                for (int32_t k = beg; k < end; ++k) inter += qBits[(size_t)supportOnBits[k]];
                if (inter > 0) {
                    double denom = (double)(qCount + sCount - inter);
                    pred += dualWeights[s] * ((double)inter / std::max(1.0, denom));
                }
            }
            if (isLogistic) {
                double prob = std::clamp(pred, 0.02, 0.98);
                return std::log(prob / (1.0 - prob));
            }
            return pred;
        }

        double predictRawMatrixRow(const Eigen::MatrixXd &Z, int32_t row) const {
            const int32_t p = (int32_t)Z.cols();
            const size_t nBits = binCols.size();
            const size_t nSup = dualWeights.size();
            if (nBits == 0 || nSup == 0) return intercept;

            if (packedWords > 0 && supportPacked.size() == nSup * packedWords) {
                uint64_t stackQ[64];
                std::vector<uint64_t> heapQ;
                uint64_t *qWords = stackQ;
                if (packedWords > 64) { heapQ.assign(packedWords, 0ULL); qWords = heapQ.data(); }
                else { std::memset(stackQ, 0, packedWords * sizeof(uint64_t)); }
                uint32_t qCount = 0;
                for (size_t b = 0; b < nBits; ++b) {
                    int32_t col = binCols[b];
                    if (col >= 0 && col < p) {
                        double v = Z(row, col);
                        if (std::isfinite(v) && v > binThresh[b]) {
                            qWords[b >> 6] |= (1ULL << (b & 63));
                            ++qCount;
                        }
                    }
                }
                return evalPackedQuery(qWords, qCount);
            }

            std::vector<uint8_t> qBits(nBits, 0);
            uint32_t qCount = 0;
            for (size_t b = 0; b < nBits; ++b) {
                int32_t col = binCols[b];
                if (col >= 0 && col < p) {
                    double v = Z(row, col);
                    if (std::isfinite(v) && v > binThresh[b]) {
                        qBits[b] = 1;
                        ++qCount;
                    }
                }
            }
            double pred = intercept;
            for (size_t s = 0; s < nSup; ++s) {
                int32_t beg = supportBitOffsets[s];
                int32_t end = supportBitOffsets[s + 1];
                uint32_t sCount = (uint32_t)(end - beg);
                uint32_t inter = 0;
                for (int32_t k = beg; k < end; ++k) inter += qBits[(size_t)supportOnBits[k]];
                if (inter > 0) {
                    double denom = (double)(qCount + sCount - inter);
                    pred += dualWeights[s] * ((double)inter / std::max(1.0, denom));
                }
            }
            if (isLogistic) {
                double prob = std::clamp(pred, 0.02, 0.98);
                return std::log(prob / (1.0 - prob));
            }
            return pred;
        }
    };
    TanimotoBlendModel tanimoto;

    // Diagnostics
    std::vector<double> importances;   // length p, non-negative, sum to 1
    std::vector<double> coefficients;  // length p (linear/PLS signed weights, 0 for trees)

    bool hasEFB() const { return !efbBundles.empty(); }

    void projectRowEFB(const double *zRow, int32_t p, std::vector<double> &outEff) const {
        const size_t nPass = efbPassthrough.size();
        const size_t nBund = efbBundles.size();
        outEff.resize(nPass + nBund);
        for (size_t i = 0; i < nPass; ++i) {
            int32_t src = efbPassthrough[i];
            outEff[i] = (src >= 0 && src < p) ? zRow[src] : std::numeric_limits<double>::quiet_NaN();
        }
        for (size_t b = 0; b < nBund; ++b) {
            const auto &bits = efbBundles[b];
            const auto &thrs = efbBitThresh[b];
            double val = 0.0;
            for (size_t k = 0; k < bits.size(); ++k) {
                int32_t src = bits[k];
                if (src >= 0 && src < p && std::isfinite(zRow[src]) && zRow[src] > thrs[k]) {
                    val = (double)(k + 1);
                    break;
                }
            }
            outEff[nPass + b] = val;
        }
    }

    Eigen::MatrixXd projectMatrixEFB(const Eigen::MatrixXd &Z) const {
        const int32_t n = (int32_t)Z.rows();
        const int32_t p = (int32_t)Z.cols();
        const int32_t pEff = (int32_t)(efbPassthrough.size() + efbBundles.size());
        Eigen::MatrixXd Zeff(n, pEff);
        const size_t nPass = efbPassthrough.size();
        for (size_t i = 0; i < nPass; ++i) {
            int32_t src = efbPassthrough[i];
            if (src >= 0 && src < p) Zeff.col((Eigen::Index)i) = Z.col(src);
            else Zeff.col((Eigen::Index)i).setConstant(std::numeric_limits<double>::quiet_NaN());
        }
        for (size_t b = 0; b < efbBundles.size(); ++b) {
            const auto &bits = efbBundles[b];
            const auto &thrs = efbBitThresh[b];
            for (int32_t r = 0; r < n; ++r) {
                double val = 0.0;
                for (size_t k = 0; k < bits.size(); ++k) {
                    int32_t src = bits[k];
                    double v = (src >= 0 && src < p) ? Z(r, src) : 0.0;
                    if (std::isfinite(v) && v > thrs[k]) {
                        val = (double)(k + 1);
                        break;
                    }
                }
                Zeff(r, (Eigen::Index)(nPass + b)) = val;
            }
        }
        return Zeff;
    }

    static inline double sigmoid(double x) {
        if (x >= 0.0) {
            double e = std::exp(-x);
            return 1.0 / (1.0 + e);
        } else {
            double e = std::exp(x);
            return e / (1.0 + e);
        }
    }

    void predictRow(const double *zRow, int32_t p, double &outPred, double &outUncert) const {
        if (modelType == DRUSE_QSAR_RIDGE ||
            modelType == DRUSE_QSAR_ELASTIC_NET ||
            modelType == DRUSE_QSAR_PLS) {
            double s = intercept;
            int32_t len = std::min(p, (int32_t)weights.size());
            for (int32_t j = 0; j < len; ++j) s += weights[j] * zRow[j];
            outPred = s;
            outUncert = residualRMSE;
            return;
        }

        if (modelType == DRUSE_QSAR_RANDOM_FOREST) {
            if (trees.empty()) {
                outPred = intercept;
                outUncert = residualRMSE;
                return;
            }
            double mean = 0.0;
            double m2 = 0.0;
            int32_t count = 0;
            for (const auto &tree : trees) {
                double v = tree.predict(zRow);
                ++count;
                double delta = v - mean;
                mean += delta / (double)count;
                m2 += delta * (v - mean);
            }
            outPred = mean;
            outUncert = (count > 1) ? std::sqrt(m2 / (double)(count - 1)) : residualRMSE;
            return;
        }

        // GBDT or XGBoost Metal
        const double *featRow = zRow;
        std::vector<double> effBuf;
        if (hasEFB()) {
            projectRowEFB(zRow, p, effBuf);
            featRow = effBuf.data();
        }
        double s = intercept;
        for (const auto &tree : trees) {
            s += learningRate * tree.predict(featRow);
        }
        if (tanimoto.active()) {
            s += tanimoto.blendWeight * tanimoto.predictRawRow(zRow, p);
        }
        if (isLogistic) {
            double prob = sigmoid(s);
            outPred = prob;
            outUncert = std::sqrt(std::max(0.0, prob * (1.0 - prob)));
        } else {
            outPred = s;
            outUncert = residualRMSE;
        }
    }

    std::vector<double> predictMatrix(const Eigen::MatrixXd &Z) const {
        const int32_t n = (int32_t)Z.rows();
        const int32_t p = (int32_t)Z.cols();
        std::vector<double> out(n, 0.0);

        // Zero-copy fast path for tree ensembles (avoids O(n*p) row buffer copies)
        if (modelType == DRUSE_QSAR_GBDT || modelType == DRUSE_QSAR_XGBOOST_METAL) {
            Eigen::MatrixXd ZeffStorage;
            const Eigen::MatrixXd &Zuse = hasEFB() ? (ZeffStorage = projectMatrixEFB(Z)) : Z;
            const bool useTan = tanimoto.active();
            for (int32_t i = 0; i < n; ++i) {
                double s = intercept;
                for (const auto &tree : trees) {
                    s += learningRate * tree.predictMatrixRow(Zuse, i);
                }
                if (useTan) {
                    s += tanimoto.blendWeight * tanimoto.predictRawMatrixRow(Z, i);
                }
                out[i] = isLogistic ? sigmoid(s) : s;
            }
            return out;
        }
        if (modelType == DRUSE_QSAR_RANDOM_FOREST) {
            if (trees.empty()) {
                std::fill(out.begin(), out.end(), intercept);
                return out;
            }
            const double invT = 1.0 / (double)trees.size();
            for (int32_t i = 0; i < n; ++i) {
                double s = 0.0;
                for (const auto &tree : trees) s += tree.predictMatrixRow(Z, i);
                out[i] = s * invT;
            }
            return out;
        }

        std::vector<double> row(p);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = 0; j < p; ++j) row[j] = Z(i, j);
            double u = 0.0;
            predictRow(row.data(), p, out[i], u);
        }
        return out;
    }
};

void normalizeImportances(std::vector<double> &imp) {
    double sum = 0.0;
    for (double v : imp) {
        if (std::isfinite(v) && v > 0.0) sum += v;
    }
    if (sum > 1e-15) {
        for (double &v : imp) v = (std::isfinite(v) && v > 0.0) ? (v / sum) : 0.0;
    } else if (!imp.empty()) {
        double u = 1.0 / (double)imp.size();
        for (double &v : imp) v = u;
    }
}

FittedEstimator fitRidge(const Eigen::MatrixXd &Z, const Eigen::VectorXd &y, const DruseQSARConfig &cfg) {
    FittedEstimator est;
    est.modelType = DRUSE_QSAR_RIDGE;
    const int32_t n = (int32_t)Z.rows();
    const int32_t p = (int32_t)Z.cols();
    const double yMean = y.mean();
    const Eigen::VectorXd yc = y.array() - yMean;
    const double alpha = std::max(1e-6, cfg.alpha);

    Eigen::VectorXd w(p);
    if (p <= n) {
        Eigen::MatrixXd A = Z.transpose() * Z;
        A.diagonal().array() += alpha;
        w = A.ldlt().solve(Z.transpose() * yc);
    } else {
        // Dual formulation: (Z Z^T + alpha I) u = yc, w = Z^T u
        Eigen::MatrixXd K = Z * Z.transpose();
        K.diagonal().array() += alpha;
        Eigen::VectorXd u = K.ldlt().solve(yc);
        w = Z.transpose() * u;
    }

    est.intercept = yMean;
    est.weights.assign(w.data(), w.data() + p);
    est.coefficients = est.weights;
    est.importances.resize(p);
    for (int32_t j = 0; j < p; ++j) est.importances[j] = std::fabs(w[j]);
    normalizeImportances(est.importances);
    return est;
}

FittedEstimator fitElasticNet(const Eigen::MatrixXd &Z, const Eigen::VectorXd &y, const DruseQSARConfig &cfg) {
    FittedEstimator est;
    est.modelType = DRUSE_QSAR_ELASTIC_NET;
    const int32_t n = (int32_t)Z.rows();
    const int32_t p = (int32_t)Z.cols();
    const double yMean = y.mean();
    Eigen::VectorXd r = y.array() - yMean;

    const double alpha = std::max(1e-6, cfg.alpha);
    const double l1Ratio = std::clamp(cfg.l1Ratio, 0.0, 1.0);
    const double l1Pen = alpha * l1Ratio;
    const double l2Pen = alpha * (1.0 - l1Ratio);
    const double invN = 1.0 / (double)n;

    std::vector<double> colNormSq(p, 0.0);
    for (int32_t j = 0; j < p; ++j) {
        colNormSq[j] = Z.col(j).squaredNorm() * invN;
    }

    Eigen::VectorXd w = Eigen::VectorXd::Zero(p);
    const int32_t maxIter = 500;
    const double tol = 1e-5;

    for (int32_t iter = 0; iter < maxIter; ++iter) {
        double maxDelta = 0.0;
        for (int32_t j = 0; j < p; ++j) {
            double oldW = w[j];
            double rho = Z.col(j).dot(r) * invN + oldW * colNormSq[j];
            double newW = 0.0;
            double denom = colNormSq[j] + l2Pen;
            if (denom > 1e-12) {
                if (rho > l1Pen) newW = (rho - l1Pen) / denom;
                else if (rho < -l1Pen) newW = (rho + l1Pen) / denom;
            }
            double delta = newW - oldW;
            if (std::fabs(delta) > 1e-12) {
                w[j] = newW;
                r.noalias() -= delta * Z.col(j);
                if (std::fabs(delta) > maxDelta) maxDelta = std::fabs(delta);
            }
        }
        if (maxDelta < tol) break;
    }

    est.intercept = yMean;
    est.weights.assign(w.data(), w.data() + p);
    est.coefficients = est.weights;
    est.importances.resize(p);
    for (int32_t j = 0; j < p; ++j) est.importances[j] = std::fabs(w[j]);
    normalizeImportances(est.importances);
    return est;
}

FittedEstimator fitPLS(const Eigen::MatrixXd &Z, const Eigen::VectorXd &y, const DruseQSARConfig &cfg) {
    FittedEstimator est;
    est.modelType = DRUSE_QSAR_PLS;
    const int32_t n = (int32_t)Z.rows();
    const int32_t p = (int32_t)Z.cols();
    const double yMean = y.mean();
    const int32_t nComp = std::max(1, std::min({ cfg.plsComponents, n - 1, p }));

    Eigen::MatrixXd Xk = Z;
    Eigen::VectorXd yk = y.array() - yMean;

    Eigen::MatrixXd W(p, nComp);
    Eigen::MatrixXd P(p, nComp);
    Eigen::VectorXd q(nComp);
    Eigen::VectorXd ssy(nComp);

    int32_t actualComp = 0;
    for (int32_t a = 0; a < nComp; ++a) {
        Eigen::VectorXd w = Xk.transpose() * yk;
        double wNorm = w.norm();
        if (wNorm < 1e-12) break;
        w /= wNorm;

        Eigen::VectorXd t = Xk * w;
        double tt = t.squaredNorm();
        if (tt < 1e-12) break;

        Eigen::VectorXd pVec = (Xk.transpose() * t) / tt;
        double qa = yk.dot(t) / tt;

        W.col(a) = w;
        P.col(a) = pVec;
        q[a] = qa;
        ssy[a] = qa * qa * tt;

        Xk.noalias() -= t * pVec.transpose();
        yk.noalias() -= qa * t;
        ++actualComp;
    }

    Eigen::VectorXd b = Eigen::VectorXd::Zero(p);
    std::vector<double> vip(p, 0.0);

    if (actualComp > 0) {
        Eigen::MatrixXd Wa = W.leftCols(actualComp);
        Eigen::MatrixXd Pa = P.leftCols(actualComp);
        Eigen::VectorXd qa = q.head(actualComp);
        Eigen::MatrixXd PtW = Pa.transpose() * Wa;
        PtW.diagonal().array() += 1e-10;
        Eigen::VectorXd rot = PtW.colPivHouseholderQr().solve(qa);
        b = Wa * rot;

        double totalSSY = ssy.head(actualComp).sum();
        if (totalSSY > 1e-15) {
            for (int32_t j = 0; j < p; ++j) {
                double num = 0.0;
                for (int32_t a = 0; a < actualComp; ++a) {
                    num += ssy[a] * Wa(j, a) * Wa(j, a);
                }
                vip[j] = std::sqrt((double)p * num / totalSSY);
            }
        }
    }

    est.intercept = yMean;
    est.weights.assign(b.data(), b.data() + p);
    est.coefficients = est.weights;
    est.importances = std::move(vip);
    normalizeImportances(est.importances);
    return est;
}

FittedEstimator fitRandomForest(const Eigen::MatrixXd &Z, const Eigen::VectorXd &y, const DruseQSARConfig &cfg) {
    FittedEstimator est;
    est.modelType = DRUSE_QSAR_RANDOM_FOREST;
    const int32_t n = (int32_t)Z.rows();
    const int32_t p = (int32_t)Z.cols();
    est.intercept = y.mean();

    const int32_t numTrees = std::clamp(cfg.numTrees, 5, 1000);
    const double colsample = cfg.colsample > 0.0 && cfg.colsample <= 1.0 ? cfg.colsample : 0.33;

    TreeFitParams tp;
    tp.maxDepth = std::clamp(cfg.maxDepth, 2, 32);
    tp.minSamplesLeaf = std::clamp(cfg.minSamplesLeaf, 1, std::max(1, n / 4));
    tp.regLambda = 0.0;
    tp.mtry = std::max(1, (int32_t)std::round(colsample * (double)p));
    tp.isGBDT = false;

    std::vector<double> yVec(y.data(), y.data() + n);
    est.trees.resize(numTrees);
    std::vector<std::vector<double>> treeImps(numTrees, std::vector<double>(p, 0.0));

    druse::parallel_for(druse::BlockedRange<int32_t>(0, numTrees),
        [&](const druse::BlockedRange<int32_t> &r) {
            for (int32_t t = r.begin(); t < r.end(); ++t) {
                std::mt19937 rng(cfg.randomSeed ^ (uint32_t)(t * 2654435761u + 17u));
                std::uniform_int_distribution<int32_t> rowDist(0, n - 1);
                std::vector<int32_t> bootRows(n);
                for (int32_t i = 0; i < n; ++i) bootRows[i] = rowDist(rng);

                CARTTree tree;
                tree.nodes.reserve(64);
                tree.nodes.emplace_back();
                buildTreeRecursive(Z, yVec, bootRows, 0, tp, rng, tree.nodes, treeImps[t], 0);
                est.trees[t] = std::move(tree);
            }
        });

    est.importances.assign(p, 0.0);
    for (int32_t t = 0; t < numTrees; ++t) {
        for (int32_t j = 0; j < p; ++j) est.importances[j] += treeImps[t][j];
    }
    normalizeImportances(est.importances);
    est.coefficients.assign(p, 0.0);
    return est;
}

FittedEstimator fitGBDT(const Eigen::MatrixXd &Z, const Eigen::VectorXd &y, const DruseQSARConfig &cfg) {
    FittedEstimator est;
    est.modelType = DRUSE_QSAR_GBDT;
    const int32_t n = (int32_t)Z.rows();
    const int32_t p = (int32_t)Z.cols();
    const double baseScore = y.mean();
    est.intercept = baseScore;
    est.learningRate = std::clamp(cfg.learningRate, 0.005, 1.0);

    const int32_t numTrees = std::clamp(cfg.numTrees, 5, 1000);
    const double subsample = cfg.subsample > 0.0 && cfg.subsample <= 1.0 ? cfg.subsample : 0.8;
    const double colsample = cfg.colsample > 0.0 && cfg.colsample <= 1.0 ? cfg.colsample : 0.5;

    TreeFitParams tp;
    tp.maxDepth = std::clamp(cfg.maxDepth, 1, 12);
    tp.minSamplesLeaf = std::clamp(cfg.minSamplesLeaf, 1, std::max(1, n / 4));
    tp.regLambda = std::max(0.0, cfg.regLambda);
    tp.mtry = std::max(1, (int32_t)std::round(colsample * (double)p));
    tp.isGBDT = true;

    std::vector<double> preds(n, baseScore);
    std::vector<double> residuals(n, 0.0);
    std::vector<int32_t> allRows(n);
    std::iota(allRows.begin(), allRows.end(), 0);
    const int32_t subN = std::max(2 * tp.minSamplesLeaf, (int32_t)std::round(subsample * (double)n));

    std::mt19937 rng(cfg.randomSeed ^ 0x9E3779B9u);
    est.trees.reserve(numTrees);
    est.importances.assign(p, 0.0);
    std::vector<double> rowBuf(p);

    for (int32_t t = 0; t < numTrees; ++t) {
        for (int32_t i = 0; i < n; ++i) {
            residuals[i] = y[i] - preds[i];
        }

        std::vector<int32_t> treeRows;
        if (subN < n) {
            std::shuffle(allRows.begin(), allRows.end(), rng);
            treeRows.assign(allRows.begin(), allRows.begin() + subN);
        } else {
            treeRows = allRows;
        }

        CARTTree tree;
        tree.nodes.reserve(64);
        tree.nodes.emplace_back();
        buildTreeRecursive(Z, residuals, treeRows, 0, tp, rng, tree.nodes, est.importances, 0);

        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = 0; j < p; ++j) rowBuf[j] = Z(i, j);
            preds[i] += est.learningRate * tree.predict(rowBuf.data());
        }
        est.trees.push_back(std::move(tree));
    }

    normalizeImportances(est.importances);
    est.coefficients.assign(p, 0.0);
    return est;
}

// ============================================================================
// MARK: - Native Metal GPU Histogram XGBoost (gpu_hist v2)
//         - Zero-atomic SIMD binary kernel (ECFP4/6, MACCS)
//         - Parallel 256-thread SIMD prefix-sum & argmax
//         - In-place Histogram Subtraction Trick + Zero-copy Unified Memory
//         - Batched Best-First Lossguide (maxLeaves) + colsample_bynode
//         - Native NaN routing (bin 255 + learned defaultLeft)
//         - Pseudo-Huber robust loss + auto scale_pos_weight + Youden threshold
//         - Automatic internal-validation Early Stopping + 100% refit
// ============================================================================

inline float xgbLeafWeight(float g, float h, float alpha, float lambda) {
    float ag = std::fabs(g) - alpha;
    if (ag <= 0.0f) return 0.0f;
    float sgn = (g >= 0.0f) ? 1.0f : -1.0f;
    return -sgn * ag / (h + lambda);
}

inline float xgbLeafWeightSmooth(float g, float h, float alpha, float lambda, float parentWeight, float pathSmooth) {
    if (pathSmooth <= 0.0f) return xgbLeafWeight(g, h, alpha, lambda);
    float gEff = g - pathSmooth * parentWeight;
    float ag = std::fabs(gEff) - alpha;
    if (ag <= 0.0f) return 0.0f;
    float sgn = (gEff >= 0.0f) ? 1.0f : -1.0f;
    return -sgn * ag / (h + lambda + pathSmooth);
}

inline float xgbLeafScore(float g, float h, float alpha, float lambda) {
    float ag = std::fabs(g) - alpha;
    if (ag <= 0.0f) return 0.0f;
    return (ag * ag) / (h + lambda);
}

struct XGBCoreParams {
    bool binary = false;
    bool useHuber = false;
    double huberDelta = 1.0;
    double posWeight = 1.0;
    double learningRate = 0.045;
    int32_t maxTrees = 360;
    int32_t maxDepth = 6;
    int32_t maxLeaves = 31;          // <=0 means pure depthwise (1 << maxDepth)
    uint32_t minLeaf = 3;
    double subsample = 0.8;
    double colsampleByTree = 0.45;
    double colsampleByNode = 0.75;
    float regLambda = 2.0f;
    float regAlpha = 0.05f;
    float minSplitGain = 0.0f;
    float minChildWeight = 1.0f;
    uint32_t seed = 42;

    // LightGBM / CatBoost v3 & v4 controls
    int32_t boostPolicy = DRUSE_QSAR_BOOST_LEAFWISE; // Leaf-wise, Oblivious, Extra-Trees, DART
    bool linearLeaves = false;
    bool useGOSS = false;
    double dartDropRate = 0.08;
    uint32_t extraTreesK = 0;        // 0 = exact scan, >0 = K random split bins per feature
    float pathSmooth = 5.0f;         // LightGBM path_smooth leaf regularization
    bool cosineLR = true;            // Cosine learning rate decay on final refit
    std::vector<uint32_t> allowedFeats; // empty = all features; non-empty = Multi-View subset
};

struct XGBRunOutput {
    double baseScore = 0.0;
    std::vector<CARTTree> trees;
    std::vector<double> importances;
    int32_t bestIteration = 0;
    double bestValLoss = std::numeric_limits<double>::infinity();
    std::vector<double> bestValProbs;
    std::vector<double> bestValRawPreds; // raw scores (or log-odds) at bestIteration for OOF blending
};

inline uint32_t cpuMixHash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

inline bool cpuExtraTreesKeepBin(uint32_t b, uint32_t numBins, uint32_t extraK, uint32_t seed, uint32_t nodeSlot, uint32_t feat) {
    if (extraK == 0u || numBins <= 2u) return true;
    const uint32_t maxSplit = numBins - 1u;
    if (extraK >= maxSplit) return true;
    uint32_t base = cpuMixHash(seed ^ (nodeSlot * 2654435761u) ^ (feat * 2246822519u));
    for (uint32_t k = 0u; k < extraK; ++k) {
        uint32_t cand = cpuMixHash(base + k * 0x9E3779B9u) % maxSplit;
        if (cand == b) return true;
    }
    return false;
}

void cpuBuildSplitsNaNAware(
    const uint8_t *binnedX,
    const uint8_t *featureNumBins,
    int32_t nSamples,
    const uint32_t *rowIndices,
    const float *grads,
    const float *hess,
    const uint32_t *candFeats,
    uint32_t nCand,
    const QSARHistNodeSpan *spans,
    uint32_t nNodes,
    uint32_t minLeaf,
    float regLambda,
    float regAlpha,
    float minSplitGain,
    float minChildWeight,
    uint32_t extraTreesK,
    uint32_t randSeed,
    QSARHistSplitCandidate *outSplits
) {
    uint64_t totalRows = 0;
    for (uint32_t k = 0; k < nNodes; ++k) totalRows += spans[k].count;
    const uint32_t totalTasks = nNodes * nCand;

    auto runRange = [&](uint32_t tBeg, uint32_t tEnd) {
        float histG[QSAR_HIST_MAX_BINS];
        float histH[QSAR_HIST_MAX_BINS];
        uint32_t histC[QSAR_HIST_MAX_BINS];
        for (uint32_t task = tBeg; task < tEnd; ++task) {
            const uint32_t nodeSlot = task / nCand;
            const uint32_t candSlot = task % nCand;
            const uint32_t feat = candFeats[candSlot];
            const auto &span = spans[nodeSlot];
            const uint32_t nBins = featureNumBins[feat];

            QSARHistSplitCandidate best{};
            best.gain = -1.0f;
            best.bestBin = -1;
            best.featIdx = feat;
            best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;

            if (nBins >= 2 && span.count >= 2 * minLeaf) {
                if (nBins == 2) {
                    // Fast binary path (ECFP4/MACCS): 4-wide branchless NEON accumulation
                    float32x4_t vg0 = vdupq_n_f32(0.0f), vh0 = vdupq_n_f32(0.0f);
                    float32x4_t vnG = vdupq_n_f32(0.0f), vnH = vdupq_n_f32(0.0f);
                    uint32x4_t vc0 = vdupq_n_u32(0u), vnC = vdupq_n_u32(0u);
                    const uint32x4_t vZeroU = vdupq_n_u32(0u);
                    const uint32x4_t vNanU  = vdupq_n_u32(QSAR_HIST_NAN_BIN);
                    const float32x4_t vZeroF = vdupq_n_f32(0.0f);

                    const uint8_t *col = binnedX + (size_t)feat * (size_t)nSamples;
                    uint32_t pos = span.rowStart;
                    for (; pos + 4 <= span.rowEnd; pos += 4) {
                        uint32_t r0 = rowIndices[pos], r1 = rowIndices[pos+1];
                        uint32_t r2 = rowIndices[pos+2], r3 = rowIndices[pos+3];
                        uint32_t ba[4] = { col[r0], col[r1], col[r2], col[r3] };
                        float ga[4] = { grads[r0], grads[r1], grads[r2], grads[r3] };
                        float ha[4] = { hess[r0],  hess[r1],  hess[r2],  hess[r3] };
                        uint32x4_t vb = vld1q_u32(ba);
                        float32x4_t vg = vld1q_f32(ga), vh = vld1q_f32(ha);
                        uint32x4_t is0 = vceqq_u32(vb, vZeroU);
                        uint32x4_t isN = vceqq_u32(vb, vNanU);
                        vg0 = vaddq_f32(vg0, vbslq_f32(is0, vg, vZeroF));
                        vh0 = vaddq_f32(vh0, vbslq_f32(is0, vh, vZeroF));
                        vc0 = vsubq_u32(vc0, is0);
                        vnG = vaddq_f32(vnG, vbslq_f32(isN, vg, vZeroF));
                        vnH = vaddq_f32(vnH, vbslq_f32(isN, vh, vZeroF));
                        vnC = vsubq_u32(vnC, isN);
                    }
                    float g0 = vaddvq_f32(vg0), h0 = vaddvq_f32(vh0);
                    float nanG = vaddvq_f32(vnG), nanH = vaddvq_f32(vnH);
                    uint32_t c0 = vaddvq_u32(vc0), nanC = vaddvq_u32(vnC);
                    for (; pos < span.rowEnd; ++pos) {
                        uint32_t r = rowIndices[pos];
                        uint8_t b = col[r];
                        if (b == 0u) {
                            g0 += grads[r]; h0 += hess[r]; ++c0;
                        } else if (b == QSAR_HIST_NAN_BIN) {
                            nanG += grads[r]; nanH += hess[r]; ++nanC;
                        }
                    }
                    const float parentScore = xgbLeafScore(span.sumG, span.sumH, regAlpha, regLambda);
                    {
                        uint32_t lC = c0 + nanC, rC = span.count - lC;
                        if (lC >= minLeaf && rC >= minLeaf) {
                            float lG = g0 + nanG, lH = h0 + nanH;
                            float rG = span.sumG - lG, rH = span.sumH - lH;
                            if (lH >= minChildWeight && rH >= minChildWeight) {
                                float gain = 0.5f * (xgbLeafScore(lG, lH, regAlpha, regLambda) +
                                                     xgbLeafScore(rG, rH, regAlpha, regLambda) - parentScore) - minSplitGain;
                                if (gain > best.gain && gain > 0.0f) {
                                    best.gain = gain;
                                    best.bestBin = 0;
                                    best.leftCount = (lC & QSAR_SPLIT_COUNT_MASK) | QSAR_SPLIT_DEFAULT_LEFT_BIT;
                                }
                            }
                        }
                    }
                    if (nanC > 0u) {
                        uint32_t lC = c0, rC = span.count - lC;
                        if (lC >= minLeaf && rC >= minLeaf) {
                            float lG = g0, lH = h0;
                            float rG = span.sumG - lG, rH = span.sumH - lH;
                            if (lH >= minChildWeight && rH >= minChildWeight) {
                                float gain = 0.5f * (xgbLeafScore(lG, lH, regAlpha, regLambda) +
                                                     xgbLeafScore(rG, rH, regAlpha, regLambda) - parentScore) - minSplitGain;
                                if (gain > best.gain && gain > 0.0f) {
                                    best.gain = gain;
                                    best.bestBin = 0;
                                    best.leftCount = (lC & QSAR_SPLIT_COUNT_MASK);
                                }
                            }
                        }
                    }
                } else {
                    std::memset(histG, 0, nBins * sizeof(float));
                    std::memset(histH, 0, nBins * sizeof(float));
                    std::memset(histC, 0, nBins * sizeof(uint32_t));
                    float nanG = 0.0f, nanH = 0.0f;
                    uint32_t nanC = 0u;

                    const uint8_t *col = binnedX + (size_t)feat * (size_t)nSamples;
                    for (uint32_t pos = span.rowStart; pos < span.rowEnd; ++pos) {
                        uint32_t r = rowIndices[pos];
                        uint8_t b = col[r];
                        if (b == QSAR_HIST_NAN_BIN) {
                            nanG += grads[r];
                            nanH += hess[r];
                            nanC += 1u;
                        } else {
                            histG[b] += grads[r];
                            histH[b] += hess[r];
                            histC[b] += 1u;
                        }
                    }

                    const float parentScore = xgbLeafScore(span.sumG, span.sumH, regAlpha, regLambda);
                    float leftG = 0.0f, leftH = 0.0f;
                    uint32_t leftC = 0u;
                    for (uint32_t b = 0; b + 1 < nBins; ++b) {
                        leftG += histG[b];
                        leftH += histH[b];
                        leftC += histC[b];
                        if (!cpuExtraTreesKeepBin(b, nBins, extraTreesK, randSeed, nodeSlot, feat)) continue;

                        // Direction 1: NaN -> Left
                        {
                            uint32_t lC = leftC + nanC;
                            uint32_t rC = span.count - lC;
                            if (lC >= minLeaf && rC >= minLeaf) {
                                float lG = leftG + nanG;
                                float lH = leftH + nanH;
                                float rG = span.sumG - lG;
                                float rH = span.sumH - lH;
                                if (lH >= minChildWeight && rH >= minChildWeight) {
                                    float gain = 0.5f * (
                                        xgbLeafScore(lG, lH, regAlpha, regLambda) +
                                        xgbLeafScore(rG, rH, regAlpha, regLambda) -
                                        parentScore
                                    ) - minSplitGain;
                                    if (gain > best.gain && gain > 0.0f) {
                                        best.gain = gain;
                                        best.bestBin = (int32_t)b;
                                        best.leftCount = (lC & QSAR_SPLIT_COUNT_MASK) | QSAR_SPLIT_DEFAULT_LEFT_BIT;
                                    }
                                }
                            }
                        }

                        // Direction 2: NaN -> Right
                        if (nanC > 0u) {
                            uint32_t lC = leftC;
                            uint32_t rC = span.count - lC;
                            if (lC >= minLeaf && rC >= minLeaf) {
                                float lG = leftG;
                                float lH = leftH;
                                float rG = span.sumG - lG;
                                float rH = span.sumH - lH;
                                if (lH >= minChildWeight && rH >= minChildWeight) {
                                    float gain = 0.5f * (
                                        xgbLeafScore(lG, lH, regAlpha, regLambda) +
                                        xgbLeafScore(rG, rH, regAlpha, regLambda) -
                                        parentScore
                                    ) - minSplitGain;
                                    if (gain > best.gain && gain > 0.0f) {
                                        best.gain = gain;
                                        best.bestBin = (int32_t)b;
                                        best.leftCount = (lC & QSAR_SPLIT_COUNT_MASK);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            outSplits[task] = best;
        }
    };

    // Avoid nested GCD dispatch overhead on small deep-leaf waves
    if (totalRows * (uint64_t)nCand < 98304ull || totalTasks < 64u) {
        runRange(0u, totalTasks);
    } else {
        druse::parallel_for(druse::BlockedRange<uint32_t>(0, totalTasks),
            [&](const druse::BlockedRange<uint32_t> &rg) { runRange(rg.begin(), rg.end()); });
    }
}

void cpuObliviousLevelSplits(
    const uint8_t *binnedX,
    const uint8_t *featureNumBins,
    int32_t nSamples,
    const uint32_t *rowIndices,
    const float *grads,
    const float *hess,
    const uint32_t *candFeats,
    uint32_t nCand,
    const QSARHistNodeSpan *levelSpans,
    uint32_t nNodes,
    uint32_t minLeaf,
    float regLambda,
    float regAlpha,
    float minSplitGain,
    float minChildWeight,
    uint32_t extraTreesK,
    uint32_t randSeed,
    QSARHistSplitCandidate *outSplits
) {
    uint64_t totalRows = 0;
    for (uint32_t m = 0; m < nNodes; ++m) totalRows += levelSpans[m].count;

    auto runRange = [&](uint32_t cBeg, uint32_t cEnd) {
        float histG[QSAR_HIST_MAX_BINS];
        float histH[QSAR_HIST_MAX_BINS];
        uint32_t histC[QSAR_HIST_MAX_BINS];
        float totLeft[QSAR_HIST_MAX_BINS];
        float totRight[QSAR_HIST_MAX_BINS];
        uint8_t validL[QSAR_HIST_MAX_BINS];
        uint8_t validR[QSAR_HIST_MAX_BINS];

        for (uint32_t candSlot = cBeg; candSlot < cEnd; ++candSlot) {
            const uint32_t feat = candFeats[candSlot];
            const uint32_t nBins = featureNumBins[feat];
            QSARHistSplitCandidate best{};
            best.gain = -1.0f;
            best.bestBin = -1;
            best.featIdx = feat;
            best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;

            if (nBins >= 2) {
                std::memset(totLeft, 0, nBins * sizeof(float));
                std::memset(totRight, 0, nBins * sizeof(float));
                std::memset(validL, 0, nBins);
                std::memset(validR, 0, nBins);
                bool anyNaN = false;
                const uint8_t *col = binnedX + (size_t)feat * (size_t)nSamples;

                for (uint32_t m = 0; m < nNodes; ++m) {
                    const auto &span = levelSpans[m];
                    if (span.count < 2 * minLeaf) continue;
                    std::memset(histG, 0, nBins * sizeof(float));
                    std::memset(histH, 0, nBins * sizeof(float));
                    std::memset(histC, 0, nBins * sizeof(uint32_t));
                    float nanG = 0.0f, nanH = 0.0f;
                    uint32_t nanC = 0u;
                    for (uint32_t pos = span.rowStart; pos < span.rowEnd; ++pos) {
                        uint32_t r = rowIndices[pos];
                        uint8_t b = col[r];
                        if (b == QSAR_HIST_NAN_BIN) {
                            nanG += grads[r]; nanH += hess[r]; nanC += 1u;
                        } else {
                            histG[b] += grads[r]; histH[b] += hess[r]; histC[b] += 1u;
                        }
                    }
                    if (nanC > 0u) anyNaN = true;
                    const float parentScore = xgbLeafScore(span.sumG, span.sumH, regAlpha, regLambda);
                    float leftG = 0.0f, leftH = 0.0f;
                    uint32_t leftC = 0u;
                    for (uint32_t b = 0; b + 1 < nBins; ++b) {
                        leftG += histG[b];
                        leftH += histH[b];
                        leftC += histC[b];
                        if (!cpuExtraTreesKeepBin(b, nBins, extraTreesK, randSeed, 0u, feat)) continue;
                        // NaN -> Left
                        float gLeft = 0.0f;
                        bool hasLeft = false;
                        {
                            uint32_t lC = leftC + nanC, rC = span.count - lC;
                            if (lC >= minLeaf && rC >= minLeaf) {
                                float lG = leftG + nanG, lH = leftH + nanH;
                                float rG = span.sumG - lG, rH = span.sumH - lH;
                                if (lH >= minChildWeight && rH >= minChildWeight) {
                                    float g = 0.5f * (xgbLeafScore(lG, lH, regAlpha, regLambda) +
                                                      xgbLeafScore(rG, rH, regAlpha, regLambda) - parentScore) - minSplitGain;
                                    if (g > 0.0f) { totLeft[b] += g; validL[b] = 1; gLeft = g; hasLeft = true; }
                                }
                            }
                        }
                        // NaN -> Right (when nanC == 0, gain is identical to NaN -> Left)
                        if (nanC > 0u) {
                            uint32_t lC = leftC, rC = span.count - lC;
                            if (lC >= minLeaf && rC >= minLeaf) {
                                float lG = leftG, lH = leftH;
                                float rG = span.sumG - lG, rH = span.sumH - lH;
                                if (lH >= minChildWeight && rH >= minChildWeight) {
                                    float g = 0.5f * (xgbLeafScore(lG, lH, regAlpha, regLambda) +
                                                      xgbLeafScore(rG, rH, regAlpha, regLambda) - parentScore) - minSplitGain;
                                    if (g > 0.0f) { totRight[b] += g; validR[b] = 1; }
                                }
                            }
                        } else if (hasLeft) {
                            totRight[b] += gLeft;
                            validR[b] = 1;
                        }
                    }
                }

                for (uint32_t b = 0; b + 1 < nBins; ++b) {
                    if (validL[b] && totLeft[b] > best.gain && totLeft[b] > 0.0f) {
                        best.gain = totLeft[b];
                        best.bestBin = (int32_t)b;
                        best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;
                    }
                    if (anyNaN && validR[b] && totRight[b] > best.gain && totRight[b] > 0.0f) {
                        best.gain = totRight[b];
                        best.bestBin = (int32_t)b;
                        best.leftCount = 0u;
                    }
                }
            }
            outSplits[candSlot] = best;
        }
    };

    if (totalRows * (uint64_t)nCand < 98304ull || nCand < 64u) {
        runRange(0u, nCand);
    } else {
        druse::parallel_for(druse::BlockedRange<uint32_t>(0, nCand),
            [&](const druse::BlockedRange<uint32_t> &rg) { runRange(rg.begin(), rg.end()); });
    }
}

/// Fit LightGBM-style local Ridge linear leaf on the unique split features along root-to-leaf path.
void fitLinearLeafRecursive(
    const Eigen::MatrixXd &Z,
    const float *gradsPtr,
    const float *hessPtr,
    const uint32_t *rowIndicesPtr,
    std::vector<TreeNode> &nodes,
    int32_t nodeIdx,
    const std::vector<uint32_t> &leafRows,
    std::vector<int32_t> &pathFeats,
    double ridgeLambda
) {
    TreeNode &node = nodes[nodeIdx];
    if (node.feature < 0) {
        if (leafRows.size() < 10 || pathFeats.empty()) return;
        // Deduplicate path features (at most 6)
        std::vector<int32_t> uniq;
        for (int32_t f : pathFeats) {
            if (std::find(uniq.begin(), uniq.end(), f) == uniq.end()) {
                uniq.push_back(f);
                if (uniq.size() >= 6) break;
            }
        }
        const int32_t k = (int32_t)uniq.size();
        const int32_t m = (int32_t)leafRows.size();
        if (k == 0 || m < k + 4) return;

        // Weighted Ridge: minimize sum_i h_i * (beta0 + sum_j beta_j * x_ij - (-g_i / h_i))^2 + lambda * ||beta_1..k||^2
        Eigen::MatrixXd XtX = Eigen::MatrixXd::Zero(k + 1, k + 1);
        Eigen::VectorXd Xty = Eigen::VectorXd::Zero(k + 1);
        std::vector<double> xRow(k + 1, 1.0);

        for (uint32_t r : leafRows) {
            double h = std::max(1e-6, (double)hessPtr[r]);
            double target = -(double)gradsPtr[r] / h;
            xRow[0] = 1.0;
            for (int32_t j = 0; j < k; ++j) {
                double v = Z((Eigen::Index)r, uniq[j]);
                xRow[j + 1] = std::isfinite(v) ? v : 0.0;
            }
            for (int32_t a = 0; a <= k; ++a) {
                Xty[a] += h * xRow[a] * target;
                for (int32_t b = a; b <= k; ++b) {
                    XtX(a, b) += h * xRow[a] * xRow[b];
                }
            }
        }
        for (int32_t a = 0; a <= k; ++a) {
            for (int32_t b = 0; b < a; ++b) XtX(a, b) = XtX(b, a);
        }
        XtX(0, 0) += std::max(1.0, ridgeLambda * 0.5);
        for (int32_t j = 1; j <= k; ++j) {
            XtX(j, j) += std::max(8.0, ridgeLambda * 3.0);
        }
        Eigen::VectorXd beta = XtX.ldlt().solve(Xty);
        if (!beta.allFinite()) return;

        // Guard against extreme slopes on narrow leaves
        double maxAbsSlope = 0.0;
        for (int32_t j = 1; j <= k; ++j) maxAbsSlope = std::max(maxAbsSlope, std::fabs(beta[j]));
        if (maxAbsSlope > 4.0) return;

        node.value = beta[0];
        node.linearCoefs.clear();
        node.linearCoefs.reserve(k);
        for (int32_t j = 0; j < k; ++j) {
            if (std::fabs(beta[j + 1]) > 1e-6) {
                node.linearCoefs.emplace_back(uniq[j], beta[j + 1]);
            }
        }
        return;
    }

    std::vector<uint32_t> leftRows, rightRows;
    leftRows.reserve(leafRows.size());
    rightRows.reserve(leafRows.size());
    for (uint32_t r : leafRows) {
        double v = Z((Eigen::Index)r, node.feature);
        bool goLeft = !std::isfinite(v) ? node.defaultLeft : (v <= node.threshold);
        if (goLeft) leftRows.push_back(r);
        else rightRows.push_back(r);
    }

    pathFeats.push_back(node.feature);
    if (node.left >= 0) {
        fitLinearLeafRecursive(Z, gradsPtr, hessPtr, rowIndicesPtr, nodes, node.left, leftRows, pathFeats, ridgeLambda);
    }
    if (node.right >= 0) {
        fitLinearLeafRecursive(Z, gradsPtr, hessPtr, rowIndicesPtr, nodes, node.right, rightRows, pathFeats, ridgeLambda);
    }
    pathFeats.pop_back();
}

/// Build LightGBM-style Exclusive Feature Bundling (EFB) plan on sparse binary columns.
struct EFBBuildResult {
    bool applied = false;
    Eigen::MatrixXd Zeff;
    std::vector<int32_t> passthrough;
    std::vector<std::vector<int32_t>> bundles;
    std::vector<std::vector<double>> bitThresh;
};

EFBBuildResult buildEFBPlan(const Eigen::MatrixXd &Z, bool forceEnable, bool allowAuto) {
    EFBBuildResult res;
    const int32_t n = (int32_t)Z.rows();
    const int32_t p = (int32_t)Z.cols();
    if (n < 30 || p < 32) return res;

    struct SparseBit {
        int32_t col;
        double thresh;
        std::vector<uint32_t> activeRows;
    };

    std::vector<SparseBit> sparseBits;
    std::vector<int32_t> denseCols;
    denseCols.reserve(p);

    for (int32_t j = 0; j < p; ++j) {
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        int32_t distinct = 0;
        double v0 = 0.0, v1 = 0.0;
        bool isTwoVal = true;
        for (int32_t i = 0; i < n; ++i) {
            double v = Z(i, j);
            if (!std::isfinite(v)) { isTwoVal = false; break; }
            if (distinct == 0) { v0 = v; distinct = 1; }
            else if (std::fabs(v - v0) > 1e-9) {
                if (distinct == 1) { v1 = v; distinct = 2; }
                else if (std::fabs(v - v1) > 1e-9) { isTwoVal = false; break; }
            }
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (isTwoVal && distinct == 2) {
            double thr = 0.5 * (lo + hi);
            std::vector<uint32_t> ones;
            for (int32_t i = 0; i < n; ++i) {
                if (Z(i, j) > thr) ones.push_back((uint32_t)i);
            }
            if ((double)ones.size() <= 0.12 * (double)n && ones.size() >= 2) {
                sparseBits.push_back({ j, thr, std::move(ones) });
                continue;
            }
        }
        denseCols.push_back(j);
    }

    if (!forceEnable && (!allowAuto || sparseBits.size() < 256 || n < 4000)) {
        return res;
    }
    if (sparseBits.size() < 32) return res;

    // Greedy EFB: sort sparse bits by descending frequency, pack <= 16 exclusive bits per bundle
    std::sort(sparseBits.begin(), sparseBits.end(),
        [](const SparseBit &a, const SparseBit &b) { return a.activeRows.size() > b.activeRows.size(); });

    const uint32_t maxConflicts = std::max<uint32_t>(1, (uint32_t)std::floor(0.003 * (double)n));
    const size_t maxBitsPerBundle = 16;

    struct BundleState {
        std::vector<int32_t> cols;
        std::vector<double> thrs;
        std::vector<uint8_t> occupied; // length n
    };
    std::vector<BundleState> bStates;

    for (const auto &sb : sparseBits) {
        bool placed = false;
        for (auto &bs : bStates) {
            if (bs.cols.size() >= maxBitsPerBundle) continue;
            uint32_t conflicts = 0;
            for (uint32_t r : sb.activeRows) {
                if (bs.occupied[r]) {
                    ++conflicts;
                    if (conflicts > maxConflicts) break;
                }
            }
            if (conflicts <= maxConflicts) {
                bs.cols.push_back(sb.col);
                bs.thrs.push_back(sb.thresh);
                for (uint32_t r : sb.activeRows) bs.occupied[r] = 1;
                placed = true;
                break;
            }
        }
        if (!placed) {
            BundleState bs;
            bs.cols.push_back(sb.col);
            bs.thrs.push_back(sb.thresh);
            bs.occupied.assign(n, 0);
            for (uint32_t r : sb.activeRows) bs.occupied[r] = 1;
            bStates.push_back(std::move(bs));
        }
    }

    // Separate singleton bundles back into passthrough so only real multi-bit bundles pay bundle overhead
    res.passthrough = std::move(denseCols);
    for (auto &bs : bStates) {
        if (bs.cols.size() == 1) {
            res.passthrough.push_back(bs.cols[0]);
        } else {
            res.bundles.push_back(std::move(bs.cols));
            res.bitThresh.push_back(std::move(bs.thrs));
        }
    }
    if (res.bundles.empty()) return res;

    std::sort(res.passthrough.begin(), res.passthrough.end());
    const size_t nPass = res.passthrough.size();
    const size_t nBund = res.bundles.size();
    res.Zeff.resize(n, (Eigen::Index)(nPass + nBund));
    for (size_t i = 0; i < nPass; ++i) {
        res.Zeff.col((Eigen::Index)i) = Z.col(res.passthrough[i]);
    }
    for (size_t b = 0; b < nBund; ++b) {
        const auto &bits = res.bundles[b];
        const auto &thrs = res.bitThresh[b];
        for (int32_t r = 0; r < n; ++r) {
            double val = 0.0;
            for (size_t k = 0; k < bits.size(); ++k) {
                if (Z(r, bits[k]) > thrs[k]) {
                    val = (double)(k + 1);
                    break;
                }
            }
            res.Zeff(r, (Eigen::Index)(nPass + b)) = val;
        }
    }
    res.applied = true;
    return res;
}

inline bool nodeFeatureMaskKeep(uint32_t treeIdx, int32_t nodeIdx, uint32_t candSlot, uint32_t keepThreshold) {
    if (keepThreshold >= 0xFFFFFFFFu) return true;
    uint32_t h = (treeIdx * 2654435761u) ^ ((uint32_t)nodeIdx * 2246822519u) ^ (candSlot * 3266489917u);
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return h <= keepThreshold;
}

XGBRunOutput runXGBoostBoostLoop(
    const Eigen::MatrixXd &Z,
    const std::vector<double> &yVec,
    const std::vector<uint8_t> &binnedX,
    const std::vector<uint8_t> &featureNumBins,
    const std::vector<std::vector<double>> &binThresholds,
    DruseQSARMetalHistContext *metalCtx,
    const std::vector<uint32_t> &trainRows,
    const std::vector<uint32_t> &valRows,
    int32_t earlyStoppingRounds,
    const XGBCoreParams &hp
) {
    XGBRunOutput out;
    const int32_t n = (int32_t)Z.rows();
    const int32_t p = (int32_t)Z.cols();
    const uint32_t nTrain = (uint32_t)trainRows.size();
    const bool hasVal = !valRows.empty() && earlyStoppingRounds > 0;
    const bool isOblivious = (hp.boostPolicy == DRUSE_QSAR_BOOST_OBLIVIOUS);
    const bool isDART = (hp.boostPolicy == DRUSE_QSAR_BOOST_DART);
    const uint32_t extraTreesK = (hp.boostPolicy == DRUSE_QSAR_BOOST_EXTRA_TREES)
        ? std::max<uint32_t>(2u, hp.extraTreesK)
        : hp.extraTreesK;

    // Base score computed strictly on trainRows
    if (hp.binary) {
        double sumW = 0.0, sumWY = 0.0;
        for (uint32_t r : trainRows) {
            double w = (yVec[r] > 0.5) ? hp.posWeight : 1.0;
            sumW += w;
            sumWY += w * yVec[r];
        }
        double p0 = std::clamp(sumW > 0.0 ? (sumWY / sumW) : 0.5, 1e-4, 1.0 - 1e-4);
        out.baseScore = std::log(p0 / (1.0 - p0));
    } else {
        double s = 0.0;
        for (uint32_t r : trainRows) s += yVec[r];
        out.baseScore = (nTrain > 0) ? (s / (double)nTrain) : 0.0;
    }

    const uint32_t subN = (uint32_t)std::max<int32_t>(
        2 * (int32_t)hp.minLeaf,
        std::min<int32_t>((int32_t)nTrain, (int32_t)std::round(hp.subsample * (double)nTrain))
    );
    std::vector<uint32_t> allFeats;
    if (hp.allowedFeats.empty()) {
        allFeats.resize(p);
        std::iota(allFeats.begin(), allFeats.end(), 0u);
    } else {
        allFeats = hp.allowedFeats;
    }
    const uint32_t nPoolFeats = (uint32_t)allFeats.size();
    const uint32_t mtry = (uint32_t)std::max<int32_t>(1, (int32_t)std::round(hp.colsampleByTree * (double)nPoolFeats));
    const uint32_t nodeMaskThreshold = (hp.colsampleByNode < 0.999)
        ? (uint32_t)std::clamp<double>(hp.colsampleByNode * 4294967295.0, 1.0, 4294967295.0)
        : 0xFFFFFFFFu;

    const int32_t effectiveDepth = isOblivious ? std::clamp(hp.maxDepth, 1, 6) : hp.maxDepth;
    const int32_t effectiveMaxLeaves = isOblivious
        ? (1 << effectiveDepth)
        : ((hp.maxLeaves > 0) ? std::clamp(hp.maxLeaves, 2, 128) : (1 << std::min(hp.maxDepth, 8)));
    const bool useLossguide = (!isOblivious && hp.maxLeaves > 0);
    const bool useGPU = (metalCtx != nullptr);
    const bool useSub = useGPU && druse_qsar_metal_hist_supports_subtraction(metalCtx);
    const uint32_t maxPoolSlots = useSub ? druse_qsar_metal_hist_pool_slots(metalCtx) : 0u;

    std::vector<double> rawPreds(n, out.baseScore);
    std::vector<uint32_t> shuffledTrain = trainRows;

    // DART state: cached per-tree predictions and dynamic tree weights
    std::vector<std::vector<float>> dartPredCache;
    std::vector<double> dartWeights;
    if (isDART) {
        dartPredCache.reserve(hp.maxTrees);
        dartWeights.reserve(hp.maxTrees);
    }

    // Zero-copy pointers into unified memory when GPU is active
    std::vector<uint32_t> cpuRowIndices(n);
    std::vector<float> cpuGrads(n, 0.0f);
    std::vector<float> cpuHess(n, 1.0f);
    std::vector<uint32_t> cpuCandFeats(mtry);
    std::vector<QSARHistNodeSpan> cpuBuildSpans;
    std::vector<QSARHistSplitCandidate> cpuBuildSplits;

    uint32_t *rowIndicesPtr = useGPU ? druse_qsar_metal_row_indices_ptr(metalCtx) : cpuRowIndices.data();
    float *gradsPtr = useGPU ? druse_qsar_metal_grads_ptr(metalCtx) : cpuGrads.data();
    float *hessPtr = useGPU ? druse_qsar_metal_hess_ptr(metalCtx) : cpuHess.data();
    uint32_t *candFeatsPtr = useGPU ? druse_qsar_metal_cand_feats_ptr(metalCtx) : cpuCandFeats.data();

    std::vector<uint32_t> rowScratch(n);
    std::vector<double> gradInputPreds(n);
    std::mt19937 rng(hp.seed ^ 0xD1B54A35u);
    out.trees.reserve(hp.maxTrees);
    out.importances.assign(p, 0.0);

    struct PendingNode {
        int32_t treeNodeIdx;
        int32_t depth;
        uint32_t rowStart;
        uint32_t rowEnd;
        float sumG;
        float sumH;
        uint32_t histSlot;
        uint32_t parentSlot;
        uint32_t siblingSlot;
        bool hasGpuHist = false;
    };

    struct SplittableLeaf {
        PendingNode node;
        QSARHistSplitCandidate split;
    };

    // Adaptive GPU/CPU wave thresholds: avoid Metal commit+wait sync overhead (~150-250 us)
    // on tiny deep leaves where CPU L1 histogramming finishes in ~10-30 us.
    static constexpr uint32_t kGpuMinLeafRows = 160u;
    static constexpr uint64_t kGpuMinWaveWork = 65536ull;

    auto reduceBestSplit = [&](
        uint32_t treeIdx,
        int32_t treeNodeIdx,
        const QSARHistSplitCandidate *rowSplits,
        uint32_t nCand
    ) -> QSARHistSplitCandidate {
        QSARHistSplitCandidate best{};
        best.gain = 0.0f;
        best.bestBin = -1;
        best.featIdx = 0;
        best.leftCount = QSAR_SPLIT_DEFAULT_LEFT_BIT;

        QSARHistSplitCandidate fallbackBest = best;
        for (uint32_t c = 0; c < nCand; ++c) {
            const auto &cand = rowSplits[c];
            if (cand.bestBin < 0 || cand.gain <= 1e-9f) continue;
            if (cand.gain > fallbackBest.gain) fallbackBest = cand;
            if (nodeFeatureMaskKeep(treeIdx, treeNodeIdx, c, nodeMaskThreshold)) {
                if (cand.gain > best.gain) best = cand;
            }
        }
        return (best.bestBin >= 0) ? best : fallbackBest;
    };

    auto evaluateWaveLeafwise = [&](
        uint32_t treeIdx,
        uint32_t waveSeed,
        const std::vector<PendingNode> &buildNodes,
        const std::vector<PendingNode> &subNodes,
        uint32_t nCand,
        float treeMaxAbsG,
        float treeMaxAbsH,
        std::vector<SplittableLeaf> &outReady
    ) {
        const uint32_t nBuild = (uint32_t)buildNodes.size();
        const uint32_t nSub = (uint32_t)subNodes.size();
        if (nBuild == 0 && nSub == 0) return;

        uint64_t totalAllRows = 0;
        uint32_t maxAllRows = 0;
        for (const auto &nd : buildNodes) {
            uint32_t cnt = nd.rowEnd - nd.rowStart;
            totalAllRows += cnt;
            if (cnt > maxAllRows) maxAllRows = cnt;
        }
        for (const auto &nd : subNodes) {
            uint32_t cnt = nd.rowEnd - nd.rowStart;
            totalAllRows += cnt;
            if (cnt > maxAllRows) maxAllRows = cnt;
        }
        const bool worthGPU = useGPU &&
            maxAllRows >= kGpuMinLeafRows &&
            (totalAllRows * (uint64_t)nCand) >= kGpuMinWaveWork;

        bool ranGPU = false;
        if (worthGPU && druse_qsar_metal_ensure_wave_capacity(metalCtx, std::max(nBuild, nSub), nCand)) {
            QSARHistNodeSpan *bSpans = druse_qsar_metal_build_spans_ptr(metalCtx);
            QSARHistNodeSpan *sSpans = druse_qsar_metal_sub_spans_ptr(metalCtx);
            for (uint32_t k = 0; k < nBuild; ++k) {
                const auto &nd = buildNodes[k];
                bSpans[k] = { nd.rowStart, nd.rowEnd, nd.sumG, nd.sumH, nd.rowEnd - nd.rowStart,
                              nd.histSlot, nd.parentSlot, nd.siblingSlot };
            }
            for (uint32_t k = 0; k < nSub; ++k) {
                const auto &nd = subNodes[k];
                sSpans[k] = { nd.rowStart, nd.rowEnd, nd.sumG, nd.sumH, nd.rowEnd - nd.rowStart,
                              nd.histSlot, nd.parentSlot, nd.siblingSlot };
            }
            ranGPU = druse_qsar_metal_hist_dispatch_wave(
                metalCtx, nBuild, nSub, 0u, nCand,
                hp.minLeaf, hp.regLambda, hp.regAlpha, hp.minSplitGain, hp.minChildWeight,
                useSub, extraTreesK, waveSeed, treeMaxAbsG, treeMaxAbsH
            );
            if (ranGPU) {
                const QSARHistSplitCandidate *bOut = druse_qsar_metal_build_splits_ptr(metalCtx);
                const QSARHistSplitCandidate *sOut = druse_qsar_metal_sub_splits_ptr(metalCtx);
                for (uint32_t k = 0; k < nBuild; ++k) {
                    auto best = reduceBestSplit(treeIdx, buildNodes[k].treeNodeIdx, bOut + (size_t)k * (size_t)nCand, nCand);
                    if (best.bestBin >= 0 && best.gain > 1e-9f) {
                        PendingNode nd = buildNodes[k];
                        nd.hasGpuHist = useSub;
                        outReady.push_back({ nd, best });
                    }
                }
                for (uint32_t k = 0; k < nSub; ++k) {
                    auto best = reduceBestSplit(treeIdx, subNodes[k].treeNodeIdx, sOut + (size_t)k * (size_t)nCand, nCand);
                    if (best.bestBin >= 0 && best.gain > 1e-9f) {
                        PendingNode nd = subNodes[k];
                        nd.hasGpuHist = useSub;
                        outReady.push_back({ nd, best });
                    }
                }
            }
        }

        if (!ranGPU) {
            std::vector<PendingNode> allNodes;
            allNodes.reserve(nBuild + nSub);
            allNodes.insert(allNodes.end(), buildNodes.begin(), buildNodes.end());
            allNodes.insert(allNodes.end(), subNodes.begin(), subNodes.end());
            const uint32_t totalN = (uint32_t)allNodes.size();
            cpuBuildSpans.resize(totalN);
            for (uint32_t k = 0; k < totalN; ++k) {
                const auto &nd = allNodes[k];
                cpuBuildSpans[k] = { nd.rowStart, nd.rowEnd, nd.sumG, nd.sumH, nd.rowEnd - nd.rowStart, 0, 0, 0 };
            }
            cpuBuildSplits.resize((size_t)totalN * (size_t)nCand);
            cpuBuildSplitsNaNAware(
                binnedX.data(), featureNumBins.data(), n,
                rowIndicesPtr, gradsPtr, hessPtr,
                candFeatsPtr, nCand,
                cpuBuildSpans.data(), totalN,
                hp.minLeaf, hp.regLambda, hp.regAlpha, hp.minSplitGain, hp.minChildWeight,
                extraTreesK, waveSeed, cpuBuildSplits.data()
            );
            for (uint32_t k = 0; k < totalN; ++k) {
                auto best = reduceBestSplit(treeIdx, allNodes[k].treeNodeIdx, cpuBuildSplits.data() + (size_t)k * (size_t)nCand, nCand);
                if (best.bestBin >= 0 && best.gain > 1e-9f) {
                    PendingNode nd = allNodes[k];
                    nd.hasGpuHist = false;
                    outReady.push_back({ nd, best });
                }
            }
        }
    };

    auto evaluateObliviousLevel = [&](
        uint32_t treeIdx,
        int32_t depth,
        uint32_t waveSeed,
        const std::vector<PendingNode> &buildNodes,
        const std::vector<PendingNode> &subNodes,
        const std::vector<PendingNode> &allLevelNodes,
        uint32_t nCand,
        float treeMaxAbsG,
        float treeMaxAbsH,
        bool &levelGpuActive
    ) -> QSARHistSplitCandidate {
        const uint32_t nBuild = (uint32_t)buildNodes.size();
        const uint32_t nSub = (uint32_t)subNodes.size();
        const uint32_t nLevel = (uint32_t)allLevelNodes.size();
        QSARHistSplitCandidate best{};
        best.gain = 0.0f;
        best.bestBin = -1;
        if (nLevel == 0) return best;

        uint64_t totalLevelRows = 0;
        uint32_t maxLevelRows = 0;
        for (const auto &nd : allLevelNodes) {
            uint32_t cnt = nd.rowEnd - nd.rowStart;
            totalLevelRows += cnt;
            if (cnt > maxLevelRows) maxLevelRows = cnt;
        }
        const bool worthGPU = useGPU && useSub && levelGpuActive &&
            maxLevelRows >= 128u &&
            (totalLevelRows * (uint64_t)nCand) >= kGpuMinWaveWork;

        bool ranGPU = false;
        if (worthGPU && druse_qsar_metal_ensure_wave_capacity(metalCtx, std::max({ nBuild, nSub, nLevel }), nCand)) {
            QSARHistNodeSpan *bSpans = druse_qsar_metal_build_spans_ptr(metalCtx);
            QSARHistNodeSpan *sSpans = druse_qsar_metal_sub_spans_ptr(metalCtx);
            QSARHistNodeSpan *lSpans = druse_qsar_metal_level_spans_ptr(metalCtx);
            for (uint32_t k = 0; k < nBuild; ++k) {
                const auto &nd = buildNodes[k];
                bSpans[k] = { nd.rowStart, nd.rowEnd, nd.sumG, nd.sumH, nd.rowEnd - nd.rowStart,
                              nd.histSlot, nd.parentSlot, nd.siblingSlot };
            }
            for (uint32_t k = 0; k < nSub; ++k) {
                const auto &nd = subNodes[k];
                sSpans[k] = { nd.rowStart, nd.rowEnd, nd.sumG, nd.sumH, nd.rowEnd - nd.rowStart,
                              nd.histSlot, nd.parentSlot, nd.siblingSlot };
            }
            for (uint32_t k = 0; k < nLevel; ++k) {
                const auto &nd = allLevelNodes[k];
                lSpans[k] = { nd.rowStart, nd.rowEnd, nd.sumG, nd.sumH, nd.rowEnd - nd.rowStart,
                              nd.histSlot, nd.parentSlot, nd.siblingSlot };
            }
            ranGPU = druse_qsar_metal_hist_dispatch_wave(
                metalCtx, nBuild, nSub, nLevel, nCand,
                hp.minLeaf, hp.regLambda, hp.regAlpha, hp.minSplitGain, hp.minChildWeight,
                true, extraTreesK, waveSeed, treeMaxAbsG, treeMaxAbsH
            );
            if (ranGPU) {
                const QSARHistSplitCandidate *lvlOut = druse_qsar_metal_build_splits_ptr(metalCtx);
                best = reduceBestSplit(treeIdx, depth, lvlOut, nCand);
            }
        }

        if (!ranGPU) {
            levelGpuActive = false;
            cpuBuildSpans.resize(nLevel);
            for (uint32_t k = 0; k < nLevel; ++k) {
                const auto &nd = allLevelNodes[k];
                cpuBuildSpans[k] = { nd.rowStart, nd.rowEnd, nd.sumG, nd.sumH, nd.rowEnd - nd.rowStart, 0, 0, 0 };
            }
            cpuBuildSplits.resize(nCand);
            cpuObliviousLevelSplits(
                binnedX.data(), featureNumBins.data(), n,
                rowIndicesPtr, gradsPtr, hessPtr,
                candFeatsPtr, nCand,
                cpuBuildSpans.data(), nLevel,
                hp.minLeaf, hp.regLambda, hp.regAlpha, hp.minSplitGain, hp.minChildWeight,
                extraTreesK, waveSeed, cpuBuildSplits.data()
            );
            best = reduceBestSplit(treeIdx, depth, cpuBuildSplits.data(), nCand);
        }
        return best;
    };

    int32_t roundsSinceBest = 0;
    out.bestIteration = 0;

    for (int32_t t = 0; t < hp.maxTrees; ++t) {
        // 0. DART: randomly drop a subset of existing trees before computing gradients
        std::vector<size_t> droppedTrees;
        if (isDART && !out.trees.empty()) {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            for (size_t k = 0; k < out.trees.size(); ++k) {
                if (u01(rng) < hp.dartDropRate) droppedTrees.push_back(k);
            }
            if (droppedTrees.empty() && out.trees.size() >= 5) {
                std::uniform_int_distribution<size_t> pick(0, out.trees.size() - 1);
                droppedTrees.push_back(pick(rng));
            }
            for (uint32_t r : trainRows) gradInputPreds[r] = rawPreds[r];
            for (size_t dIdx : droppedTrees) {
                const double w = dartWeights[dIdx];
                const auto &pc = dartPredCache[dIdx];
                for (uint32_t r : trainRows) gradInputPreds[r] -= w * (double)pc[r];
            }
        } else {
            for (uint32_t r : trainRows) gradInputPreds[r] = rawPreds[r];
        }

        // 1. Compute 1st & 2nd order gradients directly into unified memory
        //    and track tree-wide max(|g|), max(|h|) once per tree (eliminates per-wave O(N) scan!).
        float treeMaxAbsG = 0.0f, treeMaxAbsH = 0.0f;
        if (hp.binary) {
            for (uint32_t r : trainRows) {
                double prob = FittedEstimator::sigmoid(gradInputPreds[r]);
                double w = (yVec[r] > 0.5) ? hp.posWeight : 1.0;
                float gf = (float)(w * (prob - yVec[r]));
                float hf = (float)(w * std::max(1e-6, prob * (1.0 - prob)));
                gradsPtr[r] = gf;
                hessPtr[r] = hf;
                float ag = std::fabs(gf);
                if (ag > treeMaxAbsG) treeMaxAbsG = ag;
                if (hf > treeMaxAbsH) treeMaxAbsH = hf;
            }
        } else if (hp.useHuber) {
            const double invD = 1.0 / std::max(1e-6, hp.huberDelta);
            for (uint32_t r : trainRows) {
                double diff = gradInputPreds[r] - yVec[r];
                double s = diff * invD;
                double denom = std::sqrt(1.0 + s * s);
                float gf = (float)(diff / denom);
                float hf = (float)(1.0 / (denom * denom * denom));
                gradsPtr[r] = gf;
                hessPtr[r] = hf;
                float ag = std::fabs(gf);
                if (ag > treeMaxAbsG) treeMaxAbsG = ag;
                if (hf > treeMaxAbsH) treeMaxAbsH = hf;
            }
        } else {
            treeMaxAbsH = 1.0f;
            for (uint32_t r : trainRows) {
                float gf = (float)(gradInputPreds[r] - yVec[r]);
                gradsPtr[r] = gf;
                hessPtr[r] = 1.0f;
                float ag = std::fabs(gf);
                if (ag > treeMaxAbsG) treeMaxAbsG = ag;
            }
        }

        // 2. Row subsampling: LightGBM GOSS or standard uniform subsampling
        uint32_t activeRows = nTrain;
        if (hp.useGOSS && nTrain >= 100) {
            const uint32_t topCount = std::max<uint32_t>(2 * hp.minLeaf, (uint32_t)std::round(0.20 * (double)nTrain));
            const uint32_t remCount = nTrain - topCount;
            const uint32_t randCount = std::max<uint32_t>(hp.minLeaf, (uint32_t)std::round(0.15 * (double)nTrain));
            const uint32_t actualRand = std::min(remCount, randCount);

            std::copy(trainRows.begin(), trainRows.end(), shuffledTrain.begin());
            std::nth_element(
                shuffledTrain.begin(),
                shuffledTrain.begin() + topCount,
                shuffledTrain.end(),
                [&](uint32_t a, uint32_t b) { return std::fabs(gradsPtr[a]) > std::fabs(gradsPtr[b]); }
            );
            std::shuffle(shuffledTrain.begin() + topCount, shuffledTrain.end(), rng);

            std::copy(shuffledTrain.begin(), shuffledTrain.begin() + topCount, rowIndicesPtr);
            std::copy(shuffledTrain.begin() + topCount, shuffledTrain.begin() + topCount + actualRand, rowIndicesPtr + topCount);

            const float gossWeight = (actualRand > 0) ? ((float)remCount / (float)actualRand) : 1.0f;
            for (uint32_t i = topCount; i < topCount + actualRand; ++i) {
                uint32_t r = rowIndicesPtr[i];
                gradsPtr[r] *= gossWeight;
                hessPtr[r] *= gossWeight;
                float ag = std::fabs(gradsPtr[r]);
                float ah = std::fabs(hessPtr[r]);
                if (ag > treeMaxAbsG) treeMaxAbsG = ag;
                if (ah > treeMaxAbsH) treeMaxAbsH = ah;
            }
            activeRows = topCount + actualRand;
        } else if (subN < nTrain) {
            std::shuffle(shuffledTrain.begin(), shuffledTrain.end(), rng);
            std::copy(shuffledTrain.begin(), shuffledTrain.begin() + subN, rowIndicesPtr);
            activeRows = subN;
        } else {
            std::copy(trainRows.begin(), trainRows.end(), rowIndicesPtr);
        }

        // 3. Column subsampling per tree directly into unified memory
        if (mtry < nPoolFeats) {
            std::shuffle(allFeats.begin(), allFeats.end(), rng);
            std::copy(allFeats.begin(), allFeats.begin() + mtry, candFeatsPtr);
        } else {
            std::copy(allFeats.begin(), allFeats.end(), candFeatsPtr);
        }

        float rootG = 0.0f, rootH = 0.0f;
        for (uint32_t i = 0; i < activeRows; ++i) {
            uint32_t r = rowIndicesPtr[i];
            rootG += gradsPtr[r];
            rootH += hessPtr[r];
        }

        CARTTree tree;
        tree.nodes.reserve((size_t)effectiveMaxLeaves * 2 + 2);
        tree.nodes.emplace_back();
        tree.nodes[0].feature = -1;
        tree.nodes[0].value = xgbLeafWeight(rootG, rootH, hp.regAlpha, hp.regLambda);

        if (isOblivious) {
            // ----------------------------------------------------------------
            // CATBOOST-STYLE SYMMETRIC OBLIVIOUS TREE GROWTH ON METAL GPU
            // ----------------------------------------------------------------
            std::vector<PendingNode> levelNodes = {
                { 0, 0, 0u, activeRows, rootG, rootH, 0u, 0u, 0u, false }
            };
            std::vector<PendingNode> buildBatch = levelNodes;
            std::vector<PendingNode> subBatch;
            uint32_t nextFreeSlot = 1u;
            bool levelGpuActive = useGPU && useSub;

            for (int32_t depth = 0; depth < effectiveDepth && !levelNodes.empty(); ++depth) {
                uint32_t waveSeed = hp.seed ^ ((uint32_t)t * 2654435761u) ^ ((uint32_t)depth * 2246822519u);
                QSARHistSplitCandidate lvlBest = evaluateObliviousLevel(
                    (uint32_t)t, depth, waveSeed, buildBatch, subBatch, levelNodes, mtry,
                    treeMaxAbsG, treeMaxAbsH, levelGpuActive
                );
                if (lvlBest.bestBin < 0 || lvlBest.gain <= 1e-9f) break;

                const uint32_t feat = lvlBest.featIdx;
                const uint8_t splitBin = (uint8_t)lvlBest.bestBin;
                if (feat >= (uint32_t)p || splitBin >= binThresholds[feat].size()) break;

                const double threshold = binThresholds[feat][splitBin];
                const bool defaultLeft = (lvlBest.leftCount & QSAR_SPLIT_DEFAULT_LEFT_BIT) != 0u;
                const uint8_t *col = binnedX.data() + (size_t)feat * (size_t)n;

                std::vector<PendingNode> nextLevel;
                buildBatch.clear();
                subBatch.clear();
                nextLevel.reserve(levelNodes.size() * 2);
                bool anySplit = false;

                for (const auto &node : levelNodes) {
                    if (node.rowEnd - node.rowStart < 2 * hp.minLeaf) continue;

                    uint32_t lPos = node.rowStart;
                    uint32_t rPos = node.rowEnd;
                    float leftG = 0.0f, leftH = 0.0f, rightG = 0.0f, rightH = 0.0f;

                    for (uint32_t pos = node.rowStart; pos < node.rowEnd; ++pos) {
                        uint32_t r = rowIndicesPtr[pos];
                        uint8_t b = col[r];
                        bool goLeft = (b == QSAR_HIST_NAN_BIN) ? defaultLeft : (b <= splitBin);
                        if (goLeft) {
                            rowScratch[lPos++] = r;
                            leftG += gradsPtr[r];
                            leftH += hessPtr[r];
                        } else {
                            rowScratch[--rPos] = r;
                            rightG += gradsPtr[r];
                            rightH += hessPtr[r];
                        }
                    }

                    const uint32_t leftCount = lPos - node.rowStart;
                    const uint32_t rightCount = node.rowEnd - lPos;
                    if (leftCount < hp.minLeaf || rightCount < hp.minLeaf) continue;

                    std::copy(rowScratch.begin() + node.rowStart,
                              rowScratch.begin() + node.rowEnd,
                              rowIndicesPtr + node.rowStart);

                    anySplit = true;
                    int32_t leftIdx = (int32_t)tree.nodes.size();
                    tree.nodes.emplace_back();
                    int32_t rightIdx = (int32_t)tree.nodes.size();
                    tree.nodes.emplace_back();

                    tree.nodes[node.treeNodeIdx].feature = (int32_t)feat;
                    tree.nodes[node.treeNodeIdx].threshold = threshold;
                    tree.nodes[node.treeNodeIdx].left = leftIdx;
                    tree.nodes[node.treeNodeIdx].right = rightIdx;
                    tree.nodes[node.treeNodeIdx].defaultLeft = defaultLeft;

                    const float parVal = (float)tree.nodes[node.treeNodeIdx].value;
                    tree.nodes[leftIdx].feature = -1;
                    tree.nodes[leftIdx].value = xgbLeafWeightSmooth(leftG, leftH, hp.regAlpha, hp.regLambda, parVal, hp.pathSmooth);
                    tree.nodes[rightIdx].feature = -1;
                    tree.nodes[rightIdx].value = xgbLeafWeightSmooth(rightG, rightH, hp.regAlpha, hp.regLambda, parVal, hp.pathSmooth);

                    if (depth + 1 < effectiveDepth) {
                        const bool leftCan = (leftCount >= 2 * hp.minLeaf);
                        const bool rightCan = (rightCount >= 2 * hp.minLeaf);
                        if (leftCan && rightCan) {
                            PendingNode lc{ leftIdx, depth + 1, node.rowStart, lPos, leftG, leftH, 0u, 0u, 0u };
                            PendingNode rc{ rightIdx, depth + 1, lPos, node.rowEnd, rightG, rightH, 0u, 0u, 0u };
                            PendingNode &sm = (leftCount <= rightCount) ? lc : rc;
                            PendingNode &bg = (leftCount <= rightCount) ? rc : lc;
                            if (useSub && nextFreeSlot < maxPoolSlots) {
                                uint32_t smSlot = nextFreeSlot++;
                                sm.histSlot = smSlot;
                                bg.histSlot = node.histSlot;
                                bg.parentSlot = node.histSlot;
                                bg.siblingSlot = smSlot;
                                buildBatch.push_back(sm);
                                subBatch.push_back(bg);
                            } else if (nextFreeSlot < maxPoolSlots) {
                                sm.histSlot = node.histSlot;
                                bg.histSlot = nextFreeSlot++;
                                buildBatch.push_back(sm);
                                buildBatch.push_back(bg);
                            } else {
                                // Pool exhausted: disable GPU histogram for these children instead of aliasing slot 0.
                                sm.hasGpuHist = false;
                                bg.hasGpuHist = false;
                                buildBatch.push_back(sm);
                                buildBatch.push_back(bg);
                            }
                            nextLevel.push_back(sm);
                            nextLevel.push_back(bg);
                        } else if (leftCan) {
                            PendingNode lc{ leftIdx, depth + 1, node.rowStart, lPos, leftG, leftH, node.histSlot, 0u, 0u };
                            buildBatch.push_back(lc);
                            nextLevel.push_back(lc);
                        } else if (rightCan) {
                            PendingNode rc{ rightIdx, depth + 1, lPos, node.rowEnd, rightG, rightH, node.histSlot, 0u, 0u };
                            buildBatch.push_back(rc);
                            nextLevel.push_back(rc);
                        }
                    }
                }
                if (!anySplit) break;
                out.importances[feat] += (double)lvlBest.gain;
                levelNodes = std::move(nextLevel);
            }
        } else {
            // ----------------------------------------------------------------
            // LEAF-WISE (LOSSGUIDE) / EXTRA-TREES / DART TREE GROWTH ON METAL GPU
            // ----------------------------------------------------------------
            int32_t currentLeaves = 1;
            uint32_t nextFreeSlot = 1u;
            uint32_t waveCounter = 0u;

            std::vector<SplittableLeaf> readyLeaves;
            readyLeaves.reserve((size_t)effectiveMaxLeaves);

            if (effectiveDepth > 0 && activeRows >= 2 * hp.minLeaf) {
                std::vector<PendingNode> rootWave = {
                    { 0, 0, 0u, activeRows, rootG, rootH, 0u, 0u, 0u, false }
                };
                uint32_t waveSeed = hp.seed ^ ((uint32_t)t * 2654435761u) ^ (waveCounter++ * 2246822519u);
                evaluateWaveLeafwise((uint32_t)t, waveSeed, rootWave, {}, mtry, treeMaxAbsG, treeMaxAbsH, readyLeaves);
            }

            while (!readyLeaves.empty() && currentLeaves < effectiveMaxLeaves) {
                if (useLossguide) {
                    std::sort(readyLeaves.begin(), readyLeaves.end(),
                        [](const SplittableLeaf &a, const SplittableLeaf &b) {
                            return a.split.gain > b.split.gain;
                        });
                }

                const int32_t maxSplitsLeft = effectiveMaxLeaves - currentLeaves;
                const size_t waveBudget = useLossguide
                    ? (size_t)std::min(8, maxSplitsLeft)
                    : std::min(readyLeaves.size(), (size_t)maxSplitsLeft);

                std::vector<SplittableLeaf> toSplit;
                toSplit.reserve(waveBudget);
                std::vector<SplittableLeaf> remaining;
                remaining.reserve(readyLeaves.size());

                for (const auto &leaf : readyLeaves) {
                    if (toSplit.size() < waveBudget && leaf.node.depth < effectiveDepth) {
                        toSplit.push_back(leaf);
                    } else if (leaf.node.depth < effectiveDepth) {
                        remaining.push_back(leaf);
                    }
                }
                readyLeaves = std::move(remaining);
                if (toSplit.empty()) break;

                std::vector<PendingNode> buildBatch;
                std::vector<PendingNode> subBatch;
                buildBatch.reserve(toSplit.size() * 2);
                subBatch.reserve(toSplit.size());

                for (const auto &item : toSplit) {
                    const auto &node = item.node;
                    const auto &best = item.split;
                    const uint32_t feat = best.featIdx;
                    const uint8_t splitBin = (uint8_t)best.bestBin;
                    if (feat >= (uint32_t)p || splitBin >= binThresholds[feat].size()) continue;

                    const double threshold = binThresholds[feat][splitBin];
                    const bool defaultLeft = (best.leftCount & QSAR_SPLIT_DEFAULT_LEFT_BIT) != 0u;
                    const uint8_t *col = binnedX.data() + (size_t)feat * (size_t)n;

                    uint32_t lPos = node.rowStart;
                    uint32_t rPos = node.rowEnd;
                    float leftG = 0.0f, leftH = 0.0f, rightG = 0.0f, rightH = 0.0f;

                    for (uint32_t pos = node.rowStart; pos < node.rowEnd; ++pos) {
                        uint32_t r = rowIndicesPtr[pos];
                        uint8_t b = col[r];
                        bool goLeft = (b == QSAR_HIST_NAN_BIN) ? defaultLeft : (b <= splitBin);
                        if (goLeft) {
                            rowScratch[lPos++] = r;
                            leftG += gradsPtr[r];
                            leftH += hessPtr[r];
                        } else {
                            rowScratch[--rPos] = r;
                            rightG += gradsPtr[r];
                            rightH += hessPtr[r];
                        }
                    }

                    const uint32_t leftCount = lPos - node.rowStart;
                    const uint32_t rightCount = node.rowEnd - lPos;
                    if (leftCount < hp.minLeaf || rightCount < hp.minLeaf) continue;

                    std::copy(rowScratch.begin() + node.rowStart,
                              rowScratch.begin() + node.rowEnd,
                              rowIndicesPtr + node.rowStart);

                    out.importances[feat] += (double)best.gain;

                    int32_t leftIdx = (int32_t)tree.nodes.size();
                    tree.nodes.emplace_back();
                    int32_t rightIdx = (int32_t)tree.nodes.size();
                    tree.nodes.emplace_back();

                    tree.nodes[node.treeNodeIdx].feature = (int32_t)feat;
                    tree.nodes[node.treeNodeIdx].threshold = threshold;
                    tree.nodes[node.treeNodeIdx].left = leftIdx;
                    tree.nodes[node.treeNodeIdx].right = rightIdx;
                    tree.nodes[node.treeNodeIdx].defaultLeft = defaultLeft;

                    const float parVal = (float)tree.nodes[node.treeNodeIdx].value;
                    tree.nodes[leftIdx].feature = -1;
                    tree.nodes[leftIdx].value = xgbLeafWeightSmooth(leftG, leftH, hp.regAlpha, hp.regLambda, parVal, hp.pathSmooth);
                    tree.nodes[rightIdx].feature = -1;
                    tree.nodes[rightIdx].value = xgbLeafWeightSmooth(rightG, rightH, hp.regAlpha, hp.regLambda, parVal, hp.pathSmooth);

                    ++currentLeaves;

                    const int32_t childDepth = node.depth + 1;
                    if (childDepth >= effectiveDepth) continue;

                    const bool leftCanSplit = (leftCount >= 2 * hp.minLeaf);
                    const bool rightCanSplit = (rightCount >= 2 * hp.minLeaf);

                    if (leftCanSplit && rightCanSplit) {
                        PendingNode leftChild{ leftIdx, childDepth, node.rowStart, lPos, leftG, leftH, 0u, 0u, 0u };
                        PendingNode rightChild{ rightIdx, childDepth, lPos, node.rowEnd, rightG, rightH, 0u, 0u, 0u };
                        const bool leftSmaller = (leftCount <= rightCount);
                        PendingNode &smallChild = leftSmaller ? leftChild : rightChild;
                        PendingNode &bigChild = leftSmaller ? rightChild : leftChild;

                        if (useSub && node.hasGpuHist && nextFreeSlot < maxPoolSlots) {
                            uint32_t smallSlot = nextFreeSlot++;
                            smallChild.histSlot = smallSlot;
                            bigChild.histSlot = node.histSlot;
                            bigChild.parentSlot = node.histSlot;
                            bigChild.siblingSlot = smallSlot;
                            buildBatch.push_back(smallChild);
                            subBatch.push_back(bigChild);
                        } else if (nextFreeSlot < maxPoolSlots) {
                            smallChild.histSlot = node.histSlot;
                            bigChild.histSlot = nextFreeSlot++;
                            buildBatch.push_back(smallChild);
                            buildBatch.push_back(bigChild);
                        } else {
                            smallChild.hasGpuHist = false;
                            bigChild.hasGpuHist = false;
                            buildBatch.push_back(smallChild);
                            buildBatch.push_back(bigChild);
                        }
                    } else if (leftCanSplit) {
                        PendingNode leftChild{ leftIdx, childDepth, node.rowStart, lPos, leftG, leftH, node.histSlot, 0u, 0u, false };
                        buildBatch.push_back(leftChild);
                    } else if (rightCanSplit) {
                        PendingNode rightChild{ rightIdx, childDepth, lPos, node.rowEnd, rightG, rightH, node.histSlot, 0u, 0u, false };
                        buildBatch.push_back(rightChild);
                    }
                }

                if (!buildBatch.empty() || !subBatch.empty()) {
                    uint32_t waveSeed = hp.seed ^ ((uint32_t)t * 2654435761u) ^ (waveCounter++ * 2246822519u);
                    evaluateWaveLeafwise((uint32_t)t, waveSeed, buildBatch, subBatch, mtry, treeMaxAbsG, treeMaxAbsH, readyLeaves);
                }
            }
        }

        // 4. Optional LightGBM Linear Leaves (local Ridge on root-to-leaf path features for regression extrapolation)
        if (hp.linearLeaves && !hp.binary && tree.nodes.size() >= 3) {
            std::vector<uint32_t> activeVec(rowIndicesPtr, rowIndicesPtr + activeRows);
            std::vector<int32_t> pathFeats;
            pathFeats.reserve(effectiveDepth + 1);
            fitLinearLeafRecursive(Z, gradsPtr, hessPtr, rowIndicesPtr, tree.nodes, 0, activeVec, pathFeats, (double)hp.regLambda);
        }

        // 5. Update raw scores (with DART renormalization when active)
        if (isDART) {
            std::vector<float> curPred(n, 0.0f);
            for (uint32_t r : trainRows) curPred[r] = (float)tree.predictMatrixRow(Z, (int32_t)r);
            for (uint32_t r : valRows) curPred[r] = (float)tree.predictMatrixRow(Z, (int32_t)r);

            const double K = (double)droppedTrees.size();
            // Exact LightGBM DART weight conservation: alpha + beta = (lr + K) / (K + lr) == 1
            const double denom = K + hp.learningRate;
            const double newW = (K > 0.0) ? (hp.learningRate / denom) : hp.learningRate;
            if (K > 0.0) {
                const double scale = K / denom;
                for (size_t dIdx : droppedTrees) {
                    const double oldW = dartWeights[dIdx];
                    const double deltaW = oldW * (scale - 1.0);
                    dartWeights[dIdx] = oldW * scale;
                    const auto &pc = dartPredCache[dIdx];
                    for (uint32_t r : trainRows) rawPreds[r] += deltaW * (double)pc[r];
                    for (uint32_t r : valRows) rawPreds[r] += deltaW * (double)pc[r];
                }
            }
            for (uint32_t r : trainRows) rawPreds[r] += newW * (double)curPred[r];
            for (uint32_t r : valRows) rawPreds[r] += newW * (double)curPred[r];

            dartPredCache.push_back(std::move(curPred));
            dartWeights.push_back(newW);
        } else {
            const double stepLR = (hp.cosineLR && !hasVal && hp.maxTrees >= 20)
                ? (hp.learningRate * (0.60 + 0.40 * std::cos(3.14159265358979323846 * (double)t / (double)hp.maxTrees)))
                : hp.learningRate;
            if (std::fabs(stepLR - hp.learningRate) > 1e-12 && hp.learningRate > 1e-12) {
                const double ratio = stepLR / hp.learningRate;
                for (auto &nd : tree.nodes) {
                    if (nd.feature < 0) {
                        nd.value *= ratio;
                        for (auto &lc : nd.linearCoefs) lc.second *= ratio;
                    }
                }
            }
            for (uint32_t r : trainRows) {
                rawPreds[r] += hp.learningRate * tree.predictMatrixRow(Z, (int32_t)r);
            }
            if (hasVal) {
                for (uint32_t r : valRows) {
                    rawPreds[r] += hp.learningRate * tree.predictMatrixRow(Z, (int32_t)r);
                }
            }
        }

        // 6. Track internal validation loss for early stopping
        if (hasVal) {
            double valLoss = 0.0;
            for (uint32_t r : valRows) {
                if (hp.binary) {
                    double prob = std::clamp(FittedEstimator::sigmoid(rawPreds[r]), 1e-7, 1.0 - 1e-7);
                    valLoss += -(yVec[r] * std::log(prob) + (1.0 - yVec[r]) * std::log(1.0 - prob));
                } else if (hp.useHuber) {
                    double diff = rawPreds[r] - yVec[r];
                    double s = diff / std::max(1e-6, hp.huberDelta);
                    valLoss += hp.huberDelta * hp.huberDelta * (std::sqrt(1.0 + s * s) - 1.0);
                } else {
                    double diff = rawPreds[r] - yVec[r];
                    valLoss += diff * diff;
                }
            }
            valLoss /= (double)valRows.size();
            if (valLoss + 1e-6 < out.bestValLoss) {
                out.bestValLoss = valLoss;
                out.bestIteration = t + 1;
                roundsSinceBest = 0;
                out.bestValRawPreds.resize(valRows.size());
                for (size_t i = 0; i < valRows.size(); ++i) {
                    out.bestValRawPreds[i] = rawPreds[valRows[i]];
                }
                if (hp.binary) {
                    out.bestValProbs.resize(valRows.size());
                    for (size_t i = 0; i < valRows.size(); ++i) {
                        out.bestValProbs[i] = FittedEstimator::sigmoid(rawPreds[valRows[i]]);
                    }
                }
            } else {
                ++roundsSinceBest;
            }
        } else {
            out.bestIteration = t + 1;
        }

        out.trees.push_back(std::move(tree));
        if (hasVal && roundsSinceBest >= earlyStoppingRounds && (t + 1) >= 20) {
            break;
        }
    }

    // Fold DART normalized tree weights into leaf values so standard inference stays unchanged!
    if (isDART && dartWeights.size() == out.trees.size() && hp.learningRate > 1e-12) {
        const double invLR = 1.0 / hp.learningRate;
        for (size_t k = 0; k < out.trees.size(); ++k) {
            const double ratio = dartWeights[k] * invLR;
            for (auto &nd : out.trees[k].nodes) {
                if (nd.feature < 0) {
                    nd.value *= ratio;
                    for (auto &lc : nd.linearCoefs) lc.second *= ratio;
                }
            }
        }
    }

    return out;
}

/// Build internal early-stopping & OOF blending split, grouped by Murcko scaffold when available!
void makeInternalProbeSplit(
    int32_t n,
    const std::vector<double> &yVec,
    const std::vector<std::string> *trainScaffolds,
    bool binary,
    uint32_t seed,
    std::vector<uint32_t> &probeTrain,
    std::vector<uint32_t> &probeVal
) {
    probeTrain.clear();
    probeVal.clear();
    probeTrain.reserve(n);
    probeVal.reserve(n / 6 + 8);
    std::mt19937 rng(seed ^ 0xA24BAED4u);

    const size_t targetVal = std::max<size_t>(10, (size_t)std::round(0.14 * (double)n));

    if (trainScaffolds && (int32_t)trainScaffolds->size() == n) {
        std::unordered_map<std::string, std::vector<uint32_t>> groups;
        for (uint32_t i = 0; i < (uint32_t)n; ++i) {
            const std::string &s = (*trainScaffolds)[i];
            std::string key = s.empty() ? ("__acyc_" + std::to_string(i)) : s;
            groups[key].push_back(i);
        }
        if (groups.size() >= 10) {
            std::vector<std::vector<uint32_t>> gList;
            gList.reserve(groups.size());
            for (auto &kv : groups) gList.push_back(std::move(kv.second));
            std::sort(gList.begin(), gList.end(),
                [](const auto &a, const auto &b) { return a.front() < b.front(); });
            std::shuffle(gList.begin(), gList.end(), rng);

            for (const auto &g : gList) {
                if (probeVal.size() < targetVal && probeVal.size() + g.size() <= (size_t)(n / 3)) {
                    probeVal.insert(probeVal.end(), g.begin(), g.end());
                } else {
                    probeTrain.insert(probeTrain.end(), g.begin(), g.end());
                }
            }
            bool ok = (probeTrain.size() >= 20 && probeVal.size() >= 6);
            if (ok && binary) {
                int32_t vp = 0, vn = 0, tp = 0, tn = 0;
                for (uint32_t r : probeVal) { if (yVec[r] > 0.5) ++vp; else ++vn; }
                for (uint32_t r : probeTrain) { if (yVec[r] > 0.5) ++tp; else ++tn; }
                if (vp < 3 || vn < 3 || tp < 5 || tn < 5) ok = false;
            }
            if (ok) return;
            probeTrain.clear();
            probeVal.clear();
        }
    }

    // Stratified (binary) or random fallback
    if (binary) {
        std::vector<uint32_t> posIdx, negIdx;
        for (uint32_t i = 0; i < (uint32_t)n; ++i) {
            if (yVec[i] > 0.5) posIdx.push_back(i);
            else negIdx.push_back(i);
        }
        std::shuffle(posIdx.begin(), posIdx.end(), rng);
        std::shuffle(negIdx.begin(), negIdx.end(), rng);
        size_t vp = std::min(posIdx.size() / 2, std::max<size_t>(2, (size_t)std::round(0.14 * (double)posIdx.size())));
        size_t vn = std::min(negIdx.size() / 2, std::max<size_t>(2, (size_t)std::round(0.14 * (double)negIdx.size())));
        probeVal.insert(probeVal.end(), posIdx.begin(), posIdx.begin() + vp);
        probeVal.insert(probeVal.end(), negIdx.begin(), negIdx.begin() + vn);
        probeTrain.insert(probeTrain.end(), posIdx.begin() + vp, posIdx.end());
        probeTrain.insert(probeTrain.end(), negIdx.begin() + vn, negIdx.end());
    } else {
        std::vector<uint32_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0u);
        std::shuffle(perm.begin(), perm.end(), rng);
        size_t nVal = std::min<size_t>(n / 3, std::max<size_t>(10, (size_t)std::round(0.12 * (double)n)));
        probeVal.assign(perm.begin(), perm.begin() + nVal);
        probeTrain.assign(perm.begin() + nVal, perm.end());
    }
}

/// Fit fast BLAS SGEMM Tanimoto Kernel Ridge on binary fingerprint columns in original Z space.
FittedEstimator::TanimotoBlendModel fitTanimotoKernelRidge(
    const Eigen::MatrixXd &Zorig,
    const std::vector<double> &yVec,
    const std::vector<int32_t> &binCols,
    const std::vector<double> &binThresh,
    const std::vector<uint32_t> &fitRows,
    const std::vector<uint32_t> &evalRows,
    bool binary,
    double alpha,
    std::vector<double> *outEvalRawPreds
) {
    FittedEstimator::TanimotoBlendModel tm;
    const int32_t m = (int32_t)fitRows.size();
    const int32_t nBits = (int32_t)binCols.size();
    if (m < 12 || nBits < 32) return tm;

    tm.isLogistic = binary;
    tm.binCols = binCols;
    tm.binThresh = binThresh;

    Eigen::MatrixXf B(m, nBits);
    B.setZero();
    tm.supportBitOffsets.resize((size_t)m + 1, 0);
    tm.supportOnBits.reserve((size_t)m * 48);

    double yMean = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        uint32_t r = fitRows[i];
        yMean += yVec[r];
        tm.supportBitOffsets[i] = (int32_t)tm.supportOnBits.size();
        for (int32_t b = 0; b < nBits; ++b) {
            double v = Zorig((Eigen::Index)r, binCols[b]);
            if (std::isfinite(v) && v > binThresh[b]) {
                B(i, b) = 1.0f;
                tm.supportOnBits.push_back(b);
            }
        }
    }
    tm.supportBitOffsets[m] = (int32_t)tm.supportOnBits.size();
    yMean /= (double)m;
    tm.intercept = yMean;

    // Exact Tanimoto kernel matrix K = dot / (sum_i + sum_j - dot) via BLAS SGEMM
    Eigen::VectorXf rowSums = B.rowwise().sum();
    Eigen::MatrixXf dot = B * B.transpose();
    Eigen::MatrixXd K(m, m);
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = i; j < m; ++j) {
            float d = dot(i, j);
            float denom = rowSums[i] + rowSums[j] - d;
            double kij = (denom > 1e-6f) ? (double)(d / denom) : 0.0;
            K(i, j) = kij;
            K(j, i) = kij;
        }
        K(i, i) += std::max(1e-3, alpha);
    }

    Eigen::VectorXd yc(m);
    for (int32_t i = 0; i < m; ++i) yc[i] = yVec[fitRows[i]] - yMean;
    Eigen::VectorXd dual = K.ldlt().solve(yc);
    if (!dual.allFinite()) {
        tm.binCols.clear();
        return tm;
    }
    tm.dualWeights.assign(dual.data(), dual.data() + m);

    if (outEvalRawPreds && !evalRows.empty()) {
        const int32_t nEv = (int32_t)evalRows.size();
        Eigen::MatrixXf Bev(nEv, nBits);
        Bev.setZero();
        for (int32_t i = 0; i < nEv; ++i) {
            uint32_t r = evalRows[i];
            for (int32_t b = 0; b < nBits; ++b) {
                double v = Zorig((Eigen::Index)r, binCols[b]);
                if (std::isfinite(v) && v > binThresh[b]) Bev(i, b) = 1.0f;
            }
        }
        Eigen::VectorXf evSums = Bev.rowwise().sum();
        Eigen::MatrixXf evDot = Bev * B.transpose();
        outEvalRawPreds->resize((size_t)nEv);
        for (int32_t i = 0; i < nEv; ++i) {
            double pred = yMean;
            for (int32_t j = 0; j < m; ++j) {
                float d = evDot(i, j);
                if (d > 0.0f) {
                    float denom = evSums[i] + rowSums[j] - d;
                    if (denom > 1e-6f) pred += dual[j] * (double)(d / denom);
                }
            }
            if (binary) {
                double prob = std::clamp(pred, 0.02, 0.98);
                (*outEvalRawPreds)[i] = std::log(prob / (1.0 - prob));
            } else {
                (*outEvalRawPreds)[i] = pred;
            }
        }
    }
    tm.buildPackedCache();
    return tm;
}

/// Optimize non-negative simplex weights (sum w = 1, w >= 0) on scaffold-grouped validation predictions.
std::vector<double> optimizeSimplexBlendWeights(
    const std::vector<std::vector<double>> &modelValPreds,
    const std::vector<double> &valTrue,
    bool binary
) {
    const size_t M = modelValPreds.size();
    if (M == 0) return {};
    if (M == 1 || valTrue.empty()) return std::vector<double>(M, 1.0 / (double)M);

    const size_t nVal = valTrue.size();
    std::vector<double> w(M, 1.0 / (double)M);

    auto evalLoss = [&](const std::vector<double> &candW) -> double {
        double loss = 0.0;
        for (size_t i = 0; i < nVal; ++i) {
            double p = 0.0;
            for (size_t m = 0; m < M; ++m) p += candW[m] * modelValPreds[m][i];
            if (binary) {
                double prob = std::clamp(FittedEstimator::sigmoid(p), 1e-7, 1.0 - 1e-7);
                loss += -(valTrue[i] * std::log(prob) + (1.0 - valTrue[i]) * std::log(1.0 - prob));
            } else {
                double d = p - valTrue[i];
                loss += d * d;
            }
        }
        loss /= (double)nVal;
        // Mild L2 pull toward uniform weights prevents overfitting simplex weights on small val sets
        double reg = 0.0;
        const double uni = 1.0 / (double)M;
        for (size_t m = 0; m < M; ++m) {
            double dw = candW[m] - uni;
            reg += dw * dw;
        }
        return loss + (binary ? 0.004 : 0.008) * reg;
    };

    // Coordinate ascent on the simplex (25 rounds, step shrinking 0.10 -> 0.02 -> 0.005)
    double bestLoss = evalLoss(w);
    const double steps[3] = { 0.10, 0.025, 0.005 };
    for (double step : steps) {
        for (int iter = 0; iter < 16; ++iter) {
            bool improved = false;
            for (size_t a = 0; a < M; ++a) {
                for (size_t b = 0; b < M; ++b) {
                    if (a == b || w[b] < step * 0.5) continue;
                    double delta = std::min(step, w[b]);
                    std::vector<double> trial = w;
                    trial[a] += delta;
                    trial[b] -= delta;
                    double l = evalLoss(trial);
                    if (l + 1e-9 < bestLoss) {
                        bestLoss = l;
                        w = std::move(trial);
                        improved = true;
                    }
                }
            }
            if (!improved) break;
        }
    }
    return w;
}

FittedEstimator fitXGBoostHistMetal(
    const Eigen::MatrixXd &Zin,
    const Eigen::VectorXd &y,
    const DruseQSARConfig &cfg,
    bool isCVFold = false,
    const std::vector<std::string> *trainScaffolds = nullptr
) {
    FittedEstimator est;
    est.modelType = DRUSE_QSAR_XGBOOST_METAL;

    const int32_t n = (int32_t)Zin.rows();
    const int32_t origP = (int32_t)Zin.cols();

    // Detect binary columns in original Z space (for Tanimoto Kernel Ridge before EFB)
    std::vector<int32_t> origBinCols;
    std::vector<double> origBinThresh;
    for (int32_t j = 0; j < origP; ++j) {
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        int32_t distinct = 0;
        double v0 = 0.0, v1 = 0.0;
        bool isTwo = true;
        for (int32_t i = 0; i < n; ++i) {
            double v = Zin(i, j);
            if (!std::isfinite(v)) { isTwo = false; break; }
            if (distinct == 0) { v0 = v; distinct = 1; }
            else if (std::fabs(v - v0) > 1e-9) {
                if (distinct == 1) { v1 = v; distinct = 2; }
                else if (std::fabs(v - v1) > 1e-9) { isTwo = false; break; }
            }
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (isTwo && distinct == 2) {
            origBinCols.push_back(j);
            origBinThresh.push_back(0.5 * (lo + hi));
        }
    }

    // 0. Optional LightGBM Exclusive Feature Bundling (EFB) for sparse binary bits
    const bool forceEFB = (cfg.efbMode > 0);
    const bool allowAutoEFB = (cfg.efbMode == 0);
    EFBBuildResult efb = buildEFBPlan(Zin, forceEFB, allowAutoEFB);
    const Eigen::MatrixXd &Z = efb.applied ? efb.Zeff : Zin;
    const int32_t p = (int32_t)Z.cols();
    if (efb.applied) {
        est.efbPassthrough = std::move(efb.passthrough);
        est.efbBundles = std::move(efb.bundles);
        est.efbBitThresh = std::move(efb.bitThresh);
    }

    std::vector<double> yVec(y.data(), y.data() + n);
    const bool binary = isBinaryTarget(yVec);
    est.isLogistic = binary;

    XGBCoreParams baseHp;
    baseHp.binary = binary;
    baseHp.useHuber = (!binary && cfg.lossType == 1);
    baseHp.learningRate = std::clamp(cfg.learningRate, 0.005, 1.0);
    baseHp.maxTrees = std::clamp(cfg.numTrees, 5, 1500);
    baseHp.maxDepth = std::clamp(cfg.maxDepth, 1, 10);
    baseHp.maxLeaves = (cfg.maxLeaves == 0) ? 31 : (cfg.maxLeaves < 0 ? 0 : std::clamp(cfg.maxLeaves, 2, 128));
    baseHp.minLeaf = (uint32_t)std::clamp(cfg.minSamplesLeaf, 1, std::max(1, n / 4));
    baseHp.subsample = (cfg.subsample > 0.0 && cfg.subsample <= 1.0) ? cfg.subsample : 0.8;
    baseHp.colsampleByTree = (cfg.colsample > 0.0 && cfg.colsample <= 1.0) ? cfg.colsample : 0.45;
    baseHp.colsampleByNode = (cfg.colsampleByNode > 0.0 && cfg.colsampleByNode <= 1.0) ? cfg.colsampleByNode : 0.75;
    baseHp.regLambda = (float)std::max(1e-4, cfg.regLambda);
    baseHp.regAlpha = (float)std::max(0.0, cfg.regAlpha);
    baseHp.minSplitGain = (float)std::max(0.0, cfg.minSplitGain);
    baseHp.minChildWeight = binary ? 0.5f : 1.0f;
    baseHp.seed = cfg.randomSeed;
    baseHp.boostPolicy = cfg.boostPolicy;
    baseHp.linearLeaves = cfg.linearLeaves;
    baseHp.useGOSS = (cfg.gossMode > 0) || (cfg.gossMode == 0 && n >= 4000);
    baseHp.dartDropRate = (cfg.dartDropRate > 0.0 && cfg.dartDropRate < 0.5) ? cfg.dartDropRate : 0.08;
    baseHp.pathSmooth = (cfg.pathSmooth < 0.0) ? 0.0f : (cfg.pathSmooth == 0.0 ? 5.0f : (float)cfg.pathSmooth);
    baseHp.cosineLR = (cfg.cosineLR >= 0);

    if (baseHp.useHuber) {
        if (cfg.huberDelta > 0.0) {
            baseHp.huberDelta = cfg.huberDelta;
        } else {
            double ym = y.mean();
            double var = (y.array() - ym).square().mean();
            baseHp.huberDelta = std::max(0.25, 1.25 * std::sqrt(var));
        }
    }

    if (binary) {
        if (cfg.scalePosWeight > 0.0) {
            baseHp.posWeight = cfg.scalePosWeight;
        } else {
            int32_t nPos = 0, nNeg = 0;
            for (double v : yVec) {
                if (v > 0.5) ++nPos;
                else ++nNeg;
            }
            double minFrac = (n > 0) ? (double)std::min(nPos, nNeg) / (double)n : 0.5;
            if (minFrac < 0.35 && nPos > 0 && nNeg > 0) {
                baseHp.posWeight = std::clamp(std::sqrt((double)nNeg / (double)nPos), 0.35, 3.0);
            } else {
                baseHp.posWeight = 1.0;
            }
        }
    }

    // 1. Quantize each feature into <= 255 quantile bins (0..254) + bin 255 reserved for NaN
    std::vector<uint8_t> binnedX((size_t)p * (size_t)n, 0);
    std::vector<uint8_t> featureNumBins(p, 1);
    std::vector<std::vector<double>> binThresholds(p);

    druse::parallel_for(druse::BlockedRange<int32_t>(0, p),
        [&](const druse::BlockedRange<int32_t> &r) {
            std::vector<double> col;
            col.reserve(n);
            for (int32_t f = r.begin(); f < r.end(); ++f) {
                col.clear();
                for (int32_t i = 0; i < n; ++i) {
                    double v = Z(i, f);
                    if (std::isfinite(v)) col.push_back(v);
                }
                uint8_t *dstCol = binnedX.data() + (size_t)f * (size_t)n;
                if (col.size() < 2) {
                    featureNumBins[f] = 1;
                    for (int32_t i = 0; i < n; ++i) {
                        dstCol[i] = std::isfinite(Z(i, f)) ? 0 : (uint8_t)QSAR_HIST_NAN_BIN;
                    }
                    continue;
                }
                std::sort(col.begin(), col.end());

                std::vector<double> uniq;
                uniq.reserve(std::min<int32_t>((int32_t)col.size(), QSAR_HIST_MAX_VALID_BINS));
                uniq.push_back(col[0]);
                for (size_t i = 1; i < col.size(); ++i) {
                    if (col[i] - uniq.back() > 1e-12) {
                        uniq.push_back(col[i]);
                        if ((int32_t)uniq.size() > QSAR_HIST_MAX_VALID_BINS) break;
                    }
                }

                std::vector<double> edges;
                if ((int32_t)uniq.size() <= QSAR_HIST_MAX_VALID_BINS) {
                    if (uniq.size() >= 2) {
                        edges.reserve(uniq.size() - 1);
                        for (size_t k = 0; k + 1 < uniq.size(); ++k) {
                            edges.push_back(0.5 * (uniq[k] + uniq[k + 1]));
                        }
                    }
                } else {
                    const size_t cn = col.size();
                    edges.reserve(QSAR_HIST_MAX_VALID_BINS - 1);
                    for (int32_t b = 1; b < QSAR_HIST_MAX_VALID_BINS; ++b) {
                        size_t idx = ((size_t)b * cn) / (size_t)QSAR_HIST_MAX_VALID_BINS;
                        idx = std::clamp<size_t>(idx, 1, cn - 1);
                        double mid = 0.5 * (col[idx - 1] + col[idx]);
                        if (edges.empty() || mid > edges.back() + 1e-12) {
                            edges.push_back(mid);
                        }
                    }
                }

                uint8_t nBins = (uint8_t)(edges.size() + 1);
                featureNumBins[f] = nBins;
                binThresholds[f] = std::move(edges);

                const auto &thr = binThresholds[f];
                if (thr.empty()) {
                    for (int32_t i = 0; i < n; ++i) {
                        dstCol[i] = std::isfinite(Z(i, f)) ? 0 : (uint8_t)QSAR_HIST_NAN_BIN;
                    }
                } else if (thr.size() == 1) {
                    const double t0 = thr[0];
                    for (int32_t i = 0; i < n; ++i) {
                        double v = Z(i, f);
                        if (!std::isfinite(v)) dstCol[i] = (uint8_t)QSAR_HIST_NAN_BIN;
                        else dstCol[i] = (v <= t0) ? 0 : 1;
                    }
                } else {
                    for (int32_t i = 0; i < n; ++i) {
                        double v = Z(i, f);
                        if (!std::isfinite(v)) {
                            dstCol[i] = (uint8_t)QSAR_HIST_NAN_BIN;
                        } else {
                            auto it = std::lower_bound(thr.begin(), thr.end(), v);
                            dstCol[i] = (uint8_t)(it - thr.begin());
                        }
                    }
                }
            }
        });

    // Separate continuous vs binary feature indices in quantized space for Multi-View Hybrid Ensemble
    std::vector<uint32_t> contViewFeats, binViewFeats;
    for (int32_t f = 0; f < p; ++f) {
        if (featureNumBins[f] == 2) binViewFeats.push_back((uint32_t)f);
        else if (featureNumBins[f] > 2) contViewFeats.push_back((uint32_t)f);
    }
    const bool hasMultiView = (contViewFeats.size() >= 16 && binViewFeats.size() >= 64);

    // 2. Create ONE persistent Metal GPU zero-copy session (dedicated queue, safe for parallel CV!)
    const uint32_t mtry = (uint32_t)std::max<int32_t>(1, (int32_t)std::round(baseHp.colsampleByTree * (double)p));
    const bool needsObliviousPool = (cfg.boostPolicy == DRUSE_QSAR_BOOST_OBLIVIOUS || cfg.boostPolicy == DRUSE_QSAR_BOOST_ENSEMBLE);
    const uint32_t effectiveDepthLeaves = (1u << std::min(std::max(baseHp.maxDepth, 1), 8));
    const uint32_t poolSlots = (uint32_t)std::max<uint32_t>(
        needsObliviousPool ? 66u : 34u,
        (baseHp.maxLeaves > 0 ? (uint32_t)baseHp.maxLeaves + 2u : effectiveDepthLeaves + 2u)
    );
    DruseQSARMetalHistContext *metalCtx = nullptr;
    const bool tryMetal = druse_qsar_metal_available() && ((int64_t)n * (int64_t)p >= 32768);
    if (tryMetal) {
        metalCtx = druse_qsar_metal_hist_create(
            binnedX.data(), featureNumBins.data(), (uint32_t)n, (uint32_t)p,
            poolSlots, mtry
        );
    }
    est.usedMetalGPU = (metalCtx != nullptr);

    // 3. Configure bag list (Multi-View Hybrid Ensemble when both PhysChem + Fingerprints are present!)
    std::vector<XGBCoreParams> bagConfigs;
    if (cfg.boostPolicy == DRUSE_QSAR_BOOST_ENSEMBLE) {
        if (hasMultiView) {
            // Bag 0: Dedicated PhysChem View (cchem continuous descriptors only)
            XGBCoreParams b0 = baseHp;
            b0.boostPolicy = DRUSE_QSAR_BOOST_LEAFWISE;
            b0.allowedFeats = contViewFeats;
            b0.seed = cfg.randomSeed ^ 0x11111111u;

            // Bag 1: Dedicated Structural Fingerprint View (ECFP4/MACCS bits only, zero dilution!)
            XGBCoreParams b1 = baseHp;
            b1.boostPolicy = DRUSE_QSAR_BOOST_LEAFWISE;
            b1.allowedFeats = binViewFeats;
            b1.seed = cfg.randomSeed ^ 0x22222222u;

            // Bag 2: Joint CatBoost-style Oblivious Trees (PhysChem × Fingerprint interactions)
            XGBCoreParams b2 = baseHp;
            b2.boostPolicy = DRUSE_QSAR_BOOST_OBLIVIOUS;
            b2.maxDepth = std::min(baseHp.maxDepth, 6);
            b2.seed = cfg.randomSeed ^ 0x33333333u;

            bagConfigs = { b0, b1, b2 };
        } else {
            XGBCoreParams b0 = baseHp;
            b0.boostPolicy = DRUSE_QSAR_BOOST_LEAFWISE;
            b0.seed = cfg.randomSeed ^ 0x11111111u;

            XGBCoreParams b1 = baseHp;
            b1.boostPolicy = DRUSE_QSAR_BOOST_OBLIVIOUS;
            b1.maxDepth = std::min(baseHp.maxDepth, 6);
            b1.seed = cfg.randomSeed ^ 0x22222222u;

            XGBCoreParams b2 = baseHp;
            b2.boostPolicy = DRUSE_QSAR_BOOST_EXTRA_TREES;
            b2.extraTreesK = 2;
            b2.seed = cfg.randomSeed ^ 0x33333333u;

            bagConfigs = { b0, b1, b2 };
        }
    } else {
        bagConfigs.push_back(baseHp);
    }

    const int32_t esPatience = (cfg.earlyStoppingRounds == 0) ? 30 : cfg.earlyStoppingRounds;
    std::vector<uint32_t> allTrainRows(n);
    std::iota(allTrainRows.begin(), allTrainRows.end(), 0u);

    // Build ONE shared scaffold-aware internal validation split so all bags & Tanimoto are compared fairly!
    std::vector<uint32_t> sharedProbeTrain, sharedProbeVal;
    std::vector<double> sharedValTrue;
    const bool canProbe = (esPatience > 0 && n >= 80 && baseHp.maxTrees > 40);
    if (canProbe) {
        makeInternalProbeSplit(n, yVec, trainScaffolds, binary, cfg.randomSeed, sharedProbeTrain, sharedProbeVal);
        sharedValTrue.resize(sharedProbeVal.size());
        for (size_t i = 0; i < sharedProbeVal.size(); ++i) sharedValTrue[i] = yVec[sharedProbeVal[i]];
    }
    const bool hasSharedVal = (sharedProbeTrain.size() >= 20 && sharedProbeVal.size() >= 6);

    // 4. Train all GBDT bags (in parallel for final model using zero-copy cloned GPU sessions!)
    std::vector<XGBRunOutput> bagRuns(bagConfigs.size());
    std::vector<std::vector<double>> bagOOFSlots(bagConfigs.size());

    auto runOneBag = [&](size_t bIdx, DruseQSARMetalHistContext *bagCtx) {
        const XGBCoreParams &bagHp = bagConfigs[bIdx];
        if (hasSharedVal) {
            XGBRunOutput probe = runXGBoostBoostLoop(
                Z, yVec, binnedX, featureNumBins, binThresholds,
                bagCtx, sharedProbeTrain, sharedProbeVal, esPatience, bagHp
            );
            if (probe.bestValRawPreds.size() == sharedProbeVal.size()) {
                bagOOFSlots[bIdx] = probe.bestValRawPreds;
            }

            if (isCVFold && probe.bestIteration >= 15 && (size_t)probe.bestIteration <= probe.trees.size() &&
                bagHp.boostPolicy != DRUSE_QSAR_BOOST_DART) {
                probe.trees.resize((size_t)probe.bestIteration);
                bagRuns[bIdx] = std::move(probe);
            } else {
                int32_t scaledBest = (int32_t)std::round((double)std::max(15, probe.bestIteration) * 1.08);
                XGBCoreParams finalHp = bagHp;
                finalHp.maxTrees = std::clamp(scaledBest, 20, bagHp.maxTrees);
                finalHp.seed = bagHp.seed ^ 0x517CC1B7u;
                bagRuns[bIdx] = runXGBoostBoostLoop(
                    Z, yVec, binnedX, featureNumBins, binThresholds,
                    bagCtx, allTrainRows, {}, 0, finalHp
                );
            }
        } else {
            bagRuns[bIdx] = runXGBoostBoostLoop(
                Z, yVec, binnedX, featureNumBins, binThresholds,
                bagCtx, allTrainRows, {}, 0, bagHp
            );
        }
    };

    if (!isCVFold && bagConfigs.size() > 1) {
        druse::parallel_for(druse::BlockedRange<size_t>(0, bagConfigs.size()),
            [&](const druse::BlockedRange<size_t> &rg) {
                for (size_t bIdx = rg.begin(); bIdx < rg.end(); ++bIdx) {
                    DruseQSARMetalHistContext *bagCtx = nullptr;
                    bool ownsBagCtx = false;
                    if (metalCtx) {
                        if (bIdx == 0) {
                            bagCtx = metalCtx;
                        } else {
                            bagCtx = druse_qsar_metal_hist_clone_session(metalCtx, poolSlots, mtry);
                            ownsBagCtx = (bagCtx != nullptr);
                        }
                    }
                    runOneBag(bIdx, bagCtx);
                    if (ownsBagCtx && bagCtx) druse_qsar_metal_hist_destroy(bagCtx);
                }
            });
    } else {
        for (size_t bIdx = 0; bIdx < bagConfigs.size(); ++bIdx) {
            runOneBag(bIdx, metalCtx);
        }
    }

    std::vector<std::vector<double>> oofValPreds;
    oofValPreds.reserve(bagConfigs.size() + 1);
    for (size_t bIdx = 0; bIdx < bagConfigs.size(); ++bIdx) {
        if (!bagOOFSlots[bIdx].empty()) {
            oofValPreds.push_back(std::move(bagOOFSlots[bIdx]));
        }
    }

    if (metalCtx) druse_qsar_metal_hist_destroy(metalCtx);

    // 5. Optional Smooth Tanimoto Kernel Ridge Blender (for fingerprints / hybrid when n <= 3500)
    const bool wantTanimoto = (cfg.tanimotoBlend > 0) || (cfg.tanimotoBlend == 0 && origBinCols.size() >= 64);
    bool hasTanimotoCand = false;
    double bestTanAlpha = 0.5;
    FittedEstimator::TanimotoBlendModel tanModel;

    if (wantTanimoto && origBinCols.size() >= 64 && n <= 3500 && hasSharedVal && oofValPreds.size() == bagConfigs.size()) {
        const double alphas[4] = { 0.15, 0.5, 1.5, 4.0 };
        double bestTanLoss = std::numeric_limits<double>::infinity();
        std::vector<double> bestTanValPreds;
        for (double a : alphas) {
            std::vector<double> evPreds;
            auto cand = fitTanimotoKernelRidge(
                Zin, yVec, origBinCols, origBinThresh,
                sharedProbeTrain, sharedProbeVal, binary, a, &evPreds
            );
            if (!cand.dualWeights.empty() && evPreds.size() == sharedValTrue.size()) {
                double loss = 0.0;
                for (size_t i = 0; i < sharedValTrue.size(); ++i) {
                    if (binary) {
                        double prob = std::clamp(FittedEstimator::sigmoid(evPreds[i]), 1e-7, 1.0 - 1e-7);
                        loss += -(sharedValTrue[i] * std::log(prob) + (1.0 - sharedValTrue[i]) * std::log(1.0 - prob));
                    } else {
                        double d = evPreds[i] - sharedValTrue[i];
                        loss += d * d;
                    }
                }
                loss /= (double)sharedValTrue.size();
                if (loss < bestTanLoss) {
                    bestTanLoss = loss;
                    bestTanAlpha = a;
                    bestTanValPreds = std::move(evPreds);
                    if (isCVFold) tanModel = std::move(cand);
                }
            }
        }
        if (!bestTanValPreds.empty()) {
            oofValPreds.push_back(std::move(bestTanValPreds));
            hasTanimotoCand = true;
        }
    }

    // 6. Optimize OOF Simplex Blend Weights across all bags (+ optional Tanimoto) on scaffold-grouped probeVal!
    std::vector<double> blendWeights;
    if (hasSharedVal && oofValPreds.size() == bagConfigs.size() + (hasTanimotoCand ? 1 : 0) && oofValPreds.size() >= 2) {
        blendWeights = optimizeSimplexBlendWeights(oofValPreds, sharedValTrue, binary);
    } else {
        blendWeights.assign(bagConfigs.size(), 1.0 / (double)bagConfigs.size());
        if (hasTanimotoCand) blendWeights.push_back(0.0);
    }

    // Calibrate Youden classification threshold on the BLENDED unseen-scaffold probeVal predictions!
    double calibratedThreshold = 0.5;
    if (binary && hasSharedVal && oofValPreds.size() == blendWeights.size()) {
        std::vector<double> blendedProbs(sharedValTrue.size(), 0.5);
        for (size_t i = 0; i < sharedValTrue.size(); ++i) {
            double raw = 0.0;
            for (size_t m = 0; m < blendWeights.size(); ++m) raw += blendWeights[m] * oofValPreds[m][i];
            blendedProbs[i] = FittedEstimator::sigmoid(raw);
        }
        calibratedThreshold = computeYoudenThreshold(sharedValTrue, blendedProbs);
    }

    // Fit final Tanimoto support model on 100% of training rows if simplex gave it positive weight
    const double tanW = (hasTanimotoCand && blendWeights.size() > bagConfigs.size()) ? blendWeights.back() : 0.0;
    if (tanW > 0.02) {
        if (!isCVFold || tanModel.dualWeights.empty()) {
            tanModel = fitTanimotoKernelRidge(
                Zin, yVec, origBinCols, origBinThresh,
                allTrainRows, {}, binary, bestTanAlpha, nullptr
            );
        }
        if (!tanModel.dualWeights.empty()) {
            tanModel.blendWeight = tanW;
            est.tanimoto = std::move(tanModel);
        }
    }

    // If Tanimoto failed or got pruned, renormalize bag weights to sum to 1
    double bagWSum = 0.0;
    for (size_t b = 0; b < bagConfigs.size(); ++b) bagWSum += blendWeights[b];
    const double targetTreeSum = 1.0 - (est.tanimoto.active() ? est.tanimoto.blendWeight : 0.0);
    if (bagWSum > 1e-9) {
        for (size_t b = 0; b < bagConfigs.size(); ++b) blendWeights[b] *= (targetTreeSum / bagWSum);
    } else {
        for (size_t b = 0; b < bagConfigs.size(); ++b) blendWeights[b] = targetTreeSum / (double)bagConfigs.size();
    }

    // 7. Fold all bag weights directly into ONE flat tree ensemble (zero inference overhead!)
    double sumIntercept = 0.0;
    int32_t weightedTrees = 0;
    std::vector<double> effImportances(p, 0.0);

    for (size_t bIdx = 0; bIdx < bagConfigs.size(); ++bIdx) {
        const double w = blendWeights[bIdx];
        if (w <= 1e-6) continue;
        auto &run = bagRuns[bIdx];
        sumIntercept += run.baseScore * w;
        weightedTrees += (int32_t)std::round((double)run.trees.size() * w);
        for (int32_t j = 0; j < p && j < (int32_t)run.importances.size(); ++j) {
            effImportances[j] += run.importances[j] * w;
        }
        for (auto &tree : run.trees) {
            if (std::fabs(w - 1.0) > 1e-9) {
                for (auto &nd : tree.nodes) {
                    if (nd.feature < 0) {
                        nd.value *= w;
                        for (auto &lc : nd.linearCoefs) lc.second *= w;
                    }
                }
            }
            est.trees.push_back(std::move(tree));
        }
    }

    est.intercept = sumIntercept;
    est.learningRate = baseHp.learningRate;
    est.bestIteration = std::max(1, weightedTrees);
    est.decisionThreshold = calibratedThreshold;

    // Map EFB bundle importances back to original `origP` feature space
    if (est.hasEFB()) {
        est.importances.assign(origP, 0.0);
        const size_t nPass = est.efbPassthrough.size();
        for (size_t i = 0; i < nPass && i < effImportances.size(); ++i) {
            int32_t origIdx = est.efbPassthrough[i];
            if (origIdx >= 0 && origIdx < origP) est.importances[origIdx] += effImportances[i];
        }
        for (size_t b = 0; b < est.efbBundles.size(); ++b) {
            double bImp = (nPass + b < effImportances.size()) ? effImportances[nPass + b] : 0.0;
            const auto &bits = est.efbBundles[b];
            if (!bits.empty() && bImp > 0.0) {
                double share = bImp / (double)bits.size();
                for (int32_t origIdx : bits) {
                    if (origIdx >= 0 && origIdx < origP) est.importances[origIdx] += share;
                }
            }
        }
    } else {
        est.importances = std::move(effImportances);
    }

    normalizeImportances(est.importances);
    est.coefficients.assign(origP, 0.0);
    return est;
}

FittedEstimator fitEstimator(
    const Eigen::MatrixXd &Z,
    const Eigen::VectorXd &y,
    const DruseQSARConfig &cfg,
    bool isCVFold = false,
    const std::vector<std::string> *trainScaffolds = nullptr
) {
    FittedEstimator est;
    switch (cfg.modelType) {
        case DRUSE_QSAR_ELASTIC_NET:
            est = fitElasticNet(Z, y, cfg);
            break;
        case DRUSE_QSAR_PLS:
            est = fitPLS(Z, y, cfg);
            break;
        case DRUSE_QSAR_RANDOM_FOREST:
            est = fitRandomForest(Z, y, cfg);
            break;
        case DRUSE_QSAR_GBDT:
            est = fitGBDT(Z, y, cfg);
            break;
        case DRUSE_QSAR_XGBOOST_METAL:
            est = fitXGBoostHistMetal(Z, y, cfg, isCVFold, trainScaffolds);
            break;
        case DRUSE_QSAR_RIDGE:
        default:
            est = fitRidge(Z, y, cfg);
            break;
    }

    auto trainPreds = est.predictMatrix(Z);
    double sse = 0.0;
    const int32_t n = (int32_t)y.size();
    for (int32_t i = 0; i < n; ++i) {
        double d = trainPreds[i] - y[i];
        sse += d * d;
    }
    est.residualRMSE = (n > 0) ? std::sqrt(sse / (double)n) : 0.0;
    return est;
}

// ============================================================================
// MARK: - Random & Scaffold Splitting
// ============================================================================

struct SplitPlan {
    std::vector<int32_t> trainIndices;
    std::vector<int32_t> testIndices;
    int32_t numScaffolds = 0;
};

SplitPlan createTrainTestSplit(
    int32_t nSamples,
    const double *y,
    const char *const *scaffolds,
    const DruseQSARConfig &cfg
) {
    SplitPlan plan;
    const double testFrac = std::clamp(cfg.testFraction, 0.0, 0.5);
    const int32_t desiredTest = (testFrac > 0.0) ? std::max(1, (int32_t)std::round(testFrac * (double)nSamples)) : 0;

    if (cfg.splitMethod == DRUSE_QSAR_SPLIT_SCAFFOLD && scaffolds != nullptr) {
        std::unordered_map<std::string, std::vector<int32_t>> groups;
        for (int32_t i = 0; i < nSamples; ++i) {
            std::string key = (scaffolds[i] && scaffolds[i][0] != '\0') ? scaffolds[i] : ("__acyclic_" + std::to_string(i));
            groups[key].push_back(i);
        }
        plan.numScaffolds = (int32_t)groups.size();

        std::vector<std::vector<int32_t>> sortedGroups;
        sortedGroups.reserve(groups.size());
        for (auto &kv : groups) sortedGroups.push_back(std::move(kv.second));

        // Sort deterministically by front index first, then shuffle equal-size ties
        // with randomSeed so CSV activity/class ordering NEVER biases the test split!
        std::sort(sortedGroups.begin(), sortedGroups.end(),
            [](const auto &a, const auto &b) { return a.front() < b.front(); });
        std::mt19937 rng(cfg.randomSeed ^ 0x243F6A88u);
        std::shuffle(sortedGroups.begin(), sortedGroups.end(), rng);
        std::stable_sort(sortedGroups.begin(), sortedGroups.end(),
            [](const auto &a, const auto &b) { return a.size() > b.size(); });

        const int32_t trainTarget = nSamples - desiredTest;
        for (const auto &g : sortedGroups) {
            if ((int32_t)plan.trainIndices.size() + (int32_t)g.size() <= trainTarget ||
                plan.trainIndices.empty()) {
                plan.trainIndices.insert(plan.trainIndices.end(), g.begin(), g.end());
            } else {
                plan.testIndices.insert(plan.testIndices.end(), g.begin(), g.end());
            }
        }
        // Fallback if one giant scaffold took everything
        if (desiredTest > 0 && plan.testIndices.empty() && plan.trainIndices.size() > 4) {
            int32_t moveCount = std::min(desiredTest, (int32_t)plan.trainIndices.size() - 2);
            plan.testIndices.assign(plan.trainIndices.end() - moveCount, plan.trainIndices.end());
            plan.trainIndices.resize(plan.trainIndices.size() - moveCount);
        }

        // Guard for binary targets: ensure test has both classes when possible
        if (y && !plan.testIndices.empty()) {
            std::vector<double> allY(y, y + nSamples);
            if (isBinaryTarget(allY)) {
                bool testHas0 = false, testHas1 = false;
                for (int32_t idx : plan.testIndices) {
                    if (y[idx] > 0.5) testHas1 = true;
                    else testHas0 = true;
                }
                if (!testHas0 || !testHas1) {
                    // Re-partition scaffold groups by shuffling all groups (stratified scaffold balance)
                    plan.trainIndices.clear();
                    plan.testIndices.clear();
                    std::shuffle(sortedGroups.begin(), sortedGroups.end(), rng);
                    for (const auto &g : sortedGroups) {
                        if ((int32_t)plan.testIndices.size() < desiredTest) {
                            plan.testIndices.insert(plan.testIndices.end(), g.begin(), g.end());
                        } else {
                            plan.trainIndices.insert(plan.trainIndices.end(), g.begin(), g.end());
                        }
                    }
                }
            }
        }
    } else {
        std::vector<int32_t> order(nSamples);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(cfg.randomSeed);
        std::shuffle(order.begin(), order.end(), rng);
        int32_t nTest = std::min(desiredTest, std::max(0, nSamples - 2));
        plan.testIndices.assign(order.begin(), order.begin() + nTest);
        plan.trainIndices.assign(order.begin() + nTest, order.end());
    }

    std::sort(plan.trainIndices.begin(), plan.trainIndices.end());
    std::sort(plan.testIndices.begin(), plan.testIndices.end());
    return plan;
}

std::vector<std::vector<int32_t>> createCVFolds(
    const std::vector<int32_t> &trainIndices,
    const char *const *scaffolds,
    const DruseQSARConfig &cfg
) {
    const int32_t n = (int32_t)trainIndices.size();
    const int32_t k = std::min(cfg.cvFolds, n);
    std::vector<std::vector<int32_t>> folds(k);
    if (k < 2) return folds;

    if (cfg.splitMethod == DRUSE_QSAR_SPLIT_SCAFFOLD && scaffolds != nullptr) {
        std::unordered_map<std::string, std::vector<int32_t>> groups;
        for (int32_t idx : trainIndices) {
            std::string key = (scaffolds[idx] && scaffolds[idx][0] != '\0') ? scaffolds[idx] : ("__acyclic_" + std::to_string(idx));
            groups[key].push_back(idx);
        }
        std::vector<std::vector<int32_t>> sortedGroups;
        sortedGroups.reserve(groups.size());
        for (auto &kv : groups) sortedGroups.push_back(std::move(kv.second));
        std::sort(sortedGroups.begin(), sortedGroups.end(),
            [](const auto &a, const auto &b) { return a.front() < b.front(); });
        std::mt19937 rng(cfg.randomSeed ^ 0x85A308D3u);
        std::shuffle(sortedGroups.begin(), sortedGroups.end(), rng);
        std::stable_sort(sortedGroups.begin(), sortedGroups.end(),
            [](const auto &a, const auto &b) { return a.size() > b.size(); });
        // Greedy bin-packing to keep fold sizes balanced without splitting scaffolds
        for (const auto &g : sortedGroups) {
            int32_t smallest = 0;
            for (int32_t f = 1; f < k; ++f) {
                if (folds[f].size() < folds[smallest].size()) smallest = f;
            }
            folds[smallest].insert(folds[smallest].end(), g.begin(), g.end());
        }
    } else {
        std::vector<int32_t> perm = trainIndices;
        std::mt19937 rng(cfg.randomSeed ^ 0x517CC1B7u);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int32_t i = 0; i < n; ++i) {
            folds[i % k].push_back(perm[i]);
        }
    }
    return folds;
}

} // namespace

// ============================================================================
// MARK: - Opaque DruseQSARModel Definition
// ============================================================================

struct DruseQSARModel {
    Preprocessor preprocessor;
    FittedEstimator estimator;
    ApplicabilityDomain ad;
};

// ============================================================================
// MARK: - Training Entry Point
// ============================================================================

DruseQSARTrainResult* druse_qsar_train(
    const double *X,
    const double *y,
    const char *const *scaffolds,
    int32_t nSamples,
    int32_t nFeatures,
    const DruseQSARConfig *config
) {
    auto *res = new DruseQSARTrainResult();
    std::memset(res, 0, sizeof(DruseQSARTrainResult));
    res->success = false;

    if (!X || !y || !config || nSamples < 6 || nFeatures < 1) {
        std::snprintf(res->errorMessage, sizeof(res->errorMessage),
            "Need at least 6 valid molecules and 1 descriptor to train a QSAR model.");
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    DruseQSARConfig cfg = *config;

    SplitPlan split = createTrainTestSplit(nSamples, y, scaffolds, cfg);
    res->numScaffolds = split.numScaffolds;
    res->totalSamples = nSamples;

    if (split.trainIndices.size() < 4) {
        std::snprintf(res->errorMessage, sizeof(res->errorMessage),
            "Training split has fewer than 4 molecules.");
        return res;
    }

    // 1. Fit preprocessor strictly on training split
    Preprocessor prep = fitPreprocessor(X, y, nFeatures, split.trainIndices, cfg);
    if (prep.outputFeatures() == 0) {
        std::snprintf(res->errorMessage, sizeof(res->errorMessage),
            "No descriptors survived variance/missing-value filtering.");
        return res;
    }

    // 2. Transform train split and fit final model
    const bool preserveNaN = (cfg.modelType == DRUSE_QSAR_XGBOOST_METAL);
    Eigen::MatrixXd Ztrain = prep.transformRows(X, nFeatures, split.trainIndices, preserveNaN);
    Eigen::MatrixXd ZtrainAD = preserveNaN
        ? prep.transformRows(X, nFeatures, split.trainIndices, false)
        : Ztrain;
    Eigen::VectorXd yTrainVec(split.trainIndices.size());
    std::vector<double> yTrainStd(split.trainIndices.size());
    for (size_t i = 0; i < split.trainIndices.size(); ++i) {
        yTrainVec[i] = y[split.trainIndices[i]];
        yTrainStd[i] = y[split.trainIndices[i]];
    }

    std::vector<std::string> trainScaffolds;
    const std::vector<std::string> *trainScafPtr = nullptr;
    if (cfg.splitMethod == DRUSE_QSAR_SPLIT_SCAFFOLD && scaffolds != nullptr) {
        trainScaffolds.reserve(split.trainIndices.size());
        for (int32_t idx : split.trainIndices) {
            trainScaffolds.emplace_back(scaffolds[idx] ? scaffolds[idx] : "");
        }
        trainScafPtr = &trainScaffolds;
    }

    // 2-5. Fit final model + AD + held-out test AND all k-fold CV folds concurrently in ONE parallel wave!
    const bool hasCV = (cfg.cvFolds >= 2);
    auto folds = hasCV ? createCVFolds(split.trainIndices, scaffolds, cfg) : std::vector<std::vector<int32_t>>{};
    const size_t nFolds = folds.size();
    std::vector<std::vector<double>> foldPredsAll(nFolds);
    std::vector<double> foldThresholds(nFolds, 0.5);
    std::vector<uint8_t> foldValid(nFolds, 0);

    FittedEstimator finalEst;
    ApplicabilityDomain ad;
    std::vector<double> trainPreds;
    std::vector<double> testPreds;

    auto runFinalTask = [&]() {
        finalEst = fitEstimator(Ztrain, yTrainVec, cfg, /*isCVFold=*/false, trainScafPtr);
        res->usedMetalGPU = finalEst.usedMetalGPU;
        res->bestIteration = finalEst.bestIteration;
        res->classificationThreshold = finalEst.decisionThreshold;
        trainPreds = finalEst.predictMatrix(Ztrain);
        res->trainMetrics = evaluateMetrics(yTrainStd, trainPreds, finalEst.decisionThreshold);

        ad.fit(ZtrainAD, cfg.randomSeed);

        if (!split.testIndices.empty()) {
            Eigen::MatrixXd Ztest = prep.transformRows(X, nFeatures, split.testIndices, preserveNaN);
            std::vector<double> yTestStd(split.testIndices.size());
            for (size_t i = 0; i < split.testIndices.size(); ++i) {
                yTestStd[i] = y[split.testIndices[i]];
            }
            testPreds = finalEst.predictMatrix(Ztest);
            res->testMetrics = evaluateMetrics(yTestStd, testPreds, finalEst.decisionThreshold);
        } else {
            res->testMetrics = evaluateMetrics({}, {});
        }
    };

    auto runFoldTask = [&](size_t f) {
        if (folds[f].empty()) return;
        std::vector<int32_t> foldTrain;
        foldTrain.reserve(split.trainIndices.size());
        for (size_t other = 0; other < nFolds; ++other) {
            if (other == f) continue;
            foldTrain.insert(foldTrain.end(), folds[other].begin(), folds[other].end());
        }
        if (foldTrain.size() < 3) return;

        Preprocessor foldPrep = fitPreprocessor(X, y, nFeatures, foldTrain, cfg);
        if (foldPrep.outputFeatures() == 0) return;

        Eigen::MatrixXd Zft = foldPrep.transformRows(X, nFeatures, foldTrain, preserveNaN);
        Eigen::VectorXd yft(foldTrain.size());
        for (size_t i = 0; i < foldTrain.size(); ++i) yft[i] = y[foldTrain[i]];

        std::vector<std::string> foldScaffolds;
        const std::vector<std::string> *foldScafPtr = nullptr;
        if (cfg.splitMethod == DRUSE_QSAR_SPLIT_SCAFFOLD && scaffolds != nullptr) {
            foldScaffolds.reserve(foldTrain.size());
            for (int32_t idx : foldTrain) {
                foldScaffolds.emplace_back(scaffolds[idx] ? scaffolds[idx] : "");
            }
            foldScafPtr = &foldScaffolds;
        }

        FittedEstimator foldEst = fitEstimator(Zft, yft, cfg, /*isCVFold=*/true, foldScafPtr);
        foldThresholds[f] = foldEst.decisionThreshold;
        Eigen::MatrixXd Zfv = foldPrep.transformRows(X, nFeatures, folds[f], preserveNaN);
        foldPredsAll[f] = foldEst.predictMatrix(Zfv);
        foldValid[f] = 1;
    };

    if (hasCV && nFolds > 0) {
        // Task 0 = final model (+ its parallel 3 bags), Tasks 1..nFolds = CV folds
        druse::parallel_for(druse::BlockedRange<size_t>(0, 1 + nFolds),
            [&](const druse::BlockedRange<size_t> &rg) {
                for (size_t task = rg.begin(); task < rg.end(); ++task) {
                    if (task == 0) {
                        runFinalTask();
                    } else {
                        runFoldTask(task - 1);
                    }
                }
            });
    } else {
        runFinalTask();
    }

    std::vector<double> cvPredAll(nSamples, std::numeric_limits<double>::quiet_NaN());
    if (hasCV && nFolds > 0) {
        std::vector<double> oofTrue;
        std::vector<double> oofPred;
        oofTrue.reserve(split.trainIndices.size());
        oofPred.reserve(split.trainIndices.size());
        double foldThreshSum = 0.0;
        int32_t foldThreshCount = 0;
        for (size_t f = 0; f < nFolds; ++f) {
            if (!foldValid[f]) continue;
            foldThreshSum += foldThresholds[f];
            ++foldThreshCount;
            for (size_t i = 0; i < folds[f].size() && i < foldPredsAll[f].size(); ++i) {
                int32_t sampleIdx = folds[f][i];
                cvPredAll[sampleIdx] = foldPredsAll[f][i];
                oofTrue.push_back(y[sampleIdx]);
                oofPred.push_back(foldPredsAll[f][i]);
            }
        }
        double cvThresh = (foldThreshCount > 0) ? (foldThreshSum / (double)foldThreshCount) : 0.5;
        res->cvMetrics = evaluateMetrics(oofTrue, oofPred, cvThresh);
    } else {
        res->cvMetrics = evaluateMetrics({}, {});
    }

    // 6. Populate output arrays
    const int32_t p = prep.outputFeatures();
    res->numSelectedFeatures = p;
    res->selectedFeatureIndices = new int32_t[p];
    res->featureImportances = new double[p];
    res->featureCoefficients = new double[p];
    for (int32_t j = 0; j < p; ++j) {
        res->selectedFeatureIndices[j] = prep.selectedIndices[j];
        res->featureImportances[j] = j < (int32_t)finalEst.importances.size() ? finalEst.importances[j] : 0.0;
        res->featureCoefficients[j] = j < (int32_t)finalEst.coefficients.size() ? finalEst.coefficients[j] : 0.0;
    }

    res->splitAssignment = new int32_t[nSamples];
    res->cvPredictions = new double[nSamples];
    res->fullPredictions = new double[nSamples];
    res->applicabilityDistance = new double[nSamples];
    std::fill(res->splitAssignment, res->splitAssignment + nSamples, 0);
    std::copy(cvPredAll.begin(), cvPredAll.end(), res->cvPredictions);
    std::fill(res->fullPredictions, res->fullPredictions + nSamples, std::numeric_limits<double>::quiet_NaN());

    std::vector<double> zRow(p);
    for (size_t i = 0; i < split.trainIndices.size(); ++i) {
        int32_t idx = split.trainIndices[i];
        res->splitAssignment[idx] = 0;
        res->fullPredictions[idx] = trainPreds[i];
        for (int32_t j = 0; j < p; ++j) zRow[j] = ZtrainAD(i, j);
        res->applicabilityDistance[idx] = ad.distance(zRow.data(), true);
    }
    for (size_t i = 0; i < split.testIndices.size(); ++i) {
        int32_t idx = split.testIndices[i];
        res->splitAssignment[idx] = 1;
        res->fullPredictions[idx] = testPreds[i];
        prep.transformRow(X + (size_t)idx * (size_t)nFeatures, nFeatures, zRow.data(), false);
        res->applicabilityDistance[idx] = ad.distance(zRow.data(), false);
    }
    res->applicabilityThreshold = ad.threshold;

    auto *model = new DruseQSARModel();
    model->preprocessor = std::move(prep);
    model->estimator = std::move(finalEst);
    model->ad = std::move(ad);
    res->model = model;

    auto t1 = std::chrono::steady_clock::now();
    res->trainingTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res->success = true;
    return res;
}

void druse_qsar_free_train_result(DruseQSARTrainResult *result) {
    if (!result) return;
    delete[] result->selectedFeatureIndices;
    delete[] result->featureImportances;
    delete[] result->featureCoefficients;
    delete[] result->splitAssignment;
    delete[] result->cvPredictions;
    delete[] result->fullPredictions;
    delete[] result->applicabilityDistance;
    delete result;
}

void druse_qsar_free_model(DruseQSARModel *model) {
    delete model;
}

// ============================================================================
// MARK: - Inference
// ============================================================================

bool druse_qsar_predict(
    const DruseQSARModel *model,
    const double *X,
    int32_t nSamples,
    int32_t nFeatures,
    double *outPredictions,
    double *outUncertainties,
    double *outApplicabilityDist,
    uint8_t *outInDomain
) {
    if (!model || !X || nSamples <= 0 || nFeatures <= 0 || !outPredictions) return false;
    const int32_t p = model->preprocessor.outputFeatures();
    if (p <= 0) return false;

    const bool preserveNaN = (model->estimator.modelType == DRUSE_QSAR_XGBOOST_METAL);
    auto evalRange = [&](int32_t start, int32_t end) {
        std::vector<double> zRow(p);
        std::vector<double> zRowAD(p);
        for (int32_t i = start; i < end; ++i) {
            const double *rawRow = X + (size_t)i * (size_t)nFeatures;
            model->preprocessor.transformRow(rawRow, nFeatures, zRow.data(), preserveNaN);
            double pred = 0.0, unc = 0.0;
            model->estimator.predictRow(zRow.data(), p, pred, unc);
            outPredictions[i] = pred;

            const double *adRow = zRow.data();
            if (preserveNaN) {
                model->preprocessor.transformRow(rawRow, nFeatures, zRowAD.data(), false);
                adRow = zRowAD.data();
            }
            double dist = model->ad.distance(adRow, false);
            if (outApplicabilityDist) outApplicabilityDist[i] = dist;
            if (outInDomain) outInDomain[i] = (dist <= model->ad.threshold) ? 1 : 0;
            if (outUncertainties) {
                if (model->estimator.modelType == DRUSE_QSAR_RANDOM_FOREST) {
                    outUncertainties[i] = unc;
                } else {
                    double scale = model->ad.threshold > 1e-6 ? std::max(1.0, dist / model->ad.threshold) : 1.0;
                    outUncertainties[i] = unc * scale;
                }
            }
        }
    };

    if (nSamples >= 64) {
        druse::parallel_for(druse::BlockedRange<int32_t>(0, nSamples),
            [&](const druse::BlockedRange<int32_t> &rg) { evalRange(rg.begin(), rg.end()); });
    } else {
        evalRange(0, nSamples);
    }
    return true;
}

int32_t druse_qsar_model_input_feature_count(const DruseQSARModel *model) {
    return model ? model->preprocessor.inputFeatures : 0;
}

int32_t druse_qsar_model_required_feature_count(const DruseQSARModel *model) {
    return model ? model->preprocessor.outputFeatures() : 0;
}

int32_t druse_qsar_model_get_required_features(
    const DruseQSARModel *model,
    int32_t *outIndices,
    int32_t maxCount
) {
    if (!model || !outIndices || maxCount <= 0) return 0;
    const int32_t p = model->preprocessor.outputFeatures();
    const int32_t n = std::min(p, maxCount);
    for (int32_t j = 0; j < n; ++j) {
        outIndices[j] = model->preprocessor.selectedIndices[(size_t)j];
    }
    return n;
}

bool druse_qsar_predict_selected(
    const DruseQSARModel *model,
    const double *Xselected,
    int32_t nSamples,
    int32_t nSelectedFeatures,
    double *outPredictions,
    double *outUncertainties,
    double *outApplicabilityDist,
    uint8_t *outInDomain
) {
    if (!model || !Xselected || nSamples <= 0 || !outPredictions) return false;
    const int32_t p = model->preprocessor.outputFeatures();
    if (p <= 0 || nSelectedFeatures != p) return false;

    const bool preserveNaN = (model->estimator.modelType == DRUSE_QSAR_XGBOOST_METAL);
    auto evalRange = [&](int32_t start, int32_t end) {
        std::vector<double> zRow(p);
        std::vector<double> zRowAD(p);
        for (int32_t i = start; i < end; ++i) {
            const double *selRow = Xselected + (size_t)i * (size_t)p;
            model->preprocessor.transformSelectedRow(selRow, p, zRow.data(), preserveNaN);
            double pred = 0.0, unc = 0.0;
            model->estimator.predictRow(zRow.data(), p, pred, unc);
            outPredictions[i] = pred;

            const double *adRow = zRow.data();
            if (preserveNaN) {
                model->preprocessor.transformSelectedRow(selRow, p, zRowAD.data(), false);
                adRow = zRowAD.data();
            }
            double dist = model->ad.distance(adRow, false);
            if (outApplicabilityDist) outApplicabilityDist[i] = dist;
            if (outInDomain) outInDomain[i] = (dist <= model->ad.threshold) ? 1 : 0;
            if (outUncertainties) {
                if (model->estimator.modelType == DRUSE_QSAR_RANDOM_FOREST) {
                    outUncertainties[i] = unc;
                } else {
                    double scale = model->ad.threshold > 1e-6 ? std::max(1.0, dist / model->ad.threshold) : 1.0;
                    outUncertainties[i] = unc * scale;
                }
            }
        }
    };

    if (nSamples >= 64) {
        druse::parallel_for(druse::BlockedRange<int32_t>(0, nSamples),
            [&](const druse::BlockedRange<int32_t> &rg) { evalRange(rg.begin(), rg.end()); });
    } else {
        evalRange(0, nSamples);
    }
    return true;
}

// ============================================================================
// MARK: - Self-Contained JSON Serialization / Deserialization
// ============================================================================

namespace {

void writeDoubleArray(std::ostringstream &os, const std::vector<double> &v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        if (std::isfinite(v[i])) os << v[i];
        else os << "0";
    }
    os << "]";
}

void writeIntArray(std::ostringstream &os, const std::vector<int32_t> &v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
}

struct MiniJson {
    const char *p;

    void skipWS() {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    }

    bool consume(char c) {
        skipWS();
        if (*p == c) { ++p; return true; }
        return false;
    }

    bool parseString(std::string &out) {
        skipWS();
        if (*p != '"') return false;
        ++p;
        out.clear();
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                ++p;
                out.push_back(*p++);
            } else {
                out.push_back(*p++);
            }
        }
        if (*p != '"') return false;
        ++p;
        return true;
    }

    bool parseDouble(double &out) {
        skipWS();
        char *end = nullptr;
        out = std::strtod(p, &end);
        if (end == p) return false;
        p = end;
        return true;
    }

    bool parseInt(int32_t &out) {
        double d = 0.0;
        if (!parseDouble(d)) return false;
        out = (int32_t)std::llround(d);
        return true;
    }

    bool parseIntArray(std::vector<int32_t> &out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            int32_t v = 0;
            if (!parseInt(v)) return false;
            out.push_back(v);
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parseDoubleArray(std::vector<double> &out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            double v = 0.0;
            if (!parseDouble(v)) return false;
            out.push_back(v);
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parseTrees(std::vector<CARTTree> &trees) {
        trees.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            CARTTree tree;
            if (!consume('[')) return false;
            if (!consume(']')) {
                while (true) {
                    if (!consume('[')) return false;
                    TreeNode node;
                    if (!parseInt(node.feature) || !consume(',') ||
                        !parseDouble(node.threshold) || !consume(',') ||
                        !parseInt(node.left) || !consume(',') ||
                        !parseInt(node.right) || !consume(',') ||
                        !parseDouble(node.value)) {
                        return false;
                    }
                    if (consume(',')) {
                        int32_t dl = 1;
                        if (!parseInt(dl)) return false;
                        node.defaultLeft = (dl != 0);
                    } else {
                        node.defaultLeft = true;
                    }
                    if (!consume(']')) return false;
                    tree.nodes.push_back(node);
                    if (consume(']')) break;
                    if (!consume(',')) return false;
                }
            }
            trees.push_back(std::move(tree));
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parseIntMatrix(std::vector<std::vector<int32_t>> &out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            std::vector<int32_t> row;
            if (!parseIntArray(row)) return false;
            out.push_back(std::move(row));
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parseDoubleMatrix(std::vector<std::vector<double>> &out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            std::vector<double> row;
            if (!parseDoubleArray(row)) return false;
            out.push_back(std::move(row));
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parseLinearLeaves(std::vector<CARTTree> &trees) {
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (true) {
            std::vector<double> entry;
            if (!parseDoubleArray(entry)) return false;
            if (entry.size() >= 4) {
                int32_t tIdx = (int32_t)std::llround(entry[0]);
                int32_t nIdx = (int32_t)std::llround(entry[1]);
                if (tIdx >= 0 && tIdx < (int32_t)trees.size() &&
                    nIdx >= 0 && nIdx < (int32_t)trees[tIdx].nodes.size()) {
                    auto &lc = trees[tIdx].nodes[nIdx].linearCoefs;
                    lc.clear();
                    for (size_t k = 2; k + 1 < entry.size(); k += 2) {
                        lc.emplace_back((int32_t)std::llround(entry[k]), entry[k + 1]);
                    }
                }
            }
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool skipValue() {
        skipWS();
        if (*p == '"') { std::string s; return parseString(s); }
        if (*p == '[') {
            ++p;
            if (consume(']')) return true;
            while (true) {
                if (!skipValue()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (*p == '{') {
            ++p;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parseString(k) || !consume(':') || !skipValue()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (std::strncmp(p, "true", 4) == 0) { p += 4; return true; }
        if (std::strncmp(p, "false", 5) == 0) { p += 5; return true; }
        if (std::strncmp(p, "null", 4) == 0) { p += 4; return true; }
        double d = 0.0;
        return parseDouble(d);
    }
};

} // namespace

char* druse_qsar_model_serialize(const DruseQSARModel *model) {
    if (!model) return nullptr;
    std::ostringstream os;
    os.precision(10);
    os << "{\"version\":1"
       << ",\"modelType\":" << model->estimator.modelType
       << ",\"inputFeatures\":" << model->preprocessor.inputFeatures
       << ",\"selectedIndices\":";
    writeIntArray(os, model->preprocessor.selectedIndices);
    os << ",\"means\":";
    writeDoubleArray(os, model->preprocessor.means);
    os << ",\"stds\":";
    writeDoubleArray(os, model->preprocessor.stds);
    os << ",\"intercept\":" << model->estimator.intercept
       << ",\"learningRate\":" << model->estimator.learningRate
       << ",\"residualRMSE\":" << model->estimator.residualRMSE
       << ",\"isLogistic\":" << (model->estimator.isLogistic ? 1 : 0)
       << ",\"decisionThreshold\":" << model->estimator.decisionThreshold
       << ",\"weights\":";
    writeDoubleArray(os, model->estimator.weights);
    os << ",\"importances\":";
    writeDoubleArray(os, model->estimator.importances);
    os << ",\"coefficients\":";
    writeDoubleArray(os, model->estimator.coefficients);
    os << ",\"adK\":" << model->ad.k
       << ",\"adFeatures\":" << model->ad.nFeatures
       << ",\"adNRef\":" << model->ad.nRef
       << ",\"adThreshold\":" << model->ad.threshold
       << ",\"adRef\":";
    writeDoubleArray(os, model->ad.refData);
    os << ",\"trees\":[";
    for (size_t t = 0; t < model->estimator.trees.size(); ++t) {
        if (t) os << ",";
        os << "[";
        const auto &nodes = model->estimator.trees[t].nodes;
        for (size_t n = 0; n < nodes.size(); ++n) {
            if (n) os << ",";
            os << "[" << nodes[n].feature << "," << nodes[n].threshold << ","
               << nodes[n].left << "," << nodes[n].right << "," << nodes[n].value << ","
               << (nodes[n].defaultLeft ? 1 : 0) << "]";
        }
        os << "]";
    }
    os << "]";

    // Optional LightGBM Linear Leaves (emitted only when present)
    bool hasAnyLinear = false;
    for (const auto &tr : model->estimator.trees) {
        for (const auto &nd : tr.nodes) {
            if (!nd.linearCoefs.empty()) { hasAnyLinear = true; break; }
        }
        if (hasAnyLinear) break;
    }
    if (hasAnyLinear) {
        os << ",\"linearLeaves\":[";
        bool first = true;
        for (size_t t = 0; t < model->estimator.trees.size(); ++t) {
            const auto &nodes = model->estimator.trees[t].nodes;
            for (size_t n = 0; n < nodes.size(); ++n) {
                if (nodes[n].linearCoefs.empty()) continue;
                if (!first) os << ",";
                first = false;
                os << "[" << t << "," << n;
                for (const auto &lc : nodes[n].linearCoefs) {
                    os << "," << lc.first << "," << lc.second;
                }
                os << "]";
            }
        }
        os << "]";
    }

    // Optional LightGBM Exclusive Feature Bundling projection (emitted only when present)
    if (model->estimator.hasEFB()) {
        os << ",\"efbPassthrough\":";
        writeIntArray(os, model->estimator.efbPassthrough);
        os << ",\"efbBundles\":[";
        for (size_t b = 0; b < model->estimator.efbBundles.size(); ++b) {
            if (b) os << ",";
            writeIntArray(os, model->estimator.efbBundles[b]);
        }
        os << "],\"efbBitThresh\":[";
        for (size_t b = 0; b < model->estimator.efbBitThresh.size(); ++b) {
            if (b) os << ",";
            writeDoubleArray(os, model->estimator.efbBitThresh[b]);
        }
        os << "]";
    }

    // Optional Smooth Tanimoto Kernel Ridge Blender (emitted only when active)
    if (model->estimator.tanimoto.active()) {
        const auto &tm = model->estimator.tanimoto;
        os << ",\"tanWeight\":" << tm.blendWeight
           << ",\"tanIntercept\":" << tm.intercept
           << ",\"tanLogistic\":" << (tm.isLogistic ? 1 : 0)
           << ",\"tanCols\":";
        writeIntArray(os, tm.binCols);
        os << ",\"tanThresh\":";
        writeDoubleArray(os, tm.binThresh);
        os << ",\"tanDual\":";
        writeDoubleArray(os, tm.dualWeights);
        os << ",\"tanOff\":";
        writeIntArray(os, tm.supportBitOffsets);
        os << ",\"tanBits\":";
        writeIntArray(os, tm.supportOnBits);
    }
    os << "}";

    std::string s = os.str();
    char *out = (char *)std::malloc(s.size() + 1);
    if (!out) return nullptr;
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

DruseQSARModel* druse_qsar_model_deserialize(
    const char *json,
    char *errBuf,
    int32_t errBufSize
) {
    auto fail = [&](const char *msg) -> DruseQSARModel* {
        if (errBuf && errBufSize > 0) std::snprintf(errBuf, (size_t)errBufSize, "%s", msg);
        return nullptr;
    };
    if (!json || !json[0]) return fail("Empty JSON payload.");

    auto model = std::make_unique<DruseQSARModel>();
    MiniJson parser{ json };
    if (!parser.consume('{')) return fail("Expected JSON object.");

    if (!parser.consume('}')) {
        while (true) {
            std::string key;
            if (!parser.parseString(key) || !parser.consume(':')) {
                return fail("Malformed JSON key/value pair.");
            }
            bool ok = true;
            if (key == "modelType") ok = parser.parseInt(model->estimator.modelType);
            else if (key == "inputFeatures") ok = parser.parseInt(model->preprocessor.inputFeatures);
            else if (key == "selectedIndices") ok = parser.parseIntArray(model->preprocessor.selectedIndices);
            else if (key == "means") ok = parser.parseDoubleArray(model->preprocessor.means);
            else if (key == "stds") ok = parser.parseDoubleArray(model->preprocessor.stds);
            else if (key == "intercept") ok = parser.parseDouble(model->estimator.intercept);
            else if (key == "learningRate") ok = parser.parseDouble(model->estimator.learningRate);
            else if (key == "residualRMSE") ok = parser.parseDouble(model->estimator.residualRMSE);
            else if (key == "isLogistic") { int32_t b = 0; ok = parser.parseInt(b); model->estimator.isLogistic = (b != 0); }
            else if (key == "decisionThreshold") ok = parser.parseDouble(model->estimator.decisionThreshold);
            else if (key == "weights") ok = parser.parseDoubleArray(model->estimator.weights);
            else if (key == "importances") ok = parser.parseDoubleArray(model->estimator.importances);
            else if (key == "coefficients") ok = parser.parseDoubleArray(model->estimator.coefficients);
            else if (key == "adK") ok = parser.parseInt(model->ad.k);
            else if (key == "adFeatures") ok = parser.parseInt(model->ad.nFeatures);
            else if (key == "adNRef") ok = parser.parseInt(model->ad.nRef);
            else if (key == "adThreshold") ok = parser.parseDouble(model->ad.threshold);
            else if (key == "adRef") ok = parser.parseDoubleArray(model->ad.refData);
            else if (key == "trees") ok = parser.parseTrees(model->estimator.trees);
            else if (key == "linearLeaves") ok = parser.parseLinearLeaves(model->estimator.trees);
            else if (key == "efbPassthrough") ok = parser.parseIntArray(model->estimator.efbPassthrough);
            else if (key == "efbBundles") ok = parser.parseIntMatrix(model->estimator.efbBundles);
            else if (key == "efbBitThresh") ok = parser.parseDoubleMatrix(model->estimator.efbBitThresh);
            else if (key == "tanWeight") ok = parser.parseDouble(model->estimator.tanimoto.blendWeight);
            else if (key == "tanIntercept") ok = parser.parseDouble(model->estimator.tanimoto.intercept);
            else if (key == "tanLogistic") { int32_t b = 0; ok = parser.parseInt(b); model->estimator.tanimoto.isLogistic = (b != 0); }
            else if (key == "tanCols") ok = parser.parseIntArray(model->estimator.tanimoto.binCols);
            else if (key == "tanThresh") ok = parser.parseDoubleArray(model->estimator.tanimoto.binThresh);
            else if (key == "tanDual") ok = parser.parseDoubleArray(model->estimator.tanimoto.dualWeights);
            else if (key == "tanOff") ok = parser.parseIntArray(model->estimator.tanimoto.supportBitOffsets);
            else if (key == "tanBits") ok = parser.parseIntArray(model->estimator.tanimoto.supportOnBits);
            else ok = parser.skipValue();

            if (!ok) return fail("Failed to parse field in QSAR model JSON.");
            if (parser.consume('}')) break;
            if (!parser.consume(',')) return fail("Expected ',' or '}' in QSAR model JSON.");
        }
    }

    if (model->preprocessor.selectedIndices.empty() ||
        model->preprocessor.means.size() != model->preprocessor.selectedIndices.size() ||
        model->preprocessor.stds.size() != model->preprocessor.selectedIndices.size()) {
        return fail("Invalid scaler dimensions in QSAR model JSON.");
    }
    const int32_t nSel = (int32_t)model->preprocessor.selectedIndices.size();
    const int32_t nTreeFeats = model->estimator.efbBundles.empty()
        ? nSel
        : (int32_t)(model->estimator.efbPassthrough.size() + model->estimator.efbBundles.size());
    for (const auto &tree : model->estimator.trees) {
        const int32_t nNodes = (int32_t)tree.nodes.size();
        for (int32_t ni = 0; ni < nNodes; ++ni) {
            const auto &nd = tree.nodes[ni];
            if (nd.feature >= 0) {
                if (nd.feature >= nTreeFeats) {
                    return fail("Out-of-range tree split feature index in QSAR model JSON.");
                }
                if (nd.left <= ni || nd.left >= nNodes || nd.right <= ni || nd.right >= nNodes) {
                    return fail("Invalid or cyclic tree child index in QSAR model JSON.");
                }
            }
            for (const auto &lc : nd.linearCoefs) {
                if (lc.first < 0 || lc.first >= nTreeFeats) {
                    return fail("Out-of-range linear leaf feature index in QSAR model JSON.");
                }
            }
        }
    }
    if (model->ad.nRef < 0 || model->ad.nFeatures < 0 ||
        (size_t)model->ad.nRef * (size_t)model->ad.nFeatures != model->ad.refData.size()) {
        return fail("Invalid applicability domain reference matrix size in QSAR model JSON.");
    }
    model->estimator.tanimoto.buildPackedCache();
    return model.release();
}

void druse_qsar_free_string(char *str) {
    std::free(str);
}
