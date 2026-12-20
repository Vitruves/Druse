// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#ifndef DRUSE_QSAR_H
#define DRUSE_QSAR_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// MARK: - cchem Descriptor Catalog & Batch Computation
// ============================================================================

typedef struct {
    int32_t index;
    char name[64];
    char category[32];
    char description[128];
    bool isInteger;
} DruseQSARDescriptorInfo;

/// Total number of registered cchem descriptors (3,824).
int32_t druse_qsar_descriptor_count(void);

/// Populate up to `maxCount` descriptor metadata entries. Returns count written.
int32_t druse_qsar_get_descriptor_catalog(
    DruseQSARDescriptorInfo *outInfos,
    int32_t maxCount
);

/// Canonicalize (and optionally sanitize: unsalt + neutralize + aromatize + normalize) a SMILES string.
bool druse_qsar_canonicalize_smiles(
    const char *smiles,
    bool sanitize,
    char *outBuf,
    int32_t outBufSize
);

/// Compute the canonical Murcko scaffold SMILES for a molecule.
bool druse_qsar_murcko_scaffold(
    const char *smiles,
    char *outBuf,
    int32_t outBufSize
);

/// Compute selected cchem descriptors for a batch of SMILES strings in parallel.
/// - `descriptorIndices`: array of length `descriptorCount`, or NULL to compute all descriptors.
/// - `outMatrix`: row-major double matrix of size `moleculeCount * descriptorCount`.
/// - `outValidMask`: array of length `moleculeCount` (1 = valid, 0 = failed to parse).
bool druse_qsar_compute_descriptors_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    const int32_t *descriptorIndices,
    int32_t descriptorCount,
    bool sanitize,
    double *outMatrix,
    uint8_t *outValidMask
);

/// Compute RDKit structural fingerprints (Morgan ECFP + optional MACCS 166 keys) in parallel.
/// - `morganRadius`: 2 for ECFP4, 3 for ECFP6, 0 to skip Morgan bits.
/// - `morganBits`: typically 1024 or 2048 (ignored if morganRadius <= 0).
/// - `includeMACCS`: appends 166 MACCS structural keys.
/// - `outMatrix`: row-major double matrix of size `moleculeCount * totalBits`.
bool druse_qsar_compute_fingerprints_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    int32_t morganRadius,
    int32_t morganBits,
    bool includeMACCS,
    double *outMatrix,
    uint8_t *outValidMask
);

/// Compute native pure-C continuous fingerprints (WaveFP + Bit-Parallel 2D Autocorrelations) in parallel.
/// - `waveRadius`: 2 or 3 for WaveFP (Kuramoto Characteristic-Wave Oscillator), < 0 (or waveChannels <= 0) to skip.
/// - `waveChannels`: 64 or 128 (produces `(waveRadius + 1) * 2 * waveChannels` features).
/// - `includeAutocorr2D`: appends 310 bit-parallel 2D property autocorrelation features (ATS/ATSC/MATS/GATS).
/// - `outMatrix`: row-major double matrix of size `moleculeCount * totalFeatures`.
bool druse_qsar_compute_cchem_wave_autocorr_batch(
    const char *const *smilesList,
    int32_t moleculeCount,
    int32_t waveRadius,
    int32_t waveChannels,
    bool includeAutocorr2D,
    bool sanitize,
    double *outMatrix,
    uint8_t *outValidMask
);

/// Compute native pure-C folded circular binary fingerprints (Pharmacophore FCFP + Circular ECFP) in parallel.
/// - `pharmRadius` / `pharmBits`: pharmacophore-role circular FP (e.g. radius=2, bits=1024 for FCFP4); radius < 0 or bits <= 0 to skip.
/// - `circRadius` / `circBits`: atom-invariant circular FP (e.g. radius=2, bits=2048 for pure-C ECFP4); radius < 0 or bits <= 0 to skip.
/// - `outMatrix`: row-major double matrix of size `moleculeCount * (pharmBits + circBits)`.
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
);

/// Compute any combination of native pure-C cchem feature blocks (selected descriptors,
/// WaveFP, Autocorr2D, Pharmacophore FCFP, Circular ECFP) in a SINGLE SMILES parse /
/// sanitize / canonicalize pass per molecule.
/// Any output buffer may be NULL (or its corresponding count/bits <= 0) to skip that block.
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
);

/// Returns true if the native Metal GPU Histogram XGBoost kernel is available.
bool druse_qsar_metal_available(void);

// ============================================================================
// MARK: - QSAR Modeling Engine
// ============================================================================

typedef enum {
    DRUSE_QSAR_RIDGE = 0,
    DRUSE_QSAR_ELASTIC_NET = 1,
    DRUSE_QSAR_PLS = 2,
    DRUSE_QSAR_RANDOM_FOREST = 3,
    DRUSE_QSAR_GBDT = 4,
    DRUSE_QSAR_XGBOOST_METAL = 5
} DruseQSARModelType;

typedef enum {
    DRUSE_QSAR_SPLIT_RANDOM = 0,
    DRUSE_QSAR_SPLIT_SCAFFOLD = 1
} DruseQSARSplitMethod;

typedef enum {
    DRUSE_QSAR_BOOST_LEAFWISE = 0,    // XGBoost / LightGBM Leaf-wise
    DRUSE_QSAR_BOOST_OBLIVIOUS = 1,   // CatBoost Symmetric Oblivious Trees
    DRUSE_QSAR_BOOST_EXTRA_TREES = 2, // LightGBM Extra-Trees (randomized splits)
    DRUSE_QSAR_BOOST_DART = 3,        // LightGBM DART (dropout boosting)
    DRUSE_QSAR_BOOST_ENSEMBLE = 4     // Hybrid 3x GPU Ensemble (Leaf-wise + Oblivious + Extra-Trees)
} DruseQSARBoostPolicy;

typedef struct {
    int32_t modelType;           // DruseQSARModelType
    int32_t splitMethod;         // DruseQSARSplitMethod
    double testFraction;         // e.g. 0.20 (0.0 disables hold-out test split)
    int32_t cvFolds;             // e.g. 5 (0 disables cross-validation)
    uint32_t randomSeed;         // deterministic RNG seed

    // Feature preprocessing (always fit strictly on training fold)
    double varianceThreshold;    // drop features with variance <= threshold (default 1e-8)
    double maxCorrelation;       // drop redundant collinear features if < 1.0 (e.g. 0.98)
    int32_t maxFeatures;         // 0 = keep all; >0 = keep top-K by |r(x, y)| inside fold

    // Linear / PLS hyperparameters
    double alpha;                // Ridge / ElasticNet penalty
    double l1Ratio;              // ElasticNet L1 fraction in [0, 1]
    int32_t plsComponents;       // PLS latent components

    // Tree ensemble hyperparameters (RF / GBDT / XGBoost Metal)
    int32_t numTrees;
    int32_t maxDepth;
    int32_t minSamplesLeaf;
    double learningRate;         // GBDT/XGB shrinkage
    double subsample;            // GBDT/XGB row subsample fraction in (0, 1]
    double colsample;            // feature subsample fraction per tree in (0, 1]
    double regLambda;            // GBDT/XGB leaf L2 regularization
    double regAlpha;             // XGBoost Metal leaf L1 regularization
    double minSplitGain;         // XGBoost Metal minimum split gain (gamma)

    // Advanced XGBoost Metal options (0 = auto defaults)
    double colsampleByNode;      // per-node feature subsample fraction in (0, 1] (0 => 0.75)
    int32_t maxLeaves;           // best-first lossguide leaf cap (0 => 31; <0 => depthwise)
    int32_t earlyStoppingRounds; // internal val early stopping patience (0 => 30; <0 => disabled)
    int32_t lossType;            // 0 = Auto (MSE / LogLoss), 1 = Pseudo-Huber robust regression
    double huberDelta;           // Pseudo-Huber delta scale (0 => auto 1.25 * std(y))
    double scalePosWeight;       // Binary class weight (0 => auto balanced, 1.0 => unweighted)

    // LightGBM / CatBoost v3 options (0 = defaults)
    int32_t boostPolicy;         // DruseQSARBoostPolicy (default 0 = Leaf-wise, 4 = 3x Ensemble)
    bool linearLeaves;           // LightGBM Linear Trees (local Ridge on path features)
    int32_t gossMode;            // 0 = Auto (>= 4000 mols), 1 = On, -1 = Off
    int32_t efbMode;             // 0 = Auto (>= 4000 mols & >= 256 bits), 1 = On, -1 = Off
    double dartDropRate;         // DART tree dropout fraction (0 => 0.08)

    // v4 Regularization, Annealing & Kernel Blending (0 = defaults)
    double pathSmooth;           // LightGBM leaf path smoothing toward parent (0 => 5.0; <0 => off)
    int32_t cosineLR;            // 0 = Auto (On), 1 = On, -1 = Off
    int32_t tanimotoBlend;       // 0 = Auto (On when >= 64 binary bits), 1 = On, -1 = Off
} DruseQSARConfig;

typedef struct {
    double r2;
    double rmse;
    double mae;
    double pearsonR;
    double spearmanRho;
    double rocAuc;               // finite when y is binary {0, 1}, else NaN
    double balancedAccuracy;     // finite when y is binary {0, 1}, else NaN
    int32_t sampleCount;
} DruseQSARMetrics;

typedef struct DruseQSARModel DruseQSARModel;

typedef struct {
    bool success;
    char errorMessage[512];

    DruseQSARModel *model;       // owned separately; free with druse_qsar_free_model()

    DruseQSARMetrics trainMetrics;
    DruseQSARMetrics cvMetrics;
    DruseQSARMetrics testMetrics;

    int32_t numSelectedFeatures;
    int32_t *selectedFeatureIndices; // indices into input X columns (length numSelectedFeatures)
    double *featureImportances;      // non-negative normalized importances (sum to 1)
    double *featureCoefficients;     // signed coefficients for Ridge/ElasticNet/PLS, 0 for trees

    int32_t totalSamples;
    int32_t *splitAssignment;        // 0 = train, 1 = test (length totalSamples)
    double *cvPredictions;           // out-of-fold CV predictions for train, NaN for test
    double *fullPredictions;         // train fit for train rows, held-out pred for test rows
    double *applicabilityDistance;   // standardized k-NN distance to training set
    double applicabilityThreshold;   // 95th percentile train k-NN distance

    int32_t numScaffolds;
    double trainingTimeMs;
    bool usedMetalGPU;
    int32_t bestIteration;           // effective tree count after early stopping
    double classificationThreshold;  // calibrated Youden threshold for binary targets (0.5 default)
} DruseQSARTrainResult;

/// Train and validate a QSAR model on feature matrix X (nSamples x nFeatures, row-major)
/// and target vector y (nSamples). `scaffolds` may be NULL unless scaffold split is requested.
DruseQSARTrainResult* druse_qsar_train(
    const double *X,
    const double *y,
    const char *const *scaffolds,
    int32_t nSamples,
    int32_t nFeatures,
    const DruseQSARConfig *config
);

/// Free the arrays and wrapper of a training result. Does NOT free `result->model`.
void druse_qsar_free_train_result(DruseQSARTrainResult *result);

/// Free a trained QSAR model handle.
void druse_qsar_free_model(DruseQSARModel *model);

/// Predict with a trained QSAR model on a raw (unstandardized) feature matrix X (nSamples x nFeatures).
/// - `outPredictions`: length nSamples (required)
/// - `outUncertainties`: optional length nSamples (std across RF trees, or residual RMSE * AD scale)
/// - `outApplicabilityDist`: optional length nSamples
/// - `outInDomain`: optional length nSamples (1 = in domain, 0 = outside AD threshold)
bool druse_qsar_predict(
    const DruseQSARModel *model,
    const double *X,
    int32_t nSamples,
    int32_t nFeatures,
    double *outPredictions,
    double *outUncertainties,
    double *outApplicabilityDist,
    uint8_t *outInDomain
);

/// Total raw input feature width expected by `model`'s preprocessor.
int32_t druse_qsar_model_input_feature_count(const DruseQSARModel *model);

/// Number of selected input feature columns actually read by `model` during inference.
int32_t druse_qsar_model_required_feature_count(const DruseQSARModel *model);

/// Copy up to `maxCount` required raw input column indices (in model preprocessor order).
/// Returns the number of indices written.
int32_t druse_qsar_model_get_required_features(
    const DruseQSARModel *model,
    int32_t *outIndices,
    int32_t maxCount
);

/// Predict with a trained QSAR model on a compact feature matrix `Xselected` containing ONLY
/// the `nSelectedFeatures` raw columns in the exact order returned by
/// `druse_qsar_model_get_required_features()`. Produces bit-identical predictions and
/// applicability-domain distances to `druse_qsar_predict()`.
bool druse_qsar_predict_selected(
    const DruseQSARModel *model,
    const double *Xselected,
    int32_t nSamples,
    int32_t nSelectedFeatures,
    double *outPredictions,
    double *outUncertainties,
    double *outApplicabilityDist,
    uint8_t *outInDomain
);

/// Serialize a trained model to a newly allocated JSON string. Free with druse_qsar_free_string().
char* druse_qsar_model_serialize(const DruseQSARModel *model);

/// Deserialize a trained model from JSON. Free with druse_qsar_free_model().
DruseQSARModel* druse_qsar_model_deserialize(
    const char *json,
    char *errBuf,
    int32_t errBufSize
);

void druse_qsar_free_string(char *str);

#ifdef __cplusplus
}
#endif

#endif /* DRUSE_QSAR_H */
