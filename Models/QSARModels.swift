// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - Descriptor Catalog

struct QSARDescriptorMeta: Identifiable, Hashable, Sendable, Codable {
    let id: Int
    let name: String
    let category: String
    let description: String
    let isInteger: Bool
}

// MARK: - Dataset Sources & Models

enum QSARDatasetSource: String, Codable, Sendable {
    case chembl = "ChEMBL"
    case wikipedia = "Wikipedia"
    case moleculeNet = "MoleculeNet"
    case ligandDatabase = "Ligand Database"
    case csv = "CSV"
    case tsv = "TSV"
    case smi = "SMI"
    case sdf = "SDF"

    var icon: String {
        switch self {
        case .chembl:         "globe.europe.africa"
        case .wikipedia:      "book.pages"
        case .moleculeNet:    "shippingbox"
        case .ligandDatabase: "cylinder.split.1x2"
        case .csv, .tsv:      "tablecells"
        case .smi:            "text.alignleft"
        case .sdf:            "doc.text"
        }
    }
}

struct QSARCompound: Identifiable, Codable, Sendable, Equatable {
    let id: UUID
    var name: String
    var smiles: String
    var canonicalSMILES: String
    var scaffoldSMILES: String
    var targetValue: Double
    var sourceID: String
    var extraInfo: String

    init(
        id: UUID = UUID(),
        name: String,
        smiles: String,
        canonicalSMILES: String = "",
        scaffoldSMILES: String = "",
        targetValue: Double,
        sourceID: String = "",
        extraInfo: String = ""
    ) {
        self.id = id
        self.name = name
        self.smiles = smiles
        self.canonicalSMILES = canonicalSMILES.isEmpty ? smiles : canonicalSMILES
        self.scaffoldSMILES = scaffoldSMILES
        self.targetValue = targetValue
        self.sourceID = sourceID
        self.extraInfo = extraInfo
    }
}

struct QSARDataset: Identifiable, Codable, Sendable {
    let id: UUID
    var name: String
    var source: QSARDatasetSource
    var targetName: String
    var targetUnits: String
    var isBinary: Bool
    var createdAt: Date
    var compounds: [QSARCompound] {
        didSet { recomputeCachedStats() }
    }

    private var cachedTargetMin: Double?
    private var cachedTargetMax: Double?
    private var cachedTargetMean: Double?
    private var cachedUniqueScaffolds: Int = 0

    private enum CodingKeys: String, CodingKey {
        case id, name, source, targetName, targetUnits, isBinary, createdAt, compounds
    }

    init(
        id: UUID = UUID(),
        name: String,
        source: QSARDatasetSource,
        targetName: String,
        targetUnits: String = "",
        isBinary: Bool = false,
        createdAt: Date = Date(),
        compounds: [QSARCompound]
    ) {
        self.id = id
        self.name = name
        self.source = source
        self.targetName = targetName
        self.targetUnits = targetUnits
        self.isBinary = isBinary
        self.createdAt = createdAt
        self.compounds = compounds
        self.recomputeCachedStats()
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        source = try c.decode(QSARDatasetSource.self, forKey: .source)
        targetName = try c.decode(String.self, forKey: .targetName)
        targetUnits = try c.decode(String.self, forKey: .targetUnits)
        isBinary = try c.decode(Bool.self, forKey: .isBinary)
        createdAt = try c.decode(Date.self, forKey: .createdAt)
        compounds = try c.decode([QSARCompound].self, forKey: .compounds)
        recomputeCachedStats()
    }

    private mutating func recomputeCachedStats() {
        var lo = Double.infinity
        var hi = -Double.infinity
        var sum = 0.0
        var count = 0
        var scaffolds = Set<String>()
        for comp in compounds {
            let v = comp.targetValue
            if v.isFinite {
                if v < lo { lo = v }
                if v > hi { hi = v }
                sum += v
                count += 1
            }
            if !comp.scaffoldSMILES.isEmpty {
                scaffolds.insert(comp.scaffoldSMILES)
            }
        }
        if count > 0 {
            cachedTargetMin = lo
            cachedTargetMax = hi
            cachedTargetMean = sum / Double(count)
        } else {
            cachedTargetMin = nil
            cachedTargetMax = nil
            cachedTargetMean = nil
        }
        cachedUniqueScaffolds = scaffolds.count
    }

    var targetRange: (min: Double, max: Double, mean: Double)? {
        guard let lo = cachedTargetMin, let hi = cachedTargetMax, let mean = cachedTargetMean else { return nil }
        return (lo, hi, mean)
    }

    var uniqueScaffoldCount: Int {
        cachedUniqueScaffolds
    }
}

// MARK: - Feature Representation Specification

struct QSARFeatureSpec: Codable, Sendable, Equatable, Hashable {
    var useCchemDescriptors: Bool = false
    var useWaveFP: Bool = true          // Kuramoto Characteristic-Wave Oscillator FP (pure C)
    var waveRadius: Int = 3             // 2 or 3
    var waveChannels: Int = 128         // 64 (512d) or 128 (1024d)
    var useAutocorr2D: Bool = true      // Bit-parallel 2D Property Autocorrelations (310d, pure C)
    var usePharmFP: Bool = false        // Pure-C Pharmacophore Circular FP (FCFP4, 1024-bit)
    var pharmRadius: Int = 2            // 2 = FCFP4, 3 = FCFP6
    var pharmBits: Int = 1024           // 1024 or 2048
    var useMorganECFP: Bool = true
    var morganRadius: Int = 2           // 2 = ECFP4, 3 = ECFP6
    var morganBits: Int = 2048          // 1024 or 2048
    var useMACCS: Bool = false          // 166 MACCS structural keys

    init(
        useCchemDescriptors: Bool = false,
        useWaveFP: Bool = true,
        waveRadius: Int = 3,
        waveChannels: Int = 128,
        useAutocorr2D: Bool = true,
        usePharmFP: Bool = false,
        pharmRadius: Int = 2,
        pharmBits: Int = 1024,
        useMorganECFP: Bool = true,
        morganRadius: Int = 2,
        morganBits: Int = 2048,
        useMACCS: Bool = false
    ) {
        self.useCchemDescriptors = useCchemDescriptors
        self.useWaveFP = useWaveFP
        self.waveRadius = waveRadius
        self.waveChannels = waveChannels
        self.useAutocorr2D = useAutocorr2D
        self.usePharmFP = usePharmFP
        self.pharmRadius = pharmRadius
        self.pharmBits = pharmBits
        self.useMorganECFP = useMorganECFP
        self.morganRadius = morganRadius
        self.morganBits = morganBits
        self.useMACCS = useMACCS
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        useCchemDescriptors = try c.decodeIfPresent(Bool.self, forKey: .useCchemDescriptors) ?? true
        useWaveFP = try c.decodeIfPresent(Bool.self, forKey: .useWaveFP) ?? false
        waveRadius = try c.decodeIfPresent(Int.self, forKey: .waveRadius) ?? 3
        waveChannels = try c.decodeIfPresent(Int.self, forKey: .waveChannels) ?? 128
        useAutocorr2D = try c.decodeIfPresent(Bool.self, forKey: .useAutocorr2D) ?? false
        usePharmFP = try c.decodeIfPresent(Bool.self, forKey: .usePharmFP) ?? false
        pharmRadius = try c.decodeIfPresent(Int.self, forKey: .pharmRadius) ?? 2
        pharmBits = try c.decodeIfPresent(Int.self, forKey: .pharmBits) ?? 1024
        useMorganECFP = try c.decodeIfPresent(Bool.self, forKey: .useMorganECFP) ?? false
        morganRadius = try c.decodeIfPresent(Int.self, forKey: .morganRadius) ?? 2
        morganBits = try c.decodeIfPresent(Int.self, forKey: .morganBits) ?? 2048
        useMACCS = try c.decodeIfPresent(Bool.self, forKey: .useMACCS) ?? false
    }

    static var recommended: QSARFeatureSpec {
        QSARFeatureSpec(
            useCchemDescriptors: false,
            useWaveFP: true,
            waveRadius: 3,
            waveChannels: 128,
            useAutocorr2D: true,
            usePharmFP: false,
            useMorganECFP: true,
            morganRadius: 2,
            morganBits: 2048,
            useMACCS: false
        )
    }

    var waveFeatureCount: Int {
        useWaveFP ? (waveRadius + 1) * 2 * waveChannels : 0
    }

    var autocorr2DFeatureCount: Int {
        useAutocorr2D ? 310 : 0
    }

    var pharmFeatureCount: Int {
        usePharmFP ? pharmBits : 0
    }

    var waveLabel: String {
        "WaveFP r=\(waveRadius) (\(waveFeatureCount)d)"
    }

    var pharmLabel: String {
        "PharmFP/FCFP\(pharmRadius * 2) (\(pharmBits)-bit)"
    }

    var morganLabel: String {
        "ECFP\(morganRadius * 2) (\(morganBits)-bit)"
    }

    var fingerprintFeatureCount: Int {
        waveFeatureCount + autocorr2DFeatureCount + pharmFeatureCount +
        (useMorganECFP ? morganBits : 0) + (useMACCS ? 166 : 0)
    }

    var hasAnySource: Bool {
        useCchemDescriptors || useWaveFP || useAutocorr2D || usePharmFP || useMorganECFP || useMACCS
    }

    func summary(cchemCount: Int) -> String {
        var parts: [String] = []
        if useCchemDescriptors && cchemCount > 0 { parts.append("cchem (\(cchemCount))") }
        if useWaveFP { parts.append(waveLabel) }
        if useAutocorr2D { parts.append("Autocorr2D (310)") }
        if usePharmFP { parts.append(pharmLabel) }
        if useMorganECFP { parts.append(morganLabel) }
        if useMACCS { parts.append("MACCS (166)") }
        return parts.isEmpty ? "None" : parts.joined(separator: " + ")
    }
}

// MARK: - Model Kinds & Hyperparameters

enum QSARModelKind: Int32, CaseIterable, Identifiable, Codable, Sendable {
    case ridge = 0
    case elasticNet = 1
    case pls = 2
    case randomForest = 3
    case gbdt = 4
    case xgboostMetal = 5

    var id: Int32 { rawValue }

    var title: String {
        switch self {
        case .ridge:        "Ridge Regression (L2)"
        case .elasticNet:   "ElasticNet (L1 + L2)"
        case .pls:          "PLS (Partial Least Squares)"
        case .randomForest: "Random Forest"
        case .gbdt:         "Gradient Boosted Trees (CPU)"
        case .xgboostMetal: "XGBoost (Metal GPU)"
        }
    }

    var shortName: String {
        switch self {
        case .ridge:        "Ridge"
        case .elasticNet:   "ElasticNet"
        case .pls:          "PLS"
        case .randomForest: "RF"
        case .gbdt:         "GBDT"
        case .xgboostMetal: "XGB-GPU"
        }
    }

    var summary: String {
        switch self {
        case .ridge:
            "Fast L2-regularized linear model with dual solver; handles 1600+ descriptors smoothly."
        case .elasticNet:
            "Sparse L1/L2 linear model via coordinate descent; selects compact interpretable subsets."
        case .pls:
            "Classic cheminformatics latent-variable regression with VIP descriptor ranking."
        case .randomForest:
            "Parallel CART ensemble with bootstrap aggregation and tree-variance uncertainty."
        case .gbdt:
            "Exact-split CPU boosted trees with L2 leaf penalty for small-to-medium SAR datasets."
        case .xgboostMetal:
            "256-bin Metal GPU histogram boosting (gpu_hist) with L1/L2/γ regularization & automatic binary Log-Loss."
        }
    }

    var supportsSignedCoefficients: Bool {
        switch self {
        case .ridge, .elasticNet, .pls:         true
        case .randomForest, .gbdt, .xgboostMetal: false
        }
    }
}

enum QSARSplitKind: Int32, CaseIterable, Identifiable, Codable, Sendable {
    case random = 0
    case scaffold = 1

    var id: Int32 { rawValue }

    var title: String {
        switch self {
        case .random:   "Random Split"
        case .scaffold: "Murcko Scaffold Split"
        }
    }

    var summary: String {
        switch self {
        case .random:   "Randomly partitions molecules into train, CV folds, and held-out test set."
        case .scaffold: "Groups molecules by cchem Murcko scaffold so no core leaks between train and test."
        }
    }
}

enum QSARBoostPolicy: Int32, CaseIterable, Identifiable, Codable, Sendable {
    case leafwise = 0
    case oblivious = 1
    case extraTrees = 2
    case dart = 3
    case ensemble = 4

    var id: Int32 { rawValue }

    var title: String {
        switch self {
        case .leafwise:   "Leaf-wise (LGBM/XGB)"
        case .oblivious:  "Oblivious (CatBoost)"
        case .extraTrees: "Extra-Trees (LGBM)"
        case .dart:       "DART Dropout"
        case .ensemble:   "3× Hybrid Ensemble"
        }
    }

    var shortName: String {
        switch self {
        case .leafwise:   "Leaf-wise"
        case .oblivious:  "Oblivious"
        case .extraTrees: "Extra-Trees"
        case .dart:       "DART"
        case .ensemble:   "3× Ensemble"
        }
    }
}

enum QSARAutoToggle: Int32, CaseIterable, Identifiable, Codable, Sendable {
    case auto = 0
    case on = 1
    case off = -1

    var id: Int32 { rawValue }

    var title: String {
        switch self {
        case .auto: "Auto"
        case .on:   "On"
        case .off:  "Off"
        }
    }
}

enum QSARTrainingMode: String, CaseIterable, Identifiable, Codable, Sendable {
    case auto = "Auto (Best CV R²)"
    case custom = "Custom"

    var id: String { rawValue }
}

struct QSARAutoSearchConfig: Codable, Sendable, Equatable {
    var includeCchem: Bool = true
    var includeWaveAutocorr: Bool = true
    var includePharmAndECFP: Bool = true
    var includeWaveECFP: Bool = true
    var includeHybrid: Bool = true
    var includeFullFusion: Bool = true
    var refineTopK: Int = 2
    var testLinearLeaves: Bool = true

    var enabledCandidateCount: Int {
        (includeCchem ? 1 : 0) +
        (includeWaveAutocorr ? 1 : 0) +
        (includePharmAndECFP ? 1 : 0) +
        (includeWaveECFP ? 1 : 0) +
        (includeHybrid ? 1 : 0) +
        (includeFullFusion ? 1 : 0)
    }
}

struct QSARAutoSearchCandidate: Identifiable, Codable, Sendable, Equatable {
    let id: UUID
    let name: String
    let stage: Int                   // 1 = fast CV screening, 2 = 3x GPU ensemble refinement
    let featureSpec: QSARFeatureSpec
    let boostPolicy: QSARBoostPolicy
    let linearLeaves: Bool
    let featureCount: Int
    let cvR2: Double
    let cvRMSE: Double
    let cvSpearman: Double
    let cvRocAuc: Double?
    let cvBalancedAccuracy: Double?
    let elapsedMs: Double
    var isWinner: Bool

    /// Primary selection score (strictly on CV folds — never test set).
    func primaryScore(isBinary: Bool) -> Double {
        if isBinary, let auc = cvRocAuc, auc.isFinite {
            return auc
        }
        return cvR2.isFinite ? cvR2 : -.infinity
    }
}

struct QSARHyperparameters: Codable, Sendable, Equatable {
    var modelKind: QSARModelKind = .xgboostMetal
    var splitKind: QSARSplitKind = .scaffold
    var testFraction: Double = 0.20
    var cvFolds: Int = 5
    var randomSeed: UInt32 = 42
    var sanitizeSMILES: Bool = true

    // Feature filtering (fit strictly on training folds)
    var varianceThreshold: Double = 1e-8
    var maxCorrelation: Double = 0.98
    var maxFeatures: Int = 400 // 0 = all surviving descriptors

    // Linear / PLS
    var alpha: Double = 10.0
    var l1Ratio: Double = 0.5
    var plsComponents: Int = 6

    // Trees (RF / GBDT / XGBoost Metal)
    var numTrees: Int = 360
    var maxDepth: Int = 6
    var minSamplesLeaf: Int = 3
    var learningRate: Double = 0.045
    var subsample: Double = 0.80
    var colsample: Double = 0.45
    var regLambda: Double = 2.0
    var regAlpha: Double = 0.05
    var minSplitGain: Double = 0.0

    // Advanced XGBoost / LightGBM / CatBoost Metal v3 options
    var colsampleByNode: Double = 0.75
    var maxLeaves: Int = 31           // >0 = best-first lossguide; 0 = pure depthwise
    var earlyStoppingRounds: Int = 30 // 0 = disabled
    var useHuberLoss: Bool = false    // true = Pseudo-Huber robust regression
    var scalePosWeight: Double = 0.0  // 0 = auto balanced on imbalanced binary targets
    var boostPolicy: QSARBoostPolicy = .ensemble
    var linearLeaves: Bool = false    // LightGBM Linear Trees (local Ridge on path features)
    var gossMode: QSARAutoToggle = .auto
    var efbMode: QSARAutoToggle = .auto
    var dartDropRate: Double = 0.08
    var pathSmooth: Double = 5.0
    var cosineLR: Bool = true
    var tanimotoBlend: QSARAutoToggle = .auto

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelKind = try c.decodeIfPresent(QSARModelKind.self, forKey: .modelKind) ?? .xgboostMetal
        splitKind = try c.decodeIfPresent(QSARSplitKind.self, forKey: .splitKind) ?? .scaffold
        testFraction = try c.decodeIfPresent(Double.self, forKey: .testFraction) ?? 0.20
        cvFolds = try c.decodeIfPresent(Int.self, forKey: .cvFolds) ?? 5
        randomSeed = try c.decodeIfPresent(UInt32.self, forKey: .randomSeed) ?? 42
        sanitizeSMILES = try c.decodeIfPresent(Bool.self, forKey: .sanitizeSMILES) ?? true
        varianceThreshold = try c.decodeIfPresent(Double.self, forKey: .varianceThreshold) ?? 1e-8
        maxCorrelation = try c.decodeIfPresent(Double.self, forKey: .maxCorrelation) ?? 0.98
        maxFeatures = try c.decodeIfPresent(Int.self, forKey: .maxFeatures) ?? 450
        alpha = try c.decodeIfPresent(Double.self, forKey: .alpha) ?? 10.0
        l1Ratio = try c.decodeIfPresent(Double.self, forKey: .l1Ratio) ?? 0.5
        plsComponents = try c.decodeIfPresent(Int.self, forKey: .plsComponents) ?? 6
        numTrees = try c.decodeIfPresent(Int.self, forKey: .numTrees) ?? 360
        maxDepth = try c.decodeIfPresent(Int.self, forKey: .maxDepth) ?? 6
        minSamplesLeaf = try c.decodeIfPresent(Int.self, forKey: .minSamplesLeaf) ?? 3
        learningRate = try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? 0.045
        subsample = try c.decodeIfPresent(Double.self, forKey: .subsample) ?? 0.80
        colsample = try c.decodeIfPresent(Double.self, forKey: .colsample) ?? 0.45
        regLambda = try c.decodeIfPresent(Double.self, forKey: .regLambda) ?? 2.0
        regAlpha = try c.decodeIfPresent(Double.self, forKey: .regAlpha) ?? 0.05
        minSplitGain = try c.decodeIfPresent(Double.self, forKey: .minSplitGain) ?? 0.0
        colsampleByNode = try c.decodeIfPresent(Double.self, forKey: .colsampleByNode) ?? 0.75
        maxLeaves = try c.decodeIfPresent(Int.self, forKey: .maxLeaves) ?? 31
        earlyStoppingRounds = try c.decodeIfPresent(Int.self, forKey: .earlyStoppingRounds) ?? 30
        useHuberLoss = try c.decodeIfPresent(Bool.self, forKey: .useHuberLoss) ?? false
        scalePosWeight = try c.decodeIfPresent(Double.self, forKey: .scalePosWeight) ?? 0.0
        boostPolicy = try c.decodeIfPresent(QSARBoostPolicy.self, forKey: .boostPolicy) ?? .leafwise
        linearLeaves = try c.decodeIfPresent(Bool.self, forKey: .linearLeaves) ?? false
        gossMode = try c.decodeIfPresent(QSARAutoToggle.self, forKey: .gossMode) ?? .auto
        efbMode = try c.decodeIfPresent(QSARAutoToggle.self, forKey: .efbMode) ?? .auto
        dartDropRate = try c.decodeIfPresent(Double.self, forKey: .dartDropRate) ?? 0.08
        pathSmooth = try c.decodeIfPresent(Double.self, forKey: .pathSmooth) ?? 5.0
        cosineLR = try c.decodeIfPresent(Bool.self, forKey: .cosineLR) ?? true
        tanimotoBlend = try c.decodeIfPresent(QSARAutoToggle.self, forKey: .tanimotoBlend) ?? .auto
    }

    mutating func applyDefaults(for kind: QSARModelKind) {
        modelKind = kind
        switch kind {
        case .ridge:
            alpha = 25.0
            maxFeatures = 0
            maxCorrelation = 0.99
        case .elasticNet:
            alpha = 0.08
            l1Ratio = 0.5
            maxFeatures = 400
            maxCorrelation = 0.98
        case .pls:
            plsComponents = 6
            maxFeatures = 0
            maxCorrelation = 0.99
        case .randomForest:
            numTrees = 120
            maxDepth = 12
            minSamplesLeaf = 2
            colsample = 0.33
            maxFeatures = 300
            maxCorrelation = 0.98
        case .gbdt:
            numTrees = 120
            maxDepth = 5
            minSamplesLeaf = 3
            learningRate = 0.06
            subsample = 0.80
            colsample = 0.40
            regLambda = 2.0
            regAlpha = 0.0
            minSplitGain = 0.0
            maxFeatures = 300
            maxCorrelation = 0.98
        case .xgboostMetal:
            numTrees = 360
            maxDepth = 6
            minSamplesLeaf = 3
            learningRate = 0.045
            subsample = 0.80
            colsample = 0.45
            colsampleByNode = 0.75
            maxLeaves = 31
            earlyStoppingRounds = 30
            useHuberLoss = false
            scalePosWeight = 0.0
            boostPolicy = .ensemble
            linearLeaves = false
            gossMode = .auto
            efbMode = .auto
            dartDropRate = 0.08
            pathSmooth = 5.0
            cosineLR = true
            tanimotoBlend = .auto
            regLambda = 2.0
            regAlpha = 0.05
            minSplitGain = 0.0
            maxFeatures = 450
            maxCorrelation = 0.98
        }
    }
}

// MARK: - Evaluation & Trained Model Records

struct QSARMetricsSummary: Codable, Sendable, Equatable {
    let r2: Double
    let rmse: Double
    let mae: Double
    let pearsonR: Double
    let spearmanRho: Double
    let rocAuc: Double?
    let balancedAccuracy: Double?
    let sampleCount: Int

    init(from c: DruseQSARMetrics) {
        self.r2 = c.r2.isFinite ? c.r2 : .nan
        self.rmse = c.rmse.isFinite ? c.rmse : .nan
        self.mae = c.mae.isFinite ? c.mae : .nan
        self.pearsonR = c.pearsonR.isFinite ? c.pearsonR : .nan
        self.spearmanRho = c.spearmanRho.isFinite ? c.spearmanRho : .nan
        self.rocAuc = c.rocAuc.isFinite ? c.rocAuc : nil
        self.balancedAccuracy = c.balancedAccuracy.isFinite ? c.balancedAccuracy : nil
        self.sampleCount = Int(c.sampleCount)
    }

    init(
        r2: Double, rmse: Double, mae: Double,
        pearsonR: Double, spearmanRho: Double,
        rocAuc: Double? = nil, balancedAccuracy: Double? = nil,
        sampleCount: Int
    ) {
        self.r2 = r2
        self.rmse = rmse
        self.mae = mae
        self.pearsonR = pearsonR
        self.spearmanRho = spearmanRho
        self.rocAuc = rocAuc
        self.balancedAccuracy = balancedAccuracy
        self.sampleCount = sampleCount
    }
}

struct QSARFeatureImportance: Identifiable, Codable, Sendable, Equatable {
    let id: Int              // descriptor catalog index
    let name: String
    let category: String
    let importance: Double   // normalized [0, 1]
    let coefficient: Double  // signed weight for linear/PLS, 0 for trees
}

struct QSARValidationPoint: Identifiable, Codable, Sendable, Equatable {
    let id: UUID
    let name: String
    let smiles: String
    let scaffold: String
    let observed: Double
    let predicted: Double
    let cvPredicted: Double?
    let isTest: Bool
    let applicabilityDistance: Double
    let inDomain: Bool

    var residual: Double { predicted - observed }
}

struct QSARPredictionRow: Identifiable, Codable, Sendable, Equatable {
    let id: UUID
    let ligandEntryID: UUID?
    let name: String
    let smiles: String
    let predictedValue: Double
    let uncertainty: Double
    let applicabilityDistance: Double
    let inDomain: Bool
    let observedValue: Double?
}

struct QSARTrainedModelRecord: Identifiable, Codable, Sendable {
    let id: UUID
    var name: String
    let createdAt: Date
    let datasetName: String
    let targetName: String
    let targetUnits: String
    let isBinary: Bool
    let hyperparameters: QSARHyperparameters
    let featureSpec: QSARFeatureSpec
    /// Catalog indices of the cchem descriptors included in input matrix X.
    let inputDescriptorIndices: [Int]
    let inputDescriptorNames: [String]
    let selectedFeatureCount: Int
    let trainMetrics: QSARMetricsSummary
    let cvMetrics: QSARMetricsSummary
    let testMetrics: QSARMetricsSummary
    let featureImportances: [QSARFeatureImportance]
    let validationPoints: [QSARValidationPoint]
    let applicabilityThreshold: Double
    let numScaffolds: Int
    let trainingTimeMs: Double
    let usedMetalGPU: Bool
    var bestIteration: Int? = nil
    var classificationThreshold: Double? = nil
    var autoSearchLeaderboard: [QSARAutoSearchCandidate]? = nil
    /// Self-contained JSON produced by `druse_qsar_model_serialize`.
    let serializedModelJSON: String
}

// MARK: - Remote Fetcher Types

struct ChEMBLTargetHit: Identifiable, Sendable, Equatable, Hashable {
    let id: String          // e.g. "CHEMBL203"
    let prefName: String
    let organism: String
    let targetType: String
    let uniprotAccession: String?
}

enum ChEMBLActivityMetric: String, CaseIterable, Identifiable, Sendable {
    case allPChEMBL = "All pChEMBL"
    case ic50 = "IC50"
    case ki = "Ki"
    case kd = "Kd"
    case ec50 = "EC50"

    var id: String { rawValue }

    var apiTypes: [String] {
        switch self {
        case .allPChEMBL: ["IC50", "Ki", "Kd", "EC50"]
        case .ic50:       ["IC50"]
        case .ki:         ["Ki"]
        case .kd:         ["Kd"]
        case .ec50:       ["EC50"]
        }
    }
}

enum WikipediaProperty: String, CaseIterable, Identifiable, Sendable {
    case meltingPoint = "Melting Point (°C)"
    case boilingPoint = "Boiling Point (°C)"
    case logP = "LogP (Chembox)"
    case pKa = "pKa (Chembox)"
    case bioavailability = "Oral Bioavailability (%)"
    case halfLife = "Elimination Half-Life (h)"
    case proteinBinding = "Plasma Protein Binding (%)"
    case molecularWeight = "Molar Mass (g/mol)"

    var id: String { rawValue }

    var units: String {
        switch self {
        case .meltingPoint:    "°C"
        case .boilingPoint:    "°C"
        case .logP:            "log10"
        case .pKa:             "pKa"
        case .bioavailability: "%"
        case .halfLife:        "hours"
        case .proteinBinding:  "%"
        case .molecularWeight: "g/mol"
        }
    }
}

struct WikipediaSourceHit: Identifiable, Hashable, Sendable {
    enum Kind: String, Sendable {
        case category = "Category"
        case listPage = "List"
    }

    let id: String
    let title: String
    let kind: Kind
    let summary: String
}

enum MoleculeNetBenchmark: String, CaseIterable, Identifiable, Sendable {
    case esol
    case freesolv
    case lipophilicity
    case bace
    case bbbp

    var id: String { rawValue }

    var title: String {
        switch self {
        case .esol:          "ESOL (Delaney Solubility)"
        case .freesolv:      "FreeSolv (Hydration Energy)"
        case .lipophilicity: "Lipophilicity (ChEMBL LogD 7.4)"
        case .bace:          "BACE-1 Inhibitors (pIC50)"
        case .bbbp:          "BBBP (Blood-Brain Barrier)"
        }
    }

    var targetName: String {
        switch self {
        case .esol:          "Measured logS"
        case .freesolv:      "Hydration Free Energy"
        case .lipophilicity: "LogD 7.4"
        case .bace:          "pIC50"
        case .bbbp:          "BBB Permeability"
        }
    }

    var units: String {
        switch self {
        case .esol:          "log(mol/L)"
        case .freesolv:      "kcal/mol"
        case .lipophilicity: "logD"
        case .bace:          "pIC50"
        case .bbbp:          "0 / 1"
        }
    }

    var isBinary: Bool {
        self == .bbbp
    }

    var approxSize: String {
        switch self {
        case .esol:          "~1,128 molecules"
        case .freesolv:      "~642 molecules"
        case .lipophilicity: "~4,200 molecules"
        case .bace:          "~1,513 molecules"
        case .bbbp:          "~2,039 molecules"
        }
    }

    var summary: String {
        switch self {
        case .esol:          "Water solubility dataset for small organic molecules (Delaney 2004)."
        case .freesolv:      "Experimental hydration free energies of neutral small molecules in water."
        case .lipophilicity: "Experimental octanol/water distribution coefficient (logD at pH 7.4) from ChEMBL."
        case .bace:          "Quantitative binding affinities (pIC50) for human β-secretase 1 inhibitors."
        case .bbbp:          "Binary blood-brain barrier penetration permeability dataset for CNS drugs."
        }
    }

    var downloadURLs: [URL] {
        switch self {
        case .esol:
            [
                URL(string: "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv")!,
                URL(string: "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv")!
            ]
        case .freesolv:
            [
                URL(string: "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv")!,
                URL(string: "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/SAMPL.csv")!
            ]
        case .lipophilicity:
            [
                URL(string: "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv")!,
                URL(string: "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/Lipophilicity.csv")!
            ]
        case .bace:
            [
                URL(string: "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv")!,
                URL(string: "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/bace.csv")!
            ]
        case .bbbp:
            [
                URL(string: "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv")!,
                URL(string: "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/BBBP.csv")!
            ]
        }
    }

    var csvColumns: (smiles: String, target: String, name: String?) {
        switch self {
        case .esol:          ("smiles", "measured log solubility in mols per litre", "Compound ID")
        case .freesolv:      ("smiles", "expt", "iupac")
        case .lipophilicity: ("smiles", "exp", "CMPD_CHEMBLID")
        case .bace:          ("mol", "pIC50", "CID")
        case .bbbp:          ("smiles", "p_np", "name")
        }
    }
}
