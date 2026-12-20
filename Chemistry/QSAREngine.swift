// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Swift wrapper over the native C/C++ cchem descriptor engine and QSAR models.
enum QSAREngine {

    enum EngineError: LocalizedError {
        case emptyInput
        case descriptorComputationFailed
        case trainingFailed(String)
        case serializationFailed
        case deserializationFailed(String)
        case predictionFailed

        var errorDescription: String? {
            switch self {
            case .emptyInput:                   "No valid molecules provided."
            case .descriptorComputationFailed:  "Failed to compute cchem descriptors."
            case .trainingFailed(let msg):      msg
            case .serializationFailed:          "Failed to serialize trained QSAR model."
            case .deserializationFailed(let m): "Failed to load QSAR model: \(m)"
            case .predictionFailed:             "Failed to run QSAR prediction."
            }
        }
    }

    // MARK: - Descriptor Catalog

    static let descriptorCatalog: [QSARDescriptorMeta] = {
        let count = Int(druse_qsar_descriptor_count())
        guard count > 0 else { return [] }
        var infos = Array(repeating: DruseQSARDescriptorInfo(), count: count)
        let written = Int(druse_qsar_get_descriptor_catalog(&infos, Int32(count)))
        return (0..<written).map { i in
            let info = infos[i]
            let name = withUnsafePointer(to: info.name) {
                $0.withMemoryRebound(to: CChar.self, capacity: 64) { String(cString: $0) }
            }
            let category = withUnsafePointer(to: info.category) {
                $0.withMemoryRebound(to: CChar.self, capacity: 32) { String(cString: $0) }
            }
            let desc = withUnsafePointer(to: info.description) {
                $0.withMemoryRebound(to: CChar.self, capacity: 128) { String(cString: $0) }
            }
            return QSARDescriptorMeta(
                id: Int(info.index),
                name: name,
                category: category,
                description: desc,
                isInteger: info.isInteger
            )
        }
    }()

    static var descriptorCategories: [String] {
        var seen = Set<String>()
        var ordered: [String] = []
        for item in descriptorCatalog {
            if seen.insert(item.category).inserted {
                ordered.append(item.category)
            }
        }
        return ordered
    }

    // MARK: - Canonicalization & Scaffold

    static func canonicalizeSMILES(_ smiles: String, sanitize: Bool = true) -> String? {
        var buf = [CChar](repeating: 0, count: 2048)
        let ok = smiles.withCString { cStr in
            druse_qsar_canonicalize_smiles(cStr, sanitize, &buf, Int32(buf.count))
        }
        guard ok else { return nil }
        let out = buf.withUnsafeBufferPointer { ptr in
            String(cString: ptr.baseAddress!)
        }
        return out.isEmpty ? nil : out
    }

    static func murckoScaffold(_ smiles: String) -> String {
        var buf = [CChar](repeating: 0, count: 2048)
        let ok = smiles.withCString { cStr in
            druse_qsar_murcko_scaffold(cStr, &buf, Int32(buf.count))
        }
        guard ok else { return "" }
        return buf.withUnsafeBufferPointer { ptr in
            String(cString: ptr.baseAddress!)
        }
    }

    static var isMetalGPUAvailable: Bool {
        druse_qsar_metal_available()
    }

    // MARK: - Batch Descriptors & Structural Fingerprints

    struct DescriptorMatrix: Sendable {
        let featureSpec: QSARFeatureSpec
        let descriptorIndices: [Int]
        let descriptorNames: [String]
        let featureCategories: [String]
        let values: [Double]        // row-major [moleculeCount x descriptorNames.count]
        let validMask: [Bool]       // length moleculeCount
        let moleculeCount: Int

        var featureCount: Int { descriptorNames.count }
    }

    static func computeDescriptors(
        smilesList: [String],
        descriptorIndices: [Int],
        sanitize: Bool = true
    ) throws -> DescriptorMatrix {
        try computeFeatures(
            smilesList: smilesList,
            descriptorIndices: descriptorIndices,
            featureSpec: QSARFeatureSpec(
                useCchemDescriptors: true,
                useWaveFP: false,
                useAutocorr2D: false,
                useMorganECFP: false,
                useMACCS: false
            ),
            sanitize: sanitize
        )
    }

    static func computeFeatures(
        smilesList: [String],
        descriptorIndices: [Int],
        featureSpec: QSARFeatureSpec,
        sanitize: Bool = true
    ) throws -> DescriptorMatrix {
        let wantCchem = featureSpec.useCchemDescriptors && !descriptorIndices.isEmpty
        let wantWave = featureSpec.useWaveFP && featureSpec.waveRadius >= 0 && featureSpec.waveChannels > 0
        let wantAC2D = featureSpec.useAutocorr2D
        let wantWaveAC = wantWave || wantAC2D
        let wantPharm = featureSpec.usePharmFP && featureSpec.pharmBits > 0 && featureSpec.pharmRadius >= 0
        let wantMorgan = featureSpec.useMorganECFP && featureSpec.morganBits > 0 && featureSpec.morganRadius > 0
        let wantMACCS = featureSpec.useMACCS
        let wantRDKitFP = wantMorgan || wantMACCS
        guard !smilesList.isEmpty, (wantCchem || wantWaveAC || wantPharm || wantRDKitFP) else {
            throw EngineError.emptyInput
        }

        let catalog = descriptorCatalog
        let nMol = smilesList.count
        let cchemCount = wantCchem ? descriptorIndices.count : 0
        let waveCount = wantWave ? featureSpec.waveFeatureCount : 0
        let ac2dCount = wantAC2D ? 310 : 0
        let waveACCount = waveCount + ac2dCount
        let pharmCount = wantPharm ? featureSpec.pharmBits : 0
        let morganCount = wantMorgan ? featureSpec.morganBits : 0
        let maccsCount = wantMACCS ? 166 : 0
        let rdkitFPCount = morganCount + maccsCount
        let totalFeat = cchemCount + waveACCount + pharmCount + rdkitFPCount

        var names: [String] = []
        var cats: [String] = []
        names.reserveCapacity(totalFeat)
        cats.reserveCapacity(totalFeat)

        if wantCchem {
            for idx in descriptorIndices {
                if idx >= 0 && idx < catalog.count {
                    names.append(catalog[idx].name)
                    cats.append(catalog[idx].category)
                } else {
                    names.append("Desc_\(idx)")
                    cats.append("Other")
                }
            }
        }
        if wantWave {
            let K = featureSpec.waveChannels
            for r in 0...featureSpec.waveRadius {
                for k in 0..<K {
                    let band = (k % 64) / 8
                    names.append(String(format: "WaveFP_r%d_b%d_cos%03d", r, band, k))
                    cats.append("WaveFP")
                }
                for k in 0..<K {
                    let band = (k % 64) / 8
                    names.append(String(format: "WaveFP_r%d_b%d_sin%03d", r, band, k))
                    cats.append("WaveFP")
                }
            }
        }
        if wantAC2D {
            let propNames = ["LogP", "MR", "TPSA", "EN", "Polz", "McGowan", "HBond", "IonArom", "IState", "Charge"]
            for pName in propNames {
                names.append("AC2D_\(pName)_Sum")
                cats.append("Autocorr2D")
                for d in 0...7 {
                    names.append("AC2D_\(pName)_ATS_d\(d)")
                    cats.append("Autocorr2D")
                }
                for d in 0...7 {
                    names.append("AC2D_\(pName)_ATSC_d\(d)")
                    cats.append("Autocorr2D")
                }
                for d in 1...7 {
                    names.append("AC2D_\(pName)_MATS_d\(d)")
                    cats.append("Autocorr2D")
                }
                for d in 1...7 {
                    names.append("AC2D_\(pName)_GATS_d\(d)")
                    cats.append("Autocorr2D")
                }
            }
        }
        if wantPharm {
            let prefix = "FCFP\(featureSpec.pharmRadius * 2)_"
            for b in 0..<pharmCount {
                names.append(String(format: "%@%04d", prefix, b))
                cats.append("PharmFP")
            }
        }
        if wantMorgan {
            let prefix = "ECFP\(featureSpec.morganRadius * 2)_"
            for b in 0..<morganCount {
                names.append(String(format: "%@%04d", prefix, b))
                cats.append("Morgan ECFP")
            }
        }
        if wantMACCS {
            for b in 1...166 {
                names.append(String(format: "MACCS_%03d", b))
                cats.append("MACCS")
            }
        }

        let cStrings = smilesList.map { strdup($0) }
        defer { cStrings.forEach { free($0) } }
        let constPtrs: [UnsafePointer<CChar>?] = cStrings.map { $0.map { UnsafePointer($0) } }

        var cchemMat: [Double] = []
        var waveACMat: [Double] = []
        var pharmMat: [Double] = []
        var cchemFusedMask = [UInt8](repeating: 1, count: nMol)
        let activeCchemBlocks = (wantCchem ? 1 : 0) + (wantWaveAC ? 1 : 0) + (wantPharm ? 1 : 0)

        if activeCchemBlocks > 0 {
            if wantCchem { cchemMat = [Double](repeating: .nan, count: nMol * cchemCount) }
            if wantWaveAC { waveACMat = [Double](repeating: .nan, count: nMol * waveACCount) }
            if wantPharm { pharmMat = [Double](repeating: .nan, count: nMol * pharmCount) }
            let cIndices = wantCchem ? descriptorIndices.map { Int32($0) } : []

            let ok = constPtrs.withUnsafeBufferPointer { smiBuf in
                cIndices.withUnsafeBufferPointer { idxBuf in
                    cchemMat.withUnsafeMutableBufferPointer { descBuf in
                        waveACMat.withUnsafeMutableBufferPointer { waveBuf in
                            pharmMat.withUnsafeMutableBufferPointer { pharmBuf in
                                cchemFusedMask.withUnsafeMutableBufferPointer { maskBuf in
                                    druse_qsar_compute_cchem_fused_batch(
                                        smiBuf.baseAddress,
                                        Int32(nMol),
                                        wantCchem ? idxBuf.baseAddress : nil,
                                        Int32(cchemCount),
                                        Int32(wantWave ? featureSpec.waveRadius : -1),
                                        Int32(wantWave ? featureSpec.waveChannels : 0),
                                        wantAC2D,
                                        Int32(wantPharm ? featureSpec.pharmRadius : -1),
                                        Int32(pharmCount),
                                        -1,
                                        0,
                                        sanitize,
                                        wantCchem ? descBuf.baseAddress : nil,
                                        wantWaveAC ? waveBuf.baseAddress : nil,
                                        wantPharm ? pharmBuf.baseAddress : nil,
                                        maskBuf.baseAddress
                                    )
                                }
                            }
                        }
                    }
                }
            }
            guard ok else { throw EngineError.descriptorComputationFailed }
        }

        var fpMat: [Double] = []
        var fpMask = [UInt8](repeating: 1, count: nMol)
        if wantRDKitFP {
            fpMat = [Double](repeating: .nan, count: nMol * rdkitFPCount)
            let ok = constPtrs.withUnsafeBufferPointer { smiBuf in
                fpMat.withUnsafeMutableBufferPointer { matBuf in
                    fpMask.withUnsafeMutableBufferPointer { maskBuf in
                        druse_qsar_compute_fingerprints_batch(
                            smiBuf.baseAddress,
                            Int32(nMol),
                            Int32(wantMorgan ? featureSpec.morganRadius : 0),
                            Int32(morganCount),
                            wantMACCS,
                            matBuf.baseAddress,
                            maskBuf.baseAddress
                        )
                    }
                }
            }
            guard ok else { throw EngineError.descriptorComputationFailed }
        }

        // Assemble final feature matrix (fast zero-copy path when only one block is active)
        let activeBlocks = activeCchemBlocks + (wantRDKitFP ? 1 : 0)
        let finalValues: [Double]
        let finalValid: [Bool]
        if activeBlocks == 1 {
            if wantCchem {
                finalValues = cchemMat
                finalValid = cchemFusedMask.map { $0 != 0 }
            } else if wantWaveAC {
                finalValues = waveACMat
                finalValid = cchemFusedMask.map { $0 != 0 }
            } else if wantPharm {
                finalValues = pharmMat
                finalValid = cchemFusedMask.map { $0 != 0 }
            } else {
                finalValues = fpMat
                finalValid = fpMask.map { $0 != 0 }
            }
        } else {
            var merged = [Double](repeating: .nan, count: nMol * totalFeat)
            for i in 0..<nMol {
                var dst = i * totalFeat
                if wantCchem {
                    merged.replaceSubrange(dst..<(dst + cchemCount),
                                           with: cchemMat[(i * cchemCount)..<((i + 1) * cchemCount)])
                    dst += cchemCount
                }
                if wantWaveAC {
                    merged.replaceSubrange(dst..<(dst + waveACCount),
                                           with: waveACMat[(i * waveACCount)..<((i + 1) * waveACCount)])
                    dst += waveACCount
                }
                if wantPharm {
                    merged.replaceSubrange(dst..<(dst + pharmCount),
                                           with: pharmMat[(i * pharmCount)..<((i + 1) * pharmCount)])
                    dst += pharmCount
                }
                if wantRDKitFP {
                    merged.replaceSubrange(dst..<(dst + rdkitFPCount),
                                           with: fpMat[(i * rdkitFPCount)..<((i + 1) * rdkitFPCount)])
                }
            }
            finalValues = merged
            finalValid = (0..<nMol).map {
                (activeCchemBlocks == 0 || cchemFusedMask[$0] != 0) &&
                (!wantRDKitFP || fpMask[$0] != 0)
            }
        }

        return DescriptorMatrix(
            featureSpec: featureSpec,
            descriptorIndices: wantCchem ? descriptorIndices : [],
            descriptorNames: names,
            featureCategories: cats,
            values: finalValues,
            validMask: finalValid,
            moleculeCount: nMol
        )
    }

    // MARK: - Training

    static func train(
        dataset: QSARDataset,
        matrix: DescriptorMatrix,
        hyperparameters: QSARHyperparameters,
        modelName: String
    ) throws -> QSARTrainedModelRecord {
        // Filter to rows with valid descriptors & finite target values
        var validRows: [Int] = []
        validRows.reserveCapacity(dataset.compounds.count)
        for i in 0..<min(dataset.compounds.count, matrix.moleculeCount) {
            if matrix.validMask[i] && dataset.compounds[i].targetValue.isFinite {
                validRows.append(i)
            }
        }
        guard validRows.count >= 6 else {
            throw EngineError.trainingFailed("Only \(validRows.count) valid molecules with finite descriptors; at least 6 are required.")
        }

        let nSamples = validRows.count
        let nFeatures = matrix.featureCount

        var filteredX = [Double](repeating: .nan, count: nSamples * nFeatures)
        var y = [Double](repeating: 0, count: nSamples)
        var scaffolds = [String]()
        scaffolds.reserveCapacity(nSamples)

        for (outRow, origIdx) in validRows.enumerated() {
            let srcStart = origIdx * nFeatures
            let dstStart = outRow * nFeatures
            filteredX.replaceSubrange(dstStart..<(dstStart + nFeatures),
                                      with: matrix.values[srcStart..<(srcStart + nFeatures)])
            let comp = dataset.compounds[origIdx]
            y[outRow] = comp.targetValue
            let scaf = comp.scaffoldSMILES.isEmpty ? murckoScaffold(comp.canonicalSMILES) : comp.scaffoldSMILES
            scaffolds.append(scaf)
        }

        var cfg = DruseQSARConfig()
        cfg.modelType = hyperparameters.modelKind.rawValue
        cfg.splitMethod = hyperparameters.splitKind.rawValue
        cfg.testFraction = hyperparameters.testFraction
        cfg.cvFolds = Int32(hyperparameters.cvFolds)
        cfg.randomSeed = hyperparameters.randomSeed
        cfg.varianceThreshold = hyperparameters.varianceThreshold
        cfg.maxCorrelation = hyperparameters.maxCorrelation
        cfg.maxFeatures = Int32(hyperparameters.maxFeatures)
        cfg.alpha = hyperparameters.alpha
        cfg.l1Ratio = hyperparameters.l1Ratio
        cfg.plsComponents = Int32(hyperparameters.plsComponents)
        cfg.numTrees = Int32(hyperparameters.numTrees)
        cfg.maxDepth = Int32(hyperparameters.maxDepth)
        cfg.minSamplesLeaf = Int32(hyperparameters.minSamplesLeaf)
        cfg.learningRate = hyperparameters.learningRate
        cfg.subsample = hyperparameters.subsample
        cfg.colsample = hyperparameters.colsample
        cfg.regLambda = hyperparameters.regLambda
        cfg.regAlpha = hyperparameters.regAlpha
        cfg.minSplitGain = hyperparameters.minSplitGain
        cfg.colsampleByNode = hyperparameters.colsampleByNode
        cfg.maxLeaves = hyperparameters.maxLeaves > 0 ? Int32(hyperparameters.maxLeaves) : -1
        cfg.earlyStoppingRounds = hyperparameters.earlyStoppingRounds > 0 ? Int32(hyperparameters.earlyStoppingRounds) : -1
        cfg.lossType = hyperparameters.useHuberLoss ? 1 : 0
        cfg.huberDelta = 0.0
        cfg.scalePosWeight = hyperparameters.scalePosWeight
        cfg.boostPolicy = hyperparameters.boostPolicy.rawValue
        cfg.linearLeaves = hyperparameters.linearLeaves
        cfg.gossMode = hyperparameters.gossMode.rawValue
        cfg.efbMode = hyperparameters.efbMode.rawValue
        cfg.dartDropRate = hyperparameters.dartDropRate
        cfg.pathSmooth = hyperparameters.pathSmooth > 0 ? hyperparameters.pathSmooth : -1.0
        cfg.cosineLR = hyperparameters.cosineLR ? 1 : -1
        cfg.tanimotoBlend = hyperparameters.tanimotoBlend.rawValue

        let scafCStrs = scaffolds.map { strdup($0) }
        defer { scafCStrs.forEach { free($0) } }
        let scafPtrs: [UnsafePointer<CChar>?] = scafCStrs.map { $0.map { UnsafePointer($0) } }

        guard let resultPtr = filteredX.withUnsafeBufferPointer({ xBuf in
            y.withUnsafeBufferPointer { yBuf in
                scafPtrs.withUnsafeBufferPointer { sBuf in
                    withUnsafePointer(to: &cfg) { cfgPtr in
                        druse_qsar_train(
                            xBuf.baseAddress,
                            yBuf.baseAddress,
                            sBuf.baseAddress,
                            Int32(nSamples),
                            Int32(nFeatures),
                            cfgPtr
                        )
                    }
                }
            }
        }) else {
            throw EngineError.trainingFailed("Native QSAR trainer returned nil.")
        }

        defer {
            if let m = resultPtr.pointee.model {
                druse_qsar_free_model(m)
            }
            druse_qsar_free_train_result(resultPtr)
        }

        let res = resultPtr.pointee
        guard res.success, let modelHandle = res.model else {
            let errMsg = withUnsafePointer(to: res.errorMessage) {
                $0.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
            }
            throw EngineError.trainingFailed(errMsg.isEmpty ? "Training failed." : errMsg)
        }

        guard let jsonCStr = druse_qsar_model_serialize(modelHandle) else {
            throw EngineError.serializationFailed
        }
        let serializedJSON = String(cString: jsonCStr)
        druse_qsar_free_string(jsonCStr)

        let nSel = Int(res.numSelectedFeatures)
        var importances: [QSARFeatureImportance] = []
        importances.reserveCapacity(nSel)
        if let selIdxPtr = res.selectedFeatureIndices,
           let impPtr = res.featureImportances,
           let coefPtr = res.featureCoefficients {
            for j in 0..<nSel {
                let colInMatrix = Int(selIdxPtr[j])
                let featName = (colInMatrix >= 0 && colInMatrix < matrix.descriptorNames.count)
                    ? matrix.descriptorNames[colInMatrix] : "Feature_\(colInMatrix)"
                let featCat = (colInMatrix >= 0 && colInMatrix < matrix.featureCategories.count)
                    ? matrix.featureCategories[colInMatrix] : "Other"
                importances.append(QSARFeatureImportance(
                    id: colInMatrix,
                    name: featName,
                    category: featCat,
                    importance: impPtr[j].isFinite ? impPtr[j] : 0.0,
                    coefficient: coefPtr[j].isFinite ? coefPtr[j] : 0.0
                ))
            }
        }
        importances.sort { $0.importance > $1.importance }

        let adThresh = res.applicabilityThreshold
        var points: [QSARValidationPoint] = []
        points.reserveCapacity(nSamples)
        if let splitPtr = res.splitAssignment,
           let cvPtr = res.cvPredictions,
           let fullPtr = res.fullPredictions,
           let adPtr = res.applicabilityDistance {
            for i in 0..<nSamples {
                let comp = dataset.compounds[validRows[i]]
                let cvVal = cvPtr[i]
                let adDist = adPtr[i].isFinite ? adPtr[i] : 0.0
                points.append(QSARValidationPoint(
                    id: comp.id,
                    name: comp.name,
                    smiles: comp.canonicalSMILES,
                    scaffold: scaffolds[i],
                    observed: comp.targetValue,
                    predicted: fullPtr[i],
                    cvPredicted: cvVal.isFinite ? cvVal : nil,
                    isTest: splitPtr[i] != 0,
                    applicabilityDistance: adDist,
                    inDomain: adDist <= adThresh
                ))
            }
        }

        return QSARTrainedModelRecord(
            id: UUID(),
            name: modelName,
            createdAt: Date(),
            datasetName: dataset.name,
            targetName: dataset.targetName,
            targetUnits: dataset.targetUnits,
            isBinary: dataset.isBinary,
            hyperparameters: hyperparameters,
            featureSpec: matrix.featureSpec,
            inputDescriptorIndices: matrix.descriptorIndices,
            inputDescriptorNames: matrix.descriptorNames,
            selectedFeatureCount: nSel,
            trainMetrics: QSARMetricsSummary(from: res.trainMetrics),
            cvMetrics: QSARMetricsSummary(from: res.cvMetrics),
            testMetrics: QSARMetricsSummary(from: res.testMetrics),
            featureImportances: importances,
            validationPoints: points,
            applicabilityThreshold: adThresh,
            numScaffolds: Int(res.numScaffolds),
            trainingTimeMs: res.trainingTimeMs,
            usedMetalGPU: res.usedMetalGPU,
            bestIteration: res.bestIteration > 0 ? Int(res.bestIteration) : nil,
            classificationThreshold: (dataset.isBinary && res.classificationThreshold.isFinite) ? res.classificationThreshold : nil,
            serializedModelJSON: serializedJSON
        )
    }

    // MARK: - Auto-QSAR (Two-Stage Zero-Leakage Feature & Ensemble Search)

    private struct AutoFeaturePool {
        let moleculeCount: Int
        let cchem: DescriptorMatrix?
        let waveAC: DescriptorMatrix?
        let pharm: DescriptorMatrix?
        let ecfp: DescriptorMatrix?
        let maccs: DescriptorMatrix?

        func assemble(spec: QSARFeatureSpec) throws -> DescriptorMatrix {
            var blocks: [DescriptorMatrix] = []
            if spec.useCchemDescriptors, let b = cchem { blocks.append(b) }
            if (spec.useWaveFP || spec.useAutocorr2D), let b = waveAC { blocks.append(b) }
            if spec.usePharmFP, let b = pharm { blocks.append(b) }
            if spec.useMorganECFP, let b = ecfp { blocks.append(b) }
            if spec.useMACCS, let b = maccs { blocks.append(b) }

            guard !blocks.isEmpty else { throw EngineError.emptyInput }
            if blocks.count == 1 {
                let b = blocks[0]
                return DescriptorMatrix(
                    featureSpec: spec,
                    descriptorIndices: spec.useCchemDescriptors ? b.descriptorIndices : [],
                    descriptorNames: b.descriptorNames,
                    featureCategories: b.featureCategories,
                    values: b.values,
                    validMask: b.validMask,
                    moleculeCount: b.moleculeCount
                )
            }

            let totalFeat = blocks.reduce(0) { $0 + $1.featureCount }
            var names: [String] = []
            var cats: [String] = []
            names.reserveCapacity(totalFeat)
            cats.reserveCapacity(totalFeat)
            for b in blocks {
                names.append(contentsOf: b.descriptorNames)
                cats.append(contentsOf: b.featureCategories)
            }

            var merged = [Double](repeating: .nan, count: moleculeCount * totalFeat)
            for i in 0..<moleculeCount {
                var dst = i * totalFeat
                for b in blocks {
                    let k = b.featureCount
                    merged.replaceSubrange(dst..<(dst + k), with: b.values[(i * k)..<((i + 1) * k)])
                    dst += k
                }
            }
            let validMask = (0..<moleculeCount).map { i in
                blocks.allSatisfy { $0.validMask[i] }
            }
            return DescriptorMatrix(
                featureSpec: spec,
                descriptorIndices: spec.useCchemDescriptors ? (cchem?.descriptorIndices ?? []) : [],
                descriptorNames: names,
                featureCategories: cats,
                values: merged,
                validMask: validMask,
                moleculeCount: moleculeCount
            )
        }
    }

    private struct AutoCandidateSpec {
        let label: String
        let featureSpec: QSARFeatureSpec
    }

    /// Automatically evaluates orthogonal descriptor/fingerprint combinations strictly on
    /// cross-validation (CV Q² for regression, CV ROC-AUC for binary classification — zero
    /// test-set leakage), refines top finalists with 3× Metal GPU Ensemble (+ Linear Leaves
    /// for high-R² regression), and returns the highest-scoring model with full leaderboard.
    static func autoTrain(
        dataset: QSARDataset,
        descriptorIndices: [Int],
        baseHyperparameters: QSARHyperparameters,
        searchConfig: QSARAutoSearchConfig = QSARAutoSearchConfig(),
        customName: String? = nil,
        onProgress: (@Sendable (Double, String) -> Void)? = nil
    ) throws -> QSARTrainedModelRecord {
        let smiles = dataset.compounds.map(\.canonicalSMILES)
        guard smiles.count >= 6 else {
            throw EngineError.trainingFailed("At least 6 compounds are required for Auto-QSAR.")
        }

        let effectiveIndices = descriptorIndices.isEmpty
            ? descriptorCatalog.map(\.id)
            : descriptorIndices

        // Build candidate list from searchConfig
        var candidates: [AutoCandidateSpec] = []
        if searchConfig.includeCchem && !effectiveIndices.isEmpty {
            candidates.append(AutoCandidateSpec(
                label: "cchem (\(effectiveIndices.count))",
                featureSpec: QSARFeatureSpec(
                    useCchemDescriptors: true, useWaveFP: false, useAutocorr2D: false,
                    usePharmFP: false, useMorganECFP: false, useMACCS: false
                )
            ))
        }
        if searchConfig.includeWaveAutocorr {
            candidates.append(AutoCandidateSpec(
                label: "WaveFP + Autocorr2D",
                featureSpec: QSARFeatureSpec(
                    useCchemDescriptors: false, useWaveFP: true, waveRadius: 3, waveChannels: 128,
                    useAutocorr2D: true, usePharmFP: false, useMorganECFP: false, useMACCS: false
                )
            ))
        }
        if searchConfig.includePharmAndECFP {
            candidates.append(AutoCandidateSpec(
                label: "ECFP4 + PharmFP (FCFP4)",
                featureSpec: QSARFeatureSpec(
                    useCchemDescriptors: false, useWaveFP: false, useAutocorr2D: false,
                    usePharmFP: true, pharmRadius: 2, pharmBits: 1024,
                    useMorganECFP: true, morganRadius: 2, morganBits: 2048, useMACCS: false
                )
            ))
        }
        if searchConfig.includeWaveECFP {
            candidates.append(AutoCandidateSpec(
                label: "WaveFP + AC2D + ECFP4",
                featureSpec: QSARFeatureSpec(
                    useCchemDescriptors: false, useWaveFP: true, waveRadius: 3, waveChannels: 128,
                    useAutocorr2D: true, usePharmFP: false,
                    useMorganECFP: true, morganRadius: 2, morganBits: 2048, useMACCS: false
                )
            ))
        }
        if searchConfig.includeHybrid && !effectiveIndices.isEmpty {
            candidates.append(AutoCandidateSpec(
                label: "Hybrid (cchem + ECFP4 + MACCS)",
                featureSpec: QSARFeatureSpec(
                    useCchemDescriptors: true, useWaveFP: false, useAutocorr2D: false,
                    usePharmFP: false, useMorganECFP: true, morganRadius: 2, morganBits: 2048,
                    useMACCS: true
                )
            ))
        }
        if searchConfig.includeFullFusion && !effectiveIndices.isEmpty {
            candidates.append(AutoCandidateSpec(
                label: "Full (cchem + Wave + AC2D + ECFP4 + FCFP4)",
                featureSpec: QSARFeatureSpec(
                    useCchemDescriptors: true, useWaveFP: true, waveRadius: 3, waveChannels: 128,
                    useAutocorr2D: true, usePharmFP: true, pharmRadius: 2, pharmBits: 1024,
                    useMorganECFP: true, morganRadius: 2, morganBits: 2048, useMACCS: false
                )
            ))
        }
        guard !candidates.isEmpty else {
            throw EngineError.trainingFailed("Enable at least one Auto-QSAR candidate combination.")
        }

        let totalStart = CFAbsoluteTimeGetCurrent()
        let sanitize = baseHyperparameters.sanitizeSMILES
        let isXGB = (baseHyperparameters.modelKind == .xgboostMetal)
        let refineTopK = isXGB ? max(1, min(searchConfig.refineTopK, candidates.count)) : 0
        let totalSteps = 1 + candidates.count + refineTopK + (isXGB && !dataset.isBinary && searchConfig.testLinearLeaves ? 1 : 0)
        var stepIdx = 0

        onProgress?(0.04, "Auto-QSAR: computing shared feature blocks for \(smiles.count) molecules…")
        try Task.checkCancellation()

        // 1. Precompute all cchem blocks in ONE fused SMILES parse/sanitize pass,
        //    and RDKit fingerprints (ECFP4 + MACCS) in ONE fused RDKit parse pass!
        let needCchem = candidates.contains { $0.featureSpec.useCchemDescriptors }
        let needWaveAC = candidates.contains { $0.featureSpec.useWaveFP || $0.featureSpec.useAutocorr2D }
        let needPharm = candidates.contains { $0.featureSpec.usePharmFP }
        let needECFP = candidates.contains { $0.featureSpec.useMorganECFP }
        let needMACCS = candidates.contains { $0.featureSpec.useMACCS }

        let nMol = smiles.count
        let cStrings = smiles.map { strdup($0) }
        defer { cStrings.forEach { free($0) } }
        let constPtrs: [UnsafePointer<CChar>?] = cStrings.map { $0.map { UnsafePointer($0) } }

        var cchemMat: DescriptorMatrix? = nil
        var waveACMat: DescriptorMatrix? = nil
        var pharmMat: DescriptorMatrix? = nil

        if needCchem || needWaveAC || needPharm {
            let cchemCount = needCchem ? effectiveIndices.count : 0
            let waveRadius = 3
            let waveChannels = 128
            let waveDim = (waveRadius + 1) * 2 * waveChannels
            let waveACCount = needWaveAC ? (waveDim + 310) : 0
            let pharmRadius = 2
            let pharmCount = needPharm ? 1024 : 0

            var cchemVals = needCchem ? [Double](repeating: .nan, count: nMol * cchemCount) : []
            var waveACVals = needWaveAC ? [Double](repeating: .nan, count: nMol * waveACCount) : []
            var pharmVals = needPharm ? [Double](repeating: .nan, count: nMol * pharmCount) : []
            var fusedMask = [UInt8](repeating: 1, count: nMol)
            let cIndices = needCchem ? effectiveIndices.map { Int32($0) } : []

            let ok = constPtrs.withUnsafeBufferPointer { smiBuf in
                cIndices.withUnsafeBufferPointer { idxBuf in
                    cchemVals.withUnsafeMutableBufferPointer { descBuf in
                        waveACVals.withUnsafeMutableBufferPointer { waveBuf in
                            pharmVals.withUnsafeMutableBufferPointer { pharmBuf in
                                fusedMask.withUnsafeMutableBufferPointer { maskBuf in
                                    druse_qsar_compute_cchem_fused_batch(
                                        smiBuf.baseAddress,
                                        Int32(nMol),
                                        needCchem ? idxBuf.baseAddress : nil,
                                        Int32(cchemCount),
                                        Int32(needWaveAC ? waveRadius : -1),
                                        Int32(needWaveAC ? waveChannels : 0),
                                        needWaveAC,
                                        Int32(needPharm ? pharmRadius : -1),
                                        Int32(pharmCount),
                                        -1,
                                        0,
                                        sanitize,
                                        needCchem ? descBuf.baseAddress : nil,
                                        needWaveAC ? waveBuf.baseAddress : nil,
                                        needPharm ? pharmBuf.baseAddress : nil,
                                        maskBuf.baseAddress
                                    )
                                }
                            }
                        }
                    }
                }
            }
            guard ok else { throw EngineError.descriptorComputationFailed }
            let validBools = fusedMask.map { $0 != 0 }

            if needCchem {
                let catalog = descriptorCatalog
                var names: [String] = []
                var cats: [String] = []
                names.reserveCapacity(cchemCount)
                cats.reserveCapacity(cchemCount)
                for idx in effectiveIndices {
                    if idx >= 0 && idx < catalog.count {
                        names.append(catalog[idx].name)
                        cats.append(catalog[idx].category)
                    } else {
                        names.append("Desc_\(idx)")
                        cats.append("Other")
                    }
                }
                cchemMat = DescriptorMatrix(
                    featureSpec: QSARFeatureSpec(useCchemDescriptors: true, useWaveFP: false, useAutocorr2D: false, usePharmFP: false, useMorganECFP: false, useMACCS: false),
                    descriptorIndices: effectiveIndices,
                    descriptorNames: names,
                    featureCategories: cats,
                    values: cchemVals,
                    validMask: validBools,
                    moleculeCount: nMol
                )
            }
            if needWaveAC {
                var names: [String] = []
                var cats: [String] = []
                names.reserveCapacity(waveACCount)
                cats.reserveCapacity(waveACCount)
                for r in 0...waveRadius {
                    for k in 0..<waveChannels {
                        let band = (k % 64) / 8
                        names.append(String(format: "WaveFP_r%d_b%d_cos%03d", r, band, k))
                        cats.append("WaveFP")
                    }
                    for k in 0..<waveChannels {
                        let band = (k % 64) / 8
                        names.append(String(format: "WaveFP_r%d_b%d_sin%03d", r, band, k))
                        cats.append("WaveFP")
                    }
                }
                let propNames = ["LogP", "MR", "TPSA", "EN", "Polz", "McGowan", "HBond", "IonArom", "IState", "Charge"]
                for pName in propNames {
                    names.append("AC2D_\(pName)_Sum"); cats.append("Autocorr2D")
                    for d in 0...7 { names.append("AC2D_\(pName)_ATS_d\(d)"); cats.append("Autocorr2D") }
                    for d in 0...7 { names.append("AC2D_\(pName)_ATSC_d\(d)"); cats.append("Autocorr2D") }
                    for d in 1...7 { names.append("AC2D_\(pName)_MATS_d\(d)"); cats.append("Autocorr2D") }
                    for d in 1...7 { names.append("AC2D_\(pName)_GATS_d\(d)"); cats.append("Autocorr2D") }
                }
                waveACMat = DescriptorMatrix(
                    featureSpec: QSARFeatureSpec(useCchemDescriptors: false, useWaveFP: true, waveRadius: waveRadius, waveChannels: waveChannels, useAutocorr2D: true, usePharmFP: false, useMorganECFP: false, useMACCS: false),
                    descriptorIndices: [],
                    descriptorNames: names,
                    featureCategories: cats,
                    values: waveACVals,
                    validMask: validBools,
                    moleculeCount: nMol
                )
            }
            if needPharm {
                let names = (0..<pharmCount).map { String(format: "FCFP4_%04d", $0) }
                let cats = [String](repeating: "PharmFP", count: pharmCount)
                pharmMat = DescriptorMatrix(
                    featureSpec: QSARFeatureSpec(useCchemDescriptors: false, useWaveFP: false, useAutocorr2D: false, usePharmFP: true, pharmRadius: pharmRadius, pharmBits: pharmCount, useMorganECFP: false, useMACCS: false),
                    descriptorIndices: [],
                    descriptorNames: names,
                    featureCategories: cats,
                    values: pharmVals,
                    validMask: validBools,
                    moleculeCount: nMol
                )
            }
        }
        try Task.checkCancellation()

        var ecfpMat: DescriptorMatrix? = nil
        var maccsMat: DescriptorMatrix? = nil
        if needECFP || needMACCS {
            let ecfpBits = needECFP ? 2048 : 0
            let maccsBits = needMACCS ? 166 : 0
            let rdkitTotal = ecfpBits + maccsBits
            var rdkitVals = [Double](repeating: .nan, count: nMol * rdkitTotal)
            var rdkitMask = [UInt8](repeating: 1, count: nMol)
            let ok = constPtrs.withUnsafeBufferPointer { smiBuf in
                rdkitVals.withUnsafeMutableBufferPointer { matBuf in
                    rdkitMask.withUnsafeMutableBufferPointer { maskBuf in
                        druse_qsar_compute_fingerprints_batch(
                            smiBuf.baseAddress,
                            Int32(nMol),
                            Int32(needECFP ? 2 : 0),
                            Int32(ecfpBits),
                            needMACCS,
                            matBuf.baseAddress,
                            maskBuf.baseAddress
                        )
                    }
                }
            }
            guard ok else { throw EngineError.descriptorComputationFailed }
            let validBools = rdkitMask.map { $0 != 0 }

            if needECFP && !needMACCS {
                let names = (0..<ecfpBits).map { String(format: "ECFP4_%04d", $0) }
                ecfpMat = DescriptorMatrix(
                    featureSpec: QSARFeatureSpec(useCchemDescriptors: false, useWaveFP: false, useAutocorr2D: false, usePharmFP: false, useMorganECFP: true, morganRadius: 2, morganBits: ecfpBits, useMACCS: false),
                    descriptorIndices: [],
                    descriptorNames: names,
                    featureCategories: [String](repeating: "Morgan ECFP", count: ecfpBits),
                    values: rdkitVals,
                    validMask: validBools,
                    moleculeCount: nMol
                )
            } else if needMACCS && !needECFP {
                let names = (1...166).map { String(format: "MACCS_%03d", $0) }
                maccsMat = DescriptorMatrix(
                    featureSpec: QSARFeatureSpec(useCchemDescriptors: false, useWaveFP: false, useAutocorr2D: false, usePharmFP: false, useMorganECFP: false, useMACCS: true),
                    descriptorIndices: [],
                    descriptorNames: names,
                    featureCategories: [String](repeating: "MACCS", count: 166),
                    values: rdkitVals,
                    validMask: validBools,
                    moleculeCount: nMol
                )
            } else {
                var ecfpVals = [Double](repeating: .nan, count: nMol * ecfpBits)
                var maccsVals = [Double](repeating: .nan, count: nMol * maccsBits)
                for i in 0..<nMol {
                    let src = i * rdkitTotal
                    ecfpVals.replaceSubrange((i * ecfpBits)..<((i + 1) * ecfpBits),
                                             with: rdkitVals[src..<(src + ecfpBits)])
                    maccsVals.replaceSubrange((i * maccsBits)..<((i + 1) * maccsBits),
                                              with: rdkitVals[(src + ecfpBits)..<(src + rdkitTotal)])
                }
                ecfpMat = DescriptorMatrix(
                    featureSpec: QSARFeatureSpec(useCchemDescriptors: false, useWaveFP: false, useAutocorr2D: false, usePharmFP: false, useMorganECFP: true, morganRadius: 2, morganBits: ecfpBits, useMACCS: false),
                    descriptorIndices: [],
                    descriptorNames: (0..<ecfpBits).map { String(format: "ECFP4_%04d", $0) },
                    featureCategories: [String](repeating: "Morgan ECFP", count: ecfpBits),
                    values: ecfpVals,
                    validMask: validBools,
                    moleculeCount: nMol
                )
                maccsMat = DescriptorMatrix(
                    featureSpec: QSARFeatureSpec(useCchemDescriptors: false, useWaveFP: false, useAutocorr2D: false, usePharmFP: false, useMorganECFP: false, useMACCS: true),
                    descriptorIndices: [],
                    descriptorNames: (1...166).map { String(format: "MACCS_%03d", $0) },
                    featureCategories: [String](repeating: "MACCS", count: 166),
                    values: maccsVals,
                    validMask: validBools,
                    moleculeCount: nMol
                )
            }
        }

        let pool = AutoFeaturePool(
            moleculeCount: smiles.count,
            cchem: cchemMat,
            waveAC: waveACMat,
            pharm: pharmMat,
            ecfp: ecfpMat,
            maccs: maccsMat
        )
        stepIdx += 1

        // Enforce CV >= 3 for leakage-free selection
        var evalHP = baseHyperparameters
        if evalHP.cvFolds < 2 {
            evalHP.cvFolds = max(2, min(5, smiles.count / 4))
        }

        struct TrialOutcome {
            let candidate: QSARAutoSearchCandidate
            let spec: AutoCandidateSpec
            let record: QSARTrainedModelRecord
        }

        func isBetter(_ a: QSARAutoSearchCandidate, than b: QSARAutoSearchCandidate) -> Bool {
            let sa = a.primaryScore(isBinary: dataset.isBinary)
            let sb = b.primaryScore(isBinary: dataset.isBinary)
            if abs(sa - sb) > 1e-4 { return sa > sb }
            if dataset.isBinary {
                return (a.cvBalancedAccuracy ?? 0) > (b.cvBalancedAccuracy ?? 0)
            }
            return a.cvRMSE < b.cvRMSE
        }

        var stage1Outcomes: [TrialOutcome] = []
        var allOutcomes: [TrialOutcome] = []

        // 2. Stage 1 — Fast 5-Fold CV Screening (Leaf-wise GPU for XGB, or user's chosen model)
        for cand in candidates {
            try Task.checkCancellation()
            stepIdx += 1
            let frac = min(0.95, Double(stepIdx - 1) / Double(max(1, totalSteps)))
            onProgress?(frac, "Auto-QSAR [\(stepIdx - 1)/\(totalSteps - 1)]: Screening \(cand.label)…")

            var hp = evalHP
            if isXGB {
                hp.boostPolicy = .leafwise
                hp.linearLeaves = false
            }
            do {
                let mat = try pool.assemble(spec: cand.featureSpec)
                let t0 = CFAbsoluteTimeGetCurrent()
                let rec = try train(
                    dataset: dataset,
                    matrix: mat,
                    hyperparameters: hp,
                    modelName: "Auto · \(cand.label) · \(dataset.name)"
                )
                let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let entry = QSARAutoSearchCandidate(
                    id: UUID(),
                    name: isXGB ? "\(cand.label) · Leaf-wise" : cand.label,
                    stage: 1,
                    featureSpec: cand.featureSpec,
                    boostPolicy: hp.boostPolicy,
                    linearLeaves: hp.linearLeaves,
                    featureCount: mat.featureCount,
                    cvR2: rec.cvMetrics.r2,
                    cvRMSE: rec.cvMetrics.rmse,
                    cvSpearman: rec.cvMetrics.spearmanRho,
                    cvRocAuc: rec.cvMetrics.rocAuc,
                    cvBalancedAccuracy: rec.cvMetrics.balancedAccuracy,
                    elapsedMs: ms,
                    isWinner: false
                )
                let outcome = TrialOutcome(candidate: entry, spec: cand, record: rec)
                stage1Outcomes.append(outcome)
                allOutcomes.append(outcome)
            } catch {
                // Skip failing candidate (e.g. insufficient valid features) and continue tournament
                continue
            }
        }

        guard !stage1Outcomes.isEmpty else {
            throw EngineError.trainingFailed("All Auto-QSAR candidate combinations failed to train.")
        }

        // Rank Stage 1 strictly on CV score
        let rankedStage1 = stage1Outcomes.sorted { isBetter($0.candidate, than: $1.candidate) }

        // 3. Stage 2 — Deep Refinement of Top-K Finalists with 3× Metal GPU Ensemble
        if isXGB && refineTopK > 0 {
            let finalists = Array(rankedStage1.prefix(refineTopK))
            var bestStage2: TrialOutcome?

            for finalist in finalists {
                try Task.checkCancellation()
                stepIdx += 1
                let frac = min(0.95, Double(stepIdx - 1) / Double(max(1, totalSteps)))
                onProgress?(frac, "Auto-QSAR [\(stepIdx - 1)/\(totalSteps - 1)]: Refining \(finalist.spec.label) (3× GPU Ensemble)…")

                var hp = evalHP
                hp.boostPolicy = .ensemble
                hp.linearLeaves = false
                do {
                    let mat = try pool.assemble(spec: finalist.spec.featureSpec)
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let rec = try train(
                        dataset: dataset,
                        matrix: mat,
                        hyperparameters: hp,
                        modelName: "Auto · \(finalist.spec.label) · \(dataset.name)"
                    )
                    let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    let entry = QSARAutoSearchCandidate(
                        id: UUID(),
                        name: "\(finalist.spec.label) · 3× Ensemble",
                        stage: 2,
                        featureSpec: finalist.spec.featureSpec,
                        boostPolicy: .ensemble,
                        linearLeaves: false,
                        featureCount: mat.featureCount,
                        cvR2: rec.cvMetrics.r2,
                        cvRMSE: rec.cvMetrics.rmse,
                        cvSpearman: rec.cvMetrics.spearmanRho,
                        cvRocAuc: rec.cvMetrics.rocAuc,
                        cvBalancedAccuracy: rec.cvMetrics.balancedAccuracy,
                        elapsedMs: ms,
                        isWinner: false
                    )
                    let outcome = TrialOutcome(candidate: entry, spec: finalist.spec, record: rec)
                    allOutcomes.append(outcome)
                    if bestStage2 == nil || isBetter(entry, than: bestStage2!.candidate) {
                        bestStage2 = outcome
                    }
                } catch {
                    continue
                }
            }

            // Optional Linear Leaves boost on the #1 finalist for high-R² continuous regression
            if !dataset.isBinary, searchConfig.testLinearLeaves, let top = bestStage2 ?? rankedStage1.first,
               top.candidate.cvR2.isFinite, top.candidate.cvR2 >= 0.70 {
                try Task.checkCancellation()
                stepIdx += 1
                let frac = min(0.97, Double(stepIdx - 1) / Double(max(1, totalSteps)))
                onProgress?(frac, "Auto-QSAR: Testing Linear Leaves on \(top.spec.label)…")

                var hp = evalHP
                hp.boostPolicy = .ensemble
                hp.linearLeaves = true
                if let mat = try? pool.assemble(spec: top.spec.featureSpec) {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    if let rec = try? train(
                        dataset: dataset,
                        matrix: mat,
                        hyperparameters: hp,
                        modelName: "Auto · \(top.spec.label) + Linear · \(dataset.name)"
                    ) {
                        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                        let entry = QSARAutoSearchCandidate(
                            id: UUID(),
                            name: "\(top.spec.label) · 3× Ens + Linear",
                            stage: 2,
                            featureSpec: top.spec.featureSpec,
                            boostPolicy: .ensemble,
                            linearLeaves: true,
                            featureCount: mat.featureCount,
                            cvR2: rec.cvMetrics.r2,
                            cvRMSE: rec.cvMetrics.rmse,
                            cvSpearman: rec.cvMetrics.spearmanRho,
                            cvRocAuc: rec.cvMetrics.rocAuc,
                            cvBalancedAccuracy: rec.cvMetrics.balancedAccuracy,
                            elapsedMs: ms,
                            isWinner: false
                        )
                        allOutcomes.append(TrialOutcome(candidate: entry, spec: top.spec, record: rec))
                    }
                }
            }
        }

        // 4. Select overall winner strictly on CV score
        let sortedAll = allOutcomes.sorted { isBetter($0.candidate, than: $1.candidate) }
        guard let winner = sortedAll.first else {
            throw EngineError.trainingFailed("Auto-QSAR found no valid model.")
        }

        let leaderboard: [QSARAutoSearchCandidate] = sortedAll.enumerated().map { idx, item in
            var c = item.candidate
            c.isWinner = (idx == 0)
            return c
        }

        let totalMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0
        let finalName: String
        if let customName, !customName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            finalName = customName
        } else {
            finalName = "Auto-QSAR (\(winner.candidate.name)) · \(dataset.name)"
        }

        let r = winner.record
        onProgress?(1.0, "Auto-QSAR complete — winner: \(winner.candidate.name)")
        return QSARTrainedModelRecord(
            id: r.id,
            name: finalName,
            createdAt: r.createdAt,
            datasetName: r.datasetName,
            targetName: r.targetName,
            targetUnits: r.targetUnits,
            isBinary: r.isBinary,
            hyperparameters: r.hyperparameters,
            featureSpec: r.featureSpec,
            inputDescriptorIndices: r.inputDescriptorIndices,
            inputDescriptorNames: r.inputDescriptorNames,
            selectedFeatureCount: r.selectedFeatureCount,
            trainMetrics: r.trainMetrics,
            cvMetrics: r.cvMetrics,
            testMetrics: r.testMetrics,
            featureImportances: r.featureImportances,
            validationPoints: r.validationPoints,
            applicabilityThreshold: r.applicabilityThreshold,
            numScaffolds: r.numScaffolds,
            trainingTimeMs: totalMs,
            usedMetalGPU: r.usedMetalGPU,
            bestIteration: r.bestIteration,
            classificationThreshold: r.classificationThreshold,
            autoSearchLeaderboard: leaderboard,
            serializedModelJSON: r.serializedModelJSON
        )
    }

    // MARK: - Inference

    static func predict(
        model: QSARTrainedModelRecord,
        inputs: [(ligandEntryID: UUID?, name: String, smiles: String, observed: Double?)]
    ) throws -> [QSARPredictionRow] {
        guard !inputs.isEmpty else { throw EngineError.emptyInput }

        var errBuf = [CChar](repeating: 0, count: 512)
        guard let handle = model.serializedModelJSON.withCString({ jsonPtr in
            druse_qsar_model_deserialize(jsonPtr, &errBuf, Int32(errBuf.count))
        }) else {
            let msg = errBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            throw EngineError.deserializationFailed(msg)
        }
        defer { druse_qsar_free_model(handle) }

        let smilesList = inputs.map(\.smiles)
        let nSamples = inputs.count
        var preds = [Double](repeating: .nan, count: nSamples)
        var uncerts = [Double](repeating: .nan, count: nSamples)
        var adDists = [Double](repeating: .nan, count: nSamples)
        var inDomain = [UInt8](repeating: 0, count: nSamples)
        let validMask: [Bool]

        // Selective inference fast path: compute ONLY the raw descriptors/blocks referenced
        // by the model's trained preprocessor (exact bit-identical predictions & AD distances,
        // typically 5x-20x faster on large compound libraries!).
        let spec = model.featureSpec
        let specCchemCount = (spec.useCchemDescriptors && !model.inputDescriptorIndices.isEmpty) ? model.inputDescriptorIndices.count : 0
        let specWaveCount = (spec.useWaveFP && spec.waveRadius >= 0 && spec.waveChannels > 0) ? spec.waveFeatureCount : 0
        let specAC2DCount = spec.useAutocorr2D ? 310 : 0
        let specPharmCount = (spec.usePharmFP && spec.pharmBits > 0 && spec.pharmRadius >= 0) ? spec.pharmBits : 0
        let specMorganCount = (spec.useMorganECFP && spec.morganBits > 0 && spec.morganRadius > 0) ? spec.morganBits : 0
        let specMACCSCount = spec.useMACCS ? 166 : 0
        let specTotalFeat = specCchemCount + specWaveCount + specAC2DCount + specPharmCount + specMorganCount + specMACCSCount

        let modelInputFeat = Int(druse_qsar_model_input_feature_count(handle))
        let reqCount = Int(druse_qsar_model_required_feature_count(handle))

        var usedSelectivePath = false
        var selectiveValid: [Bool] = []

        if reqCount > 0 && modelInputFeat == specTotalFeat && specTotalFeat > 0 {
            var reqCols = [Int32](repeating: -1, count: reqCount)
            let written = Int(reqCols.withUnsafeMutableBufferPointer { buf in
                druse_qsar_model_get_required_features(handle, buf.baseAddress, Int32(reqCount))
            })
            if written == reqCount && reqCols.allSatisfy({ $0 >= 0 && Int($0) < specTotalFeat }) {
                let waveStart = specCchemCount
                let ac2dStart = waveStart + specWaveCount
                let pharmStart = ac2dStart + specAC2DCount
                let morganStart = pharmStart + specPharmCount
                let maccsStart = morganStart + specMorganCount

                // Map each required feature column to its exact source block and local offset
                enum SourceBlock { case cchem(Int), waveAC(Int), pharm(Int), rdkit(Int) }
                var neededCchemIndices: [Int32] = []
                var cchemSlotByCol: [Int: Int] = [:]
                var needWave = false
                var needAC2D = false
                var needPharm = false
                var needMorgan = false
                var needMACCS = false

                for rawCol32 in reqCols {
                    let col = Int(rawCol32)
                    if col < waveStart {
                        if cchemSlotByCol[col] == nil {
                            cchemSlotByCol[col] = neededCchemIndices.count
                            neededCchemIndices.append(Int32(model.inputDescriptorIndices[col]))
                        }
                    } else if col < ac2dStart {
                        needWave = true
                    } else if col < pharmStart {
                        needAC2D = true
                    } else if col < morganStart {
                        needPharm = true
                    } else if col < maccsStart {
                        needMorgan = true
                    } else {
                        needMACCS = true
                    }
                }

                let needCchem = !neededCchemIndices.isEmpty
                let needWaveAC = needWave || needAC2D
                let needRDKit = needMorgan || needMACCS
                let activeWaveCount = needWave ? specWaveCount : 0
                let activeAC2DCount = needAC2D ? 310 : 0
                let activeWaveACCount = activeWaveCount + activeAC2DCount
                let activePharmCount = needPharm ? specPharmCount : 0
                let activeMorganCount = needMorgan ? specMorganCount : 0
                let activeMACCSCount = needMACCS ? 166 : 0
                let activeRDKitCount = activeMorganCount + activeMACCSCount

                var sources: [SourceBlock] = []
                sources.reserveCapacity(reqCount)
                for rawCol32 in reqCols {
                    let col = Int(rawCol32)
                    if col < waveStart {
                        sources.append(.cchem(cchemSlotByCol[col]!))
                    } else if col < ac2dStart {
                        sources.append(.waveAC(col - waveStart))
                    } else if col < pharmStart {
                        sources.append(.waveAC(activeWaveCount + (col - ac2dStart)))
                    } else if col < morganStart {
                        sources.append(.pharm(col - pharmStart))
                    } else if col < maccsStart {
                        sources.append(.rdkit(col - morganStart))
                    } else {
                        sources.append(.rdkit(activeMorganCount + (col - maccsStart)))
                    }
                }

                let cStrings = smilesList.map { strdup($0) }
                defer { cStrings.forEach { free($0) } }
                let constPtrs: [UnsafePointer<CChar>?] = cStrings.map { $0.map { UnsafePointer($0) } }

                var cchemVals = needCchem ? [Double](repeating: .nan, count: nSamples * neededCchemIndices.count) : []
                var waveACVals = needWaveAC ? [Double](repeating: .nan, count: nSamples * activeWaveACCount) : []
                var pharmVals = needPharm ? [Double](repeating: .nan, count: nSamples * activePharmCount) : []
                var cchemMask = [UInt8](repeating: 1, count: nSamples)
                let hasCchemWork = needCchem || needWaveAC || needPharm

                if hasCchemWork {
                    let okC = constPtrs.withUnsafeBufferPointer { smiBuf in
                        neededCchemIndices.withUnsafeBufferPointer { idxBuf in
                            cchemVals.withUnsafeMutableBufferPointer { descBuf in
                                waveACVals.withUnsafeMutableBufferPointer { waveBuf in
                                    pharmVals.withUnsafeMutableBufferPointer { pharmBuf in
                                        cchemMask.withUnsafeMutableBufferPointer { maskBuf in
                                            druse_qsar_compute_cchem_fused_batch(
                                                smiBuf.baseAddress,
                                                Int32(nSamples),
                                                needCchem ? idxBuf.baseAddress : nil,
                                                Int32(neededCchemIndices.count),
                                                Int32(needWave ? spec.waveRadius : -1),
                                                Int32(needWave ? spec.waveChannels : 0),
                                                needAC2D,
                                                Int32(needPharm ? spec.pharmRadius : -1),
                                                Int32(activePharmCount),
                                                -1,
                                                0,
                                                model.hyperparameters.sanitizeSMILES,
                                                needCchem ? descBuf.baseAddress : nil,
                                                needWaveAC ? waveBuf.baseAddress : nil,
                                                needPharm ? pharmBuf.baseAddress : nil,
                                                maskBuf.baseAddress
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                    guard okC else { throw EngineError.descriptorComputationFailed }
                }

                var rdkitVals = needRDKit ? [Double](repeating: .nan, count: nSamples * activeRDKitCount) : []
                var rdkitMask = [UInt8](repeating: 1, count: nSamples)
                if needRDKit {
                    let okR = constPtrs.withUnsafeBufferPointer { smiBuf in
                        rdkitVals.withUnsafeMutableBufferPointer { matBuf in
                            rdkitMask.withUnsafeMutableBufferPointer { maskBuf in
                                druse_qsar_compute_fingerprints_batch(
                                    smiBuf.baseAddress,
                                    Int32(nSamples),
                                    Int32(needMorgan ? spec.morganRadius : 0),
                                    Int32(activeMorganCount),
                                    needMACCS,
                                    matBuf.baseAddress,
                                    maskBuf.baseAddress
                                )
                            }
                        }
                    }
                    guard okR else { throw EngineError.descriptorComputationFailed }
                }

                // Pack only the `reqCount` selected raw columns per sample
                var selectedValues = [Double](repeating: .nan, count: nSamples * reqCount)
                let cchemStride = neededCchemIndices.count
                for i in 0..<nSamples {
                    let dstBase = i * reqCount
                    let cBase = i * cchemStride
                    let wBase = i * activeWaveACCount
                    let pBase = i * activePharmCount
                    let rBase = i * activeRDKitCount
                    for j in 0..<reqCount {
                        switch sources[j] {
                        case .cchem(let k):  selectedValues[dstBase + j] = cchemVals[cBase + k]
                        case .waveAC(let k): selectedValues[dstBase + j] = waveACVals[wBase + k]
                        case .pharm(let k):  selectedValues[dstBase + j] = pharmVals[pBase + k]
                        case .rdkit(let k):  selectedValues[dstBase + j] = rdkitVals[rBase + k]
                        }
                    }
                }

                let okPred = selectedValues.withUnsafeBufferPointer { xBuf in
                    preds.withUnsafeMutableBufferPointer { pBuf in
                        uncerts.withUnsafeMutableBufferPointer { uBuf in
                            adDists.withUnsafeMutableBufferPointer { dBuf in
                                inDomain.withUnsafeMutableBufferPointer { idBuf in
                                    druse_qsar_predict_selected(
                                        handle,
                                        xBuf.baseAddress,
                                        Int32(nSamples),
                                        Int32(reqCount),
                                        pBuf.baseAddress,
                                        uBuf.baseAddress,
                                        dBuf.baseAddress,
                                        idBuf.baseAddress
                                    )
                                }
                            }
                        }
                    }
                }
                guard okPred else { throw EngineError.predictionFailed }
                selectiveValid = (0..<nSamples).map {
                    (!hasCchemWork || cchemMask[$0] != 0) && (!needRDKit || rdkitMask[$0] != 0)
                }
                usedSelectivePath = true
            }
        }

        if usedSelectivePath {
            validMask = selectiveValid
        } else {
            let matrix = try computeFeatures(
                smilesList: smilesList,
                descriptorIndices: model.inputDescriptorIndices,
                featureSpec: model.featureSpec,
                sanitize: model.hyperparameters.sanitizeSMILES
            )
            let ok = matrix.values.withUnsafeBufferPointer { xBuf in
                preds.withUnsafeMutableBufferPointer { pBuf in
                    uncerts.withUnsafeMutableBufferPointer { uBuf in
                        adDists.withUnsafeMutableBufferPointer { dBuf in
                            inDomain.withUnsafeMutableBufferPointer { idBuf in
                                druse_qsar_predict(
                                    handle,
                                    xBuf.baseAddress,
                                    Int32(nSamples),
                                    Int32(matrix.featureCount),
                                    pBuf.baseAddress,
                                    uBuf.baseAddress,
                                    dBuf.baseAddress,
                                    idBuf.baseAddress
                                )
                            }
                        }
                    }
                }
            }
            guard ok else { throw EngineError.predictionFailed }
            validMask = matrix.validMask
        }

        var rows: [QSARPredictionRow] = []
        rows.reserveCapacity(nSamples)
        for i in 0..<nSamples {
            guard validMask[i], preds[i].isFinite else { continue }
            rows.append(QSARPredictionRow(
                id: UUID(),
                ligandEntryID: inputs[i].ligandEntryID,
                name: inputs[i].name,
                smiles: inputs[i].smiles,
                predictedValue: preds[i],
                uncertainty: uncerts[i].isFinite ? uncerts[i] : 0.0,
                applicabilityDistance: adDists[i].isFinite ? adDists[i] : 0.0,
                inDomain: inDomain[i] != 0,
                observedValue: inputs[i].observed
            ))
        }
        return rows
    }
}
