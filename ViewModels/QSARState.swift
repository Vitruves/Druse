// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Observation
import AppKit
import UniformTypeIdentifiers

enum QSARStudioTab: String, CaseIterable, Identifiable, Sendable {
    case dataset = "Dataset"
    case descriptors = "Descriptors"
    case train = "Train & Validate"
    case predict = "Predict"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .dataset:     "tablecells"
        case .descriptors: "slider.horizontal.3"
        case .train:       "cpu"
        case .predict:     "wand.and.stars"
        }
    }
}

enum QSARFetchSheetKind: String, Identifiable, Sendable {
    case chembl
    case wikipedia
    case moleculeNet
    case ligandDatabase
    case csvImport

    var id: String { rawValue }
}

@Observable
@MainActor
final class QSARState {
    // MARK: - Navigation & UI State

    var activeTab: QSARStudioTab = .dataset
    var activeFetchSheet: QSARFetchSheetKind?

    // MARK: - Datasets

    var datasets: [QSARDataset] = []
    var selectedDatasetID: UUID?

    var selectedDataset: QSARDataset? {
        guard let id = selectedDatasetID else { return datasets.first }
        return datasets.first { $0.id == id }
    }

    // MARK: - Descriptor Selection & Cached Matrix

    let catalog: [QSARDescriptorMeta] = QSAREngine.descriptorCatalog
    let categories: [String] = QSAREngine.descriptorCategories

    var selectedCategories: Set<String>
    var customExcludedDescriptorIDs: Set<Int> = []
    var featureSpec = QSARFeatureSpec.recommended

    enum FeaturePreset: String, CaseIterable, Identifiable {
        case recommended = "Recommended (WaveFP + AC2D + ECFP4)"
        case waveAutocorr = "Fast ADME (WaveFP + Autocorr2D)"
        case waveOnly = "WaveFP Only (1024d)"
        case autocorrOnly = "Autocorr2D Only (310d)"
        case pharmOnly = "PharmFP / FCFP4 (1024-bit)"
        case cchemOnly = "cchem (All 2D)"
        case fingerprintsOnly = "ECFP4 + MACCS"
        case hybrid = "Full Hybrid (cchem + ECFP4)"
        var id: String { rawValue }
    }

    /// Contextual best-method recommendation based on the active dataset.
    var recommendedPreset: FeaturePreset {
        guard let ds = selectedDataset else { return .recommended }
        if ds.isBinary { return .recommended }
        let hint = "\(ds.name) \(ds.targetName)".lowercased()
        let isPhysChem = hint.contains("esol") || hint.contains("solub") || hint.contains("logs") ||
                         hint.contains("freesolv") || hint.contains("hydrat") ||
                         hint.contains("melting") || hint.contains("boiling")
        return isPhysChem ? .waveAutocorr : .recommended
    }

    var recommendedTitle: String {
        switch recommendedPreset {
        case .waveAutocorr:
            "WaveFP (1024d) + Autocorr2D (310d) · XGBoost Metal 3×"
        default:
            "WaveFP (1024d) + Autocorr2D (310d) + ECFP4 · XGBoost Metal 3×"
        }
    }

    var recommendedRationale: String {
        switch recommendedPreset {
        case .waveAutocorr:
            "Pure-C continuous Kuramoto wave interference + bit-parallel 2D autocorrelations — ~10× faster featurization than \(QSAREngine.descriptorCatalog.count) descriptors and strong accuracy on solubility/solvation (ESOL R² ≈ 0.895)."
        default:
            "Combines continuous multi-octave WaveFP bioisostere fields, 310 bit-parallel 2D autocorrelations, and ECFP4 substructure bits (with automatic Tanimoto blend) for optimal scaffold-split binding & ADME generalization."
        }
    }

    var isUsingRecommendedSpec: Bool {
        switch recommendedPreset {
        case .waveAutocorr:
            return !featureSpec.useCchemDescriptors && featureSpec.useWaveFP &&
                   featureSpec.useAutocorr2D && !featureSpec.useMorganECFP && !featureSpec.useMACCS
        default:
            return !featureSpec.useCchemDescriptors && featureSpec.useWaveFP &&
                   featureSpec.useAutocorr2D && featureSpec.useMorganECFP
        }
    }

    func applyRecommendedMethod() {
        applyFeaturePreset(recommendedPreset)
        hyperparameters.applyDefaults(for: .xgboostMetal)
        hyperparameters.boostPolicy = .ensemble
        hyperparameters.splitKind = .scaffold
    }

    func applyFeaturePreset(_ preset: FeaturePreset) {
        switch preset {
        case .recommended:
            featureSpec.useCchemDescriptors = false
            featureSpec.useWaveFP = true
            featureSpec.waveRadius = 3
            featureSpec.waveChannels = 128
            featureSpec.useAutocorr2D = true
            featureSpec.usePharmFP = false
            featureSpec.useMorganECFP = true
            featureSpec.morganRadius = 2
            featureSpec.morganBits = 2048
            featureSpec.useMACCS = false
        case .waveAutocorr:
            featureSpec.useCchemDescriptors = false
            featureSpec.useWaveFP = true
            featureSpec.waveRadius = 3
            featureSpec.waveChannels = 128
            featureSpec.useAutocorr2D = true
            featureSpec.usePharmFP = false
            featureSpec.useMorganECFP = false
            featureSpec.useMACCS = false
        case .waveOnly:
            featureSpec.useCchemDescriptors = false
            featureSpec.useWaveFP = true
            featureSpec.waveRadius = 3
            featureSpec.waveChannels = 128
            featureSpec.useAutocorr2D = false
            featureSpec.usePharmFP = false
            featureSpec.useMorganECFP = false
            featureSpec.useMACCS = false
        case .autocorrOnly:
            featureSpec.useCchemDescriptors = false
            featureSpec.useWaveFP = false
            featureSpec.useAutocorr2D = true
            featureSpec.usePharmFP = false
            featureSpec.useMorganECFP = false
            featureSpec.useMACCS = false
        case .pharmOnly:
            featureSpec.useCchemDescriptors = false
            featureSpec.useWaveFP = false
            featureSpec.useAutocorr2D = false
            featureSpec.usePharmFP = true
            featureSpec.pharmRadius = 2
            featureSpec.pharmBits = 1024
            featureSpec.useMorganECFP = false
            featureSpec.useMACCS = false
        case .cchemOnly:
            featureSpec.useCchemDescriptors = true
            featureSpec.useWaveFP = false
            featureSpec.useAutocorr2D = false
            featureSpec.usePharmFP = false
            featureSpec.useMorganECFP = false
            featureSpec.useMACCS = false
        case .fingerprintsOnly:
            featureSpec.useCchemDescriptors = false
            featureSpec.useWaveFP = false
            featureSpec.useAutocorr2D = false
            featureSpec.usePharmFP = false
            featureSpec.useMorganECFP = true
            featureSpec.morganRadius = 2
            featureSpec.morganBits = 2048
            featureSpec.useMACCS = true
        case .hybrid:
            featureSpec.useCchemDescriptors = true
            featureSpec.useWaveFP = false
            featureSpec.useAutocorr2D = false
            featureSpec.usePharmFP = false
            featureSpec.useMorganECFP = true
            featureSpec.morganRadius = 2
            featureSpec.morganBits = 2048
            featureSpec.useMACCS = false
        }
        invalidateDescriptorCache()
    }

    var totalActiveFeatureCount: Int {
        (featureSpec.useCchemDescriptors ? selectedDescriptorIndices.count : 0) +
        featureSpec.fingerprintFeatureCount
    }

    /// Cached computed descriptor matrix for `(datasetID, descriptorIndices, sanitize)`.
    @ObservationIgnored private var cachedMatrixKey: String?
    @ObservationIgnored var cachedMatrix: QSAREngine.DescriptorMatrix?
    var lastDescriptorComputeMs: Double = 0
    var computedValidCount: Int = 0
    var computedFeatureCount: Int = 0

    // MARK: - Training & Models

    var trainingMode: QSARTrainingMode = .auto
    var autoSearchConfig = QSARAutoSearchConfig()
    var hyperparameters = QSARHyperparameters()
    var trainedModels: [QSARTrainedModelRecord] = []
    var selectedModelID: UUID?

    func customizeFromModel(_ record: QSARTrainedModelRecord) {
        trainingMode = .custom
        featureSpec = record.featureSpec
        hyperparameters = record.hyperparameters
        invalidateDescriptorCache()
        statusMessage = "Loaded '\(record.name)' settings into Custom mode"
    }

    var selectedModel: QSARTrainedModelRecord? {
        guard let id = selectedModelID else { return trainedModels.first }
        return trainedModels.first { $0.id == id }
    }

    // MARK: - Prediction State

    var predictionInputSMILES: String = ""
    var predictions: [QSARPredictionRow] = []

    // MARK: - Busy / Progress / Status

    var isBusy: Bool = false
    var statusMessage: String = ""
    var progressValue: Double? = nil
    var errorMessage: String? = nil

    @ObservationIgnored private var activeTask: Task<Void, Never>?
    @ObservationIgnored private var taskGeneration: Int = 0

    init() {
        self.selectedCategories = Set(QSAREngine.descriptorCategories)
    }

    // MARK: - Computed Descriptor Selection

    var selectedDescriptorIndices: [Int] {
        catalog.compactMap { meta in
            guard selectedCategories.contains(meta.category),
                  !customExcludedDescriptorIDs.contains(meta.id) else { return nil }
            return meta.id
        }
    }

    func descriptors(in category: String) -> [QSARDescriptorMeta] {
        catalog.filter { $0.category == category }
    }

    func countSelected(in category: String) -> Int {
        guard selectedCategories.contains(category) else { return 0 }
        return catalog.reduce(0) { acc, meta in
            acc + (meta.category == category && !customExcludedDescriptorIDs.contains(meta.id) ? 1 : 0)
        }
    }

    func selectAllCategories() {
        selectedCategories = Set(categories)
        customExcludedDescriptorIDs.removeAll()
    }

    func clearAllCategories() {
        selectedCategories.removeAll()
    }

    func cancelActiveTask() {
        taskGeneration &+= 1
        activeTask?.cancel()
        activeTask = nil
        isBusy = false
        progressValue = nil
        statusMessage = "Cancelled"
    }

    // MARK: - Dataset Management

    func addDataset(_ dataset: QSARDataset) {
        datasets.insert(dataset, at: 0)
        selectedDatasetID = dataset.id
        errorMessage = nil
        invalidateDescriptorCache()
        activeTab = .dataset
    }

    func removeDataset(id: UUID) {
        datasets.removeAll { $0.id == id }
        if selectedDatasetID == id {
            selectedDatasetID = datasets.first?.id
            invalidateDescriptorCache()
        }
    }

    func removeModel(id: UUID) {
        trainedModels.removeAll { $0.id == id }
        if selectedModelID == id {
            selectedModelID = trainedModels.first?.id
        }
    }

    func invalidateDescriptorCache() {
        cachedMatrixKey = nil
        cachedMatrix = nil
        computedValidCount = 0
        computedFeatureCount = 0
        lastDescriptorComputeMs = 0
    }

    private func makeMatrixCacheKey(datasetID: UUID, indices: [Int], spec: QSARFeatureSpec, sanitize: Bool) -> String {
        var h = Hasher()
        h.combine(indices.count)
        for idx in indices { h.combine(idx) }
        let idxHash = h.finalize()
        return "\(datasetID.uuidString)_\(indices.count)_\(idxHash)_\(spec.useCchemDescriptors)_\(spec.useWaveFP)_\(spec.waveRadius)_\(spec.waveChannels)_\(spec.useAutocorr2D)_\(spec.usePharmFP)_\(spec.pharmRadius)_\(spec.pharmBits)_\(spec.useMorganECFP)_\(spec.morganRadius)_\(spec.morganBits)_\(spec.useMACCS)_\(sanitize)"
    }

    // MARK: - Remote Fetchers

    func fetchChEMBL(target: ChEMBLTargetHit, metric: ChEMBLActivityMetric, maxRecords: Int) {
        activeTask?.cancel()
        taskGeneration &+= 1
        let gen = taskGeneration
        isBusy = true
        errorMessage = nil
        progressValue = 0
        statusMessage = "Fetching \(target.id) from ChEMBL…"

        activeTask = Task {
            defer {
                if taskGeneration == gen {
                    isBusy = false
                    progressValue = nil
                }
            }
            do {
                let ds = try await QSARDatasetService.shared.fetchChEMBLDataset(
                    target: target,
                    metric: metric,
                    maxRecords: maxRecords
                ) { done, total in
                    Task { @MainActor in
                        guard self.taskGeneration == gen else { return }
                        self.progressValue = total > 0 ? min(1.0, Double(done) / Double(total)) : nil
                        self.statusMessage = "Fetched \(done) / \(total) ChEMBL records…"
                    }
                }
                guard !Task.isCancelled, taskGeneration == gen else { return }
                addDataset(ds)
                statusMessage = "Loaded \(ds.compounds.count) unique compounds from \(target.id)"
            } catch is CancellationError {
                if taskGeneration == gen { statusMessage = "ChEMBL fetch cancelled" }
            } catch {
                if taskGeneration == gen {
                    errorMessage = error.localizedDescription
                    statusMessage = "ChEMBL fetch failed"
                }
            }
        }
    }

    func fetchWikipedia(source: WikipediaSourceHit, property: WikipediaProperty, maxPages: Int) {
        activeTask?.cancel()
        taskGeneration &+= 1
        let gen = taskGeneration
        isBusy = true
        errorMessage = nil
        progressValue = 0
        statusMessage = "Scanning Wikipedia '\(source.title)'…"

        activeTask = Task {
            defer {
                if taskGeneration == gen {
                    isBusy = false
                    progressValue = nil
                }
            }
            do {
                let ds = try await QSARDatasetService.shared.fetchWikipediaDataset(
                    source: source,
                    property: property,
                    maxPages: maxPages
                ) { done, total in
                    Task { @MainActor in
                        guard self.taskGeneration == gen else { return }
                        self.progressValue = total > 0 ? min(1.0, Double(done) / Double(total)) : nil
                        self.statusMessage = "Parsed \(done) / \(total) Wikipedia articles…"
                    }
                }
                guard !Task.isCancelled, taskGeneration == gen else { return }
                addDataset(ds)
                statusMessage = "Extracted \(ds.compounds.count) compounds from Wikipedia"
            } catch is CancellationError {
                if taskGeneration == gen { statusMessage = "Wikipedia fetch cancelled" }
            } catch {
                if taskGeneration == gen {
                    errorMessage = error.localizedDescription
                    statusMessage = "Wikipedia fetch failed"
                }
            }
        }
    }

    func fetchMoleculeNet(_ benchmark: MoleculeNetBenchmark) {
        activeTask?.cancel()
        taskGeneration &+= 1
        let gen = taskGeneration
        isBusy = true
        errorMessage = nil
        progressValue = 0
        statusMessage = "Loading MoleculeNet \(benchmark.title)…"

        activeTask = Task {
            defer {
                if taskGeneration == gen {
                    isBusy = false
                    progressValue = nil
                }
            }
            do {
                let ds = try await QSARDatasetService.shared.fetchMoleculeNetBenchmark(benchmark) { done, total in
                    Task { @MainActor in
                        guard self.taskGeneration == gen else { return }
                        self.progressValue = total > 0 ? min(1.0, Double(done) / Double(total)) : nil
                        self.statusMessage = "Canonicalizing \(done) / \(total) molecules…"
                    }
                }
                guard !Task.isCancelled, taskGeneration == gen else { return }
                addDataset(ds)
                statusMessage = "Loaded \(ds.compounds.count) compounds from \(benchmark.title)"
            } catch is CancellationError {
                if taskGeneration == gen { statusMessage = "Download cancelled" }
            } catch {
                if taskGeneration == gen {
                    errorMessage = error.localizedDescription
                    statusMessage = "MoleculeNet download failed"
                }
            }
        }
    }

    func importDatabaseFile(url: URL, options: QSARDatasetService.FileImportOptions) {
        activeTask?.cancel()
        taskGeneration &+= 1
        let gen = taskGeneration
        isBusy = true
        errorMessage = nil
        progressValue = 0
        statusMessage = "Streaming \(url.lastPathComponent) (\(options.format.rawValue))…"

        activeTask = Task {
            defer {
                if taskGeneration == gen {
                    isBusy = false
                    progressValue = nil
                }
            }
            do {
                let ds = try await Task.detached(priority: .userInitiated) {
                    try QSARDatasetService.loadDatabaseFile(url: url, options: options) { bytesRead, totalBytes, loadedCount in
                        let frac = totalBytes > 0 ? min(1.0, Double(bytesRead) / Double(totalBytes)) : 0
                        let mbRead = Double(bytesRead) / 1_048_576.0
                        let mbTotal = Double(totalBytes) / 1_048_576.0
                        Task { @MainActor in
                            guard self.taskGeneration == gen else { return }
                            self.progressValue = frac
                            self.statusMessage = String(
                                format: "Importing %@: %.1f / %.1f MB (%d compounds)…",
                                url.lastPathComponent, mbRead, mbTotal, loadedCount
                            )
                        }
                    }
                }.value
                guard !Task.isCancelled, taskGeneration == gen else { return }
                addDataset(ds)
                statusMessage = "Imported \(ds.compounds.count) compounds from \(url.lastPathComponent) (\(options.format.rawValue))"
                ActivityLog.shared.success("[QSAR] \(statusMessage)", category: .molecule)
            } catch is CancellationError {
                if taskGeneration == gen { statusMessage = "Database import cancelled" }
            } catch {
                if taskGeneration == gen {
                    errorMessage = error.localizedDescription
                    statusMessage = "Database import failed"
                }
            }
        }
    }

    // MARK: - Import from Druse Ligand Database

    enum LigandDBTargetOption: Hashable, Identifiable, Sendable {
        case pKi
        case pIC50
        case ki
        case dockingScore
        case userProperty(String)

        var id: String { title }

        var title: String {
            switch self {
            case .pKi:                  "Experimental pKi"
            case .pIC50:                "Experimental pIC50 (from IC50 nM)"
            case .ki:                   "Experimental Ki (nM)"
            case .dockingScore:         "Docking Score (Batch)"
            case .userProperty(let k):  "Property: \(k)"
            }
        }

        var units: String {
            switch self {
            case .pKi:          "pKi"
            case .pIC50:        "pIC50"
            case .ki:           "nM"
            case .dockingScore: "kcal/mol"
            case .userProperty: ""
            }
        }
    }

    func availableLigandDBTargets(from viewModel: AppViewModel) -> [(option: LigandDBTargetOption, count: Int)] {
        let entries = viewModel.ligandDB.entries
        var result: [(LigandDBTargetOption, Int)] = []

        let pKiCount = entries.filter { $0.pKi != nil && !$0.smiles.isEmpty }.count
        if pKiCount > 0 { result.append((.pKi, pKiCount)) }

        let ic50Count = entries.filter { ($0.ic50 ?? 0) > 0 && !$0.smiles.isEmpty }.count
        if ic50Count > 0 { result.append((.pIC50, ic50Count)) }

        let kiCount = entries.filter { ($0.ki ?? 0) > 0 && !$0.smiles.isEmpty }.count
        if kiCount > 0 { result.append((.ki, kiCount)) }

        let batchScores = Dictionary(
            viewModel.docking.batchResults.compactMap { br -> (String, Double)? in
                guard let best = br.results.map(\.energy).min() else { return nil }
                return (br.ligandName, Double(best))
            },
            uniquingKeysWith: { min($0, $1) }
        )
        let dockedCount = entries.filter { batchScores[$0.name] != nil && !$0.smiles.isEmpty }.count
        if dockedCount > 0 { result.append((.dockingScore, dockedCount)) }

        // Discover numeric userProperties
        var propCounts: [String: Int] = [:]
        for entry in entries where !entry.smiles.isEmpty {
            for (k, v) in entry.userProperties {
                if let d = Double(v.trimmingCharacters(in: .whitespaces)), d.isFinite {
                    propCounts[k, default: 0] += 1
                }
            }
        }
        for (k, c) in propCounts.sorted(by: { $0.key < $1.key }) where c >= 2 {
            result.append((.userProperty(k), c))
        }
        return result
    }

    func importFromLigandDatabase(viewModel: AppViewModel, target: LigandDBTargetOption) {
        let entries = viewModel.ligandDB.entries
        let batchScores = Dictionary(
            viewModel.docking.batchResults.compactMap { br -> (String, Double)? in
                guard let best = br.results.map(\.energy).min() else { return nil }
                return (br.ligandName, Double(best))
            },
            uniquingKeysWith: { min($0, $1) }
        )

        var rawItems: [(name: String, smiles: String, y: Double, id: String)] = []
        for entry in entries {
            let smi = entry.smiles.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !smi.isEmpty else { continue }
            let y: Double?
            switch target {
            case .pKi:
                y = entry.pKi.map { Double($0) }
            case .pIC50:
                if let ic50 = entry.ic50, ic50 > 0 {
                    y = 9.0 - log10(Double(ic50))
                } else { y = nil }
            case .ki:
                y = entry.ki.map { Double($0) }
            case .dockingScore:
                y = batchScores[entry.name]
            case .userProperty(let key):
                y = entry.userProperties[key].flatMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            }
            if let y, y.isFinite {
                rawItems.append((entry.name, smi, y, entry.id.uuidString))
            }
        }

        guard !rawItems.isEmpty else {
            errorMessage = "No ligands in the Ligand Database have valid SMILES and \(target.title)."
            return
        }

        activeTask?.cancel()
        taskGeneration &+= 1
        let gen = taskGeneration
        isBusy = true
        errorMessage = nil
        statusMessage = "Importing \(rawItems.count) ligands from Ligand Database…"
        let items = rawItems

        activeTask = Task {
            defer { if taskGeneration == gen { isBusy = false } }
            let compounds: [QSARCompound] = await Task.detached(priority: .userInitiated) {
                var seen = Set<String>()
                var out: [QSARCompound] = []
                for item in items {
                    if Task.isCancelled { return [] }
                    let canon = QSAREngine.canonicalizeSMILES(item.smiles, sanitize: true) ?? item.smiles
                    guard seen.insert(canon).inserted else { continue }
                    let scaf = QSAREngine.murckoScaffold(canon)
                    out.append(QSARCompound(
                        name: item.name,
                        smiles: item.smiles,
                        canonicalSMILES: canon,
                        scaffoldSMILES: scaf,
                        targetValue: item.y,
                        sourceID: item.id
                    ))
                }
                return out
            }.value
            guard !Task.isCancelled, taskGeneration == gen else { return }

            let uniqueVals = Set(compounds.map(\.targetValue))
            let isBin = uniqueVals.count == 2 && uniqueVals.isSubset(of: [0.0, 1.0])
            let ds = QSARDataset(
                name: "Ligand DB (\(target.title))",
                source: .ligandDatabase,
                targetName: target.title,
                targetUnits: target.units,
                isBinary: isBin,
                compounds: compounds
            )
            addDataset(ds)
            statusMessage = "Imported \(compounds.count) compounds from Ligand Database"
        }
    }

    // MARK: - Descriptor Computation & Model Training

    func computeDescriptorsForSelectedDataset() async -> QSAREngine.DescriptorMatrix? {
        guard let dataset = selectedDataset else {
            errorMessage = "Select or load a dataset first."
            return nil
        }
        let spec = featureSpec
        let indices = spec.useCchemDescriptors ? selectedDescriptorIndices : []
        let totalFeats = indices.count + spec.fingerprintFeatureCount
        guard totalFeats > 0 else {
            errorMessage = "Enable at least one feature source (cchem descriptors, Morgan ECFP, or MACCS keys)."
            return nil
        }

        let sanitize = hyperparameters.sanitizeSMILES
        let key = makeMatrixCacheKey(datasetID: dataset.id, indices: indices, spec: spec, sanitize: sanitize)
        if cachedMatrixKey == key, let existing = cachedMatrix {
            return existing
        }

        isBusy = true
        errorMessage = nil
        statusMessage = "Computing \(spec.summary(cchemCount: indices.count)) for \(dataset.compounds.count) molecules…"

        let smiles = dataset.compounds.map(\.canonicalSMILES)
        let start = CFAbsoluteTimeGetCurrent()

        do {
            let matrix = try await Task.detached(priority: .userInitiated) {
                try QSAREngine.computeFeatures(
                    smilesList: smiles,
                    descriptorIndices: indices,
                    featureSpec: spec,
                    sanitize: sanitize
                )
            }.value

            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            cachedMatrixKey = key
            cachedMatrix = matrix
            lastDescriptorComputeMs = elapsedMs
            computedValidCount = matrix.validMask.filter { $0 }.count
            computedFeatureCount = matrix.featureCount
            isBusy = false
            statusMessage = String(
                format: "Computed %d × %d features (%@) in %.0f ms (%d valid)",
                matrix.moleculeCount, matrix.featureCount, spec.summary(cchemCount: indices.count), elapsedMs, computedValidCount
            )
            ActivityLog.shared.success("[QSAR] \(statusMessage)", category: .molecule)
            return matrix
        } catch {
            isBusy = false
            errorMessage = error.localizedDescription
            statusMessage = "Feature calculation failed"
            return nil
        }
    }

    func trainCurrentModel(customName: String? = nil) {
        activeTask?.cancel()
        taskGeneration &+= 1
        let gen = taskGeneration
        activeTask = Task {
            guard let dataset = selectedDataset else {
                errorMessage = "Load a dataset first."
                return
            }

            if trainingMode == .auto {
                isBusy = true
                errorMessage = nil
                progressValue = 0.02
                statusMessage = "Auto-QSAR: preparing feature search on \(dataset.name)…"

                let indices = selectedDescriptorIndices
                let baseHP = hyperparameters
                let searchCfg = autoSearchConfig

                do {
                    let record = try await Task.detached(priority: .userInitiated) {
                        try QSAREngine.autoTrain(
                            dataset: dataset,
                            descriptorIndices: indices,
                            baseHyperparameters: baseHP,
                            searchConfig: searchCfg,
                            customName: customName
                        ) { frac, msg in
                            Task { @MainActor in
                                guard self.taskGeneration == gen else { return }
                                self.progressValue = frac
                                self.statusMessage = msg
                            }
                        }
                    }.value
                    guard !Task.isCancelled, taskGeneration == gen else { return }

                    trainedModels.insert(record, at: 0)
                    selectedModelID = record.id
                    isBusy = false
                    progressValue = nil
                    let cvText: String
                    if record.isBinary, let auc = record.cvMetrics.rocAuc {
                        cvText = String(format: "CV AUC=%.3f", auc)
                    } else {
                        cvText = String(format: "CV Q²=%.3f, RMSE=%.3f", record.cvMetrics.r2, record.cvMetrics.rmse)
                    }
                    let testText: String
                    if record.testMetrics.sampleCount > 0 {
                        if record.isBinary, let auc = record.testMetrics.rocAuc {
                            testText = String(format: " · Test AUC=%.3f", auc)
                        } else {
                            testText = String(format: " · Test R²=%.3f", record.testMetrics.r2)
                        }
                    } else {
                        testText = ""
                    }
                    let testedCount = record.autoSearchLeaderboard?.count ?? 0
                    statusMessage = "Auto-QSAR (\(testedCount) trials, \(String(format: "%.1fs", record.trainingTimeMs / 1000.0))) — \(cvText)\(testText)"
                    ActivityLog.shared.success("[QSAR] \(record.name): \(cvText)\(testText)", category: .molecule)
                } catch is CancellationError {
                    isBusy = false
                    progressValue = nil
                    statusMessage = "Auto-QSAR cancelled"
                } catch {
                    isBusy = false
                    progressValue = nil
                    errorMessage = error.localizedDescription
                    statusMessage = "Auto-QSAR failed"
                }
                return
            }

            guard let matrix = await computeDescriptorsForSelectedDataset() else { return }

            isBusy = true
            errorMessage = nil
            let hp = hyperparameters
            let modelName = customName?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false
                ? customName!
                : "\(hp.modelKind.shortName) · \(dataset.name)"
            statusMessage = "Training \(hp.modelKind.title) (\(hp.cvFolds)-fold CV)…"

            do {
                let record = try await Task.detached(priority: .userInitiated) {
                    try QSAREngine.train(
                        dataset: dataset,
                        matrix: matrix,
                        hyperparameters: hp,
                        modelName: modelName
                    )
                }.value
                guard !Task.isCancelled, taskGeneration == gen else { return }

                trainedModels.insert(record, at: 0)
                selectedModelID = record.id
                isBusy = false
                let cvText = record.cvMetrics.sampleCount > 0
                    ? String(format: "CV Q²=%.3f, RMSE=%.3f", record.cvMetrics.r2, record.cvMetrics.rmse)
                    : String(format: "Train R²=%.3f", record.trainMetrics.r2)
                let testText = record.testMetrics.sampleCount > 0
                    ? String(format: " · Test R²=%.3f", record.testMetrics.r2)
                    : ""
                statusMessage = "\(record.hyperparameters.modelKind.shortName) trained in \(Int(record.trainingTimeMs)) ms — \(cvText)\(testText)"
                ActivityLog.shared.success("[QSAR] \(record.name): \(cvText)\(testText)", category: .molecule)
            } catch {
                isBusy = false
                errorMessage = error.localizedDescription
                statusMessage = "Training failed"
            }
        }
    }

    // MARK: - Inference & Integration with LigandDatabase

    func predictFromText() {
        guard let model = selectedModel else {
            errorMessage = "Train or load a QSAR model first."
            return
        }
        let lines = predictionInputSMILES
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !lines.isEmpty else {
            errorMessage = "Enter at least one SMILES string (optional name after space or tab)."
            return
        }

        let inputs: [(ligandEntryID: UUID?, name: String, smiles: String, observed: Double?)] = lines.enumerated().map { idx, line in
            let parts = line.split(whereSeparator: { $0 == "\t" || $0 == " " || $0 == "," }).map(String.init)
            let smi = parts[0]
            let name = parts.count > 1 ? parts.dropFirst().joined(separator: " ") : "Query_\(idx + 1)"
            return (nil, name, smi, nil)
        }
        runPredictions(model: model, inputs: inputs)
    }

    func predictLigandDatabase(viewModel: AppViewModel) {
        guard let model = selectedModel else {
            errorMessage = "Train or load a QSAR model first."
            return
        }
        let entries = viewModel.ligandDB.entries.filter { !$0.smiles.trimmingCharacters(in: .whitespaces).isEmpty }
        guard !entries.isEmpty else {
            errorMessage = "Ligand Database has no entries with SMILES."
            return
        }
        let inputs: [(ligandEntryID: UUID?, name: String, smiles: String, observed: Double?)] = entries.map { entry in
            (entry.id, entry.name, entry.smiles, entry.pKi.map { Double($0) })
        }
        runPredictions(model: model, inputs: inputs)
    }

    private func runPredictions(
        model: QSARTrainedModelRecord,
        inputs: [(ligandEntryID: UUID?, name: String, smiles: String, observed: Double?)]
    ) {
        activeTask?.cancel()
        taskGeneration &+= 1
        let gen = taskGeneration
        isBusy = true
        errorMessage = nil
        statusMessage = "Predicting \(inputs.count) compounds with \(model.name)…"

        activeTask = Task {
            defer { if taskGeneration == gen { isBusy = false } }
            do {
                let rows = try await Task.detached(priority: .userInitiated) {
                    try QSAREngine.predict(model: model, inputs: inputs)
                }.value
                guard !Task.isCancelled, taskGeneration == gen else { return }
                predictions = rows
                let inDom = rows.filter(\.inDomain).count
                statusMessage = "Predicted \(rows.count) compounds (\(inDom) inside applicability domain)"
                ActivityLog.shared.success("[QSAR] \(statusMessage)", category: .molecule)
            } catch {
                if taskGeneration == gen {
                    errorMessage = error.localizedDescription
                    statusMessage = "Prediction failed"
                }
            }
        }
    }

    /// Write predictions back into matching `LigandDatabase` entries as a custom `userProperties` column.
    func writePredictionsToLigandDatabase(viewModel: AppViewModel) -> Int {
        guard let model = selectedModel else { return 0 }
        let colName = "QSAR: \(model.targetName) (\(model.hyperparameters.modelKind.shortName))"
        var updated = 0
        viewModel.ligandDB.batchMutate { entries in
            var indexByID: [UUID: Int] = [:]
            indexByID.reserveCapacity(entries.count)
            for (idx, e) in entries.enumerated() { indexByID[e.id] = idx }
            for row in predictions {
                guard let entryID = row.ligandEntryID, let idx = indexByID[entryID] else { continue }
                entries[idx].userProperties[colName] = String(format: "%.3f", row.predictedValue)
                entries[idx].userProperties["QSAR AD"] = row.inDomain ? "In" : "Out"
                updated += 1
            }
        }
        if updated > 0 {
            statusMessage = "Saved '\(colName)' to \(updated) ligands in Ligand Database"
            ActivityLog.shared.success("[QSAR] \(statusMessage)", category: .molecule)
        }
        return updated
    }

    /// Send selected/top compounds from the active QSAR dataset into Druse's Ligand Database for 3D docking.
    func sendCompoundsToLigandDatabase(_ compounds: [QSARCompound], viewModel: AppViewModel, datasetTag: String) -> Int {
        var added = 0
        let existingSMILES = Set(viewModel.ligandDB.entries.map(\.smiles))
        for comp in compounds {
            guard !comp.canonicalSMILES.isEmpty, !existingSMILES.contains(comp.canonicalSMILES) else { continue }
            var entry = LigandEntry(
                name: comp.name,
                smiles: comp.canonicalSMILES,
                atoms: [],
                bonds: [],
                descriptors: RDKitBridge.computeDescriptors(smiles: comp.canonicalSMILES),
                isPrepared: false
            )
            if let ds = selectedDataset {
                entry.userProperties[ds.targetName] = String(format: "%.3f", comp.targetValue)
                if ds.targetName.lowercased().contains("pchembl") || ds.targetName.lowercased().contains("pki") {
                    entry.pKi = Float(comp.targetValue)
                }
            }
            entry.tags.append(datasetTag)
            viewModel.ligandDB.entries.append(entry)
            added += 1
        }
        if added > 0 {
            statusMessage = "Sent \(added) compounds to Ligand Database (tag: \(datasetTag))"
            ActivityLog.shared.success("[QSAR] \(statusMessage)", category: .molecule)
        }
        return added
    }

    // MARK: - Model & CSV Persistence

    func saveSelectedModelPanel() {
        guard let model = selectedModel else { return }
        let panel = NSSavePanel()
        panel.title = "Save QSAR Model"
        panel.allowedContentTypes = [.json]
        let safeName = model.name.replacingOccurrences(of: "/", with: "_")
        panel.nameFieldStringValue = "\(safeName).druseqs.json"
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor in
                do {
                    let encoder = JSONEncoder()
                    encoder.outputFormatting = [.prettyPrinted]
                    let data = try encoder.encode(model)
                    try data.write(to: url, options: .atomic)
                    self.statusMessage = "Saved model to \(url.lastPathComponent)"
                } catch {
                    self.errorMessage = "Save failed: \(error.localizedDescription)"
                }
            }
        }
    }

    func loadModelPanel() {
        let panel = NSOpenPanel()
        panel.title = "Load QSAR Model"
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor in
                do {
                    let data = try Data(contentsOf: url)
                    let record = try JSONDecoder().decode(QSARTrainedModelRecord.self, from: data)
                    self.trainedModels.insert(record, at: 0)
                    self.selectedModelID = record.id
                    self.activeTab = .predict
                    self.statusMessage = "Loaded model '\(record.name)'"
                } catch {
                    self.errorMessage = "Failed to load model: \(error.localizedDescription)"
                }
            }
        }
    }

    func exportPredictionsCSVPanel() {
        guard !predictions.isEmpty else { return }
        let panel = NSSavePanel()
        panel.title = "Export QSAR Predictions"
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = "qsar_predictions.csv"
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor in
                var lines = ["name,smiles,predicted,uncertainty,applicability_distance,in_domain,observed"]
                for r in self.predictions {
                    let escName = "\"\(r.name.replacingOccurrences(of: "\"", with: "\"\""))\""
                    let escSmi = "\"\(r.smiles.replacingOccurrences(of: "\"", with: "\"\""))\""
                    let obs = r.observedValue.map { String(format: "%.4f", $0) } ?? ""
                    lines.append("\(escName),\(escSmi),\(String(format: "%.5f", r.predictedValue)),\(String(format: "%.5f", r.uncertainty)),\(String(format: "%.4f", r.applicabilityDistance)),\(r.inDomain ? "true" : "false"),\(obs)")
                }
                do {
                    try lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
                    self.statusMessage = "Exported \(self.predictions.count) predictions to \(url.lastPathComponent)"
                } catch {
                    self.errorMessage = "Export failed: \(error.localizedDescription)"
                }
            }
        }
    }

    func exportDescriptorsCSVPanel() {
        guard let dataset = selectedDataset, let matrix = cachedMatrix else { return }
        let panel = NSSavePanel()
        panel.title = "Export cchem Descriptor Matrix"
        panel.allowedContentTypes = [.commaSeparatedText]
        let safeName = dataset.name.replacingOccurrences(of: "/", with: "_")
        panel.nameFieldStringValue = "\(safeName)_cchem_descriptors.csv"
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor in
                let header = (["name", "smiles", dataset.targetName] + matrix.descriptorNames)
                    .map { "\"\($0.replacingOccurrences(of: "\"", with: "\"\""))\"" }
                    .joined(separator: ",")
                var lines = [header]
                lines.reserveCapacity(dataset.compounds.count + 1)
                let p = matrix.featureCount
                for (i, comp) in dataset.compounds.enumerated() where i < matrix.moleculeCount && matrix.validMask[i] {
                    var cols = [
                        "\"\(comp.name.replacingOccurrences(of: "\"", with: "\"\""))\"",
                        "\"\(comp.canonicalSMILES.replacingOccurrences(of: "\"", with: "\"\""))\"",
                        String(format: "%.6g", comp.targetValue)
                    ]
                    cols.reserveCapacity(p + 3)
                    let rowStart = i * p
                    for j in 0..<p {
                        let v = matrix.values[rowStart + j]
                        cols.append(v.isFinite ? String(format: "%.6g", v) : "")
                    }
                    lines.append(cols.joined(separator: ","))
                }
                do {
                    try lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
                    self.statusMessage = "Exported \(lines.count - 1) × \(p) descriptor matrix to \(url.lastPathComponent)"
                } catch {
                    self.errorMessage = "Export failed: \(error.localizedDescription)"
                }
            }
        }
    }
}
