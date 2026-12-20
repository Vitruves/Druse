// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Observation

// MARK: - Options

/// Controls how ionizable-site pKa values are determined during ligand preparation.
enum PKaMethod: String, CaseIterable, Sendable {
    /// GNN-predicted pKa via Metal GPU (fast + accurate, ~0.1ms per molecule).
    case gnn = "GNN"
    /// Use the built-in SMARTS lookup table (fast, ~ms per molecule).
    case table = "Table"

    var description: String {
        switch self {
        case .gnn: return "GNN-predicted pKa (Metal GPU, MAE ~1.0)"
        case .table: return "SMARTS lookup table (~230 rules)"
        }
    }

    /// Lower-case name used by DruseScript (`pka=gnn|rules`).
    var consoleName: String {
        switch self {
        case .gnn: "gnn"
        case .table: "rules"
        }
    }

    init?(consoleName: String) {
        guard let match = Self.allCases.first(where: { $0.consoleName == consoleName }) else { return nil }
        self = match
    }
}

/// The three preparation pipelines the Ligand Database offers.
enum LigandPrepMode: String, CaseIterable, Sendable {
    /// Full protomer × tautomer × conformer ensemble at the target pH; every chemical form
    /// becomes its own dockable entry inserted after the (unchanged) source entry.
    case enumerate
    /// Same ensemble search as enumeration: the entry is updated
    /// in place with its most populated form at the target pH and that form's conformers.
    case dominant
    /// Plain RDKit preparation without pH handling: hydrogens, MMFF94 minimisation and
    /// Gasteiger charges (each switchable), one conformer.
    case basic

    var summary: String {
        switch self {
        case .enumerate: "protomers × tautomers × conformers at pH, one entry per form"
        case .dominant: "most populated form at pH, updated in place, with its conformers"
        case .basic: "RDKit 3D + H + MMFF94 + Gasteiger charges, no pH handling, one conformer"
        }
    }
}

/// Controls stereoisomer expansion (unassigned chiral centers & E/Z bonds) during ligand preparation.
enum StereoPrepMode: String, CaseIterable, Sendable, Hashable {
    case unassigned
    case all
    case off

    var consoleName: String { rawValue }
    init?(consoleName: String) { self.init(rawValue: consoleName.lowercased()) }
}

/// Every tunable parameter of the ligand-preparation pipelines.
///
/// One value is shared by the Ligand Database window (Enumerate sheet) and the console
/// (`ligand prep set`), so a setting changed in one place applies to the next run in the other.
struct LigandPrepSettings: Sendable, Equatable, Hashable {
    /// Target pH for protonation states and Henderson–Hasselbalch populations.
    var pH = 7.4
    var pkaMethod: PKaMethod = .gnn
    /// Sites whose pKa lies within this many units of the pH get both protonation states.
    var pkaThreshold = 2.0
    var maxTautomers = 10
    var maxProtomers = 8
    /// Forms more than this many kcal/mol above the best one are discarded.
    var energyCutoff = 10.0
    /// 3D conformers per chemical form (enumerate and dominant; basic always builds one).
    var conformersPerForm = 10
    /// Enumerated forms below this population (percent) are dropped; the dominant form is always kept.
    var minPopulationPercent = 1.0
    /// Boltzmann temperature (K) for form populations.
    var temperature = 298.15
    /// Stereoisomer enumeration mode (Jalon 4B) and maximum isomers per molecule.
    var stereoMode: StereoPrepMode = .unassigned
    var maxStereoisomers = 16
    /// Conformer budget used when a macrocycle ring (≥ 10 atoms) is present.
    var macrocycleConformers = 50
    /// Basic pipeline switches (the ensemble pipelines always add H, minimise and charge).
    var addHydrogens = true
    var minimize = true
    var computeCharges = true

    /// Documented bounds, shared by validation and help text.
    static let pHRange: ClosedRange<Double> = 0...14
    static let pkaThresholdRange: ClosedRange<Double> = 0...10
    static let maxTautomersRange: ClosedRange<Int> = 1...100
    static let maxProtomersRange: ClosedRange<Int> = 1...64
    static let energyCutoffRange: ClosedRange<Double> = 0...100
    static let conformersRange: ClosedRange<Int> = 1...500
    static let minPopulationRange: ClosedRange<Double> = 0...100
    static let temperatureRange: ClosedRange<Double> = 100...1000
    static let maxStereoisomersRange: ClosedRange<Int> = 1...128
    static let macrocycleConformersRange: ClosedRange<Int> = 1...500
}

// MARK: - Results

/// Outcome of preparing one ligand.
struct LigandPrepItemResult: Sendable {
    let name: String
    let succeeded: Bool
    /// Entries written: 1 for dominant/basic, the number of forms for enumerate.
    let formCount: Int
    let conformerCount: Int
    let error: String?
    /// Wall-clock time spent on this ligand (off the main actor).
    let seconds: Double
}

/// Summary of one preparation run, returned by the task `LigandPreparationService.prepare` starts.
struct LigandPrepReport: Sendable {
    let mode: LigandPrepMode
    let requested: Int
    let results: [LigandPrepItemResult]
    let wasCancelled: Bool
    let seconds: Double

    var succeeded: Int { results.filter(\.succeeded).count }
    var failed: [LigandPrepItemResult] { results.filter { !$0.succeeded } }
    var entriesWritten: Int { results.reduce(0) { $0 + $1.formCount } }
    var conformers: Int { results.reduce(0) { $0 + $1.conformerCount } }
}

// MARK: - Service

/// The ligand-preparation pipeline of the Ligand Database, shared by its window and the console.
///
/// Runs RDKit/C++ preparation for many entries concurrently (bounded by the app's maximum
/// concurrency setting), writes the results back into the database on the main actor, and
/// exposes observable progress. Exactly one run is active at a time: starting a run cancels
/// the previous one. Each run is a `Task` the caller can await for a `LigandPrepReport`.
@MainActor
@Observable
final class LigandPreparationService {

    /// Session defaults used when a run does not pass its own settings.
    var settings = LigandPrepSettings()
    /// Pipeline used by console commands that do not name one (`ligand prep set mode=…`);
    /// the window's buttons always pick their mode explicitly.
    var defaultMode: LigandPrepMode = .enumerate

    private(set) var isRunning = false
    /// Mode of the active run (nil when idle).
    private(set) var runningMode: LigandPrepMode?
    private(set) var progress: (current: Int, total: Int) = (0, 0)
    /// "Preparing 3/40: aspirin" — the last finished ligand of the active run.
    private(set) var message = ""

    @ObservationIgnored private unowned let database: LigandDatabase
    @ObservationIgnored private var runTask: Task<LigandPrepReport, Never>?
    /// Incremented per run so a cancelled run that is still draining cannot touch the state of a newer one.
    @ObservationIgnored private var generation = 0

    init(database: LigandDatabase) {
        self.database = database
    }

    /// Prepares `entries` with `mode`, cancelling any run in progress.
    ///
    /// Entries without SMILES and without a name are skipped. `onItem` is called on the main
    /// actor after each ligand's result has been written to the database, with the number of
    /// ligands finished so far (console progress lines).
    @discardableResult
    func prepare(
        _ entries: [LigandEntry],
        mode: LigandPrepMode,
        settings override: LigandPrepSettings? = nil,
        onItem: (@MainActor @Sendable (LigandPrepItemResult, Int) -> Void)? = nil
    ) -> Task<LigandPrepReport, Never> {
        runTask?.cancel()
        generation += 1
        let runGeneration = generation
        let sourceIDs = Set(entries.filter { !$0.isEnumerated }.map(\.id))
        let toProcess = entries.filter { entry in
            if let parent = entry.parentID, sourceIDs.contains(parent) { return false }
            return !entry.originalSMILES.isEmpty || !entry.name.isEmpty
        }
        let runSettings = override ?? settings

        isRunning = !toProcess.isEmpty
        runningMode = toProcess.isEmpty ? nil : mode
        progress = (0, toProcess.count)
        message = mode == .basic && toProcess.count == 1 ? "Preparing \(toProcess[0].name)..." : ""

        let task = Task { [weak self] () -> LigandPrepReport in
            guard let self else {
                return LigandPrepReport(mode: mode, requested: toProcess.count, results: [], wasCancelled: true, seconds: 0)
            }
            let report = await self.run(toProcess, mode: mode, settings: runSettings,
                                        generation: runGeneration, onItem: onItem)
            if self.generation == runGeneration {
                self.finish()
                self.logSummary(report)
            }
            return report
        }
        runTask = task
        return task
    }

    /// Stops the active run; ligands already prepared keep their results.
    func cancel() {
        guard isRunning else { return }
        runTask?.cancel()
        runTask = nil
        generation += 1
        finish()
        ActivityLog.shared.info("Cancelled", category: .molecule)
    }

    /// Returns the observable state to idle.
    private func finish() {
        isRunning = false
        runningMode = nil
        progress = (0, 0)
        message = ""
        runTask = nil
    }

    // MARK: Running

    /// Raw per-ligand output of the off-main-actor work, applied to the database on the main actor.
    private enum Computation: Sendable {
        case basic(MoleculeData, LigandDescriptors?, swappedNameAndSMILES: Bool)
        /// Generated forms (empty on failure, with `error` set), most stable first.
        case ensemble(
            [ChemicalForm],
            error: String,
            pka: [PKaGNNPredictor.SitePrediction],
            pkaSites: [PredictedPKaSite],
            parentDescriptors: LigandDescriptors?,
            formDescriptors: [String: LigandDescriptors]
        )
        case failed(String)
    }

    /// Key for the lightweight in-memory preparation cache (bypassed when a 3D crystal template is present).
    private struct PrepCacheKey: Hashable, Sendable {
        let smiles: String
        let mode: LigandPrepMode
        let settings: LigandPrepSettings
    }

    private final class PrepCache: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [PrepCacheKey: Computation] = [:]
        private var order: [PrepCacheKey] = []
        private let capacity = 512

        func get(_ key: PrepCacheKey) -> Computation? {
            lock.lock()
            defer { lock.unlock() }
            return entries[key]
        }

        func set(_ key: PrepCacheKey, value: Computation) {
            lock.lock()
            defer { lock.unlock() }
            if entries[key] == nil {
                order.append(key)
                if order.count > capacity {
                    let evicted = order.removeFirst()
                    entries.removeValue(forKey: evicted)
                }
            }
            entries[key] = value
        }
    }

    private nonisolated static let prepCache = PrepCache()

    /// One ligand's computation with the entry it was computed for and the time it took.
    private struct Outcome: Sendable {
        let entry: LigandEntry
        let computation: Computation
        let seconds: Double
    }

    /// Prepares every entry with bounded parallelism, batching database writes via `storePreparations`.
    private func run(
        _ entries: [LigandEntry],
        mode: LigandPrepMode,
        settings: LigandPrepSettings,
        generation runGeneration: Int,
        onItem: (@MainActor @Sendable (LigandPrepItemResult, Int) -> Void)?
    ) async -> LigandPrepReport {
        let clock = ContinuousClock()
        let start = clock.now
        var results: [LigandPrepItemResult] = []
        let verb = mode == .enumerate ? "Enumerating" : "Preparing"
        let maxConcurrency = max(AppSettings.shared.maxConcurrentTasks, 1)

        // Pre-compute MicrostateGPS thermodynamic pKa & microstate ensembles in a single GPU batch.
        let batchMicroMap: [String: PKaGNNPredictor.MoleculePKaResult]
        if mode != .basic && settings.pkaMethod == .gnn && entries.count > 1 && PKaGNNPredictor.isAvailable {
            var uniqueSMILES: [String] = []
            var seen = Set<String>()
            for entry in entries {
                let smi = entry.originalSMILES.isEmpty ? entry.name : entry.originalSMILES
                let cacheKey = PrepCacheKey(smiles: smi, mode: mode, settings: settings)
                let hasTemplate = Self.experimentalTemplate(of: entry) != nil
                if !hasTemplate, Self.prepCache.get(cacheKey) != nil { continue }
                if !smi.isEmpty, seen.insert(smi).inserted {
                    uniqueSMILES.append(smi)
                }
            }
            if !uniqueSMILES.isEmpty {
                let targetPH = settings.pH
                batchMicroMap = await Task.detached(priority: .userInitiated) {
                    let predicted = PKaGNNPredictor.predictMicrostatesBatch(smiles: uniqueSMILES, pH: targetPH)
                    var map: [String: PKaGNNPredictor.MoleculePKaResult] = [:]
                    map.reserveCapacity(uniqueSMILES.count)
                    for (smi, res) in zip(uniqueSMILES, predicted) {
                        if let res { map[smi] = res }
                    }
                    return map
                }.value
            } else {
                batchMicroMap = [:]
            }
        } else {
            batchMicroMap = [:]
        }

        // Batch database mutations to avoid N individual didSet / save / UI refresh cycles.
        let flushThreshold = entries.count <= 4 ? 1 : min(max(entries.count / 16, 4), 24)
        var pendingWrites: [(source: LigandEntry, forms: [LigandEntry])] = []
        var pendingCallbacks: [(LigandPrepItemResult, Int)] = []

        func flushPending() {
            if !pendingWrites.isEmpty {
                database.storePreparations(pendingWrites)
                pendingWrites.removeAll(keepingCapacity: true)
            }
            if !pendingCallbacks.isEmpty {
                for (res, count) in pendingCallbacks {
                    onItem?(res, count)
                }
                pendingCallbacks.removeAll(keepingCapacity: true)
            }
        }

        func handle(_ outcome: Outcome) {
            guard !Task.isCancelled, generation == runGeneration else { return }
            let (result, write) = prepareApply(outcome, mode: mode, settings: settings)
            if let write {
                pendingWrites.append(write)
            }
            results.append(result)
            progress = (results.count, entries.count)
            message = "\(verb) \(results.count)/\(entries.count): \(outcome.entry.name)"
            pendingCallbacks.append((result, results.count))
            if pendingWrites.count >= flushThreshold {
                flushPending()
            }
        }

        await withTaskGroup(of: Outcome?.self) { group in
            var enqueued = 0
            for entry in entries {
                if enqueued >= maxConcurrency, let item = await group.next(), let outcome = item {
                    handle(outcome)
                }
                guard !Task.isCancelled else { break }
                let smi = entry.originalSMILES.isEmpty ? entry.name : entry.originalSMILES
                let precomputedMicro = batchMicroMap[smi]
                group.addTask {
                    guard !Task.isCancelled else { return nil }
                    return await Task.detached(priority: .userInitiated) {
                        Self.compute(entry, mode: mode, settings: settings, precomputedMicro: precomputedMicro)
                    }.value
                }
                enqueued += 1
            }
            for await item in group {
                guard !Task.isCancelled else { break }
                guard let outcome = item else { continue }
                handle(outcome)
            }
        }

        flushPending()

        let elapsed = clock.now - start
        return LigandPrepReport(
            mode: mode, requested: entries.count, results: results,
            wasCancelled: Task.isCancelled || results.count < entries.count,
            seconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        )
    }

    /// The RDKit / C++ / MicrostateGPS pKa work for one ligand. Runs off the main actor.
    private nonisolated static func compute(
        _ entry: LigandEntry,
        mode: LigandPrepMode,
        settings: LigandPrepSettings,
        precomputedMicro: PKaGNNPredictor.MoleculePKaResult? = nil
    ) -> Outcome {
        let clock = ContinuousClock()
        let start = clock.now
        let template = experimentalTemplate(of: entry)
        let cacheSMILES = entry.originalSMILES.isEmpty ? entry.name : entry.originalSMILES
        let cacheKey = PrepCacheKey(smiles: cacheSMILES, mode: mode, settings: settings)

        if template == nil, let cached = prepCache.get(cacheKey) {
            let elapsed = clock.now - start
            return Outcome(entry: entry, computation: cached,
                           seconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18)
        }

        let computation: Computation
        switch mode {
        case .basic:
            computation = computeBasic(entry, settings: settings, template: template)
        case .dominant, .enumerate:
            let smiles = cacheSMILES
            let microResult: PKaGNNPredictor.MoleculePKaResult?
            if settings.pkaMethod == .gnn && PKaGNNPredictor.isAvailable {
                microResult = precomputedMicro ?? PKaGNNPredictor.predictMicrostates(smiles: smiles, pH: settings.pH)
            } else {
                microResult = nil
            }
            let predictions = microResult?.sitePredictions ?? []

            // Build persisted [PredictedPKaSite] labels off the main actor.
            let smartsSites = RDKitBridge.detectIonizableSites(smiles: smiles)
            let smartsLabelByAtom = Dictionary(uniqueKeysWithValues: smartsSites.map { ($0.atomIdx, $0.groupName) })
            let pkaSites: [PredictedPKaSite]
            if let microResult {
                var built: [PredictedPKaSite] = []
                for tr in microResult.transitions where tr.inWaterWindow {
                    let atomIdx = tr.siteAtomIdx ?? -1
                    let isAcid = tr.fromLevel <= 0
                    let lbl = (atomIdx >= 0 ? smartsLabelByAtom[atomIdx] : nil) ?? "\(tr.label) (Q \(tr.fromCharge)→\(tr.toCharge))"
                    built.append(PredictedPKaSite(atomIndex: max(atomIdx, 0), pKa: tr.pKa, isAcid: isAcid, label: lbl))
                }
                pkaSites = built
            } else {
                pkaSites = smartsSites.map { s in
                    PredictedPKaSite(atomIndex: s.atomIdx, pKa: s.defaultPKa, isAcid: s.isAcid, label: s.groupName)
                }
            }

            let isDominant = mode == .dominant
            let minPopulation = settings.minPopulationPercent / 100.0
            let pkaThreshold = !isDominant && minPopulation <= 0 ? 100.0 : settings.pkaThreshold
            let requestedConformers = template != nil ? 0 : settings.conformersPerForm

            let isomerSMILESList: [String]
            if !isDominant && settings.stereoMode != .off && template == nil {
                isomerSMILESList = RDKitBridge.enumerateStereoisomers(
                    smiles: smiles,
                    onlyUnassigned: settings.stereoMode == .unassigned,
                    maxIsomers: settings.maxStereoisomers
                )
            } else {
                isomerSMILESList = [smiles]
            }

            var formDescriptors: [String: LigandDescriptors] = [:]
            var rawForms: [ChemicalForm] = []
            var lastError: String? = nil

            for (isoIdx, isoSMILES) in isomerSMILESList.enumerated() {
                let isoMicro: PKaGNNPredictor.MoleculePKaResult? =
                    (isomerSMILESList.count == 1) ? microResult
                    : (settings.pkaMethod == .gnn && PKaGNNPredictor.isAvailable
                       ? PKaGNNPredictor.predictMicrostates(smiles: isoSMILES, pH: settings.pH) : nil)

                let isoResult: RDKitBridge.EnsembleResult
                if let isoMicro, !isoMicro.microstates.isEmpty {
                    // Direct thermodynamic microstate path — zero SMARTS override
                    let maxForms = isDominant ? 1 : max(1, settings.maxProtomers * max(1, settings.maxTautomers))
                    let floorPop = isDominant ? 0.0 : max(minPopulation, 0.005)
                    var selected: [(smiles: String, label: String, population: Double, kind: Int)] = []
                    for (idx, ms) in isoMicro.microstates.enumerated() {
                        if idx > 0 && (ms.population < floorPop || selected.count >= maxForms) { break }
                        let chargeTag = ms.formalCharge == 0 ? "Q0" : (ms.formalCharge > 0 ? "Q+\(ms.formalCharge)" : "Q\(ms.formalCharge)")
                        let kind = idx == 0 ? 0 : (ms.level == isoMicro.microstates[0].level ? 2 : 1)
                        let lbl = idx == 0 ? "Dominant_\(chargeTag)" : "Micro\(idx + 1)_\(chargeTag)"
                        selected.append((smiles: ms.smiles, label: lbl, population: ms.population, kind: kind))
                    }
                    isoResult = RDKitBridge.prepareMicrostateEnsemble(
                        name: entry.name,
                        forms: selected,
                        energyCutoff: settings.energyCutoff,
                        conformersPerForm: requestedConformers,
                        temperature: settings.temperature
                    )
                } else {
                    isoResult = RDKitBridge.prepareEnsembleWithSites(
                        smiles: isoSMILES, name: entry.name,
                        pH: settings.pH, pkaThreshold: pkaThreshold,
                        maxTautomers: settings.maxTautomers,
                        maxProtomers: settings.maxProtomers,
                        energyCutoff: settings.energyCutoff,
                        conformersPerForm: requestedConformers,
                        temperature: settings.temperature,
                        sites: isomerSMILESList.count == 1 ? predictions : [],
                        minPopulation: isDominant ? 0.0 : minPopulation,
                        dominantOnly: isDominant
                    )
                }
                for member in isoResult.members {
                    if formDescriptors[member.smiles] == nil, let desc = member.descriptors {
                        formDescriptors[member.smiles] = desc
                    }
                }
                if isoResult.success {
                    var forms = RDKitBridge.ensembleResultToForms(isoResult)
                    if isomerSMILESList.count > 1 {
                        let prefix = "Stereo\(isoIdx + 1)_"
                        let scale = 1.0 / Double(isomerSMILESList.count)
                        for idx in forms.indices {
                            forms[idx].label = prefix + forms[idx].label
                            forms[idx].boltzmannWeight *= scale
                        }
                    }
                    rawForms.append(contentsOf: forms)
                } else if lastError == nil {
                    lastError = isoResult.errorMessage
                }
            }
            let resultError = rawForms.isEmpty ? lastError : nil
            let placedForms: [ChemicalForm] = rawForms.compactMap { form in
                guard let template else { return form }
                if let placed = onTemplate(template, atoms: form.atoms, bonds: form.bonds, name: entry.name,
                                           minimize: true, computeCharges: true) {
                    var updated = form
                    updated.conformers = [Conformer3D(id: 0, atoms: placed.molecule.atoms,
                                                      bonds: placed.molecule.bonds, energy: placed.energy)]
                    return updated
                }
                // Rare fallback: template heavy-atom graph differed from this form, so generate
                // a real 3D conformer instead of leaving zero-coordinate topology atoms.
                let fallback = RDKitBridge.prepareLigand(
                    smiles: form.smiles, name: entry.name,
                    numConformers: max(settings.conformersPerForm, 1),
                    addHydrogens: true, minimize: true, computeCharges: true
                )
                guard let fallbackMol = fallback.molecule else { return nil }
                var updated = form
                updated.conformers = [Conformer3D(id: 0, atoms: fallbackMol.atoms,
                                                  bonds: fallbackMol.bonds, energy: .nan)]
                return updated
            }

            // Compute parent descriptors off @MainActor when the entry doesn't have them yet.
            let parentDescriptors: LigandDescriptors? = entry.descriptors == nil
                ? RDKitBridge.computeDescriptors(smiles: smiles)
                : nil

            // Fill in any missing per-form descriptors off @MainActor (for enumerate mode).
            if !isDominant {
                for form in placedForms where formDescriptors[form.smiles] == nil {
                    if let desc = RDKitBridge.computeDescriptors(smiles: form.smiles) {
                        formDescriptors[form.smiles] = desc
                    }
                }
            }

            computation = .ensemble(
                placedForms,
                error: resultError ?? "",
                pka: predictions,
                pkaSites: pkaSites,
                parentDescriptors: parentDescriptors,
                formDescriptors: formDescriptors
            )
        }

        // Cache successful non-template preparations
        if template == nil {
            switch computation {
            case .basic:
                prepCache.set(cacheKey, value: computation)
            case .ensemble(let forms, _, _, _, _, _) where !forms.isEmpty:
                prepCache.set(cacheKey, value: computation)
            default:
                break
            }
        }

        let elapsed = clock.now - start
        return Outcome(entry: entry, computation: computation,
                       seconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18)
    }

    /// Basic RDKit preparation: one embedded, minimised conformer (the result keeps a single 3D
    /// structure, so `conformersPerForm` does not apply). Imports sometimes swap the name and SMILES
    /// columns, so when the SMILES fails the name is tried as SMILES.
    private nonisolated static func computeBasic(
        _ entry: LigandEntry,
        settings: LigandPrepSettings,
        template: (atoms: [Atom], bonds: [Bond])?
    ) -> Computation {
        let candidates: [(smiles: String, name: String)] = entry.smiles.isEmpty
            ? [(entry.name, "Ligand")]
            : [(entry.smiles, entry.name), (entry.name, entry.smiles)]
        var lastError = "invalid SMILES"
        for candidate in candidates {
            let (molecule, descriptors, _, error) = RDKitBridge.prepareLigand(
                smiles: candidate.smiles, name: candidate.name, numConformers: 1,
                addHydrogens: settings.addHydrogens, minimize: settings.minimize,
                computeCharges: settings.computeCharges
            )
            if let molecule {
                let swapped = candidate.smiles == entry.name && !entry.smiles.isEmpty
                let placed = template.flatMap {
                    onTemplate($0, atoms: molecule.atoms, bonds: molecule.bonds, name: entry.name,
                               minimize: settings.minimize, computeCharges: settings.computeCharges)
                }
                return .basic(placed?.molecule ?? molecule, descriptors, swappedNameAndSMILES: swapped)
            }
            if let error, !error.isEmpty { lastError = error }
        }
        return .failed(lastError)
    }

    /// The experimental 3D structure of the entry (a co-crystallized ligand, or unprepared 3D
    /// input coordinates), if it has one. 2D input (all z equal) is not a template.
    private nonisolated static func experimentalTemplate(of entry: LigandEntry) -> (atoms: [Atom], bonds: [Bond])? {
        guard entry.sourceChainID != nil || !entry.isPrepared,
              let z = entry.atoms.first?.position.z,
              entry.atoms.contains(where: { abs($0.position.z - z) > 1e-3 }) else { return nil }
        return (entry.atoms, entry.bonds)
    }

    /// A prepared structure moved onto the experimental heavy-atom coordinates, with hydrogens
    /// re-placed and relaxed. Nil when its heavy-atom graph differs from the template (e.g. a
    /// tautomer), in which case the SMILES embedding is kept.
    private nonisolated static func onTemplate(
        _ template: (atoms: [Atom], bonds: [Bond]), atoms: [Atom], bonds: [Bond], name: String,
        minimize: Bool, computeCharges: Bool
    ) -> (molecule: MoleculeData, energy: Double)? {
        let result = RDKitBridge.prepareOnTemplate(
            template: template, atoms: atoms, bonds: bonds, name: name,
            minimize: minimize, computeCharges: computeCharges
        )
        return result.molecule.map { ($0, result.energy) }
    }

    // MARK: Writing results

    /// Prepares one ligand's database update without mutating `database.entries` directly,
    /// so the caller can flush many results in a single `database.storePreparations` batch.
    private func prepareApply(
        _ outcome: Outcome,
        mode: LigandPrepMode,
        settings: LigandPrepSettings
    ) -> (result: LigandPrepItemResult, write: (source: LigandEntry, forms: [LigandEntry])?) {
        // Work on the current copy: the entry may have been renamed or edited while it was prepared.
        guard let entry = database.entries.first(where: { $0.id == outcome.entry.id }) else {
            return (
                LigandPrepItemResult(name: outcome.entry.name, succeeded: false, formCount: 0,
                                     conformerCount: 0, error: "Entry removed", seconds: outcome.seconds),
                nil
            )
        }
        func result(_ ok: Bool, forms: Int = 0, conformers: Int = 0, error: String? = nil) -> LigandPrepItemResult {
            LigandPrepItemResult(name: entry.name, succeeded: ok, formCount: forms,
                                 conformerCount: conformers, error: error, seconds: outcome.seconds)
        }

        switch outcome.computation {
        case .failed(let error):
            ActivityLog.shared.error("Failed to prepare \(entry.name): \(error)", category: .molecule)
            return (result(false, error: error), nil)

        case .basic(let molecule, let descriptors, let swapped):
            var updated = entry
            if swapped {
                updated.smiles = entry.name
                updated.name = entry.smiles
            }
            updated.atoms = molecule.atoms
            updated.bonds = molecule.bonds
            updated.descriptors = descriptors
            updated.isPrepared = true
            updated.preparationDate = Date()
            updated.preparationError = nil
            updated.conformerCount = 1
            updated.conformers = []
            ActivityLog.shared.success("Prepared \(updated.name)", category: .molecule)
            return (result(true, forms: 1, conformers: 1), (source: updated, forms: []))

        case .ensemble(let forms, let ensembleError, let pka, let pkaSites, let parentDescriptors, let formDescriptors):
            if mode == .enumerate, !pka.isEmpty {
                let pkaLog = pka.map { p in
                    "\(p.isAcid ? "acid" : "base")[\(p.atomIdx)]: \(String(format: "%.1f", p.pKa)) (p=\(String(format: "%.2f", p.ionizableProbability)))"
                }.joined(separator: ", ")
                ActivityLog.shared.info("pKa(\(entry.name)): \(pkaLog)", category: .molecule)
            }
            guard !forms.isEmpty else {
                let error = ensembleError.isEmpty ? "no forms generated" : ensembleError
                if mode == .dominant {
                    var failed = entry
                    failed.preparationError = error
                    failed.predictedPKaSites = pkaSites
                    ActivityLog.shared.error("Failed to prepare \(entry.name): \(error)", category: .molecule)
                    return (result(false, error: error), (source: failed, forms: []))
                } else {
                    ActivityLog.shared.error("Failed to enumerate \(entry.name): \(error)", category: .molecule)
                    return (result(false, error: error), nil)
                }
            }
            return mode == .dominant
                ? prepareDominant(forms, to: entry, pkaSites: pkaSites, parentDescriptors: parentDescriptors, result: result)
                : prepareEnumeration(forms, of: entry, pkaSites: pkaSites, formDescriptors: formDescriptors,
                                     minPopulation: settings.minPopulationPercent / 100, result: result)
        }
    }

    /// Updates the entry in place with its most populated form while preserving `originalSMILES`.
    private func prepareDominant(
        _ forms: [ChemicalForm],
        to entry: LigandEntry,
        pkaSites: [PredictedPKaSite],
        parentDescriptors: LigandDescriptors?,
        result: (Bool, Int, Int, String?) -> LigandPrepItemResult
    ) -> (result: LigandPrepItemResult, write: (source: LigandEntry, forms: [LigandEntry])?) {
        guard let best = forms.max(by: { $0.boltzmannWeight < $1.boltzmannWeight }) else {
            return (result(false, 0, 0, "no forms generated"), nil)
        }
        var updated = entry
        updated.preparedSMILES = best.smiles
        updated.predictedPKaSites = pkaSites
        updated.atoms = best.atoms
        updated.bonds = best.bonds
        updated.isPrepared = true
        updated.preparationDate = Date()
        updated.conformerCount = best.conformerCount
        updated.conformers = best.conformers
        updated.preparationError = nil
        // Drug-likeness descriptors (Crippen logP, HBD/HBA, Ro5, Veber) are defined on the
        // neutral parent and were computed off @MainActor when missing.
        if updated.descriptors == nil {
            updated.descriptors = parentDescriptors
        }
        return (result(true, 1, best.conformerCount, nil), (source: updated, forms: []))
    }

    /// Prepares one entry per form after the source entry (which is kept), replacing the forms of
    /// any earlier enumeration. Forms below `minPopulation` are dropped (the dominant one is kept)
    /// and the remaining populations renormalised.
    private func prepareEnumeration(
        _ allForms: [ChemicalForm],
        of entry: LigandEntry,
        pkaSites: [PredictedPKaSite],
        formDescriptors: [String: LigandDescriptors],
        minPopulation: Double,
        result: (Bool, Int, Int, String?) -> LigandPrepItemResult
    ) -> (result: LigandPrepItemResult, write: (source: LigandEntry, forms: [LigandEntry])?) {
        var forms = allForms
        guard !forms.isEmpty else { return (result(false, 0, 0, "no forms generated"), nil) }
        if minPopulation > 0 && forms.count > 1 {
            forms = forms.enumerated().filter { index, form in
                index == 0 || form.boltzmannWeight >= minPopulation
            }.map(\.element)
            let weightSum = forms.reduce(0.0) { $0 + $1.boltzmannWeight }
            if weightSum > 0 {
                for i in forms.indices { forms[i].boltzmannWeight /= weightSum }
            }
        }

        var updatedSource = entry
        updatedSource.predictedPKaSites = pkaSites

        let newEntries = forms.map { form -> LigandEntry in
            var formEntry = LigandEntry(
                name: form.kind == .parent ? entry.name : "\(entry.name)_\(form.label)",
                smiles: form.smiles, atoms: form.atoms, bonds: form.bonds,
                isPrepared: true, conformerCount: form.conformerCount
            )
            formEntry.preparationDate = Date()
            formEntry.parentName = entry.name
            formEntry.parentID = entry.id
            formEntry.populationWeight = form.boltzmannWeight
            formEntry.formKind = form.kind
            formEntry.relativeEnergy = form.relativeEnergy
            formEntry.conformers = form.conformers
            formEntry.descriptors = formDescriptors[form.smiles]
            formEntry.predictedPKaSites = pkaSites
            formEntry.ki = entry.ki
            formEntry.pKi = entry.pKi
            formEntry.ic50 = entry.ic50
            return formEntry
        }

        return (
            result(true, newEntries.count, newEntries.reduce(0) { $0 + $1.conformerCount }, nil),
            (source: updatedSource, forms: newEntries)
        )
    }

    /// Activity-log line for a finished (not cancelled) run, as the window always logged.
    private func logSummary(_ report: LigandPrepReport) {
        guard !report.wasCancelled else { return }
        switch report.mode {
        case .basic:
            break
        case .dominant:
            ActivityLog.shared.success("Prepared \(report.succeeded)/\(report.requested) molecules", category: .molecule)
        case .enumerate:
            ActivityLog.shared.success(
                "Enumerate: \(report.requested) molecules → \(report.entriesWritten) new entries, \(report.conformers) conformers",
                category: .molecule
            )
        }
    }
}
