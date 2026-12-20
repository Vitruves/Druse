// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// MARK: - Lead Optimization State

/// State for the Lead Optimization pipeline tab.
/// `@Observable` reference type so SwiftUI tracks access per leaf property.
@Observable
final class LeadOptimizationState {

    // MARK: Reference

    var referenceName: String = ""
    var referenceSMILES: String = ""
    var referenceResult: DockingResult?
    var referenceProteinID: UUID?
    var referenceScoringProteinID: UUID?
    var referencePocket: BindingPocket?
    var referenceIsTopPose = false
    var requestAnalogSelection = false
    var referenceMolecule: Molecule?
    var referenceDescriptors: LigandDescriptors?
    /// Scoring method of the reference pose. Analogs are mini-docked with the same method so
    /// their scores sit on the reference's scale (kcal/mol for energies, pK for affinity models).
    var scoringMethod: ScoringMethod = .vina

    /// Search budget preset for in-panel Lead Opt mini-docking.
    enum MiniDockBudget: String, CaseIterable, Identifiable, Sendable {
        case fast = "Fast"
        case balanced = "Balanced"
        case thorough = "Thorough"

        var id: String { rawValue }

        var populationCap: Int {
            switch self {
            case .fast:     80
            case .balanced: 150
            case .thorough: 250
            }
        }

        var generationsCap: Int {
            switch self {
            case .fast:     80
            case .balanced: 150
            case .thorough: 250
            }
        }

        var numRuns: Int {
            switch self {
            case .fast:     1
            case .balanced: 1
            case .thorough: 2
            }
        }

        var summary: String {
            switch self {
            case .fast:     "Pop ≤80 · Gen ≤80 · 1 run"
            case .balanced: "Pop ≤150 · Gen ≤150 · 1 run"
            case .thorough: "Pop ≤250 · Gen ≤250 · 2 runs"
            }
        }
    }

    var miniDockBudget: MiniDockBudget = .balanced

    /// Reuse the reference's actual pose ordering, including a Vina run that
    /// fell back to energy order. The picker may already describe another run.
    func redockingConfig(from settings: DockingConfig) -> DockingConfig {
        var config = settings
        if let referenceResult, scoringMethod == .vina {
            config.vinaRanking = referenceResult.siteRankDelta == nil ? .energy : .site
        }
        config.populationSize = min(config.populationSize, miniDockBudget.populationCap)
        config.numRuns = miniDockBudget.numRuns
        config.generationsPerRun = min(config.generationsPerRun, miniDockBudget.generationsCap)
        config.liveUpdateFrequency = config.numGenerations + 1
        return config
    }

    // MARK: Generation Parameters

    var analogCount: Int = 50
    var similarityThreshold: Float = 0.7
    var keepScaffold: Bool = true

    /// Which kinds of edit to apply, and the functional groups the substituent edits may add.
    var editFamilies: Set<AnalogEditFamily> = Set(AnalogEditFamily.allCases)
    var allowedGroupIDs: Set<String> = FunctionalGroupCatalog.defaultAllowIDs
    /// Groups no analog may contain unless the reference already does.
    var deniedGroupIDs: Set<String> = []

    /// Property direction biases (-1..+1). 0 = no preference.
    var polarityDirection: Float = 0       // -1 = less polar, +1 = more polar
    var rigidityDirection: Float = 0       // -1 = more flexible, +1 = more rigid
    var lipophilicityDirection: Float = 0  // -1 = hydrophilic, +1 = lipophilic
    var sizeDirection: Float = 0           // -1 = smaller, +1 = larger

    var propertyDirection: AnalogPropertyDirection {
        AnalogPropertyDirection(polarity: polarityDirection, rigidity: rigidityDirection,
                                lipophilicity: lipophilicityDirection, size: sizeDirection)
    }

    // MARK: Hit Criteria

    /// A docked analog is a hit when it beats the reference score by more than zero and by at
    /// least this much, in the scoring method's units (kcal/mol, or pK for affinity models).
    var minGain: Float = 0.5
    /// Also require a hit to stay close to the reference's size and lipophilicity, so an
    /// improvement bought with extra weight does not pass for a better molecule.
    var limitGrowth: Bool = false
    var maxDeltaMW: Float = 50          // Da
    var maxDeltaLogP: Float = 1.0
    /// List only the hits.
    var hitsOnly: Bool = false

    // MARK: ADMET & Med-Chem Filters

    var filterLipinski: Bool = false     // off by default — too restrictive for initial exploration
    var filterVeber: Bool = false
    var filterHERG: Bool = false        // reject if hERG risk > 0.5
    var filterCYP: Bool = false         // reject if CYP2D6 or CYP3A4 > 0.5
    var filterBBB: Bool = false         // reject if predicted BBB permeability < 0.5
    var maxLogP: Float = 7.0            // generous default — user can tighten
    var maxMW: Float = 1000.0           // >= 999 = Off
    var maxTPSA: Float = 250.0          // >= 249 = Off
    var maxRotBonds: Int = 20           // >= 20 = Off
    var minSolubilityLogS: Float = -10.0 // <= -9.9 = Off
    /// Compute full ML ADMET properties for every passing analog during generation.
    var predictADMETOnGeneration: Bool = false
    /// Med-chem filters (1C)
    var filterPAINS: Bool = false
    var filterBrenk: Bool = false
    var minQED: Float = 0.0
    var maxSAScore: Float = 10.0
    var minFsp3: Float = 0.0
    /// Enumerate dominant protomer at receptor pH & unassigned stereoisomers before mini-docking (1C).
    var enumerateStates: Bool = true

    // MARK: 3D Exit-Vector Guidance (1B)

    var exitVectors: [ExitVectorSite] = []
    /// Graph atom indices targeted for focused scan/swap; empty = all eligible vectors.
    var selectedExitVectorAtoms: Set<Int> = []
    /// Filter blocked vectors and rank substituents by 3D clearance & local pocket polarity.
    var pocketGuidedEdits: Bool = false
    var minVectorClearance: Float = 2.5
    /// Display 3D exit-vector arrows in the Metal viewport.
    var showExitVectorsIn3D: Bool = false

    // MARK: Generation State

    var isGenerating: Bool = false
    var generationProgress: Float = 0
    var generationTask: Task<Void, Never>?

    // MARK: Analogs

    var analogs: [LeadOptAnalog] = []

    /// Match by the generated chemical form, never by display name. One row per
    /// form, even when the database contains several copies of the same SMILES.
    func redockEntries(in entries: [LigandEntry]) -> [LigandEntry] {
        let eligible = Set(analogs.filter(\.canRedock).map(\.smiles))
        guard !eligible.isEmpty else { return [] }
        var matches: [String: LigandEntry] = [:]
        for entry in entries where eligible.contains(entry.smiles) {
            if let previous = matches[entry.smiles], previous.hasPreparedStructure || !entry.hasPreparedStructure {
                continue
            }
            matches[entry.smiles] = entry
        }
        return entries.filter { matches[$0.smiles]?.id == $0.id }
    }

    /// Core-constrained mini-docking against the reference pose (via MCS template tethering).
    var coreConstraintMode: TemplateDockingMode = .tethered
    var coreTetherForceConstant: Float = 10.0
    var coreFlatBottomRadius: Float = 0.5

    // MARK: Mini-Docking

    var isDocking: Bool = false
    var dockingProgress: (current: Int, total: Int) = (0, 0)
    var dockingTask: Task<Void, Never>?

    // MARK: Comparison & Selection

    var selectedAnalogIndex: Int?
    var selectedAnalogIDs: Set<UUID> = []
    var showComparison: Bool = false

    // MARK: 3D Viewport Preview

    enum ViewportPreviewMode: String, CaseIterable, Identifiable, Sendable {
        case overlay = "Overlay"
        case solo = "Solo + Contacts"
        var id: String { rawValue }
    }

    var viewportPreviewMode: ViewportPreviewMode = .overlay
    var activeAnalogPoseIndex: Int = 0
    /// Whether the main 3D viewport is currently showing an analog in Solo mode (so we can restore the reference).
    var isPreviewingAnalogSolo: Bool = false

    // MARK: Multi-Round Optimization History

    struct OptimizationRoundSnapshot: Identifiable, Sendable {
        let id = UUID()
        let round: Int
        let referenceName: String
        let referenceScore: Float?
        let bestAnalogName: String?
        let bestAnalogScore: Float?
        let mw: Float?
        let logP: Float?
        let qed: Float?
        let analogCount: Int
        let hitCount: Int
    }

    var optimizationRound: Int = 1
    var optimizationHistory: [OptimizationRoundSnapshot] = []

    // MARK: Parameter defaults

    /// Restores the generation parameters, edit choices, property directions, hit criteria and
    /// ADMET filters to their defaults, keeping the reference and the generated analogs
    /// (`leadopt defaults`).
    func resetParameters() {
        let defaults = LeadOptimizationState()
        analogCount = defaults.analogCount
        similarityThreshold = defaults.similarityThreshold
        keepScaffold = defaults.keepScaffold
        editFamilies = defaults.editFamilies
        allowedGroupIDs = defaults.allowedGroupIDs
        deniedGroupIDs = defaults.deniedGroupIDs
        polarityDirection = defaults.polarityDirection
        rigidityDirection = defaults.rigidityDirection
        lipophilicityDirection = defaults.lipophilicityDirection
        sizeDirection = defaults.sizeDirection
        minGain = defaults.minGain
        limitGrowth = defaults.limitGrowth
        maxDeltaMW = defaults.maxDeltaMW
        maxDeltaLogP = defaults.maxDeltaLogP
        hitsOnly = defaults.hitsOnly
        filterLipinski = defaults.filterLipinski
        filterVeber = defaults.filterVeber
        filterHERG = defaults.filterHERG
        filterCYP = defaults.filterCYP
        filterBBB = defaults.filterBBB
        maxLogP = defaults.maxLogP
        maxMW = defaults.maxMW
        maxTPSA = defaults.maxTPSA
        maxRotBonds = defaults.maxRotBonds
        minSolubilityLogS = defaults.minSolubilityLogS
        predictADMETOnGeneration = defaults.predictADMETOnGeneration
        filterPAINS = defaults.filterPAINS
        filterBrenk = defaults.filterBrenk
        minQED = defaults.minQED
        maxSAScore = defaults.maxSAScore
        minFsp3 = defaults.minFsp3
        enumerateStates = defaults.enumerateStates
        selectedExitVectorAtoms = defaults.selectedExitVectorAtoms
        pocketGuidedEdits = defaults.pocketGuidedEdits
        minVectorClearance = defaults.minVectorClearance
        coreConstraintMode = defaults.coreConstraintMode
        coreTetherForceConstant = defaults.coreTetherForceConstant
        coreFlatBottomRadius = defaults.coreFlatBottomRadius
        miniDockBudget = defaults.miniDockBudget
    }

    // MARK: Computed

    var hasReference: Bool { !referenceSMILES.isEmpty }
    var referenceScore: Float? { referenceResult?.energy }
    var dockedAnalogCount: Int { analogs.filter { $0.status == .docked }.count }
    var pendingAnalogs: [LeadOptAnalog] { analogs.filter { $0.status == .generated } }
    var passedFilterCount: Int { analogs.filter { $0.status != .filtered && $0.status != .failed }.count }

    // MARK: Hits

    /// How a docked analog stands against the reference pose.
    enum HitVerdict: Equatable, Sendable {
        case hit
        /// Does not beat the reference by the minimum gain.
        case belowGain
        /// Beats the reference, but grew past the size or lipophilicity limit.
        case overLimit
    }

    /// Improvement of the analog's best pose over the reference pose, in the scoring method's
    /// units: positive when better, whichever way the method counts.
    func gain(of analog: LeadOptAnalog) -> Float? {
        guard let score = analog.bestScore, let reference = referenceScore else { return nil }
        return scoringMethod.improvement(of: score, over: reference)
    }

    /// nil while the analog has no pose score or the reference has none to compare with.
    func verdict(of analog: LeadOptAnalog) -> HitVerdict? {
        guard analog.status == .docked, let gain = gain(of: analog) else { return nil }
        guard gain > 0, gain >= minGain else { return .belowGain }
        if limitGrowth, (analog.deltaMW ?? 0) > maxDeltaMW || (analog.deltaLogP ?? 0) > maxDeltaLogP {
            return .overLimit
        }
        return .hit
    }

    var hitCount: Int { analogs.filter { verdict(of: $0) == .hit }.count }

    /// An analog as the list shows it, with its position in `analogs` (what `selectedAnalogIndex`
    /// and the console's row numbers refer to).
    struct ListedAnalog: Identifiable {
        let index: Int
        let analog: LeadOptAnalog
        var id: UUID { analog.id }
    }

    /// The analogs the list shows. "Hits only" keeps the selected analog so its summary never
    /// vanishes under the user, and waits until there is something to judge: a reference score
    /// and docked analogs. Before that the Hits card is hidden, so the toggle must not empty the list.
    var listedAnalogs: [ListedAnalog] {
        let hitsOnly = hitsOnly && referenceScore != nil && dockedAnalogCount > 0
        return analogs.enumerated().compactMap { index, analog in
            !hitsOnly || index == selectedAnalogIndex || verdict(of: analog) == .hit
                ? ListedAnalog(index: index, analog: analog) : nil
        }
    }
}

// MARK: - Lead Optimization Analog

struct LeadOptAnalog: Identifiable, Sendable {
    let id: UUID
    var name: String
    var smiles: String
    var molecule: MoleculeData?
    var descriptors: LigandDescriptors?
    var admet: ADMETPredictor.ADMETResult?
    /// RDKit PAINS/Brenk alerts, QED and SA Score (1C).
    var medChem: RDKitBridge.MedChemProfile?
    /// Which edit family produced this analog (scan, swap, bioisostere, etc.).
    var editFamily: AnalogEditFamily?
    /// Morgan Tanimoto similarity (0…1) to the reference compound.
    var tanimotoSimilarity: Float?
    /// Reason why this analog was filtered out, if `status == .filtered`.
    var filterReason: String?
    /// Dominant protomer/stereoisomer label selected for mini-docking (1C).
    var dockedStateLabel: String?
    var stereoVariantCount: Int = 1

    // Docking results (filled after mini-docking)
    var dockingResults: [DockingResult] = []
    /// Best pose score in `LeadOptimizationState.scoringMethod` units.
    var bestScore: Float?
    var bestPoseAtoms: [SIMD3<Float>] = []
    /// Heavy-atom RMSD (Å) of the MCS core between the docked analog and the reference pose.
    var coreRMSD: Float?
    var matchedCoreAtoms: Int?

    // Delta properties vs reference
    var deltaMW: Float?
    var deltaLogP: Float?
    var deltaTPSA: Float?
    var deltaRotBonds: Int?

    // Status
    var status: Status = .generated
    var canRedock: Bool { status == .generated || status == .prepared || status == .docked }

    enum Status: Sendable, Equatable {
        case generated      // SMILES created
        case prepared       // 3D coordinates generated
        case docked         // Docking complete
        case filtered       // Failed ADMET filters
        case failed         // RDKit/docking error
    }
}

extension ScoringMethod {
    func improvement(of score: Float, over baseline: Float) -> Float {
        baseline - score
    }

    /// Whether score `a` ranks ahead of `b`.
    func ranks(_ a: Float, before b: Float) -> Bool {
        improvement(of: a, over: b) > 0
    }
}
