// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import MetalKit

/// Docking, pocket detection, batch docking, virtual screening, and ML state
/// extracted from AppViewModel.
/// `@Observable` reference type so high-frequency docking progress ticks (e.g. `dockingGeneration`)
/// only invalidate views that observe those specific properties.
@Observable
final class DockingCoordinator {
    /// Creates an isolated settings-only copy for transactional validation/rollback in `DockingSettings`.
    func settingsDraft() -> DockingCoordinator {
        let copy = DockingCoordinator()
        copy.dockingConfig = dockingConfig
        copy.scoringMethod = scoringMethod
        copy.chargeMethod = chargeMethod
        copy.flexibleResidueConfig = flexibleResidueConfig
        return copy
    }
    // Pocket detection
    var detectedPockets: [BindingPocket] = []
    var selectedPocket: BindingPocket?

    // Docking state
    var isDocking: Bool = false
    var specializedRun: String?
    var engineBusy: Bool {
        isDocking || isBatchDocking || specializedRun != nil || screeningTask != nil
    }
    var singleDockingTask: Task<Bool, Never>?
    var isStoppingDocking: Bool {
        singleDockingTask?.isCancelled == true || batchDockingTask?.isCancelled == true
    }
    var dockingGeneration: Int = 0 {
        didSet {
            if dockingGeneration == 0 {
                bestEnergyTrace.removeAll()
            } else if dockingGeneration != oldValue, dockingBestEnergy.isFinite {
                bestEnergyTrace.append(dockingBestEnergy)
            }
        }
    }
    var dockingTotalGenerations: Int = 100
    var dockingBestEnergy: Float = .infinity
    /// Best score at each generation of the run in progress: the convergence curve of the
    /// docking HUD. Empty while live updates are paused, since the best score is then unknown.
    private(set) var bestEnergyTrace: [Float] = []
    // The scorer and the box belong to the run, even after the next one is configured.
    private var recordedScoringMethod: ScoringMethod?
    var resultScoringMethod: ScoringMethod { recordedScoringMethod ?? scoringMethod }
    private(set) var resultPocket: BindingPocket?
    private(set) var resultRevision: UInt64 = 0
    var dockingResults: [DockingResult] = [] {
        didSet {
            resultRevision &+= 1
            recordedScoringMethod = dockingResults.isEmpty ? nil : scoringMethod
            resultPocket = dockingResults.isEmpty ? nil : selectedPocket
            // Pose indices and contacts are local to one ranked result set.
            activePoseIndex = nil
            selectedPoseIndices.removeAll()
            currentInteractions = []
        }
    }
    func replaceResults(_ results: [DockingResult], scoredWith method: ScoringMethod,
                        pocket: BindingPocket? = nil) {
        dockingResults = results
        recordedScoringMethod = results.isEmpty ? nil : method
        if !results.isEmpty, let pocket { resultPocket = pocket }
    }
    var dockingConfig = DockingConfig()
    var dockingEngine: DockingEngine?
    var currentInteractions: [MolecularInteraction] = []
    var showInteractionDiagram: Bool = false
    /// Primary pose in the viewport, independent of checkboxes used for export and overlays.
    var activePoseIndex: Int?

    // Pharmacophore constraints
    var pharmacophoreConstraints: [PharmacophoreConstraintDef] = []

    // Template / core-constrained docking
    var templateConfig = TemplateDockingConfig()

    // Multi-receptor ensemble conformations (Jalon 3C)
    var receptorEnsemble: [ReceptorEnsembleMember] = []

    // Displaceable pocket waters detected for the current run (Jalon 3B)
    var activeDisplaceableWaters: [DisplaceableWater] = []

    // Receptor flexibility (induced fit)
    var flexibleResidueConfig = FlexibleResidueConfig()
    var flexDockingEngine: FlexDockingEngine?

    // Grid box state (persisted here so tab switches don't reset it)
    var gridCenter: SIMD3<Float> = .zero
    var gridHalfSize: SIMD3<Float> = SIMD3<Float>(repeating: 10)
    var gridInitialized: Bool = false

    // Docking timing
    var dockingDuration: TimeInterval = 0
    /// Final-population poses the last run scored before output selection (0 = unknown).
    var dockingPosesEvaluated: Int = 0
    var dockingStartTime: Date?

    // Multi-pose selection
    var selectedPoseIndices: Set<Int> = []

    /// Original ligand preserved before docking mutates the active ligand with pose transforms.
    var originalDockingLigand: Molecule?

    // Batch results remain available after rescoring the selected ligand.
    var batchScoringMethod: ScoringMethod = .vina
    var ligandTableScoringMethod: ScoringMethod {
        batchResults.isEmpty ? resultScoringMethod : batchScoringMethod
    }
    /// Keep the exact topology and atom order used for each batch job. Names
    /// need not be unique, and the database can be edited after docking.
    struct BatchResult: Identifiable {
        let ligand: LigandEntry
        let results: [DockingResult]
        var id: UUID { ligand.id }
        var ligandName: String { ligand.name }
    }
    var batchProteinID: UUID?
    var batchPocket: BindingPocket?
    var batchResults: [BatchResult] = []
    var isBatchDocking: Bool = false
    var batchProgress: (current: Int, total: Int) = (0, 0)
    var batchQueue: [LigandEntry] = []
    var batchDockingTask: Task<Void, Never>?

    /// Cached prepared protein for docking scoring. Avoids re-running the full
    /// preparation pipeline (H-bond network, charges) on every docking invocation.
    struct PreparedProteinCache {
        let protein: Molecule
        let report: ProteinPreparation.DockingPreparationReport
        let pH: Float
        let chargeMethod: ChargeMethod
        let source: ReceptorInput
    }
    var preparedProteinCache: PreparedProteinCache?

    // Virtual screening state
    var screeningPipeline: VirtualScreeningPipeline?
    var screeningState: VirtualScreeningPipeline.ScreeningState = .idle
    var screeningProgress: Float = 0
    var screeningHits: [VirtualScreeningPipeline.ScreeningHit] = []
    var screeningTask: Task<Void, Never>?

    // Results filter state (persists across tab switches)
    var resultsLipinskiFilter: Bool = false
    var resultsEnergyCutoff: Float = 0
    var resultsHasInitializedCutoffs: Bool = false

    // Pharmacophore editor
    var showPharmacophoreEditor: Bool = false

    // Search method and scoring method preferences
    var searchMethod: SearchMethod = .genetic
    var scoringMethod: ScoringMethod = .vina
    var chargeMethod: ChargeMethod = .gasteiger

    var drusML1SetupIssue: String? {
        guard scoringMethod == .drusML1 else { return nil }
        if dockingConfig.explicitRerankTopClusters == 0 {
            return "Enable explicit rescoring of at least one cluster for DrusML1."
        }
        if !flexibleResidueConfig.flexibleResidueIndices.isEmpty {
            return "Clear flexible residues to score a rigid receptor with DrusML1."
        }
        if pharmacophoreConstraints.contains(where: \.isEnabled) {
            return "Disable pharmacophore constraints to use DrusML1."
        }
        return nil
    }

    // Live ML scoring: cancellable task prevents stale predictions from blocking updates
    var liveScoringTask: Task<Void, Never>?

    // Fast docking mode: freeze and blur the 3D viewport on the last rendered frame while
    // disabling live pose extraction, CPU interaction detection, and Metal 3D redraws.
    var isLiveVisualPaused: Bool = false
    var frozenViewportImage: CGImage?
}

/// Search-budget presets shared by the Docking step's Preset buttons and the console
/// (`dock preset=…`): population × generations × runs plus a matching torsion policy.
enum DockingPreset: String, CaseIterable, Sendable {
    case auto = "Auto"
    case fast = "Fast"
    case standard = "Standard"
    case thorough = "Thorough"

    /// One-line description (button tooltip and console help).
    var help: String {
        switch self {
        case .auto: "Adapts parameters to protein/ligand complexity at launch"
        case .fast: "Quick exploration: 50 × 30 × 3"
        case .standard: "Balanced: 150 × 80 × 5"
        case .thorough: "Deep search: 300 × 200 × 10"
        }
    }

    /// Writes the preset's budget and torsion policy into `config`.
    func apply(to config: inout DockingConfig) {
        config.autoMode = self == .auto
        switch self {
        case .auto:
            config.populationSize = 200
            config.generationsPerRun = 150
            config.numRuns = 3
            config.applyTorsionSearchPreset(.balanced)
        case .fast:
            config.populationSize = 50
            config.generationsPerRun = 30
            config.numRuns = 3
            config.applyTorsionSearchPreset(.balanced)
        case .standard:
            config.populationSize = 150
            config.generationsPerRun = 80
            config.numRuns = 5
            config.applyTorsionSearchPreset(.balanced)
        case .thorough:
            config.populationSize = 300
            config.generationsPerRun = 200
            config.numRuns = 10
            config.applyTorsionSearchPreset(.exploratory)
        }
    }

    /// Whether `config` currently matches this preset (highlights the button, names the preset in `dock config`).
    func isActive(in config: DockingConfig) -> Bool {
        switch self {
        case .auto:     config.autoMode
        case .fast:     !config.autoMode && config.populationSize == 50 && config.generationsPerRun == 30 && config.numRuns == 3
        case .standard: !config.autoMode && config.populationSize == 150 && config.generationsPerRun == 80 && config.numRuns == 5
        case .thorough: !config.autoMode && config.populationSize == 300 && config.generationsPerRun == 200 && config.numRuns == 10
        }
    }
}
