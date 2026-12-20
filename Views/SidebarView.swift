// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import AppKit

/// Pipeline steps in processing order, plus utility tools (stepNumber == nil).
/// Declaration order defines `allCases`.
enum SidebarTab: String, CaseIterable {
    case search           = "Search"
    case preparation      = "Preparation"
    case ligands          = "Ligands"
    case bindingSite      = "Binding Site"
    case dock             = "Docking"
    case results          = "Results"
    case leadOptimization = "Lead Opt"
    case sequence         = "Sequence"      // utility, not a numbered step

    var icon: String {
        switch self {
        case .search:           "magnifyingglass"
        case .preparation:      "wrench.and.screwdriver"
        case .ligands:          "hexagon"
        case .bindingSite:      "scope"
        case .dock:             "arrow.down.right.and.arrow.up.left"
        case .results:          "chart.bar.doc.horizontal"
        case .leadOptimization: "arrow.triangle.branch"
        case .sequence:         "list.bullet.indent"
        }
    }

    /// Label used in the toolbar step bar.
    var shortTitle: String {
        switch self {
        case .search:           "Search"
        case .preparation:      "Prepare"
        case .ligands:          "Ligands"
        case .bindingSite:      "Site"
        case .dock:             "Dock"
        case .results:          "Results"
        case .leadOptimization: "Lead Opt"
        case .sequence:         "Sequence"
        }
    }

    var subtitle: String {
        switch self {
        case .search:           "Load or fetch a protein"
        case .preparation:      "Clean, repair & protonate"
        case .ligands:          "Build the compound set"
        case .bindingSite:      "Find the pocket & grid box"
        case .dock:             "Configure & run"
        case .results:          "Analyze & export poses"
        case .leadOptimization: "Generate & rank analogs"
        case .sequence:         "Inspect chains & residues"
        }
    }

    var stepNumber: Int? {
        switch self {
        case .search:           1
        case .preparation:      2
        case .ligands:          3
        case .bindingSite:      4
        case .dock:             5
        case .results:          6
        case .leadOptimization: 7
        case .sequence:         nil
        }
    }

    var isPipelineStep: Bool { stepNumber != nil }

    var nextStep: SidebarTab? {
        switch self {
        case .search:           .preparation
        case .preparation:      .ligands
        case .ligands:          .bindingSite
        case .bindingSite:      .dock
        case .dock:             .results
        case .results:          .leadOptimization
        case .leadOptimization, .sequence: nil
        }
    }

    /// The step to suggest after this one, shared by the step footers' "Continue to …" links and
    /// the status strip's "Up next" hint so they always agree. Input steps that are already
    /// satisfied (a ligand is loaded, a site is defined) are skipped; Docking, Results and Lead Opt
    /// are never skipped, since "done" there only means output exists, not that it was reviewed.
    @MainActor
    func suggestedNextStep(in viewModel: AppViewModel) -> SidebarTab? {
        var candidate = nextStep
        while let step = candidate, step.isSkippableWhenDone, step.status(in: viewModel) == .done {
            candidate = step.nextStep
        }
        return candidate
    }

    private var isSkippableWhenDone: Bool {
        switch self {
        case .search, .preparation, .ligands, .bindingSite: true
        case .dock, .results, .leadOptimization, .sequence: false
        }
    }

    var previousStep: SidebarTab? {
        SidebarTab.allCases.first { $0.nextStep == self }
    }

    /// Menu / shortcut position: steps 1…7, then Sequence as 8.
    var shortcutNumber: Int { stepNumber ?? SidebarTab.allCases.count }

    /// Asks the shell to show this step (handled by `ContentView`, which also reveals the navigator).
    @MainActor
    func request(in viewModel: AppViewModel) {
        viewModel.workspace.requestedTab = self
        viewModel.workspace.requestedTabToken &+= 1
    }
}

// MARK: - Step status & summary

extension SidebarTab {
    /// Progress of this step for the toolbar step-bar badges and the debug-bar hint. `nil` for tools.
    @MainActor
    func status(in viewModel: AppViewModel) -> DSStepStatus? {
        let molecules = viewModel.molecules
        let docking = viewModel.docking
        let hasProtein = molecules.protein != nil
        let hasDockingOutput = !docking.dockingResults.isEmpty || !docking.batchResults.isEmpty
            || !docking.screeningHits.isEmpty

        switch self {
        case .search:
            return hasProtein ? .done : .ready
        case .preparation:
            if molecules.proteinPrepared { return .done }
            guard hasProtein else { return .blocked }
            if let report = molecules.preparationReport,
               !report.missingResidues.isEmpty || !report.chainBreaks.isEmpty || report.clashCount > 0 {
                return .attention
            }
            return .ready
        case .ligands:
            return molecules.ligand != nil || !docking.batchQueue.isEmpty ? .done : .ready
        case .bindingSite:
            if docking.gridInitialized || docking.selectedPocket != nil { return .done }
            return hasProtein ? .ready : .blocked
        case .dock:
            if docking.isDocking || docking.isBatchDocking { return .running }
            if hasDockingOutput { return .done }
            return hasProtein && molecules.ligand != nil ? .ready : .blocked
        case .results:
            return hasDockingOutput ? .done : .blocked
        case .leadOptimization:
            if !viewModel.leadOpt.analogs.isEmpty { return .done }
            return !docking.dockingResults.isEmpty || !docking.screeningHits.isEmpty ? .ready : .blocked
        case .sequence:
            return nil
        }
    }

    /// One-line, data-driven summary shown under the step header.
    @MainActor
    func summary(in viewModel: AppViewModel) -> String? {
        let molecules = viewModel.molecules
        let docking = viewModel.docking
        switch self {
        case .search:
            guard let protein = molecules.protein else { return nil }
            return "\(protein.name) · \(protein.chains.count) chain\(protein.chains.count == 1 ? "" : "s") · \(protein.atomCount.formatted()) atoms"
        case .preparation:
            guard let protein = molecules.protein else { return nil }
            return molecules.proteinPrepared
                ? "Prepared · \(protein.atomCount.formatted()) atoms"
                : "\(protein.name) · not prepared yet"
        case .ligands:
            let count = viewModel.ligandDB.count
            let library = "\(count) ligand\(count == 1 ? "" : "s") in library"
            if let ligand = molecules.ligand { return "\(ligand.name) · \(library)" }
            return count > 0 ? library : nil
        case .bindingSite:
            guard docking.gridInitialized || docking.selectedPocket != nil else { return nil }
            let size = docking.gridHalfSize * 2
            let box = String(format: "%.0f×%.0f×%.0f Å", size.x, size.y, size.z)
            if let pocket = docking.selectedPocket { return "\(pocket.displayName) · \(box)" }
            return "Custom box · \(box)"
        case .dock:
            // Live progress belongs to the canvas HUD and the toolbar capsule; the header keeps
            // describing the configured search so the three never repeat each other.
            return "\(docking.searchMethod.rawValue) · \(docking.scoringMethod.rawValue)"
        case .results:
            let results = docking.dockingResults
            guard let best = results.first else {
                return docking.batchResults.isEmpty ? nil : "\(docking.batchResults.count) ligands docked"
            }
            let method = docking.resultScoringMethod
            let score = String(format: "%.1f", best.energy)
            return "\(results.count) pose\(results.count == 1 ? "" : "s") · best \(score) \(method.unitLabel)"
        case .leadOptimization:
            let analogs = viewModel.leadOpt.analogs
            guard !analogs.isEmpty else { return nil }
            return "\(analogs.count) analogs · \(viewModel.leadOpt.dockedAnalogCount) docked"
        case .sequence:
            guard let protein = molecules.protein else { return nil }
            // Count amino acids only (as the Sequence overview and Inspector do), not waters or caps.
            let aminoAcids = protein.residues.filter(\.isStandard)
            let chains = Set(aminoAcids.map(\.chainID)).count
            return "\(chains) chain\(chains == 1 ? "" : "s") · \(aminoAcids.count.formatted()) residues"
        }
    }
}

/// The currently shown step, published to menu commands (Next / Previous Step).
extension FocusedValues {
    @Entry var selectedStep: Binding<SidebarTab>?
}


