// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI
import Charts
import UniformTypeIdentifiers

/// Step 6 — analyze & export poses. Summary first, then the pose list, batch
/// and screening results; exports and the hand-off to Lead Opt live in the
/// pinned footer.
struct ResultsTabView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(ConsoleSession.self) private var console
    @Environment(AssistantSession.self) private var assistantSession
    @Environment(\.openWindow) private var openWindow

    @State private var showMultiPoseAnalysis = false
    @State private var showPLIFAnalysis = false
    @State private var showEnergyBreakdown = false
    @State private var showStabilitySheet = false
    @State private var multiPoseInitialMode: MultiPoseAnalysisSheet.Mode = .rmsd
    @State private var pendingCommand = ""
    @State private var pendingRevision: UInt64 = 0
    @State private var confirmCommand = false
    @State private var confirmScreening = false
    private let screeningConfig = VirtualScreeningPipeline.ScreeningConfig()
    @State private var screeningLibrary: [(name: String, smiles: String)] = []
    @State private var postProcessMessage: String? = nil
    private var activePoseIndex: Int? { viewModel.docking.activePoseIndex }
    @AppStorage("ui.results.detailsExpanded") private var detailsExpanded = false

    private static let poseListLimit = 50
    private static let topMeanCount = 10
    private static let batchListLimit = 10

    var body: some View {
        Group {
            if isEmpty {
                DSStepScaffold { emptyState } footer: { screeningControls }
            } else {
                DSStepScaffold {
                    summaryCard
                    if showsBatchCard { batchCard }
                    if showsPosesCard { posesCard }
                    if !viewModel.docking.screeningHits.isEmpty { screeningCard }
                } footer: {
                    screeningControls
                    footer
                }
            }
        }
        .confirmationDialog("Run \(pendingCommand) on the current poses?", isPresented: $confirmCommand, titleVisibility: .visible) {
            Button("Run on Current Results") { runPostProcessing(pendingCommand, revision: pendingRevision) }
        } message: {
            Text("This updates the current results and may change coordinates or ranking. The command and its output appear in Terminal.")
        }
        .confirmationDialog("Screen \(min(screeningLibrary.count, screeningConfig.maxMolecules)) compounds?", isPresented: $confirmScreening, titleVisibility: .visible) {
            Button("Start Screening") {
                guard canScreen else { return }
                DockingSite(viewModel: viewModel).ensurePocketFromGrid()
                if viewModel.startScreening(library: screeningLibrary, config: screeningConfig) == nil {
                    postProcessMessage = "Screening could not start. Check the site and activity log."
                } else {
                    postProcessMessage = nil
                }
            }
        } message: {
            if screeningLibrary.count > screeningConfig.maxMolecules {
                Text("The default limit includes only the first \(screeningConfig.maxMolecules) of \(screeningLibrary.count) compounds with SMILES, in library order. This replaces previous screening hits.")
            } else {
                Text("Screen the library at the current site using the default screening settings. Each compound with a SMILES string contributes one entry. This replaces previous screening hits.")
            }
        }
        .onChange(of: viewModel.docking.screeningHits.count) { _, _ in
            initializeCutoffsIfNeeded()
        }
        .sheet(isPresented: $showMultiPoseAnalysis) {
            MultiPoseAnalysisSheet(initialMode: multiPoseInitialMode)
                .environment(viewModel)
        }
        .sheet(isPresented: $showPLIFAnalysis) {
            PLIFAnalysisSheet()
                .environment(viewModel)
        }
        .sheet(isPresented: $showEnergyBreakdown) {
            PoseEnergyAnalysisSheet()
                .environment(viewModel)
        }
        .sheet(isPresented: $showStabilitySheet) {
            PoseStabilitySheet()
                .environment(viewModel)
        }
    }

    // MARK: - State helpers

    private var method: ScoringMethod { viewModel.docking.resultScoringMethod }
    private var results: [DockingResult] { viewModel.docking.dockingResults }

    private var isScreeningRunning: Bool { viewModel.docking.screeningTask != nil }

    private var canProcess: Bool {
        !viewModel.docking.engineBusy && !viewModel.leadOpt.isDocking && !console.isRunning
            && !viewModel.workspace.isLoading && !viewModel.molecules.isMinimizing && viewModel.molecules.protein != nil
    }

    private var canScreen: Bool {
        canProcess && viewModel.pocketDetectionTask == nil
            && DockingSite(viewModel: viewModel).hasGrid && viewModel.constraintIssue == nil
            && viewModel.ligandDB.compoundGroups.contains { !$0.displaySMILES.isEmpty }
    }

    private var screeningControls: some View {
        VStack(spacing: DS.Space.s) {
            if let postProcessMessage { PanelHint(text: postProcessMessage, icon: "info.circle") }
            if isScreeningRunning {
                Button("Stop Screening", role: .destructive) { viewModel.cancelScreening() }
            } else {
                if case .failed(let reason) = viewModel.docking.screeningState {
                    PanelHint(text: reason, icon: "exclamationmark.triangle")
                } else if case .complete(0, _) = viewModel.docking.screeningState {
                    PanelHint(text: "Screening completed without hits.", icon: "info.circle")
                }
                Button {
                    screeningLibrary = viewModel.ligandDB.compoundGroups.compactMap { group in
                        group.displaySMILES.isEmpty ? nil : (group.name, group.displaySMILES)
                    }
                    confirmScreening = !screeningLibrary.isEmpty
                } label: {
                    Label("Screen Ligand Library…", systemImage: "flask")
                }
                .buttonStyle(.dsSecondary)
                .disabled(!canScreen)
                .help(viewModel.constraintIssue ?? "Requires a receptor, a site and a library containing SMILES.")
                .accessibilityIdentifier("studio.screenLibrary")
            }
        }
    }

    private var isEmpty: Bool {
        results.isEmpty
            && viewModel.docking.batchResults.isEmpty
            && viewModel.docking.screeningHits.isEmpty
            && !viewModel.docking.isBatchDocking
    }

    private var hasDockingSummary: Bool { !results.isEmpty && !viewModel.docking.isDocking }
    private var showsBatchCard: Bool { viewModel.docking.isBatchDocking || !viewModel.docking.batchResults.isEmpty }
    private var showsPosesCard: Bool { hasDockingSummary && !viewModel.docking.isBatchDocking }

    private func tone(_ value: Float) -> DSTone {
        DSScore.tone(energy: value)
    }

    // MARK: - Empty state

    @ViewBuilder
    private var emptyState: some View {
        Group {
            if viewModel.docking.isDocking || isScreeningRunning {
                DSEmptyState("Run in Progress",
                             systemImage: "hourglass",
                             description: "Results appear here as soon as the run finishes.") {
                    openDatabaseButton
                }
            } else {
                DSEmptyState("No Results Yet",
                             systemImage: "chart.bar.doc.horizontal",
                             description: "Ranked poses, scores and interactions appear here after a docking run. Earlier runs stay available in the Results Database.") {
                    // Stacked: side by side the two buttons are wider than the navigator at its minimum width.
                    VStack(spacing: DS.Space.s) {
                        Button {
                            SidebarTab.dock.request(in: viewModel)
                        } label: {
                            Label("Go to Docking", systemImage: SidebarTab.dock.icon)
                        }
                        .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))
                        openDatabaseButton
                    }
                }
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.top, DS.Space.xxl)
    }

    private var openDatabaseButton: some View {
        Button { openWindow(id: "results-database") } label: {
            Label("Open Results Database", systemImage: "tablecells")
        }
        .buttonStyle(DSSecondaryButtonStyle(fullWidth: false))
        .help("Browse every pose with scores, interactions and correlation analysis (⇧⌘R)")
        .accessibilityIdentifier(AccessibilityID.resultsOpenDB)
    }

    // MARK: - Summary

    private var summaryCard: some View {
        PanelCard("Summary", icon: "chart.bar.doc.horizontal", accessory: {
            if !showsPosesCard { databaseButton }
        }) {
            if hasDockingSummary {
                dockingSummary
            } else if !viewModel.docking.batchResults.isEmpty {
                batchSummary
            } else if !viewModel.docking.screeningHits.isEmpty {
                screeningMetrics
            } else if viewModel.docking.isBatchDocking {
                PanelHint(text: "Batch docking is running — ligands appear below as they finish.",
                          icon: "hourglass")
            } else {
                PanelHint(text: "Docking is running — the summary updates when the run finishes.",
                          icon: "hourglass")
            }
        }
    }

    private var databaseButton: some View {
        Button { openWindow(id: "results-database") } label: {
            Label("Database", systemImage: "tablecells")
                .font(DS.Font.secondary.weight(.medium))
        }
        .buttonStyle(.borderless)
        .help("Open the Results Database with every pose, scores and interactions (⇧⌘R)")
        .accessibilityIdentifier(AccessibilityID.resultsOpenDB)
    }

    @ViewBuilder
    private var dockingSummary: some View {
        let scores = results.map { $0.energy }
        let best = scores.first ?? 0
        // Mean over the top poses, not the whole population: unconverged GA individuals
        // (positive, clashing energies) dominate an all-pose mean and make it meaningless.
        let topScores = scores.prefix(Self.topMeanCount)
        let topMean = topScores.isEmpty ? 0 : topScores.reduce(0, +) / Float(topScores.count)
        let clusters = Set(results.map(\.clusterID).filter { $0 >= 0 }).count

        VStack(alignment: .leading, spacing: DS.Space.m) {
            if let name = ligandDisplayName {
                DSTag(name, tone: .ligand, systemImage: "hexagon")
            }
            DSMetricStrip {
                DSMetric("Best", value: String(format: "%.1f", best), unit: method.unitLabel, tone: tone(best))
                DSMetric("Top-\(topScores.count) mean", value: String(format: "%.1f", topMean), unit: method.unitLabel)
                DSMetric("Poses", value: "\(results.count)")
                DSMetric("Clusters", value: "\(clusters)")
            }
            if showsPosesCard {
                let index = activePoseIndex ?? 0
                Button { openDiagram(index) } label: {
                    Label("Interaction Diagram · #\(index + 1)", systemImage: "point.3.connected.trianglepath.dotted")
                }
                .buttonStyle(.dsPrimary)
                .disabled(viewModel.molecules.protein == nil ||
                          (viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand) == nil)
                .help("Open the interaction diagram for pose #\(index + 1)")
                poseTools
            }
            poseBustersRow
            // Run details stay one click away so the pose list starts above the fold.
            PanelDisclosure("Run details", icon: "list.bullet.rectangle", isExpanded: $detailsExpanded) {
                VStack(alignment: .leading, spacing: DS.Space.m) {
                    runDetails
                    if let top = results.first, method != .drusML1 {
                        bestPoseTerms(top)
                    }
                    if results.count > 1 {
                        ScoreLandscapeChart(
                            scores: Array(scores.prefix(Self.poseListLimit)),
                            unit: method.unitLabel,
                            activeIndex: activePoseIndex
                        ) { index in viewPose(index) }
                    }
                }
            }
        }
    }

    /// Every tool that works on the listed poses, as menus on one line so the list itself starts
    /// above the fold.
    private var poseTools: some View {
        let noProtein = viewModel.molecules.protein == nil
        return HStack(spacing: DS.Space.s) {
            Menu {
                Section("Refine") {
                    postProcessButton("Complex (GBSA)", command: "refine complex")
                    postProcessButton("OpenMM", command: "refine openmm")
                    postProcessButton("GFN2-xTB", command: "refine gfn2")
                }
                Section("Rescore") {
                    postProcessButton("GBVI/WSA", command: "rescore gbwsa")
                    postProcessButton("DrusML1", command: "rescore drusml1")
                    postProcessButton("PIGNet2", command: "rescore pignet2")
                    postProcessButton("MMFF94 Strain", command: "strain")
                }
            } label: {
                Label("Refine or Rescore", systemImage: "sparkles")
                    .frame(maxWidth: .infinity)
            }
            .disabled(!canProcess)
            .accessibilityIdentifier("studio.processPoses")

            Menu {
                Button("PLIF Fingerprints…", systemImage: "barcode.viewfinder") { showPLIFAnalysis = true }
                    .help("Compute 11-bit per-residue Protein–Ligand Interaction Fingerprints, Tanimoto clusters, and CSV/JSON export")
                Button("Energy Breakdown & BUPA…", systemImage: "flame") { showEnergyBreakdown = true }
                    .help("Per-residue energy hotspots, ligand atom contributions, buried unsatisfied polar atoms (BUPA), and ΔSASA pocket fit")
                Button("Stability Mini-MD…", systemImage: "waveform.path.ecg") { showStabilitySheet = true }
                    .disabled(!PoseStabilityAnalyzer.isAvailable)
                    .help("Short OpenMM Langevin pocket dynamics to check ligand RMSD stability and PLIF interaction persistence")
            } label: {
                Label("Analyze", systemImage: "chart.xyaxis.line")
                    .frame(maxWidth: .infinity)
            }
            .disabled(noProtein)
            .help("PLIF fingerprints, per-residue energy breakdown and a short stability simulation")

            Menu {
                Button("Export HTML Report…") { exportAnalysisReport(format: .html) }
                Button("Export Markdown Report…") { exportAnalysisReport(format: .markdown) }
            } label: {
                Label("Export Report", systemImage: "doc.richtext")
                    .frame(maxWidth: .infinity)
            }
            .disabled(noProtein)
            .help("Export a self-contained HTML or Markdown post-analysis report with SVG depiction, hotspots, BUPA and reproducibility metadata")

            Button {
                assistantSession.diagnoseActivePoseAndSuggestEdits()
                openWindow(id: AssistantWindow.id)
            } label: {
                Label("AI Diagnose", systemImage: "sparkles")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.dsSecondary)
            .disabled(noProtein || assistantSession.isGenerating)
            .help("Send energy hotspots, BUPA and 3D exit vectors to the local MLX Assistant for Lead Optimization suggestions")
        }
    }

    private var ligandDisplayName: String? {
        guard let ligand = viewModel.molecules.ligand, !ligand.name.isEmpty else { return nil }
        if let entry = viewModel.ligandDB.entries.first(where: { $0.name == ligand.name || $0.smiles == (ligand.smiles ?? "") }),
           let parent = entry.parentName {
            return "\(ligand.name) ◂ \(parent)"
        }
        return ligand.name
    }

    /// "10 runs × 200 gen × 300" for multi-run GA, matching the preset and the live progress readout.
    private func samplingText(_ docking: DockingCoordinator) -> String {
        let config = docking.dockingConfig
        let total = docking.dockingTotalGenerations
        if config.numRuns > 1, config.generationsPerRun > 0, total == config.numGenerations {
            return "\(config.numRuns) runs × \(config.generationsPerRun) gen × \(config.populationSize)"
        }
        return "\(total) gen × \(config.populationSize)"
    }

    private var runDetails: some View {
        let docking = viewModel.docking
        return Grid(alignment: .leading, horizontalSpacing: DS.Space.l, verticalSpacing: DS.Space.xxs) {
            detailRow("Search", docking.searchMethod.rawValue)
            detailRow("Scoring", method.shortLabel)
            if results.first?.siteRankDelta != nil {
                detailRow("Pose order", method == .drusML1 ? "Pose quality" : "Site consensus")
            } else if method == .drusML1 {
                detailRow("Pose order", "Interaction energy")
            }
            if docking.dockingDuration > 0 {
                detailRow("Wall time", formatDuration(docking.dockingDuration))
            }
            detailRow("Sampling", samplingText(docking))
            if docking.dockingPosesEvaluated > 0 {
                // Final-population poses kept after DockingEngine's Vina-style output selection
                // (energy window, duplicate removal, outputMaxClusters modes).
                detailRow("Kept", "\(results.count) of \(docking.dockingPosesEvaluated) poses")
            }
            if let lastGen = results.map(\.generation).max() {
                detailRow("Last improvement", "Gen \(lastGen)")
            }
            if let bestGB = results.compactMap(\.gbwsaEnergy).min() {
                detailRow("Best GBVI/WSA", String(format: "%.2f kcal/mol", bestGB))
            }
        }
    }

    private func postProcessButton(_ title: String, command: String) -> some View {
        Button(title) {
            pendingCommand = command
            pendingRevision = viewModel.docking.resultRevision
            confirmCommand = true
        }
    }

    private func exportAnalysisReport(format: AnalysisReportFormat) {
        let index = activePoseIndex
        guard let protein = viewModel.molecules.protein,
              let placement = viewModel.ligandPlacement(pose: index),
              let breakdown = viewModel.analyzePoseEnergyBreakdown(pose: index) else {
            postProcessMessage = "No pose available for report export."
            return
        }
        let panel = NSSavePanel()
        panel.allowedContentTypes = format == .html ? [.html] : [.plainText]
        let ligName = (viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand)?.name ?? placement.label
        panel.nameFieldStringValue = "\(ligName)_report.\(format == .html ? "html" : "md")"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        let result = index.flatMap { results.indices.contains($0) ? results[$0] : nil }
        let smiles = (viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand)?.smiles ?? ""
        let plif = PLIFAnalyzer.computeFingerprint(
            proteinAtoms: protein.atoms,
            ligandHeavyAtoms: placement.atoms,
            ligandPositions: placement.positions,
            poseIndex: index ?? 0,
            ligandName: ligName,
            score: result?.energy ?? 0
        )
        let pH = viewModel.molecules.protonationPH
        let activeMethod = method
        let receptorName = protein.name
        let poseRank = (index ?? 0) + 1
        let snippet = "prep pH=\(String(format: "%.1f", pH)); dock set scoring=\(ConsoleNames.scoring(activeMethod)); dock; breakdown pose=\(poseRank); bupa pose=\(poseRank)"
        Task {
            let svg = smiles.isEmpty ? nil : await RDKitBridge.moleculeToSVG(smiles: smiles, width: 320, height: 220)
            let input = AnalysisReportInput(
                receptorName: receptorName,
                ligandName: ligName,
                ligandSMILES: smiles,
                prepPH: pH,
                scoringMethod: activeMethod,
                poseRank: poseRank,
                result: result,
                breakdown: breakdown,
                plifBits: Array(plif.bits),
                stability: nil,
                svgDepiction: svg,
                druseScriptSnippet: snippet,
                generatedAt: Date()
            )
            let content = AnalysisReportExporter.render(input, format: format)
            do {
                try content.write(to: url, atomically: true, encoding: .utf8)
                postProcessMessage = "Saved \(url.lastPathComponent)"
            } catch {
                postProcessMessage = error.localizedDescription
            }
        }
    }

    private func runPostProcessing(_ command: String, revision: UInt64) {
        Task {
            guard canProcess, revision == viewModel.docking.resultRevision else {
                postProcessMessage = "The results or engine state changed. Review the current poses before retrying."
                return
            }
            postProcessMessage = "Running \(command)…"
            await console.submit(command)
            postProcessMessage = console.transcript.last?.plainText
        }
    }

    private func detailRow(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label)
                .foregroundStyle(.secondary)
            Text(value)
                .monospacedDigit()
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .font(DS.Font.secondary)
    }

    @ViewBuilder
    private var poseBustersRow: some View {
        if results.contains(where: { $0.validity != nil }) {
            let validCount = results.filter { $0.validity?.passed == true }.count
            let allPassed = validCount == results.count
            let failures = results.first(where: { $0.validity?.passed == false })?.validity?.failures ?? []
            PanelHighlightRow(color: allPassed ? DS.Color.success : DS.Color.warning) {
                HStack(spacing: DS.Space.s) {
                    Image(systemName: allPassed ? "checkmark.seal.fill" : "exclamationmark.shield.fill")
                        .foregroundStyle(allPassed ? DS.Color.success : DS.Color.warning)
                    Text("PoseBusters \(validCount)/\(results.count) passed")
                        .font(DS.Font.secondary.weight(.medium))
                        .monospacedDigit()
                    Spacer(minLength: DS.Space.xs)
                    if !allPassed, !failures.isEmpty {
                        Text(failures.prefix(2).joined(separator: ", "))
                            .font(DS.Font.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .help(failures.joined(separator: "\n"))
                    }
                }
            }
        }
    }

    private func bestPoseTerms(_ best: DockingResult) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.xs) {
            PanelSubheader(title: "Best pose terms")
            HStack(spacing: DS.Space.s) {
                termCell("vdW", best.stericEnergy)
                termCell("Hydro", best.hydrophobicEnergy)
                termCell("H-bond", best.hbondEnergy)
                termCell("Torsion", best.torsionPenalty)
                termCell("Intra+", best.intraAndOtherEnergy)
                    .help("Ligand intramolecular energy, boundary and constraint penalties, and scoring corrections. The five terms sum to the score.")
            }
        }
    }

    private func termCell(_ label: String, _ value: Float) -> some View {
        VStack(spacing: 1) {
            Text(String(format: "%.1f", value))
                .font(DS.Font.monoSmall.weight(.semibold))
                .monospacedDigit()
                .foregroundStyle(value < 0 ? DS.Color.success : DS.Color.scorePoor)
            Text(label)
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private var batchSummary: some View {
        let batch = viewModel.docking.batchResults
        let method = viewModel.docking.batchScoringMethod
        VStack(alignment: .leading, spacing: DS.Space.m) {
            if let top = batch.first {
                HStack(spacing: DS.Space.s) {
                    Text("Top hit")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                    DSTag(top.ligandName, tone: .ligand, systemImage: "trophy")
                }
            }
            DSMetricGrid(columns: 2) {
                if let bestScore = batch.first?.results.first?.energy {
                    DSMetric("Best", value: String(format: "%.1f", bestScore), unit: method.unitLabel, tone: DSScore.tone(energy: bestScore))
                }
                DSMetric("Ligands", value: "\(batch.count)")
            }
        }
    }

    private var screeningMetrics: some View {
        DSMetricGrid(columns: 3) {
            DSMetric("Hits", value: "\(filteredScreeningHits.count)")
            DSMetric("Screened", value: "\(totalScreened)")
            if let best = filteredScreeningHits.first {
                DSMetric("Best", value: String(format: "%.1f", best.compositeScore), tone: tone(best.compositeScore))
            }
        }
    }

    // MARK: - Poses

    private var posesCard: some View {
        PanelCard("Poses", icon: "list.number", accessory: {
            HStack(spacing: DS.Space.m) {
                DSTag("\(results.count)")
                databaseButton
                if viewModel.molecules.ligand != nil {
                    Button { viewModel.clearPosesFromView() } label: {
                        Image(systemName: "eye.slash")
                        .font(DS.Font.secondary.weight(.medium))
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(.secondary)
                    .help("Clear poses and interaction lines from the 3D viewport")
                    .accessibilityLabel("Clear Poses from View")
                    .accessibilityIdentifier(AccessibilityID.resultsClearPoses)
                }
            }
        }) {
            VStack(alignment: .leading, spacing: DS.Space.s) {
                if viewModel.docking.selectedPoseIndices.isEmpty {
                    PanelHint(text: "Click a row to show it in 3D. Tick poses to overlay, compare or export them together.",
                              icon: "hand.point.up.left")
                } else {
                    selectionBar
                }
                let reference = results.first?.transformedAtomPositions ?? []
                let canOptimize = (viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand) != nil
                VStack(spacing: DS.Space.xxs) {
                    ForEach(Array(results.prefix(Self.poseListLimit).enumerated()), id: \.offset) { idx, result in
                        PoseRow(
                            index: idx,
                            result: result,
                            method: method,
                            rmsd: LigandMetrics.rmsd(result.transformedAtomPositions, reference),
                            isChecked: viewModel.docking.selectedPoseIndices.contains(idx),
                            isActive: activePoseIndex == idx,
                            canOptimize: canOptimize && idx == 0,
                            onToggle: { viewModel.togglePoseSelection(at: idx) },
                            onView: { viewPose(idx) },
                            onDiagram: { openDiagram(idx) },
                            onSave: { viewModel.exportDockingPosePDB(at: idx) },
                            onOptimize: { viewModel.optimizeBestPose() }
                        )
                    }
                }
                if results.count > Self.poseListLimit {
                    PanelHint(text: "+ \(results.count - Self.poseListLimit) more poses — open the Results Database to browse all.",
                              icon: "ellipsis.circle")
                }
            }
        }
    }

    private var selectionBar: some View {
        let count = viewModel.docking.selectedPoseIndices.count
        return PanelHighlightRow(color: DS.Color.accent) {
            VStack(alignment: .leading, spacing: DS.Space.s) {
                HStack(spacing: DS.Space.m) {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(DS.Color.accent)
                    Text("\(count) selected")
                        .font(DS.Font.secondary.weight(.medium))
                        .monospacedDigit()
                    Spacer(minLength: DS.Space.xs)
                    Button("View") { viewModel.showSelectedPoses() }
                        .help("Show selected poses in the 3D viewport (best as primary, others as ghosts)")
                        .accessibilityIdentifier(AccessibilityID.resultsViewSelected)
                    Menu("Export") {
                        Button("Export as SDF…") { viewModel.exportSelectedDockingPosesSDF() }
                        Button("Export as PDB…") { viewModel.exportSelectedDockingPosesPDB() }
                        Button("Export as CSV…") { viewModel.exportSelectedDockingPosesCSV() }
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                    .help("Export selected poses (SDF / PDB / CSV)")
                    Button("Clear") { viewModel.docking.selectedPoseIndices.removeAll() }
                        .help("Clear the pose selection")
                        .accessibilityIdentifier(AccessibilityID.resultsClearSelection)
                }
                .font(DS.Font.secondary)
                .buttonStyle(.borderless)
                Button {
                    multiPoseInitialMode = count >= 2 ? .rmsd : .interactions
                    showMultiPoseAnalysis = true
                } label: {
                    Label("Multi-Pose Analysis…", systemImage: "square.stack.3d.up")
                }
                .buttonStyle(.dsSecondary)
                .help(count >= 2
                      ? "Pairwise RMSD and per-residue interaction fingerprints of the \(count) selected poses"
                      : "Interaction fingerprint of the selected pose (tick 2 or more to compare RMSD)")
            }
        }
    }

    private func viewPose(_ index: Int) {
        viewModel.showDockingPose(at: index)
    }

    private func openDiagram(_ index: Int) {
        if activePoseIndex != index { viewPose(index) }
        guard activePoseIndex == index else { return }
        openWindow(id: "interaction-diagram")
    }

    // MARK: - Batch

    private var batchCard: some View {
        let batch = viewModel.docking.batchResults
        return PanelCard("Batch Docking", icon: "square.stack.3d.down.right", accessory: {
            DSTag("\(batch.count) ligands")
        }) {
            VStack(alignment: .leading, spacing: DS.Space.s) {
                if viewModel.docking.isBatchDocking {
                    batchProgress
                }
                VStack(spacing: DS.Space.xxs) {
                    ForEach(Array(batch.prefix(Self.batchListLimit).enumerated()), id: \.element.id) { rank, entry in
                        batchRow(rank: rank, entry: entry)
                    }
                }
                if batch.count > Self.batchListLimit {
                    PanelHint(text: "+ \(batch.count - Self.batchListLimit) more ligands — open the Results Database to browse all.",
                              icon: "ellipsis.circle")
                }
            }
        }
    }

    private var batchProgress: some View {
        let (current, total) = viewModel.docking.batchProgress
        return VStack(alignment: .leading, spacing: DS.Space.s) {
            ProgressView(value: total > 0 ? Double(current) / Double(total) : 0) {
                HStack {
                    Text(viewModel.workspace.statusMessage)
                        .lineLimit(1)
                    Spacer(minLength: DS.Space.xs)
                    Text("\(current)/\(total)")
                        .monospacedDigit()
                }
                .font(DS.Font.secondary)
                .foregroundStyle(.secondary)
            }
            .controlSize(.small)
            PanelSecondaryButton(title: "Cancel Batch", icon: "xmark", tint: DS.Color.danger,
                                 help: "Stop batch docking after the current ligand") {
                viewModel.cancelBatchDocking()
            }
            .accessibilityIdentifier(AccessibilityID.resultsCancelBatch)
        }
    }

    private func batchRow(rank: Int, entry: DockingCoordinator.BatchResult) -> some View {
        let ligandName = entry.ligandName, results = entry.results
        let method = viewModel.docking.batchScoringMethod
        let isActive = viewModel.activeLigandEntryID == entry.id && !self.results.isEmpty
        let best = results.first?.energy
        return Button {
            viewModel.showBatchLigand(id: entry.id)
        } label: {
            HStack(spacing: DS.Space.s) {
                Text(verbatim: "#\(rank + 1)")
                    .font(DS.Font.monoSmall.weight(.semibold))
                    .monospacedDigit()
                    .foregroundStyle(rank == 0 ? AnyShapeStyle(DS.Color.success) : AnyShapeStyle(.secondary))
                    .frame(minWidth: 24, alignment: .trailing)
                Text(ligandName)
                    .font(DS.Font.label.weight(rank == 0 ? .semibold : .regular))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: DS.Space.xs)
                if let best { DSScoreBadge(best, method: method) }
                Text("\(results.count)p")
                    .font(DS.Font.caption)
                    .monospacedDigit()
                    .foregroundStyle(.tertiary)
                    .help("\(results.count) poses")
            }
            .padding(.horizontal, DS.Space.m)
            .frame(minHeight: DS.Size.rowHeight + 4)
            .background(
                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                    .fill(isActive ? DS.Color.accentSoft : DS.Color.controlFill.opacity(0.5))
            )
            .contentShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
        }
        .buttonStyle(.plain)
        .help("Load \(ligandName)'s poses")
    }

    // MARK: - Screening

    private var screeningCard: some View {
        @Bindable var vm = viewModel
        let hits = filteredScreeningHits
        return PanelCard("Screening Hits", icon: "flask", accessory: {
            Text("\(hits.count)/\(viewModel.docking.screeningHits.count)")
                .font(DS.Font.monoSmall)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .help("Hits passing the filters / all hits")
        }) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                if hasDockingSummary || !viewModel.docking.batchResults.isEmpty {
                    screeningMetrics
                }
                PanelLabeledDivider(title: "Filters", icon: "line.3.horizontal.decrease")
                PanelToggleRow(title: "Lipinski compliant only", isOn: $vm.docking.resultsLipinskiFilter)
                PanelSliderRow(
                    label: "Energy ≤",
                    value: $vm.docking.resultsEnergyCutoff,
                    range: -20...5, step: 0.5,
                    format: { String(format: "%.1f \(vm.docking.resultScoringMethod.unitLabel)", $0) }
                )
                PanelLabeledDivider(title: "Hits")
                VStack(spacing: DS.Space.xs) {
                    ForEach(Array(hits.prefix(Self.poseListLimit).enumerated()), id: \.element.id) { idx, hit in
                        screeningHitRow(index: idx, hit: hit)
                    }
                }
                if hits.count > Self.poseListLimit {
                    PanelHint(text: "+ \(hits.count - Self.poseListLimit) more hits — export to see all.",
                              icon: "ellipsis.circle")
                }
                PanelSecondaryButton(
                    title: "Export Hits (CSV + SDF)",
                    icon: "square.and.arrow.up",
                    isDisabled: viewModel.docking.screeningHits.isEmpty,
                    help: "Export screening hits as CSV and SDF files"
                ) { viewModel.exportScreeningHits() }
                .accessibilityIdentifier(AccessibilityID.resultsExportHits)
            }
        }
    }

    private func screeningHitRow(index: Int, hit: VirtualScreeningPipeline.ScreeningHit) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.xxs) {
            HStack(alignment: .firstTextBaseline, spacing: DS.Space.s) {
                Text(verbatim: "#\(index + 1)")
                    .font(DS.Font.monoSmall.weight(.semibold))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 24, alignment: .trailing)
                VStack(alignment: .leading, spacing: 1) {
                    Text(hit.name)
                        .font(DS.Font.label.weight(.medium))
                        .lineLimit(1)
                    Text(hit.smiles)
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                Spacer(minLength: DS.Space.xs)
                DSScoreBadge(hit.compositeScore, method: method)
            }
            HStack(spacing: DS.Space.s) {
                if let desc = hit.descriptors {
                    Text(String(format: "MW %.0f · cLogP %.1f", desc.molecularWeight, desc.logP))
                        .font(DS.Font.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                    if desc.lipinski {
                        DSTag("Lipinski", tone: .success)
                    }
                }
                Spacer(minLength: DS.Space.xs)
                Button {
                    viewModel.selectReferenceFromHit(hit)
                } label: {
                    Label("Optimize", systemImage: "arrow.triangle.branch")
                }
                .buttonStyle(.borderless)
                .font(DS.Font.caption)
                .help("Use as reference for lead optimization")
            }
            .padding(.leading, 30)
        }
        .padding(.vertical, DS.Space.xxs)
    }

    // MARK: - Footer

    private var footer: some View {
        let hasPoses = !results.isEmpty
        return VStack(spacing: DS.Space.s) {
            HStack(spacing: DS.Space.s) {
                PanelSecondaryButton(title: "Export SDF", icon: "doc.text",
                                     isDisabled: !hasPoses,
                                     help: "Export all poses as an SDF file") {
                    viewModel.exportDockingResultsSDF()
                }
                .accessibilityIdentifier(AccessibilityID.resultsExportSDF)
                PanelSecondaryButton(title: "Export CSV", icon: "tablecells",
                                     isDisabled: !hasPoses,
                                     help: "Export the results table as CSV") {
                    viewModel.exportDockingResultsCSV()
                }
                .accessibilityIdentifier(AccessibilityID.resultsExportCSV)
            }
            HStack {
                Spacer(minLength: 0)
                DSNextStepButton(.leadOptimization)
            }
        }
    }

    // MARK: - Helpers

    private func formatDuration(_ seconds: TimeInterval) -> String {
        if seconds < 60 { return String(format: "%.1f s", seconds) }
        return "\(Int(seconds) / 60) m \(Int(seconds) % 60) s"
    }

    private var filteredScreeningHits: [VirtualScreeningPipeline.ScreeningHit] {
        viewModel.docking.screeningHits.filter { hit in
            if viewModel.docking.resultsLipinskiFilter {
                guard hit.descriptors?.lipinski == true else { return false }
            }
            if viewModel.docking.resultsEnergyCutoff < 0 {
                guard hit.compositeScore <= viewModel.docking.resultsEnergyCutoff else { return false }
            }
            return true
        }
    }

    private var totalScreened: Int {
        if case .complete(_, let total) = viewModel.docking.screeningState {
            return total
        }
        return viewModel.docking.screeningHits.count
    }

    private func initializeCutoffsIfNeeded() {
        guard !viewModel.docking.resultsHasInitializedCutoffs,
              !viewModel.docking.screeningHits.isEmpty else { return }
        viewModel.docking.resultsHasInitializedCutoffs = true
        let energies = viewModel.docking.screeningHits.map(\.compositeScore).sorted()
        viewModel.docking.resultsEnergyCutoff = energies[energies.count / 2]
    }
}

// MARK: - Score badge

extension DSScoreBadge {
    init(_ value: Float, method: ScoringMethod) {
        self.init(energy: value, unit: method.unitLabel)
    }
}

// MARK: - Pose row

private struct PoseRow: View {
    let index: Int
    let result: DockingResult
    let method: ScoringMethod
    let rmsd: Float?
    let isChecked: Bool
    let isActive: Bool
    let canOptimize: Bool
    let onToggle: () -> Void
    let onView: () -> Void
    let onDiagram: () -> Void
    let onSave: () -> Void
    let onOptimize: () -> Void

    @State private var isHovering = false

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
        HStack(alignment: .center, spacing: DS.Space.s) {
            Toggle("Select pose \(index + 1)", isOn: Binding(get: { isChecked }, set: { _ in onToggle() }))
                .toggleStyle(.checkbox)
                .labelsHidden()
                .help("Select for multi-pose overlay and analysis")
                .accessibilityIdentifier(AccessibilityID.resultsCheckbox(index))
            VStack(alignment: .leading, spacing: DS.Space.xxs) {
                HStack(alignment: .firstTextBaseline, spacing: DS.Space.s) {
                    Text(verbatim: "#\(index + 1)")
                        .font(DS.Font.monoSmall.weight(.semibold))
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .frame(minWidth: 22, alignment: .leading)
                    DSScoreBadge(result.energy, method: method)
                    Spacer(minLength: DS.Space.xs)
                    if let rmsd {
                        Text("\(TableFormat.rmsd(rmsd)) Å")
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                            .help("Heavy-atom RMSD to pose #1")
                    }
                }
                terms
                if !flags.isEmpty {
                    FlowLayout(spacing: DS.Space.xs) {
                        ForEach(flags, id: \.text) { flag in
                            DSTag(flag.text, tone: flag.tone, monospaced: true).help(flag.help)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            actions
        }
        .padding(.horizontal, DS.Space.s)
        .padding(.vertical, DS.Space.xs)
        .background(shape.fill(isActive ? DS.Color.accentSoft : (isHovering ? DS.Color.controlFill : Color.clear)))
        .overlay(shape.strokeBorder(isChecked ? DS.Color.accent.opacity(0.5) : Color.clear, lineWidth: 1))
        .contentShape(shape)
        .onTapGesture { onView() }
        .onHover { isHovering = $0 }
        .contextMenu {
            Button("Show in 3D Viewport", systemImage: "eye", action: onView)
            Button("Interaction Diagram", systemImage: "point.3.connected.trianglepath.dotted", action: onDiagram)
            Button(isChecked ? "Remove from Selection" : "Add to Selection", systemImage: isChecked ? "checkmark.circle.fill" : "checkmark.circle", action: onToggle)
            Divider()
            Button("Save Pose as PDB…", systemImage: "square.and.arrow.down", action: onSave)
                .disabled(result.transformedAtomPositions.isEmpty)
            if canOptimize {
                Button("Optimize Ligand in Lead Opt", systemImage: "arrow.triangle.branch", action: onOptimize)
            }
        }
    }

    /// Score terms on one line; the cluster id leads so binding modes read down the list.
    private var terms: some View {
        HStack(spacing: DS.Space.s) {
            if result.clusterID >= 0 {
                Text(verbatim: "C\(result.clusterID)")
                    .foregroundStyle(.secondary)
                    .help("Cluster \(result.clusterID) — RMSD-based binding-mode group")
            }
            if let delta = result.siteRankDelta {
                term(method == .drusML1 ? "Δpose" : "Δsite", delta)
                    .help("Relative cost within this ligand. The first pose has zero cost.")
            }
            if method != .drusML1 {
                term("vdW", result.stericEnergy)
                term("hyd", result.hydrophobicEnergy)
                term("hb", result.hbondEnergy)
            }
        }
        .font(DS.Font.monoSmall)
        .monospacedDigit()
        .lineLimit(1)
        .minimumScaleFactor(0.8)
    }

    private func term(_ label: String, _ value: Float) -> some View {
        HStack(spacing: DS.Space.xxs) {
            Text(label).foregroundStyle(.tertiary)
            Text(String(format: "%.1f", value)).foregroundStyle(.secondary)
        }
    }

    private struct Flag {
        let text: String
        let tone: DSTone
        let help: String
    }

    /// Optional per-pose warnings and refinements, shown only when present.
    private var flags: [Flag] {
        var out: [Flag] = []
        if let strain = result.strainEnergy, strain > 4.0 {
            out.append(Flag(text: String(format: "str %.1f", strain), tone: strain > 10.0 ? .danger : .warning,
                            help: "Ligand strain energy (kcal/mol)"))
        }
        if let gfn2 = result.gfn2Energy {
            out.append(Flag(text: String(format: "xtb %.1f", gfn2), tone: .pocket, help: "GFN2-xTB energy (kcal/mol)"))
        }
        if result.constraintPenalty > 0.01 {
            out.append(Flag(text: String(format: "cst %.1f", result.constraintPenalty), tone: .warning,
                            help: "Pharmacophore constraint penalty"))
        }
        return out
    }

    /// Fixed 2 × 2 action column so every row lines up regardless of its terms.
    private var actions: some View {
        Grid(horizontalSpacing: DS.Space.xxs, verticalSpacing: DS.Space.xxs) {
            GridRow {
                actionButton("Show in 3D", systemImage: "eye", id: AccessibilityID.resultsViewPose(index), action: onView)
                actionButton("Open 2D interaction diagram", systemImage: "point.3.connected.trianglepath.dotted",
                             id: AccessibilityID.resultsDiagram(index), action: onDiagram)
            }
            GridRow {
                actionButton("Save pose (protein + ligand) as PDB", systemImage: "square.and.arrow.down",
                             isDisabled: result.transformedAtomPositions.isEmpty, action: onSave)
                if canOptimize {
                    actionButton("Optimize this ligand in Lead Opt, with this best pose as the reference",
                                 systemImage: "arrow.triangle.branch",
                                 id: AccessibilityID.resultsOptimize(index), action: onOptimize)
                } else {
                    Color.clear.frame(width: 22, height: 20)
                }
            }
        }
    }

    private func actionButton(_ help: String, systemImage: String, id: String? = nil,
                              isDisabled: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(DS.Font.secondary.weight(.medium))
                .frame(width: 22, height: 20)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .foregroundStyle(.secondary)
        .disabled(isDisabled)
        .help(help)
        .accessibilityLabel(help)
        .modifier(OptionalAccessibilityID(id: id))
    }
}

/// Conditional accessibility identifier modifier.
private struct OptionalAccessibilityID: ViewModifier {
    let id: String?
    func body(content: Content) -> some View {
        if let id { content.accessibilityIdentifier(id) } else { content }
    }
}

// MARK: - Score landscape chart

/// Bar chart of the ranked poses' scores; click a bar to show that pose.
private struct ScoreLandscapeChart: View {
    let scores: [Float]
    let unit: String
    let activeIndex: Int?
    let onSelect: (Int) -> Void

    var body: some View {
        // Clamp outliers (1.5 × IQR) so one bad pose doesn't flatten the chart.
        let sorted = scores.sorted()
        let q1 = sorted[sorted.count / 4]
        let q3 = sorted[sorted.count * 3 / 4]
        let iqr = q3 - q1
        let low = q1 - iqr * 1.5
        let high = q3 + iqr * 1.5

        VStack(alignment: .leading, spacing: DS.Space.xs) {
            HStack {
                PanelSubheader(title: "Energy landscape")
                Spacer()
                if let activeIndex, activeIndex < scores.count {
                    Text(String(format: "Pose #%d · %.2f %@", activeIndex + 1, scores[activeIndex], unit))
                        .font(DS.Font.monoSmall)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }
            Chart {
                ForEach(Array(scores.enumerated()), id: \.offset) { index, score in
                    BarMark(
                        x: .value("Pose", "\(index + 1)"),
                        y: .value("Score", max(low, min(high, score)))
                    )
                    .foregroundStyle(barColor(index: index, score: score))
                    .cornerRadius(1.5)
                }
            }
            .chartXAxis(.hidden)
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) { _ in
                    AxisGridLine().foregroundStyle(DS.Color.hairline)
                    AxisValueLabel().font(DS.Font.caption)
                }
            }
            .chartOverlay { proxy in
                GeometryReader { geo in
                    Rectangle().fill(.clear).contentShape(Rectangle())
                        .gesture(SpatialTapGesture().onEnded { value in
                            guard let plot = proxy.plotFrame else { return }
                            let x = value.location.x - geo[plot].origin.x
                            if let label: String = proxy.value(atX: x), let pose = Int(label) {
                                onSelect(pose - 1)
                            }
                        })
                }
            }
            .frame(height: 72)
            .accessibilityLabel("Energy landscape of \(scores.count) poses")
        }
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous).fill(DS.Color.cardFill))
    }

    private func barColor(index: Int, score: Float) -> Color {
        if index == activeIndex { return DS.Color.accent }
        let tone = DSScore.tone(energy: score)
        return (tone == .danger ? DS.Color.scorePoor : tone.color).opacity(0.75)
    }
}
