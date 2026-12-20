// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Studio Results View (Table-first, Mass-Screening Ready)

/// Complete Studio Docking & Virtual Screening Results Browser, aligned with
/// `StudioLigandDatabaseView`:
/// - Virtualized, sortable multi-column `Table` built for thousands of screening hits,
///   batch ligands, or ranked poses
/// - Instant search, Lipinski / Veber / hERG / PoseBusters / Cluster Leaders / Energy filters
/// - Dedicated **Statistics…** sheet (score histogram, energy landscape, ADMET & run summary)
/// - Collapsible right-hand inspector with 2D RDKit depiction, 5-term breakdown, and one-click
///   Interaction Diagram, 3D viewport preview, Lead Opt hand-off, and Drusio AI diagnosis.
struct StudioResultsView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(ConsoleSession.self) private var console
    @Environment(AssistantSession.self) private var assistantSession
    @Environment(\.openWindow) private var openWindow

    enum DatasetMode: String, CaseIterable, Identifiable {
        case poses = "Poses"
        case batch = "Batch Ligands"
        case screening = "Screening Hits"
        var id: String { rawValue }
    }

    @State private var mode: DatasetMode = .poses
    @State private var searchText: String = ""
    @State private var show2DThumbnails: Bool = true
    @AppStorage("studio.results.showInspector") private var showInspector: Bool = true

    enum InspectorPreviewMode: String, CaseIterable, Identifiable {
        case threeD = "3D"
        case twoD = "2D"
        var id: String { rawValue }
    }
    @State private var inspectorPreviewMode: InspectorPreviewMode = .threeD
    @State private var previewConformerIndex: Int = 0

    // Filters
    @State private var clusterLeadersOnly: Bool = false
    @State private var validPosesOnly: Bool = false
    @State private var veberFilter: Bool = false
    @State private var lowHERGFilter: Bool = false

    // Selections
    @State private var selectedPoseID: Int? = nil
    @State private var selectedBatchID: UUID? = nil
    @State private var selectedHitID: Int? = nil

    // Sort orders
    @State private var poseSortOrder: [KeyPathComparator<PoseRowItem>] = [
        KeyPathComparator(\.rank, order: .forward)
    ]
    @State private var batchSortOrder: [KeyPathComparator<BatchRowItem>] = [
        KeyPathComparator(\.bestEnergy, order: .forward)
    ]
    @State private var hitSortOrder: [KeyPathComparator<ScreeningRowItem>] = [
        KeyPathComparator(\.compositeScore, order: .forward)
    ]

    // Sheets & confirmations
    @State private var showStatistics = false
    @State private var showMultiPoseAnalysis = false
    @State private var multiPoseInitialMode: MultiPoseAnalysisSheet.Mode = .rmsd
    @State private var showPLIFAnalysis = false
    @State private var showEnergyBreakdown = false
    @State private var showStabilitySheet = false

    @State private var pendingCommand = ""
    @State private var pendingRevision: UInt64 = 0
    @State private var confirmCommand = false
    @State private var confirmScreening = false
    private let screeningConfig = VirtualScreeningPipeline.ScreeningConfig()
    @State private var screeningLibrary: [(name: String, smiles: String)] = []
    @State private var statusBanner: String? = nil

    // MARK: - Derived State

    private var method: ScoringMethod { viewModel.docking.resultScoringMethod }
    private var results: [DockingResult] { viewModel.docking.dockingResults }
    private var batch: [DockingCoordinator.BatchResult] { viewModel.docking.batchResults }
    private var screeningHits: [VirtualScreeningPipeline.ScreeningHit] { viewModel.docking.screeningHits }
    private var isScreeningRunning: Bool { viewModel.docking.screeningTask != nil }

    private var isEmpty: Bool {
        results.isEmpty && batch.isEmpty && screeningHits.isEmpty && !viewModel.docking.isBatchDocking
    }

    private var canProcess: Bool {
        !viewModel.docking.engineBusy && !viewModel.leadOpt.isDocking && !console.isRunning
            && !viewModel.workspace.isLoading && !viewModel.molecules.isMinimizing && viewModel.molecules.protein != nil
    }

    private var canScreen: Bool {
        canProcess && viewModel.pocketDetectionTask == nil
            && DockingSite(viewModel: viewModel).hasGrid && viewModel.constraintIssue == nil
            && viewModel.ligandDB.compoundGroups.contains { !$0.displaySMILES.isEmpty }
    }

    private var query: String {
        searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    // MARK: - Row Models

    struct PoseRowItem: Identifiable {
        let id: Int
        let rank: Int
        let energy: Float
        let le: Float
        let rmsd: Float
        let clusterID: Int
        let vdW: Float
        let hydro: Float
        let hbond: Float
        let strain: Float
        let hasStrain: Bool
        let validScore: Int   // 1 = passed, 0 = unknown, -1 = failed
        let result: DockingResult
    }

    struct BatchRowItem: Identifiable {
        let id: UUID
        let rank: Int
        let name: String
        let smiles: String
        let bestEnergy: Float
        let le: Float
        let poseCount: Int
        let clusterCount: Int
        let mw: Float
        let logP: Float
        let lipinski: Bool
        let hasDescriptors: Bool
        let entry: DockingCoordinator.BatchResult
    }

    struct ScreeningRowItem: Identifiable {
        let id: Int
        let rank: Int
        let name: String
        let smiles: String
        let compositeScore: Float
        let bestEnergy: Float
        let openMMEnergy: Float
        let hasOpenMM: Bool
        let mw: Float
        let logP: Float
        let tpsa: Float
        let lipinski: Bool
        let veber: Bool
        let herg: Float
        let hasHERG: Bool
        let hasDescriptors: Bool
        let hit: VirtualScreeningPipeline.ScreeningHit
    }

    private var poseRows: [PoseRowItem] {
        let ref = results.first?.transformedAtomPositions ?? []
        let heavyCount = ref.count
        let q = query
        let rows: [PoseRowItem] = results.enumerated().compactMap { idx, r in
            if clusterLeadersOnly && !(r.clusterID >= 0 && r.clusterRank == 0) { return nil }
            if validPosesOnly && r.validity?.passed != true { return nil }
            if !q.isEmpty {
                let rankTag = "#\(idx + 1)"
                let clusterTag = r.clusterID >= 0 ? "c\(r.clusterID)" : ""
                guard rankTag.contains(q) || clusterTag.contains(q) else { return nil }
            }
            let leVal = LigandMetrics.ligandEfficiency(score: r.energy, method: method, heavyAtoms: heavyCount) ?? 0
            let rmsdVal = LigandMetrics.rmsd(r.transformedAtomPositions, ref) ?? 0
            let validInt: Int = r.validity.map { $0.passed ? 1 : -1 } ?? 0
            return PoseRowItem(
                id: idx,
                rank: idx + 1,
                energy: r.energy,
                le: leVal,
                rmsd: rmsdVal,
                clusterID: r.clusterID,
                vdW: r.stericEnergy,
                hydro: r.hydrophobicEnergy,
                hbond: r.hbondEnergy,
                strain: r.strainEnergy ?? 999,
                hasStrain: r.strainEnergy != nil,
                validScore: validInt,
                result: r
            )
        }
        return rows.sorted(using: poseSortOrder)
    }

    private var batchRows: [BatchRowItem] {
        let q = query
        let bMethod = viewModel.docking.batchScoringMethod
        let lipFilter = viewModel.docking.resultsLipinskiFilter
        let rows: [BatchRowItem] = batch.enumerated().compactMap { idx, item in
            let desc = item.ligand.descriptors
            if lipFilter && desc?.lipinski != true { return nil }
            if !q.isEmpty {
                let match = item.ligandName.lowercased().contains(q)
                    || item.ligand.smiles.lowercased().contains(q)
                if !match { return nil }
            }
            let best = item.results.first?.energy ?? 999
            let heavy = item.results.first?.transformedAtomPositions.count ?? (desc?.heavyAtomCount ?? 0)
            let leVal = LigandMetrics.ligandEfficiency(score: best, method: bMethod, heavyAtoms: heavy) ?? 0
            let clusters = Set(item.results.map(\.clusterID).filter { $0 >= 0 }).count
            return BatchRowItem(
                id: item.id,
                rank: idx + 1,
                name: item.ligandName,
                smiles: item.ligand.smiles,
                bestEnergy: best,
                le: leVal,
                poseCount: item.results.count,
                clusterCount: clusters,
                mw: desc?.molecularWeight ?? 0,
                logP: desc?.logP ?? 0,
                lipinski: desc?.lipinski ?? false,
                hasDescriptors: desc != nil,
                entry: item
            )
        }
        return rows.sorted(using: batchSortOrder)
    }

    private var screeningRows: [ScreeningRowItem] {
        let q = query
        let lipFilter = viewModel.docking.resultsLipinskiFilter
        let cutoff = viewModel.docking.resultsEnergyCutoff
        let rows: [ScreeningRowItem] = screeningHits.enumerated().compactMap { idx, hit in
            let desc = hit.descriptors
            if lipFilter && desc?.lipinski != true { return nil }
            if veberFilter && desc?.veber != true { return nil }
            if lowHERGFilter, let h = hit.admet?.hergLiability, h > 0.5 { return nil }
            if cutoff < 0 && hit.compositeScore > cutoff { return nil }
            if !q.isEmpty {
                let match = hit.name.lowercased().contains(q)
                    || hit.smiles.lowercased().contains(q)
                if !match { return nil }
            }
            return ScreeningRowItem(
                id: hit.id,
                rank: idx + 1,
                name: hit.name,
                smiles: hit.smiles,
                compositeScore: hit.compositeScore,
                bestEnergy: hit.bestEnergy,
                openMMEnergy: hit.openMMEnergy ?? 999,
                hasOpenMM: hit.openMMEnergy != nil,
                mw: desc?.molecularWeight ?? 0,
                logP: desc?.logP ?? 0,
                tpsa: desc?.tpsa ?? 0,
                lipinski: desc?.lipinski ?? false,
                veber: desc?.veber ?? false,
                herg: hit.admet?.hergLiability ?? -1,
                hasHERG: hit.admet?.hergLiability != nil,
                hasDescriptors: desc != nil,
                hit: hit
            )
        }
        return rows.sorted(using: hitSortOrder)
    }

    // MARK: - Body

    var body: some View {
        VStack(spacing: 0) {
            topHeaderBar
            Divider()
            modeAndFilterBar
            Divider()

            if isEmpty {
                emptyWorkspaceState
            } else {
                HStack(spacing: 0) {
                    VStack(spacing: 0) {
                        if let banner = statusBanner {
                            bannerStrip(banner)
                            Divider()
                        }
                        if viewModel.docking.isBatchDocking {
                            batchProgressBar
                            Divider()
                        }
                        if mode == .poses && !viewModel.docking.selectedPoseIndices.isEmpty {
                            multiPoseSelectionBar
                            Divider()
                        }

                        mainTableArea
                            .frame(maxWidth: .infinity, maxHeight: .infinity)

                        Divider()
                        bottomStatusBar
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    if showInspector {
                        Divider()
                        rightInspectorPane
                            .frame(width: 340)
                            .background(.ultraThinMaterial)
                    }
                }
            }
        }
        .onAppear {
            pickInitialMode()
            syncInitialSelection()
        }
        .onChange(of: screeningHits.count) { oldCount, newCount in
            initializeCutoffsIfNeeded()
            if oldCount == 0 && newCount > 0 {
                mode = .screening
                selectedHitID = screeningHits.first?.id
            }
        }
        .onChange(of: batch.count) { oldCount, newCount in
            if oldCount == 0 && newCount > 0 && screeningHits.isEmpty {
                mode = .batch
                selectedBatchID = batch.first?.id
            }
        }
        .onChange(of: results.count) { _, _ in
            if selectedPoseID == nil || !(results.indices.contains(selectedPoseID ?? -1)) {
                selectedPoseID = viewModel.docking.activePoseIndex ?? (results.isEmpty ? nil : 0)
            }
        }
        .onChange(of: selectedPoseID) { _, newIdx in
            if let idx = newIdx, results.indices.contains(idx), viewModel.docking.activePoseIndex != idx {
                viewModel.showDockingPose(at: idx)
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
                    statusBanner = "Screening could not start. Check the binding site and activity log."
                } else {
                    statusBanner = nil
                    mode = .screening
                }
            }
        } message: {
            Text("Screen the library at the current binding site. Each compound with SMILES contributes one entry.")
        }
        .sheet(isPresented: $showStatistics) {
            ResultsStatisticsSheet(
                mode: mode,
                method: method,
                results: results,
                batch: batch,
                screeningHits: screeningHits,
                onSelectPose: { idx in
                    mode = .poses
                    selectedPoseID = idx
                    viewModel.showDockingPose(at: idx)
                },
                onOpenFullDatabase: {
                    showStatistics = false
                    openWindow(id: "results-database")
                }
            )
            .environment(viewModel)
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

    // MARK: - Top Header Bar

    private var topHeaderBar: some View {
        HStack(spacing: DS.Space.m) {
            StudioDragGripBadge()

            Image(systemName: "chart.bar.doc.horizontal")
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(DS.Color.accent)
                .frame(width: 30, height: 30)
                .background(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .fill(DS.Color.accentSoft)
                )

            VStack(alignment: .leading, spacing: 1) {
                Text("Docking & Screening Results")
                    .font(DS.Font.stepTitle)
                Text(headerSubtitle)
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer(minLength: DS.Space.s)

            // Dedicated Statistics button
            Button {
                showStatistics = true
            } label: {
                Label("Statistics…", systemImage: "chart.bar.xaxis")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(isEmpty)
            .help("Score distribution histogram, summary statistics, run metadata, and enrichment")

            // Direct Interaction Diagram button (opens cleanly in front)
            Button {
                openActiveDiagram()
            } label: {
                Label("Interaction Diagram", systemImage: "point.3.connected.trianglepath.dotted")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(results.isEmpty || viewModel.molecules.protein == nil)
            .help("Open 2D interaction diagram for the active pose")

            // Refine / Rescore menu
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
                Label("Refine", systemImage: "wand.and.stars")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .menuStyle(.borderedButton)
            .controlSize(.small)
            .fixedSize()
            .disabled(!canProcess || results.isEmpty)

            // Analyze menu
            Menu {
                Button("PLIF Fingerprints…", systemImage: "barcode.viewfinder") { showPLIFAnalysis = true }
                Button("Energy Breakdown & BUPA…", systemImage: "flame") { showEnergyBreakdown = true }
                Button("Stability Mini-MD…", systemImage: "waveform.path.ecg") { showStabilitySheet = true }
                    .disabled(!PoseStabilityAnalyzer.isAvailable)
                Button("Multi-Pose RMSD & Contacts…", systemImage: "square.stack.3d.up") {
                    multiPoseInitialMode = viewModel.docking.selectedPoseIndices.count >= 2 ? .rmsd : .interactions
                    showMultiPoseAnalysis = true
                }
                Divider()
                Button("Enrichment & Results Database Window…", systemImage: "tablecells") {
                    openWindow(id: "results-database")
                }
            } label: {
                Label("Analyze", systemImage: "chart.xyaxis.line")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .menuStyle(.borderedButton)
            .controlSize(.small)
            .fixedSize()
            .disabled(viewModel.molecules.protein == nil || isEmpty)

            // Export menu
            Menu {
                Button("Export Poses (SDF)…") { viewModel.exportDockingResultsSDF() }
                    .disabled(results.isEmpty)
                Button("Export Results Table (CSV)…") { viewModel.exportDockingResultsCSV() }
                    .disabled(results.isEmpty)
                Button("Export Screening Hits (CSV + SDF)…") { viewModel.exportScreeningHits() }
                    .disabled(screeningHits.isEmpty)
                Divider()
                Button("Export HTML Report…") { exportAnalysisReport(format: .html) }
                    .disabled(results.isEmpty || viewModel.molecules.protein == nil)
                Button("Export Markdown Report…") { exportAnalysisReport(format: .markdown) }
                    .disabled(results.isEmpty || viewModel.molecules.protein == nil)
            } label: {
                Label("Export", systemImage: "square.and.arrow.up")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .menuStyle(.borderedButton)
            .controlSize(.small)
            .fixedSize()
            .disabled(isEmpty)

            Button {
                assistantSession.diagnoseActivePoseAndSuggestEdits()
                openWindow(id: AssistantWindow.id)
            } label: {
                Label("Drusio", systemImage: "sparkles")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(results.isEmpty || viewModel.molecules.protein == nil || assistantSession.isGenerating)
            .help("Ask Drusio to diagnose the active pose and suggest Lead Optimization edits")

            Toggle(isOn: $showInspector) {
                Image(systemName: "sidebar.trailing")
            }
            .toggleStyle(.button)
            .controlSize(.small)
            .help(showInspector ? "Hide Inspector" : "Show Inspector")
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.m)
    }

    private var headerSubtitle: String {
        var parts: [String] = []
        if !screeningHits.isEmpty {
            parts.append("\(screeningHits.count.formatted()) screening hits")
        }
        if !batch.isEmpty {
            parts.append("\(batch.count.formatted()) batch ligands")
        }
        if !results.isEmpty {
            let best = results.first?.energy ?? 0
            let poseWord = results.count == 1 ? "pose" : "poses"
            parts.append("\(results.count) \(poseWord) (best \(String(format: "%.2f", best)) \(method.unitLabel))")
        }
        if parts.isEmpty {
            return "Run single docking, batch docking, or mass virtual screening to inspect results"
        }
        return parts.joined(separator: " · ")
    }

    // MARK: - Mode Switcher & Filter Bar

    private var modeAndFilterBar: some View {
        @Bindable var vm = viewModel
        return HStack(spacing: DS.Space.m) {
            Picker("Dataset", selection: $mode) {
                Text("Poses (\(results.count))").tag(DatasetMode.poses)
                Text("Batch (\(batch.count))").tag(DatasetMode.batch)
                Text("Screening (\(screeningHits.count))").tag(DatasetMode.screening)
            }
            .pickerStyle(.segmented)
            .controlSize(.small)
            .labelsHidden()
            .fixedSize()

            DSSearchField(text: $searchText, prompt: searchPlaceholder)
                .frame(minWidth: 180, maxWidth: 260)

            // Context-specific filters
            switch mode {
            case .poses:
                Toggle("Cluster Leaders", isOn: $clusterLeadersOnly)
                    .toggleStyle(.button)
                    .controlSize(.small)
                Toggle("PoseBusters Valid", isOn: $validPosesOnly)
                    .toggleStyle(.button)
                    .controlSize(.small)
                    .disabled(!results.contains { $0.validity != nil })

            case .batch:
                Toggle("Lipinski", isOn: $vm.docking.resultsLipinskiFilter)
                    .toggleStyle(.button)
                    .controlSize(.small)
                Toggle("2D", isOn: $show2DThumbnails)
                    .toggleStyle(.button)
                    .controlSize(.small)
                    .help("Show 2D chemical structures in rows")

            case .screening:
                Toggle("Lipinski", isOn: $vm.docking.resultsLipinskiFilter)
                    .toggleStyle(.button)
                    .controlSize(.small)
                Toggle("Veber", isOn: $veberFilter)
                    .toggleStyle(.button)
                    .controlSize(.small)
                Toggle("Low hERG", isOn: $lowHERGFilter)
                    .toggleStyle(.button)
                    .controlSize(.small)
                HStack(spacing: 4) {
                    Text("≤")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Slider(value: $vm.docking.resultsEnergyCutoff, in: -18...2, step: 0.5)
                        .controlSize(.small)
                        .frame(width: 90)
                    Text(vm.docking.resultsEnergyCutoff < 0
                         ? String(format: "%.1f", vm.docking.resultsEnergyCutoff)
                         : "All")
                        .font(DS.Font.monoSmall)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .frame(width: 34, alignment: .trailing)
                }
                .help("Maximum composite score cutoff")
                Toggle("2D", isOn: $show2DThumbnails)
                    .toggleStyle(.button)
                    .controlSize(.small)
                    .help("Show 2D chemical structures in rows")
            }

            Spacer(minLength: DS.Space.s)

            // Quick mass virtual screening launcher
            if isScreeningRunning {
                Button(role: .destructive) {
                    viewModel.cancelScreening()
                } label: {
                    Label("Stop Screening", systemImage: "stop.fill")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .buttonStyle(.borderedProminent)
                .tint(DS.Color.danger)
                .controlSize(.small)
            } else {
                Button {
                    screeningLibrary = viewModel.ligandDB.compoundGroups.compactMap { group in
                        group.displaySMILES.isEmpty ? nil : (group.name, group.displaySMILES)
                    }
                    confirmScreening = !screeningLibrary.isEmpty
                } label: {
                    Label("Screen Library…", systemImage: "flask")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!canScreen)
                .help(viewModel.constraintIssue ?? "Run high-throughput virtual screening on the Ligand Database")
            }
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.s)
        .background(DS.Color.cardFill.opacity(0.6))
    }

    private var searchPlaceholder: String {
        switch mode {
        case .poses:     "Filter pose (#1) or cluster (C0)…"
        case .batch:     "Search ligand name or SMILES…"
        case .screening: "Search compound name or SMILES…"
        }
    }

    // MARK: - Banners & Selection Strip

    private func bannerStrip(_ text: String) -> some View {
        HStack(spacing: DS.Space.s) {
            Image(systemName: "info.circle")
                .foregroundStyle(DS.Color.accent)
            Text(text)
                .font(DS.Font.secondary)
                .lineLimit(1)
            Spacer()
            Button { statusBanner = nil } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10))
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.xs)
        .background(DS.Color.accentSoft.opacity(0.6))
    }

    private var batchProgressBar: some View {
        let (current, total) = viewModel.docking.batchProgress
        return HStack(spacing: DS.Space.m) {
            ProgressView(value: total > 0 ? Double(current) / Double(total) : 0)
                .frame(width: 160)
                .controlSize(.small)
            Text("Batch docking \(current)/\(total) — \(viewModel.workspace.statusMessage)")
                .font(DS.Font.secondary)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Spacer()
            Button("Cancel Batch", role: .destructive) { viewModel.cancelBatchDocking() }
                .controlSize(.small)
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.xs)
        .background(DS.Color.cardFill)
    }

    private var multiPoseSelectionBar: some View {
        let count = viewModel.docking.selectedPoseIndices.count
        return HStack(spacing: DS.Space.m) {
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(DS.Color.accent)
            Text("\(count) pose\(count == 1 ? "" : "s") ticked")
                .font(DS.Font.secondary.weight(.medium))
                .monospacedDigit()
            Button("Overlay in 3D") { viewModel.showSelectedPoses() }
                .controlSize(.small)
                .buttonStyle(.bordered)
            Button("Multi-Pose Analysis…") {
                multiPoseInitialMode = count >= 2 ? .rmsd : .interactions
                showMultiPoseAnalysis = true
            }
            .controlSize(.small)
            .buttonStyle(.bordered)
            Menu("Export Selected") {
                Button("Export as SDF…") { viewModel.exportSelectedDockingPosesSDF() }
                Button("Export as PDB…") { viewModel.exportSelectedDockingPosesPDB() }
                Button("Export as CSV…") { viewModel.exportSelectedDockingPosesCSV() }
            }
            .menuStyle(.borderedButton)
            .controlSize(.small)
            .fixedSize()
            Spacer()
            Button("Clear Selection") { viewModel.docking.selectedPoseIndices.removeAll() }
                .controlSize(.small)
                .buttonStyle(.borderless)
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.xs)
        .background(DS.Color.accentSoft.opacity(0.45))
    }

    // MARK: - Main Tables (Virtualized & Sortable)

    @ViewBuilder
    private var mainTableArea: some View {
        switch mode {
        case .poses:
            if results.isEmpty {
                emptyModePlaceholder(title: "No Poses for Active Ligand",
                                     message: "Run docking or select a ligand from Batch / Screening.")
            } else {
                posesTable
            }
        case .batch:
            if batch.isEmpty {
                emptyModePlaceholder(title: "No Batch Docking Results",
                                     message: "Queue multiple ligands in the Ligand Database and run Batch Docking.")
            } else {
                batchTable
            }
        case .screening:
            if screeningHits.isEmpty {
                emptyModePlaceholder(title: "No Screening Hits Yet",
                                     message: "Click “Screen Library…” above to run virtual screening across your Ligand Database.")
            } else {
                screeningTable
            }
        }
    }

    private func emptyModePlaceholder(title: String, message: String) -> some View {
        DSEmptyState(title, systemImage: "tablecells", description: message)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // --- 1. Poses Table ---

    private var posesTable: some View {
        let rows = poseRows
        return Table(rows, selection: $selectedPoseID, sortOrder: $poseSortOrder) {
            TableColumn("#", value: \.rank) { row in
                HStack(spacing: DS.Space.xs) {
                    Toggle("", isOn: Binding(
                        get: { viewModel.docking.selectedPoseIndices.contains(row.id) },
                        set: { _ in viewModel.togglePoseSelection(at: row.id) }
                    ))
                    .toggleStyle(.checkbox)
                    .labelsHidden()
                    Text("#\(row.rank)")
                        .font(DS.Font.monoSmall.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
            }
            .width(min: 52, ideal: 60, max: 72)

            TableColumn("Score", value: \.energy) { row in
                DSScoreBadge(row.energy, method: method)
            }
            .width(min: 86, ideal: 98, max: 115)

            TableColumn("LE", value: \.le) { row in
                Text(row.le != 0 ? String(format: "%.2f", row.le) : "—")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 44, ideal: 52, max: 66)

            TableColumn("RMSD", value: \.rmsd) { row in
                Text(row.rank == 1 ? "0.00 Å" : String(format: "%.2f Å", row.rmsd))
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 56, ideal: 64, max: 76)

            TableColumn("Cluster", value: \.clusterID) { row in
                Text(row.clusterID >= 0 ? "C\(row.clusterID)" : "—")
                    .font(DS.Font.monoSmall)
                    .foregroundStyle(.secondary)
            }
            .width(min: 46, ideal: 54, max: 66)

            TableColumn("vdW", value: \.vdW) { row in
                energyCell(row.vdW)
            }
            .width(min: 48, ideal: 56, max: 70)

            TableColumn("Hydro", value: \.hydro) { row in
                energyCell(row.hydro)
            }
            .width(min: 48, ideal: 56, max: 70)

            TableColumn("H-bond", value: \.hbond) { row in
                energyCell(row.hbond)
            }
            .width(min: 48, ideal: 58, max: 70)

            TableColumn("QC", value: \.validScore) { row in
                HStack(spacing: DS.Space.xs) {
                    if row.validScore > 0 {
                        Image(systemName: "checkmark.seal.fill")
                            .foregroundStyle(DS.Color.success)
                            .help("PoseBusters passed")
                    } else if row.validScore < 0 {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(DS.Color.warning)
                            .help("PoseBusters warning")
                    }
                    if row.hasStrain {
                        Text(String(format: "%.1f", row.strain))
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                            .foregroundStyle(row.strain > 6 ? DS.Color.warning : .secondary)
                            .help("Ligand strain energy (kcal/mol)")
                    } else if row.validScore == 0 {
                        Text("—").font(DS.Font.monoSmall).foregroundStyle(.tertiary)
                    }
                }
            }
            .width(min: 56, ideal: 68, max: 86)

            TableColumn("Actions") { row in
                HStack(spacing: DS.Space.xs) {
                    Button { openDiagram(forPose: row.id) } label: {
                        Image(systemName: "point.3.connected.trianglepath.dotted")
                    }
                    .buttonStyle(.borderless)
                    .help("Open 2D Interaction Diagram")

                    Button { viewModel.exportDockingPosePDB(at: row.id) } label: {
                        Image(systemName: "square.and.arrow.down")
                    }
                    .buttonStyle(.borderless)
                    .help("Save Pose as PDB…")
                }
                .foregroundStyle(.secondary)
            }
            .width(56)
        }
        .tableStyle(.inset(alternatesRowBackgrounds: true))
    }

    // --- 2. Batch Ligands Table ---

    private var batchTable: some View {
        let rows = batchRows
        let bMethod = viewModel.docking.batchScoringMethod
        return Table(rows, selection: $selectedBatchID, sortOrder: $batchSortOrder) {
            TableColumn("#", value: \.rank) { row in
                Text("#\(row.rank)")
                    .font(DS.Font.monoSmall.weight(.semibold))
                    .foregroundStyle(row.rank == 1 ? DS.Color.success : .secondary)
                    .monospacedDigit()
            }
            .width(min: 36, ideal: 44, max: 54)

            TableColumn("Ligand", value: \.name) { row in
                HStack(spacing: DS.Space.s) {
                    if show2DThumbnails && !row.smiles.isEmpty {
                        LigandDepictionView(smiles: row.smiles, compact: true)
                            .frame(width: 58, height: 38)
                    }
                    VStack(alignment: .leading, spacing: 1) {
                        Text(row.name)
                            .font(DS.Font.label.weight(.medium))
                            .lineLimit(1)
                        if !row.smiles.isEmpty {
                            Text(row.smiles)
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                    }
                }
                .padding(.vertical, show2DThumbnails ? 2 : 0)
            }
            .width(min: 180, ideal: 260)

            TableColumn("Best Score", value: \.bestEnergy) { row in
                if row.bestEnergy < 900 {
                    DSScoreBadge(row.bestEnergy, method: bMethod)
                } else {
                    Text("—").foregroundStyle(.tertiary)
                }
            }
            .width(min: 86, ideal: 98, max: 115)

            TableColumn("LE", value: \.le) { row in
                Text(row.le != 0 ? String(format: "%.2f", row.le) : "—")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 44, ideal: 52, max: 66)

            TableColumn("Poses", value: \.poseCount) { row in
                Text("\(row.poseCount)")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 44, ideal: 50, max: 60)

            TableColumn("Clusters", value: \.clusterCount) { row in
                Text("\(row.clusterCount)")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 52, ideal: 58, max: 68)

            TableColumn("MW", value: \.mw) { row in
                Text(row.hasDescriptors ? String(format: "%.0f", row.mw) : "—")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 48, ideal: 56, max: 68)

            TableColumn("cLogP", value: \.logP) { row in
                Text(row.hasDescriptors ? String(format: "%.1f", row.logP) : "—")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 48, ideal: 54, max: 66)

            TableColumn("Actions") { row in
                HStack(spacing: DS.Space.xs) {
                    Button {
                        viewModel.showBatchLigand(id: row.id)
                        mode = .poses
                        selectedPoseID = 0
                    } label: {
                        Text("Poses")
                            .font(DS.Font.caption.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    .help("Load \(row.name)'s poses into 3D and inspect")

                    Button {
                        viewModel.showBatchLigand(id: row.id)
                        openDiagram(forPose: 0)
                    } label: {
                        Image(systemName: "point.3.connected.trianglepath.dotted")
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(.secondary)
                    .help("Open 2D Interaction Diagram for \(row.name)")
                }
            }
            .width(86)
        }
        .tableStyle(.inset(alternatesRowBackgrounds: true))
        .onChange(of: selectedBatchID) { _, newID in
            if let id = newID {
                viewModel.showBatchLigand(id: id)
            }
        }
    }

    // --- 3. Mass Virtual Screening Hits Table ---

    private var screeningTable: some View {
        let rows = screeningRows
        return Table(rows, selection: $selectedHitID, sortOrder: $hitSortOrder) {
            TableColumn("#", value: \.rank) { row in
                Text("#\(row.rank)")
                    .font(DS.Font.monoSmall.weight(.semibold))
                    .foregroundStyle(row.rank <= 3 ? DS.Color.success : .secondary)
                    .monospacedDigit()
            }
            .width(min: 38, ideal: 48, max: 60)

            TableColumn("Compound", value: \.name) { row in
                HStack(spacing: DS.Space.s) {
                    if show2DThumbnails && !row.smiles.isEmpty {
                        LigandDepictionView(smiles: row.smiles, compact: true)
                            .frame(width: 58, height: 38)
                    }
                    VStack(alignment: .leading, spacing: 1) {
                        Text(row.name)
                            .font(DS.Font.label.weight(.medium))
                            .lineLimit(1)
                        Text(row.smiles)
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                .padding(.vertical, show2DThumbnails ? 2 : 0)
            }
            .width(min: 180, ideal: 250)

            TableColumn("Score", value: \.compositeScore) { row in
                DSScoreBadge(row.compositeScore, method: method)
            }
            .width(min: 84, ideal: 96, max: 112)

            TableColumn("Dock", value: \.bestEnergy) { row in
                Text(String(format: "%.2f", row.bestEnergy))
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 52, ideal: 60, max: 72)

            TableColumn("OpenMM", value: \.openMMEnergy) { row in
                if row.hasOpenMM {
                    Text(String(format: "%.1f", row.openMMEnergy))
                        .font(DS.Font.monoSmall)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                } else {
                    Text("—").font(DS.Font.monoSmall).foregroundStyle(.tertiary)
                }
            }
            .width(min: 54, ideal: 64, max: 76)

            TableColumn("MW", value: \.mw) { row in
                Text(row.hasDescriptors ? String(format: "%.0f", row.mw) : "—")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 44, ideal: 52, max: 64)

            TableColumn("cLogP", value: \.logP) { row in
                Text(row.hasDescriptors ? String(format: "%.1f", row.logP) : "—")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 44, ideal: 52, max: 64)

            TableColumn("TPSA", value: \.tpsa) { row in
                Text(row.hasDescriptors ? String(format: "%.0f", row.tpsa) : "—")
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            .width(min: 44, ideal: 50, max: 62)

            TableColumn("ADMET") { row in
                HStack(spacing: 4) {
                    if row.hasDescriptors {
                        DSTag(row.lipinski ? "Ro5" : "Ro5!", tone: row.lipinski ? .success : .warning)
                    }
                    if row.hasHERG {
                        DSTag("hERG", tone: row.herg > 0.5 ? .danger : .success)
                            .help(String(format: "hERG liability probability: %.0f%%", row.herg * 100))
                    }
                }
            }
            .width(min: 76, ideal: 90, max: 110)

            TableColumn("Actions") { row in
                HStack(spacing: DS.Space.xs) {
                    Button { previewScreeningHitIn3D(row.hit) } label: {
                        Image(systemName: "eye")
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(.secondary)
                    .disabled(row.hit.ligandAtoms.isEmpty)
                    .help("Preview docked pose in 3D viewport")

                    Button { viewModel.selectReferenceFromHit(row.hit) } label: {
                        Image(systemName: "arrow.triangle.branch")
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(DS.Color.accent)
                    .help("Send hit to Lead Optimization")
                }
            }
            .width(54)
        }
        .tableStyle(.inset(alternatesRowBackgrounds: true))
        .onChange(of: selectedHitID) { _, newID in
            if let id = newID, let hit = screeningHits.first(where: { $0.id == id }) {
                previewScreeningHitIn3D(hit)
            }
        }
    }

    private func energyCell(_ value: Float) -> some View {
        Text(String(format: "%.1f", value))
            .font(DS.Font.monoSmall)
            .monospacedDigit()
            .foregroundStyle(value < -0.5 ? DS.Color.success : (value > 0.5 ? DS.Color.scorePoor : .secondary))
    }

    // MARK: - Bottom Status Bar

    private var bottomStatusBar: some View {
        HStack(spacing: DS.Space.m) {
            switch mode {
            case .poses:
                let poseWord = results.count == 1 ? "pose" : "poses"
                Text("Showing \(poseRows.count) of \(results.count) \(poseWord)")
            case .batch:
                let ligWord = batch.count == 1 ? "batch ligand" : "batch ligands"
                Text("Showing \(batchRows.count) of \(batch.count) \(ligWord)")
            case .screening:
                let hitWord = screeningHits.count == 1 ? "screening hit" : "screening hits"
                Text("Showing \(screeningRows.count.formatted()) of \(screeningHits.count.formatted()) \(hitWord)")
            }

            Spacer()

            if viewModel.molecules.ligand != nil && !results.isEmpty {
                Button {
                    viewModel.clearPosesFromView()
                } label: {
                    Label("Clear 3D Poses", systemImage: "eye.slash")
                        .font(DS.Font.caption)
                }
                .buttonStyle(.borderless)
                .foregroundStyle(.secondary)
            }

            Button {
                SidebarTab.leadOptimization.request(in: viewModel)
            } label: {
                Label("Lead Optimization", systemImage: "arrow.triangle.branch")
                    .font(DS.Font.caption.weight(.medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
        }
        .font(DS.Font.caption)
        .foregroundStyle(.secondary)
        .monospacedDigit()
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.xs)
        .background(DS.Color.cardFill.opacity(0.6))
    }

    // MARK: - Right Inspector Pane

    private var rightInspectorPane: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                switch mode {
                case .poses:
                    poseInspectorContent
                case .batch:
                    batchInspectorContent
                case .screening:
                    screeningInspectorContent
                }
            }
            .padding(DS.Space.l)
        }
    }

    @ViewBuilder
    private var poseInspectorContent: some View {
        let idx = selectedPoseID ?? viewModel.docking.activePoseIndex ?? 0
        if results.indices.contains(idx) {
            let res = results[idx]
            let smiles = (viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand)?.smiles ?? ""
            let ligName = (viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand)?.name ?? "Ligand"

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Pose #\(idx + 1)")
                        .font(DS.Font.stepTitle)
                    Text(ligName)
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                DSScoreBadge(res.energy, method: method)
            }

            let poseGeometry: (atoms: [Atom], bonds: [Bond]) = {
                if let orig = viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand,
                   let built = viewModel.buildTransformedLigand(result: res, originalLigand: orig) {
                    return built
                }
                if let lig = viewModel.molecules.ligand {
                    return (lig.atoms, lig.bonds)
                }
                return ([], [])
            }()

            inspectorPreviewStage(
                atoms: poseGeometry.atoms,
                bonds: poseGeometry.bonds,
                smiles: smiles,
                entryID: nil
            )

            // Primary Actions
            VStack(spacing: DS.Space.s) {
                Button { openDiagram(forPose: idx) } label: {
                    Label("Open Interaction Diagram", systemImage: "point.3.connected.trianglepath.dotted")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
                .disabled(viewModel.molecules.protein == nil)

                HStack(spacing: DS.Space.s) {
                    Button { viewModel.showDockingPose(at: idx) } label: {
                        Label("Show 3D", systemImage: "eye").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button { viewModel.exportDockingPosePDB(at: idx) } label: {
                        Label("Save PDB", systemImage: "square.and.arrow.down").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                if idx == 0 {
                    Button { viewModel.optimizeBestPose() } label: {
                        Label("Optimize in Lead Opt", systemImage: "arrow.triangle.branch")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }

            // Energy Terms
            if method != .drusML1 {
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    Text("ENERGY TERMS (\(method.unitLabel))")
                        .font(DS.Font.eyebrow)
                        .foregroundStyle(.secondary)
                    Grid(alignment: .leading, horizontalSpacing: DS.Space.m, verticalSpacing: DS.Space.xs) {
                        inspectorRow("Steric (vdW)", String(format: "%+.2f", res.stericEnergy))
                        inspectorRow("Hydrophobic", String(format: "%+.2f", res.hydrophobicEnergy))
                        inspectorRow("Hydrogen Bond", String(format: "%+.2f", res.hbondEnergy))
                        inspectorRow("Torsion Penalty", String(format: "%+.2f", res.torsionPenalty))
                        inspectorRow("Intra / Other", String(format: "%+.2f", res.intraAndOtherEnergy))
                        if let strain = res.strainEnergy {
                            inspectorRow("Ligand Strain", String(format: "%.2f", strain))
                        }
                        if let gb = res.gbwsaEnergy {
                            inspectorRow("GBVI/WSA", String(format: "%.2f", gb))
                        }
                        if let xtb = res.gfn2Energy {
                            inspectorRow("GFN2-xTB", String(format: "%.2f", xtb))
                        }
                    }
                }
                .padding(DS.Space.m)
                .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))
            }

            // Validity
            if let v = res.validity {
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    Label(v.passed ? "PoseBusters Passed" : "PoseBusters Warnings",
                          systemImage: v.passed ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                        .font(DS.Font.secondary.weight(.semibold))
                        .foregroundStyle(v.passed ? DS.Color.success : DS.Color.warning)
                    if !v.failures.isEmpty {
                        ForEach(v.failures, id: \.self) { fail in
                            Text("• \(fail)")
                                .font(DS.Font.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .padding(DS.Space.m)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))
            }
        } else {
            DSEmptyState("No Pose Selected", systemImage: "cursorarrow.click",
                         description: "Select a pose in the table to inspect its breakdown and interactions.")
        }
    }

    @ViewBuilder
    private var batchInspectorContent: some View {
        if let id = selectedBatchID ?? batch.first?.id,
           let item = batch.first(where: { $0.id == id }) {
            let best = item.results.first?.energy ?? 0
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(item.ligandName)
                        .font(DS.Font.stepTitle)
                        .lineLimit(2)
                    Text("\(item.results.count) docked poses")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if item.results.first != nil {
                    DSScoreBadge(best, method: viewModel.docking.batchScoringMethod)
                }
            }

            let batchGeometry: (atoms: [Atom], bonds: [Bond]) = {
                let rawMol = Molecule(
                    name: item.ligand.name,
                    atoms: item.ligand.atoms,
                    bonds: item.ligand.bonds,
                    title: item.ligand.smiles,
                    smiles: item.ligand.smiles
                )
                if let bestRes = item.results.first,
                   let built = viewModel.buildTransformedLigand(result: bestRes, originalLigand: rawMol) {
                    return built
                }
                return (item.ligand.atoms, item.ligand.bonds)
            }()

            inspectorPreviewStage(
                atoms: batchGeometry.atoms,
                bonds: batchGeometry.bonds,
                smiles: item.ligand.smiles,
                entryID: item.id
            )

            VStack(spacing: DS.Space.s) {
                Button {
                    viewModel.showBatchLigand(id: item.id)
                    openDiagram(forPose: 0)
                } label: {
                    Label("Open Interaction Diagram", systemImage: "point.3.connected.trianglepath.dotted")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(item.results.isEmpty || viewModel.molecules.protein == nil)

                Button {
                    viewModel.showBatchLigand(id: item.id)
                    mode = .poses
                    selectedPoseID = 0
                } label: {
                    Label("Inspect All \(item.results.count) Poses", systemImage: "list.number")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            if let desc = item.ligand.descriptors {
                descriptorsCard(desc, admet: nil)
            }
        } else {
            DSEmptyState("No Ligand Selected", systemImage: "cursorarrow.click",
                         description: "Select a batch ligand to inspect its top pose and properties.")
        }
    }

    @ViewBuilder
    private var screeningInspectorContent: some View {
        if let id = selectedHitID ?? screeningRows.first?.id,
           let hit = screeningHits.first(where: { $0.id == id }) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(hit.name)
                        .font(DS.Font.stepTitle)
                        .lineLimit(2)
                    Text(hit.smiles)
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .textSelection(.enabled)
                }
                Spacer()
                DSScoreBadge(hit.compositeScore, method: method)
            }

            let hitAtoms: [Atom] = {
                var a = hit.ligandAtoms
                if hit.bestPoseAtoms.count == a.count {
                    for i in a.indices { a[i].position = hit.bestPoseAtoms[i] }
                }
                return a
            }()

            inspectorPreviewStage(
                atoms: hitAtoms,
                bonds: hit.ligandBonds,
                smiles: hit.smiles,
                entryID: nil
            )

            VStack(spacing: DS.Space.s) {
                Button { viewModel.selectReferenceFromHit(hit) } label: {
                    Label("Optimize in Lead Opt", systemImage: "arrow.triangle.branch")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)

                Button { previewScreeningHitIn3D(hit) } label: {
                    Label("Preview Pose in 3D", systemImage: "eye")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(hit.ligandAtoms.isEmpty)
            }

            VStack(alignment: .leading, spacing: DS.Space.s) {
                Text("SCORING")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                Grid(alignment: .leading, horizontalSpacing: DS.Space.m, verticalSpacing: DS.Space.xs) {
                    inspectorRow("Composite Score", String(format: "%.2f", hit.compositeScore))
                    inspectorRow("Docking Energy", String(format: "%.2f kcal/mol", hit.bestEnergy))
                    if let pre = hit.prescreenEnergy {
                        inspectorRow("Prescreen Score", String(format: "%.2f", pre))
                    }
                    if let mm = hit.openMMEnergy {
                        inspectorRow("OpenMM Complex", String(format: "%.2f kcal/mol", mm))
                    }
                    if let strain = hit.strainEnergy {
                        inspectorRow("Ligand Strain", String(format: "%.2f kcal/mol", strain))
                    }
                    if let xtb = hit.gfn2Energy {
                        inspectorRow("GFN2-xTB", String(format: "%.2f kcal/mol", xtb))
                    }
                }
            }
            .padding(DS.Space.m)
            .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))

            if let desc = hit.descriptors {
                descriptorsCard(desc, admet: hit.admet)
            }
        } else {
            DSEmptyState("No Hit Selected", systemImage: "cursorarrow.click",
                         description: "Select a screening hit to view its 2D structure, score breakdown, and ADMET profile.")
        }
    }

    @ViewBuilder
    private func inspectorPreviewStage(
        atoms: [Atom],
        bonds: [Bond],
        smiles: String,
        entryID: UUID?
    ) -> some View {
        let has3D = !atoms.isEmpty
        let has2D = !smiles.isEmpty
        if has3D || has2D {
            let show3D = has3D && (inspectorPreviewMode == .threeD || !has2D)
            ZStack(alignment: .topTrailing) {
                if show3D {
                    LigandMini3DView(
                        entryID: entryID,
                        atoms: atoms,
                        bonds: bonds,
                        conformers: [],
                        selectedConformerIndex: $previewConformerIndex
                    )
                } else {
                    LigandDepictionView(smiles: smiles)
                }

                if has3D && has2D {
                    Picker("Preview", selection: $inspectorPreviewMode) {
                        ForEach(InspectorPreviewMode.allCases) { m in
                            Text(m.rawValue).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)
                    .controlSize(.mini)
                    .labelsHidden()
                    .frame(width: 72)
                    .padding(DS.Space.xs)
                }
            }
            .frame(height: 200)
            .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                    .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
            )
        }
    }

    private func descriptorsCard(_ desc: LigandDescriptors, admet: ADMETPredictor.ADMETResult?) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            Text("PHYSICOCHEMICAL & ADMET")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
            FlowLayout(spacing: DS.Space.xs) {
                DSTag(desc.lipinski ? "Lipinski Pass" : "Lipinski Fail", tone: desc.lipinski ? .success : .warning)
                DSTag(desc.veber ? "Veber Pass" : "Veber Fail", tone: desc.veber ? .success : .warning)
                if let herg = admet?.hergLiability {
                    DSTag(String(format: "hERG %.0f%%", herg * 100), tone: herg > 0.5 ? .danger : .success)
                }
            }
            Grid(alignment: .leading, horizontalSpacing: DS.Space.m, verticalSpacing: DS.Space.xs) {
                inspectorRow("MW", String(format: "%.1f Da", desc.molecularWeight))
                inspectorRow("cLogP", String(format: "%.2f", desc.logP))
                inspectorRow("TPSA", String(format: "%.1f Å²", desc.tpsa))
                inspectorRow("HBD / HBA", "\(desc.hbd) / \(desc.hba)")
                inspectorRow("Rot. Bonds", "\(desc.rotatableBonds)")
                inspectorRow("Fsp³", String(format: "%.2f", desc.fractionCSP3))
                if let sol = admet?.aqueousSolubility {
                    inspectorRow("LogS (Aq.)", String(format: "%.2f", sol))
                }
                if let cyp = admet?.cyp3a4Inhibition {
                    inspectorRow("CYP3A4", String(format: "%.0f%%", cyp * 100))
                }
            }
        }
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))
    }

    private func inspectorRow(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label)
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
            Spacer(minLength: DS.Space.xs)
            Text(value)
                .font(DS.Font.monoSmall.weight(.medium))
                .monospacedDigit()
        }
    }

    // MARK: - Empty Workspace State

    private var emptyWorkspaceState: some View {
        DSEmptyState(
            viewModel.docking.isDocking || isScreeningRunning ? "Run in Progress" : "No Results Yet",
            systemImage: viewModel.docking.isDocking || isScreeningRunning ? "hourglass" : "chart.bar.doc.horizontal",
            description: "Ranked poses, batch docking tables, and mass virtual screening hits will appear here."
        ) {
            HStack(spacing: DS.Space.m) {
                Button {
                    SidebarTab.dock.request(in: viewModel)
                } label: {
                    Label("Go to Docking", systemImage: SidebarTab.dock.icon)
                }
                .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))

                Button {
                    openWindow(id: "results-database")
                } label: {
                    Label("Open Results Database", systemImage: "tablecells")
                }
                .buttonStyle(DSSecondaryButtonStyle(fullWidth: false))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Actions & Helpers

    private func pickInitialMode() {
        if !screeningHits.isEmpty && results.isEmpty {
            mode = .screening
        } else if !batch.isEmpty && results.isEmpty {
            mode = .batch
        } else if !results.isEmpty {
            mode = .poses
        } else if !screeningHits.isEmpty {
            mode = .screening
        } else if !batch.isEmpty {
            mode = .batch
        }
    }

    private func syncInitialSelection() {
        selectedPoseID = viewModel.docking.activePoseIndex ?? (results.isEmpty ? nil : 0)
        selectedBatchID = viewModel.activeLigandEntryID ?? batch.first?.id
        selectedHitID = screeningHits.first?.id
        initializeCutoffsIfNeeded()
    }

    private func openActiveDiagram() {
        let idx = selectedPoseID ?? viewModel.docking.activePoseIndex ?? 0
        openDiagram(forPose: idx)
    }

    private func openDiagram(forPose idx: Int) {
        guard results.indices.contains(idx) else { return }
        if viewModel.docking.activePoseIndex != idx {
            viewModel.showDockingPose(at: idx)
        }
        openWindow(id: "interaction-diagram")
        // Ensure the Interaction Diagram window becomes key and rises cleanly in front.
        DispatchQueue.main.async {
            if let win = NSApp.windows.first(where: { $0.title == "Interaction Diagram" }) {
                win.makeKeyAndOrderFront(nil)
            }
        }
    }

    private func previewScreeningHitIn3D(_ hit: VirtualScreeningPipeline.ScreeningHit) {
        guard !hit.ligandAtoms.isEmpty else { return }
        var atoms = hit.ligandAtoms
        if hit.bestPoseAtoms.count == atoms.count {
            for i in atoms.indices {
                atoms[i].position = hit.bestPoseAtoms[i]
            }
        }
        let mol = Molecule(
            name: hit.name,
            atoms: atoms,
            bonds: hit.ligandBonds,
            title: hit.smiles,
            smiles: hit.smiles
        )
        viewModel.molecules.ligand = mol
        viewModel.pushToRenderer()
        viewModel.fitToLigand()
        viewModel.workspace.statusMessage = "Previewing screening hit \(hit.name) (\(String(format: "%.2f", hit.compositeScore)))"
    }

    private func postProcessButton(_ title: String, command: String) -> some View {
        Button(title) {
            pendingCommand = command
            pendingRevision = viewModel.docking.resultRevision
            confirmCommand = true
        }
    }

    private func runPostProcessing(_ command: String, revision: UInt64) {
        Task {
            guard canProcess, revision == viewModel.docking.resultRevision else {
                statusBanner = "The results or engine state changed. Review current poses before retrying."
                return
            }
            statusBanner = "Running \(command)…"
            await console.submit(command)
            statusBanner = console.transcript.last?.plainText
        }
    }

    private func initializeCutoffsIfNeeded() {
        guard !viewModel.docking.resultsHasInitializedCutoffs,
              !viewModel.docking.screeningHits.isEmpty else { return }
        viewModel.docking.resultsHasInitializedCutoffs = true
        let energies = viewModel.docking.screeningHits.map(\.compositeScore).sorted()
        viewModel.docking.resultsEnergyCutoff = energies[energies.count / 2]
    }

    private func exportAnalysisReport(format: AnalysisReportFormat) {
        let index = selectedPoseID ?? viewModel.docking.activePoseIndex
        guard let protein = viewModel.molecules.protein,
              let placement = viewModel.ligandPlacement(pose: index),
              let breakdown = viewModel.analyzePoseEnergyBreakdown(pose: index) else {
            statusBanner = "No pose available for report export."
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
                statusBanner = "Saved \(url.lastPathComponent)"
            } catch {
                statusBanner = error.localizedDescription
            }
        }
    }
}

// MARK: - Statistics Sheet (Mass Screening & Docking Analytics)

private struct ResultsStatisticsSheet: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss

    let mode: StudioResultsView.DatasetMode
    let method: ScoringMethod
    let results: [DockingResult]
    let batch: [DockingCoordinator.BatchResult]
    let screeningHits: [VirtualScreeningPipeline.ScreeningHit]
    let onSelectPose: (Int) -> Void
    let onOpenFullDatabase: () -> Void

    private var activeScores: [Float] {
        switch mode {
        case .poses:     results.map(\.energy)
        case .batch:     batch.compactMap { $0.results.first?.energy }
        case .screening: screeningHits.map(\.compositeScore)
        }
    }

    private struct HistBin: Identifiable {
        let id: Int
        let label: String
        let center: Float
        let count: Int
    }

    private var histogram: [HistBin] {
        let vals = activeScores.filter(\.isFinite).sorted()
        guard vals.count >= 2 else { return [] }
        // Trim extreme positive clash outliers so the binding distribution stays legible
        let q1 = vals[vals.count / 4]
        let q3 = vals[(vals.count * 3) / 4]
        let iqr = max(q3 - q1, 0.5)
        let lo = vals.first!
        let hi = min(vals.last!, q3 + iqr * 2.0)
        let span = max(hi - lo, 0.5)
        let binCount = min(18, max(6, Int(sqrt(Double(vals.count)))))
        let step = span / Float(binCount)
        var counts = Array(repeating: 0, count: binCount)
        for v in vals {
            let idx = min(binCount - 1, max(0, Int((v - lo) / step)))
            counts[idx] += 1
        }
        return (0..<binCount).map { i in
            let center = lo + (Float(i) + 0.5) * step
            return HistBin(id: i, label: String(format: "%.1f", center), center: center, count: counts[i])
        }
    }

    var body: some View {
        let scores = activeScores.filter(\.isFinite).sorted()
        let best = scores.first ?? 0
        let median = scores.isEmpty ? 0 : scores[scores.count / 2]
        let mean = scores.isEmpty ? 0 : scores.reduce(0, +) / Float(scores.count)
        let top10 = scores.prefix(10)
        let top10Mean = top10.isEmpty ? 0 : top10.reduce(0, +) / Float(top10.count)

        VStack(spacing: 0) {
            HStack {
                Label("Results Statistics · \(mode.rawValue)", systemImage: "chart.bar.xaxis")
                    .font(DS.Font.stepTitle)
                Spacer()
                Button("Enrichment & Consensus…", action: onOpenFullDatabase)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.m)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: DS.Space.l) {
                    // KPI strip
                    DSMetricStrip {
                        DSMetric("Count", value: "\(scores.count.formatted())")
                        DSMetric("Best", value: String(format: "%.2f", best), unit: method.unitLabel, tone: DSScore.tone(energy: best))
                        DSMetric("Top-10 Mean", value: String(format: "%.2f", top10Mean), unit: method.unitLabel)
                        DSMetric("Median", value: String(format: "%.2f", median), unit: method.unitLabel)
                        DSMetric("Mean", value: String(format: "%.2f", mean), unit: method.unitLabel)
                    }

                    // Score Distribution Histogram
                    if !histogram.isEmpty {
                        VStack(alignment: .leading, spacing: DS.Space.s) {
                            Text("SCORE DISTRIBUTION (\(method.unitLabel))")
                                .font(DS.Font.eyebrow)
                                .foregroundStyle(.secondary)
                            Chart(histogram) { bin in
                                BarMark(
                                    x: .value("Score", bin.label),
                                    y: .value("Count", bin.count)
                                )
                                .foregroundStyle(DSScore.tone(energy: bin.center) == .danger ? DS.Color.scorePoor : DS.Color.accent)
                                .cornerRadius(3)
                            }
                            .frame(height: 170)
                        }
                        .padding(DS.Space.m)
                        .background(RoundedRectangle(cornerRadius: DS.Radius.m).fill(DS.Color.cardFill))
                    }

                    // Quality / ADMET Summary
                    HStack(alignment: .top, spacing: DS.Space.l) {
                        qualitySummaryCard
                            .frame(maxWidth: .infinity)
                        runMetadataCard
                            .frame(maxWidth: .infinity)
                    }

                    // Top-30 Pose Score Landscape (clickable) when viewing poses
                    if mode == .poses && results.count > 1 {
                        let topN = Array(results.prefix(30).enumerated())
                        VStack(alignment: .leading, spacing: DS.Space.s) {
                            Text("TOP-\(topN.count) POSE LANDSCAPE (CLICK TO VIEW)")
                                .font(DS.Font.eyebrow)
                                .foregroundStyle(.secondary)
                            Chart(topN, id: \.offset) { idx, r in
                                BarMark(
                                    x: .value("Pose", "#\(idx + 1)"),
                                    y: .value("Score", r.energy)
                                )
                                .foregroundStyle(viewModel.docking.activePoseIndex == idx ? DS.Color.accent : DS.Color.success.opacity(0.75))
                                .cornerRadius(2)
                            }
                            .frame(height: 130)
                        }
                        .padding(DS.Space.m)
                        .background(RoundedRectangle(cornerRadius: DS.Radius.m).fill(DS.Color.cardFill))
                    }
                }
                .padding(DS.Space.xl)
            }
            DSSheetFooter { DSDoneButton { dismiss() } }
        }
        .frame(minWidth: 720, idealWidth: 780, minHeight: 520, idealHeight: 620)
    }

    private var qualitySummaryCard: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            Text("QUALITY & DRUG-LIKENESS")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: DS.Space.m, verticalSpacing: DS.Space.xs) {
                switch mode {
                case .poses:
                    let clusters = Set(results.map(\.clusterID).filter { $0 >= 0 }).count
                    let valid = results.filter { $0.validity?.passed == true }.count
                    let tested = results.filter { $0.validity != nil }.count
                    statRow("Clusters", "\(clusters)")
                    if tested > 0 {
                        statRow("PoseBusters Passed", "\(valid) / \(tested)")
                    }
                    if let bestGB = results.compactMap(\.gbwsaEnergy).min() {
                        statRow("Best GBVI/WSA", String(format: "%.2f kcal/mol", bestGB))
                    }
                    if let bestStrain = results.first?.strainEnergy {
                        statRow("Pose #1 Strain", String(format: "%.2f kcal/mol", bestStrain))
                    }

                case .batch:
                    let withDesc = batch.compactMap(\.ligand.descriptors)
                    let lip = withDesc.filter(\.lipinski).count
                    let veb = withDesc.filter(\.veber).count
                    statRow("Batch Ligands", "\(batch.count)")
                    if !withDesc.isEmpty {
                        statRow("Lipinski Pass", "\(lip) / \(withDesc.count) (\(Int(Double(lip) / Double(withDesc.count) * 100))%)")
                        statRow("Veber Pass", "\(veb) / \(withDesc.count) (\(Int(Double(veb) / Double(withDesc.count) * 100))%)")
                    }

                case .screening:
                    let withDesc = screeningHits.compactMap(\.descriptors)
                    let lip = withDesc.filter(\.lipinski).count
                    let veb = withDesc.filter(\.veber).count
                    let hergVals = screeningHits.compactMap { $0.admet?.hergLiability }
                    let safeHERG = hergVals.filter { $0 <= 0.5 }.count
                    let openMMCount = screeningHits.filter { $0.openMMEnergy != nil }.count
                    statRow("Hits Retained", "\(screeningHits.count.formatted())")
                    if !withDesc.isEmpty {
                        statRow("Lipinski Pass", "\(lip) / \(withDesc.count) (\(Int(Double(lip) / Double(withDesc.count) * 100))%)")
                        statRow("Veber Pass", "\(veb) / \(withDesc.count) (\(Int(Double(veb) / Double(withDesc.count) * 100))%)")
                    }
                    if !hergVals.isEmpty {
                        statRow("Low hERG Risk", "\(safeHERG) / \(hergVals.count)")
                    }
                    if openMMCount > 0 {
                        statRow("OpenMM Refined", "\(openMMCount)")
                    }
                }
            }
        }
        .padding(DS.Space.m)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m).fill(DS.Color.cardFill))
    }

    private var runMetadataCard: some View {
        let d = viewModel.docking
        return VStack(alignment: .leading, spacing: DS.Space.s) {
            Text("RUN DETAILS")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: DS.Space.m, verticalSpacing: DS.Space.xs) {
                statRow("Search", d.searchMethod.rawValue)
                statRow("Scoring", method.shortLabel)
                if d.dockingDuration > 0 {
                    statRow("Wall Time", d.dockingDuration < 60
                            ? String(format: "%.1f s", d.dockingDuration)
                            : "\(Int(d.dockingDuration) / 60)m \(Int(d.dockingDuration) % 60)s")
                }
                if d.dockingPosesEvaluated > 0 {
                    statRow("Poses Evaluated", "\(d.dockingPosesEvaluated.formatted())")
                }
                if let p = viewModel.molecules.protein {
                    statRow("Receptor", p.name)
                }
            }
        }
        .padding(DS.Space.m)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m).fill(DS.Color.cardFill))
    }

    private func statRow(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label).font(DS.Font.secondary).foregroundStyle(.secondary)
            Spacer(minLength: DS.Space.s)
            Text(value).font(DS.Font.monoSmall.weight(.medium)).monospacedDigit()
        }
    }
}
