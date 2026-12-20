// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import Charts
import SwiftUI

// MARK: - Studio Lead Optimization View

/// Wide, table-first Lead Optimization studio panel aligned with `StudioResultsView`
/// and `StudioLigandDatabaseView`:
/// - Sortable multi-column analog `Table` with 2D depictions, multi-select checkboxes,
///   ΔScore, Core RMSD, Ligand Efficiency, Tanimoto similarity, MW/LogP deltas, QED, SA & alerts
/// - Live main 3D Metal viewport pose preview (Overlay on Reference or Solo + 3D Interactions)
///   for BOTH docked poses (with pose rank switcher) and generated analogs (MCS-aligned)
/// - One-click hand-off of any selected analog (at its best pose) or ticked batch into
///   `Compute · Dock` with pocket & core template pre-loaded so all docking options can be chosen
/// - Clean 2-column Design & Options studio layout (generation, edit families, exit vectors,
///   expanded ADMET/med-chem filters, mini-dock budget & hit criteria)
/// - Interactive Swift Charts Improvement & SAR diagrams + spider/radar comparison.
struct StudioLeadOptimizationView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.openWindow) private var openWindow

    enum WorkspaceTab: String, CaseIterable, Identifiable {
        case analogs = "Analogs"
        case options = "Design & Options"
        case charts  = "Charts & SAR"
        var id: String { rawValue }
    }

    enum StatusFilter: String, CaseIterable, Identifiable {
        case all = "All"
        case hits = "Hits"
        case docked = "Docked"
        case pending = "Pending"
        case filtered = "Filtered"
        var id: String { rawValue }
    }

    enum InspectorStageMode: String, CaseIterable, Identifiable {
        case twoD = "2D"
        case threeD = "3D"
        var id: String { rawValue }
    }

    enum ScatterAxisPreset: String, CaseIterable, Identifiable {
        case scoreVsMW = "ΔScore vs ΔMW"
        case scoreVsLogP = "ΔScore vs ΔLogP"
        case scoreVsRMSD = "Score vs Core RMSD"
        case qedVsSA = "QED vs SA Score"
        var id: String { rawValue }
    }

    @State private var activeTab: WorkspaceTab = .options
    @State private var statusFilter: StatusFilter = .all
    @State private var strategyFilter: AnalogEditFamily? = nil
    @State private var searchText: String = ""
    @State private var show2DThumbnails: Bool = true
    @State private var autoPreviewIn3D: Bool = true
    @AppStorage("studio.leadopt.showInspector") private var showInspector: Bool = true

    @State private var selectedRowID: UUID? = nil
    @State private var sortOrder: [KeyPathComparator<AnalogTableRow>] = [
        KeyPathComparator(\.defaultOrder, order: .forward)
    ]

    @State private var inspectorStageMode: InspectorStageMode = .twoD
    @State private var previewConformerIndex: Int = 0
    @State private var scatterPreset: ScatterAxisPreset = .scoreVsMW
    @State private var isComputingADMET: Bool = false

    @State private var showAllowedGroups = false
    @State private var showExcludedGroups = false

    // MARK: - Derived State

    private var lead: LeadOptimizationState { viewModel.leadOpt }
    private var analogs: [LeadOptAnalog] { lead.analogs }
    private var method: ScoringMethod { lead.scoringMethod }

    private var selectedAnalogIndex: Int? {
        if let id = selectedRowID, let idx = analogs.firstIndex(where: { $0.id == id }) {
            return idx
        }
        if let idx = lead.selectedAnalogIndex, analogs.indices.contains(idx) {
            return idx
        }
        return nil
    }

    private var selectedAnalog: LeadOptAnalog? {
        selectedAnalogIndex.map { analogs[$0] }
    }

    private var query: String {
        searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    // MARK: - Table Row Model

    struct AnalogTableRow: Identifiable {
        let id: UUID
        let index: Int
        let defaultOrder: Int
        let name: String
        let smiles: String
        let strategyLabel: String
        let strategy: AnalogEditFamily?
        let statusRank: Int
        let isHit: Bool
        let score: Float
        let hasScore: Bool
        let deltaScore: Float
        let hasDelta: Bool
        let coreRMSD: Float
        let hasCoreRMSD: Bool
        let le: Float
        let hasLE: Bool
        let similarity: Float
        let hasSimilarity: Bool
        let mw: Float
        let deltaMW: Float
        let logP: Float
        let deltaLogP: Float
        let qed: Float
        let hasQED: Bool
        let saScore: Float
        let hasSA: Bool
        let alertCount: Int
        let analog: LeadOptAnalog
    }

    private var filteredRows: [AnalogTableRow] {
        let refScore = lead.referenceScore
        let q = query
        let rows: [AnalogTableRow] = analogs.enumerated().compactMap { idx, a in
            let isHit = lead.verdict(of: a) == .hit
            switch statusFilter {
            case .all:      break
            case .hits:     guard isHit else { return nil }
            case .docked:   guard a.status == .docked else { return nil }
            case .pending:  guard a.status == .generated || a.status == .prepared else { return nil }
            case .filtered: guard a.status == .filtered || a.status == .failed else { return nil }
            }
            if let sf = strategyFilter, a.editFamily != sf { return nil }
            if !q.isEmpty {
                let match = a.name.lowercased().contains(q)
                    || a.smiles.lowercased().contains(q)
                    || (a.editFamily?.title.lowercased().contains(q) ?? false)
                    || (a.filterReason?.lowercased().contains(q) ?? false)
                if !match { return nil }
            }

            let heavy = a.descriptors?.heavyAtomCount ?? a.bestPoseAtoms.count
            let leVal = a.bestScore.flatMap { LigandMetrics.ligandEfficiency(score: $0, method: method, heavyAtoms: heavy) }
            let delta = (a.bestScore != nil && refScore != nil) ? (a.bestScore! - refScore!) : nil
            let sRank: Int = {
                if isHit { return 0 }
                switch a.status {
                case .docked:    return 1
                case .prepared:  return 2
                case .generated: return 3
                case .filtered:  return 4
                case .failed:    return 5
                }
            }()

            return AnalogTableRow(
                id: a.id,
                index: idx,
                defaultOrder: idx,
                name: a.name,
                smiles: a.smiles,
                strategyLabel: a.editFamily?.shortBadge ?? "Edit",
                strategy: a.editFamily,
                statusRank: sRank,
                isHit: isHit,
                score: a.bestScore ?? 999,
                hasScore: a.bestScore != nil,
                deltaScore: delta ?? 999,
                hasDelta: delta != nil,
                coreRMSD: a.coreRMSD ?? 999,
                hasCoreRMSD: a.coreRMSD != nil,
                le: leVal ?? -999,
                hasLE: leVal != nil,
                similarity: a.tanimotoSimilarity ?? -1,
                hasSimilarity: a.tanimotoSimilarity != nil,
                mw: a.descriptors?.molecularWeight ?? 0,
                deltaMW: a.deltaMW ?? 0,
                logP: a.descriptors?.logP ?? 0,
                deltaLogP: a.deltaLogP ?? 0,
                qed: a.medChem?.qed ?? -1,
                hasQED: a.medChem != nil,
                saScore: a.medChem?.saScore ?? 99,
                hasSA: a.medChem != nil,
                alertCount: (a.medChem?.painsCount ?? 0) + (a.medChem?.brenkCount ?? 0),
                analog: a
            )
        }
        return rows.sorted(using: sortOrder)
    }

    // MARK: - Body

    var body: some View {
        VStack(spacing: 0) {
            topHeaderBar
            Divider()

            if !lead.hasReference {
                noReferenceEmptyState
            } else {
                workspaceModeBar
                Divider()

                if lead.isGenerating || lead.isDocking {
                    runningProgressStrip
                    Divider()
                }

                HStack(spacing: 0) {
                    Group {
                        switch activeTab {
                        case .analogs:
                            analogsWorkspacePane
                        case .options:
                            designAndOptionsPane
                        case .charts:
                            chartsAndSARPane
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    if showInspector && activeTab != .options {
                        Divider()
                        rightInspectorPane
                            .frame(width: 360)
                            .background(.ultraThinMaterial)
                    }
                }
            }
        }
        .onAppear {
            syncInitialTabAndSelection()
        }
        .onChange(of: analogs.count) { oldCount, newCount in
            if oldCount == 0 && newCount > 0 {
                activeTab = .analogs
                selectedRowID = analogs.first?.id
                viewModel.leadOpt.selectedAnalogIndex = analogs.isEmpty ? nil : 0
            } else if newCount == 0 {
                selectedRowID = nil
                activeTab = .options
            }
        }
        .onChange(of: lead.selectedAnalogIndex) { _, newIdx in
            if let idx = newIdx, analogs.indices.contains(idx) {
                let targetID = analogs[idx].id
                if selectedRowID != targetID {
                    selectedRowID = targetID
                }
            }
        }
        .onChange(of: selectedRowID) { _, newID in
            guard let newID, let idx = analogs.firstIndex(where: { $0.id == newID }) else {
                if newID == nil { viewModel.leadOpt.selectedAnalogIndex = nil }
                return
            }
            viewModel.leadOpt.selectedAnalogIndex = idx
            viewModel.leadOpt.activeAnalogPoseIndex = 0
            previewConformerIndex = 0
            if autoPreviewIn3D {
                viewModel.previewAnalogIn3DViewport(at: idx, poseIndex: 0)
            }
        }
        .sheet(isPresented: Binding(
            get: { viewModel.leadOpt.showComparison },
            set: { viewModel.leadOpt.showComparison = $0 }
        )) {
            if let analog = selectedAnalog {
                LeadOptComparisonView(reference: viewModel.leadOpt, analog: analog)
                    .environment(viewModel)
                    .frame(minWidth: 620, idealWidth: 700, minHeight: 520, idealHeight: 660)
            }
        }
    }

    // MARK: - Top Header Bar

    private var topHeaderBar: some View {
        HStack(spacing: DS.Space.m) {
            StudioDragGripBadge()

            Image(systemName: "arrow.triangle.branch")
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(DS.Color.accent)
                .frame(width: 30, height: 30)
                .background(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .fill(DS.Color.accentSoft)
                )

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: DS.Space.s) {
                    Text("Lead Optimization")
                        .font(DS.Font.stepTitle)
                    if lead.hasReference {
                        if lead.optimizationRound > 1 {
                            DSTag("Round \(lead.optimizationRound)", tone: .accent, monospaced: true)
                        }
                        HStack(spacing: 4) {
                            Circle().fill(DS.Color.ligand).frame(width: 6, height: 6)
                            Text(lead.referenceName)
                                .font(DS.Font.caption.weight(.semibold))
                                .lineLimit(1)
                            if let refScore = lead.referenceScore {
                                Text(String(format: "· %.2f %@", refScore, method.unitLabel))
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(DS.Color.controlFill))
                    }
                }
                Text(headerSubtitle)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer(minLength: DS.Space.s)

            // Reference switcher menu
            referenceSwitcherMenu

            // Primary Generate button (kept always mounted for AccessibilityID.leadGenerate)
            Button {
                viewModel.generateOptimizedAnalogs()
            } label: {
                Label(
                    lead.isGenerating ? "Generating…" : (analogs.isEmpty ? "Generate Analogs" : "Regenerate"),
                    systemImage: "sparkles"
                )
                .font(DS.Font.secondary.weight(.semibold))
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .disabled(!lead.hasReference || lead.isGenerating || lead.isDocking || lead.editFamilies.isEmpty)
            .accessibilityIdentifier(AccessibilityID.leadGenerate)
            .help(lead.hasReference
                  ? "Generate property-directed analogs using the current Design & Options settings"
                  : "Pick a reference ligand or docked pose first")

            // Quick Mini-Dock menu (or Stop while running)
            if lead.isDocking || lead.isGenerating {
                Button(role: .destructive) {
                    viewModel.cancelLeadOptimization()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                        .font(DS.Font.secondary.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .tint(DS.Color.danger)
                .controlSize(.small)
                .accessibilityIdentifier(AccessibilityID.leadStop)
            } else if !analogs.isEmpty {
                let pending = lead.pendingAnalogs.count
                let blocker = viewModel.analogDockingBlocker
                Menu {
                    Button {
                        viewModel.dockAnalogs()
                    } label: {
                        Label("Mini-Dock Remaining (\(pending))", systemImage: "play.fill")
                    }
                    .disabled(pending == 0 || blocker != nil)
                    .accessibilityIdentifier(AccessibilityID.leadDockPending)

                    if let sel = selectedAnalog, sel.canRedock {
                        Button {
                            let entry = lead.redockEntries(in: viewModel.ligandDB.entries)
                                .first { $0.smiles == sel.smiles }
                            viewModel.dockAnalogs(selectedEntries: [
                                entry ?? LigandEntry(name: sel.name, smiles: sel.smiles)
                            ])
                        } label: {
                            Label("Mini-Dock Selected (\(sel.name))", systemImage: "scope")
                        }
                        .disabled(blocker != nil)
                    }

                    if !lead.selectedAnalogIDs.isEmpty {
                        let ticked = analogs.filter { lead.selectedAnalogIDs.contains($0.id) && $0.canRedock }
                        Button {
                            let bySMILES = Dictionary(
                                lead.redockEntries(in: viewModel.ligandDB.entries).map { ($0.smiles, $0) },
                                uniquingKeysWith: { first, _ in first }
                            )
                            let entries = ticked.map { bySMILES[$0.smiles] ?? LigandEntry(name: $0.name, smiles: $0.smiles) }
                            viewModel.dockAnalogs(selectedEntries: entries)
                        } label: {
                            Label("Mini-Dock Ticked (\(ticked.count))", systemImage: "checkmark.circle")
                        }
                        .disabled(ticked.isEmpty || blocker != nil)
                    }

                    Divider()

                    Button {
                        viewModel.addAnalogsToLigandDatabase()
                        viewModel.leadOpt.requestAnalogSelection = true
                        openWindow(id: "ligand-database")
                    } label: {
                        Label("Choose in Ligand Database…", systemImage: "tray.full")
                    }
                    .disabled(!analogs.contains(where: \.canRedock))
                } label: {
                    Label("Mini-Dock", systemImage: "bolt.circle")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .menuStyle(.borderedButton)
                .controlSize(.small)
                .fixedSize()
                .help(blocker ?? "Fast in-panel mini-docking (\(lead.miniDockBudget.summary))")
            }

            // Export & Maintenance menu
            Menu {
                Button("Export Analogs Table (CSV)…", systemImage: "tablecells") {
                    viewModel.exportLeadOptAnalogsCSV()
                }
                .disabled(analogs.isEmpty)

                Button("Export Docked Poses (SDF)…", systemImage: "cube") {
                    viewModel.exportLeadOptAnalogsSDF()
                }
                .disabled(lead.dockedAnalogCount == 0)

                Divider()

                Button("Add Passing to Ligand Database", systemImage: "plus.rectangle.on.folder") {
                    _ = viewModel.addAnalogsToLigandDatabase()
                }
                .disabled(lead.passedFilterCount == 0)

                Divider()

                Button("Clear All Analogs", systemImage: "trash", role: .destructive) {
                    viewModel.clearLeadOptimizationAnalogs()
                }
                .disabled(analogs.isEmpty || lead.isGenerating || lead.isDocking)
                .accessibilityIdentifier(AccessibilityID.leadClear)
            } label: {
                Label("Export", systemImage: "square.and.arrow.up")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .menuStyle(.borderedButton)
            .controlSize(.small)
            .fixedSize()
            .disabled(analogs.isEmpty)

            if lead.isPreviewingAnalogSolo {
                Button {
                    viewModel.restoreReferenceIn3DViewport()
                } label: {
                    Label("Restore Ref", systemImage: "arrow.uturn.backward")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Restore the reference ligand pose on the main 3D viewport")
            }

            Toggle(isOn: $showInspector) {
                Image(systemName: "sidebar.trailing")
            }
            .toggleStyle(.button)
            .controlSize(.small)
            .disabled(activeTab == .options)
            .help(showInspector ? "Hide Inspector" : "Show Inspector")
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.m)
    }

    private var headerSubtitle: String {
        guard lead.hasReference else {
            return "Select a docked pose or ligand reference to design, rank & redock medicinal chemistry analogs"
        }
        if analogs.isEmpty {
            return "Configure edit strategies, exit vectors & ADMET rules, then click Generate Analogs"
        }
        var parts = ["\(analogs.count) analogs", "\(lead.passedFilterCount) passed"]
        if lead.dockedAnalogCount > 0 {
            parts.append("\(lead.dockedAnalogCount) docked")
            if lead.referenceScore != nil {
                parts.append("\(lead.hitCount) hit\(lead.hitCount == 1 ? "" : "s")")
            }
        }
        return parts.joined(separator: " · ")
    }

    private var referenceSwitcherMenu: some View {
        Menu {
            if !viewModel.docking.dockingResults.isEmpty,
               let dockLig = viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand {
                Section("Docked Poses (\(dockLig.name))") {
                    ForEach(Array(viewModel.docking.dockingResults.prefix(10).enumerated()), id: \.offset) { idx, res in
                        Button {
                            if idx == 0 {
                                viewModel.optimizeBestPose()
                            } else {
                                _ = viewModel.selectReferenceForOptimization(result: res, ligand: dockLig)
                                viewModel.showDockingPose(at: idx)
                            }
                        } label: {
                            Text(String(format: "Pose #%d · %.2f %@", idx + 1, res.energy, viewModel.docking.resultScoringMethod.unitLabel))
                        }
                    }
                }
            }

            if let lig = viewModel.molecules.ligand {
                Section("Active Ligand") {
                    Button {
                        _ = viewModel.selectReferenceForOptimization(result: nil, ligand: lig)
                    } label: {
                        Label("Use \(lig.name) (unscored)", systemImage: "hexagon")
                    }
                }
            }

            if !viewModel.ligandDB.compoundGroups.isEmpty {
                Section("Ligand Database") {
                    ForEach(viewModel.ligandDB.compoundGroups.prefix(15)) { grp in
                        Button(grp.name) {
                            let st = grp.dominantState
                            let mol = Molecule(name: grp.name, atoms: st.atoms, bonds: st.bonds,
                                               title: st.smiles, smiles: st.smiles)
                            _ = viewModel.selectReferenceForOptimization(result: nil, ligand: mol)
                        }
                    }
                }
            }

            if let idx = selectedAnalogIndex, let sel = selectedAnalog {
                Divider()
                Button {
                    viewModel.promoteAnalogToReference(at: idx)
                    activeTab = .options
                } label: {
                    Label("Promote \(sel.name) → Round \(lead.optimizationRound + 1)", systemImage: "arrow.up.circle")
                }
            }
        } label: {
            Label("Reference", systemImage: "target")
                .font(DS.Font.secondary.weight(.medium))
        }
        .menuStyle(.borderedButton)
        .controlSize(.small)
        .fixedSize()
        .disabled(lead.isGenerating || lead.isDocking)
        .help("Choose or switch the optimization reference pose or compound")
    }

    // MARK: - Sub-Header Workspace Mode & Filter Bar

    private var workspaceModeBar: some View {
        @Bindable var vm = viewModel
        return HStack(spacing: DS.Space.m) {
            Picker("Workspace", selection: $activeTab) {
                Text("Analogs (\(analogs.count))").tag(WorkspaceTab.analogs)
                Text("Design & Options").tag(WorkspaceTab.options)
                Text("Charts & SAR").tag(WorkspaceTab.charts)
            }
            .pickerStyle(.segmented)
            .controlSize(.small)
            .labelsHidden()
            .fixedSize()

            if activeTab == .analogs {
                Divider().frame(height: 16)

                // Status filter pills
                Picker("Status", selection: $statusFilter) {
                    Text("All").tag(StatusFilter.all)
                    Text("Hits (\(lead.hitCount))").tag(StatusFilter.hits)
                    Text("Docked (\(lead.dockedAnalogCount))").tag(StatusFilter.docked)
                    Text("Pending (\(lead.pendingAnalogs.count))").tag(StatusFilter.pending)
                    Text("Filtered").tag(StatusFilter.filtered)
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()

                // Strategy filter dropdown
                Menu {
                    Button("All Strategies") { strategyFilter = nil }
                    Divider()
                    ForEach(AnalogEditFamily.allCases, id: \.self) { fam in
                        Button {
                            strategyFilter = fam
                        } label: {
                            HStack {
                                Text(fam.title)
                                if strategyFilter == fam { Image(systemName: "checkmark") }
                            }
                        }
                    }
                } label: {
                    Label(strategyFilter?.shortBadge ?? "Strategy", systemImage: "line.3.horizontal.decrease.circle")
                        .font(DS.Font.secondary)
                }
                .menuStyle(.borderedButton)
                .controlSize(.small)
                .fixedSize()

                DSSearchField(text: $searchText, prompt: "Search name, edit or SMILES…")
                    .frame(minWidth: 160, maxWidth: 230)

                Spacer(minLength: DS.Space.xs)

                Toggle("2D", isOn: $show2DThumbnails)
                    .toggleStyle(.button)
                    .controlSize(.small)
                    .help("Show 2D chemical structures in table rows")

                Picker("3D View", selection: $vm.leadOpt.viewportPreviewMode) {
                    ForEach(LeadOptimizationState.ViewportPreviewMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()
                .help("How selected analogs appear on the main 3D viewport: Overlay on Reference or Solo with 3D interactions")
                .onChange(of: viewModel.leadOpt.viewportPreviewMode) { _, newMode in
                    if let idx = selectedAnalogIndex {
                        viewModel.previewAnalogIn3DViewport(at: idx, poseIndex: lead.activeAnalogPoseIndex, mode: newMode)
                    }
                }
            } else if activeTab == .options {
                Spacer()
                Button("Reset Defaults") {
                    viewModel.leadOpt.resetParameters()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(lead.isGenerating || lead.isDocking)
            } else {
                Spacer()
                if lead.dockedAnalogCount > 0 {
                    Text("\(lead.dockedAnalogCount) docked · \(lead.hitCount) hit\(lead.hitCount == 1 ? "" : "s") · Min gain ≥ \(String(format: "%.2f", lead.minGain)) \(method.unitLabel)")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.s)
        .background(DS.Color.cardFill.opacity(0.65))
    }

    // MARK: - Progress Strip

    private var runningProgressStrip: some View {
        HStack(spacing: DS.Space.m) {
            if lead.isGenerating {
                ProgressView(value: Double(lead.generationProgress))
                    .frame(width: 180)
                    .controlSize(.small)
                Text("Generating & filtering analogs (\(Int((min(max(lead.generationProgress, 0), 1) * 100).rounded()))%)…")
                    .font(DS.Font.secondary.monospacedDigit())
                    .foregroundStyle(.secondary)
            } else if lead.isDocking {
                let p = lead.dockingProgress
                ProgressView(value: Double(p.current), total: Double(max(p.total, 1)))
                    .frame(width: 180)
                    .controlSize(.small)
                Text("Mini-docking analog \(p.current) of \(p.total) (\(lead.miniDockBudget.rawValue))…")
                    .font(DS.Font.secondary.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button("Stop", role: .destructive) {
                viewModel.cancelLeadOptimization()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.xs)
        .background(DS.Color.accentSoft.opacity(0.4))
    }

    // MARK: - Tab 1: Analogs Table Workspace

    private var analogsWorkspacePane: some View {
        VStack(spacing: 0) {
            if !lead.selectedAnalogIDs.isEmpty {
                multiSelectActionBar
                Divider()
            }

            if analogs.isEmpty {
                DSEmptyState(
                    "No Analogs Generated Yet",
                    systemImage: "sparkles",
                    description: "Configure your edit strategies, 3D exit vectors & ADMET filters in Design & Options, then click Generate Analogs."
                ) {
                    HStack(spacing: DS.Space.m) {
                        Button("Open Design & Options") {
                            activeTab = .options
                        }
                        .buttonStyle(.bordered)
                        Button {
                            viewModel.generateOptimizedAnalogs()
                        } label: {
                            Label("Generate Analogs", systemImage: "sparkles")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(lead.editFamilies.isEmpty)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if filteredRows.isEmpty {
                DSEmptyState(
                    "No Matching Analogs",
                    systemImage: "line.3.horizontal.decrease.circle",
                    description: "Adjust the status filter, strategy filter or search query to see all \(analogs.count) analogs."
                ) {
                    Button("Clear Filters") {
                        statusFilter = .all
                        strategyFilter = nil
                        searchText = ""
                    }
                    .buttonStyle(.bordered)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                analogsTable
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            Divider()
            tableFooterBar
        }
    }

    private var multiSelectActionBar: some View {
        let tickedIDs = lead.selectedAnalogIDs
        let eligibleCount = analogs.filter { tickedIDs.contains($0.id) && $0.canRedock }.count
        let blocker = viewModel.analogDockingBlocker
        return HStack(spacing: DS.Space.m) {
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(DS.Color.accent)
            Text("\(tickedIDs.count) analog\(tickedIDs.count == 1 ? "" : "s") ticked")
                .font(DS.Font.secondary.weight(.semibold))
                .monospacedDigit()

            Button {
                viewModel.openSelectedAnalogsInBatchDock(ids: tickedIDs)
            } label: {
                Label("Redock in Dock Setup… (\(eligibleCount))", systemImage: "arrow.down.right.and.arrow.up.left")
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .disabled(eligibleCount == 0 || lead.isDocking || lead.isGenerating)
            .help("Queue ticked analogs (with their best poses) and open Compute · Dock to choose all docking options")

            Button {
                let bySMILES = Dictionary(
                    lead.redockEntries(in: viewModel.ligandDB.entries).map { ($0.smiles, $0) },
                    uniquingKeysWith: { first, _ in first }
                )
                let entries = analogs
                    .filter { tickedIDs.contains($0.id) && $0.canRedock }
                    .map { bySMILES[$0.smiles] ?? LigandEntry(name: $0.name, smiles: $0.smiles) }
                viewModel.dockAnalogs(selectedEntries: entries)
            } label: {
                Label("Quick Mini-Dock", systemImage: "bolt.circle")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(eligibleCount == 0 || blocker != nil)

            Menu("Export Ticked") {
                Button("Export CSV…") { viewModel.exportLeadOptAnalogsCSV(onlyIDs: tickedIDs) }
                Button("Export Docked SDF…") { viewModel.exportLeadOptAnalogsSDF(onlyIDs: tickedIDs) }
            }
            .menuStyle(.borderedButton)
            .controlSize(.small)
            .fixedSize()

            Spacer()

            Button("Select All Shown") {
                viewModel.leadOpt.selectedAnalogIDs.formUnion(filteredRows.map(\.id))
            }
            .buttonStyle(.borderless)
            .controlSize(.small)

            Button("Clear") {
                viewModel.leadOpt.selectedAnalogIDs.removeAll()
            }
            .buttonStyle(.borderless)
            .controlSize(.small)
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.xs)
        .background(DS.Color.accentSoft.opacity(0.45))
    }

    private var analogsTable: some View {
        let rows = filteredRows
        return Table(rows, selection: $selectedRowID, sortOrder: $sortOrder) {
            TableColumn("#", value: \.defaultOrder) { row in
                HStack(spacing: DS.Space.xs) {
                    Toggle("", isOn: Binding(
                        get: { viewModel.leadOpt.selectedAnalogIDs.contains(row.id) },
                        set: { on in
                            if on { viewModel.leadOpt.selectedAnalogIDs.insert(row.id) }
                            else { viewModel.leadOpt.selectedAnalogIDs.remove(row.id) }
                        }
                    ))
                    .toggleStyle(.checkbox)
                    .labelsHidden()
                    Text("\(row.index + 1)")
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
            }
            .width(min: 48, ideal: 56, max: 66)

            TableColumn("Analog", value: \.name) { row in
                HStack(spacing: DS.Space.s) {
                    if show2DThumbnails && !row.smiles.isEmpty {
                        LigandDepictionView(smiles: row.smiles, compact: true)
                            .frame(width: 64, height: 42)
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 5) {
                            if row.isHit {
                                Image(systemName: "star.fill")
                                    .font(.system(size: 10))
                                    .foregroundStyle(DS.Color.success)
                            }
                            Text(row.name)
                                .font(DS.Font.secondary.weight(.semibold))
                                .lineLimit(1)
                                .truncationMode(.middle)
                            if let fam = row.strategy {
                                Text(fam.shortBadge)
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1)
                                    .background(Capsule().fill(DS.Color.controlFill))
                            }
                            if row.hasSimilarity {
                                Text(String(format: "%.0f%%", row.similarity * 100))
                                    .font(.system(size: 9, design: .monospaced))
                                    .foregroundStyle(.tertiary)
                            }
                        }
                        Text(row.smiles)
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                .padding(.vertical, show2DThumbnails ? 2 : 0)
            }
            .width(min: 200, ideal: 265)

            TableColumn("Status", value: \.statusRank) { row in
                analogStatusPill(for: row)
            }
            .width(min: 68, ideal: 80, max: 94)

            TableColumn(method.scoreColumnTitle, value: \.score) { row in
                if row.hasScore {
                    VStack(alignment: .leading, spacing: 1) {
                        DSScoreBadge(row.score, method: method)
                        if row.hasLE {
                            Text("LE \(TableFormat.ligandEfficiency(row.le))")
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                    }
                } else {
                    TableDashCell()
                }
            }
            .width(min: 76, ideal: 88, max: 104)

            TableColumn("ΔScore", value: \.deltaScore) { row in
                if row.hasDelta {
                    let isBetter = row.deltaScore < -0.05
                    let isWorse = row.deltaScore > 0.05
                    let color: Color = isBetter ? DS.Color.success : (isWorse ? DS.Color.scorePoor : .secondary)
                    Text(String(format: "%+.2f", row.deltaScore))
                        .font(DS.Font.monoSmall.weight(.semibold))
                        .monospacedDigit()
                        .foregroundStyle(color)
                } else {
                    TableDashCell()
                }
            }
            .width(min: 56, ideal: 64, max: 76)

            TableColumn("Core Å", value: \.coreRMSD) { row in
                if row.hasCoreRMSD {
                    let tone: DSTone = row.coreRMSD <= 1.0 ? .success : (row.coreRMSD <= 2.0 ? .neutral : .warning)
                    TableNumberCell(text: String(format: "%.2f", row.coreRMSD), tone: tone)
                } else {
                    TableDashCell()
                }
            }
            .width(min: 50, ideal: 56, max: 66)

            TableColumn("MW (Δ)", value: \.mw) { row in
                if row.mw > 0 {
                    VStack(alignment: .trailing, spacing: 1) {
                        Text(String(format: "%.0f", row.mw))
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                        Text(String(format: "%+.0f", row.deltaMW))
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                } else {
                    TableDashCell()
                }
            }
            .width(min: 54, ideal: 62, max: 72)

            TableColumn("LogP (Δ)", value: \.logP) { row in
                if row.mw > 0 {
                    VStack(alignment: .trailing, spacing: 1) {
                        Text(String(format: "%.1f", row.logP))
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                        Text(String(format: "%+.1f", row.deltaLogP))
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                } else {
                    TableDashCell()
                }
            }
            .width(min: 54, ideal: 62, max: 72)

            TableColumn("QED / SA", value: \.qed) { row in
                if row.hasQED {
                    VStack(alignment: .leading, spacing: 1) {
                        HStack(spacing: 4) {
                            Text(String(format: "%.2f", row.qed))
                                .font(DS.Font.monoSmall.weight(.medium))
                                .foregroundStyle(row.qed >= 0.5 ? DS.Color.success : .primary)
                            Text(String(format: "SA %.1f", row.saScore))
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundStyle(row.saScore <= 4.5 ? .secondary : DS.Color.warning)
                        }
                        if row.alertCount > 0 {
                            Text("\(row.alertCount) alert\(row.alertCount == 1 ? "" : "s")")
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundStyle(DS.Color.warning)
                        }
                    }
                } else {
                    TableDashCell()
                }
            }
            .width(min: 78, ideal: 90, max: 106)

            TableColumn("Actions") { row in
                HStack(spacing: 4) {
                    Button {
                        selectedRowID = row.id
                        viewModel.previewAnalogIn3DViewport(at: row.index, poseIndex: 0)
                    } label: {
                        Image(systemName: "eye")
                            .font(.system(size: 11.5, weight: .medium))
                            .frame(width: 22, height: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(selectedRowID == row.id ? DS.Color.accent : .secondary)
                    .help(row.analog.status == .docked
                          ? "Show docked pose of \(row.name) on the main 3D viewport"
                          : "Show 3D MCS-aligned preview of \(row.name) on the main 3D viewport")
                    .accessibilityIdentifier(AccessibilityID.leadViewAnalog(row.index))

                    Button {
                        selectedRowID = row.id
                        viewModel.openAnalogInDockSetup(at: row.index, poseIndex: 0)
                    } label: {
                        Image(systemName: "arrow.down.right.and.arrow.up.left")
                            .font(.system(size: 11, weight: .semibold))
                            .frame(width: 22, height: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(DS.Color.accent)
                    .disabled(!row.analog.canRedock || lead.isDocking || lead.isGenerating)
                    .help("Load \(row.name) with its best pose into Compute · Dock to choose docking options")
                }
            }
            .width(min: 56, ideal: 62, max: 70)
        }
    }

    private func analogStatusPill(for row: AnalogTableRow) -> some View {
        let (label, color): (String, Color) = {
            if row.isHit { return ("Hit ★", DS.Color.success) }
            switch row.analog.status {
            case .docked:    return ("Docked", DS.Color.info)
            case .prepared:  return ("3D Ready", DS.Color.pocket)
            case .generated: return ("Generated", .secondary)
            case .filtered:  return ("Filtered", DS.Color.warning)
            case .failed:    return ("Failed", DS.Color.danger)
            }
        }()
        return Text(label)
            .font(.system(size: 9.5, weight: .semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(color.opacity(0.14)))
            .help(row.analog.filterReason.map { "Filtered out: \($0)" } ?? label)
    }

    private var tableFooterBar: some View {
        HStack(spacing: DS.Space.m) {
            Text("\(filteredRows.count) of \(analogs.count) analogs")
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .monospacedDigit()

            StatusSeparator()

            Text("\(lead.passedFilterCount) passed · \(lead.dockedAnalogCount) docked · \(lead.hitCount) hits")
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .monospacedDigit()

            Spacer()

            Toggle("Sync 3D on select", isOn: $autoPreviewIn3D)
                .toggleStyle(.checkbox)
                .controlSize(.small)
                .font(DS.Font.caption)
                .help("Automatically show the selected analog's pose (or 3D preview) on the main 3D viewport")
        }
        .padding(.horizontal, DS.Space.xl)
        .frame(height: 30)
        .background(DS.Color.cardFill)
    }

    // MARK: - Right-Hand Analog Inspector

    @ViewBuilder
    private var rightInspectorPane: some View {
        if let idx = selectedAnalogIndex, let analog = selectedAnalog {
            VStack(spacing: 0) {
                // Header
                HStack(alignment: .top, spacing: DS.Space.s) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 5) {
                            if lead.verdict(of: analog) == .hit {
                                Image(systemName: "star.fill")
                                    .font(.system(size: 11))
                                    .foregroundStyle(DS.Color.success)
                            }
                            Text(analog.name)
                                .font(DS.Font.sectionTitle)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                        HStack(spacing: DS.Space.xs) {
                            if let fam = analog.editFamily {
                                DSTag(fam.shortBadge, tone: .accent)
                            }
                            if let sim = analog.tanimotoSimilarity {
                                DSTag(String(format: "Sim %.0f%%", sim * 100), monospaced: true)
                            }
                            if let reason = analog.filterReason {
                                DSTag(reason, tone: .warning)
                            }
                        }
                    }

                    Spacer(minLength: 4)

                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(analog.smiles, forType: .string)
                    } label: {
                        Image(systemName: "doc.on.doc")
                            .font(.system(size: 11))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("Copy SMILES")
                }
                .padding(.horizontal, DS.Space.l)
                .padding(.vertical, DS.Space.m)

                Divider()

                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: DS.Space.m) {
                        // 1. 2D / 3D Preview + Main 3D Viewport Pose Switcher
                        inspectorStructureCard(analog: analog, index: idx)

                        // 2. Score vs Reference Comparison
                        inspectorScoreCard(analog: analog)

                        // 3. Compact Radar Chart Preview
                        if let refDesc = lead.referenceDescriptors, let anaDesc = analog.descriptors {
                            inspectorRadarCard(ref: refDesc, ana: anaDesc)
                        }

                        // 4. Descriptors, Med-Chem & ADMET
                        inspectorDescriptorsAndADMETCard(analog: analog, index: idx)
                    }
                    .padding(.horizontal, DS.Space.l)
                    .padding(.vertical, DS.Space.m)
                }

                Divider()

                // Pinned Inspector Footer: Redock in Dock (Primary!) + Quick Actions
                VStack(spacing: DS.Space.s) {
                    Button {
                        viewModel.openAnalogInDockSetup(at: idx, poseIndex: lead.activeAnalogPoseIndex)
                    } label: {
                        Label(
                            analog.status == .docked ? "Redock Best Pose in Dock…" : "Send to Dock Setup…",
                            systemImage: "arrow.down.right.and.arrow.up.left"
                        )
                        .font(DS.Font.secondary.weight(.semibold))
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.regular)
                    .disabled(!analog.canRedock || lead.isDocking || lead.isGenerating)
                    .accessibilityIdentifier(AccessibilityID.leadDockSelected)
                    .help("Load \(analog.name) at its best pose into Compute · Dock so you can choose all docking options")

                    HStack(spacing: DS.Space.xs) {
                        Button {
                            viewModel.leadOpt.showComparison = true
                        } label: {
                            Label("Compare", systemImage: "arrow.left.arrow.right")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .accessibilityIdentifier(AccessibilityID.leadComparison)

                        Button {
                            openWindow(id: AnalogInteractionDiagramWindow.id)
                        } label: {
                            Label("Diagram", systemImage: "point.3.connected.trianglepath.dotted")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(analog.status != .docked || analog.dockingResults.isEmpty
                                  || viewModel.molecules.protein?.id != lead.referenceProteinID)
                        .accessibilityIdentifier(AccessibilityID.leadDiagram)

                        Button {
                            viewModel.promoteAnalogToReference(at: idx)
                            activeTab = .options
                        } label: {
                            Label("Promote", systemImage: "arrow.up.circle")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(lead.isDocking || lead.isGenerating)
                        .help("Promote \(analog.name) to be the reference for Round \(lead.optimizationRound + 1)")
                    }
                }
                .padding(.horizontal, DS.Space.l)
                .padding(.vertical, DS.Space.m)
            }
        } else {
            DSEmptyState(
                "Select an Analog",
                systemImage: "cursorarrow.click",
                description: "Click any row in the table to inspect its 2D/3D structure, preview its pose on the main 3D viewport, compare properties, or send it to Compute · Dock."
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func inspectorStructureCard(analog: LeadOptAnalog, index: Int) -> some View {
        let poseData: (atoms: [Atom], bonds: [Bond])? = {
            if analog.status == .docked {
                return viewModel.analogPose(at: index, poseIndex: lead.activeAnalogPoseIndex)
            }
            if let md = analog.molecule, !md.atoms.isEmpty {
                return (md.atoms, md.bonds)
            }
            return nil
        }()
        let has3D = poseData != nil

        return VStack(alignment: .leading, spacing: DS.Space.s) {
            ZStack(alignment: .topTrailing) {
                if inspectorStageMode == .threeD, let p = poseData {
                    LigandMini3DView(
                        entryID: analog.id,
                        atoms: p.atoms,
                        bonds: p.bonds,
                        conformers: [
                            LigandDatabaseWindow.ConformerEntry(
                                id: 0,
                                molecule: MoleculeData(name: analog.name, title: analog.smiles,
                                                       atoms: p.atoms, bonds: p.bonds, smiles: analog.smiles),
                                energy: Double(analog.bestScore ?? 0)
                            )
                        ],
                        selectedConformerIndex: $previewConformerIndex
                    )
                } else {
                    LigandDepictionView(smiles: analog.smiles)
                }

                if has3D {
                    Picker("Preview", selection: $inspectorStageMode) {
                        ForEach(InspectorStageMode.allCases) { m in Text(m.rawValue).tag(m) }
                    }
                    .pickerStyle(.segmented)
                    .controlSize(.mini)
                    .labelsHidden()
                    .frame(width: 74)
                    .padding(DS.Space.xs)
                }
            }
            .frame(height: 175)
            .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                    .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
            )

            // Main 3D Viewport Pose Controls
            VStack(alignment: .leading, spacing: DS.Space.xs) {
                HStack(spacing: DS.Space.s) {
                    Text("MAIN 3D VIEWPORT")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        viewModel.previewAnalogIn3DViewport(at: index, poseIndex: lead.activeAnalogPoseIndex)
                    } label: {
                        Label(analog.status == .docked ? "Show Pose" : "Preview 3D", systemImage: "eye")
                            .font(DS.Font.caption.weight(.semibold))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }

                // Pose rank selector when docked with multiple poses
                if analog.status == .docked && !analog.dockingResults.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 4) {
                            ForEach(analog.dockingResults.indices, id: \.self) { pIdx in
                                let active = lead.activeAnalogPoseIndex == pIdx
                                let energy = analog.dockingResults[pIdx].energy
                                Button {
                                    viewModel.previewAnalogIn3DViewport(at: index, poseIndex: pIdx)
                                } label: {
                                    Text(String(format: "#%d · %.1f", pIdx + 1, energy))
                                        .font(.system(size: 10, weight: active ? .bold : .medium, design: .monospaced))
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 3)
                                        .foregroundStyle(active ? DS.Color.accentOnFill : .primary)
                                        .background(
                                            RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous)
                                                .fill(active ? DS.Color.accent : DS.Color.controlFill)
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                } else {
                    Text("Click “Preview 3D” (or select row with Sync 3D on) to MCS-align this analog into the pocket on the main 3D screen.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(DS.Space.s)
            .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))
        }
    }

    private func inspectorScoreCard(analog: LeadOptAnalog) -> some View {
        let refScore = lead.referenceScore
        let anaScore = analog.bestScore
        let heavy = analog.descriptors?.heavyAtomCount ?? analog.bestPoseAtoms.count
        let le = anaScore.flatMap { LigandMetrics.ligandEfficiency(score: $0, method: method, heavyAtoms: heavy) }

        return VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Text("SCORE VS REFERENCE")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                Spacer()
                if let rmsd = analog.coreRMSD {
                    let tone: DSTone = rmsd <= 1.0 ? .success : (rmsd <= 2.0 ? .neutral : .warning)
                    DSTag(String(format: "Core %.2f Å", rmsd), tone: tone, monospaced: true)
                }
            }

            HStack(spacing: DS.Space.s) {
                DSMetric("Reference",
                         value: refScore.map { String(format: "%.2f", $0) } ?? "—",
                         unit: refScore == nil ? nil : method.unitLabel)
                Image(systemName: "arrow.right")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
                DSMetric("Analog",
                         value: anaScore.map { String(format: "%.2f", $0) } ?? "—",
                         unit: anaScore == nil ? nil : method.unitLabel,
                         tone: {
                             guard let a = anaScore, let r = refScore else { return .neutral }
                             return method.ranks(a, before: r) ? .success : .warning
                         }())
            }

            HStack(spacing: DS.Space.s) {
                if let a = anaScore, let r = refScore {
                    let d = a - r
                    let tone: DSTone = abs(d) <= 0.05 ? .neutral : (method.ranks(a, before: r) ? .success : .warning)
                    DSTag("Δ \(String(format: "%+.2f", d)) \(method.unitLabel)", tone: tone, monospaced: true)
                }
                if let le {
                    DSTag("LE \(TableFormat.ligandEfficiency(le))", tone: DSScore.tone(ligandEfficiency: le), monospaced: true)
                }
                Spacer(minLength: 0)
            }

            if let stateLabel = analog.dockedStateLabel {
                Text("Docked state: \(stateLabel)")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))
    }

    private func inspectorRadarCard(ref: LigandDescriptors, ana: LigandDescriptors) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.xs) {
            HStack {
                Text("PROPERTY PROFILE")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                Spacer()
                HStack(spacing: 8) {
                    HStack(spacing: 3) {
                        Circle().fill(Color.secondary).frame(width: 6, height: 6)
                        Text("Ref").font(.system(size: 9.5)).foregroundStyle(.secondary)
                    }
                    HStack(spacing: 3) {
                        Circle().fill(DS.Color.accent).frame(width: 6, height: 6)
                        Text("Analog").font(.system(size: 9.5)).foregroundStyle(.secondary)
                    }
                }
            }
            MiniPropertyRadarChart(ref: ref, ana: ana)
                .frame(height: 155)
                .frame(maxWidth: .infinity)
        }
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))
    }

    private func inspectorDescriptorsAndADMETCard(analog: LeadOptAnalog, index: Int) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Text("MED-CHEM & ADMET")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                Spacer()
                if analog.admet == nil && viewModel.admetPredictor.isAvailable {
                    Button {
                        isComputingADMET = true
                        Task {
                            _ = await viewModel.analogADMET(at: index)
                            isComputingADMET = false
                        }
                    } label: {
                        Text(isComputingADMET ? "Predicting…" : "Predict ADMET")
                            .font(DS.Font.caption.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    .disabled(isComputingADMET)
                }
            }

            if let d = analog.descriptors {
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: DS.Space.xs), count: 3), spacing: DS.Space.xs) {
                    propPill("MW", String(format: "%.0f", d.molecularWeight),
                             sub: analog.deltaMW.map { String(format: "%+.0f", $0) })
                    propPill("LogP", String(format: "%.2f", d.logP),
                             sub: analog.deltaLogP.map { String(format: "%+.1f", $0) })
                    propPill("TPSA", String(format: "%.0f", d.tpsa),
                             sub: analog.deltaTPSA.map { String(format: "%+.0f", $0) })
                    propPill("HBD/HBA", "\(d.hbd)/\(d.hba)")
                    propPill("RotB", "\(d.rotatableBonds)",
                             sub: analog.deltaRotBonds.map { String(format: "%+d", $0) })
                    propPill("Fsp³", String(format: "%.2f", d.fractionCSP3))
                }
            }

            if let mc = analog.medChem {
                HStack(spacing: DS.Space.xs) {
                    DSTag(String(format: "QED %.2f", mc.qed), tone: mc.qed >= 0.5 ? .success : .neutral, monospaced: true)
                    DSTag(String(format: "SA %.1f", mc.saScore), tone: mc.saScore <= 4.5 ? .success : .warning, monospaced: true)
                    if mc.hasStructuralAlerts {
                        DSTag("\(mc.painsCount + mc.brenkCount) alert(s)", tone: .warning)
                            .help((mc.painsNames + mc.brenkNames).joined(separator: ", "))
                    } else {
                        DSTag("Clean", tone: .success, systemImage: "checkmark")
                    }
                }
            }

            if let admet = analog.admet {
                Divider()
                Grid(alignment: .leading, horizontalSpacing: DS.Space.m, verticalSpacing: DS.Space.xs) {
                    if let herg = admet.hergLiability {
                        admetMiniRow("hERG risk", String(format: "%.0f%%", herg * 100), good: herg < 0.5)
                    }
                    if let cyp2d6 = admet.cyp2d6Inhibition {
                        admetMiniRow("CYP2D6", String(format: "%.0f%%", cyp2d6 * 100), good: cyp2d6 < 0.5)
                    }
                    if let cyp3a4 = admet.cyp3a4Inhibition {
                        admetMiniRow("CYP3A4", String(format: "%.0f%%", cyp3a4 * 100), good: cyp3a4 < 0.5)
                    }
                    if let sol = admet.aqueousSolubility {
                        admetMiniRow("LogS (Aq.)", String(format: "%.2f", sol), good: sol > -4.0)
                    }
                    if let bbb = admet.bbbPermeability {
                        admetMiniRow("BBB perm.", String(format: "%.0f%%", bbb * 100), good: bbb > 0.5)
                    }
                }
            }
        }
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.cardFill))
    }

    private func propPill(_ label: String, _ value: String, sub: String? = nil) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(value)
                    .font(DS.Font.monoSmall.weight(.semibold))
                if let sub {
                    Text(sub)
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
            .lineLimit(1)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous).fill(DS.Color.controlFill))
    }

    private func admetMiniRow(_ label: String, _ value: String, good: Bool) -> some View {
        GridRow {
            Text(label).font(DS.Font.caption).foregroundStyle(.secondary)
            Spacer(minLength: 4)
            Text(value)
                .font(DS.Font.monoSmall.weight(.semibold))
                .foregroundStyle(good ? DS.Color.success : DS.Color.warning)
        }
    }

    // MARK: - Tab 2: Structured 2-Column Design & Options

    private var designAndOptionsPane: some View {
        ScrollView(.vertical) {
            HStack(alignment: .top, spacing: DS.Space.xl) {
                // LEFT COLUMN: Reference, Generation & Edit Strategies, Property Direction
                VStack(alignment: .leading, spacing: DS.Space.l) {
                    optionsReferenceCard
                    optionsGenerationCard
                    optionsPropertyDirectionCard
                }
                .frame(minWidth: 0, maxWidth: .infinity)

                // RIGHT COLUMN: 3D Exit Vectors, ADMET & Med-Chem Filters, Mini-Dock & Hit Criteria
                VStack(alignment: .leading, spacing: DS.Space.l) {
                    optionsExitVectorsCard
                    optionsADMETFiltersCard
                    optionsMiniDockAndHitsCard
                }
                .frame(minWidth: 0, maxWidth: .infinity)
            }
            .padding(DS.Space.xl)
        }
        .disabled(lead.isGenerating || lead.isDocking)
    }

    private var optionsReferenceCard: some View {
        studioCard(title: lead.referenceIsTopPose ? "Reference · Best Pose #1" : "Reference Compound",
                   icon: "target",
                   badge: lead.referenceScore.map { String(format: "%.2f %@", $0, method.unitLabel) }) {
            HStack(alignment: .top, spacing: DS.Space.m) {
                LigandDepictionView(smiles: lead.referenceSMILES, compact: true)
                    .frame(width: 118, height: 86)
                    .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s))
                    .overlay(RoundedRectangle(cornerRadius: DS.Radius.s).strokeBorder(DS.Color.hairline, lineWidth: 0.75))

                VStack(alignment: .leading, spacing: DS.Space.s) {
                    HStack {
                        Text(lead.referenceName)
                            .font(DS.Font.sectionTitle)
                            .lineLimit(1)
                        Spacer()
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(lead.referenceSMILES, forType: .string)
                        } label: {
                            Image(systemName: "doc.on.doc").font(.caption)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                        .help("Copy reference SMILES")
                    }

                    Text(lead.referenceSMILES)
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .truncationMode(.middle)
                        .textSelection(.enabled)

                    if let desc = lead.referenceDescriptors {
                        HStack(spacing: DS.Space.xs) {
                            DSTag(String(format: "MW %.0f", desc.molecularWeight), monospaced: true)
                            DSTag(String(format: "LogP %.1f", desc.logP), monospaced: true)
                            DSTag(String(format: "TPSA %.0f", desc.tpsa), monospaced: true)
                            DSTag("RotB \(desc.rotatableBonds)", monospaced: true)
                            DSTag(desc.lipinski ? "Ro5 ✓" : "Ro5 ✗", tone: desc.lipinski ? .success : .warning)
                        }
                    }
                }
            }
        }
    }

    private var optionsGenerationCard: some View {
        @Bindable var vm = viewModel
        return studioCard(title: "Generation & Edit Strategies", icon: "sparkles", badge: "\(lead.editFamilies.count)/\(AnalogEditFamily.allCases.count) active") {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                // Count presets + custom stepper
                HStack(spacing: DS.Space.m) {
                    Text("Analog Count")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .frame(width: 105, alignment: .leading)
                    Picker("Count", selection: $vm.leadOpt.analogCount) {
                        ForEach([10, 25, 50, 100, 200], id: \.self) { Text("\($0)").tag($0) }
                        if ![10, 25, 50, 100, 200].contains(lead.analogCount) {
                            Text("\(lead.analogCount)").tag(lead.analogCount)
                        }
                    }
                    .pickerStyle(.segmented)
                    .controlSize(.small)
                    .labelsHidden()
                    Stepper("", value: $vm.leadOpt.analogCount, in: 5...500, step: 5)
                        .labelsHidden()
                        .controlSize(.small)
                }

                // Similarity floor
                compactSliderRow("Min Tanimoto", value: $vm.leadOpt.similarityThreshold, range: 0.2...0.95, step: 0.05) {
                    String(format: "%.0f%%", $0 * 100)
                }

                HStack {
                    Toggle("Keep Scaffold (modify R-groups only; skip ring-atom & 3D core swaps)", isOn: $vm.leadOpt.keepScaffold)
                        .font(DS.Font.secondary)
                        .accessibilityIdentifier(AccessibilityID.leadScaffoldToggle)
                    Spacer()
                }

                Divider()

                // 2-column visual strategy cards
                Text("EDIT FAMILIES")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)

                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.s), GridItem(.flexible(), spacing: DS.Space.s)], spacing: DS.Space.s) {
                    ForEach(AnalogEditFamily.allCases, id: \.self) { family in
                        let enabled = lead.editFamilies.contains(family)
                        let scaffoldBlocked = lead.keepScaffold && family == .escapeFlatness
                        Button {
                            if enabled { viewModel.leadOpt.editFamilies.remove(family) }
                            else { viewModel.leadOpt.editFamilies.insert(family) }
                        } label: {
                            HStack(alignment: .top, spacing: DS.Space.s) {
                                Image(systemName: enabled ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(enabled ? DS.Color.accent : .secondary)
                                    .font(.system(size: 13))
                                    .padding(.top, 1)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(family.title)
                                        .font(DS.Font.secondary.weight(.semibold))
                                        .foregroundStyle(.primary)
                                        .lineLimit(1)
                                    Text(scaffoldBlocked ? "Turn off Keep Scaffold to swap aryl rings" : family.summary)
                                        .font(DS.Font.caption)
                                        .foregroundStyle(scaffoldBlocked ? DS.Color.warning : .secondary)
                                        .lineLimit(2)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                                Spacer(minLength: 0)
                            }
                            .padding(DS.Space.s)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                    .fill(enabled ? DS.Color.accentSoft.opacity(0.65) : DS.Color.controlFill.opacity(0.5))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                    .strokeBorder(enabled ? DS.Color.accent.opacity(0.6) : DS.Color.hairline, lineWidth: 0.75)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }

                // Functional group allow / exclude choosers
                HStack(spacing: DS.Space.m) {
                    let knownCount = FunctionalGroupCatalog.all.count
                    let allowedCount = lead.allowedGroupIDs.intersection(Set(FunctionalGroupCatalog.all.map(\.id))).count
                    Button {
                        showAllowedGroups = true
                    } label: {
                        Label("Allowed Groups (\(allowedCount)/\(knownCount))", systemImage: "checkmark.rectangle.stack")
                            .font(DS.Font.secondary)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(!lead.editFamilies.contains(.scan) && !lead.editFamilies.contains(.swap))
                    .popover(isPresented: $showAllowedGroups, arrowEdge: .bottom) {
                        FunctionalGroupPopover(
                            title: "Allowed Groups",
                            footnote: "Substituent scan and swap add only ticked groups. Hydrogen lets swaps remove substituents.",
                            selection: $vm.leadOpt.allowedGroupIDs,
                            defaultSelection: FunctionalGroupCatalog.defaultAllowIDs
                        )
                    }

                    Button {
                        showExcludedGroups = true
                    } label: {
                        Label(lead.deniedGroupIDs.isEmpty ? "Exclude Groups (None)" : "Exclude Groups (\(lead.deniedGroupIDs.count))",
                              systemImage: "nosign")
                            .font(DS.Font.secondary)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .popover(isPresented: $showExcludedGroups, arrowEdge: .bottom) {
                        FunctionalGroupPopover(
                            title: "Excluded Groups",
                            footnote: "Analogs containing a ticked group are dropped, unless the reference already contains it.",
                            selection: $vm.leadOpt.deniedGroupIDs,
                            defaultSelection: [],
                            hidden: ["H"]
                        )
                    }

                    Spacer()
                }
            }
        }
    }

    private var optionsPropertyDirectionCard: some View {
        @Bindable var vm = viewModel
        return studioCard(title: "Property Optimization Direction", icon: "slider.horizontal.3",
                          badge: lead.propertyDirection.isNeutral ? "Neutral" : "Directed") {
            VStack(alignment: .leading, spacing: DS.Space.s) {
                HStack {
                    Text("Steer ranking toward desired physicochemical shifts relative to the reference.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if !lead.propertyDirection.isNeutral {
                        Button("Reset Neutral") {
                            viewModel.leadOpt.polarityDirection = 0
                            viewModel.leadOpt.rigidityDirection = 0
                            viewModel.leadOpt.lipophilicityDirection = 0
                            viewModel.leadOpt.sizeDirection = 0
                        }
                        .buttonStyle(.link)
                        .font(DS.Font.caption)
                    }
                }

                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.l), GridItem(.flexible(), spacing: DS.Space.l)], spacing: DS.Space.m) {
                    bipolarDirectionSlider("Polarity (TPSA)", value: $vm.leadOpt.polarityDirection, low: "Less polar", high: "More polar")
                    bipolarDirectionSlider("Lipophilicity (LogP)", value: $vm.leadOpt.lipophilicityDirection, low: "Hydrophilic", high: "Lipophilic")
                    bipolarDirectionSlider("Rigidity (RotB)", value: $vm.leadOpt.rigidityDirection, low: "Flexible", high: "Rigid")
                    bipolarDirectionSlider("Size (MW)", value: $vm.leadOpt.sizeDirection, low: "Smaller", high: "Larger")
                }
            }
        }
    }

    private var optionsExitVectorsCard: some View {
        @Bindable var vm = viewModel
        let openCount = lead.exitVectors.filter { $0.clearanceClass == .open }.count
        return studioCard(
            title: "3D Pocket Exit Vectors",
            icon: "arrow.up.right.circle",
            badge: lead.exitVectors.isEmpty ? nil : "\(openCount) open / \(lead.exitVectors.count)"
        ) {
            if lead.exitVectors.isEmpty {
                HStack {
                    Text("Dock the reference pose with a receptor loaded to analyze 3D pocket clearance, subpocket polarity & nearby BUPA sites.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Refresh") { viewModel.refreshLeadOptExitVectors() }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                }
            } else {
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    HStack(spacing: DS.Space.l) {
                        Toggle("Show 3D vector arrows", isOn: Binding(
                            get: { viewModel.leadOpt.showExitVectorsIn3D },
                            set: { on in
                                viewModel.leadOpt.showExitVectorsIn3D = on
                                viewModel.syncExitVectorIndicatorsIn3D()
                            }
                        ))
                        Toggle("Pocket-guided edits", isOn: $vm.leadOpt.pocketGuidedEdits)
                        Spacer()
                        if !lead.selectedExitVectorAtoms.isEmpty {
                            Button("Clear Sites (\(lead.selectedExitVectorAtoms.count))") {
                                viewModel.leadOpt.selectedExitVectorAtoms.removeAll()
                                viewModel.syncExitVectorIndicatorsIn3D()
                            }
                            .buttonStyle(.link)
                            .font(DS.Font.caption)
                        }
                    }
                    .font(DS.Font.secondary)

                    if lead.pocketGuidedEdits {
                        compactSliderRow("Min Clearance", value: $vm.leadOpt.minVectorClearance, range: 1.5...5.5, step: 0.25) {
                            String(format: "%.2f Å", $0)
                        }
                    }

                    // Compact exit vector table
                    VStack(spacing: 0) {
                        HStack(spacing: DS.Space.s) {
                            Text("SITE").frame(width: 78, alignment: .leading)
                            Text("TYPE").frame(width: 56, alignment: .leading)
                            Text("CLEAR").frame(width: 50, alignment: .trailing)
                            Text("SUBPOCKET").frame(width: 84, alignment: .leading)
                            Text("SUGGESTED GROUPS").frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, 4)
                        .background(DS.Color.controlFill)

                        ScrollView {
                            LazyVStack(spacing: 0) {
                                ForEach(lead.exitVectors.prefix(12)) { site in
                                    let selected = lead.selectedExitVectorAtoms.contains(site.id)
                                    let tone: DSTone = site.clearanceClass == .open ? .success
                                        : (site.clearanceClass == .tight ? .warning : .neutral)
                                    Button {
                                        if selected { viewModel.leadOpt.selectedExitVectorAtoms.remove(site.id) }
                                        else { viewModel.leadOpt.selectedExitVectorAtoms.insert(site.id) }
                                        viewModel.syncExitVectorIndicatorsIn3D()
                                    } label: {
                                        HStack(spacing: DS.Space.s) {
                                            HStack(spacing: 4) {
                                                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                                    .font(.system(size: 10))
                                                    .foregroundStyle(selected ? DS.Color.accent : .secondary)
                                                Text(site.atomLabel)
                                                    .font(DS.Font.monoSmall.weight(.medium))
                                                    .lineLimit(1)
                                            }
                                            .frame(width: 78, alignment: .leading)

                                            Text(site.kind.rawValue)
                                                .font(DS.Font.caption)
                                                .foregroundStyle(.secondary)
                                                .frame(width: 56, alignment: .leading)

                                            Text(String(format: "%.1f Å", site.clearanceAngstrom))
                                                .font(DS.Font.monoSmall.weight(.semibold))
                                                .foregroundStyle(tone.color)
                                                .frame(width: 50, alignment: .trailing)

                                            Text(site.polarityLabel)
                                                .font(DS.Font.caption)
                                                .foregroundStyle(site.nearbyProteinBUPA != nil ? DS.Color.accent : .secondary)
                                                .lineLimit(1)
                                                .frame(width: 84, alignment: .leading)

                                            Text(site.recommendedGroups.isEmpty ? "Blocked" : site.recommendedGroups.joined(separator: ", "))
                                                .font(DS.Font.monoSmall)
                                                .foregroundStyle(.secondary)
                                                .lineLimit(1)
                                                .frame(maxWidth: .infinity, alignment: .leading)
                                        }
                                        .padding(.horizontal, DS.Space.s)
                                        .padding(.vertical, 4)
                                        .background(selected ? DS.Color.accentSoft : Color.clear)
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    Divider().opacity(0.35)
                                }
                            }
                        }
                        .frame(maxHeight: 145)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s))
                    .overlay(RoundedRectangle(cornerRadius: DS.Radius.s).strokeBorder(DS.Color.hairline, lineWidth: 0.75))
                }
            }
        }
    }

    private var optionsADMETFiltersCard: some View {
        @Bindable var vm = viewModel
        return studioCard(title: "ADMET & Med-Chem Filters", icon: "shield.checkered", badge: nil) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                // Rule toggles in compact 2-column grid
                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], alignment: .leading, spacing: DS.Space.s) {
                    Toggle("Lipinski Rule of 5", isOn: $vm.leadOpt.filterLipinski)
                    Toggle("Veber Oral Bioavail.", isOn: $vm.leadOpt.filterVeber)
                    Toggle("PAINS-free (RDKit)", isOn: $vm.leadOpt.filterPAINS)
                    Toggle("Brenk-free (alerts)", isOn: $vm.leadOpt.filterBrenk)
                    Toggle("hERG Safe (< 50%)", isOn: $vm.leadOpt.filterHERG)
                    Toggle("CYP2D6/3A4 Safe", isOn: $vm.leadOpt.filterCYP)
                    Toggle("BBB Permeable (CNS)", isOn: $vm.leadOpt.filterBBB)
                    Toggle("Always predict ADMET", isOn: $vm.leadOpt.predictADMETOnGeneration)
                }
                .font(DS.Font.secondary)

                Divider()

                // Property threshold sliders in 2 columns
                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.l), GridItem(.flexible(), spacing: DS.Space.l)], spacing: DS.Space.s) {
                    compactSliderRow("Max MW", value: $vm.leadOpt.maxMW, range: 200...1000, step: 25) {
                        $0 >= 999 ? "Off" : String(format: "%.0f Da", $0)
                    }
                    compactSliderRow("Max LogP", value: $vm.leadOpt.maxLogP, range: 1...8, step: 0.5) {
                        String(format: "%.1f", $0)
                    }
                    compactSliderRow("Max TPSA", value: $vm.leadOpt.maxTPSA, range: 40...250, step: 10) {
                        $0 >= 249 ? "Off" : String(format: "%.0f Å²", $0)
                    }
                    compactSliderRow("Max RotB", value: Binding(
                        get: { Float(viewModel.leadOpt.maxRotBonds) },
                        set: { viewModel.leadOpt.maxRotBonds = Int($0.rounded()) }
                    ), range: 2...20, step: 1) {
                        Int($0.rounded()) >= 20 ? "Off" : "\(Int($0.rounded()))"
                    }
                    compactSliderRow("Min QED", value: $vm.leadOpt.minQED, range: 0...0.9, step: 0.05) {
                        $0 <= 0.01 ? "Off" : String(format: "%.2f", $0)
                    }
                    compactSliderRow("Max SA Score", value: $vm.leadOpt.maxSAScore, range: 2...10, step: 0.5) {
                        $0 >= 9.9 ? "Off" : String(format: "%.1f", $0)
                    }
                    compactSliderRow("Min Fsp³", value: $vm.leadOpt.minFsp3, range: 0...0.8, step: 0.05) {
                        $0 <= 0.01 ? "Off" : String(format: "%.2f", $0)
                    }
                    compactSliderRow("Min LogS", value: $vm.leadOpt.minSolubilityLogS, range: -10...0, step: 0.5) {
                        $0 <= -9.9 ? "Off" : String(format: "%.1f", $0)
                    }
                }
            }
        }
    }

    private var optionsMiniDockAndHitsCard: some View {
        @Bindable var vm = viewModel
        return studioCard(title: "Mini-Docking & Hit Criteria", icon: "star", badge: method.shortLabel) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                HStack(spacing: DS.Space.m) {
                    Text("Mini-Dock Budget")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .frame(width: 112, alignment: .leading)
                    Picker("Budget", selection: $vm.leadOpt.miniDockBudget) {
                        ForEach(LeadOptimizationState.MiniDockBudget.allCases) { b in
                            Text(b.rawValue).tag(b)
                        }
                    }
                    .pickerStyle(.segmented)
                    .controlSize(.small)
                    .labelsHidden()
                }
                Text(lead.miniDockBudget.summary + " · For full custom docking options, select any analog and click “Redock Best Pose in Dock…”.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)

                if lead.referenceResult != nil {
                    HStack(spacing: DS.Space.m) {
                        Text("Core Constraint")
                            .font(DS.Font.secondary)
                            .foregroundStyle(.secondary)
                            .frame(width: 112, alignment: .leading)
                        Picker("Core", selection: $vm.leadOpt.coreConstraintMode) {
                            ForEach(TemplateDockingMode.allCases, id: \.self) { m in Text(m.rawValue).tag(m) }
                        }
                        .pickerStyle(.segmented)
                        .controlSize(.small)
                        .labelsHidden()
                    }
                    if lead.coreConstraintMode != .off {
                        HStack(spacing: DS.Space.l) {
                            compactSliderRow("Free Radius", value: $vm.leadOpt.coreFlatBottomRadius, range: 0...2.0, step: 0.1) {
                                String(format: "%.1f Å", $0)
                            }
                            compactSliderRow("Stiffness (k)", value: $vm.leadOpt.coreTetherForceConstant, range: 1...60, step: 5) {
                                String(format: "%.0f", $0)
                            }
                        }
                    }
                }

                Toggle("Enumerate dominant pH protomer & unassigned stereoisomers before mini-docking",
                       isOn: $vm.leadOpt.enumerateStates)
                    .font(DS.Font.secondary)

                Divider()

                Text("HIT DEFINITION")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)

                compactSliderRow("Min Gain vs Ref", value: $vm.leadOpt.minGain, range: 0...3.0, step: 0.25) {
                    $0 == 0 ? "Any" : String(format: "≥ %.2f %@", $0, method.unitLabel)
                }

                Toggle("Limit Growth (penalize heavy or lipophilic expansion)", isOn: $vm.leadOpt.limitGrowth)
                    .font(DS.Font.secondary)

                if lead.limitGrowth {
                    HStack(spacing: DS.Space.l) {
                        compactSliderRow("Max ΔMW", value: $vm.leadOpt.maxDeltaMW, range: 0...150, step: 10) {
                            String(format: "+%.0f Da", $0)
                        }
                        compactSliderRow("Max ΔLogP", value: $vm.leadOpt.maxDeltaLogP, range: 0...3.0, step: 0.25) {
                            String(format: "+%.2f", $0)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Tab 3: Interactive Improvement Charts & SAR Diagrams

    private var chartsAndSARPane: some View {
        let docked = analogs.enumerated().filter { $0.element.status == .docked && $0.element.bestScore != nil }
        let refScore = lead.referenceScore
        let bestDocked = docked.first?.element
        let bestGain = bestDocked.flatMap { lead.gain(of: $0) }
        let hitRate = docked.isEmpty ? 0 : Int((Double(lead.hitCount) / Double(docked.count) * 100).rounded())

        return ScrollView(.vertical) {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                // KPI Strip
                DSMetricStrip {
                    DSMetric("Generated", value: "\(analogs.count)")
                    DSMetric("Passed Filters", value: "\(lead.passedFilterCount)", tone: lead.passedFilterCount > 0 ? .success : .neutral)
                    DSMetric("Docked", value: "\(docked.count)")
                    DSMetric("Hits", value: "\(lead.hitCount) (\(hitRate)%)", tone: lead.hitCount > 0 ? .success : .neutral)
                    DSMetric("Best Analog",
                             value: bestDocked?.bestScore.map { String(format: "%.2f", $0) } ?? "—",
                             unit: bestDocked?.bestScore == nil ? nil : method.unitLabel,
                             tone: (bestGain ?? 0) > 0 ? .success : .neutral)
                    DSMetric("Best Gain",
                             value: bestGain.map { String(format: "%+.2f", $0) } ?? "—",
                             unit: bestGain == nil ? nil : method.unitLabel,
                             tone: (bestGain ?? 0) >= lead.minGain ? .success : ((bestGain ?? 0) > 0 ? .accent : .neutral))
                }

                if docked.isEmpty {
                    DSEmptyState(
                        "Dock Analogs to Unlock Improvement Diagrams",
                        systemImage: "chart.xyaxis.line",
                        description: "Run Mini-Dock (or Redock in Dock) to compare ΔScore rankings, Ligand Efficiency scatter plots, Core RMSD stability, and edit-strategy yield."
                    ) {
                        if !lead.pendingAnalogs.isEmpty {
                            Button {
                                viewModel.dockAnalogs()
                            } label: {
                                Label("Mini-Dock Remaining (\(lead.pendingAnalogs.count))", systemImage: "bolt.circle")
                            }
                            .buttonStyle(.borderedProminent)
                            .disabled(viewModel.analogDockingBlocker != nil)
                        }
                    }
                    .padding(.vertical, DS.Space.xl)
                } else {
                    // Row 1: Ranked ΔScore Improvement Chart + Interactive SAR Scatter Plot
                    HStack(alignment: .top, spacing: DS.Space.l) {
                        improvementWaterfallChart(docked: docked, refScore: refScore)
                            .frame(minWidth: 0, maxWidth: .infinity)
                        sarScatterPlotCard(refScore: refScore)
                            .frame(minWidth: 0, maxWidth: .infinity)
                    }

                    // Row 2: Edit Strategy Effectiveness + Score Distribution (or Multi-Round Progression)
                    HStack(alignment: .top, spacing: DS.Space.l) {
                        strategyEffectivenessCard(refScore: refScore)
                            .frame(minWidth: 0, maxWidth: .infinity)
                        if !lead.optimizationHistory.isEmpty {
                            multiRoundTrajectoryCard
                                .frame(minWidth: 0, maxWidth: .infinity)
                        } else {
                            scoreHistogramCard(docked: docked, refScore: refScore)
                                .frame(minWidth: 0, maxWidth: .infinity)
                        }
                    }
                }
            }
            .padding(DS.Space.xl)
        }
    }

    private func improvementWaterfallChart(
        docked: [(offset: Int, element: LeadOptAnalog)],
        refScore: Float?
    ) -> some View {
        struct BarPoint: Identifiable {
            let id: UUID
            let label: String
            let delta: Float
            let isHit: Bool
        }
        let top = Array(docked.prefix(16)).compactMap { _, a -> BarPoint? in
            guard let s = a.bestScore, let r = refScore else { return nil }
            let short = a.name.replacingOccurrences(of: "\(lead.referenceName)_", with: "")
            return BarPoint(id: a.id, label: short, delta: s - r, isHit: lead.verdict(of: a) == .hit)
        }

        return studioCard(title: "Top Analog Improvement (ΔScore vs Reference)", icon: "chart.bar.fill",
                          badge: refScore.map { String(format: "Ref %.2f", $0) }) {
            if top.isEmpty {
                Text("Reference pose has no score baseline to plot ΔScore.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .frame(height: 220)
            } else {
                Chart {
                    RuleMark(y: .value("Reference", 0.0))
                        .foregroundStyle(.secondary.opacity(0.6))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                    if lead.minGain > 0 {
                        RuleMark(y: .value("Hit Threshold", Double(-lead.minGain)))
                            .foregroundStyle(DS.Color.success.opacity(0.75))
                            .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    }
                    ForEach(top) { item in
                        BarMark(
                            x: .value("Analog", item.label),
                            y: .value("ΔScore", Double(item.delta))
                        )
                        .foregroundStyle(
                            item.isHit ? DS.Color.success
                                : (item.delta < 0 ? DS.Color.accent : DS.Color.scorePoor)
                        )
                        .cornerRadius(3)
                    }
                }
                .chartXAxis {
                    AxisMarks { _ in
                        AxisValueLabel(orientation: .verticalReversed)
                            .font(.system(size: 8.5))
                    }
                }
                .chartYAxisLabel("Δ \(method.unitLabel) (lower = better)")
                .frame(height: 230)
            }
        }
    }

    private func sarScatterPlotCard(refScore: Float?) -> some View {
        struct ScatterPoint: Identifiable {
            let id: UUID
            let name: String
            let x: Float
            let y: Float
            let tone: Color
        }

        let points: [ScatterPoint] = analogs.compactMap { a in
            let isHit = lead.verdict(of: a) == .hit
            let color: Color = isHit ? DS.Color.success
                : (a.status == .docked ? DS.Color.accent : .secondary.opacity(0.5))
            switch scatterPreset {
            case .scoreVsMW:
                guard let s = a.bestScore, let r = refScore, let dMW = a.deltaMW else { return nil }
                return ScatterPoint(id: a.id, name: a.name, x: dMW, y: s - r, tone: color)
            case .scoreVsLogP:
                guard let s = a.bestScore, let r = refScore, let dLP = a.deltaLogP else { return nil }
                return ScatterPoint(id: a.id, name: a.name, x: dLP, y: s - r, tone: color)
            case .scoreVsRMSD:
                guard let s = a.bestScore, let rmsd = a.coreRMSD else { return nil }
                return ScatterPoint(id: a.id, name: a.name, x: rmsd, y: s, tone: color)
            case .qedVsSA:
                guard let mc = a.medChem else { return nil }
                return ScatterPoint(id: a.id, name: a.name, x: mc.saScore, y: mc.qed, tone: color)
            }
        }

        let (xTitle, yTitle): (String, String) = {
            switch scatterPreset {
            case .scoreVsMW:   return ("ΔMW (Da)", "ΔScore (\(method.unitLabel))")
            case .scoreVsLogP: return ("ΔLogP", "ΔScore (\(method.unitLabel))")
            case .scoreVsRMSD: return ("Core RMSD (Å)", "Score (\(method.unitLabel))")
            case .qedVsSA:     return ("SA Score (1=easy, 10=hard)", "QED (0–1)")
            }
        }()

        return studioCard(title: "SAR & Efficiency Landscape", icon: "chart.dots.scatter", badge: nil) {
            VStack(alignment: .leading, spacing: DS.Space.s) {
                Picker("Axes", selection: $scatterPreset) {
                    ForEach(ScatterAxisPreset.allCases) { p in Text(p.rawValue).tag(p) }
                }
                .pickerStyle(.segmented)
                .controlSize(.mini)
                .labelsHidden()

                if points.isEmpty {
                    Text("Not enough data points for \(scatterPreset.rawValue).")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                        .frame(height: 196)
                } else {
                    Chart {
                        if scatterPreset == .scoreVsMW || scatterPreset == .scoreVsLogP {
                            RuleMark(x: .value("Zero", 0.0)).foregroundStyle(.secondary.opacity(0.35))
                            RuleMark(y: .value("Zero", 0.0)).foregroundStyle(.secondary.opacity(0.35))
                            if lead.limitGrowth {
                                RuleMark(x: .value("Limit", Double(scatterPreset == .scoreVsMW ? lead.maxDeltaMW : lead.maxDeltaLogP)))
                                    .foregroundStyle(DS.Color.warning.opacity(0.7))
                                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                            }
                        } else if scatterPreset == .scoreVsRMSD {
                            RuleMark(x: .value("Conserved", 1.0))
                                .foregroundStyle(DS.Color.success.opacity(0.6))
                                .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                            if let refScore {
                                RuleMark(y: .value("Ref", Double(refScore)))
                                    .foregroundStyle(.secondary.opacity(0.6))
                                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                            }
                        }

                        ForEach(points) { pt in
                            PointMark(
                                x: .value(xTitle, Double(pt.x)),
                                y: .value(yTitle, Double(pt.y))
                            )
                            .foregroundStyle(pt.tone)
                            .symbolSize(pt.id == selectedRowID ? 90 : 42)
                        }
                    }
                    .chartXAxisLabel(xTitle)
                    .chartYAxisLabel(yTitle)
                    .frame(height: 196)
                }
            }
        }
    }

    private func strategyEffectivenessCard(refScore: Float?) -> some View {
        struct StratStat: Identifiable {
            let id: AnalogEditFamily
            let title: String
            let total: Int
            let docked: Int
            let hits: Int
            let bestDelta: Float?
        }
        let stats: [StratStat] = AnalogEditFamily.allCases.compactMap { fam in
            let subset = analogs.filter { $0.editFamily == fam }
            guard !subset.isEmpty else { return nil }
            let d = subset.filter { $0.status == .docked }
            let h = d.filter { lead.verdict(of: $0) == .hit }
            let bestD: Float? = refScore.flatMap { r in d.compactMap(\.bestScore).map { $0 - r }.min() }
            return StratStat(id: fam, title: fam.shortBadge, total: subset.count, docked: d.count, hits: h.count, bestDelta: bestD)
        }

        return studioCard(title: "Edit Strategy Effectiveness", icon: "wand.and.stars", badge: "\(stats.count) active") {
            if stats.isEmpty {
                Text("Generate analogs with the new engine to compare strategy hit rates.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .frame(height: 180)
            } else {
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    Chart(stats) { s in
                        BarMark(
                            x: .value("Strategy", s.title),
                            y: .value("Docked", s.docked)
                        )
                        .foregroundStyle(DS.Color.accent.opacity(0.35))
                        .cornerRadius(3)
                        BarMark(
                            x: .value("Strategy", s.title),
                            y: .value("Hits", s.hits)
                        )
                        .foregroundStyle(DS.Color.success)
                        .cornerRadius(3)
                    }
                    .frame(height: 120)

                    Grid(alignment: .leading, horizontalSpacing: DS.Space.m, verticalSpacing: 4) {
                        GridRow {
                            Text("STRATEGY").font(.system(size: 9, weight: .bold)).foregroundStyle(.secondary)
                            Text("GEN").font(.system(size: 9, weight: .bold)).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                            Text("DOCK").font(.system(size: 9, weight: .bold)).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                            Text("HITS").font(.system(size: 9, weight: .bold)).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                            Text("BEST Δ").font(.system(size: 9, weight: .bold)).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                        }
                        ForEach(stats) { s in
                            GridRow {
                                Text(s.title).font(DS.Font.caption.weight(.medium))
                                Text("\(s.total)").font(DS.Font.monoSmall)
                                Text("\(s.docked)").font(DS.Font.monoSmall)
                                Text("\(s.hits)").font(DS.Font.monoSmall.weight(.semibold))
                                    .foregroundStyle(s.hits > 0 ? DS.Color.success : .secondary)
                                Text(s.bestDelta.map { String(format: "%+.2f", $0) } ?? "—")
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle((s.bestDelta ?? 0) < 0 ? DS.Color.success : .secondary)
                            }
                        }
                    }
                }
            }
        }
    }

    private func scoreHistogramCard(
        docked: [(offset: Int, element: LeadOptAnalog)],
        refScore: Float?
    ) -> some View {
        let scores = docked.compactMap(\.element.bestScore).filter(\.isFinite).sorted()
        struct Bin: Identifiable { let id: Int; let label: String; let center: Float; let count: Int }
        let bins: [Bin] = {
            guard scores.count >= 2 else { return [] }
            let lo = scores.first!
            let hi = min(scores.last!, (scores[scores.count * 3 / 4]) + max(scores[scores.count * 3 / 4] - scores[scores.count / 4], 1.0) * 2.0)
            let span = max(hi - lo, 0.5)
            let count = min(14, max(5, Int(sqrt(Double(scores.count)) * 1.5)))
            let step = span / Float(count)
            var buckets = Array(repeating: 0, count: count)
            for s in scores {
                let b = min(count - 1, max(0, Int((s - lo) / step)))
                buckets[b] += 1
            }
            return (0..<count).map { i in
                let c = lo + (Float(i) + 0.5) * step
                return Bin(id: i, label: String(format: "%.1f", c), center: c, count: buckets[i])
            }
        }()

        return studioCard(title: "Docked Score Distribution", icon: "chart.bar.xaxis",
                          badge: "\(scores.count) scored") {
            if bins.isEmpty {
                Text("Dock at least 2 analogs to display score distribution.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .frame(height: 185)
            } else {
                Chart(bins) { bin in
                    BarMark(
                        x: .value("Score", bin.label),
                        y: .value("Count", bin.count)
                    )
                    .foregroundStyle(
                        refScore.map { method.ranks(bin.center, before: $0) } == true
                            ? DS.Color.success
                            : DS.Color.accent.opacity(0.7)
                    )
                    .cornerRadius(3)
                }
                .chartXAxisLabel("Score (\(method.unitLabel)) · Green beats Reference")
                .frame(height: 185)
            }
        }
    }

    private var multiRoundTrajectoryCard: some View {
        struct RoundPoint: Identifiable {
            let id = UUID()
            let round: String
            let series: String
            let score: Float
        }
        var pts: [RoundPoint] = []
        for snap in lead.optimizationHistory {
            if let r = snap.referenceScore {
                pts.append(RoundPoint(round: "R\(snap.round)", series: "Reference", score: r))
            }
            if let b = snap.bestAnalogScore {
                pts.append(RoundPoint(round: "R\(snap.round)", series: "Best Hit", score: b))
            }
        }
        if let curRef = lead.referenceScore {
            pts.append(RoundPoint(round: "R\(lead.optimizationRound)", series: "Reference", score: curRef))
        }
        if let curBest = analogs.first(where: { $0.status == .docked })?.bestScore {
            pts.append(RoundPoint(round: "R\(lead.optimizationRound)", series: "Best Hit", score: curBest))
        }

        return studioCard(title: "Multi-Round Optimization Progression", icon: "chart.line.uptrend.xyaxis",
                          badge: "\(lead.optimizationRound) rounds") {
            Chart(pts) { p in
                LineMark(
                    x: .value("Round", p.round),
                    y: .value("Score", Double(p.score))
                )
                .foregroundStyle(by: .value("Series", p.series))
                PointMark(
                    x: .value("Round", p.round),
                    y: .value("Score", Double(p.score))
                )
                .foregroundStyle(by: .value("Series", p.series))
            }
            .chartYAxisLabel(method.unitLabel)
            .frame(height: 185)
        }
    }

    // MARK: - Empty State (No Reference)

    private var noReferenceEmptyState: some View {
        let hasPoses = !viewModel.docking.dockingResults.isEmpty
        return DSEmptyState(
            "Select a Reference to Start Lead Optimization",
            systemImage: "arrow.triangle.branch",
            description: hasPoses
                ? "Start from your best docked pose (#1) to enable 3D exit-vector guidance, core-tethered docking, and ΔScore benchmarking."
                : "Dock a ligand first (or pick an active/database ligand from the Reference menu above) to design and rank medicinal chemistry analogs."
        ) {
            HStack(spacing: DS.Space.m) {
                if hasPoses {
                    Button {
                        viewModel.optimizeBestPose()
                    } label: {
                        Label("Use Best Docked Pose #1", systemImage: "target")
                    }
                    .buttonStyle(.borderedProminent)
                } else if let lig = viewModel.molecules.ligand {
                    Button {
                        _ = viewModel.selectReferenceForOptimization(result: nil, ligand: lig)
                    } label: {
                        Label("Use Active Ligand (\(lig.name))", systemImage: "hexagon")
                    }
                    .buttonStyle(.borderedProminent)
                }

                Button {
                    (hasPoses ? SidebarTab.results : SidebarTab.dock).request(in: viewModel)
                } label: {
                    Label(hasPoses ? "Go to Results" : "Go to Docking",
                          systemImage: hasPoses ? SidebarTab.results.icon : SidebarTab.dock.icon)
                }
                .buttonStyle(.bordered)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Helpers & UI Primitives

    private func syncInitialTabAndSelection() {
        if analogs.isEmpty {
            activeTab = .options
            selectedRowID = nil
        } else {
            activeTab = .analogs
            if let idx = lead.selectedAnalogIndex, analogs.indices.contains(idx) {
                selectedRowID = analogs[idx].id
            } else {
                selectedRowID = analogs.first?.id
                viewModel.leadOpt.selectedAnalogIndex = 0
            }
        }
    }

    private func studioCard<Content: View>(
        title: String,
        icon: String,
        badge: String?,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack(spacing: DS.Space.s) {
                Image(systemName: icon)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(DS.Color.accent)
                Text(title)
                    .font(DS.Font.sectionTitle)
                Spacer()
                if let badge {
                    Text(badge)
                        .font(.system(size: 9.5, weight: .bold).monospacedDigit())
                        .foregroundStyle(DS.Color.accent)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(DS.Color.accentSoft))
                }
            }
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).fill(DS.Color.cardFill))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).strokeBorder(DS.Color.hairline, lineWidth: 0.75))
    }

    private func compactSliderRow(
        _ label: String,
        value: Binding<Float>,
        range: ClosedRange<Float>,
        step: Float,
        format: (Float) -> String
    ) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(format(value.wrappedValue))
                    .font(DS.Font.monoSmall.weight(.semibold))
                    .monospacedDigit()
            }
            Slider(value: snappedSliderBinding(value, range: range, step: step), in: range)
                .controlSize(.small)
        }
    }

    private func bipolarDirectionSlider(
        _ label: String,
        value: Binding<Float>,
        low: String,
        high: String
    ) -> some View {
        let isNeutral = abs(value.wrappedValue) < 0.05
        let pct = Int((abs(value.wrappedValue) * 100).rounded())
        let desc = isNeutral ? "Neutral" : "+\(pct)% \((value.wrappedValue > 0 ? high : low).lowercased())"
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label).font(DS.Font.secondary.weight(.medium))
                Spacer()
                Text(desc)
                    .font(DS.Font.caption.weight(.semibold))
                    .foregroundStyle(isNeutral ? AnyShapeStyle(.tertiary) : AnyShapeStyle(DS.Color.accent))
            }
            Slider(value: snappedSliderBinding(value, range: -1...1, step: 0.1), in: -1...1)
                .controlSize(.small)
            HStack {
                Text(low)
                Spacer()
                Text(high)
            }
            .font(.system(size: 9.5))
            .foregroundStyle(.secondary)
        }
    }
}

// MARK: - Compact Inline Property Radar Chart

private struct MiniPropertyRadarChart: View {
    let ref: LigandDescriptors
    let ana: LigandDescriptors

    var body: some View {
        let axes: [(label: String, ref: Float, ana: Float)] = [
            ("MW", min(ref.molecularWeight / 600, 1), min(ana.molecularWeight / 600, 1)),
            ("LogP", min(max(ref.logP, 0) / 6, 1), min(max(ana.logP, 0) / 6, 1)),
            ("TPSA", min(ref.tpsa / 200, 1), min(ana.tpsa / 200, 1)),
            ("HBD", min(Float(ref.hbd) / 6, 1), min(Float(ana.hbd) / 6, 1)),
            ("HBA", min(Float(ref.hba) / 12, 1), min(Float(ana.hba) / 12, 1)),
            ("RotB", min(Float(ref.rotatableBonds) / 15, 1), min(Float(ana.rotatableBonds) / 15, 1)),
        ]
        Canvas { context, size in
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            let radius = min(size.width, size.height) / 2 - 22
            let n = axes.count
            let guide = Color.secondary.opacity(0.22)

            func pt(_ i: Int, _ r: CGFloat) -> CGPoint {
                let angle = CGFloat(i) / CGFloat(n) * 2 * .pi - .pi / 2
                return CGPoint(x: center.x + cos(angle) * r, y: center.y + sin(angle) * r)
            }

            for ring in 1...3 {
                let r = radius * CGFloat(ring) / 3
                var path = Path()
                for i in 0..<n {
                    if i == 0 { path.move(to: pt(i, r)) } else { path.addLine(to: pt(i, r)) }
                }
                path.closeSubpath()
                context.stroke(path, with: .color(guide), lineWidth: 0.5)
            }

            for i in 0..<n {
                var spoke = Path()
                spoke.move(to: center)
                spoke.addLine(to: pt(i, radius))
                context.stroke(spoke, with: .color(guide), lineWidth: 0.5)
                context.draw(
                    Text(axes[i].label).font(.system(size: 9)).foregroundStyle(.secondary),
                    at: pt(i, radius + 12)
                )
            }

            func polygon(_ values: [Float], color: Color) {
                var path = Path()
                for (i, val) in values.enumerated() {
                    let p = pt(i, radius * CGFloat(min(max(val, 0), 1)))
                    if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
                }
                path.closeSubpath()
                context.fill(path, with: .color(color.opacity(0.16)))
                context.stroke(path, with: .color(color), lineWidth: 1.5)
            }

            polygon(axes.map(\.ref), color: Color.secondary)
            polygon(axes.map(\.ana), color: DS.Color.accent)
        }
    }
}

// MARK: - Edit Family Short Badge

extension AnalogEditFamily {
    var shortBadge: String {
        switch self {
        case .scan:           "Scan"
        case .swap:           "Swap"
        case .bioisostere:    "Bioiso"
        case .fluorineScan:   "F/Me"
        case .escapeFlatness: "3D"
        case .ringClosure:    "Ring"
        }
    }
}
