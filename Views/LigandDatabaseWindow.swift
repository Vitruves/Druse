// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import AppKit
import UniformTypeIdentifiers

// MARK: - Workbench Enums & Filter State

enum LigandViewMode: String, CaseIterable, Sendable {
    case table
    case gallery
}

enum LigandSearchMode: String, CaseIterable, Sendable {
    case text
    case smarts
}

enum LigandVisualStageMode: String, CaseIterable, Sendable {
    case twoD = "2D"
    case threeD = "3D"
    case both = "Both"
}

enum LigandCollection: Hashable, Sendable {
    // LIBRARY
    case all
    case ready
    case needsPrep
    case failed
    // DOCKING
    case activeLigand
    case batchQueue
    case dockedHits
    case leadAnalogs
    // SMART FILTERS
    case lipinskiPass
    case veberPass
    case leadLike
    case hasAffinity
    case enumerated
    // SERIES / TAGS
    case tag(String)

    var title: String {
        switch self {
        case .all:          "All Compounds"
        case .ready:        "Ready to Dock"
        case .needsPrep:    "Needs Preparation"
        case .failed:       "Failed"
        case .activeLigand: "Active Ligand"
        case .batchQueue:   "Batch Queue"
        case .dockedHits:   "Docked Hits"
        case .leadAnalogs:  "Lead Opt Analogs"
        case .lipinskiPass: "Lipinski Ro5 Pass"
        case .veberPass:    "Veber Oral Pass"
        case .leadLike:     "Lead-like"
        case .hasAffinity:  "Has Exp. pKi"
        case .enumerated:   "Enumerated Ensembles"
        case .tag(let t):   t
        }
    }

    var icon: String {
        switch self {
        case .all:          "square.grid.2x2"
        case .ready:        "checkmark.circle"
        case .needsPrep:    "circle.dashed"
        case .failed:       "exclamationmark.triangle"
        case .activeLigand: "scope"
        case .batchQueue:   "square.stack.3d.up"
        case .dockedHits:   "star.circle"
        case .leadAnalogs:  "arrow.triangle.branch"
        case .lipinskiPass: "checkmark.shield"
        case .veberPass:    "pills"
        case .leadLike:     "sparkles"
        case .hasAffinity:  "chart.xyaxis.line"
        case .enumerated:   "arrow.triangle.branch"
        case .tag:          "tag"
        }
    }

    var tint: Color? {
        switch self {
        case .ready:        DS.Color.success
        case .failed:       DS.Color.danger
        case .activeLigand: DS.Color.ligand
        case .batchQueue:   DS.Color.accent
        case .dockedHits:   DS.Color.warning
        case .tag:          DS.Color.pocket
        default:            nil
        }
    }
}

struct LigandNumericFilter: Equatable, Sendable {
    var maxMW: Double? = nil
    var maxLogP: Double? = nil
    var maxTPSA: Double? = nil
    var minPKi: Double? = nil

    var isActive: Bool {
        maxMW != nil || maxLogP != nil || maxTPSA != nil || minPKi != nil
    }

    mutating func reset() {
        maxMW = nil
        maxLogP = nil
        maxTPSA = nil
        minPKi = nil
    }

    func matches(_ entry: LigandEntry) -> Bool {
        if let maxMW {
            guard let d = entry.descriptors, Double(d.molecularWeight) <= maxMW else { return false }
        }
        if let maxLogP {
            guard let d = entry.descriptors, Double(d.logP) <= maxLogP else { return false }
        }
        if let maxTPSA {
            guard let d = entry.descriptors, Double(d.tpsa) <= maxTPSA else { return false }
        }
        if let minPKi {
            guard let pk = entry.effectivePKi, Double(pk) >= minPKi else { return false }
        }
        return true
    }
}

// MARK: - Ligand Database Manager Window ("Ligands Workbench")

struct LigandDatabaseWindow: View {
    @Environment(AppViewModel.self) var viewModel
    @Environment(\.openWindow) private var openWindow
    @State private var redockError: String?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    // Table / Gallery selection (native click / ⇧-click / ⌘-click / ⌘A)
    @State var selectedIDs: Set<UUID> = []
    @State var lastSelectedID: UUID? = nil

    // 3-Column Workbench visibility & widths
    @AppStorage("ligandWindow.showSidebar") var showSidebar: Bool = true
    @AppStorage("ligandWindow.showInspector") var showInspector: Bool = true
    @AppStorage("ligandWindow.sidebarWidth") var sidebarWidth: Double = 205
    @AppStorage("ligandWindow.inspectorWidth") var inspectorWidth: Double = 360

    // Dual view mode & gallery sizing
    @AppStorage("ligandWindow.viewMode") var viewModeRaw: String = LigandViewMode.table.rawValue
    @AppStorage("ligandWindow.galleryTileWidth") var galleryTileWidth: Double = 210
    @AppStorage("ligandWindow.visualStageMode") var visualStageModeRaw: String = LigandVisualStageMode.twoD.rawValue

    // Sidebar collection + Search + Filters
    @State var activeCollection: LigandCollection = .all
    @State var searchText: String = ""
    @State var searchMode: LigandSearchMode = .text
    @State var smartsMatchIDs: Set<UUID>? = nil
    @State var isMatchingSMARTS: Bool = false
    @State var lipinskiFilter: Bool = false
    @State var showOnlyPrepared: Bool = false
    @State var numericFilter = LigandNumericFilter()

    // Popovers
    @State var showFilterPopover: Bool = false
    @State var showPreparePopover: Bool = false
    @State var showNewTagPopover: Bool = false
    @State var newTagInput: String = ""
    @State var renamingTag: String? = nil
    @State var renamingTagText: String = ""
    @State var dropTargetTag: String? = nil
    @State var quickLookEntryID: UUID? = nil

    /// Parent compounds whose enumerated forms are folded away in the table.
    @State var collapsedParents: Set<UUID> = []

    /// Sort columns, most significant first. Empty keeps library order.
    @State var sortOrder: [TableSort<LigandEntry>] = []
    /// Column order, widths and visibility (header right-click menu), persisted.
    @State var columnCustomization: TableColumnCustomization<LigandEntry> = TableColumnStore.load(Self.columnStoreKey)
    private static let columnStoreKey = "ui.ligandTable.columns"

    // Inline SMILES entry + live validation
    @State var showSMILESEntry: Bool = false
    @State var smilesInput: String = ""
    @State var nameInput: String = ""
    @State var quickAddCheck: LigandDescriptors?? = nil

    // Draw structure
    @State var showChemDrawer: Bool = false
    @State var editingEntryID: UUID? = nil

    // Scaffold-based analog generator
    @State var showScaffoldAnalogSheet: Bool = false

    // Destructive confirmation
    @State var showClearAllConfirmation: Bool = false

    // Inline rename
    @State var renamingEntryID: UUID? = nil
    @State var renamingText: String = ""

    // Import mapping sheet + drag-and-drop overlay
    @State var importFailure: String?
    @State var importPreview: ImportPreview?
    @State var showImportMapping: Bool = false
    @State var isFileDragTargeted: Bool = false

    // Enumeration sheet
    @State var showEnumerationSheet: Bool = false
    @State var enumerationSheetEntries: [LigandEntry] = []

    // Conformer selection index for the inspector's 3D viewport
    @State var selectedConformerIndex: Int = 0

    struct ConformerEntry: Identifiable {
        let id: Int
        let molecule: MoleculeData
        let energy: Double
    }

    private static let sidebarRange: ClosedRange<CGFloat> = 180...280
    private static let inspectorRange: ClosedRange<CGFloat> = 300...480

    private static func clamped(_ width: Double, to range: ClosedRange<CGFloat>) -> CGFloat {
        min(max(CGFloat(width), range.lowerBound), range.upperBound)
    }

    var viewMode: LigandViewMode {
        get { LigandViewMode(rawValue: viewModeRaw) ?? .table }
        nonmutating set { viewModeRaw = newValue.rawValue }
    }

    var visualStageMode: LigandVisualStageMode {
        get { LigandVisualStageMode(rawValue: visualStageModeRaw) ?? .twoD }
        nonmutating set { visualStageModeRaw = newValue.rawValue }
    }

    var db: LigandDatabase { viewModel.ligandDB }

    // Preparation state lives in the shared service (also driven by the console).
    var prep: LigandPreparationService { db.preparation }
    var isProcessing: Bool { prep.isRunning }
    /// A cancellable multi-ligand run (dominant or enumerate) rather than a single basic prepare.
    var isBatchProcessing: Bool { prep.isRunning && prep.runningMode != .basic }
    var batchProgress: (current: Int, total: Int) { prep.progress }
    var processingMessage: String { prep.message }

    /// Live computed lookup from `db.entries` so deselecting clears the inspector
    /// and preparation immediately updates conformers, descriptors, and pKa sites.
    var inspectedEntry: LigandEntry? {
        guard selectedIDs.count == 1, let id = selectedIDs.first else { return nil }
        return db.entries.first(where: { $0.id == id })
    }

    var inspectedConformers: [ConformerEntry] {
        guard let entry = inspectedEntry else { return [] }
        return entry.conformers.map { c in
            ConformerEntry(
                id: c.id,
                molecule: MoleculeData(name: entry.name, title: entry.smiles, atoms: c.atoms, bonds: c.bonds),
                energy: c.energy
            )
        }
    }

    var batchQueueIDs: Set<UUID> {
        Set(viewModel.docking.batchQueue.map(\.id))
    }

    var isFiltered: Bool {
        activeCollection != .all || !searchText.isEmpty || lipinskiFilter || showOnlyPrepared || numericFilter.isActive
    }

    var hasToolbarFilterActive: Bool {
        lipinskiFilter || showOnlyPrepared || numericFilter.isActive
    }

    var selectedEntries: [LigandEntry] {
        db.entries.filter { selectedIDs.contains($0.id) }
    }

    /// Entries matching the given sidebar collection.
    func entries(in collection: LigandCollection) -> [LigandEntry] {
        switch collection {
        case .all:
            return db.entries
        case .ready:
            return db.entries.filter(\.isPrepared)
        case .needsPrep:
            return db.entries.filter { !$0.isPrepared && $0.preparationError == nil }
        case .failed:
            return db.entries.filter { $0.preparationError != nil }
        case .activeLigand:
            guard let id = viewModel.activeLigandEntryID else { return [] }
            return db.entries.filter { $0.id == id }
        case .batchQueue:
            let ids = batchQueueIDs
            return db.entries.filter { ids.contains($0.id) }
        case .leadAnalogs:
            return viewModel.leadOpt.redockEntries(in: db.entries)
        case .dockedHits:
            let best = viewModel.bestDockingResultByLigand
            return db.entries.filter { best[$0.id] != nil }
        case .lipinskiPass:
            return db.entries.filter { $0.descriptors?.lipinski == true }
        case .veberPass:
            return db.entries.filter { $0.descriptors?.veber == true }
        case .leadLike:
            return db.entries.filter {
                guard let d = $0.descriptors else { return false }
                return d.molecularWeight >= 200 && d.molecularWeight <= 350 && d.logP <= 3.0
            }
        case .hasAffinity:
            return db.entries.filter { $0.effectivePKi != nil }
        case .enumerated:
            return db.entries.filter { $0.isEnumerated || db.hasEnumeratedChildren($0) }
        case .tag(let tag):
            return db.entries.filter { $0.tags.contains { $0.caseInsensitiveCompare(tag) == .orderedSame } }
        }
    }

    /// Filtered entries (sidebar collection + search/SMARTS + Lipinski/prepared + numeric ranges), in sort order.
    var filteredEntries: [LigandEntry] {
        var entries = self.entries(in: activeCollection)

        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !query.isEmpty {
            switch searchMode {
            case .text:
                entries = entries.filter {
                    $0.name.localizedCaseInsensitiveContains(query) ||
                    $0.originalSMILES.localizedCaseInsensitiveContains(query) ||
                    ($0.preparedSMILES?.localizedCaseInsensitiveContains(query) ?? false) ||
                    $0.tags.contains { $0.localizedCaseInsensitiveContains(query) }
                }
            case .smarts:
                if let matched = smartsMatchIDs {
                    entries = entries.filter { matched.contains($0.id) }
                }
            }
        }

        if lipinskiFilter {
            entries = entries.filter { $0.descriptors?.lipinski == true }
        }
        if showOnlyPrepared {
            entries = entries.filter { $0.isPrepared }
        }
        if numericFilter.isActive {
            entries = entries.filter { numericFilter.matches($0) }
        }

        guard !sortOrder.isEmpty else { return entries }
        // Rebuild each comparator from the current data: a stored comparator
        // captured the docking results of the moment its header was clicked.
        let comparators = sortOrder.map { sorter($0.id, order: $0.order) }
        return entries.sorted(using: comparators)
    }

    private var windowSubtitle: String {
        let total = db.count
        let ready = db.entries.filter(\.isPrepared).count
        let ph = String(format: "%.1f", prep.settings.pH)
        if total == 0 {
            return "Empty library · pH \(ph)"
        }
        return "\(total) compound\(total == 1 ? "" : "s") · \(ready) ready · pH \(ph)"
    }

    var body: some View {
        HStack(spacing: 0) {
            if showSidebar {
                librarySidebar
                    .frame(width: Self.clamped(sidebarWidth, to: Self.sidebarRange))
                    .background(.ultraThinMaterial)
                    .overlay(alignment: .trailing) {
                        PaneResizeHandle(width: $sidebarWidth, range: Self.sidebarRange, edge: .trailing)
                    }
                    .transition(.move(edge: .leading))
                Divider()
            }

            mainContent
                .safeAreaInset(edge: .top, spacing: 0) {
                    VStack(spacing: 0) {
                        if activeCollection == .leadAnalogs { redockBar }
                        smilesEntryBar
                        activeFiltersBar
                    }
                }
                .safeAreaInset(edge: .bottom, spacing: 0) { statusBar }
                .frame(maxWidth: .infinity)
                .layoutPriority(1)

            if showInspector {
                Divider()
                inspectorPane
                    .frame(width: Self.clamped(inspectorWidth, to: Self.inspectorRange))
                    .background(.ultraThinMaterial)
                    .overlay(alignment: .leading) {
                        PaneResizeHandle(width: $inspectorWidth, range: Self.inspectorRange, edge: .leading)
                    }
                    .transition(.move(edge: .trailing))
            }
        }
        .clipped()
        .animation(DS.Motion.respecting(reduceMotion), value: showSidebar)
        .animation(DS.Motion.respecting(reduceMotion), value: showInspector)
        .navigationSubtitle(windowSubtitle)
        .toolbar { windowToolbar }
        .searchable(
            text: $searchText,
            placement: .toolbar,
            prompt: searchMode == .smarts ? "SMARTS substructure (e.g. c1ccccc1)" : "Filter by name, SMILES or tag"
        )
        .frame(minWidth: 1080, minHeight: 680)
        // Keyboard shortcuts: ⌘1 Table, ⌘2 Gallery, ⌘N Quick-Add SMILES
        .background {
            Group {
                Button("") { viewModeRaw = LigandViewMode.table.rawValue }
                    .keyboardShortcut("1", modifiers: .command)
                Button("") { viewModeRaw = LigandViewMode.gallery.rawValue }
                    .keyboardShortcut("2", modifiers: .command)
                Button("") { showSMILESEntry = true }
                    .keyboardShortcut("n", modifiers: .command)
            }
            .frame(width: 0, height: 0)
            .opacity(0)
            .accessibilityHidden(true)
        }
        .onKeyPress(.space) {
            guard renamingEntryID == nil, !showSMILESEntry,
                  let entry = inspectedEntry else { return .ignored }
            quickLookEntryID = (quickLookEntryID == entry.id) ? nil : entry.id
            return .handled
        }
        .onDeleteCommand {
            if !selectedIDs.isEmpty { deleteSelected() }
        }
        .onDrop(of: [.fileURL], isTargeted: $isFileDragTargeted) { providers in
            guard let provider = providers.first else { return false }
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                guard let url else { return }
                Task { @MainActor in
                    handleDroppedLigandFile(url: url)
                }
            }
            return true
        }
        .overlay {
            if isFileDragTargeted { fileDropOverlay }
        }
        .task(id: smartsTaskKey) {
            await evaluateSMARTSFilter()
        }
        .confirmationDialog(
            "Remove all \(db.count) compounds from the library?",
            isPresented: $showClearAllConfirmation
        ) {
            Button("Clear All", role: .destructive) {
                db.removeAll()
                selectedIDs.removeAll()
                activeCollection = .all
            }
        } message: {
            Text("This cannot be undone. Save the database first if you want to keep a copy.")
        }
        .alert("Import failed", isPresented: Binding(get: { importFailure != nil }, set: { if !$0 { importFailure = nil } })) {
            Button("OK") { importFailure = nil }
        } message: { Text(importFailure ?? "") }
        .sheet(isPresented: $showImportMapping) {
            ImportMappingSheet(preview: $importPreview) { finalPreview in
                performMappedImport(finalPreview)
            }
        }
        .sheet(isPresented: $showEnumerationSheet) {
            let settings = Bindable(prep).settings
            EnumerationSheet(
                ph: settings.pH,
                pkaMethod: settings.pkaMethod,
                pkaThreshold: settings.pkaThreshold,
                numConformers: settings.conformersPerForm,
                maxTautomers: settings.maxTautomers,
                maxProtomers: settings.maxProtomers,
                energyCutoff: settings.energyCutoff,
                minPopulation: settings.minPopulationPercent,
                entryCount: enumerationSheetEntries.count,
                isProcessing: isProcessing,
                progressMessage: processingMessage,
                progressCurrent: batchProgress.current,
                progressTotal: batchProgress.total,
                onRun: {
                    runEnumerate(entries: enumerationSheetEntries)
                },
                onCancelRun: {
                    cancelPopulateAndPrepare()
                }
            )
        }
        .sheet(isPresented: $showScaffoldAnalogSheet) {
            ScaffoldAnalogSheet()
                .environment(viewModel)
        }
        .sheet(isPresented: $showChemDrawer) {
            let editEntry = editingEntryID.flatMap { id in db.entries.first { $0.id == id } }
            ChemDrawerSheet(
                title: editEntry.map { "Edit Structure — \($0.name)" } ?? "Draw Molecule",
                initialSmiles: editEntry?.smiles ?? "",
                mode: .molecule
            ) { smiles, _ in
                guard !smiles.isEmpty else { return }
                if let id = editingEntryID,
                   let idx = db.entries.firstIndex(where: { $0.id == id }) {
                    db.entries[idx].originalSMILES = smiles
                    db.entries[idx].preparedSMILES = nil
                    db.entries[idx].isPrepared = false
                    db.entries[idx].atoms = []
                    db.entries[idx].bonds = []
                    db.entries[idx].conformers = []
                    db.entries[idx].conformerCount = 0
                    db.entries[idx].descriptors = nil
                    db.entries[idx].predictedPKaSites = []
                    prepareSingleEntry(db.entries[idx])
                } else {
                    let name = "Drawn_\(db.count + 1)"
                    addAndPrepare(smiles: smiles, name: name)
                }
                editingEntryID = nil
            }
        }
        .onAppear {
            if selectedIDs.isEmpty, let first = filteredEntries.first {
                selectedIDs = [first.id]
            }
        }
        .onChange(of: viewModel.leadOpt.requestAnalogSelection, initial: true) { _, requested in
            guard requested else { return }
            viewModel.leadOpt.requestAnalogSelection = false
            clearAllFilters()
            activeCollection = .leadAnalogs
            selectedIDs = Set(entries(in: .leadAnalogs).map(\.id))
            redockError = nil
        }
        .onChange(of: columnCustomization) { _, newValue in
            TableColumnStore.save(newValue, key: Self.columnStoreKey)
        }
        .onChange(of: selectedIDs) { _, _ in
            selectedConformerIndex = 0
            if let ql = quickLookEntryID, !selectedIDs.contains(ql) {
                quickLookEntryID = nil
            }
        }
        .onChange(of: inspectedConformers.count) { _, newCount in
            if selectedConformerIndex >= newCount {
                selectedConformerIndex = 0
            }
        }
    }

    // MARK: - SMARTS Substructure Matching (debounced off MainActor)

    private var smartsTaskKey: String {
        "\(searchMode.rawValue)|\(searchText)|\(db.entries.count)"
    }

    private func evaluateSMARTSFilter() async {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard searchMode == .smarts, !query.isEmpty else {
            smartsMatchIDs = nil
            isMatchingSMARTS = false
            return
        }

        isMatchingSMARTS = true
        try? await Task.sleep(for: .milliseconds(220))
        guard !Task.isCancelled else { return }

        let snapshot: [(id: UUID, smiles: String)] = db.entries.map { ($0.id, $0.smiles) }
        let matched = await Task.detached(priority: .userInitiated) { () -> Set<UUID> in
            var hits = Set<UUID>()
            for item in snapshot {
                if Task.isCancelled { break }
                guard !item.smiles.isEmpty else { continue }
                if RDKitBridge.containsSubstructure(smiles: item.smiles, smarts: query) {
                    hits.insert(item.id)
                }
            }
            return hits
        }.value

        guard !Task.isCancelled else { return }
        smartsMatchIDs = matched
        isMatchingSMARTS = false
    }

    // MARK: - Main Content (Table ↔ 2D Gallery)

    @ViewBuilder
    private var mainContent: some View {
        if db.entries.isEmpty {
            emptyState
        } else if viewMode == .gallery {
            ligandGallery
        } else {
            ligandTable
        }
    }

    private var redockBar: some View {
        let lead = viewModel.leadOpt
        let selected = filteredEntries.filter { selectedIDs.contains($0.id) }
        return VStack(alignment: .leading, spacing: DS.Space.xs) {
            HStack(spacing: DS.Space.m) {
                VStack(alignment: .leading, spacing: DS.Space.xxs) {
                    Text("Lead Opt · \(lead.referenceName)")
                        .font(DS.Font.sectionTitle)
                    if let score = lead.referenceScore {
                        let label = lead.referenceIsTopPose ? "Best pose #1" : "Reference"
                        Text("\(label) · \(lead.scoringMethod.shortLabel) \(TableFormat.score(score)) \(lead.scoringMethod.unitLabel)")
                            .font(DS.Font.secondary)
                    }
                }
                Spacer()
                Button("Redock Selected (\(selected.count))") {
                    guard viewModel.dockAnalogs(selectedEntries: selected) != nil else {
                        redockError = viewModel.workspace.statusMessage
                        return
                    }
                    redockError = nil
                    SidebarTab.leadOptimization.request(in: viewModel)
                    openWindow(id: "main")
                }
                .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))
                .disabled(selected.isEmpty || lead.isDocking || lead.isGenerating || isProcessing)
            }
            Text(redockError ?? "Only selected visible analogs will be docked. Unprepared compounds get a 3D conformer automatically.")
                .font(DS.Font.secondary)
                .foregroundStyle(redockError == nil ? Color.secondary : DS.Color.warning)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(DS.Space.m)
        .background(DS.Color.accentSoft)
    }

    // MARK: - Left Library Sidebar

    private var librarySidebar: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                sidebarSection("Library") {
                    sidebarRow(.all)
                    sidebarRow(.ready)
                    sidebarRow(.needsPrep)
                    sidebarRow(.failed, hideWhenEmpty: true)
                }

                sidebarSection("Docking") {
                    sidebarRow(.activeLigand)
                    sidebarRow(.batchQueue)
                    sidebarRow(.dockedHits)
                    sidebarRow(.leadAnalogs, hideWhenEmpty: true)
                }

                sidebarSection("Smart Filters") {
                    sidebarRow(.lipinskiPass)
                    sidebarRow(.veberPass)
                    sidebarRow(.leadLike)
                    sidebarRow(.hasAffinity)
                    sidebarRow(.enumerated)
                }

                seriesTagsSection
            }
            .padding(.horizontal, DS.Space.s)
            .padding(.vertical, DS.Space.m)
        }
        .scrollIndicators(.automatic)
        .scrollEdgeEffectStyle(.soft, for: .top)
    }

    private func sidebarSection<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.xxs) {
            Text(title)
                .font(DS.Font.eyebrow)
                .textCase(.uppercase)
                .tracking(0.6)
                .foregroundStyle(.tertiary)
                .padding(.horizontal, DS.Space.s)
                .padding(.bottom, DS.Space.xxs)
            content()
        }
    }

    @ViewBuilder
    private func sidebarRow(_ collection: LigandCollection, hideWhenEmpty: Bool = false) -> some View {
        let count = entries(in: collection).count
        if !hideWhenEmpty || count > 0 || activeCollection == collection {
            let isSelected = activeCollection == collection
            Button {
                activeCollection = collection
            } label: {
                HStack(spacing: DS.Space.s) {
                    Image(systemName: collection.icon)
                        .font(DS.Font.secondary.weight(.medium))
                        .foregroundStyle(isSelected ? DS.Color.accent : (collection.tint ?? .secondary))
                        .frame(width: 16)
                    Text(collection.title)
                        .font(DS.Font.label.weight(isSelected ? .semibold : .regular))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer(minLength: DS.Space.xs)
                    if count > 0 {
                        Text("\(count)")
                            .font(DS.Font.caption.weight(.medium))
                            .monospacedDigit()
                            .foregroundStyle(isSelected ? AnyShapeStyle(DS.Color.accent) : AnyShapeStyle(.tertiary))
                    }
                }
                .padding(.horizontal, DS.Space.s)
                .frame(height: DS.Size.rowHeight + 4)
                .background(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .fill(isSelected ? DS.Color.accentSoft : Color.clear)
                )
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(isSelected ? .isSelected : [])
        }
    }

    private var seriesTagsSection: some View {
        VStack(alignment: .leading, spacing: DS.Space.xxs) {
            HStack(spacing: DS.Space.xs) {
                Text("Series / Tags")
                    .font(DS.Font.eyebrow)
                    .textCase(.uppercase)
                    .tracking(0.6)
                    .foregroundStyle(.tertiary)
                Spacer()
                Button {
                    newTagInput = ""
                    showNewTagPopover = true
                } label: {
                    Image(systemName: "plus")
                        .font(DS.Font.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 18, height: 18)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(selectedIDs.isEmpty
                      ? "Select compounds first to create a series tag"
                      : "Create a tag and apply it to \(selectedIDs.count) selected compound\(selectedIDs.count == 1 ? "" : "s")")
                .popover(isPresented: $showNewTagPopover, arrowEdge: .trailing) {
                    newTagPopoverContent
                }
            }
            .padding(.horizontal, DS.Space.s)
            .padding(.bottom, DS.Space.xxs)

            let tags = db.allTags
            if tags.isEmpty {
                Text("No tags yet — select compounds and click + or tag in the inspector.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, DS.Space.s)
                    .padding(.vertical, DS.Space.xs)
            } else {
                ForEach(tags, id: \.self) { tag in
                    tagSidebarRow(tag)
                }
            }
        }
    }

    private var newTagPopoverContent: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            Text("Add Series Tag")
                .font(DS.Font.sectionTitle)
            TextField("e.g. Series A, Amidines", text: $newTagInput)
                .textFieldStyle(.roundedBorder)
                .controlSize(.small)
                .onSubmit { commitNewTag() }
            if selectedIDs.isEmpty {
                Text("Select one or more compounds to tag them.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            } else {
                Text("Will tag \(selectedIDs.count) selected compound\(selectedIDs.count == 1 ? "" : "s").")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }
            HStack {
                Spacer()
                Button("Cancel") { showNewTagPopover = false }
                    .controlSize(.small)
                Button("Add Tag") { commitNewTag() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(newTagInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || selectedIDs.isEmpty)
            }
        }
        .padding(DS.Space.l)
        .frame(width: 220)
    }

    private func commitNewTag() {
        let clean = newTagInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, !selectedIDs.isEmpty else { return }
        db.addTag(clean, to: selectedIDs)
        newTagInput = ""
        showNewTagPopover = false
    }

    private func tagSidebarRow(_ tag: String) -> some View {
        let collection = LigandCollection.tag(tag)
        let count = entries(in: collection).count
        let isSelected = activeCollection == collection
        let isDropTarget = dropTargetTag == tag

        return Group {
            if renamingTag == tag {
                HStack(spacing: DS.Space.xs) {
                    Image(systemName: "tag")
                        .font(DS.Font.secondary)
                        .foregroundStyle(DS.Color.pocket)
                        .frame(width: 16)
                    TextField("Tag name", text: $renamingTagText)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .onSubmit {
                            let clean = renamingTagText.trimmingCharacters(in: .whitespacesAndNewlines)
                            if !clean.isEmpty && clean != tag {
                                db.renameTag(from: tag, to: clean)
                                if activeCollection == .tag(tag) {
                                    activeCollection = .tag(clean)
                                }
                            }
                            renamingTag = nil
                        }
                        .onExitCommand { renamingTag = nil }
                }
                .padding(.horizontal, DS.Space.s)
                .frame(height: DS.Size.rowHeight + 4)
            } else {
                Button {
                    activeCollection = collection
                } label: {
                    HStack(spacing: DS.Space.s) {
                        Image(systemName: "tag.fill")
                            .font(DS.Font.caption)
                            .foregroundStyle(isSelected ? DS.Color.accent : DS.Color.pocket)
                            .frame(width: 16)
                        Text(tag)
                            .font(DS.Font.label.weight(isSelected ? .semibold : .regular))
                            .lineLimit(1)
                            .truncationMode(.tail)
                        Spacer(minLength: DS.Space.xs)
                        Text("\(count)")
                            .font(DS.Font.caption.weight(.medium))
                            .monospacedDigit()
                            .foregroundStyle(isSelected ? AnyShapeStyle(DS.Color.accent) : AnyShapeStyle(.tertiary))
                    }
                    .padding(.horizontal, DS.Space.s)
                    .frame(height: DS.Size.rowHeight + 4)
                    .background(
                        RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                            .fill(isDropTarget ? DS.Color.accentSoft : isSelected ? DS.Color.accentSoft : Color.clear)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                            .strokeBorder(isDropTarget ? DS.Color.accent : Color.clear, lineWidth: 1.5)
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .contextMenu {
                    if !selectedIDs.isEmpty {
                        Button("Apply “\(tag)” to Selected (\(selectedIDs.count))") {
                            db.addTag(tag, to: selectedIDs)
                        }
                        Button("Remove “\(tag)” from Selected") {
                            db.removeTag(tag, from: selectedIDs)
                        }
                        Divider()
                    }
                    Button("Rename Tag…") {
                        renamingTag = tag
                        renamingTagText = tag
                    }
                    Button("Delete Tag from All Compounds", role: .destructive) {
                        let allIDs = Set(db.entries.map(\.id))
                        db.removeTag(tag, from: allIDs)
                        if activeCollection == .tag(tag) {
                            activeCollection = .all
                        }
                    }
                }
                .dropDestination(for: String.self) { items, _ in
                    let droppedIDs = Set(items.flatMap { payload in
                        payload.components(separatedBy: .newlines)
                            .compactMap { UUID(uuidString: $0.trimmingCharacters(in: .whitespacesAndNewlines)) }
                    })
                    guard !droppedIDs.isEmpty else { return false }
                    db.addTag(tag, to: droppedIDs)
                    return true
                } isTargeted: { targeted in
                    dropTargetTag = targeted ? tag : (dropTargetTag == tag ? nil : dropTargetTag)
                }
            }
        }
    }

    // MARK: - Toolbar

    private var enumerableSelection: [LigandEntry] {
        selectedEntries.filter { !$0.isEnumerated }
    }

    private var preparableSelection: [LigandEntry] {
        selectedEntries.filter { !$0.isEnumerated && !$0.smiles.isEmpty }
    }

    private var unpreparedLibraryEntries: [LigandEntry] {
        db.entries.filter { !$0.isPrepared && !$0.isEnumerated && !$0.smiles.isEmpty }
    }

    private var preparedSelectionCount: Int {
        selectedEntries.filter { $0.hasPreparedStructure && !db.hasEnumeratedChildren($0) }.count
    }

    @ToolbarContentBuilder
    private var windowToolbar: some ToolbarContent {
        ToolbarItemGroup(placement: .navigation) {
            Toggle(isOn: $showSidebar) {
                Label("Sidebar", systemImage: "sidebar.leading")
            }
            .help(showSidebar ? "Hide Library Sidebar" : "Show Library Sidebar")

            Menu {
                addMenuItems
            } label: {
                Label("Add", systemImage: "plus")
            }
            .help("Add compounds from SMILES (⌘N), a drawing, or a file")
        }

        ToolbarItem(placement: .principal) {
            Picker("View Mode", selection: Binding(
                get: { viewMode },
                set: { viewModeRaw = $0.rawValue }
            )) {
                Label("Table", systemImage: "tablecells").tag(LigandViewMode.table)
                Label("Gallery", systemImage: "square.grid.2x2").tag(LigandViewMode.gallery)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 96)
            .help("Switch between Table (⌘1) and 2D Structure Gallery (⌘2)")
        }

        ToolbarItemGroup(placement: .primaryAction) {
            if isBatchProcessing {
                Button(action: cancelPopulateAndPrepare) {
                    Label("Stop", systemImage: "stop.fill")
                }
                .tint(DS.Color.danger)
                .help("Cancel preparation")
            } else {
                Button {
                    showPreparePopover.toggle()
                } label: {
                    HStack(spacing: DS.Space.xs) {
                        Image(systemName: "wand.and.stars")
                        Text(String(format: "Prepare (pH %.1f)", prep.settings.pH))
                        Image(systemName: "chevron.down")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(.secondary)
                    }
                }
                .disabled(db.entries.isEmpty || isProcessing)
                .help("Configure pH, pKa engine & conformers, then prepare or enumerate compounds")
                .popover(isPresented: $showPreparePopover, arrowEdge: .bottom) {
                    preparePopoverContent
                }
            }

            Button {
                showScaffoldAnalogSheet = true
            } label: {
                Label("Analogs…", systemImage: "atom")
            }
            .labelStyle(.titleAndIcon)
            .help("Generate analogs from a drawn scaffold (R-group decoration or whole-molecule transforms)")
        }

        ToolbarSpacer(.fixed, placement: .primaryAction)

        ToolbarItem(placement: .primaryAction) {
            Button(action: useSelectedForDocking) {
                Label(preparedSelectionCount > 1 ? "Dock \(preparedSelectionCount)" : "Use for Docking",
                      systemImage: "arrow.right.circle")
            }
            .labelStyle(.titleAndIcon)
            .disabled(preparedSelectionCount == 0)
            .help(preparedSelectionCount == 0
                  ? "Prepare the selected compounds first, then send them to docking"
                  : "Send the prepared compounds in the selection to docking")
        }

        ToolbarSpacer(.fixed, placement: .primaryAction)

        ToolbarItemGroup(placement: .primaryAction) {
            Toggle(isOn: Binding(
                get: { searchMode == .smarts },
                set: { searchMode = $0 ? .smarts : .text }
            )) {
                Label("SMARTS", systemImage: "hexagon.tophalf.filled")
            }
            .help(searchMode == .smarts
                  ? "SMARTS substructure search active — click to switch back to Name / SMILES search"
                  : "Switch search bar to SMARTS substructure matching")

            Button {
                showFilterPopover.toggle()
            } label: {
                Label("Filters",
                      systemImage: hasToolbarFilterActive
                        ? "line.3.horizontal.decrease.circle.fill"
                        : "line.3.horizontal.decrease.circle")
            }
            .help("Filter by MW, cLogP, TPSA, Exp. pKi, Lipinski or preparation status")
            .popover(isPresented: $showFilterPopover, arrowEdge: .bottom) {
                numericFilterPopoverContent
            }

            Menu {
                Button("Export All as SDF…") { db.exportSDF() }
                    .disabled(db.entries.isEmpty)
                Divider()
                Button("Save Database") {
                    if db.save() {
                        viewModel.log.success("Saved \(db.count) entries", category: .molecule)
                    }
                }
                Button("Reload Saved Database") { db.load() }
                Divider()
                Button(selectedIDs.count > 1 ? "Delete \(selectedIDs.count) Compounds" : "Delete Selected",
                       role: .destructive, action: deleteSelected)
                    .disabled(selectedIDs.isEmpty)
                Button("Clear All…", role: .destructive) { showClearAllConfirmation = true }
                    .disabled(db.entries.isEmpty)
            } label: {
                Label("Library", systemImage: "ellipsis.circle")
            }
            .help("Export, save or reload the library; delete compounds (⌫)")

            Toggle(isOn: $showInspector) {
                Label("Inspector", systemImage: "sidebar.trailing")
            }
            .help(showInspector ? "Hide Inspector" : "Show Inspector")
        }
    }

    // MARK: - Prepare Popover

    private var preparePopoverContent: some View {
        let settings = Bindable(prep).settings
        let selectedTarget = preparableSelection
        let unpreparedTarget = unpreparedLibraryEntries

        return VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack {
                Label("Ligand Preparation", systemImage: "wand.and.stars")
                    .font(DS.Font.sectionTitle)
                Spacer()
                Text(String(format: "pH %.1f", prep.settings.pH))
                    .font(DS.Font.monoSmall.weight(.semibold))
                    .monospacedDigit()
                    .foregroundStyle(DS.Color.accent)
            }

            VStack(alignment: .leading, spacing: DS.Space.xs) {
                HStack {
                    Text("Target pH")
                        .font(DS.Font.label)
                        .foregroundStyle(.secondary)
                    Spacer()
                    ForEach([5.0, 6.5, 7.4], id: \.self) { preset in
                        Button(String(format: "%.1f", preset)) {
                            prep.settings.pH = preset
                        }
                        .buttonStyle(.borderless)
                        .font(DS.Font.caption.weight(abs(prep.settings.pH - preset) < 0.05 ? .semibold : .regular))
                        .foregroundStyle(abs(prep.settings.pH - preset) < 0.05 ? DS.Color.accent : .secondary)
                    }
                }
                Slider(value: settings.pH, in: 1.0...13.0, step: 0.1)
                    .controlSize(.small)
            }

            HStack {
                Text("pKa Engine")
                    .font(DS.Font.label)
                    .foregroundStyle(.secondary)
                Spacer()
                Picker("pKa Engine", selection: settings.pkaMethod) {
                    ForEach(PKaMethod.allCases, id: \.self) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
                .frame(width: 130)
            }

            HStack {
                Text("Conformers")
                    .font(DS.Font.label)
                    .foregroundStyle(.secondary)
                Spacer()
                Stepper(value: settings.conformersPerForm, in: 1...50) {
                    Text("\(prep.settings.conformersPerForm)")
                        .font(DS.Font.monoSmall)
                        .monospacedDigit()
                        .frame(width: 28, alignment: .trailing)
                }
                .controlSize(.small)
            }

            Divider()

            VStack(spacing: DS.Space.s) {
                if !selectedTarget.isEmpty {
                    Button {
                        showPreparePopover = false
                        runPopulateAndPrepare(entries: selectedTarget)
                    } label: {
                        Label(
                            selectedTarget.count == 1
                                ? "Prepare “\(selectedTarget[0].name)”"
                                : "Prepare Selected (\(selectedTarget.count))",
                            systemImage: "wand.and.stars"
                        )
                    }
                    .buttonStyle(.dsPrimary)
                }

                if !unpreparedTarget.isEmpty {
                    Button {
                        showPreparePopover = false
                        runPopulateAndPrepare(entries: unpreparedTarget)
                    } label: {
                        Label("Prepare All Unprepared (\(unpreparedTarget.count))", systemImage: "sparkles")
                    }
                    .buttonStyle(selectedTarget.isEmpty ? DSSecondaryButtonStyle(tint: DS.Color.accent) : DSSecondaryButtonStyle())
                }

                Button {
                    showPreparePopover = false
                    let targets = !enumerableSelection.isEmpty
                        ? enumerableSelection
                        : db.entries.filter { !$0.isEnumerated && !$0.smiles.isEmpty }
                    enumerationSheetEntries = targets
                    showEnumerationSheet = !targets.isEmpty
                } label: {
                    Label("Enumerate Tautomers & Protomers…", systemImage: "arrow.triangle.branch")
                }
                .buttonStyle(.dsSecondary)
                .disabled(db.entries.allSatisfy(\.isEnumerated))
            }
        }
        .padding(DS.Space.l)
        .frame(width: 280)
    }

    // MARK: - Numeric Range Filter Popover

    private var numericFilterPopoverContent: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack {
                Label("Property Filters", systemImage: "line.3.horizontal.decrease.circle")
                    .font(DS.Font.sectionTitle)
                Spacer()
                if hasToolbarFilterActive {
                    Button("Reset") {
                        lipinskiFilter = false
                        showOnlyPrepared = false
                        numericFilter.reset()
                    }
                    .buttonStyle(.borderless)
                    .font(DS.Font.secondary)
                }
            }

            VStack(alignment: .leading, spacing: DS.Space.xs) {
                Toggle("Lipinski Ro5 compliant only", isOn: $lipinskiFilter)
                Toggle("Prepared compounds only", isOn: $showOnlyPrepared)
            }
            .toggleStyle(.checkbox)
            .controlSize(.small)
            .font(DS.Font.label)

            Divider()

            numericRangeRow(
                title: "Max MW",
                unit: "Da",
                value: $numericFilter.maxMW,
                defaultPreset: 500,
                range: 100...1000,
                step: 10,
                format: "%.0f"
            )
            numericRangeRow(
                title: "Max cLogP",
                unit: "",
                value: $numericFilter.maxLogP,
                defaultPreset: 5.0,
                range: -2...8,
                step: 0.5,
                format: "%.1f"
            )
            numericRangeRow(
                title: "Max TPSA",
                unit: "Å²",
                value: $numericFilter.maxTPSA,
                defaultPreset: 140,
                range: 20...250,
                step: 5,
                format: "%.0f"
            )
            numericRangeRow(
                title: "Min Exp. pKi",
                unit: "",
                value: $numericFilter.minPKi,
                defaultPreset: 6.0,
                range: 0...12,
                step: 0.5,
                format: "%.1f"
            )
        }
        .padding(DS.Space.l)
        .frame(width: 290)
    }

    private func numericRangeRow(
        title: String,
        unit: String,
        value: Binding<Double?>,
        defaultPreset: Double,
        range: ClosedRange<Double>,
        step: Double,
        format: String
    ) -> some View {
        let isEnabled = value.wrappedValue != nil
        return VStack(alignment: .leading, spacing: DS.Space.xxs) {
            HStack {
                Toggle(title, isOn: Binding(
                    get: { isEnabled },
                    set: { on in value.wrappedValue = on ? defaultPreset : nil }
                ))
                .toggleStyle(.checkbox)
                .controlSize(.small)
                .font(DS.Font.label)
                Spacer()
                if let current = value.wrappedValue {
                    Text(String(format: format, current) + (unit.isEmpty ? "" : " \(unit)"))
                        .font(DS.Font.monoSmall.weight(.medium))
                        .monospacedDigit()
                        .foregroundStyle(DS.Color.accent)
                } else {
                    Text("Any")
                        .font(DS.Font.caption)
                        .foregroundStyle(.tertiary)
                }
            }
            if isEnabled {
                Slider(
                    value: Binding(
                        get: { value.wrappedValue ?? defaultPreset },
                        set: { value.wrappedValue = $0 }
                    ),
                    in: range,
                    step: step
                )
                .controlSize(.small)
            }
        }
    }

    // MARK: - Active Filter Pills Bar

    @ViewBuilder
    private var activeFiltersBar: some View {
        if isFiltered {
            VStack(spacing: 0) {
                HStack(spacing: DS.Space.s) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: DS.Space.xs) {
                            if activeCollection != .all {
                                filterPill(activeCollection.title, icon: activeCollection.icon) {
                                    activeCollection = .all
                                }
                            }
                            if !searchText.isEmpty {
                                filterPill(
                                    searchMode == .smarts ? "SMARTS: \(searchText)" : "Search: “\(searchText)”",
                                    icon: searchMode == .smarts ? "hexagon.tophalf.filled" : "magnifyingglass"
                                ) {
                                    searchText = ""
                                }
                            }
                            if lipinskiFilter {
                                filterPill("Lipinski Ro5", icon: "checkmark.shield") {
                                    lipinskiFilter = false
                                }
                            }
                            if showOnlyPrepared {
                                filterPill("Prepared", icon: "checkmark.circle") {
                                    showOnlyPrepared = false
                                }
                            }
                            if let maxMW = numericFilter.maxMW {
                                filterPill(String(format: "MW ≤ %.0f", maxMW), icon: "scalemass") {
                                    numericFilter.maxMW = nil
                                }
                            }
                            if let maxLogP = numericFilter.maxLogP {
                                filterPill(String(format: "cLogP ≤ %.1f", maxLogP), icon: "drop") {
                                    numericFilter.maxLogP = nil
                                }
                            }
                            if let maxTPSA = numericFilter.maxTPSA {
                                filterPill(String(format: "TPSA ≤ %.0f", maxTPSA), icon: "circle.dashed") {
                                    numericFilter.maxTPSA = nil
                                }
                            }
                            if let minPKi = numericFilter.minPKi {
                                filterPill(String(format: "pKi ≥ %.1f", minPKi), icon: "chart.xyaxis.line") {
                                    numericFilter.minPKi = nil
                                }
                            }
                        }
                    }

                    Spacer(minLength: DS.Space.xs)

                    if isMatchingSMARTS {
                        ProgressView().controlSize(.mini)
                    } else {
                        Text("\(filteredEntries.count) of \(db.count)")
                            .font(DS.Font.caption)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }

                    Button("Clear All") {
                        clearAllFilters()
                    }
                    .buttonStyle(.borderless)
                    .font(DS.Font.caption.weight(.medium))
                    .foregroundStyle(DS.Color.accent)
                }
                .padding(.horizontal, DS.Space.l)
                .padding(.vertical, DS.Space.xs + 1)
                Divider()
            }
            .background(.bar)
        }
    }

    private func filterPill(_ text: String, icon: String, onRemove: @escaping () -> Void) -> some View {
        HStack(spacing: DS.Space.xs) {
            Image(systemName: icon)
                .font(.system(size: 9, weight: .semibold))
                .foregroundStyle(DS.Color.accent)
            Text(text)
                .font(DS.Font.caption.weight(.medium))
                .lineLimit(1)
            Button(action: onRemove) {
                Image(systemName: "xmark")
                    .font(.system(size: 8, weight: .bold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Remove filter: \(text)")
        }
        .padding(.horizontal, DS.Space.s)
        .padding(.vertical, 3)
        .background(
            Capsule()
                .fill(DS.Color.accentSoft)
        )
        .overlay(
            Capsule()
                .strokeBorder(DS.Color.accent.opacity(0.28), lineWidth: 0.5)
        )
    }

    func clearAllFilters() {
        activeCollection = .all
        searchText = ""
        lipinskiFilter = false
        showOnlyPrepared = false
        numericFilter.reset()
    }

    /// Shared items for the toolbar Add menu and the empty-state Add menu.
    @ViewBuilder
    private var addMenuItems: some View {
        Button("SMILES… (⌘N)", systemImage: "character.cursor.ibeam") { showSMILESEntry = true }
        Button("Draw Structure…", systemImage: "pencil.and.outline") {
            editingEntryID = nil
            showChemDrawer = true
        }
        Divider()
        Section("Import File with Column Mapping") {
            Button("SMILES List (.smi)…") { openImportWithMapping(.smi) }
            Button("CSV / TSV Table (.csv)…") { openImportWithMapping(.csv) }
            Button("Structure File (.sdf)…") { openImportWithMapping(.sdf) }
        }
    }

    // MARK: - SMILES Entry (inline bar under the toolbar with live 2D thumbnail)

    private var trimmedSMILESInput: String {
        smilesInput.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    @ViewBuilder
    var smilesEntryBar: some View {
        if showSMILESEntry {
            VStack(spacing: 0) {
                HStack(spacing: DS.Space.m) {
                    // Live 2D RDKit thumbnail
                    if !trimmedSMILESInput.isEmpty {
                        LigandDepictionView(smiles: trimmedSMILESInput, compact: true)
                            .frame(width: 48, height: 32)
                    } else {
                        Image(systemName: "character.cursor.ibeam")
                            .foregroundStyle(.secondary)
                            .frame(width: 24)
                    }

                    PastableTextField(
                        text: $smilesInput,
                        placeholder: "Paste or type SMILES…",
                        font: .monospacedSystemFont(ofSize: NSFont.systemFontSize(for: .small), weight: .regular),
                        onSubmit: submitSMILESEntry
                    )

                    // Validity badge
                    if !trimmedSMILESInput.isEmpty {
                        switch quickAddCheck {
                        case .none:
                            ProgressView().controlSize(.mini)
                        case .some(.some(let d)):
                            Label(String(format: "%.0f Da", d.molecularWeight), systemImage: "checkmark.circle.fill")
                                .font(DS.Font.caption.weight(.medium))
                                .monospacedDigit()
                                .foregroundStyle(DS.Color.success)
                                .fixedSize()
                        case .some(.none):
                            Label("Invalid", systemImage: "exclamationmark.triangle.fill")
                                .font(DS.Font.caption.weight(.medium))
                                .foregroundStyle(DS.Color.warning)
                                .fixedSize()
                        }
                    }

                    TextField("Name (optional)", text: $nameInput)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 150)

                    Button("Add") {
                        let clean = trimmedSMILESInput
                        guard !clean.isEmpty else { return }
                        let name = nameInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? "Ligand_\(db.count + 1)" : nameInput.trimmingCharacters(in: .whitespacesAndNewlines)
                        db.addFromSMILES(clean, name: name)
                        if let added = db.entries.last { selectedIDs = [added.id] }
                        smilesInput = ""
                        nameInput = ""
                    }
                    .disabled(trimmedSMILESInput.isEmpty)
                    .help("Add without preparing")

                    Button("Add & Prepare", action: submitSMILESEntry)
                        .buttonStyle(.borderedProminent)
                        .disabled(trimmedSMILESInput.isEmpty)
                        .help("Add and prepare dominant form at pH \(String(format: "%.1f", prep.settings.pH)) (↩)")

                    Button {
                        showSMILESEntry = false
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.borderless)
                    .help("Close")
                    .accessibilityLabel("Close SMILES entry")
                }
                .controlSize(.small)
                .font(DS.Font.label)
                .padding(.horizontal, DS.Space.l)
                .padding(.vertical, DS.Space.s)
                Divider()
            }
            .background(.bar)
            .task(id: trimmedSMILESInput) {
                quickAddCheck = nil
                let smi = trimmedSMILESInput
                guard !smi.isEmpty else { return }
                try? await Task.sleep(for: .milliseconds(220))
                guard !Task.isCancelled else { return }
                let desc = await Task.detached(priority: .userInitiated) {
                    RDKitBridge.computeDescriptors(smiles: smi)
                }.value
                guard !Task.isCancelled else { return }
                quickAddCheck = .some(desc)
            }
        }
    }

    private func submitSMILESEntry() {
        let clean = trimmedSMILESInput
        guard !clean.isEmpty else { return }
        let trimmedName = nameInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = trimmedName.isEmpty ? "Ligand_\(db.count + 1)" : trimmedName
        addAndPrepare(smiles: clean, name: name)
        smilesInput = ""
        nameInput = ""
    }

    // MARK: - 2D Structure Gallery Grid

    @ViewBuilder
    private var ligandGallery: some View {
        let entries = filteredEntries
        let best = viewModel.bestDockingResultByLigand
        let method = viewModel.docking.ligandTableScoringMethod
        let queued = batchQueueIDs

        if entries.isEmpty {
            noMatchesState
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ScrollView {
                LazyVGrid(
                    columns: [
                        GridItem(
                            .adaptive(
                                minimum: CGFloat(galleryTileWidth),
                                maximum: CGFloat(galleryTileWidth) + 70
                            ),
                            spacing: DS.Space.m
                        )
                    ],
                    spacing: DS.Space.m
                ) {
                    ForEach(entries) { entry in
                        galleryCard(
                            entry: entry,
                            bestResult: best[entry.id],
                            method: method,
                            isBatchQueued: queued.contains(entry.id)
                        )
                    }
                }
                .padding(DS.Space.l)
            }
            .scrollIndicators(.automatic)
            .scrollEdgeEffectStyle(.soft, for: .top)
            .background(Color(nsColor: .controlBackgroundColor).opacity(0.4))
            .onTapGesture {
                selectedIDs.removeAll()
                quickLookEntryID = nil
            }
        }
    }

    private func galleryCard(
        entry: LigandEntry,
        bestResult: DockingResult?,
        method: ScoringMethod,
        isBatchQueued: Bool
    ) -> some View {
        let isSelected = selectedIDs.contains(entry.id)
        let isActive = viewModel.activeLigandEntryID == entry.id
        let status = LigandPrepStatus(entry)
        let shape = RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
        let imageHeight = max(96, CGFloat(galleryTileWidth) * 0.60)

        return VStack(alignment: .leading, spacing: DS.Space.s) {
            // 2D depiction with corner status pills
            ZStack {
                LigandDepictionView(smiles: entry.smiles)
                    .frame(height: imageHeight)

                VStack {
                    HStack(spacing: DS.Space.xs) {
                        if isActive {
                            galleryCornerBadge(icon: "scope", tint: DS.Color.ligand, help: "Active docking ligand")
                        }
                        if isBatchQueued {
                            galleryCornerBadge(icon: "square.stack.3d.up", tint: DS.Color.accent, help: "Queued for batch docking")
                        }
                        if let kind = entry.formKind {
                            DSTag(kind.symbol, tint: Self.formKindColor(kind))
                                .help(kind.label)
                        }
                        Spacer()
                        galleryCornerBadge(
                            icon: status.systemImage,
                            tint: status == .unprepared ? .secondary : status.tone.color,
                            help: entry.preparationError ?? status.help
                        )
                    }
                    Spacer()
                }
                .padding(DS.Space.xs)
            }

            // Title + score / pKi pill
            HStack(alignment: .firstTextBaseline, spacing: DS.Space.xs) {
                Text(entry.name)
                    .font(DS.Font.label.weight(.semibold))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(entry.name)
                Spacer(minLength: DS.Space.xxs)
                if let score = bestResult?.energy {
                    TableScoreCell(value: score, method: method)
                } else if let pK = entry.effectivePKi {
                    DSTag(String(format: "pKi %.1f", pK), tone: DSScore.tone(pK: pK))
                }
            }

            // Compact descriptor line: MW · LogP · Ro5
            if let d = entry.descriptors {
                HStack(spacing: DS.Space.xs) {
                    Text("MW \(TableFormat.mw(d.molecularWeight))")
                    Text("·").foregroundStyle(.tertiary)
                    Text("LogP \(d.logPText)")
                    Text("·").foregroundStyle(.tertiary)
                    HStack(spacing: 2) {
                        Text("Ro5")
                        Image(systemName: d.lipinski ? "checkmark" : "xmark")
                            .font(.system(size: 8, weight: .bold))
                    }
                    .foregroundStyle(d.lipinski ? DS.Color.success : DS.Color.warning)
                    Spacer(minLength: 0)
                }
                .font(DS.Font.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .lineLimit(1)
            } else {
                Text(entry.originalSMILES)
                    .font(DS.Font.monoSmall)
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }

            if !entry.tags.isEmpty {
                HStack(spacing: DS.Space.xxs) {
                    ForEach(entry.tags.prefix(2), id: \.self) { tag in
                        DSTag(tag, tint: DS.Color.pocket)
                    }
                    if entry.tags.count > 2 {
                        Text("+\(entry.tags.count - 2)")
                            .font(DS.Font.caption)
                            .foregroundStyle(.tertiary)
                    }
                }
            }
        }
        .padding(DS.Space.s)
        .background(shape.fill(isSelected ? DS.Color.accentSoft : DS.Color.cardFill))
        .overlay(
            shape.strokeBorder(
                isSelected ? DS.Color.accent : (isActive ? DS.Color.ligand.opacity(0.6) : DS.Color.hairline),
                lineWidth: isSelected ? 1.5 : 0.5
            )
        )
        .contentShape(shape)
        .onTapGesture(count: 2) {
            if entry.hasPreparedStructure && !db.hasEnumeratedChildren(entry) {
                useEntryForDocking(entry)
            }
        }
        .onTapGesture(count: 1) {
            handleGallerySelection(entry: entry)
        }
        .contextMenu {
            let menuIDs: Set<UUID> = selectedIDs.contains(entry.id) ? selectedIDs : [entry.id]
            rowContextMenu(menuIDs)
        }
        .draggable(dragPayload(for: entry))
        .popover(
            isPresented: Binding(
                get: { quickLookEntryID == entry.id },
                set: { if !$0 && quickLookEntryID == entry.id { quickLookEntryID = nil } }
            ),
            arrowEdge: .trailing
        ) {
            quickLookPopover(for: entry)
        }
    }

    private func galleryCornerBadge(icon: String, tint: Color, help: String) -> some View {
        Image(systemName: icon)
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(tint)
            .frame(width: 20, height: 20)
            .background(.regularMaterial, in: Circle())
            .overlay(Circle().strokeBorder(DS.Color.hairline, lineWidth: 0.5))
            .help(help)
    }

    private func handleGallerySelection(entry: LigandEntry) {
        let flags = NSApp.currentEvent?.modifierFlags ?? []
        if flags.contains(.command) {
            if selectedIDs.contains(entry.id) {
                selectedIDs.remove(entry.id)
            } else {
                selectedIDs.insert(entry.id)
                lastSelectedID = entry.id
            }
        } else if flags.contains(.shift), let anchor = lastSelectedID {
            let ids = filteredEntries.map(\.id)
            if let i1 = ids.firstIndex(of: anchor), let i2 = ids.firstIndex(of: entry.id) {
                let range = min(i1, i2)...max(i1, i2)
                selectedIDs.formUnion(ids[range])
            } else {
                selectedIDs = [entry.id]
            }
        } else {
            selectedIDs = [entry.id]
            lastSelectedID = entry.id
        }
    }

    private func quickLookPopover(for entry: LigandEntry) -> some View {
        let confs = entry.conformers.map { c in
            ConformerEntry(
                id: c.id,
                molecule: MoleculeData(name: entry.name, title: entry.smiles, atoms: c.atoms, bonds: c.bonds),
                energy: c.energy
            )
        }
        return VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack {
                Text(entry.name)
                    .font(DS.Font.stepTitle)
                    .lineLimit(1)
                Spacer()
                let status = LigandPrepStatus(entry)
                DSTag(status.label, tone: status.tone, systemImage: status.systemImage)
            }

            HStack(spacing: DS.Space.m) {
                LigandDepictionView(smiles: entry.smiles)
                    .frame(width: 240, height: 210)
                LigandMini3DView(
                    entryID: entry.id,
                    atoms: entry.atoms,
                    bonds: entry.bonds,
                    conformers: confs,
                    selectedConformerIndex: $selectedConformerIndex,
                    isPreparing: isProcessing,
                    onPrepare: entry.smiles.isEmpty ? nil : { prepareSingleEntry(entry) }
                )
                .frame(width: 240, height: 210)
                .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .strokeBorder(DS.Color.hairline, lineWidth: 0.5)
                )
            }

            if let d = entry.descriptors {
                FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                    DSTag("MW \(TableFormat.mw(d.molecularWeight)) Da")
                    DSTag("cLogP \(d.logPText)")
                    DSTag("TPSA \(TableFormat.tpsa(d.tpsa)) Å²")
                    DSTag("HBD \(d.hbd) · HBA \(d.hba)")
                    DSTag(d.lipinski ? "Lipinski Pass" : "Lipinski Fail", tone: d.lipinski ? .success : .warning)
                }
            }

            Text(entry.smiles)
                .font(DS.Font.monoSmall)
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .textSelection(.enabled)
        }
        .padding(DS.Space.l)
        .frame(width: 520)
    }

    // MARK: - Drag Payload

    func dragPayload(for entry: LigandEntry) -> String {
        if selectedIDs.contains(entry.id) && selectedIDs.count > 1 {
            return selectedIDs.map(\.uuidString).joined(separator: "\n")
        }
        return entry.id.uuidString
    }

    // MARK: - Table

    /// A top-level row and the enumerated forms folded under it.
    struct LigandTableNode: Identifiable {
        let entry: LigandEntry
        let forms: [LigandEntry]
        var id: UUID { entry.id }
    }

    /// Filtered, sorted entries grouped as parent → forms. A form whose parent
    /// is filtered out (or deleted) is shown at the top level.
    private func tableNodes(_ entries: [LigandEntry]) -> [LigandTableNode] {
        let visible = Set(entries.map(\.id))
        var forms: [UUID: [LigandEntry]] = [:]
        for entry in entries {
            if let parent = entry.parentID, visible.contains(parent) {
                forms[parent, default: []].append(entry)
            }
        }
        return entries.compactMap { entry in
            if let parent = entry.parentID, visible.contains(parent) { return nil }
            return LigandTableNode(entry: entry, forms: forms[entry.id] ?? [])
        }
    }

    /// Keys of user-imported properties, one column each.
    private var userPropertyKeys: [String] {
        Array(Set(db.entries.flatMap(\.userProperties.keys))).sorted { $0.localizedStandardCompare($1) == .orderedAscending }
    }

    /// The comparator of column `id`, built from the current data.
    func sorter(_ id: String, order: SortOrder = .forward) -> TableSort<LigandEntry> {
        let best = viewModel.bestDockingResultByLigand
        let method = viewModel.docking.ligandTableScoringMethod
        let key: @Sendable (LigandEntry) -> TableSortValue
        switch id {
        case "name":      key = { .text($0.name) }
        case "status":    key = { .number(LigandPrepStatus($0).sortRank) }
        case "smiles":    key = { .text($0.originalSMILES) }
        case "score":     key = { .number(best[$0.id]?.energy) }
        case "le":        key = { .number(Self.ligandEfficiency($0, best: best[$0.id], method: method)) }
        case "mw":        key = { .number($0.descriptors?.molecularWeight) }
        case "logP":      key = { .number($0.descriptors?.logP) }
        case "tpsa":      key = { .number($0.descriptors?.tpsa) }
        case "hbd":       key = { .number($0.descriptors?.hbd) }
        case "hba":       key = { .number($0.descriptors?.hba) }
        case "rotB":      key = { .number($0.descriptors?.rotatableBonds) }
        case "heavy":     key = { .number($0.descriptors?.heavyAtomCount) }
        case "fsp3":      key = { .number($0.descriptors?.fractionCSP3) }
        case "ro5":       key = { .number($0.descriptors.map { $0.lipinski ? 1 : 0 }) }
        case "pKi":       key = { .number($0.effectivePKi) }
        case "lle":       key = { .number(Self.lipophilicEfficiency($0)) }
        case "pop":       key = { .number($0.populationWeight) }
        case "deltaE":    key = { .number($0.relativeEnergy) }
        case "conformers": key = { .number($0.conformerCount > 0 ? $0.conformerCount : nil) }
        default:
            // "user.<key>" — imported property, numeric when it parses.
            let property = String(id.dropFirst("user.".count))
            key = { .parsed($0.userProperties[property]) }
        }
        return TableSort(id, order: order, key: key)
    }

    private nonisolated static func ligandEfficiency(_ entry: LigandEntry, best: DockingResult?, method: ScoringMethod) -> Float? {
        guard let best else { return nil }
        let heavyAtoms = entry.descriptors?.heavyAtomCount ?? best.transformedAtomPositions.count
        return LigandMetrics.ligandEfficiency(score: best.energy, method: method, heavyAtoms: heavyAtoms)
    }

    private nonisolated static func lipophilicEfficiency(_ entry: LigandEntry) -> Float? {
        guard let pK = entry.effectivePKi, let d = entry.descriptors else { return nil }
        return LigandMetrics.lipophilicEfficiency(pK: pK, logP: d.logP)
    }

    @ViewBuilder
    private var ligandTable: some View {
        let entries = filteredEntries
        let nodes = tableNodes(entries)
        let best = viewModel.bestDockingResultByLigand
        let method = viewModel.docking.ligandTableScoringMethod
        let queued = batchQueueIDs
        // Context columns appear only when the library has that kind of data.
        let hasDocking = db.entries.contains { best[$0.id] != nil }
        let hasAffinity = db.entries.contains { $0.effectivePKi != nil }
        let hasForms = db.entries.contains(where: \.isEnumerated)

        Table(of: LigandEntry.self,
              selection: $selectedIDs,
              sortOrder: $sortOrder,
              columnCustomization: $columnCustomization) {
            TableColumn("2D") { entry in
                LigandDepictionView(smiles: entry.smiles, compact: true)
                    .frame(width: 56, height: 36)
            }
            .width(min: 58, ideal: 64, max: 80)
            .customizationID("structure")
            .defaultVisibility(.hidden)

            Group {
                TableColumn("Name", sortUsing: sorter("name")) { entry in
                    nameCell(entry, isBatchQueued: queued.contains(entry.id))
                }
                .width(min: 140, ideal: 210)
                .customizationID("name")
                .disabledCustomizationBehavior(.visibility)

                TableColumn("Status", sortUsing: sorter("status")) { entry in
                    LigandPrepStatusCell(entry: entry)
                }
                .width(min: 80, ideal: 100, max: 130)
                .customizationID("status")

                TableColumn("SMILES", sortUsing: sorter("smiles")) { entry in
                    Text(entry.originalSMILES)
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                        .help(entry.originalSMILES)
                }
                .width(min: 120, ideal: 220)
                .customizationID("smiles")

                if hasDocking {
                    TableColumn(method.scoreColumnTitle, sortUsing: sorter("score")) { entry in
                        TableScoreCell(value: best[entry.id]?.energy, method: method)
                            .help("Best docking score of this compound")
                    }
                    .width(min: 70, ideal: 100, max: 130)
                    .alignment(.trailing)
                    .customizationID("score")

                    TableColumn("LE", sortUsing: sorter("le")) { entry in
                        let le = Self.ligandEfficiency(entry, best: best[entry.id], method: method)
                        TableNumberCell(text: le.map(TableFormat.ligandEfficiency),
                                        tone: le.map { DSScore.tone(ligandEfficiency: $0) },
                                        help: "Ligand efficiency of the best pose (kcal/mol per heavy atom)")
                    }
                    .width(min: 40, ideal: 50, max: 70)
                    .alignment(.trailing)
                    .customizationID("le")
                }
            }

            Group {
                descriptorColumn("MW", id: "mw", help: "Molecular weight (Da)") { TableFormat.mw($0.molecularWeight) }
                descriptorColumn("cLogP", id: "logP", help: "Crippen logP") { $0.logPText }
                descriptorColumn("TPSA", id: "tpsa", help: "Topological polar surface area (Å²)") { TableFormat.tpsa($0.tpsa) }
                descriptorColumn("HBD", id: "hbd", help: "H-bond donors") { "\($0.hbd)" }
                descriptorColumn("HBA", id: "hba", help: "H-bond acceptors") { "\($0.hba)" }
                descriptorColumn("RotB", id: "rotB", help: "Rotatable bonds") { "\($0.rotatableBonds)" }
                descriptorColumn("HA", id: "heavy", help: "Heavy atoms") { "\($0.heavyAtomCount)" }
                descriptorColumn("Fsp3", id: "fsp3", help: "Fraction of sp3 carbons") { String(format: "%.2f", $0.fractionCSP3) }
                    .defaultVisibility(.hidden)

                TableColumn("Ro5", sortUsing: sorter("ro5")) { entry in
                    if let d = entry.descriptors {
                        Image(systemName: d.lipinski ? "checkmark" : "xmark")
                            .font(DS.Font.caption.weight(.semibold))
                            .foregroundStyle(d.lipinski ? DS.Color.success : DS.Color.danger)
                            .help(d.lipinski ? "Passes Lipinski's rule of five" : "Fails Lipinski's rule of five")
                            .accessibilityLabel(d.lipinski ? "Lipinski pass" : "Lipinski fail")
                    } else {
                        TableDashCell()
                    }
                }
                .width(min: 32, ideal: 36, max: 48)
                .alignment(.center)
                .customizationID("ro5")
            }

            Group {
                if hasAffinity {
                    TableColumn("Exp. pKi", sortUsing: sorter("pKi")) { entry in
                        let pK = entry.effectivePKi
                        TableNumberCell(text: pK.map(TableFormat.pK), tone: pK.map { DSScore.tone(pK: $0) },
                                        help: "Experimental pKi (from pKi, Ki or IC50)")
                    }
                    .width(min: 50, ideal: 64, max: 90)
                    .alignment(.trailing)
                    .customizationID("pKi")

                    TableColumn("LLE", sortUsing: sorter("lle")) { entry in
                        let lle = Self.lipophilicEfficiency(entry)
                        TableNumberCell(text: lle.map(TableFormat.pK), tone: lle.map { DSScore.tone(lipophilicEfficiency: $0) },
                                        help: "Lipophilic ligand efficiency: pKi − cLogP")
                    }
                    .width(min: 40, ideal: 50, max: 70)
                    .alignment(.trailing)
                    .customizationID("lle")
                }

                if hasForms {
                    TableColumn("Pop.", sortUsing: sorter("pop")) { entry in
                        if let pop = entry.populationWeight {
                            Text(TableFormat.percent(pop))
                                .font(DS.Font.secondary.weight(.medium))
                                .monospacedDigit()
                                .foregroundStyle(Self.populationTone(pop).color)
                                .help(String(format: "Boltzmann population %.1f %% at the target pH", pop * 100))
                        } else {
                            TableDashCell()
                        }
                    }
                    .width(min: 44, ideal: 52, max: 70)
                    .alignment(.trailing)
                    .customizationID("pop")

                    TableColumn("ΔE", sortUsing: sorter("deltaE")) { entry in
                        if let dE = entry.relativeEnergy {
                            Text(dE < 0.01 ? "0.0" : String(format: "+%.1f", dE))
                                .font(DS.Font.secondary)
                                .monospacedDigit()
                                .foregroundStyle(dE < 0.01 ? DS.Color.success : DS.Color.warning)
                                .help(dE < 0.01 ? "Lowest-energy form"
                                      : String(format: "%.1f kcal/mol above the lowest-energy form", dE))
                        } else {
                            TableDashCell()
                        }
                    }
                    .width(min: 40, ideal: 48, max: 70)
                    .alignment(.trailing)
                    .customizationID("deltaE")
                }

                TableColumn("Conf.", sortUsing: sorter("conformers")) { entry in
                    TableNumberCell(text: entry.conformerCount > 0 ? "\(entry.conformerCount)" : nil,
                                    help: "3D conformers generated by preparation")
                }
                .width(min: 36, ideal: 44, max: 60)
                .alignment(.trailing)
                .customizationID("conformers")
            }

            TableColumnForEach(userPropertyKeys, id: \.self) { key in
                TableColumn(key, sortUsing: sorter("user.\(key)")) { entry in
                    if let value = entry.userProperties[key], !value.isEmpty {
                        Text(value)
                            .font(DS.Font.secondary)
                            .monospacedDigit()
                            .lineLimit(1)
                            .help(value)
                    } else {
                        TableDashCell()
                    }
                }
                .width(min: 50, ideal: 80)
                .customizationID("user.\(key)")
            }
        } rows: {
            ForEach(nodes) { node in
                if node.forms.isEmpty {
                    TableRow(node.entry)
                        .draggable(dragPayload(for: node.entry))
                } else {
                    DisclosureTableRow(node.entry, isExpanded: formsExpanded(node.entry.id)) {
                        ForEach(node.forms) { form in
                            TableRow(form)
                                .draggable(dragPayload(for: form))
                        }
                    }
                }
            }
        }
        .contextMenu(forSelectionType: UUID.self) { ids in
            rowContextMenu(ids)
        } primaryAction: { ids in
            // Double-click / ↩ on one dockable compound makes it the docking ligand.
            guard ids.count == 1, let id = ids.first,
                  let entry = db.entries.first(where: { $0.id == id }),
                  entry.hasPreparedStructure, !db.hasEnumeratedChildren(entry) else { return }
            useEntryForDocking(entry)
        }
        .overlay {
            if entries.isEmpty {
                noMatchesState
            }
        }
    }

    /// A trailing-aligned numeric descriptor column (em dash before preparation computes descriptors).
    private func descriptorColumn(
        _ title: String, id: String, help: String,
        format: @escaping (LigandDescriptors) -> String
    ) -> some TableColumnContent<LigandEntry, TableSort<LigandEntry>> {
        TableColumn(title, sortUsing: sorter(id)) { entry in
            TableNumberCell(text: entry.descriptors.map(format), help: help)
        }
        .width(min: 36, ideal: 48, max: 80)
        .alignment(.trailing)
        .customizationID(id)
    }

    /// Forms are shown by default; a search always reveals them.
    private func formsExpanded(_ parentID: UUID) -> Binding<Bool> {
        Binding(
            get: { !searchText.isEmpty || !collapsedParents.contains(parentID) },
            set: { expanded in
                if expanded { collapsedParents.remove(parentID) } else { collapsedParents.insert(parentID) }
            }
        )
    }

    /// Name cell: form-kind badge, inline rename, Active and Batch Queued markers.
    @ViewBuilder
    private func nameCell(_ entry: LigandEntry, isBatchQueued: Bool) -> some View {
        let isActive = viewModel.activeLigandEntryID == entry.id
        HStack(spacing: DS.Space.xs) {
            if let kind = entry.formKind {
                DSTag(kind.symbol, tint: Self.formKindColor(kind))
                    .help(kind.label)
            }
            if renamingEntryID == entry.id {
                TextField("Name", text: $renamingText)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .onSubmit { commitRename(entryID: entry.id) }
                    .onExitCommand { renamingEntryID = nil }
            } else {
                Text(entry.name)
                    .font(DS.Font.secondary.weight(isActive || db.hasEnumeratedChildren(entry) ? .semibold : .regular))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(entry.name)
            }
            if isActive {
                Image(systemName: "scope")
                    .font(DS.Font.caption.weight(.semibold))
                    .foregroundStyle(DS.Color.ligand)
                    .help("Active docking ligand")
                    .accessibilityLabel("Active docking ligand")
            }
            if isBatchQueued {
                Image(systemName: "square.stack.3d.up")
                    .font(DS.Font.caption.weight(.semibold))
                    .foregroundStyle(DS.Color.accent)
                    .help("Queued for batch docking")
                    .accessibilityLabel("Batch queued")
            }
            if let firstTag = entry.tags.first {
                DSTag(firstTag, tint: DS.Color.pocket)
                    .help(entry.tags.joined(separator: ", "))
            }
        }
    }

    // MARK: - Row Context Menu

    /// Acts on the clicked rows (the selection when the click is inside it).
    @ViewBuilder
    private func rowContextMenu(_ ids: Set<UUID>) -> some View {
        let entries = db.entries.filter { ids.contains($0.id) }
        let single = entries.count == 1 ? entries.first : nil
        let dockable = entries.filter { $0.hasPreparedStructure && !db.hasEnumeratedChildren($0) }
        let preparable = entries.filter { !$0.isEnumerated && !$0.smiles.isEmpty }

        if !entries.isEmpty {
            Button(dockable.count > 1 ? "Queue \(dockable.count) for Docking" : "Use for Docking") {
                dockEntries(dockable)
            }
            .disabled(dockable.isEmpty)

            Button(preparable.count > 1 ? "Prepare \(preparable.count) Compounds" : "Prepare") {
                runPopulateAndPrepare(entries: preparable)
            }
            .disabled(preparable.isEmpty || isProcessing)

            Button("Enumerate Forms…") {
                enumerationSheetEntries = preparable
                showEnumerationSheet = true
            }
            .disabled(preparable.isEmpty || isProcessing)

            if !db.allTags.isEmpty {
                Menu("Tag") {
                    ForEach(db.allTags, id: \.self) { tag in
                        let allHave = entries.allSatisfy { e in
                            e.tags.contains { $0.caseInsensitiveCompare(tag) == .orderedSame }
                        }
                        Button {
                            if allHave {
                                db.removeTag(tag, from: ids)
                            } else {
                                db.addTag(tag, to: ids)
                            }
                        } label: {
                            Label(tag, systemImage: allHave ? "checkmark" : "tag")
                        }
                    }
                }
            }

            Divider()

            if let entry = single {
                if viewMode == .gallery {
                    Button("Quick Look") {
                        selectedIDs = [entry.id]
                        quickLookEntryID = entry.id
                    }
                }
                Button("Edit Structure…") {
                    editingEntryID = entry.id
                    showChemDrawer = true
                }
                .disabled(entry.smiles.isEmpty)
                Button("Rename") {
                    renamingEntryID = entry.id
                    renamingText = entry.name
                }
            }
            Button(entries.count > 1 ? "Copy \(entries.count) SMILES" : "Copy SMILES") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(entries.map(\.originalSMILES).joined(separator: "\n"), forType: .string)
            }

            Divider()

            if let entry = single, entry.isEnumerated, let parent = entry.parentID {
                Button("Delete All \(entry.parentName ?? entry.name) Forms", role: .destructive) {
                    delete(Set(db.entries.filter { $0.parentID == parent }.map(\.id)))
                }
            }
            Button(entries.count > 1 ? "Delete \(entries.count) Compounds" : "Delete", role: .destructive) {
                delete(ids)
            }
        }
    }

    // MARK: - Drop Overlay

    private var fileDropOverlay: some View {
        let shape = RoundedRectangle(cornerRadius: DS.Radius.floating, style: .continuous)
        return shape
            .strokeBorder(DS.Color.accent, style: StrokeStyle(lineWidth: 2, dash: [8, 5]))
            .background(shape.fill(DS.Color.accentSoft.opacity(0.5)))
            .padding(DS.Space.m)
            .overlay {
                Label("Drop .sdf, .smi, .csv, .tsv or .mol2 to import", systemImage: "arrow.down.doc")
                    .font(DS.Font.sectionTitle)
                    .padding(.horizontal, DS.Space.xl)
                    .padding(.vertical, DS.Space.l)
                    .dsFloating()
            }
            .allowsHitTesting(false)
    }

    // MARK: - Empty States

    private var emptyState: some View {
        DSEmptyState(
            "No Compounds Yet",
            systemImage: "hexagon",
            description: "Add a SMILES string, draw a structure, or drop .sdf, .smi, .csv, .tsv or .mol2 files here."
        ) {
            HStack(spacing: DS.Space.m) {
                Button {
                    showSMILESEntry = true
                } label: {
                    Label("Add SMILES", systemImage: "plus")
                }
                .buttonStyle(.borderedProminent)
                .fixedSize()

                Button {
                    editingEntryID = nil
                    showChemDrawer = true
                } label: {
                    Label("Draw Structure…", systemImage: "pencil.and.outline")
                }
                .fixedSize()

                Menu("Import File") {
                    Button("SMILES List (.smi)…") { openImportWithMapping(.smi) }
                    Button("CSV / TSV Table (.csv)…") { openImportWithMapping(.csv) }
                    Button("Structure File (.sdf)…") { openImportWithMapping(.sdf) }
                }
                .fixedSize()
            }
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .controlBackgroundColor))
    }

    /// Shown over the table/gallery when search or filters hide every compound.
    private var noMatchesState: some View {
        DSEmptyState(
            "No Matching Compounds",
            systemImage: "line.3.horizontal.decrease.circle",
            description: searchText.isEmpty
                ? "No compound passes the active filters."
                : searchMode == .smarts
                    ? "No compound matches the SMARTS substructure “\(searchText)”."
                    : "No compound name, SMILES or tag contains “\(searchText)”."
        ) {
            Button("Clear Search and Filters") {
                clearAllFilters()
            }
        }
    }

    // MARK: - Status Bar

    @ViewBuilder
    private var statusBar: some View {
        let entries = filteredEntries
        let nPrepared = entries.filter(\.isPrepared).count
        let nEnumerated = entries.filter(\.isEnumerated).count
        let nConformers = entries.reduce(0) { $0 + $1.conformerCount }
        let nSelected = selectedIDs.count
        let isBusy = isProcessing || isBatchProcessing || db.isProcessing

        DSWindowStatusBar {
            Text(isFiltered ? "\(entries.count) of \(db.count) compounds"
                 : entries.count == 1 ? "1 compound" : "\(entries.count) compounds")
            if nPrepared > 0 {
                StatusSeparator()
                Label("\(nPrepared) prepared", systemImage: "checkmark.circle.fill")
                    .labelStyle(StatusLabelStyle(tint: DS.Color.success))
            }
            if nEnumerated > 0 {
                StatusSeparator()
                Text("\(nEnumerated) enumerated forms")
            }
            if nConformers > 0 {
                StatusSeparator()
                Text("\(nConformers) conformers")
            }
        } trailing: {
            if isBusy {
                HStack(spacing: DS.Space.s) {
                    ProgressView().controlSize(.mini)
                    Text(statusProgressText)
                        .truncationMode(.middle)
                    if isBatchProcessing {
                        Button(action: cancelPopulateAndPrepare) {
                            Image(systemName: "xmark.circle.fill")
                        }
                        .buttonStyle(.borderless)
                        .help("Cancel preparation")
                        .accessibilityLabel("Cancel preparation")
                    }
                }
                if nSelected > 0 || viewModel.molecules.ligand != nil || viewMode == .gallery { StatusSeparator() }
            }
            if nSelected > 0 {
                Text("\(nSelected) selected")
                    .foregroundStyle(DS.Color.accent)
            }
            if let lig = viewModel.molecules.ligand {
                if nSelected > 0 { StatusSeparator() }
                Label("Docking: \(lig.name)", systemImage: "scope")
                    .labelStyle(StatusLabelStyle(tint: DS.Color.ligand))
            }
            if viewMode == .gallery {
                if nSelected > 0 || viewModel.molecules.ligand != nil { StatusSeparator() }
                HStack(spacing: DS.Space.xs) {
                    Image(systemName: "square.grid.3x3")
                        .font(.system(size: 10))
                        .foregroundStyle(.tertiary)
                    Slider(value: $galleryTileWidth, in: 160...300, step: 10)
                        .controlSize(.mini)
                        .frame(width: 76)
                        .help("Gallery thumbnail size")
                    Image(systemName: "square.grid.2x2")
                        .font(.system(size: 10))
                        .foregroundStyle(.tertiary)
                }
            }
        }
    }

    private var statusProgressText: String {
        if db.isProcessing && !db.processingMessage.isEmpty { return db.processingMessage }
        if isBatchProcessing {
            return processingMessage.isEmpty
                ? "Processing \(batchProgress.current)/\(batchProgress.total)"
                : processingMessage
        }
        return processingMessage.isEmpty ? "Working…" : processingMessage
    }

    // MARK: - Actions

    func deleteSelected() {
        delete(selectedIDs)
    }

    /// Removes the given compounds, clearing selection pointing at them.
    func delete(_ ids: Set<UUID>) {
        guard !ids.isEmpty else { return }
        db.batchMutate { entries in
            entries.removeAll { ids.contains($0.id) }
        }
        selectedIDs.subtract(ids)
        viewModel.log.info("Deleted \(ids.count) entries", category: .molecule)
    }

    func useSelectedForDocking() {
        // Exclude parent entries that have enumerated children (would duplicate docking)
        dockEntries(db.entries.filter {
            selectedIDs.contains($0.id) && $0.hasPreparedStructure && !db.hasEnumeratedChildren($0)
        })
    }

    /// One prepared compound becomes the docking ligand; several are queued for batch docking.
    func dockEntries(_ entries: [LigandEntry]) {
        guard !entries.isEmpty else {
            viewModel.log.warn("No prepared entries in selection — prepare them first", category: .dock)
            return
        }
        if entries.count == 1 {
            useEntryForDocking(entries[0])
        } else {
            viewModel.queueLigandsForBatchDocking(entries)
        }
        viewModel.log.success("Queued \(entries.count) entries for docking", category: .dock)
    }

    /// Full dominant-form preparation of one entry (add H → protonate at active pH → minimize → charges → conformers).
    func prepareSingleEntry(_ entry: LigandEntry) {
        _ = prep.prepare([entry], mode: .dominant)
    }

    func useEntryForDocking(_ entry: LigandEntry) {
        guard entry.hasPreparedStructure else {
            viewModel.log.warn("\(entry.name) needs a prepared 3D structure — prepare first", category: .molecule)
            return
        }
        let mol = Molecule(name: entry.name, atoms: entry.atoms, bonds: entry.bonds,
                           title: entry.smiles, smiles: entry.smiles)
        viewModel.docking.batchQueue = []
        viewModel.setLigandForDocking(mol, entryID: entry.id)
    }

    private func commitRename(entryID: UUID) {
        let newName = renamingText.trimmingCharacters(in: .whitespacesAndNewlines)
        renamingEntryID = nil
        guard !newName.isEmpty,
              let idx = db.entries.firstIndex(where: { $0.id == entryID }),
              db.entries[idx].name != newName else { return }
        db.rename(db.entries[idx], to: newName)
    }

    private func addAndPrepare(smiles: String, name: String) {
        db.addFromSMILES(smiles, name: name)
        if let entry = db.entries.last, entry.smiles == smiles {
            selectedIDs = [entry.id]
            prepareSingleEntry(entry)
        }
    }

    // MARK: - Prepare (Dominant Form) / Enumerate

    /// Prepare entries: add H → adjust protonation at target pH → minimize → charges → conformers,
    /// keeping the dominant (most populated) form of each, in place.
    func runPopulateAndPrepare(entries: [LigandEntry]) {
        _ = prep.prepare(entries, mode: .dominant)
    }

    /// Enumerate entries: full tautomer + protomer expansion at target pH. Inserts one new row
    /// per form after the original entry (which is kept as-is), then closes the sheet.
    func runEnumerate(entries: [LigandEntry]) {
        let run = prep.prepare(entries, mode: .enumerate)
        Task {
            _ = await run.value
            if showEnumerationSheet {
                showEnumerationSheet = false
                enumerationSheetEntries = []
            }
        }
    }

    func cancelPopulateAndPrepare() {
        prep.cancel()
    }
}

// MARK: - PastableTextField (NSViewRepresentable for reliable paste)

/// An `NSTextField` wrapper that reliably updates the binding on paste, drag-drop,
/// and programmatic text changes -- unlike SwiftUI's `TextField` which can miss
/// paste events until the next interaction.
struct PastableTextField: NSViewRepresentable {
    @Binding var text: String
    var placeholder: String = ""
    var font: NSFont = .systemFont(ofSize: 12)
    var onSubmit: (() -> Void)?

    func makeNSView(context: Context) -> NSTextField {
        let field = NSTextField()
        field.placeholderString = placeholder
        field.font = font
        field.isBordered = true
        field.isBezeled = true
        field.bezelStyle = .roundedBezel
        field.lineBreakMode = .byTruncatingTail
        field.cell?.isScrollable = false
        field.cell?.truncatesLastVisibleLine = true
        field.delegate = context.coordinator
        field.stringValue = text
        return field
    }

    func updateNSView(_ nsView: NSTextField, context: Context) {
        if nsView.stringValue != text {
            nsView.stringValue = text
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(text: $text, onSubmit: onSubmit)
    }

    final class Coordinator: NSObject, NSTextFieldDelegate {
        var text: Binding<String>
        var onSubmit: (() -> Void)?

        init(text: Binding<String>, onSubmit: (() -> Void)?) {
            self.text = text
            self.onSubmit = onSubmit
        }

        func controlTextDidChange(_ obj: Notification) {
            guard let field = obj.object as? NSTextField else { return }
            text.wrappedValue = field.stringValue
        }

        func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
            if commandSelector == #selector(NSResponder.insertNewline(_:)) {
                onSubmit?()
                return true
            }
            return false
        }
    }
}
