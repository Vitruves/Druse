// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Ligand Database View

/// Complete Studio Ligand Database Viewer:
/// - **1 Compound = 1 Row / 2D Tile** (protomers, tautomers & stereoisomers are nested as Chemical States, never duplicate sub-molecules)
/// - **Instant 2D depiction** upon import + **seamless 2D ↔ 3D / Split switch** (auto-switches to 3D right after Metal FastDG/MMFF94 prep)
/// - Dedicated **Chemical States (Protomers/Tautomers)** & **3D Conformers** panels inside the right-hand inspector
/// - Built-in **Studio Wash / Prepare** popover, quick SMILES add bar, file import, batch docking queue, and SDF export.
struct StudioLigandDatabaseView: LigandImporting {
    @Environment(AppViewModel.self) var viewModel
    @State var importPreview: ImportPreview?
    @State var showImportMapping = false
    @State var importFailure: String?

    enum DisplayStyle: String, CaseIterable, Identifiable {
        case table = "Table"
        case grid = "2D Grid"
        var id: String { rawValue }
    }

    enum FilterKind: String, CaseIterable, Identifiable {
        case all = "All"
        case ready3D = "3D Ready"
        case only2D = "2D Only"
        case lipinski = "Lipinski"
        var id: String { rawValue }
    }

    enum StageMode: String, CaseIterable, Identifiable {
        case twoD = "2D"
        case threeD = "3D"
        case split = "2D + 3D"
        var id: String { rawValue }
    }

    @State private var showChemDrawer = false
    @State private var showScaffoldAnalogSheet = false

    @State private var displayStyle: DisplayStyle = .table
    @State private var filterKind: FilterKind = .all
    @State private var searchText: String = ""

    @State private var newSMILES: String = ""
    @State private var newName: String = ""
    @State private var addError: String? = nil

    @State private var pendingDeletion: Set<UUID> = []
    @State private var confirmDeletion = false
    @State private var deletionTitle = ""
    @State private var selectedGroupID: UUID? = nil
    @State private var selectedStateID: UUID? = nil
    @State private var selectedConformerIndex: Int = 0
    @State private var stageMode: StageMode = .twoD
    @State private var autoSwitchTo3DGroupID: UUID? = nil

    @State private var showWashPopover = false
    @State private var washMode: LigandPrepMode = .enumerate
    @AppStorage("studio.ligdb.rowHeight") private var rowHeight: Double = 54

    private var show2DThumbnailInTable: Bool {
        rowHeight >= 42
    }

    private var allGroups: [CompoundGroup] {
        viewModel.ligandDB.compoundGroups
    }

    private var normalizedQuery: String {
        searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private func matchesFilter(_ group: CompoundGroup, query: String) -> Bool {
        switch filterKind {
        case .all:      break
        case .ready3D:  guard group.isPrepared else { return false }
        case .only2D:   guard !group.isPrepared else { return false }
        case .lipinski: guard group.descriptors?.lipinski == true else { return false }
        }
        return query.isEmpty || group.name.lowercased().contains(query)
            || group.displaySMILES.lowercased().contains(query)
            || group.sourceEntry.originalSMILES.lowercased().contains(query)
    }

    private var filteredGroups: [CompoundGroup] {
        let query = normalizedQuery
        if query.isEmpty && filterKind == .all { return allGroups }
        return allGroups.filter { matchesFilter($0, query: query) }
    }

    private var selectedGroup: CompoundGroup? {
        guard let id = selectedGroupID else { return nil }
        return allGroups.first { $0.id == id && matchesFilter($0, query: normalizedQuery) }
    }

    private var activeState: LigandEntry? {
        guard let group = selectedGroup else { return nil }
        if let sid = selectedStateID, let found = group.states.first(where: { $0.id == sid }) {
            return found
        }
        return group.dominantState
    }

    private var activeConformerEntries: [LigandDatabaseWindow.ConformerEntry] {
        guard let state = activeState else { return [] }
        if !state.conformers.isEmpty {
            return state.conformers.enumerated().map { idx, conf in
                LigandDatabaseWindow.ConformerEntry(
                    id: idx,
                    molecule: MoleculeData(
                        name: state.name,
                        title: state.smiles,
                        atoms: conf.atoms,
                        bonds: conf.bonds,
                        smiles: state.smiles
                    ),
                    energy: conf.energy
                )
            }
        } else if !state.atoms.isEmpty {
            return [
                LigandDatabaseWindow.ConformerEntry(
                    id: 0,
                    molecule: MoleculeData(
                        name: state.name,
                        title: state.smiles,
                        atoms: state.atoms,
                        bonds: state.bonds,
                        smiles: state.smiles
                    ),
                    energy: 0
                )
            ]
        }
        return []
    }

    private var prepService: LigandPreparationService {
        viewModel.ligandDB.preparation
    }

    var body: some View {
        let visibleGroups = filteredGroups
        VStack(spacing: 0) {
            topHeaderBar
            Divider()
            quickAddAndFilterBar
            Divider()

            // Main Split: Studio Compound Browser (left) | 2D/3D + States + Conformers Inspector (right)
            HStack(spacing: 0) {
                compoundBrowserPane(visibleGroups)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                Divider()

                compoundInspectorPane
                    .frame(width: 375)
                    .background(.ultraThinMaterial)
            }
        }
        .onAppear {
            if selectedGroupID == nil {
                selectedGroupID = allGroups.first?.id
            }
            syncStageForSelection(prefer3DIfReady: true)
        }
        .sheet(isPresented: $showImportMapping) {
            ImportMappingSheet(preview: $importPreview) { performMappedImport($0) }
        }
        .alert("Import failed", isPresented: Binding(get: { importFailure != nil }, set: { if !$0 { importFailure = nil } })) {
            Button("OK") { importFailure = nil }
        } message: { Text(importFailure ?? "") }
        .sheet(isPresented: $showChemDrawer) {
            ChemDrawerSheet(
                title: "Draw Molecule",
                initialSmiles: "",
                mode: .molecule
            ) { smiles, _ in
                guard !smiles.isEmpty else { return }
                newSMILES = smiles
                newName = "Drawn_\(allGroups.count + 1)"
                addSMILES(andPrepare: true)
            }
        }
        .sheet(isPresented: $showScaffoldAnalogSheet) {
            ScaffoldAnalogSheet()
                .environment(viewModel)
        }
        .onChange(of: visibleGroups.map(\.id), initial: true) { _, visible in
            if !visible.contains(where: { $0 == selectedGroupID }) {
                selectedGroupID = visible.first
            }
        }
        .confirmationDialog(deletionTitle, isPresented: $confirmDeletion, titleVisibility: .visible) {
            Button("Delete \(pendingDeletion.count) entries", role: .destructive) {
                let ids = pendingDeletion
                viewModel.docking.batchQueue.removeAll { ids.contains($0.id) }
                if let active = viewModel.activeLigandEntryID, ids.contains(active) {
                    viewModel.activeLigandEntryID = nil
                }
                viewModel.ligandDB.remove(ids: ids)
                pendingDeletion = []
            }
        }
        .onChange(of: selectedGroupID) { _, _ in
            selectedStateID = nil
            selectedConformerIndex = 0
            syncStageForSelection(prefer3DIfReady: false)
        }
        .onChange(of: selectedStateID) { _, _ in
            selectedConformerIndex = 0
            if let st = activeState, !st.hasPreparedStructure, stageMode == .threeD {
                stageMode = .twoD
            }
        }
        .onChange(of: prepService.isRunning) { wasRunning, isRunning in
            // Auto-switch to 3D when preparation finishes for the inspected compound!
            if wasRunning && !isRunning {
                if let targetID = autoSwitchTo3DGroupID,
                   selectedGroupID == targetID,
                   let grp = filteredGroups.first(where: { $0.id == targetID }),
                   grp.isPrepared {
                    selectedGroupID = grp.id
                    selectedStateID = grp.dominantState.id
                    selectedConformerIndex = 0
                    stageMode = .threeD
                }
                autoSwitchTo3DGroupID = nil
            }
        }
    }

    // MARK: - Top Header Bar

    private var topHeaderBar: some View {
        HStack(spacing: DS.Space.m) {
            StudioDragGripBadge()

            Image(systemName: "hexagon.fill")
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(DS.Color.ligand)
                .frame(width: 32, height: 32)
                .background(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .fill(DS.Color.ligand.opacity(0.15))
                )

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: DS.Space.s) {
                    Text("Ligand Database")
                        .font(DS.Font.stepTitle)
                    let readyCount = allGroups.filter(\.isPrepared).count
                    Text("\(allGroups.count) compound\(allGroups.count == 1 ? "" : "s") · \(readyCount) in 3D")
                        .font(DS.Font.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(DS.Color.controlFill))
                }
                Text("1 compound = 1 row · protomers, tautomers & 3D conformers grouped cleanly per molecule")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer(minLength: DS.Space.m)

            if prepService.isRunning {
                HStack(spacing: DS.Space.s) {
                    ProgressView().controlSize(.small)
                    Text("Preparing \(prepService.progress.current)/\(prepService.progress.total)…")
                        .font(DS.Font.secondary.monospacedDigit())
                    Button("Stop", role: .destructive) {
                        prepService.cancel()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(.horizontal, DS.Space.m)
                .padding(.vertical, 4)
                .background(Capsule().fill(DS.Color.accentSoft))
            }

            // Single unified Studio Ligand Preparation control (Wash / Protomers / Stereo / 3D Conformers)
            Button {
                showWashPopover.toggle()
            } label: {
                Label("Prepare…", systemImage: "wand.and.stars")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .popover(isPresented: $showWashPopover, arrowEdge: .bottom) {
                washPopoverContent
            }

            Button {
                importLigandFiles()
            } label: {
                Label("Import…", systemImage: "doc.badge.plus")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button {
                viewModel.ligandDB.exportSDF()
            } label: {
                Label("Export SDF", systemImage: "square.and.arrow.up")
                    .font(DS.Font.secondary.weight(.medium))
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(allGroups.filter(\.isPrepared).isEmpty)

            Menu {
                Button("Draw Molecule…") { showChemDrawer = true }
                Button("Generate Scaffold Analogs…") { showScaffoldAnalogSheet = true }
                Divider()
                Button("Save Database") { _ = viewModel.ligandDB.save() }
                Button("Load Saved Database") { _ = viewModel.ligandDB.load() }
                Divider()
                Button("Load 3 Sample Drugs") { loadSampleDrugs() }
                Divider()
                Button("Clear All Compounds", role: .destructive) {
                    deletionTitle = "Delete every compound and all associated states?"
                    pendingDeletion = Set(viewModel.ligandDB.entries.map(\.id))
                    confirmDeletion = true
                }
            } label: {
                Image(systemName: "ellipsis.circle")
                    .font(.system(size: 14))
                    .foregroundStyle(.secondary)
                    .frame(width: 24, height: 24)
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 24, height: 24)
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.m)
    }

    // MARK: - Quick Add SMILES + Filters Bar

    private var quickAddAndFilterBar: some View {
        VStack(spacing: DS.Space.s) {
            HStack(spacing: DS.Space.s) {
                TextField("Paste SMILES (e.g. CC(=O)Oc1ccccc1C(=O)O)", text: $newSMILES)
                    .textFieldStyle(.roundedBorder)
                    .font(DS.Font.mono)
                    .onSubmit { addSMILES(andPrepare: false) }

                TextField("Name (optional)", text: $newName)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 150)
                    .onSubmit { addSMILES(andPrepare: false) }

                Button {
                    addSMILES(andPrepare: false)
                } label: {
                    Label("Add", systemImage: "plus")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(newSMILES.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            if let addError {
                HStack {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(DS.Color.danger)
                    Text(addError)
                        .font(DS.Font.caption)
                        .foregroundStyle(DS.Color.danger)
                    Spacer()
                }
            }

            HStack(spacing: DS.Space.m) {
                // Filter segmented pills
                Picker("Filter", selection: $filterKind) {
                    ForEach(FilterKind.allCases) { f in
                        Text(f.rawValue).tag(f)
                    }
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()

                DSSearchField(text: $searchText, prompt: "Search name or SMILES…", accessibilityID: "studio.ligandSearch")
                    .frame(width: 260)

                Spacer(minLength: DS.Space.s)

                // Table vs 2D Grid switch
                Picker("Display", selection: $displayStyle) {
                    Label("Table", systemImage: "list.bullet").tag(DisplayStyle.table)
                    Label("2D Grid", systemImage: "square.grid.2x2").tag(DisplayStyle.grid)
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()
            }
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.s)
        .background(DS.Color.cardFill)
    }

    // MARK: - Left Pane: Compound Browser (Table or 2D Tile Grid)

    @ViewBuilder
    private func compoundBrowserPane(_ filteredGroups: [CompoundGroup]) -> some View {
        if filteredGroups.isEmpty {
            VStack(spacing: DS.Space.m) {
                Image(systemName: allGroups.isEmpty ? "hexagon" : "magnifyingglass")
                    .font(.system(size: 32))
                    .foregroundStyle(.tertiary)
                Text(allGroups.isEmpty ? "No Compounds in Database" : "No Matching Compounds")
                    .font(DS.Font.sectionTitle)
                Text(allGroups.isEmpty
                     ? "Paste a SMILES above, import an .sdf/.smi/.csv file, or load sample drug molecules."
                     : "Clear the search or filter to see all \(allGroups.count) compound(s).")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 340)

                if allGroups.isEmpty {
                    HStack(spacing: DS.Space.s) {
                        Button("Import File…") { importLigandFiles() }
                            .buttonStyle(.bordered)
                        Button("Load 3 Sample Drugs") { loadSampleDrugs() }
                            .buttonStyle(.borderedProminent)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if displayStyle == .table {
            compoundTableView(filteredGroups)
        } else {
            compound2DGridView(filteredGroups)
        }
    }

    private func compoundTableView(_ filteredGroups: [CompoundGroup]) -> some View {
        let h = CGFloat(min(max(rowHeight, 28), 88))
        let show2D = show2DThumbnailInTable
        let thumbH = max(32, h - 8)
        let thumbW = min(104, thumbH * 1.48)

        return VStack(spacing: 0) {
            // Sticky table header
            HStack(spacing: DS.Space.m) {
                Text("#").frame(width: 24, alignment: .leading)
                if show2D {
                    Text("2D").frame(width: thumbW, alignment: .leading)
                }
                Text("COMPOUND").frame(minWidth: 150, maxWidth: .infinity, alignment: .leading)
                Text("STATUS").frame(width: 72, alignment: .leading)
                Text("STATES").frame(width: 74, alignment: .leading)
                Text("CONFS").frame(width: 48, alignment: .leading)
                Text("MW").frame(width: 48, alignment: .trailing)
                Text("LOGP").frame(width: 42, alignment: .trailing)
                Text("TPSA").frame(width: 44, alignment: .trailing)
                Text("RO5").frame(width: 32, alignment: .center)
            }
            .font(.system(size: 9.5, weight: .bold))
            .foregroundStyle(.secondary)
            .padding(.horizontal, DS.Space.l)
            .padding(.vertical, 6)
            .background(DS.Color.cardFill)

            Divider()

            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(Array(filteredGroups.enumerated()), id: \.element.id) { idx, group in
                        let isSelected = selectedGroupID == group.id
                        let isActiveDock = group.allEntryIDs.contains(where: { $0 == viewModel.activeLigandEntryID })

                        Button {
                            selectedGroupID = group.id
                        } label: {
                            HStack(spacing: DS.Space.m) {
                                Text("\(idx + 1)")
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 24, alignment: .leading)

                                if show2D {
                                    LigandDepictionView(smiles: group.displaySMILES, compact: true)
                                        .frame(width: thumbW, height: thumbH)
                                }

                                VStack(alignment: .leading, spacing: show2D ? 2 : 0) {
                                    HStack(spacing: 5) {
                                        Text(group.name)
                                            .font(DS.Font.secondary.weight(.semibold))
                                            .lineLimit(1)
                                        if isActiveDock {
                                            Text("ACTIVE")
                                                .font(.system(size: 8.5, weight: .bold))
                                                .foregroundStyle(DS.Color.accentOnFill)
                                                .padding(.horizontal, 5)
                                                .padding(.vertical, 1)
                                                .background(Capsule().fill(DS.Color.accent))
                                        }
                                    }
                                    if show2D {
                                        Text(group.displaySMILES)
                                            .font(DS.Font.monoSmall)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(1)
                                    }
                                }
                                .frame(minWidth: 150, maxWidth: .infinity, alignment: .leading)

                                statusPill(for: group)
                                    .frame(width: 72, alignment: .leading)

                                statesPill(for: group)
                                    .frame(width: 74, alignment: .leading)

                                Text(group.totalConformers > 0 ? "\(group.totalConformers)" : "—")
                                    .font(DS.Font.monoSmall.weight(.medium))
                                    .foregroundStyle(group.totalConformers > 0 ? .primary : .tertiary)
                                    .frame(width: 48, alignment: .leading)

                                Text(group.descriptors.map { String(format: "%.0f", $0.molecularWeight) } ?? "—")
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 48, alignment: .trailing)

                                Text(group.descriptors?.logPText ?? "—")
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 42, alignment: .trailing)

                                Text(group.descriptors.map { String(format: "%.0f", $0.tpsa) } ?? "—")
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 44, alignment: .trailing)

                                Group {
                                    if let d = group.descriptors {
                                        Image(systemName: d.lipinski ? "checkmark.circle.fill" : "xmark.circle")
                                            .foregroundStyle(d.lipinski ? DS.Color.success : DS.Color.warning)
                                            .font(.system(size: 11.5))
                                    } else {
                                        Text("—").foregroundStyle(.tertiary)
                                    }
                                }
                                .frame(width: 32, alignment: .center)
                            }
                            .padding(.horizontal, DS.Space.l)
                            .frame(height: h)
                            .background(isSelected ? DS.Color.accentSoft : Color.clear)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)

                        Divider().opacity(0.45)
                    }
                }
            }

            Divider()

            // Bottom table footer: Row-Height slider (hides 2D depiction automatically below 42pt)
            HStack(spacing: DS.Space.m) {
                Text("\(filteredGroups.count) of \(allGroups.count) compound\(allGroups.count == 1 ? "" : "s")")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)

                Spacer()

                HStack(spacing: DS.Space.s) {
                    Image(systemName: "text.justify")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                    Text("Row Height")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Slider(value: $rowHeight, in: 28...88, step: 2)
                        .accessibilityIdentifier("studio.rowHeight")
                        .frame(width: 120)
                        .controlSize(.small)
                    Text("\(Int(rowHeight)) pt")
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .frame(width: 36, alignment: .trailing)
                    Text(show2D ? "2D On" : "Compact (2D Off)")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(show2D ? DS.Color.accent : .secondary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1.5)
                        .background(Capsule().fill(show2D ? DS.Color.accentSoft : DS.Color.controlFill))
                        .frame(width: 104, alignment: .trailing)
                }
            }
            .padding(.horizontal, DS.Space.l)
            .frame(height: 30)
            .background(DS.Color.cardFill)
        }
    }

    private func compound2DGridView(_ filteredGroups: [CompoundGroup]) -> some View {
        ScrollView {
            LazyVGrid(
                columns: [GridItem(.adaptive(minimum: 185, maximum: 230), spacing: DS.Space.m)],
                spacing: DS.Space.m
            ) {
                ForEach(filteredGroups) { group in
                    let isSelected = selectedGroupID == group.id
                    Button {
                        selectedGroupID = group.id
                    } label: {
                        VStack(alignment: .leading, spacing: DS.Space.s) {
                            LigandDepictionView(smiles: group.displaySMILES, compact: false)
                                .frame(height: 112)

                            HStack(spacing: 4) {
                                Text(group.name)
                                    .font(DS.Font.label.weight(.semibold))
                                    .lineLimit(1)
                                Spacer()
                                statusPill(for: group)
                            }

                            HStack(spacing: DS.Space.xs) {
                                statesPill(for: group)
                                if group.totalConformers > 0 {
                                    Text("\(group.totalConformers) confs")
                                        .font(.system(size: 9.5, weight: .medium))
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                if let d = group.descriptors {
                                    Text("MW \(Int(d.molecularWeight))")
                                        .font(DS.Font.monoSmall)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                        .padding(DS.Space.s)
                        .background(
                            RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                                .fill(isSelected ? DS.Color.accentSoft : DS.Color.cardFill)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                                .strokeBorder(isSelected ? DS.Color.accent : DS.Color.hairline, lineWidth: isSelected ? 1.5 : 0.75)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(DS.Space.l)
        }
    }

    // MARK: - Right Pane: Studio Compound Inspector (2D <-> 3D Stage + States + Conformers)

    @ViewBuilder
    private var compoundInspectorPane: some View {
        if let group = selectedGroup, let state = activeState {
            VStack(spacing: 0) {
                // Inspector header
                HStack(spacing: DS.Space.s) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(group.name)
                            .font(DS.Font.sectionTitle)
                            .lineLimit(1)
                        Text(state.hasPreparedStructure
                             ? "3D Ready · \(group.stateCount) state\(group.stateCount == 1 ? "" : "s") · \(group.totalConformers) conformer\(group.totalConformers == 1 ? "" : "s")"
                             : "2D structure — prepare to generate 3D conformers")
                            .font(DS.Font.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button(role: .destructive) {
                        deletionTitle = "Delete \(group.name) and its associated states?"
                        pendingDeletion = group.allEntryIDs
                        confirmDeletion = true
                    } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 12))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .accessibilityIdentifier("studio.deleteGroup")
                    .help("Delete compound and all its protomer/tautomer states")
                }
                .padding(.horizontal, DS.Space.l)
                .padding(.vertical, DS.Space.m)

                Divider()

                GeometryReader { geo in
                    ScrollView(.vertical) {
                        VStack(alignment: .leading, spacing: 10) {
                            // 1. Unified 2D <-> 3D Stage
                            structureStageCard(group: group, state: state)

                            // 2. Studio Chemical States (Protomers / Tautomers / Stereoisomers)
                            chemicalStatesCard(group: group, active: state)

                            // 3. Studio 3D Conformers (for selected state)
                            conformersCard(group: group, state: state)

                            // 4. Descriptors & pKa Sites
                            if let desc = state.descriptors ?? group.descriptors {
                                descriptorsCard(desc, pkaSites: state.predictedPKaSites)
                            }
                        }
                        .padding(.horizontal, DS.Space.l)
                        .padding(.vertical, DS.Space.m)
                        .frame(width: geo.size.width, alignment: .leading)
                    }
                }

                Divider()

                // Inspector Footer CTA: Send to Docking / Batch Queue
                HStack(spacing: DS.Space.s) {
                    Button {
                        queueGroupForBatch(group)
                    } label: {
                        Label("Queue Batch", systemImage: "square.stack.3d.up")
                            .font(DS.Font.secondary.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(!group.isPrepared)

                    Button {
                        useStateForDocking(state, groupName: group.name)
                    } label: {
                        Label("Use for Docking", systemImage: "scope")
                            .font(DS.Font.secondary.weight(.semibold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(!state.hasPreparedStructure)
                }
                .padding(.horizontal, DS.Space.l)
                .padding(.vertical, DS.Space.m)
            }
        } else {
            VStack(spacing: DS.Space.s) {
                Image(systemName: "cube.transparent")
                    .font(.title)
                    .foregroundStyle(.tertiary)
                Text("Select a Compound")
                    .font(DS.Font.sectionTitle)
                    .foregroundStyle(.secondary)
                Text("Inspect 2D/3D structure, protomers, tautomers and conformers here.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.tertiary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 240)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    // MARK: - 1. Unified 2D / 3D Stage Card

    private func structureStageCard(group: CompoundGroup, state: LigandEntry) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Picker("Stage Mode", selection: $stageMode) {
                    ForEach(StageMode.allCases) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()

                Spacer()

                if !state.hasPreparedStructure {
                    Text("2D only")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                } else {
                    Text(stageMode == .twoD ? "Switch to 3D to rotate" : "Drag to rotate")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Group {
                switch stageMode {
                case .twoD:
                    LigandDepictionView(smiles: state.smiles, compact: false)
                case .threeD:
                    LigandMini3DView(
                        entryID: state.id,
                        atoms: state.atoms,
                        bonds: state.bonds,
                        conformers: activeConformerEntries,
                        selectedConformerIndex: $selectedConformerIndex,
                        isPreparing: prepService.isRunning,
                        onPrepare: { prepareSingleGroup(group, mode: washMode) }
                    )
                    .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                            .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
                    )
                case .split:
                    HStack(spacing: DS.Space.s) {
                        LigandDepictionView(smiles: state.smiles, compact: false)
                            .frame(maxWidth: .infinity)
                        LigandMini3DView(
                            entryID: state.id,
                            atoms: state.atoms,
                            bonds: state.bonds,
                            conformers: activeConformerEntries,
                            selectedConformerIndex: $selectedConformerIndex,
                            isPreparing: prepService.isRunning,
                            onPrepare: { prepareSingleGroup(group, mode: washMode) }
                        )
                        .frame(maxWidth: .infinity)
                        .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
                        )
                    }
                }
            }
            .frame(height: 212)
        }
    }

    // MARK: - 2. Studio Chemical States Card (Protomers / Tautomers / Stereo)

    private func chemicalStatesCard(group: CompoundGroup, active: LigandEntry) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Label("Chemical States (pH \(String(format: "%.1f", prepService.settings.pH)))", systemImage: "point.3.connected.trianglepath.dotted")
                    .font(DS.Font.label.weight(.semibold))
                Spacer()
                Text("\(group.stateCount) state\(group.stateCount == 1 ? "" : "s")")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
            }

            VStack(spacing: 4) {
                ForEach(Array(group.states.enumerated()), id: \.element.id) { idx, st in
                    let isSelected = st.id == active.id
                    let charge = st.atoms.reduce(0) { $0 + $1.formalCharge }
                    let popPct = (st.populationWeight ?? (idx == 0 ? 1.0 : 0.0)) * 100.0
                    let confs = max(st.conformerCount, st.conformers.count)

                    Button {
                        selectedStateID = st.id
                    } label: {
                        HStack(spacing: DS.Space.s) {
                            Image(systemName: isSelected ? "largecircle.fill.circle" : "circle")
                                .font(.system(size: 11))
                                .foregroundStyle(isSelected ? DS.Color.accent : .secondary)

                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 5) {
                                    Text(st.formKind?.label ?? (idx == 0 ? "Dominant" : "State \(idx + 1)"))
                                        .font(DS.Font.secondary.weight(.semibold))
                                    if charge != 0 {
                                        Text(charge > 0 ? "+\(charge)" : "\(charge)")
                                            .font(.system(size: 9, weight: .bold))
                                            .foregroundStyle(charge > 0 ? DS.Color.info : DS.Color.danger)
                                            .padding(.horizontal, 4)
                                            .padding(.vertical, 0.5)
                                            .background(Capsule().fill((charge > 0 ? DS.Color.info : DS.Color.danger).opacity(0.15)))
                                    }
                                    if let dE = st.relativeEnergy {
                                        Text(dE < 0.01 ? "0.00 kcal" : String(format: "+%.2f kcal", dE))
                                            .font(DS.Font.monoSmall)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                // Population bar
                                if st.populationWeight != nil {
                                    GeometryReader { geo in
                                        ZStack(alignment: .leading) {
                                            Capsule().fill(DS.Color.controlFill)
                                            Capsule()
                                                .fill(isSelected ? DS.Color.accent : DS.Color.success.opacity(0.7))
                                                .frame(width: max(4, geo.size.width * CGFloat(min(max(popPct / 100.0, 0), 1))))
                                        }
                                    }
                                    .frame(height: 4)
                                }
                            }

                            Spacer(minLength: 4)

                            VStack(alignment: .trailing, spacing: 1) {
                                if st.populationWeight != nil {
                                    Text(String(format: "%.0f%%", popPct))
                                        .font(DS.Font.monoSmall.weight(.semibold))
                                }
                                Text(confs > 0 ? "\(confs) confs" : "2D")
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, 6)
                        .background(
                            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                .fill(isSelected ? DS.Color.accentSoft : DS.Color.cardFill)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                .strokeBorder(isSelected ? DS.Color.accent.opacity(0.7) : DS.Color.hairline, lineWidth: 0.75)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    // MARK: - 3. Studio 3D Conformers Card (for selected state)

    private func conformersCard(group: CompoundGroup, state: LigandEntry) -> some View {
        let confs = activeConformerEntries
        let minE = confs.map(\.energy).min() ?? 0

        return VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Label("3D Conformers (\(confs.count))", systemImage: "cube")
                    .font(DS.Font.label.weight(.semibold))
                Spacer()
                if confs.isEmpty {
                    Text("Use Prepare… above")
                        .font(DS.Font.caption)
                        .foregroundStyle(.tertiary)
                } else {
                    Text("Metal GPU")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
            }

            if confs.isEmpty {
                Text("No 3D conformers yet — click Prepare… above to embed & MMFF94-minimize on Metal GPU.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: DS.Space.xs) {
                        ForEach(Array(confs.enumerated()), id: \.element.id) { idx, c in
                            let active = selectedConformerIndex == idx
                            let delta = max(0, c.energy - minE)
                            Button {
                                selectedConformerIndex = idx
                                if stageMode == .twoD { stageMode = .threeD }
                            } label: {
                                VStack(spacing: 1) {
                                    Text("#\(idx + 1)")
                                        .font(.system(size: 10, weight: .bold).monospacedDigit())
                                    Text(delta < 0.01 ? "0.00" : String(format: "+%.1f", delta))
                                        .font(.system(size: 9).monospacedDigit())
                                        .foregroundStyle(active ? DS.Color.accentOnFill.opacity(0.9) : .secondary)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 5)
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
            }
        }
    }

    // MARK: - 4. Descriptors & pKa Sites Card

    private func descriptorsCard(_ d: LigandDescriptors, pkaSites: [PredictedPKaSite]) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            Text("Molecular Descriptors")
                .font(DS.Font.label.weight(.semibold))

            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: DS.Space.xs), count: 4), spacing: DS.Space.xs) {
                propCell("MW", String(format: "%.1f", d.molecularWeight))
                propCell("SlogP", d.logPText)
                propCell("TPSA", String(format: "%.0f Å²", d.tpsa))
                propCell("HBD/HBA", "\(d.hbd) / \(d.hba)")
                propCell("RotB", "\(d.rotatableBonds)")
                propCell("Rings", "\(d.rings) (\(d.aromaticRings) Ar)")
                propCell("Fsp3", String(format: "%.2f", d.fractionCSP3))
                propCell("Ro5", d.lipinski ? "Pass" : "Fail", tint: d.lipinski ? DS.Color.success : DS.Color.warning)
            }

            if !pkaSites.isEmpty {
                HStack(spacing: DS.Space.xs) {
                    Text("pKa:")
                        .font(DS.Font.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 4) {
                            ForEach(pkaSites) { site in
                                Text("\(site.isAcid ? "Acid" : "Base") \(String(format: "%.1f", site.pKa))")
                                    .font(.system(size: 9.5, weight: .medium).monospacedDigit())
                                    .foregroundStyle(site.isAcid ? DS.Color.danger : DS.Color.info)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Capsule().fill((site.isAcid ? DS.Color.danger : DS.Color.info).opacity(0.14)))
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Studio Wash / Prepare Popover

    private var washPopoverContent: some View {
        @Bindable var prep = prepService
        return VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack {
                Label("Ligand Wash & 3D Prep", systemImage: "wand.and.stars")
                    .font(DS.Font.sectionTitle)
                Spacer()
                Text("Metal GPU")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundStyle(DS.Color.accent)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(DS.Color.accentSoft))
            }

            Picker("Mode", selection: $washMode) {
                Text("Enumerate").tag(LigandPrepMode.enumerate)
                Text("Dominant").tag(LigandPrepMode.dominant)
                Text("Basic").tag(LigandPrepMode.basic)
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            Text(washMode.summary)
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2, reservesSpace: true)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    if washMode != .basic {
                        HStack {
                            Text("Target pH")
                            Spacer()
                            Slider(value: $prep.settings.pH, in: LigandPrepSettings.pHRange, step: 0.1)
                                .frame(width: 145)
                            Text(String(format: "%.1f", prep.settings.pH))
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .frame(width: 34, alignment: .trailing)
                        }

                        HStack {
                            Text("pKa Window (±)")
                            Spacer()
                            Slider(value: $prep.settings.pkaThreshold, in: 0.5...5.0, step: 0.5)
                                .frame(width: 145)
                            Text(String(format: "±%.1f", prep.settings.pkaThreshold))
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .frame(width: 34, alignment: .trailing)
                        }

                        HStack {
                            Text("pKa Engine")
                            Spacer()
                            Picker("pKa", selection: $prep.settings.pkaMethod) {
                                ForEach(PKaMethod.allCases, id: \.self) { m in
                                    Text(m.rawValue).tag(m)
                                }
                            }
                            .pickerStyle(.segmented)
                            .controlSize(.small)
                            .labelsHidden()
                            .fixedSize()
                        }

                        HStack {
                            Text("Stereoisomers")
                            Spacer()
                            Picker("Stereo", selection: $prep.settings.stereoMode) {
                                Text("Unassigned").tag(StereoPrepMode.unassigned)
                                Text("All").tag(StereoPrepMode.all)
                                Text("Off").tag(StereoPrepMode.off)
                            }
                            .pickerStyle(.segmented)
                            .controlSize(.small)
                            .labelsHidden()
                            .fixedSize()
                        }

                        if prep.settings.stereoMode != .off {
                            Stepper("Max Stereoisomers: \(prep.settings.maxStereoisomers)", value: $prep.settings.maxStereoisomers, in: 1...64)
                        }

                        Stepper("Max Protomers: \(prep.settings.maxProtomers)", value: $prep.settings.maxProtomers, in: 1...32)
                        Stepper("Max Tautomers: \(prep.settings.maxTautomers)", value: $prep.settings.maxTautomers, in: 1...32)
                        Stepper("Conformers / State: \(prep.settings.conformersPerForm)", value: $prep.settings.conformersPerForm, in: 1...200)
                        Stepper("Macrocycle Confs: \(prep.settings.macrocycleConformers)", value: $prep.settings.macrocycleConformers, in: 10...200, step: 10)

                        HStack {
                            Text("Energy Window")
                            Spacer()
                            Slider(value: $prep.settings.energyCutoff, in: 2...30, step: 1)
                                .frame(width: 135)
                            Text("\(Int(prep.settings.energyCutoff)) kcal")
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .frame(width: 46, alignment: .trailing)
                        }

                        HStack {
                            Text("Min Population")
                            Spacer()
                            Slider(value: $prep.settings.minPopulationPercent, in: 0...25, step: 0.5)
                                .frame(width: 135)
                            Text(String(format: "%.1f%%", prep.settings.minPopulationPercent))
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .frame(width: 46, alignment: .trailing)
                        }
                    } else {
                        Toggle("Add Explicit Hydrogens", isOn: $prep.settings.addHydrogens)
                        Toggle("MMFF94 Minimization (Metal GPU)", isOn: $prep.settings.minimize)
                        Toggle("Assign Gasteiger Partial Charges", isOn: $prep.settings.computeCharges)
                    }
                }
                .font(DS.Font.secondary)
            }
            .frame(maxHeight: 330)

            Divider()

            HStack(spacing: DS.Space.s) {
                if let group = selectedGroup {
                    Button("Prep Selected") {
                        showWashPopover = false
                        prepareSingleGroup(group, mode: washMode)
                    }
                    .font(DS.Font.secondary.weight(.medium))
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(prep.isRunning)
                }
                Spacer()
                Button("Prepare All (\(allGroups.count))") {
                    showWashPopover = false
                    prepareGroups(allGroups, mode: washMode)
                }
                .font(DS.Font.secondary.weight(.semibold))
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(allGroups.isEmpty || prep.isRunning)
            }
        }
        .padding(DS.Space.l)
        .frame(width: 410)
    }

    // MARK: - Badges & Cells

    private func statusPill(for group: CompoundGroup) -> some View {
        let (text, color): (String, Color) = group.isPrepared
            ? ("3D Ready", DS.Color.success)
            : (group.hasError ? ("Failed", DS.Color.danger) : ("2D Only", DS.Color.warning))
        return Text(text)
            .font(.system(size: 9.5, weight: .semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(color.opacity(0.14)))
    }

    private func statesPill(for group: CompoundGroup) -> some View {
        let label = group.stateCount == 1 ? "1 state" : "\(group.stateCount) states"
        let color: Color = group.stateCount > 1 ? DS.Color.pocket : .secondary
        return Text(label)
            .font(.system(size: 9.5, weight: .semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(group.stateCount > 1 ? DS.Color.pocket.opacity(0.14) : DS.Color.controlFill))
    }

    private func propCell(_ label: String, _ value: String, tint: Color? = nil) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
            Text(value)
                .font(DS.Font.monoSmall.weight(.semibold))
                .foregroundStyle(tint ?? .primary)
                .lineLimit(1)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous).fill(DS.Color.controlFill))
    }

    // MARK: - Actions

    private func addSMILES(andPrepare: Bool) {
        let smi = newSMILES.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !smi.isEmpty else { return }
        guard let descriptors = RDKitBridge.computeDescriptors(smiles: smi) else {
            addError = "Invalid SMILES — could not parse molecule."
            return
        }
        addError = nil
        let trimmedName = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = trimmedName.isEmpty ? "Compound_\(allGroups.count + 1)" : trimmedName
        viewModel.ligandDB.add(LigandEntry(name: name, smiles: smi, descriptors: descriptors))
        newSMILES = ""
        newName = ""

        if let added = allGroups.last {
            selectedGroupID = added.id
            selectedStateID = added.dominantState.id
            stageMode = .twoD
            if andPrepare {
                prepareSingleGroup(added, mode: washMode)
            }
        }
    }

    private func prepareSingleGroup(_ group: CompoundGroup, mode: LigandPrepMode) {
        autoSwitchTo3DGroupID = group.id
        _ = prepService.prepare([group.sourceEntry], mode: mode)
    }

    private func prepareGroups(_ groups: [CompoundGroup], mode: LigandPrepMode) {
        if let first = selectedGroup ?? groups.first {
            autoSwitchTo3DGroupID = first.id
        }
        _ = prepService.prepare(groups.map(\.sourceEntry), mode: mode)
    }

    private func useStateForDocking(_ state: LigandEntry, groupName: String) {
        let mol = Molecule(
            name: groupName,
            atoms: state.atoms,
            bonds: state.bonds,
            title: state.smiles,
            smiles: state.smiles
        )
        viewModel.docking.batchQueue = []
        viewModel.setLigandForDocking(mol, entryID: state.id)
        if state.conformers.indices.contains(selectedConformerIndex) {
            viewModel.switchConformer(to: selectedConformerIndex)
        }
    }

    private func queueGroupForBatch(_ group: CompoundGroup) {
        let readyStates = group.states.filter(\.hasPreparedStructure)
        guard !readyStates.isEmpty else { return }
        viewModel.queueLigandsForBatchDocking(readyStates)
    }

    private func importLigandFiles() {
        let panel = NSOpenPanel()
        panel.title = "Import Ligands (.smi, .csv, .sdf, .mol, .mol2)"
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [
            UTType(filenameExtension: "smi") ?? .plainText,
            UTType(filenameExtension: "csv") ?? .commaSeparatedText,
            UTType(filenameExtension: "sdf") ?? .data,
            UTType(filenameExtension: "mol") ?? .data,
            UTType(filenameExtension: "mol2") ?? .data
        ]
        guard panel.runModal() == .OK else { return }
        let urls = panel.urls
        if let file = urls.first, urls.count == 1 {
            handleDroppedLigandFile(url: file)
            return
        }
        // Multi-file import keeps automatic column detection and publishes one batch.
        let base = viewModel.ligandDB.count
        Task {
            do {
                let imported = try await Task.detached(priority: .userInitiated) {
                    var entries: [LigandEntry] = []
                    for url in urls {
                        switch url.pathExtension.lowercased() {
                        case "smi", "smiles":
                            entries += try LigandDatabase.readSMIFile(url, baseIndex: base + entries.count)
                        case "csv", "tsv":
                            entries += try LigandDatabase.readTableFile(url, options: .init(), baseIndex: base + entries.count)
                        default:
                            entries += try LigandDatabase.readStructureFile(url, coordinatesArePrepared: false)
                        }
                    }
                    return entries
                }.value
                guard !imported.isEmpty else { throw LigandImportError(message: "No readable entries") }
                viewModel.ligandDB.batchMutate { $0.append(contentsOf: imported) }
            } catch { importFailure = error.localizedDescription }
        }
    }

    private func loadSampleDrugs() {
        let samples: [(String, String)] = [
            ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            ("(S)-Ibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
            ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1")
        ]
        for (name, smi) in samples {
            viewModel.ligandDB.addFromSMILES(smi, name: name)
        }
        selectedGroupID = allGroups.first?.id
        stageMode = .twoD
    }

    private func syncStageForSelection(prefer3DIfReady: Bool) {
        guard let st = activeState else {
            stageMode = .twoD
            return
        }
        if st.hasPreparedStructure {
            if prefer3DIfReady { stageMode = .threeD }
        } else {
            stageMode = .twoD
        }
    }
}
