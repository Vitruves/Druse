// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import simd

/// Studio unified Pharmacophore & Scaffold Constraint Designer modal.
///
/// Solves the workflow ambiguity of docking pharmacophore constraints with two crystal-clear tabs:
///   1. **Scaffold 2D Designer**: Draw a scaffold (Ketcher), pick a ligand, compute an MCS, or paste SMILES —
///      then select a preferred interaction brush (H-Bond Donor, Acceptor, π-Stacking, Hydrophobic,
///      Salt Bridge, Halogen, Metal) and click any atom/ring on the 2D canvas to place it.
///      Automatically anchors generated 3D scaffold coordinates into the active binding-site box.
///   2. **Active & 3D Pocket**: View, toggle, edit or clear all active GPU docking constraints, and
///      add receptor-residue interaction constraints directly from pocket residues.
struct StudioPharmacophoreModal: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss

    var onClose: (() -> Void)? = nil

    enum ModalTab: String, CaseIterable, Identifiable {
        case designer = "Scaffold 2D Designer"
        case active = "Active & 3D Pocket"
        var id: String { rawValue }
    }

    enum SourceMode: String, CaseIterable, Identifiable {
        case draw = "Draw"
        case ligand = "Ligand"
        case mcs = "MCS"
        case smiles = "SMILES"
        var id: String { rawValue }
    }

    enum BrushMode: Hashable, Identifiable {
        case auto
        case specific(ConstraintInteractionType)

        var id: String {
            switch self {
            case .auto: return "auto"
            case .specific(let t): return t.rawValue
            }
        }

        var shortLabel: String {
            switch self {
            case .auto: return "Auto"
            case .specific(let t):
                switch t {
                case .hbondDonor: return "Don"
                case .hbondAcceptor: return "Acc"
                case .piStacking: return "Aro"
                case .hydrophobic: return "Hyd"
                case .saltBridge: return "Ion"
                case .halogen: return "Hal"
                case .metalCoordination: return "Met"
                }
            }
        }

        var fullLabel: String {
            switch self {
            case .auto: return "Auto-Suggest"
            case .specific(let t): return t.rawValue
            }
        }

        var icon: String {
            switch self {
            case .auto: return "wand.and.stars"
            case .specific(let t): return t.icon
            }
        }

        var tint: Color {
            switch self {
            case .auto: return DS.Color.accent
            case .specific(let t): return t.dsColor
            }
        }

        static var allBrushes: [BrushMode] {
            [.auto] + ConstraintInteractionType.allCases.map { .specific($0) }
        }
    }

    struct DraftFeature: Identifiable {
        let id = UUID()
        var name: String
        var type: ConstraintInteractionType
        var atomIndices: [Int]
        var isEssential: Bool = true
        var radius: Float = 1.5
        var softPenalty: Float = 10.0
    }

    // Navigation
    @State private var activeTab: ModalTab = .designer
    @State private var sourceMode: SourceMode = .draw
    @State private var brushMode: BrushMode = .specific(.hbondDonor)

    // Draw / Source state
    @State private var drawerController = ChemDrawerController()
    @State private var activeSmiles: String = ""
    @State private var drawnSmarts: String = ""
    @State private var drawLockedForAnnotation: Bool = false
    @State private var smilesInput: String = ""
    @State private var selectedEntryID: UUID? = nil

    // MCS state
    @State private var selectedForMCS: Set<UUID> = []
    @State private var mcsSmarts: String? = nil
    @State private var mcsMatchedAtoms: Set<Int> = []
    @State private var showOnlyScaffold: Bool = true
    @State private var isFindingMCS: Bool = false

    // 2D Canvas & Features
    @State private var coords2D: RDKitBridge.Coords2D? = nil
    @State private var features: [DraftFeature] = []
    @State private var selectedFeatureID: UUID? = nil
    @State private var pendingMultiSelect: [Int] = []
    @State private var hoveredAtom: Int? = nil
    @State private var sourceRevision = 0
    @State private var isDetecting: Bool = false
    @State private var errorMessage: String? = nil
    @State private var replaceExistingOnApply: Bool = false
    @State private var anchorToPocketCenter: Bool = true
    @State private var applyBannerMessage: String? = nil

    // 3D Pocket Residue quick-add state
    @State private var residueSearch: String = ""
    @State private var selectedResidueIndex: Int? = nil
    @State private var residueInteractionType: ConstraintInteractionType = .hbondAcceptor
    @State private var residueHard: Bool = false
    @State private var residueDistance: Float = 3.5

    var body: some View {
        StudioWidePanel(modal: .pharmacophore, onClose: {
            if let onClose { onClose() } else { dismiss() }
        }) {
            VStack(spacing: 0) {
                headerBar
                Divider()
                if let errorMessage {
                    Label(errorMessage, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(DS.Color.danger)
                        .padding(DS.Space.s)
                }

                if activeTab == .designer {
                    designerBody
                } else {
                    activeConstraintsBody
                }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear { bootstrapInitialState() }
        .onChange(of: selectedForMCS) { _, _ in
            if sourceMode == .mcs { clearDraft() }
        }
        .onChange(of: viewModel.molecules.protein?.id) { _, _ in
            selectedResidueIndex = nil
        }
    }

    // MARK: - Header

    private var headerBar: some View {
        let activeCount = viewModel.docking.pharmacophoreConstraints.filter(\.isEnabled).count
        return HStack(spacing: DS.Space.m) {
            StudioDragGripBadge()

            Image(systemName: "circle.hexagongrid.circle")
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(DS.Color.accent)
                .frame(width: 30, height: 30)
                .background(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous).fill(DS.Color.accentSoft))

            VStack(alignment: .leading, spacing: 1) {
                Text("Pharmacophore & Scaffold Constraints")
                    .font(DS.Font.stepTitle)
                Text("Draw a scaffold or pick a ligand, then click any atom or ring to assign a preferred interaction.")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer(minLength: DS.Space.m)

            Picker("Mode", selection: $activeTab) {
                Text("2D Designer").tag(ModalTab.designer)
                Text("Active & 3D (\(activeCount))").tag(ModalTab.active)
            }
            .pickerStyle(.segmented)
            .controlSize(.small)
            .labelsHidden()
            .fixedSize()
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.m)
    }

    // MARK: - Tab 1: Scaffold 2D Designer

    private var designerBody: some View {
        HSplitView {
            // Left: Source bar + Interaction Brush Palette + Ketcher or 2D Annotator Canvas
            VStack(spacing: 0) {
                sourceStripBar
                Divider()

                if sourceMode == .draw && !drawLockedForAnnotation {
                    ketcherStage
                } else {
                    interactionBrushBar
                    Divider()
                    structureAnnotationStage
                }
            }
            .frame(minWidth: 620, maxWidth: .infinity, maxHeight: .infinity)

            // Right: Source options + Pocket Placement + Feature List + Apply CTA
            designerInspector
                .frame(minWidth: 330, idealWidth: 355, maxWidth: 400)
        }
    }

    private var sourceStripBar: some View {
        HStack(spacing: DS.Space.m) {
            Picker("Source", selection: $sourceMode) {
                ForEach(SourceMode.allCases) { m in
                    Text(m.rawValue).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .controlSize(.small)
            .labelsHidden()
            .fixedSize()
            .onChange(of: sourceMode) { _, newMode in
                handleSourceModeChange(newMode)
            }

            Spacer(minLength: DS.Space.s)

            if sourceMode == .draw {
                if drawLockedForAnnotation {
                    Button {
                        clearDraft()
                        drawLockedForAnnotation = false
                    } label: {
                        Label("Edit Scaffold in Drawer", systemImage: "pencil")
                            .font(DS.Font.secondary.weight(.medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                } else {
                    Button {
                        Task { await commitDrawnScaffoldForAnnotation() }
                    } label: {
                        Label("Annotate Interactions →", systemImage: "hand.tap.fill")
                            .font(DS.Font.secondary.weight(.semibold))
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
            } else if coords2D != nil {
                Button {
                    autoDetectFeatures()
                } label: {
                    HStack(spacing: 4) {
                        if isDetecting { ProgressView().controlSize(.mini) }
                        else { Image(systemName: "wand.and.stars") }
                        Text("Auto-Detect")
                    }
                    .font(DS.Font.secondary.weight(.medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(isDetecting)
            }
        }
        .padding(.horizontal, DS.Space.l)
        .padding(.vertical, DS.Space.s)
        .background(DS.Color.cardFill)
    }

    private var ketcherStage: some View {
        VStack(spacing: 0) {
            HStack(spacing: DS.Space.s) {
                Image(systemName: "1.circle.fill")
                    .foregroundStyle(DS.Color.accent)
                Text("Draw your chemical scaffold below, then click **Annotate Interactions →** to click atoms/rings and assign H-Bond, π-Stacking, Hydrophobic or Ionic preferences.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                Spacer()
                if !activeSmiles.isEmpty {
                    Text(activeSmiles)
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: 180)
                }
            }
            .padding(.horizontal, DS.Space.l)
            .padding(.vertical, DS.Space.s)
            .background(DS.Color.accentSoft.opacity(0.45))

            Divider()

            ChemDrawerView(
                initialSmiles: activeSmiles.isEmpty ? nil : activeSmiles,
                mode: .scaffold,
                controller: drawerController
            ) { smiles, smarts in
                if sourceMode == .draw, !drawLockedForAnnotation {
                    activeSmiles = smiles
                    drawnSmarts = smarts
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var interactionBrushBar: some View {
        VStack(alignment: .leading, spacing: DS.Space.xs) {
            HStack(spacing: DS.Space.s) {
                Image(systemName: "2.circle.fill")
                    .foregroundStyle(DS.Color.accent)
                Text("Select an interaction brush, then click any atom or aromatic ring below:")
                    .font(DS.Font.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("Shift-click for multi-atom group")
                    .font(DS.Font.caption)
                    .foregroundStyle(.tertiary)
            }

            FlowLayout(spacing: 6, lineSpacing: 6) {
                ForEach(BrushMode.allBrushes) { brush in
                    let selected = brushMode == brush
                    Button {
                        brushMode = brush
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: brush.icon)
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(selected ? DS.Color.accentOnFill : brush.tint)
                            Text(brush.fullLabel)
                                .font(.system(size: 11, weight: .medium))
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .foregroundStyle(selected ? DS.Color.accentOnFill : .primary)
                        .background(
                            Capsule(style: .continuous)
                                .fill(selected ? brush.tint : DS.Color.controlFill)
                        )
                        .overlay(
                            Capsule(style: .continuous)
                                .strokeBorder(selected ? brush.tint : DS.Color.hairline, lineWidth: 0.75)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .padding(.horizontal, DS.Space.l)
        .padding(.vertical, DS.Space.s)
        .background(DS.Color.cardFill.opacity(0.65))
    }

    @ViewBuilder
    private var structureAnnotationStage: some View {
        ZStack {
            DS.Color.diagramPaper

            if let coords = coords2D {
                GeometryReader { geo in
                    let tx = StructureTransform(positions: coords.positions, viewSize: geo.size, padding: 52)
                    ZStack {
                        Canvas { ctx, size in
                            let t = StructureTransform(positions: coords.positions, viewSize: size, padding: 52)
                            drawBonds(ctx: ctx, coords: coords, tx: t)
                            drawAtoms(ctx: ctx, coords: coords, tx: t)
                            drawFeatureSpheres(ctx: ctx, coords: coords, tx: t)
                        }

                        Color.clear
                            .contentShape(Rectangle())
                            .onTapGesture { location in
                                let shift = NSEvent.modifierFlags.contains(.shift)
                                if !shift && !pendingMultiSelect.isEmpty {
                                    commitMultiSelect()
                                    return
                                }
                                guard let idx = nearestAtom(to: location, coords: coords, tx: tx) else { return }
                                if shift { handleShiftClick(idx) } else { handleAtomClick(idx) }
                            }
                            .onContinuousHover { phase in
                                switch phase {
                                case .active(let point): hoveredAtom = nearestAtom(to: point, coords: coords, tx: tx)
                                case .ended: hoveredAtom = nil
                                }
                            }

                        // Multi-select highlights
                        ForEach(pendingMultiSelect, id: \.self) { idx in
                            if idx < coords.positions.count {
                                let pos = tx.toView(coords.positions[idx])
                                Circle()
                                    .stroke(DS.Color.warning, lineWidth: 2.5)
                                    .frame(width: 30, height: 30)
                                    .position(x: pos.x, y: pos.y)
                                    .allowsHitTesting(false)
                            }
                        }

                        // Hover halo
                        if let idx = hoveredAtom, idx < coords.positions.count {
                            let pos = tx.toView(coords.positions[idx])
                            Circle()
                                .stroke(brushMode.tint.opacity(0.85), lineWidth: 2.2)
                                .frame(width: 28, height: 28)
                                .position(x: pos.x, y: pos.y)
                                .allowsHitTesting(false)
                        }
                    }
                    .overlay(alignment: .bottom) {
                        canvasStatusPill(coords: coords).allowsHitTesting(false)
                    }
                }
            } else if isFindingMCS || isDetecting {
                VStack(spacing: DS.Space.m) {
                    ProgressView()
                    Text(isFindingMCS ? "Computing common scaffold (MCS)…" : "Detecting pharmacophore features…")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
            } else if let err = errorMessage {
                Image(systemName: "exclamationmark.triangle").accessibilityLabel(err)
            } else {
                DSEmptyState(
                    "No Scaffold Loaded",
                    systemImage: "hexagon",
                    description: "Draw a scaffold in the editor, pick a ligand from the right panel, or paste a SMILES string."
                )
            }
        }
    }

    @ViewBuilder
    private func canvasStatusPill(coords: RDKitBridge.Coords2D) -> some View {
        if !pendingMultiSelect.isEmpty {
            HStack(spacing: DS.Space.s) {
                Image(systemName: "rectangle.dashed.badge.record").foregroundStyle(DS.Color.warning)
                Text("\(pendingMultiSelect.count) atoms in group — click Confirm Group on right or click canvas")
            }
            .font(DS.Font.caption)
            .padding(.horizontal, DS.Space.m)
            .padding(.vertical, 6)
            .dsFloating(cornerRadius: DS.Radius.m)
            .padding(.bottom, DS.Space.m)
        } else if let idx = hoveredAtom, idx < coords.atomicNums.count {
            let symbol = (Element(rawValue: coords.atomicNums[idx]) ?? .C).symbol
            let existing = features.first { $0.atomIndices.contains(idx) }
            HStack(spacing: DS.Space.s) {
                Text("Atom #\(idx) (\(symbol))")
                    .fontWeight(.semibold)
                if idx < coords.isAromatic.count && coords.isAromatic[idx] {
                    Text("aromatic ring").foregroundStyle(DS.Color.pocket)
                }
                if let f = existing {
                    Text("Currently \(f.name) (\(f.type.rawValue)) — click to update/remove")
                        .foregroundStyle(f.type.dsColor)
                } else {
                    Text("Click to place \(brushMode.fullLabel)")
                        .foregroundStyle(.secondary)
                }
            }
            .font(DS.Font.caption)
            .padding(.horizontal, DS.Space.m)
            .padding(.vertical, 6)
            .dsFloating(cornerRadius: DS.Radius.m)
            .padding(.bottom, DS.Space.m)
        }
    }

    // MARK: - Right Inspector (Designer Tab)

    private var designerInspector: some View {
        VStack(spacing: 0) {
            GeometryReader { geo in
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: DS.Space.m) {
                        sourceOptionsCard
                        pocketAnchorCard
                        assignedFeaturesCard
                    }
                    .padding(DS.Space.m)
                    .frame(width: geo.size.width, alignment: .leading)
                }
            }

            Divider()

            VStack(spacing: DS.Space.s) {
                if let msg = applyBannerMessage {
                    HStack(spacing: 6) {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(DS.Color.success)
                        Text(msg)
                            .font(DS.Font.caption.weight(.medium))
                            .foregroundStyle(DS.Color.success)
                        Spacer()
                    }
                }

                Toggle("Replace existing constraints", isOn: $replaceExistingOnApply)
                    .font(DS.Font.caption)
                    .toggleStyle(.checkbox)
                    .frame(maxWidth: .infinity, alignment: .leading)

                Button {
                    applyDraftFeaturesToDocking()
                } label: {
                    HStack {
                        Spacer()
                        Image(systemName: "checkmark.shield.fill")
                        Text(features.isEmpty
                             ? "Click atoms to place features"
                             : "Apply \(features.count) Feature\(features.count == 1 ? "" : "s") to Docking")
                            .font(DS.Font.secondary.weight(.semibold))
                        Spacer()
                    }
                    .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
                .disabled(features.isEmpty || coords2D == nil)
            }
            .padding(DS.Space.m)
            .background(DS.Color.cardFill)
        }
        .background(Color(nsColor: .controlBackgroundColor))
    }

    @ViewBuilder
    private var sourceOptionsCard: some View {
        switch sourceMode {
        case .draw:
            inspectorCard("1. Scaffold Source", icon: "pencil.and.outline") {
                if drawLockedForAnnotation {
                    Label("Scaffold ready — click atoms on left to paint interactions.", systemImage: "checkmark.circle.fill")
                        .font(DS.Font.caption)
                        .foregroundStyle(DS.Color.success)
                    if !activeSmiles.isEmpty {
                        Text(activeSmiles)
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                            .textSelection(.enabled)
                    }
                } else {
                    Text("Use the chemical editor on the left to draw your scaffold (rings, heteroatoms, attachment cores), then click Annotate Interactions.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let ligSmiles = viewModel.molecules.ligand?.smiles, !ligSmiles.isEmpty {
                        Button("Pre-load Active Ligand into Drawer") {
                            activeSmiles = ligSmiles
                        }
                        .font(DS.Font.caption.weight(.medium))
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
            }

        case .ligand:
            inspectorCard("1. Reference Ligand", icon: "hexagon") {
                let entries = viewModel.ligandDB.entries
                if entries.isEmpty {
                    if let lig = viewModel.molecules.ligand, let s = lig.smiles, !s.isEmpty {
                        HStack {
                            Text("Active: \(lig.name)")
                                .font(DS.Font.secondary.weight(.medium))
                            Spacer()
                            Button("Load") { load2DStructure(smiles: s) }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                        }
                    } else {
                        Text("No ligands loaded yet. Switch to Draw Scaffold or SMILES.")
                            .font(DS.Font.caption)
                            .foregroundStyle(.secondary)
                    }
                } else {
                    Picker("Ligand", selection: $selectedEntryID) {
                        Text("Choose ligand…").tag(nil as UUID?)
                        ForEach(entries) { e in
                            Text(e.name).tag(e.id as UUID?)
                        }
                    }
                    .labelsHidden()
                    .controlSize(.small)
                    .onChange(of: selectedEntryID) { _, newID in
                        if let newID, let e = entries.first(where: { $0.id == newID }) {
                            load2DStructure(smiles: e.smiles)
                        } else {
                            clearDraft()
                        }
                    }
                }
            }

        case .mcs:
            inspectorCard("1. Maximum Common Substructure", icon: "square.on.square.intersection.dashed") {
                let entries = viewModel.ligandDB.entries
                if entries.count < 2 {
                    Text("Import at least 2 ligands in Ligand Database to extract their shared scaffold.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                } else {
                    HStack {
                        Text("\(selectedForMCS.count)/\(entries.count) compounds")
                            .font(DS.Font.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button(selectedForMCS.count == entries.count ? "None" : "All") {
                            selectedForMCS = selectedForMCS.count == entries.count ? [] : Set(entries.map(\.id))
                        }
                        .buttonStyle(.link)
                        .font(DS.Font.caption)
                    }

                    ScrollView {
                        VStack(alignment: .leading, spacing: 2) {
                            ForEach(entries.prefix(30)) { entry in
                                Toggle(entry.name, isOn: Binding(
                                    get: { selectedForMCS.contains(entry.id) },
                                    set: { on in
                                        if on { selectedForMCS.insert(entry.id) } else { selectedForMCS.remove(entry.id) }
                                    }
                                ))
                                .toggleStyle(.checkbox)
                                .font(DS.Font.caption)
                                .lineLimit(1)
                            }
                        }
                    }
                    .frame(maxHeight: 96)

                    Button {
                        runMCSDetection()
                    } label: {
                        HStack {
                            if isFindingMCS { ProgressView().controlSize(.mini) }
                            Text("Extract Common Scaffold")
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(selectedForMCS.count < 2 || isFindingMCS)

                    if let sm = mcsSmarts {
                        Text("MCS: \(sm)")
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(DS.Color.success)
                            .lineLimit(2)
                        Toggle("Dim non-scaffold decorations", isOn: $showOnlyScaffold)
                            .font(DS.Font.caption)
                            .toggleStyle(.checkbox)
                    }
                }
            }

        case .smiles:
            inspectorCard("1. SMILES Scaffold", icon: "character.cursor.ibeam") {
                TextField("e.g. c1ccc2[nH]cnc2c1", text: $smilesInput)
                    .textFieldStyle(.roundedBorder)
                    .font(DS.Font.monoSmall)
                    .onSubmit { load2DStructure(smiles: smilesInput) }
                    .onChange(of: smilesInput) { _, input in
                        if input.trimmingCharacters(in: .whitespacesAndNewlines) != activeSmiles { clearDraft() }
                    }

                HStack(spacing: DS.Space.s) {
                    Button("Load 2D") {
                        load2DStructure(smiles: smilesInput)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(smilesInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                    if let s = viewModel.molecules.ligand?.smiles, !s.isEmpty {
                        Button("Active Ligand") {
                            smilesInput = s
                            load2DStructure(smiles: s)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
            }
        }
    }

    private var pocketAnchorCard: some View {
        let c = viewModel.docking.gridCenter
        return inspectorCard("3D Pocket Alignment", icon: "scope") {
            Toggle("Anchor drawn scaffold to Binding Site center", isOn: $anchorToPocketCenter)
                .font(DS.Font.caption)
                .toggleStyle(.checkbox)

            if viewModel.docking.gridInitialized {
                Text(String(format: "Grid center: (%.1f, %.1f, %.1f) Å — 3D pharmacophore spheres are placed inside the pocket.", c.x, c.y, c.z))
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("No binding site box set yet. Set Site first (or load a docked ligand pose) so 3D spheres align with the receptor pocket.")
                    .font(DS.Font.caption)
                    .foregroundStyle(DS.Color.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var assignedFeaturesCard: some View {
        inspectorCard("2. Preferred Interactions (\(features.count))", icon: "list.bullet.circle") {
            if !pendingMultiSelect.isEmpty {
                HStack(spacing: DS.Space.s) {
                    Button("Confirm Group (\(pendingMultiSelect.count) atoms)") {
                        commitMultiSelect()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    Button("Cancel") { pendingMultiSelect = [] }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
            }

            if features.isEmpty {
                Text("Select an interaction brush above the 2D canvas and click any atom or aromatic ring to add a pharmacophore point.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                HStack(spacing: DS.Space.s) {
                    Button("All Essential") {
                        for i in features.indices { features[i].isEssential = true }
                    }
                    .buttonStyle(.link)
                    .font(DS.Font.caption)

                    Button("All Optional") {
                        for i in features.indices { features[i].isEssential = false }
                    }
                    .buttonStyle(.link)
                    .font(DS.Font.caption)

                    Spacer()

                    Button("Clear") {
                        features.removeAll()
                        selectedFeatureID = nil
                    }
                    .buttonStyle(.link)
                    .font(DS.Font.caption)
                    .foregroundStyle(DS.Color.danger)
                }

                VStack(spacing: DS.Space.s) {
                    ForEach(features.indices, id: \.self) { idx in
                        draftFeatureRow(index: idx)
                    }
                }
            }
        }
    }

    private func draftFeatureRow(index idx: Int) -> some View {
        let f = features[idx]
        let isSelected = selectedFeatureID == f.id
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: f.type.icon)
                    .foregroundStyle(f.type.dsColor)
                    .font(.system(size: 12))
                Text(f.name)
                    .font(DS.Font.monoSmall.weight(.bold))
                if f.atomIndices.count > 1 {
                    Text("\(f.atomIndices.count) at")
                        .font(.system(size: 9.5, weight: .medium))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(DS.Color.controlFill))
                }
                Spacer()
                Picker("", selection: $features[idx].type) {
                    ForEach(ConstraintInteractionType.allCases, id: \.self) { t in
                        Text(t.rawValue).tag(t)
                    }
                }
                .labelsHidden()
                .controlSize(.mini)
                .frame(maxWidth: 135)

                Button {
                    features.remove(at: idx)
                    selectedFeatureID = nil
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }

            HStack(spacing: DS.Space.s) {
                Picker("", selection: $features[idx].isEssential) {
                    Text("Optional").tag(false)
                    Text("Essential").tag(true)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.mini)
                .fixedSize()

                Spacer()

                Text("Tol.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Slider(value: $features[idx].radius, in: 0.5...4.0, step: 0.25)
                    .controlSize(.mini)
                    .frame(width: 72)
                Text(String(format: "%.1fÅ", f.radius))
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .frame(width: 34, alignment: .trailing)
            }
        }
        .padding(DS.Space.s)
        .background(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .fill(isSelected ? f.type.dsColor.opacity(0.08) : DS.Color.controlFill.opacity(0.5))
        )
        .overlay(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .strokeBorder(isSelected ? f.type.dsColor.opacity(0.6) : DS.Color.hairline, lineWidth: 0.75)
        )
        .onTapGesture { selectedFeatureID = f.id }
    }

    // MARK: - Tab 2: Active GPU Constraints & 3D Pocket Residue Builder

    private var activeConstraintsBody: some View {
        HStack(alignment: .top, spacing: DS.Space.xl) {
            // Left: Current active constraints list
            VStack(alignment: .leading, spacing: DS.Space.m) {
                HStack {
                    Label("Active GPU Docking Constraints (\(viewModel.docking.pharmacophoreConstraints.count))", systemImage: "checkmark.shield")
                        .font(DS.Font.sectionTitle)
                    Spacer()
                    if !viewModel.docking.pharmacophoreConstraints.isEmpty {
                        Button("Clear All", role: .destructive) {
                            viewModel.docking.pharmacophoreConstraints.removeAll()
                            viewModel.pushToRenderer()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }

                if viewModel.docking.pharmacophoreConstraints.isEmpty {
                    DSEmptyState(
                        "No Active Pharmacophore Constraints",
                        systemImage: "circle.hexagongrid",
                        description: "Create constraints by drawing a 2D scaffold in the Designer tab, or add a binding-pocket residue constraint on the right."
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    ScrollView {
                        VStack(spacing: DS.Space.s) {
                            ForEach(viewModel.docking.pharmacophoreConstraints) { constraint in
                                activeConstraintRow(constraint)
                            }
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Divider()

            // Right: Add Receptor Pocket Residue Constraint directly
            VStack(alignment: .leading, spacing: DS.Space.m) {
                Label("Add 3D Pocket Residue Constraint", systemImage: "plus.circle")
                    .font(DS.Font.sectionTitle)

                Text("Force ligands to form a specific interaction with a key binding-pocket residue (e.g., hinge H-bond, catalytic Asp, aromatic π-stack).")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                if let prot = viewModel.molecules.protein, !prot.residues.isEmpty {
                    let candidates = pocketResidueCandidates(protein: prot)

                    TextField("Filter residue (e.g. ASP, 189, A:)", text: $residueSearch)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)

                    ScrollView {
                        LazyVStack(spacing: 3) {
                            ForEach(candidates, id: \.index) { item in
                                let selected = selectedResidueIndex == item.index
                                Button {
                                    selectedResidueIndex = item.index
                                } label: {
                                    HStack {
                                        Text("\(item.chain):\(item.name) \(item.seq)")
                                            .font(DS.Font.monoSmall.weight(selected ? .bold : .medium))
                                        Spacer()
                                        if let dist = item.distanceToPocket {
                                            Text(String(format: "%.1f Å", dist))
                                                .font(DS.Font.monoSmall)
                                                .foregroundStyle(.secondary)
                                        }
                                    }
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 5)
                                    .background(
                                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                                            .fill(selected ? DS.Color.accentSoft : DS.Color.controlFill.opacity(0.4))
                                    )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    .frame(maxHeight: 190)

                    Picker("Interaction", selection: $residueInteractionType) {
                        ForEach(ConstraintInteractionType.allCases, id: \.self) { t in
                            Label(t.rawValue, systemImage: t.icon).tag(t)
                        }
                    }
                    .controlSize(.small)

                    Picker("Strength", selection: $residueHard) {
                        Text("Optional (Soft Penalty)").tag(false)
                        Text("Essential (Hard Filter)").tag(true)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .controlSize(.small)

                    HStack {
                        Text("Max Distance")
                            .font(DS.Font.secondary)
                        Slider(value: $residueDistance, in: 2.0...5.5, step: 0.1)
                            .controlSize(.small)
                        Text(String(format: "%.1f Å", residueDistance))
                            .font(DS.Font.monoSmall)
                            .frame(width: 40, alignment: .trailing)
                    }

                    Button {
                        addSelectedResidueConstraint(protein: prot)
                    } label: {
                        Label("Add Residue Constraint", systemImage: "plus.circle.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(selectedResidueIndex == nil)
                } else {
                    DSEmptyState(
                        "No Protein Loaded",
                        systemImage: "atom",
                        description: "Load a receptor structure first to pick 3D pocket residues."
                    )
                }

                Spacer()
            }
            .frame(width: 360)
        }
        .padding(DS.Space.xl)
    }

    private func activeConstraintRow(_ c: PharmacophoreConstraintDef) -> some View {
        HStack(spacing: DS.Space.m) {
            Toggle("", isOn: Binding(
                get: { c.isEnabled },
                set: { newVal in
                    var proposed = viewModel.docking.pharmacophoreConstraints
                    guard let idx = proposed.firstIndex(where: { $0.id == c.id }) else { return }
                    proposed[idx].isEnabled = newVal
                    errorMessage = viewModel.applyConstraints(proposed) ? nil : viewModel.workspace.statusMessage
                }
            ))
            .toggleStyle(.checkbox)
            .labelsHidden()

            Image(systemName: c.interactionType.icon)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(c.interactionType.dsColor)
                .frame(width: 24, height: 24)
                .background(Circle().fill(c.interactionType.dsColor.opacity(0.14)))

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(c.targetLabel)
                        .font(DS.Font.secondary.weight(.semibold))
                    Text(c.interactionType.rawValue)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(c.interactionType.dsColor)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(c.interactionType.dsColor.opacity(0.14)))
                }
                HStack(spacing: DS.Space.s) {
                    Text(c.strength.isHard ? "Essential (Hard)" : c.strength.label)
                        .foregroundStyle(c.strength.isHard ? DS.Color.danger : .secondary)
                    Text("·")
                    Text(String(format: "≤ %.1f Å", c.distanceThreshold))
                    if let pos = c.targetPositions.first {
                        Text("·")
                        Text(String(format: "(%.1f, %.1f, %.1f)", pos.x, pos.y, pos.z))
                            .font(DS.Font.monoSmall)
                    }
                }
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
            }

            Spacer()

            Button(role: .destructive) {
                viewModel.docking.pharmacophoreConstraints.removeAll { $0.id == c.id }
                errorMessage = nil
                viewModel.pushToRenderer()
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Remove constraint")
        }
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).fill(DS.Color.cardFill))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).strokeBorder(DS.Color.hairline, lineWidth: 0.75))
        .opacity(c.isEnabled ? 1.0 : 0.5)
    }

    // MARK: - Helpers & Actions

    private func bootstrapInitialState() {
        selectedForMCS = Set(viewModel.ligandDB.entries.map(\.id))
        if let active = viewModel.activeLigandEntryID,
           let entry = viewModel.ligandDB.entries.first(where: { $0.id == active }) {
            selectedEntryID = active
            activeSmiles = entry.smiles
            smilesInput = entry.smiles
            sourceMode = .ligand
            load2DStructure(smiles: entry.smiles)
        } else if let lig = viewModel.molecules.ligand, let s = lig.smiles, !s.isEmpty {
            activeSmiles = s
            smilesInput = s
            sourceMode = .smiles
            load2DStructure(smiles: s)
        } else {
            sourceMode = .draw
            drawLockedForAnnotation = false
        }
    }

    private func clearDraft() {
        sourceRevision += 1
        coords2D = nil
        hoveredAtom = nil
        features = []
        selectedFeatureID = nil
        pendingMultiSelect = []
        mcsMatchedAtoms = []
        mcsSmarts = nil
        isDetecting = false
        isFindingMCS = false
        errorMessage = nil
        applyBannerMessage = nil
    }

    private func handleSourceModeChange(_ newMode: SourceMode) {
        clearDraft()
        if newMode != .ligand { selectedEntryID = nil }
        switch newMode {
        case .draw:
            drawLockedForAnnotation = false
            activeSmiles = ""
        case .ligand:
            if let id = selectedEntryID, let entry = viewModel.ligandDB.entries.first(where: { $0.id == id }) {
                load2DStructure(smiles: entry.smiles)
            }
        case .smiles:
            load2DStructure(smiles: smilesInput)
        case .mcs:
            break
        }
    }

    private func nearestAtom(to point: CGPoint, coords: RDKitBridge.Coords2D, tx: StructureTransform) -> Int? {
        var best: Int?
        var distance: CGFloat = 17
        for idx in coords.positions.indices {
            if showOnlyScaffold && !mcsMatchedAtoms.isEmpty && !mcsMatchedAtoms.contains(idx) { continue }
            let center = tx.toView(coords.positions[idx])
            let d = hypot(center.x - point.x, center.y - point.y)
            if d <= distance {
                distance = d
                best = idx
            }
        }
        return best
    }

    @MainActor
    private func commitDrawnScaffoldForAnnotation() async {
        let revision = sourceRevision
        let fetched = await drawerController.getStructure()
        guard sourceMode == .draw, revision == sourceRevision else { return }
        let candidate = fetched.smiles
        guard !candidate.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            errorMessage = "Draw a structure in the canvas before annotating interactions."
            return
        }
        activeSmiles = candidate
        if !fetched.smarts.isEmpty { drawnSmarts = fetched.smarts }
        load2DStructure(smiles: candidate)
        if coords2D != nil {
            drawLockedForAnnotation = true
        }
    }

    private func load2DStructure(smiles: String) {
        let trimmed = smiles.trimmingCharacters(in: .whitespacesAndNewlines)
        clearDraft()
        activeSmiles = trimmed
        guard !trimmed.isEmpty else { return }
        if let c = RDKitBridge.compute2DCoords(smiles: trimmed) {
            coords2D = c
        } else {
            coords2D = nil
            errorMessage = "Could not parse SMILES / compute 2D layout."
        }
    }

    private func handleAtomClick(_ idx: Int) {
        let chosenType: ConstraintInteractionType
        let useAromaticRingGroup: Bool

        switch brushMode {
        case .auto:
            if isAromaticAtom(idx) {
                chosenType = .piStacking
                useAromaticRingGroup = true
            } else {
                chosenType = autoSuggestType(for: idx)
                useAromaticRingGroup = false
            }
        case .specific(let t):
            chosenType = t
            useAromaticRingGroup = (t == .piStacking && isAromaticAtom(idx))
        }

        // If clicking an atom that already has a feature:
        if let existingIdx = features.firstIndex(where: { $0.atomIndices.contains(idx) }) {
            if features[existingIdx].type == chosenType {
                // Same brush -> toggle off
                features.remove(at: existingIdx)
                selectedFeatureID = nil
            } else {
                // Different brush -> switch interaction type in place!
                features[existingIdx].type = chosenType
                selectedFeatureID = features[existingIdx].id
            }
            return
        }

        let targetIndices: [Int]
        if useAromaticRingGroup, let ring = findAromaticRing(containing: idx) {
            targetIndices = ring
        } else {
            targetIndices = [idx]
        }

        let f = DraftFeature(
            name: "F\(nextFeatureNumber())",
            type: chosenType,
            atomIndices: targetIndices,
            isEssential: true,
            radius: 1.5
        )
        features.append(f)
        selectedFeatureID = f.id
    }

    private func handleShiftClick(_ idx: Int) {
        if let existing = pendingMultiSelect.firstIndex(of: idx) {
            pendingMultiSelect.remove(at: existing)
        } else {
            pendingMultiSelect.append(idx)
        }
    }

    private func commitMultiSelect() {
        guard !pendingMultiSelect.isEmpty else { return }
        let chosenType: ConstraintInteractionType
        switch brushMode {
        case .auto: chosenType = pendingMultiSelect.count == 1 ? autoSuggestType(for: pendingMultiSelect[0]) : .hydrophobic
        case .specific(let t): chosenType = t
        }
        let f = DraftFeature(
            name: "F\(nextFeatureNumber())",
            type: chosenType,
            atomIndices: pendingMultiSelect,
            isEssential: true,
            radius: 1.8
        )
        features.append(f)
        selectedFeatureID = f.id
        pendingMultiSelect = []
    }

    private func autoDetectFeatures() {
        guard !activeSmiles.isEmpty, let coords = coords2D else { return }
        let revision = sourceRevision
        isDetecting = true
        let smi = activeSmiles
        Task.detached {
            let detected = RDKitBridge.detectPharmacophoreFeatures(smiles: smi) ?? []
            await MainActor.run {
                guard sourceRevision == revision else { return }
                isDetecting = false
                for item in detected {
                    let indices = item.atomIndices.map { Int($0) }
                    guard indices.allSatisfy(coords.positions.indices.contains) else { continue }
                    let filtered = (!mcsMatchedAtoms.isEmpty && showOnlyScaffold)
                        ? indices.filter { mcsMatchedAtoms.contains($0) }
                        : indices
                    guard !filtered.isEmpty else { continue }
                    let set = Set(filtered)
                    if features.contains(where: { !Set($0.atomIndices).intersection(set).isEmpty }) { continue }
                    features.append(DraftFeature(
                        name: "F\(nextFeatureNumber())",
                        type: item.type.constraintInteractionType,
                        atomIndices: filtered,
                        isEssential: false,
                        radius: 1.5
                    ))
                }
            }
        }
    }

    private func runMCSDetection() {
        let selected = viewModel.ligandDB.entries.filter { selectedForMCS.contains($0.id) }
        let smilesList = selected.map(\.smiles)
        guard smilesList.count >= 2 else { return }
        clearDraft()
        let revision = sourceRevision
        isFindingMCS = true
        let first = smilesList[0]
        Task.detached {
            let mcs = RDKitBridge.findMCS(smilesArray: smilesList, timeoutSeconds: 20)
            var matched = Set<Int>()
            if let smarts = mcs?.smartsPattern, !smarts.isEmpty,
               let match = RDKitBridge.matchScaffold(smiles: first, scaffoldSMARTS: smarts),
               match.hasMatch {
                matched = Set(match.matchedAtomIndices.map { Int($0) })
            }
            let captured = matched
            await MainActor.run {
                guard sourceRevision == revision else { return }
                isFindingMCS = false
                guard let smarts = mcs?.smartsPattern, !smarts.isEmpty else {
                    errorMessage = "No common scaffold found across selected compounds."
                    return
                }
                load2DStructure(smiles: first)
                mcsSmarts = smarts
                mcsMatchedAtoms = captured
            }
        }
    }

    private func applyDraftFeaturesToDocking() {
        guard !features.isEmpty, let coords2D else { return }
        errorMessage = nil
        applyBannerMessage = nil
        let entryID = sourceMode == .ligand ? selectedEntryID : nil
        let entry = entryID.flatMap { id in viewModel.ligandDB.entries.first { $0.id == id } }
        if entryID != nil && entry?.smiles != activeSmiles {
            errorMessage = "The reference ligand changed. Reload it before applying features."
            return
        }

        let atoms: [Atom]
        var alreadyInPocket = false
        if let ligand = viewModel.molecules.ligand, ligand.smiles == activeSmiles,
           (entryID == nil || entryID == viewModel.activeLigandEntryID), !ligand.atoms.isEmpty {
            atoms = ligand.atoms
            alreadyInPocket = true
        } else if let entry, !entry.atoms.isEmpty {
            atoms = entry.atoms
        } else {
            atoms = RDKitBridge.smilesToMolecule(smiles: activeSmiles, numConformers: 5).molecule?.atoms ?? []
        }

        let heavy = atoms.filter { $0.element != .H }
        guard !heavy.isEmpty, heavy.map({ $0.element.rawValue }) == coords2D.atomicNums else {
            errorMessage = "The 3D atom order does not match the displayed scaffold. Reload the reference."
            return
        }
        var positions = heavy.map(\.position)
        // Shift freshly generated 3D scaffold centroid into the active binding-site box so constraints sit inside the pocket!
        if anchorToPocketCenter && !alreadyInPocket && viewModel.docking.gridInitialized {
            let sum = positions.reduce(SIMD3<Float>.zero, +)
            let centroid = sum / Float(positions.count)
            let shift = viewModel.docking.gridCenter - centroid
            positions = positions.map { $0 + shift }
        }

        var proposed = replaceExistingOnApply ? [] : viewModel.docking.pharmacophoreConstraints
        for f in features {
            guard !f.atomIndices.isEmpty, f.atomIndices.allSatisfy(positions.indices.contains) else {
                errorMessage = "Feature \(f.name) no longer matches the reference structure."
                return
            }
            let c = f.atomIndices.reduce(SIMD3<Float>.zero) { $0 + positions[$1] } / Float(f.atomIndices.count)

            let strength: ConstraintStrength = f.isEssential
                ? .hard
                : .soft(kcalPerAngstromSq: f.softPenalty)

            var def = PharmacophoreConstraintDef(
                targetScope: .atom,
                interactionType: f.type,
                strength: strength,
                distanceThreshold: f.radius,
                sourceType: .receptor
            )
            def.targetPositions = [c]
            def.groupID = proposed.count
            def.atomName = f.name
            def.residueName = "Scaffold \(shortCode(f.type))"
            proposed.append(def)
        }
        guard viewModel.applyConstraints(proposed) else {
            errorMessage = viewModel.workspace.statusMessage
            return
        }
        let added = features.count
        applyBannerMessage = "Added \(added) pharmacophore constraint\(added == 1 ? "" : "s") to docking!"
    }

    private struct ResidueCandidate {
        let index: Int
        let chain: String
        let name: String
        let seq: Int
        let distanceToPocket: Float?
    }

    private func pocketResidueCandidates(protein: Molecule) -> [ResidueCandidate] {
        let query = residueSearch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let hasGrid = viewModel.docking.gridInitialized
        let center = viewModel.docking.gridCenter

        var items: [ResidueCandidate] = []
        for (idx, res) in protein.residues.enumerated() {
            let label = "\(res.chainID):\(res.name) \(res.sequenceNumber)".lowercased()
            if !query.isEmpty && !label.contains(query) { continue }

            var dist: Float? = nil
            if hasGrid, let firstIdx = res.atomIndices.first, firstIdx < protein.atoms.count {
                dist = simd_distance(protein.atoms[firstIdx].position, center)
            }
            items.append(ResidueCandidate(index: idx, chain: res.chainID, name: res.name, seq: res.sequenceNumber, distanceToPocket: dist))
        }

        if hasGrid {
            items.sort { ($0.distanceToPocket ?? 999) < ($1.distanceToPocket ?? 999) }
        }
        return Array(items.prefix(80))
    }

    private func addSelectedResidueConstraint(protein: Molecule) {
        guard let rIdx = selectedResidueIndex, rIdx < protein.residues.count else { return }
        let res = protein.residues[rIdx]
        let def = PharmacophoreConstraintDef(
            targetScope: .residue,
            interactionType: residueInteractionType,
            strength: residueHard ? .hard : .soft(kcalPerAngstromSq: 8.0),
            distanceThreshold: residueDistance,
            sourceType: .receptor,
            residueIndex: rIdx,
            chainID: res.chainID,
            residueName: "\(res.name) \(res.sequenceNumber)"
        )
        errorMessage = viewModel.addPharmacophoreConstraint(def) ? nil : viewModel.workspace.statusMessage
    }

    // MARK: - 2D Canvas Drawing Helpers

    private func drawBonds(ctx: GraphicsContext, coords: RDKitBridge.Coords2D, tx: StructureTransform) {
        let dim = !mcsMatchedAtoms.isEmpty && showOnlyScaffold
        for (a1, a2, order) in coords.bonds {
            guard a1 < coords.positions.count, a2 < coords.positions.count else { continue }
            let p1 = tx.toView(coords.positions[a1])
            let p2 = tx.toView(coords.positions[a2])
            let inCore = !dim || (mcsMatchedAtoms.contains(a1) && mcsMatchedAtoms.contains(a2))
            let color = DS.Color.diagramInk.opacity(inCore ? 0.9 : 0.14)

            if order == 2 {
                let dx = p2.x - p1.x, dy = p2.y - p1.y
                let len = max(sqrt(dx * dx + dy * dy), 0.01)
                let nx = -dy / len * 2.2, ny = dx / len * 2.2
                for s in [-1.0, 1.0] {
                    var p = Path()
                    p.move(to: CGPoint(x: p1.x + nx * s, y: p1.y + ny * s))
                    p.addLine(to: CGPoint(x: p2.x + nx * s, y: p2.y + ny * s))
                    ctx.stroke(p, with: .color(color), lineWidth: 1.6)
                }
            } else if order == 3 {
                let dx = p2.x - p1.x, dy = p2.y - p1.y
                let len = max(sqrt(dx * dx + dy * dy), 0.01)
                let nx = -dy / len * 3.0, ny = dx / len * 3.0
                for o in [-1.0, 0.0, 1.0] {
                    var p = Path()
                    p.move(to: CGPoint(x: p1.x + nx * o, y: p1.y + ny * o))
                    p.addLine(to: CGPoint(x: p2.x + nx * o, y: p2.y + ny * o))
                    ctx.stroke(p, with: .color(color), lineWidth: 1.3)
                }
            } else {
                var p = Path()
                p.move(to: p1); p.addLine(to: p2)
                ctx.stroke(p, with: .color(color), lineWidth: 2.0)
            }
        }
    }

    private func drawAtoms(ctx: GraphicsContext, coords: RDKitBridge.Coords2D, tx: StructureTransform) {
        let dim = !mcsMatchedAtoms.isEmpty && showOnlyScaffold
        for (idx, pos) in coords.positions.enumerated() {
            guard idx < coords.atomicNums.count else { continue }
            let vp = tx.toView(pos)
            let an = coords.atomicNums[idx]
            let inCore = !dim || mcsMatchedAtoms.contains(idx)
            let hasFeature = features.contains { $0.atomIndices.contains(idx) }
            let alpha: Double = inCore ? 1.0 : 0.14

            if an != 6 || hasFeature {
                let r: CGFloat = hasFeature ? 11 : 9
                let rect = CGRect(x: vp.x - r, y: vp.y - r, width: r * 2, height: r * 2)
                ctx.fill(Path(ellipseIn: rect), with: .color(DS.Color.diagramPaper))
                let symbol = (Element(rawValue: an) ?? .C).symbol
                let text = Text(symbol)
                    .font(DS.Font.label.weight(.bold))
                    .foregroundColor(atomColor(an).opacity(alpha))
                ctx.draw(ctx.resolve(text), at: vp, anchor: .center)
            } else {
                let r: CGFloat = 2.6
                let rect = CGRect(x: vp.x - r, y: vp.y - r, width: r * 2, height: r * 2)
                ctx.fill(Path(ellipseIn: rect), with: .color(DS.Color.diagramInk.opacity(0.42 * alpha)))
            }
        }
    }

    private func drawFeatureSpheres(ctx: GraphicsContext, coords: RDKitBridge.Coords2D, tx: StructureTransform) {
        for f in features {
            var cx: CGFloat = 0, cy: CGFloat = 0, n = 0
            for idx in f.atomIndices where idx < coords.positions.count {
                cx += coords.positions[idx].x; cy += coords.positions[idx].y; n += 1
            }
            guard n > 0 else { continue }
            let vp = tx.toView(CGPoint(x: cx / CGFloat(n), y: cy / CGFloat(n)))
            let color = f.type.dsColor
            let ringR: CGFloat = 17 + CGFloat(f.radius) * 3.5
            let rect = CGRect(x: vp.x - ringR, y: vp.y - ringR, width: ringR * 2, height: ringR * 2)
            ctx.fill(Path(ellipseIn: rect), with: .color(color.opacity(f.isEssential ? 0.16 : 0.08)))

            if f.isEssential {
                ctx.stroke(Path(ellipseIn: rect), with: .color(color.opacity(0.9)), lineWidth: 2.5)
            } else {
                ctx.stroke(Path(ellipseIn: rect), with: .color(color.opacity(0.65)),
                           style: StrokeStyle(lineWidth: 1.6, dash: [5, 3]))
            }

            let badge = Text("\(f.name) \(shortCode(f.type))")
                .font(DS.Font.canvasLabel.monospaced().weight(.bold))
                .foregroundColor(color)
            ctx.draw(ctx.resolve(badge), at: CGPoint(x: vp.x, y: vp.y - ringR - 5), anchor: .bottom)
        }
    }

    private func isAromaticAtom(_ idx: Int) -> Bool {
        guard let c = coords2D, idx < c.isAromatic.count else { return false }
        return c.isAromatic[idx]
    }

    private func findAromaticRing(containing atomIdx: Int) -> [Int]? {
        guard let coords = coords2D else { return nil }
        var adj: [Int: Set<Int>] = [:]
        for (a1, a2, _) in coords.bonds {
            guard a1 < coords.isAromatic.count, a2 < coords.isAromatic.count,
                  coords.isAromatic[a1], coords.isAromatic[a2] else { continue }
            adj[a1, default: []].insert(a2)
            adj[a2, default: []].insert(a1)
        }
        guard let neighbors = adj[atomIdx], !neighbors.isEmpty else { return nil }
        var best: [Int]? = nil
        func dfs(_ curr: Int, _ path: [Int]) {
            if path.count > 7 { return }
            for nxt in adj[curr] ?? [] {
                if nxt == atomIdx && path.count >= 5 {
                    if best == nil || path.count < best!.count { best = path }
                } else if !path.contains(nxt) {
                    dfs(nxt, path + [nxt])
                }
            }
        }
        dfs(atomIdx, [atomIdx])
        return best
    }

    private func autoSuggestType(for idx: Int) -> ConstraintInteractionType {
        guard let c = coords2D, idx < c.atomicNums.count else { return .hydrophobic }
        switch c.atomicNums[idx] {
        case 7: return .hbondDonor
        case 8, 16: return .hbondAcceptor
        case 9, 17, 35, 53: return .halogen
        default: return .hydrophobic
        }
    }

    private func nextFeatureNumber() -> Int {
        let nums = features.compactMap { f -> Int? in
            f.name.hasPrefix("F") ? Int(f.name.dropFirst()) : nil
        }
        return (nums.max() ?? 0) + 1
    }

    private func shortCode(_ t: ConstraintInteractionType) -> String {
        switch t {
        case .hbondDonor: return "Don"
        case .hbondAcceptor: return "Acc"
        case .saltBridge: return "Ion"
        case .piStacking: return "Aro"
        case .halogen: return "Hal"
        case .metalCoordination: return "Met"
        case .hydrophobic: return "Hyd"
        }
    }

    private func atomColor(_ z: Int) -> Color {
        switch z {
        case 6: return DS.Color.diagramInk
        case 7: return Color(red: 0.18, green: 0.36, blue: 0.82)
        case 8: return Color(red: 0.81, green: 0.13, blue: 0.18)
        case 16: return Color(red: 0.65, green: 0.45, blue: 0.0)
        case 9, 17: return Color(red: 0.10, green: 0.50, blue: 0.22)
        case 35, 53: return Color(red: 0.60, green: 0.17, blue: 0.11)
        default: return .secondary
        }
    }

    private func inspectorCard<Content: View>(
        _ title: String,
        icon: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            Label(title, systemImage: icon)
                .font(DS.Font.label.weight(.semibold))
            content()
        }
        .padding(DS.Space.m)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).fill(DS.Color.cardFill))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).strokeBorder(DS.Color.hairline, lineWidth: 0.75))
    }
}
