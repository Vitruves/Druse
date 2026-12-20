// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// 2D Protein–Ligand Interaction Diagram with a LigPlot/PoseView-style
/// layout: the ligand's RDKit depiction in the middle, interacting residues
/// placed outward from their contacts with overlap and crossing resolution.
/// Supports zoom/pan, hover (tooltip + emphasis), click-to-select in 3D, and
/// PNG/PDF/SVG export. Layout and drawing live in `InteractionDiagramLayout.swift`
/// and `InteractionDiagramRenderer.swift`; this view is the SwiftUI shell.
struct InteractionDiagramView: View {
    let interactions: [MolecularInteraction]
    let ligandName: String
    /// Heavy atoms in the order interaction `ligandAtomIndex` values refer to.
    let ligandAtoms: [Atom]
    /// Bonds between `ligandAtoms`, indexed into that array.
    let ligandBonds: [Bond]
    /// Receptor heavy atoms, in the order interaction `proteinAtomIndex` values refer to.
    let proteinAtoms: [Atom]
    /// Receptor hydrogens: they set the protonation state each residue is drawn in.
    let proteinHydrogens: [Atom]
    /// Recorded SMILES; nil for SDF/PDB ligands, whose SMILES is derived from the atom graph.
    let ligandSmiles: String?
    let poseEnergy: Float
    let poseIndex: Int
    var scoringMethod: ScoringMethod = .vina
    /// Called when a residue is clicked (selects it in the 3D view).
    var onSelectResidue: ((ResidueKey) -> Void)?
    /// Optional 2A/2B energy & BUPA overlay (toggled from the diagram toolbar).
    var energyOverlay: DiagramEnergyOverlay? = nil
    /// Called when the user clicks a ligand atom and triggers "Optimize from this vector" (1B).
    var onTargetAtomForLeadOpt: ((Int) -> Void)? = nil

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var scene: DiagramScene?
    @State private var depiction: RDKitBridge.Coords2D?
    @State private var contactType: MolecularInteraction.InteractionType?
    @State private var selectedResidue: ResidueKey?
    @State private var selectedLigandAtom: Int?
    @State private var showEnergyOverlay = false
    @State private var residueQuery = ""
    @State private var exportError: String?
    @State private var isLoading = true
    @AppStorage("ui.diagram.showLegend") private var showLegend = true
    @AppStorage("ui.diagram.showContacts") private var showContacts = false

    @State private var zoomScale: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var lastPanOffset: CGSize = .zero
    @State private var lastZoomScale: CGFloat = 1.0

    @State private var hoveredResidue: Int?

    enum ExportFormat { case png, pdf, svg }

    var body: some View {
        VStack(spacing: 0) {
            if isLoading {
                ProgressView("Generating 2D layout…")
                    .controlSize(.small)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let scene {
                diagramCanvas(scene)
                if scene.residues.isEmpty {
                    Text("No contacts to display for this pose and interaction filter.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .padding()
                }
                if showLegend {
                    legend(scene)
                }
            } else {
                contactListFallback
            }
        }
        .frame(minWidth: 520, minHeight: 420)
        // The toolbar picker already names the pose; the subtitle adds the ligand and exact score.
        .navigationSubtitle(String(format: "%@ · %@ %.2f %@", ligandName, scoringMethod.shortLabel, poseEnergy, scoringMethod.unitLabel))
        .toolbar { toolbarContent }
        .inspector(isPresented: $showContacts) {
            if let scene {
                contactInspector(scene)
                    .inspectorColumnWidth(min: 225, ideal: 265, max: 380)
            }
        }
        .alert("Couldn’t export the diagram", isPresented: Binding(
            get: { exportError != nil }, set: { if !$0 { exportError = nil } }
        )) {
            Button("OK") { exportError = nil }
        } message: { Text(exportError ?? "") }
        .task(id: contactType) {
            isLoading = true
            selectedResidue = nil
            hoveredResidue = nil
            resetView()
            let recorded = ligandSmiles
            let atoms = ligandAtoms
            let bonds = ligandBonds
            let contacts = visibleContacts
            let protein = proteinAtoms
            let hydrogens = proteinHydrogens
            let cached = depiction
            let layout = await Task.detached { () -> (RDKitBridge.Coords2D, DiagramScene)? in
                guard let coords = cached ?? ligandDepiction(smiles: recorded, atoms: atoms, bonds: bonds),
                      let diagram = buildDiagramScene(coords: coords, interactions: contacts, ligandAtoms: atoms,
                                                     proteinAtoms: protein, proteinHydrogens: hydrogens) else { return nil }
                return (coords, diagram)
            }.value
            guard !Task.isCancelled else { return }
            depiction = layout?.0
            scene = layout?.1
            isLoading = false
        }
    }

    private var visibleContacts: [MolecularInteraction] {
        interactions.filter { contact in
            (contactType == nil || contact.type == contactType)
                && proteinAtoms.indices.contains(contact.proteinAtomIndex)
                && ligandAtoms.indices.contains(contact.ligandAtomIndex)
                && contact.distance.isFinite && contact.distance >= 0
        }
    }

    @ViewBuilder
    private func contactInspector(_ scene: DiagramScene) -> some View {
        let rows = scene.residues.filter { $0.matches(residueQuery) }
            .sorted { $0.closestDistance < $1.closestDistance }
        VStack(spacing: 0) {
            TextField("Residue, chain or interaction", text: $residueQuery)
                .textFieldStyle(.roundedBorder)
                .accessibilityIdentifier("diagram_search")
                .padding(DS.Space.m)
            List(rows, id: \.key, selection: $selectedResidue) { residue in
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    Text(residue.key.displayLabel(withChain: true)).font(.headline)
                    ForEach(residue.interactions.sorted { $0.distance < $1.distance }) { contact in
                        HStack(spacing: DS.Space.xs) {
                            Circle().fill(contact.type.themeColor).frame(width: 6, height: 6)
                            Text(contact.type.label)
                            Spacer(minLength: DS.Space.xs)
                            Text(String(format: "%.2f Å", contact.distance)).monospacedDigit()
                        }
                        .font(.callout)
                    }
                }
                .padding(.vertical, DS.Space.xs)
                .tag(residue.key)
            }
            .listStyle(.sidebar)
            .overlay {
                if rows.isEmpty { ContentUnavailableView.search(text: residueQuery) }
            }
            Divider()
            HStack {
                Text("\(rows.count) residues").foregroundStyle(.secondary)
                Spacer()
                if let onSelectResidue {
                    Button("Show in 3D") {
                        if let selectedResidue { onSelectResidue(selectedResidue) }
                    }
                    .disabled(selectedResidue == nil)
                }
            }
            .padding(DS.Space.m)
        }
    }

    // MARK: - Toolbar

    @ToolbarContentBuilder
    private var toolbarContent: some ToolbarContent {
        ToolbarItem {
            Picker("Interaction", selection: $contactType) {
                Text("All types").tag(nil as MolecularInteraction.InteractionType?)
                ForEach(MolecularInteraction.InteractionType.allCases.filter { type in
                    interactions.contains { $0.type == type }
                }, id: \.rawValue) { type in
                    Text(type.label).tag(Optional(type))
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .disabled(interactions.isEmpty)
            .help("Filter the diagram and its export by interaction type")
            .accessibilityIdentifier("diagram_interaction")
        }
        ToolbarItem {
            ControlGroup {
                Button { setZoom(max(0.3, zoomScale - 0.2)) } label: {
                    Label("Zoom Out", systemImage: "minus.magnifyingglass")
                }
                .keyboardShortcut("-", modifiers: .command)
                .help("Zoom out (⌘−)")
                Button { resetView() } label: {
                    Text(isFitted ? "Fit" : String(format: "%.0f%%", zoomScale * 100))
                        .monospacedDigit()
                        .frame(minWidth: 40)
                }
                .help("Zoom to fit the window (or double-click the diagram)")
                Button { setZoom(min(5.0, zoomScale + 0.2)) } label: {
                    Label("Zoom In", systemImage: "plus.magnifyingglass")
                }
                .keyboardShortcut("+", modifiers: .command)
                .help("Zoom in (⌘+)")
            }
            .disabled(scene == nil || isLoading)
        }
        ToolbarItem {
            Toggle(isOn: $showContacts) {
                Label("Contacts", systemImage: "sidebar.right")
            }
            .disabled(scene == nil)
            .help("Find a residue or inspect its contacts")
            .accessibilityIdentifier("diagram_contacts")
        }
        ToolbarItem {
            Toggle(isOn: $showLegend) {
                Label("Legend", systemImage: "list.bullet.rectangle")
            }
            .help(showLegend ? "Hide legend" : "Show legend")
        }
        if energyOverlay != nil {
            ToolbarItem {
                Toggle(isOn: $showEnergyOverlay) {
                    Label("Energy / BUPA", systemImage: "flame")
                }
                .help("Overlay per-atom interaction energy halos (green/red) and buried unsatisfied polar atoms (BUPA)")
            }
        }
        ToolbarItem {
            Menu {
                Button("Export as PNG…") { export(.png) }
                Button("Export as PDF…") { export(.pdf) }
                Button("Export as SVG…") { export(.svg) }
            } label: {
                Label("Export", systemImage: "square.and.arrow.up")
            }
            .disabled(scene == nil || isLoading)
            .help("Export the visible interaction types and their legend on white")
        }
    }

    private func setZoom(_ value: CGFloat) {
        withAnimation(DS.Motion.respecting(reduceMotion, DS.Motion.snappy)) {
            zoomScale = value
            lastZoomScale = value
        }
    }

    /// At the fit-to-window view: no user zoom and no pan.
    private var isFitted: Bool { zoomScale == 1 && panOffset == .zero }

    private func resetView() {
        withAnimation(DS.Motion.respecting(reduceMotion)) {
            zoomScale = 1.0
            panOffset = .zero
            lastZoomScale = 1.0
            lastPanOffset = .zero
        }
    }

    // MARK: - Diagram canvas

    /// Diagram space → view space: fit to the canvas, then the user's zoom/pan.
    private func viewTransform(_ scene: DiagramScene, size: CGSize) -> CGAffineTransform {
        let c = CGPoint(x: size.width / 2, y: size.height / 2)
        return diagramFitTransform(bounds: scene.bounds, in: size)
            .concatenating(CGAffineTransform(translationX: c.x + panOffset.width, y: c.y + panOffset.height)
                .scaledBy(x: zoomScale, y: zoomScale)
                .translatedBy(x: -c.x, y: -c.y))
    }

    private func diagramCanvas(_ scene: DiagramScene) -> some View {
        let palette = DiagramPalette.resolved(dark: colorScheme == .dark)
        let pinned = selectedResidue.flatMap { key in scene.residues.firstIndex { $0.key == key } }
        let activeOverlay: DiagramEnergyOverlay? = (showEnergyOverlay ? energyOverlay : nil).map { ov in
            DiagramEnergyOverlay(atomEnergies: ov.atomEnergies, bupaAtoms: ov.bupaAtoms, selectedAtomIndex: selectedLigandAtom)
        } ?? (selectedLigandAtom.map { DiagramEnergyOverlay(atomEnergies: [:], bupaAtoms: [], selectedAtomIndex: $0) })

        return GeometryReader { geo in
            let transform = viewTransform(scene, size: geo.size)
            RetinaDiagramCanvasView(
                scene: scene,
                palette: palette,
                zoomScale: zoomScale,
                panOffset: panOffset,
                emphasis: hoveredResidue ?? pinned,
                energyOverlay: activeOverlay
            )
            .allowsHitTesting(false)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(palette.paper)
            .contentShape(Rectangle())
            .gesture(
                MagnifyGesture()
                    .onChanged { value in
                        zoomScale = max(0.3, min(5.0, lastZoomScale * value.magnification))
                    }
                    .onEnded { _ in lastZoomScale = zoomScale }
            )
            .simultaneousGesture(
                DragGesture()
                    .onChanged { value in
                        panOffset = CGSize(
                            width: lastPanOffset.width + value.translation.width,
                            height: lastPanOffset.height + value.translation.height)
                    }
                    .onEnded { _ in lastPanOffset = panOffset }
            )
            .onTapGesture(count: 2) { resetView() }
            .onTapGesture { location in
                let p = location.applying(transform.inverted())
                if let hitRes = scene.residues.last(where: { $0.contains(p) })?.key {
                    selectedResidue = hitRes
                    selectedLigandAtom = nil
                    onSelectResidue?(hitRes)
                } else {
                    selectedResidue = nil
                    // Check if a ligand heavy atom was clicked (for 1B exit-vector targeting)
                    var bestAtom: Int? = nil
                    var bestDist: CGFloat = 15.0
                    for (i, pos) in scene.ligand.positions.enumerated() {
                        let d = hypot(pos.x - p.x, pos.y - p.y)
                        if d < bestDist {
                            bestDist = d
                            bestAtom = i
                        }
                    }
                    selectedLigandAtom = bestAtom
                }
            }
            .onContinuousHover { phase in
                switch phase {
                case .active(let location):
                    let p = location.applying(transform.inverted())
                    hoveredResidue = scene.residues.lastIndex { $0.contains(p) }
                case .ended:
                    hoveredResidue = nil
                }
            }
            .overlay {
                if let index = hoveredResidue, scene.residues.indices.contains(index) {
                    // Keep the contact and its distance visible. The label stays
                    // put as the pointer moves along the same side chain.
                    let residue = scene.residues[index]
                    let point = residue.center.applying(transform)
                    let corner = Alignment(horizontal: point.x < geo.size.width / 2 ? .trailing : .leading,
                                           vertical: point.y < geo.size.height / 2 ? .bottom : .top)
                    residueTooltip(residue)
                        .fixedSize()
                        .padding(DS.Space.m)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: corner)
                        .allowsHitTesting(false)
                }
            }
            .overlay(alignment: .bottom) {
                if let atomIdx = selectedLigandAtom, atomIdx < ligandAtoms.count, let onTarget = onTargetAtomForLeadOpt {
                    let atom = ligandAtoms[atomIdx]
                    let atomEnergy = energyOverlay?.atomEnergies[atomIdx]
                    let isBUPA = energyOverlay?.bupaAtoms.contains(atomIdx) ?? false
                    HStack(spacing: DS.Space.m) {
                        Text("Atom #\(atomIdx + 1) (\(atom.element.symbol))")
                            .font(DS.Font.monoSmall.weight(.semibold))
                        if let e = atomEnergy {
                            Text(String(format: "%+.2f kcal/mol", e))
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(e < 0 ? DS.Color.success : DS.Color.scorePoor)
                        }
                        if isBUPA {
                            DSTag("BUPA", tone: .warning)
                        }
                        Button {
                            onTarget(atomIdx)
                        } label: {
                            Label("Optimize from this vector", systemImage: "arrow.up.right.circle.fill")
                        }
                        .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))
                        .controlSize(.small)
                        Button {
                            selectedLigandAtom = nil
                        } label: {
                            Image(systemName: "xmark")
                        }
                        .buttonStyle(.borderless)
                        .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, DS.Space.m)
                    .padding(.vertical, DS.Space.s)
                    .background(.regularMaterial, in: Capsule())
                    .shadow(radius: 4)
                    .padding(.bottom, DS.Space.m)
                }
            }
        }
    }

    private func residueTooltip(_ residue: DiagramScene.Residue) -> some View {
        let contacts = residue.interactions.sorted {
            ($0.type.rawValue, $0.distance) < ($1.type.rawValue, $1.distance)
        }
        return VStack(alignment: .leading, spacing: DS.Space.xxs) {
            HStack(alignment: .firstTextBaseline, spacing: DS.Space.xs) {
                Text(verbatim: "\(residue.key.name) \(residue.key.seq)").font(DS.Font.sectionTitle)
                if !residue.key.chain.isEmpty {
                    Text(verbatim: "chain \(residue.key.chain)")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
            }
            ForEach(contacts.prefix(10), id: \.id) { inter in
                HStack(spacing: DS.Space.xs) {
                    Circle()
                        .fill(inter.type.themeColor)
                        .frame(width: 6, height: 6)
                    Text(inter.type.label).font(DS.Font.secondary)
                    Text(verbatim: proteinAtoms.indices.contains(inter.proteinAtomIndex)
                         ? proteinAtoms[inter.proteinAtomIndex].name.trimmingCharacters(in: .whitespaces) : "")
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                    Text(String(format: "%.1f Å", inter.distance))
                        .font(DS.Font.monoSmall)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }
            if contacts.count > 10 {
                Text("+\(contacts.count - 10) more")
                    .font(DS.Font.caption)
                    .foregroundStyle(.tertiary)
            }
            if onSelectResidue != nil {
                Text("Click to select in 3D")
                    .font(DS.Font.caption)
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(DS.Space.m)
        .background {
            RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor))
                .strokeBorder(.separator, lineWidth: 0.5)
                .shadow(color: .black.opacity(0.1), radius: 4, y: 1)
        }
    }

    // MARK: - Contact list (no 2D layout)

    /// Contacts grouped by residue, closest first: what the diagram would have shown.
    private var residueContacts: [(key: ResidueKey, types: [MolecularInteraction.InteractionType], closest: Float)] {
        var byResidue: [ResidueKey: [MolecularInteraction]] = [:]
        for ixn in visibleContacts {
            let atom = proteinAtoms[ixn.proteinAtomIndex]
            byResidue[ResidueKey(name: atom.residueName, seq: atom.residueSeq, chain: atom.chainID), default: []].append(ixn)
        }
        return byResidue.map { key, contacts in
            let present = Set(contacts.map(\.type))
            return (key: key,
                    types: MolecularInteraction.InteractionType.allCases.filter { present.contains($0) },
                    closest: contacts.map(\.distance).min() ?? 0)
        }
        .sorted { $0.closest < $1.closest }
    }

    /// Shown when RDKit cannot lay the ligand out in 2D: a compact notice and the
    /// contacts as a residue table, so the window still answers "what touches what".
    private var contactListFallback: some View {
        let rows = residueContacts
        return VStack(alignment: .leading, spacing: DS.Space.l) {
            HStack(alignment: .top, spacing: DS.Space.m) {
                Image(systemName: "exclamationmark.triangle")
                    .font(DS.Font.body)
                    .foregroundStyle(DS.Color.warning)
                VStack(alignment: .leading, spacing: DS.Space.xxs) {
                    Text("No 2D layout for this ligand")
                        .font(DS.Font.sectionTitle)
                    Text("RDKit could not derive a 2D depiction from its atoms. Load the ligand from SMILES or an SDF with bond orders to get the diagram; its contacts are listed below.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if rows.isEmpty {
                Text("This pose makes no contacts with the protein.")
                    .font(DS.Font.label)
                    .foregroundStyle(.secondary)
            } else {
                ScrollView {
                    VStack(spacing: 0) {
                        HStack(spacing: DS.Space.m) {
                            Text("Residue").frame(width: 110, alignment: .leading)
                            Text("Interactions").frame(maxWidth: .infinity, alignment: .leading)
                            Text("Closest").frame(width: 64, alignment: .trailing)
                        }
                        .font(DS.Font.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, DS.Space.l)
                        .frame(height: DS.Size.rowHeight + DS.Space.xs)
                        Divider()
                        ForEach(Array(rows.enumerated()), id: \.element.key) { position, row in
                            if position > 0 { Divider().padding(.leading, DS.Space.l) }
                            HStack(spacing: DS.Space.m) {
                                Text(verbatim: "\(row.key.name) \(row.key.seq)\(row.key.chain.isEmpty ? "" : " · \(row.key.chain)")")
                                    .font(DS.Font.mono)
                                    .frame(width: 110, alignment: .leading)
                                FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                                    ForEach(row.types, id: \.rawValue) { type in
                                        DSTag(type.label, tint: type.themeColor)
                                    }
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                Text(String(format: "%.1f Å", row.closest))
                                    .font(DS.Font.monoSmall)
                                    .monospacedDigit()
                                    .foregroundStyle(.secondary)
                                    .frame(width: 64, alignment: .trailing)
                            }
                            .padding(.horizontal, DS.Space.l)
                            .padding(.vertical, DS.Space.s)
                            .accessibilityElement(children: .combine)
                        }
                    }
                    .dsCard(padding: 0)
                }
            }
        }
        .padding(DS.Space.xxl)
        .frame(maxWidth: 720, maxHeight: .infinity, alignment: .topLeading)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    // MARK: - Legend

    /// Legend of what the diagram actually draws (not every detected atom pair).
    private func legend(_ scene: DiagramScene) -> some View {
        let palette = DiagramPalette.resolved(dark: colorScheme == .dark)
        return VStack(alignment: .leading, spacing: DS.Space.s) {
            Divider()
            VStack(alignment: .leading, spacing: DS.Space.s) {
                if !scene.drawnTypes.isEmpty {
                    legendRow("Interactions") {
                        ForEach(scene.drawnTypes, id: \.rawValue) { type in
                            HStack(spacing: DS.Space.xs) {
                                legendSample(.interaction(type), palette: palette)
                                Text(type.label)
                                Text("\(scene.drawnCount(type))").monospacedDigit().foregroundStyle(.tertiary)
                            }
                        }
                    }
                }
                HStack(alignment: .firstTextBaseline, spacing: 0) {
                    legendRow("Residues") {
                        ForEach(scene.residueClasses, id: \.self) { cls in
                            HStack(spacing: DS.Space.xs) {
                                legendSample(.residueClass(cls), palette: palette)
                                Text(cls.label)
                            }
                        }
                    }
                    Spacer(minLength: DS.Space.m)
                    Text("\(scene.residues.count) residues · distances in Å")
                        .font(DS.Font.secondary)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.bottom, DS.Space.m)
        }
        .background(.bar)
    }

    private func legendSample(_ item: DiagramLegendItem, palette: DiagramPalette) -> some View {
        Canvas { context, size in
            DiagramFigureLayout.drawSample(item, at: CGPoint(x: 0, y: size.height / 2),
                                           on: CanvasDiagramSurface(context), palette: palette)
        }
        .frame(width: DiagramFigureLayout.sampleSize.width, height: DiagramFigureLayout.sampleSize.height)
        .accessibilityHidden(true)
    }

    private func legendRow<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: DS.Space.l) {
            Text(title)
                .font(DS.Font.eyebrow)
                .textCase(.uppercase)
                .tracking(0.6)
                .foregroundStyle(.tertiary)
                .frame(width: DS.Size.labelColumn, alignment: .leading)
            FlowLayout(spacing: DS.Space.l, lineSpacing: DS.Space.xs) { content() }
                .font(DS.Font.label)
                .foregroundStyle(.primary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: - Export

    /// Exports the figure (diagram at 1:1 plus a legend) with the light palette on
    /// white paper, whatever the app appearance. PDF and SVG are vector.
    private func export(_ format: ExportFormat) {
        guard let s = scene else { return }
        let panel = NSSavePanel()
        let baseName = "interaction_diagram_pose\(poseIndex + 1)"
        switch format {
        case .png:
            panel.allowedContentTypes = [.png]
            panel.nameFieldStringValue = "\(baseName).png"
        case .pdf:
            panel.allowedContentTypes = [.pdf]
            panel.nameFieldStringValue = "\(baseName).pdf"
        case .svg:
            panel.allowedContentTypes = [.svg]
            panel.nameFieldStringValue = "\(baseName).svg"
        }
        guard panel.runModal() == .OK, let url = panel.url else { return }

        do {
            try Self.exportData(s, as: format).write(to: url, options: .atomic)
        } catch {
            exportError = error.localizedDescription
        }
    }

    @MainActor
    static func exportData(_ s: DiagramScene, as format: ExportFormat) throws -> Data {
        let palette = DiagramPalette.resolved(dark: false)
        let layout = DiagramFigureLayout(scene: s)
        if format == .svg {
            let surface = SVGDiagramSurface(size: layout.size)
            drawFigure(s, layout: layout, on: surface, palette: palette)
            return Data(surface.document.utf8)
        }

        let renderer = ImageRenderer(content:
            Canvas { context, _ in
                drawFigure(s, layout: layout, on: CanvasDiagramSurface(context), palette: palette)
            }
            .frame(width: layout.size.width, height: layout.size.height)
            .environment(\.colorScheme, .light)
        )
        if format == .png {
            renderer.scale = 3.0
            guard let cgImage = renderer.cgImage,
                  let png = NSBitmapImageRep(cgImage: cgImage).representation(using: .png, properties: [:])
            else { throw CocoaError(.fileWriteUnknown) }
            return png
        }

        let data = NSMutableData()
        guard let consumer = CGDataConsumer(data: data) else { throw CocoaError(.fileWriteUnknown) }
        renderer.render { renderSize, draw in
            var box = CGRect(origin: .zero, size: renderSize)
            guard let pdf = CGContext(consumer: consumer, mediaBox: &box, nil) else { return }
            pdf.beginPDFPage(nil)
            draw(pdf)
            pdf.endPDFPage()
            pdf.closePDF()
        }
        guard data.length > 0 else { throw CocoaError(.fileWriteUnknown) }
        return data as Data
    }
}

// MARK: - Native Retina Vector Canvas (CoreGraphics + CoreText)

/// Renders `DiagramScene` via CoreGraphics directly onto a Retina-backed `NSView` so lines,
/// dashes, and atom/residue glyphs are razor-sharp on the very first opening frame and at any zoom.
private struct RetinaDiagramCanvasView: NSViewRepresentable {
    let scene: DiagramScene
    let palette: DiagramPalette
    let zoomScale: CGFloat
    let panOffset: CGSize
    let emphasis: Int?
    let energyOverlay: DiagramEnergyOverlay?

    func makeNSView(context: Context) -> DiagramNSView {
        let view = DiagramNSView()
        view.wantsLayer = true
        view.layer?.contentsScale = NSScreen.main?.backingScaleFactor ?? 2.0
        view.layerContentsRedrawPolicy = .onSetNeedsDisplay
        update(view)
        return view
    }

    func updateNSView(_ nsView: DiagramNSView, context: Context) {
        update(nsView)
    }

    private func update(_ view: DiagramNSView) {
        view.scene = scene
        view.palette = palette
        view.zoomScale = zoomScale
        view.panOffset = panOffset
        view.emphasis = emphasis
        view.energyOverlay = energyOverlay
        view.needsDisplay = true
    }

    final class DiagramNSView: NSView {
        var scene: DiagramScene?
        var palette: DiagramPalette?
        var zoomScale: CGFloat = 1.0
        var panOffset: CGSize = .zero
        var emphasis: Int?
        var energyOverlay: DiagramEnergyOverlay?

        override var isFlipped: Bool { true }
        override var isOpaque: Bool { true }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            if let scale = window?.backingScaleFactor {
                layer?.contentsScale = scale
            }
            needsDisplay = true
        }

        override func viewDidChangeBackingProperties() {
            super.viewDidChangeBackingProperties()
            if let scale = window?.backingScaleFactor {
                layer?.contentsScale = scale
            }
            needsDisplay = true
        }

        override func setFrameSize(_ newSize: NSSize) {
            super.setFrameSize(newSize)
            needsDisplay = true
        }

        override func draw(_ dirtyRect: NSRect) {
            guard let ctx = NSGraphicsContext.current?.cgContext,
                  let scene, let palette,
                  bounds.width > 1, bounds.height > 1
            else { return }

            ctx.setFillColor(NSColor(palette.paper).cgColor)
            ctx.fill(bounds)

            let c = CGPoint(x: bounds.width / 2, y: bounds.height / 2)
            let transform = diagramFitTransform(bounds: scene.bounds, in: bounds.size)
                .concatenating(CGAffineTransform(translationX: c.x + panOffset.width, y: c.y + panOffset.height)
                    .scaledBy(x: zoomScale, y: zoomScale)
                    .translatedBy(x: -c.x, y: -c.y))

            let surface = CGDiagramSurface(ctx)
            surface.concatenate(transform)
            drawScene(scene, on: surface, palette: palette, emphasis: emphasis, energyOverlay: energyOverlay)
        }
    }
}
