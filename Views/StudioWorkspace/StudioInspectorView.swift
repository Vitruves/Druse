// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI

/// Enriched Studio Right Inspector:
/// - Explicit Camera & Centering bar (Fit All, Protein, Ligand, Pocket, Selection, Reset)
/// - Explicit Receptor & Per-Chain rows (visibility eye, Studio color/scope popover, center-on-chain, extract/isolate/remove)
/// - Explicit Active Ligand card (render mode, carbon color swatches, formal charge, conformer stepper, center)
/// - Global Coloring / Lighting / Hydrogens / Sidechains, Molecular Surface & Z-Slab Clipping
/// - Live Selection readout & quick actions.
struct StudioInspectorView: View {
    @Environment(AppViewModel.self) private var viewModel
    @AppStorage("ui.showDrusioAvatar") private var showDrusioAvatar = true

    @State private var expandedChains = true
    @State private var expandedLigand = true
    @State private var expandedStyle = true
    @State private var expandedSurface = false
    @State private var expandedSlab = false
    @State private var colorPopoverChainID: String? = nil

    private static let quickSwatches: [SIMD3<Float>] = [
        SIMD3(0.25, 0.55, 0.95), // blue
        SIMD3(0.10, 0.78, 0.88), // cyan
        SIMD3(0.22, 0.78, 0.45), // green
        SIMD3(0.92, 0.78, 0.22), // gold
        SIMD3(0.95, 0.55, 0.18), // orange
        SIMD3(0.90, 0.30, 0.32), // red
        SIMD3(0.75, 0.38, 0.88), // purple
        SIMD3(0.88, 0.42, 0.68), // pink
        SIMD3(0.68, 0.70, 0.74), // silver
        SIMD3(0.45, 0.48, 0.54)  // slate
    ]

    private var hasAnyStructure: Bool {
        viewModel.molecules.protein != nil || viewModel.molecules.ligand != nil
    }

    var body: some View {
        VStack(spacing: 0) {
            // Inspector header
            HStack(spacing: DS.Space.s) {
                Image(systemName: "sidebar.right")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(DS.Color.accent)
                Text("Inspector")
                    .font(DS.Font.sectionTitle)
                Spacer()
                if hasAnyStructure {
                    Button {
                        viewModel.resetView()
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 11))
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .help("Reset camera view")
                }
            }
            .padding(.horizontal, DS.Space.l)
            .padding(.vertical, DS.Space.m)

            Divider()

            if !hasAnyStructure {
                VStack(spacing: DS.Space.s) {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 26))
                        .foregroundStyle(.tertiary)
                    Text("No Structure Loaded")
                        .font(DS.Font.sectionTitle)
                        .foregroundStyle(.secondary)
                    Text("Load a protein or ligand from the left rail to inspect chains, coloring, surfaces and centering.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.tertiary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, DS.Space.xl)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                GeometryReader { geo in
                    ScrollView(.vertical) {
                        VStack(alignment: .leading, spacing: DS.Space.m) {
                            cameraCenteringCard
                            if let protein = viewModel.molecules.protein {
                                receptorChainsCard(protein)
                            }
                            if let ligand = viewModel.molecules.ligand {
                                activeLigandCard(ligand)
                            }
                            globalStyleCard
                            surfaceCard
                            zSlabCard
                            selectionCard
                            if viewModel.molecules.protein != nil {
                                subsetsCard
                            }
                        }
                        .padding(DS.Space.m)
                        // Allow the last controls to scroll clear of the floating assistant when visible.
                        .padding(.bottom, showDrusioAvatar ? AssistantCornerAvatar.size : 0)
                        .frame(width: geo.size.width, alignment: .leading)
                    }
                }
            }
        }
    }

    // MARK: - 1. Camera & Centering Quick Bar

    private var cameraCenteringCard: some View {
        inspectorCard(title: "Camera & Centering", icon: "scope") {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)], spacing: 6) {
                centerButton("Fit Scene", icon: "viewfinder", enabled: hasAnyStructure) {
                    viewModel.fitToView()
                }
                centerButton("Protein", icon: "atom", enabled: viewModel.molecules.protein != nil) {
                    viewModel.fitToProtein()
                }
                centerButton("Ligand", icon: "hexagon", enabled: viewModel.molecules.ligand != nil) {
                    viewModel.fitToLigand()
                }
                centerButton("Pocket", icon: "circle.dashed", enabled: viewModel.docking.selectedPocket != nil) {
                    if let p = viewModel.docking.selectedPocket {
                        viewModel.focusOnPocket(p)
                    }
                }
            }
            if !viewModel.workspace.selectedAtomIndices.isEmpty || !viewModel.workspace.selectedResidueIndices.isEmpty {
                Button {
                    viewModel.centerOnSelection()
                } label: {
                    Label("Center on Selection", systemImage: "scope")
                        .font(DS.Font.secondary.weight(.medium))
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
    }

    private func centerButton(_ title: String, icon: String, enabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: icon)
                    .font(.system(size: 11))
                Text(title)
                    .font(DS.Font.secondary.weight(.medium))
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 4)
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .disabled(!enabled)
    }

    // MARK: - 2. Explicit Receptor & Chains Card (Studio Style)

    private func receptorChainsCard(_ protein: Molecule) -> some View {
        let waterCount = protein.residues.filter(\.isWater).count
        let metalSet: Set<Element> = [.Zn, .Mg, .Fe, .Mn, .Ca, .Cu, .Co, .Ni, .Na, .K]
        let metalCount = protein.atoms.filter { metalSet.contains($0.element) }.count

        return inspectorCard(
            title: "Receptor · \(protein.name)",
            icon: "atom",
            accent: DS.Color.protein,
            trailing: {
                HStack(spacing: 6) {
                    if viewModel.molecules.proteinPrepared {
                        Image(systemName: "checkmark.seal.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(DS.Color.success)
                            .help("Receptor prepared")
                    }
                    Button {
                        viewModel.workspace.showProtein.toggle()
                        viewModel.pushToRenderer()
                    } label: {
                        Image(systemName: viewModel.workspace.showProtein ? "eye.fill" : "eye.slash")
                            .font(.system(size: 11))
                            .foregroundStyle(viewModel.workspace.showProtein ? DS.Color.protein : .secondary)
                    }
                    .buttonStyle(.plain)
                    .help(viewModel.workspace.showProtein ? "Hide receptor" : "Show receptor")
                }
            }
        ) {
            // Summary line
            HStack(spacing: 6) {
                Text("\(protein.atomCount.formatted()) atoms · \(protein.residues.count) res")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                if waterCount > 0 {
                    tagPill("\(waterCount) H₂O", color: DS.Color.water)
                }
                if metalCount > 0 {
                    tagPill("\(metalCount) Metal", color: DS.Color.metal)
                }
            }

            // Receptor render mode
            Picker("Protein Mode", selection: Binding(
                get: { viewModel.workspace.renderMode },
                set: { viewModel.setRenderMode($0) }
            )) {
                ForEach(RenderMode.allCases, id: \.self) { m in
                    Text(shortRenderTitle(m)).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .controlSize(.small)
            .labelsHidden()

            // Explicit per-chain Studio rows
            DisclosureGroup(isExpanded: $expandedChains) {
                VStack(spacing: 4) {
                    ForEach(Array(protein.chains.enumerated()), id: \.element.id) { idx, chain in
                        chainInspectorRow(chain: chain, paletteIdx: idx, protein: protein)
                    }
                }
                .padding(.top, 4)
            } label: {
                Text("Chains (\(protein.chains.count))")
                    .font(DS.Font.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func chainInspectorRow(chain: Chain, paletteIdx: Int, protein: Molecule) -> some View {
        let isHidden = viewModel.workspace.hiddenChainIDs.contains(chain.id)
        let color = resolvedChainColor(chainID: chain.id, paletteIdx: paletteIdx)
        let mode = viewModel.workspace.chainColorModes[chain.id] ?? .chainDefault

        return HStack(spacing: 6) {
            // Eye visibility
            Button {
                viewModel.toggleChainVisibility(chain.id)
            } label: {
                Image(systemName: isHidden ? "eye.slash" : "eye")
                    .font(.system(size: 11))
                    .foregroundStyle(isHidden ? .tertiary : .secondary)
                    .frame(width: 16)
            }
            .buttonStyle(.plain)

            // Color swatch popover (Studio per-chain coloring!)
            Button {
                colorPopoverChainID = (colorPopoverChainID == chain.id) ? nil : chain.id
            } label: {
                Circle()
                    .fill(mode == .cpk ? Color.secondary.opacity(0.35) : color)
                    .frame(width: 12, height: 12)
                    .overlay(
                        Circle().strokeBorder(Color.primary.opacity(0.3), lineWidth: 0.75)
                    )
            }
            .buttonStyle(.plain)
            .help("Customize chain \(chain.id) coloring")
            .popover(isPresented: Binding(
                get: { colorPopoverChainID == chain.id },
                set: { if !$0 { colorPopoverChainID = nil } }
            ), arrowEdge: .leading) {
                chainColorPopover(chainID: chain.id, paletteIdx: paletteIdx)
            }

            // Chain label & residue count
            Text("Chain \(chain.id)")
                .font(DS.Font.secondary.weight(.semibold))
                .foregroundStyle(isHidden ? .secondary : .primary)

            Text("\(chain.residueIndices.count) res")
                .font(DS.Font.monoSmall)
                .foregroundStyle(.secondary)

            Spacer(minLength: 2)

            // Center on chain
            Button {
                viewModel.selectChain(chain.id)
                viewModel.centerOnSelection()
            } label: {
                Image(systemName: "scope")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Select and center camera on Chain \(chain.id)")

            // Chain actions menu
            Menu {
                Button("Select Chain \(chain.id)") { viewModel.selectChain(chain.id) }
                Button("Isolate Chain \(chain.id)") {
                    for other in protein.chains where other.id != chain.id {
                        viewModel.workspace.hiddenChainIDs.insert(other.id)
                    }
                    viewModel.workspace.hiddenChainIDs.remove(chain.id)
                    viewModel.pushToRenderer()
                }
                Button("Show All Chains") {
                    viewModel.workspace.hiddenChainIDs.removeAll()
                    viewModel.pushToRenderer()
                }
                Divider()
                Button("Extract as Active Ligand") { viewModel.extractChainAsLigand(chainID: chain.id) }
                Button("Remove Chain", role: .destructive) { viewModel.removeChain(chainID: chain.id) }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .frame(width: 18, height: 18)
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 18)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .background(RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous).fill(DS.Color.controlFill.opacity(0.55)))
    }

    private func chainColorPopover(chainID: String, paletteIdx: Int) -> some View {
        let currentMode = viewModel.workspace.chainColorModes[chainID] ?? .chainDefault
        let currentScope = viewModel.workspace.chainColorScopes[chainID] ?? .carbonsOnly

        return VStack(alignment: .leading, spacing: DS.Space.m) {
            Text("Chain \(chainID) Coloring")
                .font(DS.Font.sectionTitle)

            Picker("Mode", selection: Binding(
                get: { currentMode },
                set: { newMode in
                    viewModel.workspace.chainColorModes[chainID] = newMode
                    if newMode == .custom && viewModel.workspace.chainColorOverrides[chainID] == nil {
                        let pal = WorkspaceState.MoleculeColorScheme.chainPalette
                        viewModel.workspace.chainColorOverrides[chainID] = pal[paletteIdx % pal.count]
                    }
                    viewModel.pushToRenderer()
                }
            )) {
                Text("CPK").tag(WorkspaceState.ChainColorMode.cpk)
                Text("Chain").tag(WorkspaceState.ChainColorMode.chainDefault)
                Text("Custom").tag(WorkspaceState.ChainColorMode.custom)
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if currentMode != .cpk {
                Picker("Apply To", selection: Binding(
                    get: { currentScope },
                    set: { scope in
                        viewModel.workspace.chainColorScopes[chainID] = scope
                        viewModel.pushToRenderer()
                    }
                )) {
                    Text("Carbons Only").tag(WorkspaceState.ChainColorScope.carbonsOnly)
                    Text("All Atoms").tag(WorkspaceState.ChainColorScope.allAtoms)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                LazyVGrid(columns: Array(repeating: GridItem(.fixed(24), spacing: 6), count: 5), spacing: 6) {
                    ForEach(Array(Self.quickSwatches.enumerated()), id: \.offset) { _, rgb in
                        Button {
                            viewModel.workspace.chainColorModes[chainID] = .custom
                            viewModel.workspace.chainColorOverrides[chainID] = rgb
                            viewModel.pushToRenderer()
                        } label: {
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .fill(Color(red: Double(rgb.x), green: Double(rgb.y), blue: Double(rgb.z)))
                                .frame(width: 22, height: 22)
                                .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(Color.primary.opacity(0.25), lineWidth: 0.75))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(DS.Space.l)
        .frame(width: 230)
    }

    // MARK: - 3. Explicit Active Ligand Card

    private func activeLigandCard(_ ligand: Molecule) -> some View {
        let heavy = ligand.atoms.filter { $0.element != .H }.count
        let charge = ligand.atoms.reduce(0) { $0 + $1.formalCharge }
        let confCount = viewModel.workspace.ligandConformers.count

        return inspectorCard(
            title: "Ligand · \(ligand.name)",
            icon: "hexagon.fill",
            accent: DS.Color.ligand,
            trailing: {
                HStack(spacing: 6) {
                    Button {
                        viewModel.fitToLigand()
                    } label: {
                        Image(systemName: "scope")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help("Center on ligand")

                    Button {
                        viewModel.workspace.showLigand.toggle()
                        viewModel.pushToRenderer()
                    } label: {
                        Image(systemName: viewModel.workspace.showLigand ? "eye.fill" : "eye.slash")
                            .font(.system(size: 11))
                            .foregroundStyle(viewModel.workspace.showLigand ? DS.Color.ligand : .secondary)
                    }
                    .buttonStyle(.plain)
                }
            }
        ) {
            HStack(spacing: 6) {
                Text("\(heavy) heavy · \(ligand.atomCount) atoms")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                if charge != 0 {
                    tagPill(charge > 0 ? "+\(charge)" : "\(charge)", color: charge > 0 ? DS.Color.info : DS.Color.danger)
                }
            }

            // Ligand representation override
            Picker("Ligand Mode", selection: Binding(
                get: { viewModel.workspace.effectiveLigandRenderMode },
                set: { viewModel.setLigandRenderMode($0) }
            )) {
                Text("B&S").tag(RenderMode.ballAndStick)
                Text("Wire").tag(RenderMode.wireframe)
                Text("VDW").tag(RenderMode.spaceFilling)
            }
            .pickerStyle(.segmented)
            .controlSize(.small)
            .labelsHidden()

            HStack(spacing: 5) {
                Text("Carbons")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                Spacer(minLength: 0)
                ligandSwatch("CPK", color: WorkspaceState.cpkCarbon)
                ligandSwatch("Gold", color: WorkspaceState.focusGold)
                ligandSwatch("Cyan", color: SIMD3(0.15, 0.82, 0.88))
                ligandSwatch("Green", color: SIMD3(0.32, 0.85, 0.45))
                ligandSwatch("Magenta", color: SIMD3(0.92, 0.40, 0.75))
            }

            // Conformer stepper if multi-conformer
            if confCount > 1 {
                HStack(spacing: 6) {
                    Text("Conformer")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        let prev = (viewModel.workspace.activeConformerIndex - 1 + confCount) % confCount
                        viewModel.switchConformer(to: prev)
                    } label: {
                        Image(systemName: "chevron.left").font(.system(size: 10, weight: .bold))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)

                    Text("\(viewModel.workspace.activeConformerIndex + 1) / \(confCount)")
                        .font(DS.Font.monoSmall)
                        .frame(minWidth: 42)

                    Button {
                        let next = (viewModel.workspace.activeConformerIndex + 1) % confCount
                        viewModel.switchConformer(to: next)
                    } label: {
                        Image(systemName: "chevron.right").font(.system(size: 10, weight: .bold))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
            }
        }
    }

    private func ligandSwatch(_ name: String, color: SIMD3<Float>) -> some View {
        let current = viewModel.workspace.effectiveLigandCarbonColor ?? WorkspaceState.cpkCarbon
        let selected = current == color
        return Button {
            viewModel.setLigandCarbonColor(color)
        } label: {
            if color == WorkspaceState.cpkCarbon {
                Text(name)
                    .font(.system(size: 9.5, weight: .semibold))
                    .padding(.horizontal, 6)
                    .frame(height: 18)
                    .background(selected ? DS.Color.accentSoft : DS.Color.controlFill, in: Capsule())
                    .overlay(Capsule().strokeBorder(selected ? DS.Color.accent : .clear))
            } else {
                Circle()
                    .fill(Color(red: Double(color.x), green: Double(color.y), blue: Double(color.z)))
                    .frame(width: 14, height: 14)
                    .overlay(Circle().strokeBorder(Color.primary.opacity(0.3), lineWidth: 0.75))
                    .padding(2)
                    .overlay(Circle().strokeBorder(selected ? Color.primary : .clear, lineWidth: 1.5))
                    .contentShape(Rectangle())
            }
        }
        .buttonStyle(.plain)
        .help("Ligand carbons: \(name)")
        .accessibilityLabel("Ligand carbons: \(name)")
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    // MARK: - 4. Global Coloring & Display Card

    private var globalStyleCard: some View {
        inspectorCard(title: "Coloring & Display", icon: "paintpalette") {
            Picker("Color Scheme", selection: Binding(
                get: { viewModel.workspace.colorScheme },
                set: { viewModel.setColorScheme($0) }
            )) {
                Text("CPK").tag(WorkspaceState.MoleculeColorScheme.element)
                Text("Focus").tag(WorkspaceState.MoleculeColorScheme.ligandFocus)
                Text("Chain").tag(WorkspaceState.MoleculeColorScheme.chainColored)
            }
            .pickerStyle(.segmented)
            .controlSize(.small)
            .labelsHidden()

            HStack {
                Toggle("Hydrogens", isOn: Binding(
                    get: { viewModel.workspace.showHydrogens },
                    set: { _ in viewModel.toggleHydrogens() }
                ))
                Spacer()
                Toggle("Dir. Light", isOn: Binding(
                    get: { viewModel.workspace.useDirectionalLighting },
                    set: { _ in viewModel.toggleLighting() }
                ))
            }
            .toggleStyle(.checkbox)
            .font(DS.Font.secondary)

            Toggle("Depth Cue", isOn: Binding(
                get: { viewModel.workspace.depthCueing },
                set: { viewModel.setDepthCueing($0) }
            ))
            .toggleStyle(.checkbox)
            .font(DS.Font.secondary)

            if viewModel.workspace.renderMode == .ribbon {
                HStack {
                    Text("Sidechains")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("Sidechains", selection: Binding(
                        get: { viewModel.workspace.sideChainDisplay },
                        set: { val in
                            viewModel.workspace.sideChainDisplay = val
                            viewModel.pushToRenderer()
                        }
                    )) {
                        ForEach(SideChainDisplay.allCases, id: \.self) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 130)
                }
            }
        }
    }

    // MARK: - 5. Molecular Surface Card

    private var surfaceCard: some View {
        inspectorCard(
            title: "Molecular Surface",
            icon: "circle.hexagongrid",
            trailing: {
                HStack(spacing: 6) {
                    if viewModel.workspace.isGeneratingSurface {
                        ProgressView().controlSize(.mini)
                    }
                    Toggle("Molecular Surface", isOn: Binding(
                        get: { viewModel.workspace.showSurface },
                        set: { viewModel.setSurfaceVisible($0) }
                    ))
                    .disabled(viewModel.renderer == nil)
                    .accessibilityIdentifier("inspector.surface")
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .labelsHidden()
                }
            }
        ) {
            if viewModel.workspace.showSurface {
                Picker("Surface Color", selection: Binding(
                    get: { viewModel.workspace.surfaceColorMode },
                    set: { viewModel.setSurfaceColorMode($0) }
                )) {
                    Text("Flat").tag(SurfaceColorMode.uniform)
                    Text("ESP").tag(SurfaceColorMode.esp)
                    Text("Hyd").tag(SurfaceColorMode.hydrophobicity)
                    Text("Phar").tag(SurfaceColorMode.pharmacophore)
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()

                HStack(spacing: 6) {
                    Text("Opacity")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Slider(value: Binding(
                        get: { Double(viewModel.workspace.surfaceOpacity) },
                        set: { v in
                            viewModel.workspace.surfaceOpacity = Float(v)
                            viewModel.renderer?.surfaceOpacity = Float(v)
                        }
                    ), in: 0.15...1.0)
                    Text("\(Int(viewModel.workspace.surfaceOpacity * 100))%")
                        .font(DS.Font.monoSmall)
                        .frame(width: 32, alignment: .trailing)
                }
            } else {
                Text(viewModel.molecules.protein == nil
                     ? "Show the molecular surface of the active ligand."
                     : "Show the receptor surface and color it by electrostatics, hydrophobicity or pharmacophore.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: - 6. Z-Slab Clipping Card

    private var zSlabCard: some View {
        inspectorCard(
            title: "Z-Slab Clipping",
            icon: "square.stack.3d.forward.dottedline",
            trailing: {
                Toggle("", isOn: Binding(
                    get: { viewModel.workspace.enableClipping },
                    set: { enabled in
                        viewModel.workspace.enableClipping = enabled
                        viewModel.renderer?.enableClipping = enabled
                    }
                ))
                .toggleStyle(.switch)
                .controlSize(.mini)
                .labelsHidden()
            }
        ) {
            if viewModel.workspace.enableClipping {
                HStack(spacing: 6) {
                    Text("Depth")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                        .frame(width: 42, alignment: .leading)
                    Slider(value: Binding(
                        get: { Double(viewModel.workspace.slabThickness) },
                        set: { v in
                            viewModel.workspace.slabThickness = Float(v)
                            viewModel.renderer?.slabHalfThickness = Float(v) * 0.5
                        }
                    ), in: 6...60)
                    Text(String(format: "%.0f Å", viewModel.workspace.slabThickness))
                        .font(DS.Font.monoSmall)
                        .frame(width: 34, alignment: .trailing)
                }

                HStack(spacing: 6) {
                    Text("Offset")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                        .frame(width: 42, alignment: .leading)
                    Slider(value: Binding(
                        get: { Double(viewModel.workspace.slabOffset) },
                        set: { v in
                            viewModel.workspace.slabOffset = Float(v)
                            viewModel.renderer?.slabOffset = Float(v)
                        }
                    ), in: -30...30)
                    Text(String(format: "%+.0f Å", viewModel.workspace.slabOffset))
                        .font(DS.Font.monoSmall)
                        .frame(width: 34, alignment: .trailing)
                }
            }
        }
    }

    // MARK: - 7. Active Selection & Mode Card

    private var selectionCard: some View {
        let atomCount = viewModel.workspace.selectedAtomIndices.count
        let resCount = viewModel.workspace.selectedResidueIndices.count
        let mode = viewModel.workspace.selectionMode

        return inspectorCard(
            title: "Selection",
            icon: "cursorarrow.click.2",
            trailing: {
                Picker("Selection Mode", selection: Binding(
                    get: { viewModel.workspace.selectionMode },
                    set: { viewModel.workspace.selectionMode = $0 }
                )) {
                    Text("Res").tag(WorkspaceState.SelectionMode.residue)
                    Text("Atom").tag(WorkspaceState.SelectionMode.atom)
                }
                .pickerStyle(.segmented)
                .controlSize(.mini)
                .labelsHidden()
                .fixedSize()
            }
        ) {
            if mode == .atom {
                if atomCount == 0 {
                    Text("Click an atom in 3D or ⌥-drag to box-select.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                } else if atomCount == 1, let atom = viewModel.selectedAtom {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("\(atom.name) (\(atom.element.symbol))")
                                .font(DS.Font.secondary.weight(.semibold))
                            Spacer()
                            Text("\(atom.residueName) \(atom.residueSeq) · Ch.\(atom.chainID)")
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.secondary)
                        }
                        Text(String(format: "XYZ: (%.2f, %.2f, %.2f) · q = %+.2f", atom.position.x, atom.position.y, atom.position.z, atom.charge))
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                    }
                    selectionActionButtons
                } else {
                    Text("\(atomCount) atoms selected")
                        .font(DS.Font.secondary.weight(.medium))
                    selectionActionButtons
                }
            } else {
                if resCount == 0 {
                    Text("Click a residue in 3D or Sequence Editor; ⌥-drag to box-select.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                } else if resCount == 1,
                          let prot = viewModel.molecules.protein,
                          let idx = viewModel.workspace.selectedResidueIndices.first,
                          idx < prot.residues.count {
                    let res = prot.residues[idx]
                    HStack {
                        Text("\(res.name) \(res.sequenceNumber)")
                            .font(DS.Font.secondary.weight(.semibold))
                        Spacer()
                        Text("Ch.\(res.chainID) · \(res.atomIndices.count) atoms")
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                    }
                    selectionActionButtons
                } else {
                    Text("\(resCount) residues · \(atomCount) atoms")
                        .font(DS.Font.secondary.weight(.medium))
                    selectionActionButtons
                }
            }
        }
    }

    private var selectionActionButtons: some View {
        LazyVGrid(columns: [GridItem(.flexible(), spacing: 5), GridItem(.flexible(), spacing: 5)], spacing: 5) {
            Button("Center") { viewModel.centerOnSelection() }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .frame(maxWidth: .infinity)
            Button("Pocket") { viewModel.definePocketFromSelection() }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .frame(maxWidth: .infinity)
            Button("Hide") { viewModel.hideSelection() }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .frame(maxWidth: .infinity)
            Button("Clear") { viewModel.deselectAll() }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .frame(maxWidth: .infinity)
        }
    }

    // MARK: - 8. Residue Subsets Card

    private var subsetsCard: some View {
        inspectorCard(
            title: "Subsets (\(viewModel.workspace.residueSubsets.count))",
            icon: "square.stack.3d.up",
            trailing: {
                Button {
                    viewModel.createSubsetFromSelection()
                } label: {
                    Image(systemName: "plus")
                        .font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                .disabled(viewModel.workspace.selectedResidueIndices.isEmpty)
                .help("Save selected residues as a named subset")
            }
        ) {
            if viewModel.workspace.residueSubsets.isEmpty {
                Text("Select residues, then click + to save them as a reusable subset.")
                    .font(DS.Font.caption)
                    .foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(spacing: 4) {
                    ForEach(viewModel.workspace.residueSubsets) { subset in
                        HStack(spacing: 6) {
                            Circle()
                                .fill(Color(red: Double(subset.color.x), green: Double(subset.color.y), blue: Double(subset.color.z)))
                                .frame(width: 9, height: 9)
                            Text(subset.name)
                                .font(DS.Font.secondary.weight(.medium))
                                .lineLimit(1)
                            Text("\(subset.residueIndices.count)")
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.secondary)
                            Spacer(minLength: 2)
                            Button { viewModel.selectSubset(id: subset.id) } label: {
                                Image(systemName: "selection.pin.in.out").font(.system(size: 10))
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(.secondary)
                            .help("Select subset")

                            Button { viewModel.definePocketFromSubset(id: subset.id) } label: {
                                Image(systemName: "scope").font(.system(size: 10))
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(DS.Color.pocket)
                            .help("Define pocket from subset")

                            Button { viewModel.deleteSubset(id: subset.id) } label: {
                                Image(systemName: "trash").font(.system(size: 10))
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(.secondary)
                            .help("Delete subset")

                            Toggle("", isOn: Binding(
                                get: { subset.isVisible },
                                set: { _ in viewModel.toggleSubsetVisibility(id: subset.id) }
                            ))
                            .toggleStyle(.switch)
                            .controlSize(.mini)
                            .labelsHidden()
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 4)
                        .background(RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous).fill(DS.Color.controlFill.opacity(0.55)))
                    }
                }
            }
        }
    }

    // MARK: - Helpers

    private func resolvedChainColor(chainID: String, paletteIdx: Int) -> Color {
        if let custom = viewModel.workspace.chainColorOverrides[chainID],
           viewModel.workspace.chainColorModes[chainID] == .custom {
            return Color(red: Double(custom.x), green: Double(custom.y), blue: Double(custom.z))
        }
        let pal = WorkspaceState.MoleculeColorScheme.chainPalette
        let rgb = pal[paletteIdx % pal.count]
        return Color(red: Double(rgb.x), green: Double(rgb.y), blue: Double(rgb.z))
    }

    private func shortRenderTitle(_ mode: RenderMode) -> String {
        switch mode {
        case .ballAndStick: "B&S"
        case .wireframe: "Wire"
        case .spaceFilling: "VDW"
        case .ribbon: "Ribbon"
        }
    }

    private func tagPill(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 9.5, weight: .semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 1.5)
            .background(Capsule().fill(color.opacity(0.14)))
    }

    private func inspectorCard<Trailing: View, Content: View>(
        title: String,
        icon: String,
        accent: Color = DS.Color.accent,
        @ViewBuilder trailing: () -> Trailing = { EmptyView() },
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(accent)
                Text(title)
                    .font(DS.Font.label.weight(.semibold))
                    .lineLimit(1)
                Spacer(minLength: 4)
                trailing()
            }
            content()
        }
        .padding(DS.Space.m)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).fill(DS.Color.cardFill))
        .overlay {
            RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
                .allowsHitTesting(false)
        }
    }
}
