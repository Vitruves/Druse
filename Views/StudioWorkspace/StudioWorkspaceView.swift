// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Modal tool sheets opened when clicking an icon on the compact left Studio command rail.
enum StudioToolModal: String, Identifiable, CaseIterable {
    case search = "Fetch & Import"
    case quickPrep = "Protein Preparation"
    case sequence = "Sequence Editor"
    case ligands = "Ligand Database"
    case siteFinder = "Site Finder"
    case pharmacophore = "Pharmacophore Designer"
    case dock = "Compute · Dock"
    case results = "Docking Results"
    case plif = "PLIF Fingerprints"
    case leadOpt = "Lead Optimization"
    case qsar = "QSAR Studio"
    case batchFlexDock = "Batch & Flexible Docking"

    var id: String { rawValue }

    var systemImage: String {
        switch self {
        case .search:      "magnifyingglass"
        case .quickPrep:   "wand.and.stars"
        case .sequence:    "text.alignleft"
        case .ligands:     "hexagon.fill"
        case .siteFinder:    "scope"
        case .pharmacophore: "circle.hexagongrid.circle"
        case .dock:          "arrow.down.right.and.arrow.up.left"
        case .results:     "chart.bar.doc.horizontal"
        case .plif:        "barcode.viewfinder"
        case .leadOpt:     "arrow.triangle.branch"
        case .qsar:        "waveform.path.ecg"
        case .batchFlexDock: "slider.horizontal.3"
        }
    }

    var subtitle: String {
        switch self {
        case .search:      "Fetch from RCSB PDB or import local structure files"
        case .quickPrep:   "Clean, repair, protonate, assign charges & minimize receptor"
        case .sequence:    "Inspect chains, residues, secondary structure & selection subsets"
        case .ligands:     "1 compound = 1 row · 2D/3D viewer, protomers & Metal GPU conformers"
        case .siteFinder:    "Detect Alpha-Sphere / ML binding pockets & configure grid box"
        case .pharmacophore: "Draw a 2D scaffold & paint preferred interactions, or constrain pocket residues"
        case .dock:          "Placement, scoring, refinement, covalent, waters & constraints"
        case .results:     "Sortable results table for poses, batch docking & mass virtual screening"
        case .plif:        "11-bit per-residue Protein–Ligand Interaction Fingerprints"
        case .leadOpt:     "Design, score & rank medicinal chemistry analogs"
        case .qsar:        "Dataset builder, descriptors, model training & activity prediction"
        case .batchFlexDock: "Batch screening queue, flexible sidechains & receptor ensemble"
        }
    }

    var modalSize: CGSize {
        switch self {
        case .leadOpt:       CGSize(width: 1280, height: 760)
        case .ligands:       CGSize(width: 1260, height: 760)
        case .results:       CGSize(width: 1240, height: 740)
        case .pharmacophore: CGSize(width: 1180, height: 740)
        case .qsar:          CGSize(width: 1180, height: 740)
        case .sequence:      CGSize(width: 980, height: 640)
        case .quickPrep:     CGSize(width: 960, height: 540)
        case .dock:          CGSize(width: 1020, height: 720)
        case .plif:          CGSize(width: 860, height: 640)
        case .batchFlexDock: CGSize(width: 740, height: 680)
        case .search, .siteFinder:
                             CGSize(width: 640, height: 640)
        }
    }
}

extension EnvironmentValues {
    @Entry var activeStudioPanel: Binding<StudioToolModal?>?
}

/// Streamlined Druse Studio workspace:
///   [Compact Left Icon Rail (74pt)] | [Maximized 3D Metal Canvas + Minimal Terminal/Logs Bar] | [Enriched Studio Right Inspector]
struct StudioWorkspaceView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(ConsoleSession.self) private var consoleSession
    @Environment(AssistantSession.self) private var assistantSession
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @Binding var pipelineTab: SidebarTab
    @Binding var showLeftRail: Bool
    @Binding var showInspector: Bool
    @Binding var inspectorWidth: Double
    @Binding var showConsole: Bool
    @Binding var bottomPanel: BottomPanel
    @Environment(\.openWindow) private var openWindow
    let windowWidth: CGFloat

    @AppStorage("studio.bottomDockHeight") private var bottomDockHeight: Double = 180
    @AppStorage("ui.showDrusioAvatar") private var showDrusioAvatar = true

    @State private var activeModal: StudioToolModal? = nil
    @State private var hoveredRailID: String? = nil
    /// Counts result sets as they arrive; each one bounces the Results icon on the rail.
    @State private var resultArrivals = 0

    private static let railWidth: CGFloat = 74
    private static let canvasMinWidth: CGFloat = 520

    private var safeInspectorWidth: CGFloat {
        let clamped = min(max(CGFloat(inspectorWidth), DS.Size.inspectorMin), DS.Size.inspectorMax)
        let maxAllowed = max(DS.Size.inspectorMin, windowWidth - (showLeftRail ? Self.railWidth : 0) - Self.canvasMinWidth)
        return min(clamped, maxAllowed)
    }

    var body: some View {
        HStack(spacing: 0) {
            // 1. Compact Left Studio Icon Rail (74pt)
            if showLeftRail {
                leftIconRail
                    .transition(.move(edge: .leading))
                Divider()
            }

            // 2. Center Maximized 3D Metal Canvas + Minimal Terminal/Logs Bar
            VStack(spacing: 0) {
                CanvasStage(currentStep: effectiveStep)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .overlay {
                        if showDrusioAvatar {
                            GeometryReader { proxy in
                                AssistantCornerAvatar(containerSize: proxy.size)
                            }
                            .transition(.scale.combined(with: .opacity))
                        }
                    }

                StudioBottomDockView(
                    isExpanded: $showConsole,
                    selectedTab: $bottomPanel,
                    dockHeight: $bottomDockHeight
                )
            }
            .frame(maxWidth: .infinity)
            .layoutPriority(1)

            // 3. Enriched Studio Right Inspector (resizable & collapsible)
            if showInspector {
                Divider()
                StudioInspectorView()
                    .frame(width: safeInspectorWidth)
                    .background(.ultraThinMaterial)
                    .overlay(alignment: .leading) {
                        PaneResizeHandle(
                            width: $inspectorWidth,
                            range: DS.Size.inspectorMin...DS.Size.inspectorMax,
                            edge: .leading
                        )
                    }
                    .transition(.move(edge: .trailing))
            }
        }
        .clipped()
        .animation(DS.Motion.respecting(reduceMotion), value: showLeftRail)
        .animation(DS.Motion.respecting(reduceMotion), value: showInspector)
        .animation(DS.Motion.respecting(reduceMotion), value: showConsole)
        .onChange(of: viewModel.workspace.requestedTabToken) { _, _ in
            guard let target = viewModel.workspace.requestedTab else { return }
            routeRequestedTab(target)
        }
        .onChange(of: activeModal) { _, modal in
            if modal != nil { pipelineTab = effectiveStep }
        }
        .onChange(of: viewModel.docking.showInteractionDiagram) { _, show in
            if show {
                viewModel.docking.showInteractionDiagram = false
                activeModal = nil
                openWindow(id: "interaction-diagram")
            }
        }
        .background(
            StudioFloatingPanelHost(activeModal: $activeModal) { modal in
                modalSheetContent(for: modal)
                    .environment(viewModel)
                    .environment(consoleSession)
                    .environment(assistantSession)
            }
            .frame(width: 0, height: 0)
        )
    }

    private var effectiveStep: SidebarTab {
        switch activeModal {
        case .search: return .search
        case .quickPrep: return .preparation
        case .sequence: return .sequence
        case .ligands: return .ligands
        case .siteFinder: return .bindingSite
        case .dock, .batchFlexDock, .pharmacophore: return .dock
        case .results, .plif: return .results
        case .leadOpt, .qsar: return .leadOptimization
        case nil: return pipelineTab
        }
    }

    // MARK: - Compact Left Icon Rail (74pt)

    private var leftIconRail: some View {
        let compoundCount = viewModel.ligandDB.compoundGroups.count
        let chainCount = viewModel.molecules.protein?.chains.count ?? 0

        return ScrollView(.vertical, showsIndicators: false) {
            VStack(spacing: DS.Space.s) {
                railGroup("PREPARE") {
                    railButton(
                        id: "fetch",
                        title: "Fetch",
                        icon: "magnifyingglass",
                        isActive: activeModal == .search,
                        help: "Fetch from RCSB PDB or import local files"
                    ) {
                        activeModal = .search
                    }

                    railButton(
                        id: "prep",
                        title: "Prot Prep",
                        icon: "wand.and.stars",
                        isActive: activeModal == .quickPrep,
                        badge: viewModel.molecules.proteinPrepared ? "✓" : nil,
                        badgeTone: DS.Color.success,
                        help: "Protein Preparation: repair, loops, protonation, charges & minimization"
                    ) {
                        activeModal = .quickPrep
                    }

                    railButton(
                        id: "sequence",
                        title: "Sequence",
                        icon: "text.alignleft",
                        isActive: activeModal == .sequence,
                        badge: chainCount > 0 ? "\(chainCount)" : nil,
                        badgeTone: DS.Color.protein,
                        help: "Open Sequence Editor (chains, residues, subsets)"
                    ) {
                        activeModal = .sequence
                    }

                    railButton(
                        id: "ligands",
                        title: "Ligands",
                        icon: "hexagon",
                        isActive: activeModal == .ligands,
                        badge: compoundCount > 0 ? "\(compoundCount)" : nil,
                        badgeTone: DS.Color.ligand,
                        help: "Open Ligand Database (2D/3D, Protomers & Conformers)"
                    ) {
                        activeModal = .ligands
                    }
                }

                Divider().padding(.horizontal, DS.Space.s)

                railGroup("DOCKING") {
                    railButton(
                        id: "site",
                        title: "Site",
                        icon: "scope",
                        isActive: activeModal == .siteFinder,
                        badge: viewModel.docking.detectedPockets.isEmpty ? nil : "\(viewModel.docking.detectedPockets.count)",
                        badgeTone: DS.Color.pocket,
                        help: "Site Finder: Alpha-Spheres, ML pockets & grid box"
                    ) {
                        activeModal = .siteFinder
                    }

                    railButton(
                        id: "pharmacophore",
                        title: "Pharma",
                        icon: "circle.hexagongrid.circle",
                        isActive: activeModal == .pharmacophore,
                        badge: viewModel.docking.pharmacophoreConstraints.filter(\.isEnabled).isEmpty
                            ? nil
                            : "\(viewModel.docking.pharmacophoreConstraints.filter(\.isEnabled).count)",
                        badgeTone: DS.Color.accent,
                        help: "Pharmacophore & Scaffold Designer: draw a scaffold & assign interaction constraints"
                    ) {
                        activeModal = .pharmacophore
                    }

                    railButton(
                        id: "dock",
                        title: "Dock…",
                        icon: "arrow.down.right.and.arrow.up.left",
                        isActive: activeModal == .dock,
                        badge: viewModel.docking.isDocking ? "●" : nil,
                        badgeTone: DS.Color.warning,
                        help: "Open Compute · Dock modal (Placement, Scoring, GBSA, Covalent, Waters)"
                    ) {
                        activeModal = .dock
                    }

                    railButton(
                        id: "results",
                        title: "Results",
                        icon: "chart.bar.doc.horizontal",
                        isActive: activeModal == .results,
                        badge: viewModel.docking.dockingResults.isEmpty ? nil : "\(viewModel.docking.dockingResults.count)",
                        badgeTone: DS.Color.info,
                        bounce: resultArrivals,
                        help: "Inspect ranked docking poses & export"
                    ) {
                        activeModal = .results
                    }
                }

                Divider().padding(.horizontal, DS.Space.s)

                railGroup("ANALYZE") {
                    railButton(
                        id: "diagram",
                        title: "Diagram",
                        icon: "hexagon.tophalf.filled",
                        isActive: false,
                        help: "Open the Interaction Diagram window and its export tools"
                    ) {
                        activeModal = nil
                        openWindow(id: "interaction-diagram")
                    }

                    railButton(
                        id: "plif",
                        title: "PLIF",
                        icon: "barcode.viewfinder",
                        isActive: activeModal == .plif,
                        help: "Open 11-bit Protein–Ligand Interaction Fingerprints"
                    ) {
                        activeModal = .plif
                    }

                    railButton(
                        id: "leadopt",
                        title: "Lead Opt",
                        icon: "arrow.triangle.branch",
                        isActive: activeModal == .leadOpt,
                        help: "Design & rank medicinal chemistry analogs"
                    ) {
                        activeModal = .leadOpt
                    }

                    railButton(
                        id: "qsar",
                        title: "QSAR",
                        icon: "waveform.path.ecg",
                        isActive: activeModal == .qsar,
                        help: "Open QSAR Modeling Studio modal"
                    ) {
                        activeModal = .qsar
                    }
                }

                Spacer(minLength: DS.Space.s)
            }
            .padding(.top, DS.Space.m)
            .padding(.bottom, DS.Space.m)
            .padding(.horizontal, DS.Space.xs)
        }
        .frame(width: Self.railWidth)
        .background(DS.Color.sidebarSurface)
        .onChange(of: viewModel.docking.resultRevision) { _, _ in
            if !viewModel.docking.dockingResults.isEmpty && !reduceMotion { resultArrivals += 1 }
        }
    }

    @ViewBuilder
    private func railGroup<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(spacing: 5) {
            Text(title)
                .font(.system(size: 8.5, weight: .medium))
                .tracking(0.7)
                .foregroundStyle(.secondary)
            content()
        }
    }

    private func railButton(
        id: String,
        title: String,
        icon: String,
        isActive: Bool,
        badge: String? = nil,
        badgeTone: Color = DS.Color.accent,
        bounce: Int = 0,
        help: String,
        action: @escaping () -> Void
    ) -> some View {
        let isHovered = hoveredRailID == id
        // Accent means "this tool's panel is open": nothing on the rail is blue until one is.
        return Button(action: action) {
            ZStack(alignment: .topTrailing) {
                VStack(spacing: 3) {
                    Image(systemName: icon)
                        .font(.system(size: 15, weight: isActive ? .regular : .light))
                        .frame(height: 18)
                        .symbolEffect(.bounce, value: bounce)
                    Text(title)
                        .font(.system(size: 9.5, weight: isActive ? .medium : .regular))
                        .lineLimit(1)
                        .fixedSize(horizontal: true, vertical: false)
                }
                .frame(width: 60, height: 44)
                .foregroundStyle(isActive ? DS.Color.accent : .primary)
                .background(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .fill(
                            isActive
                                ? DS.Color.accentSoft
                                : (isHovered ? DS.Color.controlFillHover : DS.Color.controlFill.opacity(0.65))
                        )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                        .strokeBorder(
                            isActive ? DS.Color.accent.opacity(0.75) : DS.Color.hairline,
                            lineWidth: isActive ? 1.1 : 0.75
                        )
                )

                if let badge {
                    Text(badge)
                        .font(.system(size: 8.5, weight: .semibold).monospacedDigit())
                        .foregroundStyle(.white)
                        .padding(.horizontal, 4.5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(badgeTone))
                        .offset(x: 3, y: -3)
                }
            }
        }
        .buttonStyle(.plain)
        .onHover { inside in
            hoveredRailID = inside ? id : (hoveredRailID == id ? nil : hoveredRailID)
        }
        .help(help)
        .accessibilityIdentifier("studio.\(id)")
    }

    // MARK: - Studio tool panels

    @ViewBuilder
    private func modalSheetContent(for modal: StudioToolModal) -> some View {
        switch modal {
        case .dock:
            StudioDockSetupSheet(
                onOpenBatchFlex: { activeModal = .batchFlexDock },
                onOpenPharmacophore: { activeModal = .pharmacophore },
                onClose: { if activeModal == .dock { activeModal = nil } }
            )
        case .ligands:
            StudioWidePanel(modal: modal, onClose: { activeModal = nil }) {
                StudioLigandDatabaseView()
            }
        case .results:
            StudioWidePanel(modal: modal, onClose: { activeModal = nil }) {
                StudioResultsView()
            }
        case .leadOpt:
            StudioWidePanel(modal: modal, onClose: { activeModal = nil }) {
                StudioLeadOptimizationView()
            }
        case .pharmacophore:
            StudioPharmacophoreModal(onClose: { activeModal = nil })
        case .plif:
            PLIFAnalysisSheet(onClose: { activeModal = nil })
        case .qsar:
            StudioWidePanel(modal: modal, onClose: { activeModal = nil }) {
                StudioToolModalScaffold(modal: modal) {
                    StudioQSARContentView()
                }
            }
        default:
            StudioToolModalScaffold(modal: modal) {
                switch modal {
                case .search:        SearchTabView()
                case .quickPrep:     StudioProteinPrepView(onGoToSearch: { activeModal = .search })
                case .sequence:      SequenceView()
                case .siteFinder:    BindingSiteTabView()
                case .batchFlexDock: DockingTabView()
                case .dock, .ligands, .results, .leadOpt, .pharmacophore, .plif, .qsar: EmptyView()
                }
            }
            .environment(\.activeStudioPanel, $activeModal)
        }
    }

    private func routeRequestedTab(_ target: SidebarTab) {
        switch target {
        case .search:           activeModal = .search
        case .preparation:      activeModal = .quickPrep
        case .sequence:         activeModal = .sequence
        case .ligands:          activeModal = .ligands
        case .bindingSite:      activeModal = .siteFinder
        case .dock:             activeModal = .dock
        case .results:          activeModal = .results
        case .leadOptimization: activeModal = .leadOpt
        }
    }
}

// MARK: - Shared panel layout

/// Keep split panes and table columns readable in narrow windows. Only the workspace
/// scrolls sideways. Its lists and inspectors handle vertical scrolling independently.
struct StudioWidePanel<Content: View>: View {
    let modal: StudioToolModal
    let onClose: () -> Void
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(spacing: 0) {
            GeometryReader { proxy in
                ScrollView(.horizontal) {
                    content()
                        .frame(width: max(proxy.size.width, modal.modalSize.width),
                               height: proxy.size.height)
                }
                .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
            }
            DSSheetFooter { DSDoneButton(action: onClose) }
        }
    }
}

struct StudioToolModalScaffold<Content: View>: View {
    let modal: StudioToolModal
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: DS.Space.m) {
                StudioDragGripBadge()

                Image(systemName: modal.systemImage)
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(DS.Color.accent)
                    .frame(width: 32, height: 32)
                    .background(
                        RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                            .fill(DS.Color.accentSoft)
                    )

                VStack(alignment: .leading, spacing: 2) {
                    Text(modal.rawValue)
                        .font(DS.Font.stepTitle)
                    Text(modal.subtitle)
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: DS.Space.m)
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.m)

            Divider()

            content()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

// MARK: - Studio QSAR Modal Content

private struct StudioQSARContentView: View {
    @Environment(AppViewModel.self) private var viewModel

    var body: some View {
        @Bindable var qsarBindable = viewModel.qsar
        VStack(spacing: 0) {
            HStack(spacing: DS.Space.m) {
                Picker("QSAR Section", selection: $qsarBindable.activeTab) {
                    ForEach(QSARStudioTab.allCases) { tab in
                        Label(tab.rawValue, systemImage: tab.icon).tag(tab)
                    }
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()

                Spacer()

                Menu {
                    Button { viewModel.qsar.activeFetchSheet = .chembl } label: {
                        Label("Fetch from ChEMBL…", systemImage: "globe.europe.africa")
                    }
                    Button { viewModel.qsar.activeFetchSheet = .wikipedia } label: {
                        Label("Fetch from Wikipedia…", systemImage: "book.pages")
                    }
                    Button { viewModel.qsar.activeFetchSheet = .moleculeNet } label: {
                        Label("MoleculeNet Benchmarks…", systemImage: "shippingbox")
                    }
                    Divider()
                    Button { viewModel.qsar.activeFetchSheet = .ligandDatabase } label: {
                        Label("Import from Ligand Database…", systemImage: "cylinder.split.1x2")
                    }
                    Button { viewModel.qsar.activeFetchSheet = .csvImport } label: {
                        Label("Import SDF / SMI / TSV / CSV…", systemImage: "externaldrive.badge.plus")
                    }
                } label: {
                    Label("Add Dataset", systemImage: "plus")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .menuStyle(.borderedButton)
                .controlSize(.small)
                .fixedSize()

                Menu {
                    Button { viewModel.qsar.loadModelPanel() } label: {
                        Label("Load QSAR Model…", systemImage: "folder")
                    }
                    Button { viewModel.qsar.saveSelectedModelPanel() } label: {
                        Label("Save Selected Model…", systemImage: "square.and.arrow.down")
                    }
                    .disabled(viewModel.qsar.selectedModel == nil)
                } label: {
                    Label("Model", systemImage: "cube.transparent")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .menuStyle(.borderedButton)
                .controlSize(.small)
                .fixedSize()
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.s)
            .background(DS.Color.cardFill)

            Divider()

            QSARWindow()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}
