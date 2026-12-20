// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Docking step (step 5)

/// Inputs → Search → Constraints → Flexibility → Refinement, with the run summary,
/// Run / Stop controls pinned in the step footer. Live progress lives in the
/// toolbar activity view and the canvas HUD; results live in the Results step.
struct DockingTabView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.openWindow) private var openWindow

    @AppStorage("ui.confirmBeforeDocking") private var confirmBeforeDocking = true
    @AppStorage("ui.docking.advancedExpanded") private var advancedExpanded = false
    @AppStorage("ui.docking.flexibilityExpanded") private var flexibilityExpanded = false
    @AppStorage("ui.docking.ensembleExpanded") private var ensembleExpanded = false
    @AppStorage("ui.docking.covalentExpanded") private var covalentExpanded = false
    @AppStorage("ui.docking.refinementExpanded") private var refinementExpanded = false
    @State private var showPreDockSheet = false
    @State private var ensembleAggregation: ReceptorEnsembleAggregation = .boltzmann
    @State private var covalentTargetKey: String = ""
    @State private var covalentReactionID: String = "auto"
    @State private var covalentRefineComplex: Bool = true
    @State private var specializedRunStatus: String? = nil

    private var site: DockingSite { DockingSite(viewModel: viewModel) }

    @MainActor private static var mwCacheID: UUID?
    @MainActor private static var mwCacheValue: Float = 0
    @MainActor private static func cachedParentMW(for ligand: Molecule) -> Float {
        if mwCacheID == ligand.id { return mwCacheValue }
        let mw = RDKitBridge.parentMolecularWeight(of: ligand)
        mwCacheID = ligand.id
        mwCacheValue = mw
        return mw
    }

    private var scoringMethodsAvailable: [ScoringMethod] {
        var methods: [ScoringMethod] = [.vina, .drusina]
        for model in [ScoringMethod.drusML1, .pignet2] {
            if Bundle.main.url(forResource: model.rawValue, withExtension: "weights") != nil {
                methods.append(model)
            }
        }
        return methods
    }

    private var isRunning: Bool { viewModel.docking.isDocking || viewModel.docking.isBatchDocking }
    private var isBatchQueued: Bool { !viewModel.docking.batchQueue.isEmpty }

    var body: some View {
        @Bindable var vm = viewModel
        DSStepScaffold {
            if viewModel.molecules.protein == nil {
                DSEmptyState(
                    "No Protein Loaded",
                    systemImage: SidebarTab.dock.icon,
                    description: "Load and prepare a protein, then choose ligands and a binding site to configure a docking run."
                ) {
                    Button {
                        site.goTo(.search)
                    } label: {
                        Label("Go to Search", systemImage: SidebarTab.search.icon)
                    }
                    .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))
                }
                .padding(.top, DS.Space.xxl)
            } else {
                if !isRunning && !viewModel.docking.dockingResults.isEmpty {
                    completionBanner
                }
                inputsCard
                searchCard
                    .disabled(isRunning)
                constraintsCard
                if viewModel.docking.selectedPocket != nil {
                    if viewModel.docking.scoringMethod == .drusML1,
                       viewModel.docking.flexibleResidueConfig.flexibleResidueIndices.isEmpty {
                        PanelHint(text: "DrusML1 uses a rigid receptor during the search.", icon: "lock")
                    } else {
                        flexibilityCard
                    }
                }
                refinementCard
                ensembleCard
                    .disabled(isRunning)
                covalentCard
                    .disabled(isRunning)
            }
        } footer: {
            if isRunning {
                runningFooter
            } else {
                runFooter
            }
        }
        .sheet(isPresented: $showPreDockSheet) {
            PreDockSheet().environment(viewModel)
        }
        .sheet(isPresented: $vm.docking.showPharmacophoreEditor) {
            PharmacophoreEditorView().environment(viewModel)
        }
        .dockingSiteSync()
    }

    // MARK: - Completion banner

    @ViewBuilder
    private var completionBanner: some View {
        let results = viewModel.docking.dockingResults
        let method = viewModel.docking.resultScoringMethod
        let clusters = Set(results.map(\.clusterID)).count
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(alignment: .firstTextBaseline, spacing: DS.Space.s) {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundStyle(DS.Color.success)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 0) {
                    Text("Docking complete")
                        .font(DS.Font.label.weight(.semibold))
                    Text("\(results.count) poses · \(clusters) clusters")
                        .font(DS.Font.secondary)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: DS.Space.xs)
                if let best = results.first {
                    DSScoreBadge(best.energy, method: method)
                        .help("Best pose score")
                }
            }
            FlowLayout(spacing: DS.Space.xs) {
                if viewModel.docking.dockingDuration > 0 {
                    DSTag(formatDuration(viewModel.docking.dockingDuration), systemImage: "clock")
                        .help("Wall time")
                }
                poseBustersTag(results)
            }
            HStack {
                Spacer(minLength: 0)
                DSNextStepButton(.results)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .dsCard(padding: DS.Space.l)
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder
    private func poseBustersTag(_ results: [DockingResult]) -> some View {
        if results.contains(where: { $0.validity != nil }) {
            let validCount = results.filter { $0.validity?.passed == true }.count
            let allPassed = validCount == results.count
            let failures = results.first(where: { $0.validity?.passed == false })?.validity?.failures ?? []
            DSTag("PoseBusters \(validCount)/\(results.count)",
                  tone: allPassed ? .success : .warning,
                  systemImage: allPassed ? "checkmark.shield" : "exclamationmark.shield")
                .help(failures.isEmpty ? "All poses pass PoseBusters-style validity checks"
                                       : "First failure: " + failures.prefix(2).joined(separator: ", "))
        }
    }

    // MARK: - Inputs card

    private var inputsCard: some View {
        PanelCard("Inputs", icon: "tray.2") {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                proteinInputRow
                Divider()
                ligandInputRow
                Divider()
                siteInputRow
            }
        }
    }

    private var proteinInputRow: some View {
        let prot = viewModel.molecules.protein
        return DockInputRow(
            kind: "Protein",
            tint: DS.Color.protein,
            title: prot?.name,
            detail: prot.map { prot in
                // Amino acids only, matching the Sequence overview and Inspector (no waters or caps).
                let aminoAcids = prot.residues.filter(\.isStandard)
                let chains = Set(aminoAcids.map(\.chainID)).count
                return "\(aminoAcids.count) residues · \(chains) chain\(chains == 1 ? "" : "s")"
            },
            missingText: "Load a protein",
            step: .search
        )
    }

    private var ligandInputRow: some View {
        let queue = viewModel.docking.batchQueue
        let lig = viewModel.molecules.ligand
        let title: String?
        let detail: String?
        if isBatchQueued {
            let prepared = queue.filter(\.isPrepared).count
            let mws = queue.compactMap { $0.descriptors?.molecularWeight }
            var parts = ["\(prepared)/\(queue.count) prepared"]
            if let lo = mws.min(), let hi = mws.max() {
                parts.append(String(format: "MW %.0f–%.0f Da", lo, hi))
            }
            title = "\(queue.count) ligands queued"
            detail = parts.joined(separator: " · ")
        } else if let lig {
            title = lig.name
            let mw = Self.cachedParentMW(for: lig)
            detail = String(format: "%d heavy atoms · MW %.1f Da", lig.heavyAtomCount, mw)
        } else {
            title = nil
            detail = nil
        }
        return DockInputRow(
            kind: isBatchQueued ? "Ligands" : "Ligand",
            tint: DS.Color.ligand,
            title: title,
            detail: detail,
            missingText: "Choose a ligand",
            step: .ligands
        ) {
            Button("Manage…") { openWindow(id: "ligand-database") }
                .buttonStyle(.borderless)
                .font(DS.Font.secondary.weight(.medium))
                .help("Open Ligand Database (⌘L)")
                .accessibilityIdentifier(AccessibilityID.dockOpenLigandDB)
            if isBatchQueued {
                clearButton(help: "Clear batch queue") {
                    viewModel.docking.batchQueue = []
                    viewModel.clearLigand()
                }
                .accessibilityIdentifier(AccessibilityID.dockClearBatch)
            } else if lig != nil {
                clearButton(help: "Remove active ligand") { viewModel.removeLigandFromView() }
                    .accessibilityIdentifier(AccessibilityID.dockRemoveLigand)
            }
        }
    }

    private var siteInputRow: some View {
        let half = viewModel.docking.gridHalfSize
        let detail: String? = {
            guard site.hasGrid else { return nil }
            if let pocket = viewModel.docking.selectedPocket, !pocket.residueIndices.isEmpty {
                return String(format: "%.0f Å³ · %d residues", pocket.volume, pocket.residueIndices.count)
            }
            return DockingSite.boxDimensions(half)
        }()
        return DockInputRow(
            kind: "Binding Site",
            tint: DS.Color.pocket,
            title: site.siteTitle,
            detail: detail,
            missingText: "Define a binding site",
            step: .bindingSite
        ) {
            if site.hasGrid {
                Button("Edit") { site.goTo(.bindingSite) }
                    .buttonStyle(.borderless)
                    .font(DS.Font.secondary.weight(.medium))
                    .help("Adjust the pocket and grid box in the Binding Site step")
            }
        }
    }

    private func clearButton(help: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: "xmark.circle.fill")
                .font(DS.Font.label)
                .foregroundStyle(.secondary)
        }
        .buttonStyle(.borderless)
        .help(help)
        .accessibilityLabel(help)
    }

    // MARK: - Search card

    private var searchCard: some View {
        PanelCard("Search", icon: "magnifyingglass") {
            VStack(alignment: .leading, spacing: DS.Space.xl) {
                presetSection
                searchMethodSection
                scoringFunctionSection
                searchBudgetSection
                Divider()
                PanelDisclosure("Advanced", icon: "slider.horizontal.3", isExpanded: $advancedExpanded) {
                    VStack(alignment: .leading, spacing: DS.Space.xl) {
                        searchBehaviorSection
                        if viewModel.docking.dockingConfig.enableFlexibility {
                            torsionSearchSection
                        }
                        searchMethodOptionsSection
                        explorationPhaseSection
                    }
                }
            }
        }
    }

    private var presetSection: some View {
        let config = viewModel.docking.dockingConfig
        let active = DockingPreset.allCases.first { $0.isActive(in: config) }
        return VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(spacing: DS.Space.s) {
                PanelSubheader(title: "Preset")
                Spacer(minLength: DS.Space.xs)
                if active == nil {
                    DSTag("Custom", tone: .accent)
                        .help("The budget no longer matches a preset. Pick a preset to reset it.")
                }
            }
            DockPresetPicker(active: active) { preset in
                preset.apply(to: &viewModel.docking.dockingConfig)
            }
            if config.autoMode {
                PanelHint(text: "Parameters adapt to protein size, pocket shape, and ligand flexibility",
                          icon: "wand.and.stars",
                          color: DS.Color.accent)
            } else if let active {
                descriptionText(active.help)
            } else {
                descriptionText("Custom budget: \(budgetSummary) (population × generations × runs)")
            }
        }
    }

    private var searchMethodSection: some View {
        @Bindable var vm = viewModel
        return VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Method")
            Picker("Search method", selection: $vm.docking.dockingConfig.searchMethod) {
                ForEach(SearchMethod.allCases, id: \.self) { method in
                    Label(method.shortLabel, systemImage: method.icon)
                        .tag(method)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            descriptionText(viewModel.docking.dockingConfig.searchMethod.description)
        }
    }

    private var scoringFunctionSection: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Scoring")
            Picker("Scoring function", selection: Binding(
                get: { viewModel.docking.scoringMethod },
                set: { viewModel.docking.scoringMethod = $0 }
            )) {
                ForEach(scoringMethodsAvailable, id: \.self) { method in
                    Text(method.shortLabel).tag(method)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            VStack(alignment: .leading, spacing: DS.Space.s) {
                descriptionText(viewModel.docking.scoringMethod.description)
                ScoringInteractionsBadgeRow(method: viewModel.docking.scoringMethod)
                if viewModel.docking.scoringMethod == .vina {
                    PanelLabeledRow("Pose order", help: "Site consensus uses polar contacts, nearby residues and agreement between poses. Requires rigid Vina docking without constraints. Vina energies stay in kcal/mol.") {
                        Picker("Pose order", selection: Binding(
                            get: { viewModel.docking.dockingConfig.vinaRanking },
                            set: { viewModel.docking.dockingConfig.vinaRanking = $0 }
                        )) {
                            Text("Energy").tag(VinaRanking.energy)
                            Text("Site consensus").tag(VinaRanking.site)
                        }
                        .pickerStyle(.menu)
                        .controlSize(.small)
                        .labelsHidden()
                        .fixedSize()
                    }
                }
            }
        }
    }

    private var searchBudgetSection: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Budget", icon: "speedometer")
            PanelLabeledRow("Population", help: "Candidate poses per generation") {
                PanelNumberField(
                    value: Binding(
                        get: { viewModel.docking.dockingConfig.populationSize },
                        set: { viewModel.docking.dockingConfig.populationSize = max(10, $0) }
                    ),
                    minimum: 10
                )
            }
            PanelLabeledRow("Generations", help: "GA evolution cycles within each independent run") {
                PanelNumberField(
                    value: Binding(
                        get: { viewModel.docking.dockingConfig.generationsPerRun },
                        set: { viewModel.docking.dockingConfig.generationsPerRun = max(10, $0) }
                    ),
                    minimum: 10
                )
            }
            PanelLabeledRow("Runs", help: "Independent restarts (more = better sampling)") {
                PanelNumberField(
                    value: Binding(
                        get: { viewModel.docking.dockingConfig.numRuns },
                        set: { viewModel.docking.dockingConfig.numRuns = max(1, $0) }
                    ),
                    minimum: 1
                )
            }
            HStack(alignment: .firstTextBaseline) {
                Text("Total evaluations")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(totalEvaluationsString)
                    .font(DS.Font.mono.weight(.semibold))
                    .monospacedDigit()
            }
            .padding(.top, DS.Space.xxs)
        }
    }

    private var searchBehaviorSection: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            PanelSubheader(title: "Behavior")
            PanelSliderRow(
                label: "Mutation Rate",
                value: Binding(
                    get: { viewModel.docking.dockingConfig.mutationRate },
                    set: { viewModel.docking.dockingConfig.mutationRate = $0 }
                ),
                range: 0.01...0.25,
                step: 0.005,
                format: { String(format: "%.3f", $0) }
            )
            PanelToggleRow(
                title: "Ligand Flexibility",
                subtitle: "Allow rotatable bonds to flex",
                isOn: Binding(
                    get: { viewModel.docking.dockingConfig.enableFlexibility },
                    set: { viewModel.docking.dockingConfig.enableFlexibility = $0 }
                )
            )
            PanelLabeledRow("Grid Spacing",
                            help: "Energy grid resolution (smaller = more accurate but slower)") {
                Picker("Grid Spacing", selection: Binding(
                    get: { viewModel.docking.dockingConfig.gridSpacing },
                    set: { viewModel.docking.dockingConfig.gridSpacing = $0 }
                )) {
                    Text("0.375 Å").tag(Float(0.375))
                    Text("0.500 Å").tag(Float(0.500))
                    Text("0.750 Å").tag(Float(0.750))
                }
                .pickerStyle(.menu)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()
            }
        }
    }

    private var torsionSearchSection: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            PanelSubheader(title: "Torsion Search", icon: "arrow.triangle.2.circlepath")
            PanelLabeledRow("Preset", help: "Starting values for the torsion search sliders below") {
                Picker("Torsion search preset", selection: Binding(
                    get: { viewModel.docking.dockingConfig.torsionSearchPreset },
                    set: { viewModel.docking.dockingConfig.applyTorsionSearchPreset($0) }
                )) {
                    ForEach(TorsionSearchPreset.allCases, id: \.self) { preset in
                        Text(preset.rawValue).tag(preset)
                    }
                }
                .pickerStyle(.menu)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()
            }
            descriptionText(viewModel.docking.dockingConfig.torsionSearchPreset.help)
            torsionSlider("Exact", \.torsionExactFraction, range: 0...1, step: 0.05, clamp: 0...1) {
                String(format: "%.0f%%", $0 * 100)
            }
            torsionSlider("Local", \.torsionLocalFraction, range: 0...1, step: 0.05, clamp: 0...1) {
                String(format: "%.0f%%", $0 * 100)
            }
            torsionSlider("Local Width", \.torsionLocalAmplitude, range: 0...1.5, step: 0.05, clamp: 0...Float.greatestFiniteMagnitude) {
                String(format: "%.2f rad", $0)
            }
            torsionSlider("Reset", \.torsionRandomResetProbability, range: 0...0.5, step: 0.01, clamp: 0...1) {
                String(format: "%.0f%%", $0 * 100)
            }
            torsionSlider("Step Scale", \.torsionPerturbationScale, range: 0...1.5, step: 0.05, clamp: 0...Float.greatestFiniteMagnitude) {
                String(format: "%.2fx", $0)
            }
        }
    }

    /// Torsion slider: editing any value switches the torsion preset to Manual.
    private func torsionSlider(
        _ label: String,
        _ keyPath: WritableKeyPath<DockingConfig, Float>,
        range: ClosedRange<Float>,
        step: Float,
        clamp: ClosedRange<Float>,
        format: @escaping (Float) -> String
    ) -> some View {
        PanelSliderRow(
            label: label,
            value: Binding(
                get: { viewModel.docking.dockingConfig[keyPath: keyPath] },
                set: {
                    viewModel.docking.dockingConfig.torsionSearchPreset = .manual
                    viewModel.docking.dockingConfig[keyPath: keyPath] = min(max($0, clamp.lowerBound), clamp.upperBound)
                }
            ),
            range: range, step: step,
            format: format
        )
    }

    private var explorationPhaseSection: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            PanelSubheader(title: "Exploration Phase", icon: "sparkles")
            PanelSliderRow(
                label: "Phase Ratio",
                value: Binding(
                    get: { viewModel.docking.dockingConfig.explorationPhaseRatio },
                    set: { viewModel.docking.dockingConfig.explorationPhaseRatio = $0 }
                ),
                range: 0.2...0.8, step: 0.05,
                format: { String(format: "%.2f", $0) }
            )
            PanelSliderRow(
                label: "Local Search",
                value: Binding(
                    get: { Float(viewModel.docking.dockingConfig.explorationLocalSearchFrequency) },
                    set: { viewModel.docking.dockingConfig.explorationLocalSearchFrequency = max(1, Int($0.rounded())) }
                ),
                range: 1...10, step: 1,
                format: { v in
                    let n = Int(v.rounded())
                    return "every \(n)\(ordinalSuffix(n))"
                }
            )
            PanelSliderRow(
                label: "MC Temperature",
                value: Binding(
                    get: { viewModel.docking.dockingConfig.mcTemperature },
                    set: { viewModel.docking.dockingConfig.mcTemperature = $0 }
                ),
                range: 0.5...4.0, step: 0.1,
                format: { String(format: "%.1f", $0) }
            )
            PanelSliderRow(
                label: "Mutation",
                value: Binding(
                    get: { viewModel.docking.dockingConfig.explorationMutationRate },
                    set: { viewModel.docking.dockingConfig.explorationMutationRate = $0 }
                ),
                range: 0.10...0.50, step: 0.01,
                format: { String(format: "%.2f", $0) }
            )
        }
    }

    @ViewBuilder
    private var searchMethodOptionsSection: some View {
        switch viewModel.docking.dockingConfig.searchMethod {
        case .fragmentBased:     fragmentMethodOptions
        case .parallelTempering: parallelTemperingOptions
        default:                 EmptyView()
        }
    }

    private var fragmentMethodOptions: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            PanelSubheader(title: "Fragment", icon: "puzzlepiece")
            PanelSliderRow(
                label: "Beam Width",
                value: Binding(
                    get: { Float(viewModel.docking.dockingConfig.fragment.beamWidth) },
                    set: { viewModel.docking.dockingConfig.fragment.beamWidth = Int($0) }
                ),
                range: 4...256, step: 4,
                format: { String(Int($0)) }
            )
            PanelLabeledRow("Scaffold", help: "SMARTS pattern that fragment growth must preserve (leave empty for automatic)") {
                TextField("Auto", text: Binding(
                    get: { viewModel.docking.dockingConfig.fragment.scaffoldSMARTS ?? "" },
                    set: { newValue in
                        let trimmed = newValue.trimmingCharacters(in: .whitespacesAndNewlines)
                        viewModel.docking.dockingConfig.fragment.scaffoldSMARTS = trimmed.isEmpty ? nil : trimmed
                        viewModel.docking.dockingConfig.fragment.scaffoldMode = trimmed.isEmpty ? .auto : .manual
                    }
                ))
                .textFieldStyle(.roundedBorder)
                .font(DS.Font.monoSmall)
                .controlSize(.small)
            }
            if viewModel.docking.dockingConfig.fragment.scaffoldSMARTS != nil {
                PanelHint(text: "Scaffold enforced: poses must contain this substructure.",
                          icon: "pencil.and.outline", color: DS.Color.warning)
            }
        }
    }

    private var parallelTemperingOptions: some View {
        let rex = viewModel.docking.dockingConfig.replicaExchange
        return VStack(alignment: .leading, spacing: DS.Space.m) {
            PanelSubheader(title: "Replica Exchange", icon: "thermometer")
            PanelLabeledRow("Replicas") {
                Picker("Replicas", selection: Binding(
                    get: { viewModel.docking.dockingConfig.replicaExchange.numReplicas },
                    set: { viewModel.docking.dockingConfig.replicaExchange.numReplicas = $0 }
                )) {
                    ForEach([4, 8, 12, 16], id: \.self) { Text("\($0)").tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
            }
            HStack(alignment: .firstTextBaseline) {
                Text("Temperature range")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "%.1f–%.1f kcal/mol", rex.minTemperature, rex.maxTemperature))
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - Constraints card

    private var constraintsCard: some View {
        let constraints = viewModel.docking.pharmacophoreConstraints
        return PanelCard(
            "Constraints",
            icon: "circle.hexagongrid.circle",
            accessory: {
                if !constraints.isEmpty {
                    HStack(spacing: DS.Space.s) {
                        DSTag("\(constraints.count)", tone: .accent, monospaced: true)
                        Button("Clear") { viewModel.docking.pharmacophoreConstraints.removeAll() }
                            .buttonStyle(.borderless)
                            .font(DS.Font.secondary.weight(.medium))
                            .foregroundStyle(DS.Color.danger)
                            .help("Remove all pharmacophore constraints")
                    }
                }
            }
        ) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                if constraints.isEmpty {
                    PanelHint(text: "Optional. Right-click an atom or residue in the viewport to add one, or build a pharmacophore query.",
                              icon: "info.circle")
                } else {
                    VStack(spacing: DS.Space.xs) {
                        ForEach(Array(constraints.enumerated()), id: \.element.id) { idx, constraint in
                            constraintRow(idx: idx, constraint: constraint)
                        }
                    }
                }
                PanelSecondaryButton(title: "Pharmacophore Editor…",
                                     icon: "circle.hexagongrid.circle",
                                     help: "Create constraints from a reference ligand's pharmacophoric features") {
                    viewModel.docking.showPharmacophoreEditor = true
                }

                PanelLabeledDivider(title: "Template / Core Restraint", icon: "link")
                templateRestraintSection
            }
        }
    }

    @ViewBuilder
    private var templateRestraintSection: some View {
        let tmpl = viewModel.docking.templateConfig
        VStack(alignment: .leading, spacing: DS.Space.s) {
            if tmpl.templateAtoms.isEmpty {
                PanelHint(text: "Lock a common substructure onto a reference ligand pose (tethered or hard core).",
                          icon: "info.circle")
            } else {
                HStack(spacing: DS.Space.s) {
                    DSTag(tmpl.templateName.isEmpty ? "Template" : tmpl.templateName, tone: .accent)
                    Text("\(tmpl.templateAtoms.filter { $0.element != .H }.count) heavy atoms")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                    Spacer(minLength: 0)
                    Button("Clear") { viewModel.docking.templateConfig.clear() }
                        .buttonStyle(.borderless)
                        .font(DS.Font.secondary.weight(.medium))
                        .foregroundStyle(DS.Color.danger)
                }
                PanelLabeledRow("Mode", help: tmpl.mode.help) {
                    Picker("Template mode", selection: Binding(
                        get: { viewModel.docking.templateConfig.mode },
                        set: { viewModel.docking.templateConfig.mode = $0 }
                    )) {
                        ForEach(TemplateDockingMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.menu)
                    .controlSize(.small)
                    .labelsHidden()
                    .fixedSize()
                }
                if tmpl.mode != .off {
                    PanelSliderRow(
                        label: "Tether K",
                        value: Binding(
                            get: { viewModel.docking.templateConfig.tetherForceConstant },
                            set: { viewModel.docking.templateConfig.tetherForceConstant = $0 }
                        ),
                        range: 1...50, step: 1,
                        format: { String(format: "%.0f kcal/mol/Å²", $0) }
                    )
                    PanelSliderRow(
                        label: "Flat radius",
                        value: Binding(
                            get: { viewModel.docking.templateConfig.flatBottomRadius },
                            set: { viewModel.docking.templateConfig.flatBottomRadius = $0 }
                        ),
                        range: 0...2.0, step: 0.1,
                        format: { String(format: "%.1f Å", $0) }
                    )
                }
            }
            PanelButtonGrid(columns: 2) {
                PanelSecondaryButton(
                    title: "Use Active Ligand",
                    icon: "scope",
                    isDisabled: viewModel.molecules.ligand == nil,
                    help: "Use the currently placed 3D ligand as the core restraint template"
                ) {
                    if let lig = viewModel.molecules.ligand {
                        viewModel.docking.templateConfig.templateAtoms = lig.atoms
                        viewModel.docking.templateConfig.templateBonds = lig.bonds
                        viewModel.docking.templateConfig.templateName = lig.name
                        if viewModel.docking.templateConfig.mode == .off {
                            viewModel.docking.templateConfig.mode = .tethered
                        }
                    }
                }
                PanelSecondaryButton(
                    title: "Load File…",
                    icon: "doc",
                    help: "Load a 3D reference ligand (SDF/MOL2/PDB) as the core restraint template"
                ) { importTemplateFile() }
            }
        }
    }

    private func importTemplateFile() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.data]
        panel.title = "Select Template Ligand (SDF, MOL2, PDB)"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let ext = url.pathExtension.lowercased()
        let loaded: (name: String, atoms: [Atom], bonds: [Bond])? = {
            switch ext {
            case "sdf", "mol":
                return (try? SDFParser.parse(url: url).first).map { ($0.name.isEmpty ? url.deletingPathExtension().lastPathComponent : $0.name, $0.atoms, $0.bonds) }
            case "mol2":
                return (try? MOL2Parser.parse(url: url).first).map { ($0.name.isEmpty ? url.deletingPathExtension().lastPathComponent : $0.name, $0.atoms, $0.bonds) }
            case "pdb", "ent":
                return (try? PDBParser.parse(url: url)).flatMap { $0.ligands.first ?? $0.protein }.map { ($0.name.isEmpty ? url.deletingPathExtension().lastPathComponent : $0.name, $0.atoms, $0.bonds) }
            default:
                return nil
            }
        }()
        if let mol = loaded, !mol.atoms.isEmpty {
            viewModel.docking.templateConfig.templateAtoms = mol.atoms
            viewModel.docking.templateConfig.templateBonds = mol.bonds
            viewModel.docking.templateConfig.templateName = mol.name
            if viewModel.docking.templateConfig.mode == .off {
                viewModel.docking.templateConfig.mode = .tethered
            }
        } else {
            ActivityLog.shared.warn("Template load failed: could not read 3D atoms from \(url.lastPathComponent)", category: .dock)
        }
    }

    private func constraintRow(idx: Int, constraint: PharmacophoreConstraintDef) -> some View {
        HStack(spacing: DS.Space.s) {
            Image(systemName: constraint.interactionType.icon)
                .font(DS.Font.label)
                .foregroundStyle(constraint.interactionType.dsColor)
                .frame(width: 16)
            VStack(alignment: .leading, spacing: 0) {
                Text(constraint.targetLabel)
                    .font(DS.Font.monoSmall)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(constraint.interactionType.rawValue)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: DS.Space.xs)
            DSTag(constraint.strength.isHard ? "Hard" : "Soft",
                  tone: constraint.strength.isHard ? .danger : .warning)
            Button {
                viewModel.docking.pharmacophoreConstraints.remove(at: idx)
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(DS.Font.label)
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.borderless)
            .help("Remove constraint")
        }
        .padding(.vertical, DS.Space.xxs)
    }

    // MARK: - Flexibility card

    private var flexibilityCard: some View {
        @Bindable var vm = viewModel
        let config = viewModel.docking.flexibleResidueConfig
        let summary: String = {
            if config.autoFlex { return "Soft" }
            if config.flexibleResidueIndices.isEmpty { return "Rigid" }
            let n = config.flexibleResidueIndices.count
            return "\(n) residue\(n == 1 ? "" : "s")"
        }()
        return DockCollapsibleCard(
            "Receptor Flexibility",
            icon: "figure.flexibility",
            isExpanded: $flexibilityExpanded,
            accessory: {
                if flexibilityExpanded && !config.flexibleResidueIndices.isEmpty && !config.autoFlex {
                    Button("Clear") {
                        viewModel.docking.flexibleResidueConfig.flexibleResidueIndices.removeAll()
                    }
                    .buttonStyle(.borderless)
                    .font(DS.Font.secondary.weight(.medium))
                    .foregroundStyle(DS.Color.danger)
                    .help("Remove all flexible residues (use rigid receptor)")
                } else {
                    DSTag(summary, tone: summary == "Rigid" ? .neutral : .pocket)
                }
            }
        ) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                PanelToggleRow(
                    title: "Soft Flexibility",
                    subtitle: "Pocket-lining sidechains adjust gently during docking",
                    isOn: $vm.docking.flexibleResidueConfig.autoFlex
                )
                .onChange(of: viewModel.docking.flexibleResidueConfig.autoFlex) { _, isAuto in
                    if isAuto {
                        viewModel.docking.flexibleResidueConfig.flexibleResidueIndices.removeAll()
                    }
                }

                if config.autoFlex {
                    autoFlexPreview
                } else {
                    manualFlexResidues
                }

                PanelLabeledDivider(title: "Pocket Waters", icon: "drop")
                PanelLabeledRow("Water handling", help: viewModel.docking.dockingConfig.waterDockingMode.help) {
                    Picker("Water handling", selection: Binding(
                        get: { viewModel.docking.dockingConfig.waterDockingMode },
                        set: { viewModel.docking.dockingConfig.waterDockingMode = $0 }
                    )) {
                        ForEach(WaterDockingMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.menu)
                    .controlSize(.small)
                    .labelsHidden()
                    .fixedSize()
                }
                if !viewModel.docking.activeDisplaceableWaters.isEmpty {
                    let count = viewModel.docking.activeDisplaceableWaters.count
                    let avgCost = viewModel.docking.activeDisplaceableWaters.map(\.displacementPenalty).reduce(0, +) / Float(count)
                    PanelHint(
                        text: String(format: "%d displaceable pocket water(s) active (mean cost %.2f kcal/mol)", count, avgCost),
                        icon: "drop.fill",
                        color: DS.Color.water
                    )
                }
            }
        }
    }

    @ViewBuilder
    private var autoFlexPreview: some View {
        if let prot = viewModel.molecules.protein,
           let pocket = viewModel.docking.selectedPocket {
            let autoIndices = FlexibleResidueConfig.autoSelectResidues(
                protein: prot.atoms,
                pocket: (center: pocket.center, residueIndices: pocket.residueIndices)
            )
            if autoIndices.isEmpty {
                PanelHint(text: "No rotatable residues lining this pocket", color: DS.Color.warning)
            } else {
                flexResidueSummary(autoIndices, protein: prot, suffix: " — soft weight")
            }
        }
    }

    @ViewBuilder
    private var manualFlexResidues: some View {
        let flexIndices = viewModel.docking.flexibleResidueConfig.flexibleResidueIndices
        if flexIndices.isEmpty {
            PanelHint(text: "Select residues in the sequence panel or 3D viewport for full induced-fit docking.")
        } else if let prot = viewModel.molecules.protein {
            flexResidueSummary(flexIndices, protein: prot, suffix: "")
            if flexIndices.count >= FlexibleResidueConfig.maxFlexibleResidues {
                PanelHint(text: "Maximum \(FlexibleResidueConfig.maxFlexibleResidues) flexible residues reached",
                          color: DS.Color.warning)
            }
        }
    }

    @ViewBuilder
    private func flexResidueSummary(_ indices: [Int], protein prot: Molecule, suffix: String) -> some View {
        let residueNames: [Int: String] = Dictionary(
            indices.compactMap { seq in
                prot.atoms.first(where: { $0.residueSeq == seq }).map { (seq, $0.residueName) }
            },
            uniquingKeysWith: { first, _ in first }
        )
        let totalChi = indices.compactMap { seq in
            residueNames[seq].flatMap { RotamerLibrary.rotamers(for: $0)?.chiAngles.count }
        }.reduce(0, +)
        FlowLayout(spacing: DS.Space.xs) {
            ForEach(indices, id: \.self) { seq in
                DSTag("\(residueNames[seq] ?? "?")\(seq)", tone: .pocket, monospaced: true)
            }
        }
        Text("\(indices.count) residue(s), \(totalChi) chi angle(s)\(suffix)")
            .font(DS.Font.secondary)
            .monospacedDigit()
            .foregroundStyle(.secondary)
    }

    // MARK: - Refinement card

    private var refinementCard: some View {
        let pocket = viewModel.docking.dockingConfig.pocketRefinement
        let complexOn = viewModel.docking.dockingConfig.complexRefinementEnabled
        let xtbOn = viewModel.docking.dockingConfig.gfn2Refinement.enabled
        let methods = [
            pocket == .off ? nil : pocket.title,
            complexOn ? "GBSA" : nil,
            xtbOn ? "xTB" : nil
        ].compactMap { $0 }
        return DockCollapsibleCard(
            "Post-docking Refinement",
            icon: "wand.and.rays",
            isExpanded: $refinementExpanded,
            accessory: { DSTag(methods.isEmpty ? "Off" : methods.joined(separator: " + "),
                               tone: methods.isEmpty ? .neutral : .accent) }
        ) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                PanelLabeledRow("Pocket relaxation",
                                help: "Relax the receptor around the top three poses without changing their ranks. Metal retries with OpenMM if needed.") {
                    Picker("Pocket relaxation", selection: Binding(
                        get: { viewModel.docking.dockingConfig.pocketRefinement },
                        set: { viewModel.docking.dockingConfig.pocketRefinement = $0 }
                    )) {
                        ForEach(PocketRefinement.allCases, id: \.self) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.menu)
                    .controlSize(.small)
                    .labelsHidden()
                    .fixedSize()
                }
                PanelToggleRow(
                    title: "Complex FF (OBC-II GBSA)",
                    subtitle: "Joint ligand+pocket minimization with GBVI/WSA rescoring",
                    icon: "sparkles",
                    isOn: Binding(
                        get: { viewModel.docking.dockingConfig.complexRefinementEnabled },
                        set: { viewModel.docking.dockingConfig.complexRefinementEnabled = $0 }
                    )
                )
                if complexOn {
                    complexRefinementOptions
                }
                PanelToggleRow(
                    title: "GFN2-xTB rescoring",
                    subtitle: "Semi-empirical QM optimization of top poses (~15 ms/pose)",
                    icon: "atom",
                    isOn: Binding(
                        get: { viewModel.docking.dockingConfig.gfn2Refinement.enabled },
                        set: { viewModel.docking.dockingConfig.gfn2Refinement.enabled = $0 }
                    )
                )
                if xtbOn {
                    gfn2Options
                }
            }
        }
    }

    private var complexRefinementOptions: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelLabeledRow("Mode", help: viewModel.docking.dockingConfig.complexRefinement.mode.help) {
                Picker("Complex FF mode", selection: Binding(
                    get: { viewModel.docking.dockingConfig.complexRefinement.mode },
                    set: { viewModel.docking.dockingConfig.complexRefinement.mode = $0 }
                )) {
                    ForEach(ComplexRefinementMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.menu)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()
            }
            PanelLabeledRow("Top poses", help: "Number of top poses to refine with Complex FF") {
                PanelNumberField(
                    value: Binding(
                        get: { viewModel.docking.dockingConfig.complexRefinement.topPoses },
                        set: { viewModel.docking.dockingConfig.complexRefinement.topPoses = max(1, $0) }
                    )
                )
            }
            PanelToggleRow(
                title: "Implicit OBC-II GBSA",
                subtitle: "Include Generalized Born + SASA solvation",
                isOn: Binding(
                    get: { viewModel.docking.dockingConfig.complexRefinement.useGBSA },
                    set: { viewModel.docking.dockingConfig.complexRefinement.useGBSA = $0 }
                )
            )
            PanelToggleRow(
                title: "Rerank by GBVI/WSA",
                subtitle: "Sort refined poses by calibrated implicit-solvent binding score",
                isOn: Binding(
                    get: { viewModel.docking.dockingConfig.complexRefinement.rerankByGBWSA },
                    set: { viewModel.docking.dockingConfig.complexRefinement.rerankByGBWSA = $0 }
                )
            )
        }
        .padding(.leading, DS.Space.xl)
    }

    // MARK: - Receptor Ensemble card

    private var ensembleCard: some View {
        let members = viewModel.docking.receptorEnsemble
        return DockCollapsibleCard(
            "Receptor Ensemble",
            icon: "square.3.layers.3d",
            isExpanded: $ensembleExpanded,
            accessory: {
                DSTag(members.isEmpty ? "Off" : "\(members.count) conf.",
                      tone: members.isEmpty ? .neutral : .accent,
                      monospaced: true)
            }
        ) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                if members.isEmpty {
                    PanelHint(text: "Load multiple PDB/mmCIF receptor conformations (or multi-MODEL NMR/MD PDB) to dock across an ensemble.",
                              icon: "info.circle")
                } else {
                    FlowLayout(spacing: DS.Space.xs) {
                        ForEach(members) { m in
                            DSTag(m.name, tone: .pocket)
                        }
                    }
                }
                PanelButtonGrid(columns: 2) {
                    PanelSecondaryButton(title: "Add Conformations…", icon: "plus",
                                         help: "Load PDB or mmCIF structures into the receptor ensemble") {
                        importEnsembleFiles()
                    }
                    PanelSecondaryButton(
                        title: "Align to Receptor",
                        icon: "arrow.triangle.2.circlepath",
                        isDisabled: members.isEmpty || viewModel.molecules.protein == nil,
                        help: "Superpose all ensemble conformations onto the active receptor"
                    ) {
                        guard let ref = viewModel.molecules.protein else { return }
                        let pocketSeqs = viewModel.docking.selectedPocket.map { Set($0.residueIndices) } ?? []
                        viewModel.docking.receptorEnsemble = ReceptorEnsembleLoader.alignMembers(
                            viewModel.docking.receptorEnsemble,
                            onto: ref.atoms,
                            pocketResidueSeqs: pocketSeqs
                        )
                    }
                }
                if !members.isEmpty {
                    PanelLabeledRow("Aggregation", help: ensembleAggregation.help) {
                        Picker("Aggregation", selection: $ensembleAggregation) {
                            ForEach(ReceptorEnsembleAggregation.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                        }
                        .pickerStyle(.menu)
                        .controlSize(.small)
                        .labelsHidden()
                        .fixedSize()
                    }
                    PanelButtonGrid(columns: 2) {
                        PanelSecondaryButton(
                            title: "Run Ensemble Dock",
                            icon: "play.fill",
                            tint: DS.Color.accent,
                            isDisabled: viewModel.docking.engineBusy || viewModel.molecules.ligand == nil || viewModel.docking.selectedPocket == nil
                        ) {
                            let agg = ensembleAggregation
                            Task {
                                do {
                                    let out = try await viewModel.runReceptorEnsembleDocking(aggregation: agg)
                                    specializedRunStatus = String(format: "Ensemble: %d poses across %d conformations (agg %.2f kcal/mol)",
                                                                  out.totalPoses, out.receptors, out.aggregateEnergy)
                                } catch {
                                    specializedRunStatus = "Ensemble docking failed: \(error.localizedDescription)"
                                }
                            }
                        }
                        PanelSecondaryButton(title: "Clear Ensemble", icon: "trash", tint: DS.Color.danger) {
                            viewModel.docking.receptorEnsemble.removeAll()
                        }
                    }
                }
            }
        }
    }

    private func importEnsembleFiles() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.data]
        panel.title = "Select Receptor Conformations (PDB / mmCIF)"
        guard panel.runModal() == .OK else { return }
        for url in panel.urls {
            if url.pathExtension.lowercased() == "pdb" || url.pathExtension.lowercased() == "ent" {
                if let loaded = try? ReceptorEnsembleLoader.loadPDBModels(url: url) {
                    viewModel.docking.receptorEnsemble.append(contentsOf: loaded)
                }
            } else if let member = try? ReceptorEnsembleLoader.loadSingleFile(url: url) {
                viewModel.docking.receptorEnsemble.append(member)
            }
        }
    }

    // MARK: - Covalent Docking card

    private struct CovalentCandidate: Identifiable, Hashable {
        let id: String       // e.g. "A:CYS145"
        let chainID: String
        let residueName: String
        let residueSeq: Int
    }

    private var covalentCandidates: [CovalentCandidate] {
        guard let prot = viewModel.molecules.protein else { return [] }
        let reactiveNames: Set<String> = ["CYS", "SER", "THR", "LYS", "TYR", "HIS"]
        let pocketSet = viewModel.docking.selectedPocket.map { Set($0.residueIndices) }
        var seen = Set<String>()
        var list: [CovalentCandidate] = []
        for atom in prot.atoms where !atom.isHetAtom {
            let res = atom.residueName.uppercased()
            guard reactiveNames.contains(res) else { continue }
            if let pocketSet, !pocketSet.isEmpty, !pocketSet.contains(atom.residueSeq) { continue }
            let key = "\(atom.chainID):\(res)\(atom.residueSeq)"
            if seen.insert(key).inserted {
                list.append(CovalentCandidate(id: key, chainID: atom.chainID, residueName: res, residueSeq: atom.residueSeq))
            }
        }
        return list.sorted { ($0.chainID, $0.residueSeq) < ($1.chainID, $1.residueSeq) }
    }

    private var covalentCard: some View {
        let candidates = covalentCandidates
        let selectedCandidate = candidates.first(where: { $0.id == covalentTargetKey }) ?? candidates.first
        return DockCollapsibleCard(
            "Covalent Docking",
            icon: "link.badge.plus",
            isExpanded: $covalentExpanded,
            accessory: {
                DSTag(selectedCandidate?.id ?? "No target",
                      tone: selectedCandidate == nil ? .neutral : .pocket,
                      monospaced: true)
            }
        ) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                if candidates.isEmpty {
                    PanelHint(text: "No reactive CYS/SER/THR/LYS/TYR/HIS residues found in the selected pocket.",
                              icon: "info.circle")
                } else {
                    PanelLabeledRow("Target residue", help: "Nucleophilic residue forming the covalent bond") {
                        Picker("Target residue", selection: Binding(
                            get: { selectedCandidate?.id ?? "" },
                            set: { covalentTargetKey = $0 }
                        )) {
                            ForEach(candidates) { c in
                                Text(c.id).tag(c.id)
                            }
                        }
                        .pickerStyle(.menu)
                        .controlSize(.small)
                        .labelsHidden()
                        .fixedSize()
                    }
                    PanelLabeledRow("Warhead reaction", help: "Automatic SMARTS detection or explicit covalent reaction") {
                        Picker("Warhead reaction", selection: $covalentReactionID) {
                            Text("Auto-detect").tag("auto")
                            ForEach(CovalentReactionLibrary.all) { rxn in
                                Text(rxn.name).tag(rxn.id)
                            }
                        }
                        .pickerStyle(.menu)
                        .controlSize(.small)
                        .labelsHidden()
                    }
                    PanelToggleRow(
                        title: "Joint covalent GBSA refinement",
                        subtitle: "Relax adduct + pocket with explicit covalent bond tether",
                        isOn: $covalentRefineComplex
                    )
                    PanelSecondaryButton(
                        title: "Run Covalent Docking",
                        icon: "bolt.horizontal.fill",
                        tint: DS.Color.accent,
                        isDisabled: viewModel.docking.engineBusy || selectedCandidate == nil || viewModel.molecules.ligand == nil
                    ) {
                        guard let target = selectedCandidate else { return }
                        let rxnArg: String? = (covalentReactionID == "auto") ? nil : covalentReactionID
                        let refine = covalentRefineComplex
                        Task {
                            do {
                                let out = try await viewModel.runCovalentDocking(
                                    chainID: target.chainID,
                                    residueSeq: target.residueSeq,
                                    reactionID: rxnArg,
                                    refineComplex: refine
                                )
                                let distStr = out.bondDistance.map { String(format: ", %.2f Å", $0) } ?? ""
                                specializedRunStatus = String(format: "Covalent (%@ @ %@): %d poses, best %.2f kcal/mol%@",
                                                              out.reactionName, out.targetLabel, out.poseCount, out.bestEnergy, distStr)
                            } catch {
                                specializedRunStatus = "Covalent docking failed: \(error.localizedDescription)"
                            }
                        }
                    }
                }
                if let status = specializedRunStatus {
                    PanelHint(text: status, icon: "info.circle")
                }
            }
        }
    }

    private var gfn2Options: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelLabeledRow("Solvation",
                            help: "Implicit solvation: ALPB (recommended) or GBSA for aqueous environment") {
                Picker("Solvation", selection: Binding(
                    get: { viewModel.docking.dockingConfig.gfn2Refinement.solvation },
                    set: { viewModel.docking.dockingConfig.gfn2Refinement.solvation = $0 }
                )) {
                    ForEach(GFN2SolvationMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.menu)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()
            }
            PanelLabeledRow("Opt Level",
                            help: "Crude (~5 ms/pose), Normal (~15 ms), Tight (~30 ms)") {
                Picker("Opt Level", selection: Binding(
                    get: { viewModel.docking.dockingConfig.gfn2Refinement.optLevel },
                    set: { viewModel.docking.dockingConfig.gfn2Refinement.optLevel = $0 }
                )) {
                    ForEach(GFN2OptLevel.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.menu)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()
            }
            PanelLabeledRow("Top poses",
                            help: "Number of top-ranked poses to optimize with GFN2-xTB") {
                PanelNumberField(
                    value: Binding(
                        get: { viewModel.docking.dockingConfig.gfn2Refinement.topPosesToRefine },
                        set: { viewModel.docking.dockingConfig.gfn2Refinement.topPosesToRefine = max(1, $0) }
                    )
                )
            }
            PanelSliderRow(
                label: "Blend",
                value: Binding(
                    get: { viewModel.docking.dockingConfig.gfn2Refinement.blendWeight },
                    set: { viewModel.docking.dockingConfig.gfn2Refinement.blendWeight = $0 }
                ),
                range: 0...1.0, step: 0.05,
                format: { String(format: "%.0f%%", $0 * 100) }
            )
        }
        .padding(.leading, DS.Space.xl)
    }

    // MARK: - Footer: run summary + Run

    private var canDock: Bool { site.launchIssue == nil }

    @ViewBuilder
    private var runFooter: some View {
        if viewModel.molecules.protein != nil {
            runSummary
        }
        if let warning = vramWarning() {
            PanelHint(text: warning, icon: "exclamationmark.triangle.fill", color: DS.Color.warning)
        }
        if let issue = viewModel.docking.drusML1SetupIssue {
            PanelHint(text: issue, icon: "exclamationmark.triangle.fill", color: DS.Color.warning)
        }
        PanelRunButton(
            title: isBatchQueued
                ? "Dock \(viewModel.docking.batchQueue.count) Ligands"
                : (confirmBeforeDocking ? "Run Docking…" : "Run Docking"),
            icon: "play.fill",
            isDisabled: !canDock
        ) { startDocking() }
        .help(confirmBeforeDocking
              ? "Review the run, then start docking"
              : "Start docking now")
        .accessibilityIdentifier(AccessibilityID.dockStartButton)
    }

    /// One-line recap of what will run; the Inputs card above holds the details.
    private var runSummary: some View {
        let config = viewModel.docking.dockingConfig
        let ligand: String = isBatchQueued
            ? "\(viewModel.docking.batchQueue.count) ligands"
            : (viewModel.molecules.ligand?.name ?? "No ligand")
        let siteName = site.siteTitle ?? "No site"
        let search = "\(config.searchMethod.shortLabel)·\(viewModel.docking.scoringMethod.shortLabel) \(budgetSummary)"
        let line = [ligand, siteName, search].joined(separator: " · ")
        return Text(line)
            .font(DS.Font.secondary)
            .monospacedDigit()
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .truncationMode(.middle)
            .frame(maxWidth: .infinity, alignment: .leading)
            .help("\(line)\nTotal evaluations: \(totalEvaluationsString)")
            .accessibilityLabel("Run summary: \(line)")
    }

    private var budgetSummary: String {
        let c = viewModel.docking.dockingConfig
        switch c.searchMethod {
        case .fragmentBased:   return "beam \(c.fragment.beamWidth)"
        default:               return "\(c.populationSize)×\(c.generationsPerRun)×\(c.numRuns)"
        }
    }

    private func startDocking() {
        site.ensurePocketFromGrid()
        if confirmBeforeDocking {
            showPreDockSheet = true
        } else if !site.launch() {
            viewModel.workspace.statusMessage = site.launchIssue ?? "The run could not start. Check Logs."
        }
    }

    private func vramWarning() -> String? {
        guard let engine = viewModel.docking.dockingEngine,
              let pocket = viewModel.docking.selectedPocket else { return nil }
        let spacing = viewModel.docking.dockingConfig.gridSpacing
        let estimate = engine.estimateVRAMUsage(
            gridDims: SIMD3(
                UInt32(ceil((pocket.size.x + 7) * 2 / spacing)) + 1,
                UInt32(ceil((pocket.size.y + 7) * 2 / spacing)) + 1,
                UInt32(ceil((pocket.size.z + 7) * 2 / spacing)) + 1
            ),
            numAffinityTypes: 10,
            populationSize: viewModel.docking.dockingConfig.populationSize,
            numLigandAtoms: viewModel.molecules.ligand?.heavyAtomCount ?? 30,
            numTorsions: 8,
            numProteinAtoms: viewModel.molecules.protein?.heavyAtomCount ?? 0
        )
        guard estimate.usageRatio > 0.7 else { return nil }
        return String(format: "High VRAM: %.0f MB / %.0f MB — grid spacing may be coarsened automatically",
                      estimate.totalMB, estimate.deviceBudgetMB)
    }

    // MARK: - Footer: running

    /// Single-ligand progress is shown once, in the canvas HUD (and the toolbar capsule);
    /// the footer only swaps Run for Stop. Batch runs keep their ligand-level bar here because
    /// the HUD tracks the ligand currently being docked.
    @ViewBuilder
    private var runningFooter: some View {
        let isBatch = viewModel.docking.isBatchDocking
        let stopping = viewModel.docking.isStoppingDocking
        if isBatch {
            let p = viewModel.docking.batchProgress
            let label = "Ligand \(min(p.current + 1, max(p.total, 1))) of \(p.total)"
            HStack(spacing: DS.Space.s) {
                ProgressView()
                    .controlSize(.mini)
                Text("Batch docking…")
                    .font(DS.Font.label.weight(.medium))
                Spacer(minLength: DS.Space.xs)
                Text(label)
                    .font(DS.Font.monoSmall)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            ProgressView(value: Double(min(p.current, p.total)), total: Double(max(p.total, 1)))
                .progressViewStyle(.linear)
                .accessibilityLabel(label)
        }
        PanelRunButton(
            title: stopping ? "Stopping…" : (isBatch ? "Stop All" : "Stop Docking"),
            icon: "stop.fill",
            color: DS.Color.danger
        ) {
            if isBatch {
                viewModel.cancelBatchDocking()
            } else {
                viewModel.stopDocking()
            }
        }
        .disabled(stopping)
        .help("Cancel the active docking run and keep the best pose found so far")
        .accessibilityIdentifier(AccessibilityID.dockCancelButton)
    }

    // MARK: - Helpers

    private func descriptionText(_ text: String) -> some View {
        Text(text)
            .font(DS.Font.secondary)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private func formatDuration(_ seconds: TimeInterval) -> String {
        if seconds < 60 { return String(format: "%.1fs", seconds) }
        return "\(Int(seconds) / 60)m \(Int(seconds) % 60)s"
    }

    private func ordinalSuffix(_ n: Int) -> String {
        let mod100 = n % 100
        if (11...13).contains(mod100) { return "th" }
        switch n % 10 {
        case 1: return "st"
        case 2: return "nd"
        case 3: return "rd"
        default: return "th"
        }
    }

    private var totalEvaluationsString: String {
        let cfg = viewModel.docking.dockingConfig
        let total: Int
        switch cfg.searchMethod {
        case .fragmentBased:
            return "≈ beam × frags"
        default:
            total = cfg.populationSize * cfg.generationsPerRun * cfg.numRuns
        }
        return total.formatted(.number)
    }
}

// MARK: - Inputs row

/// One Inputs row: eyebrow + entity dot + name + detail, or a requirement with a link to its step.
private struct DockInputRow<Accessory: View>: View {
    @Environment(AppViewModel.self) private var viewModel

    let kind: String
    let tint: Color
    let title: String?
    let detail: String?
    let missingText: String
    let step: SidebarTab
    @ViewBuilder let accessory: () -> Accessory

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.xxs) {
            Text(kind.uppercased())
                .font(DS.Font.eyebrow)
                .tracking(0.6)
                .foregroundStyle(.tertiary)
            if let title {
                HStack(spacing: DS.Space.s) {
                    Circle()
                        .fill(tint)
                        .frame(width: 8, height: 8)
                    Text(title)
                        .font(DS.Font.label.weight(.medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: DS.Space.xs)
                    accessory()
                }
                if let detail {
                    Text(detail)
                        .font(DS.Font.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .padding(.leading, DS.Space.l + DS.Space.xxs)
                }
            } else {
                HStack(spacing: DS.Space.m) {
                    PanelRequirement(text: missingText)
                    Spacer(minLength: DS.Space.xs)
                    goToStepButton
                    accessory()
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var goToStepButton: some View {
        Button {
            step.request(in: viewModel)
        } label: {
            HStack(spacing: DS.Space.xxs) {
                Text(step.rawValue)
                Image(systemName: "arrow.right")
            }
            .font(DS.Font.secondary.weight(.medium))
        }
        .buttonStyle(.borderless)
        .help("Go to step: \(step.rawValue)")
    }
}

extension DockInputRow where Accessory == EmptyView {
    init(kind: String, tint: Color, title: String?, detail: String?, missingText: String, step: SidebarTab) {
        self.init(kind: kind, tint: tint, title: title, detail: detail,
                  missingText: missingText, step: step, accessory: { EmptyView() })
    }
}

// MARK: - Scoring interactions badge row

private struct ScoringInteractionsBadgeRow: View {
    let method: ScoringMethod

    private var types: [MolecularInteraction.InteractionType] {
        let allowed = method.accountedInteractionTypes
        return MolecularInteraction.InteractionType.allCases.filter { allowed.contains($0) }
    }

    var body: some View {
        if !types.isEmpty {
            VStack(alignment: .leading, spacing: DS.Space.xs) {
                Text("Accounts for")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                FlowLayout(spacing: DS.Space.xs) {
                    ForEach(types, id: \.self) { t in
                        HStack(spacing: DS.Space.xs) {
                            Circle()
                                .fill(color(for: t))
                                .frame(width: 6, height: 6)
                            Text(t.label)
                        }
                        .font(DS.Font.caption)
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, DS.Space.xxs)
                        .background(RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous).fill(DS.Color.controlFill))
                    }
                }
            }
        }
    }

    /// Interaction palette tokens; types without a token keep their renderer colour.
    private func color(for type: MolecularInteraction.InteractionType) -> Color {
        switch type {
        case .hbond:       DS.Color.interactionHBond
        case .hydrophobic: DS.Color.interactionHydrophobic
        case .saltBridge:  DS.Color.interactionSaltBridge
        case .piStack:     DS.Color.interactionPiStack
        case .piCation:    DS.Color.interactionPiCation
        case .halogen:     DS.Color.interactionHalogen
        case .metalCoord:  DS.Color.interactionMetal
        default:
            Color(red: Double(type.color.x), green: Double(type.color.y), blue: Double(type.color.z))
        }
    }
}

// MARK: - Collapsible card

/// PanelCard chrome whose body folds away behind its header; the accessory (usually a
/// state summary tag) stays visible so a collapsed card still says what it will do.
private struct DockCollapsibleCard<Accessory: View, Content: View>: View {
    let title: String
    let icon: String
    @Binding var isExpanded: Bool
    let accessory: Accessory
    let content: Content
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(_ title: String, icon: String, isExpanded: Binding<Bool>,
         @ViewBuilder accessory: () -> Accessory, @ViewBuilder content: () -> Content) {
        self.title = title
        self.icon = icon
        self._isExpanded = isExpanded
        self.accessory = accessory()
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack(spacing: DS.Space.s) {
                Button {
                    withAnimation(DS.Motion.respecting(reduceMotion, DS.Motion.snappy)) { isExpanded.toggle() }
                } label: {
                    HStack(spacing: DS.Space.s) {
                        Image(systemName: icon)
                            .font(.system(size: DS.Size.toolIcon, weight: .medium))
                            .symbolRenderingMode(.hierarchical)
                            .foregroundStyle(.secondary)
                            .frame(width: 16, height: 16)
                        Text(title)
                            .font(DS.Font.sectionTitle)
                            .lineLimit(1)
                        Image(systemName: "chevron.right")
                            .font(DS.Font.caption.weight(.semibold))
                            .foregroundStyle(.tertiary)
                            .rotationEffect(.degrees(isExpanded ? 90 : 0))
                        Spacer(minLength: DS.Space.xs)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(isExpanded ? "Collapse \(title)" : "Show \(title) options")
                .accessibilityLabel(title)
                .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
                accessory
            }
            if isExpanded {
                content
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .dsCard(padding: PanelStyle.cardPadding)
    }
}

// MARK: - Preset picker

/// One-row segmented picker for the search-budget presets. Built from plain buttons (not a
/// `Picker`) so each preset stays an AXButton named after the preset; no segment is selected
/// while the budget is custom.
private struct DockPresetPicker: View {
    let active: DockingPreset?
    let onSelect: (DockingPreset) -> Void

    var body: some View {
        let outer = RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
        HStack(spacing: DS.Space.xxs) {
            ForEach(DockingPreset.allCases, id: \.self) { preset in
                DockPresetSegment(preset: preset, isSelected: preset == active) { onSelect(preset) }
            }
        }
        .padding(DS.Space.xxs)
        .background(outer.fill(DS.Color.controlFill))
        .overlay(outer.strokeBorder(DS.Color.hairline, lineWidth: 0.5))
    }
}

private struct DockPresetSegment: View {
    let preset: DockingPreset
    let isSelected: Bool
    let action: () -> Void
    @State private var isHovering = false

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous)
        Button(action: action) {
            Text(preset.rawValue)
                .font(DS.Font.label.weight(isSelected ? .medium : .regular))
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .foregroundStyle(isSelected ? AnyShapeStyle(DS.Color.accent) : AnyShapeStyle(.primary))
                .padding(.horizontal, DS.Space.s)
                .frame(maxWidth: .infinity)
                .frame(height: DS.Size.buttonHeight - 4)
                .background(shape.fill(isSelected ? AnyShapeStyle(DS.Color.accentSoft)
                                                  : AnyShapeStyle(isHovering ? DS.Color.controlFill : Color.clear)))
                .overlay(shape.strokeBorder(isSelected ? DS.Color.accent : Color.clear, lineWidth: 1))
                .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { isHovering = $0 }
        .help(preset.help)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

// MARK: - Flow layout for chips / badges

struct FlowLayout: Layout {
    var spacing: CGFloat = 4
    var lineSpacing: CGFloat = 4

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var lineHeight: CGFloat = 0
        var widestLine: CGFloat = 0
        for sv in subviews {
            let sz = sv.sizeThatFits(.unspecified)
            if x > 0 && x + sz.width > maxWidth {
                widestLine = max(widestLine, x - spacing)
                x = 0
                y += lineHeight + lineSpacing
                lineHeight = 0
            }
            x += sz.width + spacing
            lineHeight = max(lineHeight, sz.height)
        }
        widestLine = max(widestLine, x - spacing)
        return CGSize(width: maxWidth.isFinite ? maxWidth : widestLine,
                      height: y + lineHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize,
                       subviews: Subviews, cache: inout ()) {
        let maxWidth = bounds.width
        var x: CGFloat = 0
        var y: CGFloat = 0
        var lineHeight: CGFloat = 0
        for sv in subviews {
            let sz = sv.sizeThatFits(.unspecified)
            if x > 0 && x + sz.width > maxWidth {
                x = 0
                y += lineHeight + lineSpacing
                lineHeight = 0
            }
            sv.place(at: CGPoint(x: bounds.minX + x, y: bounds.minY + y),
                     proposal: ProposedViewSize(sz))
            x += sz.width + spacing
            lineHeight = max(lineHeight, sz.height)
        }
    }
}
