// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Studio structured `Compute ▸ Dock` dialog:
///   - Top readiness bar (Receptor / Binding Site / Ligand)
///   - Left column: 3-stage docking pipeline (Placement & Search -> Scoring -> Refinement)
///   - Right column: Specialized Studio modules (Ensemble, Displaceable Waters, Template Tether, Covalent,
///     Pharmacophore, Flexibility & Batch)
///   - Footer bar: GPU status, run controls and Done.
struct StudioDockSetupSheet: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss

    enum DockTab: String, CaseIterable, Identifiable {
        case pipeline = "Pipeline"
        case advanced = "Advanced"
        var id: String { rawValue }
    }

    let onOpenBatchFlex: () -> Void
    var onOpenPharmacophore: (() -> Void)? = nil
    var onClose: (() -> Void)? = nil

    @State private var dockTab: DockTab = .pipeline
    @State private var showPharmacophoreModal = false
    @State private var covalentEnabled = false
    @State private var selectedWarheadID: String = CovalentReactionLibrary.all.first?.id ?? "michael_acrylamide"
    @State private var selectedCovalentTargetKey: String = ""
    @State private var covalentError: String? = nil
    @AppStorage("ui.confirmBeforeDocking") private var confirmBeforeDocking = true
    @State private var reviewing = false
    @State private var isRunningCovalent = false
    private var site: DockingSite { DockingSite(viewModel: viewModel) }

    private func closePanel() {
        if let onClose { onClose() } else { dismiss() }
    }

    private func requestLaunch() {
        guard site.launchIssue == nil else { return }
        site.ensurePocketFromGrid()
        if confirmBeforeDocking {
            reviewing = true
        } else if site.launch() {
            closePanel()
        } else {
            covalentError = "The run could not start. Check Logs."
        }
    }

    private struct NucleophileChoice: Identifiable, Hashable {
        let chainID: String
        let residueSeq: Int
        let residueName: String
        var id: String { "\(chainID):\(residueName)\(residueSeq)" }
    }

    private var nucleophileChoices: [NucleophileChoice] {
        guard let prot = viewModel.molecules.protein else { return [] }
        let allowed: Set<String> = ["CYS", "SER", "THR", "TYR", "LYS", "HIS"]
        var seen = Set<String>()
        var out: [NucleophileChoice] = []
        for res in prot.residues where allowed.contains(res.name.uppercased()) {
            let key = "\(res.chainID):\(res.name)\(res.sequenceNumber)"
            if seen.insert(key).inserted {
                out.append(NucleophileChoice(chainID: res.chainID, residueSeq: res.sequenceNumber, residueName: res.name))
            }
        }
        return out
    }

    private var canRunCovalent: Bool {
        viewModel.molecules.protein != nil
            && viewModel.molecules.ligand != nil
            && !viewModel.docking.engineBusy && !viewModel.leadOpt.isDocking
            && !viewModel.workspace.isLoading && !viewModel.molecules.isMinimizing
            && !isRunningCovalent
            && viewModel.constraintIssue == nil && viewModel.docking.drusML1SetupIssue == nil
    }

    var body: some View {
        VStack(spacing: 0) {
            // Header
            HStack(spacing: DS.Space.m) {
                StudioDragGripBadge()

                Image(systemName: "arrow.down.right.and.arrow.up.left")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(DS.Color.accent)
                    .frame(width: 30, height: 30)
                    .background(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous).fill(DS.Color.accentSoft))

                VStack(alignment: .leading, spacing: 1) {
                    Text("Dock — Compute Setup")
                        .font(DS.Font.stepTitle)
                    Text("3-stage docking pipeline · Apple Silicon Metal GPU")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer()

                Picker("Dock Section", selection: $dockTab) {
                    ForEach(DockTab.allCases) { t in Text(t.rawValue).tag(t) }
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()

                Button("Batch & Flex…") {
                    onOpenBatchFlex()
                }
                .font(DS.Font.secondary.weight(.medium))
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize()
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.m)

            Divider()

            // Readiness strip: Receptor | Binding Site | Ligand
            readinessStrip
                .padding(.horizontal, DS.Space.xl)
                .padding(.vertical, DS.Space.m)
                .background(DS.Color.cardFill)

            Divider()

            // Main 2-column body (Pipeline Setup vs Advanced & All Parameters)
            GeometryReader { geo in
                ScrollView([.horizontal, .vertical]) {
                    Group {
                        if dockTab == .pipeline {
                            HStack(alignment: .top, spacing: DS.Space.xl) {
                                // Left column: 3-Stage Pipeline
                                VStack(alignment: .leading, spacing: DS.Space.l) {
                                    placementStageCard()
                                    scoringStageCard()
                                    refinementStageCard()
                                }
                                .frame(minWidth: 0, maxWidth: .infinity)

                                // Right column: Specialized Studio Modules
                                VStack(alignment: .leading, spacing: DS.Space.l) {
                                    ensembleModuleCard()
                                    watersModuleCard()
                                    templateModuleCard()
                                    covalentModuleCard()
                                    constraintsSummaryCard()
                                    batchFlexSummaryCard()
                                }
                                .frame(minWidth: 0, maxWidth: .infinity)
                            }
                            .padding(DS.Space.xl)
                        } else {
                            advancedParametersGrid
                                .padding(DS.Space.xl)
                        }
                    }
                    .frame(width: max(geo.size.width, StudioToolModal.dock.modalSize.width), alignment: .topLeading)
                }
            }

            if let issue = covalentError ?? (covalentEnabled ? (viewModel.constraintIssue ?? viewModel.docking.drusML1SetupIssue) : site.launchIssue) {
                HStack(spacing: DS.Space.s) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(DS.Color.warning)
                    Text(issue)
                        .font(DS.Font.secondary)
                    Spacer()
                }
                .padding(.horizontal, DS.Space.xl)
                .padding(.vertical, DS.Space.s)
                .background(DS.Color.warning.opacity(0.12))
            }

            DSSheetFooter {
                footerBar
                DSDoneButton(action: closePanel)
            }
        }
        .sheet(isPresented: $reviewing) {
            PreDockSheet(onStarted: closePanel).environment(viewModel)
        }
        .onAppear {
            if selectedCovalentTargetKey.isEmpty, let first = nucleophileChoices.first {
                selectedCovalentTargetKey = first.id
            }
        }
    }

    // MARK: - Readiness Strip

    private var readinessStrip: some View {
        HStack(spacing: DS.Space.m) {
            readinessPill(
                title: "Receptor",
                value: viewModel.molecules.protein.map { "\($0.name) (\($0.atomCount) at)" } ?? "Not loaded",
                ready: viewModel.molecules.protein != nil,
                color: DS.Color.protein
            )
            readinessPill(
                title: "Site",
                value: siteSummaryText,
                ready: site.hasGrid,
                color: DS.Color.pocket,
                actionTitle: viewModel.molecules.protein == nil ? nil : "Site…",
                action: { site.goTo(.bindingSite) }
            )
            readinessPill(
                title: "Ligand",
                value: viewModel.molecules.ligand.map {
                    let confs = viewModel.workspace.ligandConformers.count
                    return confs > 1 ? "\($0.name) (\(confs) confs)" : $0.name
                } ?? "Not selected",
                ready: viewModel.molecules.ligand != nil,
                color: DS.Color.ligand
            )
        }
    }

    private var siteSummaryText: String {
        if let pocket = viewModel.docking.selectedPocket {
            let s = pocket.size * 2
            return "\(pocket.displayName) · \(Int(s.x))×\(Int(s.y))×\(Int(s.z)) Å"
        }
        if site.hasGrid {
            let s = viewModel.docking.gridHalfSize * 2
            return "Box \(Int(s.x))×\(Int(s.y))×\(Int(s.z)) Å"
        }
        return "Select a site"
    }

    private func readinessPill(
        title: String,
        value: String,
        ready: Bool,
        color: Color,
        actionTitle: String? = nil,
        action: (() -> Void)? = nil
    ) -> some View {
        HStack(spacing: DS.Space.s) {
            Image(systemName: ready ? "checkmark.circle.fill" : "exclamationmark.circle")
                .foregroundStyle(ready ? DS.Color.success : DS.Color.warning)
                .font(.system(size: 13))
            VStack(alignment: .leading, spacing: 1) {
                Text(title.uppercased())
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(color)
                Text(value)
                    .font(DS.Font.secondary.weight(.medium))
                    .lineLimit(1)
            }
            Spacer(minLength: 4)
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
            }
        }
        .padding(.horizontal, DS.Space.m)
        .padding(.vertical, DS.Space.s)
        .frame(minWidth: 0, maxWidth: .infinity)
        .background(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .fill(DS.Color.controlFill.opacity(0.6))
        )
        .overlay(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .strokeBorder(DS.Color.hairline, lineWidth: 0.75)
        )
    }

    // MARK: - Left Column: 3-Stage Studio Pipeline

    private func placementStageCard() -> some View {
        @Bindable var vm = viewModel
        return stageCard(step: "1", title: "Placement & Search", icon: "triangle") {
            labeledRow("Placement") {
                Picker("Placement", selection: $vm.docking.dockingConfig.placementMethod) {
                    ForEach(PlacementMethod.allCases, id: \.self) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }

            labeledRow("Search Engine") {
                Picker("Engine", selection: Binding(
                    get: { viewModel.docking.searchMethod },
                    set: {
                        viewModel.docking.searchMethod = $0
                        viewModel.docking.dockingConfig.searchMethod = $0
                    }
                )) {
                    ForEach(SearchMethod.allCases, id: \.self) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .labelsHidden()
            }

            labeledRow("Budget Preset") {
                // "Custom" only exists while the budget matches no preset, so one segment is always selected.
                let active = DockingPreset.allCases.first { $0.isActive(in: viewModel.docking.dockingConfig) }
                Picker("Budget Preset", selection: Binding(
                    get: { active },
                    set: { $0?.apply(to: &viewModel.docking.dockingConfig) }
                )) {
                    ForEach(DockingPreset.allCases, id: \.self) { preset in
                        Text(preset.rawValue).tag(Optional(preset))
                    }
                    if active == nil {
                        Text("Custom").tag(DockingPreset?.none)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .help(DockingPreset.allCases.map { "\($0.rawValue): \($0.help)" }.joined(separator: "\n"))
            }

            labeledRow("Torsion Policy") {
                Picker("Torsions", selection: Binding(
                    get: { viewModel.docking.dockingConfig.torsionSearchPreset },
                    set: { viewModel.docking.dockingConfig.applyTorsionSearchPreset($0) }
                )) {
                    ForEach(TorsionSearchPreset.allCases, id: \.self) { p in
                        Text(p.rawValue).tag(p)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }

            HStack(spacing: DS.Space.m) {
                compactMetric("Pop", "\(viewModel.docking.dockingConfig.populationSize)")
                compactMetric("Gens", "\(viewModel.docking.dockingConfig.generationsPerRun)")
                compactMetric("Runs", "\(viewModel.docking.dockingConfig.numRuns)")
                compactMetric("Grid", String(format: "%.3f Å", viewModel.docking.dockingConfig.gridSpacing))
            }
            .padding(.top, 2)
        }
    }

    private func scoringStageCard() -> some View {
        @Bindable var vm = viewModel
        return stageCard(step: "2", title: "Scoring & Rescoring", icon: "chart.bar") {
            labeledRow("Scoring Function") {
                Picker("Scoring", selection: $vm.docking.scoringMethod) {
                    ForEach(ScoringMethod.allCases, id: \.self) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }

            labeledRow("Explicit Rerank") {
                Stepper(
                    "\(viewModel.docking.dockingConfig.explicitRerankTopClusters) top clusters",
                    value: $vm.docking.dockingConfig.explicitRerankTopClusters,
                    in: 0...32
                )
                .font(DS.Font.secondary)
            }

            Toggle("MMFF94 Ligand Strain Penalty (> \(Int(viewModel.docking.dockingConfig.strainPenaltyThreshold)) kcal/mol)", isOn: $vm.docking.dockingConfig.strainPenaltyEnabled)
                .font(DS.Font.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func refinementStageCard() -> some View {
        @Bindable var vm = viewModel
        return stageCard(step: "3", title: "Post-Docking Refinement", icon: "sparkles") {
            labeledRow("Pocket Relax") {
                Picker("Pocket", selection: $vm.docking.dockingConfig.pocketRefinement) {
                    ForEach(PocketRefinement.allCases, id: \.self) { p in
                        Text(p.title).tag(p)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }

            Toggle("Joint Metal Complex FF + OBC-II GBSA (GBVI/WSA)", isOn: $vm.docking.dockingConfig.complexRefinementEnabled)
                .font(DS.Font.secondary.weight(.medium))
                .fixedSize(horizontal: false, vertical: true)

            if viewModel.docking.dockingConfig.complexRefinementEnabled {
                HStack(spacing: DS.Space.m) {
                    Picker("Mode", selection: $vm.docking.dockingConfig.complexRefinement.mode) {
                        ForEach(ComplexRefinementMode.allCases, id: \.self) { m in
                            Text(m.rawValue).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()

                    Toggle("GBSA", isOn: $vm.docking.dockingConfig.complexRefinement.useGBSA)
                        .font(DS.Font.secondary)
                    Toggle("Rerank", isOn: $vm.docking.dockingConfig.complexRefinement.rerankByGBWSA)
                        .font(DS.Font.secondary)
                }
            }

            Toggle("GFN2-xTB Semi-Empirical Refinement", isOn: $vm.docking.dockingConfig.gfn2Refinement.enabled)
                .font(DS.Font.secondary)
        }
    }

    // MARK: - Right Column: Specialized Studio Modules

    private func ensembleModuleCard() -> some View {
        @Bindable var vm = viewModel
        return moduleCard(
            title: "Multi-Conformer / Ensemble",
            icon: "square.stack.3d.up",
            badge: viewModel.docking.dockingConfig.ensemble.enabled ? "ON" : nil
        ) {
            Toggle("Dock qualifying forms × conformers (Boltzmann weighted)", isOn: $vm.docking.dockingConfig.ensemble.enabled)
                .font(DS.Font.secondary)
            if viewModel.docking.dockingConfig.ensemble.enabled {
                HStack {
                    Stepper(
                        "Max \(viewModel.docking.dockingConfig.ensemble.maxConformersPerForm) confs/form",
                        value: $vm.docking.dockingConfig.ensemble.maxConformersPerForm,
                        in: 1...20
                    )
                    .font(DS.Font.secondary)
                    Spacer()
                    Toggle("RT·ln(p)", isOn: $vm.docking.dockingConfig.ensemble.populationWeighting)
                        .font(DS.Font.secondary)
                }
            }
        }
    }

    private func watersModuleCard() -> some View {
        @Bindable var vm = viewModel
        return moduleCard(
            title: "Pocket Waters",
            icon: "drop",
            badge: viewModel.docking.dockingConfig.waterDockingMode == .displaceable ? "DISPLACE" : nil
        ) {
            Picker("Waters", selection: $vm.docking.dockingConfig.waterDockingMode) {
                ForEach(WaterDockingMode.allCases, id: \.self) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            Text(viewModel.docking.dockingConfig.waterDockingMode.help)
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func templateModuleCard() -> some View {
        @Bindable var vm = viewModel
        return moduleCard(
            title: "Template / Core Tether",
            icon: "link",
            badge: viewModel.docking.templateConfig.isActive ? viewModel.docking.templateConfig.mode.rawValue.uppercased() : nil
        ) {
            Picker("Template Mode", selection: $vm.docking.templateConfig.mode) {
                ForEach(TemplateDockingMode.allCases, id: \.self) { m in
                    Text(m.rawValue).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if viewModel.docking.templateConfig.templateAtoms.isEmpty {
                HStack {
                    Text("No 3D reference template set.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if let lig = viewModel.molecules.ligand {
                        Button("Use Active Ligand") {
                            viewModel.docking.templateConfig.templateAtoms = lig.atoms
                            viewModel.docking.templateConfig.templateBonds = lig.bonds
                            viewModel.docking.templateConfig.templateName = lig.name
                            if viewModel.docking.templateConfig.mode == .off {
                                viewModel.docking.templateConfig.mode = .tethered
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                }
            } else {
                HStack {
                    Text("Template: \(viewModel.docking.templateConfig.templateName) (\(viewModel.docking.templateConfig.templateAtoms.count) at)")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Clear") { viewModel.docking.templateConfig.clear() }
                        .buttonStyle(.link)
                        .font(DS.Font.caption)
                }
            }
        }
    }

    private func covalentModuleCard() -> some View {
        moduleCard(
            title: "Covalent Docking",
            icon: "bolt.horizontal.circle",
            badge: covalentEnabled ? "WARHEAD" : nil
        ) {
            Toggle("Enable covalent warhead adduct docking (16 reactions)", isOn: $covalentEnabled)
                .font(DS.Font.secondary)

            if covalentEnabled {
                labeledRow("Warhead") {
                    Picker("Warhead", selection: $selectedWarheadID) {
                        ForEach(CovalentReactionLibrary.all) { rxn in
                            Text(rxn.name).tag(rxn.id)
                        }
                    }
                    .labelsHidden()
                }
                labeledRow("Target Residue") {
                    if nucleophileChoices.isEmpty {
                        Text("Load a protein with Cys/Ser/Lys/Thr/Tyr")
                            .font(DS.Font.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        Picker("Residue", selection: $selectedCovalentTargetKey) {
                            ForEach(nucleophileChoices) { choice in
                                Text(choice.id).tag(choice.id)
                            }
                        }
                        .labelsHidden()
                    }
                }
            }
        }
    }

    private func constraintsSummaryCard() -> some View {
        let activePharm = viewModel.docking.pharmacophoreConstraints.filter(\.isEnabled)
        return moduleCard(
            title: "Pharmacophore & Restraints",
            icon: "circle.hexagongrid.circle",
            badge: activePharm.isEmpty ? nil : "\(activePharm.count) ACTIVE"
        ) {
            VStack(alignment: .leading, spacing: DS.Space.s) {
                HStack(spacing: DS.Space.s) {
                    Button {
                        if let onOpenPharmacophore {
                            onOpenPharmacophore()
                        } else {
                            showPharmacophoreModal = true
                        }
                    } label: {
                        Label("Design Scaffold & Pharmacophore…", systemImage: "pencil.and.outline")
                            .font(DS.Font.secondary.weight(.semibold))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    if !activePharm.isEmpty {
                        Spacer()
                        Button("Clear") {
                            viewModel.docking.pharmacophoreConstraints.removeAll()
                            viewModel.pushToRenderer()
                        }
                        .buttonStyle(.link)
                        .font(DS.Font.caption)
                        .foregroundStyle(DS.Color.danger)
                    }
                }

                if activePharm.isEmpty {
                    Text("Draw a 2D scaffold and paint preferred interactions (H-Bond, π-Stacking, Hydrophobic, Ionic) or constrain 3D pocket residues.")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    HStack(spacing: 6) {
                        ForEach(activePharm.prefix(4)) { c in
                            HStack(spacing: 3) {
                                Image(systemName: c.interactionType.icon)
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(c.interactionType.dsColor)
                                Text(c.targetLabel)
                                    .font(.system(size: 10, weight: .medium))
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(c.interactionType.dsColor.opacity(0.12)))
                        }
                        if activePharm.count > 4 {
                            Text("+\(activePharm.count - 4)")
                                .font(DS.Font.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .sheet(isPresented: $showPharmacophoreModal) {
            StudioPharmacophoreModal(onClose: { showPharmacophoreModal = false })
                .environment(viewModel)
                .frame(minWidth: 1060, idealWidth: 1180, minHeight: 680, idealHeight: 740)
        }
    }

    /// What the Batch & Flexible Docking panel currently holds, with the way into it.
    private func batchFlexSummaryCard() -> some View {
        let flexCount = viewModel.docking.flexibleResidueConfig.flexibleResidueIndices.count
        let receptorCount = max(1, viewModel.docking.receptorEnsemble.count)
        return moduleCard(title: "Flexibility, Ensemble & Batch", icon: "slider.horizontal.3", badge: nil) {
            HStack(spacing: DS.Space.s) {
                compactMetric("Flex Res.", "\(flexCount)")
                compactMetric("Receptors", "\(receptorCount)")
                compactMetric("Batch", "\(viewModel.docking.batchQueue.count)")
                Button("Configure…", action: onOpenBatchFlex)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .fixedSize()
            }
        }
    }

    // MARK: - Footer

    private var footerBar: some View {
        HStack(spacing: DS.Space.m) {
            Label("Apple Silicon Metal GPU", systemImage: "cpu.fill")
                .font(DS.Font.caption.weight(.medium))
                .foregroundStyle(.secondary)

            Spacer()

            if viewModel.docking.isBatchDocking {
                Button("Stop Batch", role: .destructive) { viewModel.cancelBatchDocking() }
            } else if viewModel.docking.isDocking {
                Button(role: .destructive) {
                    viewModel.stopDocking()
                } label: {
                    Label("Stop Docking", systemImage: "stop.fill")
                        .font(DS.Font.secondary.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
            } else if covalentEnabled {
                Button {
                    launchCovalentDocking()
                } label: {
                    if isRunningCovalent {
                        HStack(spacing: DS.Space.s) {
                            ProgressView().controlSize(.small)
                            Text("Running Covalent…")
                                .font(DS.Font.secondary.weight(.semibold))
                        }
                    } else {
                        Label("Run Covalent Dock", systemImage: "bolt.fill")
                            .font(DS.Font.secondary.weight(.semibold))
                    }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
                .disabled(!canRunCovalent || nucleophileChoices.isEmpty)
            } else {
                Button(action: requestLaunch) {
                    Label(site.runTitle + (confirmBeforeDocking ? "…" : ""), systemImage: "play.fill")
                        .font(DS.Font.secondary.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
                .keyboardShortcut(.defaultAction)
                .disabled(site.launchIssue != nil || isRunningCovalent)
                .accessibilityIdentifier(AccessibilityID.dockStartButton)
            }
        }
    }

    // MARK: - Advanced & All Parameters Tab

    private var advancedParametersGrid: some View {
        @Bindable var vm = viewModel
        return HStack(alignment: .top, spacing: DS.Space.xl) {
            // Left: Search Engine, Local Search, Parallel Tempering & Fragment Docking
            VStack(alignment: .leading, spacing: DS.Space.l) {
                moduleCard(title: "Search Budget & Grid", icon: "slider.horizontal.3", badge: nil) {
                    Toggle("Automatic search budget", isOn: $vm.docking.dockingConfig.autoMode)
                    Group {
                    Stepper("Population Size: \(viewModel.docking.dockingConfig.populationSize)", value: $vm.docking.dockingConfig.populationSize, in: 20...1000, step: 20)
                    Stepper("Generations / Run: \(viewModel.docking.dockingConfig.generationsPerRun)", value: $vm.docking.dockingConfig.generationsPerRun, in: 10...1000, step: 10)
                    Stepper("Independent Runs: \(viewModel.docking.dockingConfig.numRuns)", value: $vm.docking.dockingConfig.numRuns, in: 1...20)
                    HStack {
                        Text("Grid Spacing")
                        Spacer()
                        Slider(value: $vm.docking.dockingConfig.gridSpacing, in: 0.25...0.75, step: 0.025)
                            .frame(width: 150)
                        Text(String(format: "%.3f Å", viewModel.docking.dockingConfig.gridSpacing))
                            .font(DS.Font.monoSmall)
                            .frame(width: 54, alignment: .trailing)
                    }
                    }
                    .disabled(vm.docking.dockingConfig.autoMode)
                    Toggle("Enable Ligand Torsion Flexibility", isOn: $vm.docking.dockingConfig.enableFlexibility)
                    Toggle("Analytical GPU Gradients", isOn: $vm.docking.dockingConfig.useAnalyticalGradients)
                }
                .font(DS.Font.secondary)

                moduleCard(title: "Local Search & Explicit Rerank", icon: "magnifyingglass", badge: nil) {
                    Stepper("Local Search Steps: \(viewModel.docking.dockingConfig.localSearchSteps)", value: $vm.docking.dockingConfig.localSearchSteps, in: 0...100, step: 5)
                    Stepper("Local Search Freq: every \(viewModel.docking.dockingConfig.localSearchFrequency) gen", value: $vm.docking.dockingConfig.localSearchFrequency, in: 1...10)
                    Stepper("Rerank Top Clusters: \(viewModel.docking.dockingConfig.explicitRerankTopClusters)", value: $vm.docking.dockingConfig.explicitRerankTopClusters, in: 0...32)
                    Stepper("Rerank Variants / Cluster: \(viewModel.docking.dockingConfig.explicitRerankVariantsPerCluster)", value: $vm.docking.dockingConfig.explicitRerankVariantsPerCluster, in: 1...12)
                    Stepper("Rerank LS Steps: \(viewModel.docking.dockingConfig.explicitRerankLocalSearchSteps)", value: $vm.docking.dockingConfig.explicitRerankLocalSearchSteps, in: 0...80, step: 5)
                }
                .font(DS.Font.secondary)

                moduleCard(title: "Parallel Tempering (REMC)", icon: "flame", badge: nil) {
                    Stepper("Replicas: \(viewModel.docking.dockingConfig.replicaExchange.numReplicas)", value: $vm.docking.dockingConfig.replicaExchange.numReplicas, in: 2...16)
                    Stepper("Steps / Replica: \(viewModel.docking.dockingConfig.replicaExchange.stepsPerReplica)", value: $vm.docking.dockingConfig.replicaExchange.stepsPerReplica, in: 100...4000, step: 100)
                    Stepper("Swap Interval: \(viewModel.docking.dockingConfig.replicaExchange.swapInterval)", value: $vm.docking.dockingConfig.replicaExchange.swapInterval, in: 1...25)
                }
                .font(DS.Font.secondary)
            }
            .frame(minWidth: 0, maxWidth: .infinity)

            // Right: Complex GBSA, GFN2-xTB, Template Restraints & Fragment Docking
            VStack(alignment: .leading, spacing: DS.Space.l) {
                moduleCard(title: "Joint Complex FF + OBC-II GBSA", icon: "sparkles", badge: nil) {
                    Stepper("Top Poses to Refine: \(viewModel.docking.dockingConfig.complexRefinement.topPoses)", value: $vm.docking.dockingConfig.complexRefinement.topPoses, in: 1...30)
                    Stepper("Max L-BFGS Iterations: \(viewModel.docking.dockingConfig.complexRefinement.maxIterations)", value: $vm.docking.dockingConfig.complexRefinement.maxIterations, in: 20...400, step: 10)
                    HStack {
                        Text("Sidechain Tether K")
                        Spacer()
                        Slider(value: $vm.docking.dockingConfig.complexRefinement.sidechainTetherK, in: 0...25, step: 0.5)
                            .frame(width: 140)
                        Text(String(format: "%.1f", viewModel.docking.dockingConfig.complexRefinement.sidechainTetherK))
                            .font(DS.Font.monoSmall)
                            .frame(width: 40, alignment: .trailing)
                    }
                    HStack {
                        Text("Backbone Tether K")
                        Spacer()
                        Slider(value: $vm.docking.dockingConfig.complexRefinement.backboneTetherK, in: 1...50, step: 1)
                            .frame(width: 140)
                        Text(String(format: "%.0f", viewModel.docking.dockingConfig.complexRefinement.backboneTetherK))
                            .font(DS.Font.monoSmall)
                            .frame(width: 40, alignment: .trailing)
                    }
                    HStack {
                        Text("Pocket Mobile Cutoff")
                        Spacer()
                        Slider(value: $vm.docking.dockingConfig.complexRefinement.pocketCutoff, in: 5...12, step: 0.5)
                            .frame(width: 140)
                        Text(String(format: "%.1f Å", viewModel.docking.dockingConfig.complexRefinement.pocketCutoff))
                            .font(DS.Font.monoSmall)
                            .frame(width: 44, alignment: .trailing)
                    }
                }
                .font(DS.Font.secondary)

                moduleCard(title: "Template Tether & Strain", icon: "link", badge: nil) {
                    HStack {
                        Text("Tether Force K")
                        Spacer()
                        Slider(value: $vm.docking.templateConfig.tetherForceConstant, in: 1...50, step: 1)
                            .frame(width: 140)
                        Text(String(format: "%.0f", viewModel.docking.templateConfig.tetherForceConstant))
                            .font(DS.Font.monoSmall)
                            .frame(width: 40, alignment: .trailing)
                    }
                    HStack {
                        Text("Flat-Bottom Radius")
                        Spacer()
                        Slider(value: $vm.docking.templateConfig.flatBottomRadius, in: 0.0...2.0, step: 0.1)
                            .frame(width: 140)
                        Text(String(format: "%.1f Å", viewModel.docking.templateConfig.flatBottomRadius))
                            .font(DS.Font.monoSmall)
                            .frame(width: 44, alignment: .trailing)
                    }
                    HStack {
                        Text("Strain Threshold")
                        Spacer()
                        Slider(value: $vm.docking.dockingConfig.strainPenaltyThreshold, in: 2...20, step: 1)
                            .frame(width: 140)
                        Text(String(format: "%.0f kcal", viewModel.docking.dockingConfig.strainPenaltyThreshold))
                            .font(DS.Font.monoSmall)
                            .frame(width: 48, alignment: .trailing)
                    }
                }
                .font(DS.Font.secondary)

                moduleCard(title: "Fragment-Based Docking & Charges", icon: "puzzlepiece", badge: nil) {
                    Stepper("Beam Width: \(viewModel.docking.dockingConfig.fragment.beamWidth)", value: $vm.docking.dockingConfig.fragment.beamWidth, in: 8...128, step: 8)
                    Stepper("Anchor Samples: \(viewModel.docking.dockingConfig.fragment.anchorSamplingCount)", value: $vm.docking.dockingConfig.fragment.anchorSamplingCount, in: 64...1024, step: 64)
                    HStack {
                        Text("Receptor Charges")
                        Spacer()
                        Picker("Charges", selection: $vm.docking.chargeMethod) {
                            ForEach(ChargeMethod.allCases, id: \.self) { m in
                                Text(m.rawValue).tag(m)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 150)
                    }
                }
                .font(DS.Font.secondary)
            }
            .frame(minWidth: 0, maxWidth: .infinity)
        }
    }

    private func launchCovalentDocking() {
        guard let target = nucleophileChoices.first(where: { $0.id == selectedCovalentTargetKey }) ?? nucleophileChoices.first else {
            return
        }
        covalentError = nil
        isRunningCovalent = true
        Task {
            do {
                _ = try await viewModel.runCovalentDocking(
                    chainID: target.chainID,
                    residueSeq: target.residueSeq,
                    reactionID: selectedWarheadID,
                    refineComplex: viewModel.docking.dockingConfig.complexRefinementEnabled
                )
                isRunningCovalent = false
                closePanel()
            } catch {
                covalentError = error.localizedDescription
                isRunningCovalent = false
            }
        }
    }

    // MARK: - Card Primitives

    private func stageCard<Content: View>(
        step: String,
        title: String,
        icon: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(spacing: DS.Space.s) {
                Text(step)
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(DS.Color.accent)
                    .frame(width: 18, height: 18)
                    .background(Circle().fill(DS.Color.accentSoft))
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(DS.Color.accent)
                Text(title)
                    .font(DS.Font.sectionTitle)
                Spacer()
            }
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(DS.Space.m)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).fill(DS.Color.cardFill))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).strokeBorder(DS.Color.hairline, lineWidth: 0.75))
    }

    private func moduleCard<Content: View>(
        title: String,
        icon: String,
        badge: String?,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(spacing: DS.Space.s) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(title)
                    .font(DS.Font.label.weight(.semibold))
                Spacer()
                if let badge {
                    Text(badge)
                        .font(.system(size: 9, weight: .bold))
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

    private func labeledRow<Content: View>(_ label: String, @ViewBuilder content: () -> Content) -> some View {
        HStack(spacing: DS.Space.m) {
            Text(label)
                .font(DS.Font.secondary)
                .foregroundStyle(.secondary)
                .frame(width: DS.Size.labelColumn, alignment: .leading)
                .fixedSize(horizontal: true, vertical: false)
            content()
                .controlSize(.small)
                .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
        }
    }

    private func compactMetric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 9.5))
                .foregroundStyle(.secondary)
            Text(value)
                .font(DS.Font.monoSmall.weight(.semibold))
        }
        .padding(.horizontal, DS.Space.s)
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous).fill(DS.Color.controlFill))
    }
}
