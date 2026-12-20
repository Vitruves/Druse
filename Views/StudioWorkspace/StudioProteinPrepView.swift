// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Wide, 2-column Protein Preparation modal for Druse Studio.
/// Exposes every cleanup, repair, protonation, pKa and partial-charge control side by side
/// without forcing long narrow vertical scrolling.
struct StudioProteinPrepView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.activeStudioPanel) private var panel

    var onGoToSearch: (() -> Void)? = nil

    private var phText: String { String(format: "%.1f", viewModel.molecules.protonationPH) }

    private var chargesDisabled: Bool {
        if viewModel.docking.chargeMethod == .gasteiger {
            return viewModel.molecules.rawPDBContent == nil
        }
        return viewModel.molecules.protein == nil
    }

    var body: some View {
        VStack(spacing: 0) {
            if let prot = viewModel.molecules.protein {
                GeometryReader { geo in
                    ScrollView([.horizontal, .vertical]) {
                        HStack(alignment: .top, spacing: DS.Space.l) {
                            // Left Column: Receptor Overview + Cleanup + Structure Repair
                            VStack(alignment: .leading, spacing: DS.Space.m) {
                                proteinOverviewCard(prot)
                                if let report = viewModel.molecules.preparationReport, hasIssues(report) {
                                    issuesCard(report)
                                }
                                cleanupCard
                                repairCard
                                if !viewModel.preparationLog.isEmpty {
                                    prepCard(title: "Preparation history", icon: "clock") {
                                        ForEach(Array(viewModel.preparationLog.enumerated()), id: \.offset) { _, step in
                                            Text(step.step).font(.headline)
                                            Text(step.detail).textSelection(.enabled)
                                        }
                                    }
                                }
                            }
                            .frame(minWidth: 0, maxWidth: .infinity)

                            // Right Column: Protonation + Live pKa Table + Charges
                            VStack(alignment: .leading, spacing: DS.Space.m) {
                                protonationCard
                                pkaReferenceCard
                                chargesCard
                                if !viewModel.protonationStates.isEmpty {
                                    DisclosureGroup("Calculated states (\(viewModel.protonationStates.count))") {
                                        LazyVStack(alignment: .leading) {
                                            ForEach(Array(viewModel.protonationStates.enumerated()), id: \.offset) { _, state in
                                                Text("\(state.chainID) · \(state.residueName)\(state.residueSeq)\(state.insertionCode) · \(state.state.rawValue) · pKa \(state.shiftedPKa, specifier: "%.2f")")
                                                    .font(DS.Font.secondary.monospacedDigit())
                                            }
                                        }
                                    }
                                }
                            }
                            .frame(minWidth: 0, maxWidth: .infinity)
                        }
                        .padding(DS.Space.l)
                        .frame(width: max(geo.size.width, StudioToolModal.quickPrep.modalSize.width), alignment: .topLeading)
                    }
                }
            } else {
                DSEmptyState(
                    "No Protein Loaded",
                    systemImage: "wrench.and.screwdriver",
                    description: "Load or fetch a protein structure first, then return here to clean, repair, protonate and assign charges."
                ) {
                    Button("Fetch / Import Protein…") {
                        if let onGoToSearch {
                            onGoToSearch()
                        } else {
                            SidebarTab.search.request(in: viewModel)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            DSSheetFooter {
                if viewModel.molecules.protein != nil { footerBar }
                if let panel { DSDoneButton { panel.wrappedValue = nil } }
            }
        }
    }

    // MARK: - Left Column Cards

    private func proteinOverviewCard(_ prot: Molecule) -> some View {
        let atoms = prot.atoms
        let hydrogens = atoms.reduce(into: 0) { if $1.element == .H { $0 += 1 } }
        let netCharge = atoms.reduce(Float(0)) { $0 + $1.charge }
        let chargedAtoms = atoms.reduce(into: 0) { if $1.charge != 0 { $0 += 1 } }
        let waterCount = viewModel.molecules.preparationReport?.waterCount
            ?? prot.residues.filter(\.isWater).count

        return prepCard(
            title: "Receptor · \(prot.name)",
            icon: "cube",
            badge: viewModel.molecules.proteinPrepared ? ("Prepared", DS.Color.success) : ("Raw", DS.Color.warning)
        ) {
            LazyVGrid(columns: [
                GridItem(.flexible(), spacing: DS.Space.s),
                GridItem(.flexible(), spacing: DS.Space.s),
                GridItem(.flexible(), spacing: DS.Space.s),
                GridItem(.flexible(), spacing: DS.Space.s)
            ], spacing: DS.Space.s) {
                metricBox("Chains", "\(prot.chains.count)")
                metricBox("Residues", "\(prot.residues.count)")
                metricBox("Hydrogens", "\(hydrogens)")
                metricBox("Waters", "\(waterCount)")
            }

            if viewModel.molecules.proteinPrepared {
                HStack(spacing: DS.Space.m) {
                    Label(
                        chargedAtoms > 0
                            ? "Charges: \(chargedAtoms.formatted()) atoms · net \(String(format: "%+.1f", netCharge)) e"
                            : "No partial charges assigned",
                        systemImage: "checkmark.seal.fill"
                    )
                    .font(DS.Font.caption.weight(.medium))
                    .foregroundStyle(DS.Color.success)
                    Spacer()
                }
            }

            if let report = viewModel.molecules.preparationReport, !report.hetGroups.isEmpty {
                HStack(spacing: 6) {
                    Text("HETATM:")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 4) {
                            ForEach(Array(report.hetGroups.enumerated()), id: \.offset) { _, het in
                                Text(het.name)
                                    .font(DS.Font.monoSmall.weight(.semibold))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Capsule().fill(DS.Color.metal.opacity(0.16)))
                                    .foregroundStyle(DS.Color.metal)
                            }
                        }
                    }
                }
            }
        }
    }

    private func hasIssues(_ report: ProteinPreparation.PreparationReport) -> Bool {
        !report.missingResidues.isEmpty
            || !report.chainBreaks.isEmpty
            || !report.residueCompleteness.isEmpty
    }

    private func issuesCard(_ report: ProteinPreparation.PreparationReport) -> some View {
        let total = report.missingResidues.count + report.chainBreaks.count + report.residueCompleteness.count
        return prepCard(
            title: "Detected Structural Issues",
            icon: "exclamationmark.triangle",
            badge: ("\(total)", DS.Color.warning)
        ) {
            VStack(alignment: .leading, spacing: DS.Space.xs) {
                if !report.missingResidues.isEmpty {
                    Text("Missing gaps (\(report.missingResidues.count)): " + report.missingResidues.prefix(4).map { "Ch.\($0.chainID) \($0.gapStart)–\($0.gapEnd)" }.joined(separator: ", "))
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
                if !report.chainBreaks.isEmpty {
                    let uncapped = report.chainBreaks.filter { !$0.isCapped }.count
                    Text("Chain breaks: \(report.chainBreaks.count) total (\(uncapped) uncapped)")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
                if !report.residueCompleteness.isEmpty {
                    Text("Incomplete sidechains: \(report.residueCompleteness.count) residue(s)")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private var cleanupCard: some View {
        @Bindable var vm = viewModel
        return prepCard(title: "Structure Cleanup", icon: "paintbrush") {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.s), GridItem(.flexible(), spacing: DS.Space.s)], spacing: DS.Space.s) {
                actionButton("Remove All Waters", icon: "drop.triangle") {
                    viewModel.removeWaters()
                }
                actionButton("Keep Pocket Waters", icon: "drop.circle", disabled: viewModel.docking.selectedPocket == nil) {
                    viewModel.keepPocketWaters()
                }
                actionButton("Remove Non-Standard", icon: "trash.slash") {
                    viewModel.removeNonStandardResidues()
                }
                actionButton("Remove Alt. Confs", icon: "square.on.square.dashed") {
                    viewModel.removeAltConfs()
                }
            }

            if !viewModel.molecules.keptWaterKeys.isEmpty {
                HStack(spacing: DS.Space.s) {
                    Image(systemName: "drop.fill").foregroundStyle(DS.Color.water)
                    Text("\(viewModel.molecules.keptWaterKeys.count) bridging water(s) · Radius")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Slider(value: $vm.molecules.pocketWaterRadius, in: 2.0...10.0, step: 0.5)
                        .controlSize(.small)
                    Text(String(format: "%.1f Å", viewModel.molecules.pocketWaterRadius))
                        .font(DS.Font.monoSmall)
                        .frame(width: 38, alignment: .trailing)
                }
                .padding(DS.Space.s)
                .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.water.opacity(0.08)))
            }
        }
    }

    private var repairCard: some View {
        prepCard(title: "Structure Repair & Loops", icon: "bandage") {
            HStack(spacing: DS.Space.s) {
                actionButton("Fix Missing Loops", icon: "bandage") {
                    viewModel.detectAndFixMissingResidues()
                }
                actionButton("Analyze Missing", icon: "checklist") {
                    viewModel.analyzeMissingAtoms()
                }
                actionButton("Repair Atoms", icon: "wrench.and.screwdriver") {
                    viewModel.repairMissingAtoms()
                }
            }
        }
    }

    // MARK: - Right Column Cards

    private var protonationCard: some View {
        @Bindable var vm = viewModel
        return prepCard(title: "Hydrogens & Protonation", icon: "atom") {
            HStack(spacing: DS.Space.m) {
                Text("Target pH")
                    .font(DS.Font.secondary.weight(.medium))
                    .foregroundStyle(.secondary)
                Slider(
                    value: Binding(
                        get: { vm.molecules.protonationPH },
                        set: { vm.molecules.protonationPH = ($0 * 10).rounded() / 10 }
                    ),
                    in: 1.0...14.0
                )
                .controlSize(.small)
                Text(phText)
                    .font(DS.Font.mono.weight(.semibold))
                    .monospacedDigit()
                    .frame(width: 36, alignment: .trailing)
            }

            LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.s), GridItem(.flexible(), spacing: DS.Space.s)], spacing: DS.Space.s) {
                actionButton("Polar H (pH \(phText))", icon: "flask") {
                    viewModel.assignProtonation()
                }
                actionButton("Coupled Complex H", icon: "arrow.triangle.2.circlepath", disabled: viewModel.molecules.ligand == nil) {
                    Task { await viewModel.optimizeCoupledProtonation() }
                }
                actionButton("Add All Hydrogens", icon: "plus.circle") {
                    viewModel.addHydrogens()
                }
                actionButton("Remove All H", icon: "minus.circle", destructive: true, disabled: !viewModel.proteinHasHydrogens) {
                    viewModel.removeHydrogens()
                }
            }
        }
    }

    private var pkaReferenceCard: some View {
        prepCard(title: "Reference pKa · pH \(phText)", icon: "books.vertical") {
            LazyVGrid(columns: [
                GridItem(.flexible(), spacing: 6),
                GridItem(.flexible(), spacing: 6)
            ], spacing: 4) {
                pkaChip("ASP", 3.65, acidic: true)
                pkaChip("GLU", 4.25, acidic: true)
                pkaChip("HIS", 6.00, acidic: false)
                pkaChip("CYS", 8.18, acidic: true)
                pkaChip("TYR", 10.07, acidic: true)
                pkaChip("LYS", 10.53, acidic: false)
                pkaChip("ARG", 12.48, acidic: false)
            }
        }
    }

    private func pkaChip(_ name: String, _ pKa: Float, acidic: Bool) -> some View {
        let protonated = viewModel.molecules.protonationPH < pKa
        let state: String
        let color: Color
        if acidic {
            state = protonated ? "neutral" : "anion (−)"
            color = protonated ? .secondary : DS.Color.danger
        } else {
            state = protonated ? "cation (+)" : "neutral"
            color = protonated ? DS.Color.info : .secondary
        }
        return HStack(spacing: 4) {
            Text(name)
                .font(DS.Font.monoSmall.weight(.bold))
            Text(String(format: "%.1f", pKa))
                .font(DS.Font.monoSmall)
                .foregroundStyle(.tertiary)
            Spacer()
            Text(state)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(color)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(DS.Color.controlFill.opacity(0.65)))
    }

    private var chargesCard: some View {
        @Bindable var vm = viewModel
        return prepCard(title: "Partial Charges", icon: "bolt") {
            HStack(spacing: DS.Space.m) {
                Picker("Method", selection: $vm.docking.chargeMethod) {
                    ForEach(ChargeMethod.allCases, id: \.self) { method in
                        Text(method.rawValue).tag(method)
                    }
                }
                .labelsHidden()
                .controlSize(.small)

                Button {
                    viewModel.assignCharges()
                } label: {
                    Label("Assign \(viewModel.docking.chargeMethod.rawValue)", systemImage: viewModel.docking.chargeMethod.icon)
                        .font(DS.Font.secondary.weight(.medium))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize()
                .disabled(chargesDisabled)
            }
        }
    }

    // MARK: - Footer

    private var footerBar: some View {
        HStack(spacing: DS.Space.m) {
            if viewModel.molecules.isMinimizing {
                ProgressView().controlSize(.small)
                Text("Cleaning, repairing, protonating at pH \(phText) & assigning charges…")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            } else {
                Text("1-Click Pipeline: Alt. confs · non-standard · loops & caps · missing atoms · H at pH \(phText) · charges")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer()

            Button {
                viewModel.runEnergyMinimization()
            } label: {
                Label(
                    viewModel.molecules.isMinimizing ? "Preparing…"
                        : viewModel.molecules.proteinPrepared ? "Prepare Again" : "Prepare for Docking",
                    systemImage: "wand.and.stars"
                )
                .font(DS.Font.secondary.weight(.semibold))
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.regular)
            .fixedSize()
            .disabled(viewModel.molecules.isMinimizing)
        }
    }

    // MARK: - Reusable Chrome

    private func prepCard<Content: View>(
        title: String,
        icon: String,
        badge: (String, Color)? = nil,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(spacing: DS.Space.s) {
                Image(systemName: icon)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(DS.Color.accent)
                Text(title)
                    .font(DS.Font.sectionTitle)
                    .lineLimit(1)
                Spacer()
                if let badge {
                    Text(badge.0)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(badge.1)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(badge.1.opacity(0.14)))
                }
            }
            content()
        }
        .padding(DS.Space.m)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).fill(DS.Color.cardFill))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).strokeBorder(DS.Color.hairline, lineWidth: 0.75))
    }

    private func metricBox(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 9.5, weight: .medium))
                .foregroundStyle(.secondary)
            Text(value)
                .font(DS.Font.mono.weight(.semibold))
                .monospacedDigit()
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous).fill(DS.Color.controlFill))
    }

    private func actionButton(
        _ title: String,
        icon: String,
        destructive: Bool = false,
        disabled: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(role: destructive ? .destructive : nil, action: action) {
            HStack(spacing: 5) {
                Image(systemName: icon)
                    .font(.system(size: 11))
                Text(title)
                    .font(DS.Font.secondary.weight(.medium))
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 3)
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .disabled(disabled)
    }
}
