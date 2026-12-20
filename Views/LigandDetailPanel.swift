// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import AppKit

// MARK: - LigandDatabaseWindow Inspector (single entry)
//
// Right-hand inspector pane of the Ligands Workbench. Dispatches between the
// multi-selection batch/comparison pane (LigandBatchPanel.swift), the single-entry
// detail pane below, and a compact empty state.

extension LigandDatabaseWindow {

    @ViewBuilder
    var inspectorPane: some View {
        if selectedIDs.count > 1 {
            batchActionPanel
        } else if let entry = inspectedEntry {
            // Stable identity per entry — only recreate when the user picks a
            // different ligand. Conformer/atom mutations within the same entry
            // must NOT tear down the embedded MetalView.
            entryDetailPane(entry)
                .id(entry.id)
        } else {
            DSCompactEmptyState(
                icon: "hexagon",
                title: "No Ligand Selected",
                message: "Select a compound to inspect its 2D/3D structure, drug-likeness gauges, pKa sites, and conformers."
            )
        }
    }

    // MARK: - Detail

    @ViewBuilder
    private func entryDetailPane(_ entry: LigandEntry) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                visualStage(entry)

                detailHeader(entry)

                LigandTagStripView(
                    entry: entry,
                    allTags: db.allTags,
                    onAdd: { tag in db.addTag(tag, to: [entry.id]) },
                    onRemove: { tag in db.removeTag(tag, from: [entry.id]) }
                )

                if let d = entry.descriptors {
                    drugLikenessSection(d)
                }

                let ensembleForms = ensembleSiblings(for: entry)
                if !entry.predictedPKaSites.isEmpty || ensembleForms.count > 1 {
                    pKaAndMicrospeciesSection(entry: entry, forms: ensembleForms)
                }

                if entry.ki != nil || entry.effectivePKi != nil || entry.ic50 != nil {
                    affinitySection(entry)
                }

                if !entry.userProperties.isEmpty {
                    userPropertiesSection(entry)
                }

                if let error = entry.preparationError {
                    PanelHint(text: error, icon: "xmark.octagon.fill", color: DS.Color.danger)
                }
            }
            .padding(DS.Space.l)
        }
        .scrollIndicators(.automatic)
        .scrollEdgeEffectStyle(.soft, for: .top)
        // Actions stay pinned and fully visible, like the step panels' footers.
        .safeAreaInset(edge: .bottom, spacing: 0) {
            VStack(spacing: 0) {
                Divider()
                detailActions(entry)
                    .padding(DS.Space.l)
            }
            .background(.bar)
        }
    }

    // MARK: - Synchronized [ 2D | 3D | Both ] Visual Stage

    @ViewBuilder
    private func visualStage(_ entry: LigandEntry) -> some View {
        let mode = visualStageMode
        let stageShape = RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)

        ZStack(alignment: .topTrailing) {
            Group {
                switch mode {
                case .twoD:
                    LigandDepictionView(smiles: entry.smiles)
                        .frame(height: 224)

                case .threeD:
                    LigandMini3DView(
                        entryID: entry.id,
                        atoms: entry.atoms,
                        bonds: entry.bonds,
                        conformers: inspectedConformers,
                        selectedConformerIndex: $selectedConformerIndex,
                        isPreparing: isProcessing,
                        onPrepare: entry.smiles.isEmpty ? nil : { prepareSingleEntry(entry) }
                    )
                    .frame(height: 236)
                    .clipShape(stageShape)
                    .overlay(stageShape.strokeBorder(DS.Color.hairline, lineWidth: 0.5))

                case .both:
                    VStack(spacing: DS.Space.xs) {
                        LigandDepictionView(smiles: entry.smiles)
                            .frame(height: 126)
                        LigandMini3DView(
                            entryID: entry.id,
                            atoms: entry.atoms,
                            bonds: entry.bonds,
                            conformers: inspectedConformers,
                            selectedConformerIndex: $selectedConformerIndex,
                            isPreparing: isProcessing,
                            onPrepare: entry.smiles.isEmpty ? nil : { prepareSingleEntry(entry) }
                        )
                        .frame(height: entry.atoms.isEmpty ? 104 : 168)
                        .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                .strokeBorder(DS.Color.hairline, lineWidth: 0.5)
                        )
                    }
                }
            }

            // Floating segmented pill overlaid cleanly in top-trailing corner
            visualStageModePill
                .padding(DS.Space.s)
        }
    }

    private var visualStageModePill: some View {
        HStack(spacing: 2) {
            ForEach(LigandVisualStageMode.allCases, id: \.self) { mode in
                let isSelected = visualStageMode == mode
                Button {
                    visualStageModeRaw = mode.rawValue
                } label: {
                    Text(mode.rawValue)
                        .font(DS.Font.caption.weight(isSelected ? .semibold : .medium))
                        .foregroundStyle(isSelected ? DS.Color.accent : .secondary)
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, 3)
                        .background(
                            Capsule()
                                .fill(isSelected ? DS.Color.accentSoft : Color.clear)
                        )
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(isSelected ? .isSelected : [])
            }
        }
        .padding(3)
        .dsFloatingCapsule()
    }

    // MARK: - Header

    @ViewBuilder
    private func detailHeader(_ entry: LigandEntry) -> some View {
        let isActive = viewModel.activeLigandEntryID == entry.id
        let isQueued = batchQueueIDs.contains(entry.id)
        let best = viewModel.bestDockingResultByLigand[entry.id]
        let method = viewModel.docking.ligandTableScoringMethod

        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(alignment: .firstTextBaseline, spacing: DS.Space.s) {
                Text(entry.name)
                    .font(DS.Font.stepTitle)
                    .lineLimit(2)
                    .textSelection(.enabled)
                Spacer(minLength: DS.Space.xs)
                if let best {
                    let score = best.energy
                    DSScoreBadge(energy: score, unit: method.unitLabel)
                }
            }

            FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                let status = LigandPrepStatus(entry)
                DSTag(status.label, tone: status.tone, systemImage: status.systemImage)
                    .help(status.help)
                if isActive {
                    DSTag("Active", tone: .ligand, systemImage: "scope")
                        .help("This compound is the active docking ligand")
                }
                if isQueued {
                    DSTag("Queued", tone: .accent, systemImage: "square.stack.3d.up")
                        .help("Queued for batch docking")
                }
                if entry.isEnumerated, let kind = entry.formKind {
                    DSTag(kind.label, tint: Self.formKindColor(kind))
                    if let pop = entry.populationWeight {
                        DSTag(TableFormat.percent(pop), tone: Self.populationTone(pop))
                            .help("Boltzmann population at the target pH")
                    }
                }
                if entry.conformerCount > 0 {
                    DSTag("\(entry.conformerCount) conf.", monospaced: true)
                }
            }

            if let parent = entry.parentName {
                Text("Form of \(parent)")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
            }

            HStack(alignment: .top, spacing: DS.Space.xs) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(entry.smiles)
                        .font(DS.Font.monoSmall)
                        .foregroundStyle(.secondary)
                        .lineLimit(3)
                        .truncationMode(.middle)
                        .textSelection(.enabled)
                    if let prep = entry.preparedSMILES, !prep.isEmpty, prep != entry.originalSMILES {
                        Text("Input: \(entry.originalSMILES)")
                            .font(DS.Font.caption)
                            .foregroundStyle(.tertiary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(entry.smiles, forType: .string)
                } label: {
                    Image(systemName: "doc.on.doc")
                        .font(DS.Font.secondary)
                }
                .buttonStyle(.borderless)
                .help("Copy SMILES")
                .accessibilityLabel("Copy SMILES")
            }
        }
    }

    // MARK: - Drug-Likeness & Physicochemical Range Gauges

    @ViewBuilder
    private func drugLikenessSection(_ d: LigandDescriptors) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack(spacing: DS.Space.xs) {
                PanelSubheader(title: "Drug-Likeness & Properties")
                Spacer()
                DSTag(d.lipinski ? "Ro5 Pass" : "Ro5 Fail",
                      tone: d.lipinski ? .success : .warning,
                      systemImage: d.lipinski ? "checkmark" : "exclamationmark.triangle")
                DSTag(d.veber ? "Veber" : "Veber Fail",
                      tone: d.veber ? .neutral : .warning)
            }

            DSMetricGrid(columns: 2) {
                PropertyRangeGauge(
                    title: "MW",
                    valueText: "\(TableFormat.mw(d.molecularWeight)) Da",
                    limitText: "≤ 500",
                    fraction: min(Double(d.molecularWeight) / 600.0, 1.0),
                    thresholdFraction: 500.0 / 600.0,
                    inRange: d.molecularWeight <= 500
                )
                PropertyRangeGauge(
                    title: "cLogP",
                    valueText: d.logPText,
                    limitText: "≤ 5.0",
                    fraction: min(max((Double(d.logP) + 1.0) / 7.5, 0.04), 1.0),
                    thresholdFraction: 6.0 / 7.5,
                    inRange: d.logP <= 5.0
                )
                PropertyRangeGauge(
                    title: "TPSA",
                    valueText: "\(TableFormat.tpsa(d.tpsa)) Å²",
                    limitText: "≤ 140",
                    fraction: min(Double(d.tpsa) / 180.0, 1.0),
                    thresholdFraction: 140.0 / 180.0,
                    inRange: d.tpsa <= 140
                )
                PropertyRangeGauge(
                    title: "HBD",
                    valueText: "\(d.hbd)",
                    limitText: "≤ 5",
                    fraction: min(Double(d.hbd) / 7.0, 1.0),
                    thresholdFraction: 5.0 / 7.0,
                    inRange: d.hbd <= 5
                )
                PropertyRangeGauge(
                    title: "HBA",
                    valueText: "\(d.hba)",
                    limitText: "≤ 10",
                    fraction: min(Double(d.hba) / 14.0, 1.0),
                    thresholdFraction: 10.0 / 14.0,
                    inRange: d.hba <= 10
                )
                PropertyRangeGauge(
                    title: "RotB",
                    valueText: "\(d.rotatableBonds)",
                    limitText: "≤ 10",
                    fraction: min(Double(d.rotatableBonds) / 14.0, 1.0),
                    thresholdFraction: 10.0 / 14.0,
                    inRange: d.rotatableBonds <= 10
                )
                PropertyRangeGauge(
                    title: "Fsp3",
                    valueText: String(format: "%.2f", d.fractionCSP3),
                    limitText: "≥ 0.25",
                    fraction: min(max(Double(d.fractionCSP3), 0.0), 1.0),
                    thresholdFraction: 0.25,
                    inRange: d.fractionCSP3 >= 0.25
                )
                // Compact structural summary cell balancing the 2-column grid
                VStack(alignment: .leading, spacing: DS.Space.xxs) {
                    Text("Topology")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    Text("\(d.heavyAtomCount) HA · \(d.rings) \(d.rings == 1 ? "ring" : "rings")")
                        .font(DS.Font.label.weight(.semibold))
                        .monospacedDigit()
                        .lineLimit(1)
                    Text("\(d.aromaticRings) aromatic")
                        .font(DS.Font.caption)
                        .monospacedDigit()
                        .foregroundStyle(.tertiary)
                }
                .padding(DS.Space.s)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous).fill(DS.Color.cardFill))
                .overlay(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous).strokeBorder(DS.Color.hairline, lineWidth: 0.5))
            }
        }
    }

    // MARK: - pKa & Microspecies Section

    /// Returns the enumerated ensemble siblings (sorted by Boltzmann weight descending)
    /// when `entry` is either an enumerated form or a parent with enumerated children.
    private func ensembleSiblings(for entry: LigandEntry) -> [LigandEntry] {
        guard let parentID = entry.isEnumerated ? entry.parentID : entry.id else { return [] }
        return db.entries
            .filter { $0.parentID == parentID && $0.populationWeight != nil }
            .sorted { ($0.populationWeight ?? 0) > ($1.populationWeight ?? 0) }
    }

    @ViewBuilder
    private func pKaAndMicrospeciesSection(entry: LigandEntry, forms: [LigandEntry]) -> some View {
        let ph = prep.settings.pH
        VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack {
                PanelSubheader(title: "pKa & Microspecies")
                Spacer()
                Text(String(format: "pH %.1f", ph))
                    .font(DS.Font.monoSmall)
                    .foregroundStyle(.tertiary)
            }

            if !entry.predictedPKaSites.isEmpty {
                FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                    ForEach(entry.predictedPKaSites.sorted { $0.pKa < $1.pKa }) { site in
                        let ionized = site.isAcid ? (ph > site.pKa) : (ph < site.pKa)
                        let tint = site.isAcid ? DS.Color.danger : DS.Color.info
                        let kindTag = site.isAcid ? "Acid" : "Base"
                        HStack(spacing: DS.Space.xs) {
                            Text(site.isAcid ? "A" : "B")
                                .font(.system(size: 9, weight: .bold, design: .monospaced))
                                .foregroundStyle(.white)
                                .frame(width: 14, height: 14)
                                .background(Circle().fill(tint))
                            Text(String(format: "pKa %.1f", site.pKa))
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .monospacedDigit()
                            if !site.label.isEmpty {
                                Text(site.label)
                                    .font(DS.Font.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                        }
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, 3)
                        .background(
                            RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous)
                                .fill(tint.opacity(ionized ? 0.14 : 0.07))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous)
                                .strokeBorder(tint.opacity(ionized ? 0.35 : 0.16), lineWidth: 0.5)
                        )
                        .help("\(kindTag) site (atom #\(site.atomIndex)): predicted pKa \(String(format: "%.2f", site.pKa)) — predominantly \(ionized ? "ionized" : "neutral") at pH \(String(format: "%.1f", ph))")
                    }
                }
            }

            if forms.count > 1 {
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    Text("Boltzmann Population (\(forms.count) forms)")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)

                    // Horizontal stacked population bar — click any segment to jump to that form
                    GeometryReader { geo in
                        let totalWeight = max(forms.reduce(0.0) { $0 + ($1.populationWeight ?? 0) }, 1e-6)
                        HStack(spacing: 1.5) {
                            ForEach(forms) { form in
                                let w = (form.populationWeight ?? 0) / totalWeight
                                let color = form.formKind.map(Self.formKindColor) ?? DS.Color.accent
                                let isCurrent = form.id == entry.id
                                Button {
                                    selectedIDs = [form.id]
                                } label: {
                                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                                        .fill(color.opacity(isCurrent ? 1.0 : 0.55))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                                .strokeBorder(isCurrent ? Color.primary.opacity(0.6) : Color.clear, lineWidth: 1)
                                        )
                                }
                                .buttonStyle(.plain)
                                .frame(width: max(8, (geo.size.width - CGFloat(forms.count - 1) * 1.5) * CGFloat(w)))
                                .help("\(form.name): \(TableFormat.percent(form.populationWeight ?? 0)) — click to inspect")
                            }
                        }
                    }
                    .frame(height: 14)

                    // Clickable compact sibling list
                    VStack(spacing: 2) {
                        ForEach(forms.prefix(6)) { form in
                            let isCurrent = form.id == entry.id
                            let color = form.formKind.map(Self.formKindColor) ?? DS.Color.accent
                            Button {
                                selectedIDs = [form.id]
                            } label: {
                                HStack(spacing: DS.Space.xs) {
                                    Circle().fill(color).frame(width: 7, height: 7)
                                    Text(form.name)
                                        .font(DS.Font.caption.weight(isCurrent ? .semibold : .regular))
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                    Spacer()
                                    if let dE = form.relativeEnergy {
                                        Text(dE < 0.01 ? "0.0" : String(format: "+%.1f", dE))
                                            .font(DS.Font.monoSmall)
                                            .foregroundStyle(.tertiary)
                                    }
                                    if let pop = form.populationWeight {
                                        Text(TableFormat.percent(pop))
                                            .font(DS.Font.monoSmall.weight(.medium))
                                            .monospacedDigit()
                                            .foregroundStyle(isCurrent ? DS.Color.accent : .secondary)
                                            .frame(width: 40, alignment: .trailing)
                                    }
                                }
                                .padding(.horizontal, DS.Space.xs)
                                .padding(.vertical, 3)
                                .background(
                                    RoundedRectangle(cornerRadius: DS.Radius.xs, style: .continuous)
                                        .fill(isCurrent ? DS.Color.accentSoft : Color.clear)
                                )
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .dsCard(padding: DS.Space.s)
            }
        }
    }

    // MARK: - Affinity & Imported Properties

    @ViewBuilder
    private func affinitySection(_ entry: LigandEntry) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Experimental Affinity")
            HStack(spacing: DS.Space.l) {
                if let pK = entry.effectivePKi {
                    DSScoreBadge(pK: pK)
                }
                if let ki = entry.ki {
                    LabeledContent("Ki", value: String(format: "%g nM", ki))
                }
                if let ic50 = entry.ic50 {
                    LabeledContent("IC50", value: String(format: "%g nM", ic50))
                }
            }
            .font(DS.Font.label)
            .monospacedDigit()
        }
    }

    @ViewBuilder
    private func userPropertiesSection(_ entry: LigandEntry) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Imported Properties")
            VStack(spacing: DS.Space.xs) {
                ForEach(entry.userProperties.keys.sorted(), id: \.self) { key in
                    LabeledContent {
                        Text(entry.userProperties[key] ?? "")
                            .font(DS.Font.monoSmall)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                    } label: {
                        Text(key)
                            .font(DS.Font.label)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
            }
        }
    }

    // MARK: - Pinned Actions Footer

    /// One primary action for the entry's state: Prepare while it has no prepared 3D
    /// structure, Use for Docking once it has one. Parents with enumerated forms
    /// point at their forms instead.
    @ViewBuilder
    private func detailActions(_ entry: LigandEntry) -> some View {
        let isParentWithForms = db.hasEnumeratedChildren(entry)
        let canDock = entry.hasPreparedStructure && !isParentWithForms
        let isActive = viewModel.activeLigandEntryID == entry.id
        VStack(spacing: DS.Space.s) {
            if canDock && isActive {
                Label("Active Docking Ligand", systemImage: "scope")
                    .font(DS.Font.label.weight(.medium))
                    .foregroundStyle(DS.Color.ligand)
                    .frame(maxWidth: .infinity, minHeight: DS.Size.primaryButtonHeight)
                    .background(
                        RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                            .fill(DS.Color.ligand.opacity(0.12))
                    )
            } else if canDock {
                Button {
                    useEntryForDocking(entry)
                } label: {
                    Label("Use for Docking", systemImage: "arrow.right.circle.fill")
                }
                .buttonStyle(.dsPrimary)
                .help("Make this the active docking ligand")
            } else if isParentWithForms {
                PanelHint(text: "Dock one of the enumerated forms of this compound.",
                          icon: "arrow.turn.down.right", color: .secondary)
            } else {
                Button {
                    prepareSingleEntry(entry)
                } label: {
                    Label(String(format: "Prepare (pH %.1f)", prep.settings.pH), systemImage: "wand.and.stars")
                }
                .buttonStyle(.dsPrimary)
                .disabled(entry.smiles.isEmpty || isProcessing)
                .help("Prepare the dominant form: add H → protonate at pH → minimize → charges → conformers")
            }

            HStack(spacing: DS.Space.s) {
                if canDock || isParentWithForms {
                    Button {
                        prepareSingleEntry(entry)
                    } label: {
                        Label("Re-prepare", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(.dsSecondary)
                    .disabled(entry.smiles.isEmpty || isProcessing)
                    .help("Prepare the dominant form again: add H → protonate at pH → minimize → charges → conformers")
                }

                Button {
                    editingEntryID = entry.id
                    showChemDrawer = true
                } label: {
                    Label("Edit Structure…", systemImage: "pencil.and.outline")
                }
                .buttonStyle(.dsSecondary)
                .disabled(entry.smiles.isEmpty)
                .help("Edit the structure in the drawing editor")
            }
        }
    }

    // MARK: - Palette helpers (shared with the table)

    static func formKindColor(_ kind: ChemicalFormKind) -> Color {
        switch kind {
        case .parent:           DS.Color.success
        case .tautomer:         DS.Color.info
        case .protomer:         DS.Color.warning
        case .tautomerProtomer: DS.Color.pocket
        }
    }

    static func populationTone(_ pop: Double) -> DSTone {
        pop > 0.3 ? .success : pop > 0.1 ? .warning : .neutral
    }
}

// MARK: - Physicochemical Range Gauge

private struct PropertyRangeGauge: View {
    let title: String
    let valueText: String
    let limitText: String
    let fraction: Double
    let thresholdFraction: Double
    let inRange: Bool

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
        let barColor = inRange ? DS.Color.success : DS.Color.warning

        VStack(alignment: .leading, spacing: DS.Space.xs) {
            HStack(alignment: .firstTextBaseline, spacing: DS.Space.xs) {
                Text(title)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                Spacer(minLength: 2)
                Text(limitText)
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.tertiary)
            }

            Text(valueText)
                .font(DS.Font.label.weight(.semibold))
                .monospacedDigit()
                .foregroundStyle(inRange ? Color.primary : DS.Color.warning)
                .lineLimit(1)

            GeometryReader { geo in
                let width = max(geo.size.width, 1)
                let fillWidth = max(3, width * CGFloat(min(max(fraction, 0), 1)))
                let tickX = width * CGFloat(min(max(thresholdFraction, 0), 1))
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(DS.Color.controlFill)
                    Capsule()
                        .fill(barColor.opacity(0.85))
                        .frame(width: fillWidth)
                    Rectangle()
                        .fill(Color.primary.opacity(0.28))
                        .frame(width: 1, height: 6)
                        .offset(x: max(0, min(width - 1, tickX)))
                }
            }
            .frame(height: 4)
        }
        .padding(DS.Space.s)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(shape.fill(DS.Color.cardFill))
        .overlay(shape.strokeBorder(inRange ? DS.Color.hairline : DS.Color.warning.opacity(0.35), lineWidth: 0.5))
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(title) \(valueText), target \(limitText), \(inRange ? "in range" : "out of range")")
    }
}

// MARK: - Inline Tag Pill Strip

private struct LigandTagStripView: View {
    let entry: LigandEntry
    let allTags: [String]
    let onAdd: (String) -> Void
    let onRemove: (String) -> Void

    @State private var showAddPopover = false
    @State private var tagInput = ""

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.xs) {
            FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                ForEach(entry.tags, id: \.self) { tag in
                    HStack(spacing: 3) {
                        Image(systemName: "tag.fill")
                            .font(.system(size: 8))
                            .foregroundStyle(DS.Color.pocket)
                        Text(tag)
                            .font(DS.Font.caption.weight(.medium))
                            .lineLimit(1)
                        Button {
                            onRemove(tag)
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 8, weight: .bold))
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .help("Remove tag “\(tag)”")
                    }
                    .padding(.horizontal, DS.Space.s)
                    .padding(.vertical, 3)
                    .background(
                        Capsule().fill(DS.Color.pocket.opacity(0.13))
                    )
                    .overlay(
                        Capsule().strokeBorder(DS.Color.pocket.opacity(0.25), lineWidth: 0.5)
                    )
                }

                Button {
                    tagInput = ""
                    showAddPopover = true
                } label: {
                    Label(entry.tags.isEmpty ? "Add Tag" : "Tag", systemImage: "plus")
                        .font(DS.Font.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(DS.Color.controlFill))
                        .overlay(Capsule().strokeBorder(DS.Color.hairline, lineWidth: 0.5))
                }
                .buttonStyle(.plain)
                .help("Add a series tag to this compound")
                .popover(isPresented: $showAddPopover, arrowEdge: .bottom) {
                    tagPopover
                }
            }
        }
    }

    private var tagPopover: some View {
        let unused = allTags.filter { candidate in
            !entry.tags.contains { $0.caseInsensitiveCompare(candidate) == .orderedSame }
        }
        return VStack(alignment: .leading, spacing: DS.Space.m) {
            Text("Tag Compound")
                .font(DS.Font.sectionTitle)
            HStack(spacing: DS.Space.xs) {
                TextField("New tag…", text: $tagInput)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .onSubmit { submitTag() }
                Button("Add") { submitTag() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(tagInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            if !unused.isEmpty {
                Divider()
                Text("Existing Tags")
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                    ForEach(unused, id: \.self) { tag in
                        Button {
                            onAdd(tag)
                            showAddPopover = false
                        } label: {
                            DSTag(tag, tint: DS.Color.pocket, systemImage: "plus")
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(DS.Space.l)
        .frame(width: 230)
    }

    private func submitTag() {
        let clean = tagInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        onAdd(clean)
        tagInput = ""
        showAddPopover = false
    }
}
