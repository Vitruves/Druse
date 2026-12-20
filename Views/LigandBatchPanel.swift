// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// MARK: - LigandDatabaseWindow Inspector (multi-selection)
//
// Side-by-side comparison (2–4 compounds), statistical selection summary (5+ compounds),
// inline bulk tagging, and batch actions (Prepare, Enumerate, Dock, Delete).

extension LigandDatabaseWindow {

    @ViewBuilder
    var batchActionPanel: some View {
        let selected = db.entries.filter { selectedIDs.contains($0.id) }
        let nPrepared = selected.filter(\.isPrepared).count
        let nFailed = selected.filter { !$0.isPrepared && $0.preparationError != nil }.count
        let nNotPrepared = selected.count - nPrepared - nFailed
        let nConformers = selected.reduce(0) { $0 + $1.conformerCount }
        let nEnumerated = selected.filter(\.isEnumerated).count
        let nPreparable = selected.count - nEnumerated
        // Same rule as useSelectedForDocking(): parents with enumerated forms are skipped.
        let nDockable = selected.filter { $0.hasPreparedStructure && !db.hasEnumeratedChildren($0) }.count
        // Once every preparable compound is prepared, docking becomes the
        // primary next step and preparing turns into a secondary re-run.
        let allPrepared = nPreparable > 0 && selected.allSatisfy { $0.isEnumerated || $0.isPrepared }

        ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    HStack(alignment: .firstTextBaseline) {
                        Text("\(selected.count) Compounds")
                            .font(DS.Font.stepTitle)
                            .monospacedDigit()
                        Spacer()
                        Button("Deselect All") { selectedIDs.removeAll() }
                            .buttonStyle(.borderless)
                            .font(DS.Font.secondary)
                    }
                    if nEnumerated > 0 || nConformers > 0 {
                        FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                            if nEnumerated > 0 {
                                DSTag("\(nEnumerated) enumerated forms", tone: .info)
                            }
                            if nConformers > 0 {
                                DSTag("\(nConformers) conformers")
                            }
                        }
                    }
                }

                // 2–4 selected → Side-by-Side Comparison; 5+ selected → Selection Summary
                if selected.count >= 2 && selected.count <= 4 {
                    sideBySideComparison(selected)
                } else if selected.count >= 5 {
                    largeSelectionSummary(
                        selected: selected,
                        nPrepared: nPrepared,
                        nNotPrepared: nNotPrepared,
                        nFailed: nFailed
                    )
                }

                // Bulk series tagging
                BatchTagEditorView(
                    selected: selected,
                    allTags: db.allTags,
                    onAdd: { tag in db.addTag(tag, to: selectedIDs) },
                    onRemove: { tag in db.removeTag(tag, from: selectedIDs) }
                )

                if isBatchProcessing {
                    VStack(alignment: .leading, spacing: DS.Space.xs) {
                        ProgressView(value: Double(batchProgress.current),
                                     total: Double(max(batchProgress.total, 1)))
                            .controlSize(.small)
                        Text(processingMessage.isEmpty
                             ? "Processing \(batchProgress.current)/\(batchProgress.total)…"
                             : processingMessage)
                            .font(DS.Font.caption)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    .dsCard(padding: DS.Space.m)
                }

                VStack(alignment: .leading, spacing: DS.Space.s) {
                    PanelSubheader(title: "Preparation")
                    if isBatchProcessing {
                        Button(action: cancelPopulateAndPrepare) {
                            Label("Stop Processing", systemImage: "stop.fill")
                        }
                        .buttonStyle(DSPrimaryButtonStyle(tint: DS.Color.danger))
                    } else {
                        batchActionButton(prominent: !allPrepared) {
                            runPopulateAndPrepare(entries: selected.filter { !$0.isEnumerated })
                        } label: {
                            Label(allPrepared ? "Re-prepare \(nPreparable) Compounds" : "Prepare \(nPreparable) Compounds",
                                  systemImage: "wand.and.stars")
                        }
                        .disabled(nPreparable == 0)
                        .help("Add H → adjust protonation at pH \(String(format: "%.1f", prep.settings.pH)) → minimize → charges → conformers")

                        Button {
                            enumerationSheetEntries = selected.filter { !$0.isEnumerated }
                            showEnumerationSheet = !enumerationSheetEntries.isEmpty
                        } label: {
                            Label("Enumerate \(nPreparable) Compounds…", systemImage: "arrow.triangle.branch")
                        }
                        .buttonStyle(.dsSecondary)
                        .disabled(nPreparable == 0)
                        .help("Expand into tautomers & protomers as separate entries")
                    }
                }

                VStack(alignment: .leading, spacing: DS.Space.s) {
                    PanelSubheader(title: "Docking")
                    batchActionButton(prominent: allPrepared && nDockable > 0, action: useSelectedForDocking) {
                        Label(nDockable > 1 ? "Queue \(nDockable) for Docking"
                              : nDockable == 1 ? "Use for Docking" : "No Prepared Compounds",
                              systemImage: "arrow.right.circle")
                    }
                    .disabled(nDockable == 0)
                    .help("Send the prepared compounds in the selection to docking")
                }

                Divider()

                Button(role: .destructive, action: deleteSelected) {
                    Label("Delete \(selected.count) Compounds", systemImage: "trash")
                }
                .buttonStyle(DSSecondaryButtonStyle(tint: DS.Color.danger))
                .help("Delete the selected compounds and their forms (⌫)")
            }
            .padding(DS.Space.l)
        }
        .scrollIndicators(.automatic)
        .scrollEdgeEffectStyle(.soft, for: .top)
    }

    // MARK: - Side-by-Side Comparison (2–4 compounds)

    @ViewBuilder
    private func sideBySideComparison(_ entries: [LigandEntry]) -> some View {
        let best = viewModel.bestDockingResultByLigand

        let mwValues = entries.map { $0.descriptors?.molecularWeight }
        let logPValues = entries.map { $0.descriptors?.logP }
        let tpsaValues = entries.map { $0.descriptors?.tpsa }
        let scoreValues = entries.map { best[$0.id]?.energy }
        let pKiValues = entries.map(\.effectivePKi)

        let hasAnyScore = scoreValues.contains { $0 != nil }
        let hasAnyPKi = pKiValues.contains { $0 != nil }

        // Best index per metric
        let bestMW = mwValues.compactMap { $0 }.min()
        let bestLogP = logPValues.compactMap { $0 }.min(by: { abs($0 - 2.5) < abs($1 - 2.5) })
        let bestTPSA = tpsaValues.compactMap { $0 }.min()
        let bestScore = scoreValues.compactMap { $0 }.min()
        let bestPKi = pKiValues.compactMap { $0 }.max()

        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Side-by-Side Comparison")

            VStack(spacing: DS.Space.s) {
                // Header row with 2D thumbnails + clickable names
                HStack(alignment: .top, spacing: DS.Space.xs) {
                    Color.clear.frame(width: 44, height: 1)
                    ForEach(entries) { entry in
                        Button {
                            selectedIDs = [entry.id]
                        } label: {
                            VStack(spacing: DS.Space.xs) {
                                LigandDepictionView(smiles: entry.smiles, compact: true)
                                    .frame(height: 52)
                                Text(entry.name)
                                    .font(DS.Font.caption.weight(.semibold))
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                    .foregroundStyle(.primary)
                            }
                            .frame(maxWidth: .infinity)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .help("Inspect \(entry.name)")
                    }
                }

                Divider()

                comparisonRow(
                    label: "MW",
                    values: entries.map { e in
                        guard let v = e.descriptors?.molecularWeight else { return ("—", false) }
                        return (TableFormat.mw(v), bestMW.map { abs(v - $0) < 0.05 } ?? false)
                    }
                )
                comparisonRow(
                    label: "cLogP",
                    values: entries.map { e in
                        guard let d = e.descriptors else { return ("—", false) }
                        return (d.logPText, bestLogP.map { abs(d.logP - $0) < 0.05 } ?? false)
                    }
                )
                comparisonRow(
                    label: "TPSA",
                    values: entries.map { e in
                        guard let v = e.descriptors?.tpsa else { return ("—", false) }
                        return (TableFormat.tpsa(v), bestTPSA.map { abs(v - $0) < 0.5 } ?? false)
                    }
                )
                if hasAnyScore {
                    comparisonRow(
                        label: "Score",
                        values: entries.map { e in
                            guard let v = best[e.id]?.energy else { return ("—", false) }
                            return (TableFormat.score(v), bestScore.map { abs(v - $0) < 0.05 } ?? false)
                        }
                    )
                }
                if hasAnyPKi {
                    comparisonRow(
                        label: "pKi",
                        values: entries.map { e in
                            guard let v = e.effectivePKi else { return ("—", false) }
                            return (TableFormat.pK(v), bestPKi.map { abs(v - $0) < 0.05 } ?? false)
                        }
                    )
                }
            }
            .dsCard(padding: DS.Space.m)
        }
    }

    private func comparisonRow(label: String, values: [(text: String, isBest: Bool)]) -> some View {
        HStack(spacing: DS.Space.xs) {
            Text(label)
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .frame(width: 44, alignment: .leading)
            ForEach(Array(values.enumerated()), id: \.offset) { _, item in
                Text(item.text)
                    .font(DS.Font.monoSmall.weight(item.isBest ? .semibold : .regular))
                    .monospacedDigit()
                    .foregroundStyle(item.isBest ? DS.Color.success : item.text == "—" ? Color(nsColor: .tertiaryLabelColor) : .primary)
                    .lineLimit(1)
                    .frame(maxWidth: .infinity, alignment: .center)
            }
        }
    }

    // MARK: - Selection Summary (5+ compounds)

    @ViewBuilder
    private func largeSelectionSummary(
        selected: [LigandEntry],
        nPrepared: Int,
        nNotPrepared: Int,
        nFailed: Int
    ) -> some View {
        let total = max(selected.count, 1)
        let withDesc = selected.compactMap(\.descriptors)
        let ro5Pass = withDesc.filter(\.lipinski).count
        let ro5Percent = withDesc.isEmpty ? nil : Double(ro5Pass) / Double(withDesc.count)
        let mwMin = withDesc.map(\.molecularWeight).min()
        let mwMax = withDesc.map(\.molecularWeight).max()
        let logPMin = withDesc.map(\.logP).min()
        let logPMax = withDesc.map(\.logP).max()

        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Selection Summary")

            VStack(alignment: .leading, spacing: DS.Space.m) {
                // Stacked preparation breakdown bar
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    GeometryReader { geo in
                        let w = max(geo.size.width, 1)
                        HStack(spacing: 1.5) {
                            if nPrepared > 0 {
                                Capsule()
                                    .fill(DS.Color.success)
                                    .frame(width: max(4, w * CGFloat(nPrepared) / CGFloat(total)))
                            }
                            if nNotPrepared > 0 {
                                Capsule()
                                    .fill(Color.secondary.opacity(0.35))
                                    .frame(width: max(4, w * CGFloat(nNotPrepared) / CGFloat(total)))
                            }
                            if nFailed > 0 {
                                Capsule()
                                    .fill(DS.Color.danger)
                                    .frame(width: max(4, w * CGFloat(nFailed) / CGFloat(total)))
                            }
                        }
                    }
                    .frame(height: 6)

                    HStack(spacing: DS.Space.m) {
                        Label("\(nPrepared) ready", systemImage: "circle.fill")
                            .foregroundStyle(DS.Color.success)
                        Label("\(nNotPrepared) pending", systemImage: "circle.fill")
                            .foregroundStyle(.secondary)
                        if nFailed > 0 {
                            Label("\(nFailed) failed", systemImage: "circle.fill")
                                .foregroundStyle(DS.Color.danger)
                        }
                    }
                    .font(DS.Font.caption)
                    .monospacedDigit()
                    .labelStyle(CompactDotLabelStyle())
                }

                Divider()

                Grid(alignment: .leading, horizontalSpacing: DS.Space.l, verticalSpacing: DS.Space.xs) {
                    if let ro5Percent {
                        GridRow {
                            Text("Lipinski Pass")
                                .foregroundStyle(.secondary)
                            Text("\(Int((ro5Percent * 100).rounded()))% (\(ro5Pass)/\(withDesc.count))")
                                .foregroundStyle(ro5Percent >= 0.8 ? DS.Color.success : ro5Percent >= 0.5 ? DS.Color.warning : DS.Color.danger)
                                .gridColumnAlignment(.trailing)
                        }
                    }
                    if let lo = mwMin, let hi = mwMax {
                        GridRow {
                            Text("MW Range")
                                .foregroundStyle(.secondary)
                            Text("\(TableFormat.mw(lo))–\(TableFormat.mw(hi)) Da")
                                .gridColumnAlignment(.trailing)
                        }
                    }
                    if let lo = logPMin, let hi = logPMax {
                        GridRow {
                            Text("cLogP Range")
                                .foregroundStyle(.secondary)
                            Text(String(format: "%.1f to %.1f", lo, hi))
                                .gridColumnAlignment(.trailing)
                        }
                    }
                }
                .font(DS.Font.label)
                .monospacedDigit()
            }
            .dsCard(padding: DS.Space.m)
        }
    }

    /// Full-width action button that takes the primary style when it is the
    /// recommended next step for the selection, the secondary style otherwise.
    @ViewBuilder
    private func batchActionButton<L: View>(
        prominent: Bool,
        action: @escaping () -> Void,
        @ViewBuilder label: () -> L
    ) -> some View {
        if prominent {
            Button(action: action, label: label).buttonStyle(.dsPrimary)
        } else {
            Button(action: action, label: label).buttonStyle(.dsSecondary)
        }
    }
}

private struct CompactDotLabelStyle: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 4) {
            configuration.icon.font(.system(size: 6))
            configuration.title
        }
    }
}

// MARK: - Batch Tag Editor

private struct BatchTagEditorView: View {
    let selected: [LigandEntry]
    let allTags: [String]
    let onAdd: (String) -> Void
    let onRemove: (String) -> Void

    @State private var newTag: String = ""

    private var presentTags: [String] {
        Array(Set(selected.flatMap(\.tags))).sorted { $0.localizedCaseInsensitiveCompare($1) == .orderedAscending }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            PanelSubheader(title: "Series Tags")

            if !presentTags.isEmpty {
                FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                    ForEach(presentTags, id: \.self) { tag in
                        let count = selected.filter { e in
                            e.tags.contains { $0.caseInsensitiveCompare(tag) == .orderedSame }
                        }.count
                        HStack(spacing: 3) {
                            Image(systemName: "tag.fill")
                                .font(.system(size: 8))
                                .foregroundStyle(DS.Color.pocket)
                            Text(count == selected.count ? tag : "\(tag) (\(count))")
                                .font(DS.Font.caption.weight(.medium))
                                .monospacedDigit()
                            Button {
                                onRemove(tag)
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 8, weight: .bold))
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .help("Remove “\(tag)” from all \(selected.count) selected compounds")
                        }
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(DS.Color.pocket.opacity(0.13)))
                        .overlay(Capsule().strokeBorder(DS.Color.pocket.opacity(0.25), lineWidth: 0.5))
                    }
                }
            }

            HStack(spacing: DS.Space.xs) {
                TextField("Tag selected…", text: $newTag)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
                    .onSubmit { submit() }
                Button("Add") { submit() }
                    .buttonStyle(DSSecondaryButtonStyle(fullWidth: false))
                    .controlSize(.small)
                    .disabled(newTag.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            let suggestions = allTags.filter { candidate in
                !selected.allSatisfy { e in
                    e.tags.contains { $0.caseInsensitiveCompare(candidate) == .orderedSame }
                }
            }
            if !suggestions.isEmpty {
                FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                    ForEach(suggestions.prefix(6), id: \.self) { tag in
                        Button {
                            onAdd(tag)
                        } label: {
                            DSTag(tag, tint: DS.Color.pocket, systemImage: "plus")
                        }
                        .buttonStyle(.plain)
                        .help("Apply “\(tag)” to all \(selected.count) selected compounds")
                    }
                }
            }
        }
    }

    private func submit() {
        let clean = newTag.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        onAdd(clean)
        newTag = ""
    }
}
