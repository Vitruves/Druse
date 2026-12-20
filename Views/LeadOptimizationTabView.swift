// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import AppKit

/// Step 7 — Lead Optimization: generate analogs of a docked reference pose,
/// filter them on ADMET rules, mini-dock them and hand them back to the pipeline.
struct LeadOptimizationTabView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.openWindow) private var openWindow

    /// Rows shown in the analog list until "Show all" is clicked.
    private static let visibleAnalogLimit = 40

    @State private var showAllAnalogs = false
    @State private var editingGeneration = false
    @State private var showAllowedGroups = false
    @State private var showExcludedGroups = false

    var body: some View {
        if viewModel.leadOpt.hasReference {
            DSStepScaffold {
                referenceCard
                if viewModel.leadOpt.analogs.isEmpty {
                    generationCard
                    admetFiltersCard
                } else {
                    DisclosureGroup("Generation & Filters", isExpanded: $editingGeneration) {
                        generationCard
                        admetFiltersCard
                    }
                    .disabled(viewModel.leadOpt.isDocking)
                    dockAndDeliverCard
                    analogsCard
                    if viewModel.leadOpt.dockedAnalogCount > 0 { hitsCard }
                }
            } footer: {
                footer
            }
            .onChange(of: viewModel.leadOpt.analogs.isEmpty) { _, _ in
                editingGeneration = false
                showAllAnalogs = false
            }
            .sheet(isPresented: Binding(
                get: { viewModel.leadOpt.showComparison },
                set: { viewModel.leadOpt.showComparison = $0 }
            )) {
                if let analog = selectedAnalog {
                    LeadOptComparisonView(reference: viewModel.leadOpt, analog: analog)
                        .environment(viewModel)
                        .frame(minWidth: 560, idealWidth: 640, minHeight: 480, idealHeight: 620)
                }
            }
        } else {
            // Point at the step that unblocks Lead Opt: Results once poses exist, Docking before that.
            let hasPoses = !viewModel.docking.dockingResults.isEmpty
            let target: SidebarTab = hasPoses ? .results : .dock
            DSStepScaffold {
                DSEmptyState(
                    "No Reference Yet",
                    systemImage: "arrow.triangle.branch",
                    description: hasPoses
                        ? "Click Optimize on the best pose in Results to generate and rank analogs of the docked ligand."
                        : "Lead optimization starts from a docked pose. Run docking, then optimize its best pose from Results."
                ) {
                    Button {
                        target.request(in: viewModel)
                    } label: {
                        Label("Go to \(target.rawValue)", systemImage: target.icon)
                    }
                    .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))
                }
                .padding(.top, DS.Space.xxl)
            }
        }
    }

    private var selectedAnalog: LeadOptAnalog? {
        guard let idx = viewModel.leadOpt.selectedAnalogIndex,
              viewModel.leadOpt.analogs.indices.contains(idx) else { return nil }
        return viewModel.leadOpt.analogs[idx]
    }

    // MARK: - Reference

    @ViewBuilder
    private var referenceCard: some View {
        let lead = viewModel.leadOpt
        PanelCard(
            lead.referenceIsTopPose ? "Reference · Pose #1" : "Reference",
            icon: "target",
            accessory: {
                if let score = lead.referenceScore {
                    DSScoreBadge(score, method: lead.scoringMethod)
                }
            }
        ) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                HStack(alignment: .top, spacing: DS.Space.m) {
                    Circle()
                        .fill(DS.Color.ligand)
                        .frame(width: 8, height: 8)
                        .padding(.top, DS.Space.xs)
                    VStack(alignment: .leading, spacing: DS.Space.xxs) {
                        Text(lead.referenceName)
                            .font(DS.Font.label.weight(.medium))
                            .lineLimit(1)
                        Text(lead.referenceSMILES)
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                            .help(lead.referenceSMILES)
                    }
                    Spacer(minLength: 0)
                    if !lead.referenceSMILES.isEmpty {
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(lead.referenceSMILES, forType: .string)
                        } label: {
                            Image(systemName: "doc.on.doc")
                                .font(DS.Font.secondary.weight(.medium))
                                .frame(width: DS.Size.rowHeight, height: DS.Size.rowHeight)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.borderless)
                        .foregroundStyle(.secondary)
                        .help("Copy the reference SMILES")
                        .accessibilityLabel("Copy reference SMILES")
                    }
                }

                if let desc = lead.referenceDescriptors {
                    DSMetricStrip {
                        DSMetric("MW", value: String(format: "%.1f", desc.molecularWeight))
                        DSMetric("LogP", value: String(format: "%.1f", desc.logP))
                        DSMetric("TPSA", value: String(format: "%.0f", desc.tpsa))
                        DSMetric("RotB", value: "\(desc.rotatableBonds)")
                    }
                    HStack(spacing: DS.Space.xs) {
                        if desc.lipinski {
                            DSTag("Lipinski", tone: .success, systemImage: "checkmark")
                        } else {
                            DSTag("Lipinski violation", tone: .warning, systemImage: "exclamationmark.triangle")
                        }
                        DSTag("HBD \(desc.hbd)", monospaced: true)
                        DSTag("HBA \(desc.hba)", monospaced: true)
                        Spacer(minLength: 0)
                    }
                }
            }
        }
    }

    // MARK: - Generation

    @ViewBuilder
    private var generationCard: some View {
        @Bindable var vm = viewModel
        PanelCard("Generation", icon: "sparkles") {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                PanelLabeledRow("Count") {
                    Picker("Count", selection: $vm.leadOpt.analogCount) {
                        ForEach([10, 25, 50, 100], id: \.self) { Text("\($0)").monospacedDigit().tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .controlSize(.small)
                    .frame(maxWidth: .infinity)
                }
                PanelSliderRow(
                    label: "Similarity",
                    value: $vm.leadOpt.similarityThreshold,
                    range: 0.3...0.95, step: 0.05,
                    format: { String(format: "%.0f%%", $0 * 100) }
                )
                HStack(alignment: .center, spacing: DS.Space.m) {
                    VStack(alignment: .leading, spacing: DS.Space.xxs) {
                        Text("Keep scaffold")
                            .font(DS.Font.label)
                        Text("Modify R-groups only")
                            .font(DS.Font.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Toggle("Keep scaffold", isOn: $vm.leadOpt.keepScaffold)
                        .toggleStyle(.switch)
                        .controlSize(.mini)
                        .labelsHidden()
                        .accessibilityIdentifier(AccessibilityID.leadScaffoldToggle)
                }

                PanelLabeledDivider(title: "Edits", icon: "wand.and.stars")
                ForEach(AnalogEditFamily.allCases, id: \.self) { family in
                    PanelToggleRow(title: family.title, subtitle: family.summary, isOn: editBinding(family))
                }
                if vm.leadOpt.editFamilies.contains(.scan) || vm.leadOpt.editFamilies.contains(.swap) {
                    PanelLabeledRow("Groups", help: "Functional groups the substituent edits may add; hydrogen allows removing a substituent") {
                        chooserButton("Allowed groups", allowedGroupsSummary, isPresented: $showAllowedGroups) {
                            FunctionalGroupPopover(
                                title: "Allowed Groups",
                                footnote: "Substituent scan and swap add only the ticked groups. Hydrogen lets a swap remove a substituent instead of replacing it.",
                                selection: $vm.leadOpt.allowedGroupIDs,
                                defaultSelection: FunctionalGroupCatalog.defaultAllowIDs
                            )
                        }
                    }
                }
                PanelLabeledRow("Exclude", help: "Analogs containing a ticked group are dropped, unless the reference already has it") {
                    chooserButton("Excluded groups", excludedGroupsSummary, isPresented: $showExcludedGroups) {
                        FunctionalGroupPopover(
                            title: "Excluded Groups",
                            footnote: "Analogs containing a ticked group are dropped, unless the reference already contains it.",
                            selection: $vm.leadOpt.deniedGroupIDs,
                            defaultSelection: [],
                            hidden: ["H"]
                        )
                    }
                }

                PanelLabeledDivider(title: "Property Direction", icon: "slider.horizontal.3")
                directionSlider("Polarity",      value: $vm.leadOpt.polarityDirection,      low: "Less",        high: "More")
                directionSlider("Rigidity",      value: $vm.leadOpt.rigidityDirection,      low: "Flexible",    high: "Rigid")
                directionSlider("Lipophilicity", value: $vm.leadOpt.lipophilicityDirection, low: "Hydrophilic", high: "Lipophilic")
                directionSlider("Size",          value: $vm.leadOpt.sizeDirection,          low: "Smaller",     high: "Larger")

                if !vm.leadOpt.exitVectors.isEmpty {
                    PanelLabeledDivider(title: "3D Pocket Exit Vectors", icon: "arrow.up.right.circle")
                    PanelToggleRow(
                        title: "Show 3D vector arrows",
                        subtitle: "Display open/tight/BUPA-facing exit vectors in the 3D viewport",
                        isOn: Binding(
                            get: { viewModel.leadOpt.showExitVectorsIn3D },
                            set: { on in
                                viewModel.leadOpt.showExitVectorsIn3D = on
                                viewModel.syncExitVectorIndicatorsIn3D()
                            }
                        )
                    )
                    PanelToggleRow(
                        title: "Pocket-guided edits",
                        subtitle: "Filter blocked vectors and rank substituents by 3D clearance & subpocket polarity",
                        isOn: $vm.leadOpt.pocketGuidedEdits
                    )
                    if vm.leadOpt.pocketGuidedEdits {
                        PanelSliderRow(
                            label: "Min clearance",
                            value: $vm.leadOpt.minVectorClearance,
                            range: 1.5...5.5, step: 0.25,
                            format: { String(format: "%.2f Å", $0) }
                        )
                    }
                    VStack(alignment: .leading, spacing: DS.Space.xs) {
                        HStack {
                            Text(vm.leadOpt.selectedExitVectorAtoms.isEmpty
                                 ? "Target sites (all open vectors)"
                                 : "\(vm.leadOpt.selectedExitVectorAtoms.count) targeted site(s)")
                                .font(DS.Font.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            if !vm.leadOpt.selectedExitVectorAtoms.isEmpty {
                                Button("Clear") { viewModel.leadOpt.selectedExitVectorAtoms.removeAll() }
                                    .buttonStyle(.borderless)
                                    .font(DS.Font.caption)
                            }
                        }
                        ForEach(vm.leadOpt.exitVectors.prefix(8)) { site in
                            let selected = vm.leadOpt.selectedExitVectorAtoms.contains(site.id)
                            let tone: DSTone = site.clearanceClass == .open ? .success
                                : (site.clearanceClass == .tight ? .warning : .neutral)
                            Button {
                                if selected { viewModel.leadOpt.selectedExitVectorAtoms.remove(site.id) }
                                else { viewModel.leadOpt.selectedExitVectorAtoms.insert(site.id) }
                                viewModel.syncExitVectorIndicatorsIn3D()
                            } label: {
                                HStack(spacing: DS.Space.xs) {
                                    Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                        .foregroundStyle(selected ? DS.Color.accent : .secondary)
                                    Text(site.atomLabel)
                                        .font(DS.Font.monoSmall.weight(.medium))
                                    Text(site.kind.rawValue)
                                        .font(DS.Font.caption)
                                        .foregroundStyle(.secondary)
                                    Spacer(minLength: 0)
                                    DSTag(String(format: "%.1f Å · %@", site.clearanceAngstrom, site.polarityLabel),
                                          tone: tone, monospaced: true)
                                }
                                .padding(.vertical, DS.Space.xxs)
                                .padding(.horizontal, DS.Space.xs)
                                .background(RoundedRectangle(cornerRadius: DS.Radius.xs)
                                    .fill(selected ? DS.Color.accentSoft : Color.clear))
                            }
                            .buttonStyle(.plain)
                            .help(site.recommendedGroups.isEmpty
                                  ? "Blocked vector"
                                  : "Suggested groups: \(site.recommendedGroups.joined(separator: ", "))")
                        }
                    }
                }
            }
        }
    }

    private func editBinding(_ family: AnalogEditFamily) -> Binding<Bool> {
        Binding(
            get: { viewModel.leadOpt.editFamilies.contains(family) },
            set: { on in
                if on { viewModel.leadOpt.editFamilies.insert(family) } else { viewModel.leadOpt.editFamilies.remove(family) }
            }
        )
    }

    private var allowedGroupsSummary: String {
        let known = Set(FunctionalGroupCatalog.all.map(\.id))
        return "\(viewModel.leadOpt.allowedGroupIDs.intersection(known).count) of \(known.count)"
    }

    private var excludedGroupsSummary: String {
        let count = viewModel.leadOpt.deniedGroupIDs.count
        return count == 0 ? "None" : "\(count) group\(count == 1 ? "" : "s")"
    }

    private func chooserButton<Content: View>(
        _ label: String,
        _ summary: String,
        isPresented: Binding<Bool>,
        @ViewBuilder content: @escaping () -> Content
    ) -> some View {
        Button {
            isPresented.wrappedValue = true
        } label: {
            HStack(spacing: DS.Space.xs) {
                Text(summary).monospacedDigit()
                Image(systemName: "chevron.up.chevron.down")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .accessibilityLabel("\(label): \(summary)")
        .popover(isPresented: isPresented, arrowEdge: .leading, content: content)
    }

    @ViewBuilder
    private func directionSlider(_ label: String, value: Binding<Float>, low: String, high: String) -> some View {
        let isNeutral = abs(value.wrappedValue) < 0.05
        VStack(alignment: .leading, spacing: DS.Space.xxs) {
            HStack(alignment: .firstTextBaseline) {
                Text(label)
                    .font(DS.Font.label)
                Spacer()
                Text(directionDescription(value.wrappedValue, low: low, high: high))
                    .font(DS.Font.caption.weight(.medium))
                    .monospacedDigit()
                    .foregroundStyle(isNeutral ? AnyShapeStyle(.tertiary) : AnyShapeStyle(DS.Color.accent))
            }
            Slider(value: snappedSliderBinding(value, range: -1...1, step: 0.1), in: -1...1)
                .controlSize(.small)
                .accessibilityLabel(label)
                .accessibilityValue(directionDescription(value.wrappedValue, low: low, high: high))
            HStack {
                Text(low)
                Spacer()
                Text(high)
            }
            .font(DS.Font.caption)
            .foregroundStyle(.secondary)
            .lineLimit(1)
        }
        .help("\(label): drag toward \(low.lowercased()) or \(high.lowercased()); centre is neutral")
    }

    private func directionDescription(_ value: Float, low: String, high: String) -> String {
        if abs(value) < 0.05 { return "Neutral" }
        let pct = Int((abs(value) * 100).rounded())
        return "+\(pct)% \((value > 0 ? high : low).lowercased())"
    }

    // MARK: - ADMET filters

    @ViewBuilder
    private var admetFiltersCard: some View {
        @Bindable var vm = viewModel
        PanelCard("ADMET Filters", icon: "shield.checkered") {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    PanelToggleRow(title: "Lipinski", subtitle: "Rule of five: MW, LogP, HBD, HBA",
                                   isOn: $vm.leadOpt.filterLipinski)
                    PanelToggleRow(title: "Veber", subtitle: "Rotatable bonds and TPSA (oral bioavailability)",
                                   isOn: $vm.leadOpt.filterVeber)
                    PanelToggleRow(title: "hERG safe", subtitle: "Drop analogs with predicted hERG liability",
                                   isOn: $vm.leadOpt.filterHERG)
                    PanelToggleRow(title: "CYP safe", subtitle: "Drop predicted CYP2D6 / CYP3A4 inhibitors",
                                   isOn: $vm.leadOpt.filterCYP)
                    PanelToggleRow(title: "PAINS-free", subtitle: "Reject RDKit PAINS (A/B/C) assay-interference motifs",
                                   isOn: $vm.leadOpt.filterPAINS)
                    PanelToggleRow(title: "Brenk-free", subtitle: "Reject reactive / toxic Brenk structural alerts",
                                   isOn: $vm.leadOpt.filterBrenk)
                }
                PanelSliderRow(
                    label: "Max LogP",
                    value: $vm.leadOpt.maxLogP,
                    range: 1...8, step: 0.5,
                    format: { String(format: "%.1f", $0) }
                )
                PanelSliderRow(
                    label: "Min QED",
                    value: $vm.leadOpt.minQED,
                    range: 0...0.9, step: 0.05,
                    format: { $0 <= 0.01 ? "Off" : String(format: "%.2f", $0) }
                )
                PanelSliderRow(
                    label: "Max SA Score",
                    value: $vm.leadOpt.maxSAScore,
                    range: 2...10, step: 0.5,
                    format: { $0 >= 9.9 ? "Off" : String(format: "%.1f", $0) }
                )
                PanelSliderRow(
                    label: "Min Fsp³",
                    value: $vm.leadOpt.minFsp3,
                    range: 0...0.8, step: 0.05,
                    format: { $0 <= 0.01 ? "Off" : String(format: "%.2f", $0) }
                )
            }
        }
    }

    // MARK: - Analogs

    @ViewBuilder
    private var analogsCard: some View {
        let lead = viewModel.leadOpt
        let analogs = lead.analogs
        let passed = lead.passedFilterCount
        let filtered = analogs.filter { $0.status == .filtered }.count
        let failed = analogs.filter { $0.status == .failed }.count
        let refScore = lead.referenceScore
        let listed = lead.listedAnalogs

        PanelCard(
            "Analogs",
            icon: "list.bullet",
            accessory: {
                HStack(spacing: DS.Space.m) {
                    DSTag(listed.count == analogs.count ? "\(analogs.count)" : "\(listed.count) of \(analogs.count)",
                          monospaced: true)
                    Button(role: .destructive) {
                        viewModel.clearLeadOptimizationAnalogs()
                    } label: {
                        Image(systemName: "trash")
                            .font(DS.Font.secondary.weight(.medium))
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(.secondary)
                    .disabled(lead.isGenerating || lead.isDocking)
                    .help("Remove all generated analogs and their docking results")
                    .accessibilityLabel("Clear All Analogs")
                    .accessibilityIdentifier(AccessibilityID.leadClear)
                }
            }
        ) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                DSMetricStrip {
                    DSMetric("Passed", value: "\(passed)", tone: passed > 0 ? .success : .neutral)
                    DSMetric("Filtered", value: "\(filtered)", tone: filtered > 0 ? .warning : .neutral)
                    DSMetric("Failed", value: "\(failed)", tone: failed > 0 ? .danger : .neutral)
                }

                let selectedPosition = listed.firstIndex { $0.index == lead.selectedAnalogIndex } ?? 0
                let shown = showAllAnalogs ? listed : Array(listed.prefix(max(Self.visibleAnalogLimit, selectedPosition + 1)))
                VStack(spacing: DS.Space.xxs) {
                    ForEach(shown) { row in
                        analogRow(index: row.index, analog: row.analog, refScore: refScore)
                        if lead.selectedAnalogIndex == row.index {
                            selectionSummary(analog: row.analog, refScore: refScore)
                                .padding(.vertical, DS.Space.s)
                        }
                    }
                    if listed.isEmpty {
                        PanelHint(text: "No hits yet. Lower the minimum gain or dock more analogs.", icon: "star")
                    }
                    if listed.count > Self.visibleAnalogLimit {
                        Button(showAllAnalogs
                               ? "Show top \(Self.visibleAnalogLimit)"
                               : "Show all \(listed.count) analogs") {
                            if showAllAnalogs, selectedPosition >= Self.visibleAnalogLimit {
                                viewModel.leadOpt.selectedAnalogIndex = nil
                            }
                            showAllAnalogs.toggle()
                        }
                        .buttonStyle(.borderless)
                        .font(DS.Font.secondary.weight(.medium))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, DS.Space.xs)
                    }
                }

            }
        }
    }

    @ViewBuilder
    private func analogRow(index: Int, analog: LeadOptAnalog, refScore: Float?) -> some View {
        let isSelected = viewModel.leadOpt.selectedAnalogIndex == index
        let method = viewModel.leadOpt.scoringMethod
        HStack(alignment: .center, spacing: DS.Space.m) {
            Circle()
                .fill(analog.status.tone.color)
                .frame(width: 8, height: 8)
                .help(analog.status.label)
                .accessibilityLabel(analog.status.label)

            VStack(alignment: .leading, spacing: DS.Space.xxs) {
                Text(analog.name)
                    .font(DS.Font.label.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
                HStack(spacing: DS.Space.s) {
                    if let meta = propertyDeltaText(analog) {
                        Text(meta)
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .help("Change versus the reference: molecular weight (Da) and LogP")
                    }
                    if analog.status == .filtered || analog.status == .failed {
                        DSTag(analog.status.label, tone: analog.status.tone)
                    }
                    if let rmsd = analog.coreRMSD {
                        let tone: DSTone = rmsd <= 1.0 ? .success : rmsd <= 2.0 ? .neutral : .warning
                        DSTag(String(format: "Core %.2f Å", rmsd), tone: tone, monospaced: true)
                            .help("MCS core RMSD versus the docked reference pose\(analog.matchedCoreAtoms.map { " (\($0) core atoms)" } ?? "")")
                    }
                    if let mc = analog.medChem {
                        DSTag(String(format: "QED %.2f · SA %.1f", mc.qed, mc.saScore),
                              tone: mc.hasStructuralAlerts ? .warning : .neutral, monospaced: true)
                            .help(mc.hasStructuralAlerts
                                  ? "Alerts: \((mc.painsNames + mc.brenkNames).joined(separator: ", "))"
                                  : "Bickerton QED & Synthetic Accessibility Score (1=easy, 10=hard)")
                    }
                }
            }

            Spacer(minLength: DS.Space.xs)

            if let score = analog.bestScore {
                VStack(alignment: .trailing, spacing: DS.Space.xxs) {
                    DSScoreBadge(score, method: method)
                    if let ref = refScore {
                        deltaScoreText(analog, score: score, reference: ref, method: method)
                    }
                }
            }

            if analog.status == .docked {
                Button {
                    viewModel.leadOpt.selectedAnalogIndex = index
                    viewModel.applyAnalogPose(at: index)
                } label: {
                    Image(systemName: "eye")
                        .font(DS.Font.secondary.weight(.medium))
                        .frame(width: DS.Size.rowHeight, height: DS.Size.rowHeight)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.borderless)
                .foregroundStyle(isSelected ? AnyShapeStyle(DS.Color.accent) : AnyShapeStyle(.secondary))
                .help("Overlay the best pose of \(analog.name) on the reference")
                .accessibilityLabel("View \(analog.name)")
                .accessibilityIdentifier(AccessibilityID.leadViewAnalog(index))
            }
        }
        .padding(.vertical, DS.Space.s)
        .padding(.horizontal, DS.Space.m)
        .background(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .fill(isSelected ? DS.Color.accentSoft : Color.clear)
        )
        .contentShape(Rectangle())
        .onTapGesture { viewModel.leadOpt.selectedAnalogIndex = index }
        .accessibilityElement(children: .contain)
        .accessibilityAddTraits(isSelected ? [.isSelected, .isButton] : .isButton)
        .accessibilityAction { viewModel.leadOpt.selectedAnalogIndex = index }
    }

    /// Δ vs the reference in the method's units (improvement → success, regression → scorePoor),
    /// starred when the analog is a hit by the current criteria.
    @ViewBuilder
    private func deltaScoreText(_ analog: LeadOptAnalog, score: Float, reference: Float, method: ScoringMethod) -> some View {
        let delta = score - reference
        let verdict = viewModel.leadOpt.verdict(of: analog)
        let color: Color = abs(delta) <= 0.05 ? .secondary
            : method.ranks(score, before: reference) ? DS.Color.success : DS.Color.scorePoor
        let change = "\(String(format: "%+.1f", delta)) \(method.unitLabel)"
        HStack(spacing: DS.Space.xxs) {
            if verdict == .hit {
                Image(systemName: "star.fill")
                    .font(DS.Font.caption)
                    .foregroundStyle(DS.Color.success)
            }
            Text("Δ \(String(format: "%+.1f", delta))")
                .font(DS.Font.monoSmall)
                .monospacedDigit()
                .foregroundStyle(color)
        }
        .help(verdictHelp(for: analog, verdict: verdict))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Change versus reference \(change)\(verdict == .hit ? ", hit" : "")")
    }

    /// Why an analog is, or is not, a hit.
    private func verdictHelp(for analog: LeadOptAnalog, verdict: LeadOptimizationState.HitVerdict?) -> String {
        let lead = viewModel.leadOpt
        let unit = lead.scoringMethod.unitLabel
        guard let verdict, let gain = lead.gain(of: analog) else { return "Change versus the reference score" }
        switch verdict {
        case .hit:
            return String(format: "Hit: %.2f %@ better than the reference", gain, unit)
        case .belowGain:
            return gain > 0
                ? String(format: "%.2f %@ better than the reference, below the %.2f minimum gain", gain, unit, lead.minGain)
                : "Does not improve on the reference"
        case .overLimit:
            return String(format: "%.2f %@ better than the reference, but heavier or more lipophilic than the limits allow", gain, unit)
        }
    }

    /// "MW +16 · LogP −0.3": property deltas carry no good/bad meaning, so they stay neutral.
    private func propertyDeltaText(_ analog: LeadOptAnalog) -> String? {
        var parts: [String] = []
        if let dMW = analog.deltaMW { parts.append("MW \(String(format: "%+.0f", dMW))") }
        if let dLogP = analog.deltaLogP { parts.append("LogP \(String(format: "%+.1f", dLogP))") }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    @ViewBuilder
    private func selectionSummary(analog: LeadOptAnalog, refScore: Float?) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            if analog.status == .docked && !analog.dockingResults.isEmpty {
                let isCurrent = viewModel.molecules.protein?.id == viewModel.leadOpt.referenceProteinID
                PanelSecondaryButton(title: "Interaction Diagram…", icon: "point.3.connected.trianglepath.dotted",
                                     isDisabled: !isCurrent || viewModel.leadOpt.isDocking,
                                     help: isCurrent ? "Inspect the saved poses of \(analog.name)" : "Restore the reference receptor first") {
                    openWindow(id: AnalogInteractionDiagramWindow.id)
                }
                .accessibilityIdentifier(AccessibilityID.leadDiagram)
            }
            LigandDepictionView(smiles: analog.smiles)
                .frame(height: 170)
                .frame(maxWidth: .infinity)
            Text(analog.smiles)
                .font(DS.Font.monoSmall)
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .truncationMode(.middle)
                .textSelection(.enabled)
            PanelLabeledDivider(title: "Selected vs Reference", icon: "arrow.left.arrow.right")
            HStack(spacing: DS.Space.m) {
                scoreColumn(title: "Reference", value: refScore, tone: .neutral)
                Image(systemName: "arrow.right")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.tertiary)
                scoreColumn(
                    title: analog.name,
                    value: analog.bestScore,
                    tone: comparisonTone(analog.bestScore, ref: refScore)
                )
            }
        }
    }

    @ViewBuilder
    private func scoreColumn(title: String, value: Float?, tone: DSTone) -> some View {
        DSMetric(
            title,
            value: value.map { String(format: "%.1f", $0) } ?? "—",
            unit: value == nil ? nil : viewModel.leadOpt.scoringMethod.unitLabel,
            tone: tone
        )
    }

    private func comparisonTone(_ value: Float?, ref: Float?) -> DSTone {
        guard let v = value, let r = ref else { return .neutral }
        return viewModel.leadOpt.scoringMethod.ranks(v, before: r) ? .success : .warning
    }

    // MARK: - Dock & Deliver

    @ViewBuilder
    private var dockAndDeliverCard: some View {
        @Bindable var vm = viewModel
        let lead = viewModel.leadOpt
        let prog = lead.dockingProgress
        let pending = lead.pendingAnalogs.count
        let blocker = viewModel.analogDockingBlocker
        PanelCard("Redock Analogs", icon: "arrow.triangle.2.circlepath", accessory: {
            if lead.dockedAnalogCount > 0 {
                DSTag("\(lead.dockedAnalogCount) docked", tone: .success, monospaced: true)
            }
        }) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                if lead.referenceResult != nil {
                    PanelLabeledRow("Core constraint", help: lead.coreConstraintMode.help) {
                        Picker("Core constraint", selection: $vm.leadOpt.coreConstraintMode) {
                            ForEach(TemplateDockingMode.allCases, id: \.self) { mode in
                                Text(mode.rawValue).tag(mode)
                            }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .controlSize(.small)
                        .disabled(lead.isDocking)
                    }
                    if lead.coreConstraintMode != .off {
                        PanelSliderRow(
                            label: "Flat-bottom radius",
                            value: $vm.leadOpt.coreFlatBottomRadius,
                            range: 0.0...2.0, step: 0.1,
                            format: { String(format: "%.1f Å", $0) }
                        )
                        .disabled(lead.isDocking)
                        PanelSliderRow(
                            label: "Tether stiffness (k)",
                            value: $vm.leadOpt.coreTetherForceConstant,
                            range: 1...60, step: 5,
                            format: { String(format: "%.0f kcal/mol/Å²", $0) }
                        )
                        .disabled(lead.isDocking)
                    }
                }
                PanelToggleRow(
                    title: "pH protomers & stereoisomers",
                    subtitle: "Enumerate dominant protonation state at receptor pH and unassigned chiral centers",
                    isOn: $vm.leadOpt.enumerateStates
                )
                .disabled(lead.isDocking)
                if lead.isDocking {
                    ProgressView(value: Double(prog.current), total: Double(max(prog.total, 1))) {
                        Text("Docking \(prog.current) of \(prog.total)")
                    }
                    .controlSize(.small)
                    PanelSecondaryButton(title: "Stop", icon: "stop.fill", tint: DS.Color.danger,
                                         help: "Stop analog docking") { viewModel.cancelLeadOptimization() }
                        .accessibilityIdentifier(AccessibilityID.leadStop)
                } else {
                    if pending > 0 {
                        PanelSecondaryButton(title: "Dock Remaining (\(pending))", icon: "play.fill",
                                             isDisabled: blocker != nil,
                                             help: "Run only new analogs that passed the filters") {
                            viewModel.dockAnalogs()
                        }
                        .accessibilityIdentifier(AccessibilityID.leadDockPending)
                    }
                    Button {
                        viewModel.addAnalogsToLigandDatabase()
                        viewModel.leadOpt.requestAnalogSelection = true
                        openWindow(id: "ligand-database")
                    } label: {
                        Label("Choose in Ligand Database…", systemImage: "tray.full")
                    }
                    .buttonStyle(.borderless)
                    .disabled(lead.isGenerating || !lead.analogs.contains(where: \.canRedock))
                    .accessibilityIdentifier(AccessibilityID.leadDockAll)
                    PanelHint(text: blocker ?? "Select an analog below to dock it with \(lead.scoringMethod.shortLabel) in the reference pocket. Select several in the database.",
                              icon: blocker == nil ? "info.circle" : "exclamationmark.triangle")
                }
            }
        }
    }

    // MARK: - Hits

    @ViewBuilder
    private var hitsCard: some View {
        @Bindable var vm = viewModel
        let lead = viewModel.leadOpt
        PanelCard("Hits", icon: "star", accessory: {
            if lead.referenceScore != nil {
                DSTag("\(lead.hitCount) of \(lead.dockedAnalogCount)", tone: lead.hitCount > 0 ? .success : .neutral,
                      monospaced: true)
            }
        }) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                if lead.referenceScore == nil {
                    PanelHint(text: "The reference has no \(lead.scoringMethod.shortLabel) pose score, so analogs cannot be compared with it.",
                              icon: "exclamationmark.triangle")
                } else {
                    PanelSliderRow(
                        label: "Min gain",
                        value: $vm.leadOpt.minGain,
                        range: 0...3, step: 0.25,
                        format: { $0 == 0 ? "Any" : String(format: "≥ %.2f", $0) }
                    )
                    PanelToggleRow(title: "Limit growth", subtitle: "Hits may not gain more weight or lipophilicity than this",
                                   isOn: $vm.leadOpt.limitGrowth)
                    if lead.limitGrowth {
                        PanelSliderRow(
                            label: "Max ΔMW",
                            value: $vm.leadOpt.maxDeltaMW,
                            range: 0...150, step: 10,
                            format: { String(format: "+%.0f Da", $0) }
                        )
                        PanelSliderRow(
                            label: "Max ΔLogP",
                            value: $vm.leadOpt.maxDeltaLogP,
                            range: 0...3, step: 0.25,
                            format: { String(format: "+%.2f", $0) }
                        )
                    }
                    PanelToggleRow(title: "Hits only", subtitle: "Hide analogs that are not hits", isOn: $vm.leadOpt.hitsOnly)
                    PanelHint(text: hitSummary(lead), icon: "info.circle")
                }
            }
        }
    }

    private func hitSummary(_ lead: LeadOptimizationState) -> String {
        var text = "\(lead.hitCount) of \(lead.dockedAnalogCount) docked analogs beat the reference"
        if lead.minGain > 0 { text += String(format: " by at least %.2f %@", lead.minGain, lead.scoringMethod.unitLabel) }
        if lead.limitGrowth {
            text += String(format: " and stay within +%.0f Da and +%.2f LogP of it", lead.maxDeltaMW, lead.maxDeltaLogP)
        }
        return text + "."
    }

    // MARK: - Footer

    @ViewBuilder
    private var footer: some View {
        let lead = viewModel.leadOpt
        if lead.isGenerating || lead.analogs.isEmpty || editingGeneration {
            PanelRunButton(
                title: lead.isGenerating ? "Generating…" : (lead.analogs.isEmpty ? "Generate Analogs" : "Generate New Set"),
                icon: "sparkles",
                isDisabled: lead.isGenerating || lead.isDocking || lead.editFamilies.isEmpty
            ) {
                viewModel.generateOptimizedAnalogs()
            }
            .help(lead.analogs.isEmpty ? "Generate analogs of the reference" : "Replace the current analogs and their results")
            .accessibilityIdentifier(AccessibilityID.leadGenerate)
        } else if let analog = selectedAnalog, analog.canRedock, !lead.isDocking {
            let blocker = viewModel.analogDockingBlocker
            PanelRunButton(title: analog.status == .docked ? "Redock Selected" : "Dock Selected",
                           icon: "scope", isDisabled: blocker != nil) {
                let entry = lead.redockEntries(in: viewModel.ligandDB.entries)
                    .first { $0.smiles == analog.smiles }
                viewModel.dockAnalogs(selectedEntries: [
                    entry ?? LigandEntry(name: analog.name, smiles: analog.smiles)
                ])
            }
            .help(blocker ?? "Run only \(analog.name) in the reference pocket")
            .accessibilityIdentifier(AccessibilityID.leadDockSelected)
        }

        if lead.isGenerating {
            ProgressView(value: Double(lead.generationProgress))
                .controlSize(.small)
        }

        if !lead.analogs.isEmpty {
            PanelSecondaryButton(
                title: lead.referenceIsTopPose ? "Compare with Best Pose…" : "Compare with Reference…",
                icon: "arrow.left.arrow.right",
                isDisabled: selectedAnalog == nil,
                help: selectedAnalog == nil
                    ? "Select an analog to compare it with the reference"
                    : "Open the full reference vs analog comparison"
            ) {
                viewModel.leadOpt.showComparison = true
            }
            .accessibilityIdentifier(AccessibilityID.leadComparison)
        }
    }
}

// MARK: - Status presentation

private extension LeadOptAnalog.Status {
    var tone: DSTone {
        switch self {
        case .generated: .neutral
        case .prepared:  .info
        case .docked:    .success
        case .filtered:  .warning
        case .failed:    .danger
        }
    }

    var label: String {
        switch self {
        case .generated: "Generated"
        case .prepared:  "Prepared"
        case .docked:    "Docked"
        case .filtered:  "Filtered"
        case .failed:    "Failed"
        }
    }
}
