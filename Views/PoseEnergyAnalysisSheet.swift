// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

/// Sheet presenting Post-Analysis 2A & 2B for the active docking pose:
///   • Residue Hotspots (per-residue energy breakdown + Swift Charts bar chart + 3D coloring)
///   • Ligand Atom Contribution Map (anchor vs penalty atoms)
///   • BUPA & Pocket Complementarity (buried unsatisfied polar atoms, ΔSASA, shape fit, unfilled cavity)
struct PoseEnergyAnalysisSheet: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss

    enum Tab: String, CaseIterable, Identifiable {
        case residues = "Residue Hotspots"
        case ligand = "Ligand Atoms"
        case bupa = "BUPA & Pocket Fit"
        var id: String { rawValue }
    }

    @State private var tab: Tab = .residues
    @State private var mode: EnergyBreakdownMode = .drusina
    @State private var burialThreshold: Float = 0.70
    @State private var report: PoseAnalysisReport?
    @State private var isEnergyColoredIn3D = false
    @State private var exportNotice: String?

    private struct ComputeKey: Equatable {
        let revision: UInt64
        let poseIndex: Int?
        let mode: EnergyBreakdownMode
        let burial: Int
    }

    private var computeKey: ComputeKey {
        ComputeKey(
            revision: viewModel.docking.resultRevision,
            poseIndex: viewModel.docking.activePoseIndex,
            mode: mode,
            burial: Int((burialThreshold * 100).rounded())
        )
    }

    var body: some View {
        DSSheetScaffold(
            title: "Energy Breakdown & Pocket Fit",
            subtitle: report.map { "\($0.poseLabel) · \($0.mode.rawValue) decomposition" } ?? "Per-residue energy, BUPA and ΔSASA analysis",
            systemImage: "flame"
        ) {
            VStack(spacing: 0) {
                HStack(spacing: DS.Space.m) {
                    Picker("View", selection: $tab) {
                        ForEach(Tab.allCases) { t in Text(t.rawValue).tag(t) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()

                    Picker("Model", selection: $mode) {
                        ForEach(EnergyBreakdownMode.allCases, id: \.self) { m in
                            Text(m.rawValue).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 150)
                }
                .padding(.horizontal, DS.Space.xl)
                .padding(.bottom, DS.Space.m)

                Divider()

                if let report {
                    Group {
                        switch tab {
                        case .residues: residuesView(report)
                        case .ligand:   ligandView(report)
                        case .bupa:     bupaView(report)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    DSEmptyState(
                        "No Pose to Analyze",
                        systemImage: "flame",
                        description: "Load a protein and dock or load a ligand to compute per-residue energies and BUPA."
                    )
                    .padding(DS.Space.xxl)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        } footer: {
            HStack(spacing: DS.Space.s) {
                if let report {
                    Button {
                        toggle3DEnergyColoring(report)
                    } label: {
                        Label(
                            isEnergyColoredIn3D ? "Clear 3D Colors" : "Color 3D by Energy",
                            systemImage: isEnergyColoredIn3D ? "paintbrush.pointed" : "paintpalette"
                        )
                    }
                    .buttonStyle(DSSecondaryButtonStyle(fullWidth: false))

                    Button("Export CSV…") { exportCSV(report) }
                        .buttonStyle(DSSecondaryButtonStyle(fullWidth: false))
                }

                if let exportNotice {
                    Text(exportNotice)
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 0)

                DSDoneButton(shortcut: .defaultAction) { dismiss() }
            }
        }
        .frame(minWidth: 680, idealWidth: 780, minHeight: 540, idealHeight: 660)
        .task(id: computeKey) { await recompute() }
    }

    // MARK: - Residue Hotspots

    private func residuesView(_ report: PoseAnalysisReport) -> some View {
        let topChart = Array(report.topStabilizingResidues.prefix(10)) + Array(report.topDestabilizingResidues.prefix(5).reversed())
        return ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                DSMetricGrid(columns: 4) {
                    DSMetric("Decomposed", value: String(format: "%.2f", report.totalDecomposedEnergy), unit: "kcal/mol",
                             tone: DSScore.tone(energy: report.totalDecomposedEnergy))
                    DSMetric("Stabilizing", value: "\(report.topStabilizingResidues.count)", tone: .success)
                    DSMetric("Destabilizing", value: "\(report.topDestabilizingResidues.count)",
                             tone: report.topDestabilizingResidues.isEmpty ? .neutral : .warning)
                    DSMetric("BUPAs", value: "\(report.bupas.count)",
                             tone: report.bupas.isEmpty ? .success : .warning)
                }

                if !topChart.isEmpty {
                    VStack(alignment: .leading, spacing: DS.Space.s) {
                        DSSectionHeader("Top Residue Hotspots (kcal/mol)")
                        Chart(topChart) { item in
                            BarMark(
                                x: .value("Energy", item.total),
                                y: .value("Residue", item.displayLabel)
                            )
                            .foregroundStyle(item.total < 0 ? DS.Color.success : DS.Color.scorePoor)
                        }
                        .chartXAxisLabel("kcal/mol (negative = stabilizing)")
                        .frame(height: CGFloat(max(180, topChart.count * 22)))
                        .dsCard()
                    }
                }

                VStack(alignment: .leading, spacing: DS.Space.s) {
                    DSSectionHeader("Per-Residue Energy Table", count: report.residueContributions.count)
                    VStack(spacing: 0) {
                        HStack(spacing: 0) {
                            colHeader("Residue", width: 96, align: .leading)
                            colHeader("Total", width: 66)
                            colHeader("Steric", width: 64)
                            colHeader("Hydro", width: 64)
                            colHeader("HBond", width: 64)
                            colHeader("Elec", width: 64)
                            colHeader("Special", width: 64)
                            colHeader("Desolv", width: 64)
                            colHeader("Min Å", width: 58)
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, DS.Space.xs)
                        Divider()
                        ForEach(Array(report.residueContributions.prefix(40).enumerated()), id: \.element.id) { idx, r in
                            HStack(spacing: 0) {
                                Text(r.displayLabel)
                                    .font(DS.Font.monoSmall.weight(.semibold))
                                    .frame(width: 96, alignment: .leading)
                                energyCell(r.total, width: 66, bold: true)
                                energyCell(r.steric, width: 64)
                                energyCell(r.hydrophobic, width: 64)
                                energyCell(r.hbond, width: 64)
                                energyCell(r.electrostatic, width: 64)
                                energyCell(r.special, width: 64)
                                energyCell(r.desolvation, width: 64)
                                Text(String(format: "%.2f", r.closestDistance))
                                    .foregroundStyle(.secondary)
                                    .frame(width: 58, alignment: .trailing)
                                Spacer(minLength: 0)
                            }
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                            .padding(.horizontal, DS.Space.s)
                            .padding(.vertical, DS.Space.xxs)
                            .background(idx % 2 == 1 ? DS.Color.cardFill : Color.clear)
                        }
                    }
                    .dsCard(padding: DS.Space.xs)
                }
            }
            .padding(DS.Space.xl)
        }
    }

    // MARK: - Ligand Atom Contributions

    private func ligandView(_ report: PoseAnalysisReport) -> some View {
        let sorted = report.ligandContributions.sorted { $0.total < $1.total }
        return ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                PanelHint(
                    text: "Per-atom interaction energy map on heavy atoms. Stabilizing atoms anchor binding; destabilizing or BUPA atoms are prime targets for Lead Optimization.",
                    icon: "info.circle"
                )
                VStack(spacing: 0) {
                    HStack(spacing: 0) {
                        colHeader("Atom", width: 76, align: .leading)
                        colHeader("Total", width: 72)
                        colHeader("Steric", width: 68)
                        colHeader("Hydro", width: 68)
                        colHeader("Polar", width: 68)
                        colHeader("Desolv", width: 68)
                        colHeader("Buried", width: 68)
                        colHeader("Flag", width: 76)
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, DS.Space.s)
                    .padding(.vertical, DS.Space.xs)
                    Divider()
                    ForEach(Array(sorted.enumerated()), id: \.element.id) { idx, a in
                        HStack(spacing: 0) {
                            Text("#\(a.id + 1) \(a.atomName)")
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .frame(width: 76, alignment: .leading)
                            energyCell(a.total, width: 72, bold: true)
                            energyCell(a.steric, width: 68)
                            energyCell(a.hydrophobic, width: 68)
                            energyCell(a.polar, width: 68)
                            energyCell(a.desolvation, width: 68)
                            Text(String(format: "%.0f%%", a.buriedness * 100))
                                .foregroundStyle(.secondary)
                                .frame(width: 68, alignment: .trailing)
                            Group {
                                if a.isBUPA {
                                    DSTag("BUPA", tone: .warning)
                                } else if a.total <= -1.0 {
                                    DSTag("Anchor", tone: .success)
                                } else {
                                    Text("—").foregroundStyle(.tertiary)
                                }
                            }
                            .frame(width: 76, alignment: .trailing)
                            Spacer(minLength: 0)
                        }
                        .font(DS.Font.monoSmall)
                        .monospacedDigit()
                        .padding(.horizontal, DS.Space.s)
                        .padding(.vertical, DS.Space.xxs)
                        .background(idx % 2 == 1 ? DS.Color.cardFill : Color.clear)
                    }
                }
                .dsCard(padding: DS.Space.xs)
            }
            .padding(DS.Space.xl)
        }
    }

    // MARK: - BUPA & Pocket Fit

    private func bupaView(_ report: PoseAnalysisReport) -> some View {
        let comp = report.complementarity
        return ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                DSSectionHeader("Pocket Complementarity & ΔSASA")
                DSMetricGrid(columns: 4) {
                    DSMetric("ΔSASA", value: String(format: "%.0f", comp.deltaSASA), unit: "Å²", tone: .accent)
                    DSMetric("Buried", value: String(format: "%.0f%%", comp.buriedFraction * 100),
                             tone: comp.buriedFraction >= 0.65 ? .success : .neutral)
                    DSMetric("Shape fit", value: String(format: "%.0f%%", comp.shapeComplementarity * 100),
                             tone: comp.shapeComplementarity >= 0.55 ? .success : .warning)
                    DSMetric("Unfilled cavity", value: String(format: "%.0f", comp.unfilledSubpocketVolume), unit: "Å³")
                }

                DSMetricGrid(columns: 4) {
                    DSMetric("Free SASA", value: String(format: "%.0f", comp.ligandFreeSASA), unit: "Å²")
                    DSMetric("Complex SASA", value: String(format: "%.0f", comp.ligandComplexSASA), unit: "Å²")
                    DSMetric("Apolar buried", value: String(format: "%.0f", comp.buriedApolarSASA), unit: "Å²")
                    DSMetric("Polar buried", value: String(format: "%.0f", comp.buriedPolarSASA), unit: "Å²")
                }

                PanelSliderRow(
                    label: "BUPA burial cutoff",
                    value: $burialThreshold,
                    range: 0.45...0.95, step: 0.05,
                    format: { String(format: "%.0f%%", $0 * 100) }
                )

                DSSectionHeader("Buried Unsatisfied Polar Atoms (BUPA)", count: report.bupas.count)
                if report.bupas.isEmpty {
                    PanelHighlightRow(color: DS.Color.success) {
                        PanelHint(text: "No buried unsatisfied polar atoms detected above \(Int(burialThreshold * 100))% burial.",
                                  icon: "checkmark.seal.fill", color: DS.Color.success)
                    }
                } else {
                    VStack(spacing: DS.Space.xs) {
                        ForEach(report.bupas) { bupa in
                            HStack(spacing: DS.Space.m) {
                                DSTag(bupa.side.rawValue, tone: bupa.side == .ligand ? .ligand : .pocket)
                                    .frame(width: 70, alignment: .leading)
                                Text(bupa.label)
                                    .font(DS.Font.monoSmall.weight(.semibold))
                                    .frame(width: 150, alignment: .leading)
                                DSTag(bupa.role.rawValue, tone: .warning, monospaced: true)
                                Text(String(format: "%.0f%% buried", bupa.buriedness * 100))
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                Spacer(minLength: 0)
                                Text(String(format: "+%.2f kcal/mol", bupa.estimatedPenaltyKcal))
                                    .font(DS.Font.monoSmall.weight(.semibold))
                                    .foregroundStyle(DS.Color.scorePoor)
                            }
                            .padding(.vertical, DS.Space.xs)
                            .padding(.horizontal, DS.Space.m)
                            .background(RoundedRectangle(cornerRadius: DS.Radius.s).fill(DS.Color.controlFill))
                        }
                    }
                }
            }
            .padding(DS.Space.xl)
        }
    }

    // MARK: - Helpers

    private func colHeader(_ text: String, width: CGFloat, align: Alignment = .trailing) -> some View {
        Text(text)
            .font(DS.Font.secondary.weight(.semibold))
            .foregroundStyle(.secondary)
            .frame(width: width, alignment: align)
    }

    private func energyCell(_ value: Float, width: CGFloat, bold: Bool = false) -> some View {
        let color: Color = abs(value) < 0.05 ? .secondary : (value < 0 ? DS.Color.success : DS.Color.scorePoor)
        return Text(String(format: "%+.2f", value))
            .fontWeight(bold ? .semibold : .regular)
            .foregroundStyle(color)
            .frame(width: width, alignment: .trailing)
    }

    private func recompute() async {
        guard let protein = viewModel.molecules.protein else {
            report = nil
            return
        }
        let poseIdx = viewModel.docking.activePoseIndex
        guard let placement = viewModel.ligandPlacement(pose: poseIdx) else {
            report = nil
            return
        }
        let pAtoms = protein.atoms
        let pRes = protein.residues
        let probes = viewModel.docking.selectedPocket?.probePositions ?? []
        let activeMode = mode
        let cutoff = burialThreshold

        let computed = await Task.detached(priority: .userInitiated) {
            PoseEnergyBreakdownAnalyzer.analyze(
                proteinAtoms: pAtoms,
                proteinResidues: pRes,
                ligandHeavyAtoms: placement.atoms,
                ligandHeavyPositions: placement.positions,
                ligandBonds: placement.bonds,
                poseLabel: placement.label,
                pocketProbes: probes,
                mode: activeMode,
                burialThreshold: cutoff
            )
        }.value

        if !Task.isCancelled {
            report = computed
        }
    }

    private func toggle3DEnergyColoring(_ report: PoseAnalysisReport) {
        if isEnergyColoredIn3D {
            viewModel.clearEnergyContributionColoring()
            isEnergyColoredIn3D = false
        } else {
            viewModel.applyEnergyContributionColoring(report: report)
            isEnergyColoredIn3D = true
        }
    }

    private func exportCSV(_ report: PoseAnalysisReport) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = "energy_breakdown.csv"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        var lines = ["Residue,Chain,Seq,Total,Steric,Hydrophobic,HBond,Electrostatic,Special,Desolvation,Closest_Dist"]
        for r in report.residueContributions {
            lines.append(String(
                format: "%@,%@,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f",
                r.displayLabel, r.chainID, r.residueSeq,
                r.total, r.steric, r.hydrophobic, r.hbond, r.electrostatic, r.special, r.desolvation, r.closestDistance
            ))
        }
        do {
            try lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
            exportNotice = "Saved \(url.lastPathComponent)"
        } catch {
            exportNotice = error.localizedDescription
        }
    }
}
