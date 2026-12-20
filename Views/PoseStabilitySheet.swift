// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Charts
import SwiftUI

/// Sheet presenting Post-Analysis 2F: short OpenMM Langevin mini-MD stability validation,
/// ligand RMSD-vs-time curve, PLIF interaction persistence and interactive 3D frame scrubbing.
struct PoseStabilitySheet: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss

    @State private var durationPs: Float = 50.0
    @State private var temperatureK: Float = 300.0
    @State private var useGBSA: Bool = true
    @State private var isRunning: Bool = false
    @State private var errorMessage: String?
    @State private var report: PoseStabilityReport?
    @State private var selectedFrame: Int = 0

    var body: some View {
        DSSheetScaffold(
            title: "Dynamic Stability Check (Mini-MD)",
            subtitle: "Short Langevin dynamics (\(PoseStabilityAnalyzer.preferredBackendLabel)) in tethered pocket to verify pose stability & PLIF persistence",
            systemImage: "waveform.path.ecg"
        ) {
            ScrollView {
                VStack(alignment: .leading, spacing: DS.Space.l) {
                    configCard
                    if let errorMessage {
                        PanelHighlightRow(color: DS.Color.danger) {
                            PanelHint(text: errorMessage, icon: "exclamationmark.triangle.fill", color: DS.Color.danger)
                        }
                    }
                    if isRunning {
                        HStack(spacing: DS.Space.m) {
                            ProgressView().controlSize(.small)
                            Text("Running \(Int(durationPs)) ps \(PoseStabilityAnalyzer.preferredBackendLabel) Langevin MD (\(useGBSA ? "OBC-II GBSA" : "Implicit ε=4"))…")
                                .font(DS.Font.secondary)
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .center)
                        .padding(DS.Space.xl)
                    } else if let report {
                        resultsView(report)
                    } else {
                        PanelHint(
                            text: "Click Run Stability MD to run a fast tethered pocket dynamics trajectory on the active pose and measure ligand drift & interaction occupancy.",
                            icon: "info.circle"
                        )
                    }
                }
                .padding(DS.Space.xl)
            }
        } footer: {
            HStack(spacing: DS.Space.s) {
                Button {
                    runMD()
                } label: {
                    Label(report == nil ? "Run Stability MD" : "Re-run MD", systemImage: "play.fill")
                }
                .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))
                .disabled(isRunning || !PoseStabilityAnalyzer.isAvailable || viewModel.molecules.protein == nil)

                Spacer(minLength: 0)

                DSDoneButton(shortcut: .defaultAction) {
                    viewModel.renderer?.clearGhostPose()
                    dismiss()
                }
            }
        }
        .frame(minWidth: 660, idealWidth: 740, minHeight: 540, idealHeight: 650)
    }

    private var configCard: some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            PanelLabeledRow("Duration") {
                Picker("Duration", selection: $durationPs) {
                    Text("20 ps").tag(Float(20))
                    Text("50 ps").tag(Float(50))
                    Text("100 ps").tag(Float(100))
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
            }
            PanelLabeledRow("Solvent") {
                Picker("Solvent", selection: $useGBSA) {
                    Text("OBC-II GBSA").tag(true)
                    Text("Fast Implicit (ε=4)").tag(false)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
            }
        }
        .dsCard()
    }

    @ViewBuilder
    private func resultsView(_ report: PoseStabilityReport) -> some View {
        let verdictTone: DSTone = switch report.verdict {
        case .stable: .success
        case .moderate: .warning
        case .unstable: .danger
        }

        VStack(alignment: .leading, spacing: DS.Space.l) {
            DSMetricGrid(columns: 4) {
                DSMetric("Verdict", value: report.verdict.rawValue, tone: verdictTone)
                DSMetric("Mean RMSD", value: String(format: "%.2f", report.meanRMSD), unit: "Å", tone: verdictTone)
                DSMetric("Max RMSD", value: String(format: "%.2f", report.maxRMSD), unit: "Å")
                DSMetric("Final RMSD", value: String(format: "%.2f", report.finalRMSD), unit: "Å")
            }

            // RMSD vs Time chart
            VStack(alignment: .leading, spacing: DS.Space.s) {
                DSSectionHeader("Ligand Heavy-Atom RMSD vs. Time (\(String(format: "%.2f s · %@", report.wallSeconds, report.backendName)))")
                Chart {
                    RuleMark(y: .value("Stable", 1.5))
                        .foregroundStyle(DS.Color.success.opacity(0.5))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
                    RuleMark(y: .value("Drift", 2.5))
                        .foregroundStyle(DS.Color.warning.opacity(0.5))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
                    ForEach(report.frames) { sample in
                        LineMark(
                            x: .value("Time (ps)", sample.timePs),
                            y: .value("RMSD (Å)", sample.rmsdAngstrom)
                        )
                        .foregroundStyle(DS.Color.accent)
                        .lineStyle(StrokeStyle(lineWidth: 2))
                    }
                }
                .chartXAxisLabel("Time (ps)")
                .chartYAxisLabel("Ligand RMSD (Å)")
                .frame(height: 200)
                .dsCard()
            }

            // Interactive 3D trajectory frame scrubber
            if !report.frameLigandPositions.isEmpty {
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    HStack {
                        Text("Inspect 3D Trajectory Frame")
                            .font(DS.Font.label.weight(.medium))
                        Spacer()
                        let f = min(selectedFrame, report.frames.count - 1)
                        Text(String(format: "Frame %d/%d · %.1f ps · %.2f Å",
                                    f + 1, report.frames.count, report.frames[f].timePs, report.frames[f].rmsdAngstrom))
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                    }
                    Slider(
                        value: Binding(
                            get: { Double(selectedFrame) },
                            set: { newVal in
                                let idx = max(0, min(report.frameLigandPositions.count - 1, Int(newVal.rounded())))
                                selectedFrame = idx
                                previewFrameIn3D(report: report, frameIndex: idx)
                            }
                        ),
                        in: 0...Double(max(0, report.frameLigandPositions.count - 1)),
                        step: 1
                    )
                    .controlSize(.small)
                }
                .dsCard()
            }

            // PLIF Interaction Persistence
            if !report.plifPersistence.isEmpty {
                VStack(alignment: .leading, spacing: DS.Space.s) {
                    DSSectionHeader("Interaction Persistence (% of MD Frames)", count: report.plifPersistence.count)
                    VStack(spacing: DS.Space.xs) {
                        ForEach(report.plifPersistence.prefix(15)) { item in
                            HStack(spacing: DS.Space.m) {
                                Text(item.key.canonicalID)
                                    .font(DS.Font.monoSmall)
                                    .frame(width: 190, alignment: .leading)
                                Text(item.key.bit.displayName)
                                    .font(DS.Font.secondary)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 120, alignment: .leading)
                                ProgressView(value: Double(item.occupancyFraction))
                                    .controlSize(.small)
                                    .tint(item.occupancyFraction >= 0.7 ? DS.Color.success : item.occupancyFraction >= 0.4 ? DS.Color.warning : .secondary)
                                Text(String(format: "%.0f%%", item.occupancyFraction * 100))
                                    .font(DS.Font.monoSmall)
                                    .monospacedDigit()
                                    .frame(width: 48, alignment: .trailing)
                            }
                        }
                    }
                    .dsCard()
                }
            }
        }
    }

    private func previewFrameIn3D(report: PoseStabilityReport, frameIndex: Int) {
        guard frameIndex < report.frameLigandPositions.count,
              let placement = viewModel.ligandPlacement(pose: viewModel.docking.activePoseIndex) else { return }
        let coords = report.frameLigandPositions[frameIndex]
        guard coords.count == placement.atoms.count else { return }
        var ghostAtoms = placement.atoms
        for i in ghostAtoms.indices { ghostAtoms[i].position = coords[i] }
        viewModel.renderer?.updateGhostPose(atoms: ghostAtoms, bonds: placement.bonds)
    }

    private func runMD() {
        guard let protein = viewModel.molecules.protein,
              let placement = viewModel.ligandPlacement(pose: viewModel.docking.activePoseIndex) else {
            errorMessage = "Load a receptor and a docked pose first."
            return
        }
        isRunning = true
        errorMessage = nil
        let pAtoms = protein.atoms
        let pBonds = protein.bonds
        let ligName = viewModel.molecules.ligand?.name ?? placement.label
        let dur = durationPs
        let temp = temperatureK
        let gbsa = useGBSA

        Task {
            let outcome = await Task.detached(priority: .userInitiated) {
                PoseStabilityAnalyzer.runStabilityMD(
                    proteinAtoms: pAtoms,
                    proteinBonds: pBonds,
                    ligandHeavyAtoms: placement.atoms,
                    ligandHeavyPositions: placement.positions,
                    ligandBonds: placement.bonds,
                    poseLabel: placement.label,
                    ligandName: ligName,
                    durationPs: dur,
                    temperatureK: temp,
                    numFrames: 40,
                    useGBSA: gbsa
                )
            }.value
            isRunning = false
            switch outcome {
            case .success(let rep):
                report = rep
                selectedFrame = max(0, rep.frames.count - 1)
                previewFrameIn3D(report: rep, frameIndex: selectedFrame)
            case .failure(let err):
                errorMessage = err.localizedDescription
            }
        }
    }
}
