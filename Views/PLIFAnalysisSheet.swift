// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Sheet presenting Protein–Ligand Interaction Fingerprint (PLIF) analysis across
/// all ranked docking poses: consensus interaction frequencies, filterable pose table,
/// Tanimoto clustering, and CSV / JSON export.
struct PLIFAnalysisSheet: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss

    var onClose: (() -> Void)? = nil

    private struct Input: Equatable {
        let version: UInt64
        let protein, ligand: UUID?
        let reference: [SIMD3<Float>]?
    }

    private var input: Input {
        Input(version: viewModel.docking.resultRevision, protein: viewModel.molecules.protein?.id,
              ligand: (viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand)?.id,
              reference: viewModel.inputPoseReference)
    }

    private struct ClusterInput: Equatable {
        let input: Input?
        let threshold: Float
        let indices: [Int]
    }

    @State private var displayed: Input?
    @State private var clusters: [PLIFCluster] = []

    enum Tab: String, CaseIterable, Identifiable {
        case summary = "Consensus"
        case clusters = "Clusters"
        case poses = "Poses"
        var id: String { rawValue }
    }

    @State private var tab: Tab = .summary
    @State private var fingerprints: [PLIFPoseFingerprint] = []
    @State private var minFrequency: Float = 0.2
    @State private var tanimotoThreshold: Float = 0.70
    @State private var filterText: String = ""
    @State private var matchAllFilters: Bool = true
    @State private var exportNotice: String? = nil

    private var filteredFingerprints: [PLIFPoseFingerprint] {
        let specs = filterText
            .split(whereSeparator: { $0 == " " || $0 == "," || $0 == ";" })
            .map(String.init)
            .filter { !$0.isEmpty }
        guard !specs.isEmpty else { return fingerprints }
        return PLIFAnalyzer.filter(fingerprints, specs: specs, matchAll: matchAllFilters)
    }

    var body: some View {
        DSSheetScaffold(
            title: "PLIF Analysis",
            subtitle: "\(fingerprints.count) pose(s) · 11-bit per-residue interaction fingerprints",
            systemImage: "barcode.viewfinder"
        ) {
            VStack(spacing: 0) {
                Picker("PLIF View", selection: $tab) {
                    ForEach(Tab.allCases) { t in Text(t.rawValue).tag(t) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .padding(.horizontal, DS.Space.xl)
                .padding(.bottom, DS.Space.m)

                filterBar
                    .padding(.horizontal, DS.Space.xl)
                    .padding(.bottom, DS.Space.m)

                Divider()

                Group {
                    if fingerprints.isEmpty {
                        DSEmptyState(
                            "No PLIF Data",
                            systemImage: "barcode.viewfinder",
                            description: "Load a protein and run docking to compute Protein–Ligand Interaction Fingerprints."
                        )
                        .padding(DS.Space.xxl)
                    } else {
                        switch tab {
                        case .summary:  summaryView
                        case .clusters: clustersView
                        case .poses:    posesView
                        }
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        } footer: {
            HStack(spacing: DS.Space.s) {
                Menu("Export") {
                    Button("Export PLIF Matrix (CSV)…") { exportPLIF(json: false) }
                    Button("Export PLIF Fingerprints (JSON)…") { exportPLIF(json: true) }
                }
                .disabled(displayed != input || filteredFingerprints.isEmpty)
                .fixedSize()

                if let exportNotice {
                    Text(exportNotice)
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 0)

                DSDoneButton(shortcut: .defaultAction) { if let onClose { onClose() } else { dismiss() } }
            }
        }
        .frame(minWidth: 600, idealWidth: 720, minHeight: 500, idealHeight: 600)
        .task(id: input) { await recompute(input) }
    }

    private var filterBar: some View {
        HStack(spacing: DS.Space.s) {
            Image(systemName: "line.3.horizontal.decrease.circle")
                .foregroundStyle(.secondary)
            TextField("Filter bits (e.g. A:ASP189:ionic SER195:hba)", text: $filterText)
                .textFieldStyle(.roundedBorder)
                .font(DS.Font.monoSmall)
            Picker("Match", selection: $matchAllFilters) {
                Text("All").tag(true)
                Text("Any").tag(false)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 96)
            if !filterText.isEmpty {
                DSTag("\(filteredFingerprints.count)/\(fingerprints.count)", tone: .accent, monospaced: true)
            }
        }
    }

    // MARK: - Consensus Summary

    private var summaryView: some View {
        let fps = filteredFingerprints
        let summary = PLIFAnalyzer.summarize(fps, minFrequency: minFrequency)
        return ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                PanelSliderRow(
                    label: "Min frequency",
                    value: $minFrequency,
                    range: 0.0...1.0, step: 0.05,
                    format: { String(format: "%.0f%%", $0 * 100) }
                )
                if summary.isEmpty {
                    PanelHint(text: "No interaction bits meet the \(Int(minFrequency * 100))% frequency threshold.",
                              icon: "info.circle")
                } else {
                    VStack(spacing: DS.Space.xs) {
                        ForEach(summary, id: \.key) { item in
                            HStack(spacing: DS.Space.m) {
                                Text(item.key.canonicalID)
                                    .font(DS.Font.monoSmall)
                                    .frame(width: 190, alignment: .leading)
                                Text(item.key.bit.displayName)
                                    .font(DS.Font.secondary)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 130, alignment: .leading)
                                ProgressView(value: Double(item.frequency))
                                    .controlSize(.small)
                                Text(String(format: "%d/%d (%.0f%%)", item.count, fps.count, item.frequency * 100))
                                    .font(DS.Font.monoSmall)
                                    .monospacedDigit()
                                    .foregroundStyle(.secondary)
                                    .frame(width: 95, alignment: .trailing)
                            }
                            .padding(.vertical, DS.Space.xxs)
                        }
                    }
                }
            }
            .padding(DS.Space.xl)
        }
    }

    // MARK: - Tanimoto Clusters

    private var clustersView: some View {
        let fps = filteredFingerprints
        let key = ClusterInput(input: displayed, threshold: tanimotoThreshold, indices: fps.map(\.poseIndex))
        return ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                PanelSliderRow(
                    label: "Tanimoto cutoff",
                    value: $tanimotoThreshold,
                    range: 0.2...1.0, step: 0.05,
                    format: { String(format: "%.2f", $0) }
                )
                Text("\(clusters.count) interaction cluster(s) across \(fps.count) pose(s)")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                VStack(spacing: DS.Space.s) {
                    ForEach(clusters) { cluster in
                        VStack(alignment: .leading, spacing: DS.Space.xs) {
                            HStack(spacing: DS.Space.s) {
                                DSTag("Cluster \(cluster.id + 1)", tone: .accent, monospaced: true)
                                Text("Rep #\(cluster.representative.poseIndex + 1)")
                                    .font(DS.Font.label.weight(.medium))
                                Text(String(format: "%.2f kcal/mol", cluster.representative.score))
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                Spacer(minLength: 0)
                                Text("\(cluster.memberIndices.count) pose(s)")
                                    .font(DS.Font.secondary)
                                    .foregroundStyle(.secondary)
                            }
                            if !cluster.sharedBits.isEmpty {
                                FlowLayout(spacing: DS.Space.xs) {
                                    ForEach(cluster.sharedBits.sorted(), id: \.self) { bit in
                                        DSTag(bit.canonicalID, tone: .pocket, monospaced: true)
                                    }
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .dsCard(padding: DS.Space.m)
                    }
                }
            }
            .padding(DS.Space.xl)
        }
        .task(id: key) {
            clusters = []
            let computed = await Task.detached {
                PLIFAnalyzer.cluster(fps, tanimotoThreshold: key.threshold)
            }.value
            if !Task.isCancelled { clusters = computed }
        }
    }

    // MARK: - Per-Pose Table

    private var posesView: some View {
        let fps = filteredFingerprints
        return ScrollView {
            VStack(spacing: DS.Space.xs) {
                ForEach(fps) { fp in
                    HStack(alignment: .top, spacing: DS.Space.m) {
                        Button {
                            guard displayed == input else { return }
                            viewModel.showDockingPose(at: fp.poseIndex)
                        } label: {
                            Text("#\(fp.poseIndex + 1)")
                                .font(DS.Font.monoSmall.weight(.semibold))
                                .frame(width: 34, alignment: .trailing)
                        }
                        .buttonStyle(.borderless)
                        .disabled(displayed != input)
                        .help("Show pose #\(fp.poseIndex + 1) in 3D")

                        Text(String(format: "%.2f", fp.score))
                            .font(DS.Font.monoSmall)
                            .monospacedDigit()
                            .frame(width: 52, alignment: .trailing)

                        if let tan = fp.tanimotoToReference {
                            DSTag(String(format: "Tc %.2f", tan), tone: .neutral, monospaced: true)
                        }

                        FlowLayout(spacing: DS.Space.xs) {
                            ForEach(fp.bits.sorted(), id: \.self) { b in
                                DSTag(b.canonicalID, tone: .neutral, monospaced: true)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, DS.Space.xs)
                    Divider()
                }
            }
            .padding(DS.Space.xl)
        }
    }

    // MARK: - Computation & Export

    private func recompute(_ key: Input) async {
        displayed = nil
        exportNotice = nil
        fingerprints = []
        clusters = []
        guard let prot = viewModel.molecules.protein,
              let lig = viewModel.docking.originalDockingLigand ?? viewModel.molecules.ligand else {
            fingerprints = []
            return
        }
        let heavyLig = lig.atoms.filter { $0.element != .H }
        let results = viewModel.docking.dockingResults
        let proteinAtoms = prot.atoms
        let name = lig.name
        let computed = await Task.detached(priority: .userInitiated) {
            var fps: [PLIFPoseFingerprint] = []
            fps.reserveCapacity(results.count)
            for (idx, r) in results.enumerated() {
                guard r.transformedAtomPositions.count == heavyLig.count else { continue }
                let fp = PLIFAnalyzer.computeFingerprint(
                    proteinAtoms: proteinAtoms,
                    ligandHeavyAtoms: heavyLig,
                    ligandPositions: r.transformedAtomPositions,
                    poseIndex: idx,
                    ligandName: name,
                    score: r.energy
                )
                fps.append(fp)
            }
            if let refPos = key.reference, refPos.count == heavyLig.count {
                let refFP = PLIFAnalyzer.computeFingerprint(
                    proteinAtoms: proteinAtoms,
                    ligandHeavyAtoms: heavyLig,
                    ligandPositions: refPos,
                    poseIndex: -1,
                    ligandName: "ref",
                    score: 0
                )
                for i in fps.indices {
                    fps[i].tanimotoToReference = PLIFAnalyzer.tanimoto(fps[i].bits, refFP.bits)
                }
            }
            return fps
        }.value
        guard !Task.isCancelled, key == input else { return }
        displayed = key
        fingerprints = computed
    }

    private func exportPLIF(json: Bool) {
        guard displayed == input else { return }
        let fps = filteredFingerprints
        guard !fps.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [json ? .json : .commaSeparatedText]
        panel.nameFieldStringValue = json ? "plif_fingerprints.json" : "plif_matrix.csv"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let content = json ? PLIFAnalyzer.exportJSON(fps) : PLIFAnalyzer.exportCSV(fps)
        do {
            try content.write(to: url, atomically: true, encoding: .utf8)
            exportNotice = "Saved \(url.lastPathComponent)"
        } catch {
            exportNotice = "Export failed: \(error.localizedDescription)"
        }
    }
}
