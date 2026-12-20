// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import Charts
import AppKit

// MARK: - QSAR Studio Dedicated Window

struct QSARWindow: View {
    static let id = "qsar-studio"

    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AppStorage("ui.qsarSidebarWidth") private var sidebarWidth: Double = 260.0
    @State private var showSidebar: Bool = true

    private var qsar: QSARState { viewModel.qsar }

    var body: some View {
        @Bindable var qsarBindable = viewModel.qsar

        HStack(spacing: 0) {
            if showSidebar {
                sidebar
                    .frame(width: min(max(sidebarWidth, 210), 340))
                    .background(DS.Color.sidebarSurface)
                Divider()
            }

            VStack(spacing: 0) {
                mainWorkspace
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                Divider()
                statusBar
            }
        }
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button {
                    withAnimation(DS.Motion.respecting(reduceMotion, DS.Motion.snappy)) { showSidebar.toggle() }
                } label: {
                    Image(systemName: "sidebar.left")
                }
                .help("Toggle Sidebar")
            }

            ToolbarItem(placement: .principal) {
                Picker("Section", selection: $qsarBindable.activeTab) {
                    ForEach(QSARStudioTab.allCases) { tab in
                        Label(tab.rawValue, systemImage: tab.icon).tag(tab)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 440)
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    Button { qsar.activeFetchSheet = .chembl } label: {
                        Label("Fetch from ChEMBL…", systemImage: "globe.europe.africa")
                    }
                    Button { qsar.activeFetchSheet = .wikipedia } label: {
                        Label("Fetch from Wikipedia…", systemImage: "book.pages")
                    }
                    Button { qsar.activeFetchSheet = .moleculeNet } label: {
                        Label("MoleculeNet Benchmarks…", systemImage: "shippingbox")
                    }
                    Divider()
                    Button { qsar.activeFetchSheet = .ligandDatabase } label: {
                        Label("Import from Ligand Database…", systemImage: "cylinder.split.1x2")
                    }
                    Button { qsar.activeFetchSheet = .csvImport } label: {
                        Label("Import SDF / SMI / TSV / CSV…", systemImage: "externaldrive.badge.plus")
                    }
                } label: {
                    Label("Add Dataset", systemImage: "plus")
                }

                Menu {
                    Button { qsar.loadModelPanel() } label: {
                        Label("Load QSAR Model…", systemImage: "folder")
                    }
                    Button { qsar.saveSelectedModelPanel() } label: {
                        Label("Save Selected Model…", systemImage: "square.and.arrow.down")
                    }
                    .disabled(qsar.selectedModel == nil)
                } label: {
                    Label("Model", systemImage: "cube.transparent")
                }
            }
        }
        .sheet(item: $qsarBindable.activeFetchSheet) { kind in
            QSARFetchSheet(kind: kind)
                .environment(viewModel)
        }
        .navigationSubtitle(windowSubtitle)
    }

    private var windowSubtitle: String {
        if let ds = qsar.selectedDataset {
            return "\(ds.name) · \(ds.compounds.count) compounds · \(qsar.catalog.count) cchem descriptors"
        }
        return "\(qsar.catalog.count) cchem molecular descriptors ready"
    }

    // MARK: - Sidebar

    private var sidebar: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                // Quick acquisition
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    Text("FETCH & IMPORT")
                        .font(DS.Font.eyebrow)
                        .foregroundStyle(.secondary)
                        .tracking(0.6)

                    sidebarFetchButton("ChEMBL Bioactivities", icon: "globe.europe.africa", kind: .chembl)
                    sidebarFetchButton("Wikipedia Chembox", icon: "book.pages", kind: .wikipedia)
                    sidebarFetchButton("MoleculeNet Benchmarks", icon: "shippingbox", kind: .moleculeNet)
                    sidebarFetchButton("Druse Ligand Database", icon: "cylinder.split.1x2", kind: .ligandDatabase)
                    sidebarFetchButton("SDF / SMI / TSV / CSV", icon: "externaldrive.badge.plus", kind: .csvImport)
                }

                Divider()

                // Datasets
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    HStack {
                        Text("DATASETS")
                            .font(DS.Font.eyebrow)
                            .foregroundStyle(.secondary)
                            .tracking(0.6)
                        Spacer()
                        Text("\(qsar.datasets.count)")
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.tertiary)
                    }

                    if qsar.datasets.isEmpty {
                        Text("No datasets loaded yet.")
                            .font(DS.Font.caption)
                            .foregroundStyle(.tertiary)
                            .padding(.vertical, 4)
                    } else {
                        ForEach(qsar.datasets) { ds in
                            let isSelected = qsar.selectedDataset?.id == ds.id
                            Button {
                                qsar.selectedDatasetID = ds.id
                                qsar.invalidateDescriptorCache()
                            } label: {
                                HStack(spacing: DS.Space.s) {
                                    Image(systemName: ds.source.icon)
                                        .font(.caption)
                                        .foregroundStyle(isSelected ? DS.Color.accent : .secondary)
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(ds.name)
                                            .font(DS.Font.label.weight(isSelected ? .semibold : .regular))
                                            .lineLimit(1)
                                        Text("\(ds.compounds.count) mols · \(ds.targetName)")
                                            .font(DS.Font.caption)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(1)
                                    }
                                    Spacer()
                                }
                                .padding(.horizontal, DS.Space.s)
                                .padding(.vertical, DS.Space.xs)
                                .background(
                                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                        .fill(isSelected ? DS.Color.accentSoft : .clear)
                                )
                            }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button("Remove Dataset", role: .destructive) {
                                    qsar.removeDataset(id: ds.id)
                                }
                            }
                        }
                    }
                }

                Divider()

                // Trained Models
                VStack(alignment: .leading, spacing: DS.Space.xs) {
                    HStack {
                        Text("TRAINED MODELS")
                            .font(DS.Font.eyebrow)
                            .foregroundStyle(.secondary)
                            .tracking(0.6)
                        Spacer()
                        Text("\(qsar.trainedModels.count)")
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.tertiary)
                    }

                    if qsar.trainedModels.isEmpty {
                        Text("Train a model to inspect metrics and run predictions.")
                            .font(DS.Font.caption)
                            .foregroundStyle(.tertiary)
                            .padding(.vertical, 4)
                    } else {
                        ForEach(qsar.trainedModels) { model in
                            let isSelected = qsar.selectedModel?.id == model.id
                            Button {
                                qsar.selectedModelID = model.id
                                if qsar.activeTab == .dataset || qsar.activeTab == .descriptors {
                                    qsar.activeTab = .train
                                }
                            } label: {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: DS.Space.xs) {
                                        Text(model.hyperparameters.modelKind.shortName)
                                            .font(DS.Font.caption.weight(.semibold))
                                            .padding(.horizontal, 4)
                                            .padding(.vertical, 1)
                                            .background(DS.Color.accentSoft, in: RoundedRectangle(cornerRadius: 3))
                                        Text(model.name)
                                            .font(DS.Font.label.weight(isSelected ? .semibold : .regular))
                                            .lineLimit(1)
                                    }
                                    HStack(spacing: DS.Space.s) {
                                        if let auc = model.testMetrics.rocAuc ?? model.cvMetrics.rocAuc {
                                            Text(String(format: "AUC %.3f", auc))
                                        } else if model.cvMetrics.sampleCount > 0 {
                                            Text(String(format: "Q² %.3f", model.cvMetrics.r2))
                                        }
                                        if model.testMetrics.sampleCount > 0 {
                                            Text(String(format: "Test R² %.3f", model.testMetrics.r2))
                                        }
                                    }
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, DS.Space.s)
                                .padding(.vertical, DS.Space.xs)
                                .background(
                                    RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                                        .fill(isSelected ? DS.Color.accentSoft : .clear)
                                )
                            }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button("Save Model…") {
                                    qsar.selectedModelID = model.id
                                    qsar.saveSelectedModelPanel()
                                }
                                Button("Remove Model", role: .destructive) {
                                    qsar.removeModel(id: model.id)
                                }
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, DS.Space.l)
            .padding(.vertical, DS.Space.m)
        }
    }

    private func sidebarFetchButton(_ title: String, icon: String, kind: QSARFetchSheetKind) -> some View {
        Button {
            qsar.activeFetchSheet = kind
        } label: {
            HStack(spacing: DS.Space.s) {
                Image(systemName: icon)
                    .frame(width: 16)
                    .foregroundStyle(DS.Color.accent)
                Text(title)
                    .font(DS.Font.label)
                Spacer()
                Image(systemName: "chevron.right")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, DS.Space.s)
            .padding(.vertical, 5)
            .background(DS.Color.controlFill, in: RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
        }
        .buttonStyle(.plain)
    }

    // MARK: - Main Workspace

    @ViewBuilder
    private var mainWorkspace: some View {
        switch qsar.activeTab {
        case .dataset:
            QSARDatasetTabView()
        case .descriptors:
            QSARDescriptorsTabView()
        case .train:
            QSARTrainTabView()
        case .predict:
            QSARPredictTabView()
        }
    }

    // MARK: - Status Bar

    private var statusBar: some View {
        HStack(spacing: DS.Space.m) {
            if qsar.isBusy {
                QSARSpinnerRing(size: 13, lineWidth: 2)
                QSARProgressBar(progress: qsar.progressValue, height: 5)
                    .frame(width: 110)
                if let prog = qsar.progressValue {
                    Text("\(Int((min(max(prog, 0), 1) * 100).rounded()))%")
                        .font(DS.Font.monoSmall.weight(.semibold))
                        .foregroundStyle(DS.Color.accent)
                        .monospacedDigit()
                }
                Text(qsar.statusMessage)
                    .font(DS.Font.caption)
                    .lineLimit(1)
                Button("Cancel") { qsar.cancelActiveTask() }
                    .controlSize(.mini)
            } else if let err = qsar.errorMessage {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(DS.Color.danger)
                Text(err)
                    .font(DS.Font.caption)
                    .foregroundStyle(DS.Color.danger)
                    .lineLimit(1)
                Button("Dismiss") { qsar.errorMessage = nil }
                    .controlSize(.mini)
            } else {
                Circle()
                    .fill(DS.Color.success)
                    .frame(width: 7, height: 7)
                Text(qsar.statusMessage.isEmpty ? "Ready — cchem native engine (\(qsar.catalog.count) descriptors)" : qsar.statusMessage)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer()

            Text("\(qsar.featureSpec.summary(cchemCount: qsar.selectedDescriptorIndices.count)) · \(qsar.totalActiveFeatureCount) features")
                .font(DS.Font.monoSmall)
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, DS.Space.l)
        .padding(.vertical, DS.Space.s)
        .background(.bar)
    }
}

// ============================================================================
// MARK: - Tab 1: Dataset Explorer
// ============================================================================

private struct QSARDatasetTabView: View {
    @Environment(AppViewModel.self) private var viewModel
    @State private var searchText: String = ""
    @State private var selectedCompoundID: UUID?

    private var qsar: QSARState { viewModel.qsar }

    var body: some View {
        if let dataset = qsar.selectedDataset {
            let filtered = filterCompounds(dataset.compounds)
            let selectedComp = filtered.first { $0.id == selectedCompoundID } ?? filtered.first

            VStack(spacing: 0) {
                // Header summary strip
                HStack(spacing: DS.Space.l) {
                    metricCard("Compounds", value: "\(dataset.compounds.count)", sub: dataset.source.rawValue)
                    metricCard("Target", value: dataset.targetName, sub: dataset.isBinary ? "Binary (0/1)" : dataset.targetUnits)
                    if let range = dataset.targetRange {
                        metricCard("Mean / Range",
                                   value: String(format: "%.2f", range.mean),
                                   sub: String(format: "%.2f … %.2f", range.min, range.max))
                    }
                    metricCard("Murcko Scaffolds",
                               value: "\(dataset.uniqueScaffoldCount)",
                               sub: "via cchem")

                    Spacer()

                    VStack(alignment: .trailing, spacing: DS.Space.xs) {
                        Button {
                            qsar.activeTab = .train
                        } label: {
                            Label("Configure & Train QSAR", systemImage: "cpu")
                        }
                        .buttonStyle(.borderedProminent)

                        Button {
                            let top = Array(dataset.compounds.sorted { $0.targetValue > $1.targetValue }.prefix(50))
                            _ = qsar.sendCompoundsToLigandDatabase(top, viewModel: viewModel, datasetTag: dataset.name)
                        } label: {
                            Label("Send Top 50 to Ligand DB", systemImage: "arrow.up.right.square")
                        }
                        .controlSize(.small)
                    }
                }
                .padding(DS.Space.l)

                Divider()

                HStack(spacing: 0) {
                    // Left: compound table + search
                    VStack(spacing: 0) {
                        HStack {
                            Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                            TextField("Filter by name, SMILES, or scaffold…", text: $searchText)
                                .textFieldStyle(.plain)
                            if !searchText.isEmpty {
                                Button { searchText = "" } label: {
                                    Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                            Text("\(filtered.count) shown")
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, DS.Space.m)
                        .padding(.vertical, DS.Space.s)

                        Divider()

                        Table(filtered, selection: $selectedCompoundID) {
                            TableColumn("Compound") { c in
                                Text(c.name).font(DS.Font.label).lineLimit(1)
                            }
                            .width(min: 110, ideal: 160)

                            TableColumn(dataset.targetName) { c in
                                Text(String(format: "%.3f", c.targetValue))
                                    .font(DS.Font.mono)
                                    .foregroundStyle(DS.Color.accent)
                            }
                            .width(min: 75, ideal: 95)

                            TableColumn("Canonical SMILES") { c in
                                Text(c.canonicalSMILES)
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            .width(min: 180, ideal: 260)

                            TableColumn("Murcko Scaffold") { c in
                                Text(c.scaffoldSMILES.isEmpty ? "—" : c.scaffoldSMILES)
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.tertiary)
                                    .lineLimit(1)
                            }
                            .width(min: 120, ideal: 180)
                        }
                    }

                    Divider()

                    // Right: target histogram + 2D compound inspector
                    ScrollView {
                        VStack(alignment: .leading, spacing: DS.Space.l) {
                            targetDistributionChart(dataset: dataset)

                            if let comp = selectedComp {
                                Divider()
                                Text("SELECTED COMPOUND")
                                    .font(DS.Font.eyebrow)
                                    .foregroundStyle(.secondary)
                                    .tracking(0.6)

                                LigandDepictionView(smiles: comp.canonicalSMILES)
                                    .frame(height: 170)
                                    .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m))

                                VStack(alignment: .leading, spacing: 4) {
                                    Text(comp.name)
                                        .font(DS.Font.sectionTitle)
                                    Text("\(dataset.targetName): \(String(format: "%.4g", comp.targetValue)) \(dataset.targetUnits)")
                                        .font(DS.Font.mono)
                                        .foregroundStyle(DS.Color.accent)
                                    if !comp.sourceID.isEmpty {
                                        Text("Source: \(comp.sourceID)")
                                            .font(DS.Font.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                    if !comp.extraInfo.isEmpty {
                                        Text(comp.extraInfo)
                                            .font(DS.Font.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(comp.canonicalSMILES)
                                        .font(DS.Font.monoSmall)
                                        .foregroundStyle(.tertiary)
                                        .textSelection(.enabled)
                                }

                                Button {
                                    _ = qsar.sendCompoundsToLigandDatabase([comp], viewModel: viewModel, datasetTag: dataset.name)
                                } label: {
                                    Label("Add to Ligand Database", systemImage: "plus.circle")
                                        .frame(maxWidth: .infinity)
                                }
                                .controlSize(.small)
                            }
                        }
                        .padding(DS.Space.l)
                    }
                    .frame(width: 310)
                }
            }
        } else {
            emptyWelcome
        }
    }

    private func filterCompounds(_ all: [QSARCompound]) -> [QSARCompound] {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return all }
        return all.filter {
            $0.name.lowercased().contains(q) ||
            $0.canonicalSMILES.lowercased().contains(q) ||
            $0.scaffoldSMILES.lowercased().contains(q) ||
            $0.sourceID.lowercased().contains(q)
        }
    }

    private var emptyWelcome: some View {
        VStack(spacing: DS.Space.xl) {
            DSEmptyState(
                "QSAR Studio · \(qsar.catalog.count) cchem Descriptors",
                systemImage: "waveform.path.ecg.rectangle",
                description: "Fetch curated bioactivity sets from ChEMBL, extract Wikipedia Chembox/Drugbox properties, load MoleculeNet benchmarks, or import from Druse's Ligand Database."
            ) {
                VStack(spacing: DS.Space.s) {
                    HStack {
                        Button { qsar.activeFetchSheet = .chembl } label: {
                            Label("ChEMBL…", systemImage: "globe.europe.africa")
                        }
                        .buttonStyle(.borderedProminent)

                        Button { qsar.activeFetchSheet = .wikipedia } label: {
                            Label("Wikipedia…", systemImage: "book.pages")
                        }

                        Button { qsar.activeFetchSheet = .moleculeNet } label: {
                            Label("MoleculeNet…", systemImage: "shippingbox")
                        }
                    }
                    HStack {
                        Button { qsar.activeFetchSheet = .csvImport } label: {
                            Label("SDF / SMI / TSV / CSV…", systemImage: "externaldrive.badge.plus")
                        }

                        Button { qsar.activeFetchSheet = .ligandDatabase } label: {
                            Label("Ligand Database…", systemImage: "cylinder.split.1x2")
                        }
                    }
                }
                .controlSize(.small)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func metricCard(_ title: String, value: String, sub: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title.uppercased())
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
            Text(value)
                .font(DS.Font.metric)
                .lineLimit(1)
            Text(sub)
                .font(DS.Font.caption)
                .foregroundStyle(.tertiary)
                .lineLimit(1)
        }
        .padding(.horizontal, DS.Space.m)
        .padding(.vertical, DS.Space.s)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
    }

    private func targetDistributionChart(dataset: QSARDataset) -> some View {
        let bins = makeHistogramBins(values: dataset.compounds.map(\.targetValue), binCount: dataset.isBinary ? 2 : 14)
        return VStack(alignment: .leading, spacing: DS.Space.s) {
            Text("TARGET DISTRIBUTION")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
                .tracking(0.6)

            Chart(bins) { bin in
                BarMark(
                    x: .value("Value", bin.mid),
                    y: .value("Count", bin.count)
                )
                .foregroundStyle(DS.Color.accent.gradient)
                .cornerRadius(2)
            }
            .chartYAxisLabel("Count")
            .frame(height: 135)
        }
    }

    private struct HistBin: Identifiable {
        let id: Int
        let mid: Double
        let count: Int
    }

    private func makeHistogramBins(values: [Double], binCount: Int) -> [HistBin] {
        let finite = values.filter(\.isFinite)
        guard let lo = finite.min(), let hi = finite.max(), !finite.isEmpty else { return [] }
        if hi - lo < 1e-9 {
            return [HistBin(id: 0, mid: lo, count: finite.count)]
        }
        let nBins = max(2, binCount)
        var counts = [Int](repeating: 0, count: nBins)
        let width = (hi - lo) / Double(nBins)
        for v in finite {
            let idx = min(nBins - 1, max(0, Int((v - lo) / width)))
            counts[idx] += 1
        }
        return (0..<nBins).map { i in
            HistBin(id: i, mid: lo + (Double(i) + 0.5) * width, count: counts[i])
        }
    }
}

// ============================================================================
// MARK: - Tab 2: cchem Descriptors Explorer (3,824+)
// ============================================================================

private struct QSARDescriptorsTabView: View {
    @Environment(AppViewModel.self) private var viewModel
    @State private var searchText: String = ""
    @State private var filterCategory: String? = nil

    private var qsar: QSARState { viewModel.qsar }

    private var filteredCatalog: [QSARDescriptorMeta] {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return qsar.catalog.filter { meta in
            if let cat = filterCategory, meta.category != cat { return false }
            if q.isEmpty { return true }
            return meta.name.lowercased().contains(q) ||
                   meta.description.lowercased().contains(q) ||
                   meta.category.lowercased().contains(q)
        }
    }

    var body: some View {
        @Bindable var q = viewModel.qsar

        VStack(spacing: 0) {
            // Header
            HStack(spacing: DS.Space.m) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Molecular Features: cchem Descriptors & Structural Fingerprints")
                        .font(DS.Font.stepTitle)
                    Text("\(qsar.featureSpec.summary(cchemCount: qsar.selectedDescriptorIndices.count)) — \(qsar.totalActiveFeatureCount) total features ready.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
                Spacer()

                Button("Select All cchem") { qsar.selectAllCategories() }
                Button("Clear cchem") { qsar.clearAllCategories() }

                Button {
                    Task { _ = await qsar.computeDescriptorsForSelectedDataset() }
                } label: {
                    Label("Compute Matrix", systemImage: "bolt.fill")
                }
                .buttonStyle(.borderedProminent)
                .disabled(qsar.selectedDataset == nil || qsar.isBusy)

                Button {
                    qsar.exportDescriptorsCSVPanel()
                } label: {
                    Label("Export CSV…", systemImage: "square.and.arrow.up")
                }
                .disabled(qsar.cachedMatrix == nil)
            }
            .padding(DS.Space.l)

            // Recommended Method Banner
            HStack(spacing: DS.Space.m) {
                Image(systemName: "sparkles")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Color.accentColor)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: DS.Space.s) {
                        Text("Recommended Method:")
                            .font(DS.Font.label.weight(.semibold))
                        Text(qsar.recommendedTitle)
                            .font(DS.Font.label.weight(.medium))
                            .foregroundStyle(Color.accentColor)
                        if qsar.isUsingRecommendedSpec {
                            Text("Active")
                                .font(DS.Font.caption.weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1)
                                .background(Color.accentColor.opacity(0.15), in: Capsule())
                                .foregroundStyle(Color.accentColor)
                        }
                    }
                    Text(qsar.recommendedRationale)
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                Spacer()
                if !qsar.isUsingRecommendedSpec {
                    Button("Apply Recommended") {
                        qsar.applyRecommendedMethod()
                    }
                    .controlSize(.small)
                    .buttonStyle(.borderedProminent)
                }
            }
            .padding(.horizontal, DS.Space.m)
            .padding(.vertical, DS.Space.s)
            .background(Color.accentColor.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.accentColor.opacity(0.22), lineWidth: 1))
            .padding(.horizontal, DS.Space.l)
            .padding(.bottom, DS.Space.m)

            // Feature Source Checkboxes + Presets Bar
            VStack(alignment: .leading, spacing: DS.Space.s) {
                HStack(spacing: DS.Space.l) {
                    Toggle("WaveFP (Kuramoto Wave)", isOn: $q.featureSpec.useWaveFP)
                        .toggleStyle(.checkbox)
                        .font(DS.Font.label.weight(.medium))
                        .help("Original pure-C multi-octave Kuramoto harmonic wave interference fingerprint")
                        .onChange(of: q.featureSpec.useWaveFP) { _, _ in qsar.invalidateDescriptorCache() }

                    if q.featureSpec.useWaveFP {
                        Picker("Wave Radius", selection: $q.featureSpec.waveRadius) {
                            Text("r=2").tag(2)
                            Text("r=3").tag(3)
                        }
                        .labelsHidden()
                        .frame(width: 64)
                        .onChange(of: q.featureSpec.waveRadius) { _, _ in qsar.invalidateDescriptorCache() }

                        Picker("Wave Channels", selection: $q.featureSpec.waveChannels) {
                            Text("\((q.featureSpec.waveRadius + 1) * 128)d (fast)").tag(64)
                            Text("\((q.featureSpec.waveRadius + 1) * 256)d (full)").tag(128)
                        }
                        .labelsHidden()
                        .frame(width: 108)
                        .onChange(of: q.featureSpec.waveChannels) { _, _ in qsar.invalidateDescriptorCache() }
                    }

                    Toggle("Autocorr2D (310)", isOn: $q.featureSpec.useAutocorr2D)
                        .toggleStyle(.checkbox)
                        .font(DS.Font.label.weight(.medium))
                        .help("Bit-parallel 2D property autocorrelations: Broto-Moreau ATS/ATSC, Moran MATS, Geary GATS")
                        .onChange(of: q.featureSpec.useAutocorr2D) { _, _ in qsar.invalidateDescriptorCache() }

                    Toggle("PharmFP / FCFP4 (1024)", isOn: $q.featureSpec.usePharmFP)
                        .toggleStyle(.checkbox)
                        .font(DS.Font.label.weight(.medium))
                        .help("Pure-C circular pharmacophore fingerprint seeded with HBD/HBA/Pos/Neg/Lipophilic/Halogen/Aromatic roles")
                        .onChange(of: q.featureSpec.usePharmFP) { _, _ in qsar.invalidateDescriptorCache() }

                    Spacer()

                    HStack(spacing: DS.Space.xs) {
                        Text("Presets:").font(DS.Font.caption).foregroundStyle(.secondary)
                        Button {
                            qsar.applyRecommendedMethod()
                        } label: {
                            Label("Best", systemImage: "sparkles")
                        }
                        .controlSize(.small)
                        .buttonStyle(.borderedProminent)
                        Button("Wave+AC2D") { qsar.applyFeaturePreset(.waveAutocorr) }.controlSize(.small)
                        Button("cchem") { qsar.applyFeaturePreset(.cchemOnly) }.controlSize(.small)
                        Button("ECFP+MACCS") { qsar.applyFeaturePreset(.fingerprintsOnly) }.controlSize(.small)
                        Button("Hybrid") { qsar.applyFeaturePreset(.hybrid) }.controlSize(.small)
                    }
                }

                HStack(spacing: DS.Space.l) {
                    Toggle("cchem Descriptors (\(qsar.selectedDescriptorIndices.count))", isOn: $q.featureSpec.useCchemDescriptors)
                        .toggleStyle(.checkbox)
                        .font(DS.Font.label.weight(.medium))
                        .onChange(of: q.featureSpec.useCchemDescriptors) { _, _ in qsar.invalidateDescriptorCache() }

                    Toggle("Morgan Fingerprints", isOn: $q.featureSpec.useMorganECFP)
                        .toggleStyle(.checkbox)
                        .font(DS.Font.label.weight(.medium))
                        .onChange(of: q.featureSpec.useMorganECFP) { _, _ in qsar.invalidateDescriptorCache() }

                    if q.featureSpec.useMorganECFP {
                        Picker("Radius", selection: $q.featureSpec.morganRadius) {
                            Text("ECFP4 (r=2)").tag(2)
                            Text("ECFP6 (r=3)").tag(3)
                        }
                        .labelsHidden()
                        .frame(width: 110)
                        .onChange(of: q.featureSpec.morganRadius) { _, _ in qsar.invalidateDescriptorCache() }

                        Picker("Bits", selection: $q.featureSpec.morganBits) {
                            Text("1024 bits").tag(1024)
                            Text("2048 bits").tag(2048)
                        }
                        .labelsHidden()
                        .frame(width: 96)
                        .onChange(of: q.featureSpec.morganBits) { _, _ in qsar.invalidateDescriptorCache() }
                    }

                    Toggle("MACCS Keys (166)", isOn: $q.featureSpec.useMACCS)
                        .toggleStyle(.checkbox)
                        .font(DS.Font.label.weight(.medium))
                        .onChange(of: q.featureSpec.useMACCS) { _, _ in qsar.invalidateDescriptorCache() }

                    Spacer()
                }
            }
            .padding(.horizontal, DS.Space.l)
            .padding(.bottom, DS.Space.m)

            Divider()

            HStack(spacing: 0) {
                // Left: category toggles
                ScrollView {
                    VStack(alignment: .leading, spacing: DS.Space.xs) {
                        Button {
                            filterCategory = nil
                        } label: {
                            HStack {
                                Text("All Categories")
                                    .font(DS.Font.label.weight(filterCategory == nil ? .semibold : .regular))
                                Spacer()
                                Text("\(qsar.catalog.count)")
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.horizontal, DS.Space.s)
                            .padding(.vertical, 5)
                            .background(filterCategory == nil ? DS.Color.accentSoft : .clear,
                                        in: RoundedRectangle(cornerRadius: DS.Radius.s))
                        }
                        .buttonStyle(.plain)

                        Divider().padding(.vertical, 4)

                        ForEach(qsar.categories, id: \.self) { cat in
                            let totalInCat = qsar.descriptors(in: cat).count
                            let enabled = qsar.selectedCategories.contains(cat)
                            let isFocused = filterCategory == cat

                            HStack(spacing: DS.Space.s) {
                                Toggle("", isOn: Binding(
                                    get: { enabled },
                                    set: { on in
                                        if on { qsar.selectedCategories.insert(cat) }
                                        else { qsar.selectedCategories.remove(cat) }
                                        qsar.invalidateDescriptorCache()
                                    }
                                ))
                                .labelsHidden()
                                .toggleStyle(.checkbox)

                                Button {
                                    filterCategory = isFocused ? nil : cat
                                } label: {
                                    HStack {
                                        Text(cat.capitalized)
                                            .font(DS.Font.label.weight(isFocused ? .semibold : .regular))
                                        Spacer()
                                        Text("\(qsar.countSelected(in: cat))/\(totalInCat)")
                                            .font(DS.Font.monoSmall)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.horizontal, DS.Space.s)
                            .padding(.vertical, 4)
                            .background(isFocused ? DS.Color.accentSoft : .clear,
                                        in: RoundedRectangle(cornerRadius: DS.Radius.s))
                        }
                    }
                    .padding(DS.Space.m)
                }
                .frame(width: 240)

                Divider()

                // Right: descriptor browser
                VStack(spacing: 0) {
                    HStack {
                        Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                        TextField("Search descriptors (e.g. BCUT, EState, TPSA, LogD, VSA, ATS, MQN)…", text: $searchText)
                            .textFieldStyle(.plain)
                        Text("\(filteredCatalog.count) descriptors")
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, DS.Space.m)
                    .padding(.vertical, DS.Space.s)

                    Divider()

                    List(filteredCatalog) { meta in
                        let isIncluded = qsar.selectedCategories.contains(meta.category) &&
                            !qsar.customExcludedDescriptorIDs.contains(meta.id)
                        HStack(spacing: DS.Space.m) {
                            Toggle("", isOn: Binding(
                                get: { isIncluded },
                                set: { on in
                                    if on {
                                        qsar.selectedCategories.insert(meta.category)
                                        qsar.customExcludedDescriptorIDs.remove(meta.id)
                                    } else {
                                        qsar.customExcludedDescriptorIDs.insert(meta.id)
                                    }
                                    qsar.invalidateDescriptorCache()
                                }
                            ))
                            .labelsHidden()
                            .toggleStyle(.checkbox)

                            Text(meta.name)
                                .font(DS.Font.mono)
                                .frame(width: 190, alignment: .leading)
                                .lineLimit(1)

                            Text(meta.category)
                                .font(DS.Font.caption)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(DS.Color.controlFill, in: RoundedRectangle(cornerRadius: 4))
                                .frame(width: 110, alignment: .leading)

                            Text(meta.isInteger ? "int" : "float")
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.tertiary)
                                .frame(width: 36, alignment: .leading)

                            Text(meta.description)
                                .font(DS.Font.secondary)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                    }
                    .listStyle(.inset)
                }
            }
        }
    }
}

// ============================================================================
// MARK: - Tab 3: Train & Validate Dashboard
// ============================================================================

private struct QSARTrainTabView: View {
    @Environment(AppViewModel.self) private var viewModel
    @State private var stage: TrainStage = .configure
    @State private var plotMode: PlotMode = .trainTest
    @State private var moleculeFilter: MoleculeFilter = .all
    @State private var selectedValidationID: UUID?

    enum TrainStage: String, CaseIterable, Identifiable {
        case configure = "Configure"
        case results = "Training & Results"
        var id: String { rawValue }
    }

    enum PlotMode: String, CaseIterable, Identifiable {
        case trainTest = "Train & Test"
        case crossValidation = "CV Out-of-Fold"
        var id: String { rawValue }
    }

    enum MoleculeFilter: String, CaseIterable, Identifiable {
        case all = "All"
        case test = "Test Set"
        case outOfDomain = "Out of Domain"
        var id: String { rawValue }
    }

    private var qsar: QSARState { viewModel.qsar }

    var body: some View {
        VStack(spacing: 0) {
            stageHeaderBar
            Divider()

            Group {
                switch stage {
                case .configure:
                    configurationWorkspace
                case .results:
                    evaluationWorkspace
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .onAppear {
            if qsar.isBusy || qsar.selectedModel != nil {
                stage = .results
            }
        }
        .onChange(of: qsar.isBusy) { _, busy in
            if busy { stage = .results }
        }
        .onChange(of: qsar.selectedModelID) { _, newID in
            if newID != nil {
                selectedValidationID = nil
                stage = .results
            }
        }
    }

    // MARK: Top Stage Header Bar

    private var stageHeaderBar: some View {
        @Bindable var q = viewModel.qsar

        return HStack(spacing: DS.Space.l) {
            Picker("Stage", selection: $stage) {
                ForEach(TrainStage.allCases) { s in
                    Text(s.rawValue).tag(s)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 240)

            if stage == .configure {
                Divider().frame(height: 18)

                Picker("Mode", selection: $q.trainingMode) {
                    ForEach(QSARTrainingMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 230)

                if let ds = qsar.selectedDataset {
                    HStack(spacing: 6) {
                        Circle().fill(DS.Color.accent).frame(width: 6, height: 6)
                        Text("\(ds.name) · \(ds.compounds.count) mols")
                            .font(DS.Font.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                } else {
                    Text("Load a dataset from the sidebar to train")
                        .font(DS.Font.caption)
                        .foregroundStyle(.tertiary)
                }

                Spacer()

                if q.trainingMode == .custom {
                    Button {
                        stage = .results
                        benchmarkAllModels()
                    } label: {
                        Label("Benchmark All (\(QSARModelKind.allCases.count))", systemImage: "chart.bar.xaxis")
                    }
                    .controlSize(.regular)
                    .disabled(qsar.selectedDataset == nil || qsar.isBusy)
                }

                Button {
                    stage = .results
                    qsar.trainCurrentModel()
                } label: {
                    if q.trainingMode == .auto {
                        Label("Auto-Train Best QSAR", systemImage: "sparkles")
                    } else {
                        Label("Train \(q.hyperparameters.modelKind.shortName) Model", systemImage: "play.fill")
                    }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
                .disabled(qsar.selectedDataset == nil || qsar.isBusy || (q.trainingMode == .auto && q.autoSearchConfig.enabledCandidateCount == 0))
            } else {
                Spacer()

                if qsar.isBusy {
                    Button("Cancel Training", role: .destructive) {
                        qsar.cancelActiveTask()
                    }
                    .controlSize(.regular)
                } else {
                    Button {
                        stage = .configure
                    } label: {
                        Label("Configure & Retrain", systemImage: "slider.horizontal.3")
                    }
                    .controlSize(.regular)

                    if qsar.selectedModel != nil {
                        Button {
                            qsar.activeTab = .predict
                        } label: {
                            Label("Use for Prediction", systemImage: "wand.and.stars")
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.regular)
                    }
                }
            }
        }
        .padding(.horizontal, DS.Space.xl)
        .padding(.vertical, DS.Space.m)
        .background(.bar)
    }

    // MARK: Stage 1 — Full-Width Configuration Workspace

    private var configurationWorkspace: some View {
        @Bindable var q = viewModel.qsar

        return ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.l) {
                if q.trainingMode == .auto {
                    HStack(alignment: .top, spacing: DS.Space.xl) {
                        autoSearchCard
                            .frame(maxWidth: .infinity, alignment: .topLeading)
                        validationCard
                            .frame(maxWidth: .infinity, alignment: .topLeading)
                    }
                } else {
                    HStack(alignment: .top, spacing: DS.Space.xl) {
                        // Left Column: Model & Features
                        modelAndFeaturesCard
                            .frame(maxWidth: .infinity, alignment: .topLeading)

                        // Right Column: Validation + Filtering + Hyperparameters
                        VStack(alignment: .leading, spacing: DS.Space.l) {
                            validationCard
                            hyperparametersCard
                        }
                        .frame(maxWidth: .infinity, alignment: .topLeading)
                    }
                }
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.l)
        }
    }

    private func configCard<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.m) {
            content()
        }
        .padding(DS.Space.l)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
    }

    private var autoSearchCard: some View {
        @Bindable var q = viewModel.qsar

        return configCard {
            Label("Automatic Best-R² Search", systemImage: "sparkles")
                .font(DS.Font.sectionTitle)
                .foregroundStyle(DS.Color.accent)

            Text("Tests up to 6 descriptor & fingerprint combinations strictly on \(max(2, q.hyperparameters.cvFolds))-fold CV (zero test leakage), refines the top \(q.autoSearchConfig.refineTopK) with 3× Metal GPU Ensemble, and keeps the highest CV \(qsar.selectedDataset?.isBinary == true ? "ROC-AUC" : "Q² / R²").")
                .font(DS.Font.secondary)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Divider()

            Text("CANDIDATE FEATURE SETS (\(q.autoSearchConfig.enabledCandidateCount) ENABLED)")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
                .tracking(0.6)

            LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.m), GridItem(.flexible(), spacing: DS.Space.m)],
                      alignment: .leading, spacing: DS.Space.s) {
                Toggle("cchem Descriptors (\(qsar.selectedDescriptorIndices.count))", isOn: $q.autoSearchConfig.includeCchem)
                Toggle("WaveFP + Autocorr2D (pure C)", isOn: $q.autoSearchConfig.includeWaveAutocorr)
                Toggle("ECFP4 + PharmFP / FCFP4", isOn: $q.autoSearchConfig.includePharmAndECFP)
                Toggle("WaveFP + Autocorr2D + ECFP4", isOn: $q.autoSearchConfig.includeWaveECFP)
                Toggle("Hybrid (cchem + ECFP4 + MACCS)", isOn: $q.autoSearchConfig.includeHybrid)
                Toggle("Full Fusion (all blocks)", isOn: $q.autoSearchConfig.includeFullFusion)
            }
            .font(DS.Font.label)

            Divider()

            HStack(spacing: DS.Space.xl) {
                Stepper("Refine Top-\(q.autoSearchConfig.refineTopK) (3× GPU)", value: $q.autoSearchConfig.refineTopK, in: 1...3)
                    .font(DS.Font.label)
                Toggle("Test Linear Leaves (high-R² reg.)", isOn: $q.autoSearchConfig.testLinearLeaves)
                    .font(DS.Font.label)
            }
        }
    }

    private var modelAndFeaturesCard: some View {
        @Bindable var q = viewModel.qsar

        return configCard {
            // Algorithm section
            VStack(alignment: .leading, spacing: DS.Space.xs) {
                Text("MODEL CONFIGURATION")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                    .tracking(0.6)

                HStack(spacing: DS.Space.m) {
                    Text("Algorithm")
                        .font(DS.Font.label.weight(.medium))
                    Picker("Algorithm", selection: Binding(
                        get: { q.hyperparameters.modelKind },
                        set: { newKind in q.hyperparameters.applyDefaults(for: newKind) }
                    )) {
                        ForEach(QSARModelKind.allCases) { kind in
                            Text(kind.title).tag(kind)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 260)
                    Spacer()
                }

                Text(q.hyperparameters.modelKind.summary)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Divider()

            // Features section
            VStack(alignment: .leading, spacing: DS.Space.s) {
                HStack {
                    Text("FEATURES")
                        .font(DS.Font.eyebrow)
                        .foregroundStyle(.secondary)
                        .tracking(0.6)
                    Spacer()
                    Button {
                        qsar.applyRecommendedMethod()
                    } label: {
                        Label(qsar.isUsingRecommendedSpec ? "Best Active" : "Use Best", systemImage: "sparkles")
                    }
                    .controlSize(.mini)
                    .buttonStyle(.borderedProminent)
                    .disabled(qsar.isUsingRecommendedSpec)
                }

                Text(qsar.recommendedRationale)
                    .font(DS.Font.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                // WaveFP row
                HStack(spacing: DS.Space.m) {
                    Toggle("\(q.featureSpec.useWaveFP ? q.featureSpec.waveLabel : "WaveFP (Kuramoto Wave)")", isOn: $q.featureSpec.useWaveFP)
                        .font(DS.Font.label)
                        .onChange(of: q.featureSpec.useWaveFP) { _, _ in qsar.invalidateDescriptorCache() }
                    Spacer()
                    if q.featureSpec.useWaveFP {
                        Picker("", selection: $q.featureSpec.waveRadius) {
                            Text("r=2").tag(2)
                            Text("r=3").tag(3)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 82)
                        .onChange(of: q.featureSpec.waveRadius) { _, _ in qsar.invalidateDescriptorCache() }

                        Picker("", selection: $q.featureSpec.waveChannels) {
                            Text("\((q.featureSpec.waveRadius + 1) * 128)d").tag(64)
                            Text("\((q.featureSpec.waveRadius + 1) * 256)d").tag(128)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 110)
                        .onChange(of: q.featureSpec.waveChannels) { _, _ in qsar.invalidateDescriptorCache() }
                    }
                }

                Toggle("Autocorr2D (310 · ATS/MATS/GATS)", isOn: $q.featureSpec.useAutocorr2D)
                    .font(DS.Font.label)
                    .onChange(of: q.featureSpec.useAutocorr2D) { _, _ in qsar.invalidateDescriptorCache() }

                Toggle("\(q.featureSpec.pharmLabel)", isOn: $q.featureSpec.usePharmFP)
                    .font(DS.Font.label)
                    .onChange(of: q.featureSpec.usePharmFP) { _, _ in qsar.invalidateDescriptorCache() }

                Toggle("cchem Descriptors (\(qsar.selectedDescriptorIndices.count))", isOn: $q.featureSpec.useCchemDescriptors)
                    .font(DS.Font.label)
                    .onChange(of: q.featureSpec.useCchemDescriptors) { _, _ in qsar.invalidateDescriptorCache() }

                // Morgan row
                HStack(spacing: DS.Space.m) {
                    Toggle("Morgan \(q.featureSpec.morganLabel)", isOn: $q.featureSpec.useMorganECFP)
                        .font(DS.Font.label)
                        .onChange(of: q.featureSpec.useMorganECFP) { _, _ in qsar.invalidateDescriptorCache() }
                    Spacer()
                    if q.featureSpec.useMorganECFP {
                        Picker("", selection: $q.featureSpec.morganRadius) {
                            Text("ECFP4").tag(2)
                            Text("ECFP6").tag(3)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 110)
                        .onChange(of: q.featureSpec.morganRadius) { _, _ in qsar.invalidateDescriptorCache() }

                        Picker("", selection: $q.featureSpec.morganBits) {
                            Text("1024").tag(1024)
                            Text("2048").tag(2048)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 96)
                        .onChange(of: q.featureSpec.morganBits) { _, _ in qsar.invalidateDescriptorCache() }
                    }
                }

                Toggle("MACCS Structural Keys (166)", isOn: $q.featureSpec.useMACCS)
                    .font(DS.Font.label)
                    .onChange(of: q.featureSpec.useMACCS) { _, _ in qsar.invalidateDescriptorCache() }

                HStack(spacing: DS.Space.s) {
                    Text("Presets:").font(DS.Font.caption).foregroundStyle(.secondary)
                    Button("Best") { qsar.applyRecommendedMethod() }.controlSize(.small)
                    Button("Wave+AC2D") { qsar.applyFeaturePreset(.waveAutocorr) }.controlSize(.small)
                    Button("cchem") { qsar.applyFeaturePreset(.cchemOnly) }.controlSize(.small)
                    Button("ECFP") { qsar.applyFeaturePreset(.fingerprintsOnly) }.controlSize(.small)
                }
                .padding(.top, 2)
            }
        }
    }

    private var validationCard: some View {
        @Bindable var q = viewModel.qsar

        return configCard {
            Text("VALIDATION, SPLITTING & FILTERING")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
                .tracking(0.6)

            Picker("Split", selection: $q.hyperparameters.splitKind) {
                ForEach(QSARSplitKind.allCases) { s in
                    Text(s.title).tag(s)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            Text(q.hyperparameters.splitKind.summary)
                .font(DS.Font.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.l), GridItem(.flexible(), spacing: DS.Space.l)],
                      alignment: .leading, spacing: DS.Space.s) {
                HStack {
                    Text("Test Holdout: \(Int(round(q.hyperparameters.testFraction * 100)))%")
                        .font(DS.Font.label)
                    Spacer()
                    Slider(value: $q.hyperparameters.testFraction, in: 0.0...0.40, step: 0.05)
                        .frame(width: 90)
                }

                Stepper("CV Folds: \(q.hyperparameters.cvFolds)",
                        value: $q.hyperparameters.cvFolds, in: 0...10)
                    .font(DS.Font.label)

                if q.trainingMode == .custom {
                    HStack {
                        Text("Collinearity: \(q.hyperparameters.maxCorrelation >= 0.999 ? "Off" : String(format: "%.2f", q.hyperparameters.maxCorrelation))")
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.maxCorrelation, in: 0.85...1.0, step: 0.01)
                            .frame(width: 80)
                    }

                    Stepper("Top-K: \(q.hyperparameters.maxFeatures == 0 ? "All" : "\(q.hyperparameters.maxFeatures)")",
                            value: $q.hyperparameters.maxFeatures, in: 0...1000, step: 50)
                        .font(DS.Font.label)
                }
            }

            Toggle("Sanitize SMILES (unsalt & neutralize)", isOn: $q.hyperparameters.sanitizeSMILES)
                .font(DS.Font.label)
        }
    }

    private var hyperparametersCard: some View {
        @Bindable var q = viewModel.qsar

        return configCard {
            Text("HYPERPARAMETERS · \(q.hyperparameters.modelKind.shortName.uppercased())")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)
                .tracking(0.6)

            switch q.hyperparameters.modelKind {
            case .ridge:
                HStack {
                    Text(String(format: "Alpha (L2): %.2f", q.hyperparameters.alpha))
                        .font(DS.Font.label)
                    Spacer()
                    Slider(value: $q.hyperparameters.alpha, in: 0.1...500.0)
                        .frame(width: 180)
                }
            case .elasticNet:
                HStack {
                    Text(String(format: "Alpha: %.3f", q.hyperparameters.alpha))
                        .font(DS.Font.label)
                    Spacer()
                    Slider(value: $q.hyperparameters.alpha, in: 0.005...2.0)
                        .frame(width: 180)
                }
                HStack {
                    Text(String(format: "L1 Ratio: %.2f", q.hyperparameters.l1Ratio))
                        .font(DS.Font.label)
                    Spacer()
                    Slider(value: $q.hyperparameters.l1Ratio, in: 0.0...1.0, step: 0.05)
                        .frame(width: 180)
                }
            case .pls:
                Stepper("Latent Components: \(q.hyperparameters.plsComponents)",
                        value: $q.hyperparameters.plsComponents, in: 1...25)
                    .font(DS.Font.label)
            case .randomForest:
                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.l), GridItem(.flexible(), spacing: DS.Space.l)],
                          alignment: .leading, spacing: DS.Space.s) {
                    Stepper("Trees: \(q.hyperparameters.numTrees)",
                            value: $q.hyperparameters.numTrees, in: 20...500, step: 20)
                        .font(DS.Font.label)
                    Stepper("Max Depth: \(q.hyperparameters.maxDepth)",
                            value: $q.hyperparameters.maxDepth, in: 3...24)
                        .font(DS.Font.label)
                    Stepper("Min Leaf: \(q.hyperparameters.minSamplesLeaf)",
                            value: $q.hyperparameters.minSamplesLeaf, in: 1...20)
                        .font(DS.Font.label)
                    HStack {
                        Text("Col Sub: \(Int(q.hyperparameters.colsample * 100))%")
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.colsample, in: 0.1...1.0, step: 0.05)
                            .frame(width: 85)
                    }
                }
            case .gbdt:
                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.l), GridItem(.flexible(), spacing: DS.Space.l)],
                          alignment: .leading, spacing: DS.Space.s) {
                    Stepper("Rounds: \(q.hyperparameters.numTrees)",
                            value: $q.hyperparameters.numTrees, in: 20...400, step: 20)
                        .font(DS.Font.label)
                    Stepper("Max Depth: \(q.hyperparameters.maxDepth)",
                            value: $q.hyperparameters.maxDepth, in: 2...10)
                        .font(DS.Font.label)
                    HStack {
                        Text(String(format: "LR: %.3f", q.hyperparameters.learningRate))
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.learningRate, in: 0.01...0.30, step: 0.01)
                            .frame(width: 90)
                    }
                    HStack {
                        Text(String(format: "L2 λ: %.1f", q.hyperparameters.regLambda))
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.regLambda, in: 0.0...20.0, step: 0.5)
                            .frame(width: 90)
                    }
                    HStack {
                        Text("Row Sub: \(Int(q.hyperparameters.subsample * 100))%")
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.subsample, in: 0.4...1.0, step: 0.05)
                            .frame(width: 90)
                    }
                }
            case .xgboostMetal:
                HStack(spacing: DS.Space.m) {
                    Text("Tree Strategy").font(DS.Font.label)
                    Picker("Tree Strategy", selection: $q.hyperparameters.boostPolicy) {
                        ForEach(QSARBoostPolicy.allCases) { p in
                            Text(p.title).tag(p)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 220)
                    Spacer()
                }

                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.l), GridItem(.flexible(), spacing: DS.Space.l)],
                          alignment: .leading, spacing: DS.Space.xs) {
                    Stepper("Rounds: \(q.hyperparameters.numTrees)",
                            value: $q.hyperparameters.numTrees, in: 20...800, step: 20)
                        .font(DS.Font.label)
                    Stepper("Max Depth: \(q.hyperparameters.maxDepth)",
                            value: $q.hyperparameters.maxDepth, in: 2...10)
                        .font(DS.Font.label)
                    if q.hyperparameters.boostPolicy != .oblivious {
                        Stepper("Leaves: \(q.hyperparameters.maxLeaves == 0 ? "Depth" : "\(q.hyperparameters.maxLeaves)")",
                                value: $q.hyperparameters.maxLeaves, in: 0...64, step: 4)
                            .font(DS.Font.label)
                    }
                    Stepper("Early Stop: \(q.hyperparameters.earlyStoppingRounds == 0 ? "Off" : "\(q.hyperparameters.earlyStoppingRounds)")",
                            value: $q.hyperparameters.earlyStoppingRounds, in: 0...60, step: 5)
                        .font(DS.Font.label)
                    if q.hyperparameters.boostPolicy == .dart {
                        HStack {
                            Text("DART: \(Int(q.hyperparameters.dartDropRate * 100))%")
                                .font(DS.Font.label)
                            Spacer()
                            Slider(value: $q.hyperparameters.dartDropRate, in: 0.02...0.25, step: 0.02)
                                .frame(width: 80)
                        }
                    }
                    HStack {
                        Text(String(format: "LR: %.3f", q.hyperparameters.learningRate))
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.learningRate, in: 0.01...0.30, step: 0.005)
                            .frame(width: 80)
                    }
                    HStack {
                        Text(String(format: "L2 λ: %.1f", q.hyperparameters.regLambda))
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.regLambda, in: 0.1...20.0, step: 0.5)
                            .frame(width: 80)
                    }
                    HStack {
                        Text(String(format: "L1 α: %.2f", q.hyperparameters.regAlpha))
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.regAlpha, in: 0.0...5.0, step: 0.05)
                            .frame(width: 80)
                    }
                    HStack {
                        Text(String(format: "Gamma: %.2f", q.hyperparameters.minSplitGain))
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.minSplitGain, in: 0.0...2.0, step: 0.05)
                            .frame(width: 80)
                    }
                    HStack {
                        Text("Col Sub: \(Int(q.hyperparameters.colsample * 100))%")
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.colsample, in: 0.1...1.0, step: 0.05)
                            .frame(width: 80)
                    }
                    HStack {
                        Text("Node Col: \(Int(q.hyperparameters.colsampleByNode * 100))%")
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.colsampleByNode, in: 0.3...1.0, step: 0.05)
                            .frame(width: 80)
                    }
                    HStack {
                        Text(String(format: "Smooth: %.0f", q.hyperparameters.pathSmooth))
                            .font(DS.Font.label)
                        Spacer()
                        Slider(value: $q.hyperparameters.pathSmooth, in: 0.0...25.0, step: 1.0)
                            .frame(width: 80)
                    }
                }

                Divider()

                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.m), GridItem(.flexible(), spacing: DS.Space.m), GridItem(.flexible(), spacing: DS.Space.m)],
                          alignment: .leading, spacing: DS.Space.xs) {
                    Toggle("Cosine LR", isOn: $q.hyperparameters.cosineLR).font(DS.Font.caption)
                    Toggle("Linear Leaves", isOn: $q.hyperparameters.linearLeaves).font(DS.Font.caption)
                    Toggle("Pseudo-Huber", isOn: $q.hyperparameters.useHuberLoss).font(DS.Font.caption)
                }

                LazyVGrid(columns: [GridItem(.flexible(), spacing: DS.Space.m), GridItem(.flexible(), spacing: DS.Space.m), GridItem(.flexible(), spacing: DS.Space.m)],
                          alignment: .leading, spacing: DS.Space.xs) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Tanimoto Blend").font(DS.Font.caption).foregroundStyle(.secondary)
                        Picker("", selection: $q.hyperparameters.tanimotoBlend) {
                            ForEach(QSARAutoToggle.allCases) { m in Text(m.title).tag(m) }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .controlSize(.small)
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        Text("GOSS Sampling").font(DS.Font.caption).foregroundStyle(.secondary)
                        Picker("", selection: $q.hyperparameters.gossMode) {
                            ForEach(QSARAutoToggle.allCases) { m in Text(m.title).tag(m) }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .controlSize(.small)
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        Text("EFB Bit Bundling").font(DS.Font.caption).foregroundStyle(.secondary)
                        Picker("", selection: $q.hyperparameters.efbMode) {
                            ForEach(QSARAutoToggle.allCases) { m in Text(m.title).tag(m) }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .controlSize(.small)
                    }
                }
            }
        }
    }

    private func benchmarkAllModels() {
        Task {
            guard let dataset = qsar.selectedDataset else { return }
            guard let matrix = await qsar.computeDescriptorsForSelectedDataset() else { return }
            let baseSplit = qsar.hyperparameters.splitKind
            let baseTest = qsar.hyperparameters.testFraction
            let baseCV = qsar.hyperparameters.cvFolds
            let baseSeed = qsar.hyperparameters.randomSeed
            let baseSanitize = qsar.hyperparameters.sanitizeSMILES

            var succeeded = 0
            for kind in QSARModelKind.allCases {
                var hp = QSARHyperparameters()
                hp.applyDefaults(for: kind)
                hp.splitKind = baseSplit
                hp.testFraction = baseTest
                hp.cvFolds = baseCV
                hp.randomSeed = baseSeed
                hp.sanitizeSMILES = baseSanitize
                qsar.isBusy = true
                qsar.statusMessage = "Benchmarking \(kind.title)…"
                do {
                    let rec = try await Task.detached(priority: .userInitiated) {
                        try QSAREngine.train(
                            dataset: dataset,
                            matrix: matrix,
                            hyperparameters: hp,
                            modelName: "\(kind.shortName) · \(dataset.name)"
                        )
                    }.value
                    qsar.trainedModels.insert(rec, at: 0)
                    succeeded += 1
                    qsar.selectedModelID = rec.id
                } catch {
                    qsar.errorMessage = "\(kind.shortName): \(error.localizedDescription)"
                }
            }
            qsar.isBusy = false
            qsar.statusMessage = "Benchmark complete · \(succeeded) of \(QSARModelKind.allCases.count) algorithms succeeded"
        }
    }

    // MARK: Stage 2 — Live Training Progress & Evaluation Results Workspace

    @ViewBuilder
    private var evaluationWorkspace: some View {
        if qsar.isBusy {
            trainingProgressWorkspace
        } else if let model = qsar.selectedModel {
            ScrollView {
                VStack(alignment: .leading, spacing: DS.Space.xl) {
                    // Header
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: DS.Space.s) {
                                Text(model.name)
                                    .font(DS.Font.stepTitle)
                                if model.usedMetalGPU {
                                    Label("Metal GPU", systemImage: "bolt.fill")
                                        .font(DS.Font.caption.weight(.semibold))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(DS.Color.accentSoft, in: RoundedRectangle(cornerRadius: 5))
                                        .foregroundStyle(DS.Color.accent)
                                }
                            }
                            Text("\(model.hyperparameters.modelKind.title) · \(model.hyperparameters.splitKind.title) · \(model.featureSpec.summary(cchemCount: model.inputDescriptorIndices.count)) · \(model.selectedFeatureCount)/\(model.inputDescriptorNames.count) features · \(Int(model.trainingTimeMs)) ms")
                                .font(DS.Font.secondary)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }

                    // Metrics strip: Train / CV / Test
                    HStack(spacing: DS.Space.m) {
                        metricsBox("Train", m: model.trainMetrics, tint: DS.Color.info)
                        if model.cvMetrics.sampleCount > 0 {
                            metricsBox("\(model.hyperparameters.cvFolds)-Fold CV", m: model.cvMetrics, tint: DS.Color.accent)
                        }
                        if model.testMetrics.sampleCount > 0 {
                            metricsBox("Held-Out Test", m: model.testMetrics, tint: DS.Color.success)
                        }
                    }

                    // Auto-QSAR Leaderboard (when trained via Auto mode)
                    if let leaderboard = model.autoSearchLeaderboard, !leaderboard.isEmpty {
                        autoSearchLeaderboardCard(model: model, leaderboard: leaderboard)
                    }

                    // Plots side-by-side: Predicted vs Observed + AD Williams plot
                    HStack(alignment: .top, spacing: DS.Space.l) {
                        observedVsPredictedCard(model: model)
                        applicabilityDomainCard(model: model)
                    }

                    // Validation Molecules table + 2D depiction inspector
                    if !model.validationPoints.isEmpty {
                        validationMoleculesCard(model: model)
                    }

                    // Feature importance chart
                    featureImportanceCard(model: model)

                    // Multi-model comparison table if >= 2 models exist
                    if qsar.trainedModels.count >= 2 {
                        modelComparisonCard
                    }
                }
                .padding(DS.Space.xl)
            }
        } else {
            DSEmptyState(
                "No Trained QSAR Model Yet",
                systemImage: "cpu",
                description: qsar.selectedDataset == nil
                    ? "Load a dataset from ChEMBL, Wikipedia, MoleculeNet, or the Ligand Database first."
                    : "Configure your model and features, then click Train to run validation and inspect molecule predictions."
            ) {
                Button {
                    stage = .configure
                } label: {
                    Label("Open Configuration", systemImage: "slider.horizontal.3")
                }
                .buttonStyle(.borderedProminent)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var trainingProgressWorkspace: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: DS.Space.xl) {
                // Sleek live training progress card
                VStack(alignment: .leading, spacing: DS.Space.l) {
                    HStack(spacing: DS.Space.m) {
                        ZStack {
                            Circle()
                                .fill(DS.Color.accent.opacity(0.10))
                                .frame(width: 40, height: 40)
                            QSARSpinnerRing(size: 24, lineWidth: 2.5)
                        }

                        VStack(alignment: .leading, spacing: 3) {
                            Text(qsar.trainingMode == .auto ? "Auto-QSAR Search in Progress" : "Training \(qsar.hyperparameters.modelKind.title)")
                                .font(DS.Font.stepTitle)
                            Text(qsar.statusMessage.isEmpty ? "Computing molecular features and fitting model…" : qsar.statusMessage)
                                .font(DS.Font.secondary)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }

                        Spacer()

                        if let prog = qsar.progressValue {
                            Text("\(Int((min(max(prog, 0), 1) * 100).rounded()))%")
                                .font(.system(size: 20, weight: .semibold, design: .monospaced))
                                .foregroundStyle(DS.Color.accent)
                                .monospacedDigit()
                        } else {
                            Text("Running")
                                .font(DS.Font.caption.weight(.semibold))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 4)
                                .background(DS.Color.accentSoft, in: Capsule())
                                .foregroundStyle(DS.Color.accent)
                        }
                    }

                    QSARProgressBar(progress: qsar.progressValue, height: 8)

                    HStack(spacing: DS.Space.s) {
                        if let ds = qsar.selectedDataset {
                            progressChip(icon: "hexagon.fill", text: "\(ds.name) · \(ds.compounds.count) mols")
                        }
                        progressChip(icon: "square.split.2x1", text: qsar.hyperparameters.splitKind.title)
                        if qsar.hyperparameters.cvFolds > 0 {
                            progressChip(icon: "arrow.triangle.2.circlepath", text: "\(qsar.hyperparameters.cvFolds)-Fold CV")
                        }
                        progressChip(icon: "slider.horizontal.3", text: "\(qsar.totalActiveFeatureCount) features")
                        Spacer()
                    }
                }
                .padding(DS.Space.xl)
                .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.l, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: DS.Radius.l, style: .continuous).stroke(DS.Color.accent.opacity(0.28), lineWidth: 1))

                // Active dataset molecules gallery while training runs
                if let ds = qsar.selectedDataset, !ds.compounds.isEmpty {
                    VStack(alignment: .leading, spacing: DS.Space.m) {
                        HStack {
                            Text("DATASET MOLECULES · \(ds.name.uppercased())")
                                .font(DS.Font.eyebrow)
                                .foregroundStyle(.secondary)
                                .tracking(0.6)
                            Spacer()
                            Text("Showing \(min(ds.compounds.count, 18)) of \(ds.compounds.count) compounds")
                                .font(DS.Font.monoSmall)
                                .foregroundStyle(.tertiary)
                        }

                        LazyVGrid(
                            columns: [GridItem(.adaptive(minimum: 155, maximum: 210), spacing: DS.Space.m)],
                            spacing: DS.Space.m
                        ) {
                            ForEach(ds.compounds.prefix(18)) { comp in
                                VStack(alignment: .leading, spacing: DS.Space.xs) {
                                    LigandDepictionView(smiles: comp.canonicalSMILES)
                                        .frame(height: 92)
                                        .background(Color(nsColor: .textBackgroundColor).opacity(0.6),
                                                    in: RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
                                    Text(comp.name)
                                        .font(DS.Font.caption.weight(.semibold))
                                        .lineLimit(1)
                                    Text("\(ds.targetName): \(String(format: "%.3g", comp.targetValue)) \(ds.targetUnits)")
                                        .font(DS.Font.monoSmall)
                                        .foregroundStyle(DS.Color.accent)
                                        .lineLimit(1)
                                }
                                .padding(DS.Space.s)
                                .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
                                .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
                            }
                        }
                    }
                }
            }
            .padding(DS.Space.xl)
        }
    }

    private func validationMoleculesCard(model: QSARTrainedModelRecord) -> some View {
        let filtered: [QSARValidationPoint] = {
            switch moleculeFilter {
            case .all: return model.validationPoints
            case .test: return model.validationPoints.filter(\.isTest)
            case .outOfDomain: return model.validationPoints.filter { !$0.inDomain }
            }
        }()
        let selectedPoint = filtered.first(where: { $0.id == selectedValidationID }) ?? filtered.first

        return VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack {
                Text("VALIDATION MOLECULES (\(filtered.count))")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                    .tracking(0.6)
                Spacer()
                Picker("Filter", selection: $moleculeFilter) {
                    ForEach(MoleculeFilter.allCases) { f in
                        Text(f.rawValue).tag(f)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 260)
            }

            HStack(alignment: .top, spacing: DS.Space.l) {
                Table(filtered, selection: $selectedValidationID) {
                    TableColumn("Molecule") { pt in
                        Text(pt.name).font(DS.Font.label).lineLimit(1)
                    }
                    .width(min: 110, ideal: 160)

                    TableColumn("Split") { pt in
                        Text(pt.isTest ? "Test" : "Train")
                            .font(DS.Font.caption.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background((pt.isTest ? DS.Color.success : DS.Color.info).opacity(0.14),
                                        in: RoundedRectangle(cornerRadius: 4))
                            .foregroundStyle(pt.isTest ? DS.Color.success : DS.Color.info)
                    }
                    .width(62)

                    TableColumn("Observed") { pt in
                        Text(fmt(pt.observed)).font(DS.Font.monoSmall)
                    }
                    .width(72)

                    TableColumn("Predicted") { pt in
                        Text(fmt(pt.predicted)).font(DS.Font.monoSmall)
                    }
                    .width(72)

                    TableColumn("Residual") { pt in
                        Text(String(format: "%+.3f", pt.residual))
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(abs(pt.residual) > 1.0 ? DS.Color.warning : .secondary)
                    }
                    .width(74)

                    TableColumn("AD") { pt in
                        Text(pt.inDomain ? "In" : "Out")
                            .font(DS.Font.caption.weight(.semibold))
                            .foregroundStyle(pt.inDomain ? DS.Color.success : DS.Color.danger)
                    }
                    .width(44)
                }
                .frame(height: 240)
                .clipShape(RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))

                if let pt = selectedPoint {
                    VStack(alignment: .leading, spacing: DS.Space.s) {
                        LigandDepictionView(smiles: pt.smiles)
                            .frame(height: 135)
                            .background(Color(nsColor: .textBackgroundColor).opacity(0.6),
                                        in: RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous))
                        Text(pt.name)
                            .font(DS.Font.label.weight(.semibold))
                            .lineLimit(1)
                        HStack(spacing: DS.Space.m) {
                            VStack(alignment: .leading, spacing: 1) {
                                Text("Obs").font(DS.Font.caption).foregroundStyle(.secondary)
                                Text(fmt(pt.observed)).font(DS.Font.monoSmall.weight(.semibold))
                            }
                            VStack(alignment: .leading, spacing: 1) {
                                Text("Pred").font(DS.Font.caption).foregroundStyle(.secondary)
                                Text(fmt(pt.predicted)).font(DS.Font.monoSmall.weight(.semibold)).foregroundStyle(DS.Color.accent)
                            }
                            VStack(alignment: .leading, spacing: 1) {
                                Text("Err").font(DS.Font.caption).foregroundStyle(.secondary)
                                Text(String(format: "%+.2f", pt.residual)).font(DS.Font.monoSmall)
                            }
                        }
                        Text(pt.smiles)
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.tertiary)
                            .lineLimit(2)
                            .textSelection(.enabled)
                    }
                    .frame(width: 220, alignment: .leading)
                }
            }
        }
        .padding(DS.Space.l)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
    }

    private func metricsBox(_ title: String, m: QSARMetricsSummary, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Text(title.uppercased())
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(tint)
                Spacer()
                Text("n=\(m.sampleCount)")
                    .font(DS.Font.monoSmall)
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: DS.Space.l) {
                statPair(title.contains("CV") ? "Q²" : "R²", fmt(m.r2))
                statPair("RMSE", fmt(m.rmse))
                statPair("MAE", fmt(m.mae))
                statPair("Spearman ρ", fmt(m.spearmanRho))
                if let auc = m.rocAuc {
                    statPair("ROC-AUC", fmt(auc))
                }
            }
        }
        .padding(DS.Space.m)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
    }

    private func statPair(_ label: String, _ val: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label).font(DS.Font.caption).foregroundStyle(.secondary)
            Text(val).font(DS.Font.metric)
        }
    }

    private func fmt(_ v: Double) -> String {
        v.isFinite ? String(format: "%.3f", v) : "—"
    }

    private func observedVsPredictedCard(model: QSARTrainedModelRecord) -> some View {
        let points: [(obs: Double, pred: Double, group: String)] = {
            switch plotMode {
            case .trainTest:
                return model.validationPoints.map { ($0.observed, $0.predicted, $0.isTest ? "Test" : "Train") }
            case .crossValidation:
                return model.validationPoints.compactMap { pt in
                    guard let cv = pt.cvPredicted else { return nil }
                    return (pt.observed, cv, "CV Out-of-Fold")
                }
            }
        }()
        let allVals = points.flatMap { [$0.obs, $0.pred] }.filter(\.isFinite)
        let lo = (allVals.min() ?? 0) - 0.1
        let hi = (allVals.max() ?? 1) + 0.1

        return VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Text("PREDICTED VS OBSERVED")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                Spacer()
                Picker("", selection: $plotMode) {
                    ForEach(PlotMode.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 200)
            }

            Chart {
                LineMark(x: .value("Obs", lo), y: .value("Pred", lo))
                    .foregroundStyle(.secondary.opacity(0.45))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
                LineMark(x: .value("Obs", hi), y: .value("Pred", hi))
                    .foregroundStyle(.secondary.opacity(0.45))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))

                ForEach(Array(points.enumerated()), id: \.offset) { _, pt in
                    PointMark(
                        x: .value("Observed", pt.obs),
                        y: .value("Predicted", pt.pred)
                    )
                    .foregroundStyle(by: .value("Split", pt.group))
                    .symbolSize(pt.group == "Test" ? 36 : 20)
                    .opacity(pt.group == "Test" ? 0.9 : 0.45)
                }
            }
            .chartForegroundStyleScale([
                "Train": DS.Color.info,
                "Test": DS.Color.success,
                "CV Out-of-Fold": DS.Color.accent
            ])
            .chartXScale(domain: lo...hi)
            .chartYScale(domain: lo...hi)
            .chartXAxisLabel("Observed (\(model.targetName))")
            .chartYAxisLabel("Predicted")
            .frame(height: 260)
        }
        .padding(DS.Space.l)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
    }

    private func applicabilityDomainCard(model: QSARTrainedModelRecord) -> some View {
        let testPoints = model.validationPoints.filter(\.isTest)
        let shownPoints = testPoints.isEmpty ? model.validationPoints : model.validationPoints
        let inDomainCount = shownPoints.filter(\.inDomain).count
        let pctInDomain = shownPoints.isEmpty ? 100.0 : (100.0 * Double(inDomainCount) / Double(shownPoints.count))

        return VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Text("APPLICABILITY DOMAIN (RESIDUALS VS k-NN DISTANCE)")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "%.1f%% in domain (d ≤ %.2f)", pctInDomain, model.applicabilityThreshold))
                    .font(DS.Font.monoSmall)
                    .foregroundStyle(.secondary)
            }

            Chart {
                RuleMark(x: .value("AD Threshold", model.applicabilityThreshold))
                    .foregroundStyle(DS.Color.warning)
                    .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [5, 4]))

                RuleMark(y: .value("Zero", 0.0))
                    .foregroundStyle(.secondary.opacity(0.4))

                ForEach(shownPoints) { pt in
                    PointMark(
                        x: .value("k-NN Distance", pt.applicabilityDistance),
                        y: .value("Residual", pt.residual)
                    )
                    .foregroundStyle(pt.inDomain ? (pt.isTest ? DS.Color.success : DS.Color.info) : DS.Color.danger)
                    .symbolSize(pt.isTest ? 32 : 18)
                    .opacity(pt.isTest ? 0.85 : 0.45)
                }
            }
            .chartXAxisLabel("Standardized 5-NN Distance to Train Set")
            .chartYAxisLabel("Residual (Pred − Obs)")
            .frame(height: 260)
        }
        .padding(DS.Space.l)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
    }

    private func progressChip(icon: String, text: String) -> some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(DS.Color.accent)
            Text(text)
                .font(DS.Font.caption.weight(.medium))
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(DS.Color.controlFill, in: Capsule())
    }

    private func featureImportanceCard(model: QSARTrainedModelRecord) -> some View {
        let top20 = Array(model.featureImportances.prefix(20))
        let signed = model.hyperparameters.modelKind.supportsSignedCoefficients
        let maxImp = max(top20.map(\.importance).max() ?? 0.01, 1e-6)

        return VStack(alignment: .leading, spacing: DS.Space.m) {
            HStack {
                Text("TOP \(top20.count) FEATURE IMPORTANCES")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(.secondary)
                    .tracking(0.6)
                Spacer()
                if signed {
                    HStack(spacing: DS.Space.m) {
                        Label("Positive coef", systemImage: "circle.fill").foregroundStyle(DS.Color.success)
                        Label("Negative coef", systemImage: "circle.fill").foregroundStyle(DS.Color.danger)
                    }
                    .font(DS.Font.caption)
                } else {
                    Text("Relative Importance (%)")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
            }

            VStack(spacing: 7) {
                ForEach(Array(top20.enumerated()), id: \.element.id) { idx, item in
                    let fraction = min(max(item.importance / maxImp, 0.0), 1.0)
                    let barColor: Color = signed
                        ? (item.coefficient >= 0 ? DS.Color.success : DS.Color.danger)
                        : DS.Color.accent

                    HStack(spacing: DS.Space.m) {
                        Text("\(idx + 1)")
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.tertiary)
                            .frame(width: 20, alignment: .trailing)

                        Text(item.name)
                            .font(DS.Font.monoSmall.weight(idx < 3 ? .semibold : .regular))
                            .foregroundStyle(.primary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .frame(width: 195, alignment: .trailing)
                            .help(item.name)

                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule()
                                    .fill(DS.Color.controlFill)
                                    .frame(height: 10)
                                Capsule()
                                    .fill(
                                        LinearGradient(
                                            colors: [barColor.opacity(0.85), barColor],
                                            startPoint: .leading,
                                            endPoint: .trailing
                                        )
                                    )
                                    .frame(width: max(4, geo.size.width * fraction), height: 10)
                            }
                            .frame(maxHeight: .infinity, alignment: .center)
                        }
                        .frame(height: 14)

                        Text(String(format: "%.1f%%", item.importance * 100.0))
                            .font(DS.Font.monoSmall.weight(idx < 3 ? .semibold : .regular))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                            .frame(width: 48, alignment: .trailing)
                    }
                }
            }
        }
        .padding(DS.Space.l)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
    }

    private func autoSearchLeaderboardCard(model: QSARTrainedModelRecord, leaderboard: [QSARAutoSearchCandidate]) -> some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            HStack {
                Label("AUTO-QSAR LEADERBOARD (SELECTED STRICTLY ON CV)", systemImage: "sparkles")
                    .font(DS.Font.eyebrow)
                    .foregroundStyle(DS.Color.accent)
                Spacer()
                Button {
                    qsar.customizeFromModel(model)
                    stage = .configure
                } label: {
                    Label("Customize Winner", systemImage: "slider.horizontal.3")
                }
                .controlSize(.small)
            }

            Grid(alignment: .leading, horizontalSpacing: DS.Space.l, verticalSpacing: DS.Space.xs) {
                GridRow {
                    Text("#").font(DS.Font.caption.weight(.semibold))
                    Text("Candidate").font(DS.Font.caption.weight(.semibold))
                    Text("Stage").font(DS.Font.caption.weight(.semibold))
                    Text("Feats").font(DS.Font.caption.weight(.semibold))
                    Text(model.isBinary ? "CV AUC" : "CV Q²").font(DS.Font.caption.weight(.semibold))
                    Text(model.isBinary ? "CV BalAcc" : "CV RMSE").font(DS.Font.caption.weight(.semibold))
                    Text("CV ρ").font(DS.Font.caption.weight(.semibold))
                    Text("Time").font(DS.Font.caption.weight(.semibold))
                }
                .foregroundStyle(.secondary)

                Divider()

                ForEach(Array(leaderboard.enumerated()), id: \.element.id) { idx, c in
                    GridRow {
                        Text(c.isWinner ? "★" : "\(idx + 1)")
                            .font(DS.Font.monoSmall.weight(c.isWinner ? .bold : .regular))
                            .foregroundStyle(c.isWinner ? DS.Color.accent : .secondary)
                        Text(c.name)
                            .font(DS.Font.label.weight(c.isWinner ? .semibold : .regular))
                            .lineLimit(1)
                        Text(c.stage == 2 ? "Finalist" : "Screen")
                            .font(DS.Font.caption)
                            .foregroundStyle(c.stage == 2 ? DS.Color.accent : .secondary)
                        Text("\(c.featureCount)")
                            .font(DS.Font.monoSmall)
                        Text(model.isBinary ? fmt(c.cvRocAuc ?? .nan) : fmt(c.cvR2))
                            .font(DS.Font.monoSmall.weight(c.isWinner ? .bold : .regular))
                            .foregroundStyle(c.isWinner ? DS.Color.success : .primary)
                        Text(model.isBinary
                             ? (c.cvBalancedAccuracy.map { String(format: "%.1f%%", $0 * 100.0) } ?? "—")
                             : fmt(c.cvRMSE))
                            .font(DS.Font.monoSmall)
                        Text(fmt(c.cvSpearman))
                            .font(DS.Font.monoSmall)
                        Text(String(format: "%.1fs", c.elapsedMs / 1000.0))
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        .padding(DS.Space.l)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.accent.opacity(0.35), lineWidth: 1))
    }

    private var modelComparisonCard: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            Text("TRAINED MODEL BENCHMARK COMPARISON")
                .font(DS.Font.eyebrow)
                .foregroundStyle(.secondary)

            Grid(alignment: .leading, horizontalSpacing: DS.Space.l, verticalSpacing: DS.Space.xs) {
                GridRow {
                    Text("Model").font(DS.Font.caption.weight(.semibold))
                    Text("Split").font(DS.Font.caption.weight(.semibold))
                    Text("CV Q²").font(DS.Font.caption.weight(.semibold))
                    Text("CV RMSE").font(DS.Font.caption.weight(.semibold))
                    Text("Test R²").font(DS.Font.caption.weight(.semibold))
                    Text("Test RMSE").font(DS.Font.caption.weight(.semibold))
                    Text("Test ρ").font(DS.Font.caption.weight(.semibold))
                    Text("Time").font(DS.Font.caption.weight(.semibold))
                }
                .foregroundStyle(.secondary)

                Divider()

                ForEach(qsar.trainedModels) { m in
                    let isSel = qsar.selectedModel?.id == m.id
                    GridRow {
                        Button(m.name) { qsar.selectedModelID = m.id }
                            .buttonStyle(.plain)
                            .font(DS.Font.label.weight(isSel ? .semibold : .regular))
                            .foregroundStyle(isSel ? DS.Color.accent : .primary)
                        Text(m.hyperparameters.splitKind == .scaffold ? "Scaffold" : "Random").font(DS.Font.caption)
                        Text(fmt(m.cvMetrics.r2)).font(DS.Font.monoSmall)
                        Text(fmt(m.cvMetrics.rmse)).font(DS.Font.monoSmall)
                        Text(fmt(m.testMetrics.r2)).font(DS.Font.monoSmall)
                        Text(fmt(m.testMetrics.rmse)).font(DS.Font.monoSmall)
                        Text(fmt(m.testMetrics.spearmanRho)).font(DS.Font.monoSmall)
                        Text("\(Int(m.trainingTimeMs)) ms").font(DS.Font.monoSmall).foregroundStyle(.secondary)
                    }
                }
            }
        }
        .padding(DS.Space.l)
        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous).stroke(DS.Color.hairline, lineWidth: 1))
    }
}

// ============================================================================
// MARK: - Tab 4: Predict New Molecules & Ligand Database
// ============================================================================

private struct QSARPredictTabView: View {
    @Environment(AppViewModel.self) private var viewModel
    @State private var selectedRowID: UUID?

    private var qsar: QSARState { viewModel.qsar }

    var body: some View {
        @Bindable var q = viewModel.qsar

        if let model = qsar.selectedModel {
            VStack(spacing: 0) {
                // Model banner + Ligand DB action
                HStack(spacing: DS.Space.l) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Active Model: \(model.name)")
                            .font(DS.Font.sectionTitle)
                        Text("Predicts \(model.targetName) (\(model.targetUnits.isEmpty ? "unitless" : model.targetUnits)) · \(model.selectedFeatureCount) cchem features · AD threshold ≤ \(String(format: "%.2f", model.applicabilityThreshold))")
                            .font(DS.Font.secondary)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()

                    Button {
                        qsar.predictLigandDatabase(viewModel: viewModel)
                    } label: {
                        Label("Score Ligand Database (\(viewModel.ligandDB.count))", systemImage: "cylinder.split.1x2")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(viewModel.ligandDB.count == 0 || qsar.isBusy)

                    Button {
                        _ = qsar.writePredictionsToLigandDatabase(viewModel: viewModel)
                    } label: {
                        Label("Write to Ligand DB", systemImage: "square.and.arrow.down.on.square")
                    }
                    .disabled(qsar.predictions.allSatisfy { $0.ligandEntryID == nil })

                    Button {
                        qsar.exportPredictionsCSVPanel()
                    } label: {
                        Label("Export CSV…", systemImage: "square.and.arrow.up")
                    }
                    .disabled(qsar.predictions.isEmpty)
                }
                .padding(DS.Space.l)

                Divider()

                HStack(spacing: 0) {
                    // Left: SMILES batch input
                    VStack(alignment: .leading, spacing: DS.Space.s) {
                        HStack {
                            Text("CUSTOM SMILES INPUT")
                                .font(DS.Font.eyebrow)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button("Insert Sample Drugs") {
                                q.predictionInputSMILES = """
                                CC(=O)Oc1ccccc1C(=O)O Aspirin
                                CC(C)Cc1ccc(C(C)C(=O)O)cc1 Ibuprofen
                                CN1C=NC2=C1C(=O)N(C(=O)N2C)C Caffeine
                                COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1 Gefitinib
                                CN1CCN(CC1)C2=Nc3ccccc3Nc4sc(C)cc24 Olanzapine
                                """
                            }
                            .controlSize(.mini)
                        }
                        Text("One molecule per line: SMILES [optional Name]")
                            .font(DS.Font.caption)
                            .foregroundStyle(.tertiary)

                        TextEditor(text: $q.predictionInputSMILES)
                            .font(DS.Font.mono)
                            .frame(minHeight: 160)
                            .overlay(RoundedRectangle(cornerRadius: DS.Radius.s).stroke(DS.Color.hairline))

                        Button {
                            qsar.predictFromText()
                        } label: {
                            Label("Predict SMILES", systemImage: "wand.and.stars")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(qsar.isBusy)

                        if let sel = qsar.predictions.first(where: { $0.id == selectedRowID }) ?? qsar.predictions.first {
                            Divider().padding(.vertical, DS.Space.xs)
                            Text("2D STRUCTURE")
                                .font(DS.Font.eyebrow)
                                .foregroundStyle(.secondary)
                            LigandDepictionView(smiles: sel.smiles)
                                .frame(height: 150)
                                .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.m))
                            Text(sel.name)
                                .font(DS.Font.sectionTitle)
                            Text(String(format: "Predicted: %.3f ± %.3f", sel.predictedValue, sel.uncertainty))
                                .font(DS.Font.mono)
                                .foregroundStyle(DS.Color.accent)
                            Text(sel.inDomain ? "Inside Applicability Domain" : "Outside Applicability Domain (extrapolation)")
                                .font(DS.Font.caption.weight(.medium))
                                .foregroundStyle(sel.inDomain ? DS.Color.success : DS.Color.warning)
                        }

                        Spacer()
                    }
                    .padding(DS.Space.l)
                    .frame(width: 310)

                    Divider()

                    // Right: Predictions table
                    if qsar.predictions.isEmpty {
                        DSEmptyState(
                            "No Predictions Yet",
                            systemImage: "wand.and.stars",
                            description: "Paste SMILES on the left or click 'Score Ligand Database' to predict \(model.targetName) across your loaded ligands."
                        )
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    } else {
                        Table(qsar.predictions, selection: $selectedRowID) {
                            TableColumn("Compound") { r in
                                Text(r.name).font(DS.Font.label).lineLimit(1)
                            }
                            .width(min: 110, ideal: 160)

                            TableColumn("Predicted \(model.targetName)") { r in
                                Text(String(format: "%.3f", r.predictedValue))
                                    .font(DS.Font.mono.weight(.semibold))
                                    .foregroundStyle(DS.Color.accent)
                            }
                            .width(min: 100, ideal: 120)

                            TableColumn("± Uncert.") { r in
                                Text(String(format: "± %.3f", r.uncertainty))
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                            }
                            .width(min: 70, ideal: 85)

                            TableColumn("AD Status") { r in
                                Text(r.inDomain ? "In Domain" : "Out of AD")
                                    .font(DS.Font.caption.weight(.medium))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(
                                        (r.inDomain ? DS.Color.success : DS.Color.warning).opacity(0.18),
                                        in: RoundedRectangle(cornerRadius: 4)
                                    )
                                    .foregroundStyle(r.inDomain ? DS.Color.success : DS.Color.warning)
                            }
                            .width(min: 80, ideal: 95)

                            TableColumn("k-NN Dist") { r in
                                Text(String(format: "%.2f", r.applicabilityDistance))
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.secondary)
                            }
                            .width(min: 65, ideal: 75)

                            TableColumn("SMILES") { r in
                                Text(r.smiles)
                                    .font(DS.Font.monoSmall)
                                    .foregroundStyle(.tertiary)
                                    .lineLimit(1)
                            }
                        }
                    }
                }
            }
        } else {
            DSEmptyState(
                "No QSAR Model Selected",
                systemImage: "wand.and.stars",
                description: "Train a model in 'Train & Validate' or load a saved .druseqs.json model from the toolbar."
            ) {
                HStack(spacing: DS.Space.m) {
                    Button("Go to Train & Validate") { qsar.activeTab = .train }
                        .buttonStyle(.borderedProminent)
                    Button("Load Saved Model…") { qsar.loadModelPanel() }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

// MARK: - Polished Progress Indicators

private struct QSARSpinnerRing: View {
    let size: CGFloat
    let lineWidth: CGFloat

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var angle: Double = 0

    var body: some View {
        ZStack {
            Circle()
                .stroke(DS.Color.accent.opacity(0.18), lineWidth: lineWidth)
            Circle()
                .trim(from: 0.0, to: 0.72)
                .stroke(
                    AngularGradient(
                        colors: [DS.Color.accent.opacity(0.05), DS.Color.accent],
                        center: .center
                    ),
                    style: StrokeStyle(lineWidth: lineWidth, lineCap: .round)
                )
                .rotationEffect(.degrees(angle))
        }
        .frame(width: size, height: size)
        .onAppear {
            guard !reduceMotion else { return }
            withAnimation(.linear(duration: 0.9).repeatForever(autoreverses: false)) {
                angle = 360
            }
        }
    }
}

private struct QSARProgressBar: View {
    let progress: Double?
    let height: CGFloat

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var shimmerPhase: CGFloat = -0.35

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(DS.Color.controlFill)

                if let progress {
                    let frac = min(max(progress, 0), 1)
                    Capsule()
                        .fill(
                            LinearGradient(
                                colors: [DS.Color.accent.opacity(0.85), DS.Color.accent],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(width: max(height, w * frac))
                        .animation(.easeOut(duration: 0.25), value: frac)
                } else {
                    let barW = max(height * 4, w * 0.32)
                    Capsule()
                        .fill(
                            LinearGradient(
                                colors: [DS.Color.accent.opacity(0.25), DS.Color.accent, DS.Color.accent.opacity(0.25)],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(width: barW)
                        .offset(x: shimmerPhase * (w + barW) - barW * 0.5)
                        .onAppear {
                            guard !reduceMotion else { return }
                            shimmerPhase = -0.1
                            withAnimation(.easeInOut(duration: 1.25).repeatForever(autoreverses: true)) {
                                shimmerPhase = 1.0
                            }
                        }
                }
            }
            .clipShape(Capsule())
        }
        .frame(height: height)
    }
}
