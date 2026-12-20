// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import AppKit
import UniformTypeIdentifiers

// MARK: - Unified Fetch / Import Sheet

struct QSARFetchSheet: View {
    let kind: QSARFetchSheetKind
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        switch kind {
        case .chembl:
            QSARChEMBLFetchView(dismiss: dismiss)
        case .wikipedia:
            QSARWikipediaFetchView(dismiss: dismiss)
        case .moleculeNet:
            QSARMoleculeNetFetchView(dismiss: dismiss)
        case .ligandDatabase:
            QSARLigandDBImportView(dismiss: dismiss)
        case .csvImport:
            QSARCSVImportView(dismiss: dismiss)
        }
    }
}

// MARK: - ChEMBL Fetcher View

private struct QSARChEMBLFetchView: View {
    let dismiss: DismissAction
    @Environment(AppViewModel.self) private var viewModel

    @State private var query: String = ""
    @State private var results: [ChEMBLTargetHit] = QSARDatasetService.chemblPresets
    @State private var selectedTarget: ChEMBLTargetHit? = QSARDatasetService.chemblPresets.first
    @State private var metric: ChEMBLActivityMetric = .allPChEMBL
    @State private var maxRecords: Int = 1000
    @State private var isSearching: Bool = false
    @State private var searchError: String? = nil

    var body: some View {
        VStack(spacing: 0) {
            // Header
            HStack {
                Image(systemName: "globe.europe.africa")
                    .font(.title2)
                    .foregroundStyle(DS.Color.accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Fetch Bioactivity Dataset from ChEMBL")
                        .font(DS.Font.stepTitle)
                    Text("Search targets by name, gene symbol, UniProt, or ChEMBL ID and download curated pChEMBL bioactivities.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(DS.Space.xl)

            Divider()

            // Search bar
            HStack(spacing: DS.Space.m) {
                TextField("Search ChEMBL target (e.g. EGFR, BACE1, JAK2, CHEMBL203)…", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { runSearch() }

                if let proteinName = viewModel.molecules.protein?.name, !proteinName.isEmpty {
                    Button("Use Loaded Protein") {
                        query = proteinName
                        runSearch()
                    }
                    .controlSize(.small)
                }

                Button("Search") { runSearch() }
                    .buttonStyle(.borderedProminent)
                    .disabled(isSearching)
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.m)

            if let searchError {
                Text(searchError)
                    .font(DS.Font.secondary)
                    .foregroundStyle(DS.Color.danger)
                    .padding(.horizontal, DS.Space.xl)
            }

            // Target list
            List(results, selection: $selectedTarget) { hit in
                HStack(spacing: DS.Space.m) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: DS.Space.s) {
                            Text(hit.prefName)
                                .font(DS.Font.body.weight(.medium))
                            Text(hit.id)
                                .font(DS.Font.monoSmall)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(DS.Color.accentSoft, in: RoundedRectangle(cornerRadius: 4))
                        }
                        HStack(spacing: DS.Space.m) {
                            Text(hit.organism)
                            Text("·")
                            Text(hit.targetType)
                            if let up = hit.uniprotAccession {
                                Text("· UniProt \(up)")
                            }
                        }
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .tag(hit)
                .contentShape(Rectangle())
                .onTapGesture { selectedTarget = hit }
            }
            .listStyle(.inset)
            .frame(minHeight: 240)

            Divider()

            // Fetch options
            HStack(spacing: DS.Space.xl) {
                Picker("Activity", selection: $metric) {
                    ForEach(ChEMBLActivityMetric.allCases) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .frame(width: 200)

                Stepper("Max records: \(maxRecords)", value: $maxRecords, in: 200...4000, step: 200)
                    .font(DS.Font.label)

                Spacer()
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.m)

            Divider()

            // Footer
            HStack {
                if isSearching {
                    ProgressView().controlSize(.small)
                    Text("Searching ChEMBL…").font(DS.Font.secondary).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Fetch Dataset") {
                    guard let target = selectedTarget else { return }
                    viewModel.qsar.fetchChEMBL(target: target, metric: metric, maxRecords: maxRecords)
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled(selectedTarget == nil)
                .keyboardShortcut(.defaultAction)
            }
            .padding(DS.Space.l)
        }
        .frame(width: 680, height: 540)
    }

    private func runSearch() {
        isSearching = true
        searchError = nil
        let q = query
        Task {
            defer { isSearching = false }
            do {
                let hits = try await QSARDatasetService.shared.searchChEMBLTargets(query: q)
                results = hits
                selectedTarget = hits.first
                if hits.isEmpty {
                    searchError = "No ChEMBL targets matched '\(q)'."
                }
            } catch {
                searchError = error.localizedDescription
            }
        }
    }
}

// MARK: - Wikipedia Fetcher View

private struct QSARWikipediaFetchView: View {
    let dismiss: DismissAction
    @Environment(AppViewModel.self) private var viewModel

    @State private var query: String = ""
    @State private var sources: [WikipediaSourceHit] = QSARDatasetService.wikipediaPresets
    @State private var selectedSource: WikipediaSourceHit? = QSARDatasetService.wikipediaPresets.first
    @State private var property: WikipediaProperty = .halfLife
    @State private var maxPages: Int = 150
    @State private var isSearching: Bool = false
    @State private var searchError: String? = nil

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Image(systemName: "book.pages")
                    .font(.title2)
                    .foregroundStyle(DS.Color.accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Fetch Chemical Dataset from Wikipedia")
                        .font(DS.Font.stepTitle)
                    Text("Extract SMILES and experimental properties directly from Wikipedia Chembox & Drugbox infoboxes.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(DS.Space.xl)

            Divider()

            HStack(spacing: DS.Space.m) {
                TextField("Search Wikipedia drug/chemical categories or lists (e.g. Sulfonamides, Alkaloids)…", text: $query)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { runSearch() }

                Button("Search") { runSearch() }
                    .buttonStyle(.borderedProminent)
                    .disabled(isSearching)
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.m)

            if let searchError {
                Text(searchError)
                    .font(DS.Font.secondary)
                    .foregroundStyle(DS.Color.danger)
                    .padding(.horizontal, DS.Space.xl)
            }

            List(sources, selection: $selectedSource) { src in
                HStack(spacing: DS.Space.m) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: DS.Space.s) {
                            Text(src.title.replacingOccurrences(of: "Category:", with: ""))
                                .font(DS.Font.body.weight(.medium))
                            Text(src.kind.rawValue)
                                .font(DS.Font.caption)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(DS.Color.controlFill, in: RoundedRectangle(cornerRadius: 4))
                        }
                        if !src.summary.isEmpty {
                            Text(src.summary)
                                .font(DS.Font.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                    }
                    Spacer()
                }
                .tag(src)
                .contentShape(Rectangle())
                .onTapGesture { selectedSource = src }
            }
            .listStyle(.inset)
            .frame(minHeight: 240)

            Divider()

            HStack(spacing: DS.Space.xl) {
                Picker("Target Property", selection: $property) {
                    ForEach(WikipediaProperty.allCases) { prop in
                        Text(prop.rawValue).tag(prop)
                    }
                }
                .frame(width: 280)

                Stepper("Max pages: \(maxPages)", value: $maxPages, in: 30...400, step: 30)
                    .font(DS.Font.label)

                Spacer()
            }
            .padding(.horizontal, DS.Space.xl)
            .padding(.vertical, DS.Space.m)

            Divider()

            HStack {
                if isSearching {
                    ProgressView().controlSize(.small)
                    Text("Searching Wikipedia…").font(DS.Font.secondary).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Extract Dataset") {
                    guard let src = selectedSource else { return }
                    viewModel.qsar.fetchWikipedia(source: src, property: property, maxPages: maxPages)
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled(selectedSource == nil)
                .keyboardShortcut(.defaultAction)
            }
            .padding(DS.Space.l)
        }
        .frame(width: 680, height: 540)
    }

    private func runSearch() {
        isSearching = true
        searchError = nil
        let q = query
        Task {
            defer { isSearching = false }
            do {
                let hits = try await QSARDatasetService.shared.searchWikipediaSources(query: q)
                sources = hits
                selectedSource = hits.first
            } catch {
                searchError = error.localizedDescription
            }
        }
    }
}

// MARK: - MoleculeNet Benchmark Picker

private struct QSARMoleculeNetFetchView: View {
    let dismiss: DismissAction
    @Environment(AppViewModel.self) private var viewModel
    @State private var selected: MoleculeNetBenchmark = .esol

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Image(systemName: "shippingbox")
                    .font(.title2)
                    .foregroundStyle(DS.Color.accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text("MoleculeNet QSAR Benchmarks")
                        .font(DS.Font.stepTitle)
                    Text("Download curated standard QSAR benchmarks with automatic local caching.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(DS.Space.xl)

            Divider()

            ScrollView {
                VStack(spacing: DS.Space.m) {
                    ForEach(MoleculeNetBenchmark.allCases) { bench in
                        let isSel = selected == bench
                        HStack(alignment: .top, spacing: DS.Space.m) {
                            Image(systemName: isSel ? "checkmark.circle.fill" : "circle")
                                .foregroundStyle(isSel ? DS.Color.accent : .secondary)
                                .padding(.top, 2)
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(bench.title)
                                        .font(DS.Font.body.weight(.semibold))
                                    Spacer()
                                    Text(bench.approxSize)
                                        .font(DS.Font.monoSmall)
                                        .foregroundStyle(.secondary)
                                    Text(bench.isBinary ? "Binary" : "Regression")
                                        .font(DS.Font.caption.weight(.medium))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(
                                            (bench.isBinary ? DS.Color.pocket : DS.Color.accent).opacity(0.16),
                                            in: RoundedRectangle(cornerRadius: 4)
                                        )
                                }
                                Text(bench.summary)
                                    .font(DS.Font.secondary)
                                    .foregroundStyle(.secondary)
                                Text("Target: \(bench.targetName) (\(bench.units))")
                                    .font(DS.Font.caption)
                                    .foregroundStyle(.tertiary)
                            }
                        }
                        .padding(DS.Space.l)
                        .background(
                            RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                                .fill(isSel ? DS.Color.accentSoft : DS.Color.cardFill)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: DS.Radius.m, style: .continuous)
                                .stroke(isSel ? DS.Color.accent : DS.Color.hairline, lineWidth: isSel ? 1.5 : 1)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture { selected = bench }
                    }
                }
                .padding(DS.Space.xl)
            }

            Divider()

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Load Benchmark") {
                    viewModel.qsar.fetchMoleculeNet(selected)
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
            .padding(DS.Space.l)
        }
        .frame(width: 620, height: 540)
    }
}

// MARK: - Ligand Database Import View

private struct QSARLigandDBImportView: View {
    let dismiss: DismissAction
    @Environment(AppViewModel.self) private var viewModel
    @State private var selectedTarget: QSARState.LigandDBTargetOption?

    var body: some View {
        let targets = viewModel.qsar.availableLigandDBTargets(from: viewModel)
        VStack(spacing: 0) {
            HStack {
                Image(systemName: "cylinder.split.1x2")
                    .font(.title2)
                    .foregroundStyle(DS.Color.accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Import from Druse Ligand Database")
                        .font(DS.Font.stepTitle)
                    Text("Use experimental affinities (pKi/IC50), batch docking scores, or numeric custom columns as your QSAR target.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(DS.Space.xl)

            Divider()

            if targets.isEmpty {
                DSEmptyState(
                    "No Numeric Targets Found",
                    systemImage: "cylinder.split.1x2",
                    description: "Add ligands with experimental pKi/IC50, run batch docking, or import a CSV with numeric properties into the Ligand Database first."
                )
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                List(targets, id: \.option, selection: $selectedTarget) { item in
                    HStack {
                        Text(item.option.title)
                            .font(DS.Font.body.weight(.medium))
                        Spacer()
                        Text("\(item.count) ligands")
                            .font(DS.Font.monoSmall)
                            .foregroundStyle(.secondary)
                    }
                    .tag(item.option)
                    .contentShape(Rectangle())
                    .onTapGesture { selectedTarget = item.option }
                }
                .listStyle(.inset)
                .onAppear {
                    if selectedTarget == nil { selectedTarget = targets.first?.option }
                }
            }

            Divider()

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Import Dataset") {
                    guard let target = selectedTarget else { return }
                    viewModel.qsar.importFromLigandDatabase(viewModel: viewModel, target: target)
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled(selectedTarget == nil)
                .keyboardShortcut(.defaultAction)
            }
            .padding(DS.Space.l)
        }
        .frame(width: 540, height: 400)
    }
}

// MARK: - Massive Local Database Importer (SDF / SMI / TSV / CSV)

private struct QSARCSVImportView: View {
    let dismiss: DismissAction
    @Environment(AppViewModel.self) private var viewModel

    @State private var fileURL: URL?
    @State private var preview: QSARDatasetService.FileImportPreview?
    @State private var delimiterOption: QSARDatasetService.DelimiterOption = .auto
    @State private var hasHeader: Bool = true
    @State private var smilesCol: String = ""
    @State private var targetCol: String = ""
    @State private var nameCol: String = ""
    @State private var maxCompounds: Int = 0
    @State private var deduplicateCanonical: Bool = true
    @State private var computeScaffolds: Bool = true
    @State private var errorText: String?

    private static let limitChoices: [(label: String, value: Int)] = [
        ("All molecules", 0),
        ("First 1,000", 1_000),
        ("First 5,000", 5_000),
        ("First 10,000", 10_000),
        ("First 25,000", 25_000),
        ("First 50,000", 50_000),
        ("First 100,000", 100_000)
    ]

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Image(systemName: "externaldrive.badge.plus")
                    .font(.title2)
                    .foregroundStyle(DS.Color.accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Import Database (SDF / SMI / TSV / CSV)")
                        .font(DS.Font.stepTitle)
                    Text("Stream massive molecular databases and map structure/SMILES, numeric target, and compound ID columns.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Choose File…") { pickFile() }
                    .buttonStyle(.borderedProminent)
            }
            .padding(DS.Space.xl)

            Divider()

            if let errorText {
                Text(errorText)
                    .font(DS.Font.secondary)
                    .foregroundStyle(DS.Color.danger)
                    .padding(.horizontal, DS.Space.xl)
                    .padding(.vertical, DS.Space.s)
            }

            if let preview, let fileURL {
                VStack(alignment: .leading, spacing: DS.Space.m) {
                    // File summary bar
                    HStack(spacing: DS.Space.m) {
                        Text(preview.format.rawValue)
                            .font(DS.Font.caption.weight(.bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(DS.Color.accentSoft, in: RoundedRectangle(cornerRadius: 4))
                            .foregroundStyle(DS.Color.accent)

                        Text(fileURL.lastPathComponent)
                            .font(DS.Font.sectionTitle)
                            .lineLimit(1)

                        Text("· \(formatBytes(preview.fileSizeBytes)) · ~\(preview.estimatedRowCount.formatted()) records · \(preview.headers.count) fields")
                            .font(DS.Font.secondary)
                            .foregroundStyle(.secondary)

                        Spacer()
                    }

                    // Delimiter & Header controls (for CSV / TSV / SMI)
                    if preview.format != .sdf {
                        HStack(spacing: DS.Space.xl) {
                            Picker("Delimiter", selection: $delimiterOption) {
                                ForEach(QSARDatasetService.DelimiterOption.allCases) { opt in
                                    Text(opt.rawValue).tag(opt)
                                }
                            }
                            .frame(width: 210)
                            .onChange(of: delimiterOption) { _, _ in
                                reloadPreview(url: fileURL, explicitHeader: hasHeader)
                            }

                            Toggle("First row is header", isOn: $hasHeader)
                                .font(DS.Font.label)
                                .onChange(of: hasHeader) { _, newVal in
                                    reloadPreview(url: fileURL, explicitHeader: newVal)
                                }

                            Text("Detected: \(preview.detectedDelimiterLabel)")
                                .font(DS.Font.caption)
                                .foregroundStyle(.tertiary)

                            Spacer()
                        }
                    }

                    // Column mapping pickers
                    HStack(spacing: DS.Space.l) {
                        Picker(preview.format == .sdf ? "Structure / SMILES" : "SMILES Column", selection: $smilesCol) {
                            ForEach(preview.headers, id: \.self) { h in
                                Text(h).tag(h)
                            }
                        }

                        Picker("Target (y)", selection: $targetCol) {
                            ForEach(preview.headers, id: \.self) { h in
                                Text(preview.numericColumns.contains(h) ? "\(h) (num)" : h).tag(h)
                            }
                        }

                        Picker("Compound Name", selection: $nameCol) {
                            Text("Auto (Row #)").tag("")
                            ForEach(preview.headers, id: \.self) { h in
                                Text(h).tag(h)
                            }
                        }
                    }

                    // Massive DB streaming options
                    HStack(spacing: DS.Space.xl) {
                        Picker("Import Limit", selection: $maxCompounds) {
                            ForEach(Self.limitChoices, id: \.value) { item in
                                Text(item.label).tag(item.value)
                            }
                        }
                        .frame(width: 220)

                        Toggle("Deduplicate canonical SMILES", isOn: $deduplicateCanonical)
                            .font(DS.Font.label)

                        Toggle("Precompute Murcko scaffolds", isOn: $computeScaffolds)
                            .font(DS.Font.label)
                            .help("Speeds up scaffold splitting; uncheck for 50k+ rows if you want instant import.")

                        Spacer()
                    }

                    // Highlighted sample preview table
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: DS.Space.m) {
                            Text("PREVIEW (FIRST \(preview.sampleRows.count) RECORDS)")
                                .font(DS.Font.eyebrow)
                                .foregroundStyle(.secondary)
                            Spacer()
                            HStack(spacing: DS.Space.m) {
                                Label("SMILES", systemImage: "square.fill").foregroundStyle(DS.Color.info)
                                Label("Target (y)", systemImage: "square.fill").foregroundStyle(DS.Color.success)
                                Label("Name", systemImage: "square.fill").foregroundStyle(DS.Color.pocket)
                            }
                            .font(DS.Font.caption)
                        }

                        ScrollView([.horizontal, .vertical]) {
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: DS.Space.s) {
                                    ForEach(preview.headers, id: \.self) { h in
                                        Text(h)
                                            .font(DS.Font.caption.weight(.semibold))
                                            .foregroundStyle(columnHeaderColor(h))
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 3)
                                            .frame(width: 140, alignment: .leading)
                                            .background(columnHighlightFill(h), in: RoundedRectangle(cornerRadius: 4))
                                            .lineLimit(1)
                                    }
                                }
                                Divider()
                                ForEach(Array(preview.sampleRows.enumerated()), id: \.offset) { _, row in
                                    HStack(spacing: DS.Space.s) {
                                        ForEach(0..<preview.headers.count, id: \.self) { idx in
                                            let colName = preview.headers[idx]
                                            Text(idx < row.count ? row[idx] : "")
                                                .font(DS.Font.monoSmall)
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 2)
                                                .frame(width: 140, alignment: .leading)
                                                .background(columnHighlightFill(colName).opacity(0.45), in: RoundedRectangle(cornerRadius: 3))
                                                .lineLimit(1)
                                        }
                                    }
                                }
                            }
                            .padding(DS.Space.s)
                        }
                        .frame(minHeight: 170)
                        .background(DS.Color.cardFill, in: RoundedRectangle(cornerRadius: DS.Radius.s))
                        .overlay(RoundedRectangle(cornerRadius: DS.Radius.s).stroke(DS.Color.hairline))
                    }
                }
                .padding(DS.Space.xl)
            } else {
                DSEmptyState(
                    "Select a Molecular Database File",
                    systemImage: "externaldrive.badge.plus",
                    description: "Supports massive SDF, SMI / SMILES, TSV, and CSV files. Only the first 256 KB is scanned for column mapping, then records stream in parallel."
                ) {
                    Button("Choose SDF / SMI / TSV / CSV…") { pickFile() }
                        .buttonStyle(.borderedProminent)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            Divider()

            HStack {
                if let preview, preview.estimatedRowCount > 25_000, maxCompounds == 0 {
                    Label("Large database (~\(preview.estimatedRowCount.formatted()) rows) — streamed in 2 MB chunks across all CPU cores.",
                          systemImage: "bolt.circle")
                        .font(DS.Font.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Import Dataset") {
                    importFile()
                }
                .buttonStyle(.borderedProminent)
                .disabled(fileURL == nil || smilesCol.isEmpty || targetCol.isEmpty)
                .keyboardShortcut(.defaultAction)
            }
            .padding(DS.Space.l)
        }
        .frame(width: 780, height: 590)
        .onAppear {
            if fileURL == nil { pickFile() }
        }
    }

    private func columnHeaderColor(_ col: String) -> Color {
        if col == smilesCol { return DS.Color.info }
        if col == targetCol { return DS.Color.success }
        if !nameCol.isEmpty && col == nameCol { return DS.Color.pocket }
        return .primary
    }

    private func columnHighlightFill(_ col: String) -> Color {
        if col == smilesCol { return DS.Color.info.opacity(0.14) }
        if col == targetCol { return DS.Color.success.opacity(0.14) }
        if !nameCol.isEmpty && col == nameCol { return DS.Color.pocket.opacity(0.14) }
        return .clear
    }

    private func formatBytes(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    private func pickFile() {
        let panel = NSOpenPanel()
        panel.title = "Choose QSAR Database (SDF, SMI, TSV, CSV)"
        var types: [UTType] = [.commaSeparatedText, .tabSeparatedText, .plainText, .data]
        for ext in ["sdf", "sd", "smi", "smiles", "ism", "can", "tsv", "csv"] {
            if let ut = UTType(filenameExtension: ext) { types.append(ut) }
        }
        panel.allowedContentTypes = types
        panel.allowsMultipleSelection = false
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor in
                delimiterOption = .auto
                reloadPreview(url: url, explicitHeader: nil)
            }
        }
    }

    private func reloadPreview(url: URL, explicitHeader: Bool?) {
        do {
            let prev = try QSARDatasetService.inspectDatabaseFile(
                url: url,
                delimiterOverride: delimiterOption,
                hasHeaderOverride: explicitHeader
            )
            fileURL = url
            preview = prev
            hasHeader = prev.hasHeader
            smilesCol = prev.guessedSMILESColumn ?? prev.headers.first ?? ""
            targetCol = prev.guessedTargetColumn ?? prev.headers.first(where: { $0 != smilesCol }) ?? ""
            nameCol = prev.guessedNameColumn ?? ""
            // For huge files (> 30k), default scaffolds off so streaming stays instant (computed on demand when training)
            if prev.estimatedRowCount > 30_000 {
                computeScaffolds = false
            }
            errorText = nil
        } catch {
            errorText = error.localizedDescription
        }
    }

    private func importFile() {
        guard let url = fileURL, let preview else { return }
        let opts = QSARDatasetService.FileImportOptions(
            format: preview.format,
            delimiter: delimiterOption,
            hasHeader: hasHeader,
            smilesColumn: smilesCol,
            targetColumn: targetCol,
            nameColumn: nameCol.isEmpty ? nil : nameCol,
            maxCompounds: maxCompounds,
            deduplicateCanonical: deduplicateCanonical,
            computeScaffolds: computeScaffolds
        )
        viewModel.qsar.importDatabaseFile(url: url, options: opts)
        dismiss()
    }
}
