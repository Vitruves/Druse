// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Step 3 — Ligands: the active ligand, quick SMILES entry and a searchable
/// library picker. Full library management (prepare, enumerate, import,
/// analogs) lives in the Ligand Database window (⌘L).
struct LigandDatabaseView: View {
    @Environment(AppViewModel.self) private var viewModel
    @Environment(\.openWindow) private var openWindow
    @State private var smilesInput: String = ""
    @State private var nameInput: String = ""
    /// Descriptors of the SMILES being typed: nil while unchecked, `.some(nil)` when RDKit rejects it.
    @State private var inputCheck: LigandDescriptors?? = nil
    @State private var lastAddedName: String?
    @State private var libraryFilter: String = ""
    @State private var preparingEntryIDs: Set<UUID> = []

    private var db: LigandDatabase { viewModel.ligandDB }

    /// Library rows shown inline before deferring to the Manager window.
    private let libraryRowLimit = 12

    var body: some View {
        DSStepScaffold {
            activeLigandCard
            addLigandCard
            libraryCard
        } footer: {
            footer
        }
    }

    // MARK: - Active ligand

    /// The library entry backing the active ligand (tracked ID first, then name).
    private var activeEntry: LigandEntry? {
        guard let lig = viewModel.molecules.ligand else { return nil }
        if let id = viewModel.activeLigandEntryID,
           let entry = db.entries.first(where: { $0.id == id }) {
            return entry
        }
        return db.entries.first { $0.name == lig.name }
    }

    @ViewBuilder
    private var activeLigandCard: some View {
        PanelCard("Active Ligand", icon: "hexagon") {
            if let lig = viewModel.molecules.ligand {
                let entry = activeEntry
                let smiles = lig.smiles ?? entry?.smiles ?? ""
                VStack(alignment: .leading, spacing: DS.Space.m) {
                    HStack(spacing: DS.Space.s) {
                        Circle()
                            .fill(DS.Color.ligand)
                            .frame(width: 8, height: 8)
                        Text(lig.name)
                            .font(DS.Font.sectionTitle)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer(minLength: DS.Space.xs)
                        Button {
                            viewModel.removeLigandFromView()
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(DS.Font.body)
                                .foregroundStyle(.secondary)
                                .frame(width: 20, height: 20)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.borderless)
                        .help("Unload ligand (keep in database)")
                        .accessibilityLabel("Remove active ligand")
                        .accessibilityIdentifier(AccessibilityID.ligClearLigand)
                    }

                    if !smiles.isEmpty {
                        LigandDepictionView(smiles: smiles)
                            .frame(height: 120)

                        HStack(alignment: .top, spacing: DS.Space.s) {
                            Text(smiles)
                                .font(DS.Font.mono)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                                .truncationMode(.middle)
                                .textSelection(.enabled)
                                .help(smiles)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            Button {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(smiles, forType: .string)
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(DS.Font.secondary)
                                    .foregroundStyle(.secondary)
                                    .frame(width: 20, height: 20)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.borderless)
                            .help("Copy SMILES")
                            .accessibilityLabel("Copy SMILES")
                        }
                    }

                    FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                        if let d = entry?.descriptors {
                            DSTag(String(format: "MW %.0f", d.molecularWeight))
                            DSTag("HBD \(d.hbd) · HBA \(d.hba)")
                            DSTag("RotB \(d.rotatableBonds)")
                            DSTag(d.lipinski ? "Ro5 pass" : "Ro5 fail",
                                  tone: d.lipinski ? .success : .warning,
                                  systemImage: d.lipinski ? "checkmark" : "exclamationmark.triangle")
                        }
                        DSTag("\(lig.heavyAtomCount) heavy atoms")
                    }
                }
            } else {
                HStack(alignment: .top, spacing: DS.Space.m) {
                    Image(systemName: "hexagon.dashed")
                        .font(.title2)
                        .symbolRenderingMode(.hierarchical)
                        .foregroundStyle(.tertiary)
                    VStack(alignment: .leading, spacing: DS.Space.xxs) {
                        Text("No active ligand")
                            .font(DS.Font.label.weight(.medium))
                        Text("Paste a SMILES below or pick a prepared compound from the library.")
                            .font(DS.Font.secondary)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    // MARK: - Add ligand

    @ViewBuilder
    private var addLigandCard: some View {
        PanelCard("Add Ligand", icon: "plus.circle") {
            VStack(alignment: .leading, spacing: DS.Space.s) {
                HStack(spacing: DS.Space.s) {
                    PastableTextField(
                        text: $smilesInput,
                        placeholder: "Paste SMILES…",
                        font: .monospacedSystemFont(ofSize: NSFont.smallSystemFontSize, weight: .regular),
                        onSubmit: { if !trimmedInput.isEmpty { addAndPrepareFromSMILES() } }
                    )
                    .accessibilityLabel("SMILES")
                    .accessibilityIdentifier(AccessibilityID.ligSmilesField)

                    Button(action: addAndPrepareFromSMILES) {
                        Label("Add & Prepare", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(DSPrimaryButtonStyle(fullWidth: false))
                    .fixedSize()
                    .disabled(trimmedInput.isEmpty || db.preparation.isRunning)
                    .help("Add this SMILES and prepare 3D coordinates at pH \(String(format: "%.1f", db.preparation.settings.pH)) (↩)")
                    .accessibilityIdentifier(AccessibilityID.ligAddSmiles)
                }

                if !trimmedInput.isEmpty {
                    smilesPreview
                        .transition(.opacity)
                }

                // One hint slot whose content swaps in place. Two views
                // cross-fading in a VStack overlap while the removed one
                // animates out, garbling both lines of text.
                PanelHint(
                    text: lastAddedName.map { "Added \($0) — preparing 3D coordinates at pH \(String(format: "%.1f", db.preparation.settings.pH))." }
                        ?? "Adds and prepares the dominant protonation state & 3D conformers automatically.",
                    icon: lastAddedName == nil ? "info.circle" : "checkmark.circle.fill",
                    color: lastAddedName == nil ? .secondary : DS.Color.success
                )
            }
            .task(id: lastAddedName) {
                // Restartable: each new add cancels the previous dismissal.
                guard lastAddedName != nil else { return }
                try? await Task.sleep(for: .seconds(3.0))
                guard !Task.isCancelled else { return }
                lastAddedName = nil
            }
            .task(id: trimmedInput) {
                inputCheck = nil
                let smiles = trimmedInput
                guard !smiles.isEmpty else { return }
                // Debounced: typing restarts the task, a paste is checked once.
                try? await Task.sleep(for: .milliseconds(250))
                guard !Task.isCancelled else { return }
                let descriptors = await Task.detached(priority: .userInitiated) {
                    RDKitBridge.computeDescriptors(smiles: smiles)
                }.value
                guard !Task.isCancelled else { return }
                inputCheck = .some(descriptors)
            }
        }
    }

    /// Live 2D depiction, parse check and an optional name for the SMILES being entered.
    @ViewBuilder
    private var smilesPreview: some View {
        VStack(alignment: .leading, spacing: DS.Space.s) {
            if case .some(.none) = inputCheck {
                PanelHint(
                    text: "RDKit could not parse this SMILES. Check brackets, ring closures and charges.",
                    icon: "exclamationmark.triangle.fill",
                    color: DS.Color.warning
                )
            } else {
                LigandDepictionView(smiles: trimmedInput)
                    .frame(height: 96)
                if case .some(.some(let d)) = inputCheck {
                    FlowLayout(spacing: DS.Space.xs, lineSpacing: DS.Space.xs) {
                        DSTag(String(format: "MW %.0f", d.molecularWeight))
                        DSTag("\(d.heavyAtomCount) heavy atoms")
                        DSTag(d.lipinski ? "Ro5 pass" : "Ro5 fail",
                              tone: d.lipinski ? .success : .warning,
                              systemImage: d.lipinski ? "checkmark" : "exclamationmark.triangle")
                    }
                }
            }
            HStack(spacing: DS.Space.s) {
                TextField("Name (optional, default \(defaultName))", text: $nameInput)
                    .textFieldStyle(.roundedBorder)
                    .font(DS.Font.label)
                    .onSubmit { addAndPrepareFromSMILES() }
                    .accessibilityLabel("Ligand name")
                    .help("Library name for this compound; leave empty to use \(defaultName)")

                Button("Add Only") { addFromSMILESOnly() }
                    .buttonStyle(DSSecondaryButtonStyle(fullWidth: false))
                    .fixedSize()
                    .disabled(trimmedInput.isEmpty)
                    .help("Add without running 3D preparation")
            }
        }
    }

    /// Name given to a compound added without an explicit name.
    private var defaultName: String { "Ligand_\(db.count + 1)" }

    private var trimmedInput: String {
        smilesInput.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Library

    private var filteredLibrary: [LigandEntry] {
        let query = libraryFilter.trimmingCharacters(in: .whitespaces)
        guard !query.isEmpty else { return db.entries }
        return db.entries.filter {
            $0.name.localizedCaseInsensitiveContains(query) ||
            $0.originalSMILES.localizedCaseInsensitiveContains(query)
        }
    }

    @ViewBuilder
    private var libraryCard: some View {
        let total = db.count
        let preparedCount = db.entries.filter(\.isPrepared).count

        PanelCard("Library", icon: "books.vertical", accessory: {
            if total > 0 {
                DSTag("\(preparedCount)/\(total) prepared", tone: preparedCount > 0 ? .success : .neutral)
                    .help("\(total) compounds in the library, \(preparedCount) prepared for docking")
            }
        }) {
            VStack(alignment: .leading, spacing: DS.Space.m) {
                if total == 0 {
                    Text("The library is empty. Add a SMILES above, or open the Manager to draw or import compounds.")
                        .font(DS.Font.secondary)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    if total > 6 {
                        librarySearchField
                    }
                    libraryList
                    if preparedCount == 0 {
                        PanelHint(
                            text: "No compound is prepared yet — open the Manager and run Prepare.",
                            icon: "exclamationmark.triangle.fill",
                            color: DS.Color.warning
                        )
                    }
                }

                Button { openWindow(id: "ligand-database") } label: {
                    Label("Open Ligand Manager…", systemImage: "tablecells")
                }
                .buttonStyle(.dsSecondary)
                .help("Open the Ligand Database window (⌘L)")
                .accessibilityIdentifier(AccessibilityID.ligOpenManager)

                PanelButtonGrid(columns: 2) {
                    Button {
                        if db.save() {
                            viewModel.log.success("Saved \(db.count) ligands", category: .molecule)
                        }
                    } label: {
                        Label("Save", systemImage: "square.and.arrow.down")
                    }
                    .buttonStyle(.dsSecondary)
                    .disabled(total == 0)
                    .help("Save the ligand library to Application Support")
                    .accessibilityIdentifier(AccessibilityID.ligSaveDB)

                    Button { db.load() } label: {
                        Label("Load", systemImage: "folder")
                    }
                    .buttonStyle(.dsSecondary)
                    .help("Reload the saved ligand library")
                    .accessibilityIdentifier(AccessibilityID.ligLoadDB)
                }
            }
        }
    }

    private var librarySearchField: some View {
        DSSearchField(text: $libraryFilter, prompt: "Filter by name or SMILES")
    }

    @ViewBuilder
    private var libraryList: some View {
        let entries = filteredLibrary
        if entries.isEmpty {
            Text("No compound matches “\(libraryFilter)”.")
                .font(DS.Font.secondary)
                .foregroundStyle(.secondary)
        } else {
            VStack(spacing: DS.Space.xxs) {
                ForEach(Array(entries.prefix(libraryRowLimit).enumerated()), id: \.element.id) { index, entry in
                    libraryRow(entry, index: index)
                }
            }
            if entries.count > libraryRowLimit {
                Button { openWindow(id: "ligand-database") } label: {
                    Text("+ \(entries.count - libraryRowLimit) more in the Manager")
                        .font(DS.Font.secondary)
                }
                .buttonStyle(.borderless)
                .help("Open the Ligand Database window (⌘L)")
            }
        }
    }

    @ViewBuilder
    private func libraryRow(_ entry: LigandEntry, index: Int) -> some View {
        let isActive = viewModel.activeLigandEntryID == entry.id
            || (viewModel.activeLigandEntryID == nil && viewModel.molecules.ligand?.name == entry.name)
        let canUse = entry.hasPreparedStructure

        HStack(spacing: DS.Space.m) {
            // Mini depiction so compounds are recognisable by shape, not only by name.
            thumbnail(entry)
                .frame(width: 40, height: 40)
                .overlay(alignment: .topLeading) {
                    if isActive {
                        Circle()
                            .fill(DS.Color.ligand)
                            .frame(width: 8, height: 8)
                            .offset(x: -3, y: -3)
                            .accessibilityHidden(true)
                    }
                }

            VStack(alignment: .leading, spacing: 1) {
                Text(entry.name)
                    .font(DS.Font.label.weight(isActive ? .semibold : .regular))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(entry.smiles)
                if let d = entry.descriptors {
                    Text(String(format: "%.0f Da", d.molecularWeight))
                        .font(DS.Font.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }

            Spacer(minLength: DS.Space.xs)

            if preparingEntryIDs.contains(entry.id) {
                ProgressView()
                    .controlSize(.mini)
                    .help("Preparing \(entry.name)…")
            } else if !canUse {
                statusTag(entry)
                Button {
                    prepareInline(entry)
                } label: {
                    Label("Prepare", systemImage: "wand.and.stars")
                        .font(DS.Font.secondary.weight(.medium))
                }
                .buttonStyle(.borderless)
                .foregroundStyle(DS.Color.accent)
                .disabled(entry.smiles.isEmpty || db.preparation.isRunning)
                .help("Prepare \(entry.name) at pH \(String(format: "%.1f", db.preparation.settings.pH))")
                .accessibilityIdentifier(AccessibilityID.ligUseEntry(index))
            } else {
                statusTag(entry)

                Button {
                    useAsLigand(entry)
                } label: {
                    Text(isActive ? "Active" : "Use")
                        .font(DS.Font.secondary.weight(.medium))
                        .frame(minWidth: 36)
                }
                .buttonStyle(.borderless)
                .foregroundStyle(isActive ? DS.Color.ligand : DS.Color.accent)
                .disabled(isActive)
                .help(isActive ? "This is the active ligand" : "Use \(entry.name) as the docking ligand")
                .accessibilityIdentifier(AccessibilityID.ligUseEntry(index))
            }
        }
        .padding(.horizontal, DS.Space.s)
        .padding(.vertical, DS.Space.xs)
        // Neutral fill for the active row; the ligand dot and "Active" label carry the meaning.
        .background(
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .fill(isActive ? DS.Color.controlFill : Color.clear)
        )
        .contentShape(Rectangle())
        .accessibilityElement(children: .contain)
        .accessibilityLabel(isActive ? "\(entry.name), active ligand" : entry.name)
    }

    @ViewBuilder
    private func thumbnail(_ entry: LigandEntry) -> some View {
        if entry.smiles.isEmpty {
            RoundedRectangle(cornerRadius: DS.Radius.s, style: .continuous)
                .fill(DS.Color.controlFill)
                .overlay {
                    Image(systemName: "hexagon")
                        .font(DS.Font.label)
                        .foregroundStyle(.tertiary)
                }
                .accessibilityHidden(true)
        } else {
            LigandDepictionView(smiles: entry.smiles)
        }
    }

    private func statusTag(_ entry: LigandEntry) -> some View {
        let status = LigandPrepStatus(entry)
        return status.tag.help(entry.preparationError ?? status.help)
    }

    // MARK: - Footer

    @ViewBuilder
    private var footer: some View {
        HStack(spacing: DS.Space.m) {
            if let lig = viewModel.molecules.ligand {
                Label {
                    Text(lig.name).lineLimit(1).truncationMode(.middle)
                } icon: {
                    Circle().fill(DS.Color.ligand).frame(width: 8, height: 8)
                }
                .font(DS.Font.secondary)
                .foregroundStyle(.secondary)
                Spacer(minLength: DS.Space.s)
                DSNextStepButton(.bindingSite)
                    .fixedSize()
            } else {
                Text("Choose a ligand to continue to the binding site.")
                    .font(DS.Font.secondary)
                    .foregroundStyle(.secondary)
                Spacer(minLength: 0)
            }
        }
        .frame(maxWidth: .infinity)
    }

    // MARK: - Actions

    private func addAndPrepareFromSMILES() {
        let smiles = trimmedInput
        guard !smiles.isEmpty else { return }
        let typedName = nameInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = typedName.isEmpty ? defaultName : typedName
        db.addFromSMILES(smiles, name: name)
        let added = db.entries.last
        smilesInput = ""
        nameInput = ""
        lastAddedName = name
        if let entry = added {
            prepareInline(entry, activateWhenDone: viewModel.molecules.ligand == nil)
        }
    }

    private func addFromSMILESOnly() {
        let smiles = trimmedInput
        guard !smiles.isEmpty else { return }
        let typedName = nameInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = typedName.isEmpty ? defaultName : typedName
        db.addFromSMILES(smiles, name: name)
        smilesInput = ""
        nameInput = ""
        lastAddedName = name
    }

    private func prepareInline(_ entry: LigandEntry, activateWhenDone: Bool = false) {
        let id = entry.id
        preparingEntryIDs.insert(id)
        let run = db.preparation.prepare([entry], mode: .dominant)
        Task {
            _ = await run.value
            preparingEntryIDs.remove(id)
            if activateWhenDone,
               let prepared = db.entries.first(where: { $0.id == id }),
               prepared.hasPreparedStructure {
                useAsLigand(prepared)
            }
        }
    }

    private func useAsLigand(_ entry: LigandEntry) {
        guard entry.hasPreparedStructure else {
            viewModel.log.warn("\(entry.name) needs a prepared 3D structure — prepare it first", category: .molecule)
            return
        }
        let mol = Molecule(name: entry.name, atoms: entry.atoms, bonds: entry.bonds, title: entry.smiles, smiles: entry.smiles)
        viewModel.setLigandForDocking(mol, entryID: entry.id)
    }
}
