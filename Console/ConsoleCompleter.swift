// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - Completion candidates

/// One completion for the word being typed at the end of a command line.
///
/// `range` addresses the line the completion was computed for; `text` replaces it (it already
/// carries the trailing space, `=`, `/` or `:` that lets the user keep typing). Rich UIs show
/// `display`, `kind` and `summary`; plain UIs only need `applied(to:)`.
struct ConsoleCompletion: Equatable, Sendable {
    /// What the candidate completes; drives icons in the in-app popup and styling in the REPL.
    enum Kind: Sendable {
        case command, subcommand, option, value, variable, path, ligand, structure
    }

    /// Text that replaces `range`.
    let text: String
    /// Label shown in lists ("exhaustiveness=", "ligands/", "$ph", "aspirin", "A:ASP25").
    let display: String
    let kind: Kind
    /// One-line description taken from the registry or live workspace state.
    let summary: String
    /// Range of the partial word being replaced, in the line passed to the completer.
    let range: Range<String.Index>

    /// The full line with this completion applied.
    func applied(to line: String) -> String {
        line.replacingCharacters(in: range, with: text)
    }
}

// MARK: - Workspace & disk completion snapshot

/// Pure value-type snapshot of live workspace entities and lightweight disk caches.
///
/// Keeping this decoupled from `AppViewModel` lets `ConsoleCompleter` stay pure and testable
/// while serving three callers from one engine:
/// - In-app console (`ConsoleCompletionSnapshot.from(viewModel:)`)
/// - Headless interactive REPL (`ConsoleCompletionSnapshot.from(viewModel:)`)
/// - Terminal shell dynamic completions (`ConsoleCompletionSnapshot.forTerminalShell()`)
struct ConsoleCompletionSnapshot: Sendable {
    struct Entry: Sendable, Equatable {
        let value: String
        let summary: String
    }

    struct ResidueInfo: Sendable, Equatable {
        /// Canonical label such as `"A:ASP25"`.
        let label: String
        let chainID: String
        let name: String
        let sequenceNumber: Int
        let isWater: Bool
        let isRotatable: Bool
        let isInPocket: Bool
        let isCovalentTarget: Bool
        let atomNames: [String]
        let summary: String
    }

    struct LigandInfo: Sendable, Equatable {
        let name: String
        let isEnumerated: Bool
        let parentName: String?
        let isPrepared: Bool
        let summary: String
        /// Enumerated child form entries (`value`: form label or 1-based index, `summary`: details).
        var forms: [Entry] = []
    }

    var proteinName: String?
    var chains: [Entry] = []
    var residues: [ResidueInfo] = []
    var residueNames: [Entry] = []
    var flexibleResidues: [Entry] = []
    var ligands: [LigandInfo] = []
    var activeLigandName: String?
    var pockets: [Entry] = []
    var subsets: [Entry] = []
    var poses: [Entry] = []
    var clusters: [Entry] = []
    var constraints: [Entry] = []
    var analogs: [Entry] = []
    var cachedPDBs: [Entry] = []
    var qsarCategories: [Entry] = []
    var covalentReactions: [Entry] = []
    var functionalGroups: [Entry] = []

    static let empty = ConsoleCompletionSnapshot()

    /// Well-known PDB entries offered as helpful examples when nothing is cached yet.
    static let examplePDBs: [Entry] = [
        Entry(value: "1HSG", summary: "HIV-1 protease + indinavir (example)"),
        Entry(value: "4HHB", summary: "Human deoxyhemoglobin (example)"),
        Entry(value: "3ERT", summary: "Estrogen receptor + 4-hydroxytamoxifen (example)"),
        Entry(value: "1IEP", summary: "Abl kinase + imatinib (example)"),
        Entry(value: "6LU7", summary: "SARS-CoV-2 main protease Mpro (example)")
    ]

    /// Reactive residue 3-letter names supported by covalent docking.
    private static let covalentResidueNames: Set<String> = ["CYS", "SER", "THR", "LYS", "TYR", "HIS"]

    /// Builds a snapshot from the live `AppViewModel` (for in-app console and headless REPL).
    @MainActor
    static func from(viewModel vm: AppViewModel) -> ConsoleCompletionSnapshot {
        var snap = ConsoleCompletionSnapshot()

        // Protein, chains, residues
        if let protein = vm.molecules.protein {
            snap.proteinName = protein.name
            snap.chains = protein.chains.map { chain in
                let count = chain.residueIndices.count
                let hidden = vm.workspace.hiddenChainIDs.contains(chain.id) ? ", hidden" : ""
                return Entry(value: chain.id, summary: "\(chain.type.label.lowercased()), \(count) residues\(hidden)")
            }

            let pocketResidueSet = Set(vm.docking.selectedPocket?.residueIndices ?? [])
            var nameCounts: [String: Int] = [:]
            snap.residues.reserveCapacity(protein.residues.count)

            for (idx, residue) in protein.residues.enumerated() {
                let label = residue.chainID.isEmpty
                    ? "\(residue.name)\(residue.sequenceNumber)"
                    : "\(residue.chainID):\(residue.name)\(residue.sequenceNumber)"
                let atomNames = residue.atomIndices.compactMap { i -> String? in
                    guard protein.atoms.indices.contains(i) else { return nil }
                    let n = protein.atoms[i].name.trimmingCharacters(in: .whitespaces)
                    return n.isEmpty ? nil : n
                }
                let upper = residue.name.uppercased()
                nameCounts[upper, default: 0] += 1
                let inPocket = pocketResidueSet.contains(idx)
                let rotatable = !residue.isWater && RotamerLibrary.rotamers(for: residue.name) != nil
                let covalent = Self.covalentResidueNames.contains(upper)
                var parts: [String] = []
                if inPocket { parts.append("pocket") }
                if residue.isWater {
                    parts.append("water")
                } else if !residue.isStandard {
                    parts.append("het")
                }
                parts.append("\(residue.atomIndices.count) atoms")
                snap.residues.append(ResidueInfo(
                    label: label,
                    chainID: residue.chainID,
                    name: upper,
                    sequenceNumber: residue.sequenceNumber,
                    isWater: residue.isWater,
                    isRotatable: rotatable,
                    isInPocket: inPocket,
                    isCovalentTarget: covalent,
                    atomNames: atomNames,
                    summary: parts.joined(separator: ", ")
                ))
            }

            snap.residueNames = nameCounts.keys.sorted().map { name in
                let c = nameCounts[name] ?? 0
                return Entry(value: name, summary: "\(c) residue\(c == 1 ? "" : "s") in \(protein.name)")
            }

            // Flexible residues currently configured
            let flexNums = vm.docking.flexibleResidueConfig.flexibleResidueIndices
            snap.flexibleResidues = flexNums.map { num in
                if let res = protein.residues.first(where: { $0.sequenceNumber == num && $0.isStandard }) {
                    let label = DockingResidueSpec.label(res)
                    return Entry(value: label, summary: "flexible sidechain")
                }
                return Entry(value: "\(num)", summary: "flexible sidechain")
            }
        }

        // Ligands (database entries + active ligand)
        snap.activeLigandName = vm.molecules.ligand?.name
        let dbEntries = vm.ligandDB.entries
        var formsByParent: [UUID: [Entry]] = [:]
        for entry in dbEntries where entry.isEnumerated {
            guard let parent = entry.parentID else { continue }
            let list = formsByParent[parent, default: []]
            let idx = list.count + 1
            var details: [String] = []
            if let kind = entry.formKind { details.append(kind.label) }
            if let pop = entry.populationWeight { details.append(String(format: "%.0f%%", pop * 100)) }
            let summary = details.isEmpty ? entry.name : "\(entry.name) (\(details.joined(separator: ", ")))"
            formsByParent[parent, default: []].append(Entry(value: "\(idx)", summary: summary))
        }

        snap.ligands = dbEntries.map { entry in
            var bits: [String] = []
            if entry.id == vm.activeLigandEntryID { bits.append("active") }
            if entry.isPrepared {
                bits.append("\(entry.conformerCount) conf")
            } else if entry.preparationError != nil {
                bits.append("failed")
            } else {
                bits.append("unprepared")
            }
            if !entry.smiles.isEmpty {
                let short = entry.smiles.count > 36 ? String(entry.smiles.prefix(35)) + "…" : entry.smiles
                bits.append(short)
            }
            return LigandInfo(
                name: entry.name,
                isEnumerated: entry.isEnumerated,
                parentName: entry.parentName,
                isPrepared: entry.isPrepared,
                summary: bits.joined(separator: " · "),
                forms: formsByParent[entry.id] ?? []
            )
        }
        if let active = vm.molecules.ligand,
           !snap.ligands.contains(where: { $0.name.caseInsensitiveCompare(active.name) == .orderedSame }) {
            snap.ligands.insert(LigandInfo(
                name: active.name,
                isEnumerated: false,
                parentName: nil,
                isPrepared: true,
                summary: "active ligand (\(active.heavyAtomCount) heavy atoms)"
            ), at: 0)
        }

        // Pockets
        let selectedPocketID = vm.docking.selectedPocket?.id
        snap.pockets = vm.docking.detectedPockets.enumerated().map { idx, pocket in
            let star = pocket.id == selectedPocketID ? "* " : ""
            return Entry(
                value: "\(idx + 1)",
                summary: String(format: "%@%.0f Å³, druggability %.2f, %d res", star, pocket.volume, pocket.druggability, pocket.residueIndices.count)
            )
        }

        // Subsets
        snap.subsets = vm.workspace.residueSubsets.map { subset in
            Entry(value: subset.name, summary: "\(subset.residueIndices.count) residue\(subset.residueIndices.count == 1 ? "" : "s")")
        }

        // Docked poses & clusters
        let results = vm.docking.dockingResults
        let method = vm.docking.resultScoringMethod
        snap.poses = results.prefix(50).enumerated().map { idx, r in
            Entry(value: "\(idx + 1)", summary: "\(ConsoleFormat.score(r, method)), cluster \(r.clusterID)")
        }
        var clusterCounts: [Int: (count: Int, best: Float)] = [:]
        for r in results {
            if let existing = clusterCounts[r.clusterID] {
                clusterCounts[r.clusterID] = (existing.count + 1, min(existing.best, r.energy))
            } else {
                clusterCounts[r.clusterID] = (1, r.energy)
            }
        }
        snap.clusters = clusterCounts.keys.sorted().map { id in
            let info = clusterCounts[id]!
            return Entry(value: "\(id)", summary: String(format: "%d pose%@, best %.2f %@",
                                                        info.count, info.count == 1 ? "" : "s", info.best, method.unitLabel))
        }

        // Pharmacophore constraints
        snap.constraints = vm.docking.pharmacophoreConstraints.enumerated().map { idx, c in
            let state = c.isEnabled ? "on" : "off"
            return Entry(value: "\(idx + 1)", summary: "\(c.interactionType.rawValue) → \(c.targetLabel) (\(state))")
        }

        // Lead-opt analogs
        snap.analogs = vm.leadOpt.analogs.prefix(50).enumerated().map { idx, analog in
            let score = analog.bestScore.map { String(format: ", %.2f", $0) } ?? ""
            return Entry(value: "\(idx + 1)", summary: "\(analog.name)\(score)")
        }

        // Shared static + disk caches
        snap.populateStaticAndDiskCaches()
        return snap
    }

    /// Lightweight snapshot for `druse --complete` in a terminal shell (no `AppViewModel`, no Metal/RDKit).
    static func forTerminalShell() -> ConsoleCompletionSnapshot {
        var snap = ConsoleCompletionSnapshot()
        snap.populateStaticAndDiskCaches()
        snap.loadSavedLigandsFromDisk()
        return snap
    }

    /// Populates fast static catalogs and the local PDB cache directory.
    private mutating func populateStaticAndDiskCaches() {
        covalentReactions = [Entry(value: "auto", summary: "Auto-detect matching covalent warhead reaction")]
            + CovalentReactionLibrary.all.map { Entry(value: $0.id, summary: "\($0.name) (\($0.targetResidues.joined(separator: ",")))") }

        functionalGroups = FunctionalGroupCatalog.all.map {
            Entry(value: $0.id, summary: "\($0.displayName) [\($0.category.rawValue)]")
        }

        qsarCategories = QSAREngine.descriptorCategories.map {
            Entry(value: $0, summary: "cchem descriptor category")
        }

        cachedPDBs = Self.readCachedPDBIDs()
    }

    /// Reads 4-character PDB IDs cached on disk in `AppSettings.pdbCacheDirectory`.
    static func readCachedPDBIDs(in directoryPath: String? = nil) -> [Entry] {
        let raw = directoryPath
            ?? UserDefaults.standard.string(forKey: "settings.pdbCacheDirectory")
            ?? AppSettings.defaultPDBCacheDirectory
        let expanded = (raw as NSString).expandingTildeInPath
        guard let files = try? FileManager.default.contentsOfDirectory(atPath: expanded) else { return [] }
        var seen = Set<String>()
        var entries: [Entry] = []
        for file in files.sorted() {
            let lower = file.lowercased()
            guard lower.hasSuffix(".pdb") || lower.hasSuffix(".cif") || lower.hasSuffix(".pdb.gz") || lower.hasSuffix(".cif.gz") else { continue }
            let stem = String(file.prefix { $0 != "." }).uppercased()
            guard stem.count == 4, stem.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) }),
                  seen.insert(stem).inserted else { continue }
            entries.append(Entry(value: stem, summary: "cached PDB structure"))
        }
        return entries
    }

    /// Lightly reads entry names from the saved Ligand Database JSON (skipping 3D atom arrays).
    private mutating func loadSavedLigandsFromDisk() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        guard let url = appSupport?.appendingPathComponent("Druse/ligand_database.json"),
              let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? Int, size > 0, size < 25_000_000,
              let data = try? Data(contentsOf: url) else { return }

        struct LightWrapper: Decodable { let entries: [LightEntry] }
        struct LightEntry: Decodable {
            let name: String
            let smiles: String?
            let isPrepared: Bool?
            let parentName: String?
        }

        let decoded: [LightEntry]
        if let wrapper = try? JSONDecoder().decode(LightWrapper.self, from: data) {
            decoded = wrapper.entries
        } else if let plain = try? JSONDecoder().decode([LightEntry].self, from: data) {
            decoded = plain
        } else {
            return
        }

        var seen = Set<String>()
        ligands = decoded.prefix(200).compactMap { item -> LigandInfo? in
            guard seen.insert(item.name).inserted else { return nil }
            let status = (item.isPrepared ?? false) ? "saved, prepared" : "saved"
            let smi = item.smiles.map { $0.count > 32 ? String($0.prefix(31)) + "…" : $0 }
            return LigandInfo(
                name: item.name,
                isEnumerated: item.parentName != nil,
                parentName: item.parentName,
                isPrepared: item.isPrepared ?? false,
                summary: smi.map { "\(status) · \($0)" } ?? status
            )
        }
    }
}

// MARK: - Completer

/// Computes completions for the last statement of a command line from the command registry,
/// the defined `$variables`, the workspace snapshot (ligands, proteins, chains, residues,
/// pockets, poses…) and the file system (with molecular extension awareness).
///
/// Pure apart from reading directory listings, so it serves the in-app console, the headless
/// REPL and dynamic terminal shell completion (`druse --complete`) identically.
struct ConsoleCompleter {
    let commands: [ConsoleCommand]
    let variables: [String: String]
    /// Directory relative path completions resolve against.
    let directory: URL
    /// Dynamic workspace / disk context (ligands, proteins, chains, residues, pockets, poses…).
    var snapshot: ConsoleCompletionSnapshot = .empty
    /// Include REPL-only session commands (`exit`, `quit`).
    var includeREPLCommands: Bool = false

    /// Directory listings are capped so completing in a huge folder stays instant.
    private static let maxPathCandidates = 200
    /// Cap huge residue lists so completion popups stay responsive.
    private static let maxDynamicCandidates = 80

    /// Candidates for the word at the end of `line`, in display order (empty inside a comment).
    func completions(for line: String) -> [ConsoleCompletion] {
        completions(in: line[...])
    }

    /// Completions for a slice of the line; ranges index the underlying line, which lets
    /// `help <topic>` complete its topic as if it were typed at the start of a statement.
    private func completions(in line: Substring) -> [ConsoleCompletion] {
        guard let context = CompletionContext(line) else { return [] }
        let partial = context.partial

        if let variable = variableCompletions(partial) { return variable }

        guard let verbWord = context.words.first else {
            return verbCompletions(partial)
        }
        guard !verbWord.isQuoted, let command = commands.first(where: { $0.name == verbWord.text.lowercased() }) else { return [] }

        if command.name == "help" {
            let topicStart = context.words.dropFirst().first?.range.lowerBound ?? partial.range.lowerBound
            return completions(in: line[topicStart...]).filter { $0.kind == .command || $0.kind == .subcommand }
        }

        let afterVerb = Array(context.words.dropFirst())
        let positional = afterVerb.filter { !Self.isOptionWord($0) }
        let bareWords = positional.prefix { !$0.isQuoted }.map { $0.text.lowercased() }
        let form = Self.addressedForm(command, bareWords: bareWords)

        // key=partial-value
        if !partial.isQuoted, let equals = partial.text.firstIndex(of: "="),
           Self.isValidOptionKey(partial.text[..<equals]) {
            let key = partial.text[..<equals].lowercased()
            let options = form?.options ?? command.forms.flatMap(\.options)
            guard let option = options.first(where: { $0.name == key }) else { return [] }
            let valueStart = line.base.index(partial.range.lowerBound, offsetBy: key.count + 1)
            let value = Word(text: String(partial.text[partial.text.index(after: equals)...]),
                             range: valueStart..<partial.range.upperBound, isQuoted: false)
            return valueCompletions(for: option, typed: value, statementWords: afterVerb, positional: positional, form: form)
        }

        var candidates: [ConsoleCompletion] = []
        let typed = partial.text.lowercased()

        // Subcommand words continuing the bare words typed so far.
        if !partial.isQuoted, positional.count == bareWords.count {
            var seen = Set<String>()
            for candidate in command.forms where candidate.path.count > bareWords.count && candidate.path.starts(with: bareWords) {
                let next = candidate.path[bareWords.count]
                guard next.hasPrefix(typed), seen.insert(next).inserted else { continue }
                let path = bareWords + [next]
                let summary = command.forms.first { $0.path == path }?.summary
                    ?? "subcommands: " + command.forms.filter { $0.path.starts(with: path) }
                        .map { $0.path.dropFirst(path.count).joined(separator: " ") }.joined(separator: ", ")
                candidates.append(ConsoleCompletion(text: next + " ", display: next, kind: .subcommand,
                                                    summary: summary, range: partial.range))
            }
        }

        guard let form else { return candidates }

        // Value of the positional argument being typed.
        let index = positional.count - form.path.count
        if index >= 0, let argument = form.arguments.indices.contains(index) ? form.arguments[index]
            : (form.arguments.last?.isVariadic == true ? form.arguments.last : nil) {
            candidates += valueCompletions(for: argument, typed: partial, statementWords: afterVerb, positional: positional, form: form)
            // A required literal such as “of” in “select within 5 of …” takes precedence.
            if !argument.isOptional, case .choice(let words) = argument.type,
               words.count == 1, !candidates.isEmpty { return candidates }
        }

        // Option keys of the addressed form, minus the ones already given.
        if !partial.isQuoted {
            let used = Set(afterVerb.compactMap { word -> String? in
                guard Self.isOptionWord(word), let eq = word.text.firstIndex(of: "=") else { return nil }
                return word.text[..<eq].lowercased()
            })
            for option in form.options where !used.contains(option.name) && option.name.hasPrefix(typed) {
                candidates.append(ConsoleCompletion(text: option.name + "=", display: option.name + "=", kind: .option,
                                                    summary: option.summary, range: partial.range))
            }
        }

        // `set` also offers the variables already defined.
        if command.name == "set", afterVerb.isEmpty, !partial.isQuoted {
            let reserved = Set(form.options.map(\.name))
            for name in variables.keys.sorted() where !reserved.contains(name) && name.lowercased().hasPrefix(typed) {
                candidates.append(ConsoleCompletion(text: name + " = ", display: name, kind: .variable,
                                                    summary: "= " + (variables[name] ?? ""), range: partial.range))
            }
        }
        return candidates
    }

    /// Matching top-level command names (plus REPL `exit`/`quit` when enabled).
    private func verbCompletions(_ partial: Word) -> [ConsoleCompletion] {
        let typed = partial.text.lowercased()
        var results = commands.filter { $0.name.hasPrefix(typed) }.map {
            ConsoleCompletion(text: $0.name + " ", display: $0.name, kind: .command, summary: $0.summary, range: partial.range)
        }
        if includeREPLCommands {
            let replCommands = [
                ("exit", "Leave the interactive Druse prompt"),
                ("quit", "Leave the interactive Druse prompt (alias for exit)")
            ]
            for (name, summary) in replCommands where name.hasPrefix(typed) && !results.contains(where: { $0.display == name }) {
                results.append(ConsoleCompletion(text: name + " ", display: name, kind: .command, summary: summary, range: partial.range))
            }
        }
        return results
    }

    /// True when the line ends with a space right after a known verb or a subcommand prefix
    /// ("dock ", "ligand db "): the moment the in-app console opens its completion list without
    /// waiting for Tab.
    func isAtCommandBoundary(_ line: String) -> Bool {
        guard line.last == " ", let context = CompletionContext(line[...]), context.partial.text.isEmpty,
              let verb = context.words.first, !verb.isQuoted,
              let command = commands.first(where: { $0.name == verb.text.lowercased() }) else { return false }
        let rest = context.words.dropFirst()
        guard rest.allSatisfy({ !Self.isOptionWord($0) && !$0.isQuoted }) else { return false }
        let path = rest.map { $0.text.lowercased() }
        return command.forms.contains { $0.path.starts(with: path) }
    }

    // MARK: Forms & options

    /// The form the bare words address: the longest matching subcommand path, else the bare form.
    private static func addressedForm(_ command: ConsoleCommand, bareWords: [String]) -> ConsoleForm? {
        command.forms
            .filter { bareWords.starts(with: $0.path) }
            .max { $0.path.count < $1.path.count }
    }

    private static func isOptionWord(_ word: Word) -> Bool {
        guard !word.isQuoted, let equals = word.text.firstIndex(of: "=") else { return false }
        return isValidOptionKey(word.text[..<equals])
    }

    private static func isValidOptionKey(_ key: Substring) -> Bool {
        guard let first = key.first, first.isASCII && first.isLetter else { return false }
        return key.allSatisfy { $0 == "_" || $0 == "-" || ($0.isASCII && ($0.isLetter || $0.isNumber)) }
    }

    // MARK: Values

    /// Computes completions for one parameter from its semantic `completion` hint or its `type`.
    private func valueCompletions(
        for parameter: ConsoleParameter,
        typed: Word,
        statementWords: [Word],
        positional: [Word],
        form: ConsoleForm?
    ) -> [ConsoleCompletion] {
        switch parameter.completion {
        case .automatic:
            if parameter.type.isPath {
                return pathCompletions(typed, extensions: [], directoriesOnly: false)
            }
            guard !typed.isQuoted else { return [] }
            let lowered = typed.text.lowercased()
            return parameter.type.completions.filter { $0.hasPrefix(lowered) }.map {
                ConsoleCompletion(text: $0 + " ", display: $0, kind: .value,
                                  summary: parameter.summary, range: typed.range)
            }

        case .path(let extensions, let directoriesOnly):
            return pathCompletions(typed, extensions: extensions, directoriesOnly: directoriesOnly)

        case .ligand:
            let entries = snapshot.ligands.map { ConsoleCompletionSnapshot.Entry(value: $0.name, summary: $0.summary) }
            return entryCompletions(entries, typed: typed, kind: .ligand, quoteIfNeeded: true)

        case .ligandTargets(let commaSeparated):
            let keywords: [ConsoleCompletionSnapshot.Entry] = [
                .init(value: "all", summary: "Every source molecule in the Ligand Database"),
                .init(value: "unprepared", summary: "Entries not yet prepared in 3D"),
                .init(value: "prepared", summary: "Entries already prepared"),
                .init(value: "failed", summary: "Entries whose preparation failed")
            ]
            let ligands = snapshot.ligands.filter { !$0.isEnumerated }.map {
                ConsoleCompletionSnapshot.Entry(value: $0.name, summary: $0.summary)
            }
            if commaSeparated {
                return commaSeparatedCompletions(
                    presets: ["all", "prepared"].map { kw in keywords.first { $0.value == kw }! },
                    items: ligands,
                    typed: typed,
                    kind: .ligand
                )
            }
            return entryCompletions(keywords + ligands, typed: typed, kind: .ligand, quoteIfNeeded: true)

        case .ligandForm:
            let ligandArg = form.flatMap { f -> String? in
                let idx = f.path.count
                return positional.indices.contains(idx) ? positional[idx].text : nil
            }
            if let ligandArg,
               let ligand = snapshot.ligands.first(where: { $0.name.caseInsensitiveCompare(ligandArg) == .orderedSame }),
               !ligand.forms.isEmpty {
                return entryCompletions(ligand.forms, typed: typed, kind: .ligand)
            }
            return []

        case .pdbID:
            let entries = snapshot.cachedPDBs.isEmpty ? ConsoleCompletionSnapshot.examplePDBs : snapshot.cachedPDBs
            return entryCompletions(entries, typed: typed, kind: .structure)

        case .chain(let commaSeparated):
            if commaSeparated {
                return commaSeparatedCompletions(presets: [], items: snapshot.chains, typed: typed, kind: .structure)
            }
            return entryCompletions(snapshot.chains, typed: typed, kind: .structure)

        case .residue(let filter):
            return residueCompletions(filter: filter, typed: typed)

        case .residueAtom:
            return residueAtomCompletions(statementWords: statementWords, typed: typed)

        case .residueName:
            return entryCompletions(snapshot.residueNames, typed: typed, kind: .structure)

        case .pocket:
            return entryCompletions(snapshot.pockets, typed: typed, kind: .structure)

        case .subset:
            return entryCompletions(snapshot.subsets, typed: typed, kind: .structure, quoteIfNeeded: true)

        case .pose(let commaSeparated):
            if commaSeparated {
                return commaSeparatedCompletions(presets: [], items: snapshot.poses, typed: typed, kind: .value)
            }
            return entryCompletions(snapshot.poses, typed: typed, kind: .value)

        case .cluster:
            return entryCompletions(snapshot.clusters, typed: typed, kind: .value)

        case .constraint:
            return entryCompletions(snapshot.constraints, typed: typed, kind: .value)

        case .analog:
            return entryCompletions(snapshot.analogs, typed: typed, kind: .ligand)

        case .plifReference:
            var entries: [ConsoleCompletionSnapshot.Entry] = [
                .init(value: "ligand", summary: "Compare against the input/crystal ligand pose")
            ]
            entries += snapshot.poses.prefix(20).map {
                .init(value: "pose:\($0.value)", summary: "Compare against pose #\($0.value) (\($0.summary))")
            }
            return entryCompletions(entries, typed: typed, kind: .value)

        case .plifBit:
            return plifBitCompletions(typed: typed)

        case .covalentReaction:
            return entryCompletions(snapshot.covalentReactions, typed: typed, kind: .value)

        case .functionalGroups(let presets):
            let presetEntries: [ConsoleCompletionSnapshot.Entry] = presets.map { name in
                let desc: String = switch name {
                case "default": "Curated default substituent set"
                case "all": "Every functional group in the catalogue"
                case "none": "Do not exclude any functional group"
                default: "Preset"
                }
                return .init(value: name, summary: desc)
            }
            return commaSeparatedCompletions(presets: presetEntries, items: snapshot.functionalGroups, typed: typed, kind: .value)

        case .editFamilies:
            let presets: [ConsoleCompletionSnapshot.Entry] = [
                .init(value: "all", summary: "Enable all lead-optimization edit families")
            ]
            let items: [ConsoleCompletionSnapshot.Entry] = [
                .init(value: "scan", summary: "Add functional groups onto accessible C–H / exit-vector sites"),
                .init(value: "swap", summary: "Replace or remove existing substituents"),
                .init(value: "bioisostere", summary: "Apply medicinal-chemistry bioisostere replacements"),
                .init(value: "fluorine-scan", summary: "Install F, Me or CF3 on aromatic & sp³ C–H positions"),
                .init(value: "escape-flatness", summary: "Replace flat aryl rings with 3D sp³ bioisosteres (BCP, cPr, azetidine, oxetane)"),
                .init(value: "ring-closure", summary: "Rigidify nearby non-bonded atoms (2.6–4.3 Å) into local rings")
            ]
            return commaSeparatedCompletions(presets: presets, items: items, typed: typed, kind: .value)

        case .qsarCategory:
            return entryCompletions(snapshot.qsarCategories, typed: typed, kind: .value)

        case .color(let extras):
            let extraEntries = extras.map { name -> ConsoleCompletionSnapshot.Entry in
                let desc: String = switch name {
                case "element", "cpk": "Colour by element (CPK)"
                case "chain": "Colour each chain from the palette"
                case "default": "Restore default ligand carbon colour"
                default: "Built-in colour mode"
                }
                return .init(value: name, summary: desc)
            }
            let colors = ConsoleColor.named.map {
                ConsoleCompletionSnapshot.Entry(value: $0.0, summary: "Named colour (also accepts #rrggbb or r,g,b)")
            }
            return entryCompletions(extraEntries + colors, typed: typed, kind: .value)

        case .variableName:
            let entries = variables.keys.sorted().map {
                ConsoleCompletionSnapshot.Entry(value: $0, summary: "= \(variables[$0] ?? "")")
            }
            return entryCompletions(entries, typed: typed, kind: .variable)

        case .helpTopic:
            return []
        }
    }

    // MARK: Domain helpers

    /// Generic case-insensitive prefix + substring fallback matcher for domain entries.
    private func entryCompletions(
        _ entries: [ConsoleCompletionSnapshot.Entry],
        typed: Word,
        kind: ConsoleCompletion.Kind,
        quoteIfNeeded: Bool = false,
        suffix: String = " "
    ) -> [ConsoleCompletion] {
        let query = typed.text.lowercased()
        let prefixMatches: [ConsoleCompletionSnapshot.Entry]
        let substringMatches: [ConsoleCompletionSnapshot.Entry]
        if query.isEmpty {
            prefixMatches = entries
            substringMatches = []
        } else {
            prefixMatches = entries.filter { $0.value.lowercased().hasPrefix(query) }
            substringMatches = entries.filter {
                let lower = $0.value.lowercased()
                return !lower.hasPrefix(query) && lower.contains(query)
            }
        }
        return (prefixMatches + substringMatches).prefix(Self.maxDynamicCandidates).map { entry in
            let needsQuotes = quoteIfNeeded && (typed.isQuoted || entry.value.contains { " \t\n;#\"\\=".contains($0) })
            let text = (needsQuotes ? Self.quoted(entry.value) : entry.value) + suffix
            return ConsoleCompletion(text: text, display: entry.value, kind: kind, summary: entry.summary, range: typed.range)
        }
    }

    /// Completes comma-separated lists (`A,B`, `scan,swap`, `F,Cl,CF3`), excluding items already typed.
    private func commaSeparatedCompletions(
        presets: [ConsoleCompletionSnapshot.Entry],
        items: [ConsoleCompletionSnapshot.Entry],
        typed: Word,
        kind: ConsoleCompletion.Kind
    ) -> [ConsoleCompletion] {
        guard !typed.isQuoted else { return [] }
        let raw = typed.text
        let prefix: String
        let current: String
        let usedLower: Set<String>
        if let lastComma = raw.lastIndex(of: ",") {
            prefix = String(raw[...lastComma])
            current = String(raw[raw.index(after: lastComma)...])
            usedLower = Set(raw[..<lastComma].split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() })
        } else {
            prefix = ""
            current = raw
            usedLower = []
        }
        let query = current.lowercased()
        var results: [ConsoleCompletion] = []
        if prefix.isEmpty {
            for preset in presets where preset.value.lowercased().hasPrefix(query) {
                results.append(ConsoleCompletion(
                    text: preset.value + " ",
                    display: preset.value,
                    kind: kind,
                    summary: preset.summary,
                    range: typed.range
                ))
            }
        }
        let remaining = items.filter { !usedLower.contains($0.value.lowercased()) }
        let prefixes = query.isEmpty ? remaining : remaining.filter { $0.value.lowercased().hasPrefix(query) }
        let matched = prefixes.isEmpty ? remaining.filter { $0.value.lowercased().contains(query) } : prefixes
        for item in matched.prefix(Self.maxDynamicCandidates) {
            results.append(ConsoleCompletion(
                text: prefix + item.value,
                display: item.value,
                kind: kind,
                summary: item.summary,
                range: typed.range
            ))
        }
        return results
    }

    /// Residue completions filtered by role (`all`, `nonWater`, `rotatable`, `flexible`, `covalent`),
    /// prioritizing pocket-lining residues and matching `A:ASP25`, `ASP25`, or `25`.
    private func residueCompletions(filter: ConsoleCompletionHint.ResidueFilter, typed: Word) -> [ConsoleCompletion] {
        if filter == .flexible {
            return entryCompletions(snapshot.flexibleResidues, typed: typed, kind: .structure)
        }
        let pool: [ConsoleCompletionSnapshot.ResidueInfo] = switch filter {
        case .all: snapshot.residues
        case .nonWater: snapshot.residues.filter { !$0.isWater }
        case .rotatable: snapshot.residues.filter(\.isRotatable)
        case .covalent: snapshot.residues.filter(\.isCovalentTarget)
        case .flexible: []
        }
        let sorted = pool.sorted { a, b in
            if a.isInPocket != b.isInPocket { return a.isInPocket }
            if a.chainID != b.chainID { return a.chainID < b.chainID }
            return a.sequenceNumber < b.sequenceNumber
        }
        let query = typed.text.lowercased()
        let filtered: [ConsoleCompletionSnapshot.ResidueInfo]
        if query.isEmpty {
            filtered = sorted
        } else {
            let prefix = sorted.filter { $0.label.lowercased().hasPrefix(query) }
            let withoutChain = sorted.filter { res in
                !res.label.lowercased().hasPrefix(query) &&
                ("\(res.name)\(res.sequenceNumber)".lowercased().hasPrefix(query) || "\(res.sequenceNumber)".hasPrefix(query))
            }
            filtered = prefix + withoutChain
        }
        return filtered.prefix(Self.maxDynamicCandidates).map { res in
            ConsoleCompletion(text: res.label + " ", display: res.label, kind: .structure, summary: res.summary, range: typed.range)
        }
    }

    /// Completes atom names of the `residue=` option on the same statement (`constraint add ... residue=A:ASP189 atom=`).
    private func residueAtomCompletions(statementWords: [Word], typed: Word) -> [ConsoleCompletion] {
        guard let resWord = statementWords.first(where: { !$0.isQuoted && $0.text.lowercased().hasPrefix("residue=") }) else {
            return []
        }
        let spec = String(resWord.text.dropFirst("residue=".count)).lowercased()
        guard let residue = snapshot.residues.first(where: {
            $0.label.lowercased() == spec || "\($0.name)\($0.sequenceNumber)".lowercased() == spec || "\($0.sequenceNumber)" == spec
        }) else { return [] }
        let entries = residue.atomNames.map {
            ConsoleCompletionSnapshot.Entry(value: $0, summary: "atom of \(residue.label)")
        }
        return entryCompletions(entries, typed: typed, kind: .structure)
    }

    /// Completes `residue:interaction` specs for `plif filter`.
    private func plifBitCompletions(typed: Word) -> [ConsoleCompletion] {
        let raw = typed.text
        let colons = raw.indices.filter { raw[$0] == ":" }
        // `A:ASP189:<interaction>` or `ASP189:<interaction>` (when residue name/number already present before last colon)
        if let lastColon = colons.last {
            let before = String(raw[..<lastColon])
            let hasResidueNumber = before.contains(where: \.isNumber)
            if colons.count >= 2 || hasResidueNumber {
                let prefix = String(raw[...lastColon])
                let bitTyped = String(raw[raw.index(after: lastColon)...]).lowercased()
                let shortcuts: [(String, String)] = [
                    ("hbd", "Hydrogen-bond donor (backbone or sidechain)"),
                    ("hba", "Hydrogen-bond acceptor (backbone or sidechain)"),
                    ("hbond", "Any hydrogen bond (donor or acceptor)"),
                    ("ionic", "Ionic / salt bridge"),
                    ("pi", "π-π stacking or π-cation"),
                    ("hydrophobic", "Hydrophobic contact"),
                    ("halogen", "Halogen bond"),
                    ("metal", "Metal coordination"),
                    ("water", "Water-bridged interaction")
                ] + PLIFInteractionBit.allCases.map { ($0.rawValue, $0.displayName) }
                var seen = Set<String>()
                return shortcuts.filter { seen.insert($0.0).inserted && $0.0.hasPrefix(bitTyped) }.map { code, desc in
                    ConsoleCompletion(text: prefix + code + " ", display: prefix + code, kind: .value, summary: desc, range: typed.range)
                }
            }
        }
        // Complete pocket/non-water residue followed by `:` so the next Tab offers interaction types.
        return residueCompletions(filter: .nonWater, typed: typed).map { item in
            let label = item.display
            return ConsoleCompletion(text: label + ":", display: label + ":", kind: .structure, summary: item.summary, range: typed.range)
        }
    }

    /// `$na…` / `${na…` at the end of the word: the matching variable names, keeping the text before `$`.
    private func variableCompletions(_ word: Word) -> [ConsoleCompletion]? {
        guard let dollar = word.text.lastIndex(of: "$") else { return nil }
        var name = word.text[word.text.index(after: dollar)...]
        let braced = name.hasPrefix("{")
        if braced { name = name.dropFirst() }
        guard name.allSatisfy({ $0 == "_" || ($0.isASCII && ($0.isLetter || $0.isNumber)) }) else { return nil }
        let before = word.text[..<dollar]
        let quote = word.isQuoted ? "\"" : ""
        return variables.keys.sorted().filter { $0.hasPrefix(name) }.map { variable in
            let reference = braced ? "${\(variable)}" : "$\(variable)"
            return ConsoleCompletion(text: quote + before + reference, display: reference, kind: .variable,
                                     summary: "= " + (variables[variable] ?? ""), range: word.range)
        }
    }

    /// Entries of the directory being typed whose names start with the typed last component.
    /// Folders end in `/` so completion can continue into them; matching molecular file extensions
    /// are prioritized first with descriptive labels; names needing quotes get quoted.
    private func pathCompletions(_ word: Word, extensions: [String], directoriesOnly: Bool) -> [ConsoleCompletion] {
        let typed = word.text
        let typedDirectory: String
        let namePrefix: String
        if typed.isEmpty || typed.hasSuffix("/") {
            typedDirectory = typed
            namePrefix = ""
        } else if let slash = typed.lastIndex(of: "/") {
            typedDirectory = String(typed[...slash])
            namePrefix = String(typed[typed.index(after: slash)...])
        } else if typed == "~" {
            typedDirectory = "~/"
            namePrefix = ""
        } else {
            typedDirectory = ""
            namePrefix = typed
        }
        let directoryURL = typedDirectory.isEmpty
            ? directory
            : ConsoleBinder.resolvePath(typedDirectory, relativeTo: directory)
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directoryURL.path) else { return [] }

        let showHidden = namePrefix.hasPrefix(".")
        let prefix = namePrefix.lowercased()
        let allowedExts = Set(extensions.map { $0.lowercased() })

        struct PathCandidate {
            let name: String
            let isDirectory: Bool
            let matchesExtension: Bool
            let ext: String
        }

        let candidates: [PathCandidate] = names.compactMap { name -> PathCandidate? in
            guard (showHidden || !name.hasPrefix(".")), name.lowercased().hasPrefix(prefix) else { return nil }
            var isDirectory: ObjCBool = false
            FileManager.default.fileExists(atPath: directoryURL.appendingPathComponent(name).path, isDirectory: &isDirectory)
            let isDir = isDirectory.boolValue
            let ext = (name as NSString).pathExtension.lowercased()
            let matchesExt = !allowedExts.isEmpty && allowedExts.contains(ext)
            if directoriesOnly && !isDir { return nil }
            return PathCandidate(name: name, isDirectory: isDir, matchesExtension: matchesExt, ext: ext)
        }

        // When extensions are expected, show matching files + folders first; hide unrelated files
        // when nothing is typed yet and matching files or folders already exist.
        let prioritized: [PathCandidate]
        if !allowedExts.isEmpty {
            let preferred = candidates
                .filter { $0.matchesExtension || $0.isDirectory }
                .sorted { a, b in
                    if a.matchesExtension != b.matchesExtension { return a.matchesExtension }
                    return a.name.localizedStandardCompare(b.name) == .orderedAscending
                }
            let others = candidates
                .filter { !$0.matchesExtension && !$0.isDirectory }
                .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
            prioritized = (!preferred.isEmpty && namePrefix.isEmpty) ? preferred : (preferred + others)
        } else {
            prioritized = candidates.sorted { a, b in
                if a.isDirectory != b.isDirectory { return a.isDirectory }
                return a.name.localizedStandardCompare(b.name) == .orderedAscending
            }
        }

        return prioritized.prefix(Self.maxPathCandidates).map { item in
            let path = typedDirectory + item.name
            let needsQuotes = word.isQuoted || path.contains { " \t\n;#\"\\=".contains($0) }
            var text = path
            if needsQuotes {
                let escaped = Self.escapeQuoted(path)
                text = "\"" + escaped
                if !item.isDirectory { text += "\"" }
            }
            // A `.druse` project directory is a complete target (trailing space), while regular
            // directories end with `/` so the user can keep navigating into them.
            let isProjectBundle = item.isDirectory && allowedExts.contains("druse") && item.ext == "druse"
            if isProjectBundle {
                if needsQuotes { text += "\"" }
                text += " "
            } else {
                text += item.isDirectory ? "/" : " "
            }
            let summary: String
            if isProjectBundle {
                summary = "Druse project"
            } else if item.isDirectory {
                summary = "folder"
            } else {
                summary = Self.fileDescription(forExtension: item.ext)
            }
            return ConsoleCompletion(
                text: text,
                display: item.name + (item.isDirectory && !isProjectBundle ? "/" : ""),
                kind: .path,
                summary: summary,
                range: word.range
            )
        }
    }

    private static func fileDescription(forExtension ext: String) -> String {
        switch ext {
        case "pdb", "ent": "PDB protein structure"
        case "cif", "mmcif": "mmCIF structure"
        case "sdf", "sd", "mol": "SDF/MOL ligand structure"
        case "mol2": "MOL2 ligand structure"
        case "smi", "smiles": "SMILES ligand library"
        case "csv", "tsv": "tabular data"
        case "json": "JSON data"
        case "druse": "DruseScript file"
        case "png", "jpg", "jpeg", "tiff": "image"
        case "log", "txt": "text file"
        default: "file"
        }
    }

    private static func escapeQuoted(_ text: String) -> String {
        text.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\t", with: "\\t")
            .replacingOccurrences(of: "\n", with: "\\n")
    }

    private static func quoted(_ text: String) -> String {
        "\"" + escapeQuoted(text) + "\""
    }
}

// MARK: - Line scanning

/// A word of the statement being completed. `text` is unquoted; `range` covers the raw text
/// including an opening quote.
private struct Word {
    let text: String
    let range: Range<String.Index>
    let isQuoted: Bool
}

/// The last statement of a line split into finished words plus the partial word at the end
/// (empty when the line ends in a blank). Tolerates an unterminated quote; nil inside a comment.
private struct CompletionContext {
    let words: [Word]
    let partial: Word

    init?(_ line: Substring) {
        var words: [Word] = []
        var index = line.startIndex
        var current: (start: String.Index, text: String, quoted: Bool, inQuote: Bool)?

        func finish(at end: String.Index) {
            if let word = current {
                words.append(Word(text: word.text, range: word.start..<end, isQuoted: word.quoted))
            }
            current = nil
        }

        while index < line.endIndex {
            let c = line[index]
            if current?.inQuote == true {
                if c == "\"" {
                    current?.inQuote = false
                } else if c == "\\", line.index(after: index) < line.endIndex {
                    index = line.index(after: index)
                    switch line[index] {
                    case "t": current?.text.append("\t")
                    case "n": current?.text.append("\n")
                    default: current?.text.append(line[index])
                    }
                } else {
                    current?.text.append(c)
                }
            } else if c == " " || c == "\t" || c == "\n" || c == "\r" {
                finish(at: index)
                if c == "\n" || c == "\r" { words.removeAll() }
            } else if c == ";" {
                finish(at: index)
                words.removeAll()
            } else if c == "#" && current == nil {
                return nil
            } else if c == "\"" {
                if current == nil {
                    current = (index, "", true, true)
                } else {
                    current?.inQuote = true
                }
            } else {
                if current == nil { current = (index, "", false, false) }
                current?.text.append(c)
            }
            index = line.index(after: index)
        }

        if let word = current {
            partial = Word(text: word.text, range: word.start..<line.endIndex, isQuoted: word.quoted)
        } else {
            partial = Word(text: "", range: line.endIndex..<line.endIndex, isQuoted: false)
        }
        self.words = words
    }
}
