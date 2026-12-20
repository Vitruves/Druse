// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// MARK: - File Loading, PDB Fetching, Search, Test Data

extension AppViewModel {

    // MARK: - Load Test Data

    func loadCaffeine() {
        let mol = TestMolecules.caffeine()
        setLigandForDocking(mol)
        log.debug("[Loading] Loaded test caffeine ligand (\(mol.atoms.count) atoms)", category: .molecule)
    }

    func loadAlanineDipeptide() {
        let mol = TestMolecules.alanineDipeptide()
        replaceReceptor(mol)
        pushToRenderer()
        renderer?.fitToContent()
        log.debug("[Loading] Loaded test alanine dipeptide (\(mol.atoms.count) atoms)", category: .molecule)
    }

    func loadBoth() {
        loadAlanineDipeptide()
        loadCaffeine()
    }

    // MARK: - PDB Loading

    /// Fetches and loads a PDB entry. The returned task completes when loading has finished
    /// and yields whether the entry was loaded.
    @discardableResult
    func loadFromPDB(id: String) -> Task<Bool, Never> {
        cancelLoading()
        workspace.isLoading = true
        let upper = id.uppercased()
        let cached = PDBService.isCached(id: id)
        workspace.loadingMessage = cached ? "Loading \(upper) from cache…" : "Fetching \(upper)…"
        log.info(cached
                 ? "Loading PDB \(upper) from local cache..."
                 : "Fetching PDB \(upper) from RCSB...",
                 category: .network)

        let task = Task {
            guard !Task.isCancelled else { return false }
            var loaded = false
            do {
                let content = try await PDBService.shared.fetchPDBFile(id: id)
                try Task.checkCancellation()
                workspace.loadingMessage = "Parsing..."

                let result = await Task.detached { PDBParser.parse(content) }.value

                try Task.checkCancellation()
                guard result.protein != nil || !result.ligands.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
                if let protData = result.protein {
                    let mol = Molecule(name: protData.name, atoms: protData.atoms,
                                       bonds: protData.bonds, title: protData.title)
                    mol.secondaryStructureAssignments = protData.ssRanges.map {
                        (start: $0.start, end: $0.end, type: $0.type, chain: $0.chain)
                    }
                    replaceReceptor(mol, rawPDB: content)
                } else {
                    replaceReceptor(nil)
                    log.info("[PDB] No protein data found in \(id.uppercased())", category: .pdb)
                }

                if let firstLig = result.ligands.first {
                    let ligMol = Molecule(name: firstLig.name, atoms: firstLig.atoms,
                                          bonds: firstLig.bonds, title: firstLig.title, smiles: firstLig.smiles)
                    setLigandForDocking(ligMol)

                    // Crystal ligands carry no hydrogens or charges: keep them unprepared (still
                    // dockable as-is for redocking) until the user runs ligand preparation.
                    for ligData in result.ligands {
                        let entry = LigandEntry(
                            name: ligData.name,
                            smiles: ligData.smiles ?? "",
                            atoms: ligData.atoms,
                            bonds: ligData.bonds
                        )
                        ligandDB.add(entry)
                    }
                } else {
                    molecules.ligand = nil
                    log.info("[PDB] No ligands found in \(id.uppercased())", category: .pdb)
                }

                molecules.preparationReport = ProteinPreparation.analyze(
                    atoms: result.protein?.atoms ?? [],
                    bonds: result.protein?.bonds ?? [],
                    waterCount: result.waterCount
                )

                pushToRenderer()
                renderer?.fitToContent()

                let atomCount = molecules.protein?.atomCount ?? 0
                let ligCount = result.ligands.count
                log.success("Loaded \(id.uppercased()): \(atomCount) protein atoms, \(ligCount) ligand(s), \(result.waterCount) waters removed", category: .pdb)

                if let prot = molecules.protein {
                    let chains = Set(prot.atoms.map(\.chainID)).sorted()
                    let residueCount = prot.residues.filter(\.isStandard).count
                    let hetCount = prot.atoms.filter(\.isHetAtom).count
                    log.info("  Chains: \(chains.joined(separator: ", ")) — \(residueCount) residues, \(hetCount) het atoms", category: .pdb)
                }

                for w in result.warnings.prefix(5) {
                    log.warn(w, category: .pdb)
                }

                workspace.statusMessage = "\(id.uppercased()) loaded"
                loaded = true
            } catch {
                guard !Task.isCancelled else { return false }
                log.error("Failed to load \(id): \(error.localizedDescription)", category: .pdb)
                workspace.statusMessage = "Failed to load \(id)"
            }

            workspace.isLoading = false
            workspace.loadingMessage = ""
            loadingTask = nil
            return loaded
        }
        loadingTask = task
        return task
    }

    // MARK: - File Loading

    /// Loads a structure or ligand file. Returns nil for an unsupported format; otherwise the
    /// returned task completes when loading has finished and yields whether the file was read.
    @discardableResult
    func loadFromFile(url: URL) -> Task<Bool, Never>? {
        guard let format = FileImportHandler.detectFormat(url: url) else {
            log.error("[Loading] Unsupported file format: \(url.pathExtension) (\(url.lastPathComponent))", category: .system)
            return nil
        }

        let fileSize = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        log.info("[Loading] Importing \(format) file: \(url.lastPathComponent) (\(fileSize / 1024) KB)", category: .molecule)

        cancelLoading()
        workspace.isLoading = true
        workspace.loadingMessage = "Loading \(url.lastPathComponent)..."

        let task = Task {
            guard !Task.isCancelled else { return false }
            var loaded = false
            do {
                switch format {
                case .pdb:
                    let (content, result) = try await Task.detached {
                        let content = try String(contentsOf: url, encoding: .utf8)
                        return (content, PDBParser.parse(content))
                    }.value
                    try Task.checkCancellation()
                    guard result.protein != nil || !result.ligands.isEmpty else { throw CocoaError(.fileReadCorruptFile) }

                    if let protData = result.protein {
                        let mol = Molecule(name: protData.name, atoms: protData.atoms,
                                           bonds: protData.bonds, title: protData.title)
                        mol.secondaryStructureAssignments = protData.ssRanges.map {
                            (start: $0.start, end: $0.end, type: $0.type, chain: $0.chain)
                        }
                        replaceReceptor(mol, rawPDB: content)
                    } else {
                        log.info("[PDB] No protein data found in file", category: .pdb)
                    }
                    if let first = result.ligands.first {
                        docking.batchQueue = []
                        setLigandForDocking(Molecule(name: first.name, atoms: first.atoms, bonds: first.bonds,
                                                     title: first.title, smiles: first.smiles))
                    }

                    if let protein = result.protein {
                        molecules.preparationReport = ProteinPreparation.analyze(
                            atoms: protein.atoms, bonds: protein.bonds, waterCount: result.waterCount)
                    }

                    log.success("Loaded PDB: \(molecules.protein?.atomCount ?? 0) atoms, \(result.waterCount) waters removed", category: .pdb)
                    if let prot = molecules.protein {
                        let chains = Set(prot.atoms.map(\.chainID)).sorted()
                        let residueCount = prot.residues.filter(\.isStandard).count
                        log.info("  Chains: \(chains.joined(separator: ", ")) — \(residueCount) residues", category: .pdb)
                    }

                case .sdf, .mol:
                    let molecules = try await Task.detached { try SDFParser.parse(url: url) }.value

                    try Task.checkCancellation()
                    if let first = molecules.first, !first.atoms.isEmpty {
                        docking.batchQueue = []
                        workspace.showLigand = true
                        setLigandForDocking(Molecule(name: first.name, atoms: first.atoms, bonds: first.bonds,
                                                     title: first.title, smiles: first.smiles))
                        log.success("Loaded \(molecules.count) molecule(s) from SDF", category: .molecule)
                    } else {
                        throw CocoaError(.fileReadCorruptFile)
                    }

                case .smi:
                    let base = ligandDB.count
                    let entries = try await Task.detached { try LigandDatabase.readSMIFile(url, baseIndex: base) }.value
                    try Task.checkCancellation()
                    guard !entries.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
                    ligandDB.batchMutate { $0.append(contentsOf: entries) }
                    log.success("Imported SMILES file into ligand database", category: .molecule)

                case .csv:
                    let base = ligandDB.count
                    let entries = try await Task.detached { try LigandDatabase.readTableFile(url, options: .init(), baseIndex: base) }.value
                    try Task.checkCancellation()
                    guard !entries.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
                    ligandDB.batchMutate { $0.append(contentsOf: entries) }
                    log.success("Imported CSV file into ligand database", category: .molecule)

                case .mol2:
                    let mols = try await Task.detached { try MOL2Parser.parse(url: url) }.value
                    try Task.checkCancellation()
                    if let first = mols.first, !first.atoms.isEmpty {
                        docking.batchQueue = []
                        workspace.showLigand = true
                        setLigandForDocking(Molecule(name: first.name, atoms: first.atoms, bonds: first.bonds,
                                                     title: first.title))
                        log.success("Loaded \(mols.count) molecule(s) from MOL2", category: .molecule)
                    } else {
                        throw CocoaError(.fileReadCorruptFile)
                    }

                case .mmcif:
                    let content = try await Task.detached {
                        try String(contentsOf: url, encoding: .utf8)
                    }.value
                    try Task.checkCancellation()
                    do {
                        let mmcifResult = try await Task.detached { try MMCIFParser.parse(content: content) }.value
                        try Task.checkCancellation()
                        guard !mmcifResult.atoms.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
                        let mol = Molecule(name: mmcifResult.name, atoms: mmcifResult.atoms,
                                           bonds: mmcifResult.bonds, title: mmcifResult.title)
                        replaceReceptor(mol)
                        molecules.preparationReport = ProteinPreparation.analyze(
                            atoms: mmcifResult.atoms,
                            bonds: mmcifResult.bonds
                        )
                    } catch {
                        try Task.checkCancellation()
                        log.warn("[Loading] mmCIF parser failed, falling back to PDB parser: \(error.localizedDescription)", category: .pdb)
                        let result = await Task.detached { PDBParser.parse(content) }.value
                        try Task.checkCancellation()
                        guard result.protein != nil else { throw CocoaError(.fileReadCorruptFile) }
                        if let protData = result.protein {
                            let mol = Molecule(name: protData.name, atoms: protData.atoms,
                                               bonds: protData.bonds, title: protData.title)
                            mol.secondaryStructureAssignments = protData.ssRanges.map {
                                (start: $0.start, end: $0.end, type: $0.type, chain: $0.chain)
                            }
                            replaceReceptor(mol)
                        }
                        molecules.preparationReport = ProteinPreparation.analyze(
                            atoms: result.protein?.atoms ?? [],
                            bonds: result.protein?.bonds ?? [],
                            waterCount: result.waterCount
                        )
                    }
                    log.success("Loaded mmCIF: \(molecules.protein?.atomCount ?? 0) atoms", category: .pdb)
                }

                pushToRenderer()
                renderer?.fitToContent()
                workspace.statusMessage = "\(url.lastPathComponent) loaded"
                loaded = true
            } catch {
                guard !Task.isCancelled else { return false }
                log.error("Failed to load file: \(error.localizedDescription)", category: .system)
                workspace.statusMessage = "Failed to load file"
            }

            workspace.isLoading = false
            workspace.loadingMessage = ""
            loadingTask = nil
            return loaded
        }
        loadingTask = task
        return task
    }

    func importFile() {
        guard let url = FileImportHandler.showOpenPanel() else {
            log.debug("[Loading] File import cancelled by user", category: .molecule)
            return
        }
        loadFromFile(url: url)
    }

    // MARK: - PDB Search

    func searchPDB(query: String) {
        guard !query.trimmingCharacters(in: .whitespaces).isEmpty else {
            log.debug("[PDB] Search skipped: empty query", category: .network)
            return
        }
        workspace.isSearching = true
        workspace.searchResults = []
        log.info("Searching RCSB for '\(query)'...", category: .network)

        // A newer search supersedes an in-flight one; otherwise a slower earlier response
        // could overwrite the newer results and clear the spinner too early.
        pdbSearchTask?.cancel()
        pdbSearchTask = Task {
            do {
                let results = try await PDBService.shared.search(query: query)
                guard !Task.isCancelled else { return }
                workspace.searchResults = results
                log.success("Found \(results.count) results for '\(query)'", category: .network)
            } catch {
                guard !Task.isCancelled else { return }
                log.error("Search failed: \(error.localizedDescription)", category: .network)
            }
            workspace.isSearching = false
        }
    }

    // MARK: - Open Project (for welcome screen)

    func openProject() {
        let panel = NSOpenPanel()
        panel.title = "Open Druse Project"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowedContentTypes = [.folder]
        panel.begin { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            Task { @MainActor [weak self] in
                guard let self else { return }
                do {
                    try await DruseProjectIO.load(from: url, into: self)
                } catch {
                    self.log.error("Load failed: \(error.localizedDescription)", category: .system)
                }
            }
        }
    }
}
