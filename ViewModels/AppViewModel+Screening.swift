// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// MARK: - Batch Docking, Virtual Screening, Analog Generation, Export

extension AppViewModel {

    // MARK: - Batch Docking

    private func preparedBatchEntries(_ entries: [LigandEntry]) -> [LigandEntry] {
        var seen = Set<UUID>()
        return entries.filter { $0.hasPreparedStructure && seen.insert($0.id).inserted }
    }

    func queueLigandsForBatchDocking(_ entries: [LigandEntry]) {
        guard !docking.engineBusy, !leadOpt.isDocking else {
            workspace.statusMessage = "Wait for the current run before changing the queue."
            return
        }
        let additions = preparedBatchEntries(entries)
        guard !additions.isEmpty else {
            log.warn("No prepared ligands in selection — prepare them first", category: .dock)
            return
        }
        let wasEmpty = docking.batchQueue.isEmpty
        let prepared = preparedBatchEntries(docking.batchQueue + additions)
        docking.batchQueue = prepared
        if wasEmpty, let first = prepared.first {
            let mol = Molecule(name: first.name, atoms: first.atoms, bonds: first.bonds,
                               title: first.smiles, smiles: first.smiles)
            setLigandForDocking(mol, entryID: first.id)
        }
        log.success("Queued \(prepared.count) ligands for batch docking", category: .dock)
        workspace.statusMessage = "\(prepared.count) ligands queued — run from Docking tab"
    }

    /// Docks each prepared entry into the selected pocket. Returns nil when nothing can be
    /// docked; otherwise the batch task (also stored in `docking.batchDockingTask`).
    @discardableResult
    func dockEntries(_ entries: [LigandEntry]) -> Task<Void, Never>? {
        guard !docking.engineBusy else { return nil }
        if let issue = constraintIssue ?? docking.drusML1SetupIssue {
            workspace.statusMessage = issue
            log.error(issue, category: .dock)
            return nil
        }
        guard !leadOpt.isDocking else {
            workspace.statusMessage = "Finish or stop analog docking in Lead Opt first"
            return nil
        }
        let prepared = preparedBatchEntries(entries)
        guard !prepared.isEmpty else {
            log.warn("No prepared ligands in selection — prepare them first", category: .dock)
            return nil
        }
        guard let pocket = docking.selectedPocket, let prot = molecules.protein else {
            log.error("Need protein and pocket for batch docking", category: .dock)
            return nil
        }

        let method = docking.scoringMethod
        let config = docking.dockingConfig
        let dockingPH = molecules.protonationPH
        let chargeMethod = docking.chargeMethod
        let constraints = docking.pharmacophoreConstraints.filter(\.isEnabled)
        docking.batchScoringMethod = method
        docking.batchProteinID = prot.id
        docking.batchPocket = pocket
        docking.isBatchDocking = true
        docking.batchResults = []
        docking.dockingResults = []
        docking.dockingPosesEvaluated = 0
        docking.batchProgress = (0, prepared.count)
        log.info("Starting batch docking: \(prepared.count) ligands, scoring=\(method.rawValue)", category: .dock)
        workspace.statusMessage = "Batch docking 0/\(prepared.count)..."

        docking.batchDockingTask = Task {
            defer {
                docking.batchDockingTask = nil
                docking.isBatchDocking = false
                if docking.isDocking {
                    docking.isDocking = false
                    renderer?.clearGhostPose()
                    pushToRenderer()
                }
            }
            guard !Task.isCancelled, molecules.protein === prot else { return }
            if docking.dockingEngine == nil, let device = computeDevice {
                docking.dockingEngine = DockingEngine(device: device)
            }
            guard let engine = docking.dockingEngine else {
                log.error("Failed to initialize docking engine", category: .dock)
                return
            }

            // Prepare protein for scoring (uses cache — instant if protein/pH unchanged)
            let (scoringProtein, _) = await preparedProteinForDocking(protein: prot, pH: dockingPH, chargeMethod: chargeMethod)
            guard !Task.isCancelled, molecules.protein === prot else { return }

            do {
                try attachReceptor(scoringProtein, to: engine, constraints: constraints)
            } catch {
                workspace.statusMessage = error.localizedDescription
                log.error(error.localizedDescription, category: .dock)
                return
            }

            for (i, entry) in prepared.enumerated() {
                guard !Task.isCancelled, docking.isBatchDocking else {
                    log.info("Batch docking cancelled at \(i)/\(prepared.count)", category: .dock)
                    break
                }

                docking.batchProgress = (i, prepared.count)
                workspace.statusMessage = "Docking \(i + 1)/\(prepared.count): \(entry.name)..."

                // Validate ligand data before GPU dispatch
                let heavyAtoms = entry.atoms.filter { $0.element != .H }
                let hasNaN = entry.atoms.contains { $0.position.x.isNaN || $0.position.y.isNaN || $0.position.z.isNaN }
                guard !heavyAtoms.isEmpty, !hasNaN else {
                    log.warn("[Batch] Skipping \(entry.name): invalid atom data (\(heavyAtoms.count) heavy, hasNaN=\(hasNaN))", category: .dock)
                    continue
                }
                guard heavyAtoms.count <= 128 else {
                    log.warn("[Batch] Skipping \(entry.name): \(heavyAtoms.count) heavy atoms exceeds 128-atom GPU limit", category: .dock)
                    continue
                }

                log.info("[Batch] Docking \(i+1)/\(prepared.count): \(entry.name) (\(heavyAtoms.count) heavy atoms)", category: .dock)

                let mol = Molecule(name: entry.name, atoms: entry.atoms, bonds: entry.bonds,
                                   title: entry.smiles, smiles: entry.smiles)
                molecules.ligand = mol
                activeLigandEntryID = entry.id
                docking.originalDockingLigand = mol
                docking.currentInteractions = []
                renderer?.updateInteractionLines([])
                if !docking.isLiveVisualPaused {
                    pushToRenderer()
                }

                engine.liveVisualizationEnabled = !docking.isLiveVisualPaused
                engine.onPoseUpdate = { [weak self = self] result, interactions in
                    Task { @MainActor [weak self] in
                        guard let self, self.docking.isDocking, self.docking.isBatchDocking,
                              !self.docking.isStoppingDocking, !self.docking.isLiveVisualPaused,
                              self.molecules.protein === prot,
                              self.docking.originalDockingLigand === mol else { return }
                        self.docking.dockingBestEnergy = result.energy
                        self.docking.currentInteractions = interactions
                        if let (newAtoms, newBonds) = self.buildTransformedLigand(result: result, originalLigand: mol) {
                            self.renderer?.updateGhostPose(atoms: newAtoms, bonds: newBonds)
                        }
                        self.renderer?.updateInteractionLines(interactions)
                    }
                }
                engine.onGenerationComplete = { [weak self = self] gen, energy in
                    Task { @MainActor [weak self] in
                        guard let self, self.docking.isDocking, self.docking.isBatchDocking,
                              !self.docking.isStoppingDocking, self.docking.originalDockingLigand === mol else { return }
                        self.docking.dockingGeneration = gen
                    }
                }

                // Auto-tune per ligand (protein features already computed once)
                var batchConfig = config
                if batchConfig.autoMode {
                    let heavyAtoms = entry.atoms.filter { $0.element != .H }.count
                    let torsions = RDKitBridge.buildTorsionTree(smiles: entry.smiles)?.count ?? 0
                    let tuned = DockingConfig.autoTune(
                        proteinAtomCount: scoringProtein.atoms.count,
                        pocketVolume: pocket.volume,
                        pocketBuriedness: pocket.buriedness,
                        ligandHeavyAtoms: heavyAtoms,
                        ligandRotatableBonds: torsions
                    )
                    batchConfig.applySearchBudget(tuned)
                    log.info("  Auto: pop=\(tuned.populationSize) gen=\(tuned.generationsPerRun) runs=\(tuned.numRuns) (heavy=\(heavyAtoms) torsions=\(torsions))", category: .dock)
                }

                docking.isDocking = true
                docking.dockingBestEnergy = .infinity
                docking.dockingGeneration = 0
                docking.dockingTotalGenerations = batchConfig.numGenerations

                // One entry = one docking job (flat model, no ensemble)
                var entryResults: [DockingResult] = []
                do {
                    guard !Task.isCancelled, docking.isBatchDocking else { break }
                    let startResults = await engine.runDocking(
                        ligand: mol, pocket: pocket,
                        config: batchConfig, scoringMethod: method)

                    guard molecules.protein === prot, docking.originalDockingLigand === mol else { return }
                    entryResults.append(contentsOf: startResults)
                }
                if entryResults.first?.siteRankDelta == nil { entryResults.sort { $0.energy < $1.energy } }

                docking.isDocking = false
                docking.batchProgress = (i + 1, prepared.count)
                log.info("[Batch] \(entry.name): \(entryResults.count) poses returned", category: .dock)

                if Task.isCancelled && entryResults.isEmpty { break }
                docking.batchResults.append(.init(ligand: entry, results: entryResults))

                if let best = entryResults.first {
                    log.info(String(format: "  %@ best: %.1f %@", entry.name, best.energy, method.unitLabel), category: .dock)
                    renderer?.clearGhostPose()
                    if !docking.isLiveVisualPaused {
                        applyLiveDockingPose(best, originalLigand: mol)
                    }
                }
            }

            if !Task.isCancelled { docking.batchProgress = (prepared.count, prepared.count) }

            docking.batchResults.sort { a, b in
                let bestA = a.results.first?.energy ?? .infinity
                let bestB = b.results.first?.energy ?? .infinity
                return bestA < bestB
            }

            docking.isBatchDocking = false
            if let bestBatch = docking.batchResults.first, !bestBatch.results.isEmpty {
                showBatchLigand(id: bestBatch.id)
            }

            if let pocket = docking.selectedPocket {
                showGridBoxForPocket(pocket)
            }

            if Task.isCancelled {
                renderer?.clearGhostPose()
                workspace.statusMessage = "Batch stopped — kept \(docking.batchResults.count) ligands"
                return
            }
            let bestScore = docking.batchResults.first?.results.first.map { $0.energy } ?? 0
            log.success("Batch complete: \(docking.batchResults.count) ligands, best: \(docking.batchResults.first?.ligandName ?? "?") (\(String(format: "%.1f", bestScore)) \(method.unitLabel))", category: .dock)
            workspace.statusMessage = "Batch complete — \(docking.batchResults.count) ligands ranked"
        }
        return docking.batchDockingTask
    }

    func cancelBatchDocking() {
        guard let task = docking.batchDockingTask, !task.isCancelled else { return }
        task.cancel()
        docking.dockingEngine?.stopDocking()
        renderer?.clearGhostPose()
        log.info("Batch docking cancelled", category: .dock)
        workspace.statusMessage = "Batch docking cancelled"
    }

    /// Select a saved batch row without resolving a name against the current database.
    func showBatchLigand(id: UUID) {
        guard !docking.engineBusy, !leadOpt.isDocking,
              let row = docking.batchResults.first(where: { $0.id == id }) else { return }
        guard let protein = molecules.protein, protein.id == docking.batchProteinID else {
            workspace.statusMessage = "Restore the batch receptor to display these poses"
            return
        }
        let ligand = row.ligand
        let count = ligand.atoms.lazy.filter { $0.element != .H }.count
        guard count > 0, row.results.allSatisfy({ $0.transformedAtomPositions.count == count }) else {
            workspace.statusMessage = "Batch coordinates do not match the saved ligand"
            return
        }
        let molecule = Molecule(name: ligand.name, atoms: ligand.atoms, bonds: ligand.bonds,
                                title: ligand.smiles, smiles: ligand.smiles)
        setLigandForDocking(molecule, entryID: ligand.id)
        docking.originalDockingLigand = molecules.ligand
        docking.replaceResults(row.results, scoredWith: docking.batchScoringMethod, pocket: docking.batchPocket)
        showDockingPose(at: 0)
    }

    // MARK: - Virtual Screening

    /// Screens a SMILES library against the selected pocket with `config` (pipeline defaults
    /// when omitted). Returns nil without protein or pocket; otherwise the screening task
    /// (also stored in `docking.screeningTask`).
    @discardableResult
    func startScreening(
        library: [(name: String, smiles: String)],
        config: VirtualScreeningPipeline.ScreeningConfig = .init()
    ) -> Task<Void, Never>? {
        guard !leadOpt.isDocking else {
            workspace.statusMessage = "Finish or stop analog docking in Lead Opt first"
            return nil
        }
        guard let pocket = docking.selectedPocket, let prot = molecules.protein else {
            log.error("Need protein and pocket for virtual screening", category: .dock)
            return nil
        }

        guard !docking.engineBusy, !library.isEmpty else { return nil }
        if let issue = constraintIssue {
            workspace.statusMessage = issue
            return nil
        }
        let constraints = docking.pharmacophoreConstraints
        let pipeline = docking.screeningPipeline ?? VirtualScreeningPipeline()
        pipeline.config = config
        docking.screeningPipeline = pipeline
        docking.screeningState = .preparing(current: 0, total: library.count)
        docking.screeningProgress = 0
        docking.screeningHits = []

        log.info("Starting virtual screening: \(library.count) molecules", category: .dock)
        workspace.statusMessage = "Virtual screening..."

        let progressTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
                guard !Task.isCancelled, docking.screeningTask?.isCancelled == false else { break }
                docking.screeningState = pipeline.state
                docking.screeningProgress = pipeline.progress
            }
        }

        docking.screeningTask = Task {
            defer {
                progressTask.cancel()
                docking.screeningTask = nil
            }
            guard !Task.isCancelled else { return }
            if docking.dockingEngine == nil, let device = computeDevice {
                docking.dockingEngine = DockingEngine(device: device)
            }
            guard let engine = docking.dockingEngine else {
                log.error("Failed to initialize docking engine", category: .dock)
                docking.screeningState = .failed("Docking engine unavailable")
                progressTask.cancel()
                return
            }

            // The rigid screening pipeline reuses the previous docking engine.
            engine.flexEngine = nil
            engine.activeTemplateHardCoreAtoms = []
            await pipeline.screen(
                smilesLibrary: library,
                dockingEngine: engine,
                protein: prot,
                pocket: pocket,
                admetPredictor: pipeline.config.admetFilter && admetPredictor.isAvailable ? admetPredictor : nil,
                constraints: constraints
            )

            guard !Task.isCancelled, molecules.protein === prot else { return }
            docking.screeningState = pipeline.state
            docking.screeningProgress = pipeline.progress
            docking.screeningHits = pipeline.hits

            if case .complete(let hits, let total) = pipeline.state {
                log.success("Screening complete: \(hits) hits from \(total) molecules", category: .dock)
                workspace.statusMessage = "Screening: \(hits) hits"
            }
        }
        return docking.screeningTask
    }

    func cancelScreening() {
        docking.screeningPipeline?.cancel()
        docking.screeningTask?.cancel()
        docking.screeningState = .idle
        docking.screeningProgress = 0
        log.info("Virtual screening cancelled", category: .dock)
        workspace.statusMessage = "Screening cancelled"
    }

    // MARK: - Export

    enum DockingExportError: LocalizedError {
        case noResults
        case noLigand
        case noStructure
        case poseOutOfRange(Int)
        case missingCoordinates(Int)

        var errorDescription: String? {
            switch self {
            case .noResults: "No docking results to export"
            case .noLigand: "No docked ligand loaded"
            case .noStructure: "No protein or ligand loaded"
            case .poseOutOfRange(let index): "No pose #\(index + 1)"
            case .missingCoordinates(let index): "Pose #\(index + 1) has no transformed coordinates"
            }
        }
    }

    /// Maximum number of poses written by `writeDockingResultsSDF`.
    static let exportedPoseLimit = 50

    func exportDockingResultsSDF() {
        guard !docking.dockingResults.isEmpty, molecules.ligand != nil else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.init(filenameExtension: "sdf")].compactMap { $0 }
        panel.nameFieldStringValue = "docking_poses.sdf"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        do {
            let count = try writeDockingResultsSDF(to: url)
            log.success("Exported \(count) poses to SDF", category: .dock)
        } catch {
            log.error("SDF export failed: \(error.localizedDescription)", category: .dock)
        }
    }

    /// Writes the top-ranked docking poses (at most `exportedPoseLimit`) as SDF; returns the pose count.
    @discardableResult
    func writeDockingResultsSDF(to url: URL) throws -> Int {
        guard !docking.dockingResults.isEmpty else { throw DockingExportError.noResults }
        guard let ligand = docking.originalDockingLigand ?? molecules.ligand else { throw DockingExportError.noLigand }
        let poses = docking.dockingResults.prefix(Self.exportedPoseLimit).enumerated().map {
            (rank: $0.offset + 1, result: $0.element)
        }
        let sdf = try SDFWriter.writeDockingPoses(poses, ligand: ligand, method: docking.resultScoringMethod)
        try SDFWriter.save(sdf, to: url)
        return poses.count
    }

    /// Export a single docked pose (protein + transformed ligand) as a combined PDB file.
    /// Works for newly-computed poses and for poses restored from a saved `.druse` project,
    /// since `transformedAtomPositions` is persisted in the project file.
    func exportDockingPosePDB(at index: Int) {
        guard docking.dockingResults.indices.contains(index) else { return }
        let result = docking.dockingResults[index]
        let ligand = docking.originalDockingLigand ?? molecules.ligand
        guard !result.transformedAtomPositions.isEmpty else {
            log.warn("Cannot export pose #\(index + 1): missing transformed coordinates", category: .dock)
            return
        }
        guard ligand != nil || molecules.protein != nil else {
            log.warn("Cannot export pose #\(index + 1): no protein or ligand loaded", category: .dock)
            return
        }

        let ligName = ligand?.name ?? "ligand"
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.init(filenameExtension: "pdb")].compactMap { $0 }
        panel.nameFieldStringValue = "\(ligName)_pose\(index + 1).pdb"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        do {
            try writeDockingPosePDB(at: index, to: url)
            log.success("Exported pose #\(index + 1) to \(url.lastPathComponent)", category: .dock)
        } catch {
            log.error("PDB export failed: \(error.localizedDescription)", category: .dock)
        }
    }

    /// Writes pose `index` (0-based) with the protein as one PDB file.
    func writeDockingPosePDB(at index: Int, to url: URL) throws {
        guard docking.dockingResults.indices.contains(index) else { throw DockingExportError.poseOutOfRange(index) }
        let result = docking.dockingResults[index]
        let ligand = docking.originalDockingLigand ?? molecules.ligand
        guard !result.transformedAtomPositions.isEmpty else { throw DockingExportError.missingCoordinates(index) }
        guard ligand != nil || molecules.protein != nil else { throw DockingExportError.noStructure }

        let title = String(
            format: "Druse pose %d  score=%.2f %@",
            index + 1,
            result.energy,
            docking.resultScoringMethod.unitLabel
        )
        let pdb = PDBWriter.combinedPose(
            protein: molecules.protein,
            ligandTemplate: ligand,
            ligandPositions: result.transformedAtomPositions,
            title: title
        )
        try PDBWriter.save(pdb, to: url)
    }

    func exportDockingResultsCSV() {
        guard !docking.dockingResults.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.init(filenameExtension: "csv")].compactMap { $0 }
        panel.nameFieldStringValue = "docking_results.csv"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        do {
            try writeDockingResultsCSV(to: url)
            log.success("Exported docking results to CSV", category: .dock)
        } catch {
            log.error("CSV export failed: \(error.localizedDescription)", category: .dock)
        }
    }

    /// Writes the docking results table (`exportResultsCSV()`) to `url`.
    func writeDockingResultsCSV(to url: URL) throws {
        guard !docking.dockingResults.isEmpty else { throw DockingExportError.noResults }
        try exportResultsCSV().write(to: url, atomically: true, encoding: .utf8)
    }

    func exportScreeningHits() {
        guard let pipeline = docking.screeningPipeline, !docking.screeningHits.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.init(filenameExtension: "csv")].compactMap { $0 }
        panel.nameFieldStringValue = "screening_hits.csv"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        let csv = pipeline.exportCSV()
        do {
            try csv.write(to: url, atomically: true, encoding: .utf8)
            log.success("Exported \(docking.screeningHits.count) screening hits to CSV", category: .dock)

            let sdfURL = url.deletingPathExtension().appendingPathExtension("sdf")
            let sdf = pipeline.exportSDF(topN: 100)
            try sdf.write(to: sdfURL, atomically: true, encoding: .utf8)
            log.success("Exported top 100 hits to SDF", category: .dock)
        } catch {
            log.error("Export failed: \(error.localizedDescription)", category: .dock)
        }
    }

}
