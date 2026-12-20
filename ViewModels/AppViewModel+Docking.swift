// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import Metal

// MARK: - Pocket Detection, Docking, Pose Display, ML, Export

extension AppViewModel {

    /// Metal device for compute work: the renderer's device in the GUI, the system default
    /// device when no renderer exists (headless runs).
    var computeDevice: MTLDevice? {
        renderer?.device ?? MTLCreateSystemDefaultDevice()
    }

    // MARK: - Pocket Detection

    /// Detects pockets (hybrid ML + geometric when `allowML` and no chain is excluded).
    /// Returns nil without a protein; otherwise a task that completes once pockets are set.
    @discardableResult
    func detectPockets(excludedChainIDs: Set<String> = [], allowML: Bool = true) -> Task<Void, Never>? {
        guard let prot = molecules.protein else { return nil }
        let usesHybrid = allowML && excludedChainIDs.isEmpty && pocketDetectorML.isAvailable
        log.info(usesHybrid ? "Detecting binding pockets (hybrid)..." : "Detecting binding pockets...", category: .dock)
        workspace.statusMessage = "Detecting pockets..."

        cancelPocketDetection()
        let task = Task {
            defer { if !Task.isCancelled { pocketDetectionTask = nil } }
            guard !Task.isCancelled else { return }
            let geometricPockets = await BindingSiteDetector.detectPocketsForDisplay(
                protein: prot,
                excludedChainIDs: excludedChainIDs
            )
            guard !Task.isCancelled, molecules.protein === prot else { return }
            let mlPockets = usesHybrid ? await pocketDetectorML.detectPockets(protein: prot) : []
            guard !Task.isCancelled, molecules.protein === prot else { return }
            let rankedCandidates = PocketSelectionHeuristics.rankedHybridCandidates(
                mlPockets: mlPockets,
                geometricPockets: geometricPockets
            )
            let pockets = rankedCandidates.map(\.pocket)

            docking.detectedPockets = pockets
            if let bestCandidate = rankedCandidates.first {
                let best = bestCandidate.pocket
                docking.selectedPocket = best
                showGridBoxForPocket(best)
                let methodLabel = bestCandidate.method == .ml ? "ML" : "geometric"
                log.success("Found \(pockets.count) pocket(s), best via \(methodLabel): \(String(format: "%.0f", best.volume)) ų, druggability: \(String(format: "%.1f", best.druggability))", category: .dock)
                log.info("  Best pocket: \(best.residueIndices.count) residues, center=(\(String(format: "%.1f, %.1f, %.1f", best.center.x, best.center.y, best.center.z)))", category: .dock)
            } else {
                docking.selectedPocket = nil
                renderer?.clearGridBox()
                log.warn("No pockets detected", category: .dock)
            }
            workspace.statusMessage = "\(pockets.count) pocket(s) found"
        }
        pocketDetectionTask = task
        return task
    }

    /// Returns whether a pocket could be defined around the current ligand.
    @discardableResult
    func detectLigandGuidedPocket() -> Bool {
        guard let prot = molecules.protein, let lig = molecules.ligand else { return false }
        log.info("Defining pocket from ligand position...", category: .dock)

        guard let pocket = BindingSiteDetector.ligandGuidedPocket(protein: prot, ligand: lig) else { return false }
        cancelPocketDetection()
        docking.detectedPockets = [pocket]
        docking.selectedPocket = pocket
        showGridBoxForPocket(pocket)
        log.success("Ligand-guided pocket: \(String(format: "%.0f", pocket.volume)) ų, \(pocket.residueIndices.count) residues", category: .dock)
        return true
    }

    func pocketFromSelection() {
        guard let prot = molecules.protein, !workspace.selectedResidueIndices.isEmpty else { return }
        let pocket = BindingSiteDetector.pocketFromResidues(
            protein: prot, residueIndices: Array(workspace.selectedResidueIndices)
        )
        cancelPocketDetection()
        docking.detectedPockets = [pocket]
        docking.selectedPocket = pocket
        showGridBoxForPocket(pocket)
        log.success("Manual pocket from \(workspace.selectedResidueIndices.count) residues", category: .dock)
    }

    func showGridBoxForPocket(_ pocket: BindingPocket) {
        docking.gridInitialized = true
        docking.gridCenter = pocket.center
        docking.gridHalfSize = pocket.size
        renderer?.gridLineWidth = workspace.gridLineWidth
        renderer?.updateGridBox(
            center: pocket.center,
            halfSize: pocket.size,
            color: workspace.gridColor
        )
    }

    /// Focus camera on pocket — stores object-space slab center but does NOT auto-enable clipping.
    func focusOnPocket(_ pocket: BindingPocket) {
        renderer?.focusOnPocket(center: pocket.center, halfExtent: pocket.size)
        // Sync slab values (but not enableClipping) so they're ready if user toggles clipping
        workspace.clipNearZ = renderer?.clipNearZ ?? 0
        workspace.clipFarZ = renderer?.clipFarZ ?? 100
        workspace.slabThickness = (renderer?.slabHalfThickness ?? 10.0) * 2.0
        workspace.slabOffset = renderer?.slabOffset ?? 0
        showGridBoxForPocket(pocket)
        log.info("Focused on pocket #\(pocket.id) (vol \(String(format: "%.0f", pocket.volume)) Å³)", category: .dock)
    }

    func updateGridBoxVisualization(center: SIMD3<Float>, halfSize: SIMD3<Float>) {
        renderer?.updateGridBox(
            center: center,
            halfSize: halfSize,
            color: SIMD4<Float>(0.2, 1.0, 0.4, 0.6)
        )
    }

    // MARK: - Prepared Protein Cache

    /// Returns a prepared protein for docking scoring, using a cache to avoid re-running
    /// the full preparation pipeline (H addition, H-bond network, Gasteiger charges)
    /// when the protein and pH haven't changed.
    func preparedProteinForDocking(
        protein: Molecule, pH: Float, chargeMethod: ChargeMethod
    ) async -> (protein: Molecule, report: ProteinPreparation.DockingPreparationReport) {
        if let cached = docking.preparedProteinCache,
           cached.pH == pH, cached.chargeMethod == chargeMethod,
           cached.protein.name == protein.name, cached.source.matches(protein) {
            log.info("[Preparation] Using cached prepared receptor (\(cached.protein.atoms.count) atoms)", category: .dock)
            return (cached.protein, cached.report)
        }

        let source = ReceptorInput(protein)
        let hCount = source.atoms.filter { $0.element == .H }.count
        log.info("[Preparation] Preparing receptor for scoring (\(source.atoms.count) atoms, \(hCount) H, pH \(pH))...", category: .dock)

        let t0 = CFAbsoluteTimeGetCurrent()
        let metalDevice = computeDevice
        let prepared = await Task.detached {
            await ProteinPreparation.prepareForDocking(
                atoms: source.atoms,
                bonds: source.bonds,
                pH: pH,
                chargeMethod: chargeMethod,
                device: metalDevice
            )
        }.value
        let elapsed = CFAbsoluteTimeGetCurrent() - t0

        let scoringProtein = Molecule(
            name: protein.name,
            atoms: prepared.atoms,
            bonds: prepared.bonds,
            title: protein.title,
            smiles: protein.smiles
        )
        scoringProtein.secondaryStructureAssignments = protein.secondaryStructureAssignments

        docking.preparedProteinCache = .init(protein: scoringProtein, report: prepared.report,
                                             pH: pH, chargeMethod: chargeMethod, source: source)
        log.info("[Preparation] Receptor prepared in \(String(format: "%.1f", elapsed))s: \(prepared.atoms.count) atoms (+\(prepared.report.hydrogensAdded) H, \(prepared.report.nonZeroChargeAtoms) charged, \(prepared.report.rdkitChargeMatches) RDKit matches)", category: .dock)

        return (scoringProtein, prepared.report)
    }

    // MARK: - Docking

    private func nonEmptySMILES(_ smiles: String?) -> String? {
        guard let trimmed = smiles?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else { return nil }
        return trimmed
    }

    private func looksLikeInlineSMILES(_ value: String) -> Bool {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        return trimmed.rangeOfCharacter(from: .whitespacesAndNewlines) == nil
    }

    /// Fragment docking requires SMILES, but the active ligand can be rebuilt
    /// from pose coordinates after a previous docking run. Recover the database
    /// SMILES before passing that molecule to the engine.
    func ensureLigandHasSMILES(_ ligand: Molecule) -> Molecule {
        if nonEmptySMILES(ligand.smiles) != nil { return ligand }

        let resolved: String?
        if let activeLigandEntryID,
           let entry = ligandDB.entries.first(where: { $0.id == activeLigandEntryID }),
           let smiles = nonEmptySMILES(entry.smiles) {
            resolved = smiles
        } else if let entry = ligandDB.entries.first(where: { $0.name == ligand.name }),
                  !ligandDB.entries.contains(where: { $0.name == ligand.name && $0.id != entry.id }),
                  let smiles = nonEmptySMILES(entry.smiles) {
            resolved = smiles
        } else if looksLikeInlineSMILES(ligand.title) {
            resolved = ligand.title.trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            resolved = nil
        }

        guard let resolved else { return ligand }
        ligand.smiles = resolved
        if ligand.title.isEmpty {
            ligand.title = resolved
        }
        log.info("Recovered SMILES for \(ligand.name) from ligand metadata", category: .dock)
        return ligand
    }

    /// Ring conformations docked per run.
    nonisolated static let maxRingConformationVariants = 4

    /// RDKit generates ring folds and minimizes each one independently of receptor
    /// preparation. Pass a snapshot so neither operation needs the main actor.
    nonisolated private static func ringConformationVariants(
        name: String, atoms: [Atom], bonds: [Bond], conformers: [WorkspaceState.Conformer],
        method: ScoringMethod
    ) -> [(atoms: [Atom], offset: Float)] {
        let elements = atoms.map(\.element)
        let ensemble = [atoms.map(\.position)] + conformers
            .filter { $0.atoms.map(\.element) == elements }
            .map { $0.atoms.map(\.position) }
        let molBlock = SDFWriter.molBlock(name: name, atoms: atoms, bonds: bonds)
        let variantLimit = method == .drusina ? 8 : Self.maxRingConformationVariants
        // Drusina's calibrated fold selection and strain offsets use RDKit's defaults.
        let useMetal = method == .vina || method == .drusML1
        guard !Task.isCancelled, let variants = RDKitBridge.ringConformationVariants(
            molBlock: molBlock, conformers: ensemble,
            maxVariants: variantLimit, addMirror: true, useMetal: useMetal
        ), variants.count > 1 else { return [(atoms, 0)] }
        var folds: [(atoms: [Atom], offset: Float)] = variants.map { variant in
            var copy = atoms
            for i in copy.indices { copy[i].position = variant.positions[i] }
            return (copy, 0)
        }
        // Reflections of the same input share the all-pairs energy.
        if useMetal && variants.allSatisfy({ $0.source == 0 }) { return folds }

        // The ensemble has already relaxed most folds with the same MMFF94
        // objective. Only compute missing minima (e.g. supplied conformers).
        let energies: [Double?] = folds.indices.map { i in
            guard !Task.isCancelled else { return nil }
            if let energy = variants[i].localEnergy { return energy }
            let block = SDFWriter.molBlock(name: name, atoms: folds[i].atoms, bonds: bonds)
            return RDKitBridge.mmffLocalMinEnergy(molBlock: block, allPairs: useMetal)
        }
        guard let minE = energies.compactMap({ $0 }).min() else { return folds }
        let macrocycle = method == .drusina && folds.count > Self.maxRingConformationVariants
        for i in folds.indices {
            guard let e = energies[i] else { continue }
            let deltaE = max(0, Float(e - minE))
            // Vacuum MMFF94 over-stabilizes collapsed polar macrocycles.
            folds[i].offset = macrocycle
                ? min(1.5, 0.15 * max(0, deltaE - 3))
                : 0.35 * max(0, deltaE - 1.5)
        }
        return folds
    }

    /// Docks the active ligand into the selected pocket. Returns nil when protein, ligand or
    /// pocket is missing; otherwise a task that completes after post-processing and yields
    /// whether any pose was produced.
    @discardableResult
    func runDocking() -> Task<Bool, Never>? {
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
        guard let pocket = docking.selectedPocket,
              let prot = molecules.protein,
              let lig = molecules.ligand
        else {
            workspace.statusMessage = "Choose a receptor, ligand and site before docking"
            log.error("Need protein, ligand, and pocket to dock", category: .dock)
            return nil
        }

        let source = ensureLigandHasSMILES(lig)
        let dockingLigand = Molecule(name: source.name, atoms: source.atoms, bonds: source.bonds,
                                     title: source.title, smiles: source.smiles)
        docking.originalDockingLigand = dockingLigand
        let name = dockingLigand.name, atoms = dockingLigand.atoms, bonds = dockingLigand.bonds
        let conformers = workspace.ligandConformers

        docking.isDocking = true
        docking.dockingGeneration = 0
        switch docking.dockingConfig.searchMethod {
        case .fragmentBased:
            docking.dockingTotalGenerations = max(docking.dockingConfig.fragment.beamWidth, 1)
        default:
            docking.dockingTotalGenerations = docking.dockingConfig.numGenerations
        }
        docking.dockingResults = []
        docking.currentInteractions = []
        docking.dockingBestEnergy = .infinity
        docking.dockingStartTime = Date()
        docking.dockingDuration = 0
        docking.dockingPosesEvaluated = 0
        docking.selectedPoseIndices = []
        // The user can edit settings for the next run while preparation is
        // suspended. All conformers in this job must use the same scorer.
        let requestedMethod = docking.scoringMethod
        let cfg = docking.dockingConfig
        let requestedFlex = docking.flexibleResidueConfig
        let activeConstraints = docking.pharmacophoreConstraints.filter(\.isEnabled)
        let templateConfig = docking.templateConfig
        let dockingPH = molecules.protonationPH
        let chargeMethod = docking.chargeMethod
        log.info("Starting docking: pop=\(cfg.populationSize), gen=\(cfg.numGenerations) (\(cfg.numRuns)×\(cfg.generationsPerRun)), grid=\(String(format: "%.3f", cfg.gridSpacing)) Å", category: .dock)
        log.info("  Ligand: \(dockingLigand.name) (\(dockingLigand.atoms.filter { $0.element != .H }.count) heavy atoms, \(dockingLigand.atoms.count) total, \(dockingLigand.bondCount) bonds)", category: .dock)
        log.info("  Pocket: center=(\(String(format: "%.1f, %.1f, %.1f", pocket.center.x, pocket.center.y, pocket.center.z))), size=(\(String(format: "%.1f, %.1f, %.1f", pocket.size.x, pocket.size.y, pocket.size.z))), volume=\(String(format: "%.0f", pocket.volume)) ų", category: .dock)
        log.info("  Scoring: \(requestedMethod.rawValue), charges: \(docking.chargeMethod.rawValue)", category: .dock)
        log.info("  Config: localSearchFreq=\(cfg.localSearchFrequency), localSearchSteps=\(cfg.localSearchSteps), explorationRatio=\(String(format: "%.2f", cfg.explorationPhaseRatio))", category: .dock)
        log.info("  Config: torsionFlex=\(cfg.enableFlexibility), numRuns=\(cfg.numRuns)", category: .dock)
        log.info("  Config: torsionSearch=\(cfg.torsionSearchPreset.rawValue), exact=\(String(format: "%.0f", cfg.torsionExactFraction * 100))%, local=\(String(format: "%.0f", cfg.torsionLocalFraction * 100))%, reset=\(String(format: "%.0f", cfg.torsionRandomResetProbability * 100))%", category: .dock)

        let task = Task {
            // Hold the engine until this run has actually unwound, including an
            // outstanding preparation or command buffer after a Stop request.
            defer {
                docking.singleDockingTask = nil
                if docking.isDocking {
                    docking.isDocking = false
                    docking.dockingDuration = Date().timeIntervalSince(docking.dockingStartTime ?? Date())
                    renderer?.clearGhostPose()
                    pushToRenderer()
                }
            }
            @MainActor func inputsAreCurrent() -> Bool {
                docking.originalDockingLigand === dockingLigand && molecules.ligand === lig &&
                    molecules.protein === prot && docking.selectedPocket?.center == pocket.center &&
                    docking.selectedPocket?.size == pocket.size
            }
            guard !Task.isCancelled, inputsAreCurrent() else { return false }
            if docking.dockingEngine == nil, let device = computeDevice {
                docking.dockingEngine = DockingEngine(device: device)
            }
            guard let engine = docking.dockingEngine else {
                log.error("Failed to initialize docking engine", category: .dock)
                docking.dockingBestEnergy = .infinity
                docking.dockingResults = []
                workspace.statusMessage = "Docking engine unavailable"
                return false
            }

            async let ringFolds = Self.ringConformationVariants(
                name: name, atoms: atoms, bonds: bonds, conformers: conformers, method: requestedMethod
            )
            let (rawScoringProtein, _) = await preparedProteinForDocking(protein: prot, pH: dockingPH, chargeMethod: chargeMethod)
            let folds = await ringFolds
            guard !Task.isCancelled, inputsAreCurrent() else { return false }

            // Structural / displaceable water policy (Jalon 3B)
            let scoringProtein: Molecule
            var displaceableWaters: [DisplaceableWater] = []
            switch cfg.waterDockingMode {
            case .fixed:
                scoringProtein = rawScoringProtein
                docking.activeDisplaceableWaters = []
            case .strip:
                let stripped = ProteinPreparation.removeWaters(atoms: rawScoringProtein.atoms, bonds: rawScoringProtein.bonds)
                scoringProtein = Molecule(name: rawScoringProtein.name, atoms: stripped.atoms, bonds: stripped.bonds, title: rawScoringProtein.title)
                docking.activeDisplaceableWaters = []
            case .displaceable:
                displaceableWaters = WaterDockingAnalyzer.analyzePocketWaters(proteinAtoms: rawScoringProtein.atoms, pocket: pocket)
                let cleaned = WaterDockingAnalyzer.receptorWithoutWaters(
                    atoms: rawScoringProtein.atoms,
                    bonds: rawScoringProtein.bonds,
                    displaceable: displaceableWaters
                )
                scoringProtein = Molecule(name: rawScoringProtein.name, atoms: cleaned.atoms, bonds: cleaned.bonds, title: rawScoringProtein.title)
                docking.activeDisplaceableWaters = displaceableWaters
                if !displaceableWaters.isEmpty {
                    log.info("Displaceable water docking: \(displaceableWaters.count) pocket water(s) active", category: .dock)
                }
            }

            // Ensure grid box stays visible during docking; hide original ligand
            // (the live ghost pose renders the moving ligand in the pocket)
            showGridBoxForPocket(pocket)
            pushToRenderer()

            // Receptor flexibility: exclude flex sidechain atoms from static affinity grids
            // so vacated sidechain positions do not leave repulsive walls in the pocket;
            // scoreFlexSidechains/localSearchFlex evaluate direct flex-ligand interactions,
            // flex-vs-rigid-receptor steric clash, and a gentle rotamer prior.
            var flexConfig = requestedFlex
            // A previous flexible run must not change the receptor used by a rigid run.
            var runFlexEngine: FlexDockingEngine?
            let isAutoFlex = flexConfig.autoFlex && requestedMethod != .drusML1

            // Auto-flex: auto-select pocket-lining residues with rotatable sidechains
            if isAutoFlex && flexConfig.flexibleResidueIndices.isEmpty {
                let autoIndices = FlexibleResidueConfig.autoSelectResidues(
                    protein: scoringProtein.atoms,
                    pocket: (center: pocket.center, residueIndices: pocket.residueIndices)
                )
                flexConfig.flexibleResidueIndices = autoIndices
                if !autoIndices.isEmpty {
                    let names = autoIndices.compactMap { seq -> String? in
                        scoringProtein.atoms.first(where: { $0.residueSeq == seq }).map { "\($0.residueName)\(seq)" }
                    }
                    log.info("Auto-flex: selected \(autoIndices.count) pocket-lining residue(s): \(names.joined(separator: ", "))", category: .dock)
                }
            }

            let flexWeight = isAutoFlex ? FlexibleResidueConfig.softFlexWeight : Float(1.0)
            let chiStep = isAutoFlex ? FlexibleResidueConfig.softChiStep : FlexibleResidueConfig.fullChiStep

            if !flexConfig.flexibleResidueIndices.isEmpty {
                if docking.flexDockingEngine == nil, let device = computeDevice {
                    docking.flexDockingEngine = FlexDockingEngine(device: device, commandQueue: engine.commandQueue)
                }
                if let flexEngine = docking.flexDockingEngine {
                    let vinaTypes = engine.vinaTypesForProtein(scoringProtein)
                    let exclusion = flexEngine.excludeFlexAtoms(
                        proteinAtoms: scoringProtein.atoms,
                        proteinBonds: scoringProtein.bonds,
                        flexConfig: flexConfig,
                        vinaTypes: vinaTypes
                    )
                    flexEngine.prepareFlexBuffers(
                        exclusion: exclusion,
                        flexWeight: flexWeight,
                        chiStep: chiStep,
                        excludedFromGrid: true
                    )
                    runFlexEngine = flexEngine
                    let mode = isAutoFlex ? "soft" : "full"
                    log.info(
                        "Receptor flexibility (\(mode)): \(flexConfig.flexibleResidueIndices.count) residue(s), " +
                        "\(exclusion.flexAtoms.count) sidechain atoms, \(exclusion.chiSlotCount) chi angles " +
                        "(weight=\(String(format: "%.2f", flexWeight)), chiStep=\(String(format: "%.2f", chiStep)) rad)",
                        category: .dock
                    )
                }
            }

            // Auto-tune: adapt config to system complexity (molBlock-first torsion tree
            // matches DockingEngine.buildTorsionTree so atom/bond orders stay exact).
            var runConfig = cfg
            if cfg.autoMode {
                let heavyAtoms = dockingLigand.atoms.filter { $0.element != .H }.count
                let ligMolBlock = SDFWriter.molBlock(
                    name: dockingLigand.name,
                    atoms: dockingLigand.atoms,
                    bonds: dockingLigand.bonds,
                    includeTerminator: false
                )
                let torsions = RDKitBridge.buildTorsionTreeMolBlock(ligMolBlock)?.count
                    ?? RDKitBridge.buildTorsionTree(smiles: dockingLigand.smiles ?? "")?.count
                    ?? 0
                let tuned = DockingConfig.autoTune(
                    proteinAtomCount: scoringProtein.atoms.count,
                    pocketVolume: pocket.volume,
                    pocketBuriedness: pocket.buriedness,
                    ligandHeavyAtoms: heavyAtoms,
                    ligandRotatableBonds: torsions
                )
                // Preserve user's scoring/charge/flex choices, override search params
                runConfig.applySearchBudget(tuned)
                if docking.dockingConfig.autoMode { docking.dockingConfig.applySearchBudget(tuned) }
                docking.dockingTotalGenerations = tuned.numGenerations
                log.info("Auto-tune: pop=\(tuned.populationSize) gen=\(tuned.generationsPerRun) runs=\(tuned.numRuns) " +
                         "(protein=\(scoringProtein.atoms.count) atoms, pocket=\(String(format: "%.0f", pocket.volume))ų " +
                         "buried=\(String(format: "%.2f", pocket.buriedness)), ligand=\(heavyAtoms) heavy/\(torsions) torsions)",
                         category: .dock)
            }

            let origLig = dockingLigand

            log.info("  Original ligand: \(origLig.name), \(origLig.atoms.count) atoms, \(origLig.bonds.count) bonds", category: .dock)

            engine.liveVisualizationEnabled = !docking.isLiveVisualPaused
            engine.onPoseUpdate = renderer == nil ? nil : { [weak self = self] result, interactions in
                Task { @MainActor [weak self] in
                    guard let self, self.docking.isDocking, !self.docking.isStoppingDocking,
                          !self.docking.isLiveVisualPaused,
                          self.docking.originalDockingLigand === origLig, self.molecules.protein === prot else { return }
                    // Each run restarts its population, so keep the best across runs.
                    self.docking.dockingBestEnergy = min(self.docking.dockingBestEnergy, result.energy)
                    self.docking.currentInteractions = interactions
                    // Use lightweight ghost pose pipeline — avoids full pushToRenderer() rebuild
                    if let (newAtoms, newBonds) = self.buildTransformedLigand(result: result, originalLigand: origLig) {
                        self.renderer?.updateGhostPose(atoms: newAtoms, bonds: newBonds)
                    }
                    self.renderer?.updateInteractionLines(interactions)
                }
            }

            // Prepare pharmacophore + optional template tether constraint buffers
            var hardCoreAtoms = Set<Int>()
            var effectiveConstraints = activeConstraints
            if templateConfig.isActive {
                let heavyLig = origLig.atoms.filter { $0.element != .H }
                let centroid = heavyLig.reduce(SIMD3<Float>.zero) { $0 + $1.position } / Float(max(heavyLig.count, 1))
                if let match = TemplateDockingHelper.match(
                    ligandName: origLig.name,
                    ligandAtoms: origLig.atoms,
                    ligandBonds: origLig.bonds,
                    centroid: centroid,
                    config: templateConfig
                ) {
                    let nextGroup = (effectiveConstraints.map(\.groupID).max() ?? -1) + 1
                    let tethers = TemplateDockingHelper.buildTetherConstraints(
                        match: match,
                        config: templateConfig,
                        startingGroupID: nextGroup
                    )
                    effectiveConstraints.append(contentsOf: tethers)
                    if templateConfig.mode == .hard {
                        hardCoreAtoms = match.matchedLigandHeavyIndices
                    }
                    log.info("Template docking (\(templateConfig.mode.rawValue)): matched \(match.pairs.count) core atoms (RMSD=\(String(format: "%.2f", match.coreRMSD)) Å, SMARTS=\(match.smartsPattern))", category: .dock)
                } else {
                    log.log("Template docking: no common substructure matched against '\(templateConfig.templateName)' — proceeding unconstrained", level: .warning, category: .dock)
                }
            }
            do {
                try attachReceptor(scoringProtein, to: engine, constraints: effectiveConstraints,
                                   hardCoreAtoms: hardCoreAtoms, flexEngine: runFlexEngine)
            } catch {
                workspace.statusMessage = error.localizedDescription
                log.error(error.localizedDescription, category: .dock)
                return false
            }
            if !effectiveConstraints.isEmpty {
                log.info("Active constraints: \(effectiveConstraints.count) (pharmacophore + template)", category: .dock)
            }

            log.info("Launching GA docking engine...", category: .dock)

            // Build dockable variants: either Ensemble Multi-Start (protomer × tautomer × conformer)
            // or the ligand's distinct ring conformations.
            struct DockVariantEntry {
                let molecule: Molecule
                let offset: Float
                let formLabel: String?
                let formPopulation: Float?
            }
            var dockVariants: [DockVariantEntry] = []
            if runConfig.ensemble.enabled, let ligSmiles = origLig.smiles, !ligSmiles.isEmpty {
                let ensCfg = runConfig.ensemble
                let maxConfs = ensCfg.maxConformersPerForm > 0 ? ensCfg.maxConformersPerForm : 5
                let minPop = max(ensCfg.populationCutoff, 0.001)
                let ens = await Task.detached(priority: .userInitiated) {
                    RDKitBridge.prepareEnsembleWithSites(
                        smiles: ligSmiles,
                        name: name,
                        pH: Double(dockingPH),
                        pkaThreshold: 2.0,
                        maxTautomers: 8,
                        maxProtomers: 6,
                        energyCutoff: 8.0,
                        conformersPerForm: maxConfs,
                        minPopulation: minPop
                    )
                }.value
                if ens.success, !ens.members.isEmpty {
                    let forms = RDKitBridge.ensembleResultToForms(ens)
                    let rtKcal: Double = 0.59248 // RT at 298.15 K
                    for form in forms where form.boltzmannWeight >= ensCfg.populationCutoff {
                        let boltzmannPenalty: Float = ensCfg.populationWeighting
                            ? Float(-rtKcal * Foundation.log(max(form.boltzmannWeight, 1e-6)))
                            : 0
                        let confLimit = ensCfg.maxConformersPerForm > 0
                            ? min(ensCfg.maxConformersPerForm, form.conformers.count)
                            : form.conformers.count
                        for cIdx in 0..<max(confLimit, 0) {
                            let confData = form.conformers[cIdx]
                            let confMol = Molecule(
                                name: name,
                                atoms: confData.atoms,
                                bonds: confData.bonds,
                                title: origLig.title,
                                smiles: form.smiles
                            )
                            dockVariants.append(DockVariantEntry(
                                molecule: confMol,
                                offset: boltzmannPenalty,
                                formLabel: form.label,
                                formPopulation: Float(form.boltzmannWeight)
                            ))
                        }
                    }
                    if !dockVariants.isEmpty {
                        log.info("Ensemble multi-start: \(forms.count) form(s) -> \(dockVariants.count) conformer job(s) (cutoff=\(String(format: "%.0f%%", ensCfg.populationCutoff * 100)), boltzmann=\(ensCfg.populationWeighting))", category: .dock)
                    }
                }
            }
            if dockVariants.isEmpty {
                if folds.count == 1 {
                    dockVariants = [DockVariantEntry(molecule: dockingLigand, offset: 0, formLabel: nil, formPopulation: nil)]
                } else {
                    dockVariants = folds.map { fold in
                        DockVariantEntry(
                            molecule: Molecule(name: name, atoms: fold.atoms, bonds: bonds, title: origLig.title, smiles: origLig.smiles),
                            offset: fold.offset,
                            formLabel: nil,
                            formPopulation: nil
                        )
                    }
                }
            }
            let variants = dockVariants.map(\.molecule)
            let generationsPerVariant = docking.dockingTotalGenerations
            docking.dockingTotalGenerations = generationsPerVariant * variants.count

            // Share the REMC/GA step budget across ring variants so multi-conformer docking stays
            // fast instead of multiplying wall-clock runtime by variants.count.
            var variantConfig = runConfig
            if variants.count > 1 {
                let baseSteps = variantConfig.replicaExchange.stepsPerReplica
                let scaledSteps = variants.count == 2
                    ? max(1200, (baseSteps * 2) / 3)
                    : max(1000, baseSteps / 2)
                variantConfig.replicaExchange.stepsPerReplica = min(baseSteps, scaledSteps)
            }

            // For Drusina multi-ring-conformer docking, compute union half-extent across all variants
            // so the 3D affinity maps and protein buffers are built once and reused across every variant.
            if requestedMethod == .drusina && variants.count > 1 {
                var unionHalfExtent = SIMD3<Float>.zero
                for v in variants {
                    let heavy = v.atoms.filter { $0.element != .H }
                    guard !heavy.isEmpty else { continue }
                    var lo = SIMD3<Float>(repeating: .infinity)
                    var hi = SIMD3<Float>(repeating: -.infinity)
                    for a in heavy {
                        lo = simd_min(lo, a.position)
                        hi = simd_max(hi, a.position)
                    }
                    unionHalfExtent = simd_max(unionHalfExtent, (hi - lo) * 0.5)
                }
                engine.drusinaV3State.variantGridExtentOverride = unionHalfExtent
                engine.drusinaV3State.affinityMapsValid = false
            }
            defer {
                if requestedMethod == .drusina {
                    engine.drusinaV3State.variantGridExtentOverride = nil
                    engine.drusinaV3State.affinityMapsValid = false
                }
            }

            var allResults: [DockingResult] = []
            var variantOfResult: [Int: Int] = [:]
            var evaluatedPoses = 0
            for (index, variant) in variants.enumerated() {
                guard !Task.isCancelled, inputsAreCurrent() else { break }
                let generationOffset = index * generationsPerVariant
                engine.onGenerationComplete = { [weak self = self] gen, _ in
                    Task { @MainActor [weak self] in
                        guard let self, self.docking.isDocking, !self.docking.isStoppingDocking,
                              self.docking.originalDockingLigand === origLig else { return }
                        self.docking.dockingGeneration = generationOffset + gen
                    }
                }
                let variantResults = await engine.runDocking(
                    ligand: variant, pocket: pocket,
                    config: variantConfig,
                    scoringMethod: requestedMethod, deferSiteRanking: variants.count > 1)
                evaluatedPoses += engine.lastEvaluatedPoseCount
                let variantEntry = dockVariants[index]
                let ringOffset = variantEntry.offset
                for var result in variantResults {
                    if ringOffset > 0 {
                        result.energy += ringOffset
                    }
                    if let formLabel = variantEntry.formLabel {
                        result.formLabel = formLabel
                    }
                    if let formPop = variantEntry.formPopulation {
                        result.formPopulation = formPop
                    }
                    result.id = allResults.count
                    variantOfResult[result.id] = index
                    allResults.append(result)
                }
            }
            guard inputsAreCurrent() else { return false }
            if variants.count > 1, !allResults.isEmpty {
                let heavyLig = dockingLigand.atoms.filter { $0.element != .H }
                let heavyLigBonds = buildHeavyBonds(from: dockingLigand)
                let automorphisms = DockingEngine.heavyAtomAutomorphisms(atoms: heavyLig, bonds: heavyLigBonds)
                let searchScorer: ScoringMethod = requestedMethod == .drusML1 ? .vina : requestedMethod
                let rankBySite = searchScorer == .vina && engine.canRankVinaSite
                let rankDrusina = requestedMethod == .drusina && engine.drusinaV3State.ready
                allResults = await engine.clusterPoses(
                    allResults, automorphisms: automorphisms, scoringMethod: searchScorer,
                    selection: (rankBySite || rankDrusina) ? .siteCandidates : .standard)
                if rankBySite {
                    allResults = await engine.finishSiteRanking(allResults, ligand: dockingLigand,
                        pocket: pocket, automorphisms: automorphisms, method: requestedMethod)
                } else if rankDrusina {
                    allResults = await engine.rankDrusinaClusters(
                        allResults,
                        pocket: pocket,
                        automorphisms: automorphisms
                    )
                }
                log.info("\(variants.count) ring conformations docked", category: .dock)
            }

            guard inputsAreCurrent() else { return false }
            let results = allResults.first?.siteRankDelta != nil ? allResults : allResults.sorted { $0.energy < $1.energy }

            log.info("GA complete: \(results.count) poses returned", category: .dock)
            if let best = results.first {
                let scoreStr = "E=\(String(format: "%.3f", best.energy)) kcal/mol"
                log.info("  Best pose: \(scoreStr), cluster=\(best.clusterID), gen=\(best.generation)",
                         category: .dock)
            }

            guard !results.isEmpty else {
                docking.dockingResults = []
                docking.dockingBestEnergy = .infinity
                renderer?.updateInteractionLines([])
                if let pocket = docking.selectedPocket {
                    showGridBoxForPocket(pocket)
                }
                guard !Task.isCancelled else { return false }
                workspace.statusMessage = "Docking produced no valid poses"
                log.error("Docking produced no valid poses; skipping post-processing", category: .dock)
                return false
            }

            // Signal that GA search is done — post-processing begins
            if !Task.isCancelled { workspace.statusMessage = "Post-processing docking results..." }

            var rankedResults = results
            var refinedPositions: [SIMD3<Float>]?

            // Dynamic displaceable water correction (bridging bonus vs steric displacement penalty)
            if !displaceableWaters.isEmpty {
                let heavyLigAtoms = origLig.atoms.filter { $0.element != .H }
                for i in rankedResults.indices {
                    let wEval = WaterDockingAnalyzer.evaluatePose(
                        ligandHeavyAtoms: heavyLigAtoms,
                        ligandPositions: rankedResults[i].transformedAtomPositions,
                        waters: displaceableWaters
                    )
                    rankedResults[i].energy += wEval.netEnergyCorrection
                }
                rankedResults.sort { $0.energy < $1.energy }
                // Preserve original pose IDs until variantOfResult & refined-receptor attribution finish below.
            }

            let openMMRefiner = OpenMMPocketRefiner.shared
            if Task.isCancelled || cfg.pocketRefinement == .off {
                log.info("Pocket refinement disabled", category: .dock)
            } else if cfg.pocketRefinement == .metal || openMMRefiner.isAvailable {
                workspace.statusMessage = "Pocket refinement..."
                let refinement = await refineTopDockingResults(
                    results: rankedResults, top: Self.defaultOpenMMRefinedPoses, backend: cfg.pocketRefinement,
                    protein: scoringProtein, originalLigand: origLig, pocket: pocket
                )
                guard inputsAreCurrent() else { return false }
                rankedResults = refinement.results
                refinedPositions = refinement.bestProteinHeavyPositions
            } else {
                log.info("OpenMM refinement skipped: \(openMMRefiner.availabilitySummary)", category: .dock)
            }

            // Joint Metal ligand+pocket OBC-II GBSA complex refinement + GBVI/WSA rescoring
            if !Task.isCancelled, cfg.complexRefinementEnabled,
               let device = computeDevice, let complexRefiner = ComplexRefiner(device: device) {
                workspace.statusMessage = "Complex GBSA refinement..."
                let cCfg = cfg.complexRefinement
                let heavyLigAtoms = origLig.atoms.filter { $0.element != .H }
                let heavyLigBonds = buildHeavyBonds(from: origLig)
                let count = min(max(cCfg.topPoses, 1), rankedResults.count)
                var refinedCount = 0
                for i in 0..<count {
                    guard !Task.isCancelled else { break }
                    let pose = rankedResults[i]
                    guard pose.transformedAtomPositions.count == heavyLigAtoms.count,
                          let sys = ComplexForceFieldBuilder.build(
                            proteinAtoms: scoringProtein.atoms,
                            proteinBonds: scoringProtein.bonds,
                            ligandHeavyAtoms: heavyLigAtoms,
                            ligandHeavyBonds: heavyLigBonds,
                            dockedLigandPositions: pose.transformedAtomPositions,
                            ligandRotors: pose.pose.torsions.count,
                            config: cCfg
                          ) else { continue }
                    if let out = await Task.detached(priority: .userInitiated, operation: {
                        complexRefiner.refine(system: sys, maxIterations: cCfg.maxIterations, useGBSA: cCfg.useGBSA)
                    }).value, out.gbwsaScore.isFinite {
                        refinedCount += 1
                        rankedResults[i].gbwsaEnergy = out.gbwsaScore
                        rankedResults[i].refinementEnergy = out.deltaElec + out.deltaGB + out.deltaVdw + out.deltaSA
                        if cCfg.updateCoordinates {
                            rankedResults[i].transformedAtomPositions = out.refinedLigandPositions
                            rankedResults[i].refinedPocketPositions = out.refinedPocketPositions
                        }
                    }
                }
                if cCfg.rerankByGBWSA && refinedCount > 0 {
                    let topSlice = rankedResults.prefix(count).sorted { ($0.gbwsaEnergy ?? .infinity) < ($1.gbwsaEnergy ?? .infinity) }
                    rankedResults = Array(topSlice) + Array(rankedResults.dropFirst(count))
                }
                log.info("Auto complex GBSA refinement (\(cCfg.mode.rawValue)): \(refinedCount)/\(count) pose(s) refined", category: .dock)
            }

            // MMFF94 ligand strain penalty (post-docking, CPU-side)
            let strainSmiles = origLig.smiles ?? (origLig.title.isEmpty ? nil : origLig.title)
            if !Task.isCancelled, cfg.strainPenaltyEnabled,
               requestedMethod != .vina, requestedMethod != .drusML1,
               let smiles = strainSmiles {
                rankedResults = await computeStrainPenalties(
                    results: rankedResults, smiles: smiles, config: cfg, scoringMethod: requestedMethod
                )
            }

            // GFN2-xTB post-docking refinement (geometry opt + D4 + solvation scoring)
            let gfn2Config = cfg.gfn2Refinement
            if !Task.isCancelled, gfn2Config.enabled {
                workspace.statusMessage = "GFN2-xTB refinement..."
                log.info("GFN2-xTB post-docking refinement: top \(gfn2Config.topPosesToRefine) poses, \(gfn2Config.solvation.rawValue), opt=\(gfn2Config.optLevel.rawValue)", category: .dock)
                rankedResults = await refineWithGFN2(
                    results: rankedResults,
                    originalLigand: origLig, pocket: pocket,
                    config: gfn2Config, scoringMethod: requestedMethod
                )
                let refined = rankedResults.prefix(gfn2Config.topPosesToRefine).filter { $0.gfn2Converged == true }.count
                log.success("GFN2-xTB refinement complete: \(refined)/\(min(gfn2Config.topPosesToRefine, rankedResults.count)) converged", category: .dock)
            }

            guard inputsAreCurrent() else { return false }
            // PoseBusters-style validity checks (bond geometry, clashes, connectivity).
            let validationLigandHeavy = origLig.atoms.filter { $0.element != .H }
            let validationLigandBonds = buildHeavyBonds(from: origLig)
            let validationProteinHeavy = scoringProtein.atoms.filter { $0.element != .H }
            rankedResults = PoseValidator.validateBatch(
                results: rankedResults,
                ligandHeavyAtoms: validationLigandHeavy,
                ligandHeavyBonds: validationLigandBonds,
                proteinHeavyAtoms: validationProteinHeavy
            )
            let invalidPoses = rankedResults.filter { ($0.validity?.passed == false) }.count
            if invalidPoses > 0 {
                log.warn("\(invalidPoses)/\(rankedResults.count) poses failed PoseBusters checks", category: .dock)
            }

            // Publish the winning fold and its receptor together, after the last suspension.
            if let best = rankedResults.first, let index = variantOfResult[best.id] {
                docking.originalDockingLigand = variants[index]
            }
            if rankedResults.first?.id == results.first?.id {
                displayRefinedReceptor(refinedPositions, scoringProtein: scoringProtein, displayedProtein: prot)
            }
            for i in rankedResults.indices { rankedResults[i].id = i }
            docking.replaceResults(rankedResults, scoredWith: requestedMethod, pocket: pocket)
            docking.isDocking = false
            docking.dockingDuration = Date().timeIntervalSince(docking.dockingStartTime ?? Date())
            docking.dockingPosesEvaluated = evaluatedPoses

            if let best = docking.dockingResults.first {
                docking.dockingBestEnergy = best.energy
                showDockingPose(at: 0)
                // Land on the result without turning the view the user set up to watch the run.
                // The guided demo frames its own shots.
                if !isDemoRunning, let pose = molecules.ligand {
                    renderer?.fitToPositions(pose.atoms.map(\.position), keepingOrientation: true, animated: true)
                }
            }

            if let pocket = docking.selectedPocket {
                showGridBoxForPocket(pocket)
            }

            if Task.isCancelled {
                workspace.statusMessage = "Docking stopped — kept \(rankedResults.count) poses"
                log.info(workspace.statusMessage, category: .dock)
                return true
            }
            let clusterCount = Set(results.map(\.clusterID)).count
            let elapsed = Date().timeIntervalSince(docking.dockingStartTime ?? Date())
            if let best = rankedResults.first {
                let method = requestedMethod
                let bestDisplay = best.energy
                let unit = method.unitLabel
                if method == .drusina {
                    let drCorr = best.drusinaCorrection
                    log.success(String(format: "Docking complete (Drusina): best %.1f %@ (correction: %.2f), %d/%d poses kept, %d clusters (%.1fs)",
                                       bestDisplay, unit, drCorr, rankedResults.count, docking.dockingPosesEvaluated, clusterCount, elapsed), category: .dock)
                } else {
                    log.success(String(format: "Docking complete: best %.1f %@, %d/%d poses kept, %d clusters (%.1fs)",
                                       bestDisplay, unit, rankedResults.count, docking.dockingPosesEvaluated, clusterCount, elapsed), category: .dock)
                }
                workspace.statusMessage = String(format: "Best: %.1f %@", bestDisplay, unit)
                if docking.currentInteractions.count > 0 {
                    let hbonds = docking.currentInteractions.filter { $0.type == .hbond }.count
                    let hydro = docking.currentInteractions.filter { $0.type == .hydrophobic }.count
                    let pipi = docking.currentInteractions.filter { $0.type == .piStack }.count
                    log.info("  Best pose interactions: \(hbonds) H-bonds, \(hydro) hydrophobic, \(pipi) π-stacking", category: .dock)
                }
            }
            return true
        }
        docking.singleDockingTask = task
        return task
    }

    func stopDocking() {
        guard let task = docking.singleDockingTask, !task.isCancelled else { return }
        task.cancel()
        docking.dockingEngine?.stopDocking()
        docking.liveScoringTask?.cancel()
        docking.liveScoringTask = nil
        renderer?.clearGhostPose()
        workspace.statusMessage = "Docking stopped"
        log.info("Docking stopped", category: .dock)
    }

    // MARK: - Receptor hand-off

    /// Default number of poses for automatic and explicit pocket refinement.
    static let defaultOpenMMRefinedPoses = 3

    /// Hands the prepared receptor to the engine without building grid maps:
    /// `DockingEngine.runDocking` builds them once the ligand's Vina atom types are known, so an
    /// earlier type-less build only produced empty affinity maps (and the "No valid Vina atom
    /// types" warning) that were thrown away.
    func attachReceptor(_ protein: Molecule, to engine: DockingEngine,
                        constraints: [PharmacophoreConstraintDef], hardCoreAtoms: Set<Int> = [],
                        flexEngine: FlexDockingEngine? = nil) throws {
        // Template tethers and covalent anchors are only known after preparation.
        // Validate the combined set before binding any of it to the shared engine.
        if let issue = PharmacophoreConstraintDef.validationIssue(
            constraints, atoms: protein.atoms, residues: protein.residues) {
            throw DockingPostProcessingError.invalidConstraint(issue)
        }
        engine.proteinStructure = protein
        engine.proteinAtoms = protein.atoms.filter { $0.element != .H }
        engine.flexEngine = flexEngine
        engine.activeTemplateHardCoreAtoms = hardCoreAtoms
        engine.prepareConstraintBuffers(constraints, atoms: protein.atoms, residues: protein.residues)
    }

    /// Only display the relaxed receptor if the corresponding pose is still current.
    private func displayRefinedReceptor(
        _ positions: [SIMD3<Float>]?, scoringProtein: Molecule, displayedProtein: Molecule
    ) {
        if let refinedPositions = positions,
           molecules.protein?.id == displayedProtein.id,
           let updatedProteinAtoms = applyingRefinedHeavyAtomPositions(
               refinedPositions, from: scoringProtein.atoms, to: displayedProtein
           ) {
            let refinedProtein = Molecule(name: displayedProtein.name, atoms: updatedProteinAtoms,
                                          bonds: displayedProtein.bonds, title: displayedProtein.title)
            refinedProtein.secondaryStructureAssignments = displayedProtein.secondaryStructureAssignments
            molecules.protein = refinedProtein
        }
    }

    /// Receptor preparation can insert or reorder heavy atoms. Project the relaxed
    /// coordinates back by atom identity, without changing the displayed topology.
    func applyingRefinedHeavyAtomPositions(
        _ positions: [SIMD3<Float>], from scoringAtoms: [Atom], to protein: Molecule
    ) -> [Atom]? {
        var heavy = scoringAtoms.filter { $0.element != .H }
        guard !heavy.isEmpty, positions.count == heavy.count else { return nil }
        for i in heavy.indices {
            let p = positions[i]
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return nil }
            heavy[i].position = p
        }

        let original = protein.atoms
        let merged = mergeProteinAtoms(currentAtoms: original, sourceAtoms: heavy) { atom, source in
            atom.position = source.position
        }
        guard merged.matchedCount == original.lazy.filter({ $0.element != .H }).count else { return nil }
        var result = merged.atoms
        // Explicit hydrogens did not participate in the heavy-atom solve.
        for i in original.indices where original[i].element == .H {
            if let parent = protein.neighbors(of: i).first(where: { original[$0].element != .H }) {
                result[i].position += result[parent].position - original[parent].position
            }
        }
        return result
    }

    // MARK: - Post-docking operations on the current results

    /// Why a post-docking operation on the current results could not run.
    enum DockingPostProcessingError: LocalizedError {
        case noResults
        case busy
        case invalidConstraint(String)
        case missingInputs
        case openMMUnavailable(String)
        case noSMILES
        case alreadyRefined
        case unsupportedRescoring(ScoringMethod)
        case scorerUnavailable(ScoringMethod)
        case staleEngineState
        case metalUnavailable

        var errorDescription: String? {
            switch self {
            case .noResults: "No docking results"
            case .busy: "A docking run is in progress"
            case .invalidConstraint(let issue): issue
            case .missingInputs: "The protein, the docked ligand and the docking pocket are all needed"
            case .openMMUnavailable(let reason): "OpenMM is unavailable: \(reason)"
            case .noSMILES: "The docked ligand has no SMILES, which the MMFF94 strain model needs (dock it from the Ligand Database or 'ligand smiles')"
            case .alreadyRefined: "These poses are already GFN2-refined — dock again to refine with other settings"
            case .unsupportedRescoring(let method): "\(method.rawValue) is not a rescoring model (use DrusML1 or PIGNet2)"
            case .scorerUnavailable(let method): "\(method.rawValue) scoring kernels or weights are unavailable in this build"
            case .staleEngineState: "The docking engine has since been used for another ligand — dock this ligand again before rescoring"
            case .metalUnavailable: "Metal GPU complex refinement kernels are unavailable on this device"
            }
        }
    }

    /// Joint ligand + pocket force-field minimization with OBC-II GBSA on Metal (`refine complex`)
    /// and optional GBVI/WSA-like rescoring (`rescore gbwsa`).
    func refineDockingResultsWithComplexFF(
        config: ComplexRefinementConfig,
        rescoreOnly: Bool = false,
        covalentBridge: (ligandHeavyIndex: Int, proteinAtomIndex: Int, bondLength: Float)? = nil
    ) async throws -> (refined: Int, converged: Int, bestGBWSA: Float?) {
        guard !docking.dockingResults.isEmpty else { throw DockingPostProcessingError.noResults }
        guard !docking.engineBusy || (covalentBridge != nil && docking.specializedRun == "Covalent docking"),
              !leadOpt.isDocking else { throw DockingPostProcessingError.busy }
        let enclosingRun = docking.specializedRun
        docking.specializedRun = rescoreOnly ? "Rescoring poses" : "Complex refinement"
        defer { docking.specializedRun = enclosingRun }
        let revision = docking.resultRevision
        guard let protein = molecules.protein,
              let origLig = docking.originalDockingLigand ?? molecules.ligand else {
            throw DockingPostProcessingError.missingInputs
        }
        guard let device = computeDevice, let refiner = ComplexRefiner(device: device) else {
            throw DockingPostProcessingError.metalUnavailable
        }

        let (scoringProtein, _) = await preparedProteinForDocking(
            protein: protein, pH: molecules.protonationPH, chargeMethod: docking.chargeMethod
        )
        guard !Task.isCancelled, molecules.protein === protein, docking.resultRevision == revision else {
            throw DockingPostProcessingError.staleEngineState
        }
        let heavyLigAtoms = origLig.atoms.filter { $0.element != .H }
        let heavyLigBonds = buildHeavyBonds(from: origLig)
        let currentResults = docking.dockingResults
        let count = min(max(config.topPoses, 1), currentResults.count)
        let maxIter = rescoreOnly ? 0 : config.maxIterations

        var updated = currentResults
        var refinedCount = 0
        var convergedCount = 0

        for i in 0..<count {
            let pose = updated[i]
            guard pose.transformedAtomPositions.count == heavyLigAtoms.count else { continue }
            guard let sys = ComplexForceFieldBuilder.build(
                proteinAtoms: scoringProtein.atoms,
                proteinBonds: scoringProtein.bonds,
                ligandHeavyAtoms: heavyLigAtoms,
                ligandHeavyBonds: heavyLigBonds,
                dockedLigandPositions: pose.transformedAtomPositions,
                ligandRotors: pose.pose.torsions.count,
                config: config,
                covalentBridge: covalentBridge
            ) else { continue }

            let out = await Task.detached(priority: .userInitiated) {
                if rescoreOnly {
                    refiner.rescoreGBWSA(system: sys, useGBSA: config.useGBSA)
                } else {
                    refiner.refine(
                        system: sys,
                        maxIterations: maxIter,
                        useGBSA: config.useGBSA
                    )
                }
            }.value

            guard let out, out.gbwsaScore.isFinite else { continue }
            refinedCount += 1
            if out.converged { convergedCount += 1 }
            updated[i].gbwsaEnergy = out.gbwsaScore
            updated[i].refinementEnergy = out.deltaElec + out.deltaGB + out.deltaVdw + out.deltaSA
            if !rescoreOnly && config.updateCoordinates {
                updated[i].transformedAtomPositions = out.refinedLigandPositions
                updated[i].refinedPocketPositions = out.refinedPocketPositions
            }
        }

        if config.rerankByGBWSA && refinedCount > 0 {
            let topSlice = updated.prefix(count).sorted { a, b in
                (a.gbwsaEnergy ?? .infinity) < (b.gbwsaEnergy ?? .infinity)
            }
            updated = Array(topSlice) + Array(updated.dropFirst(count))
            for i in updated.indices { updated[i].id = i }
        }

        if !rescoreOnly && config.updateCoordinates {
            let proteinHeavy = scoringProtein.atoms.filter { $0.element != .H }
            updated = PoseValidator.validateBatch(
                results: updated,
                ligandHeavyAtoms: heavyLigAtoms,
                ligandHeavyBonds: heavyLigBonds,
                proteinHeavyAtoms: proteinHeavy
            )
        }

        guard !Task.isCancelled, molecules.protein === protein, docking.resultRevision == revision else {
            throw DockingPostProcessingError.staleEngineState
        }
        docking.replaceResults(updated, scoredWith: docking.resultScoringMethod, pocket: docking.resultPocket)
        if let first = updated.first {
            docking.dockingBestEnergy = first.energy
            showDockingPose(at: 0)
        }

        let bestGB = updated.compactMap(\.gbwsaEnergy).min()
        log.info("Complex FF \(rescoreOnly ? "rescore" : "refinement") (\(config.mode.rawValue), GBSA=\(config.useGBSA)): \(refinedCount) pose(s), \(convergedCount) converged, best GBWSA=\(bestGB.map { String(format: "%.2f", $0) } ?? "n/a") kcal/mol", category: .dock)
        return (refinedCount, convergedCount, bestGB)
    }

    // MARK: - Covalent Docking (Jalon 3A)

    func runCovalentDocking(
        chainID: String?,
        residueSeq: Int,
        reactionID: String? = nil,
        refineComplex: Bool = true
    ) async throws -> (reactionName: String, targetLabel: String, poseCount: Int, bestEnergy: Float, bondDistance: Float?) {
        guard !docking.engineBusy, !leadOpt.isDocking else { throw DockingPostProcessingError.busy }
        guard let prot = molecules.protein, let lig = molecules.ligand else {
            throw DockingPostProcessingError.missingInputs
        }
        if let constraintIssue { throw DockingPostProcessingError.invalidConstraint(constraintIssue) }
        docking.specializedRun = "Covalent docking"
        defer { docking.specializedRun = nil }
        let config = docking.dockingConfig
        let method = docking.scoringMethod
        let revision = docking.resultRevision
        let selectedSite = docking.selectedPocket
        let receptor = molecules.protein
        let pH = molecules.protonationPH
        let charges = docking.chargeMethod
        let enabledConstraints = docking.pharmacophoreConstraints.filter(\.isEnabled)
        func checkInputs() throws {
            guard !Task.isCancelled, molecules.protein === receptor, molecules.ligand === lig,
                  docking.resultRevision == revision,
                  docking.selectedPocket?.center == selectedSite?.center,
                  docking.selectedPocket?.size == selectedSite?.size else {
                throw DockingPostProcessingError.staleEngineState
            }
        }
        guard let device = computeDevice else { throw DockingPostProcessingError.metalUnavailable }

        let (scoringProtein, _) = await preparedProteinForDocking(
            protein: prot, pH: pH, chargeMethod: charges
        )
        guard let targetSite = CovalentDockingHelper.resolveTargetSite(
            proteinAtoms: scoringProtein.atoms,
            chainID: chainID,
            residueSeq: residueSeq
        ) else {
            throw DockingPostProcessingError.missingInputs
        }

        let ligWithSmiles = ensureLigandHasSMILES(lig)
        let ligName = ligWithSmiles.name
        let ligSmiles = ligWithSmiles.smiles
        let molBlock = SDFWriter.molBlock(name: ligName, atoms: ligWithSmiles.atoms, bonds: ligWithSmiles.bonds, includeTerminator: false)
        guard let covPrep = await Task.detached(priority: .userInitiated, operation: {
            CovalentDockingHelper.prepare(
                ligandName: ligName,
                ligandSMILES: ligSmiles,
                ligandMolBlock: molBlock,
                targetSite: targetSite,
                reactionID: reactionID
            )
        }).value else {
            throw DockingPostProcessingError.missingInputs
        }

        let adductMol = Molecule(
            name: covPrep.adductData.name,
            atoms: covPrep.adductData.atoms,
            bonds: covPrep.adductData.bonds,
            title: ligWithSmiles.title,
            smiles: covPrep.adductData.smiles
        )
        let pocket = selectedSite ?? BindingPocket(
            id: 0,
            center: covPrep.anchorPosition,
            size: SIMD3<Float>(repeating: 10.0),
            volume: 8000,
            buriedness: 0.5,
            polarity: 0.5,
            druggability: 0.5,
            residueIndices: [],
            probePositions: []
        )

        if docking.dockingEngine == nil {
            docking.dockingEngine = DockingEngine(device: device)
        }
        guard let engine = docking.dockingEngine else { throw DockingPostProcessingError.metalUnavailable }

        try checkInputs()
        var constraints = enabledConstraints
        var anchor = covPrep.anchorConstraint
        anchor.groupID = (constraints.map(\.groupID).max() ?? -1) + 1
        constraints.append(anchor)
        try attachReceptor(scoringProtein, to: engine, constraints: constraints)

        let rawResults = await engine.runDocking(
            ligand: adductMol,
            pocket: pocket,
            config: config,
            scoringMethod: method
        )
        try checkInputs()
        guard !rawResults.isEmpty else { throw DockingPostProcessingError.noResults }

        docking.originalDockingLigand = adductMol
        docking.replaceResults(rawResults, scoredWith: method, pocket: pocket)

        if refineComplex {
            var cCfg = config.complexRefinement
            cCfg.topPoses = min(5, rawResults.count)
            cCfg.mode = .inducedFit
            cCfg.rerankByGBWSA = true
            _ = try? await refineDockingResultsWithComplexFF(
                config: cCfg,
                rescoreOnly: false,
                covalentBridge: (covPrep.reactiveHeavyIndex, targetSite.nucleophileAtomIndex, covPrep.bondLength)
            )
        }

        guard molecules.protein === receptor, docking.originalDockingLigand === adductMol else {
            throw DockingPostProcessingError.staleEngineState
        }
        let finalResults = docking.dockingResults
        let bestE = finalResults.first?.energy ?? .infinity
        if !finalResults.isEmpty {
            docking.dockingBestEnergy = bestE
            if docking.activePoseIndex == nil {
                showDockingPose(at: 0)
            }
        }
        var finalDist: Float? = nil
        if let best = finalResults.first, covPrep.reactiveHeavyIndex < best.transformedAtomPositions.count {
            finalDist = simd_distance(best.transformedAtomPositions[covPrep.reactiveHeavyIndex], targetSite.nucleophilePosition)
        }
        let label = "\(targetSite.chainID):\(targetSite.residueName)\(targetSite.residueSeq):\(targetSite.nucleophileAtomName)"
        log.info("Covalent docking (\(covPrep.reaction.name) @ \(label)): \(finalResults.count) pose(s), best \(String(format: "%.2f", bestE)) kcal/mol, bond \(finalDist.map { String(format: "%.2f Å", $0) } ?? "n/a")", category: .dock)
        return (covPrep.reaction.name, label, finalResults.count, bestE, finalDist)
    }

    // MARK: - Multi-Receptor Ensemble Docking (Jalon 3C)

    func runReceptorEnsembleDocking(
        aggregation: ReceptorEnsembleAggregation = .boltzmann
    ) async throws -> (receptors: Int, totalPoses: Int, aggregateEnergy: Float, bestReceptor: String) {
        guard !docking.engineBusy, !leadOpt.isDocking else { throw DockingPostProcessingError.busy }
        guard !docking.receptorEnsemble.isEmpty else { throw DockingPostProcessingError.missingInputs }
        guard let lig = molecules.ligand, let pocket = docking.selectedPocket else {
            throw DockingPostProcessingError.missingInputs
        }
        if let constraintIssue { throw DockingPostProcessingError.invalidConstraint(constraintIssue) }
        docking.specializedRun = "Ensemble docking"
        defer { docking.specializedRun = nil }
        let config = docking.dockingConfig
        let method = docking.scoringMethod
        let revision = docking.resultRevision
        let selectedSite = docking.selectedPocket
        let receptor = molecules.protein
        let pH = molecules.protonationPH
        let charges = docking.chargeMethod
        let enabledConstraints = docking.pharmacophoreConstraints.filter(\.isEnabled)
        func checkInputs() throws {
            guard !Task.isCancelled, molecules.protein === receptor, molecules.ligand === lig,
                  docking.resultRevision == revision,
                  docking.selectedPocket?.center == selectedSite?.center,
                  docking.selectedPocket?.size == selectedSite?.size else {
                throw DockingPostProcessingError.staleEngineState
            }
        }
        guard let device = computeDevice else { throw DockingPostProcessingError.metalUnavailable }
        if docking.dockingEngine == nil { docking.dockingEngine = DockingEngine(device: device) }
        guard let engine = docking.dockingEngine else { throw DockingPostProcessingError.metalUnavailable }

        let dockingLig = ensureLigandHasSMILES(lig)
        let activeConstraints = enabledConstraints

        var merged: [DockingResult] = []
        var bestByReceptor: [(name: String, energy: Float)] = []

        for member in docking.receptorEnsemble {
            let memberMol = Molecule(name: member.name, atoms: member.atoms, bonds: member.bonds, title: member.title)
            let (prepProt, _) = await preparedProteinForDocking(
                protein: memberMol, pH: pH, chargeMethod: charges
            )
            try checkInputs()
            try attachReceptor(prepProt, to: engine, constraints: activeConstraints)
            let res = await engine.runDocking(
                ligand: dockingLig,
                pocket: pocket,
                config: config,
                scoringMethod: method
            )
            try checkInputs()
            if let top = res.first {
                bestByReceptor.append((member.name, top.energy))
            }
            for var r in res {
                r.receptorModelID = member.name
                r.id = merged.count
                merged.append(r)
            }
        }

        guard !merged.isEmpty else { throw DockingPostProcessingError.noResults }
        merged.sort { $0.energy < $1.energy }
        for i in merged.indices { merged[i].id = i }

        let aggE = ReceptorEnsembleLoader.aggregateScore(
            energiesByReceptor: bestByReceptor.map(\.energy),
            mode: aggregation
        )
        let bestRec = bestByReceptor.min(by: { $0.energy < $1.energy })?.name ?? docking.receptorEnsemble[0].name
        docking.originalDockingLigand = dockingLig
        docking.replaceResults(merged, scoredWith: method, pocket: pocket)
        docking.dockingBestEnergy = merged[0].energy
        showDockingPose(at: 0)
        log.info("Multi-receptor ensemble docking (\(docking.receptorEnsemble.count) receptors, agg=\(aggregation.rawValue)): \(merged.count) poses, agg=\(String(format: "%.2f", aggE)) kcal/mol, best=\(bestRec)", category: .dock)
        return (docking.receptorEnsemble.count, merged.count, aggE, bestRec)
    }

    /// Inputs shared by the post-docking operations; throws when results or inputs are missing.
    private struct PostProcessingInputs {
        let ligand: Molecule
        let protein: Molecule
        let pocket: BindingPocket
        let revision: UInt64
    }

    private func postProcessingInputs() throws -> PostProcessingInputs {
        guard !docking.dockingResults.isEmpty else { throw DockingPostProcessingError.noResults }
        guard !docking.engineBusy, !leadOpt.isDocking else { throw DockingPostProcessingError.busy }
        guard let ligand = docking.originalDockingLigand ?? molecules.ligand,
              let protein = molecules.protein,
              let pocket = docking.resultPocket else { throw DockingPostProcessingError.missingInputs }
        return PostProcessingInputs(ligand: ligand, protein: protein, pocket: pocket, revision: docking.resultRevision)
    }

    /// Two async commands can act on the same receptor and ligand. A newer
    /// ranking wins even if every atom is still at the original position.
    private func requireCurrentResults(_ inputs: PostProcessingInputs) throws {
        guard !Task.isCancelled, molecules.protein === inputs.protein,
              (docking.originalDockingLigand ?? molecules.ligand) === inputs.ligand,
              docking.resultRevision == inputs.revision else { throw DockingPostProcessingError.staleEngineState }
    }

    /// Stores post-processed results and shows the new best pose with its interactions.
    private func publishPostProcessedResults(_ results: [DockingResult], method: ScoringMethod? = nil) {
        let scoredWith = method ?? docking.resultScoringMethod
        docking.replaceResults(results, scoredWith: scoredWith, pocket: docking.resultPocket)
        docking.dockingBestEnergy = results.first?.energy ?? .infinity
        docking.selectedPoseIndices = []
        showDockingPose(at: 0)
    }

    /// OpenMM pocket minimization of the `top` best current poses (the `refine openmm` command).
    /// Returns how many poses received an OpenMM interaction energy.
    @discardableResult
    func refineDockingResultsWithOpenMM(top: Int) async throws -> Int {
        let inputs = try postProcessingInputs()
        docking.specializedRun = "OpenMM refinement"
        defer { docking.specializedRun = nil }
        let refiner = OpenMMPocketRefiner.shared
        guard refiner.isAvailable else { throw DockingPostProcessingError.openMMUnavailable(refiner.availabilitySummary) }
        let (scoringProtein, _) = await preparedProteinForDocking(
            protein: inputs.protein, pH: molecules.protonationPH, chargeMethod: docking.chargeMethod
        )
        try requireCurrentResults(inputs)
        workspace.statusMessage = "OpenMM refinement..."
        let refined = await refineTopDockingResults(
            results: docking.dockingResults, top: top, backend: .openmm,
            protein: scoringProtein, originalLigand: inputs.ligand, pocket: inputs.pocket
        )
        try requireCurrentResults(inputs)
        displayRefinedReceptor(refined.bestProteinHeavyPositions, scoringProtein: scoringProtein,
                               displayedProtein: inputs.protein)
        publishPostProcessedResults(refined.results)
        log.success("OpenMM refined \(refined.count)/\(min(top, refined.results.count)) poses", category: .dock)
        return refined.count
    }

    /// GFN2-xTB optimization of the current poses with `config` (the `refine gfn2` command),
    /// followed by PoseBusters re-validation of the moved geometries.
    /// Returns (optimized, converged) pose counts.
    @discardableResult
    func refineDockingResultsWithGFN2(config: GFN2RefinementConfig) async throws -> (optimized: Int, converged: Int) {
        let inputs = try postProcessingInputs()
        docking.specializedRun = "GFN2-xTB refinement"
        defer { docking.specializedRun = nil }
        let top = min(config.topPosesToRefine, docking.dockingResults.count)
        guard !docking.dockingResults.prefix(top).contains(where: { $0.gfn2Energy != nil }) else {
            throw DockingPostProcessingError.alreadyRefined
        }
        workspace.statusMessage = "GFN2-xTB refinement..."
        log.info("GFN2-xTB refinement: top \(top) poses, \(config.solvation.rawValue), opt=\(config.optLevel.rawValue)", category: .dock)
        let refined = await refineWithGFN2(
            results: docking.dockingResults, originalLigand: inputs.ligand, pocket: inputs.pocket, config: config,
            scoringMethod: docking.resultScoringMethod
        )
        try requireCurrentResults(inputs)
        let (scoringProtein, _) = await preparedProteinForDocking(
            protein: inputs.protein, pH: molecules.protonationPH, chargeMethod: docking.chargeMethod
        )
        try requireCurrentResults(inputs)
        let validated = PoseValidator.validateBatch(
            results: refined,
            ligandHeavyAtoms: inputs.ligand.atoms.filter { $0.element != .H },
            ligandHeavyBonds: buildHeavyBonds(from: inputs.ligand),
            proteinHeavyAtoms: scoringProtein.atoms.filter { $0.element != .H }
        )
        publishPostProcessedResults(validated)
        let optimized = validated.filter { $0.gfn2Energy != nil }.count
        let converged = validated.filter { $0.gfn2Converged == true }.count
        log.success("GFN2-xTB refinement complete: \(converged)/\(optimized) converged", category: .dock)
        return (optimized, converged)
    }

    /// MMFF94 strain of the `top` best current poses with the given penalty (the `strain` command).
    /// Returns (poses with a strain energy, poses above the threshold).
    @discardableResult
    func applyStrainPenaltiesToDockingResults(top: Int, threshold: Float, weight: Float) async throws -> (computed: Int, penalized: Int) {
        let inputs = try postProcessingInputs()
        docking.specializedRun = "Strain analysis"
        defer { docking.specializedRun = nil }
        let ligand = ensureLigandHasSMILES(inputs.ligand)
        guard let smiles = nonEmptySMILES(ligand.smiles) ?? nonEmptySMILES(ligand.title) else {
            throw DockingPostProcessingError.noSMILES
        }
        var config = docking.dockingConfig
        config.strainPenaltyThreshold = threshold
        config.strainPenaltyWeight = weight
        let updated = await computeStrainPenalties(results: docking.dockingResults, smiles: smiles, config: config, top: top)
        try requireCurrentResults(inputs)
        publishPostProcessedResults(updated)
        let strained = updated.compactMap(\.strainEnergy)
        return (strained.count, strained.filter { $0 > threshold }.count)
    }

    /// Rescores the current poses with DrusML1 or PIGNet2 without moving them (the `rescore`
    /// command) and makes that model the active scoring method, so results rank and display
    /// in its units. Returns the number of rescored poses.
    @discardableResult
    func rescoreDockingResults(with method: ScoringMethod) async throws -> Int {
        let inputs = try postProcessingInputs()
        docking.specializedRun = "Rescoring poses"
        defer { docking.specializedRun = nil }
        guard method == .drusML1 || method == .pignet2 else {
            throw DockingPostProcessingError.unsupportedRescoring(method)
        }
        guard let engine = docking.dockingEngine else { throw DockingPostProcessingError.staleEngineState }
        let results = docking.dockingResults
        let ranked: [DockingResult]
        if method == .drusML1 {
            guard !engine.isRunning, let cache = docking.preparedProteinCache,
                  engine.proteinStructure === cache.protein, docking.originalDockingLigand === inputs.ligand,
                  engine.flexEngine?.isEnabled != true else { throw DockingPostProcessingError.staleEngineState }
            guard let scores = await engine.rescoreDrusML1(results, ligand: inputs.ligand, pocket: inputs.pocket) else {
                throw DockingPostProcessingError.scorerUnavailable(method)
            }
            try requireCurrentResults(inputs)
            guard engine.proteinStructure === cache.protein else { throw DockingPostProcessingError.staleEngineState }
            ranked = scores
        } else {
            ranked = try engine.rescorePIGNet2(results, ligand: inputs.ligand, pocket: inputs.pocket)
                .sorted { $0.energy < $1.energy }
        }
        docking.scoringMethod = method
        publishPostProcessedResults(ranked, method: method)
        log.success("Rescored \(ranked.count) poses with \(method.rawValue)", category: .dock)
        return ranked.count
    }

    // MARK: - Pharmacophore constraints

    /// Adds a docking constraint, resolving receptor targets to 3D positions now so later
    /// preparation of the receptor (added hydrogens, renumbering) cannot move them.
    /// Shared by the constraint sheet and the `constraint add` command.
    @discardableResult
    func addPharmacophoreConstraint(_ constraint: PharmacophoreConstraintDef) -> Bool {
        var constraint = constraint
        if constraint.sourceType == .receptor, constraint.targetPositions.isEmpty, let protein = molecules.protein {
            constraint.targetPositions = ConstraintAtomResolver.resolveTargetPositions(
                constraint: constraint, atoms: protein.atoms, residues: protein.residues
            )
        }
        constraint.groupID = docking.pharmacophoreConstraints.count
        return applyConstraints(docking.pharmacophoreConstraints + [constraint])
    }

    var constraintIssue: String? {
        constraintIssue(for: docking.pharmacophoreConstraints)
    }

    private func constraintIssue(for constraints: [PharmacophoreConstraintDef]) -> String? {
        let protein = molecules.protein
        return PharmacophoreConstraintDef.validationIssue(
            constraints, atoms: protein?.atoms ?? [], residues: protein?.residues ?? [])
    }

    func applyConstraints(_ proposed: [PharmacophoreConstraintDef]) -> Bool {
        if let issue = constraintIssue(for: proposed) {
            workspace.statusMessage = issue
            log.warn(issue, category: .dock)
            return false
        }
        docking.pharmacophoreConstraints = proposed
        pushToRenderer()
        return true
    }

    /// Remove all displayed poses and interaction lines from the 3D viewport.
    /// The docking results data is preserved for re-viewing later.
    func clearPosesFromView() {
        // Preserve the ligand template so "View" on a pose card can rebuild it.
        // After a `.druse` project load, `originalDockingLigand` is nil — without
        // this snapshot, clearing the view would also strand any saved poses.
        if docking.originalDockingLigand == nil, let lig = molecules.ligand {
            docking.originalDockingLigand = Molecule(
                name: lig.name,
                atoms: lig.atoms,
                bonds: lig.bonds,
                title: lig.title,
                smiles: lig.smiles
            )
        }
        molecules.ligand = nil
        docking.activePoseIndex = nil
        docking.currentInteractions = []
        docking.selectedPoseIndices = []
        renderer?.updateInteractionLines([])
        renderer?.clearGhostPose()
        pushToRenderer()
        workspace.statusMessage = "Poses cleared from view"
        log.info("Cleared poses from view (\(docking.dockingResults.count) results retained)", category: .dock)
    }

    func showDockingPose(at index: Int) {
        guard docking.dockingResults.indices.contains(index),
              let origLig = docking.originalDockingLigand ?? molecules.ligand else { return }
        let result = docking.dockingResults[index]
        guard let (atoms, bonds) = buildTransformedLigand(result: result, originalLigand: origLig) else {
            workspace.statusMessage = "Pose #\(index + 1) has missing or incompatible coordinates"
            log.warn(workspace.statusMessage, category: .dock)
            return
        }

        // Contacts index the heavy atoms of the displayed receptor, including any refinement.
        docking.currentInteractions = InteractionDetector.detect(
            ligandAtoms: atoms, ligandPositions: result.transformedAtomPositions,
            proteinAtoms: molecules.protein?.atoms.filter { $0.element != .H } ?? [],
            ligandBonds: bonds, scoringMethod: docking.resultScoringMethod
        )
        docking.activePoseIndex = index
        renderer?.clearGhostPose()
        molecules.ligand = Molecule(name: origLig.name, atoms: atoms, bonds: bonds,
                                    title: origLig.title, smiles: origLig.smiles)
        pushToRenderer()
        renderer?.updateInteractionLines(docking.currentInteractions)

        let method = docking.resultScoringMethod
        workspace.statusMessage = String(format: "Pose #%d: %.1f %@", index + 1, result.energy, method.unitLabel)
        log.info(String(format: "Showed pose #%d (%.2f %@, %d interactions)", index + 1, result.energy, method.unitLabel, docking.currentInteractions.count), category: .dock)
    }

    func togglePoseSelection(at index: Int) {
        let added: Bool
        if docking.selectedPoseIndices.contains(index) {
            docking.selectedPoseIndices.remove(index)
            added = false
        } else {
            docking.selectedPoseIndices.insert(index)
            added = true
        }
        log.info("Pose #\(index + 1) \(added ? "added to" : "removed from") multi-select (\(docking.selectedPoseIndices.count) total)", category: .dock)
    }

    func showSelectedPoses() {
        let sortedIndices = sortedSelectedPoseIndices
        guard let primaryIdx = sortedIndices.first,
              let origLig = docking.originalDockingLigand ?? molecules.ligand else { return }
        showDockingPose(at: primaryIdx)
        guard docking.activePoseIndex == primaryIdx else { return }

        var ghostAtoms: [Atom] = []
        var ghostBonds: [Bond] = []
        for idx in sortedIndices.dropFirst() {
            guard idx < docking.dockingResults.count else { continue }
            let result = docking.dockingResults[idx]
            if let (atoms, bonds) = buildTransformedLigand(result: result, originalLigand: origLig) {
                let offset = ghostAtoms.count
                for atom in atoms {
                    ghostAtoms.append(Atom(
                        id: offset + atom.id, element: atom.element, position: atom.position,
                        name: atom.name, residueName: atom.residueName, residueSeq: atom.residueSeq,
                        chainID: atom.chainID, charge: atom.charge, formalCharge: atom.formalCharge,
                        isHetAtom: atom.isHetAtom
                    ))
                }
                for bond in bonds {
                    ghostBonds.append(Bond(
                        id: ghostBonds.count,
                        atomIndex1: bond.atomIndex1 + offset,
                        atomIndex2: bond.atomIndex2 + offset,
                        order: bond.order
                    ))
                }
            }
        }

        if !ghostAtoms.isEmpty {
            renderer?.updateGhostPose(atoms: ghostAtoms, bonds: ghostBonds)
        }

        workspace.statusMessage = "\(docking.selectedPoseIndices.count) poses displayed"
    }

    /// Pocket minimization of the `top` best poses. The interaction energy is stored as
    /// `refinementEnergy` (an annotation: ranking is unchanged); the refined receptor heavy-atom
    /// positions of the best pose are returned so the caller can show them.
    private func refineTopDockingResults(
        results: [DockingResult],
        top: Int, backend: PocketRefinement,
        protein: Molecule,
        originalLigand: Molecule,
        pocket: BindingPocket
    ) async -> (results: [DockingResult], bestProteinHeavyPositions: [SIMD3<Float>]?, count: Int) {
        guard !results.isEmpty else { return (results, nil, 0) }

        var refinedResults = results
        var bestProteinHeavyPositions: [SIMD3<Float>]?
        var count = 0
        let refiner = OpenMMPocketRefiner.shared
        let topN = max(0, min(top, refinedResults.count))

        log.info("Refining top \(topN) docking poses with \(backend.title) pocket minimization...", category: .dock)
        let inputs = refiner.inputs(protein: protein, ligand: originalLigand, pocket: pocket,
                                    poses: refinedResults.prefix(topN))
        let start = CFAbsoluteTimeGetCurrent()
        let refinements = await refiner.refine(receptor: inputs.receptor, poses: inputs.sites, backend: backend)
        for (index, refined) in refinements.enumerated() {
            guard let refined else {
                log.warn("Pocket refinement of pose #\(index + 1) failed — pose and receptor left unchanged", category: .dock)
                continue
            }
            refinedResults[index].refinementEnergy = refined.interactionEnergyKcal
            if index == 0 { bestProteinHeavyPositions = refined.refinedHeavyAtomPositions }
            count += 1
        }
        let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000
        log.info(String(format: "Pocket minimization: %d/%d poses in %.1f ms", count, topN, ms), category: .dock)

        // Ranking stays on the docking score (`energy`, the active scoring method's primary
        // score). The pocket interaction energy is a force-field quantity on a different
        // scale than Vina-style scores, so it is kept as an annotation only.
        return (refinedResults, bestProteinHeavyPositions, count)
    }

    func buildTransformedLigand(result: DockingResult, originalLigand: Molecule) -> (atoms: [Atom], bonds: [Bond])? {
        guard !result.transformedAtomPositions.isEmpty else { return nil }

        // Build index mapping from original array position → new heavy-atom index.
        // Bond.atomIndex1/2 are array positions, NOT atom IDs — we must map by position.
        var originalIdxToNew: [Int: Int] = [:]
        var newAtoms: [Atom] = []
        for (origIdx, atom) in originalLigand.atoms.enumerated() {
            guard atom.element != .H else { continue }
            let newIdx = newAtoms.count
            guard newIdx < result.transformedAtomPositions.count else { return nil }
            originalIdxToNew[origIdx] = newIdx
            newAtoms.append(Atom(
                id: newIdx, element: atom.element, position: result.transformedAtomPositions[newIdx],
                name: atom.name, residueName: atom.residueName, residueSeq: atom.residueSeq,
                chainID: atom.chainID, charge: atom.charge, formalCharge: atom.formalCharge,
                isHetAtom: atom.isHetAtom
            ))
        }

        guard newAtoms.count == result.transformedAtomPositions.count else { return nil }
        var newBonds: [Bond] = []
        for bond in originalLigand.bonds {
            if let a = originalIdxToNew[bond.atomIndex1], let b = originalIdxToNew[bond.atomIndex2] {
                newBonds.append(Bond(id: newBonds.count, atomIndex1: a, atomIndex2: b, order: bond.order))
            }
        }
        return (newAtoms, newBonds)
    }

    /// Freeze and blur the 3D viewport on its last frame, disabling live pose updates and
    /// Metal rendering so docking can dedicate the GPU and CPU to search.
    func pauseLiveViewport() {
        guard !docking.isLiveVisualPaused else { return }
        docking.frozenViewportImage = renderer?.captureViewportSnapshot()
        docking.isLiveVisualPaused = true
        docking.dockingEngine?.liveVisualizationEnabled = false
        renderer?.isRenderingSuspended = true
        log.info("Live 3D viewport paused (fast docking mode)", category: .dock)
    }

    /// Return to normal live 3D rendering and resume live docking pose visualization.
    func resumeLiveViewport() {
        guard docking.isLiveVisualPaused else { return }
        docking.isLiveVisualPaused = false
        docking.frozenViewportImage = nil
        docking.dockingEngine?.liveVisualizationEnabled = true
        renderer?.isRenderingSuspended = false
        if !docking.isDocking {
            pushToRenderer()
        } else {
            renderer?.setNeedsRedraw()
        }
        log.info("Live 3D viewport resumed (normal mode)", category: .dock)
    }

    func applyLiveDockingPose(_ result: DockingResult, originalLigand: Molecule) {
        guard let (newAtoms, newBonds) = buildTransformedLigand(result: result, originalLigand: originalLigand) else { return }

        molecules.ligand = Molecule(
            name: originalLigand.name,
            atoms: newAtoms,
            bonds: newBonds,
            title: originalLigand.title,
            smiles: originalLigand.smiles
        )
        pushToRenderer()

        if !docking.currentInteractions.isEmpty {
            renderer?.updateInteractionLines(docking.currentInteractions)
        }
    }

    // MARK: - Export Results

    func exportResultsCSV(indices: [Int]? = nil) -> String {
        let name = (docking.originalDockingLigand ?? molecules.ligand)?.name ?? "ligand"
        let poses = (indices ?? Array(docking.dockingResults.indices)).map {
            (rank: $0 + 1, result: docking.dockingResults[$0])
        }
        return CSV.text(DockingPoseRecord.rows(poses, ligandName: name, method: docking.resultScoringMethod))
    }

    // MARK: - GFN2-xTB Post-Docking Refinement

    /// Refine top docked poses using GFN2-xTB geometry optimization.
    ///
    /// For each top pose:
    /// 1. Build a temporary Atom array with the docked ligand coordinates
    /// 2. Run GFN2-xTB optimization (with D4 dispersion + implicit solvation)
    /// 3. Store energy decomposition and optionally update coordinates
    /// 4. Blend GFN2 energy into ranking score
    func refineWithGFN2(
        results: [DockingResult],
        originalLigand: Molecule,
        pocket: BindingPocket,
        config: GFN2RefinementConfig, scoringMethod: ScoringMethod
    ) async -> [DockingResult] {
        let topN = min(results.count, config.topPosesToRefine)
        guard topN > 0 else { return results }

        let heavyAtoms = originalLigand.atoms.filter { $0.element != .H }
        guard heavyAtoms.count >= 2 else { return results }

        let formalCharge = originalLigand.atoms.reduce(0) { $0 + $1.formalCharge }

        var updated = results

        // Process top poses in parallel, at most `maxConcurrentTasks` at a time (Settings / --cores).
        let maxConcurrency = max(AppSettings.shared.maxConcurrentTasks, 1)
        let refinements: [(Int, GFN2RefinementResult?)] = await withTaskGroup(
            of: (Int, GFN2RefinementResult?).self
        ) { group in
            var collected = [(Int, GFN2RefinementResult?)]()
            var running = 0
            for i in 0..<topN {
                let positions = results[i].transformedAtomPositions
                guard positions.count == heavyAtoms.count else { continue }
                if running >= maxConcurrency, let finished = await group.next() {
                    collected.append(finished)
                    running -= 1
                }
                running += 1

                group.addTask {
                    // Build temporary atom array with docked coordinates
                    var dockedAtoms = heavyAtoms
                    for j in 0..<dockedAtoms.count {
                        dockedAtoms[j].position = positions[j]
                    }

                    do {
                        let result = try await GFN2Refiner.optimizeGeometry(
                            atoms: dockedAtoms,
                            totalCharge: formalCharge,
                            solvation: config.solvation,
                            optLevel: config.optLevel,
                            maxSteps: config.maxSteps,
                            referencePositions: config.restraintStrength > 0 ? positions : nil,
                            restraintStrength: config.restraintStrength
                        )
                        return (i, result)
                    } catch {
                        return (i, nil)
                    }
                }
            }

            for await result in group {
                collected.append(result)
            }
            return collected
        }

        // Apply results
        // Compute reference energy for blending (first successful result as baseline)
        var gfn2Energies = [Float]()
        var moved = false
        for (i, gfn2Result) in refinements {
            guard let gfn2Result else { continue }

            updated[i].gfn2Energy = gfn2Result.totalEnergy_kcal
            updated[i].gfn2DispersionEnergy = gfn2Result.dispersionEnergy * 627.509
            updated[i].gfn2SolvationEnergy = gfn2Result.solvationEnergy * 627.509
            updated[i].gfn2Converged = gfn2Result.converged
            updated[i].gfn2OptSteps = gfn2Result.steps
            gfn2Energies.append(gfn2Result.totalEnergy_kcal)

            // Update coordinates if requested, with RMSD guard
            if config.updateCoordinates, let optPos = gfn2Result.optimizedPositions {
                // Compute heavy-atom RMSD between docked and optimized pose
                let origPos = updated[i].transformedAtomPositions
                if origPos.count == optPos.count {
                    var sumSq: Float = 0
                    for j in 0..<origPos.count {
                        sumSq += simd_distance_squared(origPos[j], optPos[j])
                    }
                    let rmsd = sqrt(sumSq / Float(origPos.count))
                    if rmsd > 0, rmsd <= config.maxRMSD {
                        updated[i].transformedAtomPositions = optPos
                        updated[i].refinementEnergy = nil
                        updated[i].strainEnergy = nil
                        moved = true
                    }
                    // else: RMSD too large, keep original docked coordinates
                }
            }
        }

        // A geometry change invalidates every relative ranking cost, including
        // for poses whose own coordinates stayed fixed.
        if scoringMethod == .drusML1 {
            guard moved else { return updated }
            guard let engine = docking.dockingEngine,
                  let cache = docking.preparedProteinCache, engine.proteinStructure === cache.protein,
                  let ranked = await engine.rescoreDrusML1(updated, ligand: originalLigand, pocket: pocket) else {
                log.warn("DrusML1 could not rescore the optimized geometry. Keeping the original poses.", category: .dock)
                return results
            }
            return ranked
        }
        if moved { for i in updated.indices { updated[i].siteRankDelta = nil } }
        // Blend GFN2 energy into ranking: use relative GFN2 energy (ΔE from best)
        if let minGFN2 = gfn2Energies.min(), config.blendWeight > 0 {
            for i in 0..<updated.count {
                if let gfn2E = updated[i].gfn2Energy {
                    let relativeGFN2 = gfn2E - minGFN2  // relative to best GFN2 pose
                    updated[i].energy += config.blendWeight * relativeGFN2
                }
            }
            // Re-sort after blending
            for i in updated.indices { updated[i].siteRankDelta = nil }
            updated.sort { $0.energy < $1.energy }
        }

        return updated
    }

    // MARK: - Strain Penalty

    /// Computes the MMFF94 strain (docked − relaxed free ligand) of the `top` best poses and adds
    /// `weight × (strain − threshold)` to the score of poses above the threshold. Poses that
    /// already carry a strain energy keep it and are not penalized twice.
    func computeStrainPenalties(
        results: [DockingResult], smiles: String, config: DockingConfig, top: Int = 50,
        scoringMethod: ScoringMethod? = nil
    ) async -> [DockingResult] {
        workspace.statusMessage = "Computing ligand strain..."

        let topN = min(results.count, top) // CPU-bound: only the best poses
        let threshold = config.strainPenaltyThreshold
        let effectiveMethod = scoringMethod ?? docking.resultScoringMethod
        let weight = effectiveMethod == .drusML1 ? 0 : config.strainPenaltyWeight

        // Compute reference energy once (free ligand, relaxed)
        let refEnergy = await Task.detached(priority: .userInitiated) {
            RDKitBridge.mmffReferenceEnergy(smiles: smiles)
        }.value

        guard let refEnergy else {
            log.warn("MMFF reference energy failed for \(smiles.prefix(40)) — skipping strain", category: .dock)
            return results
        }

        // Compute strain for each top pose using the ligand MolBlock to preserve exact SDF atom order.
        let ligandMolBlock = docking.originalDockingLigand.map {
            SDFWriter.molBlock(name: $0.name, atoms: $0.atoms, bonds: $0.bonds)
        }
        var updated = results
        let positionsSlice = results.prefix(topN).map { $0.strainEnergy == nil ? $0.transformedAtomPositions : [] }

        let strainResults: [(Int, Float?)] = await Task.detached(priority: .userInitiated) {
            positionsSlice.enumerated().map { (i, positions) in
                guard !positions.isEmpty else { return (i, nil as Float?) }
                let dockedEnergy = ligandMolBlock.flatMap {
                    RDKitBridge.mmffStrainEnergy(molBlock: $0, heavyPositions: positions)
                } ?? RDKitBridge.mmffStrainEnergy(smiles: smiles, heavyPositions: positions)
                if let dockedEnergy {
                    let strain = Float(dockedEnergy - refEnergy)
                    return (i, strain)
                }
                return (i, nil as Float?)
            }
        }.value

        var strainedCount = 0
        for (i, strain) in strainResults {
            guard let strain else { continue }
            updated[i].strainEnergy = strain
            if strain > threshold, weight > 0 {
                let penalty = weight * (strain - threshold)
                updated[i].energy += penalty
                strainedCount += 1
            }
        }

        if strainedCount > 0 {
            // Re-sort since energies changed
            for i in updated.indices { updated[i].siteRankDelta = nil }
            updated.sort { $0.energy < $1.energy }
            log.info("Strain penalty applied: \(strainedCount)/\(topN) poses exceeded \(String(format: "%.0f", threshold)) kcal/mol threshold (ref: \(String(format: "%.1f", refEnergy)) kcal/mol)", category: .dock)
        } else {
            log.info("Strain check: all \(topN) poses within \(String(format: "%.0f", threshold)) kcal/mol threshold (ref: \(String(format: "%.1f", refEnergy)) kcal/mol)", category: .dock)
        }
        return updated
    }

    // MARK: - ML Pocket Detection

    /// Returns nil without a protein; otherwise a task that completes once pockets are set.
    @discardableResult
    func detectPocketsML() -> Task<Void, Never>? {
        guard let prot = molecules.protein else { return nil }
        guard pocketDetectorML.isAvailable else {
            log.warn("PocketDetector model not available, falling back to auto detection", category: .dock)
            return detectPockets()
        }
        log.info("Detecting pockets (ML)...", category: .dock)
        workspace.statusMessage = "ML pocket detection..."

        cancelPocketDetection()
        let task = Task {
            defer { if !Task.isCancelled { pocketDetectionTask = nil } }
            guard !Task.isCancelled else { return }
            let pockets = await pocketDetectorML.detectPockets(protein: prot)
            guard !Task.isCancelled, molecules.protein === prot else { return }
            docking.detectedPockets = pockets
            if let best = pockets.first {
                docking.selectedPocket = best
                showGridBoxForPocket(best)
                log.success("ML found \(pockets.count) pocket(s), best: \(String(format: "%.0f", best.volume)) ų", category: .dock)
            } else {
                docking.selectedPocket = nil
                renderer?.clearGridBox()
                log.warn("ML detected no pockets, try geometric method", category: .dock)
            }
            workspace.statusMessage = "\(pockets.count) pocket(s) found (ML)"
        }
        pocketDetectionTask = task
        return task
    }
}

// MARK: - Post-hoc neural rescoring

extension DockingEngine {

    /// Scores finished poses with PIGNet2 without moving them and returns them with
    /// the new score terms (same order). The engine's ligand buffers must still describe
    /// `ligand`, which holds right after that ligand's docking run; when another ligand has
    /// been docked since, `staleEngineState` is thrown instead of scoring the wrong molecule.
    func rescorePIGNet2(
        _ results: [DockingResult], ligand: Molecule, pocket: BindingPocket
    ) throws -> [DockingResult] {
        typealias Failure = AppViewModel.DockingPostProcessingError
        guard !isRunning else { throw Failure.busy }
        guard let gaParamsBuffer, let ligandAtomBuffer, !results.isEmpty else { throw Failure.staleEngineState }

        let prepared = prepareLigandGeometry(ligand)
        let atomCount = prepared.gpuAtoms.count
        let currentGA = gaParamsBuffer.contents().bindMemory(to: GAParams.self, capacity: 1).pointee
        guard Int(currentGA.numLigandAtoms) == atomCount,
              ligandAtomBuffer.length >= atomCount * MemoryLayout<DockLigandAtom>.stride else {
            throw Failure.staleEngineState
        }
        let loaded = ligandAtomBuffer.contents().bindMemory(to: DockLigandAtom.self, capacity: atomCount)
        for i in 0..<atomCount where simd_distance(loaded[i].position, prepared.gpuAtoms[i].position) > 1e-3 {
            throw Failure.staleEngineState
        }

        var poses = results.map(makeDockPose)
        var rescoreGA = currentGA
        rescoreGA.populationSize = UInt32(poses.count)
        guard let poseBuffer = device.makeBuffer(bytes: &poses, length: poses.count * MemoryLayout<DockPose>.stride,
                                                 options: .storageModeShared),
              let rescoreGABuffer = device.makeBuffer(bytes: &rescoreGA, length: MemoryLayout<GAParams>.stride,
                                                      options: .storageModeShared) else {
            throw Failure.scorerUnavailable(.pignet2)
        }

        isRunning = true
        defer { isRunning = false }
        guard preparePIGNet2Buffers(ligandAtoms: prepared.heavyAtoms, ligandBonds: prepared.heavyBonds,
                                     pocket: pocket, numRotatableBonds: Int(currentGA.numTorsions)),
              scorePIGNet2(buffer: poseBuffer, gaParamsBuffer: rescoreGABuffer) else {
            throw Failure.scorerUnavailable(.pignet2)
        }
        // A GPU command-buffer error clears isRunning.
        guard isRunning else { throw Failure.scorerUnavailable(.pignet2) }

        let scored = poseBuffer.contents().bindMemory(to: DockPose.self, capacity: poses.count)
        return results.enumerated().map { i, result in
            var updated = result
            updated.siteRankDelta = nil
            updated.energy = scored[i].energy
            updated.stericEnergy = scored[i].stericEnergy
            updated.hydrophobicEnergy = scored[i].hydrophobicEnergy
            updated.hbondEnergy = scored[i].hbondEnergy
            updated.torsionPenalty = scored[i].torsionPenalty
            updated.drusinaCorrection = 0
            return updated
        }
    }
}
