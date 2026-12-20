// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// MARK: - Guided Demo: Neuraminidase + Oseltamivir (Tamiflu) from SMILES
//
// Protein: Influenza N1 Neuraminidase (PDB: 2HU4) — deep funnel-shaped active site
// Ligand:  Oseltamivir carboxylate built from SMILES (20 heavy atoms)
//
// This is genuine de novo docking: the drug is built from a 2D chemical formula,
// the pocket is found by blind detection, and GPU docking discovers the binding pose.

extension AppViewModel {

    // MARK: - Demo Constants

    // Trypsin: small serine protease (~1,600 atoms, single chain, deep S1 pocket)
    private static let demoPDBID = "3PTB"
    // Nafamostat: serine protease inhibitor (anticoagulant, studied for COVID-19), 20 heavy atoms
    // Pre-protonated: amidinium (pKa ~11.6) and guanidinium (pKa ~12.5) both carry +1 at pH 7.4
    // Henderson-Hasselbalch: >99.99% protonated at pH 7.4 for both groups
    // NOTE: In the Ligand Database workflow, protomers are enumerated automatically via
    // prepareEnsemble() with Boltzmann populations — users can select minority species
    private static let demoLigandSMILES = "NC(=[NH2+])c1ccc(OC(=O)c2ccc(NC(=[NH2+])N)cc2)cc1"
    private static let demoLigandName = "Nafamostat"

    // MARK: - Demo Orchestrator

    func runGuidedDemo() {
        guard demoStep == .idle || demoStep == .complete else { return }
        log.info("=== GUIDED DEMO START ===", category: .system)
        log.info("Target: Bovine Trypsin (3PTB) — serine protease, ~1,600 atoms", category: .system)
        log.info("Ligand: Nafamostat from SMILES — serine protease inhibitor", category: .system)

        demoTask?.cancel()
        demoTask = Task { [weak self] in
            guard let self else { return }
            defer { self.demoTask = nil }
            do {
                try Task.checkCancellation()
                try await self.demoPhase1_FetchProtein()
                try Task.checkCancellation()
                try await self.demoPhase2_VisualExploration()
                try Task.checkCancellation()
                try await self.demoPhase3_PocketDetection()
                try Task.checkCancellation()
                try await self.demoPhase4_BuildLigand()
                try Task.checkCancellation()
                try await self.demoPhase5_Docking()
                try Task.checkCancellation()
                try await self.demoPhase6_Results()
            } catch is CancellationError {
                self.log.info("Demo cancelled", category: .system)
                self.demoStep = .idle
                self.demoNarration = ""
            } catch {
                self.log.error("Demo failed: \(error.localizedDescription)", category: .system)
                self.demoStep = .idle
                self.demoNarration = ""
            }
        }
    }

    func cancelDemo() {
        demoTask?.cancel()
        demoTask = nil
        if docking.isDocking { stopDocking() }
        demoStep = .idle
        demoNarration = ""
    }

    // MARK: - Phase 1: Fetch Protein

    private func demoPhase1_FetchProtein() async throws {
        setDemoStep(.fetching,
            narration: "Fetching Bovine Trypsin (PDB: 3PTB, ~1,600 atoms) from RCSB.")

        let content = try await PDBService.shared.fetchPDBFile(id: Self.demoPDBID)
        molecules.rawPDBContent = content

        setDemoStep(.parsing,
            narration: "Parsing crystal structure and computing GPU EEM partial charges.")

        let result = await Task.detached { PDBParser.parse(content) }.value

        if let protData = result.protein {
            let mol = Molecule(name: protData.name, atoms: protData.atoms,
                               bonds: protData.bonds, title: protData.title)
            mol.secondaryStructureAssignments = protData.ssRanges.map {
                (start: $0.start, end: $0.end, type: $0.type, chain: $0.chain)
            }
            replaceReceptor(mol, rawPDB: content)
        }
        guard molecules.protein != nil else { throw DemoError.missingProtein }

        // Discard any co-crystallized ligand — we build Nafamostat from SMILES later
        molecules.ligand = nil

        molecules.preparationReport = ProteinPreparation.analyze(
            atoms: result.protein?.atoms ?? [],
            bonds: result.protein?.bonds ?? [],
            waterCount: result.waterCount
        )
        workspace.hiddenChainIDs.removeAll()

        // Compute EEM partial charges so the Drusina electrostatic grid and ESP
        // surface are functional. EEM is fast (GPU-accelerated) and doesn't require
        // full protein preparation (protonation, H-bond network, etc.)
        if let prot = molecules.protein {
            let calculator = EEMChargeCalculator(device: renderer?.device)
            if let charges = try? await calculator.computeCharges(
                atoms: prot.atoms, bonds: prot.bonds, totalCharge: prot.atoms.reduce(0) { $0 + $1.formalCharge }
            ) {
                var updatedAtoms = prot.atoms
                for i in 0..<min(charges.count, updatedAtoms.count) {
                    updatedAtoms[i].charge = charges[i]
                }
                let charged = Molecule(name: prot.name, atoms: updatedAtoms,
                                       bonds: prot.bonds, title: prot.title)
                charged.secondaryStructureAssignments = prot.secondaryStructureAssignments
                molecules.protein = charged
                let nonZero = charges.filter { abs($0) > 0.001 }.count
                log.success("Demo: EEM charges — \(nonZero)/\(charges.count) non-zero", category: .prep)
            }
        }

        pushToRenderer()
        renderer?.fitToContent()

        log.success("Demo: Loaded 3PTB — \(molecules.protein!.atomCount) atoms", category: .pdb)
        try await Task.sleep(for: .seconds(1.5))
    }

    // MARK: - Phase 2: Visual Exploration

    private func demoPhase2_VisualExploration() async throws {
        setDemoStep(.overview,
            narration: "Trypsin in Ball & Stick — compact serine protease with a deep S1 binding pocket.")

        setSurfaceVisible(false)
        workspace.enableClipping = false
        setRenderMode(.ballAndStick)
        renderer?.fitToContent()
        try await Task.sleep(for: .seconds(2.0))

        setDemoStep(.ribbon,
            narration: "Ribbon view reveals two β-barrel domains framing the catalytic site.")

        setRenderMode(.ribbon)
        pushToRenderer()
        renderer?.fitToContent()
        try await Task.sleep(for: .seconds(2.0))

        // Translucent ESP Connolly surface (0.52 opacity) so internal pocket stays legible.
        workspace.surfaceType = .connolly
        workspace.surfaceColorMode = .esp
        workspace.surfaceOpacity = 0.52
        setSurfaceVisible(true)

        setDemoStep(.ribbon,
            narration: "Translucent ESP surface: red marks negative Asp189 at the S1 pocket floor.")

        try await Task.sleep(for: .seconds(2.8))
    }

    // MARK: - Phase 3: Pocket Detection (blind — before ligand is loaded)

    private func demoPhase3_PocketDetection() async throws {
        guard let prot = molecules.protein else {
            throw DemoError.missingProtein
        }

        // Fade surface to a subtle veil so the detected cavity & grid box stay clearly visible.
        workspace.surfaceOpacity = 0.22
        renderer?.surfaceOpacity = 0.22

        setDemoStep(.pocketScan,
            narration: "Blind ML + geometric pocket detection scanning surface cavities…")

        try await Task.sleep(for: .seconds(0.8))

        let geometricPockets = await BindingSiteDetector.detectPocketsForDisplay(protein: prot, excludedChainIDs: [])
        let mlPockets: [BindingPocket]

        if pocketDetectorML.isAvailable {
            mlPockets = await pocketDetectorML.detectPockets(protein: prot)
            if !mlPockets.isEmpty {
                log.info("Demo: ML pocket detection → \(mlPockets.count) pocket(s)", category: .dock)
            }
        } else {
            mlPockets = []
        }

        let candidates = PocketSelectionHeuristics.rankedHybridCandidates(
            mlPockets: mlPockets,
            geometricPockets: geometricPockets
        )
        let pockets = candidates.map(\.pocket)

        guard let bestCandidate = candidates.first else {
            throw DemoError.noPockets
        }
        let best = bestCandidate.pocket

        docking.detectedPockets = pockets
        docking.selectedPocket = best
        showGridBoxForPocket(best)

        setDemoStep(.pocketFound,
            narration: "Top pocket found: \(String(format: "%.0f", best.volume)) Å³, druggability \(String(format: "%.2f", best.druggability)) (S1 site).")

        log.success("Demo: Best pocket \(String(format: "%.0f", best.volume)) \u{00C5}\u{00B3}, druggability \(String(format: "%.2f", best.druggability))", category: .dock)

        try await Task.sleep(for: .seconds(2.2))

        // Hide surface before zooming into pocket so ligand & interactions are 100% unobstructed.
        setSurfaceVisible(false)
        workspace.sideChainDisplay = .interacting
        pushToRenderer()

        setDemoStep(.gridSetup,
            narration: "Green grid box defines the Metal GPU search space around the S1 pocket.")

        focusOnPocket(best)
        showGridBoxForPocket(best)
        try await Task.sleep(for: .seconds(1.8))
    }

    // MARK: - Phase 4: Build Nafamostat from SMILES (AFTER pocket detection)

    private func demoPhase4_BuildLigand() async throws {
        guard let pocket = docking.selectedPocket else {
            throw DemoError.noPockets
        }

        setDemoStep(.parsing,
            narration: "Building Nafamostat 3D structure & partial charges from SMILES…")

        let smiles = Self.demoLigandSMILES
        let name = Self.demoLigandName

        let (molData, _, _, error) = await Task.detached {
            RDKitBridge.prepareLigand(
                smiles: smiles,
                name: name,
                numConformers: 5,
                addHydrogens: true,
                minimize: true,
                computeCharges: true
            )
        }.value

        if let err = error {
            log.warn("Demo: RDKit note: \(err)", category: .molecule)
        }
        guard let data = molData else {
            throw DemoError.missingLigand
        }

        // Translate the ligand to the pocket center so it's visible near the binding site
        let pocketCenter = pocket.center
        let ligandPositions = data.atoms.map(\.position)
        let ligandCenter = ligandPositions.reduce(SIMD3<Float>.zero, +) / Float(max(ligandPositions.count, 1))
        let translation = pocketCenter - ligandCenter

        var translatedAtoms = data.atoms
        for i in translatedAtoms.indices {
            translatedAtoms[i].position += translation
        }

        let ligand = Molecule(name: data.name, atoms: translatedAtoms,
                              bonds: data.bonds, title: smiles, smiles: smiles)
        setLigandForDocking(ligand)

        let entry = LigandEntry(
            name: name,
            smiles: smiles,
            atoms: translatedAtoms,
            bonds: data.bonds,
            isPrepared: true,
            conformerCount: 1
        )
        ligandDB.add(entry)

        workspace.colorScheme = .ligandFocus
        pushToRenderer()

        // Keep camera on the pocket (don't fitToContent which would zoom out)
        focusOnPocket(pocket)
        showGridBoxForPocket(pocket)

        let heavyCount = ligand.atoms.filter { $0.element != .H }.count
        log.success("Demo: Built \(name) from SMILES — \(heavyCount) heavy atoms, placed at pocket center", category: .molecule)
        try await Task.sleep(for: .seconds(1.8))
    }

    // MARK: - Phase 5: GPU Docking

    private func demoPhase5_Docking() async throws {
        guard let pocket = docking.selectedPocket,
              molecules.ligand != nil else {
            throw DemoError.missingLigand
        }

        showGridBoxForPocket(pocket)
        focusOnPocket(pocket)

        // Pure Metal GPU Vina path + GPU pharmacophore constraint on Asp189:
        // avoids CPU ring-fold / CPU strain bottlenecks and runs at full GPU speed.
        docking.scoringMethod = .vina
        docking.dockingConfig.searchMethod = .genetic
        docking.dockingConfig.placementMethod = .hybrid
        docking.dockingConfig.strainPenaltyEnabled = false
        docking.dockingConfig.complexRefinementEnabled = false
        docking.dockingConfig.pocketRefinement = .off
        docking.dockingConfig.gfn2Refinement.enabled = false
        docking.dockingConfig.ensemble.enabled = false
        docking.dockingConfig.waterDockingMode = .strip

        if let protein = molecules.protein,
           let asp189Idx = protein.residues.firstIndex(where: {
               $0.name == "ASP" && $0.sequenceNumber == 189
           }) {
            let constraint = PharmacophoreConstraintDef(
                targetScope: .residue,
                interactionType: .saltBridge,
                strength: .soft(kcalPerAngstromSq: 6.0),
                distanceThreshold: 4.0,
                sourceType: .receptor,
                residueIndex: asp189Idx,
                residueName: "ASP 189"
            )
            docking.pharmacophoreConstraints = [constraint]
            log.info("Demo: Added salt bridge constraint → ASP 189 (residue index \(asp189Idx))", category: .dock)
        }

        // Fast, GPU-native visual docking budget (~2–4s total on Apple Silicon Metal GPU)
        docking.dockingConfig.generationsPerRun = 150
        docking.dockingConfig.numRuns = 3
        docking.dockingConfig.populationSize = 200
        docking.dockingConfig.liveUpdateFrequency = 6   // smooth ~15-20 fps ghost pose without stalling GPU
        docking.dockingConfig.autoMode = false

        docking.dockingConfig.explorationPhaseRatio = 0.45
        docking.dockingConfig.explorationTranslationStep = 5.0
        docking.dockingConfig.explorationRotationStep = 0.9
        docking.dockingConfig.explorationMutationRate = 0.25
        docking.dockingConfig.translationStep = 2.0
        docking.dockingConfig.rotationStep = 0.3
        docking.dockingConfig.mutationRate = 0.10

        docking.dockingConfig.localSearchFrequency = 4
        docking.dockingConfig.localSearchSteps = 16
        docking.dockingConfig.explorationLocalSearchFrequency = 12
        docking.dockingConfig.mcTemperature = 1.4

        docking.dockingConfig.explicitRerankTopClusters = 6
        docking.dockingConfig.explicitRerankVariantsPerCluster = 2
        docking.dockingConfig.explicitRerankLocalSearchSteps = 15

        setDemoStep(.dockingStart,
            narration: "Launching Metal GPU docking (3 runs × 200 poses) into the S1 pocket…")

        log.info("Demo: GPU Docking config — Vina Metal, 3 runs × 150 gens, pop=200, liveFreq=6", category: .dock)

        try await Task.sleep(for: .seconds(0.8))

        runDocking()

        try await Task.sleep(for: .seconds(0.6))

        setDemoStep(.dockingRun,
            narration: "Evaluating thousands of poses in parallel on Metal GPU…")

        while docking.isDocking {
            try await Task.sleep(for: .milliseconds(150))

            let gen = docking.dockingGeneration
            let total = docking.dockingTotalGenerations
            let energy = docking.dockingBestEnergy

            if total > 0 && gen > total / 2 {
                let eStr = energy < .infinity ? String(format: "%.1f", energy) : "---"
                setDemoStep(.dockingConverge,
                    narration: "Converging in the S1 pocket — best score \(eStr) kcal/mol.")
            }
        }

        try await Task.sleep(for: .seconds(0.6))

        setDemoStep(.scoring,
            narration: "Docked in \(String(format: "%.1f", docking.dockingDuration))s — \(docking.dockingResults.count) ranked poses clustered by binding mode.")

        try await Task.sleep(for: .seconds(2.0))
    }

    // MARK: - Phase 6: Results & Interactions

    private func demoPhase6_Results() async throws {
        guard !docking.dockingResults.isEmpty else {
            demoStep = .complete
            demoNarration = "Docking produced no results."
            return
        }

        let best = docking.dockingResults[0]
        let totalPoses = docking.dockingResults.count
        let clusterCount = Set(docking.dockingResults.map(\.clusterID)).subtracting([-1]).count

        showDockingPose(at: 0)

        // Ensure unobstructed pocket view (Ribbon + pocket sidechains + Ligand Focus, no opaque surface)
        setSurfaceVisible(false)
        workspace.sideChainDisplay = .interacting
        workspace.colorScheme = .ligandFocus
        pushToRenderer()
        fitToLigand()

        setDemoStep(.bestPose,
            narration: "Best pose: \(String(format: "%.1f", best.energy)) kcal/mol (#1 of \(totalPoses) poses, \(clusterCount) clusters).")

        try await Task.sleep(for: .seconds(2.6))

        let hbonds = docking.currentInteractions.filter { $0.type == .hbond }.count
        let hydro = docking.currentInteractions.filter { $0.type == .hydrophobic }.count
        let salt = docking.currentInteractions.filter { $0.type == .saltBridge }.count
        let total = docking.currentInteractions.count

        setDemoStep(.interactions,
            narration: "\(total) contacts: \(hbonds) H-bonds, \(salt) salt bridges (Asp189), \(hydro) hydrophobic.")

        log.success("Demo: Best \(String(format: "%.1f", best.energy)) kcal/mol — \(hbonds) H-bonds, \(salt) salt bridges, \(hydro) hydrophobic", category: .dock)

        // Open the 2D interaction diagram modal for the best pose
        docking.showInteractionDiagram = true

        try await Task.sleep(for: .seconds(4.0))

        // Close diagram before completing
        docking.showInteractionDiagram = false

        try await Task.sleep(for: .seconds(0.5))

        demoStep = .complete
        demoNarration = "Complete — drug built from SMILES, pocket found blindly, pose docked on Metal GPU."

        log.info("=== GUIDED DEMO COMPLETE ===", category: .system)
    }

    // MARK: - Helpers

    private func setDemoStep(_ step: DemoStep, narration: String) {
        demoStep = step
        demoNarration = narration
    }

    private enum DemoError: LocalizedError {
        case missingProtein
        case missingLigand
        case noPockets

        var errorDescription: String? {
            switch self {
            case .missingProtein: "No protein loaded"
            case .missingLigand: "Ligand generation from SMILES failed"
            case .noPockets: "No binding pockets detected"
            }
        }
    }
}
