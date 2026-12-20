// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Lead Optimization (Analog Generation, Mini-Docking, Comparison)

extension AppViewModel {

    // MARK: - Reference Selection

    /// The Results UI compares analogs to the top-ranked pose of the parent,
    /// even when the user has been inspecting another pose. Explicit console
    /// requests for a particular reference pose still use that pose.
    func optimizeBestPose() {
        guard let ligand = docking.originalDockingLigand ?? molecules.ligand,
              let best = docking.dockingResults.first,
              selectReferenceForOptimization(result: best, ligand: ligand) else { return }
        leadOpt.referenceIsTopPose = true
        if docking.activePoseIndex != 0 { showDockingPose(at: 0) }
    }

    private func beginLeadReference(preserveHistory: Bool = false) -> Bool {
        guard !leadOpt.isGenerating, !leadOpt.isDocking else {
            workspace.statusMessage = "Finish or stop the current Lead Opt run before changing reference"
            return false
        }
        leadOpt.analogs = []
        leadOpt.selectedAnalogIndex = nil
        leadOpt.selectedAnalogIDs = []
        leadOpt.activeAnalogPoseIndex = 0
        leadOpt.isPreviewingAnalogSolo = false
        leadOpt.showComparison = false
        leadOpt.requestAnalogSelection = false
        leadOpt.referenceIsTopPose = false
        leadOpt.referenceProteinID = molecules.protein?.id
        leadOpt.referenceScoringProteinID = docking.dockingEngine?.proteinStructure?.id
        leadOpt.referencePocket = docking.selectedPocket
        leadOpt.exitVectors = []
        leadOpt.selectedExitVectorAtoms = []
        leadOpt.showExitVectorsIn3D = false
        if !preserveHistory {
            leadOpt.optimizationRound = 1
            leadOpt.optimizationHistory = []
        }
        renderer?.clearGhostPose()
        renderer?.clearExitVectorIndicators()
        return true
    }

    /// Set a ligand (and optionally one of its docked poses) as the reference for lead
    /// optimization. Called from the Results tab "Optimize" button and by the console's
    /// `leadopt reference`; without a pose the reference has no score to compare analogs with.
    /// Returns whether the reference was set; on failure the reason is logged and shown.
    @discardableResult
    func selectReferenceForOptimization(result: DockingResult?, ligand: Molecule) -> Bool {
        guard let smiles = Self.referenceSMILES(for: ligand),
              let descriptors = RDKitBridge.computeDescriptors(smiles: smiles) else {
            let msg = Self.referenceFailureMessage(for: ligand.name)
            log.error(msg, category: .molecule)
            workspace.statusMessage = msg
            return false
        }
        guard beginLeadReference() else { return false }
        leadOpt.referenceResult = result
        leadOpt.referenceMolecule = ligand
        leadOpt.referenceName = ligand.name
        leadOpt.referenceSMILES = smiles
        leadOpt.referenceDescriptors = descriptors
        leadOpt.scoringMethod = result == nil ? docking.scoringMethod : docking.resultScoringMethod
        if result != nil { leadOpt.referencePocket = docking.resultPocket }
        refreshLeadOptExitVectors()
        workspace.requestedTab = .leadOptimization
        workspace.requestedTabToken &+= 1
        workspace.statusMessage = "Reference set: \(ligand.name) — opened Lead Opt"
        log.info("Reference for lead optimization: \(ligand.name) (\(smiles))", category: .molecule)
        return true
    }

    /// Why `selectReferenceForOptimization` refused a ligand, with what the user can do about it.
    static func referenceFailureMessage(for name: String) -> String {
        "Cannot optimize \(name): RDKit could not build a valid molecule from its structure "
            + "(usually an aromatic ring that cannot be kekulized because hydrogens or bond orders are missing, "
            + "even after trying to add a missing aromatic N–H) — load the ligand from SMILES or from a "
            + "MOL2/SDF file with explicit hydrogens and Kekulé bond orders"
    }

    /// SMILES of a docked ligand, in order of preference:
    /// 1. the SMILES recorded with the ligand (SMILES input, ligand database, SDF property);
    /// 2. the heavy-atom graph, which RDKit turns into canonical SMILES with implicit hydrogens.
    ///    Explicit H atoms are dropped — left in, they would surface as "[H]" atoms that break
    ///    substituent edits;
    /// 3. when (2) cannot be kekulized, the graph again with aromatic N–H restored: first the
    ///    explicit hydrogens the structure carries on aromatic nitrogens, then one synthetic H on
    ///    each pyrrole-type nitrogen candidate in turn. Crystal ligands (e.g. PDBbind 6o0m, an
    ///    azaindole) often lack that H, and without it RDKit cannot place the ring's double bonds.
    private static func referenceSMILES(for ligand: Molecule) -> String? {
        if let recorded = ligand.smiles?.trimmingCharacters(in: .whitespacesAndNewlines),
           !recorded.isEmpty, RDKitBridge.computeDescriptors(smiles: recorded) != nil {
            return recorded
        }
        var heavyIndex: [Int: Int] = [:]
        var heavyAtoms: [Atom] = []
        for (i, atom) in ligand.atoms.enumerated() where atom.element != .H {
            heavyIndex[i] = heavyAtoms.count
            heavyAtoms.append(atom)
        }
        let heavyBonds: [Bond] = ligand.bonds.compactMap { bond in
            guard let a = heavyIndex[bond.atomIndex1], let b = heavyIndex[bond.atomIndex2] else { return nil }
            return Bond(id: bond.id, atomIndex1: a, atomIndex2: b, order: bond.order)
        }
        if let smiles = RDKitBridge.atomsBondsToSMILES(atoms: heavyAtoms, bonds: heavyBonds),
           RDKitBridge.computeDescriptors(smiles: smiles) != nil {
            return smiles
        }
        return aromaticNHRepairedSMILES(ligand: ligand, heavyIndex: heavyIndex, heavyAtoms: heavyAtoms, heavyBonds: heavyBonds)
    }

    /// Step 3 of `referenceSMILES`: valid SMILES of the heavy-atom graph with hydrogens put back
    /// on aromatic nitrogens, or nil when no such repair makes the molecule kekulizable.
    private static func aromaticNHRepairedSMILES(
        ligand: Molecule, heavyIndex: [Int: Int], heavyAtoms: [Atom], heavyBonds: [Bond]
    ) -> String? {
        var heavyNeighbors = Array(repeating: [Int](), count: heavyAtoms.count)
        var aromaticDegree = Array(repeating: 0, count: heavyAtoms.count)
        for bond in heavyBonds {
            heavyNeighbors[bond.atomIndex1].append(bond.atomIndex2)
            heavyNeighbors[bond.atomIndex2].append(bond.atomIndex1)
            if bond.order == .aromatic {
                aromaticDegree[bond.atomIndex1] += 1
                aromaticDegree[bond.atomIndex2] += 1
            }
        }
        var carriesHydrogen = Set<Int>()
        for bond in ligand.bonds {
            let pair = [bond.atomIndex1, bond.atomIndex2]
            guard pair.allSatisfy(ligand.atoms.indices.contains) else { continue }
            if ligand.atoms[pair[0]].element == .H, let heavy = heavyIndex[pair[1]] { carriesHydrogen.insert(heavy) }
            if ligand.atoms[pair[1]].element == .H, let heavy = heavyIndex[pair[0]] { carriesHydrogen.insert(heavy) }
        }
        let aromaticNitrogens = heavyAtoms.indices.filter {
            heavyAtoms[$0].element == .N && heavyAtoms[$0].formalCharge == 0
                && heavyNeighbors[$0].count == 2 && aromaticDegree[$0] == 2
        }
        let kept = aromaticNitrogens.filter(carriesHydrogen.contains)
        // Pyrrole-type N–H sits in five-membered rings; trying those first picks the usual
        // tautomer (1H-azaindole, not 7H) when several placements would kekulize.
        let candidates = aromaticNitrogens.filter { !carriesHydrogen.contains($0) }
            .map { (atom: $0, ring: smallestRingSize(through: $0, neighbors: heavyNeighbors)) }
            .sorted { ($0.ring == 5 ? 0 : 1, $0.ring) < ($1.ring == 5 ? 0 : 1, $1.ring) }
            .map(\.atom)

        /// SMILES with one explicit H on each nitrogen in `nitrogens`, folded to `[nH]`.
        func smiles(protonating nitrogens: [Int]) -> String? {
            var atoms = heavyAtoms
            var bonds = heavyBonds
            for n in nitrogens {
                let neighborCenter = heavyNeighbors[n].reduce(SIMD3<Float>.zero) { $0 + heavyAtoms[$1].position }
                    / Float(heavyNeighbors[n].count)
                let outward = simd_normalize(heavyAtoms[n].position - neighborCenter)
                atoms.append(Atom(id: atoms.count, element: .H, position: heavyAtoms[n].position + 1.01 * outward,
                                  name: "H", residueName: heavyAtoms[n].residueName, residueSeq: heavyAtoms[n].residueSeq,
                                  chainID: heavyAtoms[n].chainID))
                bonds.append(Bond(id: bonds.count, atomIndex1: n, atomIndex2: atoms.count - 1, order: .single))
            }
            guard let raw = RDKitBridge.atomsBondsToSMILES(atoms: atoms, bonds: bonds),
                  let folded = SMILESAtomGraph(raw)?.foldingAromaticNH(),
                  RDKitBridge.computeDescriptors(smiles: folded) != nil else { return nil }
            return folded
        }

        if !kept.isEmpty, let repaired = smiles(protonating: kept) { return repaired }
        for candidate in candidates {
            if let repaired = smiles(protonating: kept + [candidate]) {
                let atomName = heavyAtoms[candidate].name.trimmingCharacters(in: .whitespaces)
                ActivityLog.shared.warn(
                    "\(ligand.name): aromatic ring could not be kekulized — added the missing H on aromatic N "
                        + (atomName.isEmpty ? "#\(candidate + 1)" : atomName),
                    category: .molecule
                )
                return repaired
            }
        }
        return nil
    }

    /// Atoms in the smallest ring through `atom` (which has two neighbours), or `Int.max` when
    /// it is in no ring: the shortest path between its neighbours that avoids it, plus `atom`.
    private static func smallestRingSize(through atom: Int, neighbors: [[Int]]) -> Int {
        guard neighbors[atom].count == 2 else { return .max }
        let (start, goal) = (neighbors[atom][0], neighbors[atom][1])
        var distance = [start: 0]
        var queue = [start]
        var head = 0
        while head < queue.count {
            let current = queue[head]
            head += 1
            if current == goal { return distance[current, default: 0] + 2 }
            for next in neighbors[current] where next != atom && distance[next] == nil {
                distance[next] = distance[current, default: 0] + 1
                queue.append(next)
            }
        }
        return .max
    }

    /// Set a screening hit as the reference.
    func selectReferenceFromHit(_ hit: VirtualScreeningPipeline.ScreeningHit) {
        guard beginLeadReference() else { return }
        leadOpt.referenceSMILES = hit.smiles
        leadOpt.referenceName = hit.name
        leadOpt.referenceDescriptors = hit.descriptors
        // The screening pipeline scores with Vina regardless of the docking picker.
        leadOpt.scoringMethod = .vina
        leadOpt.referenceMolecule = nil
        leadOpt.referenceResult = nil
        if !hit.bestPoseAtoms.isEmpty {
            // Build a minimal DockingResult for the reference pose
            let refResult = DockingResult(
                id: 0,
                pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), torsions: []),
                energy: hit.bestEnergy, stericEnergy: 0, hydrophobicEnergy: 0,
                hbondEnergy: 0, torsionPenalty: 0, generation: 0,
                transformedAtomPositions: hit.bestPoseAtoms
            )
            leadOpt.referenceResult = refResult
        }
        workspace.requestedTab = .leadOptimization
        workspace.requestedTabToken &+= 1
        workspace.statusMessage = "Reference set: \(hit.name) — opened Lead Opt"
        log.info("Reference for lead optimization: \(hit.name) (from screening)", category: .molecule)
    }

    /// Compute 3D exit vectors (clearance, local subpocket polarity, nearby protein BUPA) on the
    /// current docked reference pose (1B). Safe to call anytime the reference or receptor changes.
    func refreshLeadOptExitVectors() {
        guard leadOpt.hasReference,
              let graph = SMILESAtomGraph(leadOpt.referenceSMILES),
              let protein = molecules.protein,
              let refResult = leadOpt.referenceResult,
              let refMol = leadOpt.referenceMolecule else {
            leadOpt.exitVectors = []
            return
        }
        let heavyAtoms = refMol.atoms.filter { $0.element != .H }
        let heavyBonds = buildHeavyBonds(from: refMol)
        let positions = refResult.transformedAtomPositions
        guard positions.count == heavyAtoms.count else {
            leadOpt.exitVectors = []
            return
        }
        let bupaReport = PoseEnergyBreakdownAnalyzer.analyze(
            proteinAtoms: protein.atoms,
            proteinResidues: protein.residues,
            ligandHeavyAtoms: heavyAtoms,
            ligandHeavyPositions: positions,
            ligandBonds: heavyBonds,
            poseLabel: leadOpt.referenceName
        )
        leadOpt.exitVectors = ExitVectorAnalyzer.analyze(
            graph: graph,
            ligandHeavyAtoms: heavyAtoms,
            ligandHeavyPositions: positions,
            ligandBonds: heavyBonds,
            proteinAtoms: protein.atoms,
            proteinBUPAs: bupaReport.bupas
        )
        syncExitVectorIndicatorsIn3D()
    }

    /// Push or clear 3D exit-vector arrows in the Metal viewport.
    func syncExitVectorIndicatorsIn3D() {
        if leadOpt.showExitVectorsIn3D, !leadOpt.exitVectors.isEmpty {
            renderer?.updateExitVectorIndicators(leadOpt.exitVectors, selectedAtoms: leadOpt.selectedExitVectorAtoms)
        } else {
            renderer?.clearExitVectorIndicators()
        }
    }

    /// Target a clicked ligand atom from the 2D interaction diagram for Lead Optimization (1B).
    func targetExitVectorFromDiagram(ligandHeavyIndex: Int, poseIndex: Int) {
        let poseID = docking.dockingResults.indices.contains(poseIndex) ? docking.dockingResults[poseIndex].id : nil
        if !leadOpt.hasReference || leadOpt.referenceResult?.id != poseID {
            if let ligand = docking.originalDockingLigand ?? molecules.ligand,
               docking.dockingResults.indices.contains(poseIndex) {
                _ = selectReferenceForOptimization(result: docking.dockingResults[poseIndex], ligand: ligand)
            }
        }
        if leadOpt.exitVectors.isEmpty { refreshLeadOptExitVectors() }
        if let site = leadOpt.exitVectors.first(where: { $0.ligandHeavyIndex == ligandHeavyIndex }) {
            leadOpt.selectedExitVectorAtoms.insert(site.id)
            leadOpt.pocketGuidedEdits = true
            leadOpt.showExitVectorsIn3D = true
            syncExitVectorIndicatorsIn3D()
            workspace.requestedTab = .leadOptimization
            workspace.requestedTabToken &+= 1
            workspace.statusMessage = String(format: "Targeted exit vector %@ (%.1f Å, %@) in Lead Opt",
                                             site.atomLabel, site.clearanceAngstrom, site.polarityLabel)
        } else {
            workspace.statusMessage = "Atom #\(ligandHeavyIndex + 1) has no replaceable C–H / N–H exit vector"
        }
    }

    // MARK: - Analog Generation

    /// Generate property-directed analogs with similarity, scaffold and ADMET filtering.
    /// Returns nil when generation cannot start; otherwise `leadOpt.generationTask`.
    @discardableResult
    func generateOptimizedAnalogs() -> Task<Void, Never>? {
        guard leadOpt.hasReference, !leadOpt.isGenerating, !leadOpt.isDocking else { return nil }
        let name = leadOpt.referenceName
        guard let graph = SMILESAtomGraph(leadOpt.referenceSMILES) else {
            let msg = "Cannot generate analogs: the reference SMILES of \(name) could not be tokenized"
            log.error(msg, category: .molecule)
            workspace.statusMessage = msg
            return nil
        }
        guard !leadOpt.editFamilies.isEmpty else {
            let msg = "Cannot generate analogs: turn on at least one type of edit"
            log.warn(msg, category: .molecule)
            workspace.statusMessage = msg
            return nil
        }

        leadOpt.isGenerating = true
        leadOpt.generationProgress = 0
        leadOpt.analogs = []
        leadOpt.selectedAnalogIndex = nil
        leadOpt.selectedAnalogIDs = []
        leadOpt.activeAnalogPoseIndex = 0

        if leadOpt.exitVectors.isEmpty && leadOpt.referenceResult != nil {
            refreshLeadOptExitVectors()
        }
        let guidance: ExitVectorGuidance?
        if leadOpt.pocketGuidedEdits || !leadOpt.selectedExitVectorAtoms.isEmpty {
            guidance = ExitVectorGuidance(
                sites: leadOpt.exitVectors,
                minClearance: leadOpt.minVectorClearance,
                targetAtomIndices: leadOpt.selectedExitVectorAtoms
            )
        } else {
            guidance = nil
        }

        let request = AnalogEditRequest(
            reference: graph, count: leadOpt.analogCount, minSimilarity: leadOpt.similarityThreshold,
            keepScaffold: leadOpt.keepScaffold, families: leadOpt.editFamilies,
            allowedGroupIDs: leadOpt.allowedGroupIDs, deniedGroupIDs: leadOpt.deniedGroupIDs,
            direction: leadOpt.propertyDirection,
            exitVectorGuidance: guidance,
            referenceHeavyPositions: leadOpt.referenceResult?.transformedAtomPositions
        )
        let refDesc = leadOpt.referenceDescriptors
        let filterConfig = (
            lipinski: leadOpt.filterLipinski, veber: leadOpt.filterVeber,
            herg: leadOpt.filterHERG, cyp: leadOpt.filterCYP,
            bbb: leadOpt.filterBBB,
            maxLogP: leadOpt.maxLogP,
            maxMW: leadOpt.maxMW,
            maxTPSA: leadOpt.maxTPSA,
            maxRotBonds: leadOpt.maxRotBonds,
            minLogS: leadOpt.minSolubilityLogS,
            predictADMET: leadOpt.predictADMETOnGeneration,
            pains: leadOpt.filterPAINS, brenk: leadOpt.filterBrenk,
            minQED: leadOpt.minQED, maxSA: leadOpt.maxSAScore, minFsp3: leadOpt.minFsp3
        )

        log.info("Generating up to \(request.count) optimized analogs of \(name)...", category: .molecule)
        workspace.statusMessage = "Generating analogs..."

        leadOpt.generationTask = Task {
            defer {
                self.leadOpt.isGenerating = false
                self.leadOpt.generationProgress = 1.0
            }

            // Edits and RDKit validation run off the main actor: the first half of the progress bar.
            let outcome = await AnalogEditEngine.generate(request) { self.leadOpt.generationProgress = $0 * 0.5 }
            let generated: [LeadOptAnalog] = outcome.analogs.map { candidate in
                var analog = LeadOptAnalog(id: UUID(), name: "\(name)_\(candidate.label)", smiles: candidate.smiles)
                analog.descriptors = candidate.descriptors
                analog.editFamily = candidate.family
                analog.tanimotoSimilarity = candidate.similarity
                self.computeDeltaProperties(for: &analog, reference: refDesc)
                return analog
            }

            let minSimilarityPercent = Int(request.minSimilarity * 100)
            if outcome.invalidCount + outcome.dissimilarCount + outcome.excludedCount > 0 {
                self.log.info(
                    "Analog generation skipped \(outcome.invalidCount) chemically invalid, \(outcome.dissimilarCount) below-similarity (< \(minSimilarityPercent)% Tanimoto) and \(outcome.excludedCount) excluded-group candidates",
                    category: .molecule
                )
            }

            // ADMET filtering (remaining 50% of progress)
            var passed: [LeadOptAnalog] = []
            for (i, var analog) in generated.enumerated() {
                if Task.isCancelled { break }

                // Descriptor-based pre-filter
                if let desc = analog.descriptors {
                    if filterConfig.lipinski && !desc.lipinski {
                        analog.status = .filtered; analog.filterReason = "Lipinski Ro5"; passed.append(analog); continue
                    }
                    if filterConfig.veber && !desc.veber {
                        analog.status = .filtered; analog.filterReason = "Veber"; passed.append(analog); continue
                    }
                    if desc.logP > filterConfig.maxLogP {
                        analog.status = .filtered; analog.filterReason = String(format: "LogP > %.1f", filterConfig.maxLogP); passed.append(analog); continue
                    }
                    if filterConfig.maxMW < 999 && desc.molecularWeight > filterConfig.maxMW {
                        analog.status = .filtered; analog.filterReason = String(format: "MW > %.0f", filterConfig.maxMW); passed.append(analog); continue
                    }
                    if filterConfig.maxTPSA < 249 && desc.tpsa > filterConfig.maxTPSA {
                        analog.status = .filtered; analog.filterReason = String(format: "TPSA > %.0f", filterConfig.maxTPSA); passed.append(analog); continue
                    }
                    if filterConfig.maxRotBonds < 20 && desc.rotatableBonds > filterConfig.maxRotBonds {
                        analog.status = .filtered; analog.filterReason = "RotB > \(filterConfig.maxRotBonds)"; passed.append(analog); continue
                    }
                    if filterConfig.minFsp3 > 0 && desc.fractionCSP3 < filterConfig.minFsp3 {
                        analog.status = .filtered; analog.filterReason = String(format: "Fsp³ < %.2f", filterConfig.minFsp3); passed.append(analog); continue
                    }
                }

                // Med-chem profile (PAINS, Brenk, QED, SA Score)
                let analogSMILES = analog.smiles
                let medChem = await Task.detached(priority: .userInitiated) {
                    RDKitBridge.computeMedChemProfile(smiles: analogSMILES)
                }.value
                analog.medChem = medChem
                if let mc = medChem {
                    if filterConfig.pains && mc.painsCount > 0 {
                        analog.status = .filtered; analog.filterReason = "PAINS alert"; passed.append(analog); continue
                    }
                    if filterConfig.brenk && mc.brenkCount > 0 {
                        analog.status = .filtered; analog.filterReason = "Brenk alert"; passed.append(analog); continue
                    }
                    if filterConfig.minQED > 0 && mc.qed < filterConfig.minQED {
                        analog.status = .filtered; analog.filterReason = String(format: "QED < %.2f", filterConfig.minQED); passed.append(analog); continue
                    }
                    if filterConfig.maxSA < 10.0 && mc.saScore > filterConfig.maxSA {
                        analog.status = .filtered; analog.filterReason = String(format: "SA > %.1f", filterConfig.maxSA); passed.append(analog); continue
                    }
                }

                // ML ADMET prediction
                let needsADMET = filterConfig.herg || filterConfig.cyp || filterConfig.bbb
                    || filterConfig.minLogS > -9.9 || filterConfig.predictADMET
                if needsADMET {
                    let admet = await self.admetPredictor.predict(smiles: analog.smiles)
                    analog.admet = admet
                    if filterConfig.herg, let herg = admet.hergLiability, herg > 0.5 {
                        analog.status = .filtered; analog.filterReason = "hERG risk"; passed.append(analog); continue
                    }
                    if filterConfig.cyp {
                        if let cyp2d6 = admet.cyp2d6Inhibition, cyp2d6 > 0.5 {
                            analog.status = .filtered; analog.filterReason = "CYP2D6"; passed.append(analog); continue
                        }
                        if let cyp3a4 = admet.cyp3a4Inhibition, cyp3a4 > 0.5 {
                            analog.status = .filtered; analog.filterReason = "CYP3A4"; passed.append(analog); continue
                        }
                    }
                    if filterConfig.bbb, let bbb = admet.bbbPermeability, bbb < 0.5 {
                        analog.status = .filtered; analog.filterReason = "Low BBB"; passed.append(analog); continue
                    }
                    if filterConfig.minLogS > -9.9, let sol = admet.aqueousSolubility, sol < filterConfig.minLogS {
                        analog.status = .filtered; analog.filterReason = String(format: "LogS < %.1f", filterConfig.minLogS); passed.append(analog); continue
                    }
                }

                passed.append(analog)
                self.leadOpt.generationProgress = 0.5 + Float(i + 1) / Float(max(generated.count, 1)) * 0.5
            }

            guard !Task.isCancelled else { return }
            self.leadOpt.analogs = passed

            let activeCount = passed.filter { $0.status == .generated }.count
            let filteredCount = passed.filter { $0.status == .filtered }.count
            let totalGenerated = generated.count

            if totalGenerated == 0 {
                let reason = outcome.candidateCount == 0
                    ? "no edit site matched\(request.keepScaffold ? " — Keep scaffold is on, so ring edits are skipped" : "")"
                    : "\(outcome.invalidCount) invalid, \(outcome.dissimilarCount) below the \(minSimilarityPercent)% similarity threshold, \(outcome.excludedCount) containing an excluded group"
                self.log.warn("Could not generate any analogs from \(name): \(reason)", category: .molecule)
                self.workspace.statusMessage = "No analogs could be generated: \(reason)"
            } else if activeCount > 0 {
                self.log.success("Generated \(activeCount) analogs (\(filteredCount) filtered, \(totalGenerated) total candidates)", category: .molecule)
                // Generated analogs go straight into the Ligand Database (duplicates skipped).
                let added = self.addAnalogsToLigandDatabase()
                self.workspace.statusMessage = "\(activeCount) analogs ready · \(added) added to Ligand Database"
            } else {
                self.log.warn("\(totalGenerated) analogs generated but all \(filteredCount) filtered out — try loosening ADMET filters", category: .molecule)
                self.workspace.statusMessage = "All \(totalGenerated) analogs filtered — loosen filters"
            }
        }
        return leadOpt.generationTask
    }

    private func computeDeltaProperties(for analog: inout LeadOptAnalog, reference: LigandDescriptors?) {
        // Descriptors may already be set during generation (with RDKit validation).
        // Only compute if missing.
        if analog.descriptors == nil {
            analog.descriptors = RDKitBridge.computeDescriptors(smiles: analog.smiles)
        }
        guard let desc = analog.descriptors, let ref = reference else { return }
        analog.deltaMW = desc.molecularWeight - ref.molecularWeight
        analog.deltaLogP = desc.logP - ref.logP
        analog.deltaTPSA = desc.tpsa - ref.tpsa
        analog.deltaRotBonds = desc.rotatableBonds - ref.rotatableBonds
    }

    // MARK: - Add to Ligand Database

    /// Copy generated/passing analogs into the main ligand database so they can
    /// be docked using the standard Docking tab pipeline (with full UI feedback,
    /// per-ligand progress, ensemble preparation, etc.). Returns the count added.
    @discardableResult
    func addAnalogsToLigandDatabase(includeFiltered: Bool = false) -> Int {
        let candidates = leadOpt.analogs.filter { analog in
            switch analog.status {
            case .generated, .prepared, .docked: return true
            case .filtered: return includeFiltered
            case .failed: return false
            }
        }
        guard !candidates.isEmpty else {
            workspace.statusMessage = "No analogs to add"
            return 0
        }

        var existingSMILES = Set(ligandDB.entries.map(\.smiles))
        var additions: [LigandEntry] = []
        for analog in candidates where existingSMILES.insert(analog.smiles).inserted {
            var entry = LigandEntry(name: analog.name, smiles: analog.smiles)
            entry.descriptors = analog.descriptors
            additions.append(entry)
        }
        if !additions.isEmpty { ligandDB.entries.append(contentsOf: additions) }
        let added = additions.count
        let skipped = candidates.count - added
        if added > 0 {
            log.success("Added \(added) analog(s) to Ligand Database\(skipped > 0 ? " (\(skipped) duplicates skipped)" : "")", category: .molecule)
            workspace.statusMessage = "Added \(added) analog(s) to Ligand Database"
        } else {
            workspace.statusMessage = "All analogs already in Ligand Database"
        }
        return added
    }

    /// Send all generated analogs to the Docking tab as queued ligand-DB entries
    /// and switch the user there so they can launch a batch run.
    func sendAnalogsToDocking() {
        let added = addAnalogsToLigandDatabase()
        guard added > 0 || !leadOpt.analogs.isEmpty else { return }
        workspace.requestedTab = .dock
        workspace.requestedTabToken &+= 1
    }

    // MARK: - Mini-Docking

    /// Lowest-MMFF-energy conformer whose heavy atoms do not interpenetrate.
    /// MMFF can "converge" charged molecules into collapsed geometries (non-bonded heavy
    /// atoms < 1 Å apart) that still rank lowest in energy. The docking engine takes its
    /// intramolecular reference from the input conformer, so docking such a conformer
    /// credits the strain it releases to binding (a −55.9 kcal/mol "Vina" score).
    nonisolated private static func dockableConformer(smiles: String, name: String) -> MoleculeData? {
        let minNonBondedHeavyDistance: Float = 2.0 // 1-3 heavy-atom distances are ≥ 2.2 Å
        return RDKitBridge.generateConformers(smiles: smiles, name: name, count: 10, minimize: true)
            .map(\.molecule)
            .first { conformer in
                let heavy = conformer.atoms.indices.filter { conformer.atoms[$0].element != .H }
                let bonded = Set(conformer.bonds.map { [min($0.atomIndex1, $0.atomIndex2), max($0.atomIndex1, $0.atomIndex2)] })
                for (k, i) in heavy.enumerated() {
                    for j in heavy[(k + 1)...] where !bonded.contains([i, j]) {
                        if simd_distance(conformer.atoms[i].position, conformer.atoms[j].position) < minNonBondedHeavyDistance {
                            return false
                        }
                    }
                }
                return true
            }
    }

    /// Keep the reduced-budget runs on the same receptor as their reference.
    var analogDockingBlocker: String? {
        guard !leadOpt.isDocking, !leadOpt.isGenerating, !docking.engineBusy else {
            return "Wait for the current run to finish"
        }
        switch docking.screeningState {
        case .preparing, .docking, .reranking: return "Wait for screening to finish"
        default: break
        }
        guard let engine = docking.dockingEngine, leadOpt.referencePocket != nil,
              let protein = molecules.protein, protein.id == leadOpt.referenceProteinID,
              let scoring = engine.proteinStructure, scoring.id == leadOpt.referenceScoringProteinID else {
            return "Dock the reference ligand and select it again in Results to reuse its receptor and pocket"
        }
        if (leadOpt.scoringMethod == .drusML1 ||
            (leadOpt.scoringMethod == .vina && leadOpt.referenceResult?.siteRankDelta != nil)) &&
            docking.dockingConfig.explicitRerankTopClusters == 0 {
            return "Enable explicit rescoring in Docking to keep the reference pose order"
        }
        return engine.isRunning ? "Wait for the docking engine to finish" : nil
    }

    /// The console docks pending analogs by default. In the database, only the
    /// explicitly selected forms are run, including previously docked analogs.
    @discardableResult
    func dockAnalogs(selectedEntries: [LigandEntry]? = nil) -> Task<Void, Never>? {
        if let message = analogDockingBlocker {
            workspace.statusMessage = message
            log.warn(message, category: .dock)
            return nil
        }
        guard let engine = docking.dockingEngine, let pocket = leadOpt.referencePocket else { return nil }
        let selected = selectedEntries.map { Dictionary($0.map { ($0.smiles, $0) }, uniquingKeysWith: { first, _ in first }) }
        let activeAnalogs = leadOpt.analogs.filter { analog in
            guard let selected else { return analog.status == .generated }
            return analog.canRedock && selected[analog.smiles] != nil
        }
        guard !activeAnalogs.isEmpty else {
            workspace.statusMessage = "No generated analogs to dock"
            return nil
        }

        let scoringMethod = leadOpt.scoringMethod
        let analogConfig = leadOpt.redockingConfig(from: docking.dockingConfig)
        let coreMode = leadOpt.coreConstraintMode
        let coreK = leadOpt.coreTetherForceConstant
        let coreRadius = leadOpt.coreFlatBottomRadius
        let enumerateStates = leadOpt.enumerateStates
        let targetPH = Double(molecules.protonationPH)

        // Build a 3D reference template from the docked parent pose (used for core-constrained
        // mini-docking when `coreMode != .off`, and always for post-docking Core RMSD evaluation).
        let referenceTemplate: TemplateDockingConfig?
        if let refResult = leadOpt.referenceResult, let refParent = leadOpt.referenceMolecule,
           let (refAtoms, refBonds) = buildTransformedLigand(result: refResult, originalLigand: refParent) {
            referenceTemplate = TemplateDockingConfig(
                mode: coreMode == .off ? .tethered : coreMode,
                templateAtoms: refAtoms,
                templateBonds: refBonds,
                templateName: leadOpt.referenceName,
                smartsOverride: nil,
                tetherForceConstant: coreK,
                flatBottomRadius: coreRadius
            )
        } else {
            referenceTemplate = nil
        }

        let scoringProtein = engine.proteinStructure ?? molecules.protein
        let baseConstraints = docking.pharmacophoreConstraints.filter(\.isEnabled)
        let savedHardCoreAtoms = engine.activeTemplateHardCoreAtoms

        // The engine's live callbacks belong to the reference docking run: they draw poses with the
        // reference ligand's atoms and bonds, so an analog pose (different atoms) would be rendered
        // as a scrambled molecule. Detach them for the analog runs (as VirtualScreening does).
        let savedPoseUpdate = engine.onPoseUpdate
        let savedGenerationComplete = engine.onGenerationComplete
        engine.onPoseUpdate = nil
        engine.onGenerationComplete = nil

        leadOpt.isDocking = true
        leadOpt.dockingProgress = (0, activeAnalogs.count)
        let coreNote = (referenceTemplate != nil && coreMode != .off) ? ", core=\(coreMode.rawValue.lowercased())" : ""
        log.info(
            "Docking \(activeAnalogs.count) analogs (\(scoringMethod.rawValue)\(coreNote), pop=\(analogConfig.populationSize), gen=\(analogConfig.generationsPerRun))...",
            category: .dock
        )
        workspace.statusMessage = "Docking analogs..."

        leadOpt.dockingTask = Task {
            var completed = Set<UUID>()
            defer {
                engine.onPoseUpdate = savedPoseUpdate
                engine.onGenerationComplete = savedGenerationComplete
                engine.activeTemplateHardCoreAtoms = savedHardCoreAtoms
                if let sp = scoringProtein {
                    engine.prepareConstraintBuffers(baseConstraints, atoms: sp.atoms, residues: sp.residues)
                }
                self.leadOpt.isDocking = false
                self.workspace.statusMessage = Task.isCancelled ? "Analog docking cancelled"
                    : "Docked \(completed.count)/\(activeAnalogs.count) analogs"
            }

            for (ordinal, analog) in activeAnalogs.enumerated() {
                if Task.isCancelled || self.molecules.protein?.id != self.leadOpt.referenceProteinID { break }
                self.leadOpt.dockingProgress = (ordinal + 1, activeAnalogs.count)

                // Prepare 3D molecule(s) off the main actor:
                // When `enumerateStates` is on (1C), expand unassigned stereoisomers (up to 4) and
                // compute the dominant protomer at receptor pH via RDKit/pKa pipeline.
                let analogSMILES = analog.smiles
                let analogName = analog.name
                let preparedEntry = selected?[analogSMILES]
                struct PreparedVariant: Sendable {
                    let molData: MoleculeData
                    let smiles: String
                    let stateLabel: String?
                    let templateMatch: TemplateDockingMatch?
                }
                let preparedVariants: [PreparedVariant] = await Task.detached(priority: .userInitiated) {
                    var variants: [(MoleculeData, String, String?)] = []
                    if let entry = preparedEntry, entry.hasPreparedStructure {
                        variants.append((MoleculeData(name: entry.name, title: entry.smiles, atoms: entry.atoms, bonds: entry.bonds), entry.smiles, "Prepared"))
                    } else if enumerateStates {
                        let isomers = RDKitBridge.enumerateStereoisomers(smiles: analogSMILES, onlyUnassigned: true, maxIsomers: 4)
                        let candidates = isomers.isEmpty ? [analogSMILES] : isomers
                        for (isoIdx, isoSMI) in candidates.enumerated() {
                            let ens = RDKitBridge.prepareEnsembleWithSites(
                                smiles: isoSMI, name: analogName,
                                pH: targetPH, pkaThreshold: 2.0,
                                maxTautomers: 4, maxProtomers: 4,
                                energyCutoff: 4.0, conformersPerForm: 4,
                                temperature: 298.15, sites: [],
                                minPopulation: 0.0, dominantOnly: true
                            )
                            if ens.success, let first = ens.members.first {
                                let stereoTag = candidates.count > 1 ? "Stereo \(isoIdx + 1)/\(candidates.count) · " : ""
                                let label = "\(stereoTag)\(first.label) (pH \(String(format: "%.1f", targetPH)))"
                                variants.append((first.molecule, first.smiles.isEmpty ? isoSMI : first.smiles, label))
                            } else if let md = Self.dockableConformer(smiles: isoSMI, name: analogName) {
                                let label = candidates.count > 1 ? "Stereo \(isoIdx + 1)/\(candidates.count)" : nil
                                variants.append((md, isoSMI, label))
                            }
                        }
                    } else if let md = Self.dockableConformer(smiles: analogSMILES, name: analogName) {
                        variants.append((md, analogSMILES, nil))
                    }

                    return variants.map { md, smi, label in
                        var match: TemplateDockingMatch? = nil
                        if let tmpl = referenceTemplate {
                            let heavy = md.atoms.filter { $0.element != .H }
                            let centroid = heavy.reduce(SIMD3<Float>.zero) { $0 + $1.position } / Float(max(heavy.count, 1))
                            match = TemplateDockingHelper.match(
                                ligandName: analogName,
                                ligandAtoms: md.atoms,
                                ligandBonds: md.bonds,
                                centroid: centroid,
                                config: tmpl
                            )
                        }
                        return PreparedVariant(molData: md, smiles: smi, stateLabel: label, templateMatch: match)
                    }
                }.value

                if Task.isCancelled || self.molecules.protein?.id != self.leadOpt.referenceProteinID { break }
                // The analog list can be regenerated while this task is suspended, so
                // re-resolve the row by ID after every await instead of trusting `idx`.
                guard let prepIdx = self.leadOpt.analogs.firstIndex(where: { $0.id == analog.id }) else { continue }
                guard !preparedVariants.isEmpty else {
                    self.log.warn("\(analogName): no clash-free 3D conformer — skipped", category: .dock)
                    if analog.status != .docked { self.leadOpt.analogs[prepIdx].status = .failed }
                    continue
                }

                var bestVariantOutcome: (variant: PreparedVariant, ranked: [DockingResult])? = nil
                for variant in preparedVariants {
                    if Task.isCancelled || self.molecules.protein?.id != self.leadOpt.referenceProteinID { break }
                    let md = variant.molData
                    let templateMatch = variant.templateMatch
                    if let sp = scoringProtein {
                        if coreMode != .off, let tmpl = referenceTemplate, let match = templateMatch {
                            let nextGroup = (baseConstraints.map(\.groupID).max() ?? -1) + 1
                            let tethers = TemplateDockingHelper.buildTetherConstraints(
                                match: match,
                                config: tmpl,
                                startingGroupID: nextGroup
                            )
                            engine.activeTemplateHardCoreAtoms = (coreMode == .hard) ? match.matchedLigandHeavyIndices : []
                            engine.prepareConstraintBuffers(baseConstraints + tethers, atoms: sp.atoms, residues: sp.residues)
                        } else {
                            if coreMode != .off && referenceTemplate != nil && templateMatch == nil {
                                self.log.warn("\(analogName): no MCS match to reference core — docking unconstrained", category: .dock)
                            }
                            engine.activeTemplateHardCoreAtoms = []
                            engine.prepareConstraintBuffers(baseConstraints, atoms: sp.atoms, residues: sp.residues)
                        }
                    }

                    let ligand = Molecule(name: analog.name, atoms: md.atoms, bonds: md.bonds, title: analog.name, smiles: variant.smiles)
                    let results = await engine.runDocking(
                        ligand: ligand, pocket: pocket, config: analogConfig, scoringMethod: scoringMethod
                    )
                    let ranked = results.first?.siteRankDelta != nil ? results : results.sorted {
                        scoringMethod.ranks($0.energy, before: $1.energy)
                    }
                    if let top = ranked.first {
                        if let prev = bestVariantOutcome?.ranked.first {
                            if scoringMethod.ranks(top.energy, before: prev.energy) {
                                bestVariantOutcome = (variant, ranked)
                            }
                        } else {
                            bestVariantOutcome = (variant, ranked)
                        }
                    }
                }

                if Task.isCancelled || self.molecules.protein?.id != self.leadOpt.referenceProteinID { break }
                guard let dockIdx = self.leadOpt.analogs.firstIndex(where: { $0.id == analog.id }) else { continue }

                if let winner = bestVariantOutcome, let best = winner.ranked.first {
                    completed.insert(analog.id)
                    let coreRMSD = winner.variant.templateMatch.flatMap { match in
                        Self.computeCoreRMSD(poseHeavyPositions: best.transformedAtomPositions, pairs: match.pairs)
                    }
                    self.leadOpt.analogs[dockIdx].molecule = winner.variant.molData
                    self.leadOpt.analogs[dockIdx].dockingResults = Array(winner.ranked.prefix(5))
                    self.leadOpt.analogs[dockIdx].bestScore = best.energy
                    self.leadOpt.analogs[dockIdx].bestPoseAtoms = best.transformedAtomPositions
                    self.leadOpt.analogs[dockIdx].coreRMSD = coreRMSD
                    self.leadOpt.analogs[dockIdx].matchedCoreAtoms = winner.variant.templateMatch?.pairs.count
                    self.leadOpt.analogs[dockIdx].dockedStateLabel = winner.variant.stateLabel
                    self.leadOpt.analogs[dockIdx].stereoVariantCount = preparedVariants.count
                    self.leadOpt.analogs[dockIdx].status = .docked
                } else {
                    self.log.warn("\(analogName): docking returned no poses", category: .dock)
                    if analog.status != .docked { self.leadOpt.analogs[dockIdx].status = .failed }
                }
            }

            // Best-scoring docked analogs first, then the rest in their original order
            let selectedID = self.leadOpt.selectedAnalogIndex.flatMap { idx in
                self.leadOpt.analogs.indices.contains(idx) ? self.leadOpt.analogs[idx].id : nil
            }
            self.leadOpt.analogs.sort { a, b in
                switch (a.bestScore, b.bestScore) {
                case let (sa?, sb?): return scoringMethod.ranks(sa, before: sb)
                case (.some, .none): return true
                default: return false
                }
            }
            self.leadOpt.selectedAnalogIndex = selectedID.flatMap { id in self.leadOpt.analogs.firstIndex { $0.id == id } }

            if !Task.isCancelled, (selected != nil || selectedID == nil),
               let best = self.leadOpt.analogs.firstIndex(where: { completed.contains($0.id) }) {
                self.leadOpt.selectedAnalogIndex = best
            }
            self.log.info("Docked \(completed.count)/\(activeAnalogs.count) analogs", category: .dock)
        }
        return leadOpt.dockingTask
    }

    /// Post-docking heavy-atom RMSD (Å) of the matched MCS core relative to the reference pose.
    nonisolated static func computeCoreRMSD(
        poseHeavyPositions: [SIMD3<Float>],
        pairs: [RDKitBridge.TemplateMatchPair]
    ) -> Float? {
        var sumSq: Float = 0
        var count = 0
        for p in pairs where p.ligandHeavyIndex >= 0 && p.ligandHeavyIndex < poseHeavyPositions.count {
            sumSq += simd_distance_squared(poseHeavyPositions[p.ligandHeavyIndex], p.targetPosition)
            count += 1
        }
        guard count > 0 else { return nil }
        return sqrt(sumSq / Float(count))
    }

    // MARK: - Clearing and ADMET

    /// Removes every generated analog (the Lead Opt "Clear" action); the reference is kept.
    func clearLeadOptimizationAnalogs() {
        guard !leadOpt.isGenerating, !leadOpt.isDocking else { return }
        leadOpt.analogs.removeAll()
        leadOpt.selectedAnalogIndex = nil
        leadOpt.selectedAnalogIDs.removeAll()
        leadOpt.activeAnalogPoseIndex = 0
        if leadOpt.isPreviewingAnalogSolo {
            restoreReferenceIn3DViewport()
        } else {
            renderer?.clearGhostPose()
        }
        log.info("Cleared lead-optimization analogs", category: .molecule)
    }

    /// ADMET predictions of analog `index`, computed on first request and kept on the analog
    /// (generation only predicts ADMET when the hERG or CYP filter is on). Nil when the index
    /// is out of range or the list changed while predicting.
    func analogADMET(at index: Int) async -> ADMETPredictor.ADMETResult? {
        guard leadOpt.analogs.indices.contains(index) else { return nil }
        let analog = leadOpt.analogs[index]
        if let admet = analog.admet { return admet }
        let admet = await admetPredictor.predict(smiles: analog.smiles)
        guard let current = leadOpt.analogs.firstIndex(where: { $0.id == analog.id }) else { return nil }
        leadOpt.analogs[current].admet = admet
        return admet
    }

    // MARK: - Cancellation

    func cancelLeadOptimization() {
        leadOpt.generationTask?.cancel()
        leadOpt.dockingTask?.cancel()
        if leadOpt.isDocking { docking.dockingEngine?.stopDocking() }
        workspace.statusMessage = "Lead optimization cancelled"
    }

    // MARK: - 3D Overlay

    /// Build a separate heavy-atom snapshot. Inspecting an analog must leave the
    /// active reference pose and its interaction indices untouched.
    func analogPose(at index: Int, poseIndex: Int) -> (atoms: [Atom], bonds: [Bond])? {
        guard leadOpt.analogs.indices.contains(index), let protein = molecules.protein,
              protein.id == leadOpt.referenceProteinID else { return nil }
        let analog = leadOpt.analogs[index]
        guard analog.status == .docked, let md = analog.molecule,
              analog.dockingResults.indices.contains(poseIndex) else { return nil }
        let result = analog.dockingResults[poseIndex]
        guard result.transformedAtomPositions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            return nil
        }
        let ligand = Molecule(name: analog.name, atoms: md.atoms, bonds: md.bonds)
        return buildTransformedLigand(result: result, originalLigand: ligand)
    }

    /// Show a selected analog pose as a ghost overlay, with the reference as main ligand.
    func applyAnalogPose(at index: Int, poseIndex: Int = 0) {
        guard let (ghostAtoms, ghostBonds) = analogPose(at: index, poseIndex: poseIndex) else {
            workspace.statusMessage = "The analog pose or its original receptor is no longer available"
            return
        }
        let analog = leadOpt.analogs[index]
        if let reference = leadOpt.referenceResult, let parent = leadOpt.referenceMolecule,
           molecules.protein?.id == leadOpt.referenceProteinID,
           (docking.originalDockingLigand ?? molecules.ligand) === parent,
           let rank = docking.dockingResults.firstIndex(where: {
               $0.id == reference.id && $0.transformedAtomPositions == reference.transformedAtomPositions
           }) {
            showDockingPose(at: rank)
        } else if leadOpt.isPreviewingAnalogSolo {
            restoreReferenceIn3DViewport()
        }

        leadOpt.activeAnalogPoseIndex = poseIndex
        leadOpt.isPreviewingAnalogSolo = false
        renderer?.updateGhostPose(atoms: ghostAtoms, bonds: ghostBonds)
        let method = leadOpt.scoringMethod
        let score = analog.dockingResults[poseIndex].energy
        workspace.statusMessage = "Showing \(analog.name) • Pose #\(poseIndex + 1)"
        log.info(String(format: "Analog overlay → %@ (pose #%d, %.2f %@)", analog.name,
                        poseIndex + 1, score, method.unitLabel), category: .dock)
    }

    // MARK: - Main 3D Viewport Preview (Docked & Generated Analogs)

    /// Display an analog on the main 3D Metal viewport — works for BOTH docked poses and
    /// generated (not yet docked) analogs via MCS alignment onto the reference pose.
    /// - `.overlay`: keeps/restores the reference ligand and overlays the analog in the pocket.
    /// - `.solo`: renders the analog directly as the primary ligand with live 3D interaction lines.
    func previewAnalogIn3DViewport(
        at index: Int,
        poseIndex: Int = 0,
        mode: LeadOptimizationState.ViewportPreviewMode? = nil
    ) {
        guard leadOpt.analogs.indices.contains(index) else { return }
        let targetMode = mode ?? leadOpt.viewportPreviewMode
        leadOpt.viewportPreviewMode = targetMode
        leadOpt.selectedAnalogIndex = index
        let analog = leadOpt.analogs[index]

        // 1. Docked analog: immediate pose rendering (with pose index selection).
        if analog.status == .docked, !analog.dockingResults.isEmpty {
            let safePose = analog.dockingResults.indices.contains(poseIndex) ? poseIndex : 0
            leadOpt.activeAnalogPoseIndex = safePose
            guard let (poseAtoms, poseBonds) = analogPose(at: index, poseIndex: safePose) else {
                workspace.statusMessage = "The analog pose or its original receptor is no longer available"
                return
            }
            let score = analog.dockingResults[safePose].energy
            let method = leadOpt.scoringMethod
            switch targetMode {
            case .overlay:
                applyAnalogPose(at: index, poseIndex: safePose)
            case .solo:
                let proteinHeavy = molecules.protein?.atoms.filter { $0.element != .H } ?? []
                let positions = analog.dockingResults[safePose].transformedAtomPositions
                let contacts = InteractionDetector.detect(
                    ligandAtoms: poseAtoms,
                    ligandPositions: positions,
                    proteinAtoms: proteinHeavy,
                    ligandBonds: poseBonds,
                    scoringMethod: method
                )
                leadOpt.isPreviewingAnalogSolo = true
                renderer?.clearGhostPose()
                molecules.ligand = Molecule(name: analog.name, atoms: poseAtoms, bonds: poseBonds,
                                            title: analog.smiles, smiles: analog.smiles)
                docking.currentInteractions = contacts
                pushToRenderer()
                renderer?.updateInteractionLines(contacts)
                workspace.statusMessage = String(format: "%@ · Pose #%d (%.2f %@, %d interactions)",
                                                 analog.name, safePose + 1, score, method.unitLabel, contacts.count)
            }
            return
        }

        // 2. Generated / prepared (undocked) analog: build & MCS-align a 3D preview into the pocket!
        let analogID = analog.id
        let smiles = analog.smiles
        let name = analog.name
        let existingMol = analog.molecule
        let refTemplate: TemplateDockingConfig?
        if let refResult = leadOpt.referenceResult, let refParent = leadOpt.referenceMolecule,
           let (refAtoms, refBonds) = buildTransformedLigand(result: refResult, originalLigand: refParent) {
            refTemplate = TemplateDockingConfig(
                mode: .tethered,
                templateAtoms: refAtoms,
                templateBonds: refBonds,
                templateName: leadOpt.referenceName,
                smartsOverride: nil,
                tetherForceConstant: 10,
                flatBottomRadius: 0.5
            )
        } else {
            refTemplate = nil
        }
        let pocketCenter = leadOpt.referencePocket?.center ?? docking.selectedPocket?.center
        let preparedEntry = ligandDB.entries.first { $0.smiles == smiles && $0.hasPreparedStructure }

        workspace.statusMessage = "Generating 3D preview for \(name)…"
        Task {
            let aligned: MoleculeData? = await Task.detached(priority: .userInitiated) {
                let base: MoleculeData?
                if let existingMol, !existingMol.atoms.isEmpty {
                    base = existingMol
                } else if let entry = preparedEntry {
                    base = MoleculeData(name: entry.name, title: entry.smiles, atoms: entry.atoms, bonds: entry.bonds, smiles: entry.smiles)
                } else {
                    base = Self.dockableConformer(smiles: smiles, name: name)
                }
                guard let md = base, !md.atoms.isEmpty else { return nil }
                let heavy = md.atoms.filter { $0.element != .H }
                guard !heavy.isEmpty else { return md }
                let centroid = heavy.reduce(SIMD3<Float>.zero) { $0 + $1.position } / Float(heavy.count)

                let alignedAtoms: [Atom]
                if let tmpl = refTemplate,
                   let match = TemplateDockingHelper.match(
                       ligandName: name,
                       ligandAtoms: md.atoms,
                       ligandBonds: md.bonds,
                       centroid: centroid,
                       config: tmpl
                   ) {
                    alignedAtoms = md.atoms.map { a in
                        var copy = a
                        copy.position = match.alignedRotation.act(a.position - centroid) + match.alignedTranslation
                        return copy
                    }
                } else if let center = pocketCenter {
                    let shift = center - centroid
                    alignedAtoms = md.atoms.map { a in
                        var copy = a
                        copy.position += shift
                        return copy
                    }
                } else {
                    alignedAtoms = md.atoms
                }
                return MoleculeData(name: md.name, title: md.title, atoms: alignedAtoms, bonds: md.bonds, smiles: md.smiles)
            }.value

            guard let aligned,
                  let currentIdx = self.leadOpt.analogs.firstIndex(where: { $0.id == analogID }) else {
                self.workspace.statusMessage = "Could not build 3D preview for \(name)"
                return
            }
            self.leadOpt.analogs[currentIdx].molecule = aligned
            if self.leadOpt.analogs[currentIdx].status == .generated {
                self.leadOpt.analogs[currentIdx].status = .prepared
            }
            // Only push if the user hasn't already selected a different analog.
            guard self.leadOpt.selectedAnalogIndex == currentIdx else { return }

            switch targetMode {
            case .overlay:
                if self.leadOpt.isPreviewingAnalogSolo {
                    self.restoreReferenceIn3DViewport()
                }
                self.renderer?.updateGhostPose(atoms: aligned.atoms, bonds: aligned.bonds)
                self.workspace.statusMessage = "3D preview overlay: \(name) (MCS-aligned, not yet docked)"
            case .solo:
                self.leadOpt.isPreviewingAnalogSolo = true
                self.renderer?.clearGhostPose()
                let mol = Molecule(name: name, atoms: aligned.atoms, bonds: aligned.bonds, title: smiles, smiles: smiles)
                self.molecules.ligand = mol
                let heavyAtoms = aligned.atoms.filter { $0.element != .H }
                let heavyBonds = self.buildHeavyBonds(from: mol)
                let proteinHeavy = self.molecules.protein?.atoms.filter { $0.element != .H } ?? []
                let contacts = InteractionDetector.detect(
                    ligandAtoms: heavyAtoms,
                    ligandPositions: heavyAtoms.map(\.position),
                    proteinAtoms: proteinHeavy,
                    ligandBonds: heavyBonds,
                    scoringMethod: self.leadOpt.scoringMethod
                )
                self.docking.currentInteractions = contacts
                self.pushToRenderer()
                self.renderer?.updateInteractionLines(contacts)
                self.workspace.statusMessage = "3D preview: \(name) (MCS-aligned, not yet docked)"
            }
        }
    }

    /// Restore the reference pose as the primary 3D ligand and clear any analog overlay.
    func restoreReferenceIn3DViewport() {
        leadOpt.isPreviewingAnalogSolo = false
        renderer?.clearGhostPose()
        if let reference = leadOpt.referenceResult, let parent = leadOpt.referenceMolecule {
            if molecules.protein?.id == leadOpt.referenceProteinID,
               let rank = docking.dockingResults.firstIndex(where: {
                   $0.id == reference.id && $0.transformedAtomPositions == reference.transformedAtomPositions
               }) {
                showDockingPose(at: rank)
                return
            }
            if let (atoms, bonds) = buildTransformedLigand(result: reference, originalLigand: parent) {
                molecules.ligand = Molecule(name: parent.name, atoms: atoms, bonds: bonds,
                                            title: parent.title, smiles: parent.smiles)
                let proteinHeavy = molecules.protein?.atoms.filter { $0.element != .H } ?? []
                docking.currentInteractions = InteractionDetector.detect(
                    ligandAtoms: atoms,
                    ligandPositions: reference.transformedAtomPositions,
                    proteinAtoms: proteinHeavy,
                    ligandBonds: bonds,
                    scoringMethod: leadOpt.scoringMethod
                )
                pushToRenderer()
                renderer?.updateInteractionLines(docking.currentInteractions)
                workspace.statusMessage = "Restored reference pose: \(leadOpt.referenceName)"
                return
            }
        }
        if let parent = leadOpt.referenceMolecule {
            molecules.ligand = parent
            pushToRenderer()
        }
    }

    // MARK: - Send to Full Docking Window (Best Pose + Options)

    /// Prepare the selected analog at its best docked pose (or a fresh 3D conformer if undocked),
    /// set it as the active ligand, pre-load the reference pocket and best-pose core template,
    /// and open the Compute · Dock setup window so the user can customize all docking options.
    func openAnalogInDockSetup(at index: Int, poseIndex: Int = 0) {
        guard leadOpt.analogs.indices.contains(index) else { return }
        guard !leadOpt.isDocking && !leadOpt.isGenerating else {
            workspace.statusMessage = "Wait for the current Lead Opt task to finish"
            return
        }
        let analog = leadOpt.analogs[index]
        let safePose = analog.dockingResults.indices.contains(poseIndex) ? poseIndex : 0
        let bestPoseSnapshot: (atoms: [Atom], bonds: [Bond])? = analog.status == .docked
            ? analogPose(at: index, poseIndex: safePose)
            : nil
        let refPoseSnapshot: (atoms: [Atom], bonds: [Bond])? = {
            guard let refResult = leadOpt.referenceResult, let refMol = leadOpt.referenceMolecule else { return nil }
            return buildTransformedLigand(result: refResult, originalLigand: refMol)
        }()
        let templateLabel = bestPoseSnapshot != nil ? "\(analog.name) (Best Pose)" : leadOpt.referenceName
        let templateSnapshot = bestPoseSnapshot ?? refPoseSnapshot
        let coreMode = leadOpt.coreConstraintMode
        let coreK = leadOpt.coreTetherForceConstant
        let coreR = leadOpt.coreFlatBottomRadius
        let existingMol = analog.molecule
        let smiles = analog.smiles
        let name = analog.name
        let preparedEntry = ligandDB.entries.first { $0.smiles == smiles && $0.hasPreparedStructure }
        let pocketToRestore = leadOpt.referencePocket
        let analogID = analog.id

        workspace.statusMessage = "Preparing \(name) for Docking Setup…"
        Task {
            let readyMolData: MoleculeData? = await Task.detached(priority: .userInitiated) {
                // If docked, place full hydrogens & Gasteiger charges directly onto the best pose coordinates!
                if let bestPose = bestPoseSnapshot {
                    let baseMol = existingMol ?? preparedEntry.map {
                        MoleculeData(name: name, title: smiles, atoms: $0.atoms, bonds: $0.bonds, smiles: smiles)
                    } ?? Self.dockableConformer(smiles: smiles, name: name)
                    if let baseMol {
                        let templated = RDKitBridge.prepareOnTemplate(
                            template: bestPose,
                            atoms: baseMol.atoms,
                            bonds: baseMol.bonds,
                            name: name,
                            minimize: false,
                            computeCharges: true
                        )
                        if let mol = templated.molecule, !mol.atoms.isEmpty {
                            return mol
                        }
                        return baseMol
                    }
                    return MoleculeData(name: name, title: smiles, atoms: bestPose.atoms, bonds: bestPose.bonds, smiles: smiles)
                }
                if let existingMol, !existingMol.atoms.isEmpty {
                    return existingMol
                }
                if let entry = preparedEntry {
                    return MoleculeData(name: name, title: smiles, atoms: entry.atoms, bonds: entry.bonds, smiles: smiles)
                }
                return Self.dockableConformer(smiles: smiles, name: name)
            }.value

            guard let md = readyMolData, !md.atoms.isEmpty else {
                self.workspace.statusMessage = "Could not build 3D coordinates for \(name)"
                self.log.error("Could not prepare \(name) for docking setup", category: .dock)
                return
            }

            // Ensure an up-to-date prepared entry exists in the Ligand Database.
            let entryID: UUID
            if let existingIdx = self.ligandDB.entries.firstIndex(where: { $0.smiles == smiles }) {
                entryID = self.ligandDB.entries[existingIdx].id
                if !self.ligandDB.entries[existingIdx].hasPreparedStructure {
                    self.ligandDB.entries[existingIdx].atoms = md.atoms
                    self.ligandDB.entries[existingIdx].bonds = md.bonds
                    self.ligandDB.entries[existingIdx].isPrepared = true
                }
            } else {
                var newEntry = LigandEntry(name: name, smiles: smiles, atoms: md.atoms, bonds: md.bonds, isPrepared: true)
                newEntry.descriptors = analog.descriptors
                self.ligandDB.entries.append(newEntry)
                entryID = newEntry.id
            }

            if let curIdx = self.leadOpt.analogs.firstIndex(where: { $0.id == analogID }) {
                self.leadOpt.analogs[curIdx].molecule = md
            }

            // Set active ligand (positioned at best pose if docked) and clear stale batch queue.
            let mol = Molecule(name: name, atoms: md.atoms, bonds: md.bonds, title: smiles, smiles: smiles)
            self.docking.batchQueue = []
            self.leadOpt.isPreviewingAnalogSolo = false
            self.setLigandForDocking(mol, entryID: entryID)

            // Restore the reference pocket so Site readiness is green in Compute · Dock.
            if let pocket = pocketToRestore {
                self.docking.selectedPocket = pocket
                self.showGridBoxForPocket(pocket)
            }

            // Pre-load Template / Core Tether with the best pose so the user can tune or toggle it in Dock Setup.
            if let tmpl = templateSnapshot {
                self.docking.templateConfig = TemplateDockingConfig(
                    mode: coreMode == .off ? .tethered : coreMode,
                    templateAtoms: tmpl.atoms,
                    templateBonds: tmpl.bonds,
                    templateName: templateLabel,
                    smartsOverride: nil,
                    tetherForceConstant: coreK,
                    flatBottomRadius: coreR
                )
            }

            self.workspace.statusMessage = "\(name) loaded with best pose — choose options in Compute · Dock"
            self.log.info("Loaded analog \(name) into Compute · Dock (template: \(templateLabel))", category: .dock)
            self.workspace.requestedTab = .dock
            self.workspace.requestedTabToken &+= 1
        }
    }

    /// Queue multiple ticked analogs (using their best docked pose or fresh 3D conformers)
    /// into the batch queue and open Compute · Dock so the user can configure all docking options.
    func openSelectedAnalogsInBatchDock(ids: Set<UUID>) {
        let targets = leadOpt.analogs.filter { ids.contains($0.id) && $0.canRedock }
        guard !targets.isEmpty else {
            workspace.statusMessage = "Select at least one eligible analog first"
            return
        }
        guard !leadOpt.isDocking && !leadOpt.isGenerating else {
            workspace.statusMessage = "Wait for the current Lead Opt task to finish"
            return
        }
        let pocketToRestore = leadOpt.referencePocket
        let refPoseSnapshot: (atoms: [Atom], bonds: [Bond])? = {
            guard let refResult = leadOpt.referenceResult, let refMol = leadOpt.referenceMolecule else { return nil }
            return buildTransformedLigand(result: refResult, originalLigand: refMol)
        }()
        let refName = leadOpt.referenceName
        let coreMode = leadOpt.coreConstraintMode
        let coreK = leadOpt.coreTetherForceConstant
        let coreR = leadOpt.coreFlatBottomRadius

        // Snapshot pose data before hopping off main actor.
        struct BatchPrepInput: Sendable {
            let id: UUID
            let name: String
            let smiles: String
            let descriptors: LigandDescriptors?
            let existingMol: MoleculeData?
            let bestPose: (atoms: [Atom], bonds: [Bond])?
            let existingDBEntry: LigandEntry?
        }
        let inputs: [BatchPrepInput] = targets.map { analog in
            let idx = leadOpt.analogs.firstIndex(where: { $0.id == analog.id })
            let pose = (analog.status == .docked && idx != nil) ? analogPose(at: idx!, poseIndex: 0) : nil
            let dbEntry = ligandDB.entries.first { $0.smiles == analog.smiles && $0.hasPreparedStructure }
            return BatchPrepInput(id: analog.id, name: analog.name, smiles: analog.smiles,
                                  descriptors: analog.descriptors, existingMol: analog.molecule,
                                  bestPose: pose, existingDBEntry: dbEntry)
        }

        workspace.statusMessage = "Preparing \(inputs.count) analog(s) for Batch Docking…"
        Task {
            let prepared: [(BatchPrepInput, MoleculeData)] = await Task.detached(priority: .userInitiated) {
                var out: [(BatchPrepInput, MoleculeData)] = []
                for item in inputs {
                    let md: MoleculeData?
                    if let bestPose = item.bestPose {
                        let base = item.existingMol ?? item.existingDBEntry.map {
                            MoleculeData(name: item.name, title: item.smiles, atoms: $0.atoms, bonds: $0.bonds, smiles: item.smiles)
                        } ?? Self.dockableConformer(smiles: item.smiles, name: item.name)
                        if let base {
                            let res = RDKitBridge.prepareOnTemplate(
                                template: bestPose, atoms: base.atoms, bonds: base.bonds,
                                name: item.name, minimize: false, computeCharges: true
                            )
                            md = res.molecule ?? base
                        } else {
                            md = MoleculeData(name: item.name, title: item.smiles, atoms: bestPose.atoms, bonds: bestPose.bonds, smiles: item.smiles)
                        }
                    } else if let existing = item.existingMol, !existing.atoms.isEmpty {
                        md = existing
                    } else if let db = item.existingDBEntry {
                        md = MoleculeData(name: item.name, title: item.smiles, atoms: db.atoms, bonds: db.bonds, smiles: item.smiles)
                    } else {
                        md = Self.dockableConformer(smiles: item.smiles, name: item.name)
                    }
                    if let md, !md.atoms.isEmpty {
                        out.append((item, md))
                    }
                }
                return out
            }.value

            guard !prepared.isEmpty else {
                self.workspace.statusMessage = "Could not prepare 3D coordinates for the selected analogs"
                return
            }

            var queueEntries: [LigandEntry] = []
            for (item, md) in prepared {
                if let existingIdx = self.ligandDB.entries.firstIndex(where: { $0.smiles == item.smiles }) {
                    if !self.ligandDB.entries[existingIdx].hasPreparedStructure {
                        self.ligandDB.entries[existingIdx].atoms = md.atoms
                        self.ligandDB.entries[existingIdx].bonds = md.bonds
                        self.ligandDB.entries[existingIdx].isPrepared = true
                    }
                    queueEntries.append(self.ligandDB.entries[existingIdx])
                } else {
                    var entry = LigandEntry(name: item.name, smiles: item.smiles, atoms: md.atoms, bonds: md.bonds, isPrepared: true)
                    entry.descriptors = item.descriptors
                    self.ligandDB.entries.append(entry)
                    queueEntries.append(entry)
                }
            }

            if let pocket = pocketToRestore {
                self.docking.selectedPocket = pocket
                self.showGridBoxForPocket(pocket)
            }
            if let tmpl = refPoseSnapshot {
                self.docking.templateConfig = TemplateDockingConfig(
                    mode: coreMode == .off ? .tethered : coreMode,
                    templateAtoms: tmpl.atoms,
                    templateBonds: tmpl.bonds,
                    templateName: refName,
                    smartsOverride: nil,
                    tetherForceConstant: coreK,
                    flatBottomRadius: coreR
                )
            }
            self.docking.batchQueue = queueEntries
            self.workspace.statusMessage = "Queued \(queueEntries.count) analog(s) for Batch Docking — choose options in Compute · Dock"
            self.workspace.requestedTab = .dock
            self.workspace.requestedTabToken &+= 1
        }
    }

    // MARK: - Iterative Multi-Round Promotion

    /// Promote a selected analog (preferably a docked hit) to become the new Lead Optimization
    /// reference for the next optimization round, recording the current round's snapshot.
    @discardableResult
    func promoteAnalogToReference(at index: Int) -> Bool {
        guard leadOpt.analogs.indices.contains(index), !leadOpt.isGenerating, !leadOpt.isDocking else { return false }
        let analog = leadOpt.analogs[index]
        guard let desc = analog.descriptors ?? RDKitBridge.computeDescriptors(smiles: analog.smiles) else { return false }

        // Save current round snapshot before resetting analogs.
        let bestDocked = leadOpt.analogs.filter { $0.status == .docked && $0.bestScore != nil }.first
        let refQED = RDKitBridge.computeMedChemProfile(smiles: leadOpt.referenceSMILES)?.qed
        let snapshot = LeadOptimizationState.OptimizationRoundSnapshot(
            round: leadOpt.optimizationRound,
            referenceName: leadOpt.referenceName,
            referenceScore: leadOpt.referenceScore,
            bestAnalogName: bestDocked?.name,
            bestAnalogScore: bestDocked?.bestScore,
            mw: leadOpt.referenceDescriptors?.molecularWeight,
            logP: leadOpt.referenceDescriptors?.logP,
            qed: refQED,
            analogCount: leadOpt.analogs.count,
            hitCount: leadOpt.hitCount
        )
        let savedPocket = leadOpt.referencePocket
        let savedMethod = leadOpt.scoringMethod
        let savedProteinID = leadOpt.referenceProteinID
        let savedScoringProteinID = leadOpt.referenceScoringProteinID
        let promotedResult = analog.dockingResults.first
        let promotedMol: Molecule? = analog.molecule.map {
            Molecule(name: analog.name, atoms: $0.atoms, bonds: $0.bonds, title: analog.smiles, smiles: analog.smiles)
        }

        leadOpt.optimizationHistory.append(snapshot)
        leadOpt.optimizationRound += 1
        guard beginLeadReference(preserveHistory: true) else { return false }

        leadOpt.referenceName = analog.name
        leadOpt.referenceSMILES = analog.smiles
        leadOpt.referenceDescriptors = desc
        leadOpt.referenceResult = promotedResult
        leadOpt.referenceMolecule = promotedMol
        leadOpt.referencePocket = savedPocket
        leadOpt.scoringMethod = savedMethod
        leadOpt.referenceProteinID = savedProteinID
        leadOpt.referenceScoringProteinID = savedScoringProteinID
        refreshLeadOptExitVectors()

        workspace.statusMessage = "Round \(leadOpt.optimizationRound): promoted \(analog.name) as new reference"
        log.success("Lead Opt Round \(leadOpt.optimizationRound): promoted \(analog.name) as new reference", category: .molecule)
        return true
    }

    // MARK: - Export Analogs (CSV & Docked SDF)

    func exportLeadOptAnalogsCSV(onlyIDs: Set<UUID>? = nil) {
        let rows = onlyIDs.map { ids in leadOpt.analogs.filter { ids.contains($0.id) } } ?? leadOpt.analogs
        guard !rows.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = "\(leadOpt.referenceName.isEmpty ? "leadopt" : leadOpt.referenceName)_analogs.csv"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        let refScore = leadOpt.referenceScore
        let unit = leadOpt.scoringMethod.unitLabel
        var lines = ["Rank,Name,Strategy,Status,Hit,Score (\(unit)),DeltaScore,CoreRMSD,Tanimoto,MW,DeltaMW,LogP,DeltaLogP,TPSA,QED,SA_Score,Fsp3,PAINS,Brenk,SMILES"]
        for (i, a) in rows.enumerated() {
            let delta = (a.bestScore != nil && refScore != nil) ? String(format: "%.3f", a.bestScore! - refScore!) : ""
            let score = a.bestScore.map { String(format: "%.3f", $0) } ?? ""
            let rmsd = a.coreRMSD.map { String(format: "%.3f", $0) } ?? ""
            let sim = a.tanimotoSimilarity.map { String(format: "%.3f", $0) } ?? ""
            let mw = a.descriptors.map { String(format: "%.2f", $0.molecularWeight) } ?? ""
            let dmw = a.deltaMW.map { String(format: "%.2f", $0) } ?? ""
            let logp = a.descriptors.map { String(format: "%.2f", $0.logP) } ?? ""
            let dlogp = a.deltaLogP.map { String(format: "%.2f", $0) } ?? ""
            let tpsa = a.descriptors.map { String(format: "%.1f", $0.tpsa) } ?? ""
            let qed = a.medChem.map { String(format: "%.3f", $0.qed) } ?? ""
            let sa = a.medChem.map { String(format: "%.2f", $0.saScore) } ?? ""
            let fsp3 = a.descriptors.map { String(format: "%.3f", $0.fractionCSP3) } ?? ""
            let pains = a.medChem.map { "\($0.painsCount)" } ?? ""
            let brenk = a.medChem.map { "\($0.brenkCount)" } ?? ""
            let hit = leadOpt.verdict(of: a) == .hit ? "true" : "false"
            let strat = a.editFamily?.rawValue ?? ""
            let escapedName = "\"\(a.name.replacingOccurrences(of: "\"", with: "\"\""))\""
            let escapedSMI = "\"\(a.smiles.replacingOccurrences(of: "\"", with: "\"\""))\""
            lines.append("\(i + 1),\(escapedName),\(strat),\(a.status),\(hit),\(score),\(delta),\(rmsd),\(sim),\(mw),\(dmw),\(logp),\(dlogp),\(tpsa),\(qed),\(sa),\(fsp3),\(pains),\(brenk),\(escapedSMI)")
        }
        do {
            try lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
            workspace.statusMessage = "Exported \(rows.count) analogs to \(url.lastPathComponent)"
        } catch {
            workspace.statusMessage = "CSV export failed: \(error.localizedDescription)"
        }
    }

    func exportLeadOptAnalogsSDF(onlyIDs: Set<UUID>? = nil) {
        let candidates = leadOpt.analogs.enumerated().filter { _, a in
            a.status == .docked && (onlyIDs == nil || onlyIDs!.contains(a.id))
        }
        guard !candidates.isEmpty else {
            workspace.statusMessage = "No docked analogs to export as SDF"
            return
        }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "sdf") ?? .data]
        panel.nameFieldStringValue = "\(leadOpt.referenceName.isEmpty ? "leadopt" : leadOpt.referenceName)_docked_analogs.sdf"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        var sdfBlocks: [String] = []
        let refScore = leadOpt.referenceScore
        for (idx, analog) in candidates {
            guard let (atoms, bonds) = analogPose(at: idx, poseIndex: 0) else { continue }
            var block = SDFWriter.molBlock(name: analog.name, atoms: atoms, bonds: bonds, includeTerminator: false)
            if let s = analog.bestScore {
                block += "> <Score>\n\(String(format: "%.3f", s))\n\n"
                if let r = refScore {
                    block += "> <DeltaScore>\n\(String(format: "%.3f", s - r))\n\n"
                }
            }
            if let rmsd = analog.coreRMSD {
                block += "> <CoreRMSD>\n\(String(format: "%.3f", rmsd))\n\n"
            }
            block += "> <SMILES>\n\(analog.smiles)\n\n$$$$\n"
            sdfBlocks.append(block)
        }
        do {
            try sdfBlocks.joined().write(to: url, atomically: true, encoding: .utf8)
            workspace.statusMessage = "Exported \(sdfBlocks.count) docked analog pose(s) to \(url.lastPathComponent)"
        } catch {
            workspace.statusMessage = "SDF export failed: \(error.localizedDescription)"
        }
    }
}
