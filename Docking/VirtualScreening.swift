// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

// MARK: - Virtual Screening Pipeline

/// High-throughput virtual screening: batch dock a library of ligands against a protein pocket.
/// Pipeline: RDKit 3D generation → Metal grid scoring → ML re-ranking → export hits.
@MainActor
final class VirtualScreeningPipeline: @unchecked Sendable {

    struct ScreeningConfig: Sendable {
        var maxMolecules: Int = 100_000
        var conformersPerMolecule: Int = 1
        var gridSpacing: Float = 0.5  // coarser for speed
        var populationSize: Int = 50
        var numGenerations: Int = 30
        var batchedPosesPerLigand: Int = 72
        var gaRefinementFraction: Float = 0.35
        var minimumGARefinementCount: Int = 128
        var gaRefinementMaxLigands: Int = 4_096
        var admetFilter: Bool = true
        var openMMRefineTopN: Int = 25
        var pocketRefinement: PocketRefinement = .metal
        var gfn2RefineTopN: Int = 0  // 0 = disabled; >0 = refine top N hits with GFN2-xTB (D4 + solvation)
        var applyStrainPenalty: Bool = false
        var maxRotatableBonds: Int = 15 // skip very flexible molecules
    }

    struct ScreeningHit: Identifiable, Sendable {
        let id: Int
        var name: String
        var smiles: String
        var bestEnergy: Float
        var compositeScore: Float    // combined ranking score
        var bestPoseAtoms: [SIMD3<Float>]
        var ligandAtoms: [Atom]
        var ligandBonds: [Bond]
        var descriptors: LigandDescriptors?
        var prescreenEnergy: Float?
        var openMMEnergy: Float?
        var admet: ADMETPredictor.ADMETResult?
        var strainEnergy: Float?
        var gfn2Energy: Float?            // GFN2-xTB total energy (kcal/mol)
    }

    enum ScreeningState: Sendable {
        case idle
        case preparing(current: Int, total: Int)
        case docking(current: Int, total: Int)
        case reranking(current: Int, total: Int)
        case complete(hits: Int, total: Int)
        case failed(String)
    }

    private(set) var state: ScreeningState = .idle
    private(set) var hits: [ScreeningHit] = []
    private(set) var progress: Float = 0

    /// Cancellation token backed by heap-allocated Int32 so it can be shared
    /// across Swift async tasks AND passed to C++ TBB parallel_for.
    /// Uses atomic load/store via C helpers to avoid data races.
    private let cancelToken = CancellationToken()

    private var isCancelled: Bool { cancelToken.value }

    final class CancellationToken: @unchecked Sendable {
        private let ptr: UnsafeMutablePointer<Int32>

        init() {
            ptr = .allocate(capacity: 1)
            ptr.initialize(to: 0)
        }

        deinit { ptr.deallocate() }

        var value: Bool { druse_atomic_cancel_load(ptr) != 0 }

        func cancel() { druse_atomic_cancel_store(ptr, 1) }

        func reset() { druse_atomic_cancel_store(ptr, 0) }

        /// Raw pointer for passing to C functions (atomic cancel flag).
        var unsafePointer: UnsafePointer<Int32> { UnsafePointer(ptr) }
    }

    var config = ScreeningConfig()

    private struct PrescoredEntry: Sendable {
        var index: Int
        var name: String
        var smiles: String
        var molecule: MoleculeData
        var descriptors: LigandDescriptors?
        var prescreen: BatchedDockingMetalAccelerator.PrescoreResult?
        var preparedGeometry: PreparedDockingLigand?
    }

    /// Run virtual screening on a SMILES library.
    func screen(
        smilesLibrary: [(name: String, smiles: String)],
        dockingEngine: DockingEngine,
        protein: Molecule,
        pocket: BindingPocket,
        admetPredictor: ADMETPredictor?,
        constraints: [PharmacophoreConstraintDef] = []
    ) async {
        cancelToken.reset()
        hits = []
        let screenStartTime = CFAbsoluteTimeGetCurrent()
        ActivityLog.shared.info("Virtual screening started: \(smilesLibrary.count) input molecules", category: .dock)

        // Prepare pharmacophore constraint buffers once (shared across all ligands)
        let activeConstraints = constraints.filter(\.isEnabled)
        dockingEngine.prepareConstraintBuffers(activeConstraints, atoms: protein.atoms, residues: protein.residues)

        let total = min(smilesLibrary.count, config.maxMolecules)
        let library = Array(smilesLibrary.prefix(total))
        guard total > 0 else {
            state = .complete(hits: 0, total: 0)
            progress = 1.0
            return
        }

        // Phase 1: Prepare ligands (batch, TBB-parallel in C++)
        state = .preparing(current: 0, total: total)

        // Pre-filter by rotatable bonds
        var prepared: [(index: Int, name: String, smiles: String, molecule: MoleculeData, descriptors: LigandDescriptors?)] = []

        let batchSize = 256
        for batchStart in stride(from: 0, to: total, by: batchSize) {
            if isCancelled { state = .idle; return }

            let batchEnd = min(batchStart + batchSize, total)
            let batch = library[batchStart..<batchEnd]

            // Use TBB-parallel batch processing via C++
            let smilesArray = batch.map(\.smiles)
            let nameArray = batch.map(\.name)

            let cancelPtr = cancelToken.unsafePointer
            let maxRotBonds = config.maxRotatableBonds
            let batchPrepared = await Task.detached(priority: .userInitiated) {
                let entries = zip(smilesArray, nameArray).map { ($0, $1) }
                let processed = RDKitBridge.batchProcess(
                    entries: entries,
                    addHydrogens: true, minimize: true, computeCharges: true,
                    cancelFlag: cancelPtr
                )
                var valid: [(offset: Int, molecule: MoleculeData, descriptors: LigandDescriptors)] = []
                valid.reserveCapacity(processed.count)
                var parseFailures = 0
                var rotFailures = 0
                for (i, result) in processed.enumerated() {
                    guard let mol = result.molecule else {
                        parseFailures += 1
                        continue
                    }
                    if let d = RDKitBridge.computeDescriptors(smiles: smilesArray[i]),
                       d.rotatableBonds <= maxRotBonds {
                        valid.append((i, mol, d))
                    } else {
                        rotFailures += 1
                    }
                }
                return (valid, parseFailures, rotFailures)
            }.value

            for item in batchPrepared.0 {
                let idx = batchStart + item.offset
                prepared.append((idx, library[idx].name, library[idx].smiles, item.molecule, item.descriptors))
            }
            if batchPrepared.1 > 0 || batchPrepared.2 > 0 {
                ActivityLog.shared.debug("Batch \(batchStart/batchSize): rejected \(batchPrepared.1) parse failures, \(batchPrepared.2) exceeded \(config.maxRotatableBonds) rotatable bonds", category: .dock)
            }

            state = .preparing(current: batchEnd, total: total)
            progress = Float(batchEnd) / Float(total) * 0.3
        }

        let rejected = total - prepared.count
        ActivityLog.shared.info("Prepared \(prepared.count)/\(total) molecules for screening (\(rejected) rejected)", category: .dock)
        guard !prepared.isEmpty else {
            hits = []
            progress = 1.0
            state = .complete(hits: 0, total: total)
            ActivityLog.shared.warn("Screening library preparation produced no dockable molecules", category: .dock)
            return
        }

        // Phase 2: Build all 15+ standard drug-like Vina affinity maps ONCE upfront (no legacy
        // maps and no double grid build unless the shortlist contains an exotic atom type).
        state = .docking(current: 0, total: prepared.count)

        let standardDrugVinaTypes: [Int32] = [
            Int32(VINA_C_H.rawValue), Int32(VINA_C_P.rawValue),
            Int32(VINA_N_P.rawValue), Int32(VINA_N_D.rawValue),
            Int32(VINA_N_A.rawValue), Int32(VINA_N_DA.rawValue),
            Int32(VINA_O_P.rawValue), Int32(VINA_O_D.rawValue),
            Int32(VINA_O_A.rawValue), Int32(VINA_O_DA.rawValue),
            Int32(VINA_S_P.rawValue), Int32(VINA_P_P.rawValue),
            Int32(VINA_F_H.rawValue), Int32(VINA_Cl_H.rawValue),
            Int32(VINA_Br_H.rawValue), Int32(VINA_I_H.rawValue),
        ]
        let builtTypeSet = Set(standardDrugVinaTypes)
        dockingEngine.computeGridMaps(
            protein: protein,
            pocket: pocket,
            spacing: config.gridSpacing,
            requiredVinaTypes: standardDrugVinaTypes
        )

        let savedPoseUpdate = dockingEngine.onPoseUpdate
        let savedGenerationComplete = dockingEngine.onGenerationComplete
        let savedDockingComplete = dockingEngine.onDockingComplete
        dockingEngine.onPoseUpdate = nil
        dockingEngine.onGenerationComplete = nil
        dockingEngine.onDockingComplete = nil
        defer {
            dockingEngine.onPoseUpdate = savedPoseUpdate
            dockingEngine.onGenerationComplete = savedGenerationComplete
            dockingEngine.onDockingComplete = savedDockingComplete
        }

        let gridSnapshot = dockingEngine.gridSnapshot()
        let prescreenAccelerator = gridSnapshot.flatMap { BatchedDockingMetalAccelerator(device: $0.gridParamsBuffer.device) }

        var prescoredEntries = prepared.map {
            PrescoredEntry(
                index: $0.index,
                name: $0.name,
                smiles: $0.smiles,
                molecule: $0.molecule,
                descriptors: $0.descriptors,
                prescreen: nil
            )
        }

        if let gridSnapshot, let prescreenAccelerator {
            prescoredEntries = await prescreenPreparedLigands(
                prescoredEntries,
                engine: dockingEngine,
                accelerator: prescreenAccelerator,
                gridSnapshot: gridSnapshot
            )
        }

        let shortlisted = shortlistForFlexibleDocking(from: prescoredEntries)
        ActivityLog.shared.info(
            "Batched Metal prescreen shortlisted \(shortlisted.count)/\(prescoredEntries.count) ligands for flexible docking",
            category: .dock
        )

        var allHits: [ScreeningHit] = []

        // Reuse geometry prepared during prescreening (avoiding a full duplicate RDKit pass).
        let shortlistGeometry = shortlisted.map {
            $0.preparedGeometry ?? dockingEngine.prepareLigandGeometry(
                Molecule(name: $0.name, atoms: $0.molecule.atoms, bonds: $0.molecule.bonds, title: $0.smiles, smiles: $0.smiles)
            )
        }

        // Only rebuild grids if the shortlist contains an exotic atom type outside the
        // standard drug-like set already computed upfront.
        let maxVinaType = dockingEngine.maxSupportedVinaType
        let requiredVinaTypes = Array(Set(
            shortlistGeometry.flatMap { $0.gpuAtoms.map(\.vinaType) }.filter { $0 >= 0 && $0 <= maxVinaType }
        )).sorted()
        var gaGridSnapshot = gridSnapshot
        if !requiredVinaTypes.isEmpty && !Set(requiredVinaTypes).isSubset(of: builtTypeSet) {
            let unionTypes = Array(builtTypeSet.union(requiredVinaTypes)).sorted()
            dockingEngine.computeGridMaps(
                protein: protein, pocket: pocket, spacing: config.gridSpacing,
                requiredVinaTypes: unionTypes
            )
            gaGridSnapshot = dockingEngine.gridSnapshot()
        }

        // Phase 2: Batched GA docking — 256 ligands/batch with double-buffered CPU/GPU overlap
        let batchedGA = gaGridSnapshot.flatMap { snap in
            snap.vinaAffinityGridBuffer != nil && !requiredVinaTypes.isEmpty
                ? BatchedGAAccelerator(device: snap.gridParamsBuffer.device) : nil
        }

        if let batchedGA, let snap = gaGridSnapshot {
            let gaBatchSize = 256
            let gaPopSize = max(20, config.populationSize)
            let gaGens = max(10, config.numGenerations)

            struct PendingGABatch {
                var batchStart: Int
                var batchEnd: Int
                var batch: [PrescoredEntry]
                var validData: [LigandGAData]
                var validIndices: [Int]
                var submitted: BatchedGAAccelerator.SubmittedBatch?
            }

            func appendCompletedBatch(_ pending: PendingGABatch, gaResults: [BatchedGAAccelerator.BatchGAResult?]) {
                for (resultIdx, localIdx) in pending.validIndices.enumerated() {
                    let entry = pending.batch[localIdx]
                    if let gaResult = gaResults[resultIdx] {
                        let data = pending.validData[resultIdx]
                        var positions = data.gpuAtoms.map { atom in
                            gaResult.rotation.act(atom.position) + gaResult.translation
                        }
                        data.torsionEdges.withUnsafeBufferPointer { edges in
                            data.movingIndices.withUnsafeBufferPointer { moving in
                                applyTorsionRotations(to: &positions, angles: gaResult.torsions, edges: edges, moving: moving)
                            }
                        }
                        allHits.append(ScreeningHit(
                            id: allHits.count, name: entry.name, smiles: entry.smiles,
                            bestEnergy: gaResult.energy, compositeScore: gaResult.energy,
                            bestPoseAtoms: positions,
                            ligandAtoms: data.heavyAtoms, ligandBonds: data.heavyBonds,
                            descriptors: entry.descriptors, prescreenEnergy: entry.prescreen?.energy,
                            openMMEnergy: nil, admet: nil
                        ))
                    } else if let prescore = entry.prescreen {
                        let prepLig = shortlistGeometry[pending.batchStart + localIdx]
                        allHits.append(ScreeningHit(
                            id: allHits.count, name: entry.name, smiles: entry.smiles,
                            bestEnergy: prescore.energy, compositeScore: prescore.energy,
                            bestPoseAtoms: transformedPositions(for: prepLig.heavyAtoms, centroid: prepLig.centroid, prescore: prescore),
                            ligandAtoms: prepLig.heavyAtoms, ligandBonds: prepLig.heavyBonds,
                            descriptors: entry.descriptors, prescreenEnergy: prescore.energy,
                            openMMEnergy: nil, admet: nil
                        ))
                    }
                }
                state = .docking(current: min(pending.batchEnd, shortlisted.count), total: shortlisted.count)
                progress = 0.3 + Float(pending.batchEnd) / Float(max(shortlisted.count, 1)) * 0.5
            }

            var batchIndex = 0
            var inFlight: PendingGABatch? = nil

            for batchStart in stride(from: 0, to: shortlisted.count, by: gaBatchSize) {
                if isCancelled {
                    if let prev = inFlight?.submitted { await prev.completion.wait() }
                    state = .idle
                    return
                }
                let batchEnd = min(batchStart + gaBatchSize, shortlisted.count)
                let batch = Array(shortlisted[batchStart..<batchEnd])

                // Prepare CPU LigandGAData for batch k while GPU executes batch k-1!
                var gaData = [LigandGAData?]()
                gaData.reserveCapacity(batch.count)
                for (localIdx, entry) in batch.enumerated() {
                    let mol = Molecule(name: entry.name, atoms: entry.molecule.atoms, bonds: entry.molecule.bonds, title: entry.smiles)
                    gaData.append(dockingEngine.prepareLigandGA(mol, prepared: shortlistGeometry[batchStart + localIdx]))
                }
                let validData = gaData.compactMap { $0 }
                let validIndices = gaData.enumerated().compactMap { $0.element != nil ? $0.offset : nil }

                // Submit batch k on alternating double-buffer slot (0 / 1)
                let slot = batchIndex & 1
                let submitted = batchedGA.submitBatchedGA(
                    slot: slot,
                    ligands: validData,
                    gridSnapshot: snap,
                    populationSize: gaPopSize,
                    generations: gaGens,
                    localSearchSteps: 8
                )

                // Now collect batch k-1 (which ran on the other slot concurrently with CPU prep above)
                if let prev = inFlight {
                    let prevResults = await batchedGA.collectBatchedGA(prev.submitted, ligandCount: prev.validData.count)
                    appendCompletedBatch(prev, gaResults: prevResults)
                }

                inFlight = PendingGABatch(
                    batchStart: batchStart,
                    batchEnd: batchEnd,
                    batch: batch,
                    validData: validData,
                    validIndices: validIndices,
                    submitted: submitted
                )
                batchIndex += 1
                await Task.yield()
            }

            if let last = inFlight {
                let lastResults = await batchedGA.collectBatchedGA(last.submitted, ligandCount: last.validData.count)
                appendCompletedBatch(last, gaResults: lastResults)
            }
        } else {
            // Fallback: sequential GA docking per ligand
            for (i, entry) in shortlisted.enumerated() {
                if isCancelled { state = .idle; return }
                let mol = Molecule(name: entry.name, atoms: entry.molecule.atoms, bonds: entry.molecule.bonds, title: entry.smiles)
                let result = await dockSingleMolecule(mol, engine: dockingEngine, protein: protein, pocket: pocket)
                // Docked positions follow prepareLigandGeometry's heavy-atom order.
                let prepLig = shortlistGeometry[i]

                if let best = result {
                    allHits.append(ScreeningHit(
                        id: allHits.count, name: entry.name, smiles: entry.smiles,
                        bestEnergy: best.energy, compositeScore: best.energy,
                        bestPoseAtoms: best.transformedAtomPositions,
                        ligandAtoms: prepLig.heavyAtoms,
                        ligandBonds: prepLig.heavyBonds, descriptors: entry.descriptors,
                        prescreenEnergy: entry.prescreen?.energy, openMMEnergy: nil, admet: nil
                    ))
                } else if let prescore = entry.prescreen {
                    allHits.append(ScreeningHit(
                        id: allHits.count, name: entry.name, smiles: entry.smiles,
                        bestEnergy: prescore.energy, compositeScore: prescore.energy,
                        bestPoseAtoms: transformedPositions(for: prepLig.heavyAtoms, centroid: prepLig.centroid, prescore: prescore),
                        ligandAtoms: prepLig.heavyAtoms, ligandBonds: prepLig.heavyBonds,
                        descriptors: entry.descriptors, prescreenEnergy: prescore.energy,
                        openMMEnergy: nil, admet: nil
                    ))
                }
                if i % 10 == 0 {
                    state = .docking(current: i, total: shortlisted.count)
                    progress = 0.3 + Float(i) / Float(max(shortlisted.count, 1)) * 0.5
                }
            }
        }

        // Keep Vina screening scorer-pure by default; strain is optional product-side post-processing.
        if config.applyStrainPenalty {
            for i in 0..<allHits.count {
                if isCancelled { state = .idle; return }
                let hit = allHits[i]
                guard !hit.bestPoseAtoms.isEmpty else { continue }
                if let refE = RDKitBridge.mmffReferenceEnergy(smiles: hit.smiles),
                   let dockedE = RDKitBridge.mmffStrainEnergy(smiles: hit.smiles, heavyPositions: hit.bestPoseAtoms) {
                    let strain = Float(dockedE - refE)
                    allHits[i].strainEnergy = strain
                    if strain > 6.0 {
                        allHits[i].bestEnergy += 0.5 * (strain - 6.0)
                        allHits[i].compositeScore = allHits[i].bestEnergy
                    }
                }
            }
        }

        allHits.sort { $0.bestEnergy < $1.bestEnergy }

        if config.openMMRefineTopN > 0, config.pocketRefinement != .off {
            allHits = await refineTopHits(
                hits: allHits,
                protein: protein,
                pocket: pocket
            )
        }

        // GFN2-xTB refinement of top screening hits (optional, ~15ms/hit)
        if config.gfn2RefineTopN > 0 {
            let topN = min(config.gfn2RefineTopN, allHits.count)
            ActivityLog.shared.info("GFN2-xTB refining top \(topN) screening hits...", category: .dock)
            for i in 0..<topN {
                let atoms = allHits[i].ligandAtoms
                let positions = allHits[i].bestPoseAtoms
                guard atoms.count >= 2, positions.count == atoms.count else { continue }
                var dockedAtoms = atoms
                for j in 0..<dockedAtoms.count { dockedAtoms[j].position = positions[j] }
                let charge = atoms.reduce(0) { $0 + $1.formalCharge }
                if let result = try? await GFN2Refiner.computeEnergy(
                    atoms: dockedAtoms, totalCharge: charge, solvation: .water
                ), result.converged {
                    allHits[i].gfn2Energy = result.totalEnergy_kcal
                }
            }
            let refined = allHits.prefix(topN).filter { $0.gfn2Energy != nil }.count
            ActivityLog.shared.info("GFN2-xTB: \(refined)/\(topN) hits scored", category: .dock)
        }

        // Phase 4: ADMET filtering
        if config.admetFilter, let admet = admetPredictor {
            for i in 0..<min(1000, allHits.count) {
                allHits[i].admet = await admet.predict(smiles: allHits[i].smiles)
            }
        }

        hits = allHits
        progress = 1.0
        state = .complete(hits: allHits.count, total: total)
        let screenElapsed = CFAbsoluteTimeGetCurrent() - screenStartTime
        let bestScore = allHits.first?.compositeScore
        let bestScoreStr = bestScore.map { String(format: "%.2f", $0) } ?? "N/A"
        ActivityLog.shared.success(
            "Screening complete: \(allHits.count) hits from \(total) molecules in \(String(format: "%.1f", screenElapsed))s — best composite score: \(bestScoreStr)",
            category: .dock
        )
    }

    func cancel() {
        cancelToken.cancel()
    }

    private func prescreenPreparedLigands(
        _ entries: [PrescoredEntry],
        engine: DockingEngine,
        accelerator: BatchedDockingMetalAccelerator,
        gridSnapshot: DockingGridSnapshot
    ) async -> [PrescoredEntry] {
        guard !entries.isEmpty else { return entries }

        var output = entries
        let batchSize = 128

        for batchStart in stride(from: 0, to: entries.count, by: batchSize) {
            if isCancelled { break }

            let batchEnd = min(batchStart + batchSize, entries.count)
            let preparedLigands = entries[batchStart..<batchEnd].map {
                engine.prepareLigandGeometry(
                    Molecule(name: $0.name, atoms: $0.molecule.atoms, bonds: $0.molecule.bonds, title: $0.smiles, smiles: $0.smiles)
                )
            }

            let results = await accelerator.prescore(
                ligands: preparedLigands,
                gridSnapshot: gridSnapshot,
                posesPerLigand: max(config.batchedPosesPerLigand, 16)
            )

            for (offset, result) in results.enumerated() {
                output[batchStart + offset].prescreen = result
                output[batchStart + offset].preparedGeometry = preparedLigands[offset]
            }

            let completed = Float(batchEnd) / Float(entries.count)
            state = .docking(current: 0, total: entries.count)
            progress = 0.3 + completed * 0.1
            await Task.yield()
        }

        return output
    }

    private func shortlistForFlexibleDocking(from entries: [PrescoredEntry]) -> [PrescoredEntry] {
        guard !entries.isEmpty else { return [] }

        let sorted = entries.sorted {
            ($0.prescreen?.energy ?? .infinity) < ($1.prescreen?.energy ?? .infinity)
        }

        guard sorted.count > config.minimumGARefinementCount else { return sorted }

        let target = max(
            config.minimumGARefinementCount,
            Int(ceil(Float(sorted.count) * config.gaRefinementFraction))
        )
        let capped = min(sorted.count, max(1, min(target, config.gaRefinementMaxLigands)))
        return Array(sorted.prefix(capped))
    }

    private func refineTopHits(
        hits: [ScreeningHit],
        protein: Molecule,
        pocket: BindingPocket
    ) async -> [ScreeningHit] {
        guard !hits.isEmpty else { return hits }

        let refiner = OpenMMPocketRefiner.shared
        let backend = config.pocketRefinement
        guard backend == .metal || refiner.isAvailable else {
            ActivityLog.shared.info("OpenMM refinement skipped: \(refiner.availabilitySummary)", category: .dock)
            return hits
        }

        var refinedHits = hits
        let topN = min(config.openMMRefineTopN, refinedHits.count)
        ActivityLog.shared.info("Refining top \(topN) screening hits with \(backend.title) pocket minimization", category: .dock)
        let receptor = refiner.prepareReceptor(protein.atoms, center: pocket.center, halfExtent: pocket.size)
        // Keep GPU workspaces bounded and cancellation responsive, even for large libraries.
        let batchSize = backend == .metal ? 8 : 1
        for start in stride(from: 0, to: topN, by: batchSize) {
            if isCancelled { break }
            let poses = hits[start..<min(topN, start + batchSize)].map { hit in
                OpenMMPocketRefiner.ligandSites(
                    heavyAtoms: OpenMMPocketRefiner.unitedAtomHeavyAtoms(hit.ligandAtoms),
                    positions: hit.bestPoseAtoms
                )
            }
            let results = await refiner.refine(receptor: receptor, poses: poses, backend: backend)
            for (offset, result) in results.enumerated() {
                // Interaction energies are annotations only. Keep the docking ranking unchanged.
                refinedHits[start + offset].openMMEnergy = result?.interactionEnergyKcal
            }
        }

        return refinedHits
    }

    /// Dock a single molecule with reduced parameters (for speed).
    private func dockSingleMolecule(
        _ ligand: Molecule,
        engine: DockingEngine,
        protein: Molecule,
        pocket: BindingPocket
    ) async -> DockingResult? {
        var dockConfig = DockingConfig()
        dockConfig.populationSize = max(20, config.populationSize)
        dockConfig.numRuns = 1
        dockConfig.generationsPerRun = max(10, config.numGenerations)
        dockConfig.gridSpacing = config.gridSpacing
        dockConfig.enableFlexibility = true
        dockConfig.liveUpdateFrequency = max(config.numGenerations + 1, 999)
        dockConfig.localSearchFrequency = max(2, min(5, dockConfig.generationsPerRun / 4))

        let results = await engine.runDocking(ligand: ligand, pocket: pocket, config: dockConfig)
        return results.first
    }

    /// Export screening results as CSV.
    func exportCSV() -> String {
        var rows: [String] = ["Rank,Name,SMILES,Energy,StrainEnergy,PrescreenEnergy,OpenMMEnergy,Composite,MW,LogP,HBD,HBA,TPSA,RotBonds,Lipinski,DrugLikeness"]
        rows.reserveCapacity(hits.count + 1)
        for (i, hit) in hits.enumerated() {
            let desc = hit.descriptors
            let fields: [String] = [
                "\(i+1)",
                "\"\(hit.name)\"",
                "\"\(hit.smiles)\"",
                String(format: "%.2f", hit.bestEnergy),
                hit.strainEnergy.map { String(format: "%.2f", $0) } ?? "N/A",
                hit.prescreenEnergy.map { String(format: "%.2f", $0) } ?? "N/A",
                hit.openMMEnergy.map { String(format: "%.2f", $0) } ?? "N/A",
                String(format: "%.2f", hit.compositeScore),
                desc.map { String(format: "%.1f", $0.molecularWeight) } ?? "N/A",
                desc.map { String(format: "%.2f", $0.logP) } ?? "N/A",
                "\(desc?.hbd ?? 0)",
                "\(desc?.hba ?? 0)",
                desc.map { String(format: "%.1f", $0.tpsa) } ?? "N/A",
                "\(desc?.rotatableBonds ?? 0)",
                desc?.lipinski == true ? "Yes" : "No",
                hit.admet.map { String(format: "%.2f", $0.drugLikeness) } ?? "N/A"
            ]
            rows.append(fields.joined(separator: ","))
        }
        return rows.joined(separator: "\n") + "\n"
    }

    /// Export top hits as multi-molecule SDF with scores.
    func exportSDF(topN: Int = 100) -> String {
        let molecules = hits.prefix(topN).map { hit -> (name: String, atoms: [Atom], bonds: [Bond], properties: [String: String]) in
            var dockedAtoms = hit.ligandAtoms
            for index in 0..<min(dockedAtoms.count, hit.bestPoseAtoms.count) {
                dockedAtoms[index].position = hit.bestPoseAtoms[index]
            }

            var properties: [String: String] = [
                "Name": hit.name,
                "SMILES": hit.smiles,
                "Energy": String(format: "%.3f", hit.bestEnergy),
                "CompositeScore": String(format: "%.3f", hit.compositeScore)
            ]
            if let prescreenEnergy = hit.prescreenEnergy {
                properties["PrescreenEnergy"] = String(format: "%.3f", prescreenEnergy)
            }
            if let openMMEnergy = hit.openMMEnergy {
                properties["OpenMMEnergy"] = String(format: "%.3f", openMMEnergy)
            }
            return (hit.name, dockedAtoms, hit.ligandBonds, properties)
        }
        return SDFWriter.write(molecules: molecules)
    }
}

private func transformedPositions(
    for heavyAtoms: [Atom],
    centroid: SIMD3<Float>,
    prescore: BatchedDockingMetalAccelerator.PrescoreResult
) -> [SIMD3<Float>] {
    heavyAtoms.map { atom in
        prescore.rotation.act(atom.position - centroid) + prescore.translation
    }
}

final class BatchedDockingMetalAccelerator {
    struct PrescoreResult: Sendable {
        var energy: Float
        var translation: SIMD3<Float>
        var rotation: simd_quatf
        var stericEnergy: Float
        var hydrophobicEnergy: Float
        var hbondEnergy: Float
        var clashPenalty: Float
    }

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let initializePipeline: MTLComputePipelineState
    private let scorePipeline: MTLComputePipelineState
    private let reducePipeline: MTLComputePipelineState?

    // Persistent reusable buffers across prescreen batches
    private var ligandInfoBuf: MTLBuffer?
    private var ligandAtomBuf: MTLBuffer?
    private var poseBuf: MTLBuffer?
    private var bestOutBuf: MTLBuffer?

    init?(device: MTLDevice) {
        self.device = device
        guard let commandQueue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let initializeFunction = library.makeFunction(name: "initializeBatchScreenPoses"),
              let scoreFunction = library.makeFunction(name: "scoreBatchRigidPoses")
        else {
            return nil
        }

        self.commandQueue = commandQueue
        do {
            initializePipeline = try device.makeComputePipelineState(function: initializeFunction)
            scorePipeline = try device.makeComputePipelineState(function: scoreFunction)
            if let reduceFunc = library.makeFunction(name: "reduceBatchScreenBest") {
                reducePipeline = try device.makeComputePipelineState(function: reduceFunc)
            } else {
                reducePipeline = nil
            }
        } catch {
            return nil
        }
    }

    private func ensureBuffer(_ buf: inout MTLBuffer?, minBytes: Int) -> MTLBuffer? {
        let needed = max(minBytes, 64)
        if let existing = buf, existing.length >= needed { return existing }
        let grown = max(needed, (buf?.length ?? 0) * 2)
        buf = device.makeBuffer(length: grown, options: .storageModeShared)
        return buf
    }

    func prescore(
        ligands: [PreparedDockingLigand],
        gridSnapshot: DockingGridSnapshot,
        posesPerLigand: Int
    ) async -> [PrescoreResult?] {
        guard !ligands.isEmpty,
              let affinityBuf = gridSnapshot.vinaAffinityGridBuffer,
              let typeIdxBuf = gridSnapshot.vinaTypeIndexBuffer else {
            return Array(repeating: nil, count: ligands.count)
        }

        let clampedPosesPerLigand = max(posesPerLigand, 8)
        var ligandInfos: [BatchLigandInfo] = []
        var atomStorage: [DockLigandAtom] = []
        var sourceIndices: [Int] = []
        var results = [PrescoreResult?](repeating: nil, count: ligands.count)

        var poseStart: UInt32 = 0
        for (index, ligand) in ligands.enumerated() {
            let atomCount = ligand.gpuAtoms.count
            guard atomCount > 0, atomCount <= 128 else { continue }
            ligandInfos.append(BatchLigandInfo(
                atomStart: UInt32(atomStorage.count),
                atomCount: UInt32(atomCount),
                poseStart: poseStart,
                poseCount: UInt32(clampedPosesPerLigand)
            ))
            atomStorage.append(contentsOf: ligand.gpuAtoms)
            sourceIndices.append(index)
            poseStart += UInt32(clampedPosesPerLigand)
        }

        let totalPoses = Int(poseStart)
        guard !ligandInfos.isEmpty, totalPoses > 0 else { return results }

        let infoBytes = ligandInfos.count * MemoryLayout<BatchLigandInfo>.stride
        let atomBytes = atomStorage.count * MemoryLayout<DockLigandAtom>.stride
        let poseBytes = totalPoses * MemoryLayout<BatchScreenPose>.stride
        let bestBytes = ligandInfos.count * MemoryLayout<BatchScreenPose>.stride

        guard let ligandInfoBuffer = ensureBuffer(&ligandInfoBuf, minBytes: infoBytes),
              let ligandAtomBuffer = ensureBuffer(&ligandAtomBuf, minBytes: atomBytes),
              let poseBuffer = ensureBuffer(&poseBuf, minBytes: poseBytes),
              let bestBuffer = ensureBuffer(&bestOutBuf, minBytes: bestBytes),
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder()
        else {
            return results
        }

        ligandInfos.withUnsafeBytes { raw in
            if let base = raw.baseAddress { ligandInfoBuffer.contents().copyMemory(from: base, byteCount: raw.count) }
        }
        atomStorage.withUnsafeBytes { raw in
            if let base = raw.baseAddress { ligandAtomBuffer.contents().copyMemory(from: base, byteCount: raw.count) }
        }

        var params = BatchScreenParams(
            totalPoses: UInt32(totalPoses),
            posesPerLigand: UInt32(clampedPosesPerLigand),
            numLigands: UInt32(ligandInfos.count),
            seed: UInt32(Date().timeIntervalSinceReferenceDate.bitPattern & 0xffff_ffff)
        )
        let paramsLength = MemoryLayout<BatchScreenParams>.stride

        let threadWidth = 256
        let threadgroups = MTLSize(width: (totalPoses + threadWidth - 1) / threadWidth, height: 1, depth: 1)
        let threadsPerGroup = MTLSize(width: threadWidth, height: 1, depth: 1)

        // Single command buffer + single compute encoder: init → typed Vina score → GPU per-ligand argmin
        encoder.setComputePipelineState(initializePipeline)
        encoder.setBuffer(poseBuffer, offset: 0, index: 0)
        encoder.setBuffer(ligandInfoBuffer, offset: 0, index: 1)
        encoder.setBuffer(gridSnapshot.gridParamsBuffer, offset: 0, index: 2)
        encoder.setBytes(&params, length: paramsLength, index: 3)
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerGroup)

        encoder.setComputePipelineState(scorePipeline)
        encoder.setBuffer(poseBuffer, offset: 0, index: 0)
        encoder.setBuffer(ligandInfoBuffer, offset: 0, index: 1)
        encoder.setBuffer(ligandAtomBuffer, offset: 0, index: 2)
        encoder.setBuffer(affinityBuf, offset: 0, index: 3)
        encoder.setBuffer(typeIdxBuf, offset: 0, index: 4)
        encoder.setBuffer(gridSnapshot.gridParamsBuffer, offset: 0, index: 5)
        encoder.setBytes(&params, length: paramsLength, index: 6)
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerGroup)

        if let reducePipe = reducePipeline {
            encoder.setComputePipelineState(reducePipe)
            encoder.setBuffer(poseBuffer, offset: 0, index: 0)
            encoder.setBuffer(ligandInfoBuffer, offset: 0, index: 1)
            encoder.setBuffer(bestBuffer, offset: 0, index: 2)
            encoder.setBytes(&params, length: paramsLength, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: ligandInfos.count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }
        encoder.endEncoding()

        commandBuffer.commit()
        await commandBuffer.completed()
        // A faulted command buffer leaves poseBuffer undefined; report no prescore rather
        // than ranking ligands on garbage energies.
        guard commandBuffer.status == .completed else { return results }

        // Grid nodes span origin ... origin + (dims - 1) * spacing (gridUpperBound in DockingCommon.h).
        let dims = gridSnapshot.gridParams.dims
        let gridSize = SIMD3<Float>(
            Float(max(dims.x, 1) - 1),
            Float(max(dims.y, 1) - 1),
            Float(max(dims.z, 1) - 1)
        ) * gridSnapshot.gridParams.spacing
        let fallbackTranslation = gridSnapshot.gridParams.origin + gridSize * 0.5

        if reducePipeline != nil {
            let bestPtr = bestBuffer.contents().bindMemory(to: BatchScreenPose.self, capacity: ligandInfos.count)
            for (compressedIndex, sourceIndex) in sourceIndices.enumerated() {
                let best = bestPtr[compressedIndex]
                if best.energy.isFinite && best.energy < 1e9 {
                    results[sourceIndex] = PrescoreResult(
                        energy: best.energy,
                        translation: best.translation,
                        rotation: simd_quatf(ix: best.rotation.x, iy: best.rotation.y, iz: best.rotation.z, r: best.rotation.w),
                        stericEnergy: best.stericEnergy,
                        hydrophobicEnergy: best.hydrophobicEnergy,
                        hbondEnergy: best.hbondEnergy,
                        clashPenalty: best.clashPenalty
                    )
                } else {
                    results[sourceIndex] = PrescoreResult(
                        energy: 1_000_000,
                        translation: fallbackTranslation,
                        rotation: simd_quatf(angle: 0, axis: SIMD3<Float>(0, 0, 1)),
                        stericEnergy: 0,
                        hydrophobicEnergy: 0,
                        hbondEnergy: 0,
                        clashPenalty: 1_000_000
                    )
                }
            }
            return results
        }

        let poses = poseBuffer.contents().bindMemory(to: BatchScreenPose.self, capacity: totalPoses)
        var bestByLigand = [BatchScreenPose?](repeating: nil, count: ligandInfos.count)
        for poseIndex in 0..<totalPoses {
            let pose = poses[poseIndex]
            let ligandIndex = Int(pose.ligandIndex)
            guard ligandIndex < bestByLigand.count else { continue }
            if let best = bestByLigand[ligandIndex], best.energy <= pose.energy {
                continue
            }
            bestByLigand[ligandIndex] = pose
        }

        for (compressedIndex, sourceIndex) in sourceIndices.enumerated() {
            if let best = bestByLigand[compressedIndex] {
                results[sourceIndex] = PrescoreResult(
                    energy: best.energy,
                    translation: best.translation,
                    rotation: simd_quatf(ix: best.rotation.x, iy: best.rotation.y, iz: best.rotation.z, r: best.rotation.w),
                    stericEnergy: best.stericEnergy,
                    hydrophobicEnergy: best.hydrophobicEnergy,
                    hbondEnergy: best.hbondEnergy,
                    clashPenalty: best.clashPenalty
                )
            } else {
                results[sourceIndex] = PrescoreResult(
                    energy: 1_000_000,
                    translation: fallbackTranslation,
                    rotation: simd_quatf(angle: 0, axis: SIMD3<Float>(0, 0, 1)),
                    stericEnergy: 0,
                    hydrophobicEnergy: 0,
                    hbondEnergy: 0,
                    clashPenalty: 1_000_000
                )
            }
        }

        return results
    }
}

/// GPU-batched GA docking: runs the full genetic algorithm for multiple ligands simultaneously.
/// Uses persistent double-buffered Metal storage and encodes all generations into a single
/// MTLCommandBuffer + single MTLComputeCommandEncoder for maximum throughput.
final class BatchedGAAccelerator: @unchecked Sendable {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let scorePipeline: MTLComputePipelineState
    private let perturbPipeline: MTLComputePipelineState
    private let acceptPipeline: MTLComputePipelineState

    private struct BufferSlot {
        var atomBuf: MTLBuffer?
        var edgeBuf: MTLBuffer?
        var movBuf: MTLBuffer?
        var pairBuf: MTLBuffer?
        var infoBuf: MTLBuffer?
        var popBuf: MTLBuffer?
        var offBuf: MTLBuffer?
        var bestBuf: MTLBuffer?
    }
    private var slots: [BufferSlot] = [BufferSlot(), BufferSlot()]

    final class CommandBufferCompletion: @unchecked Sendable {
        private let lock = NSLock()
        private var finished = false
        private var waiters: [CheckedContinuation<Void, Never>] = []

        func signal() {
            lock.lock()
            finished = true
            let pending = waiters
            waiters.removeAll()
            lock.unlock()
            for cont in pending { cont.resume() }
        }

        func wait() async {
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                lock.lock()
                if finished {
                    lock.unlock()
                    cont.resume()
                } else {
                    waiters.append(cont)
                    lock.unlock()
                }
            }
        }
    }

    struct SubmittedBatch: @unchecked Sendable {
        let commandBuffer: MTLCommandBuffer
        let bestBuf: MTLBuffer
        let ligandCount: Int
        let popSize: Int
        let completion: CommandBufferCompletion
    }

    init?(device: MTLDevice) {
        self.device = device
        guard let queue = device.makeCommandQueue(),
              let lib = device.makeDefaultLibrary(),
              let scoreF = lib.makeFunction(name: "scorePosesBatched"),
              let perturbF = lib.makeFunction(name: "mcPerturbBatched"),
              let acceptF = lib.makeFunction(name: "metropolisAcceptBatched")
        else { return nil }
        self.commandQueue = queue
        do {
            scorePipeline = try device.makeComputePipelineState(function: scoreF)
            perturbPipeline = try device.makeComputePipelineState(function: perturbF)
            acceptPipeline = try device.makeComputePipelineState(function: acceptF)
        } catch { return nil }
    }

    struct BatchGAResult {
        var energy: Float
        var translation: SIMD3<Float>
        var rotation: simd_quatf
        var torsions: [Float]
    }

    private func ensureBuffer(_ buf: inout MTLBuffer?, minBytes: Int) -> MTLBuffer? {
        let needed = max(minBytes, 64)
        if let existing = buf, existing.length >= needed { return existing }
        let grown = max(needed, (buf?.length ?? 0) * 2)
        buf = device.makeBuffer(length: grown, options: .storageModeShared)
        return buf
    }

    /// Asynchronously submit a batched GA job onto persistent double-buffer `slot` (0 or 1),
    /// encoding all generations into ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder.
    func submitBatchedGA(
        slot rawSlot: Int,
        ligands: [LigandGAData],
        gridSnapshot: DockingGridSnapshot,
        populationSize: Int = 32,
        generations: Int = 40,
        localSearchSteps: Int = 8,
        temperature: Float = 1.2
    ) -> SubmittedBatch? {
        guard !ligands.isEmpty,
              let affinityBuf = gridSnapshot.vinaAffinityGridBuffer,
              let typeIdxBuf = gridSnapshot.vinaTypeIndexBuffer
        else { return nil }

        let slotIdx = rawSlot & 1
        let popSize = max(populationSize, 8)
        let totalPoses = ligands.count * popSize

        // Flatten per-ligand data into contiguous GPU buffers
        var allAtoms = [DockLigandAtom]()
        var allEdges = [TorsionEdge]()
        var allMoving = [Int32]()
        var allPairs = [UInt32]()
        var infos = [BatchedGALigandInfo]()
        infos.reserveCapacity(ligands.count)

        for lig in ligands {
            // Keep edge.movingStart ligand-relative: scorePosesBatched offsets allMovingIndices by
            // info.movingIndicesStart before calling applyTorsions.
            let edges = lig.torsionEdges

            infos.append(BatchedGALigandInfo(
                atomStart: UInt32(allAtoms.count),
                atomCount: UInt32(lig.gpuAtoms.count),
                torsionEdgeStart: UInt32(allEdges.count),
                torsionEdgeCount: UInt32(min(lig.torsionEdges.count, 32)),
                movingIndicesStart: UInt32(allMoving.count),
                pairListStart: UInt32(allPairs.count),
                numPairs: UInt32(lig.pairList.count),
                referenceIntraEnergy: lig.referenceIntraEnergy,
                ligandRadius: lig.ligandRadius,
                movingIndicesCount: UInt32(lig.movingIndices.count),
                _pad0: 0, _pad1: 0
            ))
            allAtoms.append(contentsOf: lig.gpuAtoms)
            allEdges.append(contentsOf: edges)
            allMoving.append(contentsOf: lig.movingIndices)
            allPairs.append(contentsOf: lig.pairList)
        }

        if allEdges.isEmpty { allEdges.append(TorsionEdge(atom1: 0, atom2: 0, movingStart: 0, movingCount: 0)) }
        if allMoving.isEmpty { allMoving.append(0) }
        if allPairs.isEmpty { allPairs.append(0) }

        let poseStride = MemoryLayout<DockPose>.stride
        let poseBytes = totalPoses * poseStride

        guard let atomBuf = ensureBuffer(&slots[slotIdx].atomBuf, minBytes: allAtoms.count * MemoryLayout<DockLigandAtom>.stride),
              let edgeBuf = ensureBuffer(&slots[slotIdx].edgeBuf, minBytes: allEdges.count * MemoryLayout<TorsionEdge>.stride),
              let movBuf = ensureBuffer(&slots[slotIdx].movBuf, minBytes: allMoving.count * MemoryLayout<Int32>.stride),
              let pairBuf = ensureBuffer(&slots[slotIdx].pairBuf, minBytes: allPairs.count * MemoryLayout<UInt32>.stride),
              let infoBuf = ensureBuffer(&slots[slotIdx].infoBuf, minBytes: infos.count * MemoryLayout<BatchedGALigandInfo>.stride),
              let popBuf = ensureBuffer(&slots[slotIdx].popBuf, minBytes: poseBytes),
              let offBuf = ensureBuffer(&slots[slotIdx].offBuf, minBytes: poseBytes),
              let bestBuf = ensureBuffer(&slots[slotIdx].bestBuf, minBytes: poseBytes)
        else { return nil }

        allAtoms.withUnsafeBytes { if let p = $0.baseAddress { atomBuf.contents().copyMemory(from: p, byteCount: $0.count) } }
        allEdges.withUnsafeBytes { if let p = $0.baseAddress { edgeBuf.contents().copyMemory(from: p, byteCount: $0.count) } }
        allMoving.withUnsafeBytes { if let p = $0.baseAddress { movBuf.contents().copyMemory(from: p, byteCount: $0.count) } }
        allPairs.withUnsafeBytes { if let p = $0.baseAddress { pairBuf.contents().copyMemory(from: p, byteCount: $0.count) } }
        infos.withUnsafeBytes { if let p = $0.baseAddress { infoBuf.contents().copyMemory(from: p, byteCount: $0.count) } }

        // Initialize best buffer to infinity
        memset(bestBuf.contents(), 0, poseBytes)
        let bestPoses = bestBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
        for i in 0..<totalPoses { bestPoses[i].energy = .infinity }

        var batchParams = BatchedGAParams(
            numLigands: UInt32(ligands.count),
            populationSizePerLigand: UInt32(popSize),
            totalPoses: UInt32(totalPoses),
            generation: 0,
            localSearchSteps: UInt32(localSearchSteps),
            mutationRate: 0.3,
            crossoverRate: 0.6,
            translationStep: 0.8,
            rotationStep: 0.3,
            torsionStep: 0.5,
            mcTemperature: temperature,
            _pad0: 0
        )
        let paramsLength = MemoryLayout<BatchedGAParams>.stride

        let tgWidth = 256
        let tgSize = MTLSize(width: tgWidth, height: 1, depth: 1)
        let tgCount = MTLSize(width: (totalPoses + tgWidth - 1) / tgWidth, height: 1, depth: 1)

        // Random initial population: uniform translation in the search box, uniform random orientation (Shoemake)
        memset(popBuf.contents(), 0, poseBytes)
        let poses = popBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
        let center = gridSnapshot.gridParams.searchCenter
        let halfExtent = gridSnapshot.gridParams.searchHalfExtent
        var rng = SystemRandomNumberGenerator()
        for i in 0..<totalPoses {
            let u1 = Float.random(in: 0..<1, using: &rng)
            let u2 = Float.random(in: 0..<(2 * .pi), using: &rng)
            let u3 = Float.random(in: 0..<(2 * .pi), using: &rng)
            let sq1 = (1 - u1).squareRoot(), sq2 = u1.squareRoot()
            poses[i].rotation = SIMD4<Float>(sq1 * sin(u2), sq1 * cos(u2), sq2 * sin(u3), sq2 * cos(u3))
            poses[i].translation = center + SIMD3<Float>(
                Float.random(in: -1...1, using: &rng),
                Float.random(in: -1...1, using: &rng),
                Float.random(in: -1...1, using: &rng)
            ) * halfExtent
            poses[i].numTorsions = Int32(min(ligands[i / popSize].torsionEdges.count, 32))
            poses[i].energy = .infinity
        }

        // Encode ALL generations into ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder
        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return nil }

        for gen in 0..<generations {
            batchParams.generation = UInt32(gen)

            // 1. Perturb
            enc.setComputePipelineState(perturbPipeline)
            enc.setBuffer(offBuf, offset: 0, index: 0)
            enc.setBuffer(popBuf, offset: 0, index: 1)
            enc.setBytes(&batchParams, length: paramsLength, index: 2)
            enc.setBuffer(gridSnapshot.gridParamsBuffer, offset: 0, index: 3)
            enc.setBuffer(infoBuf, offset: 0, index: 4)
            enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)

            // 2. Score
            enc.setComputePipelineState(scorePipeline)
            enc.setBuffer(offBuf, offset: 0, index: 0)
            enc.setBuffer(atomBuf, offset: 0, index: 1)
            enc.setBuffer(affinityBuf, offset: 0, index: 2)
            enc.setBuffer(typeIdxBuf, offset: 0, index: 3)
            enc.setBuffer(gridSnapshot.gridParamsBuffer, offset: 0, index: 4)
            enc.setBytes(&batchParams, length: paramsLength, index: 5)
            enc.setBuffer(edgeBuf, offset: 0, index: 6)
            enc.setBuffer(movBuf, offset: 0, index: 7)
            enc.setBuffer(pairBuf, offset: 0, index: 8)
            enc.setBuffer(infoBuf, offset: 0, index: 9)
            enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)

            // 3. Accept
            enc.setComputePipelineState(acceptPipeline)
            enc.setBuffer(popBuf, offset: 0, index: 0)
            enc.setBuffer(offBuf, offset: 0, index: 1)
            enc.setBuffer(bestBuf, offset: 0, index: 2)
            enc.setBytes(&batchParams, length: paramsLength, index: 3)
            enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        }

        enc.endEncoding()
        let completion = CommandBufferCompletion()
        cb.addCompletedHandler { _ in completion.signal() }
        cb.commit()
        return SubmittedBatch(commandBuffer: cb, bestBuf: bestBuf, ligandCount: ligands.count, popSize: popSize, completion: completion)
    }

    private func extractBestPoses(from submitted: SubmittedBatch) -> [BatchGAResult?] {
        let ligandCount = submitted.ligandCount
        let popSize = submitted.popSize
        let totalPoses = ligandCount * popSize
        var results = [BatchGAResult?](repeating: nil, count: ligandCount)
        guard submitted.commandBuffer.status == .completed else { return results }

        let bestResults = submitted.bestBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
        for ligIdx in 0..<ligandCount {
            var bestE: Float = .infinity
            var bestPoseIdx = -1
            let start = ligIdx * popSize
            for p in 0..<popSize {
                let e = bestResults[start + p].energy
                if e < bestE { bestE = e; bestPoseIdx = start + p }
            }
            guard bestPoseIdx >= 0, bestE < 1e9 else { continue }
            let bp = bestResults[bestPoseIdx]
            var torsions = [Float]()
            withUnsafePointer(to: bp.torsions) { ptr in
                ptr.withMemoryRebound(to: Float.self, capacity: 32) { buf in
                    for t in 0..<min(Int(bp.numTorsions), 32) { torsions.append(buf[t]) }
                }
            }
            results[ligIdx] = BatchGAResult(
                energy: bp.energy,
                translation: bp.translation,
                rotation: simd_quatf(ix: bp.rotation.x, iy: bp.rotation.y, iz: bp.rotation.z, r: bp.rotation.w),
                torsions: torsions
            )
        }
        return results
    }

    func collectBatchedGA(_ submitted: SubmittedBatch?, ligandCount: Int) async -> [BatchGAResult?] {
        guard let submitted else { return Array(repeating: nil, count: ligandCount) }
        await submitted.completion.wait()
        return extractBestPoses(from: submitted)
    }
}

final class OpenMMPocketRefiner: Sendable {
    struct RefinementResult: Sendable {
        var interactionEnergyKcal: Float
        var refinedHeavyAtomPositions: [SIMD3<Float>]
        var backend: PocketRefinement
    }

    static let shared = OpenMMPocketRefiner()

    // Positional restraints in kJ/(mol nm²). DrusML1 uses the same stiffness
    // to estimate the initial response of a receptor atom to the ligand.
    static let pocketK: Float = 600
    static let backboneK: Float = 8000
    private static let backboneAtomNames: Set<String> = ["N", "CA", "C", "O", "OXT"]

    var isAvailable: Bool { druse_openmm_available() }
    var availabilitySummary: String {
        isAvailable ? "Native C++ OpenMM available" : "OpenMM not compiled (DRUSE_HAS_OPENMM not set)"
    }

    private init() {}

    /// The heavy atoms of `atoms`, in order, as united atoms: each carries the partial charges of the
    /// hydrogens bonded to it (the nearest heavy atom of the same residue within 1.3 Å), and each residue's
    /// charges are then shifted evenly so the residue keeps its integer formal charge. The OpenMM model is
    /// heavy-atom only; dropping hydrogens (explicit ones, or the implicit-H share RDKit's Gasteiger leaves
    /// out of heavy-atom charges) gave a prepared receptor a spurious net charge of about −180 e, and the
    /// unscreened Coulomb term then dominated the interaction energy (+5000 kcal/mol) and distorted the pocket.
    static func unitedAtomHeavyAtoms(_ atoms: [Atom]) -> [Atom] {
        var heavy: [Atom] = []
        var heavyByResidue: [Atom.ResidueKey: [Int]] = [:]
        for atom in atoms where atom.element != .H {
            heavyByResidue[Atom.ResidueKey(atom), default: []].append(heavy.count)
            heavy.append(atom)
        }
        let bondCutoffSq: Float = 1.3 * 1.3
        for hydrogen in atoms where hydrogen.element == .H && hydrogen.charge.isFinite {
            let candidates = heavyByResidue[Atom.ResidueKey(hydrogen)] ?? []
            let nearest = candidates.min {
                simd_distance_squared(heavy[$0].position, hydrogen.position) < simd_distance_squared(heavy[$1].position, hydrogen.position)
            }
            guard let nearest, simd_distance_squared(heavy[nearest].position, hydrogen.position) <= bondCutoffSq else { continue }
            heavy[nearest].charge += hydrogen.charge
        }
        var formalChargeOfResidue: [Atom.ResidueKey: Int] = [:]
        for atom in atoms { formalChargeOfResidue[Atom.ResidueKey(atom), default: 0] += atom.formalCharge }
        for (residue, members) in heavyByResidue {
            let partial = members.reduce(Float(0)) { $0 + (heavy[$1].charge.isFinite ? heavy[$1].charge : 0) }
            let shift = (Float(formalChargeOfResidue[residue] ?? 0) - partial) / Float(members.count)
            for index in members {
                heavy[index].charge = (heavy[index].charge.isFinite ? heavy[index].charge : 0) + shift
            }
        }
        return heavy
    }

    // MARK: - Native C++ OpenMM Refinement

    struct PreparedReceptor: Sendable {
        let atoms: [DruseOpenMMAtom]
        let bonds: [DruseOpenMMBond]
    }

    // Consecutive DrusML1 scoring and minimization share the same fixed
    // receptor. Its parameters depend only on the source atoms and the box.
    @MainActor private var lastReceptor: (source: [Atom], center: SIMD3<Float>,
                                         size: SIMD3<Float>, parameters: PreparedReceptor)?

    @MainActor
    private func receptor(for protein: Molecule, pocket: BindingPocket) -> PreparedReceptor {
        if let cached = lastReceptor,
           cached.center == pocket.center, cached.size == pocket.size,
           cached.source.isTriviallyIdentical(to: protein.atoms) {
            return cached.parameters
        }
        let parameters = prepareReceptor(protein.atoms, center: pocket.center, halfExtent: pocket.size)
        lastReceptor = (protein.atoms, pocket.center, pocket.size, parameters)
        return parameters
    }

    func prepareReceptor(_ atoms: [Atom], center pocketCenter: SIMD3<Float>,
                         halfExtent pocketHalfExtent: SIMD3<Float>) -> PreparedReceptor {
        let heavyProteinAtoms = Self.unitedAtomHeavyAtoms(atoms)
        let pocketRadius = max(pocketHalfExtent.x, max(pocketHalfExtent.y, pocketHalfExtent.z)) + 4.0
        let pocketRadiusSq = pocketRadius * pocketRadius

        // Build protein atom array
        var cAtoms: [DruseOpenMMAtom] = []
        for atom in heavyProteinAtoms {
            // Only mobile sidechains inside the pocket use pocketK; backbone atoms
            // always keep backboneK so ligand forces cannot hinge carbonyl O into N.
            let dx = atom.position.x - pocketCenter.x
            let dy = atom.position.y - pocketCenter.y
            let dz = atom.position.z - pocketCenter.z
            let nameUpper = atom.name.trimmingCharacters(in: .whitespaces).uppercased()
            let isBackbone = !atom.isHetAtom && Self.backboneAtomNames.contains(nameUpper)
            let isPocket = !isBackbone && (dx * dx + dy * dy + dz * dz) <= pocketRadiusSq

            cAtoms.append(DruseOpenMMAtom(
                x: atom.position.x,
                y: atom.position.y,
                z: atom.position.z,
                charge: abs(atom.charge) > 0.0001 ? atom.charge : Float(atom.formalCharge),
                sigmaNm: Self.ljSigmaNm(for: atom),
                epsilonKJ: Self.ljEpsilonKJ(for: atom),
                mass: atom.element.mass,
                atomicNum: Int32(atom.element.rawValue),
                isPocket: isPocket
            ))
        }

        var cBonds: [DruseOpenMMBond] = []
        let bondCutoffSq: Float = 1.9 * 1.9
        // The bond rule only considers the same chain and residue numbers at most one apart.
        var residueIndices: [String: [Int: [Int]]] = [:]
        for (i, atom) in heavyProteinAtoms.enumerated() {
            residueIndices[atom.chainID, default: [:]][atom.residueSeq, default: []].append(i)
        }
        for (i, ai) in heavyProteinAtoms.enumerated() {
            guard let chain = residueIndices[ai.chainID] else { continue }
            let candidates = ((ai.residueSeq - 1)...(ai.residueSeq + 1)).flatMap { chain[$0] ?? [] }
            for j in candidates.sorted() where j > i {
                let aj = heavyProteinAtoms[j]
                let dSq = simd_distance_squared(ai.position, aj.position)
                if dSq < bondCutoffSq && dSq > 0.5 * 0.5 {
                    let lengthNm = sqrtf(dSq) / 10.0  // Å → nm
                    cBonds.append(DruseOpenMMBond(
                        atom1: Int32(i),
                        atom2: Int32(j),
                        lengthNm: lengthNm
                    ))
                }
            }
        }

        return PreparedReceptor(atoms: cAtoms, bonds: cBonds)
    }

    /// Never splice input coordinates into a truncated pose. The position and
    /// parameter arrays must describe the same heavy atoms in the same order.
    static func ligandSites(heavyAtoms: [Atom], positions: [SIMD3<Float>]) -> [DruseOpenMMLigandSite] {
        guard positions.count == heavyAtoms.count,
              positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else { return [] }
        return zip(heavyAtoms, positions).map { atom, position in
            DruseOpenMMLigandSite(
                x: position.x / 10, y: position.y / 10, z: position.z / 10,
                charge: abs(atom.charge) > 0.0001 ? atom.charge : Float(atom.formalCharge),
                sigmaNm: ljSigmaNm(for: atom), epsilonKJ: ljEpsilonKJ(for: atom)
            )
        }
    }

    struct Inputs: Sendable {
        let receptor: PreparedReceptor
        let sites: [[DruseOpenMMLigandSite]]
    }

    /// The docking pipeline, DrusML1 prediction and the training reference
    /// share exactly the same atom order, charges and force-field parameters.
    @MainActor
    func inputs(protein: Molecule, ligand: Molecule, pocket: BindingPocket,
                poses: some Collection<DockingResult>) -> Inputs {
        let charged = DockingEngine.ligandWithDockingCharges(ligand)
        let heavy = Self.unitedAtomHeavyAtoms(charged.atoms)
        return Inputs(
            receptor: receptor(for: protein, pocket: pocket),
            sites: poses.map { Self.ligandSites(heavyAtoms: heavy, positions: $0.transformedAtomPositions) }
        )
    }

    /// The array stays aligned with the caller's ranking, including invalid poses.
    func refine(receptor: PreparedReceptor, poses: [[DruseOpenMMLigandSite]],
                backend: PocketRefinement) async -> [RefinementResult?] {
        guard backend != .off, !receptor.atoms.isEmpty, !poses.isEmpty else {
            return Array(repeating: nil, count: poses.count)
        }
        // Both Metal synchronization and OpenMM minimization must stay off the main thread.
        return await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                continuation.resume(returning: Self.solve(receptor: receptor, poses: poses, backend: backend))
            }
        }
    }

    private static func solve(receptor: PreparedReceptor, poses: [[DruseOpenMMLigandSite]],
                              backend: PocketRefinement) -> [RefinementResult?] {
        var output = [RefinementResult?](repeating: nil, count: poses.count)
        let indices = poses.indices.filter { !poses[$0].isEmpty }
        guard !indices.isEmpty else { return output }

        let n = Int32(receptor.atoms.count), nb = Int32(receptor.bonds.count)
        let iterations: Int32 = 250
        var results = [UnsafeMutablePointer<DruseOpenMMResult>?](repeating: nil, count: indices.count)
        if backend == .metal {
            var sites: [DruseOpenMMLigandSite] = []
            var offsets: [Int32] = [0]
            for i in indices {
                sites.append(contentsOf: poses[i])
                offsets.append(Int32(sites.count))
            }
            druse_metal_refine_batch(receptor.atoms, n, receptor.bonds, nb, sites, offsets, Int32(indices.count),
                                     pocketK, backboneK, iterations, &results, nil)
        }

        for (slot, index) in indices.enumerated() {
            var result = results[slot]
            let actualBackend: PocketRefinement = result == nil ? .openmm : .metal
            if result == nil {
                if backend == .metal {
                    Task { @MainActor in
                        ActivityLog.shared.warn("Metal pocket minimization unavailable or unconverged for pose \(index + 1), retrying with OpenMM", category: .dock)
                    }
                }
                result = druse_openmm_refine(receptor.atoms, n, receptor.bonds, nb,
                                             poses[index], Int32(poses[index].count), pocketK, backboneK, iterations)
            }
            defer { druse_free_openmm_result(result) }
            guard let result else { continue }
            let value = result.pointee
            guard value.success else {
                let message = withUnsafeBytes(of: value.errorMessage) { buf in
                    String(cString: buf.baseAddress!.assumingMemoryBound(to: CChar.self))
                }
                Task { @MainActor in ActivityLog.shared.warn("OpenMM refinement failed: \(message)", category: .dock) }
                continue
            }
            guard value.atomCount == n, value.interactionEnergyKcal.isFinite,
                  let x = value.refinedPositionsX, let y = value.refinedPositionsY, let z = value.refinedPositionsZ else { continue }
            let positions = receptor.atoms.indices.map { SIMD3<Float>(x[$0], y[$0], z[$0]) }
            guard positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
                Task { @MainActor in ActivityLog.shared.warn("Pocket minimization returned invalid coordinates", category: .dock) }
                continue
            }
            output[index] = RefinementResult(interactionEnergyKcal: value.interactionEnergyKcal,
                                             refinedHeavyAtomPositions: positions, backend: actualBackend)
        }
        return output
    }

    // MARK: - LJ Parameters

    private static func ljSigmaNm(for atom: Atom) -> Float {
        let sigmaAngstrom = max(1.2, (atom.element.vdwRadius * 2.0) / 1.122462)
        return sigmaAngstrom / 10.0
    }

    private static func ljEpsilonKJ(for atom: Atom) -> Float {
        switch atom.element {
        case .C:  return 0.45
        case .N:  return 0.30
        case .O:  return 0.35
        case .S, .P: return 0.75
        case .F, .Cl, .Br: return 0.65
        case .Mg, .Ca, .Mn, .Fe, .Zn, .Cu, .Ni, .Co: return 0.15
        default:  return 0.25
        }
    }

}
