// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

extension ProteinPreparation {

    struct ReconstructionReport: Sendable {
        var heavyAtomsAdded: Int = 0
        var hydrogensAdded: Int = 0
        var networkReport: HBondNetworkOptimizer.NetworkReport?
    }

    private struct ReconstructionResidueKey: Hashable {
        let chainID: String
        let residueSeq: Int
        let insertionCode: String
        let residueName: String
        let isHetAtom: Bool

        var lookupKey: ResidueLookupKey {
            ResidueLookupKey(chainID: chainID, residueSeq: residueSeq,
                             insertionCode: insertionCode, residueName: residueName)
        }
    }

    /// Residue identity used to collect a residue's atom indices (HETATM flag ignored).
    private struct ResidueLookupKey: Hashable {
        let chainID: String
        let residueSeq: Int
        let insertionCode: String
        let residueName: String

        init(chainID: String, residueSeq: Int, insertionCode: String, residueName: String) {
            self.chainID = chainID
            self.residueSeq = residueSeq
            self.insertionCode = insertionCode
            self.residueName = residueName
        }

        init(atom: Atom) {
            self.init(
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                insertionCode: ProteinPreparation.normalizedInsertionCode(atom),
                residueName: ProteinResidueTemplateStore.normalizeAtomName(atom.residueName)
            )
        }
    }

    private static func normalizedInsertionCode(_ atom: Atom) -> String {
        atom.insertionCode.trimmingCharacters(in: .whitespaces)
    }

    /// Atom indices per residue, built once so per-residue lookups are O(1)
    /// instead of an O(N) scan of the whole structure for every residue.
    private static func residueIndexMap(atoms: [Atom]) -> [ResidueLookupKey: [Int]] {
        var map: [ResidueLookupKey: [Int]] = [:]
        for index in atoms.indices {
            map[ResidueLookupKey(atom: atoms[index]), default: []].append(index)
        }
        return map
    }

    private struct OverlayTransform {
        let rotation: simd_float3x3
        let movingCenter: SIMD3<Float>
        let referenceCenter: SIMD3<Float>

        func apply(_ point: SIMD3<Float>) -> SIMD3<Float> {
            (rotation * (point - movingCenter)) + referenceCenter
        }
    }

    static func completePhase23(
        atoms: [Atom],
        bonds: [Bond],
        pH: Float = 7.4,
        polarOnly: Bool = false,
        device: MTLDevice? = nil,
        extraRebuiltResidueKeys: Set<String> = []
    ) -> (atoms: [Atom], bonds: [Bond], report: ReconstructionReport, protonation: [Protonation.ResiduePrediction]) {
        let logSync = { (msg: String) in
            _ = Task { @MainActor in ActivityLog.shared.debug(msg, category: .prep) }
        }

        logSync("[Phase2] Reconstructing heavy atoms (\(atoms.count) input)...")
        let reconstructed = reconstructMissingHeavyAtoms(atoms: atoms, bonds: bonds)
        let allRebuiltKeys = reconstructed.sidechainRebuiltResidueKeys.union(extraRebuiltResidueKeys)
        var addedResidueKeys = allRebuiltKeys
        if reconstructed.addedAtomCount > 0 {
            for idx in atoms.count..<reconstructed.atoms.count {
                let a = reconstructed.atoms[idx]
                addedResidueKeys.insert(FASPRSidechainPacker.residueKey(
                    chainID: a.chainID, residueSeq: a.residueSeq, insertionCode: a.insertionCode
                ))
            }
        }
        logSync("[Phase2] Reconstruction done: \(reconstructed.atoms.count) atoms (+\(reconstructed.addedAtomCount) added)")

        // Phase 2b: FASPR sidechain packing (rebuilt missing sidechains + newly built loop residues)
        var workAtoms = reconstructed.atoms
        var workBonds = reconstructed.bonds
        if DunbrackRotamerLibrary.shared.isLoaded && !allRebuiltKeys.isEmpty {
            logSync("[Phase2b] FASPR sidechain packing (\(allRebuiltKeys.count) rebuilt/loop residues)...")
            // Only residues whose sidechain was rebuilt from templates or built as a missing loop
            // are repacked; crystal sidechain conformations (incl. the binding site) are kept as-is.
            let packed = FASPRSidechainPacker.packSidechains(
                atoms: workAtoms,
                bonds: workBonds,
                device: device,
                onlyIncomplete: true,
                reconstructedResidueKeys: allRebuiltKeys
            )
            workAtoms = packed.atoms
            workBonds = packed.bonds
            logSync("[Phase2b] Packing done: \(packed.report.residuesPacked) residues in \(String(format: "%.0f", packed.report.elapsedMs))ms")
        }

        // Phase 2c: Localized preparation minimization (only needed when heavy atoms were
        // reconstructed/repacked). Restrict to the 8 Å active / 16 Å shell around rebuilt/added
        // atoms so crystal sidechains far from the edit are untouched, and keep crystal backbone
        // heavy atoms fixed in place.
        if (!addedResidueKeys.isEmpty),
           let dev = device, let minimizer = PreparationMinimizer(device: dev) {
            let fullRegions: [PreparationMinimizer.AtomRegion] = workAtoms.map { atom in
                if atom.element == .H { return .hydrogen }
                let resKey = FASPRSidechainPacker.residueKey(
                    chainID: atom.chainID,
                    residueSeq: atom.residueSeq,
                    insertionCode: atom.insertionCode
                )
                let name = ProteinResidueTemplateStore.normalizeAtomName(atom.name)
                if name == "N" || name == "CA" || name == "C" || name == "O" {
                    return .backbone
                }
                if addedResidueKeys.contains(resKey) {
                    return .reconstructed
                }
                return .existingSidechain
            }

            let seedPositions = workAtoms.indices
                .filter { fullRegions[$0] == .reconstructed }
                .map { workAtoms[$0].position }
            if !seedPositions.isEmpty {
                let activeRadiusSq: Float = 8.0 * 8.0
                let shellRadiusSq: Float = 16.0 * 16.0
                var localToGlobal: [Int] = []
                var localIsActive: [Bool] = []
                var localRegions: [PreparationMinimizer.AtomRegion] = []
                var globalToLocal = [Int: Int]()

                // Fast AABB prefilter around all seed atoms before checking per-seed distances.
                var seedMin = SIMD3<Float>(repeating: .infinity)
                var seedMax = SIMD3<Float>(repeating: -.infinity)
                for sp in seedPositions {
                    seedMin = simd_min(seedMin, sp)
                    seedMax = simd_max(seedMax, sp)
                }
                let pad = SIMD3<Float>(repeating: 16.0)
                let boxMin = seedMin - pad
                let boxMax = seedMax + pad

                for i in workAtoms.indices {
                    let p = workAtoms[i].position
                    if p.x < boxMin.x || p.y < boxMin.y || p.z < boxMin.z ||
                       p.x > boxMax.x || p.y > boxMax.y || p.z > boxMax.z {
                        continue
                    }
                    var minDistSq: Float = .infinity
                    for sp in seedPositions {
                        let d2 = simd_distance_squared(p, sp)
                        if d2 < minDistSq {
                            minDistSq = d2
                            if minDistSq <= activeRadiusSq { break }
                        }
                    }
                    if minDistSq <= shellRadiusSq {
                        let isActive = minDistSq <= activeRadiusSq
                        globalToLocal[i] = localToGlobal.count
                        localToGlobal.append(i)
                        localIsActive.append(isActive)
                        localRegions.append(isActive ? fullRegions[i] : .backbone)
                    }
                }

                if !localToGlobal.isEmpty {
                    let localAtoms = localToGlobal.map { workAtoms[$0] }
                    var localBonds: [Bond] = []
                    localBonds.reserveCapacity(localAtoms.count * 2)
                    for b in workBonds {
                        if let la = globalToLocal[b.atomIndex1], let lb = globalToLocal[b.atomIndex2] {
                            localBonds.append(Bond(id: localBonds.count, atomIndex1: la, atomIndex2: lb,
                                                   order: b.order, isRotatable: b.isRotatable))
                        }
                    }
                    logSync("[Phase2c] Localized preparation minimization (\(localAtoms.count)/\(workAtoms.count) atoms around \(seedPositions.count) rebuilt)...")
                    let result = minimizer.minimize(
                        input: PreparationMinimizer.MinimizationInput(
                            atoms: localAtoms,
                            bonds: localBonds,
                            atomRegions: localRegions
                        ),
                        maxIterations: 100
                    )
                    for localIdx in 0..<min(result.positions.count, localToGlobal.count)
                        where localIsActive[localIdx] && localRegions[localIdx] != .backbone {
                        workAtoms[localToGlobal[localIdx]].position = result.positions[localIdx]
                    }
                    logSync("[Phase2c] Minimization done: E=\(String(format: "%.1f", result.finalEnergy)) kcal/mol, \(result.iterations) iterations, converged=\(result.converged)")
                }
            }
        }

        logSync("[Phase2] Predicting protonation states at pH \(pH)...")
        let protonation = Protonation.predictResidueStates(
            atoms: workAtoms,
            bonds: workBonds,
            pH: pH
        )
        logSync("[Phase2] Protonation: \(protonation.count) predictions")

        let chargedAtoms = Protonation.applyProtonation(atoms: workAtoms, predictions: protonation)

        logSync("[Phase3] Adding template hydrogens (\(chargedAtoms.count) atoms, polarOnly=\(polarOnly))...")
        let hydrogenated = addTemplateHydrogens(
            atoms: chargedAtoms,
            bonds: workBonds,
            pH: pH,
            predictions: protonation,
            polarOnly: polarOnly
        )
        logSync("[Phase3] Hydrogens added: \(hydrogenated.atoms.count) atoms (+\(hydrogenated.addedAtomCount) H)")

        // Phase 4: H-bond network optimization (rotamer search, flips, water orientation, scoring)
        logSync("[Phase4] H-bond network optimization (\(hydrogenated.atoms.count) atoms)...")
        let network = HBondNetworkOptimizer.optimizeNetwork(
            atoms: hydrogenated.atoms,
            bonds: hydrogenated.bonds,
            predictions: protonation,
            device: device
        )
        logSync("[Phase4] Network done: \(network.report.moveableGroups) groups, \(network.report.cliques) cliques")

        var report = ReconstructionReport(
            heavyAtomsAdded: reconstructed.addedAtomCount,
            hydrogensAdded: hydrogenated.addedAtomCount
        )
        report.networkReport = network.report

        return (
            atoms: network.atoms,
            bonds: network.bonds,
            report: report,
            protonation: network.predictions
        )
    }

    /// Canonical bond key for O(1) lookup. Encodes two atom indices as a single UInt64.
    private static func bondKey(_ a: Int, _ b: Int) -> UInt64 {
        let lo = UInt64(min(a, b))
        let hi = UInt64(max(a, b))
        return (hi << 32) | lo
    }

    /// - Returns: `sidechainRebuiltResidueKeys` holds `FASPRSidechainPacker.residueKey`
    ///   keys of residues that received at least one new sidechain heavy atom.
    static func reconstructMissingHeavyAtoms(
        atoms: [Atom],
        bonds: [Bond]
    ) -> (atoms: [Atom], bonds: [Bond], addedAtomCount: Int, sidechainRebuiltResidueKeys: Set<String>) {
        var workingAtoms = atoms
        // For recognized atoms of one standard residue the CCD defines connectivity.
        // Distance perception can add spurious bonds in folded or incomplete side chains.
        var workingBonds: [Bond] = []
        var bondIndices: [UInt64: Int] = [:]
        for bond in bonds {
            let a = atoms[bond.atomIndex1], b = atoms[bond.atomIndex2]
            if a.element != .H, b.element != .H, a.residueSeq == b.residueSeq,
               ResidueLookupKey(atom: a) == ResidueLookupKey(atom: b),
               let template = ProteinResidueReferenceTemplateStore.template(for: a.residueName),
               let lhs = template.atom(named: a.name), let rhs = template.atom(named: b.name),
               !template.bondedAtomNames(to: lhs.atomName).contains(rhs.atomName) {
                continue
            }
            let index = workingBonds.count
            bondIndices[bondKey(bond.atomIndex1, bond.atomIndex2)] = index
            workingBonds.append(Bond(id: index, atomIndex1: bond.atomIndex1, atomIndex2: bond.atomIndex2,
                                     order: bond.order, isRotatable: bond.isRotatable))
        }
        var addedAtomCount = 0
        var sidechainRebuiltResidueKeys: Set<String> = []

        let residueOrder = residueKeys(in: workingAtoms)
        let externalBondedAtoms = externalBondedAtomNamesByResidue(atoms: workingAtoms, bonds: workingBonds)
        var residueAtomIndices = residueIndexMap(atoms: workingAtoms)

        for residueKey in residueOrder {
            guard let template = ProteinResidueReferenceTemplateStore.template(for: residueKey.residueName) else {
                continue
            }

            let atomIndices = atomIndexMap(
                indices: residueAtomIndices[residueKey.lookupKey, default: []],
                atoms: workingAtoms,
                template: template
            )
            let filteredAtomNames = template.filteredAtomNames(
                externalBondedAtoms: externalBondedAtoms[residueKey, default: []],
                includeHydrogens: false
            )

            let anchorNames = filteredAtomNames.filter { atomIndices[$0] != nil }
            guard let transform = overlayTransform(
                template: template,
                anchorNames: anchorNames,
                atomIndices: atomIndices,
                atoms: workingAtoms
            ) else {
                continue
            }

            for atomName in filteredAtomNames {
                guard atomIndices[atomName] == nil,
                      let atomTemplate = template.atom(named: atomName),
                      !atomTemplate.isHydrogen else {
                    continue
                }

                residueAtomIndices[residueKey.lookupKey, default: []].append(workingAtoms.count)
                workingAtoms.append(Atom(
                    id: workingAtoms.count,
                    element: atomTemplate.element,
                    position: transform.apply(atomTemplate.idealPosition),
                    name: atomTemplate.atomName,
                    residueName: residueKey.residueName,
                    residueSeq: residueKey.residueSeq,
                    chainID: residueKey.chainID,
                    formalCharge: atomTemplate.formalCharge,
                    isHetAtom: residueKey.isHetAtom,
                    insertionCode: residueKey.insertionCode
                ))
                addedAtomCount += 1
                // CCD pdbx_backbone_atom_flag marks N/CA/C/O/OXT; anything else is sidechain.
                if !atomTemplate.isBackbone {
                    sidechainRebuiltResidueKeys.insert(FASPRSidechainPacker.residueKey(
                        chainID: residueKey.chainID,
                        residueSeq: residueKey.residueSeq,
                        insertionCode: residueKey.insertionCode
                    ))
                }
            }

            let refreshedAtomIndices = atomIndexMap(
                indices: residueAtomIndices[residueKey.lookupKey, default: []],
                atoms: workingAtoms,
                template: template
            )
            for bondTemplate in template.bonds {
                guard let atomIndex1 = refreshedAtomIndices[bondTemplate.atomName1],
                      let atomIndex2 = refreshedAtomIndices[bondTemplate.atomName2],
                      workingAtoms[atomIndex1].element != .H,
                      workingAtoms[atomIndex2].element != .H else {
                    continue
                }

                let key = bondKey(atomIndex1, atomIndex2)
                if let index = bondIndices[key] {
                    workingBonds[index].order = bondTemplate.order
                    continue
                }
                bondIndices[key] = workingBonds.count
                workingBonds.append(Bond(
                    id: workingBonds.count,
                    atomIndex1: atomIndex1,
                    atomIndex2: atomIndex2,
                    order: bondTemplate.order
                ))
            }
        }

        return (workingAtoms, workingBonds, addedAtomCount, sidechainRebuiltResidueKeys)
    }

    /// Builds a pre-computed adjacency list from bonds, for O(1) neighbor lookup per atom.
    static func buildAdjacencyList(atomCount: Int, bonds: [Bond]) -> [[Int]] {
        var adj = [[Int]](repeating: [], count: atomCount)
        for bond in bonds {
            adj[bond.atomIndex1].append(bond.atomIndex2)
            adj[bond.atomIndex2].append(bond.atomIndex1)
        }
        return adj
    }

    static func addTemplateHydrogens(
        atoms: [Atom],
        bonds: [Bond],
        pH: Float = 7.4,
        predictions: [Protonation.ResiduePrediction]? = nil,
        polarOnly: Bool = false
    ) -> (atoms: [Atom], bonds: [Bond], addedAtomCount: Int) {
        let protonation = predictions ?? Protonation.predictResidueStates(
            atoms: atoms,
            bonds: bonds,
            pH: pH
        )
        let stripped = removeProteinAndCapHydrogens(atoms: atoms, bonds: bonds)

        var workingAtoms = stripped.atoms
        var workingBonds = stripped.bonds
        var addedAtomCount = 0

        // Tier 3: Pre-build adjacency list for O(degree) neighbor lookups instead of O(B) scans
        var adjacency = buildAdjacencyList(atomCount: workingAtoms.count, bonds: workingBonds)

        let residueOrder = residueKeys(in: workingAtoms)
        let externalBondedAtoms = externalBondedAtomNamesByResidue(atoms: workingAtoms, bonds: workingBonds)
        var residueAtomIndices = residueIndexMap(atoms: workingAtoms)
        let predictionMap = Dictionary(uniqueKeysWithValues: protonation.map {
            ("\($0.chainID):\($0.residueSeq):\($0.insertionCode):\($0.residueName)", $0)
        })

        for residueKey in residueOrder {
            guard let template = ProteinResidueReferenceTemplateStore.template(for: residueKey.residueName) else {
                continue
            }

            let residueExternalBondedAtoms = externalBondedAtoms[residueKey, default: []]
            let atomIndices = atomIndexMap(
                indices: residueAtomIndices[residueKey.lookupKey, default: []],
                atoms: workingAtoms,
                template: template
            )
            let anchorNames = template.filteredAtomNames(
                externalBondedAtoms: residueExternalBondedAtoms,
                includeHydrogens: false
            ).filter { atomIndices[$0] != nil }

            guard let transform = overlayTransform(
                template: template,
                anchorNames: anchorNames,
                atomIndices: atomIndices,
                atoms: workingAtoms
            ) else {
                continue
            }

            let residuePrefix = "\(residueKey.chainID):\(residueKey.residueSeq):\(residueKey.insertionCode)"
            let directPrediction = predictionMap["\(residuePrefix):\(residueKey.residueName)"]
            let nTermPrediction = predictionMap["\(residuePrefix):*N-term*"]
            let cTermPrediction = predictionMap["\(residuePrefix):*C-term*"]
            let freeNTerminus = !residueExternalBondedAtoms.contains("N")
            let freeCTerminus = !residueExternalBondedAtoms.contains("C")
            // Each managed parent has an explicit hydrogen budget, including zero
            // for a cystine sulfur whose titration site was excluded.
            var remainingHydrogens = Dictionary(uniqueKeysWithValues:
                Protonation.managedSideChainAtoms(for: residueKey.residueName).map { ($0, 0) })
            if freeCTerminus {
                remainingHydrogens["O"] = 0
                remainingHydrogens["OXT"] = 0
            }
            for prediction in [directPrediction, freeCTerminus ? cTermPrediction : nil,
                               freeNTerminus ? nTermPrediction : nil].compactMap({ $0 }) {
                remainingHydrogens.merge(prediction.hydrogenCounts) { _, predicted in predicted }
            }

            let filteredTemplateAtomNames = template.filteredAtomNames(
                externalBondedAtoms: residueExternalBondedAtoms,
                includeHydrogens: true
            )

            for atomName in filteredTemplateAtomNames {
                guard let atomTemplate = template.atom(named: atomName),
                      atomTemplate.isHydrogen else {
                    continue
                }

                let parentAtomName = template.bondedAtomNames(to: atomTemplate.atomName).first(where: { candidate in
                    template.atom(named: candidate)?.isHydrogen == false
                })
                guard let parentAtomName,
                      let parentAtomIndex = atomIndices[parentAtomName] else {
                    continue
                }

                // In polar-only mode, skip hydrogens bonded to carbon
                if polarOnly && workingAtoms[parentAtomIndex].element == .C {
                    continue
                }

                if let count = remainingHydrogens[parentAtomName] {
                    guard count > 0 else { continue }
                    remainingHydrogens[parentAtomName] = count - 1
                }

                let hydrogenIndex = workingAtoms.count
                var hPosition = localHydrogenPosition(
                    hydrogenTemplate: atomTemplate,
                    parentAtomName: parentAtomName,
                    template: template,
                    atomIndices: atomIndices,
                    atoms: workingAtoms,
                    adjacency: adjacency,
                    fallbackTransform: transform
                )

                // Guard against non-finite positions from degenerate geometry
                if !hPosition.x.isFinite || !hPosition.y.isFinite || !hPosition.z.isFinite {
                    let parentPos = workingAtoms[parentAtomIndex].position
                    hPosition = parentPos + SIMD3<Float>(0, 1.0, 0)
                }

                // Guard against unreasonable bond lengths (> 5 Å from parent)
                let bondLen = simd_distance(hPosition, workingAtoms[parentAtomIndex].position)
                if bondLen > 5.0 {
                    let parentPos = workingAtoms[parentAtomIndex].position
                    // Tier 3: Use adjacency list for O(degree) neighbor lookup
                    let neighborPositions = parentAtomIndex < adjacency.count
                        ? adjacency[parentAtomIndex].map { workingAtoms[$0].position }
                        : bondedNeighborPositions(of: parentAtomIndex, atoms: workingAtoms, bonds: workingBonds)
                    hPosition = placeHydrogenLike(on: parentPos, awayFrom: neighborPositions, distance: 1.0)
                }

                residueAtomIndices[residueKey.lookupKey, default: []].append(hydrogenIndex)
                workingAtoms.append(Atom(
                    id: hydrogenIndex,
                    element: .H,
                    position: hPosition,
                    name: atomTemplate.atomName,
                    residueName: residueKey.residueName,
                    residueSeq: residueKey.residueSeq,
                    chainID: residueKey.chainID,
                    isHetAtom: residueKey.isHetAtom,
                    insertionCode: residueKey.insertionCode
                ))
                workingBonds.append(Bond(
                    id: workingBonds.count,
                    atomIndex1: parentAtomIndex,
                    atomIndex2: hydrogenIndex,
                    order: .single
                ))
                // Maintain adjacency list for newly added atoms
                adjacency.append([parentAtomIndex])  // hydrogenIndex's neighbors
                if parentAtomIndex < adjacency.count - 1 {
                    adjacency[parentAtomIndex].append(hydrogenIndex)
                }
                addedAtomCount += 1
            }

            if freeNTerminus, remainingHydrogens["N", default: 0] > 0, let nitrogenIndex = atomIndices["N"] {
                let existingHydrogenNames = Set(residueAtomIndices[residueKey.lookupKey, default: []].map { index in
                    ProteinResidueTemplateStore.normalizeAtomName(workingAtoms[index].name)
                })
                if let extraHydrogenName = nextTerminalHydrogenName(existingHydrogenNames: existingHydrogenNames) {
                    let extraHydrogenIndex = workingAtoms.count
                    // Tier 3: Use adjacency list for O(degree) neighbor lookup
                    let nitrogenNeighborPositions = nitrogenIndex < adjacency.count
                        ? adjacency[nitrogenIndex].map { workingAtoms[$0].position }
                        : bondedNeighborPositions(of: nitrogenIndex, atoms: workingAtoms, bonds: workingBonds)
                    let position = placeHydrogenLike(
                        on: workingAtoms[nitrogenIndex].position,
                        awayFrom: nitrogenNeighborPositions,
                        distance: 1.01
                    )
                    residueAtomIndices[residueKey.lookupKey, default: []].append(extraHydrogenIndex)
                    workingAtoms.append(Atom(
                        id: extraHydrogenIndex,
                        element: .H,
                        position: position,
                        name: extraHydrogenName,
                        residueName: residueKey.residueName,
                        residueSeq: residueKey.residueSeq,
                        chainID: residueKey.chainID,
                        isHetAtom: residueKey.isHetAtom,
                        insertionCode: residueKey.insertionCode
                    ))
                    workingBonds.append(Bond(
                        id: workingBonds.count,
                        atomIndex1: nitrogenIndex,
                        atomIndex2: extraHydrogenIndex,
                        order: .single
                    ))
                    // Maintain adjacency list
                    adjacency.append([nitrogenIndex])
                    if nitrogenIndex < adjacency.count - 1 {
                        adjacency[nitrogenIndex].append(extraHydrogenIndex)
                    }
                    addedAtomCount += 1
                }
            }
        }

        // Place hydrogens on retained water molecules (HOH / WAT / DOD / H2O) that lack them,
        // using ideal TIP3P geometry (r(O-H) = 0.9572 Å, ∠H-O-H = 104.52°); HBondNetworkOptimizer
        // subsequently optimizes their 3D orientations against nearby acceptors/donors.
        let waterNames: Set<String> = ["HOH", "WAT", "DOD", "H2O"]
        let initialCount = workingAtoms.count
        var waterResidueOxygenIndices: [(oIdx: Int, existingHCount: Int)] = []
        var waterSeen = Set<ResidueLookupKey>()
        for index in 0..<initialCount {
            let atom = workingAtoms[index]
            let resName = ProteinResidueTemplateStore.normalizeAtomName(atom.residueName)
            guard waterNames.contains(resName), atom.element == .O else { continue }
            let key = ResidueLookupKey(atom: atom)
            guard waterSeen.insert(key).inserted else { continue }
            let hCount = (index < adjacency.count ? adjacency[index] : []).filter {
                workingAtoms[$0].element == .H
            }.count
            if hCount < 2 {
                waterResidueOxygenIndices.append((index, hCount))
            }
        }

        if !waterResidueOxygenIndices.isEmpty {
            let ohLen: Float = 0.9572
            let hohAngle: Float = 104.52 * .pi / 180.0
            let cosAngle = cos(hohAngle)
            let sinAngle = sin(hohAngle)

            for (oIdx, existingHCount) in waterResidueOxygenIndices {
                let oAtom = workingAtoms[oIdx]
                let oPos = oAtom.position
                let needCount = 2 - existingHCount
                let dir1 = SIMD3<Float>(1, 0, 0)
                let dir2 = SIMD3<Float>(cosAngle, sinAngle, 0)
                let hOffsets = [dir1 * ohLen, dir2 * ohLen]
                let hNames = ["H1", "H2"]

                for k in (2 - needCount)..<2 {
                    let hIdx = workingAtoms.count
                    workingAtoms.append(Atom(
                        id: hIdx,
                        element: .H,
                        position: oPos + hOffsets[k],
                        name: hNames[k],
                        residueName: oAtom.residueName,
                        residueSeq: oAtom.residueSeq,
                        chainID: oAtom.chainID,
                        isHetAtom: oAtom.isHetAtom,
                        insertionCode: oAtom.insertionCode
                    ))
                    workingBonds.append(Bond(
                        id: workingBonds.count,
                        atomIndex1: oIdx,
                        atomIndex2: hIdx,
                        order: .single
                    ))
                    adjacency.append([oIdx])
                    if oIdx < adjacency.count - 1 {
                        adjacency[oIdx].append(hIdx)
                    }
                    addedAtomCount += 1
                }
            }
        }

        return (workingAtoms, workingBonds, addedAtomCount)
    }

    private static func removeProteinAndCapHydrogens(
        atoms: [Atom],
        bonds: [Bond]
    ) -> (atoms: [Atom], bonds: [Bond]) {
        let retainedIndices = atoms.indices.filter { index in
            let atom = atoms[index]
            guard atom.element == .H || ProteinResidueTemplateStore.normalizeAtomName(atom.name).hasPrefix("H") else {
                return true
            }
            let residueName = ProteinResidueTemplateStore.normalizeAtomName(atom.residueName)
            return ProteinResidueReferenceTemplateStore.template(for: residueName) == nil
        }
        return remapSubstructure(atoms: atoms, bonds: bonds, selectedIndices: retainedIndices)
    }

    private static func residueKeys(in atoms: [Atom]) -> [ReconstructionResidueKey] {
        var orderedKeys: [ReconstructionResidueKey] = []
        var seen: Set<ReconstructionResidueKey> = []

        for atom in atoms {
            let residueName = ProteinResidueTemplateStore.normalizeAtomName(atom.residueName)
            guard ProteinResidueReferenceTemplateStore.template(for: residueName) != nil else {
                continue
            }

            let key = ReconstructionResidueKey(
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                insertionCode: normalizedInsertionCode(atom),
                residueName: residueName,
                isHetAtom: atom.isHetAtom
            )
            if seen.insert(key).inserted {
                orderedKeys.append(key)
            }
        }

        return orderedKeys.sorted { lhs, rhs in
            if lhs.chainID != rhs.chainID {
                return lhs.chainID < rhs.chainID
            }
            if lhs.residueSeq != rhs.residueSeq {
                return lhs.residueSeq < rhs.residueSeq
            }
            if lhs.insertionCode != rhs.insertionCode {
                return lhs.insertionCode < rhs.insertionCode
            }
            return lhs.residueName < rhs.residueName
        }
    }

    private static func atomIndexMap(
        indices: [Int],
        atoms: [Atom],
        template: ProteinResidueReferenceTemplateStore.Template
    ) -> [String: Int] {
        var map: [String: Int] = [:]
        for index in indices {
            let normalizedName = ProteinResidueTemplateStore.normalizeAtomName(atoms[index].name)
            let canonicalName = template.canonicalAtomName(normalizedName)
            map[canonicalName] = index
        }
        return map
    }

    private static func externalBondedAtomNamesByResidue(
        atoms: [Atom],
        bonds: [Bond]
    ) -> [ReconstructionResidueKey: Set<String>] {
        var result: [ReconstructionResidueKey: Set<String>] = [:]

        for bond in bonds {
            let atom1 = atoms[bond.atomIndex1]
            let atom2 = atoms[bond.atomIndex2]

            let residueKey1 = ReconstructionResidueKey(
                chainID: atom1.chainID,
                residueSeq: atom1.residueSeq,
                insertionCode: normalizedInsertionCode(atom1),
                residueName: ProteinResidueTemplateStore.normalizeAtomName(atom1.residueName),
                isHetAtom: atom1.isHetAtom
            )
            let residueKey2 = ReconstructionResidueKey(
                chainID: atom2.chainID,
                residueSeq: atom2.residueSeq,
                insertionCode: normalizedInsertionCode(atom2),
                residueName: ProteinResidueTemplateStore.normalizeAtomName(atom2.residueName),
                isHetAtom: atom2.isHetAtom
            )

            guard residueKey1 != residueKey2 else { continue }
            result[residueKey1, default: []].insert(ProteinResidueTemplateStore.normalizeAtomName(atom1.name))
            result[residueKey2, default: []].insert(ProteinResidueTemplateStore.normalizeAtomName(atom2.name))
        }

        return result
    }

    private static func overlayTransform(
        template: ProteinResidueReferenceTemplateStore.Template,
        anchorNames: [String],
        atomIndices: [String: Int],
        atoms: [Atom]
    ) -> OverlayTransform? {
        guard !anchorNames.isEmpty else { return nil }

        var referencePoints: [SIMD3<Float>] = []
        var movingPoints: [SIMD3<Float>] = []
        referencePoints.reserveCapacity(anchorNames.count)
        movingPoints.reserveCapacity(anchorNames.count)

        for atomName in anchorNames {
            guard let atomIndex = atomIndices[atomName],
                  let atomTemplate = template.atom(named: atomName) else {
                continue
            }
            referencePoints.append(atoms[atomIndex].position)
            movingPoints.append(atomTemplate.idealPosition)
        }

        guard !referencePoints.isEmpty, referencePoints.count == movingPoints.count else {
            return nil
        }

        let referenceCenter = centroid(of: referencePoints)
        let movingCenter = centroid(of: movingPoints)
        let rotation = bestFitRotation(referencePoints: referencePoints, movingPoints: movingPoints)
        return OverlayTransform(rotation: rotation, movingCenter: movingCenter, referenceCenter: referenceCenter)
    }

    private static func centroid(of points: [SIMD3<Float>]) -> SIMD3<Float> {
        points.reduce(SIMD3<Float>.zero, +) / Float(points.count)
    }

    private static func bestFitRotation(
        referencePoints: [SIMD3<Float>],
        movingPoints: [SIMD3<Float>]
    ) -> simd_float3x3 {
        if referencePoints.count <= 1 {
            return matrix_identity_float3x3
        }

        let referenceCenter = centroid(of: referencePoints)
        let movingCenter = centroid(of: movingPoints)
        var covariance = simd_float3x3()

        for (referencePoint, movingPoint) in zip(referencePoints, movingPoints) {
            let x = referencePoint - referenceCenter
            let y = movingPoint - movingCenter
            covariance[0, 0] += y.x * x.x
            covariance[0, 1] += y.x * x.y
            covariance[0, 2] += y.x * x.z
            covariance[1, 0] += y.y * x.x
            covariance[1, 1] += y.y * x.y
            covariance[1, 2] += y.y * x.z
            covariance[2, 0] += y.z * x.x
            covariance[2, 1] += y.z * x.y
            covariance[2, 2] += y.z * x.z
        }

        let mxx = covariance[0, 0]
        let mxy = covariance[0, 1]
        let mxz = covariance[0, 2]
        let myx = covariance[1, 0]
        let myy = covariance[1, 1]
        let myz = covariance[1, 2]
        let mzx = covariance[2, 0]
        let mzy = covariance[2, 1]
        let mzz = covariance[2, 2]
        let trace = mxx + myy + mzz

        let rows: [SIMD4<Float>] = [
            SIMD4(trace, myz - mzy, mzx - mxz, mxy - myx),
            SIMD4(myz - mzy, mxx - myy - mzz, mxy + myx, mzx + mxz),
            SIMD4(mzx - mxz, mxy + myx, -mxx + myy - mzz, myz + mzy),
            SIMD4(mxy - myx, mzx + mxz, myz + mzy, -mxx - myy + mzz)
        ]

        // Horn's optimal rotation is the eigenvector of the LARGEST (most positive)
        // eigenvalue. Plain power iteration converges to the largest |λ| instead,
        // which can be a strongly negative eigenvalue (e.g. a ± pair for coplanar
        // anchors). Shift by the Frobenius norm (≥ spectral radius) so every
        // eigenvalue is non-negative and the wanted one dominates, then square
        // repeatedly (M^(2^k)) to converge to the dominant eigenvector's projector.
        let frobenius = rows.reduce(Float(0)) { $0 + simd_length_squared($1) }.squareRoot()
        var shifted = simd_float4x4(rows: rows) + simd_float4x4(diagonal: SIMD4<Float>(repeating: frobenius))
        for _ in 0..<16 {
            shifted = shifted * shifted
            let scale = max(simd_length(shifted.columns.0), simd_length(shifted.columns.1),
                            simd_length(shifted.columns.2), simd_length(shifted.columns.3))
            guard scale > 1e-20 else { return matrix_identity_float3x3 }
            shifted = shifted * (1 / scale)
        }
        let columns = [shifted.columns.0, shifted.columns.1, shifted.columns.2, shifted.columns.3]
        guard let quaternion = columns.max(by: { simd_length_squared($0) < simd_length_squared($1) }),
              simd_length_squared(quaternion) > 1e-12 else {
            return matrix_identity_float3x3
        }

        return rotationMatrix(from: quaternion)
    }

    private static func rotationMatrix(from quaternion: SIMD4<Float>) -> simd_float3x3 {
        let normalized = quaternion / max(simd_length(quaternion), 1e-8)
        let w = normalized.x
        let x = normalized.y
        let y = normalized.z
        let z = normalized.w

        return simd_float3x3(rows: [
            SIMD3<Float>(
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w)
            ),
            SIMD3<Float>(
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w)
            ),
            SIMD3<Float>(
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y)
            )
        ])
    }

    private static func nextTerminalHydrogenName(existingHydrogenNames: Set<String>) -> String? {
        for candidate in ["H2", "H3"] where !existingHydrogenNames.contains(candidate) {
            return candidate
        }
        return nil
    }

    private static func containsBond(
        _ atomIndex1: Int,
        _ atomIndex2: Int,
        bonds: [Bond]
    ) -> Bool {
        bonds.contains {
            ($0.atomIndex1 == atomIndex1 && $0.atomIndex2 == atomIndex2) ||
            ($0.atomIndex1 == atomIndex2 && $0.atomIndex2 == atomIndex1)
        }
    }

    private static func bondedNeighborPositions(
        of atomIndex: Int,
        atoms: [Atom],
        bonds: [Bond]
    ) -> [SIMD3<Float>] {
        bonds.compactMap { bond in
            if bond.atomIndex1 == atomIndex {
                return atoms[bond.atomIndex2].position
            }
            if bond.atomIndex2 == atomIndex {
                return atoms[bond.atomIndex1].position
            }
            return nil
        }
    }

    /// Place a hydrogen using internal coordinate reconstruction (NERF algorithm,
    /// as used by Reduce). Computes bond length, bond angle, and dihedral from
    /// the template ideal geometry, then reconstructs the position using the
    /// actual parent/reference atom positions. This correctly handles arbitrary
    /// sidechain conformations (chi angles) because each H's position is computed
    /// from the actual local geometry rather than a rigid overlay.
    private static func localHydrogenPosition(
        hydrogenTemplate: ProteinResidueReferenceTemplateStore.AtomTemplate,
        parentAtomName: String,
        template: ProteinResidueReferenceTemplateStore.Template,
        atomIndices: [String: Int],
        atoms: [Atom],
        adjacency: [[Int]],
        fallbackTransform: OverlayTransform
    ) -> SIMD3<Float> {
        guard let parentIndex = atomIndices[parentAtomName],
              let parentTemplate = template.atom(named: parentAtomName) else {
            let pos = fallbackTransform.apply(hydrogenTemplate.idealPosition)
            guard pos.x.isFinite && pos.y.isFinite && pos.z.isFinite else {
                return SIMD3<Float>(0, 1, 0)  // degenerate transform
            }
            return pos
        }

        let parentPos = atoms[parentIndex].position
        let parentIdeal = parentTemplate.idealPosition
        let hIdeal = hydrogenTemplate.idealPosition
        let bondLength = simd_distance(hIdeal, parentIdeal)

        // Peptide backbone amide H: place in the C(prev)–N–CA sp² plane bisecting the
        // exterior angle so H is trans to the preceding carbonyl O rather than using the
        // template's arbitrary φ dihedral.
        if parentAtomName == "N",
           let caIndex = atomIndices["CA"],
           parentIndex < adjacency.count {
            let parentKey = ResidueLookupKey(atom: atoms[parentIndex])
            if let prevCIndex = adjacency[parentIndex].first(where: { nbr in
                let a = atoms[nbr]
                return a.element == .C && ResidueLookupKey(atom: a) != parentKey
            }) {
                let toPrevC = atoms[prevCIndex].position - parentPos
                let toCA = atoms[caIndex].position - parentPos
                let l1 = simd_length(toPrevC), l2 = simd_length(toCA)
                if l1 > 1e-6 && l2 > 1e-6 {
                    let bisector = -(toPrevC / l1 + toCA / l2)
                    let bl = simd_length(bisector)
                    if bl > 1e-4 {
                        return parentPos + (bisector / bl) * bondLength
                    }
                }
            }
        }

        // Collect all heavy neighbors of parent that exist in the actual structure
        let parentHeavyNeighbors = template.bondedAtomNames(to: parentAtomName)
            .filter { template.atom(named: $0)?.isHydrogen == false }
        let availableNeighbors = parentHeavyNeighbors.filter { atomIndices[$0] != nil }

        guard let angleRefName = availableNeighbors.first,
              let angleRefIndex = atomIndices[angleRefName],
              let angleRefTemplate = template.atom(named: angleRefName) else {
            // No reference — place opposite to whatever heavy neighbors exist
            let neighborPositions = parentHeavyNeighbors.compactMap { name -> SIMD3<Float>? in
                guard let idx = atomIndices[name] else { return nil }
                return atoms[idx].position
            }
            return placeHydrogenLike(on: parentPos, awayFrom: neighborPositions, distance: bondLength)
        }

        let angleRefPos = atoms[angleRefIndex].position
        let angleRefIdeal = angleRefTemplate.idealPosition
        let bondAngle = computeAngle(hIdeal, parentIdeal, angleRefIdeal)

        // Strategy 1: use another parent neighbor as dihedral reference (most reliable —
        // all atoms are in the same residue so they're always available)
        for siblingName in availableNeighbors where siblingName != angleRefName {
            guard let siblingIndex = atomIndices[siblingName],
                  let siblingTemplate = template.atom(named: siblingName) else { continue }
            let torsion = computeDihedral(siblingTemplate.idealPosition, angleRefIdeal, parentIdeal, hIdeal)
            return nerfPlace(
                dihedralRef: atoms[siblingIndex].position,
                angleRef: angleRefPos,
                parent: parentPos,
                bondLength: bondLength,
                bondAngle: bondAngle,
                torsion: torsion
            )
        }

        // Strategy 2: use a neighbor of angleRef (grandparent) as dihedral reference
        let angleRefNeighbors = template.bondedAtomNames(to: angleRefName)
            .filter { $0 != parentAtomName && template.atom(named: $0)?.isHydrogen == false }
        for grandparentName in angleRefNeighbors {
            guard let grandparentIndex = atomIndices[grandparentName],
                  let grandparentTemplate = template.atom(named: grandparentName) else { continue }
            let torsion = computeDihedral(grandparentTemplate.idealPosition, angleRefIdeal, parentIdeal, hIdeal)
            return nerfPlace(
                dihedralRef: atoms[grandparentIndex].position,
                angleRef: angleRefPos,
                parent: parentPos,
                bondLength: bondLength,
                bondAngle: bondAngle,
                torsion: torsion
            )
        }

        // Last resort: correct bond length and angle but arbitrary dihedral
        let prVec = angleRefPos - parentPos
        let prLen = simd_length(prVec)
        guard prLen > 1e-6 else {
            return placeHydrogenLike(on: parentPos, awayFrom: [], distance: bondLength)
        }
        let pr = prVec / prLen
        let perp = arbitraryPerpendicular(to: pr)
        return parentPos + bondLength * (-pr * cosf(bondAngle) + perp * sinf(bondAngle))
    }

    // MARK: - NERF Internal Coordinate Placement

    /// Compute angle at vertex b (in radians).
    private static func computeAngle(
        _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>
    ) -> Float {
        let ba = simd_normalize(a - b)
        let bc = simd_normalize(c - b)
        return acosf(max(-1.0, min(1.0, simd_dot(ba, bc))))
    }

    /// Compute dihedral angle A-B-C-D (in radians).
    private static func computeDihedral(
        _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>
    ) -> Float {
        let b1 = b - a
        let b2 = c - b
        let b3 = d - c
        let n1 = simd_cross(b1, b2)
        let n2 = simd_cross(b2, b3)
        let b2n = simd_normalize(b2)
        return atan2f(simd_dot(simd_cross(n1, n2), b2n), simd_dot(n1, n2))
    }

    /// NERF algorithm: place atom D given atoms A (dihedral ref), B (angle ref),
    /// C (parent). bondAngle = angle(B, C, D) at vertex C.
    /// torsion = dihedral(A, B, C, D).
    private static func nerfPlace(
        dihedralRef a: SIMD3<Float>,
        angleRef b: SIMD3<Float>,
        parent c: SIMD3<Float>,
        bondLength: Float,
        bondAngle: Float,
        torsion: Float
    ) -> SIMD3<Float> {
        let cbVec = c - b
        let cbLen = simd_length(cbVec)
        guard cbLen > 1e-6 else {
            // Parent and angle reference are coincident — fall back to arbitrary placement
            return c + SIMD3<Float>(0, bondLength, 0)
        }
        let bc = cbVec / cbLen
        let ba = b - a
        let crossBaBc = simd_cross(ba, bc)
        let crossLen = simd_length(crossBaBc)

        // If A, B, C are collinear, pick an arbitrary perpendicular
        let n: SIMD3<Float>
        if crossLen < 1e-6 {
            n = arbitraryPerpendicular(to: bc)
        } else {
            n = crossBaBc / crossLen
        }
        let m = simd_cross(n, bc)

        let dx = -bondLength * cosf(bondAngle)
        let dy = bondLength * sinf(bondAngle) * cosf(torsion)
        let dz = bondLength * sinf(bondAngle) * sinf(torsion)

        let result = c + bc * dx + m * dy + n * dz

        // Guard against NaN/Inf from degenerate geometry
        guard result.x.isFinite && result.y.isFinite && result.z.isFinite else {
            return c + SIMD3<Float>(0, bondLength, 0)
        }
        return result
    }

    /// Return an arbitrary unit vector perpendicular to the given vector.
    private static func arbitraryPerpendicular(to v: SIMD3<Float>) -> SIMD3<Float> {
        let candidate: SIMD3<Float> = abs(v.x) < 0.9
            ? SIMD3<Float>(1, 0, 0)
            : SIMD3<Float>(0, 1, 0)
        return simd_normalize(simd_cross(v, candidate))
    }

    private static func placeHydrogenLike(
        on center: SIMD3<Float>,
        awayFrom neighbors: [SIMD3<Float>],
        distance: Float
    ) -> SIMD3<Float> {
        if neighbors.isEmpty {
            return center + SIMD3<Float>(0, distance, 0)
        }

        let average = neighbors.reduce(SIMD3<Float>.zero) { partial, neighbor in
            partial + (neighbor - center)
        } / Float(neighbors.count)

        let length = simd_length(average)
        if length < 1e-6 {
            return center + SIMD3<Float>(0, distance, 0)
        }

        return center + (-average / length) * distance
    }
}
