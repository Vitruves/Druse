// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

enum ProteinPreparation {

    struct ChainBreak: Sendable {
        fileprivate let previous: ResidueRecord
        fileprivate let next: ResidueRecord
        var chainID: String { previous.chainID }
        var previousResidueSeq: Int { previous.residueSeq }
        var nextResidueSeq: Int { next.residueSeq }
        let carbonNitrogenDistance: Float
        let missingResidueCount: Int
        let isCapped: Bool
    }

    enum WaterPolicy: Sendable {
        case keepAll
        case removeAll
        case keepNearby(centers: [SIMD3<Float>], radius: Float)
    }

    struct CleanupOptions: Sendable {
        var removeNonStandardResidues: Bool = true
        var waterPolicy: WaterPolicy = .keepAll
        var capChainBreaks: Bool = true
        var keepExistingCaps: Bool = true
        var keepCofactors: Bool = true
    }

    struct CleanupReport: Sendable {
        var removedAltConformerAtoms: Int = 0
        var removedHeterogenResidues: Int = 0
        var removedHeterogenAtoms: Int = 0
        var removedWaterResidues: Int = 0
        var addedCappingResidues: Int = 0
        var chainBreaks: [ChainBreak] = []
    }

    struct DockingPreparationReport: Sendable {
        var altConformerAtomsRemoved: Int = 0
        var heterogenResiduesRemoved: Int = 0
        var cappingResiduesAdded: Int = 0
        var chainBreaksDetected: Int = 0
        var chainBreaksCapped: Int = 0
        var missingHeavyAtomsAdded: Int = 0
        var protonationUpdates: Int = 0
        var hydrogensAdded: Int = 0
        var hydrogenMethod: String = "none"
        var hbondNetworkReport: HBondNetworkOptimizer.NetworkReport?
        var rdkitChargeMatches: Int = 0
        var fallbackChargeAtoms: Int = 0
        var nonZeroChargeAtoms: Int = 0
    }

    struct PreparationReport: Sendable {
        var waterCount: Int = 0
        var altConfsRemoved: Int = 0
        var missingResidues: [(chainID: String, gapStart: Int, gapEnd: Int)] = []
        var chainBreaks: [ChainBreak] = []
        var residueCompleteness: [ProteinResidueCompleteness] = []
        var chainSummary: [(chainID: String, residueCount: Int, type: String)] = []
        var hetGroups: [(name: String, count: Int)] = []
        var clashCount: Int = 0
        var totalAtoms: Int = 0
        var heavyAtoms: Int = 0
    }

    private static let waterResidueNames: Set<String> = ["HOH", "WAT", "DOD", "H2O"]
    private static let standardResidueNames: Set<String> = [
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        // Standard DNA / RNA nucleotides (Jalon 3D)
        "DA", "DT", "DG", "DC", "A", "U", "G", "C", "ADE", "URA", "GUA", "CYT"
    ]
    private static let cappingResidueNames: Set<String> = ["ACE", "NME"]
    /// Common catalytic cofactors, nucleotides, iron-sulfur clusters, and modified amino acid (PTM) residues
    /// retained when `keepCofactors` is enabled so active-site chemistry is preserved.
    static let cofactorAndPTMResidueNames: Set<String> = [
        // Heme / porphyrin & flavin / nicotinamide / nucleotide cofactors
        "HEM", "HEC", "HEA", "NAD", "NADP", "NDP", "NAI", "FAD", "FMN",
        "ATP", "ADP", "AMP", "GTP", "GDP", "GMP", "PLP", "SAM", "SAH", "COA", "ACO",
        // Iron-sulfur clusters
        "FES", "SF4", "F3S",
        // Post-translationally modified residues
        "MSE", "SEP", "TPO", "PTR", "CSO", "KCX", "MLY", "LLP"
    ]
    // A bare transition-metal name can leave the oxidation state ambiguous.
    private static let metalIons: [String: (element: Element, charge: Int?)] = [
        "NA": (.Na, 1), "K": (.K, 1), "MG": (.Mg, 2), "CA": (.Ca, 2), "ZN": (.Zn, 2),
        "FE": (.Fe, nil), "MN": (.Mn, nil), "CO": (.Co, nil), "NI": (.Ni, nil), "CU": (.Cu, nil),
        "FE2": (.Fe, 2), "MG2": (.Mg, 2), "CA2": (.Ca, 2), "ZN2": (.Zn, 2), "MN2": (.Mn, 2),
        "CO2": (.Co, 2), "NI2": (.Ni, 2), "CU2": (.Cu, 2), "CU1": (.Cu, 1)
    ]

    static func isStructuralMetalIon(_ atom: Atom) -> Bool {
        atom.isHetAtom && metalIons[atom.residueName.uppercased()]?.element == atom.element
    }

    static func withMetalIonCharge(_ atom: Atom) -> Atom {
        guard atom.formalCharge == 0, isStructuralMetalIon(atom),
              let charge = metalIons[atom.residueName.uppercased()]?.charge else { return atom }
        var ion = atom
        ion.formalCharge = charge
        return ion
    }

    private struct ResidueKey: Hashable {
        let chainID: String
        let residueSeq: Int
        let insertionCode: String
        let residueName: String
        let isHetAtom: Bool
    }

    private struct WaterResidueKey: Hashable {
        let chainID: String
        let residueSeq: Int
        let residueName: String
    }

    fileprivate struct ResidueRecord: Sendable {
        let insertionCode: String
        let chainID: String
        let residueSeq: Int
        let residueName: String
        let isHetAtom: Bool
        let atomIndices: [Int]
    }

    // MARK: - Altloc Selection

    static func selectPreferredAltConformers(
        atoms: [Atom],
        bonds: [Bond]
    ) -> (atoms: [Atom], bonds: [Bond], removedAtomCount: Int) {
        // Most deposited and already prepared structures have no alternate sites.
        // Still normalize identifiers and discard stale bond indices after edits.
        if atoms.allSatisfy({ $0.altLoc.isEmpty }) {
            let result = remapSubstructure(atoms: atoms, bonds: bonds, selectedIndices: Array(atoms.indices))
            return (result.atoms, result.bonds, 0)
        }
        var residueIndices: [ResidueKey: [Int]] = [:]
        var residueOrder: [ResidueKey] = []

        for index in atoms.indices {
            let atom = atoms[index]
            let key = ResidueKey(
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                insertionCode: atom.insertionCode.trimmingCharacters(in: .whitespaces),
                residueName: atom.residueName,
                isHetAtom: atom.isHetAtom
            )
            if residueIndices[key] == nil {
                residueOrder.append(key)
            }
            residueIndices[key, default: []].append(index)
        }

        var keptIndices = Set<Int>()

        for key in residueOrder {
            guard let indices = residueIndices[key] else { continue }

            struct AltScore {
                var occupancyTotal: Float = 0
                var occupancyCount = 0
                var bFactorTotal: Float = 0
                var atomCount = 0

                var averageOccupancy: Float {
                    occupancyTotal / Float(max(occupancyCount, 1))
                }

                var averageBFactor: Float {
                    bFactorTotal / Float(max(atomCount, 1))
                }
            }

            var scores: [String: AltScore] = [:]
            var hasAlternateAtoms = false

            for index in indices {
                let altLoc = atoms[index].altLoc.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !altLoc.isEmpty else { continue }
                hasAlternateAtoms = true
                var score = scores[altLoc, default: AltScore()]
                score.occupancyTotal += atoms[index].occupancy
                score.occupancyCount += 1
                score.bFactorTotal += atoms[index].tempFactor
                score.atomCount += 1
                scores[altLoc] = score
            }

            if !hasAlternateAtoms {
                keptIndices.formUnion(indices)
                continue
            }

            guard let preferredAltLoc = scores.keys.sorted(by: { lhs, rhs in
                let left = scores[lhs] ?? AltScore()
                let right = scores[rhs] ?? AltScore()
                if abs(left.averageOccupancy - right.averageOccupancy) > 0.0001 {
                    return left.averageOccupancy > right.averageOccupancy
                }
                if abs(left.averageBFactor - right.averageBFactor) > 0.0001 {
                    return left.averageBFactor < right.averageBFactor
                }
                return lhs < rhs
            }).first else {
                keptIndices.formUnion(indices)
                continue
            }

            for index in indices {
                let altLoc = atoms[index].altLoc.trimmingCharacters(in: .whitespacesAndNewlines)
                if altLoc.isEmpty || altLoc == preferredAltLoc {
                    keptIndices.insert(index)
                }
            }
        }

        let selectedIndices = atoms.indices.filter { keptIndices.contains($0) }
        let remapped = remapSubstructure(atoms: atoms, bonds: bonds, selectedIndices: selectedIndices)
        let cleanedAtoms = remapped.atoms.map { atom -> Atom in
            var atom = atom
            if !atom.altLoc.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                atom.altLoc = ""
            }
            return atom
        }

        return (cleanedAtoms, remapped.bonds, atoms.count - cleanedAtoms.count)
    }

    // MARK: - Remove Waters

    static func removeWaters(
        atoms: [Atom],
        bonds: [Bond],
        keepingNearby centers: [SIMD3<Float>] = [],
        within retentionRadius: Float? = nil
    ) -> (atoms: [Atom], bonds: [Bond], removedCount: Int) {
        let effectiveRadius = retentionRadius ?? 0
        var residueIndices: [WaterResidueKey: [Int]] = [:]
        var residueOrder: [WaterResidueKey] = []

        for index in atoms.indices {
            let atom = atoms[index]
            let key = WaterResidueKey(
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                residueName: atom.residueName
            )
            if residueIndices[key] == nil {
                residueOrder.append(key)
            }
            residueIndices[key, default: []].append(index)
        }

        var keptIndices: [Int] = []
        var removedResidues = 0

        for key in residueOrder {
            guard let indices = residueIndices[key] else { continue }
            let isWater = waterResidueNames.contains(key.residueName)
            if !isWater {
                keptIndices.append(contentsOf: indices)
                continue
            }

            let shouldKeep = !centers.isEmpty && effectiveRadius > 0 && indices.contains { index in
                centers.contains { center in
                    simd_distance(atoms[index].position, center) <= effectiveRadius
                }
            }

            if shouldKeep {
                keptIndices.append(contentsOf: indices)
            } else {
                removedResidues += 1
            }
        }

        let remapped = remapSubstructure(atoms: atoms, bonds: bonds, selectedIndices: keptIndices)
        return (remapped.atoms, remapped.bonds, removedResidues)
    }

    // MARK: - Remove Non-standard Residues

    static func removeNonStandardResidues(
        atoms: [Atom],
        bonds: [Bond],
        keepingWaters: Bool = true,
        keepingExistingCaps: Bool = true,
        keepingCofactors: Bool = true
    ) -> (atoms: [Atom], bonds: [Bond], removedResidueCount: Int, removedAtomCount: Int) {
        let residueRecords = buildResidueRecords(from: atoms)
        var keptIndices: [Int] = []
        var removedResidues = 0
        var removedAtoms = 0

        for residue in residueRecords.values.sorted(by: residueSortOrder) {
            let residueName = residue.residueName.uppercased()
            let shouldKeep: Bool
            if standardResidueNames.contains(residueName) {
                shouldKeep = true
            } else if waterResidueNames.contains(residueName) {
                shouldKeep = keepingWaters
            } else if cappingResidueNames.contains(residueName) {
                shouldKeep = keepingExistingCaps
            } else if keepingCofactors && cofactorAndPTMResidueNames.contains(residueName) {
                shouldKeep = true
            } else if residue.atomIndices.count == 1 && isStructuralMetalIon(atoms[residue.atomIndices[0]]) {
                shouldKeep = true
            } else {
                shouldKeep = false
            }

            if shouldKeep {
                keptIndices.append(contentsOf: residue.atomIndices)
            } else {
                removedResidues += 1
                removedAtoms += residue.atomIndices.count
            }
        }

        let remapped = remapSubstructure(atoms: atoms, bonds: bonds, selectedIndices: keptIndices.sorted())
        return (remapped.atoms, remapped.bonds, removedResidues, removedAtoms)
    }

    // MARK: - Cleanup Pipeline

    static func cleanupStructure(
        atoms: [Atom],
        bonds: [Bond],
        options: CleanupOptions = CleanupOptions()
    ) -> (atoms: [Atom], bonds: [Bond], report: CleanupReport) {
        var report = CleanupReport()

        let altConformerSelection = selectPreferredAltConformers(atoms: atoms, bonds: bonds)
        var workingAtoms = altConformerSelection.atoms
        var workingBonds = altConformerSelection.bonds
        report.removedAltConformerAtoms = altConformerSelection.removedAtomCount
        if altConformerSelection.removedAtomCount > 0 {
            Task { @MainActor in ActivityLog.shared.info("[Prep] Alt-conf selection: kept \(altConformerSelection.atoms.count) atoms, removed \(altConformerSelection.removedAtomCount)", category: .prep) }
        }

        if options.removeNonStandardResidues {
            let filtered = removeNonStandardResidues(
                atoms: workingAtoms,
                bonds: workingBonds,
                keepingWaters: true,
                keepingExistingCaps: options.keepExistingCaps,
                keepingCofactors: options.keepCofactors
            )
            workingAtoms = filtered.atoms
            workingBonds = filtered.bonds
            report.removedHeterogenResidues = filtered.removedResidueCount
            report.removedHeterogenAtoms = filtered.removedAtomCount
            if filtered.removedResidueCount > 0 {
                Task { @MainActor in ActivityLog.shared.info("[Prep] Removed \(filtered.removedResidueCount) non-standard residues (\(filtered.removedAtomCount) atoms)", category: .prep) }
            }
        }

        switch options.waterPolicy {
        case .keepAll:
            break
        case .removeAll:
            let stripped = removeWaters(atoms: workingAtoms, bonds: workingBonds)
            workingAtoms = stripped.atoms
            workingBonds = stripped.bonds
            report.removedWaterResidues = stripped.removedCount
        case .keepNearby(let centers, let radius):
            let stripped = removeWaters(
                atoms: workingAtoms,
                bonds: workingBonds,
                keepingNearby: centers,
                within: radius
            )
            workingAtoms = stripped.atoms
            workingBonds = stripped.bonds
            report.removedWaterResidues = stripped.removedCount
        }

        if report.removedWaterResidues > 0 {
            let removedCount = report.removedWaterResidues
            Task { @MainActor in ActivityLog.shared.info("[Prep] Removed \(removedCount) water residues", category: .prep) }
        }

        report.chainBreaks = detectChainBreaks(in: workingAtoms, bonds: workingBonds)

        if options.capChainBreaks {
            let uncappedBreaks = report.chainBreaks.filter { !$0.isCapped }
            if !uncappedBreaks.isEmpty {
                let capped = capChainBreaks(atoms: workingAtoms, bonds: workingBonds, breaks: uncappedBreaks)
                workingAtoms = capped.atoms
                workingBonds = capped.bonds
                report.addedCappingResidues = capped.addedResidueCount
                report.chainBreaks = detectChainBreaks(in: workingAtoms, bonds: workingBonds)
                Task { @MainActor in ActivityLog.shared.info("[Prep] Capped \(capped.addedResidueCount) chain break termini", category: .prep) }
            }
        }

        Task { @MainActor in ActivityLog.shared.info("[Prep] Cleanup complete: \(workingAtoms.count) atoms, \(report.chainBreaks.count) chain breaks", category: .prep) }
        return (workingAtoms, workingBonds, report)
    }

    // MARK: - Detect Missing Residues

    static func detectMissingResidues(in atoms: [Atom], bonds: [Bond] = []) -> [(chainID: String, gapStart: Int, gapEnd: Int)] {
        detectChainBreaks(in: atoms, bonds: bonds).compactMap { gap in
            guard gap.missingResidueCount > 0 else { return nil }
            return (gap.chainID, gap.previousResidueSeq + 1, gap.nextResidueSeq - 1)
        }
    }

    // MARK: - Analyze Structure

    static func analyze(atoms: [Atom], bonds: [Bond], waterCount: Int = 0) -> PreparationReport {
        var report = PreparationReport()
        report.waterCount = waterCount
        report.totalAtoms = atoms.count
        report.heavyAtoms = atoms.filter { $0.element != .H }.count

        // Chain summary
        var chainResCount: [String: Set<Int>] = [:]
        var chainTypes: [String: String] = [:]
        for atom in atoms {
            chainResCount[atom.chainID, default: []].insert(atom.residueSeq)
            if chainTypes[atom.chainID] == nil {
                chainTypes[atom.chainID] = atom.isHetAtom ? "Ligand" : "Protein"
            }
        }
        report.chainSummary = chainResCount.keys.sorted().map { chainID in
            (chainID: chainID,
             residueCount: chainResCount[chainID]?.count ?? 0,
             type: chainTypes[chainID] ?? "Unknown")
        }

        // HETATM groups
        var hetGroupCounts: [String: Int] = [:]
        for atom in atoms where atom.isHetAtom {
            hetGroupCounts[atom.residueName, default: 0] += 1
        }
        report.hetGroups = hetGroupCounts.map { (name: $0.key, count: $0.value) }
            .sorted { $0.count > $1.count }

        // Missing residues
        report.missingResidues = detectMissingResidues(in: atoms, bonds: bonds)
        report.chainBreaks = detectChainBreaks(in: atoms, bonds: bonds)
        report.residueCompleteness = analyzeResidueCompleteness(atoms: atoms, bonds: bonds)

        return report
    }

    // MARK: - Detect Chain Breaks

    static func detectChainBreaks(in atoms: [Atom]) -> [ChainBreak] {
        detectChainBreaks(in: atoms, bonds: [])
    }

    static func detectChainBreaks(in atoms: [Atom], bonds: [Bond]) -> [ChainBreak] {
        let residueRecords = buildResidueRecords(from: atoms)
        var residuesByChain: [String: [ResidueRecord]] = [:]
        for residue in residueRecords.values where standardResidueNames.contains(residue.residueName.uppercased()) {
            residuesByChain[residue.chainID, default: []].append(residue)
        }

        let adjacency = buildAdjacencyList(atomCount: atoms.count, bonds: bonds)
        var breaks: [ChainBreak] = []
        for (_, residues) in residuesByChain.sorted(by: { $0.key < $1.key }) {
            let sortedResidues = residues.sorted(by: residueSortOrder)

            guard sortedResidues.count > 1 else { continue }

            for index in 0..<(sortedResidues.count - 1) {
                let previous = sortedResidues[index]
                let next = sortedResidues[index + 1]
                let missingResidueCount = max(next.residueSeq - previous.residueSeq - 1, 0)

                let carbonIndex = atomIndex(named: "C", element: .C, in: previous, atoms: atoms)
                let nitrogenIndex = atomIndex(named: "N", element: .N, in: next, atoms: atoms)

                let distance: Float = if let carbonIndex, let nitrogenIndex {
                    simd_distance(atoms[carbonIndex].position, atoms[nitrogenIndex].position)
                } else {
                    .infinity
                }

                // Labels and even file order can disagree with polymer connectivity.
                // An endpoint already linked to another amino acid cannot receive a cap or loop.
                func peptideLinked(_ index: Int?, to backboneName: String, element: Element) -> Bool {
                    guard let index else { return false }
                    let anchor = atoms[index]
                    return adjacency[index].contains { neighbor in
                        let other = atoms[neighbor]
                        return other.element == element && other.name == backboneName &&
                            standardResidueNames.contains(other.residueName.uppercased()) &&
                            (other.chainID != anchor.chainID || other.residueSeq != anchor.residueSeq ||
                             other.insertionCode != anchor.insertionCode || other.residueName != anchor.residueName)
                    }
                }
                if peptideLinked(carbonIndex, to: "N", element: .N) ||
                    peptideLinked(nitrogenIndex, to: "C", element: .C) { continue }
                if distance > 1.8 {
                    let isCapped = hasCapBond(
                        anchorAtomIndex: carbonIndex,
                        capResidueName: "NME",
                        capAtomName: "N",
                        atoms: atoms,
                        bonds: bonds
                    ) && hasCapBond(
                        anchorAtomIndex: nitrogenIndex,
                        capResidueName: "ACE",
                        capAtomName: "C",
                        atoms: atoms,
                        bonds: bonds
                    )
                    breaks.append(.init(
                        previous: previous,
                        next: next,
                        carbonNitrogenDistance: distance,
                        missingResidueCount: missingResidueCount,
                        isCapped: isCapped
                    ))
                }
            }
        }

        return breaks
    }

    // MARK: - Shared Docking Preparation

    /// Prepare a receptor copy for docking without mutating the displayed model.
    /// Full native protein-prep pass used before docking:
    /// Phase 1 cleanup, Phase 2 residue completion, and Phase 3 protonation-aware
    /// hydrogen placement and charge assignment on the completed covalent graph.
    static func prepareForDocking(
        atoms: [Atom],
        bonds: [Bond],
        pH: Float = 7.4,
        chargeMethod: ChargeMethod = .gasteiger,
        device: MTLDevice? = nil
    ) async -> (atoms: [Atom], bonds: [Bond], report: DockingPreparationReport) {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var report = DockingPreparationReport()

        let logT = { (phase: String, start: CFAbsoluteTime) in
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000
            Task { @MainActor in ActivityLog.shared.info("[Prep] \(phase) — \(String(format: "%.0f", ms))ms", category: .prep) }
        }

        var t = CFAbsoluteTimeGetCurrent()
        let cleanup = cleanupStructure(atoms: atoms, bonds: bonds)
        logT("Phase 1 cleanup (\(atoms.count) → \(cleanup.atoms.count) atoms)", t)
        report.altConformerAtomsRemoved = cleanup.report.removedAltConformerAtoms
        report.heterogenResiduesRemoved = cleanup.report.removedHeterogenResidues
        report.cappingResiduesAdded = cleanup.report.addedCappingResidues
        report.chainBreaksDetected = cleanup.report.chainBreaks.count
        report.chainBreaksCapped = cleanup.report.chainBreaks.filter(\.isCapped).count

        t = CFAbsoluteTimeGetCurrent()
        let phase23 = completePhase23(atoms: cleanup.atoms, bonds: cleanup.bonds, pH: pH, device: device)
        logT("Phase 2-4 reconstruct+H+network (\(cleanup.atoms.count) → \(phase23.atoms.count) atoms)", t)
        var workingAtoms = phase23.atoms
        let workingBonds = phase23.bonds

        report.missingHeavyAtomsAdded = phase23.report.heavyAtomsAdded
        report.hydrogensAdded = phase23.report.hydrogensAdded
        report.protonationUpdates = phase23.protonation.reduce(into: 0) { partial, prediction in
            partial += prediction.atomFormalCharges.count
        }
        if phase23.report.hydrogensAdded > 0 {
            report.hydrogenMethod = "template-driven"
        } else if cleanup.atoms.contains(where: { $0.element == .H }) {
            report.hydrogenMethod = "existing"
        }

        report.hbondNetworkReport = phase23.report.networkReport

        // Phase 5: Charge assignment — dispatch based on selected method
        t = CFAbsoluteTimeGetCurrent()
        let charged = await assignPartialCharges(atoms: workingAtoms, bonds: workingBonds,
                                                 method: chargeMethod, device: device)
        workingAtoms = charged.atoms
        if charged.assigned && chargeMethod == .gasteiger {
            report.rdkitChargeMatches = workingAtoms.count
        } else if !charged.assigned {
            report.fallbackChargeAtoms = workingAtoms.filter { $0.formalCharge != 0 }.count
        }
        logT("Phase 5 charges (\(chargeMethod), \(workingAtoms.count) atoms)", t)
        report.nonZeroChargeAtoms = workingAtoms.filter { abs($0.charge) > 0.001 }.count

        let totalMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000
        let finalAtomCount = workingAtoms.count
        let finalHAdded = report.hydrogensAdded
        let finalChargedAtoms = report.nonZeroChargeAtoms
        Task { @MainActor in ActivityLog.shared.info("[Prep] Docking prep done in \(String(format: "%.0f", totalMs))ms: \(finalAtomCount) atoms, \(finalHAdded) H added, \(finalChargedAtoms) charged atoms (\(chargeMethod))", category: .prep) }
        return (workingAtoms, workingBonds, report)
    }

    /// Every charge method consumes the same prepared covalent graph and net formal charge.
    static func assignPartialCharges(atoms: [Atom], bonds: [Bond], method: ChargeMethod,
                                     device: MTLDevice? = nil) async -> (atoms: [Atom], assigned: Bool) {
        let atoms = atoms.map(withMetalIonCharge)
        do {
            let calculator = ChargeCalculatorFactory.calculator(for: method, device: device)
            let netCharge = atoms.reduce(0) { $0 + $1.formalCharge }
            let charges = try await calculator.computeCharges(atoms: atoms, bonds: bonds, totalCharge: netCharge)
            guard charges.count == atoms.count, charges.allSatisfy(\.isFinite) else {
                throw ChargeCalculationError.methodUnavailable("Finite partial charges")
            }
            return (zip(atoms, charges).map { atom, charge in
                var updated = atom
                updated.charge = charge
                return updated
            }, true)
        } catch {
            await MainActor.run {
                ActivityLog.shared.warn("\(method.rawValue) failed: \(error.localizedDescription). Using formal charges.", category: .prep)
            }
            return (atoms.map { atom in
                var updated = atom
                updated.charge = Float(atom.formalCharge)
                return updated
            }, false)
        }
    }

    private static func buildResidueRecords(from atoms: [Atom]) -> [ResidueKey: ResidueRecord] {
        var residueIndices: [ResidueKey: [Int]] = [:]
        for index in atoms.indices {
            let atom = atoms[index]
            let key = ResidueKey(
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                insertionCode: atom.insertionCode.trimmingCharacters(in: .whitespaces),
                residueName: atom.residueName,
                isHetAtom: atom.isHetAtom
            )
            residueIndices[key, default: []].append(index)
        }

        var records: [ResidueKey: ResidueRecord] = [:]
        for (key, indices) in residueIndices {
            records[key] = ResidueRecord(
                insertionCode: key.insertionCode,
                chainID: key.chainID,
                residueSeq: key.residueSeq,
                residueName: key.residueName,
                isHetAtom: key.isHetAtom,
                atomIndices: indices.sorted()
            )
        }
        return records
    }

    private static func residueSortOrder(lhs: ResidueRecord, rhs: ResidueRecord) -> Bool {
        if lhs.chainID != rhs.chainID {
            return lhs.chainID < rhs.chainID
        }
        if lhs.residueSeq != rhs.residueSeq {
            return lhs.residueSeq < rhs.residueSeq
        }
        // Insertion codes may run backwards at an N-terminus (e.g. thrombin).
        return lhs.atomIndices[0] < rhs.atomIndices[0]
    }

    private static func atomIndex(
        named atomName: String,
        element: Element? = nil,
        in residue: ResidueRecord,
        atoms: [Atom]
    ) -> Int? {
        residue.atomIndices.first { index in
            let atom = atoms[index]
            guard atom.name.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() == atomName.uppercased() else {
                return false
            }
            if let element {
                return atom.element == element
            }
            return true
        }
    }

    private static func hasCapBond(
        anchorAtomIndex: Int?,
        capResidueName: String,
        capAtomName: String,
        atoms: [Atom],
        bonds: [Bond]
    ) -> Bool {
        guard let anchorAtomIndex else { return false }
        for bond in bonds {
            let neighborIndex: Int?
            if bond.atomIndex1 == anchorAtomIndex {
                neighborIndex = bond.atomIndex2
            } else if bond.atomIndex2 == anchorAtomIndex {
                neighborIndex = bond.atomIndex1
            } else {
                neighborIndex = nil
            }

            guard let neighborIndex else { continue }
            let neighbor = atoms[neighborIndex]
            if neighbor.residueName.uppercased() == capResidueName &&
                neighbor.name.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() == capAtomName.uppercased() {
                return true
            }
        }
        return false
    }

    private static func capChainBreaks(
        atoms: [Atom],
        bonds: [Bond],
        breaks: [ChainBreak]
    ) -> (atoms: [Atom], bonds: [Bond], addedResidueCount: Int) {
        var workingAtoms = atoms
        var workingBonds = bonds
        var addedResidues = 0

        for chainBreak in breaks {
            let previousResidue = chainBreak.previous
            let nextResidue = chainBreak.next
            if appendNMECap(
                to: &workingAtoms,
                bonds: &workingBonds,
                after: previousResidue,
                toward: nextResidue
            ) {
                addedResidues += 1
            }

            if appendACECap(
                to: &workingAtoms,
                bonds: &workingBonds,
                before: nextResidue,
                toward: previousResidue
            ) {
                addedResidues += 1
            }
        }

        return (workingAtoms, workingBonds, addedResidues)
    }

    private static func appendNMECap(
        to atoms: inout [Atom],
        bonds: inout [Bond],
        after residue: ResidueRecord,
        toward nextResidue: ResidueRecord
    ) -> Bool {
        guard let carbonIndex = atomIndex(named: "C", element: .C, in: residue, atoms: atoms) else {
            Task { @MainActor in ActivityLog.shared.debug("[Prep] NME cap skipped: no backbone C in residue \(residue.chainID):\(residue.residueSeq)", category: .prep) }
            return false
        }
        if hasCapBond(anchorAtomIndex: carbonIndex, capResidueName: "NME", capAtomName: "N", atoms: atoms, bonds: bonds) {
            return false
        }

        let carbonPosition = atoms[carbonIndex].position
        let oxygenPosition = atomIndex(named: "O", element: .O, in: residue, atoms: atoms).map { atoms[$0].position }
            ?? atomIndex(named: "OXT", element: .O, in: residue, atoms: atoms).map { atoms[$0].position }
        let alphaCarbonPosition = atomIndex(named: "CA", element: .C, in: residue, atoms: atoms).map { atoms[$0].position }
        let nextNitrogenPosition = atomIndex(named: "N", element: .N, in: nextResidue, atoms: atoms).map { atoms[$0].position }

        let bondDirection = missingBondDirection(
            origin: carbonPosition,
            existingNeighbors: [oxygenPosition, alphaCarbonPosition].compactMap { $0 },
            fallbackTarget: nextNitrogenPosition
        )
        let nitrogenPosition = carbonPosition + bondDirection * 1.33

        let nitrogenIndex = atoms.count
        atoms.append(Atom(
            id: nitrogenIndex,
            element: .N,
            position: nitrogenPosition,
            name: "N",
            residueName: "NME",
            residueSeq: residue.residueSeq,
            chainID: residue.chainID,
            isHetAtom: true,
            insertionCode: residue.insertionCode
        ))
        bonds.append(Bond(id: bonds.count, atomIndex1: carbonIndex, atomIndex2: nitrogenIndex, order: .single))

        let methylDirection = normalized(nitrogenPosition - carbonPosition, fallback: SIMD3<Float>(0, 1, 0))
        let methylIndex = atoms.count
        atoms.append(Atom(
            id: methylIndex,
            element: .C,
            position: nitrogenPosition + methylDirection * 1.46,
            name: "CH3",
            residueName: "NME",
            residueSeq: residue.residueSeq,
            chainID: residue.chainID,
            isHetAtom: true,
            insertionCode: residue.insertionCode
        ))
        bonds.append(Bond(id: bonds.count, atomIndex1: nitrogenIndex, atomIndex2: methylIndex, order: .single))

        return true
    }

    private static func appendACECap(
        to atoms: inout [Atom],
        bonds: inout [Bond],
        before residue: ResidueRecord,
        toward previousResidue: ResidueRecord
    ) -> Bool {
        guard let nitrogenIndex = atomIndex(named: "N", element: .N, in: residue, atoms: atoms) else {
            Task { @MainActor in ActivityLog.shared.debug("[Prep] ACE cap skipped: no backbone N in residue \(residue.chainID):\(residue.residueSeq)", category: .prep) }
            return false
        }
        if hasCapBond(anchorAtomIndex: nitrogenIndex, capResidueName: "ACE", capAtomName: "C", atoms: atoms, bonds: bonds) {
            return false
        }

        let nitrogenPosition = atoms[nitrogenIndex].position
        let alphaCarbonPosition = atomIndex(named: "CA", element: .C, in: residue, atoms: atoms).map { atoms[$0].position }
        let amideHydrogenPosition = atomIndex(named: "H", element: .H, in: residue, atoms: atoms).map { atoms[$0].position }
        let previousCarbonPosition = atomIndex(named: "C", element: .C, in: previousResidue, atoms: atoms).map { atoms[$0].position }

        let bondDirection = missingBondDirection(
            origin: nitrogenPosition,
            existingNeighbors: [alphaCarbonPosition, amideHydrogenPosition].compactMap { $0 },
            fallbackTarget: previousCarbonPosition
        )
        let carbonylCarbonPosition = nitrogenPosition + bondDirection * 1.33
        let axisToNitrogen = normalized(nitrogenPosition - carbonylCarbonPosition, fallback: SIMD3<Float>(1, 0, 0))
        let preferredReference = (alphaCarbonPosition ?? previousCarbonPosition).map { $0 - carbonylCarbonPosition }
        let planeReference = planarReference(axis: axisToNitrogen, preferred: preferredReference)
        let oxygenDirection = normalized((-0.5 * axisToNitrogen) + (0.8660254 * planeReference), fallback: planeReference)
        let methylDirection = normalized((-0.5 * axisToNitrogen) - (0.8660254 * planeReference), fallback: -planeReference)

        let carbonylCarbonIndex = atoms.count
        atoms.append(Atom(
            id: carbonylCarbonIndex,
            element: .C,
            position: carbonylCarbonPosition,
            name: "C",
            residueName: "ACE",
            residueSeq: residue.residueSeq,
            chainID: residue.chainID,
            isHetAtom: true,
            insertionCode: residue.insertionCode
        ))
        bonds.append(Bond(id: bonds.count, atomIndex1: carbonylCarbonIndex, atomIndex2: nitrogenIndex, order: .single))

        let oxygenIndex = atoms.count
        atoms.append(Atom(
            id: oxygenIndex,
            element: .O,
            position: carbonylCarbonPosition + oxygenDirection * 1.24,
            name: "O",
            residueName: "ACE",
            residueSeq: residue.residueSeq,
            chainID: residue.chainID,
            isHetAtom: true,
            insertionCode: residue.insertionCode
        ))
        bonds.append(Bond(id: bonds.count, atomIndex1: carbonylCarbonIndex, atomIndex2: oxygenIndex, order: .double))

        let methylIndex = atoms.count
        atoms.append(Atom(
            id: methylIndex,
            element: .C,
            position: carbonylCarbonPosition + methylDirection * 1.51,
            name: "CH3",
            residueName: "ACE",
            residueSeq: residue.residueSeq,
            chainID: residue.chainID,
            isHetAtom: true,
            insertionCode: residue.insertionCode
        ))
        bonds.append(Bond(id: bonds.count, atomIndex1: carbonylCarbonIndex, atomIndex2: methylIndex, order: .single))

        return true
    }

    private static func missingBondDirection(
        origin: SIMD3<Float>,
        existingNeighbors: [SIMD3<Float>],
        fallbackTarget: SIMD3<Float>?
    ) -> SIMD3<Float> {
        let neighborSum = existingNeighbors.reduce(SIMD3<Float>.zero) { partial, position in
            partial + normalized(position - origin, fallback: SIMD3<Float>.zero)
        }

        if simd_length_squared(neighborSum) > 1e-6 {
            return normalized(-neighborSum, fallback: SIMD3<Float>(1, 0, 0))
        }

        if let fallbackTarget {
            return normalized(fallbackTarget - origin, fallback: SIMD3<Float>(1, 0, 0))
        }

        return SIMD3<Float>(1, 0, 0)
    }

    private static func normalized(
        _ vector: SIMD3<Float>,
        fallback: SIMD3<Float>
    ) -> SIMD3<Float> {
        let lengthSquared = simd_length_squared(vector)
        guard lengthSquared > 1e-8 else { return fallback }
        return vector / sqrt(lengthSquared)
    }

    private static func planarReference(
        axis: SIMD3<Float>,
        preferred: SIMD3<Float>?
    ) -> SIMD3<Float> {
        if let preferred {
            let projected = preferred - simd_dot(preferred, axis) * axis
            if simd_length_squared(projected) > 1e-8 {
                return normalized(projected, fallback: arbitraryPerpendicular(to: axis))
            }
        }
        return arbitraryPerpendicular(to: axis)
    }

    private static func arbitraryPerpendicular(to axis: SIMD3<Float>) -> SIMD3<Float> {
        let seed = abs(axis.x) < 0.9 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
        let perpendicular = simd_cross(axis, seed)
        if simd_length_squared(perpendicular) > 1e-8 {
            return normalized(perpendicular, fallback: SIMD3<Float>(0, 0, 1))
        }
        return SIMD3<Float>(0, 0, 1)
    }

    static func remapSubstructure(
        atoms: [Atom],
        bonds: [Bond],
        selectedIndices: [Int]
    ) -> (atoms: [Atom], bonds: [Bond]) {
        guard !selectedIndices.isEmpty else { return ([], []) }
        if selectedIndices.elementsEqual(atoms.indices),
           atoms.indices.allSatisfy({ atoms[$0].id == $0 }),
           bonds.indices.allSatisfy({ i in
               let b = bonds[i]
               return b.id == i && atoms.indices.contains(b.atomIndex1) && atoms.indices.contains(b.atomIndex2)
           }) {
            return (atoms, bonds)
        }
        // A bond endpoint is an array offset, even when atom IDs are sparse.
        var oldToNew = [Int](repeating: -1, count: atoms.count)
        var remappedAtoms: [Atom] = []
        remappedAtoms.reserveCapacity(selectedIndices.count)

        for oldIndex in selectedIndices where atoms.indices.contains(oldIndex) {
            oldToNew[oldIndex] = remappedAtoms.count
            var atom = atoms[oldIndex]
            atom = Atom(
                id: remappedAtoms.count,
                element: atom.element,
                position: atom.position,
                name: atom.name,
                residueName: atom.residueName,
                residueSeq: atom.residueSeq,
                chainID: atom.chainID,
                charge: atom.charge,
                formalCharge: atom.formalCharge,
                isHetAtom: atom.isHetAtom,
                occupancy: atom.occupancy,
                tempFactor: atom.tempFactor,
                altLoc: atom.altLoc,
                insertionCode: atom.insertionCode
            )
            remappedAtoms.append(atom)
        }

        var remappedBonds: [Bond] = []
        remappedBonds.reserveCapacity(bonds.count)
        for bond in bonds {
            guard atoms.indices.contains(bond.atomIndex1), atoms.indices.contains(bond.atomIndex2) else { continue }
            let atom1 = oldToNew[bond.atomIndex1], atom2 = oldToNew[bond.atomIndex2]
            guard atom1 >= 0, atom2 >= 0 else { continue }
            remappedBonds.append(Bond(
                id: remappedBonds.count,
                atomIndex1: atom1,
                atomIndex2: atom2,
                order: bond.order,
                isRotatable: bond.isRotatable
            ))
        }

        return (remappedAtoms, remappedBonds)
    }
}
