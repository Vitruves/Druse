// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

@Observable
@MainActor
final class Molecule: Identifiable {
    let id = UUID()
    var name: String
    var atoms: [Atom]
    var bonds: [Bond]
    var residues: [Residue]
    var chains: [Chain]
    var title: String
    /// Canonical SMILES string (set when molecule originates from SMILES input).
    /// Used for torsion tree construction. Separate from `title` which is for display.
    var smiles: String?

    // Secondary structure assignments from PDB HELIX/SHEET records
    var secondaryStructureAssignments: [(start: Int, end: Int, type: SecondaryStructure, chain: String)] = []

    // Cached geometry
    private(set) var center: SIMD3<Float> = .zero
    private(set) var radius: Float = 5.0

    // Adjacency list: atomIndex → [atomIndex]
    private var adjacency: [[Int]] = []
    private var residueByAtom: [Int] = []

    private static let standardAminoAcids: Set<String> = [
        "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
        "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"
    ]

    init(name: String, atoms: [Atom] = [], bonds: [Bond] = [], title: String = "", smiles: String? = nil) {
        self.name = name
        self.atoms = atoms
        self.bonds = bonds
        self.residues = []
        self.chains = []
        self.title = title
        self.smiles = smiles
        rebuildDerivedData()
    }

    // MARK: - Computed Properties

    var atomCount: Int { atoms.count }
    var bondCount: Int { bonds.count }
    var heavyAtomCount: Int { atoms.filter { $0.element != .H }.count }

    var positions: [SIMD3<Float>] {
        atoms.map(\.position)
    }

    var chainIDs: [String] {
        chains.map(\.id)
    }

    // MARK: - Rebuild

    func rebuildDerivedData() {
        rebuildGeometry()
        rebuildAdjacency()
        rebuildResiduesAndChains()
    }

    private func rebuildGeometry() {
        let pts = positions
        guard !pts.isEmpty else {
            center = .zero
            radius = 5
            return
        }
        center = centroid(pts)
        radius = boundingRadius(positions: pts, center: center)
    }

    private func rebuildAdjacency() {
        var neighbors = [[Int]](repeating: [], count: atoms.count)
        for bond in bonds {
            let a = bond.atomIndex1
            let b = bond.atomIndex2
            guard neighbors.indices.contains(a), neighbors.indices.contains(b), a != b else { continue }
            neighbors[a].append(b)
            neighbors[b].append(a)
        }
        adjacency = neighbors
    }

    /// Sanitize a chain ID: keep only printable ASCII, limit to 3 chars.
    /// Returns "X" for empty or fully-garbled IDs.
    private static func sanitizeChainID(_ raw: String) -> String {
        let cleaned = String(raw.unicodeScalars.filter { (0x21...0x7E).contains($0.value) }.prefix(3))
        return cleaned.isEmpty ? "X" : cleaned
    }

    private func rebuildResiduesAndChains() {
        // A chain ID is usually repeated thousands of times. Sanitize
        // once per contiguous chain and publish the completed indices once.
        var lastChain: String?
        var cleanChain = ""
        var index: [Atom.ResidueKey: Int] = [:]
        var grouped: [Residue] = []
        var membership: [Int] = []
        membership.reserveCapacity(atoms.count)
        for i in atoms.indices {
            let raw = atoms[i].chainID
            if raw != lastChain {
                cleanChain = Self.sanitizeChainID(raw)
                lastChain = raw
            }
            if raw != cleanChain { atoms[i].chainID = cleanChain }
            let key = Atom.ResidueKey(atoms[i])
            let id = index[key] ?? grouped.count
            if id == grouped.count {
                index[key] = id
                grouped.append(Residue(
                    id: id, name: key.name, sequenceNumber: key.sequence, chainID: key.chain,
                    isStandard: Self.standardAminoAcids.contains(key.name),
                    isWater: Residue.isWaterName(key.name)
                ))
            }
            grouped[id].atomIndices.append(i)
            membership.append(id)
        }
        residueByAtom = membership
        residues = grouped

        // Group residues by chainID
        var chainMap: [String: [Int]] = [:]
        var chainOrder: [String] = []
        for (i, res) in residues.enumerated() {
            if chainMap[res.chainID] == nil {
                chainOrder.append(res.chainID)
            }
            chainMap[res.chainID, default: []].append(i)
        }

        chains = chainOrder.map { cid in
            let resIndices = chainMap[cid] ?? []
            let type: ChainType = {
                guard let firstRes = resIndices.first else { return .unknown }
                let res = residues[firstRes]
                if res.isWater { return .water }
                if res.isStandard { return .protein }
                // Check if this chain is nucleic acid by sampling residue names
                let sampleSize = min(resIndices.count, 5)
                let naCount = resIndices.prefix(sampleSize).filter { idx in
                    ChainType.nucleicAcidResidues.contains(residues[idx].name)
                }.count
                if naCount > sampleSize / 2 { return .nucleicAcid }
                if res.name.count <= 3 && atoms[res.atomIndices.first ?? 0].isHetAtom { return .ligand }
                return .unknown
            }()
            return Chain(id: cid, residueIndices: resIndices, type: type)
        }
    }

    // MARK: - Queries

    func neighbors(of atomIndex: Int) -> [Int] {
        guard adjacency.indices.contains(atomIndex) else { return [] }
        return adjacency[atomIndex]
    }

    func residue(forAtom atomIndex: Int) -> Residue? {
        guard let index = residueIndex(forAtom: atomIndex) else { return nil }
        return residues[index]
    }

    func residueIndex(forAtom atomIndex: Int) -> Int? {
        guard atoms.indices.contains(atomIndex), residueByAtom.indices.contains(atomIndex) else { return nil }
        let index = residueByAtom[atomIndex]
        return residues.indices.contains(index) ? index : nil
    }

    func atomIndices(forResidueIndex resIdx: Int) -> [Int] {
        guard residues.indices.contains(resIdx) else { return [] }
        return residues[resIdx].atomIndices
    }

    func atomIndices(forChainID chainID: String) -> [Int] {
        guard let chain = chains.first(where: { $0.id == chainID }) else { return [] }
        return chain.residueIndices.flatMap { residues[$0].atomIndices }
    }

    // MARK: - Editing

    /// Remove residues at the given indices, along with their atoms and associated bonds.
    /// Rebuilds all derived data (residues, chains, adjacency, geometry) afterward.
    func removeResidues(at residueIndices: Set<Int>) {
        guard !residueIndices.isEmpty else { return }

        // Collect atom indices to remove
        var atomsToRemove = Set<Int>()
        for resIdx in residueIndices {
            guard residues.indices.contains(resIdx) else { continue }
            atomsToRemove.formUnion(residues[resIdx].atomIndices)
        }
        guard !atomsToRemove.isEmpty else { return }

        // Compact once even when a large set of waters is removed.
        var indexMap = [Int](repeating: -1, count: atoms.count)
        var kept: [Atom] = []
        kept.reserveCapacity(max(0, atoms.count - atomsToRemove.count))
        for (i, atom) in atoms.enumerated() where !atomsToRemove.contains(i) {
            indexMap[i] = kept.count
            kept.append(atom)
        }
        atoms = kept

        bonds = bonds.compactMap { bond in
            guard indexMap.indices.contains(bond.atomIndex1), indexMap.indices.contains(bond.atomIndex2) else { return nil }
            let newA = indexMap[bond.atomIndex1], newB = indexMap[bond.atomIndex2]
            guard newA >= 0, newB >= 0 else { return nil }
            return Bond(id: bond.id, atomIndex1: newA, atomIndex2: newB,
                        order: bond.order, isRotatable: bond.isRotatable)
        }

        // Update secondary structure assignments: remove those whose chain's residues are gone
        secondaryStructureAssignments = secondaryStructureAssignments.filter { ssa in
            // Keep if any residue in this range still exists after removal
            atoms.contains { $0.chainID == ssa.chain && $0.residueSeq >= ssa.start && $0.residueSeq <= ssa.end }
        }

        rebuildDerivedData()
    }

    /// Rename a chain: updates all atoms' chainID and rebuilds.
    func renameChain(from oldID: String, to newID: String) {
        guard oldID != newID, !newID.isEmpty else { return }
        let sanitized = Molecule.sanitizeChainID(newID)
        for i in 0..<atoms.count where atoms[i].chainID == oldID {
            atoms[i].chainID = sanitized
        }
        // Update SS assignments
        for i in 0..<secondaryStructureAssignments.count {
            if secondaryStructureAssignments[i].chain == oldID {
                secondaryStructureAssignments[i].chain = sanitized
            }
        }
        rebuildDerivedData()
    }

    /// Merge source chain into target chain: reassigns all atoms from source to target chainID.
    func mergeChains(from sourceID: String, into targetID: String) {
        renameChain(from: sourceID, to: targetID)
    }
}
