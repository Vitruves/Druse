// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Multi-Receptor Ensemble Docking (Jalon 3C)

enum ReceptorEnsembleAggregation: String, CaseIterable, Sendable, Codable {
    case best = "Best"
    case boltzmann = "Boltzmann"
    case consensus = "Consensus"

    var help: String {
        switch self {
        case .best: "Rank by best (lowest) energy across all receptor conformations"
        case .boltzmann: "Rank using Boltzmann-weighted free energy -RT·ln(Σ exp(-E_r/RT))"
        case .consensus: "Rank by consensus score combining mean rank and best energy across conformations"
        }
    }
}

struct ReceptorEnsembleMember: Identifiable, Sendable {
    let id: UUID
    let name: String
    let atoms: [Atom]
    let bonds: [Bond]
    let title: String
    var alignmentRMSD: Float = 0

    init(name: String, atoms: [Atom], bonds: [Bond], title: String = "") {
        self.id = UUID()
        self.name = name
        self.atoms = atoms
        self.bonds = bonds
        self.title = title
    }
}

enum ReceptorEnsembleLoader {

    /// Parse all `MODEL ... ENDMDL` frames from a multi-model PDB file (NMR / MD ensemble).
    static func loadPDBModels(url: URL) throws -> [ReceptorEnsembleMember] {
        let content = try String(contentsOf: url, encoding: .utf8)
        let lines = content.components(separatedBy: .newlines)
        let baseName = url.deletingPathExtension().lastPathComponent

        var modelBlocks: [(label: String, lines: [String])] = []
        var headerLines: [String] = []
        var currentModelLines: [String] = []
        var inModel = false
        var currentLabel = "model_1"
        var modelIdx = 0

        for line in lines {
            if line.hasPrefix("MODEL ") || line == "MODEL" {
                inModel = true
                modelIdx += 1
                let num = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                currentLabel = "\(baseName)_M\(num.isEmpty ? "\(modelIdx)" : num)"
                currentModelLines = headerLines
            } else if line.hasPrefix("ENDMDL") {
                if inModel {
                    currentModelLines.append("END")
                    modelBlocks.append((currentLabel, currentModelLines))
                    currentModelLines = []
                    inModel = false
                }
            } else if inModel {
                currentModelLines.append(line)
            } else if line.hasPrefix("HEADER") || line.hasPrefix("TITLE") || line.hasPrefix("CRYST1") {
                headerLines.append(line)
            }
        }

        if modelBlocks.isEmpty {
            let parsed = try PDBParser.parse(url: url)
            guard let prot = parsed.protein, !prot.atoms.isEmpty else { return [] }
            return [ReceptorEnsembleMember(name: baseName, atoms: prot.atoms, bonds: prot.bonds, title: prot.title)]
        }

        var members: [ReceptorEnsembleMember] = []
        members.reserveCapacity(modelBlocks.count)
        for (label, mLines) in modelBlocks {
            let parsed = PDBParser.parse(mLines.joined(separator: "\n"))
            if let prot = parsed.protein, !prot.atoms.isEmpty {
                members.append(ReceptorEnsembleMember(name: label, atoms: prot.atoms, bonds: prot.bonds, title: prot.title))
            }
        }
        return members
    }

    /// Load a single receptor structure file (PDB or mmCIF) as an ensemble member.
    static func loadSingleFile(url: URL) throws -> ReceptorEnsembleMember? {
        let ext = url.pathExtension.lowercased()
        let baseName = url.deletingPathExtension().lastPathComponent
        switch ext {
        case "pdb", "ent":
            let parsed = try PDBParser.parse(url: url)
            guard let prot = parsed.protein, !prot.atoms.isEmpty else { return nil }
            return ReceptorEnsembleMember(name: baseName, atoms: prot.atoms, bonds: prot.bonds, title: prot.title)
        case "cif", "mmcif":
            let parsed = try MMCIFParser.parse(url: url)
            guard !parsed.atoms.isEmpty else { return nil }
            return ReceptorEnsembleMember(name: baseName, atoms: parsed.atoms, bonds: parsed.bonds, title: parsed.title)
        default:
            return nil
        }
    }

    /// Superpose all ensemble members onto `referenceAtoms` using pocket (or all shared) Cα atoms
    /// via exact Horn quaternion Kabsch alignment.
    static func alignMembers(
        _ members: [ReceptorEnsembleMember],
        onto referenceAtoms: [Atom],
        pocketResidueSeqs: Set<Int> = []
    ) -> [ReceptorEnsembleMember] {
        struct CAKey: Hashable { let chain: String; let seq: Int }

        func caMap(_ atoms: [Atom]) -> [CAKey: SIMD3<Float>] {
            var map: [CAKey: SIMD3<Float>] = [:]
            for a in atoms where !a.isHetAtom && a.name.trimmingCharacters(in: .whitespaces) == "CA" {
                let k = CAKey(chain: a.chainID, seq: a.residueSeq)
                if map[k] == nil { map[k] = a.position }
            }
            return map
        }

        let refCA = caMap(referenceAtoms)
        guard refCA.count >= 3 else { return members }

        return members.map { member in
            let mobCA = caMap(member.atoms)
            var sharedKeys = Array(Set(refCA.keys).intersection(mobCA.keys))
            if !pocketResidueSeqs.isEmpty {
                let pocketKeys = sharedKeys.filter { pocketResidueSeqs.contains($0.seq) }
                if pocketKeys.count >= 3 { sharedKeys = pocketKeys }
            }
            guard sharedKeys.count >= 3 else { return member }
            sharedKeys.sort { ($0.chain, $0.seq) < ($1.chain, $1.seq) }
            let src = sharedKeys.map { mobCA[$0]! }
            let dst = sharedKeys.map { refCA[$0]! }
            guard let aligned = TriangleMatcher.kabschAlignment(source: src, target: dst) else { return member }

            var updatedAtoms = member.atoms
            for i in updatedAtoms.indices {
                updatedAtoms[i].position = aligned.rotation.act(updatedAtoms[i].position) + aligned.translation
            }
            var copy = ReceptorEnsembleMember(
                name: member.name,
                atoms: updatedAtoms,
                bonds: member.bonds,
                title: member.title
            )
            copy.alignmentRMSD = aligned.rmsd
            return copy
        }
    }

    /// Aggregate top energies across receptor conformations according to `mode`.
    static func aggregateScore(
        energiesByReceptor: [Float],
        mode: ReceptorEnsembleAggregation
    ) -> Float {
        let valid = energiesByReceptor.filter(\.isFinite)
        guard !valid.isEmpty else { return .infinity }
        switch mode {
        case .best:
            return valid.min() ?? .infinity
        case .boltzmann:
            let rt: Float = 0.59248
            let minE = valid.min() ?? 0
            var sumExp: Double = 0
            for e in valid {
                sumExp += exp(Double(-(e - minE) / rt))
            }
            return minE - rt * Float(log(max(sumExp / Double(valid.count), 1e-12)))
        case .consensus:
            let sorted = valid.sorted()
            let topK = Array(sorted.prefix(min(3, sorted.count)))
            return topK.reduce(0, +) / Float(topK.count)
        }
    }
}
