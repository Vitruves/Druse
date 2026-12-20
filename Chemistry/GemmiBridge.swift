// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

enum GemmiBridge {

    struct StructureData: Sendable {
        let name: String
        let atoms: [Atom]
        let bonds: [Bond]
    }

    enum GemmiError: Error, LocalizedError {
        case parseFailed(String)

        var errorDescription: String? {
            switch self {
            case .parseFailed(let reason):
                return "gemmi structure parsing failed: \(reason)"
            }
        }
    }

    static func parseStructure(content: String, fileName: String = "structure") throws -> StructureData {
        guard let result = content.withCString({ druse_parse_structure($0) }) else {
            throw GemmiError.parseFailed("druse_parse_structure returned nil")
        }
        defer { druse_free_molecule_result(result) }

        let parsed = result.pointee
        guard parsed.success else {
            throw GemmiError.parseFailed(fixedCString(parsed.errorMessage))
        }

        var atoms: [Atom] = []
        atoms.reserveCapacity(Int(parsed.atomCount))
        for index in 0..<Int(parsed.atomCount) {
            let atom = parsed.atoms[index]
            let element = Element(rawValue: Int(atom.atomicNum)) ?? .C
            let symbol = fixedCString(atom.symbol)
            let atomName = fixedCString(atom.name)
            let residueName = fixedCString(atom.residueName)
            let chainID = fixedCString(atom.chainID)
            let altLoc = fixedCString(atom.altLoc)
            atoms.append(Atom(
                id: index,
                element: element,
                position: SIMD3<Float>(atom.x, atom.y, atom.z),
                name: atomName.isEmpty ? symbol : atomName,
                residueName: residueName.isEmpty ? "UNK" : residueName,
                residueSeq: Int(atom.residueSeq),
                chainID: chainID.isEmpty ? "A" : chainID,
                charge: atom.charge,
                formalCharge: Int(atom.formalCharge),
                isHetAtom: atom.isHetAtom,
                occupancy: atom.occupancy > 0 ? atom.occupancy : 1.0,
                tempFactor: atom.tempFactor,
                altLoc: altLoc,
                insertionCode: fixedCString(atom.insertionCode)
            ))
        }

        var bonds: [Bond] = []
        bonds.reserveCapacity(Int(parsed.bondCount))
        for index in 0..<Int(parsed.bondCount) {
            let bond = parsed.bonds[index]
            let atom1 = Int(bond.atom1)
            let atom2 = Int(bond.atom2)
            guard atoms.indices.contains(atom1), atoms.indices.contains(atom2), atom1 != atom2 else { continue }
            let order: BondOrder = switch Int(bond.order) {
            case 2: .double
            case 3: .triple
            case 4: .aromatic
            default: .single
            }
            bonds.append(Bond(
                id: bonds.count,
                atomIndex1: atom1,
                atomIndex2: atom2,
                order: order
            ))
        }

        let parsedName = fixedCString(parsed.name)
        let name = (parsedName.isEmpty || parsedName == "druse_structure") ? fileName : parsedName
        return StructureData(name: name, atoms: atoms, bonds: bonds)
    }

    // MARK: - Entity Sequence Extraction (SEQRES)

    struct ChainSequence: Sendable {
        let chainID: String
        let residueNames: [String]  // 3-letter codes from SEQRES / entity_poly_seq
    }

    static func entitySequences(content: String) throws -> [ChainSequence] {
        guard let result = content.withCString({ druse_get_entity_sequences($0) }) else {
            throw GemmiError.parseFailed("druse_get_entity_sequences returned nil")
        }
        defer { druse_free_entity_sequence_result(result) }

        let parsed = result.pointee
        guard parsed.success else {
            throw GemmiError.parseFailed(fixedCString(parsed.errorMessage))
        }

        var sequences: [ChainSequence] = []
        sequences.reserveCapacity(Int(parsed.chainCount))

        for i in 0..<Int(parsed.chainCount) {
            let chain = parsed.chains[i]
            let chainID = fixedCString(chain.chainID)

            var residueNames: [String] = []
            residueNames.reserveCapacity(Int(chain.residueCount))
            for j in 0..<Int(chain.residueCount) {
                let name = withUnsafePointer(to: chain.residueNames[j]) { ptr in
                    ptr.withMemoryRebound(to: CChar.self, capacity: 8) { String(cString: $0) }
                }
                residueNames.append(name)
            }

            sequences.append(ChainSequence(chainID: chainID, residueNames: residueNames))
        }

        return sequences
    }

    private static func fixedCString<T>(_ value: T) -> String {
        withUnsafePointer(to: value) { pointer in
            pointer.withMemoryRebound(to: CChar.self, capacity: MemoryLayout<T>.size) { cString in
                String(cString: cString)
            }
        }
    }
}
