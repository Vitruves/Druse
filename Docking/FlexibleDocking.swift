// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Flexible Residue Docking

/// Manages flexible sidechain docking: user selects key binding-site residues (3-6),
/// and the GA simultaneously optimizes ligand pose + sidechain rotamer states.
struct FlexibleResidueConfig: Sendable {
    /// Indices of residues that should be flexible during docking
    var flexibleResidueIndices: [Int] = []
    /// Max number of flexible residues (typically 3-6)
    static let maxFlexibleResidues = 6
    /// Rotamer library resolution (degrees)
    var rotamerResolution: Float = 10.0

    /// When true, pocket-lining residues are automatically selected with soft parameters.
    /// This enables gentle sidechain adjustments without requiring manual residue selection.
    var autoFlex: Bool = false

    /// Soft-flex parameters (used when autoFlex is true)
    static let softFlexWeight: Float = 0.5    // gentler weight on flex-ligand pairwise scoring
    static let softChiStep: Float = 0.25      // ~14° — small rotamer perturbations
    static let fullChiStep: Float = 0.6       // ~34° — standard induced-fit step

    /// Auto-select pocket-lining residues with rotatable sidechains.
    /// Picks up to `maxFlexibleResidues` closest to pocket center, excluding
    /// ALA/GLY/PRO (no rotatable sidechains).
    static func autoSelectResidues(
        protein: [Atom],
        pocket: (center: SIMD3<Float>, residueIndices: [Int])
    ) -> [Int] {
        let pocketResidueSet = Set(pocket.residueIndices)

        // Group protein atoms by residue sequence number
        var residueNames: [Int: String] = [:]
        var residueCBPositions: [Int: SIMD3<Float>] = [:]
        // HETATM groups (waters, ligands, ions) can share a residue number with a polymer
        // residue; they must not decide the residue name or reference position.
        for atom in protein where !atom.isHetAtom {
            let seq = atom.residueSeq
            if residueNames[seq] == nil {
                residueNames[seq] = atom.residueName
            }
            // Use CB (sidechain root) as reference; fall back to CA
            if atom.name == "CB" {
                residueCBPositions[seq] = atom.position
            } else if atom.name == "CA" && residueCBPositions[seq] == nil {
                residueCBPositions[seq] = atom.position
            }
        }

        // Filter to pocket-lining residues that have rotamers
        var candidates: [(seq: Int, distance: Float)] = []
        for seq in pocketResidueSet {
            guard let name = residueNames[seq],
                  RotamerLibrary.rotamers(for: name) != nil,
                  let pos = residueCBPositions[seq] else { continue }
            let dist = simd_distance(pos, pocket.center)
            candidates.append((seq, dist))
        }

        // Sort by distance to pocket center, take closest up to limit
        candidates.sort { $0.distance < $1.distance }
        let selected = Array(candidates.prefix(maxFlexibleResidues).map(\.seq))
        Task { @MainActor in ActivityLog.shared.info("autoSelectResidues: \(pocketResidueSet.count) pocket residues → \(candidates.count) rotamer candidates → \(selected.count) selected", category: .dock) }
        return selected
    }
}

/// Standard amino acid rotamer definitions.
/// Each residue type has named chi angles with allowed discrete states.
struct RotamerLibrary {

    struct ChiAngle: Sendable {
        var atomNames: (String, String, String, String) // 4 atoms defining dihedral
        var allowedAngles: [Float] // in degrees
    }

    struct ResidueRotamers: Sendable {
        var residueName: String
        var chiAngles: [ChiAngle]
    }

    /// Penrose backbone-dependent rotamer library (simplified).
    /// Returns allowed rotamers for standard amino acids.
    static func rotamers(for residueName: String) -> ResidueRotamers? {
        let normalized: String
        switch residueName.trimmingCharacters(in: .whitespaces).uppercased() {
        case "HID", "HIE", "HIP", "HSD", "HSE", "HSP": normalized = "HIS"
        default: normalized = residueName.trimmingCharacters(in: .whitespaces).uppercased()
        }
        switch normalized {
        case "PHE":
            return ResidueRotamers(residueName: "PHE", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD1"), allowedAngles: [80, -10])
            ])
        case "TYR":
            return ResidueRotamers(residueName: "TYR", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD1"), allowedAngles: [80, -10])
            ])
        case "TRP":
            return ResidueRotamers(residueName: "TRP", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD1"), allowedAngles: [-100, 90])
            ])
        case "HIS":
            return ResidueRotamers(residueName: "HIS", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "ND1"), allowedAngles: [-165, 80])
            ])
        case "ASP":
            return ResidueRotamers(residueName: "ASP", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "OD1"), allowedAngles: [-10, 0, 10])
            ])
        case "GLU":
            return ResidueRotamers(residueName: "GLU", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CB", "CG", "CD", "OE1"), allowedAngles: [-10, 0, 10])
            ])
        case "ASN":
            return ResidueRotamers(residueName: "ASN", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "OD1"), allowedAngles: [-20, 0, 20])
            ])
        case "GLN":
            return ResidueRotamers(residueName: "GLN", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CB", "CG", "CD", "OE1"), allowedAngles: [-20, 0, 20])
            ])
        case "LYS":
            return ResidueRotamers(residueName: "LYS", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CB", "CG", "CD", "CE"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CG", "CD", "CE", "NZ"), allowedAngles: [-177, -65, 62])
            ])
        case "ARG":
            return ResidueRotamers(residueName: "ARG", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CB", "CG", "CD", "NE"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CG", "CD", "NE", "CZ"), allowedAngles: [-177, 0])
            ])
        case "SER":
            return ResidueRotamers(residueName: "SER", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "OG"), allowedAngles: [-65, 62, 180])
            ])
        case "THR":
            return ResidueRotamers(residueName: "THR", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "OG1"), allowedAngles: [-65, 62, 180])
            ])
        case "CYS":
            return ResidueRotamers(residueName: "CYS", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "SG"), allowedAngles: [-65, 62, 180])
            ])
        case "MET":
            return ResidueRotamers(residueName: "MET", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "SD"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CB", "CG", "SD", "CE"), allowedAngles: [-177, -65, 62])
            ])
        case "LEU":
            return ResidueRotamers(residueName: "LEU", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG", "CD1"), allowedAngles: [65, 175])
            ])
        case "ILE":
            return ResidueRotamers(residueName: "ILE", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG1"), allowedAngles: [-177, -65, 62]),
                ChiAngle(atomNames: ("CA", "CB", "CG1", "CD1"), allowedAngles: [-177, -65, 62])
            ])
        case "VAL":
            return ResidueRotamers(residueName: "VAL", chiAngles: [
                ChiAngle(atomNames: ("N", "CA", "CB", "CG1"), allowedAngles: [-177, -65, 62])
            ])
        default:
            return nil // ALA, GLY, PRO have no rotatable sidechains
        }
    }

    /// Total number of rotamer states for a residue.
    static func rotamerCount(for residueName: String) -> Int {
        guard let r = rotamers(for: residueName) else { return 1 }
        return r.chiAngles.reduce(1) { $0 * $1.allowedAngles.count }
    }
}
