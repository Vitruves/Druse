// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Covalent Reaction Library & Orchestrator (Jalon 3A)

struct CovalentReactionDef: Identifiable, Sendable, Hashable {
    let id: String
    let name: String
    let warheadSMARTS: String
    let reactiveMatchIndex: Int
    let partnerMatchIndex: Int
    let leavingGroupMatchIndex: Int
    let breakRingBond: Bool
    let targetResidues: [String]
    let bondLengthCys: Float
    let bondLengthSerThrTyr: Float
    let bondLengthLysHis: Float

    func bondLength(for residueName: String) -> Float {
        switch residueName.uppercased() {
        case "CYS": return bondLengthCys
        case "SER", "THR", "TYR": return bondLengthSerThrTyr
        default: return bondLengthLysHis
        }
    }
}

enum CovalentReactionLibrary {

    /// 16 standard medicinal-chemistry covalent warhead reaction definitions.
    static let all: [CovalentReactionDef] = [
        CovalentReactionDef(
            id: "michael_acrylamide",
            name: "Michael Acceptor (Acrylamide / Enoate)",
            warheadSMARTS: "[CH2,CH]=[CH]C(=O)[N,O,C]",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["CYS", "LYS", "SER"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.47
        ),
        CovalentReactionDef(
            id: "michael_vinylsulfone",
            name: "Michael Acceptor (Vinyl Sulfone)",
            warheadSMARTS: "[CH2,CH]=[CH]S(=O)(=O)",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["CYS", "LYS"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.47
        ),
        CovalentReactionDef(
            id: "michael_maleimide",
            name: "Maleimide Conjugate Addition",
            warheadSMARTS: "[C;R]1=[C;R]C(=O)NC1=O",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["CYS"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.47
        ),
        CovalentReactionDef(
            id: "nitrile",
            name: "Nitrile (Thioimidate / Imidate)",
            warheadSMARTS: "[C]#[N]",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["CYS", "SER"],
            bondLengthCys: 1.78, bondLengthSerThrTyr: 1.38, bondLengthLysHis: 1.42
        ),
        CovalentReactionDef(
            id: "haloacetamide",
            name: "Alpha-Haloacetamide (SN2)",
            warheadSMARTS: "[CH2]([Cl,Br,I])C(=O)N",
            reactiveMatchIndex: 0, partnerMatchIndex: -1, leavingGroupMatchIndex: 1, breakRingBond: false,
            targetResidues: ["CYS", "LYS", "HIS"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.47
        ),
        CovalentReactionDef(
            id: "haloketone",
            name: "Alpha-Haloketone (SN2)",
            warheadSMARTS: "[CH2]([F,Cl,Br])C(=O)[C]",
            reactiveMatchIndex: 0, partnerMatchIndex: -1, leavingGroupMatchIndex: 1, breakRingBond: false,
            targetResidues: ["CYS", "HIS", "SER"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.47
        ),
        CovalentReactionDef(
            id: "epoxide",
            name: "Epoxide Ring Opening",
            warheadSMARTS: "[C;r3]1[O;r3][C;r3]1",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: true,
            targetResidues: ["CYS", "SER", "THR", "LYS", "HIS"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.47
        ),
        CovalentReactionDef(
            id: "aldehyde",
            name: "Aldehyde (Hemithioacetal / Hemiacetal)",
            warheadSMARTS: "[CH1](=O)",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["CYS", "SER", "THR", "LYS"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.45
        ),
        CovalentReactionDef(
            id: "ketoamide",
            name: "Alpha-Ketoamide / Activated Ketone",
            warheadSMARTS: "[C](=O)C(=O)N",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["CYS", "SER", "THR"],
            bondLengthCys: 1.82, bondLengthSerThrTyr: 1.43, bondLengthLysHis: 1.47
        ),
        CovalentReactionDef(
            id: "boronic_acid",
            name: "Boronic Acid / Boronate Adduct",
            warheadSMARTS: "[B]([O])[O]",
            reactiveMatchIndex: 0, partnerMatchIndex: -1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["SER", "THR", "LYS"],
            bondLengthCys: 1.88, bondLengthSerThrTyr: 1.50, bondLengthLysHis: 1.56
        ),
        CovalentReactionDef(
            id: "beta_lactam",
            name: "Beta-Lactam Acylation (Ring Opening)",
            warheadSMARTS: "[C;r4](=O)[N;r4]",
            reactiveMatchIndex: 0, partnerMatchIndex: 2, leavingGroupMatchIndex: -1, breakRingBond: true,
            targetResidues: ["SER", "CYS"],
            bondLengthCys: 1.78, bondLengthSerThrTyr: 1.36, bondLengthLysHis: 1.38
        ),
        CovalentReactionDef(
            id: "sulfonyl_fluoride",
            name: "Sulfonyl Fluoride (SuFEx)",
            warheadSMARTS: "[S](=O)(=O)[F]",
            reactiveMatchIndex: 0, partnerMatchIndex: -1, leavingGroupMatchIndex: 3, breakRingBond: false,
            targetResidues: ["SER", "TYR", "LYS", "HIS", "CYS"],
            bondLengthCys: 2.05, bondLengthSerThrTyr: 1.60, bondLengthLysHis: 1.63
        ),
        CovalentReactionDef(
            id: "disulfide",
            name: "Disulfide Exchange",
            warheadSMARTS: "[S][S]",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: true,
            targetResidues: ["CYS"],
            bondLengthCys: 2.05, bondLengthSerThrTyr: 1.65, bondLengthLysHis: 1.70
        ),
        CovalentReactionDef(
            id: "isothiocyanate",
            name: "Isothiocyanate Addition",
            warheadSMARTS: "[C](=S)=[N]",
            reactiveMatchIndex: 0, partnerMatchIndex: 2, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["LYS", "CYS"],
            bondLengthCys: 1.78, bondLengthSerThrTyr: 1.38, bondLengthLysHis: 1.36
        ),
        CovalentReactionDef(
            id: "activated_ester",
            name: "Activated Ester / Carbamate Acylation",
            warheadSMARTS: "[C](=O)[O][c]",
            reactiveMatchIndex: 0, partnerMatchIndex: 2, leavingGroupMatchIndex: -1, breakRingBond: true,
            targetResidues: ["SER", "CYS", "THR"],
            bondLengthCys: 1.78, bondLengthSerThrTyr: 1.36, bondLengthLysHis: 1.38
        ),
        CovalentReactionDef(
            id: "alkyne",
            name: "Thiol-Yne Addition (Activated Alkyne)",
            warheadSMARTS: "[C]#[C]C(=O)",
            reactiveMatchIndex: 0, partnerMatchIndex: 1, leavingGroupMatchIndex: -1, breakRingBond: false,
            targetResidues: ["CYS"],
            bondLengthCys: 1.78, bondLengthSerThrTyr: 1.40, bondLengthLysHis: 1.42
        )
    ]

    static func reaction(id: String) -> CovalentReactionDef? {
        all.first { $0.id.lowercased() == id.lowercased() }
    }
}

// MARK: - Covalent Target & Setup

struct CovalentTargetSite: Sendable {
    let residueName: String
    let chainID: String
    let residueSeq: Int
    let nucleophileAtomIndex: Int
    let nucleophileAtomName: String
    let nucleophilePosition: SIMD3<Float>
    let parentPosition: SIMD3<Float>

    /// Ideal 3D coordinate for the ligand's electrophilic heavy atom along the nucleophile bond vector.
    func attachmentAnchor(bondLength: Float) -> SIMD3<Float> {
        let dir = nucleophilePosition - parentPosition
        let len = simd_length(dir)
        let unit = len > 1e-4 ? (dir / len) : SIMD3<Float>(0, 1, 0)
        return nucleophilePosition + unit * bondLength
    }
}

struct CovalentPreparationOutput: Sendable {
    let reaction: CovalentReactionDef
    let targetSite: CovalentTargetSite
    let adductData: MoleculeData
    let reactiveHeavyIndex: Int
    let bondLength: Float
    let anchorPosition: SIMD3<Float>
    let anchorConstraint: PharmacophoreConstraintDef
}

enum CovalentDockingHelper {

    /// Nucleophile heavy atom and parent heavy atom for each reactive residue type.
    private static let nucleophileTable: [String: (nuc: String, parent: String)] = [
        "CYS": ("SG", "CB"),
        "SER": ("OG", "CB"),
        "THR": ("OG1", "CB"),
        "LYS": ("NZ", "CE"),
        "TYR": ("OH", "CZ"),
        "HIS": ("NE2", "CE1"),
        "HID": ("NE2", "CE1"),
        "HIE": ("ND1", "CE1")
    ]

    /// Resolve a target nucleophilic residue (chainID, residueSeq) in `proteinAtoms`.
    static func resolveTargetSite(
        proteinAtoms: [Atom],
        chainID: String?,
        residueSeq: Int
    ) -> CovalentTargetSite? {
        let matching = proteinAtoms.enumerated().filter { _, a in
            !a.isHetAtom && a.residueSeq == residueSeq &&
            (chainID == nil || a.chainID.uppercased() == chainID!.uppercased())
        }
        guard let first = matching.first else { return nil }
        let resName = first.element.residueName.trimmingCharacters(in: .whitespaces).uppercased()
        guard let pair = nucleophileTable[resName] else { return nil }
        guard let nucEntry = matching.first(where: { $0.element.name.trimmingCharacters(in: .whitespaces).uppercased() == pair.nuc }) else {
            return nil
        }
        let parentPos = matching.first(where: {
            $0.element.name.trimmingCharacters(in: .whitespaces).uppercased() == pair.parent
        })?.element.position ?? (nucEntry.element.position - SIMD3<Float>(0, 1.5, 0))

        return CovalentTargetSite(
            residueName: resName,
            chainID: nucEntry.element.chainID,
            residueSeq: residueSeq,
            nucleophileAtomIndex: nucEntry.offset,
            nucleophileAtomName: pair.nuc,
            nucleophilePosition: nucEntry.element.position,
            parentPosition: parentPos
        )
    }

    /// Detect or apply a covalent reaction on a ligand and produce the prepared 3D adduct
    /// plus its tight GPU attachment constraint.
    static func prepare(
        ligandName: String,
        ligandSMILES: String?,
        ligandMolBlock: String,
        targetSite: CovalentTargetSite,
        reactionID: String? = nil
    ) -> CovalentPreparationOutput? {
        let candidates: [CovalentReactionDef]
        if let rid = reactionID, !rid.isEmpty, rid.lowercased() != "auto" {
            guard let rxn = CovalentReactionLibrary.reaction(id: rid) else { return nil }
            candidates = [rxn]
        } else {
            let resUpper = targetSite.residueName.uppercased()
            candidates = CovalentReactionLibrary.all.filter {
                $0.targetResidues.contains(resUpper) || (resUpper == "HID" || resUpper == "HIE") && $0.targetResidues.contains("HIS")
            }
        }

        let useSmiles = (ligandSMILES != nil && !(ligandSMILES!.isEmpty))
        let inputStr = useSmiles ? ligandSMILES! : ligandMolBlock

        for rxn in candidates {
            if let adduct = RDKitBridge.prepareCovalentAdduct(
                ligandSmilesOrMol: inputStr,
                isMolBlock: !useSmiles,
                name: "\(ligandName)_cov",
                warheadSmarts: rxn.warheadSMARTS,
                reactiveMatchIndex: rxn.reactiveMatchIndex,
                partnerMatchIndex: rxn.partnerMatchIndex,
                leavingGroupMatchIndex: rxn.leavingGroupMatchIndex,
                breakRingBond: rxn.breakRingBond
            ) {
                let bondLen = rxn.bondLength(for: targetSite.residueName)
                let anchorPos = targetSite.attachmentAnchor(bondLength: bondLen)
                var constraint = PharmacophoreConstraintDef(
                    targetScope: .atom,
                    interactionType: .hydrophobic,
                    strength: .soft(kcalPerAngstromSq: 250.0),
                    distanceThreshold: 0.12,
                    sourceType: .ligand,
                    ligandAtomIndex: adduct.reactiveHeavyIndex,
                    residueName: "\(targetSite.residueName)\(targetSite.residueSeq)",
                    atomName: targetSite.nucleophileAtomName
                )
                constraint.targetPositions = [anchorPos]
                constraint.groupID = 0
                return CovalentPreparationOutput(
                    reaction: rxn,
                    targetSite: targetSite,
                    adductData: adduct.molecule,
                    reactiveHeavyIndex: adduct.reactiveHeavyIndex,
                    bondLength: bondLen,
                    anchorPosition: anchorPos,
                    anchorConstraint: constraint
                )
            }
        }
        return nil
    }
}
