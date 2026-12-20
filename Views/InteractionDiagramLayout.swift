// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// MARK: - Side Chain Templates
//
// A residue is drawn as a label, which stands for its backbone and Cα, with the
// side chain in skeletal style beside it. An interaction line ends on the atom
// that makes the contact (or on a ring centroid for π contacts), not on the label.
//
// Template coordinates are in a local frame: Cα at the origin, CB one bond
// length along +x, every bond the same length and every angle 120° (or the
// regular ring angle). A template is only ever moved rigidly, so a drawn side
// chain keeps that geometry.

/// Bond length (in diagram points) shared by the ligand depiction and the
/// residue side chains, so both are drawn at the same scale.
let kDiagramBondLength: CGFloat = 28

struct SideChainAtom: Sendable {
    let name: String
    let offset: CGPoint     // local coords relative to Cα
    let element: Element
}

struct SideChainBond: Sendable {
    let from: Int
    let to: Int
    let order: Int          // 1=single, 2=double (kekulized)
    let isAromatic: Bool    // true for ring bonds in PHE/TYR/HIS/TRP
}

/// A bond that leaves the residue (peptide bond, disulfide): drawn as a stub from
/// `atom` to `offset`, cut by a wavy line.
struct SideChainBreak: Sendable {
    let atom: Int
    let offset: CGPoint
}

struct SideChainTemplate: Sendable {
    let atoms: [SideChainAtom]
    let bonds: [SideChainBond]
    let aromaticRings: [[Int]]   // atom-index sets per aromatic ring
    /// Bonds of which exactly one is double, wherever the protonation state puts
    /// it: the carboxylate C=O, the guanidinium and imidazole C=N.
    let mobileDoubleBonds: [Int]
    /// Atoms bonded to Cα: CB, and in proline also the ring N.
    let backboneLinks: [Int]
    let chainBreaks: [SideChainBreak]

    init(atoms: [SideChainAtom], bonds: [SideChainBond], aromaticRings: [[Int]],
         mobileDoubleBonds: [Int] = [], backboneLinks: [Int]? = nil, chainBreaks: [SideChainBreak] = []) {
        self.atoms = atoms
        self.bonds = bonds
        self.aromaticRings = aromaticRings
        self.mobileDoubleBonds = mobileDoubleBonds
        self.backboneLinks = backboneLinks ?? (atoms.isEmpty ? [] : [0])
        self.chainBreaks = chainBreaks
    }
}

/// Side chain templates for the 20 standard amino acids.
/// Only functional group atoms are included (not Cα/backbone).
let sideChainTemplates: [String: SideChainTemplate] = {
    typealias A = SideChainAtom
    typealias B = SideChainBond
    let s = kDiagramBondLength
    let h: CGFloat = s * 0.866  // sin(60°) — used for both hexagons and zigzag y-offsets

    var t: [String: SideChainTemplate] = [:]

    // No side chain
    t["GLY"] = SideChainTemplate(atoms: [], bonds: [], aromaticRings: [])

    // Simple
    t["ALA"] = SideChainTemplate(
        atoms: [A(name: "CB", offset: CGPoint(x: s, y: 0), element: .C)],
        bonds: [],
        aromaticRings: [])

    // Branching aliphatics — proper Y at CB with 120° bond angles.
    t["VAL"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG1", offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "CG2", offset: CGPoint(x: s * 1.5, y:  h), element: .C)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 0, to: 2, order: 1, isAromatic: false)],
        aromaticRings: [])

    t["LEU"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG",  offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "CD1", offset: CGPoint(x: s * 2.5, y: -h), element: .C),
                A(name: "CD2", offset: CGPoint(x: s, y: -h * 2), element: .C)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 1, isAromatic: false),
                B(from: 1, to: 3, order: 1, isAromatic: false)],
        aromaticRings: [])

    // ILE — Y at CB (CG1 upper, CG2 lower); CG1-CD1 zigzag right.
    t["ILE"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG1", offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "CG2", offset: CGPoint(x: s * 1.5, y:  h), element: .C),
                A(name: "CD1", offset: CGPoint(x: s * 2.5, y: -h), element: .C)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 0, to: 2, order: 1, isAromatic: false),
                B(from: 1, to: 3, order: 1, isAromatic: false)],
        aromaticRings: [])

    // PRO — regular pyrrolidine pentagon Cα–CB–CG–CD–N; the N closes it back onto Cα.
    t["PRO"] = {
        var atoms = [A(name: "CB", offset: CGPoint(x: s, y: 0), element: .C)]
        var heading: CGFloat = 0
        for (name, element) in [("CG", Element.C), ("CD", .C), ("N", .N)] {
            heading -= 2 * .pi / 5
            let previous = atoms[atoms.count - 1].offset
            atoms.append(A(name: name, offset: CGPoint(x: previous.x + s * cos(heading),
                                                       y: previous.y + s * sin(heading)), element: element))
        }
        return SideChainTemplate(
            atoms: atoms,
            bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                    B(from: 1, to: 2, order: 1, isAromatic: false),
                    B(from: 2, to: 3, order: 1, isAromatic: false)],
            aromaticRings: [],
            backboneLinks: [0, 3])
    }()

    // Hydroxyl / thiol — slight zigzag for visual variety.
    t["SER"] = SideChainTemplate(
        atoms: [A(name: "CB", offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "OG", offset: CGPoint(x: s * 1.5, y: -h), element: .O)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false)],
        aromaticRings: [])

    t["THR"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "OG1", offset: CGPoint(x: s * 1.5, y: -h), element: .O),
                A(name: "CG2", offset: CGPoint(x: s * 1.5, y:  h), element: .C)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 0, to: 2, order: 1, isAromatic: false)],
        aromaticRings: [])

    t["CYS"] = SideChainTemplate(
        atoms: [A(name: "CB", offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "SG", offset: CGPoint(x: s * 1.5, y: -h), element: .S)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false)],
        aromaticRings: [])

    // MET — proper zigzag CB-CG-SD-CE with 120° angles at every vertex.
    t["MET"] = SideChainTemplate(
        atoms: [A(name: "CB", offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG", offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "SD", offset: CGPoint(x: s * 2.5, y: -h), element: .S),
                A(name: "CE", offset: CGPoint(x: s * 3, y: 0), element: .C)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 1, isAromatic: false),
                B(from: 2, to: 3, order: 1, isAromatic: false)],
        aromaticRings: [])

    // Carboxylate / amide. The acid C=O is drawn on whichever oxygen carries no hydrogen.
    t["ASP"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG",  offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "OD1", offset: CGPoint(x: s * 2.5, y: -h), element: .O),
                A(name: "OD2", offset: CGPoint(x: s, y: -h * 2), element: .O)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 2, isAromatic: false),
                B(from: 1, to: 3, order: 1, isAromatic: false)],
        aromaticRings: [],
        mobileDoubleBonds: [1, 2])

    t["GLU"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG",  offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "CD",  offset: CGPoint(x: s * 2.5, y: -h), element: .C),
                A(name: "OE1", offset: CGPoint(x: s * 3, y: 0), element: .O),
                A(name: "OE2", offset: CGPoint(x: s * 3, y: -h * 2), element: .O)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 1, isAromatic: false),
                B(from: 2, to: 3, order: 2, isAromatic: false),
                B(from: 2, to: 4, order: 1, isAromatic: false)],
        aromaticRings: [],
        mobileDoubleBonds: [2, 3])

    t["ASN"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG",  offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "OD1", offset: CGPoint(x: s * 2.5, y: -h), element: .O),
                A(name: "ND2", offset: CGPoint(x: s, y: -h * 2), element: .N)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 2, isAromatic: false),
                B(from: 1, to: 3, order: 1, isAromatic: false)],
        aromaticRings: [])

    t["GLN"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG",  offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "CD",  offset: CGPoint(x: s * 2.5, y: -h), element: .C),
                A(name: "OE1", offset: CGPoint(x: s * 3, y: 0), element: .O),
                A(name: "NE2", offset: CGPoint(x: s * 3, y: -h * 2), element: .N)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 1, isAromatic: false),
                B(from: 2, to: 3, order: 2, isAromatic: false),
                B(from: 2, to: 4, order: 1, isAromatic: false)],
        aromaticRings: [])

    // Charged — zigzag chains; the guanidinium C=N sits on the nitrogen with the charge.
    t["LYS"] = SideChainTemplate(
        atoms: [A(name: "CB", offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG", offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "CD", offset: CGPoint(x: s * 2.5, y: -h), element: .C),
                A(name: "CE", offset: CGPoint(x: s * 3, y: 0), element: .C),
                A(name: "NZ", offset: CGPoint(x: s * 4, y: 0), element: .N)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 1, isAromatic: false),
                B(from: 2, to: 3, order: 1, isAromatic: false),
                B(from: 3, to: 4, order: 1, isAromatic: false)],
        aromaticRings: [])

    t["ARG"] = SideChainTemplate(
        atoms: [A(name: "CB",  offset: CGPoint(x: s, y: 0), element: .C),
                A(name: "CG",  offset: CGPoint(x: s * 1.5, y: -h), element: .C),
                A(name: "CD",  offset: CGPoint(x: s * 2.5, y: -h), element: .C),
                A(name: "NE",  offset: CGPoint(x: s * 3, y: 0), element: .N),
                A(name: "CZ",  offset: CGPoint(x: s * 4, y: 0), element: .C),
                A(name: "NH1", offset: CGPoint(x: s * 4.5, y: -h), element: .N),
                A(name: "NH2", offset: CGPoint(x: s * 4.5, y:  h), element: .N)],
        bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                B(from: 1, to: 2, order: 1, isAromatic: false),
                B(from: 2, to: 3, order: 1, isAromatic: false),
                B(from: 3, to: 4, order: 1, isAromatic: false),
                B(from: 4, to: 5, order: 2, isAromatic: false),
                B(from: 4, to: 6, order: 1, isAromatic: false)],
        aromaticRings: [],
        mobileDoubleBonds: [4, 5])

    // Aromatic — CB→CG turns 60° off the Cα→CB axis (a 120° angle at CB) and is the
    // ring axis; rings carry explicit Kekulé double bonds.
    let cb = CGPoint(x: s, y: 0)
    /// Point `along` the CB→CG axis from CB and `across` it.
    func pt(_ along: CGFloat, _ across: CGFloat) -> CGPoint {
        CGPoint(x: cb.x + 0.5 * along + 0.866 * across, y: cb.y - 0.866 * along + 0.5 * across)
    }

    func kinkedPhenyl(withOH: Bool) -> SideChainTemplate {
        var atoms = [
            A(name: "CB",  offset: cb, element: .C),
            A(name: "CG",  offset: pt(s, 0), element: .C),
            A(name: "CD1", offset: pt(s * 1.5, -h), element: .C),
            A(name: "CE1", offset: pt(s * 2.5, -h), element: .C),
            A(name: "CZ",  offset: pt(s * 3.0, 0), element: .C),
            A(name: "CE2", offset: pt(s * 2.5,  h), element: .C),
            A(name: "CD2", offset: pt(s * 1.5,  h), element: .C),
        ]
        var bonds = [
            B(from: 0, to: 1, order: 1, isAromatic: false),
            B(from: 1, to: 2, order: 2, isAromatic: true),
            B(from: 2, to: 3, order: 1, isAromatic: true),
            B(from: 3, to: 4, order: 2, isAromatic: true),
            B(from: 4, to: 5, order: 1, isAromatic: true),
            B(from: 5, to: 6, order: 2, isAromatic: true),
            B(from: 6, to: 1, order: 1, isAromatic: true),
        ]
        if withOH {
            atoms.append(A(name: "OH", offset: pt(s * 4.0, 0), element: .O))
            bonds.append(B(from: 4, to: 7, order: 1, isAromatic: false))
        }
        return SideChainTemplate(atoms: atoms, bonds: bonds, aromaticRings: [[1, 2, 3, 4, 5, 6]])
    }

    t["PHE"] = kinkedPhenyl(withOH: false)
    t["TYR"] = kinkedPhenyl(withOH: true)

    // HIS — imidazole. CG=CD2 is fixed; the second double bond is ND1=CE1 when NE2
    // carries the hydrogen (and in the cation), CE1=NE2 when ND1 does.
    t["HIS"] = {
        let r = s / (2 * sin(.pi / 5))
        func v(_ deg: CGFloat) -> CGPoint {
            let rad = deg * .pi / 180
            return pt(s + r + r * cos(rad), -r * sin(rad))
        }
        return SideChainTemplate(
            atoms: [A(name: "CB",  offset: cb, element: .C),
                    A(name: "CG",  offset: v(180), element: .C),
                    A(name: "ND1", offset: v(108), element: .N),
                    A(name: "CE1", offset: v(36),  element: .C),
                    A(name: "NE2", offset: v(-36), element: .N),
                    A(name: "CD2", offset: v(-108), element: .C)],
            bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),
                    B(from: 1, to: 2, order: 1, isAromatic: true),
                    B(from: 2, to: 3, order: 2, isAromatic: true),
                    B(from: 3, to: 4, order: 1, isAromatic: true),
                    B(from: 4, to: 5, order: 1, isAromatic: true),
                    B(from: 5, to: 1, order: 2, isAromatic: true)],
            aromaticRings: [[1, 2, 3, 4, 5]],
            mobileDoubleBonds: [2, 3])
    }()

    // TRP — indole: a regular pyrrole on the CB→CG axis fused to a regular benzene.
    t["TRP"] = {
        let CG  = pt(s, 0)
        let CD1 = pt(s * 1.588, -s * 0.809)
        let NE1 = pt(s * 2.539, -s * 0.500)
        let CE2 = pt(s * 2.539,  s * 0.500)
        let CD2 = pt(s * 1.588,  s * 0.809)
        let CE3 = pt(s * 1.380,  s * 1.785)
        let CZ3 = pt(s * 2.123,  s * 2.455)
        let CH2 = pt(s * 3.073,  s * 2.146)
        let CZ2 = pt(s * 3.281,  s * 1.169)

        return SideChainTemplate(
            atoms: [A(name: "CB",  offset: cb, element: .C),
                    A(name: "CG",  offset: CG, element: .C),
                    A(name: "CD1", offset: CD1, element: .C),
                    A(name: "NE1", offset: NE1, element: .N),
                    A(name: "CE2", offset: CE2, element: .C),
                    A(name: "CD2", offset: CD2, element: .C),
                    A(name: "CE3", offset: CE3, element: .C),
                    A(name: "CZ3", offset: CZ3, element: .C),
                    A(name: "CH2", offset: CH2, element: .C),
                    A(name: "CZ2", offset: CZ2, element: .C)],
            bonds: [B(from: 0, to: 1, order: 1, isAromatic: false),  // CB-CG
                    B(from: 1, to: 2, order: 2, isAromatic: true),   // CG=CD1
                    B(from: 2, to: 3, order: 1, isAromatic: true),   // CD1-NE1
                    B(from: 3, to: 4, order: 1, isAromatic: true),   // NE1-CE2
                    B(from: 4, to: 5, order: 2, isAromatic: true),   // CE2=CD2 (fused)
                    B(from: 5, to: 1, order: 1, isAromatic: true),   // CD2-CG
                    B(from: 5, to: 6, order: 1, isAromatic: true),   // CD2-CE3
                    B(from: 6, to: 7, order: 2, isAromatic: true),   // CE3=CZ3
                    B(from: 7, to: 8, order: 1, isAromatic: true),   // CZ3-CH2
                    B(from: 8, to: 9, order: 2, isAromatic: true),   // CH2=CZ2
                    B(from: 9, to: 4, order: 1, isAromatic: true)],  // CZ2-CE2
            aromaticRings: [[1, 2, 3, 4, 5],
                            [4, 5, 6, 7, 8, 9]])
    }()

    return t
}()

// MARK: - Aromatic Ring Detection (ligand)

/// Find all aromatic 5- and 6-membered rings in the kekulized bond graph.
/// A ring is "aromatic" iff every atom in it has `isAromatic[i] == true`
/// (per-atom aromaticity is captured before kekulization in the C++ side).
func detectAromaticRings(bonds: [(Int, Int, Int)],
                          atomCount: Int,
                          isAromatic: [Bool]) -> [[Int]] {
    var adj: [[Int]] = Array(repeating: [], count: atomCount)
    for (a1, a2, _) in bonds {
        guard a1 < atomCount, a2 < atomCount else { continue }
        adj[a1].append(a2); adj[a2].append(a1)
    }
    var allRings: [[Int]] = []
    var globalSeen = Set<Int>()
    for start in 0..<atomCount where !adj[start].isEmpty && !globalSeen.contains(start) {
        var comp: [Int] = []; var queue = [start]; var seen = Set([start])
        while !queue.isEmpty {
            let n = queue.removeFirst(); comp.append(n)
            for nb in adj[n] where !seen.contains(nb) { seen.insert(nb); queue.append(nb) }
        }
        globalSeen.formUnion(seen)
        let compSet = Set(comp)
        for ringSize in [5, 6] {
            for s in comp {
                var path = [s]
                findRingDFS(cur: s, start: s, depth: 1, maxDepth: ringSize,
                            path: &path, adj: adj, nodes: compSet, rings: &allRings)
            }
        }
    }
    var unique = Set<[Int]>()
    return allRings
        .filter { ring in ring.allSatisfy { idx in idx < isAromatic.count && isAromatic[idx] } }
        .filter { unique.insert(canonRing($0)).inserted }
}

private func findRingDFS(cur: Int, start: Int, depth: Int, maxDepth: Int,
                          path: inout [Int], adj: [[Int]], nodes: Set<Int>, rings: inout [[Int]]) {
    if depth == maxDepth {
        if adj[cur].contains(start) { rings.append(Array(path)) }
        return
    }
    for next in adj[cur] {
        guard nodes.contains(next), !path.contains(next) else { continue }
        if next == start && depth > 2 { continue }
        path.append(next)
        findRingDFS(cur: next, start: start, depth: depth + 1, maxDepth: maxDepth,
                    path: &path, adj: adj, nodes: nodes, rings: &rings)
        path.removeLast()
    }
}

private func canonRing(_ ring: [Int]) -> [Int] {
    guard let minVal = ring.min(), let minIdx = ring.firstIndex(of: minVal) else { return ring }
    let rot = Array(ring[minIdx...]) + Array(ring[..<minIdx])
    let rev = [rot[0]] + rot[1...].reversed()
    return rot.lexicographicallyPrecedes(rev) ? rot : rev
}

/// Template key for a residue name: protonation-state and force-field
/// variants (HID/HIE/HIP, ASH, GLH, LYN, CYX, …) share the standard template.
func canonicalResidueName(_ name: String) -> String {
    switch name {
    case "HID", "HIE", "HIP", "HSD", "HSE", "HSP": "HIS"
    case "ASH": "ASP"
    case "GLH": "GLU"
    case "LYN": "LYS"
    case "CYX", "CYM": "CYS"
    case "TYM": "TYR"
    default: name
    }
}

// MARK: - Backbone groups, chain breaks, contact directions

extension SideChainTemplate {
    /// Backbone amide N on Cα, 120° from CB.
    static let backboneAmide = SideChainTemplate(
        atoms: [SideChainAtom(name: "N", offset: CGPoint(x: -0.5 * kDiagramBondLength, y: 0.866 * kDiagramBondLength),
                              element: .N)],
        bonds: [], aromaticRings: [])

    /// Backbone carbonyl on Cα, 120° from CB and from the amide N.
    static let backboneCarbonyl = SideChainTemplate(
        atoms: [SideChainAtom(name: "C", offset: CGPoint(x: -0.5 * kDiagramBondLength, y: -0.866 * kDiagramBondLength),
                              element: .C),
                SideChainAtom(name: "O", offset: CGPoint(x: -1.5 * kDiagramBondLength, y: -0.866 * kDiagramBondLength),
                              element: .O)],
        bonds: [SideChainBond(from: 0, to: 1, order: 2, isAromatic: false)], aromaticRings: [])

    /// Both templates, drawn from the same Cα.
    func merging(_ other: SideChainTemplate) -> SideChainTemplate {
        let shift = atoms.count
        return SideChainTemplate(
            atoms: atoms + other.atoms,
            bonds: bonds + other.bonds.map {
                SideChainBond(from: $0.from + shift, to: $0.to + shift, order: $0.order, isAromatic: $0.isAromatic)
            },
            aromaticRings: aromaticRings + other.aromaticRings.map { $0.map { $0 + shift } },
            mobileDoubleBonds: mobileDoubleBonds + other.mobileDoubleBonds.map { $0 + bonds.count },
            backboneLinks: backboneLinks + other.backboneLinks.map { $0 + shift },
            chainBreaks: chainBreaks + other.chainBreaks.map { SideChainBreak(atom: $0.atom + shift, offset: $0.offset) })
    }

    /// Unit vectors from `atom` to everything it is bonded to: template atoms, Cα
    /// for a backbone link, the far end of a chain break.
    private func bondDirections(from atom: Int) -> [CGPoint] {
        let p = atoms[atom].offset
        var ends = bonds.compactMap { $0.from == atom ? atoms[$0.to].offset : $0.to == atom ? atoms[$0.from].offset : nil }
        if backboneLinks.contains(atom) { ends.append(.zero) }
        ends += chainBreaks.filter { $0.atom == atom }.map(\.offset)
        return ends.map { unit($0 - p) }
    }

    /// Unit direction in which a contact leaves `atom`: along its free valence (an
    /// X–H bond or a lone pair), away from everything it is bonded to.
    func approachDirection(atom: Int) -> CGPoint {
        let bonded = bondDirections(from: atom).reduce(CGPoint.zero, +)
        return hypot(bonded.x, bonded.y) > 0.25 ? unit(.zero - bonded) : unit(atoms[atom].offset)
    }

    /// Unit direction from which a contact reaches the centre of ring `members`:
    /// the side facing away from the ring's substituents.
    func approachDirection(ring members: [Int]) -> CGPoint {
        let center = centroid(members.map { atoms[$0].offset })
        let inRing = Set(members)
        let substituents = bonds.compactMap { bond -> CGPoint? in
            guard inRing.contains(bond.from) != inRing.contains(bond.to) else { return nil }
            return atoms[inRing.contains(bond.from) ? bond.to : bond.from].offset
        }
        let away = substituents.reduce(CGPoint.zero) { $0 + (center - $1) }
        if hypot(away.x, away.y) > kDiagramBondLength * 0.25 { return unit(away) }
        // Substituents on opposite sides (tyrosine): come in across the ring.
        guard let first = substituents.first else { return unit(center) }
        return unit(CGPoint(x: center.y - first.y, y: first.x - center.x))
    }

    /// The template with one more bond out of the residue from `atom`: a short stub
    /// 120° from its other bonds, leaving the last trigonal position to a contact.
    func addingChainBreak(at atom: Int) -> SideChainTemplate {
        let bonded = bondDirections(from: atom)
        var free = approachDirection(atom: atom)
        if bonded.count == 1 {
            let back = CGPoint.zero - bonded[0]
            free = CGPoint(x: back.x * 0.5 + back.y * 0.866, y: -back.x * 0.866 + back.y * 0.5)
        }
        let stub = SideChainBreak(atom: atom, offset: atoms[atom].offset + free * (kDiagramBondLength * 0.62))
        return SideChainTemplate(atoms: atoms, bonds: bonds, aromaticRings: aromaticRings,
                                 mobileDoubleBonds: mobileDoubleBonds, backboneLinks: backboneLinks,
                                 chainBreaks: chainBreaks + [stub])
    }

    /// The rigid pieces hanging from Cα: each connected group of atoms, with those
    /// of its atoms that bond to Cα.
    var branches: [(atoms: [Int], links: [Int])] {
        var branch = Array(atoms.indices)
        func root(_ i: Int) -> Int { branch[i] == i ? i : root(branch[i]) }
        for bond in bonds { branch[root(bond.from)] = root(bond.to) }
        return Set(atoms.indices.map(root)).sorted().map { r in
            let members = atoms.indices.filter { root($0) == r }
            return (members, members.filter(backboneLinks.contains))
        }
    }
}

// MARK: - Protonation
//
// A side chain is drawn in a definite protonation state, with every valence
// satisfied. Where the structure carries hydrogens on the residue they decide
// the state (which imidazole N is N–H, a protonated acid, a neutral lysine);
// otherwise the residue name does, standard ionization for a plain name.

/// Bond orders, hydrogens and formal charges of a template in one protonation state.
struct SideChainChemistry: Sendable {
    let bonds: [SideChainBond]
    let hydrogens: [Int]
    let charges: [Int]
}

extension SideChainTemplate {
    /// - Parameters:
    ///   - explicitHydrogens: hydrogens found on each atom, or nil when the residue has none in the structure.
    ///   - externalBonds: per atom, bonds to atoms outside the residue (peptide bond, disulfide, covalent ligand).
    ///   - doubleBondHint: for atoms whose contact says so, whether they should carry the mobile double bond;
    ///     it decides only between forms the hydrogens and the residue name leave open.
    func chemistry(residueName: String, explicitHydrogens: [Int]?, externalBonds: [Int],
                   doubleBondHint: [Int: Bool]) -> SideChainChemistry {
        var bonds = self.bonds
        func hetero(_ bond: Int) -> Int { atoms[bonds[bond].from].element == .C ? bonds[bond].to : bonds[bond].from }

        // The mobile double bond goes to the heteroatom with the fewest hydrogens:
        // C=O on the unprotonated acid oxygen, C=N on the imidazole N without hydrogen.
        func rank(_ bond: Int) -> (Int, Int) {
            let atom = hetero(bond)
            let hydrogens = explicitHydrogens?[atom] ?? (namedHydrogen(residue: residueName, atom: atoms[atom].name) ? 1 : 0)
            return (hydrogens, doubleBondHint[atom].map { $0 ? 0 : 2 } ?? 1)
        }
        if let double = mobileDoubleBonds.min(by: { rank($0) < rank($1) }) {
            for b in mobileDoubleBonds {
                bonds[b] = SideChainBond(from: bonds[b].from, to: bonds[b].to, order: b == double ? 2 : 1,
                                         isAromatic: bonds[b].isAromatic)
            }
        }

        var bondOrders = externalBonds
        for bond in bonds { bondOrders[bond.from] += bond.order; bondOrders[bond.to] += bond.order }
        for link in backboneLinks { bondOrders[link] += 1 }
        let mobile = Set(mobileDoubleBonds.map(hetero))
        let doubleBonded = Set(bonds.filter { $0.order == 2 }.flatMap { [$0.from, $0.to] })

        var hydrogens = Array(repeating: 0, count: atoms.count)
        var charges = Array(repeating: 0, count: atoms.count)
        for i in atoms.indices {
            let valence: Int
            switch atoms[i].element {
            case .N: valence = 3
            case .O, .S: valence = 2
            default: continue
            }
            if let explicitHydrogens {
                hydrogens[i] = explicitHydrogens[i]
                charges[i] = bondOrders[i] + hydrogens[i] - valence
            } else {
                charges[i] = standardCharge(residue: residueName, atom: atoms[i].name,
                                            doubleBonded: mobile.contains(i) ? doubleBonded.contains(i) : nil)
                hydrogens[i] = max(0, valence + charges[i] - bondOrders[i])
            }
        }
        return SideChainChemistry(bonds: bonds, hydrogens: hydrogens, charges: charges)
    }
}

/// Whether a residue name places a hydrogen on this atom of its mobile double bond.
private func namedHydrogen(residue: String, atom: String) -> Bool {
    switch (residue, atom) {
    case ("HID", "ND1"), ("HSD", "ND1"), ("HIE", "NE2"), ("HSE", "NE2"),
         ("HIP", "ND1"), ("HIP", "NE2"), ("HSP", "ND1"), ("HSP", "NE2"),
         ("ASH", "OD2"), ("GLH", "OE2"): true
    default: false
    }
}

/// Formal charge of a side chain atom in the state its residue name stands for.
/// `doubleBonded` is set for the atoms of the mobile double bond: a carboxylate
/// carries its charge on the single-bonded O, guanidinium and imidazolium on
/// the N of the C=N.
private func standardCharge(residue: String, atom: String, doubleBonded: Bool?) -> Int {
    switch (residue, doubleBonded) {
    case ("ASP", false?), ("GLU", false?): return -1
    case ("ARG", true?), ("HIP", true?), ("HSP", true?): return 1
    default: break
    }
    switch (residue, atom) {
    case ("LYS", "NZ"): return 1
    case ("TYM", "OH"), ("CYM", "SG"): return -1
    default: return 0
    }
}

// MARK: - Residue placement
//
// Every residue has a small discrete set of poses: the direction in which its
// contact leaves the ligand (36 steps around the anchor), how long that contact
// is drawn (6 lengths) and, for a drawn side chain, which mirror image is used.
// A pose costs its overlaps with the ligand, its detour from the direction that
// points away from the ligand and its extra length; two poses cost their
// overlaps and their crossing connectors. Residues take their cheapest pose in
// turn, largest drawing first, until no residue moves.

/// A collision disc in diagram space.
struct DiagramDisc: Sendable {
    let center: CGPoint
    let radius: CGFloat

    /// How far `other` reaches into this disc grown by `clearance`; 0 when they are apart.
    func overlap(with other: DiagramDisc, clearance: CGFloat) -> CGFloat {
        let reach = radius + other.radius + clearance
        let dx = center.x - other.center.x, dy = center.y - other.center.y
        let squared = dx * dx + dy * dy
        return squared < reach * reach ? reach - squared.squareRoot() : 0
    }

    /// Whether `point` lies within `margin` of the disc.
    func isNear(_ point: CGPoint, margin: CGFloat) -> Bool {
        let dx = center.x - point.x, dy = center.y - point.y
        return dx * dx + dy * dy < (radius + margin) * (radius + margin)
    }
}

/// Where a contact ends on a residue.
enum DiagramResidueEnd: Sendable, Equatable {
    case atom(Int)
    /// Centroid of these atoms (π contacts).
    case ring([Int])
    /// The label outline (residue drawn without the contacting atom).
    case label
}

/// One residue to place.
struct DiagramPlacementInput {
    /// The atoms drawn from the label.
    struct Fragment {
        let template: SideChainTemplate
        /// Ends of the contacts that orient the residue…
        let focus: [DiagramResidueEnd]
        /// …and the template-frame direction from which those contacts arrive.
        let approach: CGPoint
        /// Collision radius of each atom (its label).
        let atomRadii: [CGFloat]
    }

    struct Connector {
        let ligandPoint: CGPoint
        /// How far from `ligandPoint` the connector is still inside its own atom or contact group.
        let ligandInset: CGFloat
        let end: DiagramResidueEnd
        /// Hydrophobic contact, drawn as two facing eyelashes rather than a line with its distance.
        let isEyelashes: Bool
    }

    /// Ligand point the residue faces.
    let anchor: CGPoint
    /// Unit vector pointing away from the ligand at the anchor.
    let outward: CGPoint
    /// Length of the orienting contact that stays visible, from the anchor to its
    /// end on the residue: the dashes on both sides of the distance.
    let gap: CGFloat
    /// Room the atom labels and the distance take along a horizontal (width) or
    /// vertical (height) contact, on top of `gap`.
    let labelRoom: CGSize
    /// Size of the distance drawn at the middle of each contact.
    let distanceLabel: CGSize
    let labelSize: CGSize
    let fragment: Fragment?
    let connectors: [Connector]
}

struct DiagramPlacement: Sendable {
    /// Centre of the residue label.
    let center: CGPoint
    /// Position of each fragment atom and of the far end of each chain break.
    let atoms: [CGPoint]
    let chainBreaks: [CGPoint]
    /// Where the bond from Cα to each backbone link starts, under the label: the Cα its
    /// branch was drawn from, so that a ring closing on Cα (proline) keeps its shape
    /// whatever the label's width.
    let linkOrigins: [CGPoint]

    /// Where a contact ends; on the label, its outline toward `target`.
    func point(of end: DiagramResidueEnd, labelSize: CGSize, toward target: CGPoint) -> CGPoint {
        switch end {
        case .atom(let i): return atoms[i]
        case .ring(let members): return centroid(members.map { atoms[$0] })
        case .label:
            var direction = unit(target - center)
            if direction == .zero { direction = CGPoint(x: 0, y: -1) }
            return center + direction * capsuleExitDistance(size: labelSize, direction: direction)
        }
    }
}

/// Visible length of the bond between the label and the atom bonded to Cα,
/// that atom's own label left clear.
private let kLabelStub: CGFloat = 9

private func pose(_ input: DiagramPlacementInput, direction u: CGPoint, stretch: CGFloat,
                  mirrored: Bool) -> DiagramPlacement {
    let gap = input.gap + abs(u.x) * input.labelRoom.width + abs(u.y) * input.labelRoom.height + stretch
    let facing = input.anchor + u * gap
    guard let fragment = input.fragment else {
        let exit = capsuleExitDistance(size: input.labelSize, direction: u)
        return DiagramPlacement(center: facing + u * exit, atoms: [], chainBreaks: [], linkOrigins: [])
    }

    // Rigid motion of the template: turn (and mirror) it so that the contact
    // arrives along its free valence. Positions are relative to the label (Cα).
    let template = fragment.template
    let flip: CGFloat = mirrored ? -1 : 1
    let rotation = atan2(-u.y, -u.x) - atan2(fragment.approach.y * flip, fragment.approach.x)
    let cosR = cos(rotation), sinR = sin(rotation)
    func turned(_ v: CGPoint) -> CGPoint {
        CGPoint(x: v.x * cosR - v.y * flip * sinR, y: v.x * sinR + v.y * flip * cosR)
    }
    var atoms = template.atoms.map { turned($0.offset) }
    var breaks = template.chainBreaks.map { turned($0.offset) }
    var origins = Array(repeating: CGPoint.zero, count: template.backboneLinks.count)

    // Each branch slides out along its own bond to Cα until that bond shows
    // beyond the label, whatever the label's width in that direction.
    for branch in template.branches {
        let out = unit(centroid(branch.links.map { atoms[$0] }))
        var slide = -kDiagramBondLength
        while slide < 80, branch.links.contains(where: {
            capsuleDistance(from: atoms[$0] + out * slide, size: input.labelSize) < kLabelStub + fragment.atomRadii[$0]
        }) { slide += 3 }
        for i in branch.atoms { atoms[i] = atoms[i] + out * slide }
        for (k, stub) in template.chainBreaks.enumerated() where branch.atoms.contains(stub.atom) {
            breaks[k] = breaks[k] + out * slide
        }
        for (k, link) in template.backboneLinks.enumerated() where branch.links.contains(link) {
            origins[k] = out * slide
        }
    }

    let relative = DiagramPlacement(center: .zero, atoms: atoms, chainBreaks: breaks, linkOrigins: origins)
    let focus = centroid(fragment.focus.map { relative.point(of: $0, labelSize: input.labelSize, toward: .zero) })
    let center = facing - focus
    return DiagramPlacement(center: center, atoms: atoms.map { $0 + center }, chainBreaks: breaks.map { $0 + center },
                            linkOrigins: origins.map { $0 + center })
}

/// A pose with everything needed to price it against the ligand and other residues.
private struct PoseOption {
    let placement: DiagramPlacement
    /// Label, atoms, bonds and distance label.
    let body: [DiagramDisc]
    let connectors: [(from: CGPoint, to: CGPoint)]
    /// Points along the connectors, outside the ligand atom or group they start in.
    let samples: [CGPoint]
    /// Disc enclosing the body and the connectors.
    let reach: DiagramDisc
    /// The part of the cost that does not depend on the other residues.
    let cost: CGFloat
}

private enum PoseCost {
    static let overlap: CGFloat = 30          // per point of penetration
    static let ligandClearance: CGFloat = 10
    static let residueClearance: CGFloat = 8
    static let connectorThroughLigand: CGFloat = 140
    static let connectorThroughResidue: CGFloat = 160
    static let crossing: CGFloat = 260
    static let parallel: CGFloat = 8          // per pair of connector samples running together
    static let turn: CGFloat = 32             // per rad² off the outward direction
    static let stretch: CGFloat = 0.9         // per point of extra contact length
    static let detour: CGFloat = 0.6          // per point a secondary contact exceeds the orienting one
}

private func poseOptions(for input: DiagramPlacementInput, ligand: [DiagramDisc]) -> [PoseOption] {
    let preferred = atan2(input.outward.y, input.outward.x)
    var options: [PoseOption] = []
    for step in -17...18 {
        let turn = CGFloat(step) * .pi / 18
        let u = CGPoint(x: cos(preferred + turn), y: sin(preferred + turn))
        for stretch: CGFloat in [0, 12, 26, 44, 66, 92] {
            for mirrored in input.fragment == nil ? [false] : [false, true] {
                let placement = pose(input, direction: u, stretch: stretch, mirrored: mirrored)

                var body = capsuleDiscs(center: placement.center, size: input.labelSize)
                if let fragment = input.fragment {
                    let template = fragment.template
                    for (p, r) in zip(placement.atoms, fragment.atomRadii) { body.append(DiagramDisc(center: p, radius: r)) }
                    for bond in template.bonds {
                        body.append(DiagramDisc(center: centroid([placement.atoms[bond.from], placement.atoms[bond.to]]),
                                                radius: 5))
                    }
                    for link in template.backboneLinks {
                        let edge = placement.point(of: .label, labelSize: input.labelSize, toward: placement.atoms[link])
                        body.append(DiagramDisc(center: centroid([edge, placement.atoms[link]]), radius: 4))
                    }
                    body += placement.chainBreaks.map { DiagramDisc(center: $0, radius: 6) }
                }

                var connectors: [(from: CGPoint, to: CGPoint)] = []
                var samples: [CGPoint] = []
                var cost = PoseCost.turn * turn * turn + PoseCost.stretch * stretch
                for connector in input.connectors {
                    let to = placement.point(of: connector.end, labelSize: input.labelSize, toward: connector.ligandPoint)
                    let length = hypot(to.x - connector.ligandPoint.x, to.y - connector.ligandPoint.y)
                    let along = unit(to - connector.ligandPoint)
                    connectors.append((connector.ligandPoint, to))
                    for d in stride(from: connector.ligandInset, to: length - 8, by: 7) {
                        samples.append(connector.ligandPoint + along * d)
                    }
                    if connector.isEyelashes {
                        body.append(DiagramDisc(center: connector.ligandPoint + along * (connector.ligandInset + 8), radius: 9))
                        body.append(DiagramDisc(center: to - along * 7, radius: 12))
                    } else {
                        // Room for the distance at the middle of the contact.
                        let middle = centroid([connector.ligandPoint, to])
                        body += capsuleDiscs(center: middle, size: input.distanceLabel)
                        cost += PoseCost.detour * max(0, length - input.gap - input.labelRoom.width - 30)
                    }
                }
                for (i, a) in connectors.enumerated() {
                    for b in connectors[..<i] where segmentsIntersect(a.from, a.to, b.from, b.to) { cost += PoseCost.crossing }
                }

                let points = body.map(\.center) + samples
                let middle = centroid(points)
                var extent: CGFloat = 0
                for disc in body { extent = max(extent, hypot(disc.center.x - middle.x, disc.center.y - middle.y) + disc.radius) }
                for p in samples { extent = max(extent, hypot(p.x - middle.x, p.y - middle.y)) }
                let reach = DiagramDisc(center: middle, radius: extent)

                for q in ligand where reach.overlap(with: q, clearance: PoseCost.ligandClearance) > 0 {
                    for disc in body { cost += PoseCost.overlap * disc.overlap(with: q, clearance: PoseCost.ligandClearance) }
                    if samples.contains(where: { q.isNear($0, margin: 2) }) { cost += PoseCost.connectorThroughLigand }
                }
                options.append(PoseOption(placement: placement, body: body, connectors: connectors, samples: samples,
                                          reach: reach, cost: cost))
            }
        }
    }
    return options.sorted { $0.cost < $1.cost }
}

/// Cost of two residues being drawn in these poses together. A caller that only
/// cares about costs below `limit` gets some cost at or above it sooner.
private func pairCost(_ a: PoseOption, _ b: PoseOption, below limit: CGFloat = .infinity) -> CGFloat {
    guard a.reach.overlap(with: b.reach, clearance: PoseCost.residueClearance) > 0 else { return 0 }
    var cost: CGFloat = 0
    for x in a.body {
        for y in b.body { cost += PoseCost.overlap * x.overlap(with: y, clearance: PoseCost.residueClearance) }
        if cost >= limit { return cost }
    }
    for s in a.connectors {
        for t in b.connectors where segmentsIntersect(s.from, s.to, t.from, t.to) { cost += PoseCost.crossing }
    }
    if cost >= limit { return cost }
    func discsCrossed(by samples: [CGPoint], in body: [DiagramDisc]) -> CGFloat {
        var count = 0
        for disc in body {
            for sample in samples where disc.isNear(sample, margin: 6) {
                count += 1
                break
            }
        }
        return CGFloat(count)
    }
    cost += PoseCost.connectorThroughResidue * (discsCrossed(by: a.samples, in: b.body) + discsCrossed(by: b.samples, in: a.body))
    if cost >= limit { return cost }
    // Connectors running side by side read as one line.
    for p in a.samples {
        for q in b.samples where (p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) < 36 { cost += PoseCost.parallel }
    }
    return cost
}

/// Place every residue around the ligand; returns the placements in input order.
func placeResidues(_ inputs: [DiagramPlacementInput], ligand: [DiagramDisc]) -> [DiagramPlacement] {
    let options = inputs.map { poseOptions(for: $0, ligand: ligand) }
    func drawingSize(_ i: Int) -> Int { inputs[i].fragment?.template.atoms.count ?? 0 }
    let order = inputs.indices.sorted { (drawingSize($0), $1) > (drawingSize($1), $0) }
    var chosen = [Int?](repeating: nil, count: inputs.count)

    /// Cost of residue `i` in `option` against every placed residue but `skipped`.
    func cost(of option: PoseOption, for i: Int, skipping skipped: Int? = nil, below limit: CGFloat = .infinity) -> CGFloat {
        var cost = option.cost
        for j in inputs.indices where j != i && j != skipped {
            guard let other = chosen[j] else { continue }
            cost += pairCost(option, options[j][other], below: limit - cost)
            if cost >= limit { break }
        }
        return cost
    }

    /// Each residue in turn takes its cheapest pose, the others staying put.
    func settle() {
        for _ in 0..<6 {
            var moved = false
            for i in order {
                var best = (cost: CGFloat.infinity, option: 0)
                // Options are sorted by their own cost, a lower bound of the total.
                for (k, option) in options[i].enumerated() {
                    guard option.cost < best.cost else { break }
                    let total = cost(of: option, for: i, below: best.cost)
                    if total < best.cost { best = (total, k) }
                }
                if chosen[i] != best.option {
                    chosen[i] = best.option
                    moved = true
                }
            }
            if !moved { break }
        }
    }

    settle()
    // A residue can be stuck in a poor pose because a neighbour holds the good
    // one, which neither gives up alone: move such a residue together with each
    // of its neighbours.
    for _ in 0..<2 {
        var moved = false
        /// How much worse than its best pose alone residue `i` currently is.
        func strain(_ i: Int) -> CGFloat {
            chosen[i].map { cost(of: options[i][$0], for: i) - options[i][0].cost } ?? 0
        }
        for i in inputs.indices {
            for j in inputs.indices.dropFirst(i + 1) {
                guard let a = chosen[i], let b = chosen[j],
                      options[i][a].reach.overlap(with: options[j][b].reach, clearance: kDiagramBondLength * 2) > 0,
                      max(strain(i), strain(j)) > 30 else { continue }
                func shortlist(_ r: Int, skipping other: Int) -> [(option: Int, cost: CGFloat)] {
                    options[r].indices.prefix(64)
                        .map { ($0, cost(of: options[r][$0], for: r, skipping: other)) }
                        .sorted { $0.cost < $1.cost }
                }
                var best = (cost: cost(of: options[i][a], for: i, skipping: j) + cost(of: options[j][b], for: j),
                            i: a, j: b)
                let shortlistJ = shortlist(j, skipping: i)
                for x in shortlist(i, skipping: j) {
                    guard x.cost < best.cost else { break }
                    for y in shortlistJ {
                        guard x.cost + y.cost < best.cost else { break }
                        let total = x.cost + y.cost + pairCost(options[i][x.option], options[j][y.option],
                                                               below: best.cost - x.cost - y.cost)
                        if total < best.cost { best = (total, x.option, y.option) }
                    }
                }
                if best.i != a || best.j != b {
                    chosen[i] = best.i
                    chosen[j] = best.j
                    moved = true
                }
            }
        }
        if !moved { break }
        settle()
    }
    return inputs.indices.map { options[$0][chosen[$0] ?? 0].placement }
}

// MARK: - Line routing and label placement

/// Point on a straight or quadratic segment at parameter `t`.
func segmentPoint(from: CGPoint, to: CGPoint, control: CGPoint?, t: CGFloat) -> CGPoint {
    guard let c = control else {
        return CGPoint(x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t)
    }
    let mt = 1 - t
    return CGPoint(x: mt * mt * from.x + 2 * mt * t * c.x + t * t * to.x,
                   y: mt * mt * from.y + 2 * mt * t * c.y + t * t * to.y)
}

/// Quadratic control point that bends a connector around what the straight line
/// would cut through (the ligand, the other residues), or nil when the straight
/// line is clear or no bend does better. Obstacles within one bond length of the
/// start are ignored — the line legitimately leaves from among them.
func connectorBend(from: CGPoint, to: CGPoint, obstacles: [DiagramDisc]) -> CGPoint? {
    let obstacles = obstacles.filter { hypot($0.center.x - from.x, $0.center.y - from.y) > kDiagramBondLength * 1.1 }
    func hits(_ control: CGPoint?) -> Int {
        let path = (1..<24).map { segmentPoint(from: from, to: to, control: control, t: CGFloat($0) / 24) }
        return obstacles.filter { q in path.contains { q.isNear($0, margin: 3) } }.count
    }
    var best = hits(nil)
    guard best > 0 else { return nil }
    let mid = CGPoint(x: (from.x + to.x) / 2, y: (from.y + to.y) / 2)
    let perp = unit(CGPoint(x: -(to.y - from.y), y: to.x - from.x))
    var bestControl: CGPoint?
    for k: CGFloat in [40, -40, 80, -80, 120, -120, 170, -170] {
        let control = CGPoint(x: mid.x + perp.x * k, y: mid.y + perp.y * k)
        let h = hits(control)
        if h < best { best = h; bestControl = control }
        if h == 0 { break }
    }
    return bestControl
}

/// Greedy label placement along connectors: each label takes the first
/// candidate position (midpoint first, then sliding toward the ends and
/// sideways) that overlaps no obstacle or previously placed label; when every
/// candidate collides, the one with the least overlap wins.
func placeConnectorLabels(paths: [(from: CGPoint, to: CGPoint, control: CGPoint?)],
                          sizes: [CGSize], obstacles: [CGRect]) -> [CGPoint] {
    var placed: [CGRect] = []
    var result: [CGPoint] = []
    let ts: [CGFloat] = [0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74]
    for (path, size) in zip(paths, sizes) {
        let dir = unit(CGPoint(x: path.to.x - path.from.x, y: path.to.y - path.from.y))
        let perp = CGPoint(x: -dir.y, y: dir.x)
        let sideOffset = max(size.width, size.height) / 2 + 3
        var best = CGPoint.zero
        var bestOverlap = CGFloat.greatestFiniteMagnitude
        search: for side: CGFloat in [0, 1, -1] {
            for t in ts {
                let base = segmentPoint(from: path.from, to: path.to, control: path.control, t: t)
                let c = CGPoint(x: base.x + perp.x * sideOffset * side, y: base.y + perp.y * sideOffset * side)
                let rect = CGRect(x: c.x - size.width / 2, y: c.y - size.height / 2,
                                  width: size.width, height: size.height)
                var overlap: CGFloat = 0
                for o in obstacles + placed {
                    let i = rect.intersection(o)
                    if !i.isNull { overlap += i.width * i.height }
                }
                if overlap < bestOverlap { bestOverlap = overlap; best = c }
                if overlap == 0 { break search }
            }
        }
        placed.append(CGRect(x: best.x - size.width / 2, y: best.y - size.height / 2,
                             width: size.width, height: size.height))
        result.append(best)
    }
    return result
}

// MARK: - Geometry helpers

func + (a: CGPoint, b: CGPoint) -> CGPoint { CGPoint(x: a.x + b.x, y: a.y + b.y) }
func - (a: CGPoint, b: CGPoint) -> CGPoint { CGPoint(x: a.x - b.x, y: a.y - b.y) }
func * (v: CGPoint, k: CGFloat) -> CGPoint { CGPoint(x: v.x * k, y: v.y * k) }

func unit(_ v: CGPoint) -> CGPoint {
    let len = hypot(v.x, v.y)
    return len > 1e-6 ? CGPoint(x: v.x / len, y: v.y / len) : .zero
}

func centroid(_ points: [CGPoint]) -> CGPoint {
    guard !points.isEmpty else { return .zero }
    return points.reduce(CGPoint.zero, +) * (1 / CGFloat(points.count))
}

func shortenSegment(from p1: CGPoint, to p2: CGPoint,
                    fromInset: CGFloat, toInset: CGFloat) -> (CGPoint, CGPoint) {
    let dx = p2.x - p1.x, dy = p2.y - p1.y
    let len = hypot(dx, dy)
    guard len > fromInset + toInset else { return (p1, p2) }
    let ux = dx / len, uy = dy / len
    return (CGPoint(x: p1.x + ux * fromInset, y: p1.y + uy * fromInset),
            CGPoint(x: p2.x - ux * toInset, y: p2.y - uy * toInset))
}

/// Unit vector pointing away from the ligand at `point`: away from the ligand
/// atoms within `radius` (the bonded neighbours of an atom, the substituents of
/// a ring), or from the ligand centre where those surround the point evenly.
func ligandOutwardDirection(at point: CGPoint, ligand: [CGPoint], center: CGPoint, radius: CGFloat) -> CGPoint {
    let away = ligand.reduce(CGPoint.zero) { sum, q in
        hypot(q.x - point.x, q.y - point.y) < radius ? sum + (point - q) : sum
    }
    if hypot(away.x, away.y) > kDiagramBondLength * 0.25 { return unit(away) }
    let global = unit(point - center)
    return global != .zero ? global : CGPoint(x: 0, y: -1)
}

// A residue label is a capsule: a `size` pill with fully rounded ends (a disc
// when it is square, as for a metal ion), wider than tall.

/// Distance from the centre of a label to its outline along unit `direction`.
func capsuleExitDistance(size: CGSize, direction: CGPoint) -> CGFloat {
    let r = size.height / 2, a = size.width / 2 - r
    let ux = abs(direction.x), uy = abs(direction.y)
    return r * ux <= a * uy ? r / uy : a * ux + (r * r - a * a * uy * uy).squareRoot()
}

/// Distance from `point` (relative to the label centre) to the label outline; negative inside.
func capsuleDistance(from point: CGPoint, size: CGSize) -> CGFloat {
    let r = size.height / 2, a = size.width / 2 - r
    return hypot(max(abs(point.x) - a, 0), point.y) - r
}

/// Discs covering a label.
func capsuleDiscs(center: CGPoint, size: CGSize) -> [DiagramDisc] {
    let r = size.height / 2, a = size.width / 2 - r
    let steps = max(1, Int((2 * a / r).rounded(.up)))
    return (0...steps).map { k in
        DiagramDisc(center: CGPoint(x: center.x - a + 2 * a * CGFloat(k) / CGFloat(steps), y: center.y), radius: r)
    }
}

func segmentsIntersect(_ a1: CGPoint, _ a2: CGPoint, _ b1: CGPoint, _ b2: CGPoint) -> Bool {
    func cross(_ o: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    }
    let d1 = cross(b1, b2, a1), d2 = cross(b1, b2, a2)
    let d3 = cross(a1, a2, b1), d4 = cross(a1, a2, b2)
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
           ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))
}
