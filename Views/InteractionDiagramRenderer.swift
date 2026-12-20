// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI
import simd

// MARK: - Residue Key

struct ResidueKey: Hashable, Sendable {
    let name: String
    let seq: Int
    let chain: String

    /// Publication-style label: "Asp86" for amino acids, the raw name otherwise
    /// ("HOH301"), with the chain appended ("Asp86(A)") when several chains are shown.
    func displayLabel(withChain: Bool) -> String {
        let base = sideChainTemplates[canonicalResidueName(name)] != nil
            ? String(name.prefix(1)) + name.dropFirst().lowercased()
            : name
        let chainSuffix = withChain && !chain.isEmpty ? "(\(chain))" : ""
        return "\(base)\(seq)\(chainSuffix)"
    }
}

// MARK: - DiagramScene
//
// All geometry needed to draw the interaction diagram, computed once (off the
// main thread) from the 2D depiction and the interactions. Coordinates are in
// an abstract diagram space; drawing applies a fit transform for the canvas or
// a fixed offset for exports, so the scene is canvas-size independent.

struct DiagramBond: Sendable {
    let a: Int
    let b: Int
    let order: Int
    let isAromatic: Bool
}

/// A skeletal 2D molecule (the ligand or one residue side chain).
struct DiagramMolecule: Sendable {
    let positions: [CGPoint]
    let bonds: [DiagramBond]
    let atomicNums: [Int]
    let neighbors: [[Int]]
    let labels: [AtomLabel?]
    /// Every 5/6-membered ring: places the inner line of ring double bonds.
    let rings: [[Int]]
    /// Aromatic rings, drawn with an inscribed circle.
    let aromaticRings: [[Int]]

    /// Measured once, shared by drawing, hit-testing and distance placement.
    struct AtomLabel: Sendable {
        let text: String
        let textCenter: CGPoint
        let charge: String
        let chargeCenter: CGPoint
        let bounds: CGRect

        init(at p: CGPoint, atomicNum: Int, hydrogens: Int, formalCharge: Int, onLeft: Bool) {
            let symbol = elementSymbol(atomicNum)
            let h = hydrogens > 0 ? "H" + (hydrogens > 1 ? subscriptDigits(hydrogens) : "") : ""
            text = onLeft ? h + symbol : symbol + h
            let size = DiagramFont.atom.measure(text)
            let direction: CGFloat = onLeft ? -1 : 1
            let dx = (size.width - DiagramFont.atom.measure(symbol).width) / 2
            textCenter = CGPoint(x: p.x + direction * dx, y: p.y)
            var box = rect(around: textCenter, size: size)
            if formalCharge != 0 {
                let magnitude = formalCharge.magnitude > 1 ? String(formalCharge.magnitude) : ""
                charge = magnitude + (formalCharge > 0 ? "+" : "−")
                let chargeSize = DiagramFont.charge.measure(charge)
                let edge = onLeft ? box.minX : box.maxX
                chargeCenter = CGPoint(x: edge + direction * (1 + chargeSize.width / 2), y: p.y - size.height * 0.32)
                box = box.union(rect(around: chargeCenter, size: chargeSize))
            } else {
                charge = ""
                chargeCenter = p
            }
            bounds = box.insetBy(dx: -3, dy: -1)
        }
    }

    init(positions: [CGPoint], bonds: [DiagramBond], atomicNums: [Int], formalCharges: [Int],
         hydrogens: [Int], rings: [[Int]], aromaticRings: [[Int]]) {
        self.positions = positions
        self.bonds = bonds
        self.atomicNums = atomicNums
        self.rings = rings
        self.aromaticRings = aromaticRings
        var adjacent = [[Int]](repeating: [], count: positions.count)
        for bond in bonds where positions.indices.contains(bond.a) && positions.indices.contains(bond.b) {
            adjacent[bond.a].append(bond.b)
            adjacent[bond.b].append(bond.a)
        }
        neighbors = adjacent
        labels = positions.indices.map { i in
            guard atomicNums[i] != 6 || formalCharges[i] != 0 else { return nil }
            let p = positions[i]
            let dx = adjacent[i].reduce(CGFloat.zero) { $0 + positions[$1].x - p.x }
            return AtomLabel(at: p, atomicNum: atomicNums[i], hydrogens: hydrogens[i],
                             formalCharge: formalCharges[i], onLeft: dx > CGFloat(adjacent[i].count))
        }
    }

    func bounds(at i: Int, highlighted: Bool) -> CGRect {
        if let label = labels[i] {
            return highlighted ? label.bounds.insetBy(dx: -2, dy: -2) : label.bounds
        }
        let size: CGFloat = highlighted ? 16 : 10
        return rect(around: positions[i], size: CGSize(width: size, height: size))
    }

}

struct DiagramScene: Sendable {
    let ligand: DiagramMolecule
    /// Ligand atom → interaction type of its directional contact (soft halo).
    let ligandHalos: [Int: MolecularInteraction.InteractionType]
    let residues: [Residue]
    let lines: [Line]
    let hydrophobicMarks: [HydrophobicMark]
    /// Extent of everything drawn, in diagram space.
    let bounds: CGRect

    enum ResidueKind: Sendable {
        /// Residue label with the contacting side chain and backbone groups drawn from it.
        case sideChain
        /// Residue label only (hydrophobic contacts, non-standard residues, waters).
        case label
        /// Metal ion, drawn as a sphere with its element symbol.
        case metal(symbol: String)
    }

    struct Residue: Sendable {
        let key: ResidueKey
        let label: String
        let center: CGPoint
        let labelSize: CGSize
        let kind: ResidueKind
        let residueClass: DiagramResidueClass
        /// The atoms drawn from the label: side chain and/or contacting backbone groups.
        let sideChain: DiagramMolecule?
        /// Side chain atoms bonded to Cα, which the label stands for and covers.
        let backboneLinks: [BackboneLink]
        let chainBreaks: [ChainBreak]
        /// Side chain atom index → type of the contact it makes (highlight ring).
        let contactAtoms: [Int: MolecularInteraction.InteractionType]
        /// Every interaction of this residue, including those not drawn as lines.
        let interactions: [MolecularInteraction]

        var closestDistance: Float { interactions.map(\.distance).min() ?? .infinity }

        func matches(_ query: String) -> Bool {
            let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty || key.displayLabel(withChain: true).localizedCaseInsensitiveContains(text)
                || "\(key.name) \(key.seq) \(key.chain)".localizedCaseInsensitiveContains(text)
                || interactions.contains { $0.type.label.localizedCaseInsensitiveContains(text) }
        }

        var bubbleRect: CGRect {
            CGRect(x: center.x - labelSize.width / 2, y: center.y - labelSize.height / 2,
                   width: labelSize.width, height: labelSize.height)
        }

        func contains(_ p: CGPoint) -> Bool {
            if bubbleRect.insetBy(dx: -4, dy: -4).contains(p) { return true }
            guard let sc = sideChain else { return false }
            return sc.positions.indices.contains {
                sc.bounds(at: $0, highlighted: contactAtoms[$0] != nil).insetBy(dx: -5, dy: -5).contains(p)
            }
        }
    }

    /// The bond from Cα to a side chain atom, drawn from `origin` under the label.
    struct BackboneLink: Sendable {
        let atom: Int
        let origin: CGPoint
    }

    /// A bond leaving the residue (peptide bond, disulfide): a stub from a side
    /// chain atom to `end`, cut there by a wavy line.
    struct ChainBreak: Sendable {
        let atom: Int
        let end: CGPoint
    }

    struct Line: Sendable {
        let from: CGPoint
        let to: CGPoint
        /// Quadratic control point when the line bends around the ligand.
        let control: CGPoint?
        let type: MolecularInteraction.InteractionType
        let label: String
        let labelCenter: CGPoint
        let labelSize: CGSize
        let residue: Int
        let fromCentroid: Bool
        let toCentroid: Bool
    }

    /// LigPlot-style "eyelash": a circular arc with spokes radiating away from
    /// its centre, toward the contact partner. Eyelashes of several residues
    /// around the same ligand ring share its circle and spoke positions.
    struct HydrophobicMark: Sendable {
        let center: CGPoint
        let radius: CGFloat
        /// Direction of the middle spoke from the centre, in radians.
        let angle: CGFloat
        /// Angle from the middle spoke to the outermost one.
        let halfSpan: CGFloat
        /// Spokes on each side of the middle one.
        let sideSpokes: Int
        let residue: Int
        /// Where the dashed connector from this mark's tip ends (nil: no connector).
        let connectorEnd: CGPoint?

        static let spokeLength: CGFloat = 4.6
        func point(at angle: CGFloat, radius: CGFloat) -> CGPoint {
            CGPoint(x: center.x + cos(angle) * radius, y: center.y + sin(angle) * radius)
        }
        var tip: CGPoint { point(at: angle, radius: radius + Self.spokeLength) }
        var boundingRect: CGRect {
            let ends = [-1, 0, 1].map { point(at: angle + halfSpan * $0, radius: radius + Self.spokeLength) }
            return ends.reduce(CGRect.null) { $0.union(CGRect(origin: $1, size: .zero)) }.insetBy(dx: -3, dy: -3)
        }
    }

    /// Interaction types drawn in the scene, in canonical order.
    var drawnTypes: [MolecularInteraction.InteractionType] {
        var present = Set(lines.map(\.type))
        if !hydrophobicMarks.isEmpty { present.insert(.hydrophobic) }
        return MolecularInteraction.InteractionType.allCases.filter { present.contains($0) }
    }

    /// Number of drawn contacts per type: lines, or residues for hydrophobic contacts.
    func drawnCount(_ type: MolecularInteraction.InteractionType) -> Int {
        type == .hydrophobic
            ? Set(hydrophobicMarks.map(\.residue)).count
            : lines.filter { $0.type == type }.count
    }

    var residueClasses: [DiagramResidueClass] {
        let present = Set(residues.compactMap { r -> DiagramResidueClass? in
            if case .metal = r.kind { return nil }
            return r.residueClass
        })
        return DiagramResidueClass.allCases.filter { present.contains($0) }
    }
}

// MARK: - Constants

private let kPiTypes: Set<MolecularInteraction.InteractionType> = [.piStack, .piCation, .chPi, .amideStack]
private let kDiagramHydroExcluded: Set<String> = ["ASP", "GLU", "ASN", "GLN", "SER", "THR", "CYS"]
private let kDiagramHydroAllowed: [String: Set<String>] = [
    "ARG": ["CB", "CG"],
    "LYS": ["CB", "CG", "CD"],
]
/// Visible length of a directional contact: a few dashes on each side of its distance.
private let kContactGap: CGFloat = 36
/// Distance from a hydrophobic contact group to the label facing it: room for both eyelashes.
private let kHydrophobicGap: CGFloat = 36
private let kMetalAtomicNums: Set<Int> = [3, 11, 12, 19, 20, 25, 26, 27, 28, 29, 30]

/// Drawing precedence when one atom pair carries several types.
private let kInteractionPriority: [MolecularInteraction.InteractionType] =
    [.saltBridge, .metalCoord, .hbond, .halogen, .chalcogen, .piCation, .piStack, .amideStack, .chPi, .hydrophobic]

private func priority(_ type: MolecularInteraction.InteractionType) -> Int {
    kInteractionPriority.firstIndex(of: type) ?? kInteractionPriority.count
}

// MARK: - Scene Builder

/// Re-index a 2D depiction (atoms in SMILES parse order) onto the ligand's heavy-atom order,
/// which is the order interaction `ligandAtomIndex` values refer to. A SMILES derived from an
/// SDF/PDB ligand is RDKit-canonical, so its atom order differs from the file's; matching the
/// two molecular graphs (element + bonds) puts every contact on the right depicted atom.
/// Returns nil when the graphs are not the same molecule.
func alignDepiction(
    _ coords: RDKitBridge.Coords2D,
    toHeavyAtoms atoms: [Atom],
    bonds: [Bond]
) -> RDKitBridge.Coords2D? {
    let n = atoms.count
    guard n > 0, coords.positions.count == n, coords.atomicNums.count == n,
          coords.isAromatic.count == n, coords.bonds.count == bonds.count else { return nil }
    let ligandElement = atoms.map { $0.element.rawValue }
    var depictionAdj = Array(repeating: Set<Int>(), count: n)
    for (a, b, _) in coords.bonds {
        guard atoms.indices.contains(a), atoms.indices.contains(b), a != b else { return nil }
        depictionAdj[a].insert(b); depictionAdj[b].insert(a)
    }
    var ligandAdj = Array(repeating: Set<Int>(), count: n)
    for bond in bonds {
        guard atoms.indices.contains(bond.atomIndex1), atoms.indices.contains(bond.atomIndex2),
              bond.atomIndex1 != bond.atomIndex2 else { return nil }
        ligandAdj[bond.atomIndex1].insert(bond.atomIndex2); ligandAdj[bond.atomIndex2].insert(bond.atomIndex1)
    }

    // ligand atom → depiction atom
    var map = Array(repeating: -1, count: n)
    let identity = (0..<n).allSatisfy { coords.atomicNums[$0] == ligandElement[$0] && depictionAdj[$0] == ligandAdj[$0] }
    if identity {
        map = Array(0..<n)
    } else {
        // Visit ligand atoms breadth-first so each one (after a component's first) has an
        // already-mapped neighbour that narrows its candidates to that neighbour's neighbours.
        var order: [Int] = []
        var queued = Array(repeating: false, count: n)
        for root in 0..<n where !queued[root] {
            queued[root] = true
            var head = order.count
            order.append(root)
            while head < order.count {
                for next in ligandAdj[order[head]].sorted() where !queued[next] {
                    queued[next] = true
                    order.append(next)
                }
                head += 1
            }
        }
        var used = Array(repeating: false, count: n)
        var budget = 200_000 // backtracking steps; symmetric molecules resolve far sooner
        func assign(_ k: Int) -> Bool {
            if k == order.count { return true }
            budget -= 1
            if budget < 0 { return false }
            let atom = order[k]
            let mappedNeighbors = ligandAdj[atom].filter { map[$0] >= 0 }
            let pool = mappedNeighbors.first.map { depictionAdj[map[$0]] } ?? Set(0..<n)
            for candidate in pool.sorted() where !used[candidate]
                && coords.atomicNums[candidate] == ligandElement[atom]
                && depictionAdj[candidate].count == ligandAdj[atom].count
                && mappedNeighbors.allSatisfy({ depictionAdj[candidate].contains(map[$0]) }) {
                map[atom] = candidate
                used[candidate] = true
                if assign(k + 1) { return true }
                map[atom] = -1
                used[candidate] = false
            }
            return false
        }
        guard assign(0) else { return nil }
    }

    var depictionToLigand = Array(repeating: 0, count: n)
    for (ligandIndex, depictionIndex) in map.enumerated() { depictionToLigand[depictionIndex] = ligandIndex }
    return RDKitBridge.Coords2D(
        positions: map.map { coords.positions[$0] },
        atomicNums: map.map { coords.atomicNums[$0] },
        bonds: coords.bonds.map { (depictionToLigand[$0.0], depictionToLigand[$0.1], $0.2) },
        isAromatic: map.map { coords.isAromatic[$0] }
    )
}

/// 2D depiction of a ligand indexed like its heavy atoms, or nil when RDKit cannot lay it
/// out. A recorded SMILES may describe an earlier chemical form: the atom graph is tried next.
func ligandDepiction(smiles: String?, atoms: [Atom], bonds: [Bond]) -> RDKitBridge.Coords2D? {
    func aligned(_ smiles: String?) -> RDKitBridge.Coords2D? {
        guard let smiles, !smiles.isEmpty,
              let depiction = RDKitBridge.compute2DCoords(smiles: smiles) else { return nil }
        return alignDepiction(depiction, toHeavyAtoms: atoms, bonds: bonds)
    }
    return aligned(smiles) ?? aligned(RDKitBridge.atomsBondsToSMILES(atoms: atoms, bonds: bonds))
}

/// Implicit hydrogens on N, O and S from the default valence, bond orders and
/// formal charge (other elements are drawn without hydrogens).
private func implicitHydrogens(atomicNum: Int, bondOrderSum: Int, charge: Int) -> Int {
    switch atomicNum {
    case 7:  return max(0, 3 + charge - bondOrderSum)
    case 8:  return max(0, 2 + charge - bondOrderSum)
    case 16: return bondOrderSum <= 2 ? max(0, 2 + charge - bondOrderSum) : 0
    default: return 0
    }
}

/// Formal charges that fit the depiction's bond orders. RDKit draws nitro groups, N-oxides
/// and azides charge-separated whatever charges the ligand was read with: an N or O with
/// more bonds than its recorded charge allows is the cation, and each charge so added is
/// balanced on a terminal neighbour that would otherwise be drawn with a hydrogen.
private func chargesFittingDepiction(recorded: [Int], atomicNums: [Int], bonds: [(Int, Int, Int)],
                                     bondOrderSum: [Int]) -> [Int] {
    var charges = recorded
    var neighbors = Array(repeating: [Int](), count: recorded.count)
    for (a, b, _) in bonds { neighbors[a].append(b); neighbors[b].append(a) }
    /// Valence the atom has left for hydrogens; negative when it has too many bonds.
    func spare(_ i: Int) -> Int? {
        switch atomicNums[i] {
        case 7: 3 + charges[i] - bondOrderSum[i]
        case 8: 2 + charges[i] - bondOrderSum[i]
        default: nil
        }
    }
    for i in recorded.indices {
        guard let missing = spare(i), missing < 0 else { continue }
        charges[i] -= missing
        var unbalanced = -missing
        for nb in neighbors[i].sorted(by: { bondOrderSum[$0] < bondOrderSum[$1] }) where unbalanced > 0 {
            guard neighbors[nb].count == 1, let free = spare(nb), free > 0 else { continue }
            charges[nb] -= 1
            unbalanced -= 1
        }
    }
    return charges
}

/// Heavy atom a hydrogen is bonded to by its PDB name: "H", the atom's locator (its name
/// without the element letter) and an index where the atom carries several — HH on OH,
/// HE2 on NE2, HZ1 on NZ, HB3 on CB; H, HN and H1–H3 on the backbone N.
private func hydrogenParent(_ hydrogen: String, among heavyAtoms: some Collection<String>) -> String? {
    var name = Substring(hydrogen.trimmingCharacters(in: .whitespaces))
    // Old-style names lead with the index: 1HB is HB1.
    if let index = name.first, index.isNumber { name = name.dropFirst() + String(index) }
    guard name.first == "H" else { return nil }
    let locator = name.dropFirst()
    if locator.isEmpty || locator == "N" || (locator.count == 1 && locator.allSatisfy(\.isNumber)) {
        return heavyAtoms.contains("N") ? "N" : nil
    }
    func atom(at locator: Substring) -> String? { heavyAtoms.first { $0.count > 1 && $0.dropFirst() == locator } }
    return atom(at: locator) ?? (locator.last?.isNumber == true ? atom(at: locator.dropLast()) : nil)
}

/// Text and pill size of a contact's distance.
private func distancePill(_ distance: Float) -> (text: String, size: CGSize) {
    let text = String(format: "%.1f Å", distance)
    let size = DiagramFont.distance.measure(text)
    return (text, CGSize(width: ceil(size.width) + 8, height: ceil(size.height) + 3))
}

private func centroid3(_ points: [SIMD3<Float>]) -> SIMD3<Float>? {
    guard !points.isEmpty else { return nil }
    return points.reduce(.zero, +) / Float(points.count)
}

private func rect(around p: CGPoint, size: CGSize) -> CGRect {
    CGRect(x: p.x - size.width / 2, y: p.y - size.height / 2, width: size.width, height: size.height)
}

/// Only an aligned depiction can use the atom indices of the detected contacts.
/// `proteinAtoms` are the heavy atoms the contacts index into; `proteinHydrogens`
/// are the receptor's hydrogens, which set the protonation state residues are drawn in.
func buildDiagramScene(
    coords: RDKitBridge.Coords2D,
    interactions: [MolecularInteraction],
    ligandAtoms: [Atom],
    proteinAtoms: [Atom],
    proteinHydrogens: [Atom] = []
) -> DiagramScene? {
    let n = coords.positions.count
    guard n > 0, coords.atomicNums.count == n, coords.isAromatic.count == n else { return nil }
    guard ligandAtoms.count == n,
          coords.positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) else { return nil }

    // --- Ligand: normalize RDKit coordinates to the shared bond length ---
    let validBonds = coords.bonds.filter { ligandAtoms.indices.contains($0.0) && ligandAtoms.indices.contains($0.1) }
    let bondLengths = validBonds
        .map { hypot(coords.positions[$0.0].x - coords.positions[$0.1].x,
                     coords.positions[$0.0].y - coords.positions[$0.1].y) }
        .filter { $0 > 1e-3 }
        .sorted()
    let medianBond = bondLengths.isEmpty ? 1.5 : bondLengths[bondLengths.count / 2]
    let scale = kDiagramBondLength / medianBond
    let xs = coords.positions.map(\.x), ys = coords.positions.map(\.y)
    let midX = ((xs.min() ?? 0) + (xs.max() ?? 0)) / 2
    let midY = ((ys.min() ?? 0) + (ys.max() ?? 0)) / 2
    let positions = coords.positions.map {
        CGPoint(x: ($0.x - midX) * scale, y: -($0.y - midY) * scale)
    }
    let ligandCenter = centroid(positions)

    let allRings = detectAromaticRings(bonds: validBonds, atomCount: n,
                                       isAromatic: Array(repeating: true, count: n))
    let aromaticRings = allRings.filter { ring in ring.allSatisfy { coords.isAromatic[$0] } }
    var bondOrderSum = Array(repeating: 0, count: n)
    for (a, b, order) in validBonds { bondOrderSum[a] += order; bondOrderSum[b] += order }
    let charges = chargesFittingDepiction(recorded: ligandAtoms.map(\.formalCharge), atomicNums: coords.atomicNums,
                                          bonds: validBonds, bondOrderSum: bondOrderSum)
    let ligandHydrogens = (0..<n).map {
        implicitHydrogens(atomicNum: coords.atomicNums[$0], bondOrderSum: bondOrderSum[$0], charge: charges[$0])
    }
    let ligand = DiagramMolecule(
        positions: positions,
        bonds: validBonds.map { DiagramBond(a: $0.0, b: $0.1, order: $0.2,
                                            isAromatic: coords.isAromatic[$0.0] && coords.isAromatic[$0.1]) },
        atomicNums: coords.atomicNums,
        formalCharges: charges,
        hydrogens: ligandHydrogens,
        rings: allRings,
        aromaticRings: aromaticRings)

    let ring2D = aromaticRings.map { centroid($0.map { positions[$0] }) }
    let ring3D: [SIMD3<Float>?] = aromaticRings.map { ring in
        centroid3(ring.map { ligandAtoms[$0].position })
    }

    /// Ligand end of a contact: the atom itself, or a ring centroid when the
    /// detector reported one (matched in 3D; π types fall back to the atom's ring).
    func ligandContact(_ ixn: MolecularInteraction) -> (point: CGPoint, centroid: Bool)? {
        let idx = ixn.ligandAtomIndex
        guard ligandAtoms.indices.contains(idx) else { return nil }
        if simd_distance(ligandAtoms[idx].position, ixn.ligandPosition) < 0.3 {
            return (positions[idx], false)
        }
        var best: (index: Int, distance: Float)?
        for (r, c) in ring3D.enumerated() {
            guard let c else { continue }
            let d = simd_distance(c, ixn.ligandPosition)
            if d < (best?.distance ?? 0.6) { best = (r, d) }
        }
        if let best { return (ring2D[best.index], true) }
        if kPiTypes.contains(ixn.type), let r = aromaticRings.firstIndex(where: { $0.contains(idx) }) {
            return (ring2D[r], true)
        }
        return (positions[idx], false)
    }

    // --- Group interactions by residue (with the hydrophobic display filter) ---
    var groups: [ResidueKey: [MolecularInteraction]] = [:]
    var residueOrder: [ResidueKey] = []
    for ixn in interactions {
        guard proteinAtoms.indices.contains(ixn.proteinAtomIndex), ligandAtoms.indices.contains(ixn.ligandAtomIndex),
              ixn.distance.isFinite, ixn.distance >= 0 else { continue }
        let atom = proteinAtoms[ixn.proteinAtomIndex]
        if ixn.type == .hydrophobic {
            let resName = canonicalResidueName(atom.residueName)
            let atomName = atom.name.trimmingCharacters(in: .whitespaces)
            if kDiagramHydroExcluded.contains(resName) { continue }
            if let allowed = kDiagramHydroAllowed[resName], !allowed.contains(atomName) { continue }
        }
        let key = ResidueKey(name: atom.residueName, seq: atom.residueSeq, chain: atom.chainID)
        if groups[key] == nil { residueOrder.append(key) }
        groups[key, default: []].append(ixn)
    }
    let showsChains = Set(residueOrder.map(\.chain)).count > 1

    // Atom positions of every contacting residue, by atom name (ring matching in 3D).
    var residueAtomPositions: [ResidueKey: [String: SIMD3<Float>]] = [:]
    for atom in proteinAtoms {
        let key = ResidueKey(name: atom.residueName, seq: atom.residueSeq, chain: atom.chainID)
        guard groups[key] != nil else { continue }
        residueAtomPositions[key, default: [:]][atom.name.trimmingCharacters(in: .whitespaces)] = atom.position
    }

    func atomName(_ ixn: MolecularInteraction) -> String {
        proteinAtoms[ixn.proteinAtomIndex].name.trimmingCharacters(in: .whitespaces)
    }

    /// Template ring the protein end of a contact refers to: matched against the
    /// reported 3D position, else (π types) the ring containing the atom.
    func proteinRing(_ ixn: MolecularInteraction, key: ResidueKey, template: SideChainTemplate) -> Int? {
        if let named = residueAtomPositions[key] {
            var best: (index: Int, distance: Float)?
            for (r, ring) in template.aromaticRings.enumerated() {
                guard let c = centroid3(ring.compactMap { named[template.atoms[$0].name] }) else { continue }
                let d = simd_distance(c, ixn.proteinPosition)
                if d < (best?.distance ?? 0.6) { best = (r, d) }
            }
            if let best { return best.index }
        }
        guard kPiTypes.contains(ixn.type) else { return nil }
        let name = atomName(ixn)
        return template.aromaticRings.firstIndex { ring in ring.contains { template.atoms[$0].name == name } }
    }

    // --- Receptor chemistry ---
    var residueHydrogens: [ResidueKey: [Atom]] = [:]
    for atom in proteinHydrogens {
        let key = ResidueKey(name: atom.residueName, seq: atom.residueSeq, chain: atom.chainID)
        if groups[key] != nil { residueHydrogens[key, default: []].append(atom) }
    }

    /// Bonds from a residue atom to atoms outside its residue: the peptide bonds, a
    /// disulfide, a covalently bound ligand. A backbone N or C leaves its residue through
    /// the peptide bond only, however close a strained structure brings the carbonyl O.
    func externalBonds(of name: String, at position: SIMD3<Float>, element: Element, key: ResidueKey) -> Int {
        func bonded(_ other: Atom) -> Bool {
            simd_distance(other.position, position) < (element == .S && other.element == .S ? 2.5 : 1.9)
        }
        let peptidePartner = ["N": "C", "C": "N"][name]
        return proteinAtoms.lazy.filter { other in
            (other.residueName != key.name || other.residueSeq != key.seq || other.chainID != key.chain)
                && bonded(other)
                && (peptidePartner == nil || other.name.trimmingCharacters(in: .whitespaces) == peptidePartner)
        }.count + ligandAtoms.lazy.filter(bonded).count
    }

    /// Hydrogens the structure carries on each template atom, or nil when the residue has
    /// none. A hydrogen belongs to the atom its name points at when that atom is within
    /// bonding distance (a strained structure can bring another one closer), else to the
    /// closest atom within that distance.
    func explicitHydrogens(on template: SideChainTemplate, key: ResidueKey) -> [Int]? {
        guard let hydrogens = residueHydrogens[key], let named = residueAtomPositions[key] else { return nil }
        var counts = Array(repeating: 0, count: template.atoms.count)
        for h in hydrogens {
            func bonded(_ name: String?) -> String? {
                name.flatMap { named[$0] }.map { simd_distance($0, h.position) < 1.3 } == true ? name : nil
            }
            let closest = named.min { simd_distance($0.value, h.position) < simd_distance($1.value, h.position) }?.key
            guard let heavy = bonded(hydrogenParent(h.name, among: named.keys)) ?? bonded(closest),
                  let atom = template.atoms.firstIndex(where: { $0.name == heavy }) else { continue }
            counts[atom] += 1
        }
        return counts
    }

    // --- What is drawn of each residue, and where it wants to be ---
    let ligandAdj = ligand.neighbors
    var ringIndexForAtom: [Int: Int] = [:]
    for (r, ring) in aromaticRings.enumerated() { for a in ring { ringIndexForAtom[a] = r } }

    struct Pending {
        let key: ResidueKey
        let ixns: [MolecularInteraction]
        let kind: DiagramScene.ResidueKind
        let chemistry: SideChainChemistry?
        let input: DiagramPlacementInput
        let label: String
        /// Directional contacts with the end each has on the residue.
        let contacts: [(ixn: MolecularInteraction, end: DiagramResidueEnd)]
        /// Ligand atoms (centre, radius) a hydrophobic-only residue is drawn against.
        let hydrophobicGroup: (center: CGPoint, radius: CGFloat)?
    }
    var pending: [Pending] = []
    for key in residueOrder {
        guard let ixns = groups[key] else { continue }
        let directional = ixns.filter { $0.type != .hydrophobic }
        let named = residueAtomPositions[key] ?? [:]
        let label = key.displayLabel(withChain: showsChains)
        let sideChainTemplate = sideChainTemplates[canonicalResidueName(key.name)]
        let metalAtom = sideChainTemplate == nil
            ? ixns.lazy.map { proteinAtoms[$0.proteinAtomIndex] }.first { kMetalAtomicNums.contains($0.element.rawValue) }
            : nil

        // The side chain is drawn when one of its atoms or rings makes a directional
        // contact; the backbone amide and carbonyl of an amino acid likewise.
        func contacts(_ name: String, _ element: Element) -> Bool {
            directional.contains { atomName($0) == name && proteinAtoms[$0.proteinAtomIndex].element == element }
        }
        var parts: [SideChainTemplate] = []
        if let sideChainTemplate, directional.contains(where: { ixn in
            sideChainTemplate.atoms.contains { $0.name == atomName(ixn) }
                || proteinRing(ixn, key: key, template: sideChainTemplate) != nil
        }) {
            parts.append(sideChainTemplate)
        }
        if named["CA"] != nil {
            if contacts("N", .N), parts.first?.atoms.contains(where: { $0.name == "N" }) != true {
                parts.append(.backboneAmide)
            }
            if contacts("O", .O) { parts.append(.backboneCarbonyl) }
        }
        var template = parts.dropFirst().reduce(parts.first) { $0?.merging($1) }

        let ends: [(ixn: MolecularInteraction, end: DiagramResidueEnd)] = directional.map { ixn in
            guard let template else { return (ixn, .label) }
            if let r = proteinRing(ixn, key: key, template: template) { return (ixn, .ring(template.aromaticRings[r])) }
            let name = atomName(ixn)
            return (ixn, template.atoms.firstIndex { $0.name == name }.map(DiagramResidueEnd.atom) ?? .label)
        }

        // Every bond out of the residue is drawn cut, and counts in the valence.
        var chemistry: SideChainChemistry?
        if let drawn = template {
            let external = drawn.atoms.map { atom in
                named[atom.name].map { externalBonds(of: atom.name, at: $0, element: atom.element, key: key) } ?? 0
            }
            for (atom, count) in external.enumerated() {
                for _ in 0..<count { template = template?.addingChainBreak(at: atom) }
            }
            // Where the structure leaves the form open, the contact settles it: a
            // contacting carboxylate O is the O⁻, a contacting guanidinium N the
            // charged one, and an imidazole N facing a ligand atom without hydrogen
            // is the N–H.
            let isImidazole = canonicalResidueName(key.name) == "HIS"
            var doubleBondHint: [Int: Bool] = [:]
            for (ixn, end) in ends {
                guard case .atom(let atom) = end else { continue }
                switch drawn.atoms[atom].element {
                case .O: doubleBondHint[atom] = false
                case .N: doubleBondHint[atom] = !isImidazole || ligandHydrogens[ixn.ligandAtomIndex] > 0
                default: break
                }
            }
            chemistry = drawn.chemistry(residueName: key.name,
                                        explicitHydrogens: explicitHydrogens(on: drawn, key: key),
                                        externalBonds: external, doubleBondHint: doubleBondHint)
        }

        let kind: DiagramScene.ResidueKind
        let labelSize: CGSize
        if let metalAtom {
            kind = .metal(symbol: metalAtom.element.symbol)
            labelSize = CGSize(width: 30, height: 30)
        } else {
            kind = template == nil ? .label : .sideChain
            let text = DiagramFont.residue.measure(label)
            labelSize = CGSize(width: ceil(text.width) + 16, height: ceil(text.height) + 6)
        }

        if directional.isEmpty {
            // Hydrophobic-only residue: it sits beside the ligand atoms it touches most
            // closely — of its contacts grouped by ligand connectivity, the group holding
            // the closest one, widened to the whole ring when it lies in one aromatic ring.
            guard let closest = ixns.min(by: { $0.distance < $1.distance }) else { continue }
            let touched = Set(ixns.map(\.ligandAtomIndex))
            var component: [Int] = []
            var queue = [closest.ligandAtomIndex]
            var visited: Set<Int> = [closest.ligandAtomIndex]
            while let atom = queue.popLast() {
                component.append(atom)
                for nb in ligandAdj[atom] where touched.contains(nb) && visited.insert(nb).inserted { queue.append(nb) }
            }
            let ringIndices = Set(component.compactMap { ringIndexForAtom[$0] })
            let members = (ringIndices.count == 1 ? aromaticRings[ringIndices.first!] : component).map { positions[$0] }
            let center = centroid(members)
            let radius = members.map { hypot($0.x - center.x, $0.y - center.y) }.max() ?? 0

            // It leans toward the atoms it touches, closest contacts weighing most.
            var lean = CGPoint.zero
            for ixn in ixns where visited.contains(ixn.ligandAtomIndex) {
                lean = lean + (positions[ixn.ligandAtomIndex] - center) * (1 / (1 + CGFloat(ixn.distance)))
            }
            let outward = hypot(lean.x, lean.y) > 1
                ? unit(lean)
                : ligandOutwardDirection(at: center, ligand: positions, center: ligandCenter,
                                         radius: radius + kDiagramBondLength * 1.4)
            pending.append(Pending(
                key: key, ixns: ixns, kind: kind, chemistry: nil,
                input: DiagramPlacementInput(
                    anchor: center, outward: outward, gap: radius + kHydrophobicGap, labelRoom: .zero,
                    distanceLabel: .zero, labelSize: labelSize, fragment: nil,
                    connectors: [.init(ligandPoint: center, ligandInset: radius + 4, end: .label, isEyelashes: true)]),
                label: label, contacts: [], hydrophobicGroup: (center, radius)))
            continue
        }

        // The residue is oriented by its strongest contacts on the drawn atoms: they
        // reach the ligand along the free valence of the atom (or the open side of the ring).
        let drawn = ends.filter { if case .label = $0.end { false } else { true } }
        let orienting = drawn.isEmpty ? ends : drawn
        let bestType = orienting.map(\.ixn.type).min { priority($0) < priority($1) }
        let primary = orienting.filter { $0.ixn.type == bestType }
        let ligandEnds = primary.compactMap { ligandContact($0.ixn) }
        let anchor = ligandEnds.isEmpty ? ligandCenter : centroid(ligandEnds.map(\.point))
        let onOneAtom = Set(primary.map(\.ixn.ligandAtomIndex)).count == 1 && !ligandEnds.contains { $0.centroid }
        let outward = ligandOutwardDirection(at: anchor, ligand: positions, center: ligandCenter,
                                             radius: kDiagramBondLength * (onOneAtom ? 1.2 : 2.4))

        var fragment: DiagramPlacementInput.Fragment?
        var atomBoxes: [CGRect] = []
        if let template, let chemistry {
            var approach = CGPoint.zero
            for contact in primary {
                switch contact.end {
                case .atom(let atom): approach = approach + template.approachDirection(atom: atom)
                case .ring(let members): approach = approach + template.approachDirection(ring: members)
                case .label: break
                }
            }
            atomBoxes = template.atoms.indices.map { i in
                let z = template.atoms[i].element.rawValue
                guard z != 6 else { return CGRect(x: -6, y: -6, width: 12, height: 12) }
                return DiagramMolecule.AtomLabel(at: .zero, atomicNum: z, hydrogens: chemistry.hydrogens[i],
                                                 formalCharge: chemistry.charges[i], onLeft: false)
                    .bounds.insetBy(dx: -2, dy: -2)
            }
            fragment = .init(template: template, focus: primary.map(\.end),
                             approach: approach == .zero ? CGPoint(x: 1, y: 0) : unit(approach),
                             atomRadii: atomBoxes.map { max($0.width, $0.height) / 2 })
        }

        // Room along the orienting contacts for the distance and for the atom labels at
        // both ends. A label box is given around its atom; it may lie on either side of it.
        func extent(_ boxes: [CGRect]) -> CGSize {
            CGSize(width: boxes.map { max(-$0.minX, $0.maxX) }.max() ?? 0,
                   height: boxes.map { max(-$0.minY, $0.maxY) }.max() ?? 0)
        }
        let distanceLabel = distancePill(primary.first?.ixn.distance ?? 0).size
        let ligandRoom = extent(primary.compactMap { contact in
            let atom = contact.ixn.ligandAtomIndex
            guard ligandContact(contact.ixn)?.centroid == false else { return nil }
            return ligand.bounds(at: atom, highlighted: true).offsetBy(dx: -positions[atom].x, dy: -positions[atom].y)
        })
        let residueRoom = extent(primary.compactMap { contact in
            if case .atom(let atom) = contact.end { atomBoxes[atom] } else { nil }
        })
        // Contacts that leave one residue atom for neighbouring ligand atoms run too close
        // together for their distances to sit side by side: the lines get room for all of them.
        let fanned = primary.compactMap { contact in ligandContact(contact.ixn).map { (end: contact.end, point: $0.point) } }
        let fan = CGFloat(fanned.map { contact in
            fanned.filter { other in
                other.end == contact.end
                    && hypot(other.point.x - contact.point.x, other.point.y - contact.point.y) < 2 * distanceLabel.width
            }.count
        }.max() ?? 1)
        let labelRoom = CGSize(width: distanceLabel.width * fan + ligandRoom.width + residueRoom.width,
                               height: distanceLabel.height * fan + ligandRoom.height + residueRoom.height)

        pending.append(Pending(
            key: key, ixns: ixns, kind: kind, chemistry: chemistry,
            input: DiagramPlacementInput(
                anchor: anchor, outward: outward, gap: kContactGap, labelRoom: labelRoom,
                distanceLabel: distanceLabel, labelSize: labelSize, fragment: fragment,
                connectors: ends.compactMap { contact in
                    ligandContact(contact.ixn).map {
                        .init(ligandPoint: $0.point, ligandInset: 12, end: contact.end, isEyelashes: false)
                    }
                }),
            label: label, contacts: ends, hydrophobicGroup: nil))
    }

    // Ligand outline the residues keep clear of: atoms (as wide as their labels) and bonds.
    var ligandDiscs = positions.indices.map { i -> DiagramDisc in
        let box = ligand.bounds(at: i, highlighted: false)
        return DiagramDisc(center: CGPoint(x: box.midX, y: box.midY), radius: max(box.width, box.height) / 2)
    }
    for bond in ligand.bonds {
        for t: CGFloat in [0.25, 0.5, 0.75] {
            ligandDiscs.append(DiagramDisc(center: segmentPoint(from: positions[bond.a], to: positions[bond.b], control: nil, t: t),
                                           radius: 5))
        }
    }
    let placements = placeResidues(pending.map(\.input), ligand: ligandDiscs)

    // --- Residues, lines, halos ---
    struct RawLine {
        let from: CGPoint, to: CGPoint
        let type: MolecularInteraction.InteractionType
        let distance: Float
        let residue: Int
        let fromCentroid: Bool, toCentroid: Bool
    }
    var residues: [DiagramScene.Residue] = []
    var rawLines: [RawLine] = []
    var halos: [Int: MolecularInteraction.InteractionType] = [:]

    for (i, p) in pending.enumerated() {
        let placement = placements[i]
        var sideChain: DiagramMolecule?
        if let template = p.input.fragment?.template, let chemistry = p.chemistry {
            sideChain = DiagramMolecule(
                positions: placement.atoms,
                bonds: chemistry.bonds.map { DiagramBond(a: $0.from, b: $0.to, order: $0.order, isAromatic: $0.isAromatic) },
                atomicNums: template.atoms.map { $0.element.rawValue },
                formalCharges: chemistry.charges,
                hydrogens: chemistry.hydrogens,
                rings: template.aromaticRings,
                aromaticRings: template.aromaticRings)
        }

        var contactAtoms: [Int: MolecularInteraction.InteractionType] = [:]
        for (ixn, end) in p.contacts {
            guard let lig = ligandContact(ixn) else { continue }
            let to = placement.point(of: end, labelSize: p.input.labelSize, toward: lig.point)
            let toInset: CGFloat
            switch end {
            case .atom(let atom):
                toInset = sideChain?.atomicNums[atom] == 6 ? 5 : 9
                if contactAtoms[atom].map({ priority(ixn.type) < priority($0) }) ?? true { contactAtoms[atom] = ixn.type }
            case .ring: toInset = 0
            case .label: toInset = 2
            }
            let fromInset: CGFloat = lig.centroid ? 0 : (coords.atomicNums[ixn.ligandAtomIndex] == 6 ? 4 : 9)
            let s = shortenSegment(from: lig.point, to: to, fromInset: fromInset, toInset: toInset)
            var toCentroid = false
            if case .ring = end { toCentroid = true }
            rawLines.append(RawLine(from: s.0, to: s.1, type: ixn.type, distance: ixn.distance,
                                    residue: i, fromCentroid: lig.centroid, toCentroid: toCentroid))
            if !lig.centroid {
                let idx = ixn.ligandAtomIndex
                if halos[idx].map({ priority(ixn.type) < priority($0) }) ?? true {
                    halos[idx] = ixn.type
                }
            }
        }

        let template = p.input.fragment?.template
        residues.append(DiagramScene.Residue(
            key: p.key, label: p.label, center: placement.center, labelSize: p.input.labelSize, kind: p.kind,
            residueClass: DiagramResidueClass(residueName: p.key.name),
            sideChain: sideChain,
            backboneLinks: zip(template?.backboneLinks ?? [], placement.linkOrigins).map { .init(atom: $0, origin: $1) },
            chainBreaks: zip(template?.chainBreaks ?? [], placement.chainBreaks).map { .init(atom: $0.atom, end: $1) },
            contactAtoms: contactAtoms, interactions: p.ixns))
    }

    // One line per atom pair: when several types join the same two points
    // (e.g. a salt bridge that is also an H-bond) keep the highest-priority one.
    var lineIndex: [String: Int] = [:]
    var dedupedLines: [RawLine] = []
    for line in rawLines {
        let key = "\(Int(line.from.x.rounded()))_\(Int(line.from.y.rounded()))_\(Int(line.to.x.rounded()))_\(Int(line.to.y.rounded()))"
        if let existing = lineIndex[key] {
            let old = dedupedLines[existing]
            if priority(line.type) < priority(old.type)
                || (line.type == old.type && line.distance < old.distance) {
                dedupedLines[existing] = line
            }
        } else {
            lineIndex[key] = dedupedLines.count
            dedupedLines.append(line)
        }
    }

    // --- Hydrophobic eyelashes ---
    //
    // A hydrophobic-only residue and the ligand atoms it touches face each other
    // with an eyelash each (LigPlot style), tied by a thin dashed connector. The
    // ligand eyelash lies on a circle around the contact group, its spokes on a
    // fixed grid of that circle, so residues around one ring draw one clean arc.
    var marks: [DiagramScene.HydrophobicMark] = []
    for (i, residue) in residues.enumerated() {
        guard let group = pending[i].hydrophobicGroup else { continue }
        var toLigand = unit(group.center - residue.center)
        if toLigand == .zero { toLigand = CGPoint(x: 0, y: 1) }

        let onLabel = DiagramScene.HydrophobicMark(
            center: residue.center + toLigand * (capsuleExitDistance(size: residue.labelSize, direction: toLigand) + 4 - 20),
            radius: 20, angle: atan2(toLigand.y, toLigand.x), halfSpan: 0.62, sideSpokes: 2,
            residue: i, connectorEnd: nil)

        // As wide as fits between the ligand's other atoms, three spokes a side at most.
        let radius = max(group.radius + 10, 13)
        let step = 2 * CGFloat.pi / (2 * .pi * radius / 7.5).rounded()
        let angle = (atan2(-toLigand.y, -toLigand.x) / step).rounded() * step
        func isClear(_ spoke: Int) -> Bool {
            let direction = CGPoint(x: cos(angle + step * CGFloat(spoke)), y: sin(angle + step * CGFloat(spoke)))
            return [radius, radius + DiagramScene.HydrophobicMark.spokeLength].allSatisfy { r in
                let p = group.center + direction * r
                return !ligandDiscs.contains { hypot($0.center.x - p.x, $0.center.y - p.y) < $0.radius + 4 }
            }
        }
        let sideSpokes = max(1, (1...min(3, max(1, Int(1.05 / step)))).prefix { isClear($0) && isClear(-$0) }.count)
        let onLigand = DiagramScene.HydrophobicMark(
            center: group.center, radius: radius, angle: angle,
            halfSpan: step * CGFloat(sideSpokes), sideSpokes: sideSpokes, residue: i,
            connectorEnd: onLabel.tip)
        marks += [onLigand, onLabel]
    }

    // --- Distance labels, placed clear of atoms, labels and marks ---
    var obstacles: [CGRect] = []
    for idx in positions.indices {
        obstacles.append(ligand.bounds(at: idx, highlighted: halos[idx] != nil))
    }
    for residue in residues {
        obstacles.append(residue.bubbleRect)
        if let sc = residue.sideChain {
            for idx in sc.positions.indices {
                obstacles.append(sc.bounds(at: idx, highlighted: residue.contactAtoms[idx] != nil))
            }
        }
        for chainBreak in residue.chainBreaks { obstacles.append(rect(around: chainBreak.end, size: CGSize(width: 10, height: 10))) }
    }
    obstacles += marks.map(\.boundingRect)

    // A line bends around the ligand and the other residues, never into them.
    let residueDiscs = placements.indices.map { i in
        capsuleDiscs(center: placements[i].center, size: pending[i].input.labelSize)
            + zip(placements[i].atoms, pending[i].input.fragment?.atomRadii ?? []).map { DiagramDisc(center: $0, radius: $1) }
    }
    let controls = dedupedLines.map { line in
        connectorBend(from: line.from, to: line.to,
                      obstacles: ligandDiscs + residueDiscs.indices.filter { $0 != line.residue }.flatMap { residueDiscs[$0] })
    }
    let pills = dedupedLines.map { distancePill($0.distance) }
    let labelCenters = placeConnectorLabels(
        paths: dedupedLines.indices.map { (dedupedLines[$0].from, dedupedLines[$0].to, controls[$0]) },
        sizes: pills.map(\.size), obstacles: obstacles)

    let lines = dedupedLines.indices.map { k in
        let l = dedupedLines[k]
        return DiagramScene.Line(
            from: l.from, to: l.to, control: controls[k], type: l.type,
            label: pills[k].text, labelCenter: labelCenters[k], labelSize: pills[k].size,
            residue: l.residue, fromCentroid: l.fromCentroid, toCentroid: l.toCentroid)
    }

    // --- Bounds ---
    var bounds = obstacles.reduce(CGRect.null) { $0.union($1) }
    for line in lines {
        bounds = bounds.union(rect(around: line.labelCenter, size: line.labelSize))
        if line.control != nil {
            let mid = segmentPoint(from: line.from, to: line.to, control: line.control, t: 0.5)
            bounds = bounds.union(rect(around: mid, size: CGSize(width: 4, height: 4)))
        }
    }
    bounds = bounds.insetBy(dx: -10, dy: -10)

    return DiagramScene(ligand: ligand, ligandHalos: halos, residues: residues, lines: lines,
                        hydrophobicMarks: marks, bounds: bounds)
}

// MARK: - Fonts

/// A font usable both on the Canvas (SwiftUI) and in SVG export, with AppKit
/// metrics for layout.
struct DiagramFont: Sendable {
    enum Weight: Sendable { case regular, medium, semibold, bold }
    let size: CGFloat
    let weight: Weight

    static let atom = DiagramFont(size: 12, weight: .medium)
    static let charge = DiagramFont(size: 9, weight: .semibold)
    static let residue = DiagramFont(size: 12.5, weight: .medium)
    static let distance = DiagramFont(size: 10.5, weight: .medium)
    static let legend = DiagramFont(size: 11.5, weight: .regular)

    var nsFont: NSFont {
        let w: NSFont.Weight = switch weight {
        case .regular: .regular
        case .medium: .medium
        case .semibold: .semibold
        case .bold: .bold
        }
        return NSFont.systemFont(ofSize: size, weight: w)
    }

    var font: Font {
        let w: Font.Weight = switch weight {
        case .regular: .regular
        case .medium: .medium
        case .semibold: .semibold
        case .bold: .bold
        }
        return .system(size: size, weight: w)
    }

    var cssWeight: Int {
        switch weight {
        case .regular: 400
        case .medium: 500
        case .semibold: 600
        case .bold: 700
        }
    }

    func measure(_ string: String) -> CGSize {
        NSAttributedString(string: string, attributes: [.font: nsFont]).size()
    }
}

// MARK: - Drawing surfaces
//
// The diagram is drawn through a tiny vector API so the same code renders on
// screen (Canvas), to PNG/PDF (ImageRenderer of a Canvas) and to SVG.

protocol DiagramSurface: AnyObject {
    func concatenate(_ transform: CGAffineTransform)
    func fill(_ path: Path, _ color: Color)
    func stroke(_ path: Path, _ color: Color, _ style: StrokeStyle)
    func text(_ string: String, font: DiagramFont, color: Color, at point: CGPoint, anchor: UnitPoint)
}

final class CanvasDiagramSurface: DiagramSurface {
    private var context: GraphicsContext

    init(_ context: GraphicsContext) { self.context = context }

    func concatenate(_ transform: CGAffineTransform) { context.concatenate(transform) }
    func fill(_ path: Path, _ color: Color) { context.fill(path, with: .color(color)) }
    func stroke(_ path: Path, _ color: Color, _ style: StrokeStyle) {
        context.stroke(path, with: .color(color), style: style)
    }
    func text(_ string: String, font: DiagramFont, color: Color, at point: CGPoint, anchor: UnitPoint) {
        context.draw(Text(string).font(font.font).foregroundStyle(color), at: point, anchor: anchor)
    }
}

/// Native CoreGraphics + CoreText vector surface for crisp Retina rendering at any zoom
/// (eliminates SwiftUI `Canvas` bitmap-scaling blur on initial open and zoom).
@MainActor
final class CGDiagramSurface: DiagramSurface {
    private let ctx: CGContext

    init(_ ctx: CGContext) {
        self.ctx = ctx
        ctx.setShouldAntialias(true)
        ctx.setAllowsAntialiasing(true)
        ctx.setShouldSmoothFonts(true)
        ctx.setAllowsFontSmoothing(true)
        ctx.setShouldSubpixelPositionFonts(true)
        ctx.interpolationQuality = .high
    }

    func concatenate(_ transform: CGAffineTransform) {
        ctx.concatenate(transform)
    }

    func fill(_ path: Path, _ color: Color) {
        ctx.saveGState()
        ctx.addPath(path.cgPath)
        ctx.setFillColor(NSColor(color).cgColor)
        ctx.fillPath()
        ctx.restoreGState()
    }

    func stroke(_ path: Path, _ color: Color, _ style: StrokeStyle) {
        ctx.saveGState()
        ctx.addPath(path.cgPath)
        ctx.setStrokeColor(NSColor(color).cgColor)
        ctx.setLineWidth(style.lineWidth)
        ctx.setLineCap(style.lineCap)
        ctx.setLineJoin(style.lineJoin)
        ctx.setMiterLimit(style.miterLimit)
        if !style.dash.isEmpty {
            ctx.setLineDash(phase: style.dashPhase, lengths: style.dash)
        }
        ctx.strokePath()
        ctx.restoreGState()
    }

    func text(_ string: String, font: DiagramFont, color: Color, at point: CGPoint, anchor: UnitPoint) {
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: true)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font.nsFont,
            .foregroundColor: NSColor(color),
        ]
        let attributed = NSAttributedString(string: string, attributes: attrs)
        let size = attributed.size()
        let origin = CGPoint(x: point.x - anchor.x * size.width, y: point.y - anchor.y * size.height)
        attributed.draw(at: origin)
        NSGraphicsContext.restoreGraphicsState()
    }
}

/// Writes the diagram as a standalone SVG document.
final class SVGDiagramSurface: DiagramSurface {
    private let size: CGSize
    private var body = ""
    private var openGroups = 0

    init(size: CGSize) { self.size = size }

    var document: String {
        """
        <?xml version="1.0" encoding="UTF-8"?>
        <svg xmlns="http://www.w3.org/2000/svg" width="\(Self.number(size.width))" height="\(Self.number(size.height))" viewBox="0 0 \(Self.number(size.width)) \(Self.number(size.height))">

        """ + body + String(repeating: "</g>\n", count: openGroups) + "</svg>\n"
    }

    func concatenate(_ t: CGAffineTransform) {
        body += "<g transform=\"matrix(\([t.a, t.b, t.c, t.d, t.tx, t.ty].map(Self.number).joined(separator: " ")))\">\n"
        openGroups += 1
    }

    func fill(_ path: Path, _ color: Color) {
        let paint = Self.paint(color)
        body += "<path d=\"\(Self.pathData(path))\" fill=\"\(paint.hex)\"\(Self.opacity("fill-opacity", paint.opacity))/>\n"
    }

    func stroke(_ path: Path, _ color: Color, _ style: StrokeStyle) {
        let paint = Self.paint(color)
        let cap = switch style.lineCap {
        case .round: "round"
        case .square: "square"
        default: "butt"
        }
        var attrs = "fill=\"none\" stroke=\"\(paint.hex)\" stroke-width=\"\(Self.number(style.lineWidth))\" stroke-linecap=\"\(cap)\""
        if !style.dash.isEmpty {
            attrs += " stroke-dasharray=\"\(style.dash.map(Self.number).joined(separator: " "))\""
        }
        body += "<path d=\"\(Self.pathData(path))\" \(attrs)\(Self.opacity("stroke-opacity", paint.opacity))/>\n"
    }

    func text(_ string: String, font: DiagramFont, color: Color, at point: CGPoint, anchor: UnitPoint) {
        let paint = Self.paint(color)
        let ns = font.nsFont
        let size = font.measure(string)
        // Baseline from AppKit metrics so text sits where the Canvas draws it.
        let top = point.y - anchor.y * size.height
        let baseline = top + (size.height - (ns.ascender - ns.descender)) / 2 + ns.ascender
        let textAnchor = anchor.x < 0.25 ? "start" : (anchor.x > 0.75 ? "end" : "middle")
        let escaped = string
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
        body += "<text x=\"\(Self.number(point.x))\" y=\"\(Self.number(baseline))\" text-anchor=\"\(textAnchor)\" font-family=\"Helvetica Neue, Helvetica, Arial, sans-serif\" font-size=\"\(Self.number(font.size))\" font-weight=\"\(font.cssWeight)\" fill=\"\(paint.hex)\"\(Self.opacity("fill-opacity", paint.opacity))>\(escaped)</text>\n"
    }

    private static func number(_ v: CGFloat) -> String { String(format: "%.2f", v) }

    private static func opacity(_ attribute: String, _ value: Double) -> String {
        value < 0.999 ? " \(attribute)=\"\(String(format: "%.3f", value))\"" : ""
    }

    private static func paint(_ color: Color) -> (hex: String, opacity: Double) {
        let r = color.resolve(in: EnvironmentValues())
        func byte(_ c: Float) -> Int { Int((min(max(c, 0), 1) * 255).rounded()) }
        return (String(format: "#%02X%02X%02X", byte(r.red), byte(r.green), byte(r.blue)), Double(r.opacity))
    }

    private static func pathData(_ path: Path) -> String {
        var d = ""
        func pt(_ p: CGPoint) -> String { "\(number(p.x)) \(number(p.y))" }
        path.forEach { element in
            switch element {
            case .move(let to): d += "M\(pt(to))"
            case .line(let to): d += "L\(pt(to))"
            case .quadCurve(let to, let control): d += "Q\(pt(control)) \(pt(to))"
            case .curve(let to, let c1, let c2): d += "C\(pt(c1)) \(pt(c2)) \(pt(to))"
            case .closeSubpath: d += "Z"
            }
        }
        return d
    }
}

// MARK: - Palette
//
// Every color the diagram draws, resolved once for a concrete appearance.
// Tokens are dynamic (light/dark); resolving them explicitly against an
// NSAppearance keeps on-screen drawing in sync with the window and lets
// exports always use the light ("white paper") variant.

/// Residue property class driving the residue label colors.
enum DiagramResidueClass: Sendable, CaseIterable {
    case polar, acidic, basic, hydrophobic

    init(residueName: String) {
        switch canonicalResidueName(residueName) {
        case "ASP", "GLU":                                     self = .acidic
        case "ARG", "LYS", "HIS":                              self = .basic
        case "SER", "THR", "ASN", "GLN", "TYR", "CYS":         self = .polar
        case let name where Residue.isWaterName(name):         self = .polar
        default:                                               self = .hydrophobic
        }
    }

    var label: String {
        switch self {
        case .polar:       "polar"
        case .acidic:      "acidic"
        case .basic:       "basic"
        case .hydrophobic: "hydrophobic"
        }
    }

    /// Dynamic theme color (for SwiftUI chrome such as legends).
    var themeColor: Color {
        switch self {
        case .polar:       DS.Color.water
        case .acidic:      DS.Color.danger
        case .basic:       DS.Color.protein
        case .hydrophobic: DS.Color.success
        }
    }
}

struct DiagramPalette: Sendable {
    let paper: Color
    let ink: Color
    private let interactions: [MolecularInteraction.InteractionType: Color]
    private let residues: [DiagramResidueClass: Color]
    private let elements: [Int: Color]

    func interaction(_ type: MolecularInteraction.InteractionType) -> Color { interactions[type] ?? ink }
    func residue(_ cls: DiagramResidueClass) -> Color { residues[cls] ?? ink }
    func element(_ atomicNum: Int) -> Color { elements[atomicNum] ?? ink.opacity(0.7) }

    /// Element colors (CPK-derived data palette) tuned for contrast on diagram paper.
    private static let elementTokens: [Int: Color] = [
        7:  DS.dynamic(light: 0x2F5BD1, dark: 0x7AA2FF),   // N
        8:  DS.dynamic(light: 0xCF222E, dark: 0xFF7B72),   // O
        9:  DS.dynamic(light: 0x1A7F37, dark: 0x56D364),   // F
        15: DS.dynamic(light: 0xBC4C00, dark: 0xF0883E),   // P
        16: DS.dynamic(light: 0x9A6700, dark: 0xE3B341),   // S
        17: DS.dynamic(light: 0x1A7F37, dark: 0x56D364),   // Cl
        35: DS.dynamic(light: 0x8B2E2E, dark: 0xE08A8A),   // Br
        53: DS.dynamic(light: 0x7A4FD6, dark: 0xB392F0),   // I
    ]

    @MainActor private static var cachedLight: DiagramPalette?
    @MainActor private static var cachedDark: DiagramPalette?

    @MainActor
    static func resolved(dark: Bool) -> DiagramPalette {
        if dark, let cached = cachedDark { return cached }
        if !dark, let cached = cachedLight { return cached }
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua) ?? NSAppearance.currentDrawing()
        func r(_ color: Color) -> Color {
            var out = NSColor(color)
            appearance.performAsCurrentDrawingAppearance {
                out = NSColor(color).usingColorSpace(.sRGB) ?? out
            }
            return Color(nsColor: out)
        }
        let palette = DiagramPalette(
            paper: r(DS.Color.diagramPaper),
            ink: r(DS.Color.diagramInk),
            interactions: Dictionary(uniqueKeysWithValues:
                MolecularInteraction.InteractionType.allCases.map { ($0, r($0.themeColor)) }),
            residues: Dictionary(uniqueKeysWithValues:
                DiagramResidueClass.allCases.map { ($0, r($0.themeColor)) }),
            elements: elementTokens.mapValues(r))
        if dark { cachedDark = palette } else { cachedLight = palette }
        return palette
    }
}

// MARK: - Skeletal renderer
//
// Shared by the ligand and the side chains. Carbons are bare bond vertices.
// Heteroatoms render as element labels (with implicit H and charge) on a
// paper-colored pill so bonds appear to end at the letter. Aromatic rings get
// an inscribed circle; double bonds follow RDKit conventions (inner line
// toward the ring center, centered for terminal atoms).

private enum Skeletal {
    static let ligandBondWidth: CGFloat = 1.6
    static let sideChainBondWidth: CGFloat = 1.15
    /// Residue skeletons are drawn in grey so that the ligand, in full ink, stands out;
    /// their heteroatoms keep their element colours.
    static let sideChainInk: Double = 0.45
    static let doubleOffset: CGFloat = 3.2
    static let heteroInset: CGFloat = 7.5
}

private func elementSymbol(_ atomicNum: Int) -> String {
    Element(rawValue: atomicNum)?.symbol ?? "?"
}

private func subscriptDigits(_ n: Int) -> String {
    let digits: [Character] = ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"]
    return String(String(n).compactMap { $0.wholeNumberValue.map { digits[$0] } })
}

private func line(_ a: CGPoint, _ b: CGPoint) -> Path {
    var p = Path(); p.move(to: a); p.addLine(to: b); return p
}

private func drawSkeletal(_ mol: DiagramMolecule, on surface: some DiagramSurface,
                          palette: DiagramPalette, opacity: Double,
                          contacts: [Int: MolecularInteraction.InteractionType], isLigand: Bool) {
    let pos = mol.positions
    let count = pos.count
    let adj = mol.neighbors
    let bondOpacity = isLigand ? opacity : opacity * Skeletal.sideChainInk
    let bondWidth = isLigand ? Skeletal.ligandBondWidth : Skeletal.sideChainBondWidth
    let bondColor = palette.ink.opacity(bondOpacity)
    let style = StrokeStyle(lineWidth: bondWidth, lineCap: .round, lineJoin: .round)
    let innerStyle = StrokeStyle(lineWidth: bondWidth * 0.88, lineCap: .round, lineJoin: .round)
    func isLabeled(_ i: Int) -> Bool { mol.labels[i] != nil }

    // --- Bonds (including explicit Kekulé double bonds for aromatic rings) ---
    for bond in mol.bonds where bond.a < count && bond.b < count {
        var p1 = pos[bond.a], p2 = pos[bond.b]
        let u = unit(CGPoint(x: p2.x - p1.x, y: p2.y - p1.y))
        guard u != .zero else { continue }
        if isLabeled(bond.a) { p1 = CGPoint(x: p1.x + u.x * Skeletal.heteroInset, y: p1.y + u.y * Skeletal.heteroInset) }
        if isLabeled(bond.b) { p2 = CGPoint(x: p2.x - u.x * Skeletal.heteroInset, y: p2.y - u.y * Skeletal.heteroInset) }
        var nrm = CGPoint(x: -u.y, y: u.x)
        let off = Skeletal.doubleOffset

        if bond.order == 2 {
            let ring = mol.rings.first { $0.contains(bond.a) && $0.contains(bond.b) }
            let terminal = adj[bond.a].count == 1 || adj[bond.b].count == 1
            if ring == nil && terminal {
                // Centered pair (C=O, C=CH2).
                for s: CGFloat in [-0.46, 0.46] {
                    surface.stroke(line(CGPoint(x: p1.x + nrm.x * off * s, y: p1.y + nrm.y * off * s),
                                        CGPoint(x: p2.x + nrm.x * off * s, y: p2.y + nrm.y * off * s)),
                                   bondColor, style)
                }
                continue
            }
            // Inner line toward the ring center, or toward the substituent side.
            let mid = CGPoint(x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2)
            var side: CGFloat = 0
            if let ring {
                let c = centroid(ring.map { pos[$0] })
                side = (c.x - mid.x) * nrm.x + (c.y - mid.y) * nrm.y
            } else {
                for (atom, other) in [(bond.a, bond.b), (bond.b, bond.a)] {
                    for nb in adj[atom] where nb != other {
                        side += (pos[nb].x - mid.x) * nrm.x + (pos[nb].y - mid.y) * nrm.y
                    }
                }
            }
            if side < 0 { nrm = CGPoint(x: -nrm.x, y: -nrm.y) }
            surface.stroke(line(p1, p2), bondColor, style)
            let len = hypot(p2.x - p1.x, p2.y - p1.y)
            let shrink = min(len * 0.16, 5.2)
            surface.stroke(line(CGPoint(x: p1.x + u.x * shrink + nrm.x * off, y: p1.y + u.y * shrink + nrm.y * off),
                                CGPoint(x: p2.x - u.x * shrink + nrm.x * off, y: p2.y - u.y * shrink + nrm.y * off)),
                           bondColor, innerStyle)
        } else if bond.order == 3 {
            for s: CGFloat in [-0.9, 0, 0.9] {
                surface.stroke(line(CGPoint(x: p1.x + nrm.x * off * s, y: p1.y + nrm.y * off * s),
                                    CGPoint(x: p2.x + nrm.x * off * s, y: p2.y + nrm.y * off * s)),
                               bondColor, style)
            }
        } else {
            surface.stroke(line(p1, p2), bondColor, style)
        }
    }

    // Fallback aromatic ring circle only if a ring has no kekulized double bonds at all.
    for ring in mol.aromaticRings where ring.allSatisfy({ $0 < count }) {
        let ringSet = Set(ring)
        let hasKekuleDouble = mol.bonds.contains { $0.order == 2 && ringSet.contains($0.a) && ringSet.contains($0.b) }
        guard !hasKekuleDouble else { continue }
        let c = centroid(ring.map { pos[$0] })
        let r = ring.map { hypot(pos[$0].x - c.x, pos[$0].y - c.y) }.reduce(0, +) / CGFloat(ring.count) * 0.56
        surface.stroke(Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2)),
                       bondColor.opacity(0.75), StrokeStyle(lineWidth: bondWidth * 0.8))
    }

    // Contacts enclose the complete atom label. Draw the background over the
    // underlying lines so they cannot cross a hydrogen count or formal charge.
    for i in pos.indices {
        let label = mol.labels[i]
        let contact = contacts[i]
        guard label != nil || contact != nil else { continue }
        let box = mol.bounds(at: i, highlighted: contact != nil)
        let path = Path(roundedRect: box, cornerRadius: box.height / 2)
        if label != nil { surface.fill(path, palette.paper) }
        if let contact {
            let color = palette.interaction(contact).opacity(opacity)
            if isLigand { surface.fill(path, color.opacity(0.10)) }
            surface.stroke(path, color.opacity(isLigand ? 0.80 : 0.92), StrokeStyle(lineWidth: 1.15))
        }
        guard let label else { continue }
        surface.text(label.text, font: .atom, color: palette.element(mol.atomicNums[i]).opacity(opacity),
                     at: label.textCenter, anchor: .center)
        if !label.charge.isEmpty {
            surface.text(label.charge, font: .charge, color: palette.element(label.charge.hasSuffix("+") ? 7 : 8).opacity(opacity),
                         at: label.chargeCenter, anchor: .center)
        }
    }
}

// MARK: - Scene drawing

/// Transform that fits `bounds` into a canvas of `size`, centered.
func diagramFitTransform(bounds: CGRect, in size: CGSize, margin: CGFloat = 28,
                         maxScale: CGFloat = 2.0) -> CGAffineTransform {
    let w = max(bounds.width, 1), h = max(bounds.height, 1)
    let s = max(min((size.width - margin * 2) / w, (size.height - margin * 2) / h, maxScale), 0.05)
    return CGAffineTransform(translationX: size.width / 2, y: size.height / 2)
        .scaledBy(x: s, y: s)
        .translatedBy(x: -bounds.midX, y: -bounds.midY)
}

/// Optional per-ligand-atom energy contribution & BUPA overlay for the 2D diagram (Post-Analysis 2A/2B).
struct DiagramEnergyOverlay: Sendable {
    let atomEnergies: [Int: Float]
    let bupaAtoms: Set<Int>
    let selectedAtomIndex: Int?
}

/// Draw the scene in diagram coordinates (the caller sets the transform).
/// `emphasis` dims everything that does not belong to that residue index.
func drawScene(_ scene: DiagramScene, on surface: some DiagramSurface,
               palette: DiagramPalette, emphasis: Int? = nil,
               energyOverlay: DiagramEnergyOverlay? = nil) {
    func alpha(_ residue: Int) -> Double { emphasis == nil || emphasis == residue ? 1 : 0.2 }
    let hydroColor = palette.interaction(.hydrophobic)

    // Optional 2A/2B per-atom energy contribution halos & BUPA markers behind the ligand skeleton.
    if let overlay = energyOverlay {
        for (i, p) in scene.ligand.positions.enumerated() {
            if let e = overlay.atomEnergies[i], abs(e) >= 0.12 {
                let mag = min(1.0, Double(abs(e)) / 1.5)
                let radius: CGFloat = 11.0 + CGFloat(mag) * 7.0
                let haloColor: Color = e < 0 ? Color(red: 0.10, green: 0.78, blue: 0.44) : Color(red: 0.92, green: 0.26, blue: 0.26)
                let circle = Path(ellipseIn: CGRect(x: p.x - radius, y: p.y - radius, width: radius * 2, height: radius * 2))
                surface.fill(circle, haloColor.opacity(0.14 + 0.24 * mag))
            }
            if overlay.bupaAtoms.contains(i) {
                let r: CGFloat = 13.0
                let ring = Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2))
                surface.stroke(ring, Color(red: 0.95, green: 0.56, blue: 0.10),
                               StrokeStyle(lineWidth: 1.6, dash: [3, 2]))
                let pillPos = CGPoint(x: p.x, y: p.y - r - 6)
                let pillRect = rect(around: pillPos, size: CGSize(width: 28, height: 11))
                let pill = Path(roundedRect: pillRect, cornerRadius: 3)
                surface.fill(pill, Color(red: 0.95, green: 0.56, blue: 0.10).opacity(0.92))
                surface.text("BUPA", font: .charge, color: .white, at: pillPos, anchor: .center)
            }
            if overlay.selectedAtomIndex == i {
                let r: CGFloat = 14.0
                let ring = Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2))
                surface.stroke(ring, Color(red: 0.10, green: 0.72, blue: 0.96), StrokeStyle(lineWidth: 2.2))
            }
        }
    }

    // Connectors behind everything else.
    for mark in scene.hydrophobicMarks {
        guard let end = mark.connectorEnd else { continue }
        surface.stroke(line(mark.tip, end), hydroColor.opacity(alpha(mark.residue)),
                       MolecularInteraction.InteractionType.hydrophobic.diagramStroke)
    }
    for l in scene.lines {
        var path = Path()
        path.move(to: l.from)
        if let c = l.control { path.addQuadCurve(to: l.to, control: c) } else { path.addLine(to: l.to) }
        surface.stroke(path, palette.interaction(l.type).opacity(alpha(l.residue)), l.type.diagramStroke)
    }

    drawSkeletal(scene.ligand, on: surface, palette: palette, opacity: emphasis == nil ? 1 : 0.55,
                 contacts: scene.ligandHalos, isLigand: true)

    for mark in scene.hydrophobicMarks {
        drawEyelash(mark, on: surface, color: hydroColor.opacity(alpha(mark.residue)))
    }

    for (i, residue) in scene.residues.enumerated() {
        drawResidue(residue, on: surface, palette: palette, opacity: alpha(i))
    }

    // Ring centroid dots where π contacts terminate, then distance labels on top.
    for l in scene.lines {
        let color = palette.interaction(l.type).opacity(alpha(l.residue))
        for (point, isCentroid) in [(l.from, l.fromCentroid), (l.to, l.toCentroid)] where isCentroid {
            surface.fill(Path(ellipseIn: CGRect(x: point.x - 2.4, y: point.y - 2.4, width: 4.8, height: 4.8)), color)
        }
    }
    for l in scene.lines {
        let a = alpha(l.residue)
        let pill = Path(roundedRect: rect(around: l.labelCenter, size: l.labelSize), cornerRadius: 3.5, style: .continuous)
        surface.fill(pill, palette.paper.opacity(0.96 * a))
        surface.stroke(pill, palette.interaction(l.type).opacity(0.85 * a), StrokeStyle(lineWidth: 0.9))
        surface.text(l.label, font: .distance, color: palette.ink.opacity(a), at: l.labelCenter, anchor: .center)
    }
}

private func drawEyelash(_ mark: DiagramScene.HydrophobicMark, on surface: some DiagramSurface, color: Color) {
    let step = mark.halfSpan / CGFloat(mark.sideSpokes)
    var arc = Path()
    arc.addArc(center: mark.center, radius: mark.radius,
               startAngle: .radians(mark.angle - mark.halfSpan - step * 0.4),
               endAngle: .radians(mark.angle + mark.halfSpan + step * 0.4), clockwise: false)
    surface.stroke(arc, color, StrokeStyle(lineWidth: 1.25, lineCap: .round))
    for k in -mark.sideSpokes...mark.sideSpokes {
        let angle = mark.angle + step * CGFloat(k)
        surface.stroke(line(mark.point(at: angle, radius: mark.radius),
                            mark.point(at: angle, radius: mark.radius + DiagramScene.HydrophobicMark.spokeLength)),
                       color, StrokeStyle(lineWidth: 1.0, lineCap: .round))
    }
}

private func drawResidue(_ residue: DiagramScene.Residue, on surface: some DiagramSurface,
                         palette: DiagramPalette, opacity: Double) {
    let ink = palette.ink.opacity(opacity)
    let sideChainInk = palette.ink.opacity(opacity * Skeletal.sideChainInk)
    let stub = StrokeStyle(lineWidth: Skeletal.sideChainBondWidth, lineCap: .round, lineJoin: .round)

    if let sc = residue.sideChain {
        // The label stands for Cα: bonds to it run under the label, drawn last.
        for link in residue.backboneLinks {
            surface.stroke(line(link.origin, sc.positions[link.atom]), sideChainInk, stub)
        }
        // A bond that leaves the residue is cut by a wavy line.
        for chainBreak in residue.chainBreaks {
            let from = sc.positions[chainBreak.atom], end = chainBreak.end
            let dir = unit(end - from), perp = CGPoint(x: -dir.y, y: dir.x)
            surface.stroke(line(from, end), sideChainInk, stub)
            var wave = Path()
            wave.move(to: end - perp * 4.4)
            wave.addQuadCurve(to: end, control: end - perp * 2.2 + dir * 2.4)
            wave.addQuadCurve(to: end + perp * 4.4, control: end + perp * 2.2 - dir * 2.4)
            surface.stroke(wave, sideChainInk, StrokeStyle(lineWidth: 1.0, lineCap: .round))
        }
        drawSkeletal(sc, on: surface, palette: palette, opacity: opacity,
                     contacts: residue.contactAtoms, isLigand: false)
    }

    switch residue.kind {
    case .metal(let symbol):
        let color = palette.interaction(.metalCoord)
        let disc = Path(ellipseIn: CGRect(x: residue.center.x - 14, y: residue.center.y - 14, width: 28, height: 28))
        surface.fill(disc, palette.paper)
        surface.fill(disc, color.opacity(0.22 * opacity))
        surface.stroke(disc, color.opacity(opacity), StrokeStyle(lineWidth: 1.35))
        surface.text(symbol, font: .residue, color: ink, at: residue.center, anchor: .center)
    case .sideChain, .label:
        let color = palette.residue(residue.residueClass)
        let rect = residue.bubbleRect
        let bubble = Path(roundedRect: rect, cornerRadius: rect.height / 2, style: .continuous)
        surface.fill(bubble, palette.paper)
        surface.fill(bubble, color.opacity(0.11 * opacity))
        surface.stroke(bubble, color.opacity(0.9 * opacity), StrokeStyle(lineWidth: 1.15))
        surface.text(residue.label, font: .residue, color: ink, at: residue.center, anchor: .center)
    }
}

// MARK: - Exported figure (diagram + legend)

enum DiagramLegendItem: Sendable {
    case interaction(MolecularInteraction.InteractionType)
    case residueClass(DiagramResidueClass)

    var title: String {
        switch self {
        case .interaction(let type): type.label
        case .residueClass(let cls): "\(cls.label.capitalized) residue"
        }
    }
}

struct DiagramFigureLayout: Sendable {
    let size: CGSize
    let diagramTransform: CGAffineTransform
    let legend: [(item: DiagramLegendItem, origin: CGPoint)]

    private static let margin: CGFloat = 28
    private static let sampleWidth: CGFloat = 40
    private static let rowHeight: CGFloat = 22

    init(scene: DiagramScene) {
        let m = Self.margin
        let width = max(scene.bounds.width + m * 2, 560)
        let items = scene.drawnTypes.map(DiagramLegendItem.interaction)
            + scene.residueClasses.map(DiagramLegendItem.residueClass)
        var placed: [(item: DiagramLegendItem, origin: CGPoint)] = []
        let legendTop = m + scene.bounds.height + 20
        var x = m, row = 0
        for item in items {
            let w = Self.sampleWidth + 6 + ceil(DiagramFont.legend.measure(item.title).width)
            if x + w > width - m && x > m { x = m; row += 1 }
            placed.append((item, CGPoint(x: x, y: legendTop + CGFloat(row) * Self.rowHeight)))
            x += w + 20
        }
        let height = items.isEmpty
            ? scene.bounds.height + m * 2
            : legendTop + CGFloat(row + 1) * Self.rowHeight + m - Self.rowHeight / 2
        size = CGSize(width: ceil(width), height: ceil(height))
        diagramTransform = CGAffineTransform(
            translationX: (width - scene.bounds.width) / 2 - scene.bounds.minX,
            y: m - scene.bounds.minY)
        legend = placed
    }

    /// Legend sample for one item; `origin` is its left end, vertically centered.
    static func drawSample(_ item: DiagramLegendItem, at origin: CGPoint,
                           on surface: some DiagramSurface, palette: DiagramPalette) {
        let y = origin.y, x = origin.x
        switch item {
        case .interaction(.hydrophobic):
            drawEyelash(DiagramScene.HydrophobicMark(
                center: CGPoint(x: x + sampleWidth / 2, y: y + 24), radius: 20, angle: -.pi / 2,
                halfSpan: 0.62, sideSpokes: 2, residue: 0, connectorEnd: nil),
                on: surface, color: palette.interaction(.hydrophobic))
        case .interaction(let type):
            surface.stroke(line(CGPoint(x: x, y: y), CGPoint(x: x + sampleWidth, y: y)),
                           palette.interaction(type), type.diagramStroke)
        case .residueClass(let cls):
            let r = CGRect(x: x + 3, y: y - 6, width: sampleWidth - 6, height: 12)
            let bubble = Path(roundedRect: r, cornerRadius: 6, style: .continuous)
            surface.fill(bubble, palette.residue(cls).opacity(0.11))
            surface.stroke(bubble, palette.residue(cls).opacity(0.9), StrokeStyle(lineWidth: 1.15))
        }
    }

    static let sampleSize = CGSize(width: sampleWidth, height: 14)
}

/// Draw the publication figure: paper, the diagram at 1:1 scale, and a legend
/// of the interaction types and residue classes actually drawn.
func drawFigure(_ scene: DiagramScene, layout: DiagramFigureLayout,
                on surface: some DiagramSurface, palette: DiagramPalette) {
    surface.fill(Path(CGRect(origin: .zero, size: layout.size)), palette.paper)
    for entry in layout.legend {
        DiagramFigureLayout.drawSample(entry.item, at: entry.origin, on: surface, palette: palette)
        surface.text(entry.item.title, font: .legend, color: palette.ink,
                     at: CGPoint(x: entry.origin.x + DiagramFigureLayout.sampleSize.width + 6, y: entry.origin.y),
                     anchor: .leading)
    }
    surface.concatenate(layout.diagramTransform)
    drawScene(scene, on: surface, palette: palette)
}
