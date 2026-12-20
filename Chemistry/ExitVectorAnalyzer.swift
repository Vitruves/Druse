// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Lead Opt 1B: 3D Exit-Vector & Pocket-Guided Optimization

struct ExitVectorSite: Identifiable, Sendable {
    enum ClearanceClass: String, Sendable {
        case open = "Open"
        case tight = "Tight"
        case blocked = "Blocked"
    }

    enum AtomKind: String, Sendable {
        case aromaticCH = "Ar C–H"
        case aliphaticCH = "sp³ C–H"
        case amineNH = "N–H"
    }

    let id: Int // 0-based atom index in SMILESAtomGraph
    let ligandHeavyIndex: Int // corresponding index in 3D heavy-atom array
    let atomLabel: String
    let kind: AtomKind
    let origin: SIMD3<Float>
    let direction: SIMD3<Float>
    let clearanceAngstrom: Float
    let subpocketPolarity: Float // 0 = hydrophobic, 1 = polar
    let nearbyProteinBUPA: String?
    let recommendedGroups: [String] // top FunctionalGroup IDs

    var clearanceClass: ClearanceClass {
        if clearanceAngstrom >= 3.8 { return .open }
        if clearanceAngstrom >= 2.2 { return .tight }
        return .blocked
    }

    var polarityLabel: String {
        if nearbyProteinBUPA != nil { return "Polar (BUPA)" }
        if subpocketPolarity >= 0.45 { return "Polar" }
        if subpocketPolarity <= 0.25 { return "Hydrophobic" }
        return "Mixed"
    }
}

struct ExitVectorGuidance: Sendable {
    let sites: [ExitVectorSite]
    let minClearance: Float
    let targetAtomIndices: Set<Int>

    var siteByGraphAtom: [Int: ExitVectorSite] {
        Dictionary(uniqueKeysWithValues: sites.map { ($0.id, $0) })
    }
}

enum ExitVectorAnalyzer {

    /// Analyze all replaceable exit vectors on the docked reference pose inside the receptor pocket.
    static func analyze(
        graph: SMILESAtomGraph,
        ligandHeavyAtoms: [Atom],
        ligandHeavyPositions: [SIMD3<Float>],
        ligandBonds: [Bond],
        proteinAtoms: [Atom],
        proteinBUPAs: [BUPAFinding] = []
    ) -> [ExitVectorSite] {
        let nGraph = graph.atoms.count
        let nLig = min(ligandHeavyAtoms.count, ligandHeavyPositions.count)
        guard nGraph > 0, nGraph == nLig, !proteinAtoms.isEmpty else { return [] }

        // Map SMILESAtomGraph atom index -> 3D heavy-atom index
        guard let graphTo3D = mapGraphToHeavyAtoms(graph: graph, heavyAtoms: ligandHeavyAtoms, bonds: ligandBonds) else {
            return []
        }

        // Cull protein heavy atoms within 10 Å of ligand bounding box
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for p in ligandHeavyPositions {
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
        }
        let cullMin = lo - SIMD3<Float>(repeating: 10.0)
        let cullMax = hi + SIMD3<Float>(repeating: 10.0)

        var protPos: [SIMD3<Float>] = []
        var protRad: [Float] = []
        var protPolar: [Bool] = []
        protPos.reserveCapacity(512)
        for a in proteinAtoms where a.element != .H {
            let p = a.position
            guard p.x >= cullMin.x && p.x <= cullMax.x &&
                  p.y >= cullMin.y && p.y <= cullMax.y &&
                  p.z >= cullMin.z && p.z <= cullMax.z else { continue }
            if Residue.isWaterName(a.residueName.trimmingCharacters(in: .whitespaces).uppercased()) { continue }
            protPos.append(p)
            protRad.append(a.element.vdwRadius)
            protPolar.append(a.element == .N || a.element == .O || a.formalCharge != 0)
        }

        var sites: [ExitVectorSite] = []
        for gIdx in 0..<nGraph {
            let token = graph.atoms[gIdx]
            let nbrs = graph.neighbors[gIdx]
            let kind: ExitVectorSite.AtomKind?
            if !token.isBracket && token.symbol == "c" && nbrs.count == 2 {
                kind = .aromaticCH
            } else if !token.isBracket && token.symbol == "C" && (1...3).contains(nbrs.count) {
                kind = .aliphaticCH
            } else if !token.isBracket && (token.symbol == "N" || token.symbol == "n") && (1...2).contains(nbrs.count) {
                kind = .amineNH
            } else {
                kind = nil
            }
            guard let siteKind = kind else { continue }

            let i3d = graphTo3D[gIdx]
            let origin = ligandHeavyPositions[i3d]
            let nbrPositions = nbrs.map { ligandHeavyPositions[graphTo3D[$0.atom]] }
            guard let dir = computeOutwardDirection(origin: origin, neighbors: nbrPositions, kind: siteKind) else {
                continue
            }

            let clearance = measureConeClearance(
                origin: origin,
                direction: dir,
                selfAtomIndex: i3d,
                bondedAtomIndices: Set(nbrs.map { graphTo3D[$0.atom] }),
                ligandPositions: ligandHeavyPositions,
                proteinPositions: protPos,
                proteinRadii: protRad
            )

            let polarity = measureSubpocketPolarity(
                origin: origin,
                direction: dir,
                proteinPositions: protPos,
                proteinPolar: protPolar
            )

            let nearbyBUPA = proteinBUPAs
                .filter { $0.side == .protein }
                .compactMap { bupa -> (String, Float)? in
                    let delta = bupa.position - origin
                    let dist = simd_length(delta)
                    guard dist >= 2.0 && dist <= 5.8 else { return nil }
                    let cosAngle = simd_dot(delta / dist, dir)
                    guard cosAngle >= 0.40 else { return nil }
                    return (bupa.label, dist)
                }
                .min(by: { $0.1 < $1.1 })?.0

            let atom = ligandHeavyAtoms[i3d]
            let rawName = atom.name.trimmingCharacters(in: .whitespaces)
            let label = rawName.isEmpty ? "\(atom.element.symbol)\(gIdx + 1)" : "\(rawName)@#\(gIdx + 1)"

            let provisional = ExitVectorSite(
                id: gIdx,
                ligandHeavyIndex: i3d,
                atomLabel: label,
                kind: siteKind,
                origin: origin,
                direction: dir,
                clearanceAngstrom: clearance,
                subpocketPolarity: polarity,
                nearbyProteinBUPA: nearbyBUPA,
                recommendedGroups: []
            )
            let recommended = recommendGroups(for: provisional, limit: 5)
            sites.append(ExitVectorSite(
                id: provisional.id,
                ligandHeavyIndex: provisional.ligandHeavyIndex,
                atomLabel: provisional.atomLabel,
                kind: provisional.kind,
                origin: provisional.origin,
                direction: provisional.direction,
                clearanceAngstrom: provisional.clearanceAngstrom,
                subpocketPolarity: provisional.subpocketPolarity,
                nearbyProteinBUPA: provisional.nearbyProteinBUPA,
                recommendedGroups: recommended
            ))
        }

        return sites.sorted { $0.clearanceAngstrom > $1.clearanceAngstrom }
    }

    /// Score how well a `FunctionalGroup` fits a 3D `ExitVectorSite` (higher = better fit; negative = likely steric clash).
    static func compatibilityScore(group: FunctionalGroup, site: ExitVectorSite) -> Float {
        let estLen = estimatedGroupLength(group)
        let margin = site.clearanceAngstrom - estLen
        if margin < -0.75 { return -10.0 + margin }

        // Size utilization bonus (reward filling available subpocket without clashing)
        var score: Float = margin >= 0 ? min(1.5, 0.4 + estLen * 0.25) : (margin * 2.0)

        let groupPolar = isPolarGroup(group)
        if site.nearbyProteinBUPA != nil {
            score += groupPolar ? 1.8 : -0.4
        } else if site.subpocketPolarity >= 0.45 {
            score += groupPolar ? 0.9 : -0.1
        } else if site.subpocketPolarity <= 0.25 {
            score += groupPolar ? -0.5 : 0.8
        }
        return score
    }

    static func estimatedGroupLength(_ group: FunctionalGroup) -> Float {
        let heavyCount = SMILESAtomGraph(group.attachmentSMILES)?.atoms.count ?? 2
        switch heavyCount {
        case ...1: return 1.85
        case 2:    return 2.75
        case 3:    return 3.30
        case 4...5: return 4.10
        case 6...7: return 5.00
        default:   return 5.80
        }
    }

    private static func isPolarGroup(_ group: FunctionalGroup) -> Bool {
        let s = group.attachmentSMILES
        return s.contains("O") || s.contains("N") || s.contains("n") || s.contains("o")
    }

    private static func recommendGroups(for site: ExitVectorSite, limit: Int) -> [String] {
        guard site.clearanceClass != .blocked else { return [] }
        return FunctionalGroupCatalog.all
            .filter { $0.id != "H" && FunctionalGroupCatalog.defaultAllowIDs.contains($0.id) }
            .map { ($0.id, compatibilityScore(group: $0, site: site)) }
            .filter { $0.1 > 0 }
            .sorted { $0.1 > $1.1 }
            .prefix(limit)
            .map(\.0)
    }

    // MARK: - Geometry helpers

    private static func computeOutwardDirection(
        origin: SIMD3<Float>,
        neighbors: [SIMD3<Float>],
        kind: ExitVectorSite.AtomKind
    ) -> SIMD3<Float>? {
        guard !neighbors.isEmpty else { return nil }
        var avgInward = SIMD3<Float>.zero
        for n in neighbors {
            let v = n - origin
            let len = simd_length(v)
            if len > 1e-4 { avgInward += v / len }
        }
        let inwardLen = simd_length(avgInward)
        guard inwardLen > 1e-4 else { return nil }
        return -avgInward / inwardLen
    }

    private static func measureConeClearance(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        selfAtomIndex: Int,
        bondedAtomIndices: Set<Int>,
        ligandPositions: [SIMD3<Float>],
        proteinPositions: [SIMD3<Float>],
        proteinRadii: [Float]
    ) -> Float {
        // Construct an orthonormal basis around `direction` for 7-ray cone sampling
        let ref: SIMD3<Float> = abs(direction.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
        let u = simd_normalize(simd_cross(direction, ref))
        let v = simd_cross(direction, u)
        let tiltSin: Float = 0.309 // sin(18°)
        let tiltCos: Float = 0.951 // cos(18°)

        var rays: [SIMD3<Float>] = [direction]
        for k in 0..<6 {
            let ang = Float(k) * (Float.pi / 3.0)
            let perp = cos(ang) * u + sin(ang) * v
            rays.append(simd_normalize(tiltCos * direction + tiltSin * perp))
        }

        let maxDist: Float = 7.5
        let step: Float = 0.25
        let nRays = rays.count
        var rayX = [Float](repeating: 0, count: nRays), rayY = [Float](repeating: 0, count: nRays), rayZ = [Float](repeating: 0, count: nRays)
        for i in 0..<nRays { rayX[i] = rays[i].x; rayY[i] = rays[i].y; rayZ[i] = rays[i].z }

        let nProt = proteinPositions.count
        var px = [Float](repeating: 0, count: nProt), py = [Float](repeating: 0, count: nProt), pz = [Float](repeating: 0, count: nProt), pSep2 = [Float](repeating: 0, count: nProt)
        for k in 0..<nProt {
            px[k] = proteinPositions[k].x; py[k] = proteinPositions[k].y; pz[k] = proteinPositions[k].z
            let s = proteinRadii[k] + 1.35
            pSep2[k] = s * s
        }
        var lx: [Float] = [], ly: [Float] = [], lz: [Float] = []
        lx.reserveCapacity(ligandPositions.count); ly.reserveCapacity(ligandPositions.count); lz.reserveCapacity(ligandPositions.count)
        for li in 0..<ligandPositions.count where li != selfAtomIndex && !bondedAtomIndices.contains(li) {
            lx.append(ligandPositions[li].x); ly.append(ligandPositions[li].y); lz.append(ligandPositions[li].z)
        }
        return druse_neon_cone_clearance(
            origin.x, origin.y, origin.z,
            rayX, rayY, rayZ, nRays,
            px, py, pz, pSep2, nProt,
            lx, ly, lz, lx.count,
            1.25, maxDist, step
        )
    }

    private static func measureSubpocketPolarity(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        proteinPositions: [SIMD3<Float>],
        proteinPolar: [Bool]
    ) -> Float {
        var total = 0
        var polar = 0
        for k in 0..<proteinPositions.count {
            let delta = proteinPositions[k] - origin
            let d2 = simd_length_squared(delta)
            guard d2 >= 4.0 && d2 <= 42.25 else { continue } // 2.0 .. 6.5 Å
            let d = sqrt(d2)
            if simd_dot(delta / d, direction) >= 0.40 {
                total += 1
                if proteinPolar[k] { polar += 1 }
            }
        }
        guard total > 0 else { return 0.35 }
        return Float(polar) / Float(total)
    }

    /// Graph isomorphism mapping `SMILESAtomGraph` atom index -> 3D heavy-atom index.
    private static func mapGraphToHeavyAtoms(
        graph: SMILESAtomGraph,
        heavyAtoms: [Atom],
        bonds: [Bond]
    ) -> [Int]? {
        let n = graph.atoms.count
        guard n == heavyAtoms.count else { return nil }

        func atomicNumber(for symbol: String) -> Int {
            switch symbol.lowercased() {
            case "c": return 6
            case "n": return 7
            case "o": return 8
            case "s": return 16
            case "p": return 15
            case "f": return 9
            case "cl": return 17
            case "br": return 35
            case "i": return 53
            case "b": return 5
            case "si": return 14
            default: return 0
            }
        }

        let gNums = graph.atoms.map { atomicNumber(for: $0.symbol) }
        let hNums = heavyAtoms.map { $0.element.rawValue }

        var gAdj = Array(repeating: Set<Int>(), count: n)
        for i in 0..<n {
            for nb in graph.neighbors[i] { gAdj[i].insert(nb.atom) }
        }
        var hAdj = Array(repeating: Set<Int>(), count: n)
        for b in bonds where b.atomIndex1 < n && b.atomIndex2 < n && b.atomIndex1 != b.atomIndex2 {
            hAdj[b.atomIndex1].insert(b.atomIndex2)
            hAdj[b.atomIndex2].insert(b.atomIndex1)
        }

        // Fast identity path
        if (0..<n).allSatisfy({ gNums[$0] == hNums[$0] && gAdj[$0] == hAdj[$0] }) {
            return Array(0..<n)
        }

        // BFS ordering + backtracking
        var order: [Int] = []
        var queued = Array(repeating: false, count: n)
        for root in 0..<n where !queued[root] {
            queued[root] = true
            var head = order.count
            order.append(root)
            while head < order.count {
                for nxt in gAdj[order[head]].sorted() where !queued[nxt] {
                    queued[nxt] = true
                    order.append(nxt)
                }
                head += 1
            }
        }

        var map = Array(repeating: -1, count: n)
        var used = Array(repeating: false, count: n)
        var budget = 150_000

        func assign(_ k: Int) -> Bool {
            if k == n { return true }
            budget -= 1
            if budget < 0 { return false }
            let u = order[k]
            let mappedNbrs = gAdj[u].filter { map[$0] >= 0 }
            let candidates = mappedNbrs.first.map { hAdj[map[$0]] } ?? Set(0..<n)
            for v in candidates.sorted() where !used[v]
                && gNums[u] == hNums[v]
                && gAdj[u].count == hAdj[v].count
                && mappedNbrs.allSatisfy({ hAdj[v].contains(map[$0]) }) {
                map[u] = v
                used[v] = true
                if assign(k + 1) { return true }
                map[u] = -1
                used[v] = false
            }
            return false
        }

        return assign(0) ? map : nil
    }
}
