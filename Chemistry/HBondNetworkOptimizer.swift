// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

/// Phase 4 of protein preparation: hydrogen bond network optimization.
///
/// Identifies moveable hydrogen groups (rotatable OH/SH/NH3+, flippable Asn/Gln/His),
/// enumerates their discrete states, builds a conflict graph of mutually interacting
/// groups, and partitions into independent cliques for scoring (Phase 4.2).
///
/// Algorithm based on: Word et al., J Mol Biol 1999 (Reduce)
enum HBondNetworkOptimizer {

    // MARK: - Public types

    enum MoveableGroupKind: String, Sendable {
        case rotatableOH    // Ser OG-HG, Thr OG1-HG1, Tyr OH-HH
        case rotatableSH    // Cys SG-HG
        case rotatableNH3   // Lys NZ-HZ1/HZ2/HZ3 (3-fold symmetric)
        case flipAmide      // Asn OD1↔ND2, Gln OE1↔NE2
        case flipHis        // His ring: reachable tautomers × 2 flip orientations
        case rotatableWater // Retained pocket HOH/WAT: discrete 3D H1/H2 orientations
    }

    struct ResidueID: Hashable, Sendable {
        let chainID: String
        let residueSeq: Int
        let insertionCode: String
        let residueName: String
    }

    struct GroupState: Sendable {
        let label: String
        let atomPositions: [String: SIMD3<Float>]
        let penalty: Float
        let isFlipped: Bool
    }

    struct MoveableGroup: Sendable {
        let kind: MoveableGroupKind
        let residueID: ResidueID
        let moveableAtomIndices: [Int]
        let allAtomIndices: [Int]
        let states: [GroupState]
    }

    struct ConflictGraph: Sendable {
        let groups: [MoveableGroup]
        let adjacency: [[Int]]
        let cliques: [[Int]]
        let singletons: [Int]
    }

    struct FlipDecision: Sendable {
        let residueID: ResidueID
        let kind: MoveableGroupKind
        let chosenStateIndex: Int
        let chosenLabel: String
        let isFlipped: Bool
        let score: Float
        let originalScore: Float
        let deltaEnergy: Float
    }

    struct NetworkReport: Sendable {
        var moveableGroups: Int = 0
        var rotatableOH: Int = 0
        var rotatableSH: Int = 0
        var rotatableNH3: Int = 0
        var flipAmide: Int = 0
        var flipHis: Int = 0
        var rotatableWater: Int = 0
        var cliques: Int = 0
        var singletons: Int = 0
        var largestCliqueSize: Int = 0
        var flipsAccepted: Int = 0
        var rotationsOptimized: Int = 0
        var totalEnergyImprovement: Float = 0
        var decisions: [FlipDecision] = []
    }

    // MARK: - Acceptor Spatial Hash (Tier 2)

    /// Spatial hash grid indexing all N/O/S acceptor atoms for fast neighborhood queries.
    /// Cell size matches the search radius (~4.0 A) so a 27-cell neighborhood covers it.
    private struct AcceptorSpatialHash {
        let cellSize: Float
        let origin: SIMD3<Float>
        let dims: SIMD3<Int32>
        /// cell index -> [(atomIndex, position)]
        let cells: [[(Int, SIMD3<Float>)]]

        init(atoms: [Atom], cellSize: Float = 4.0) {
            self.cellSize = cellSize
            guard !atoms.isEmpty else {
                self.origin = .zero
                self.dims = .zero
                self.cells = []
                return
            }

            var minPos = atoms[0].position
            var maxPos = atoms[0].position
            for atom in atoms {
                minPos = simd_min(minPos, atom.position)
                maxPos = simd_max(maxPos, atom.position)
            }
            // Pad by one cell to avoid boundary issues
            minPos -= SIMD3<Float>(repeating: cellSize)
            let range = maxPos - minPos + SIMD3<Float>(repeating: cellSize)
            let d = SIMD3<Int32>(
                max(1, Int32(ceilf(range.x / cellSize))),
                max(1, Int32(ceilf(range.y / cellSize))),
                max(1, Int32(ceilf(range.z / cellSize)))
            )

            self.origin = minPos
            self.dims = d
            let totalCells = Int(d.x) * Int(d.y) * Int(d.z)
            var grid = [[(Int, SIMD3<Float>)]](repeating: [], count: totalCells)

            for (index, atom) in atoms.enumerated() {
                // Only index N/O/S acceptor atoms (skip H and C)
                guard atom.element == .N || atom.element == .O || atom.element == .S else { continue }
                let rel = atom.position - minPos
                let cx = min(Int(d.x) - 1, max(0, Int(rel.x / cellSize)))
                let cy = min(Int(d.y) - 1, max(0, Int(rel.y / cellSize)))
                let cz = min(Int(d.z) - 1, max(0, Int(rel.z / cellSize)))
                let ci = cx + Int(d.x) * (cy + Int(d.y) * cz)
                grid[ci].append((index, atom.position))
            }
            self.cells = grid
        }

        /// Returns positions of N/O/S acceptor atoms within `radius` of `center`,
        /// excluding atoms in `excludeIndices`.
        func query(center: SIMD3<Float>, radius: Float, excludeIndices: Set<Int>) -> [SIMD3<Float>] {
            let radiusSq = radius * radius
            let rel = center - origin
            let cellRadius = Int(ceilf(radius / cellSize))
            let cx0 = max(0, Int(rel.x / cellSize) - cellRadius)
            let cy0 = max(0, Int(rel.y / cellSize) - cellRadius)
            let cz0 = max(0, Int(rel.z / cellSize) - cellRadius)
            let cx1 = min(Int(dims.x) - 1, Int(rel.x / cellSize) + cellRadius)
            let cy1 = min(Int(dims.y) - 1, Int(rel.y / cellSize) + cellRadius)
            let cz1 = min(Int(dims.z) - 1, Int(rel.z / cellSize) + cellRadius)

            var result: [SIMD3<Float>] = []
            for cz in cz0...cz1 {
                for cy in cy0...cy1 {
                    for cx in cx0...cx1 {
                        let ci = cx + Int(dims.x) * (cy + Int(dims.y) * cz)
                        for (atomIdx, pos) in cells[ci] {
                            guard !excludeIndices.contains(atomIdx) else { continue }
                            if simd_length_squared(pos - center) < radiusSq {
                                result.append(pos)
                            }
                        }
                    }
                }
            }
            return result
        }
    }

    // MARK: - Entry point

    static func enumerateNetwork(
        atoms: [Atom],
        bonds: [Bond],
        predictions: [Protonation.ResiduePrediction]
    ) -> (graph: ConflictGraph, report: NetworkReport) {
        let adjacencyList = buildBondAdjacency(atoms: atoms, bonds: bonds)
        let residueGroups = groupAtomsByResidue(atoms: atoms)
        let predictionMap = buildPredictionMap(predictions: predictions)

        // Build spatial hash for acceptor lookups (Tier 2 optimization)
        let acceptorHash = AcceptorSpatialHash(atoms: atoms, cellSize: 4.0)

        var groups: [MoveableGroup] = []

        for (residueID, atomIndices) in residueGroups {
            let detected = detectMoveableGroups(
                residueID: residueID,
                atomIndices: atomIndices,
                atoms: atoms,
                adjacency: adjacencyList,
                predictionMap: predictionMap,
                acceptorHash: acceptorHash
            )
            groups.append(contentsOf: detected)
        }

        let graph = buildConflictGraph(groups: groups, atoms: atoms)

        var report = NetworkReport()
        report.moveableGroups = groups.count
        for group in groups {
            switch group.kind {
            case .rotatableOH:  report.rotatableOH += 1
            case .rotatableSH:  report.rotatableSH += 1
            case .rotatableNH3: report.rotatableNH3 += 1
            case .flipAmide:      report.flipAmide += 1
            case .flipHis:        report.flipHis += 1
            case .rotatableWater: report.rotatableWater += 1
            }
        }
        report.cliques = graph.cliques.count
        report.singletons = graph.singletons.count
        report.largestCliqueSize = graph.cliques.map(\.count).max() ?? 0

        return (graph, report)
    }

    // MARK: - Residue grouping

    private static let waterResidueNames: Set<String> = ["HOH", "WAT", "DOD", "H2O"]

    private static func groupAtomsByResidue(
        atoms: [Atom]
    ) -> [(ResidueID, [Int])] {
        var map: [ResidueID: [Int]] = [:]
        var order: [ResidueID] = []
        for (index, atom) in atoms.enumerated() {
            let resUpper = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            let isIncludedHet = resUpper == "ACE" || resUpper == "NME" || waterResidueNames.contains(resUpper)
            guard !atom.isHetAtom || isIncludedHet else { continue }
            let key = ResidueID(
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                insertionCode: atom.insertionCode.trimmingCharacters(in: .whitespaces),
                residueName: resUpper
            )
            if map[key] == nil { order.append(key) }
            map[key, default: []].append(index)
        }
        return order.map { ($0, map[$0]!) }
    }

    private static func buildBondAdjacency(
        atoms: [Atom],
        bonds: [Bond]
    ) -> [[Int]] {
        var adj = [[Int]](repeating: [], count: atoms.count)
        for bond in bonds {
            adj[bond.atomIndex1].append(bond.atomIndex2)
            adj[bond.atomIndex2].append(bond.atomIndex1)
        }
        return adj
    }

    private static func buildPredictionMap(
        predictions: [Protonation.ResiduePrediction]
    ) -> [ResidueID: Protonation.ResiduePrediction] {
        var map: [ResidueID: Protonation.ResiduePrediction] = [:]
        for p in predictions {
            let key = ResidueID(chainID: p.chainID, residueSeq: p.residueSeq,
                                insertionCode: p.insertionCode, residueName: p.residueName)
            map[key] = p
        }
        return map
    }

    // MARK: - Moveable group detection

    private static func detectMoveableGroups(
        residueID: ResidueID,
        atomIndices: [Int],
        atoms: [Atom],
        adjacency: [[Int]],
        predictionMap: [ResidueID: Protonation.ResiduePrediction],
        acceptorHash: AcceptorSpatialHash? = nil
    ) -> [MoveableGroup] {
        let nameToIndex = buildNameMap(atomIndices: atomIndices, atoms: atoms)

        switch residueID.residueName {
        case "SER":
            return makeRotatableOH(
                residueID: residueID, atoms: atoms, adjacency: adjacency,
                nameToIndex: nameToIndex,
                parentName: "OG", hydrogenName: "HG",
                axis1Name: "CB", axis2Name: "OG",
                acceptorHash: acceptorHash
            )
        case "THR":
            return makeRotatableOH(
                residueID: residueID, atoms: atoms, adjacency: adjacency,
                nameToIndex: nameToIndex,
                parentName: "OG1", hydrogenName: "HG1",
                axis1Name: "CB", axis2Name: "OG1",
                acceptorHash: acceptorHash
            )
        case "TYR":
            return makeRotatableOH(
                residueID: residueID, atoms: atoms, adjacency: adjacency,
                nameToIndex: nameToIndex,
                parentName: "OH", hydrogenName: "HH",
                axis1Name: "CZ", axis2Name: "OH",
                acceptorHash: acceptorHash
            )
        case "CYS":
            if let prediction = predictionMap[residueID],
               prediction.state == .protonated {
                return makeRotatableSH(
                    residueID: residueID, atoms: atoms, adjacency: adjacency,
                    nameToIndex: nameToIndex,
                    acceptorHash: acceptorHash
                )
            }
            return []
        case "LYS":
            if let prediction = predictionMap[residueID],
               prediction.state == .protonated {
                return makeRotatableNH3(
                    residueID: residueID, atoms: atoms,
                    nameToIndex: nameToIndex
                )
            }
            return []
        case "ASN":
            return makeFlipAmide(
                residueID: residueID, atoms: atoms,
                nameToIndex: nameToIndex,
                oxygenName: "OD1", nitrogenName: "ND2",
                carbonName: "CG", anchorName: "CB",
                h1Name: "HD21", h2Name: "HD22"
            )
        case "GLN":
            return makeFlipAmide(
                residueID: residueID, atoms: atoms,
                nameToIndex: nameToIndex,
                oxygenName: "OE1", nitrogenName: "NE2",
                carbonName: "CD", anchorName: "CG",
                h1Name: "HE21", h2Name: "HE22"
            )
        case "HIS":
            // A ring flip would break the observed coordination bond.
            guard predictionMap[residueID]?.metalBoundAtoms.isEmpty != false else { return [] }
            return makeFlipHis(
                residueID: residueID, atoms: atoms,
                nameToIndex: nameToIndex,
                predictionMap: predictionMap
            )
        case "HOH", "WAT", "DOD", "H2O":
            return makeRotatableWater(
                residueID: residueID, atoms: atoms,
                atomIndices: atomIndices,
                acceptorHash: acceptorHash
            )
        default:
            return []
        }
    }

    private static func buildNameMap(
        atomIndices: [Int],
        atoms: [Atom]
    ) -> [String: Int] {
        var map: [String: Int] = [:]
        for index in atomIndices {
            let name = atoms[index].name.trimmingCharacters(in: .whitespaces).uppercased()
            map[name] = index
        }
        return map
    }

    // MARK: - Rotatable OH (Ser, Thr, Tyr)

    private static func makeRotatableOH(
        residueID: ResidueID,
        atoms: [Atom],
        adjacency: [[Int]],
        nameToIndex: [String: Int],
        parentName: String,
        hydrogenName: String,
        axis1Name: String,
        axis2Name: String,
        acceptorHash: AcceptorSpatialHash? = nil
    ) -> [MoveableGroup] {
        guard let hIndex = nameToIndex[hydrogenName],
              let parentIndex = nameToIndex[parentName],
              let axis1Index = nameToIndex[axis1Name] else {
            return []
        }
        let axis2Index = nameToIndex[axis2Name] ?? parentIndex

        let axisOrigin = atoms[axis1Index].position
        let axisEnd = atoms[axis2Index].position
        let hPosition = atoms[hIndex].position

        let excludeSet = Set(nameToIndex.values)
        let states = enumerateDonorRotations(
            hydrogenPosition: hPosition,
            axisOrigin: axisOrigin,
            axisEnd: axisEnd,
            hydrogenName: hydrogenName,
            coarseStep: 10,
            nearbyAcceptors: acceptorHash?.query(
                center: atoms[parentIndex].position,
                radius: 3.5,
                excludeIndices: excludeSet
            ) ?? findNearbyAcceptors(
                center: atoms[parentIndex].position,
                radius: 3.5,
                atoms: atoms,
                excludeIndices: excludeSet
            )
        )

        let allIndices = Array(nameToIndex.values)
        return [MoveableGroup(
            kind: .rotatableOH,
            residueID: residueID,
            moveableAtomIndices: [hIndex],
            allAtomIndices: allIndices,
            states: states
        )]
    }

    // MARK: - Rotatable SH (Cys)

    private static func makeRotatableSH(
        residueID: ResidueID,
        atoms: [Atom],
        adjacency: [[Int]],
        nameToIndex: [String: Int],
        acceptorHash: AcceptorSpatialHash? = nil
    ) -> [MoveableGroup] {
        guard let hIndex = nameToIndex["HG"],
              let sgIndex = nameToIndex["SG"],
              let cbIndex = nameToIndex["CB"] else {
            return []
        }

        let excludeSet = Set(nameToIndex.values)
        let states = enumerateDonorRotations(
            hydrogenPosition: atoms[hIndex].position,
            axisOrigin: atoms[cbIndex].position,
            axisEnd: atoms[sgIndex].position,
            hydrogenName: "HG",
            coarseStep: 10,
            nearbyAcceptors: acceptorHash?.query(
                center: atoms[sgIndex].position,
                radius: 3.5,
                excludeIndices: excludeSet
            ) ?? findNearbyAcceptors(
                center: atoms[sgIndex].position,
                radius: 3.5,
                atoms: atoms,
                excludeIndices: excludeSet
            )
        )

        let allIndices = Array(nameToIndex.values)
        return [MoveableGroup(
            kind: .rotatableSH,
            residueID: residueID,
            moveableAtomIndices: [hIndex],
            allAtomIndices: allIndices,
            states: states
        )]
    }

    // MARK: - Rotatable NH3+ (Lys)

    private static func makeRotatableNH3(
        residueID: ResidueID,
        atoms: [Atom],
        nameToIndex: [String: Int]
    ) -> [MoveableGroup] {
        guard let nzIndex = nameToIndex["NZ"],
              let ceIndex = nameToIndex["CE"] else {
            return []
        }

        let hNames = ["HZ1", "HZ2", "HZ3"]
        let hIndices = hNames.compactMap { nameToIndex[$0] }
        guard hIndices.count == 3 else { return [] }

        let axisOrigin = atoms[ceIndex].position
        let axisEnd = atoms[nzIndex].position

        let states = enumerate3FoldRotations(
            hydrogenPositions: hIndices.map { atoms[$0].position },
            hydrogenNames: hNames,
            axisOrigin: axisOrigin,
            axisEnd: axisEnd,
            coarseStep: 30
        )

        let allIndices = Array(nameToIndex.values)
        return [MoveableGroup(
            kind: .rotatableNH3,
            residueID: residueID,
            moveableAtomIndices: hIndices,
            allAtomIndices: allIndices,
            states: states
        )]
    }

    // MARK: - Flip amide (Asn, Gln)

    private static func makeFlipAmide(
        residueID: ResidueID,
        atoms: [Atom],
        nameToIndex: [String: Int],
        oxygenName: String,
        nitrogenName: String,
        carbonName: String,
        anchorName: String,
        h1Name: String,
        h2Name: String
    ) -> [MoveableGroup] {
        guard let oIndex = nameToIndex[oxygenName],
              let nIndex = nameToIndex[nitrogenName],
              let cIndex = nameToIndex[carbonName],
              let anchorIndex = nameToIndex[anchorName] else {
            return []
        }
        let h1Index = nameToIndex[h1Name]
        let h2Index = nameToIndex[h2Name]

        let oPos = atoms[oIndex].position
        let nPos = atoms[nIndex].position

        // Rotation axis: anchor → carbon (the bond we rotate around)
        let axisOrigin = atoms[anchorIndex].position
        let axisEnd = atoms[cIndex].position

        // State 0: original (O at oxygenName, N at nitrogenName)
        var originalPositions: [String: SIMD3<Float>] = [
            oxygenName: oPos,
            nitrogenName: nPos,
        ]
        if let h1 = h1Index { originalPositions[h1Name] = atoms[h1].position }
        if let h2 = h2Index { originalPositions[h2Name] = atoms[h2].position }

        // State 1: flipped — the terminal O/N/H atoms rotated rigidly by 180° about the
        // anchor→carbon (χ) axis, as in Reduce. Each atom keeps its identity: the oxygen
        // lands where the nitrogen was and the amide hydrogens follow their nitrogen.
        let flippedPositions = originalPositions.mapValues { position in
            rotatePoint(position, around: axisOrigin, axis: axisEnd, angle: .pi)
        }

        let state0 = GroupState(
            label: "original",
            atomPositions: originalPositions,
            penalty: 0.0,
            isFlipped: false
        )
        let state1 = GroupState(
            label: "flipped",
            atomPositions: flippedPositions,
            penalty: 0.5,
            isFlipped: true
        )

        var moveableIndices = [oIndex, nIndex]
        if let h1 = h1Index { moveableIndices.append(h1) }
        if let h2 = h2Index { moveableIndices.append(h2) }
        let allIndices = Array(nameToIndex.values)

        return [MoveableGroup(
            kind: .flipAmide,
            residueID: residueID,
            moveableAtomIndices: moveableIndices,
            allAtomIndices: allIndices,
            states: [state0, state1]
        )]
    }

    // MARK: - Flip His (tautomer × ring-flip states)

    private static func makeFlipHis(
        residueID: ResidueID,
        atoms: [Atom],
        nameToIndex: [String: Int],
        predictionMap: [ResidueID: Protonation.ResiduePrediction]
    ) -> [MoveableGroup] {
        // Required ring atoms
        guard let cgIndex = nameToIndex["CG"],
              let nd1Index = nameToIndex["ND1"],
              let cd2Index = nameToIndex["CD2"],
              let ce1Index = nameToIndex["CE1"],
              let ne2Index = nameToIndex["NE2"],
              let cbIndex = nameToIndex["CB"] else {
            return []
        }

        let hd1Index = nameToIndex["HD1"]
        let he2Index = nameToIndex["HE2"]
        let he1Index = nameToIndex["HE1"]
        let hd2Index = nameToIndex["HD2"]

        let cgPos = atoms[cgIndex].position
        let nd1Pos = atoms[nd1Index].position
        let cd2Pos = atoms[cd2Index].position
        let ce1Pos = atoms[ce1Index].position
        let ne2Pos = atoms[ne2Index].position
        let cbPos = atoms[cbIndex].position

        // Rotation axis for flip: CB → CG
        let axisOrigin = cbPos
        let axisEnd = cgPos

        // Ring hydrogens are placed at the CCD ideal bond lengths (N–H 1.01 Å, C–H 1.08 Å),
        // matching the template-built hydrogens used for the unflipped states.
        let nhLength: Float = 1.01
        let chLength: Float = 1.08

        let hd1Pos = hd1Index.map { atoms[$0].position }
            ?? placeRingHydrogen(on: nd1Pos, ring: [cgPos, ce1Pos], distance: nhLength)
        let he2Pos = he2Index.map { atoms[$0].position }
            ?? placeRingHydrogen(on: ne2Pos, ring: [cd2Pos, ce1Pos], distance: nhLength)

        // Only tautomers reachable from the protons present are offered: the charge state
        // (HIP vs neutral) was fixed by protonation and hydrogens are never created here.
        // A neutral histidine may move its single proton between ND1 and NE2.
        let tautomers: [(label: String, hd1: Bool, he2: Bool)]
        switch (hd1Index != nil, he2Index != nil) {
        case (true, true):
            tautomers = [("doubly-protonated", true, true)]
        case (true, false):
            tautomers = [("δ-tautomer", true, false), ("ε-tautomer", false, true)]
        case (false, true):
            tautomers = [("ε-tautomer", false, true), ("δ-tautomer", true, false)]
        case (false, false):
            tautomers = [("ring", false, false)]
        }

        // --- Flipped ring: 180° rotation around CB–CG, so ND1 moves to where CD2 was
        // and CE1 to where NE2 was (and vice versa); atom identities are kept.
        let flippedRing: [String: SIMD3<Float>] = [
            "ND1": rotatePoint(nd1Pos, around: axisOrigin, axis: axisEnd, angle: .pi),
            "CD2": rotatePoint(cd2Pos, around: axisOrigin, axis: axisEnd, angle: .pi),
            "CE1": rotatePoint(ce1Pos, around: axisOrigin, axis: axisEnd, angle: .pi),
            "NE2": rotatePoint(ne2Pos, around: axisOrigin, axis: axisEnd, angle: .pi),
        ]
        let fND1 = flippedRing["ND1"]!
        let fCD2 = flippedRing["CD2"]!
        let fCE1 = flippedRing["CE1"]!
        let fNE2 = flippedRing["NE2"]!

        let hd1PosFlipped = placeRingHydrogen(on: fND1, ring: [fCE1, cgPos], distance: nhLength)
        let he2PosFlipped = placeRingHydrogen(on: fNE2, ring: [fCD2, fCE1], distance: nhLength)
        let he1PosFlipped: SIMD3<Float>? = he1Index != nil
            ? placeRingHydrogen(on: fCE1, ring: [fND1, fNE2], distance: chLength)
            : nil
        let hd2PosFlipped: SIMD3<Float>? = hd2Index != nil
            ? placeRingHydrogen(on: fCD2, ring: [fNE2, cgPos], distance: chLength)
            : nil

        var states: [GroupState] = []

        // Unflipped states first (state 0 is the input tautomer and orientation).
        // Neutral HID (δ-tautomer) carries a small 0.4 kcal/mol intrinsic penalty relative
        // to HIE (ε-tautomer), reflecting the ~4:1 solution preference for HIE.
        let unflippedRing: [String: SIMD3<Float>] = [
            "ND1": nd1Pos, "CD2": cd2Pos, "CE1": ce1Pos, "NE2": ne2Pos,
        ]
        for tautomer in tautomers {
            var positions = unflippedRing
            if tautomer.hd1 { positions["HD1"] = hd1Pos }
            if tautomer.he2 { positions["HE2"] = he2Pos }
            if let hi = he1Index { positions["HE1"] = atoms[hi].position }
            if let hi = hd2Index { positions["HD2"] = atoms[hi].position }
            let tautomerPenalty: Float = (tautomer.hd1 && !tautomer.he2) ? 0.4 : 0.0
            states.append(GroupState(
                label: tautomer.label,
                atomPositions: positions,
                penalty: tautomerPenalty,
                isFlipped: false
            ))
        }

        for tautomer in tautomers {
            var positions = flippedRing
            if tautomer.hd1 { positions["HD1"] = hd1PosFlipped }
            if tautomer.he2 { positions["HE2"] = he2PosFlipped }
            if let p = he1PosFlipped { positions["HE1"] = p }
            if let p = hd2PosFlipped { positions["HD2"] = p }
            let tautomerPenalty: Float = (tautomer.hd1 && !tautomer.he2) ? 0.4 : 0.0
            states.append(GroupState(
                label: "flipped \(tautomer.label)",
                atomPositions: positions,
                penalty: 0.5 + tautomerPenalty,
                isFlipped: true
            ))
        }

        var moveableIndices = [nd1Index, cd2Index, ce1Index, ne2Index]
        if let i = hd1Index { moveableIndices.append(i) }
        if let i = he2Index { moveableIndices.append(i) }
        if let i = he1Index { moveableIndices.append(i) }
        if let i = hd2Index { moveableIndices.append(i) }
        let allIndices = Array(nameToIndex.values)

        return [MoveableGroup(
            kind: .flipHis,
            residueID: residueID,
            moveableAtomIndices: moveableIndices,
            allAtomIndices: allIndices,
            states: states
        )]
    }

    // MARK: - Rotatable Water (retained pocket HOH / WAT)

    /// Enumerates discrete 3D orientation states for a retained water molecule (O fixed,
    /// H1 & H2 rotated at ideal geometry: r(O-H) = 0.9572 Å, ∠H-O-H = 104.52°).
    /// Prioritizes orientations pointing H1/H2 toward pairs of nearby polar acceptors,
    /// augmented with a compact octahedral/tetrahedral basis so isolated or singly-bridged
    /// waters always find clash-free H-bond orientations.
    private static func makeRotatableWater(
        residueID: ResidueID,
        atoms: [Atom],
        atomIndices: [Int],
        acceptorHash: AcceptorSpatialHash?
    ) -> [MoveableGroup] {
        guard let oIdx = atomIndices.first(where: { atoms[$0].element == .O }) else { return [] }
        let hIndices = atomIndices.filter { atoms[$0].element == .H }
        guard hIndices.count == 2 else { return [] }

        let h1Idx = hIndices[0]
        let h2Idx = hIndices[1]
        let h1Name = atoms[h1Idx].name.trimmingCharacters(in: .whitespaces).uppercased()
        let h2Name = atoms[h2Idx].name.trimmingCharacters(in: .whitespaces).uppercased()
        let oPos = atoms[oIdx].position

        let ohLen: Float = 0.9572
        let hohAngle: Float = 104.52 * .pi / 180.0
        let cosAngle = cos(hohAngle)
        let sinAngle = sin(hohAngle)

        func waterPositions(dir1 rawD1: SIMD3<Float>, hint rawHint: SIMD3<Float>) -> (SIMD3<Float>, SIMD3<Float>) {
            let d1 = normalized(rawD1)
            var perp = rawHint - simd_dot(rawHint, d1) * d1
            if simd_length(perp) < 1e-4 {
                let basis = abs(d1.x) < 0.9 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
                perp = simd_cross(d1, basis)
            }
            let u = normalized(perp)
            let d2 = normalized(d1 * cosAngle + u * sinAngle)
            return (oPos + d1 * ohLen, oPos + d2 * ohLen)
        }

        var states: [GroupState] = []
        // State 0: original orientation
        states.append(GroupState(
            label: "original",
            atomPositions: [h1Name: atoms[h1Idx].position, h2Name: atoms[h2Idx].position],
            penalty: 0.0,
            isFlipped: false
        ))

        let excludeSet = Set(atomIndices)
        let nearby = acceptorHash?.query(center: oPos, radius: 3.5, excludeIndices: excludeSet)
            ?? findNearbyAcceptors(center: oPos, radius: 3.5, atoms: atoms, excludeIndices: excludeSet)

        let dirsToAcceptors = nearby.prefix(6).map { normalized($0 - oPos) }

        // Acceptor-directed pair states: H1 aimed at acceptor i, H2 in plane toward acceptor j
        if dirsToAcceptors.count >= 2 {
            for i in 0..<dirsToAcceptors.count {
                for j in 0..<dirsToAcceptors.count where j != i {
                    let (p1, p2) = waterPositions(dir1: dirsToAcceptors[i], hint: dirsToAcceptors[j])
                    states.append(GroupState(
                        label: "hb_\(i)_\(j)",
                        atomPositions: [h1Name: p1, h2Name: p2],
                        penalty: 0.0,
                        isFlipped: false
                    ))
                    if states.count >= 16 { break }
                }
                if states.count >= 16 { break }
            }
        } else if let firstDir = dirsToAcceptors.first {
            // Single nearby acceptor: aim H1 at acceptor and sample 4 rotations of H2 around O-H1
            let baseHint = abs(firstDir.x) < 0.9 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
            let (p1Base, p2Base) = waterPositions(dir1: firstDir, hint: baseHint)
            for k in 0..<4 {
                let angle = Float(k) * (.pi * 0.5)
                let p2 = rotatePoint(p2Base, around: oPos, axis: p1Base, angle: angle)
                states.append(GroupState(
                    label: "hb_rot_\(k * 90)",
                    atomPositions: [h1Name: p1Base, h2Name: p2],
                    penalty: 0.0,
                    isFlipped: false
                ))
            }
        }

        // Compact 12-orientation octahedral fallback basis (covers 6 axis directions × 2 perpendicular planes)
        if states.count < 12 {
            let axes: [SIMD3<Float>] = [
                SIMD3(1, 0, 0), SIMD3(-1, 0, 0),
                SIMD3(0, 1, 0), SIMD3(0, -1, 0),
                SIMD3(0, 0, 1), SIMD3(0, 0, -1),
            ]
            for (ai, axis) in axes.enumerated() {
                let perpA = abs(axis.x) < 0.5 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
                let perpB = simd_cross(axis, perpA)
                for (pi, hint) in [perpA, perpB].enumerated() {
                    let (p1, p2) = waterPositions(dir1: axis, hint: hint)
                    states.append(GroupState(
                        label: "oct_\(ai)_\(pi)",
                        atomPositions: [h1Name: p1, h2Name: p2],
                        penalty: 0.0,
                        isFlipped: false
                    ))
                }
            }
        }

        return [MoveableGroup(
            kind: .rotatableWater,
            residueID: residueID,
            moveableAtomIndices: [h1Idx, h2Idx],
            allAtomIndices: atomIndices,
            states: states
        )]
    }

    // MARK: - Rotation enumeration (donor OH/SH)

    /// Enumerates discrete rotational states for a single rotatable hydrogen.
    /// Follows the Reduce RotDonor strategy: sample angles toward nearby acceptors
    /// plus one least-clash angle, merge duplicates within half the coarse step.
    private static func enumerateDonorRotations(
        hydrogenPosition: SIMD3<Float>,
        axisOrigin: SIMD3<Float>,
        axisEnd: SIMD3<Float>,
        hydrogenName: String,
        coarseStep: Int,
        nearbyAcceptors: [SIMD3<Float>]
    ) -> [GroupState] {
        let axis = normalized(axisEnd - axisOrigin)
        let bondVector = hydrogenPosition - axisEnd
        let bondLength = simd_length(bondVector)

        // Project bond vector onto plane perpendicular to axis to get reference angle
        let projected = bondVector - simd_dot(bondVector, axis) * axis
        let projLength = simd_length(projected)
        guard projLength > 1e-6, bondLength > 1e-6 else {
            // H is on the axis — can't rotate meaningfully
            return [GroupState(
                label: "fixed",
                atomPositions: [hydrogenName: hydrogenPosition],
                penalty: 0.0,
                isFlipped: false
            )]
        }

        let stepRad = Float(coarseStep) * .pi / 180.0
        let totalSteps = Int(360.0 / Float(coarseStep))

        // Collect candidate angles — always keep angle 0.0 (input orientation) as state 0
        // so originalScore / deltaEnergy / rotationsOptimized use the true unrotated baseline.
        var candidateAngles: [Float] = [0.0]

        // For each nearby acceptor, compute the dihedral angle that points H toward it
        var hasAcceptorTarget = false
        for acceptorPos in nearbyAcceptors {
            let toAcceptor = acceptorPos - axisEnd
            let projAcceptor = toAcceptor - simd_dot(toAcceptor, axis) * axis
            guard simd_length(projAcceptor) > 1e-6 else { continue }

            let cosAngle = simd_dot(
                simd_normalize(projected),
                simd_normalize(projAcceptor)
            )
            let crossVal = simd_dot(
                simd_cross(simd_normalize(projected), simd_normalize(projAcceptor)),
                axis
            )
            let angle = atan2(crossVal, cosAngle)
            candidateAngles.append(angle)
            hasAcceptorTarget = true
        }

        // If no acceptors found, sample uniformly
        if !hasAcceptorTarget {
            for step in 1..<totalSteps {
                candidateAngles.append(Float(step) * stepRad)
            }
        } else {
            // Also add one "least-clash" angle: midpoint between acceptor-directed angles
            // (simple heuristic: scan all coarse angles and pick one farthest from any acceptor angle)
            var bestFarAngle: Float = 0
            var bestMinDist: Float = -1
            for step in 0..<totalSteps {
                let testAngle = Float(step) * stepRad
                let minDist = candidateAngles.dropFirst().map { abs(angleDifference(testAngle, $0)) }.min() ?? .pi
                if minDist > bestMinDist {
                    bestMinDist = minDist
                    bestFarAngle = testAngle
                }
            }
            candidateAngles.append(bestFarAngle)
        }

        // Deduplicate within half the coarse step
        let mergeThreshold = stepRad * 0.5
        var uniqueAngles: [Float] = []
        for angle in candidateAngles {
            let normalized = normalizeAngle(angle)
            let isDuplicate = uniqueAngles.contains { existing in
                abs(angleDifference(normalized, existing)) < mergeThreshold
            }
            if !isDuplicate {
                uniqueAngles.append(normalized)
            }
        }

        // Build states
        var states: [GroupState] = []
        for (index, angle) in uniqueAngles.enumerated() {
            let rotatedH = rotatePoint(
                hydrogenPosition,
                around: axisOrigin,
                axis: axisEnd,
                angle: angle
            )
            states.append(GroupState(
                label: index == 0 ? "original" : "rot \(Int(angle * 180.0 / .pi))°",
                atomPositions: [hydrogenName: rotatedH],
                penalty: index == 0 ? 0.0 : 0.0,
                isFlipped: false
            ))
        }

        // Ensure at least the original orientation
        if states.isEmpty {
            states.append(GroupState(
                label: "original",
                atomPositions: [hydrogenName: hydrogenPosition],
                penalty: 0.0,
                isFlipped: false
            ))
        }

        return states
    }

    // MARK: - 3-fold rotation enumeration (NH3+, methyl)

    private static func enumerate3FoldRotations(
        hydrogenPositions: [SIMD3<Float>],
        hydrogenNames: [String],
        axisOrigin: SIMD3<Float>,
        axisEnd: SIMD3<Float>,
        coarseStep: Int
    ) -> [GroupState] {
        // 3-fold symmetry: only need to scan 120° / coarseStep orientations
        let scanRange: Float = 120.0
        let stepDeg = Float(coarseStep)
        let numSteps = max(1, Int(scanRange / stepDeg))

        var states: [GroupState] = []
        for step in 0..<numSteps {
            let angleDeg = Float(step) * stepDeg
            let angleRad = angleDeg * .pi / 180.0

            var positions: [String: SIMD3<Float>] = [:]
            for (i, name) in hydrogenNames.enumerated() {
                positions[name] = rotatePoint(
                    hydrogenPositions[i],
                    around: axisOrigin,
                    axis: axisEnd,
                    angle: angleRad
                )
            }

            states.append(GroupState(
                label: step == 0 ? "original" : "rot \(Int(angleDeg))°",
                atomPositions: positions,
                penalty: 0.0,
                isFlipped: false
            ))
        }

        return states
    }

    // MARK: - Conflict graph construction

    /// Two groups conflict if any of their moveable atoms can come within VDW contact
    /// distance across any combination of states.
    private static let interactionCutoff: Float = 4.0

    static func buildConflictGraph(
        groups: [MoveableGroup],
        atoms: [Atom]
    ) -> ConflictGraph {
        let n = groups.count
        var adjacency = [[Int]](repeating: [], count: n)

        // Collect all possible positions for each group's moveable atoms across all states
        var groupBounds: [(center: SIMD3<Float>, radius: Float)] = []
        for group in groups {
            var allPositions: [SIMD3<Float>] = []
            for state in group.states {
                allPositions.append(contentsOf: state.atomPositions.values)
            }
            // Also include current positions of moveable atoms
            for idx in group.moveableAtomIndices {
                allPositions.append(atoms[idx].position)
            }
            let center = allPositions.reduce(.zero, +) / Float(max(1, allPositions.count))
            let radius = allPositions.map { simd_length($0 - center) }.max() ?? 0
            groupBounds.append((center, radius))
        }

        for i in 0..<n {
            for j in (i + 1)..<n {
                // Quick bounding sphere check
                let dist = simd_length(groupBounds[i].center - groupBounds[j].center)
                let maxReach = groupBounds[i].radius + groupBounds[j].radius + interactionCutoff
                guard dist < maxReach else { continue }

                // Detailed check: any atom pair across any state combination within cutoff?
                if groupsInteract(groups[i], groups[j], atoms: atoms) {
                    adjacency[i].append(j)
                    adjacency[j].append(i)
                }
            }
        }

        // Find connected components (cliques)
        let (cliques, singletons) = findConnectedComponents(adjacency: adjacency, count: n)

        return ConflictGraph(
            groups: groups,
            adjacency: adjacency,
            cliques: cliques,
            singletons: singletons
        )
    }

    private static func groupsInteract(
        _ a: MoveableGroup,
        _ b: MoveableGroup,
        atoms: [Atom]
    ) -> Bool {
        // Check if any moveable atom from group A in any state is within
        // interaction distance of any moveable atom from group B in any state.
        // Also check against fixed (non-moveable) atoms of the other group.

        let aPositions = allPositionsForGroup(a, atoms: atoms)
        let bPositions = allPositionsForGroup(b, atoms: atoms)

        for posA in aPositions {
            for posB in bPositions {
                if simd_length(posA - posB) < interactionCutoff {
                    return true
                }
            }
        }
        return false
    }

    private static func allPositionsForGroup(
        _ group: MoveableGroup,
        atoms: [Atom]
    ) -> [SIMD3<Float>] {
        var positions: [SIMD3<Float>] = []
        // All state positions for moveable atoms
        for state in group.states {
            positions.append(contentsOf: state.atomPositions.values)
        }
        // Current positions of all residue atoms (for context)
        for idx in group.allAtomIndices {
            positions.append(atoms[idx].position)
        }
        return positions
    }

    // MARK: - Connected components

    private static func findConnectedComponents(
        adjacency: [[Int]],
        count: Int
    ) -> (cliques: [[Int]], singletons: [Int]) {
        var visited = [Bool](repeating: false, count: count)
        var cliques: [[Int]] = []
        var singletons: [Int] = []

        for i in 0..<count {
            guard !visited[i] else { continue }

            if adjacency[i].isEmpty {
                singletons.append(i)
                visited[i] = true
                continue
            }

            // BFS to find connected component
            var component: [Int] = []
            var queue: [Int] = [i]
            visited[i] = true

            while !queue.isEmpty {
                let node = queue.removeFirst()
                component.append(node)
                for neighbor in adjacency[node] where !visited[neighbor] {
                    visited[neighbor] = true
                    queue.append(neighbor)
                }
            }

            cliques.append(component)
        }

        return (cliques, singletons)
    }

    // MARK: - Geometry helpers

    private static func normalized(_ v: SIMD3<Float>) -> SIMD3<Float> {
        let len = simd_length(v)
        guard len > 1e-8 else { return SIMD3<Float>(1, 0, 0) }
        return v / len
    }

    /// Rotates a point around an axis defined by two points (origin, end) by the given angle.
    static func rotatePoint(
        _ point: SIMD3<Float>,
        around axisOrigin: SIMD3<Float>,
        axis axisEnd: SIMD3<Float>,
        angle: Float
    ) -> SIMD3<Float> {
        let axis = normalized(axisEnd - axisOrigin)
        let p = point - axisOrigin

        let cosA = cos(angle)
        let sinA = sin(angle)

        // Rodrigues' rotation formula
        let rotated = p * cosA + simd_cross(axis, p) * sinA + axis * simd_dot(axis, p) * (1 - cosA)
        return rotated + axisOrigin
    }

    /// Places a hydrogen on a ring nitrogen, pointing away from the two bonded ring atoms.
    private static func placeRingHydrogen(
        on nitrogenPos: SIMD3<Float>,
        ring neighborPositions: [SIMD3<Float>],
        distance: Float
    ) -> SIMD3<Float> {
        let avgNeighbor = neighborPositions.reduce(.zero, +) / Float(neighborPositions.count)
        let direction = normalized(nitrogenPos - avgNeighbor)
        return nitrogenPos + direction * distance
    }

    /// Finds nearby N/O acceptor atoms within radius, excluding atoms in the same residue.
    private static func findNearbyAcceptors(
        center: SIMD3<Float>,
        radius: Float,
        atoms: [Atom],
        excludeIndices: Set<Int>
    ) -> [SIMD3<Float>] {
        let radiusSq = radius * radius
        var acceptors: [SIMD3<Float>] = []
        for (index, atom) in atoms.enumerated() {
            guard !excludeIndices.contains(index) else { continue }
            guard atom.element == .N || atom.element == .O || atom.element == .S else { continue }
            guard atom.element != .H else { continue }
            let distSq = simd_length_squared(atom.position - center)
            if distSq < radiusSq {
                acceptors.append(atom.position)
            }
        }
        return acceptors
    }

    private static func normalizeAngle(_ angle: Float) -> Float {
        var a = angle
        while a < 0 { a += 2 * .pi }
        while a >= 2 * .pi { a -= 2 * .pi }
        return a
    }

    private static func angleDifference(_ a: Float, _ b: Float) -> Float {
        var diff = a - b
        while diff > .pi { diff -= 2 * .pi }
        while diff < -.pi { diff += 2 * .pi }
        return diff
    }

    // MARK: - Phase 4.2 & 4.3: Scoring, Optimization, and Finalization

    /// Full Phase 4 pipeline: enumerate → score → optimize → apply.
    /// Returns modified atoms/bonds with optimized H-bond network, and the protonation
    /// predictions updated for any neutral His whose tautomer (HID ↔ HIE) was switched.
    static func optimizeNetwork(
        atoms: [Atom],
        bonds: [Bond],
        predictions: [Protonation.ResiduePrediction],
        device: MTLDevice? = nil
    ) -> (atoms: [Atom], bonds: [Bond], report: NetworkReport, predictions: [Protonation.ResiduePrediction]) {
        let logSync = { (msg: String) in
            _ = Task { @MainActor in ActivityLog.shared.debug(msg, category: .prep) }
        }

        // Phase 4.1: Enumerate
        let enumStart = CFAbsoluteTimeGetCurrent()
        let enumResult = enumerateNetwork(
            atoms: atoms, bonds: bonds, predictions: predictions
        )
        let graph = enumResult.graph
        var report = enumResult.report
        let enumTime = CFAbsoluteTimeGetCurrent() - enumStart
        logSync("[Phase4.1] Enumeration: \(graph.groups.count) groups, \(graph.cliques.count) cliques in \(String(format: "%.1f", enumTime * 1000))ms")

        guard !graph.groups.isEmpty else {
            return (atoms, bonds, report, predictions)
        }

        // Phase 4.2: Score and optimize
        let scoreStart = CFAbsoluteTimeGetCurrent()
        let resolvedDevice = device ?? MTLCreateSystemDefaultDevice()
        let optimalStates: [Int]

        let totalStates = graph.groups.reduce(0) { $0 + $1.states.count }
        if let gpu = resolvedDevice {
            logSync("[Phase4.2] Batched GPU scoring: \(graph.groups.count) groups, \(totalStates) total states")
            optimalStates = optimizeWithGPU(
                graph: graph, atoms: atoms, bonds: bonds, device: gpu, report: &report
            )
        } else {
            logSync("[Phase4.2] CPU scoring fallback: \(graph.groups.count) groups, \(totalStates) total states")
            optimalStates = optimizeOnCPU(
                graph: graph, atoms: atoms, bonds: bonds, report: &report
            )
        }
        let scoreTime = CFAbsoluteTimeGetCurrent() - scoreStart
        logSync("[Phase4.2] Scoring+optimization done in \(String(format: "%.1f", scoreTime * 1000))ms")

        // Phase 4.3: Apply optimal states
        let applyStart = CFAbsoluteTimeGetCurrent()
        let result = applyOptimalStates(
            optimalStates: optimalStates,
            graph: graph,
            atoms: atoms,
            bonds: bonds,
            report: &report
        )
        let applyTime = CFAbsoluteTimeGetCurrent() - applyStart
        logSync("[Phase4.3] Applied optimal states in \(String(format: "%.1f", applyTime * 1000))ms — \(report.flipsAccepted) flips, \(report.rotationsOptimized) rotations")

        let updatedPredictions = predictions.map { prediction in
            let id = ResidueID(chainID: prediction.chainID, residueSeq: prediction.residueSeq,
                               insertionCode: prediction.insertionCode, residueName: prediction.residueName)
            guard let newState = result.histidineTautomers[id] else { return prediction }
            return prediction.withNeutralHistidineTautomer(newState)
        }

        return (result.atoms, result.bonds, report, updatedPredictions)
    }

    // MARK: - Cached GPU State

    private final class GPUContext: @unchecked Sendable {
        let queue: MTLCommandQueue
        let pipeline: MTLComputePipelineState
        let scratchLock = NSLock()
        var candidateBuf: MTLBuffer?
        var envBuf: MTLBuffer?
        var scoreBuf: MTLBuffer?
        var cellStartBuf: MTLBuffer?
        var cellCountBuf: MTLBuffer?

        init(queue: MTLCommandQueue, pipeline: MTLComputePipelineState) {
            self.queue = queue
            self.pipeline = pipeline
        }

        func ensureBuffer(_ slot: inout MTLBuffer?, device: MTLDevice, minBytes: Int) -> MTLBuffer? {
            let needed = max(minBytes, 64)
            if let existing = slot, existing.length >= needed { return existing }
            let grown = max(needed, (slot?.length ?? 0) * 2)
            let buf = device.makeBuffer(length: grown, options: .storageModeShared)
            slot = buf
            return buf
        }
    }

    private static let gpuCacheLock = NSLock()
    private nonisolated(unsafe) static var gpuContextCache: [UInt64: GPUContext] = [:]

    private static func gpuContext(for device: MTLDevice) -> GPUContext? {
        let key = device.registryID
        gpuCacheLock.lock()
        defer { gpuCacheLock.unlock() }
        if let cached = gpuContextCache[key] {
            return cached
        }
        guard let commandQueue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let function = library.makeFunction(name: "scoreHBondCandidates"),
              let pipeline = try? device.makeComputePipelineState(function: function) else {
            return nil
        }
        let ctx = GPUContext(queue: commandQueue, pipeline: pipeline)
        gpuContextCache[key] = ctx
        return ctx
    }

    // MARK: - Element & Donor/Acceptor Classification

    /// Infers element from PDB atom name when an atom index is not directly mapped
    /// (e.g. a transferred His proton or ring atom). Properly classifies C/N/O/S/H.
    private static func inferElement(fromAtomName rawName: String) -> Element {
        let name = rawName.trimmingCharacters(in: .whitespaces).uppercased()
        if name.hasPrefix("H") || (name.first?.isNumber == true && name.dropFirst().hasPrefix("H")) {
            return .H
        }
        if name.hasPrefix("C") { return .C }
        if name.hasPrefix("N") { return .N }
        if name.hasPrefix("O") { return .O }
        if name.hasPrefix("S") { return .S }
        return .C
    }

    /// True if a hydrogen candidate in a moveable group is polar (bonded to N, O, or S).
    /// Nonpolar C-H hydrogens (such as His HE1 and HD2) return false.
    private static func isPolarCandidateHydrogen(atomName: String, groupKind: MoveableGroupKind) -> Bool {
        if groupKind == .flipHis {
            // Only ND1-HD1 and NE2-HE2 are polar; CE1-HE1 and CD2-HD2 are C-H
            return atomName == "HD1" || atomName == "HE2"
        }
        return true
    }

    /// Computes exact H-bond donor/acceptor flags for a candidate atom in a moveable group state.
    private static func candidateFlags(
        element: Element,
        atomName: String,
        group: MoveableGroup,
        state: GroupState,
        formalCharge: Int32
    ) -> UInt32 {
        var flags: UInt32 = 0
        switch element {
        case .H:
            flags |= UInt32(HBNET_FLAG_HYDROGEN)
            if isPolarCandidateHydrogen(atomName: atomName, groupKind: group.kind) {
                flags |= UInt32(HBNET_FLAG_DONOR)
            }
        case .N:
            switch group.kind {
            case .flipHis:
                // Only the unprotonated imidazole N has an available lone pair.
                if atomName == "ND1" {
                    if state.atomPositions["HD1"] == nil {
                        flags |= UInt32(HBNET_FLAG_ACCEPTOR)
                    } else {
                        flags |= UInt32(HBNET_FLAG_DONOR)
                    }
                } else if atomName == "NE2" {
                    if state.atomPositions["HE2"] == nil {
                        flags |= UInt32(HBNET_FLAG_ACCEPTOR)
                    } else {
                        flags |= UInt32(HBNET_FLAG_DONOR)
                    }
                }
            case .flipAmide:
                // Amide NH2 (Asn ND2, Gln NE2) has a conjugated planar lone pair — donor only.
                flags |= UInt32(HBNET_FLAG_DONOR)
            case .rotatableNH3:
                // Protonated Lys NZ has no lone pair; neutral NH2 has one.
                flags |= UInt32(HBNET_FLAG_DONOR)
                if formalCharge == 0 {
                    flags |= UInt32(HBNET_FLAG_ACCEPTOR)
                }
            default:
                if formalCharge <= 0 {
                    flags |= UInt32(HBNET_FLAG_ACCEPTOR)
                }
            }
        case .O:
            flags |= UInt32(HBNET_FLAG_ACCEPTOR)
        case .S:
            flags |= UInt32(HBNET_FLAG_ACCEPTOR)
        default:
            break
        }
        if formalCharge != 0 {
            flags |= UInt32(HBNET_FLAG_CHARGED)
        }
        return flags
    }

    /// Builds `HBondCandidateAtom` array for a single `(group, state)`.
    private static func buildCandidates(
        for group: MoveableGroup,
        state: GroupState,
        atoms: [Atom],
        residueId: Int32 = -1
    ) -> [HBondCandidateAtom] {
        var candidates: [HBondCandidateAtom] = []
        candidates.reserveCapacity(state.atomPositions.count)
        for (atomName, position) in state.atomPositions {
            let atomIndex = group.moveableAtomIndices.first { idx in
                atoms[idx].name.trimmingCharacters(in: .whitespaces).uppercased() == atomName
            }
            let element: Element
            let formalCharge: Int32
            if let idx = atomIndex {
                element = atoms[idx].element
                formalCharge = Int32(atoms[idx].formalCharge)
            } else {
                element = inferElement(fromAtomName: atomName)
                formalCharge = 0
            }

            let flags = candidateFlags(
                element: element,
                atomName: atomName,
                group: group,
                state: state,
                formalCharge: formalCharge
            )

            candidates.append(HBondCandidateAtom(
                position: position,
                vdwRadius: element.vdwRadius,
                flags: flags,
                formalCharge: formalCharge,
                residueId: residueId,
                _pad1: 0
            ))
        }
        return candidates
    }

    // MARK: - GPU Scoring (Batched Spatial Grid)

    /// Batched GPU scoring: pre-computes ALL candidates from ALL groups/states into a
    /// single flat array, packs non-moveable environment atoms into a uniform 3D spatial
    /// cell grid (cellSize >= maxSumRadii + 1.0 Å), tags same-residue atoms with a dense
    /// residueId (eliminating the O(N_cand × N_env) exclude bitmask), dispatches ONE Metal
    /// kernel that visits only 3×3×3 neighbor cells per candidate, then partitions scores back.
    private static func optimizeWithGPU(
        graph: ConflictGraph,
        atoms: [Atom],
        bonds: [Bond],
        device: MTLDevice,
        report: inout NetworkReport
    ) -> [Int] {
        guard let ctx = gpuContext(for: device) else {
            return optimizeOnCPU(graph: graph, atoms: atoms, bonds: bonds, report: &report)
        }

        let adjacency = buildBondAdjacency(atoms: atoms, bonds: bonds)

        // Mark moveable atoms with a flat boolean array (O(1) lookup, no hashing).
        var isMoveable = [Bool](repeating: false, count: atoms.count)
        for group in graph.groups {
            for idx in group.moveableAtomIndices where idx < atoms.count {
                isMoveable[idx] = true
            }
        }

        // Assign dense residueId per moveable group's ResidueID and tag every same-residue
        // atom in group.allAtomIndices (exact match to findSameResidueEnvIndices).
        struct GroupResidueKey: Hashable {
            let chainID: String
            let residueSeq: Int
            let insertionCode: String
        }
        var resKeyToId: [GroupResidueKey: Int32] = [:]
        resKeyToId.reserveCapacity(graph.groups.count)
        var groupResidueIds = [Int32](repeating: -1, count: graph.groups.count)
        var atomResidueTag = [Int32](repeating: -1, count: atoms.count)

        for (gi, group) in graph.groups.enumerated() {
            let key = GroupResidueKey(
                chainID: group.residueID.chainID,
                residueSeq: group.residueID.residueSeq,
                insertionCode: group.residueID.insertionCode
            )
            let rid: Int32
            if let existing = resKeyToId[key] {
                rid = existing
            } else {
                rid = Int32(resKeyToId.count)
                resKeyToId[key] = rid
            }
            groupResidueIds[gi] = rid
            let chain = group.residueID.chainID
            let seq = group.residueID.residueSeq
            for idx in group.allAtomIndices where idx < atoms.count {
                if atoms[idx].chainID == chain && atoms[idx].residueSeq == seq {
                    atomResidueTag[idx] = rid
                }
            }
        }

        // --- Phase A: Pre-compute ALL candidates from ALL group-state combos into flat arrays ---
        var allCandidates: [HBondCandidateAtom] = []
        var candidatesByGroupState: [[[HBondCandidateAtom]]] = []
        candidatesByGroupState.reserveCapacity(graph.groups.count)

        struct BatchSlice {
            let groupIndex: Int
            let stateIndex: Int
            let offset: Int
            let count: Int
        }
        var slices: [BatchSlice] = []
        var candMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var candMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var maxCandRad: Float = 0

        for (gi, group) in graph.groups.enumerated() {
            let rid = groupResidueIds[gi]
            var perStateCandidates: [[HBondCandidateAtom]] = []
            perStateCandidates.reserveCapacity(group.states.count)

            for (si, state) in group.states.enumerated() {
                let startOffset = allCandidates.count
                let candidatesForState = buildCandidates(for: group, state: state, atoms: atoms, residueId: rid)
                perStateCandidates.append(candidatesForState)

                for c in candidatesForState {
                    candMin = simd_min(candMin, c.position)
                    candMax = simd_max(candMax, c.position)
                    if c.vdwRadius > maxCandRad { maxCandRad = c.vdwRadius }
                }

                slices.append(BatchSlice(
                    groupIndex: gi,
                    stateIndex: si,
                    offset: startOffset,
                    count: candidatesForState.count
                ))
                allCandidates.append(contentsOf: candidatesForState)
            }
            candidatesByGroupState.append(perStateCandidates)
        }

        let totalCandidates = allCandidates.count
        guard totalCandidates > 0 else {
            return optimizeOnCPU(graph: graph, atoms: atoms, bonds: bonds, report: &report)
        }

        // Collect all non-moveable environment atoms within the global candidate AABB + max cutoff.
        // Max possible interaction distance is maxCandRad + maxEnvRad(2.75) + 1.0 <= 5.6 Å.
        let aabbMargin: Float = maxCandRad + 3.8
        let boxMin = candMin - SIMD3<Float>(repeating: aabbMargin)
        let boxMax = candMax + SIMD3<Float>(repeating: aabbMargin)

        var rawEnvAtoms: [HBondEnvAtom] = []
        rawEnvAtoms.reserveCapacity(atoms.count)
        var maxEnvRad: Float = 0

        for index in 0..<atoms.count {
            if isMoveable[index] { continue }
            let atom = atoms[index]
            let p = atom.position
            if p.x < boxMin.x || p.x > boxMax.x ||
               p.y < boxMin.y || p.y > boxMax.y ||
               p.z < boxMin.z || p.z > boxMax.z {
                continue
            }
            let rad = atom.element.vdwRadius
            if rad > maxEnvRad { maxEnvRad = rad }
            let flags = environmentAtomFlags(atomIndex: index, atoms: atoms, adjacency: adjacency)
            rawEnvAtoms.append(HBondEnvAtom(
                position: p,
                vdwRadius: rad,
                flags: flags,
                formalCharge: Int32(atom.formalCharge),
                residueId: atomResidueTag[index],
                _pad1: 0
            ))
        }

        guard !rawEnvAtoms.isEmpty else {
            return optimizeOnCPU(graph: graph, atoms: atoms, bonds: bonds, report: &report)
        }

        // Build compact uniform 3D spatial cell grid (cellSize >= maxCandRad + maxEnvRad + 1.05 Å)
        // so a 3×3×3 stencil around any candidate is guaranteed to visit every interacting env atom.
        var cellSize: Float = max(4.5, maxCandRad + maxEnvRad + 1.05)
        let gridOrigin = boxMin
        let extent = boxMax - boxMin
        // Cap total cells at 2,000,000 for sparse/outlier coordinates (larger cellSize keeps 3×3×3 exact).
        let maxCells: Double = 2_000_000
        let rawVol = Double(max(extent.x, 1)) * Double(max(extent.y, 1)) * Double(max(extent.z, 1))
        if rawVol / pow(Double(cellSize), 3) > maxCells {
            cellSize = max(cellSize, Float(cbrt(rawVol / maxCells)) * 1.05)
        }
        let invCellSize: Float = 1.0 / cellSize
        let nx = max(1, Int(ceilf(extent.x * invCellSize)))
        let ny = max(1, Int(ceilf(extent.y * invCellSize)))
        let nz = max(1, Int(ceilf(extent.z * invCellSize)))
        let numCells = nx * ny * nz
        let numEnv = rawEnvAtoms.count

        // Counting sort rawEnvAtoms by cell index (O(numEnv + numCells))
        var cellCounts = [UInt32](repeating: 0, count: numCells)
        var atomCell = [Int](repeating: 0, count: numEnv)
        for i in 0..<numEnv {
            let rel = (rawEnvAtoms[i].position - gridOrigin) * invCellSize
            let cx = min(nx - 1, max(0, Int(floorf(rel.x))))
            let cy = min(ny - 1, max(0, Int(floorf(rel.y))))
            let cz = min(nz - 1, max(0, Int(floorf(rel.z))))
            let ci = (cz * ny + cy) * nx + cx
            atomCell[i] = ci
            cellCounts[ci] &+= 1
        }

        var cellStarts = [UInt32](repeating: 0, count: numCells)
        var running: UInt32 = 0
        for c in 0..<numCells {
            cellStarts[c] = running
            running &+= cellCounts[c]
        }

        var cursor = cellStarts
        var sortedEnvAtoms = [HBondEnvAtom](repeating: rawEnvAtoms[0], count: numEnv)
        for i in 0..<numEnv {
            let ci = atomCell[i]
            let dst = Int(cursor[ci])
            sortedEnvAtoms[dst] = rawEnvAtoms[i]
            cursor[ci] = UInt32(dst + 1)
        }

        // --- Phase B: Single GPU dispatch for ALL candidates ---
        var params = HBondScoringParams(
            numCandidates: UInt32(totalCandidates),
            numEnvAtoms: UInt32(numEnv),
            bumpWeight: 10.0,
            hbondWeight: 4.0,
            minRegHBGap: 0.6,
            minChargedHBGap: 0.8,
            badBumpGapCut: 0.4,
            gapScale: 0.25,
            gridOrigin: gridOrigin,
            invCellSize: invCellSize,
            gridDims: SIMD3<UInt32>(UInt32(nx), UInt32(ny), UInt32(nz)),
            numCells: UInt32(numCells)
        )

        let candBytes = totalCandidates * MemoryLayout<HBondCandidateAtom>.stride
        let envBytes = numEnv * MemoryLayout<HBondEnvAtom>.stride
        let scoreBytes = totalCandidates * MemoryLayout<HBondAtomScore>.stride
        let cellBytes = numCells * MemoryLayout<UInt32>.stride

        ctx.scratchLock.lock()
        defer { ctx.scratchLock.unlock() }

        guard let candidateBuf = ctx.ensureBuffer(&ctx.candidateBuf, device: device, minBytes: candBytes),
              let envBuf = ctx.ensureBuffer(&ctx.envBuf, device: device, minBytes: envBytes),
              let scoreBuf = ctx.ensureBuffer(&ctx.scoreBuf, device: device, minBytes: scoreBytes),
              let cellStartBuf = ctx.ensureBuffer(&ctx.cellStartBuf, device: device, minBytes: cellBytes),
              let cellCountBuf = ctx.ensureBuffer(&ctx.cellCountBuf, device: device, minBytes: cellBytes),
              let cmdBuf = ctx.queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else {
            return optimizeOnCPU(graph: graph, atoms: atoms, bonds: bonds, report: &report)
        }

        allCandidates.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(candidateBuf.contents(), base, candBytes) }
        }
        sortedEnvAtoms.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(envBuf.contents(), base, envBytes) }
        }
        cellStarts.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(cellStartBuf.contents(), base, cellBytes) }
        }
        cellCounts.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(cellCountBuf.contents(), base, cellBytes) }
        }

        enc.setComputePipelineState(ctx.pipeline)
        enc.setBuffer(candidateBuf, offset: 0, index: 0)
        enc.setBuffer(envBuf, offset: 0, index: 1)
        enc.setBuffer(scoreBuf, offset: 0, index: 2)
        enc.setBytes(&params, length: MemoryLayout<HBondScoringParams>.stride, index: 3)
        enc.setBuffer(cellStartBuf, offset: 0, index: 4)
        enc.setBuffer(cellCountBuf, offset: 0, index: 5)

        // Cap threadgroup size at 128 (4 SIMD groups) so candidates distribute across all
        // Apple Silicon GPU cores instead of collapsing into 1 threadgroup for <=1024 candidates.
        let threadgroupSize = min(128, ctx.pipeline.maxTotalThreadsPerThreadgroup)
        let threadgroupCount = (totalCandidates + threadgroupSize - 1) / threadgroupSize
        enc.dispatchThreadgroups(
            MTLSize(width: threadgroupCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroupSize, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else {
            return optimizeOnCPU(graph: graph, atoms: atoms, bonds: bonds, report: &report)
        }

        // --- Phase C: Partition output scores back by (group, state) offsets ---
        let scorePtr = scoreBuf.contents().bindMemory(to: HBondAtomScore.self, capacity: totalCandidates)

        var groupStateScores = [[Float]](repeating: [], count: graph.groups.count)
        for slice in slices {
            var totalScore: Float = 0
            for i in 0..<slice.count {
                totalScore += scorePtr[slice.offset + i].totalScore
            }
            let penalty = graph.groups[slice.groupIndex].states[slice.stateIndex].penalty
            groupStateScores[slice.groupIndex].append(totalScore - penalty)
        }

        // Score pairwise interactions for clique members
        let pairwiseScores = scorePairwiseInteractions(
            graph: graph,
            candidatesByGroupState: candidatesByGroupState,
            groupStateScores: &groupStateScores
        )

        // Optimize: singletons pick their best, cliques use greedy/SA
        return optimizeStates(
            graph: graph,
            groupStateScores: groupStateScores,
            pairwiseScores: pairwiseScores,
            report: &report
        )
    }

    // MARK: - CPU Scoring Fallback

    private static func optimizeOnCPU(
        graph: ConflictGraph,
        atoms: [Atom],
        bonds: [Bond],
        report: inout NetworkReport
    ) -> [Int] {
        let adjacency = buildBondAdjacency(atoms: atoms, bonds: bonds)
        let moveableIndices = Set(graph.groups.flatMap(\.moveableAtomIndices))
        let (envAtoms, envIndexByAtom) = buildFilteredEnvironmentAtoms(
            atoms: atoms,
            adjacency: adjacency,
            graph: graph,
            excludeIndices: moveableIndices
        )

        var groupStateScores: [[Float]] = []
        var candidatesByGroupState: [[[HBondCandidateAtom]]] = []
        candidatesByGroupState.reserveCapacity(graph.groups.count)

        let params = HBondScoringParams(
            numCandidates: 0, numEnvAtoms: UInt32(envAtoms.count),
            bumpWeight: 10.0, hbondWeight: 4.0,
            minRegHBGap: 0.6, minChargedHBGap: 0.8,
            badBumpGapCut: 0.4, gapScale: 0.25,
            gridOrigin: .zero, invCellSize: 0,
            gridDims: .zero, numCells: 0
        )

        for group in graph.groups {
            var stateScores: [Float] = []
            var perStateCandidates: [[HBondCandidateAtom]] = []
            let sameResIndices = findSameResidueEnvIndices(
                group: group, atoms: atoms, envIndexByAtom: envIndexByAtom
            )

            for state in group.states {
                let candidates = buildCandidates(for: group, state: state, atoms: atoms)
                perStateCandidates.append(candidates)

                let maskStride = max(1, (envAtoms.count + 31) / 32)
                var excludeMask = [UInt32](repeating: 0, count: candidates.count * maskStride)
                for ci in 0..<candidates.count {
                    for ei in sameResIndices {
                        excludeMask[ci * maskStride + ei / 32] |= (1 << (ei & 31))
                    }
                }

                let score = scoreCPUFallback(
                    candidates: candidates, envAtoms: envAtoms,
                    params: params, excludeMask: excludeMask
                )
                stateScores.append(score - state.penalty)
            }
            groupStateScores.append(stateScores)
            candidatesByGroupState.append(perStateCandidates)
        }

        let pairwiseScores = scorePairwiseInteractions(
            graph: graph,
            candidatesByGroupState: candidatesByGroupState,
            groupStateScores: &groupStateScores
        )

        return optimizeStates(
            graph: graph,
            groupStateScores: groupStateScores,
            pairwiseScores: pairwiseScores,
            report: &report
        )
    }

    private static func scoreCPUFallback(
        candidates: [HBondCandidateAtom],
        envAtoms: [HBondEnvAtom],
        params: HBondScoringParams,
        excludeMask: [UInt32]
    ) -> Float {
        let maskStride = max(1, (envAtoms.count + 31) / 32)
        var totalScore: Float = 0

        for (ci, candidate) in candidates.enumerated() {
            let cPos = candidate.position
            let cRad = candidate.vdwRadius
            let cIsDonor = (candidate.flags & UInt32(HBNET_FLAG_DONOR)) != 0
            let cIsAcceptor = (candidate.flags & UInt32(HBNET_FLAG_ACCEPTOR)) != 0
            let cIsCharged = (candidate.flags & UInt32(HBNET_FLAG_CHARGED)) != 0
            let cCharge = candidate.formalCharge

            for (ei, envAtom) in envAtoms.enumerated() {
                let maskWord = excludeMask[ci * maskStride + ei / 32]
                if (maskWord >> (ei & 31)) & 1 != 0 { continue }

                let d = simd_length(cPos - envAtom.position)
                let sumRadii = cRad + envAtom.vdwRadius
                if d > sumRadii + 1.0 { continue }

                let gap = d - sumRadii

                let eIsDonor = (envAtom.flags & UInt32(HBNET_FLAG_DONOR)) != 0
                let eIsAcceptor = (envAtom.flags & UInt32(HBNET_FLAG_ACCEPTOR)) != 0
                let eIsCharged = (envAtom.flags & UInt32(HBNET_FLAG_CHARGED)) != 0
                let eCharge = envAtom.formalCharge

                var isaHB = false
                if (cIsDonor && eIsAcceptor) || (cIsAcceptor && eIsDonor) {
                    let sameSign = (cCharge > 0 && eCharge > 0) || (cCharge < 0 && eCharge < 0)
                    if !sameSign { isaHB = true }
                }

                let bothCharged = cIsCharged && eIsCharged && (cCharge * eCharge < 0)
                let hbMindist = bothCharged ? params.minChargedHBGap : params.minRegHBGap

                if gap > 0 {
                    let scaledGap = gap / params.gapScale
                    totalScore += exp(-scaledGap * scaledGap)
                } else if isaHB {
                    if gap < -hbMindist {
                        let adjustedGap = gap + hbMindist
                        let overlap = -0.5 * adjustedGap
                        totalScore -= params.bumpWeight * overlap
                    } else {
                        let overlap = -0.5 * gap
                        totalScore += params.hbondWeight * overlap
                    }
                } else {
                    let overlap = -0.5 * gap
                    totalScore -= params.bumpWeight * overlap
                }
            }
        }
        return totalScore
    }

    // MARK: - Environment atoms (with spatial filtering & chemically accurate flags)

    /// Computes chemically accurate H-bond donor/acceptor flags for a fixed environment atom.
    /// - Only polar hydrogens (bonded to N, O, or S — never C-H) receive `HBNET_FLAG_DONOR`.
    /// - Only atoms with an actual available lone pair receive `HBNET_FLAG_ACCEPTOR`
    ///   (excludes protonated LYS NZ, ARG guanidinium, backbone amide N, ASN ND2 / GLN NE2 /
    ///   TRP NE1, and protonated HIS ND1/NE2).
    private static func environmentAtomFlags(
        atomIndex: Int,
        atoms: [Atom],
        adjacency: [[Int]]
    ) -> UInt32 {
        let atom = atoms[atomIndex]
        let neighbors = atomIndex < adjacency.count ? adjacency[atomIndex] : []
        let atomName = atom.name.trimmingCharacters(in: .whitespaces).uppercased()
        let resName = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()

        var flags: UInt32 = 0
        switch atom.element {
        case .H:
            flags |= UInt32(HBNET_FLAG_HYDROGEN)
            let bondedToPolar = neighbors.contains { nb in
                let el = atoms[nb].element
                return el == .N || el == .O || el == .S
            }
            if bondedToPolar {
                flags |= UInt32(HBNET_FLAG_DONOR)
            }
        case .N:
            let attachedHs = neighbors.filter { atoms[$0].element == .H }.count
            if attachedHs > 0 {
                flags |= UInt32(HBNET_FLAG_DONOR)
            }
            // Determine whether this nitrogen actually carries a free lone pair
            let hasLonePair: Bool
            if atom.formalCharge > 0 {
                hasLonePair = false
            } else if resName == "ARG" && (atomName == "NE" || atomName == "NH1" || atomName == "NH2") {
                hasLonePair = false
            } else if resName == "LYS" && atomName == "NZ" {
                hasLonePair = (attachedHs <= 2)
            } else if atomName == "N" {
                // Backbone peptide amide N is conjugated (no lone pair); only neutral free N-term NH2 accepts
                let bondedHeavy = neighbors.filter { atoms[$0].element != .H }.count
                hasLonePair = (bondedHeavy <= 1 && attachedHs <= 2)
            } else if (resName == "ASN" && atomName == "ND2") ||
                      (resName == "GLN" && atomName == "NE2") ||
                      (resName == "TRP" && atomName == "NE1") {
                hasLonePair = false
            } else if resName == "HIS" && (atomName == "ND1" || atomName == "NE2") {
                hasLonePair = (attachedHs == 0)
            } else {
                // Generic heteroatom / cofactor N: acceptor if uncharged and degree <= 3 without H (or neutral amine)
                hasLonePair = (neighbors.count <= 3 && attachedHs == 0)
            }
            if hasLonePair {
                flags |= UInt32(HBNET_FLAG_ACCEPTOR)
            }
        case .O:
            flags |= UInt32(HBNET_FLAG_ACCEPTOR)
            if neighbors.contains(where: { atoms[$0].element == .H }) {
                flags |= UInt32(HBNET_FLAG_DONOR)
            }
        case .S:
            flags |= UInt32(HBNET_FLAG_ACCEPTOR)
            if neighbors.contains(where: { atoms[$0].element == .H }) {
                flags |= UInt32(HBNET_FLAG_DONOR)
            }
        default:
            break
        }
        if atom.formalCharge != 0 {
            flags |= UInt32(HBNET_FLAG_CHARGED)
        }
        return flags
    }

    /// Builds environment atoms filtered to those within `5.0 Å` of at least one moveable
    /// group's bounding sphere (all atom pairs beyond `sumRadii + 1.0 <= 4.8 Å` have zero score).
    private static func buildFilteredEnvironmentAtoms(
        atoms: [Atom],
        adjacency: [[Int]],
        graph: ConflictGraph,
        excludeIndices: Set<Int>
    ) -> (envAtoms: [HBondEnvAtom], envIndexByAtom: [Int]) {
        // Compute per-group bounding spheres over all candidate positions
        let margin: Float = 5.0
        var groupSpheres: [(center: SIMD3<Float>, radiusSq: Float)] = []
        groupSpheres.reserveCapacity(graph.groups.count)
        var globalMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var globalMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        for group in graph.groups {
            var sum = SIMD3<Float>.zero
            var count = 0
            for state in group.states {
                for pos in state.atomPositions.values {
                    sum += pos
                    count += 1
                    globalMin = simd_min(globalMin, pos)
                    globalMax = simd_max(globalMax, pos)
                }
            }
            guard count > 0 else { continue }
            let center = sum / Float(count)
            var maxDistSq: Float = 0
            for state in group.states {
                for pos in state.atomPositions.values {
                    maxDistSq = max(maxDistSq, simd_length_squared(pos - center))
                }
            }
            let r = sqrt(maxDistSq) + margin
            groupSpheres.append((center, r * r))
        }

        let boxMin = globalMin - SIMD3<Float>(repeating: margin)
        let boxMax = globalMax + SIMD3<Float>(repeating: margin)

        var envAtoms: [HBondEnvAtom] = []
        envAtoms.reserveCapacity(min(atoms.count, max(256, graph.groups.count * 40)))
        var envIndexByAtom = [Int](repeating: -1, count: atoms.count)

        for (index, atom) in atoms.enumerated() {
            if excludeIndices.contains(index) { continue }
            let p = atom.position
            // Fast AABB reject
            if p.x < boxMin.x || p.x > boxMax.x ||
               p.y < boxMin.y || p.y > boxMax.y ||
               p.z < boxMin.z || p.z > boxMax.z {
                continue
            }
            // Group bounding-sphere check
            var nearAnyGroup = false
            for sphere in groupSpheres {
                if simd_length_squared(p - sphere.center) <= sphere.radiusSq {
                    nearAnyGroup = true
                    break
                }
            }
            guard nearAnyGroup else { continue }

            let flags = environmentAtomFlags(atomIndex: index, atoms: atoms, adjacency: adjacency)
            envIndexByAtom[index] = envAtoms.count
            envAtoms.append(HBondEnvAtom(
                position: p,
                vdwRadius: atom.element.vdwRadius,
                flags: flags,
                formalCharge: Int32(atom.formalCharge),
                residueId: -1, _pad1: 0
            ))
        }
        return (envAtoms, envIndexByAtom)
    }

    private static func findSameResidueEnvIndices(
        group: MoveableGroup,
        atoms: [Atom],
        envIndexByAtom: [Int]
    ) -> [Int] {
        // Env atom indices of the group's own non-moveable residue atoms
        let groupResChain = group.residueID.chainID
        let groupResSeq = group.residueID.residueSeq

        return group.allAtomIndices.compactMap { idx in
            guard atoms[idx].chainID == groupResChain,
                  atoms[idx].residueSeq == groupResSeq else { return nil }
            let envIndex = envIndexByAtom[idx]
            return envIndex >= 0 ? envIndex : nil
        }
    }

    // MARK: - Pairwise interaction scoring

    /// Computes interaction scores between pairs of groups in the same clique using the
    /// exact same H-bond / bump / contact scoring function as single-body evaluation.
    private struct CandidateSoA {
        let x: [Float], y: [Float], z: [Float]
        let r: [Float], q: [Float], f: [UInt32]
        var count: Int { x.count }

        init(_ atoms: [HBondCandidateAtom]) {
            let n = atoms.count
            var ax = [Float](repeating: 0, count: n), ay = [Float](repeating: 0, count: n), az = [Float](repeating: 0, count: n)
            var ar = [Float](repeating: 0, count: n), aq = [Float](repeating: 0, count: n), af = [UInt32](repeating: 0, count: n)
            for i in 0..<n {
                let a = atoms[i]
                ax[i] = a.position.x; ay[i] = a.position.y; az[i] = a.position.z
                ar[i] = a.vdwRadius; aq[i] = Float(a.formalCharge); af[i] = a.flags
            }
            self.x = ax; self.y = ay; self.z = az; self.r = ar; self.q = aq; self.f = af
        }
    }

    private static func scorePairwiseInteractions(
        graph: ConflictGraph,
        candidatesByGroupState: [[[HBondCandidateAtom]]],
        groupStateScores: inout [[Float]]
    ) -> [Int: [Int: [[Float]]]] {
        var pairwise: [Int: [Int: [[Float]]]] = [:]
        // Pre-pack SoA once per (group, state) for clique members to eliminate O(cliques * |S_i| * |S_j|) heap allocations.
        var packedByGroup: [Int: [CandidateSoA]] = [:]
        for clique in graph.cliques {
            for g in clique where packedByGroup[g] == nil {
                packedByGroup[g] = candidatesByGroupState[g].map(CandidateSoA.init)
            }
        }

        for clique in graph.cliques {
            for ci in 0..<clique.count {
                let i = clique[ci]
                guard let statesI = packedByGroup[i] else { continue }
                for cj in (ci + 1)..<clique.count {
                    let j = clique[cj]
                    guard let statesJ = packedByGroup[j] else { continue }

                    var matrix = [[Float]](
                        repeating: [Float](repeating: 0, count: statesJ.count),
                        count: statesI.count
                    )

                    for si in 0..<statesI.count {
                        let a = statesI[si]
                        guard a.count > 0 else { continue }
                        for sj in 0..<statesJ.count {
                            let b = statesJ[sj]
                            guard b.count > 0 else { continue }
                            matrix[si][sj] = druse_neon_hbond_pairwise_score(
                                a.x, a.y, a.z, a.r, a.f, a.q, a.count,
                                b.x, b.y, b.z, b.r, b.f, b.q, b.count
                            )
                        }
                    }

                    pairwise[i, default: [:]][j] = matrix
                    var transposed = [[Float]](
                        repeating: [Float](repeating: 0, count: statesI.count),
                        count: statesJ.count
                    )
                    for si in 0..<statesI.count {
                        for sj in 0..<statesJ.count {
                            transposed[sj][si] = matrix[si][sj]
                        }
                    }
                    pairwise[j, default: [:]][i] = transposed
                }
            }
        }
        return pairwise
    }

    private static func pairwiseInteractionScore(
        _ atomsA: [HBondCandidateAtom],
        _ atomsB: [HBondCandidateAtom]
    ) -> Float {
        let nA = atomsA.count, nB = atomsB.count
        guard nA > 0, nB > 0 else { return 0 }
        var ax = [Float](repeating: 0, count: nA), ay = [Float](repeating: 0, count: nA), az = [Float](repeating: 0, count: nA)
        var ar = [Float](repeating: 0, count: nA), aq = [Float](repeating: 0, count: nA), af = [UInt32](repeating: 0, count: nA)
        for i in 0..<nA {
            let a = atomsA[i]
            ax[i] = a.position.x; ay[i] = a.position.y; az[i] = a.position.z
            ar[i] = a.vdwRadius; aq[i] = Float(a.formalCharge); af[i] = a.flags
        }
        var bx = [Float](repeating: 0, count: nB), by = [Float](repeating: 0, count: nB), bz = [Float](repeating: 0, count: nB)
        var br = [Float](repeating: 0, count: nB), bq = [Float](repeating: 0, count: nB), bf = [UInt32](repeating: 0, count: nB)
        for j in 0..<nB {
            let b = atomsB[j]
            bx[j] = b.position.x; by[j] = b.position.y; bz[j] = b.position.z
            br[j] = b.vdwRadius; bq[j] = Float(b.formalCharge); bf[j] = b.flags
        }
        return druse_neon_hbond_pairwise_score(
            ax, ay, az, ar, af, aq, nA,
            bx, by, bz, br, bf, bq, nB
        )
    }

    // MARK: - State optimization

    private static func optimizeStates(
        graph: ConflictGraph,
        groupStateScores: [[Float]],
        pairwiseScores: [Int: [Int: [[Float]]]],
        report: inout NetworkReport
    ) -> [Int] {
        let n = graph.groups.count
        var bestStates = [Int](repeating: 0, count: n)

        // Singletons: just pick the best state
        for singleIdx in graph.singletons {
            let scores = groupStateScores[singleIdx]
            if let bestIdx = scores.indices.max(by: { scores[$0] < scores[$1] }) {
                bestStates[singleIdx] = bestIdx
            }
        }

        // Cliques: greedy optimization with simulated annealing refinement
        for clique in graph.cliques {
            if clique.count <= 4 {
                // Small clique: exhaustive search
                let result = exhaustiveSearch(
                    clique: clique,
                    groupStateScores: groupStateScores,
                    pairwiseScores: pairwiseScores,
                    groups: graph.groups
                )
                for (idx, state) in zip(clique, result) {
                    bestStates[idx] = state
                }
            } else {
                // Larger clique: greedy + simulated annealing
                let result = simulatedAnnealing(
                    clique: clique,
                    groupStateScores: groupStateScores,
                    pairwiseScores: pairwiseScores,
                    groups: graph.groups
                )
                for (idx, state) in zip(clique, result) {
                    bestStates[idx] = state
                }
            }
        }

        // Build decisions for report
        for (groupIdx, group) in graph.groups.enumerated() {
            let chosenState = bestStates[groupIdx]
            let originalScore = groupStateScores[groupIdx][0]
            let chosenScore = groupStateScores[groupIdx][chosenState]
            let delta = chosenScore - originalScore

            let decision = FlipDecision(
                residueID: group.residueID,
                kind: group.kind,
                chosenStateIndex: chosenState,
                chosenLabel: group.states[chosenState].label,
                isFlipped: group.states[chosenState].isFlipped,
                score: chosenScore,
                originalScore: originalScore,
                deltaEnergy: delta
            )
            report.decisions.append(decision)

            if group.states[chosenState].isFlipped {
                report.flipsAccepted += 1
            }
            if chosenState != 0 {
                report.rotationsOptimized += 1
            }
            report.totalEnergyImprovement += delta
        }

        return bestStates
    }

    /// Exhaustive search for small cliques (≤4 groups).
    /// Hoists vertex arrays and pairwise matrices out of the recursion and accumulates
    /// partial scores incrementally so even 36^4 cliques evaluate in a few milliseconds.
    private static func exhaustiveSearch(
        clique: [Int],
        groupStateScores: [[Float]],
        pairwiseScores: [Int: [Int: [[Float]]]],
        groups: [MoveableGroup]
    ) -> [Int] {
        let numGroups = clique.count
        let stateCounts = clique.map { groups[$0].states.count }
        guard numGroups > 0 else { return [] }

        // Guard against pathological 4-group cliques with millions of combinations
        var totalCombos = 1
        for c in stateCounts {
            let (prod, overflow) = totalCombos.multipliedReportingOverflow(by: max(c, 1))
            if overflow || prod > 2_000_000 {
                return simulatedAnnealing(
                    clique: clique,
                    groupStateScores: groupStateScores,
                    pairwiseScores: pairwiseScores,
                    groups: groups
                )
            }
            totalCombos = prod
        }

        // Flatten clique single-body scores and pairwise matrices for 4-wide NEON exhaustive search
        var stateCounts32 = [Int32](repeating: 0, count: numGroups)
        var vOffsets = [Int32](repeating: 0, count: numGroups)
        var vData: [Float] = []
        for ci in 0..<numGroups {
            let sc = groupStateScores[clique[ci]]
            stateCounts32[ci] = Int32(stateCounts[ci])
            vOffsets[ci] = Int32(vData.count)
            vData.append(contentsOf: sc)
        }
        var pairOffsets = [Int32](repeating: -1, count: numGroups * numGroups)
        var pairData: [Float] = []
        for ci in 0..<numGroups {
            if let row = pairwiseScores[clique[ci]] {
                for cj in (ci + 1)..<numGroups {
                    if let mat = row[clique[cj]] {
                        pairOffsets[ci * numGroups + cj] = Int32(pairData.count)
                        for sRow in mat { pairData.append(contentsOf: sRow) }
                    }
                }
            }
        }
        if pairData.isEmpty { pairData.append(0) }
        var best32 = [Int32](repeating: 0, count: numGroups)
        druse_neon_hbond_exhaustive(
            Int32(numGroups), stateCounts32, vOffsets, vData, pairOffsets, pairData, &best32
        )
        return best32.map { Int($0) }
    }

    /// Simulated annealing for larger cliques.
    private static func simulatedAnnealing(
        clique: [Int],
        groupStateScores: [[Float]],
        pairwiseScores: [Int: [Int: [[Float]]]],
        groups: [MoveableGroup]
    ) -> [Int] {
        let numGroups = clique.count
        let stateCounts = clique.map { groups[$0].states.count }
        let vScores: [[Float]] = clique.map { groupStateScores[$0] }

        // Pre-extract pairwise matrices into flat [ci * numGroups + cj] table (zero Dictionary hashes in SA loop)
        var pMats = [[[Float]]?](repeating: nil, count: numGroups * numGroups)
        for ci in 0..<numGroups {
            if let row = pairwiseScores[clique[ci]] {
                for cj in 0..<numGroups where cj != ci {
                    pMats[ci * numGroups + cj] = row[clique[cj]]
                }
            }
        }

        // Start with greedy: each group picks its locally best state
        var current = [Int](repeating: 0, count: numGroups)
        for ci in 0..<numGroups {
            let scores = vScores[ci]
            if let best = scores.indices.max(by: { scores[$0] < scores[$1] }) {
                current[ci] = best
            }
        }

        func totalScore(_ assignment: [Int]) -> Float {
            var score: Float = 0
            for ci in 0..<numGroups {
                score += vScores[ci][assignment[ci]]
            }
            for ci in 0..<numGroups {
                for cj in (ci + 1)..<numGroups {
                    if let matrix = pMats[ci * numGroups + cj] {
                        score += matrix[assignment[ci]][assignment[cj]]
                    }
                }
            }
            return score
        }

        var bestAssignment = current
        var bestScore = totalScore(current)
        var currentScore = bestScore

        // SA parameters
        var temperature: Float = 2.0
        let coolingRate: Float = 0.95
        let minTemp: Float = 0.01
        let stepsPerTemp = numGroups * 3

        // Use a simple LCG for deterministic pseudo-randomness
        var rngState: UInt64 = 42

        func nextRandom() -> Float {
            rngState = rngState &* 6364136223846793005 &+ 1442695040888963407
            return Float(rngState >> 33) / Float(UInt32.max >> 1)
        }

        while temperature > minTemp {
            for _ in 0..<stepsPerTemp {
                // Pick a random group and a random alternative state
                let ci = Int(nextRandom() * Float(numGroups)) % numGroups
                let numStates = stateCounts[ci]
                guard numStates > 1 else { continue }

                var newState = Int(nextRandom() * Float(numStates)) % numStates
                if newState == current[ci] {
                    newState = (newState + 1) % numStates
                }

                // Compute delta score
                let oldState = current[ci]
                var delta = vScores[ci][newState] - vScores[ci][oldState]

                let rowBase = ci * numGroups
                for cj in 0..<numGroups where cj != ci {
                    if let matrix = pMats[rowBase + cj] {
                        let sJ = current[cj]
                        delta += matrix[newState][sJ] - matrix[oldState][sJ]
                    }
                }

                // Accept or reject
                if delta > 0 || nextRandom() < exp(delta / temperature) {
                    current[ci] = newState
                    currentScore += delta

                    if currentScore > bestScore {
                        bestScore = currentScore
                        bestAssignment = current
                    }
                }
            }
            temperature *= coolingRate
        }

        return bestAssignment
    }

    // MARK: - Phase 4.3: Apply optimal states to atoms

    private static func applyOptimalStates(
        optimalStates: [Int],
        graph: ConflictGraph,
        atoms: [Atom],
        bonds: [Bond],
        report: inout NetworkReport
    ) -> (atoms: [Atom], bonds: [Bond], histidineTautomers: [ResidueID: Protonation.StateKind]) {
        var workingAtoms = atoms
        var workingBonds = bonds
        var histidineTautomers: [ResidueID: Protonation.StateKind] = [:]

        func groupAtomIndex(_ group: MoveableGroup, named name: String) -> Int? {
            group.moveableAtomIndices.first { idx in
                workingAtoms[idx].name.trimmingCharacters(in: .whitespaces).uppercased() == name
            }
        }

        for (groupIdx, group) in graph.groups.enumerated() {
            let stateIdx = optimalStates[groupIdx]
            let state = group.states[stateIdx]

            // Apply position updates for each moveable atom
            for (atomName, newPosition) in state.atomPositions {
                if let atomIdx = groupAtomIndex(group, named: atomName) {
                    workingAtoms[atomIdx].position = newPosition
                }
            }

            // Neutral His tautomer switch: move the single ring proton to the other
            // nitrogen (rename, reposition and re-bond it). The proton count is unchanged.
            guard group.kind == .flipHis,
                  let nd1 = groupAtomIndex(group, named: "ND1"),
                  let ne2 = groupAtomIndex(group, named: "NE2") else { continue }
            let transfer: (from: String, to: String, fromParent: Int, toParent: Int)?
            if state.atomPositions["HD1"] != nil, state.atomPositions["HE2"] == nil {
                transfer = ("HE2", "HD1", ne2, nd1)
            } else if state.atomPositions["HE2"] != nil, state.atomPositions["HD1"] == nil {
                transfer = ("HD1", "HE2", nd1, ne2)
            } else {
                transfer = nil
            }
            guard let transfer,
                  groupAtomIndex(group, named: transfer.to) == nil,
                  let protonIdx = groupAtomIndex(group, named: transfer.from),
                  let target = state.atomPositions[transfer.to] else { continue }

            workingAtoms[protonIdx].name = transfer.to
            workingAtoms[protonIdx].position = target
            histidineTautomers[group.residueID] = transfer.to == "HD1" ? .histidineDelta : .histidineEpsilon
            for bondIdx in workingBonds.indices {
                let bond = workingBonds[bondIdx]
                if bond.atomIndex1 == protonIdx && bond.atomIndex2 == transfer.fromParent {
                    workingBonds[bondIdx].atomIndex2 = transfer.toParent
                } else if bond.atomIndex2 == protonIdx && bond.atomIndex1 == transfer.fromParent {
                    workingBonds[bondIdx].atomIndex1 = transfer.toParent
                }
            }
        }

        return (workingAtoms, workingBonds, histidineTautomers)
    }
}
