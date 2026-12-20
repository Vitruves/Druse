// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

enum Protonation {

    enum ChemicalKind: Sendable {
        case acid
        case base
        case histidine
        case nTerminus
        case cTerminus
    }

    enum StateKind: String, Sendable {
        case protonated
        case deprotonated
        case histidineDelta
        case histidineEpsilon
        case histidineDoublyProtonated
        case histidinate
    }

    struct ResiduePrediction: Sendable {
        let chainID: String
        let residueSeq: Int
        let insertionCode: String
        let residueName: String
        let chemicalKind: ChemicalKind
        let state: StateKind
        let modelPKa: Float
        let shiftedPKa: Float
        let burialContribution: Float
        let hydrogenBondContribution: Float
        let chargeContribution: Float
        let managedAtomNames: Set<String>
        let atomFormalCharges: [String: Int]
        let hydrogenCounts: [String: Int]
        let metalBoundAtoms: Set<String>
        var protonatedAtoms: Set<String> { Set(hydrogenCounts.filter { $0.value > 0 }.keys) }

        var summary: String {
            "\(residueName) \(residueSeq)\(insertionCode) \(state.rawValue) pKa \(String(format: "%.2f", shiftedPKa))"
        }

        /// The same prediction with a neutral histidine's single ring proton on the
        /// other nitrogen (HID ↔ HIE), as chosen by the H-bond network optimizer.
        /// Neutral tautomers carry no formal charge, so `atomFormalCharges` is unchanged.
        func withNeutralHistidineTautomer(_ newState: StateKind) -> ResiduePrediction {
            guard metalBoundAtoms.isEmpty else { return self }
            let hydrogens: [String: Int]
            switch newState {
            case .histidineDelta: hydrogens = ["ND1": 1]
            case .histidineEpsilon: hydrogens = ["NE2": 1]
            default: return self
            }
            return ResiduePrediction(
                chainID: chainID, residueSeq: residueSeq, insertionCode: insertionCode,
                residueName: residueName, chemicalKind: chemicalKind, state: newState,
                modelPKa: modelPKa, shiftedPKa: shiftedPKa,
                burialContribution: burialContribution,
                hydrogenBondContribution: hydrogenBondContribution,
                chargeContribution: chargeContribution,
                managedAtomNames: managedAtomNames,
                atomFormalCharges: atomFormalCharges,
                hydrogenCounts: hydrogens, metalBoundAtoms: metalBoundAtoms
            )
        }
    }

    private struct ResidueKey: Hashable {
        let chainID: String
        let residueSeq: Int
        let insertionCode: String
        let residueName: String

        init(chainID: String, residueSeq: Int, insertionCode: String, residueName: String) {
            self.chainID = chainID
            self.residueSeq = residueSeq
            self.insertionCode = insertionCode.trimmingCharacters(in: .whitespaces)
            self.residueName = residueName
        }

        init(atom: Atom, residueName: String) {
            self.init(chainID: atom.chainID, residueSeq: atom.residueSeq,
                      insertionCode: atom.insertionCode, residueName: residueName)
        }

        init(prediction: ResiduePrediction) {
            self.init(chainID: prediction.chainID, residueSeq: prediction.residueSeq,
                      insertionCode: prediction.insertionCode, residueName: prediction.residueName)
        }

        var position: ResiduePosition {
            ResiduePosition(residueSeq: residueSeq, insertionCode: insertionCode)
        }
    }

    /// Sequence position of a residue; insertion codes order after the plain number
    /// (52 < 52A < 52B < 53).
    private struct ResiduePosition: Comparable {
        let residueSeq: Int
        let insertionCode: String

        static func < (lhs: ResiduePosition, rhs: ResiduePosition) -> Bool {
            if lhs.residueSeq != rhs.residueSeq { return lhs.residueSeq < rhs.residueSeq }
            return lhs.insertionCode < rhs.insertionCode
        }
    }

    private struct SiteDefinition {
        let residueName: String
        let kind: ChemicalKind
        let groupType: String
        let modelPKa: Float
        let chargeSign: Int
        let siteAtoms: [String]
        let managedAtoms: Set<String>
    }

    private struct SiteSnapshot {
        let key: ResidueKey
        let definition: SiteDefinition
        let center: SIMD3<Float>
    }

    /// Spatial grid for O(1) neighbor lookups instead of O(N) all-atom scans.
    private struct SpatialGrid {
        let cellSize: Float
        let origin: SIMD3<Float>
        let dims: SIMD3<Int32>
        let cells: [[Int]]  // cell index → atom indices

        init(atoms: [Atom], cellSize: Float) {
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
            // Pad by one cell to avoid boundary issues.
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
            var grid = [[Int]](repeating: [], count: totalCells)

            for (index, atom) in atoms.enumerated() {
                guard atom.element != .H else { continue }
                let rel = atom.position - minPos
                let cx = min(Int(d.x) - 1, max(0, Int(rel.x / cellSize)))
                let cy = min(Int(d.y) - 1, max(0, Int(rel.y / cellSize)))
                let cz = min(Int(d.z) - 1, max(0, Int(rel.z / cellSize)))
                let ci = cx + Int(d.x) * (cy + Int(d.y) * cz)
                grid[ci].append(index)
            }
            self.cells = grid
        }

        /// Returns indices of heavy atoms within `radius` of `center`.
        func query(center: SIMD3<Float>, radius: Float, atoms: [Atom]) -> [Int] {
            let radiusSq = radius * radius
            let rel = center - origin
            let cellRadius = Int(ceilf(radius / cellSize))
            let cx0 = max(0, Int(rel.x / cellSize) - cellRadius)
            let cy0 = max(0, Int(rel.y / cellSize) - cellRadius)
            let cz0 = max(0, Int(rel.z / cellSize) - cellRadius)
            let cx1 = min(Int(dims.x) - 1, Int(rel.x / cellSize) + cellRadius)
            let cy1 = min(Int(dims.y) - 1, Int(rel.y / cellSize) + cellRadius)
            let cz1 = min(Int(dims.z) - 1, Int(rel.z / cellSize) + cellRadius)

            var result: [Int] = []
            for cz in cz0...cz1 {
                for cy in cy0...cy1 {
                    for cx in cx0...cx1 {
                        let ci = cx + Int(dims.x) * (cy + Int(dims.y) * cz)
                        for idx in cells[ci] {
                            if simd_distance_squared(atoms[idx].position, center) <= radiusSq {
                                result.append(idx)
                            }
                        }
                    }
                }
            }
            return result
        }
    }

    /// Bond adjacency list for O(1) neighbor lookups instead of O(B) bond scans.
    private struct BondAdjacency {
        let neighbors: [[Int]]

        init(bonds: [Bond], atomCount: Int) {
            var adj = [[Int]](repeating: [], count: atomCount)
            for bond in bonds {
                adj[bond.atomIndex1].append(bond.atomIndex2)
                adj[bond.atomIndex2].append(bond.atomIndex1)
            }
            self.neighbors = adj
        }

        func bonded(to atomIndex: Int) -> [Int] {
            atomIndex < neighbors.count ? neighbors[atomIndex] : []
        }
    }

    // Parameters below are taken from temp/propka/propka/propka.cfg and
    // temp/propka/propka/energy.py.
    private enum PropkaConfig {
        static let nTermPKa: Float = 8.00
        static let cTermPKa: Float = 3.20
        static let sidechainInteraction: Float = 0.85
        static let desolvationSurfaceScalingFactor: Float = 0.25
        static let desolvationPrefactor: Float = -13.0
        static let desolvationAllowance: Float = 0.0
        static let desolvationCutoff: Float = 20.0
        static let buriedCutoff: Float = 15.0
        static let nmin: Int = 280
        static let nmax: Int = 560
        static let minDistance: Float = 2.75
        static let coulombCutoff1: Float = 4.0
        static let coulombCutoff2: Float = 10.0
        static let dielectric1: Float = 160.0
        static let dielectric2: Float = 30.0
        static let pKaScaling1: Float = 244.12
        static let combinedBuriedMax: Int = 900
        static let separateBuriedMax: Int = 400
        static let cooHisException: Float = 1.60
        static let ocoHisException: Float = 1.60
        static let cysHisException: Float = 1.60
        static let cysCysException: Float = 3.60
        static let angularFactorMinimum: Float = 0.001

        // Exact proton bond lengths from temp/propka/propka/protonate.py.
        static let protonBondLengths: [String: Float] = [
            "N": 1.01,
            "O": 0.96,
            "S": 1.35,
        ]

        static let vanDerWaalsVolume: [String: Float] = [
            "C": 1.40,
            "C4": 2.64,
            "N": 1.06,
            "O": 1.00,
            "S": 1.66,
            "F": 0.90,
            "CL": 1.53,
            "P": 1.66,
        ]

        static let hydrogenBondCutoffs: [String: SIMD2<Float>] = [
            pairKey("COO", "COO"): SIMD2(2.5, 3.5),
            pairKey("COO", "ARG"): SIMD2(1.85, 2.85),
            pairKey("COO", "LYS"): SIMD2(2.85, 3.85),
            pairKey("COO", "HIS"): SIMD2(2.0, 3.0),
            pairKey("COO", "AMD"): SIMD2(2.0, 3.0),
            pairKey("COO", "TRP"): SIMD2(2.0, 3.0),
            pairKey("COO", "ROH"): SIMD2(2.65, 3.65),
            pairKey("COO", "TYR"): SIMD2(2.65, 3.65),
            pairKey("COO", "N+"): SIMD2(2.85, 3.85),
            pairKey("ARG", "CYS"): SIMD2(2.5, 4.0),
            pairKey("ARG", "TYR"): SIMD2(2.5, 4.0),
            pairKey("HIS", "AMD"): SIMD2(2.0, 3.0),
            pairKey("HIS", "TYR"): SIMD2(2.0, 3.0),
            pairKey("CYS", "HIS"): SIMD2(2.0, 3.0),
            pairKey("CYS", "CYS"): SIMD2(3.0, 5.0),
            pairKey("CYS", "TRP"): SIMD2(2.5, 3.5),
            pairKey("CYS", "ROH"): SIMD2(3.5, 4.5),
            pairKey("CYS", "AMD"): SIMD2(2.5, 3.5),
            pairKey("CYS", "TYR"): SIMD2(3.5, 4.5),
            pairKey("CYS", "N+"): SIMD2(3.0, 4.5),
            pairKey("TYR", "TYR"): SIMD2(3.5, 4.5),
            pairKey("TYR", "TRP"): SIMD2(2.5, 3.5),
            pairKey("TYR", "ROH"): SIMD2(3.5, 4.5),
            pairKey("TYR", "AMD"): SIMD2(2.5, 3.5),
            pairKey("TYR", "N+"): SIMD2(3.0, 4.5),
        ]

        // Exact backbone hydrogen-bond parameters from temp/propka/propka/propka.cfg.
        static let backboneNHHydrogenBondParameters: [String: (maxShift: Float, cutoffs: SIMD2<Float>)] = [
            "COO": (0.85, SIMD2(2.0, 3.0)),
            "CYS": (0.85, SIMD2(3.0, 4.0)),
            "TYR": (0.85, SIMD2(2.2, 3.2)),
        ]

        static let backboneCOHydrogenBondParameters: [String: (maxShift: Float, cutoffs: SIMD2<Float>)] = [
            "HIS": (0.85, SIMD2(2.0, 3.0)),
        ]

        // Protein-relevant subset of temp/propka/propka/propka.cfg base_list.
        static let baseGroupTypes: Set<String> = ["ARG", "LYS", "HIS", "N+"]

        static func pairKey(_ lhs: String, _ rhs: String) -> String {
            lhs < rhs ? "\(lhs)|\(rhs)" : "\(rhs)|\(lhs)"
        }
    }

    private static let siteDefinitions: [String: SiteDefinition] = [
        "ASP": SiteDefinition(residueName: "ASP", kind: .acid, groupType: "COO", modelPKa: 3.80, chargeSign: -1, siteAtoms: ["OD1", "OD2"], managedAtoms: ["OD1", "OD2"]),
        "GLU": SiteDefinition(residueName: "GLU", kind: .acid, groupType: "COO", modelPKa: 4.50, chargeSign: -1, siteAtoms: ["OE1", "OE2"], managedAtoms: ["OE1", "OE2"]),
        "CYS": SiteDefinition(residueName: "CYS", kind: .acid, groupType: "CYS", modelPKa: 9.00, chargeSign: -1, siteAtoms: ["SG"], managedAtoms: ["SG"]),
        "TYR": SiteDefinition(residueName: "TYR", kind: .acid, groupType: "TYR", modelPKa: 10.00, chargeSign: -1, siteAtoms: ["OH"], managedAtoms: ["OH"]),
        "HIS": SiteDefinition(residueName: "HIS", kind: .histidine, groupType: "HIS", modelPKa: 6.50, chargeSign: 1, siteAtoms: ["ND1", "NE2"], managedAtoms: ["ND1", "NE2"]),
        "LYS": SiteDefinition(residueName: "LYS", kind: .base, groupType: "LYS", modelPKa: 10.50, chargeSign: 1, siteAtoms: ["NZ"], managedAtoms: ["NZ"]),
        "ARG": SiteDefinition(residueName: "ARG", kind: .base, groupType: "ARG", modelPKa: 12.50, chargeSign: 1, siteAtoms: ["NE", "NH1", "NH2"], managedAtoms: ["NE", "NH1", "NH2"]),
    ]

    static func managedSideChainAtoms(for residue: String) -> Set<String> {
        siteDefinitions[residue]?.managedAtoms ?? []
    }

    static func predictResidueStates(
        atoms: [Atom],
        bonds: [Bond] = [],
        pH: Float = 7.4,
        useGPU: Bool = true
    ) -> [ResiduePrediction] {
        guard !atoms.isEmpty else { return [] }

        let residues = groupedResidues(from: atoms)
        let chainBounds = chainTerminalBounds(from: residues)

        // Precompute spatial grid and bond adjacency for O(1) lookups.
        // When GPU handles the 20 Å desolvation scan, the CPU spatial grid only serves
        // short-range (< 4 Å) queries, so 8 Å cells cut neighbor checks by ~16×.
        let grid = SpatialGrid(atoms: atoms, cellSize: useGPU ? 8.0 : PropkaConfig.desolvationCutoff)
        let adjacency = BondAdjacency(bonds: bonds, atomCount: atoms.count)

        // Cystines (SG–SG disulfide) carry no titratable proton.
        let disulfideCysteines = disulfideBondedCysteines(
            residues: residues, atoms: atoms, grid: grid, adjacency: adjacency
        )

        var snapshots: [SiteSnapshot] = []
        snapshots.reserveCapacity(residues.count + chainBounds.count * 2)

        for (key, indices) in residues {
            guard let definition = siteDefinitions[key.residueName],
                  !disulfideCysteines.contains(key),
                  let center = siteCenter(atomNames: definition.siteAtoms, residueIndices: indices, atoms: atoms) else {
                continue
            }
            snapshots.append(SiteSnapshot(
                key: key,
                definition: definition,
                center: center
            ))
        }

        for (chainID, bounds) in chainBounds {
            // A terminus capped by ACE/NME (or otherwise peptide-linked) is an amide, not NH3+/COO-.
            let nTermKey = ResidueKey(chainID: chainID, residueSeq: bounds.first.residueSeq,
                                      insertionCode: bounds.first.insertionCode, residueName: "*N-term*")
            let cTermKey = ResidueKey(chainID: chainID, residueSeq: bounds.last.residueSeq,
                                      insertionCode: bounds.last.insertionCode, residueName: "*C-term*")
            let nTermCapped = isPeptideLinked(
                atomName: "N", partnerElement: .C,
                residueIndices: residueIndices(for: nTermKey, residues: residues),
                atoms: atoms, grid: grid
            )
            let cTermCapped = isPeptideLinked(
                atomName: "C", partnerElement: .N,
                residueIndices: residueIndices(for: cTermKey, residues: residues),
                atoms: atoms, grid: grid
            )

            if !nTermCapped, let nCenter = terminusCenter(key: nTermKey, atomNames: ["N"], residues: residues, atoms: atoms) {
                snapshots.append(SiteSnapshot(
                    key: nTermKey,
                    definition: SiteDefinition(
                        residueName: "*N-term*",
                        kind: .nTerminus,
                        groupType: "N+",
                        modelPKa: PropkaConfig.nTermPKa,
                        chargeSign: 1,
                        siteAtoms: ["N"],
                        managedAtoms: ["N"]
                    ),
                    center: nCenter
                ))
            }

            if !cTermCapped, let cAtomName = preferredCTerminalAtomName(
                key: cTermKey,
                residues: residues,
                atoms: atoms
            ), let cCenter = terminusCenter(
                key: cTermKey,
                atomNames: [cAtomName],
                residues: residues,
                atoms: atoms
            ) {
                snapshots.append(SiteSnapshot(
                    key: cTermKey,
                    definition: SiteDefinition(
                        residueName: "*C-term*",
                        kind: .cTerminus,
                        groupType: "COO",
                        modelPKa: PropkaConfig.cTermPKa,
                        chargeSign: -1,
                        siteAtoms: [cAtomName],
                        managedAtoms: ["O", "OXT"]
                    ),
                    center: cCenter
                ))
            }
        }

        // Equal model pKa values are tie-broken by the pair order. Use residue order
        // before assigning pair contributions so repeated preparations agree.
        snapshots.sort(by: residueOrder)

        // Precompute per-snapshot residue indices.
        var snapshotResidueIndicesCache = [[Int]](repeating: [], count: snapshots.count)
        for (i, snapshot) in snapshots.enumerated() {
            snapshotResidueIndicesCache[i] = residueIndices(for: snapshot.key, residues: residues)
        }

        // Identify structural metal sites (without computing numVolume yet so GPU can batch them too).
        let metalIndicesAndCharges = findStructuralMetalIndices(atoms: atoms)

        // Compute burial counts (numVolume) and 1/r^4 desolvation volumes on Metal GPU when available,
        // falling back to exact CPU spatial-grid reference otherwise.
        var snapshotNumVolumeCache = [Int](repeating: 0, count: snapshots.count)
        var snapshotDesolvCache: [(volume: Float, buriedStrict: Int)]? = nil
        var metalSites: [StructuralMetalSite] = []

        if useGPU,
           snapshots.count >= 16,
           let gpu = protonationGPUContext(),
           let batched = computeBurialAndDesolvationGPU(
                snapshots: snapshots,
                snapshotResidueIndices: snapshotResidueIndicesCache,
                metalIndices: metalIndicesAndCharges.map(\.index),
                atoms: atoms,
                gpu: gpu
           ) {
            var desolvArr = [(volume: Float, buriedStrict: Int)]()
            desolvArr.reserveCapacity(snapshots.count)
            for i in 0..<snapshots.count {
                snapshotNumVolumeCache[i] = Int(batched[i].buriedInclusive)
                desolvArr.append((batched[i].desolvVolume, Int(batched[i].buriedStrict)))
            }
            snapshotDesolvCache = desolvArr
            metalSites.reserveCapacity(metalIndicesAndCharges.count)
            for (mi, item) in metalIndicesAndCharges.enumerated() {
                let res = batched[snapshots.count + mi]
                metalSites.append(StructuralMetalSite(
                    index: item.index,
                    position: atoms[item.index].position,
                    charge: item.charge,
                    numVolume: Int(res.buriedInclusive)
                ))
            }
        } else {
            // 4-wide NEON batched burial & desolvation across all titratable + metal sites
            var heavyOrigToDense = [Int32](repeating: -1, count: atoms.count)
            var ax: [Float] = [], ay: [Float] = [], az: [Float] = [], aVol: [Float] = []
            ax.reserveCapacity(atoms.count); ay.reserveCapacity(atoms.count)
            az.reserveCapacity(atoms.count); aVol.reserveCapacity(atoms.count)
            for (idx, atom) in atoms.enumerated() where atom.element != .H {
                heavyOrigToDense[idx] = Int32(ax.count)
                ax.append(atom.position.x); ay.append(atom.position.y); az.append(atom.position.z)
                let sym = atom.element.symbol.uppercased()
                let aName = normalize(atom.name)
                let vKey = (sym == "C" && aName != "CA" && aName != "C") ? "C4" : sym
                aVol.append(PropkaConfig.vanDerWaalsVolume[vKey, default: 1.0])
            }
            let totalSites = snapshots.count + metalIndicesAndCharges.count
            var sx = [Float](repeating: 0, count: totalSites)
            var sy = [Float](repeating: 0, count: totalSites)
            var sz = [Float](repeating: 0, count: totalSites)
            var skipOff = [Int32](repeating: 0, count: totalSites + 1)
            var skipAtoms: [Int32] = []
            skipAtoms.reserveCapacity(totalSites * 12)
            for i in 0..<snapshots.count {
                let c = snapshots[i].center
                sx[i] = c.x; sy[i] = c.y; sz[i] = c.z
                skipOff[i] = Int32(skipAtoms.count)
                for origIdx in snapshotResidueIndicesCache[i] {
                    if origIdx >= 0 && origIdx < heavyOrigToDense.count {
                        let dIdx = heavyOrigToDense[origIdx]
                        if dIdx >= 0 { skipAtoms.append(dIdx) }
                    }
                }
            }
            for (mi, item) in metalIndicesAndCharges.enumerated() {
                let si = snapshots.count + mi
                let c = atoms[item.index].position
                sx[si] = c.x; sy[si] = c.y; sz[si] = c.z
                skipOff[si] = Int32(skipAtoms.count)
                let dIdx = heavyOrigToDense[item.index]
                if dIdx >= 0 { skipAtoms.append(dIdx) }
            }
            skipOff[totalSites] = Int32(skipAtoms.count)
            if skipAtoms.isEmpty { skipAtoms.append(-1) }

            var outVol = [Float](repeating: 0, count: totalSites)
            var outBurS = [Int32](repeating: 0, count: totalSites)
            var outBurI = [Int32](repeating: 0, count: totalSites)
            if totalSites > 0 && !ax.isEmpty {
                druse_neon_propka_desolv_burial(
                    ax, ay, az, aVol, ax.count,
                    sx, sy, sz, totalSites,
                    skipOff, skipAtoms,
                    PropkaConfig.desolvationCutoff,
                    PropkaConfig.buriedCutoff,
                    PropkaConfig.minDistance,
                    &outVol, &outBurS, &outBurI
                )
            }
            var desolvArr = [(volume: Float, buriedStrict: Int)]()
            desolvArr.reserveCapacity(snapshots.count)
            for i in 0..<snapshots.count {
                snapshotNumVolumeCache[i] = Int(outBurI[i])
                desolvArr.append((outVol[i], Int(outBurS[i])))
            }
            snapshotDesolvCache = desolvArr
            metalSites.reserveCapacity(metalIndicesAndCharges.count)
            for (mi, item) in metalIndicesAndCharges.enumerated() {
                metalSites.append(StructuralMetalSite(
                    index: item.index,
                    position: atoms[item.index].position,
                    charge: item.charge,
                    numVolume: Int(outBurI[snapshots.count + mi])
                ))
            }
        }

        var hydrogenBondContributions: [ResidueKey: Float] = [:]
        var chargeContributions: [ResidueKey: Float] = [:]

        let coulombCutSq = PropkaConfig.coulombCutoff2 * PropkaConfig.coulombCutoff2
        for i in snapshots.indices {
            for j in 0..<i {
                let lhs = snapshots[i]
                let rhs = snapshots[j]

                // PROPKA only considers group pairs whose centers lie within the Coulomb
                // cutoff (determinants.set_determinants); this also bounds the buried
                // COO–HIS / CYS–HIS / CYS–CYS exception shifts to nearby pairs.
                guard simd_distance_squared(lhs.center, rhs.center) < coulombCutSq else { continue }

                let lhsResidueIndices = snapshotResidueIndicesCache[i]
                let rhsResidueIndices = snapshotResidueIndicesCache[j]
                let lhsNumVolume = snapshotNumVolumeCache[i]
                let rhsNumVolume = snapshotNumVolumeCache[j]

                if let hbond = pairwiseHydrogenBondContribution(
                    lhs: lhs,
                    lhsResidueIndices: lhsResidueIndices,
                    rhs: rhs,
                    rhsResidueIndices: rhsResidueIndices,
                    lhsNumVolume: lhsNumVolume,
                    rhsNumVolume: rhsNumVolume,
                    atoms: atoms,
                    bonds: bonds,
                    adjacency: adjacency
                ) {
                    hydrogenBondContributions[lhs.key, default: 0] += hbond.lhs
                    hydrogenBondContributions[rhs.key, default: 0] += hbond.rhs
                }

                if let electrostatic = pairwiseChargeContribution(
                    lhs: lhs,
                    rhs: rhs,
                    lhsNumVolume: lhsNumVolume,
                    rhsNumVolume: rhsNumVolume
                ) {
                    chargeContributions[lhs.key, default: 0] += electrostatic.lhs
                    chargeContributions[rhs.key, default: 0] += electrostatic.rhs
                }
            }
        }

        // Fixed positively charged structural metal ions (Zn, Ca, Mg, Fe, Mn, Cu, Co, Ni)
        // exert Coulombic pKa shifts (lowering pKa of both nearby acids and bases).
        if !metalSites.isEmpty {
            for (i, snapshot) in snapshots.enumerated() {
                let siteNumVol = snapshotNumVolumeCache[i]
                for metal in metalSites {
                    let distance = simd_distance(snapshot.center, metal.position)
                    guard distance <= PropkaConfig.coulombCutoff2 else { continue }
                    guard siteNumVol + metal.numVolume >= PropkaConfig.nmin else { continue }
                    let pairWeight = calculatePairWeight(
                        lhsNumVolume: siteNumVol,
                        rhsNumVolume: metal.numVolume
                    )
                    let shift = -Float(metal.charge) * coulombEnergy(distance: distance, weight: pairWeight)
                    chargeContributions[snapshot.key, default: 0] += shift
                }
            }
        }

        if !bonds.isEmpty {
            let environment = HydrogenBondEnvironment(residues: residues, atoms: atoms)
            for (i, snapshot) in snapshots.enumerated() {
                let snapshotResidueIndices = snapshotResidueIndicesCache[i]
                let contribution = environmentalHydrogenBondContribution(
                    for: snapshot,
                    residueIndices: snapshotResidueIndices,
                    environment: environment,
                    atoms: atoms,
                    bonds: bonds,
                    adjacency: adjacency
                )
                if abs(contribution) > 0.0001 {
                    hydrogenBondContributions[snapshot.key, default: 0] += contribution
                }
            }
        }

        var predictions: [ResiduePrediction] = []
        predictions.reserveCapacity(snapshots.count)

        for (i, snapshot) in snapshots.enumerated() {
            let residueIndices = snapshotResidueIndicesCache[i]
            let precomp = snapshotDesolvCache?[i] ?? (volume: 0, buriedStrict: 0)
            let burial = desolvationContributionFromPrecomputed(
                volume: precomp.volume,
                buriedHeavyAtomCount: precomp.buriedStrict,
                chargeSign: snapshot.definition.chargeSign,
                kind: snapshot.definition.kind
            )
            let hbond = hydrogenBondContributions[snapshot.key, default: 0]
            let charge = chargeContributions[snapshot.key, default: 0]
            let shiftedPKa = snapshot.definition.modelPKa + burial + hbond + charge
            let metalBound = metalBoundSiteAtoms(
                for: snapshot,
                indices: residueIndices,
                atoms: atoms,
                grid: grid,
                adjacency: adjacency
            )
            let state = determineState(
                for: snapshot,
                shiftedPKa: shiftedPKa,
                metalBound: metalBound,
                pH: pH,
                residueIndices: residueIndices,
                atoms: atoms,
                grid: grid
            )
            let atomFormalCharges = formalCharges(
                for: snapshot,
                state: state,
                residueIndices: residueIndices,
                atoms: atoms
            )
            let hydrogens = hydrogenCounts(
                for: snapshot,
                state: state,
                residueIndices: residueIndices,
                atoms: atoms
            )

            predictions.append(ResiduePrediction(
                chainID: snapshot.key.chainID,
                residueSeq: snapshot.key.residueSeq,
                insertionCode: snapshot.key.insertionCode,
                residueName: snapshot.key.residueName,
                chemicalKind: snapshot.definition.kind,
                state: state,
                modelPKa: snapshot.definition.modelPKa,
                shiftedPKa: shiftedPKa,
                burialContribution: burial,
                hydrogenBondContribution: hbond,
                chargeContribution: charge,
                managedAtomNames: snapshot.definition.managedAtoms,
                atomFormalCharges: atomFormalCharges,
                hydrogenCounts: hydrogens, metalBoundAtoms: metalBound
            ))
        }

        return predictions
    }

    static func applyProtonation(
        atoms: [Atom],
        bonds: [Bond] = [],
        pH: Float = 7.4
    ) -> [Atom] {
        applyProtonation(atoms: atoms, predictions: predictResidueStates(atoms: atoms, bonds: bonds, pH: pH))
    }

    static func applyProtonation(atoms: [Atom], predictions: [ResiduePrediction]) -> [Atom] {
        let keyedPredictions = Dictionary(uniqueKeysWithValues: predictions.map {
            (ResidueKey(prediction: $0), $0)
        })

        return atoms.map { atom in
            let atomName = normalize(atom.name)
            let directKey = ResidueKey(atom: atom, residueName: normalize(atom.residueName))
            let nTermKey = ResidueKey(atom: atom, residueName: "*N-term*")
            let cTermKey = ResidueKey(atom: atom, residueName: "*C-term*")

            for key in [directKey, nTermKey, cTermKey] {
                guard let prediction = keyedPredictions[key],
                      prediction.managedAtomNames.contains(atomName) else {
                    continue
                }

                let formalCharge = prediction.atomFormalCharges[atomName] ?? 0
                var updated = atom
                updated.formalCharge = formalCharge
                updated.charge = Float(formalCharge)
                return updated
            }

            return ProteinPreparation.withMetalIonCharge(atom)
        }
    }

    private static func groupedResidues(from atoms: [Atom]) -> [ResidueKey: [Int]] {
        var grouped: [ResidueKey: [Int]] = [:]
        for index in atoms.indices {
            let atom = atoms[index]
            guard !atom.isHetAtom || atom.residueName == "ACE" || atom.residueName == "NME" else { continue }
            let key = ResidueKey(atom: atom, residueName: normalize(atom.residueName))
            grouped[key, default: []].append(index)
        }
        return grouped
    }

    private static func chainTerminalBounds(from residues: [ResidueKey: [Int]]) -> [String: (first: ResiduePosition, last: ResiduePosition)] {
        // Follow the polymer's file order within an author sequence number.
        // Insertion codes need not increase from the N- to the C-terminus.
        let ordered = residues.filter { $0.key.residueName != "ACE" && $0.key.residueName != "NME" }
            .sorted { lhs, rhs in
                if lhs.key.residueSeq != rhs.key.residueSeq { return lhs.key.residueSeq < rhs.key.residueSeq }
                return lhs.value[0] < rhs.value[0]
            }
        var bounds: [String: (first: ResiduePosition, last: ResiduePosition)] = [:]
        for (key, _) in ordered {
            bounds[key.chainID] = (bounds[key.chainID]?.first ?? key.position, key.position)
        }
        return bounds
    }

    /// Atom indices of the (non-terminal-pseudo) residue at a terminus key's position.
    private static func residueAt(
        _ key: ResidueKey,
        residues: [ResidueKey: [Int]]
    ) -> [(key: ResidueKey, value: [Int])] {
        residues.filter {
            $0.key.chainID == key.chainID &&
            $0.key.position == key.position &&
            $0.key.residueName != "ACE" && $0.key.residueName != "NME"
        }.map { (key: $0.key, value: $0.value) }
    }

    private static func residueIndices(
        for key: ResidueKey,
        residues: [ResidueKey: [Int]]
    ) -> [Int] {
        if let indices = residues[key] {
            return indices
        }
        if key.residueName.hasPrefix("*") {
            return residueAt(key, residues: residues).first?.value ?? []
        }
        return []
    }

    private static func siteCenter(
        atomNames: [String],
        residueIndices: [Int],
        atoms: [Atom]
    ) -> SIMD3<Float>? {
        let wanted = Set(atomNames.map(normalize))
        let positions = residueIndices.compactMap { index -> SIMD3<Float>? in
            let atom = atoms[index]
            return wanted.contains(normalize(atom.name)) ? atom.position : nil
        }
        guard !positions.isEmpty else { return nil }
        return positions.reduce(SIMD3<Float>.zero, +) / Float(positions.count)
    }

    private static func terminusCenter(
        key: ResidueKey,
        atomNames: [String],
        residues: [ResidueKey: [Int]],
        atoms: [Atom]
    ) -> SIMD3<Float>? {
        for (_, indices) in residueAt(key, residues: residues) {
            if let center = siteCenter(atomNames: atomNames, residueIndices: indices, atoms: atoms) {
                return center
            }
        }
        return nil
    }

    private static func preferredCTerminalAtomName(
        key: ResidueKey,
        residues: [ResidueKey: [Int]],
        atoms: [Atom]
    ) -> String? {
        let residueIndices = residueAt(key, residues: residues).first?.value ?? []
        let atomNames = Set(residueIndices.map { normalize(atoms[$0].name) })
        if atomNames.contains("OXT") { return "OXT" }
        if atomNames.contains("O") { return "O" }
        return nil
    }

    /// Maximum S–S distance for a disulfide bond, aligned with BondPerception (2 * r_cov(S) * 1.3 ≈ 2.73 Å).
    private static let disulfideCutoff: Float = 2.73

    /// Cysteines whose SG is bonded to another cysteine's SG (explicitly or within disulfideCutoff).
    private static func disulfideBondedCysteines(
        residues: [ResidueKey: [Int]],
        atoms: [Atom],
        grid: SpatialGrid,
        adjacency: BondAdjacency
    ) -> Set<ResidueKey> {
        var sulfurOwners: [Int: ResidueKey] = [:]
        for (key, indices) in residues where key.residueName == "CYS" {
            for index in indices where normalize(atoms[index].name) == "SG" {
                sulfurOwners[index] = key
            }
        }

        var bonded = Set<ResidueKey>()
        for (sulfurIndex, key) in sulfurOwners {
            if adjacency.bonded(to: sulfurIndex).contains(where: { partner in
                sulfurOwners[partner].map { $0 != key } ?? false
            }) {
                bonded.insert(key)
                continue
            }
            let partners = grid.query(center: atoms[sulfurIndex].position, radius: disulfideCutoff, atoms: atoms)
            if partners.contains(where: { partner in sulfurOwners[partner].map { $0 != key } ?? false }) {
                bonded.insert(key)
            }
        }
        return bonded
    }

    private struct StructuralMetalSite {
        let index: Int
        let position: SIMD3<Float>
        let charge: Int
        let numVolume: Int
    }

    private static func findStructuralMetalIndices(atoms: [Atom]) -> [(index: Int, charge: Int)] {
        let divalentMetals: Set<Element> = [.Zn, .Ca, .Mg, .Fe, .Mn, .Cu, .Co, .Ni]
        var result: [(index: Int, charge: Int)] = []
        for (index, atom) in atoms.enumerated() {
            guard divalentMetals.contains(atom.element) else { continue }
            let charge = atom.formalCharge > 0 ? atom.formalCharge : 2
            result.append((index: index, charge: charge))
        }
        return result
    }

    // MARK: - Metal GPU Burial & Desolvation

    private struct ProtonationGPUContext {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pipeline: MTLComputePipelineState
    }

    private static let gpuLock = NSLock()
    private nonisolated(unsafe) static var cachedGPU: ProtonationGPUContext?
    private nonisolated(unsafe) static var gpuInitialized = false

    private static func protonationGPUContext() -> ProtonationGPUContext? {
        gpuLock.lock()
        defer { gpuLock.unlock() }
        if gpuInitialized { return cachedGPU }
        gpuInitialized = true
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let fn = library.makeFunction(name: "computeProtonationBurialAndDesolvation"),
              let pipeline = try? device.makeComputePipelineState(function: fn) else {
            return nil
        }
        let ctx = ProtonationGPUContext(device: device, queue: queue, pipeline: pipeline)
        cachedGPU = ctx
        return ctx
    }

    private static func propkaVdwVolume(for atom: Atom) -> Float {
        switch atom.element {
        case .C:
            let trimmed = atom.name.trimmingCharacters(in: .whitespaces)
            if trimmed == "CA" || trimmed == "C" || trimmed == "ca" || trimmed == "c" {
                return 1.40
            }
            return 2.64
        case .N:  return 1.06
        case .O:  return 1.00
        case .S:  return 1.66
        case .F:  return 0.90
        case .Cl: return 1.53
        case .P:  return 1.66
        default:  return 1.00
        }
    }

    private static func computeBurialAndDesolvationGPU(
        snapshots: [SiteSnapshot],
        snapshotResidueIndices: [[Int]],
        metalIndices: [Int],
        atoms: [Atom],
        gpu: ProtonationGPUContext
    ) -> [ProtonationSiteResult]? {
        let totalSites = snapshots.count + metalIndices.count
        guard totalSites > 0 else { return [] }

        // Stamp each site's exact residueIndices onto an atom-indexed tag array (exact match to residueSet).
        var atomResTag = [Int32](repeating: -1, count: atoms.count)
        var firstIdxToTag: [Int: Int32] = [:]
        firstIdxToTag.reserveCapacity(totalSites)
        var nextTag: Int32 = 0
        var siteQueries = [ProtonationSiteQuery]()
        siteQueries.reserveCapacity(totalSites)

        for (i, snapshot) in snapshots.enumerated() {
            let indices = snapshotResidueIndices[i]
            let tag: Int32
            if let first = indices.first {
                if let existing = firstIdxToTag[first] {
                    tag = existing
                } else {
                    tag = nextTag
                    nextTag += 1
                    firstIdxToTag[first] = tag
                    for idx in indices where idx < atoms.count {
                        atomResTag[idx] = tag
                    }
                }
            } else {
                tag = -2
            }
            siteQueries.append(ProtonationSiteQuery(
                center: snapshot.center,
                residueId: tag,
                _pad0: 0, _pad1: 0, _pad2: 0
            ))
        }

        for metalIdx in metalIndices {
            let tag = nextTag
            nextTag += 1
            if metalIdx < atoms.count {
                atomResTag[metalIdx] = tag
            }
            siteQueries.append(ProtonationSiteQuery(
                center: atoms[metalIdx].position,
                residueId: tag,
                _pad0: 0, _pad1: 0, _pad2: 0
            ))
        }

        var heavyAtoms = [ProtonationHeavyAtom]()
        heavyAtoms.reserveCapacity(atoms.count)
        for (idx, atom) in atoms.enumerated() where atom.element != .H {
            heavyAtoms.append(ProtonationHeavyAtom(
                position: atom.position,
                vdwVolume: propkaVdwVolume(for: atom),
                residueId: atomResTag[idx],
                _pad0: 0, _pad1: 0, _pad2: 0
            ))
        }
        guard !heavyAtoms.isEmpty else { return nil }

        var params = ProtonationParams(
            numSites: UInt32(totalSites),
            numHeavyAtoms: UInt32(heavyAtoms.count),
            desolvCutoffSq: PropkaConfig.desolvationCutoff * PropkaConfig.desolvationCutoff,
            buriedCutoffSq: PropkaConfig.buriedCutoff * PropkaConfig.buriedCutoff,
            minDistFourth: powf(PropkaConfig.minDistance, 4),
            _pad0: 0, _pad1: 0, _pad2: 0
        )

        guard let siteBuf = gpu.device.makeBuffer(
                bytes: &siteQueries,
                length: totalSites * MemoryLayout<ProtonationSiteQuery>.stride,
                options: .storageModeShared),
              let atomBuf = gpu.device.makeBuffer(
                bytes: &heavyAtoms,
                length: heavyAtoms.count * MemoryLayout<ProtonationHeavyAtom>.stride,
                options: .storageModeShared),
              let resultBuf = gpu.device.makeBuffer(
                length: totalSites * MemoryLayout<ProtonationSiteResult>.stride,
                options: .storageModeShared),
              let cmdBuf = gpu.queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else {
            return nil
        }

        enc.setComputePipelineState(gpu.pipeline)
        enc.setBuffer(siteBuf, offset: 0, index: 0)
        enc.setBuffer(atomBuf, offset: 0, index: 1)
        enc.setBuffer(resultBuf, offset: 0, index: 2)
        enc.setBytes(&params, length: MemoryLayout<ProtonationParams>.stride, index: 3)

        let tgWidth = min(128, gpu.pipeline.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreadgroups(
            MTLSize(width: totalSites, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else { return nil }

        let ptr = resultBuf.contents().bindMemory(to: ProtonationSiteResult.self, capacity: totalSites)
        return Array(UnsafeBufferPointer(start: ptr, count: totalSites))
    }

    private static func desolvationContributionFromPrecomputed(
        volume: Float,
        buriedHeavyAtomCount: Int,
        chargeSign: Int,
        kind: ChemicalKind
    ) -> Float {
        let weight = calculateWeight(numVolume: buriedHeavyAtomCount)
        let scaleFactor = 1.0 - (1.0 - PropkaConfig.desolvationSurfaceScalingFactor) * (1.0 - weight)
        let volumeAfterAllowance = max(0, volume - PropkaConfig.desolvationAllowance)
        let contribution = Float(chargeSign) * PropkaConfig.desolvationPrefactor * volumeAfterAllowance * scaleFactor
        switch kind {
        case .acid, .base, .histidine, .nTerminus, .cTerminus:
            return contribution
        }
    }

    /// True when the residue's `atomName` (backbone N or C) is within peptide-bond
    /// distance of a `partnerElement` atom from another residue, e.g. an ACE/NME cap.
    private static func isPeptideLinked(
        atomName: String,
        partnerElement: Element,
        residueIndices: [Int],
        atoms: [Atom],
        grid: SpatialGrid
    ) -> Bool {
        guard let atomIndex = residueIndices.first(where: { normalize(atoms[$0].name) == atomName }) else {
            return false
        }
        let residueSet = Set(residueIndices)
        return grid.query(center: atoms[atomIndex].position, radius: 1.8, atoms: atoms).contains { other in
            !residueSet.contains(other) && atoms[other].element == partnerElement
        }
    }

    private static func calculateWeight(numVolume: Int) -> Float {
        let raw = Float(numVolume - PropkaConfig.nmin) / Float(PropkaConfig.nmax - PropkaConfig.nmin)
        return min(1, max(0, raw))
    }

    private static func calculatePairWeight(lhsNumVolume: Int, rhsNumVolume: Int) -> Float {
        let raw = Float(lhsNumVolume + rhsNumVolume - 2 * PropkaConfig.nmin) / Float(2 * (PropkaConfig.nmax - PropkaConfig.nmin))
        return min(1, max(0, raw))
    }

    private static func pairwiseHydrogenBondContribution(
        lhs: SiteSnapshot,
        lhsResidueIndices: [Int],
        rhs: SiteSnapshot,
        rhsResidueIndices: [Int],
        lhsNumVolume: Int,
        rhsNumVolume: Int,
        atoms: [Atom],
        bonds: [Bond],
        adjacency: BondAdjacency
    ) -> (lhs: Float, rhs: Float)? {
        guard let cutoff = hydrogenBondCutoff(lhsType: lhs.definition.groupType, rhsType: rhs.definition.groupType),
              let value = pairwiseHydrogenBondValue(
                lhs: lhs,
                lhsResidueIndices: lhsResidueIndices,
                rhs: rhs,
                rhsResidueIndices: rhsResidueIndices,
                lhsNumVolume: lhsNumVolume,
                rhsNumVolume: rhsNumVolume,
                cutoffs: cutoff,
                atoms: atoms,
                bonds: bonds,
                adjacency: adjacency
              ),
              value > 0 else {
            return nil
        }

        let lhsCharge = lhs.definition.chargeSign
        let rhsCharge = rhs.definition.chargeSign

        if lhsCharge == rhsCharge {
            if lhs.definition.modelPKa < rhs.definition.modelPKa {
                return (-value, value)
            }
            return (value, -value)
        }

        return (value * Float(lhsCharge), value * Float(rhsCharge))
    }

    private static func pairwiseChargeContribution(
        lhs: SiteSnapshot,
        rhs: SiteSnapshot,
        lhsNumVolume: Int,
        rhsNumVolume: Int
    ) -> (lhs: Float, rhs: Float)? {
        guard lhsNumVolume + rhsNumVolume >= PropkaConfig.nmin else { return nil }

        let distance = simd_distance(lhs.center, rhs.center)
        guard distance <= PropkaConfig.coulombCutoff2 else { return nil }

        let value = coulombEnergy(distance: distance, weight: calculatePairWeight(lhsNumVolume: lhsNumVolume, rhsNumVolume: rhsNumVolume))
        let lhsCharge = lhs.definition.chargeSign
        let rhsCharge = rhs.definition.chargeSign

        if lhsCharge < 0 && rhsCharge < 0 {
            if lhs.definition.modelPKa > rhs.definition.modelPKa {
                return (value, 0)
            }
            return (0, value)
        }

        if lhsCharge > 0 && rhsCharge > 0 {
            if lhs.definition.modelPKa < rhs.definition.modelPKa {
                return (-value, 0)
            }
            return (0, -value)
        }

        return (value * Float(lhsCharge), value * Float(rhsCharge))
    }

    private static func hydrogenBondCutoff(lhsType: String, rhsType: String) -> SIMD2<Float>? {
        PropkaConfig.hydrogenBondCutoffs[PropkaConfig.pairKey(lhsType, rhsType)]
    }

    private struct NeutralHydrogenBondGroup {
        let groupType: String
        let acidHeavyAtoms: [String]
        let acidHydrogenParents: [String]
        let baseHeavyAtoms: [String]
    }

    private struct InteractionAtom {
        let identifier: String
        let position: SIMD3<Float>
        let element: Element
        let bondedHeavyPosition: SIMD3<Float>?
    }

    private struct InteractionPair {
        let lhs: InteractionAtom
        let rhs: InteractionAtom
        let distance: Float
        let angleFactor: Float
    }

    /// Neutral H-bonding side chains and backbone N/O positions, collected once per
    /// prediction with a coarse spatial cell index (16 Å cells) so per-site queries
    /// visit only local 3×3×3 cells instead of scanning all residues linearly.
    private struct HydrogenBondEnvironment {
        struct SideChain {
            let key: ResidueKey
            let group: NeutralHydrogenBondGroup
            let residueIndices: [Int]
            let center: SIMD3<Float>
        }

        struct Backbone {
            let key: ResidueKey
            let residueIndices: [Int]
            let nitrogen: SIMD3<Float>?
            let oxygen: SIMD3<Float>?
        }

        private struct PointGrid {
            let origin: SIMD3<Float>
            let invCellSize: Float
            let nx: Int
            let ny: Int
            let nz: Int
            let cells: [[Int]]

            init(positions: [SIMD3<Float>], cellSize: Float = 16.0) {
                guard !positions.isEmpty else {
                    self.origin = .zero; self.invCellSize = 1.0 / cellSize
                    self.nx = 0; self.ny = 0; self.nz = 0; self.cells = []
                    return
                }
                var lo = positions[0], hi = positions[0]
                for p in positions {
                    lo = simd_min(lo, p); hi = simd_max(hi, p)
                }
                let origin = lo - SIMD3<Float>(repeating: 1.0)
                let extent = (hi - origin) + SIMD3<Float>(repeating: 1.0)
                let inv = 1.0 / cellSize
                let nx = max(1, Int(ceilf(extent.x * inv)))
                let ny = max(1, Int(ceilf(extent.y * inv)))
                let nz = max(1, Int(ceilf(extent.z * inv)))
                var cells = [[Int]](repeating: [], count: nx * ny * nz)
                for (i, p) in positions.enumerated() {
                    let rel = (p - origin) * inv
                    let cx = min(nx - 1, max(0, Int(floorf(rel.x))))
                    let cy = min(ny - 1, max(0, Int(floorf(rel.y))))
                    let cz = min(nz - 1, max(0, Int(floorf(rel.z))))
                    cells[(cz * ny + cy) * nx + cx].append(i)
                }
                self.origin = origin; self.invCellSize = inv
                self.nx = nx; self.ny = ny; self.nz = nz; self.cells = cells
            }

            func forEachNearby(center: SIMD3<Float>, body: (Int) -> Void) {
                guard nx > 0 else { return }
                let rel = (center - origin) * invCellSize
                let cx = min(nx - 1, max(0, Int(floorf(rel.x))))
                let cy = min(ny - 1, max(0, Int(floorf(rel.y))))
                let cz = min(nz - 1, max(0, Int(floorf(rel.z))))
                let x0 = max(0, cx - 1), x1 = min(nx - 1, cx + 1)
                let y0 = max(0, cy - 1), y1 = min(ny - 1, cy + 1)
                let z0 = max(0, cz - 1), z1 = min(nz - 1, cz + 1)
                for gz in z0...z1 {
                    let zOff = gz * ny
                    for gy in y0...y1 {
                        let yzOff = (zOff + gy) * nx
                        for gx in x0...x1 {
                            for idx in cells[yzOff + gx] {
                                body(idx)
                            }
                        }
                    }
                }
            }
        }

        let sideChains: [SideChain]
        let backbones: [Backbone]
        private let sideChainGrid: PointGrid
        private let backboneGrid: PointGrid

        init(residues: [ResidueKey: [Int]], atoms: [Atom]) {
            var sideChains: [SideChain] = []
            var backbones: [Backbone] = []
            var bbPositions: [SIMD3<Float>] = []
            for (key, indices) in residues {
                // A group whose named heavy atoms are all missing has no interaction atoms.
                if let group = Protonation.neutralHydrogenBondGroup(for: key.residueName),
                   let center = Protonation.siteCenter(
                    atomNames: group.acidHeavyAtoms + group.baseHeavyAtoms,
                    residueIndices: indices,
                    atoms: atoms
                   ) {
                    sideChains.append(SideChain(key: key, group: group, residueIndices: indices, center: center))
                }
                if Protonation.isBackboneResidue(key.residueName) {
                    var nitrogen: SIMD3<Float>?
                    var oxygen: SIMD3<Float>?
                    for index in indices {
                        switch Protonation.normalize(atoms[index].name) {
                        case "N": nitrogen = nitrogen ?? atoms[index].position
                        case "O": oxygen = oxygen ?? atoms[index].position
                        default: break
                        }
                    }
                    if let anchor = nitrogen ?? oxygen {
                        backbones.append(Backbone(key: key, residueIndices: indices, nitrogen: nitrogen, oxygen: oxygen))
                        bbPositions.append(anchor)
                    }
                }
            }
            self.sideChains = sideChains
            self.backbones = backbones
            // Cell size 16 Å > max prune distance (5.0 + 10.0 = 15.0 Å for sidechains, 4.0 + 8.0 + ~3.5 N-O offset = 15.5 Å for backbones).
            self.sideChainGrid = PointGrid(positions: sideChains.map(\.center), cellSize: 16.0)
            self.backboneGrid = PointGrid(positions: bbPositions, cellSize: 16.0)
        }

        func forEachNearbySideChain(center: SIMD3<Float>, body: (SideChain) -> Void) {
            sideChainGrid.forEachNearby(center: center) { body(sideChains[$0]) }
        }

        func forEachNearbyBackbone(center: SIMD3<Float>, body: (Backbone) -> Void) {
            backboneGrid.forEachNearby(center: center) { body(backbones[$0]) }
        }
    }

    private static func environmentalHydrogenBondContribution(
        for snapshot: SiteSnapshot,
        residueIndices: [Int],
        environment: HydrogenBondEnvironment,
        atoms: [Atom],
        bonds: [Bond],
        adjacency: BondAdjacency
    ) -> Float {
        var contribution: Float = 0

        // Precompute snapshot interaction atoms per unique group type to avoid recomputation.
        var snapshotAtomsCache: [String: [InteractionAtom]] = [:]

        environment.forEachNearbySideChain(center: snapshot.center) { sideChain in
            let environmentGroup = sideChain.group
            let environmentResidueIndices = sideChain.residueIndices
            guard sideChain.key != snapshot.key,
                  let cutoffs = hydrogenBondCutoff(
                    lhsType: snapshot.definition.groupType,
                    rhsType: environmentGroup.groupType
                  ) else {
                return
            }

            // Early distance pruning: skip residues whose centers are too far apart.
            // Max cutoff across all pair types is ~5 Å; residue atoms are typically within ~5 Å of center.
            if simd_distance(snapshot.center, sideChain.center) > cutoffs.y + 10.0 {
                return
            }

            let snapshotAtoms = snapshotAtomsCache[environmentGroup.groupType] ?? {
                let result = interactionAtoms(
                    for: snapshot,
                    residueIndices: residueIndices,
                    atoms: atoms,
                    bonds: bonds,
                    interactingWith: environmentGroup.groupType,
                    adjacency: adjacency
                )
                snapshotAtomsCache[environmentGroup.groupType] = result
                return result
            }()
            let environmentAtoms = interactionAtoms(
                for: environmentGroup,
                residueIndices: environmentResidueIndices,
                atoms: atoms,
                bonds: bonds,
                interactingWith: snapshot.definition.groupType,
                adjacency: adjacency
            )

            if let interaction = bestInteraction(
                lhsAtoms: snapshotAtoms,
                lhsGroupType: snapshot.definition.groupType,
                rhsAtoms: environmentAtoms,
                rhsGroupType: environmentGroup.groupType
            ), interaction.distance < cutoffs.y {
                contribution += Float(snapshot.definition.chargeSign) * hydrogenBondEnergy(
                    distance: interaction.distance,
                    maxShift: PropkaConfig.sidechainInteraction,
                    cutoffs: cutoffs,
                    angleFactor: interaction.angleFactor
                )
            }
        }

        contribution += backboneHydrogenBondContribution(
            for: snapshot,
            residueIndices: residueIndices,
            environment: environment,
            atoms: atoms,
            bonds: bonds,
            adjacency: adjacency
        )

        return contribution
    }

    private static func neutralHydrogenBondGroup(for residueName: String) -> NeutralHydrogenBondGroup? {
        switch residueName {
        case "SER":
            return NeutralHydrogenBondGroup(
                groupType: "ROH",
                acidHeavyAtoms: ["OG"],
                acidHydrogenParents: [],
                baseHeavyAtoms: ["OG"]
            )
        case "THR":
            return NeutralHydrogenBondGroup(
                groupType: "ROH",
                acidHeavyAtoms: ["OG1"],
                acidHydrogenParents: [],
                baseHeavyAtoms: ["OG1"]
            )
        case "ASN":
            return NeutralHydrogenBondGroup(
                groupType: "AMD",
                acidHeavyAtoms: ["ND2"],
                acidHydrogenParents: ["ND2"],
                baseHeavyAtoms: ["OD1"]
            )
        case "GLN":
            return NeutralHydrogenBondGroup(
                groupType: "AMD",
                acidHeavyAtoms: ["NE2"],
                acidHydrogenParents: ["NE2"],
                baseHeavyAtoms: ["OE1"]
            )
        case "TRP":
            return NeutralHydrogenBondGroup(
                groupType: "TRP",
                acidHeavyAtoms: ["NE1"],
                acidHydrogenParents: ["NE1"],
                baseHeavyAtoms: ["NE1"]
            )
        default:
            return nil
        }
    }

    private static func backboneHydrogenBondContribution(
        for snapshot: SiteSnapshot,
        residueIndices: [Int],
        environment: HydrogenBondEnvironment,
        atoms: [Atom],
        bonds: [Bond],
        adjacency: BondAdjacency
    ) -> Float {
        var contribution: Float = 0

        if let parameters = PropkaConfig.backboneNHHydrogenBondParameters[snapshot.definition.groupType] {
            let backboneGroup = NeutralHydrogenBondGroup(
                groupType: "BBN",
                acidHeavyAtoms: ["N"],
                acidHydrogenParents: ["N"],
                baseHeavyAtoms: ["N"]
            )

            // Precompute snapshot atoms once outside the loop (same for all backbone residues).
            let snapshotAtoms = interactionAtoms(
                for: snapshot,
                residueIndices: residueIndices,
                atoms: atoms,
                bonds: bonds,
                interactingWith: backboneGroup.groupType,
                adjacency: adjacency
            )

            // Distance threshold for early pruning: cutoff + margin for atom offset from center.
            let bbNHPruneDistance = parameters.cutoffs.y + 8.0

            environment.forEachNearbyBackbone(center: snapshot.center) { backbone in
                let backboneResidueIndices = backbone.residueIndices
                // Early distance pruning using backbone N position (no N, no interaction atoms).
                guard backbone.key != snapshot.key,
                      backbone.key.residueName != "PRO",
                      let nitrogen = backbone.nitrogen,
                      simd_distance(snapshot.center, nitrogen) <= bbNHPruneDistance else {
                    return
                }

                let backboneAtoms = interactionAtoms(
                    for: backboneGroup,
                    residueIndices: backboneResidueIndices,
                    atoms: atoms,
                    bonds: bonds,
                    interactingWith: snapshot.definition.groupType,
                    adjacency: adjacency
                )

                guard let interaction = bestInteraction(
                    lhsAtoms: snapshotAtoms,
                    lhsGroupType: snapshot.definition.groupType,
                    rhsAtoms: backboneAtoms,
                    rhsGroupType: backboneGroup.groupType
                ), interaction.distance < parameters.cutoffs.y else {
                    return
                }

                contribution += Float(snapshot.definition.chargeSign) * hydrogenBondEnergy(
                    distance: interaction.distance,
                    maxShift: parameters.maxShift,
                    cutoffs: parameters.cutoffs,
                    angleFactor: interaction.angleFactor
                )
            }
        }

        if snapshot.definition.groupType == "HIS",
           let parameters = PropkaConfig.backboneCOHydrogenBondParameters[snapshot.definition.groupType] {
            let backboneGroup = NeutralHydrogenBondGroup(
                groupType: "BBC",
                acidHeavyAtoms: ["O"],
                acidHydrogenParents: [],
                baseHeavyAtoms: ["O"]
            )

            // Precompute snapshot atoms once outside the loop.
            let snapshotAtoms = interactionAtoms(
                for: snapshot,
                residueIndices: residueIndices,
                atoms: atoms,
                bonds: bonds,
                interactingWith: backboneGroup.groupType,
                adjacency: adjacency
            )

            let bbCOPruneDistance = parameters.cutoffs.y + 8.0

            environment.forEachNearbyBackbone(center: snapshot.center) { backbone in
                let backboneResidueIndices = backbone.residueIndices
                // Early distance pruning using backbone O position (no O, no interaction atoms).
                guard backbone.key != snapshot.key,
                      let oxygen = backbone.oxygen,
                      simd_distance(snapshot.center, oxygen) <= bbCOPruneDistance else {
                    return
                }

                let backboneAtoms = interactionAtoms(
                    for: backboneGroup,
                    residueIndices: backboneResidueIndices,
                    atoms: atoms,
                    bonds: bonds,
                    interactingWith: snapshot.definition.groupType,
                    adjacency: adjacency
                )

                guard let interaction = bestInteraction(
                    lhsAtoms: snapshotAtoms,
                    lhsGroupType: snapshot.definition.groupType,
                    rhsAtoms: backboneAtoms,
                    rhsGroupType: backboneGroup.groupType
                ), interaction.distance < parameters.cutoffs.y else {
                    return
                }

                contribution += Float(snapshot.definition.chargeSign) * hydrogenBondEnergy(
                    distance: interaction.distance,
                    maxShift: parameters.maxShift,
                    cutoffs: parameters.cutoffs,
                    angleFactor: interaction.angleFactor
                )
            }
        }

        return contribution
    }

    private static func pairwiseHydrogenBondValue(
        lhs: SiteSnapshot,
        lhsResidueIndices: [Int],
        rhs: SiteSnapshot,
        rhsResidueIndices: [Int],
        lhsNumVolume: Int,
        rhsNumVolume: Int,
        cutoffs: SIMD2<Float>,
        atoms: [Atom],
        bonds: [Bond],
        adjacency: BondAdjacency
    ) -> Float? {
        if let exceptionValue = exceptionalHydrogenBondValue(
            lhs: lhs,
            lhsResidueIndices: lhsResidueIndices,
            rhs: rhs,
            rhsResidueIndices: rhsResidueIndices,
            lhsNumVolume: lhsNumVolume,
            rhsNumVolume: rhsNumVolume,
            cutoffs: cutoffs,
            atoms: atoms,
            bonds: bonds,
            adjacency: adjacency
        ) {
            return exceptionValue
        }

        let lhsAtoms = interactionAtoms(
            for: lhs,
            residueIndices: lhsResidueIndices,
            atoms: atoms,
            bonds: bonds,
            interactingWith: rhs.definition.groupType,
            adjacency: adjacency
        )
        let rhsAtoms = interactionAtoms(
            for: rhs,
            residueIndices: rhsResidueIndices,
            atoms: atoms,
            bonds: bonds,
            interactingWith: lhs.definition.groupType,
            adjacency: adjacency
        )

        guard let interaction = bestInteraction(
            lhsAtoms: lhsAtoms,
            lhsGroupType: lhs.definition.groupType,
            rhsAtoms: rhsAtoms,
            rhsGroupType: rhs.definition.groupType
        ), interaction.distance < cutoffs.y else {
            return nil
        }

        return hydrogenBondEnergy(
            distance: interaction.distance,
            maxShift: PropkaConfig.sidechainInteraction,
            cutoffs: cutoffs,
            angleFactor: interaction.angleFactor
        )
    }

    private static func exceptionalHydrogenBondValue(
        lhs: SiteSnapshot,
        lhsResidueIndices: [Int],
        rhs: SiteSnapshot,
        rhsResidueIndices: [Int],
        lhsNumVolume: Int,
        rhsNumVolume: Int,
        cutoffs: SIMD2<Float>,
        atoms: [Atom],
        bonds: [Bond],
        adjacency: BondAdjacency
    ) -> Float? {
        let pairTypes = Set([lhs.definition.groupType, rhs.definition.groupType])
        let pairWeight = calculatePairWeight(lhsNumVolume: lhsNumVolume, rhsNumVolume: rhsNumVolume)

        if pairTypes == Set(["COO", "ARG"]) {
            let coo: (snapshot: SiteSnapshot, residueIndices: [Int]) = lhs.definition.groupType == "COO"
                ? (lhs, lhsResidueIndices)
                : (rhs, rhsResidueIndices)
            let arg: (snapshot: SiteSnapshot, residueIndices: [Int]) = lhs.definition.groupType == "ARG"
                ? (lhs, lhsResidueIndices)
                : (rhs, rhsResidueIndices)
            let value = cooArgExceptionValue(
                coo: coo.snapshot,
                cooResidueIndices: coo.residueIndices,
                arg: arg.snapshot,
                argResidueIndices: arg.residueIndices,
                cutoffs: cutoffs,
                atoms: atoms,
                bonds: bonds,
                adjacency: adjacency
            )
            return value > 0 ? value : nil
        }

        if pairTypes == Set(["COO", "COO"]) {
            let lhsAtoms = interactionAtoms(
                for: lhs,
                residueIndices: lhsResidueIndices,
                atoms: atoms,
                bonds: bonds,
                interactingWith: rhs.definition.groupType,
                adjacency: adjacency
            )
            let rhsAtoms = interactionAtoms(
                for: rhs,
                residueIndices: rhsResidueIndices,
                atoms: atoms,
                bonds: bonds,
                interactingWith: lhs.definition.groupType,
                adjacency: adjacency
            )

            guard let interaction = bestInteraction(
                lhsAtoms: lhsAtoms,
                lhsGroupType: lhs.definition.groupType,
                rhsAtoms: rhsAtoms,
                rhsGroupType: rhs.definition.groupType
            ), interaction.distance < cutoffs.y else {
                return nil
            }

            return hydrogenBondEnergy(
                distance: interaction.distance,
                maxShift: PropkaConfig.sidechainInteraction,
                cutoffs: cutoffs,
                angleFactor: interaction.angleFactor
            ) * (1 + pairWeight)
        }

        if pairTypes == Set(["COO", "HIS"]) || pairTypes == Set(["CYS", "HIS"]) || pairTypes == Set(["CYS", "CYS"]) {
            guard isBuriedInteraction(lhsNumVolume: lhsNumVolume, rhsNumVolume: rhsNumVolume) else {
                return nil
            }
            let lhsAtoms = interactionAtoms(
                for: lhs,
                residueIndices: lhsResidueIndices,
                atoms: atoms,
                bonds: bonds,
                interactingWith: rhs.definition.groupType,
                adjacency: adjacency
            )
            let rhsAtoms = interactionAtoms(
                for: rhs,
                residueIndices: rhsResidueIndices,
                atoms: atoms,
                bonds: bonds,
                interactingWith: lhs.definition.groupType,
                adjacency: adjacency
            )
            guard let interaction = bestInteraction(
                lhsAtoms: lhsAtoms, lhsGroupType: lhs.definition.groupType,
                rhsAtoms: rhsAtoms, rhsGroupType: rhs.definition.groupType
            ), interaction.distance < cutoffs.y else {
                return nil
            }
            if pairTypes == Set(["COO", "HIS"]) { return PropkaConfig.cooHisException }
            if pairTypes == Set(["CYS", "HIS"]) { return PropkaConfig.cysHisException }
            return PropkaConfig.cysCysException
        }

        return nil
    }

    private static func cooArgExceptionValue(
        coo: SiteSnapshot,
        cooResidueIndices: [Int],
        arg: SiteSnapshot,
        argResidueIndices: [Int],
        cutoffs: SIMD2<Float>,
        atoms: [Atom],
        bonds: [Bond],
        adjacency: BondAdjacency
    ) -> Float {
        var cooAtoms = interactionAtoms(
            for: coo,
            residueIndices: cooResidueIndices,
            atoms: atoms,
            bonds: bonds,
            interactingWith: arg.definition.groupType,
            adjacency: adjacency
        )
        var argAtoms = interactionAtoms(
            for: arg,
            residueIndices: argResidueIndices,
            atoms: atoms,
            bonds: bonds,
            interactingWith: coo.definition.groupType,
            adjacency: adjacency
        )

        var total: Float = 0
        for _ in 0..<2 {
            guard let interaction = bestInteraction(
                lhsAtoms: cooAtoms,
                lhsGroupType: coo.definition.groupType,
                rhsAtoms: argAtoms,
                rhsGroupType: arg.definition.groupType
            ) else {
                break
            }

            total += hydrogenBondEnergy(
                distance: interaction.distance,
                maxShift: PropkaConfig.sidechainInteraction,
                cutoffs: cutoffs,
                angleFactor: interaction.angleFactor
            )
            cooAtoms.removeAll { $0.identifier == interaction.lhs.identifier }
            argAtoms.removeAll { $0.identifier == interaction.rhs.identifier }
        }

        return total
    }

    private static func interactionAtoms(
        for snapshot: SiteSnapshot,
        residueIndices: [Int],
        atoms: [Atom],
        bonds: [Bond],
        interactingWith otherGroupType: String,
        adjacency: BondAdjacency? = nil
    ) -> [InteractionAtom] {
        switch snapshot.definition.groupType {
        case "ARG", "HIS":
            return interactionAtoms(
                residueIndices: residueIndices,
                acidHeavyAtoms: snapshot.definition.siteAtoms,
                acidHydrogenParents: snapshot.definition.siteAtoms,
                baseHeavyAtoms: snapshot.definition.siteAtoms,
                atoms: atoms,
                bonds: bonds,
                interactingWith: otherGroupType,
                adjacency: adjacency
            )
        default:
            return interactionAtoms(
                residueIndices: residueIndices,
                acidHeavyAtoms: snapshot.definition.siteAtoms,
                acidHydrogenParents: [],
                baseHeavyAtoms: snapshot.definition.siteAtoms,
                atoms: atoms,
                bonds: bonds,
                interactingWith: otherGroupType,
                adjacency: adjacency
            )
        }
    }

    private static func interactionAtoms(
        for group: NeutralHydrogenBondGroup,
        residueIndices: [Int],
        atoms: [Atom],
        bonds: [Bond],
        interactingWith otherGroupType: String,
        adjacency: BondAdjacency? = nil
    ) -> [InteractionAtom] {
        interactionAtoms(
            residueIndices: residueIndices,
            acidHeavyAtoms: group.acidHeavyAtoms,
            acidHydrogenParents: group.acidHydrogenParents,
            baseHeavyAtoms: group.baseHeavyAtoms,
            atoms: atoms,
            bonds: bonds,
            interactingWith: otherGroupType,
            adjacency: adjacency
        )
    }

    private static func interactionAtoms(
        residueIndices: [Int],
        acidHeavyAtoms: [String],
        acidHydrogenParents: [String],
        baseHeavyAtoms: [String],
        atoms: [Atom],
        bonds: [Bond],
        interactingWith otherGroupType: String,
        adjacency: BondAdjacency? = nil
    ) -> [InteractionAtom] {
        let useBaseAtoms = PropkaConfig.baseGroupTypes.contains(otherGroupType)
        let heavyAtomNames = Set((useBaseAtoms ? baseHeavyAtoms : acidHeavyAtoms).map(normalize))
        let hydrogenParentNames = useBaseAtoms ? Set<String>() : Set(acidHydrogenParents.map(normalize))

        var result: [InteractionAtom] = []
        for residueIndex in residueIndices {
            let atomName = normalize(atoms[residueIndex].name)
            guard heavyAtomNames.contains(atomName) else { continue }

            if hydrogenParentNames.contains(atomName) {
                // For angular donors (HIS, ARG, AMD, TRP, BBN), emit donor H atoms ONLY
                // so the parent heavy N cannot steal bestInteraction and zero out angleFactor.
                result.append(contentsOf: donorHydrogenInteractionAtoms(
                    for: residueIndex,
                    atoms: atoms,
                    bonds: bonds,
                    adjacency: adjacency
                ))
            } else {
                result.append(InteractionAtom(
                    identifier: "atom:\(residueIndex)",
                    position: atoms[residueIndex].position,
                    element: atoms[residueIndex].element,
                    bondedHeavyPosition: nil
                ))
            }
        }

        return result
    }

    private static func bestInteraction(
        lhsAtoms: [InteractionAtom],
        lhsGroupType: String,
        rhsAtoms: [InteractionAtom],
        rhsGroupType: String
    ) -> InteractionPair? {
        guard !lhsAtoms.isEmpty, !rhsAtoms.isEmpty else { return nil }

        var bestPair: (lhs: InteractionAtom, rhs: InteractionAtom, distance: Float)?
        for lhsAtom in lhsAtoms {
            for rhsAtom in rhsAtoms {
                let distance = simd_distance(lhsAtom.position, rhsAtom.position)
                guard distance > 0.1 else { continue }
                if let current = bestPair {
                    if distance < current.distance {
                        bestPair = (lhsAtom, rhsAtom, distance)
                    }
                } else {
                    bestPair = (lhsAtom, rhsAtom, distance)
                }
            }
        }

        guard let bestPair else { return nil }
        let angleFactor = interactionAngleFactor(
            lhsAtom: bestPair.lhs,
            lhsGroupType: lhsGroupType,
            rhsAtom: bestPair.rhs,
            rhsGroupType: rhsGroupType
        )

        if requiresAngularFactor(groupType: lhsGroupType) || requiresAngularFactor(groupType: rhsGroupType) {
            guard angleFactor > PropkaConfig.angularFactorMinimum else {
                return nil
            }
        }

        return InteractionPair(
            lhs: bestPair.lhs,
            rhs: bestPair.rhs,
            distance: bestPair.distance,
            angleFactor: angleFactor
        )
    }

    private static func donorHydrogenInteractionAtoms(
        for donorAtomIndex: Int,
        atoms: [Atom],
        bonds: [Bond],
        adjacency: BondAdjacency? = nil
    ) -> [InteractionAtom] {
        let bondedIndices = adjacency?.bonded(to: donorAtomIndex) ?? bondedAtomIndices(of: donorAtomIndex, bonds: bonds)
        let explicitHydrogens = bondedIndices.compactMap { bondedIndex -> InteractionAtom? in
            guard atoms[bondedIndex].element == .H else { return nil }
            return InteractionAtom(
                identifier: "hydrogen:\(bondedIndex)",
                position: atoms[bondedIndex].position,
                element: .H,
                bondedHeavyPosition: atoms[donorAtomIndex].position
            )
        }
        if !explicitHydrogens.isEmpty {
            return explicitHydrogens
        }

        let donorAtom = atoms[donorAtomIndex]
        let heavyNeighborIndices = bondedIndices.filter { atoms[$0].element != .H }
        let neighborPositions = heavyNeighborIndices.map { atoms[$0].position }
        let bondLength = PropkaConfig.protonBondLengths[donorAtom.element.symbol.uppercased(), default: 1.01]

        // Planar sp2 NH2 donors (ASN ND2, GLN NE2, ARG NH1/NH2) have 1 heavy neighbor:
        // place TWO virtual hydrogens at 120° in the sp2 plane defined by the parent heavy atom's neighbor.
        if donorAtom.element == .N && heavyNeighborIndices.count == 1 {
            let parentIdx = heavyNeighborIndices[0]
            let parentPos = atoms[parentIdx].position
            let parentNeighbors = adjacency?.bonded(to: parentIdx) ?? bondedAtomIndices(of: parentIdx, bonds: bonds)
            let planeRefPos = parentNeighbors
                .first(where: { $0 != donorAtomIndex && atoms[$0].element != .H })
                .map { atoms[$0].position }

            let positions = placePlanarSP2VirtualHydrogens(
                on: donorAtom.position,
                parent: parentPos,
                planeReference: planeRefPos,
                distance: bondLength
            )
            return positions.enumerated().map { idx, pos in
                InteractionAtom(
                    identifier: "virtual-hydrogen:\(donorAtomIndex):\(idx)",
                    position: pos,
                    element: .H,
                    bondedHeavyPosition: donorAtom.position
                )
            }
        }

        let position = placeVirtualHydrogen(on: donorAtom.position, awayFrom: neighborPositions, distance: bondLength)
        return [InteractionAtom(
            identifier: "virtual-hydrogen:\(donorAtomIndex)",
            position: position,
            element: .H,
            bondedHeavyPosition: donorAtom.position
        )]
    }

    /// Places two planar sp2 hydrogens at 120° from the parent–center bond (60° off the outward
    /// bond extension, lying in the plane defined by `planeReference`–`parent`–`center`).
    private static func placePlanarSP2VirtualHydrogens(
        on center: SIMD3<Float>,
        parent: SIMD3<Float>,
        planeReference: SIMD3<Float>?,
        distance: Float
    ) -> [SIMD3<Float>] {
        let axisRaw = center - parent
        let axisLen = simd_length(axisRaw)
        guard axisLen > 1e-6 else {
            return [center + SIMD3<Float>(0, distance, 0)]
        }
        let u = axisRaw / axisLen

        var perp = SIMD3<Float>.zero
        if let ref = planeReference {
            let toRef = ref - parent
            perp = toRef - simd_dot(toRef, u) * u
        }
        if simd_length(perp) < 1e-5 {
            let basis = abs(u.x) < 0.9 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
            perp = simd_cross(u, basis)
        }
        let v = simd_normalize(perp)

        let cos60: Float = 0.5
        let sin60: Float = 0.8660254
        let dir1 = simd_normalize(u * cos60 + v * sin60)
        let dir2 = simd_normalize(u * cos60 - v * sin60)
        return [center + dir1 * distance, center + dir2 * distance]
    }

    private static func bondedAtomIndices(of atomIndex: Int, bonds: [Bond]) -> [Int] {
        bonds.compactMap { bond in
            if bond.atomIndex1 == atomIndex {
                return bond.atomIndex2
            }
            if bond.atomIndex2 == atomIndex {
                return bond.atomIndex1
            }
            return nil
        }
    }

    private static func placeVirtualHydrogen(
        on center: SIMD3<Float>,
        awayFrom neighbors: [SIMD3<Float>],
        distance: Float
    ) -> SIMD3<Float> {
        if neighbors.isEmpty {
            return center + SIMD3<Float>(0, distance, 0)
        }

        let average = neighbors.reduce(SIMD3<Float>.zero) { partial, neighbor in
            partial + (neighbor - center)
        } / Float(neighbors.count)

        let length = simd_length(average)
        if length < 1e-6 {
            return center + SIMD3<Float>(0, distance, 0)
        }

        return center + (-average / length) * distance
    }

    private static func interactionAngleFactor(
        lhsAtom: InteractionAtom,
        lhsGroupType: String,
        rhsAtom: InteractionAtom,
        rhsGroupType: String
    ) -> Float {
        if let factor = angleFactorIfAvailable(
            donorAtom: rhsAtom,
            donorGroupType: rhsGroupType,
            acceptorPosition: lhsAtom.position
        ) {
            return factor
        }
        if let factor = angleFactorIfAvailable(
            donorAtom: lhsAtom,
            donorGroupType: lhsGroupType,
            acceptorPosition: rhsAtom.position
        ) {
            return factor
        }
        if requiresAngularFactor(groupType: lhsGroupType) || requiresAngularFactor(groupType: rhsGroupType) {
            return 0
        }
        return 1
    }

    private static func angleFactorIfAvailable(
        donorAtom: InteractionAtom,
        donorGroupType: String,
        acceptorPosition: SIMD3<Float>
    ) -> Float? {
        guard requiresAngularFactor(groupType: donorGroupType),
              donorAtom.element == .H,
              let donorPosition = donorAtom.bondedHeavyPosition else {
            return nil
        }

        return donorAngleFactor(
            acceptorPosition: acceptorPosition,
            hydrogenPosition: donorAtom.position,
            donorPosition: donorPosition
        )
    }

    private static func donorAngleFactor(
        acceptorPosition: SIMD3<Float>,
        hydrogenPosition: SIMD3<Float>,
        donorPosition: SIMD3<Float>
    ) -> Float {
        let acceptorVector = simd_normalize(acceptorPosition - hydrogenPosition)
        // Match PROPKA's angle_distance_factors(): the donor vector points
        // from the donor heavy atom toward the hydrogen.
        let donorVector = simd_normalize(hydrogenPosition - donorPosition)
        let factor = simd_dot(acceptorVector, donorVector)
        return max(0, factor)
    }

    private static func requiresAngularFactor(groupType: String) -> Bool {
        switch groupType {
        case "HIS", "ARG", "AMD", "TRP", "BBN":
            return true
        default:
            return false
        }
    }

    private static func isBackboneResidue(_ residueName: String) -> Bool {
        guard ProteinResidueReferenceTemplateStore.template(for: residueName) != nil else {
            return false
        }
        return residueName != "ACE" && residueName != "NME"
    }

    private static func hydrogenBondEnergy(
        distance: Float,
        pairWeight: Float,
        lhsType: String,
        rhsType: String,
        cutoffs: SIMD2<Float>,
        lhsNumVolume: Int,
        rhsNumVolume: Int
    ) -> Float {
        if isBuriedInteraction(lhsNumVolume: lhsNumVolume, rhsNumVolume: rhsNumVolume) {
            switch Set([lhsType, rhsType]) {
            case Set(["COO", "HIS"]):
                return PropkaConfig.cooHisException
            case Set(["CYS", "HIS"]):
                return PropkaConfig.cysHisException
            case Set(["CYS", "CYS"]):
                return PropkaConfig.cysCysException
            default:
                break
            }
        }

        let raw = hydrogenBondEnergy(distance: distance, maxShift: PropkaConfig.sidechainInteraction, cutoffs: cutoffs)
        if lhsType == "COO" && rhsType == "COO" {
            return raw * (1.0 + pairWeight)
        }
        return raw
    }

    private static func hydrogenBondEnergy(
        distance: Float,
        maxShift: Float,
        cutoffs: SIMD2<Float>,
        angleFactor: Float = 1.0
    ) -> Float {
        let value: Float
        if distance < cutoffs.x {
            value = 1
        } else if distance > cutoffs.y {
            value = 0
        } else {
            value = 1 - (distance - cutoffs.x) / (cutoffs.y - cutoffs.x)
        }
        return abs(maxShift * value * angleFactor)
    }

    private static func isBuriedInteraction(lhsNumVolume: Int, rhsNumVolume: Int) -> Bool {
        if lhsNumVolume + rhsNumVolume <= PropkaConfig.combinedBuriedMax &&
            (lhsNumVolume <= PropkaConfig.separateBuriedMax || rhsNumVolume <= PropkaConfig.separateBuriedMax) {
            return false
        }
        return true
    }

    private static func coulombEnergy(distance: Float, weight: Float) -> Float {
        let dielectric = PropkaConfig.dielectric1 - (PropkaConfig.dielectric1 - PropkaConfig.dielectric2) * weight
        let adjustedDistance = max(distance, PropkaConfig.coulombCutoff1)
        let scale = min(1, max(0, (adjustedDistance - PropkaConfig.coulombCutoff2) / (PropkaConfig.coulombCutoff1 - PropkaConfig.coulombCutoff2)))
        return abs(PropkaConfig.pKaScaling1 / (dielectric * adjustedDistance) * scale)
    }

    /// First-shell metal-coordinating donor atoms for HIS (ND1/NE2), CYS (SG thiolate),
    /// and ASP/GLU (OD1/OD2, OE1/OE2 carboxylates).
    private static func metalBoundSiteAtoms(
        for snapshot: SiteSnapshot,
        indices: [Int],
        atoms: [Atom],
        grid: SpatialGrid,
        adjacency: BondAdjacency
    ) -> Set<String> {
        switch snapshot.definition.residueName {
        case "HIS":
            return metalBoundRingNitrogens(indices: indices, atoms: atoms, grid: grid, adjacency: adjacency)
        case "CYS", "ASP", "GLU":
            let metals: Set<Element> = [.Zn, .Cu, .Ni, .Co, .Fe, .Mn, .Mg, .Ca]
            let targetNames = Set(snapshot.definition.siteAtoms.map(normalize))
            var donors = Set<String>()
            for index in indices {
                let atom = atoms[index]
                let name = normalize(atom.name)
                guard targetNames.contains(name) else { continue }
                if adjacency.bonded(to: index).contains(where: { metals.contains(atoms[$0].element) }) ||
                    grid.query(center: atom.position, radius: 3.0, atoms: atoms).contains(where: { other in
                        let metal = atoms[other]
                        guard metals.contains(metal.element) else { return false }
                        let cutoff = atom.element.covalentRadius + metal.element.covalentRadius + 0.45
                        let distance = simd_distance(atom.position, metal.position)
                        return distance > 0 && distance <= cutoff
                    }) {
                    donors.insert(name)
                }
            }
            return donors
        default:
            return Set<String>()
        }
    }

    /// First-shell imidazole donors. Explicit connectivity takes precedence; most PDB
    /// receptors omit coordinate bonds, so also accept short metal–N contacts.
    private static func metalBoundRingNitrogens(
        indices: [Int], atoms: [Atom], grid: SpatialGrid, adjacency: BondAdjacency
    ) -> Set<String> {
        let metals: Set<Element> = [.Zn, .Cu, .Ni, .Co, .Fe, .Mn, .Mg, .Ca]
        var donors = Set<String>()
        for index in indices {
            let atom = atoms[index]
            let name = normalize(atom.name)
            guard atom.element == .N, name == "ND1" || name == "NE2" else { continue }
            let direction = ringLonePairDirection(at: atom, residueIndices: indices, atoms: atoms)
            if adjacency.bonded(to: index).contains(where: { metals.contains(atoms[$0].element) }) ||
                grid.query(center: atom.position, radius: 3, atoms: atoms).contains(where: { other in
                    let metal = atoms[other]
                    let cutoff = atom.element.covalentRadius + metal.element.covalentRadius + 0.45
                    guard metals.contains(metal.element) else { return false }
                    let offset = metal.position - atom.position
                    let distance = simd_length(offset)
                    guard distance > 0, distance <= cutoff else { return false }
                    // Allow distorted coordination within 60° of the sp2 lone pair.
                    return direction.map { simd_dot($0, offset) >= 0.5 * distance } ?? true
                }) {
                donors.insert(name)
            }
        }
        return donors
    }

    private static func determineState(
        for snapshot: SiteSnapshot,
        shiftedPKa: Float,
        metalBound: Set<String>,
        pH: Float,
        residueIndices: [Int],
        atoms: [Atom],
        grid: SpatialGrid
    ) -> StateKind {
        switch snapshot.definition.kind {
        case .acid, .cTerminus:
            // Metal-coordinating CYS (thiolate) and ASP/GLU (carboxylate) stay deprotonated.
            if !metalBound.isEmpty { return .deprotonated }
            return shiftedPKa > pH ? .protonated : .deprotonated
        case .base, .nTerminus:
            return shiftedPKa > pH ? .protonated : .deprotonated
        case .histidine:
            if metalBound.count == 2 { return .histidinate }
            if metalBound.contains("ND1") { return .histidineEpsilon }
            if metalBound.contains("NE2") { return .histidineDelta }
            if shiftedPKa > pH {
                return .histidineDoublyProtonated
            }
            let nd1Score = histidineTautomerScore(
                atomName: "ND1",
                residueIndices: residueIndices,
                atoms: atoms,
                grid: grid
            )
            let ne2Score = histidineTautomerScore(
                atomName: "NE2",
                residueIndices: residueIndices,
                atoms: atoms,
                grid: grid
            )
            // Without a discriminating environment, prefer the Nε2-H tautomer, which
            // dominates for neutral histidine in solution (~4:1; Reynolds et al., JACS 1973).
            return nd1Score > ne2Score ? .histidineDelta : .histidineEpsilon
        }
    }

    /// Ring neighbor atom names for each histidine imidazole nitrogen.
    private static let hisRingNeighbors: [String: [String]] = [
        "ND1": ["CG", "CE1"],
        "NE2": ["CE1", "CD2"]
    ]

    private static func ringLonePairDirection(at site: Atom, residueIndices: [Int], atoms: [Atom]) -> SIMD3<Float>? {
        let neighbors = hisRingNeighbors[normalize(site.name), default: []].compactMap { name in
            residueIndices.first { normalize(atoms[$0].name) == name }.map { atoms[$0].position }
        }
        guard neighbors.count == 2 else { return nil }
        let outward = site.position - (neighbors[0] + neighbors[1]) * 0.5
        let length = simd_length(outward)
        return length > 1e-6 ? outward / length : nil
    }

    private static func histidineTautomerScore(
        atomName: String,
        residueIndices: [Int],
        atoms: [Atom],
        grid: SpatialGrid
    ) -> Float {
        guard let siteIndex = residueIndices.first(where: { normalize(atoms[$0].name) == atomName }) else {
            return 0
        }
        let site = atoms[siteIndex]
        let residueSet = Set(residueIndices)

        let hDirection = ringLonePairDirection(at: site, residueIndices: residueIndices, atoms: atoms)

        // The grid indexes heavy atoms only, matching the hydrogen exclusion below.
        return grid.query(center: site.position, radius: 3.5, atoms: atoms).reduce(Float.zero) { partial, otherIndex in
            let other = atoms[otherIndex]
            guard !residueSet.contains(otherIndex), other.element != .H else { return partial }
            let distance = simd_distance(site.position, other.position)
            guard distance > 0.1 && distance < 3.5 else { return partial }

            // Angle filter: candidate must be within 120° of the N-H direction.
            if let hDir = hDirection {
                let toCandidate = simd_normalize(other.position - site.position)
                let cosAngle = simd_dot(toCandidate, hDir)
                // cos(120°) = -0.5; reject atoms behind the imidazole plane
                guard cosAngle > -0.5 else { return partial }
            }

            if isAcceptorLike(other) {
                return partial + max(0.0, 3.5 - distance) / 3.5
            }
            if isDonorLike(other) {
                return partial - 0.15 * max(0.0, 3.5 - distance) / 3.5
            }
            return partial
        }
    }

    private static func formalCharges(
        for snapshot: SiteSnapshot,
        state: StateKind,
        residueIndices: [Int],
        atoms: [Atom]
    ) -> [String: Int] {
        let atomNames = Set(residueIndices.map { normalize(atoms[$0].name) })

        switch snapshot.definition.residueName {
        case "ASP":
            switch state {
            case .protonated:
                return [:]
            case .deprotonated:
                return [selectAvailableAtom(["OD2", "OD1"], available: atomNames): -1]
            default:
                return [:]
            }
        case "GLU":
            switch state {
            case .protonated:
                return [:]
            case .deprotonated:
                return [selectAvailableAtom(["OE2", "OE1"], available: atomNames): -1]
            default:
                return [:]
            }
        case "CYS":
            return state == .deprotonated ? ["SG": -1] : [:]
        case "TYR":
            return state == .deprotonated ? ["OH": -1] : [:]
        case "HIS":
            if state == .histidinate { return ["ND1": -1] }
            return state == .histidineDoublyProtonated ? ["ND1": 1] : [:]
        case "LYS":
            return state == .protonated ? ["NZ": 1] : [:]
        case "ARG":
            return state == .protonated ? ["NH2": 1] : [:]
        case "*N-term*":
            return state == .protonated ? ["N": 1] : [:]
        case "*C-term*":
            return state == .deprotonated ? [selectAvailableAtom(["OXT", "O"], available: atomNames): -1] : [:]
        default:
            return [:]
        }
    }

    private static func hydrogenCounts(
        for snapshot: SiteSnapshot,
        state: StateKind,
        residueIndices: [Int],
        atoms: [Atom]
    ) -> [String: Int] {
        let atomNames = Set(residueIndices.map { normalize(atoms[$0].name) })

        switch snapshot.definition.residueName {
        case "ASP":
            return state == .protonated ? [selectAvailableAtom(["OD2", "OD1"], available: atomNames): 1] : [:]
        case "GLU":
            return state == .protonated ? [selectAvailableAtom(["OE2", "OE1"], available: atomNames): 1] : [:]
        case "CYS":
            return state == .protonated ? ["SG": 1] : [:]
        case "TYR":
            return state == .protonated ? ["OH": 1] : [:]
        case "HIS":
            switch state {
            case .histidineDelta:
                return ["ND1": 1]
            case .histidineEpsilon:
                return ["NE2": 1]
            case .histidineDoublyProtonated:
                return ["ND1": 1, "NE2": 1]
            default:
                return [:]
            }
        case "LYS":
            return ["NZ": state == .protonated ? 3 : 2]
        case "ARG":
            return ["NE": 1, "NH1": 2, "NH2": state == .protonated ? 2 : 1]
        case "*N-term*":
            let neutralCount = residueIndices.contains { atoms[$0].residueName == "PRO" } ? 1 : 2
            return ["N": neutralCount + (state == .protonated ? 1 : 0)]
        case "*C-term*":
            return state == .protonated ? [selectAvailableAtom(["OXT", "O"], available: atomNames): 1] : [:]
        default:
            return [:]
        }
    }

    private static func residueOrder(lhs: SiteSnapshot, rhs: SiteSnapshot) -> Bool {
        if lhs.key.chainID != rhs.key.chainID {
            return lhs.key.chainID < rhs.key.chainID
        }
        if lhs.key.position != rhs.key.position {
            return lhs.key.position < rhs.key.position
        }
        return lhs.key.residueName < rhs.key.residueName
    }

    private static func normalize(_ atomName: String) -> String {
        ProteinResidueTemplateStore.normalizeAtomName(atomName)
    }

    private static func selectAvailableAtom(_ preferred: [String], available: Set<String>) -> String {
        preferred.first(where: { available.contains($0) }) ?? preferred[0]
    }

    private static func isDonorLike(_ atom: Atom) -> Bool {
        let atomName = normalize(atom.name)
        if atom.element == .N {
            return true
        }
        if atom.element == .O || atom.element == .S {
            return atomName == "OG" || atomName == "OG1" || atomName == "OH" || atomName == "SG"
        }
        return false
    }

    private static func isAcceptorLike(_ atom: Atom) -> Bool {
        let atomName = normalize(atom.name)
        if atom.element == .O || atom.element == .S {
            return true
        }
        if atom.element == .N {
            return atomName == "ND1" || atomName == "NE2"
        }
        return false
    }
}
