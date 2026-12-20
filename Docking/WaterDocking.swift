// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Structural & Displaceable Water Docking (Jalon 3B)

enum WaterDockingMode: String, CaseIterable, Sendable, Codable {
    case strip = "Strip"
    case fixed = "Fixed"
    case displaceable = "Displaceable"

    var help: String {
        switch self {
        case .strip: "Remove all crystallographic waters before docking"
        case .fixed: "Keep crystallographic waters as rigid receptor atoms"
        case .displaceable: "Allow ligands to displace pocket waters (with calibrated entropic/H-bond cost) or bridge through them"
        }
    }
}

struct DisplaceableWater: Identifiable, Sendable {
    let id: Int
    let chainID: String
    let residueSeq: Int
    let oxygenPosition: SIMD3<Float>
    let proteinHBondCount: Int
    let buriedness: Float
    /// Energetic penalty (kcal/mol) for displacing this water into bulk solvent.
    let displacementPenalty: Float
}

struct WaterPoseEvaluation: Sendable {
    let keptWaterIDs: [Int]
    let displacedWaterIDs: [Int]
    let bridgingCount: Int
    let netEnergyCorrection: Float // negative = bridging stabilization, positive = displacement cost
}

enum WaterDockingAnalyzer {

    /// Identify crystallographic waters inside the binding pocket (within `radius` of pocket center
    /// or inside the search box), score their H-bond stabilization & buriedness, and compute
    /// their displacement cost.
    static func analyzePocketWaters(
        proteinAtoms: [Atom],
        pocket: BindingPocket,
        maxWaters: Int = 16
    ) -> [DisplaceableWater] {
        let heavyNonWater = proteinAtoms.filter {
            $0.element != .H && !Residue.isWaterName($0.residueName)
        }
        let polarProt = heavyNonWater.filter { $0.element == .N || $0.element == .O || ProteinPreparation.isStructuralMetalIon($0) }
        let boxMin = pocket.center - pocket.size
        let boxMax = pocket.center + pocket.size

        var candWaters: [Atom] = []
        for atom in proteinAtoms where Residue.isWaterName(atom.residueName) && atom.element == .O {
            let p = atom.position
            guard p.x >= boxMin.x && p.x <= boxMax.x &&
                  p.y >= boxMin.y && p.y <= boxMax.y &&
                  p.z >= boxMin.z && p.z <= boxMax.z else { continue }
            candWaters.append(atom)
        }
        guard !candWaters.isEmpty else { return [] }

        let nW = candWaters.count
        let nPol = polarProt.count
        let nHvy = heavyNonWater.count
        var wx = [Float](repeating: 0, count: nW), wy = [Float](repeating: 0, count: nW), wz = [Float](repeating: 0, count: nW)
        for i in 0..<nW { let p = candWaters[i].position; wx[i] = p.x; wy[i] = p.y; wz[i] = p.z }
        var polX = [Float](repeating: 0, count: nPol), polY = [Float](repeating: 0, count: nPol), polZ = [Float](repeating: 0, count: nPol)
        for i in 0..<nPol { let p = polarProt[i].position; polX[i] = p.x; polY[i] = p.y; polZ[i] = p.z }
        var hvyX = [Float](repeating: 0, count: nHvy), hvyY = [Float](repeating: 0, count: nHvy), hvyZ = [Float](repeating: 0, count: nHvy)
        for i in 0..<nHvy { let p = heavyNonWater[i].position; hvyX[i] = p.x; hvyY[i] = p.y; hvyZ[i] = p.z }

        var hbCounts = [Int32](repeating: 0, count: nW)
        var nbCounts = [Int32](repeating: 0, count: nW)
        druse_neon_water_pocket_stats(
            wx, wy, wz, nW,
            polX, polY, polZ, nPol,
            hvyX, hvyY, hvyZ, nHvy,
            &hbCounts, &nbCounts
        )

        var waters: [DisplaceableWater] = []
        waters.reserveCapacity(nW)
        for i in 0..<nW {
            let atom = candWaters[i]
            let hBonds = Int(hbCounts[i])
            let neighbors = Int(nbCounts[i])
            let buriedness = min(1.0, Float(neighbors) / 26.0)
            let penalty = min(2.4, 0.45 * Float(min(hBonds, 3)) + 0.65 * buriedness)
            waters.append(DisplaceableWater(
                id: i,
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                oxygenPosition: atom.position,
                proteinHBondCount: hBonds,
                buriedness: buriedness,
                displacementPenalty: penalty
            ))
        }

        // Prioritize the most stabilized pocket waters up to maxWaters
        waters.sort { $0.displacementPenalty > $1.displacementPenalty }
        return Array(waters.prefix(maxWaters))
    }

    /// Return a receptor atom/bond pair with the specified pocket waters stripped
    /// so the docking grid allows ligands to enter displaced water sites.
    static func receptorWithoutWaters(
        atoms: [Atom],
        bonds: [Bond],
        displaceable: [DisplaceableWater]
    ) -> (atoms: [Atom], bonds: [Bond]) {
        guard !displaceable.isEmpty else { return (atoms, bonds) }
        struct WKey: Hashable { let chain: String; let seq: Int }
        let keys = Set(displaceable.map { WKey(chain: $0.chainID, seq: $0.residueSeq) })

        var keptIndices: [Int] = []
        keptIndices.reserveCapacity(atoms.count)
        for (i, a) in atoms.enumerated() {
            if Residue.isWaterName(a.residueName) && keys.contains(WKey(chain: a.chainID, seq: a.residueSeq)) {
                continue
            }
            keptIndices.append(i)
        }
        let remapped = ProteinPreparation.remapSubstructure(atoms: atoms, bonds: bonds, selectedIndices: keptIndices)
        return (remapped.atoms, remapped.bonds)
    }

    /// Evaluate which pocket waters are displaced vs retained (bridging) for a docked ligand pose.
    static func evaluatePose(
        ligandHeavyAtoms: [Atom],
        ligandPositions: [SIMD3<Float>],
        waters: [DisplaceableWater]
    ) -> WaterPoseEvaluation {
        guard !waters.isEmpty else {
            return WaterPoseEvaluation(keptWaterIDs: [], displacedWaterIDs: [], bridgingCount: 0, netEnergyCorrection: 0)
        }
        let n = min(ligandHeavyAtoms.count, ligandPositions.count)
        var kept: [Int] = []
        var displaced: [Int] = []
        var bridging = 0
        var netDelta: Float = 0

        for w in waters {
            var clash = false
            var formsLigHBond = false
            for i in 0..<n {
                let d2 = simd_distance_squared(w.oxygenPosition, ligandPositions[i])
                if d2 < 2.4 * 2.4 {
                    clash = true
                    break
                }
                let el = ligandHeavyAtoms[i].element
                if (el == .N || el == .O || el == .F) && d2 <= 3.5 * 3.5 {
                    formsLigHBond = true
                }
            }
            if clash {
                displaced.append(w.id)
                netDelta += w.displacementPenalty
            } else {
                kept.append(w.id)
                if formsLigHBond && w.proteinHBondCount >= 1 {
                    bridging += 1
                    netDelta -= 0.65 // favorable water-mediated protein–ligand bridge
                }
            }
        }
        return WaterPoseEvaluation(
            keptWaterIDs: kept,
            displacedWaterIDs: displaced,
            bridgingCount: bridging,
            netEnergyCorrection: netDelta
        )
    }
}
