// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Post-Analysis 2A & 2B: Per-Residue Energy Breakdown, Ligand Atom Contributions, BUPA & Pocket Complementarity

enum EnergyBreakdownMode: String, CaseIterable, Sendable, Codable {
    case drusina = "Drusina"
    case gbsa = "GBSA"
}

struct ResidueEnergyContribution: Identifiable, Sendable {
    let id: String
    let chainID: String
    let residueName: String
    let residueSeq: Int
    let residueIndex: Int
    let steric: Float
    let hydrophobic: Float
    let hbond: Float
    let electrostatic: Float
    let special: Float
    let desolvation: Float
    let closestDistance: Float

    var total: Float {
        steric + hydrophobic + hbond + electrostatic + special + desolvation
    }

    var displayLabel: String {
        let ch = chainID.isEmpty ? "" : "\(chainID):"
        return "\(ch)\(residueName)\(residueSeq)"
    }
}

struct LigandAtomEnergyContribution: Identifiable, Sendable {
    let id: Int // 0-based heavy-atom index
    let atomName: String
    let element: Element
    let position: SIMD3<Float>
    let steric: Float
    let hydrophobic: Float
    let polar: Float
    let desolvation: Float
    let buriedness: Float
    let isBUPA: Bool

    var total: Float {
        steric + hydrophobic + polar + desolvation
    }
}

struct BUPAFinding: Identifiable, Sendable {
    enum Side: String, Sendable {
        case ligand = "Ligand"
        case protein = "Protein"
    }

    enum PolarRole: String, Sendable {
        case donor = "HBD"
        case acceptor = "HBA"
        case donorAcceptor = "HBD/HBA"
    }

    let id: String
    let side: Side
    let label: String
    let atomIndex: Int
    let position: SIMD3<Float>
    let role: PolarRole
    let buriedness: Float
    let estimatedPenaltyKcal: Float
}

struct PocketComplementarity: Sendable {
    let ligandFreeSASA: Float
    let ligandComplexSASA: Float
    let deltaSASA: Float
    let buriedFraction: Float
    let buriedApolarSASA: Float
    let buriedPolarSASA: Float
    let shapeComplementarity: Float
    let unfilledSubpocketVolume: Float
    let unfilledProbePositions: [SIMD3<Float>]
}

struct PoseAnalysisReport: Sendable {
    let poseLabel: String
    let mode: EnergyBreakdownMode
    let residueContributions: [ResidueEnergyContribution]
    let ligandContributions: [LigandAtomEnergyContribution]
    let bupas: [BUPAFinding]
    let complementarity: PocketComplementarity

    var totalDecomposedEnergy: Float {
        residueContributions.reduce(0) { $0 + $1.total }
    }

    var topStabilizingResidues: [ResidueEnergyContribution] {
        residueContributions.filter { $0.total < -0.05 }.sorted { $0.total < $1.total }
    }

    var topDestabilizingResidues: [ResidueEnergyContribution] {
        residueContributions.filter { $0.total > 0.05 }.sorted { $0.total > $1.total }
    }
}

// MARK: - Analyzer

enum PoseEnergyBreakdownAnalyzer {

    private static let probeRadius: Float = 1.4
    private static let fibonacciSphere: [SIMD3<Float>] = buildFibonacciSphere(samples: 92)

    private static let posResidues: Set<String> = ["LYS", "ARG", "HIP", "HSP"]
    private static let negResidues: Set<String> = ["ASP", "GLU"]
    private static let posAtoms: Set<String> = ["NZ", "NH1", "NH2", "NE", "ND1", "NE2"]
    private static let negAtoms: Set<String> = ["OD1", "OD2", "OE1", "OE2"]
    private static let aromaticResidues: Set<String> = ["PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"]

    private static func buildFibonacciSphere(samples n: Int) -> [SIMD3<Float>] {
        let goldenAngle = Float.pi * (3.0 - sqrt(5.0))
        var pts: [SIMD3<Float>] = []
        pts.reserveCapacity(n)
        for i in 0..<n {
            let y = 1.0 - (Float(i) / Float(max(n - 1, 1))) * 2.0
            let r = sqrt(max(0, 1.0 - y * y))
            let theta = goldenAngle * Float(i)
            pts.append(SIMD3<Float>(cos(theta) * r, y, sin(theta) * r))
        }
        return pts
    }

    /// Compute full per-residue energy decomposition, per-ligand-atom contribution map,
    /// buried unsatisfied polar atoms (BUPA), and pocket complementarity (ΔSASA, shape fit, unfilled cavity).
    static func analyze(
        proteinAtoms: [Atom],
        proteinResidues: [Residue],
        ligandHeavyAtoms: [Atom],
        ligandHeavyPositions: [SIMD3<Float>],
        ligandBonds: [Bond],
        poseLabel: String,
        pocketProbes: [SIMD3<Float>] = [],
        mode: EnergyBreakdownMode = .drusina,
        burialThreshold: Float = 0.70
    ) -> PoseAnalysisReport {
        let nLig = min(ligandHeavyAtoms.count, ligandHeavyPositions.count)
        guard nLig > 0, !proteinAtoms.isEmpty else {
            return PoseAnalysisReport(
                poseLabel: poseLabel,
                mode: mode,
                residueContributions: [],
                ligandContributions: [],
                bupas: [],
                complementarity: PocketComplementarity(
                    ligandFreeSASA: 0, ligandComplexSASA: 0, deltaSASA: 0,
                    buriedFraction: 0, buriedApolarSASA: 0, buriedPolarSASA: 0,
                    shapeComplementarity: 0, unfilledSubpocketVolume: 0, unfilledProbePositions: []
                )
            )
        }

        // Spatial cull protein atoms within 9.5 Å of ligand bounding box
        var ligMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var ligMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for i in 0..<nLig {
            ligMin = simd_min(ligMin, ligandHeavyPositions[i])
            ligMax = simd_max(ligMax, ligandHeavyPositions[i])
        }
        let cullMin = ligMin - SIMD3<Float>(repeating: 9.5)
        let cullMax = ligMax + SIMD3<Float>(repeating: 9.5)

        // Map protein atom index -> residue index
        var atomToResidueIndex = [Int](repeating: -1, count: proteinAtoms.count)
        for (rIdx, res) in proteinResidues.enumerated() {
            for aIdx in res.atomIndices where aIdx >= 0 && aIdx < proteinAtoms.count {
                atomToResidueIndex[aIdx] = rIdx
            }
        }

        struct LocalProtAtom {
            let origIndex: Int
            let residueIndex: Int
            let atom: Atom
            let resUpper: String
            let nameUpper: String
            let isWater: Bool
            let isMetal: Bool
            let isDonor: Bool
            let isAcceptor: Bool
            let partialCharge: Float
            let vdwRadius: Float
        }

        var localProt: [LocalProtAtom] = []
        localProt.reserveCapacity(512)
        var waterPositions: [SIMD3<Float>] = []

        for (idx, a) in proteinAtoms.enumerated() where a.element != .H {
            let p = a.position
            guard p.x >= cullMin.x && p.x <= cullMax.x &&
                  p.y >= cullMin.y && p.y <= cullMax.y &&
                  p.z >= cullMin.z && p.z <= cullMax.z else { continue }
            let resUpper = a.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            let nameUpper = a.name.trimmingCharacters(in: .whitespaces).uppercased()
            let isWater = Residue.isWaterName(resUpper)
            if isWater {
                if a.element == .O { waterPositions.append(p) }
            }
            let isMetal = ProteinPreparation.isStructuralMetalIon(a)
            let (isDon, isAcc) = proteinPolarRole(resUpper: resUpper, nameUpper: nameUpper, element: a.element, isWater: isWater)
            let q = approxProteinCharge(resUpper: resUpper, nameUpper: nameUpper, atom: a)
            localProt.append(LocalProtAtom(
                origIndex: idx,
                residueIndex: atomToResidueIndex[idx],
                atom: a,
                resUpper: resUpper,
                nameUpper: nameUpper,
                isWater: isWater,
                isMetal: isMetal,
                isDonor: isDon,
                isAcceptor: isAcc,
                partialCharge: q,
                vdwRadius: vdwRadiusFor(a.element)
            ))
        }

        // Ligand bond-order sums (for implicit H donor/acceptor typing)
        var ligBondOrderSum = [Float](repeating: 0, count: nLig)
        var ligDegree = [Int](repeating: 0, count: nLig)
        for b in ligandBonds {
            guard b.atomIndex1 < nLig, b.atomIndex2 < nLig else { continue }
            let orderVal: Float = switch b.order {
            case .single: 1.0
            case .double: 2.0
            case .triple: 3.0
            case .aromatic: 1.5
            }
            ligBondOrderSum[b.atomIndex1] += orderVal
            ligBondOrderSum[b.atomIndex2] += orderVal
            ligDegree[b.atomIndex1] += 1
            ligDegree[b.atomIndex2] += 1
        }

        var ligIsDonor = [Bool](repeating: false, count: nLig)
        var ligIsAcceptor = [Bool](repeating: false, count: nLig)
        var ligRadii = [Float](repeating: 1.9, count: nLig)
        for i in 0..<nLig {
            let a = ligandHeavyAtoms[i]
            ligRadii[i] = vdwRadiusFor(a.element)
            let (don, acc) = ligandPolarRole(atom: a, bondOrderSum: ligBondOrderSum[i], degree: ligDegree[i])
            ligIsDonor[i] = don
            ligIsAcceptor[i] = acc
        }

        // Step 1: Shrake-Rupley SASA (free vs complex) + Shape Complementarity (C + ARM64 NEON)
        var ligFreeSASA = [Float](repeating: 0, count: nLig)
        var ligComplexSASA = [Float](repeating: 0, count: nLig)
        var totalFreeSASA: Float = 0
        var totalComplexSASA: Float = 0
        var buriedApolarSASA: Float = 0
        var buriedPolarSASA: Float = 0
        var totalExposedSurfaceDots = 0
        var complementaryDots = 0

        let nonWaterProt = localProt.filter { !$0.isWater }
        let protPositions = nonWaterProt.map(\.atom.position)
        let protRadii = nonWaterProt.map(\.vdwRadius)
        let nNW = nonWaterProt.count
        var nwPx = [Float](repeating: 0, count: nNW)
        var nwPy = [Float](repeating: 0, count: nNW)
        var nwPz = [Float](repeating: 0, count: nNW)
        var nwPr = [Float](repeating: 0, count: nNW)
        for k in 0..<nNW {
            let p = nonWaterProt[k].atom.position
            nwPx[k] = p.x; nwPy[k] = p.y; nwPz[k] = p.z
            nwPr[k] = nonWaterProt[k].vdwRadius
        }

        var ligX = [Float](repeating: 0, count: nLig)
        var ligY = [Float](repeating: 0, count: nLig)
        var ligZ = [Float](repeating: 0, count: nLig)
        for i in 0..<nLig {
            let p = ligandHeavyPositions[i]
            ligX[i] = p.x; ligY[i] = p.y; ligZ[i] = p.z
        }

        let nDirs = fibonacciSphere.count
        var dirX = [Float](repeating: 0, count: nDirs)
        var dirY = [Float](repeating: 0, count: nDirs)
        var dirZ = [Float](repeating: 0, count: nDirs)
        for d in 0..<nDirs {
            dirX[d] = fibonacciSphere[d].x
            dirY[d] = fibonacciSphere[d].y
            dirZ[d] = fibonacciSphere[d].z
        }

        var exposed32: Int32 = 0
        var comp32: Int32 = 0
        druse_neon_pose_sasa_sc(
            ligX, ligY, ligZ, ligRadii, nLig,
            nwPx, nwPy, nwPz, nwPr, nNW,
            dirX, dirY, dirZ, nDirs,
            probeRadius,
            &ligFreeSASA, &ligComplexSASA,
            &exposed32, &comp32
        )
        totalExposedSurfaceDots = Int(exposed32)
        complementaryDots = Int(comp32)

        for i in 0..<nLig {
            let freeA = ligFreeSASA[i]
            let compA = ligComplexSASA[i]
            totalFreeSASA += freeA
            totalComplexSASA += compA
            let dA = max(0, freeA - compA)
            let isPolar = ligIsDonor[i] || ligIsAcceptor[i] || ligandHeavyAtoms[i].element == .N || ligandHeavyAtoms[i].element == .O
            if isPolar {
                buriedPolarSASA += dA
            } else {
                buriedApolarSASA += dA
            }
        }

        let ligBuriedness: [Float] = (0..<nLig).map { i in
            guard ligFreeSASA[i] > 0.5 else { return 1.0 }
            return min(1.0, max(0.0, 1.0 - ligComplexSASA[i] / ligFreeSASA[i]))
        }

        // Step 2: Pairwise Residue & Ligand Atom Energy Decomposition (C + ARM64 NEON)
        struct ResAccum {
            let chainID: String
            let resName: String
            let resSeq: Int
            let resIndex: Int
            var steric: Float = 0
            var hydrophobic: Float = 0
            var hbond: Float = 0
            var electrostatic: Float = 0
            var special: Float = 0
            var desolvation: Float = 0
            var closestDist: Float = .greatestFiniteMagnitude
        }

        var resMap: [String: ResAccum] = [:]
        var ligSteric = [Float](repeating: 0, count: nLig)
        var ligHydro = [Float](repeating: 0, count: nLig)
        var ligPolar = [Float](repeating: 0, count: nLig)
        var ligDesolv = [Float](repeating: 0, count: nLig)
        var ligPolarSatisfied = [Bool](repeating: false, count: nLig)
        var protPolarSatisfiedByLigand = [Bool](repeating: false, count: localProt.count)

        let dielectricScale: Float = (mode == .gbsa) ? 0.35 : 0.25

        // Build compact residue table & SoA arrays for NEON decomposition
        var resKeyToDense: [String: Int32] = [:]
        var resMeta: [(key: String, chainID: String, resName: String, resSeq: Int, resIndex: Int)] = []
        resMeta.reserveCapacity(128)

        let nLP = localProt.count
        var lpX = [Float](repeating: 0, count: nLP)
        var lpY = [Float](repeating: 0, count: nLP)
        var lpZ = [Float](repeating: 0, count: nLP)
        var lpR = [Float](repeating: 0, count: nLP)
        var lpQ = [Float](repeating: 0, count: nLP)
        var lpF = [UInt16](repeating: 0, count: nLP)
        var lpResIdx = [Int32](repeating: 0, count: nLP)
        let aromNames: Set<String> = ["CG", "CD1", "CD2", "CE1", "CE2", "CZ", "NE1", "ND1", "NE2"]

        for pk in 0..<nLP {
            let lp = localProt[pk]
            let p = lp.atom.position
            lpX[pk] = p.x; lpY[pk] = p.y; lpZ[pk] = p.z
            lpR[pk] = lp.vdwRadius
            lpQ[pk] = lp.partialCharge

            let rKey = "\(lp.atom.chainID):\(lp.resUpper)\(lp.atom.residueSeq)"
            let rIdx: Int32
            if let existing = resKeyToDense[rKey] {
                rIdx = existing
            } else {
                rIdx = Int32(resMeta.count)
                resKeyToDense[rKey] = rIdx
                resMeta.append((rKey, lp.atom.chainID, lp.resUpper, lp.atom.residueSeq, lp.residueIndex))
            }
            lpResIdx[pk] = rIdx

            var pf: UInt16 = 0
            if lp.isDonor { pf |= UInt16(DRUSE_PEB_P_DONOR) }
            if lp.isAcceptor { pf |= UInt16(DRUSE_PEB_P_ACC) }
            if (lp.atom.element == .C || lp.atom.element == .S) && !lp.isDonor && !lp.isAcceptor {
                pf |= UInt16(DRUSE_PEB_P_HYDRO)
            }
            if posResidues.contains(lp.resUpper) && posAtoms.contains(lp.nameUpper) { pf |= UInt16(DRUSE_PEB_P_POS) }
            if negResidues.contains(lp.resUpper) && negAtoms.contains(lp.nameUpper) { pf |= UInt16(DRUSE_PEB_P_NEG) }
            if lp.isMetal { pf |= UInt16(DRUSE_PEB_P_METAL) }
            if lp.atom.element == .O || lp.atom.element == .N { pf |= UInt16(DRUSE_PEB_P_ON) }
            if aromaticResidues.contains(lp.resUpper) && aromNames.contains(lp.nameUpper) { pf |= UInt16(DRUSE_PEB_P_AROM) }
            lpF[pk] = pf
        }

        var ligQ = [Float](repeating: 0, count: nLig)
        var ligF = [UInt16](repeating: 0, count: nLig)
        for li in 0..<nLig {
            let la = ligandHeavyAtoms[li]
            ligQ[li] = la.charge != 0 ? la.charge : Float(la.formalCharge) * 0.65
            var lf: UInt16 = 0
            if ligIsDonor[li] { lf |= UInt16(DRUSE_PEB_L_DONOR) }
            if ligIsAcceptor[li] { lf |= UInt16(DRUSE_PEB_L_ACC) }
            if (la.element == .C || la.element == .S || la.element == .Cl || la.element == .Br || la.element == .I)
                && !ligIsDonor[li] && !ligIsAcceptor[li] {
                lf |= UInt16(DRUSE_PEB_L_HYDRO)
            }
            if la.formalCharge > 0 || (la.element == .N && la.charge > 0.35) { lf |= UInt16(DRUSE_PEB_L_POS) }
            if la.formalCharge < 0 || (la.element == .O && la.charge < -0.45) { lf |= UInt16(DRUSE_PEB_L_NEG) }
            if la.element == .N || la.element == .O || la.element == .S { lf |= UInt16(DRUSE_PEB_L_NOS) }
            if la.element == .Cl { lf |= UInt16(DRUSE_PEB_L_CL) }
            if la.element == .Br { lf |= UInt16(DRUSE_PEB_L_BR) }
            if la.element == .I  { lf |= UInt16(DRUSE_PEB_L_I) }
            if la.element == .C  { lf |= UInt16(DRUSE_PEB_L_C) }
            ligF[li] = lf
        }

        let nRes = resMeta.count
        var rSteric = [Float](repeating: 0, count: nRes)
        var rHydro  = [Float](repeating: 0, count: nRes)
        var rHBond  = [Float](repeating: 0, count: nRes)
        var rElec   = [Float](repeating: 0, count: nRes)
        var rSpec   = [Float](repeating: 0, count: nRes)
        var rDist   = [Float](repeating: .greatestFiniteMagnitude, count: nRes)
        var rTouch  = [UInt8](repeating: 0, count: nRes)
        var lSatU8  = [UInt8](repeating: 0, count: nLig)
        var pSatU8  = [UInt8](repeating: 0, count: nLP)

        if nLP > 0 && nRes > 0 {
            druse_neon_pose_energy_decomp(
                lpX, lpY, lpZ, lpR, lpQ, lpF, lpResIdx, nLP,
                ligX, ligY, ligZ, ligRadii, ligQ, ligBuriedness, ligF, nLig,
                dielectricScale, nRes,
                &rSteric, &rHydro, &rHBond, &rElec, &rSpec, &rDist, &rTouch,
                &ligSteric, &ligHydro, &ligPolar, &lSatU8, &pSatU8
            )
        }

        for r in 0..<nRes where rTouch[r] != 0 {
            let meta = resMeta[r]
            resMap[meta.key] = ResAccum(
                chainID: meta.chainID,
                resName: meta.resName,
                resSeq: meta.resSeq,
                resIndex: meta.resIndex,
                steric: rSteric[r],
                hydrophobic: rHydro[r],
                hbond: rHBond[r],
                electrostatic: rElec[r],
                special: rSpec[r],
                desolvation: 0,
                closestDist: rDist[r]
            )
        }
        for li in 0..<nLig { ligPolarSatisfied[li] = lSatU8[li] != 0 }
        for pk in 0..<nLP  { protPolarSatisfiedByLigand[pk] = pSatU8[pk] != 0 }

        // Also mark ligand polar atoms touching bridging water molecules as satisfied
        if !waterPositions.isEmpty {
            for li in 0..<nLig where (ligIsDonor[li] || ligIsAcceptor[li]) && !ligPolarSatisfied[li] {
                if waterPositions.contains(where: { simd_distance_squared($0, ligandHeavyPositions[li]) <= 3.5 * 3.5 }) {
                    ligPolarSatisfied[li] = true
                }
            }
        }

        // Step 3: Buried Unsatisfied Polar Atoms (BUPA) — Ligand & Protein sides
        var bupas: [BUPAFinding] = []
        var ligIsBUPA = [Bool](repeating: false, count: nLig)

        for li in 0..<nLig {
            guard (ligIsDonor[li] || ligIsAcceptor[li]), !ligPolarSatisfied[li] else { continue }
            let burial = ligBuriedness[li]
            guard burial >= burialThreshold else { continue }
            let penalty = 1.65 * max(0, burial - 0.45)
            ligIsBUPA[li] = true
            ligDesolv[li] += penalty
            let atomName = ligandHeavyAtoms[li].name.trimmingCharacters(in: .whitespaces)
            let label = atomName.isEmpty ? "\(ligandHeavyAtoms[li].element.symbol)\(li + 1)" : atomName
            let role: BUPAFinding.PolarRole = (ligIsDonor[li] && ligIsAcceptor[li]) ? .donorAcceptor : (ligIsDonor[li] ? .donor : .acceptor)
            bupas.append(BUPAFinding(
                id: "lig-\(li)",
                side: .ligand,
                label: label,
                atomIndex: li,
                position: ligandHeavyPositions[li],
                role: role,
                buriedness: burial,
                estimatedPenaltyKcal: penalty
            ))
        }

        // Protein-side BUPAs: pocket polar atoms within 4.5 Å of ligand, not forming an intra-protein H-bond or ligand H-bond,
        // and buried upon complexation.
        var halfDirX: [Float] = [], halfDirY: [Float] = [], halfDirZ: [Float] = []
        halfDirX.reserveCapacity((nDirs + 1) / 2)
        halfDirY.reserveCapacity((nDirs + 1) / 2)
        halfDirZ.reserveCapacity((nDirs + 1) / 2)
        for di in stride(from: 0, to: nDirs, by: 2) {
            halfDirX.append(dirX[di]); halfDirY.append(dirY[di]); halfDirZ.append(dirZ[di])
        }
        // Map localProt index -> nonWaterProt index
        var lpToNW = [Int32](repeating: -1, count: nLP)
        var nwCursor: Int32 = 0
        for pk in 0..<nLP where !localProt[pk].isWater {
            lpToNW[pk] = nwCursor
            nwCursor += 1
        }

        for (pk, lp) in localProt.enumerated() {
            guard !lp.isWater, !lp.isMetal, (lp.isDonor || lp.isAcceptor), !protPolarSatisfiedByLigand[pk] else { continue }
            let pp = lp.atom.position
            // Must actually face the ligand (< 4.5 Å)
            let minLigD2 = (0..<nLig).map { simd_distance_squared(pp, ligandHeavyPositions[$0]) }.min() ?? .greatestFiniteMagnitude
            guard minLigD2 <= 4.5 * 4.5 else { continue }

            // Check if already satisfied by another protein polar atom (intra-protein H-bond / salt bridge)
            let intraSatisfied = localProt.indices.contains { other in
                guard other != pk else { return false }
                let oa = localProt[other]
                if oa.atom.chainID == lp.atom.chainID && oa.atom.residueSeq == lp.atom.residueSeq { return false }
                guard (lp.isDonor && oa.isAcceptor) || (lp.isAcceptor && oa.isDonor) || oa.isMetal else { return false }
                return simd_distance_squared(pp, oa.atom.position) <= 3.4 * 3.4
            }
            if intraSatisfied { continue }

            // Compute ligand-induced burial on this protein atom (4-wide NEON 46-ray check)
            var freeExposed32: Int32 = 0
            var complexExposed32: Int32 = 0
            druse_neon_bupa_burial(
                pp.x, pp.y, pp.z, lp.vdwRadius, lpToNW[pk],
                nwPx, nwPy, nwPz, nwPr, nNW,
                ligX, ligY, ligZ, ligRadii, nLig,
                halfDirX, halfDirY, halfDirZ, halfDirX.count,
                probeRadius,
                &freeExposed32, &complexExposed32
            )
            let freeExposed = Int(freeExposed32)
            let complexExposed = Int(complexExposed32)
            let totalDots = max(1, fibonacciSphere.count / 2)
            let complexBurial = 1.0 - Float(complexExposed) / Float(totalDots)
            let ligandBurialDelta = Float(freeExposed - complexExposed) / Float(max(freeExposed, 1))
            guard complexBurial >= burialThreshold && ligandBurialDelta >= 0.30 else { continue }

            let penalty = 1.40 * max(0, complexBurial - 0.45)
            let resKey = "\(lp.atom.chainID):\(lp.resUpper)\(lp.atom.residueSeq)"
            resMap[resKey]?.desolvation += penalty
            let role: BUPAFinding.PolarRole = (lp.isDonor && lp.isAcceptor) ? .donorAcceptor : (lp.isDonor ? .donor : .acceptor)
            bupas.append(BUPAFinding(
                id: "prot-\(lp.origIndex)",
                side: .protein,
                label: "\(resKey):\(lp.nameUpper)",
                atomIndex: lp.origIndex,
                position: pp,
                role: role,
                buriedness: complexBurial,
                estimatedPenaltyKcal: penalty
            ))
        }

        // Step 4: Unfilled subpocket volume / probes
        let unfilledProbes = computeUnfilledSubpocketProbes(
            ligandPositions: ligandHeavyPositions,
            ligandRadii: ligRadii,
            proteinPositions: protPositions,
            proteinRadii: protRadii,
            existingPocketProbes: pocketProbes
        )
        // Each 1.5 Å grid cell / probe corresponds to ~3.375 Å³ (or 1.5³)
        let unfilledVolume = Float(unfilledProbes.count) * 3.375

        let residueContributions = resMap.values.map { r in
            ResidueEnergyContribution(
                id: "\(r.chainID):\(r.resName)\(r.resSeq)",
                chainID: r.chainID,
                residueName: r.resName,
                residueSeq: r.resSeq,
                residueIndex: r.resIndex,
                steric: r.steric,
                hydrophobic: r.hydrophobic,
                hbond: r.hbond,
                electrostatic: r.electrostatic,
                special: r.special,
                desolvation: r.desolvation,
                closestDistance: r.closestDist
            )
        }.sorted { $0.total < $1.total }

        let ligandContributions = (0..<nLig).map { i in
            let a = ligandHeavyAtoms[i]
            let trimmed = a.name.trimmingCharacters(in: .whitespaces)
            return LigandAtomEnergyContribution(
                id: i,
                atomName: trimmed.isEmpty ? "\(a.element.symbol)\(i + 1)" : trimmed,
                element: a.element,
                position: ligandHeavyPositions[i],
                steric: ligSteric[i],
                hydrophobic: ligHydro[i],
                polar: ligPolar[i],
                desolvation: ligDesolv[i],
                buriedness: ligBuriedness[i],
                isBUPA: ligIsBUPA[i]
            )
        }

        let deltaSASA = max(0, totalFreeSASA - totalComplexSASA)
        let buriedFraction = totalFreeSASA > 1e-3 ? min(1, deltaSASA / totalFreeSASA) : 0
        let shapeComp = totalExposedSurfaceDots > 0 ? Float(complementaryDots) / Float(totalExposedSurfaceDots) : 0

        return PoseAnalysisReport(
            poseLabel: poseLabel,
            mode: mode,
            residueContributions: residueContributions,
            ligandContributions: ligandContributions,
            bupas: bupas.sorted { $0.estimatedPenaltyKcal > $1.estimatedPenaltyKcal },
            complementarity: PocketComplementarity(
                ligandFreeSASA: totalFreeSASA,
                ligandComplexSASA: totalComplexSASA,
                deltaSASA: deltaSASA,
                buriedFraction: buriedFraction,
                buriedApolarSASA: buriedApolarSASA,
                buriedPolarSASA: buriedPolarSASA,
                shapeComplementarity: shapeComp,
                unfilledSubpocketVolume: unfilledVolume,
                unfilledProbePositions: unfilledProbes
            )
        )
    }

    // MARK: - Color mapping for 3D & 2D energy overlays

    /// Map a per-atom or per-residue energy contribution (kcal/mol) to an RGBA color:
    ///   strongly stabilizing (< 0) -> emerald green
    ///   neutral (0)                -> light neutral gray
    ///   destabilizing (> 0)        -> coral/red
    static func contributionColor(energy: Float, scale: Float = 1.5) -> SIMD4<Float> {
        let t = max(-1.0, min(1.0, energy / max(scale, 0.1)))
        if t < 0 {
            let s = -t
            // neutral (0.82, 0.84, 0.86) -> green (0.12, 0.80, 0.44)
            return SIMD4<Float>(0.82 - 0.70 * s, 0.84 - 0.04 * s, 0.86 - 0.42 * s, 1.0)
        } else {
            let s = t
            // neutral (0.82, 0.84, 0.86) -> red (0.94, 0.24, 0.24)
            return SIMD4<Float>(0.82 + 0.12 * s, 0.84 - 0.60 * s, 0.86 - 0.62 * s, 1.0)
        }
    }

    // MARK: - Helpers

    private static func vdwRadiusFor(_ element: Element) -> Float {
        switch element {
        case .C: return 1.90
        case .N: return 1.70
        case .O: return 1.60
        case .S: return 2.00
        case .P: return 2.10
        case .F: return 1.50
        case .Cl: return 1.80
        case .Br: return 2.00
        case .I: return 2.20
        default: return element.vdwRadius
        }
    }

    private static func proteinPolarRole(
        resUpper: String, nameUpper: String, element: Element, isWater: Bool
    ) -> (donor: Bool, acceptor: Bool) {
        if isWater { return (true, true) }
        guard element == .N || element == .O || element == .S else { return (false, false) }
        if nameUpper == "N" { return (resUpper != "PRO", false) }
        if nameUpper == "O" || nameUpper == "OXT" { return (false, true) }
        switch (resUpper, nameUpper) {
        case ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("CYS", "SG"): return (true, true)
        case ("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"), ("TRP", "NE1"): return (true, false)
        case ("ASN", "ND2"), ("GLN", "NE2"): return (true, false)
        case ("ASN", "OD1"), ("GLN", "OE1"), ("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2"): return (false, true)
        case ("HIS", "ND1"), ("HIS", "NE2"): return (true, true)
        case ("HID", "ND1"), ("HSD", "ND1"), ("HIE", "NE2"), ("HSE", "NE2"), ("HIP", "ND1"), ("HIP", "NE2"): return (true, false)
        case ("HID", "NE2"), ("HSD", "NE2"), ("HIE", "ND1"), ("HSE", "ND1"): return (false, true)
        default:
            return (element == .N, element == .O)
        }
    }

    private static func ligandPolarRole(atom: Atom, bondOrderSum: Float, degree: Int) -> (donor: Bool, acceptor: Bool) {
        switch atom.element {
        case .N:
            let implicitH = max(0, 3 + atom.formalCharge - Int(bondOrderSum.rounded()))
            let isDonor = implicitH > 0 || atom.formalCharge > 0
            let isAcceptor = atom.formalCharge <= 0 && degree <= 3
            return (isDonor, isAcceptor)
        case .O:
            let implicitH = max(0, 2 + atom.formalCharge - Int(bondOrderSum.rounded()))
            return (implicitH > 0, true)
        case .S:
            let implicitH = max(0, 2 + atom.formalCharge - Int(bondOrderSum.rounded()))
            return (implicitH > 0, degree <= 2)
        default:
            return (false, false)
        }
    }

    private static func approxProteinCharge(resUpper: String, nameUpper: String, atom: Atom) -> Float {
        if abs(atom.charge) > 1e-3 { return atom.charge }
        switch (resUpper, nameUpper) {
        case ("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2"): return -0.80
        case ("LYS", "NZ"): return 0.65
        case ("ARG", "NH1"), ("ARG", "NH2"), ("ARG", "NE"): return 0.45
        case ("HIP", "ND1"), ("HIP", "NE2"), ("HSP", "ND1"), ("HSP", "NE2"): return 0.35
        case (_, "O"), (_, "OXT"): return -0.55
        case (_, "N"): return resUpper == "PRO" ? -0.20 : 0.25
        case ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"): return -0.35
        default: return 0.0
        }
    }

    private static func computeUnfilledSubpocketProbes(
        ligandPositions: [SIMD3<Float>],
        ligandRadii: [Float],
        proteinPositions: [SIMD3<Float>],
        proteinRadii: [Float],
        existingPocketProbes: [SIMD3<Float>]
    ) -> [SIMD3<Float>] {
        guard !ligandPositions.isEmpty, !proteinPositions.isEmpty else { return [] }

        // If pocket alpha-sphere probes were already detected, filter those adjacent to the ligand but unoccupied
        if !existingPocketProbes.isEmpty {
            return existingPocketProbes.filter { p in
                var minLigD2: Float = .greatestFiniteMagnitude
                for (i, lp) in ligandPositions.enumerated() {
                    let d2 = simd_distance_squared(p, lp)
                    if d2 < (ligandRadii[i] + 1.0) * (ligandRadii[i] + 1.0) { return false }
                    if d2 < minLigD2 { minLigD2 = d2 }
                }
                return minLigD2 <= 5.5 * 5.5
            }
        }

        // Otherwise run a lightweight 1.5 Å local cavity grid around the ligand
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for p in ligandPositions {
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
        }
        lo -= SIMD3<Float>(repeating: 4.5)
        hi += SIMD3<Float>(repeating: 4.5)
        let step: Float = 1.5

        var probes: [SIMD3<Float>] = []
        var x = lo.x
        while x <= hi.x {
            var y = lo.y
            while y <= hi.y {
                var z = lo.z
                while z <= hi.z {
                    let pt = SIMD3<Float>(x, y, z)
                    var minLigD2: Float = .greatestFiniteMagnitude
                    var tooCloseLig = false
                    for (i, lp) in ligandPositions.enumerated() {
                        let d2 = simd_distance_squared(pt, lp)
                        let rMin = ligandRadii[i] + 1.0
                        if d2 < rMin * rMin { tooCloseLig = true; break }
                        if d2 < minLigD2 { minLigD2 = d2 }
                    }
                    if !tooCloseLig && minLigD2 <= 5.0 * 5.0 {
                        var clashProt = false
                        var nearbyProtCount = 0
                        for (k, pp) in proteinPositions.enumerated() {
                            let d2 = simd_distance_squared(pt, pp)
                            let rMin = proteinRadii[k] + 1.2
                            if d2 < rMin * rMin { clashProt = true; break }
                            if d2 <= 5.5 * 5.5 { nearbyProtCount += 1 }
                        }
                        // Enclosed subpocket cavity point
                        if !clashProt && nearbyProtCount >= 8 {
                            probes.append(pt)
                        }
                    }
                    z += step
                }
                y += step
            }
            x += step
        }
        return probes
    }
}
