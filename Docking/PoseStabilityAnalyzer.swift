// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

// MARK: - Post-Analysis 2F: Short Dynamic Stability Mini-MD (Metal GPU / OpenMM CPU)

enum StabilityMDBackend: String, CaseIterable, Sendable {
    case auto = "auto"
    case metal = "metal"
    case openMM = "openmm"
}

struct StabilityFrameSample: Identifiable, Sendable {
    let id: Int
    let timePs: Float
    let rmsdAngstrom: Float
    let potentialEnergyKcal: Float
}

struct PLIFPersistenceItem: Identifiable, Sendable {
    var id: String { key.canonicalID }
    let key: PLIFBitKey
    let occupiedFrames: Int
    let totalFrames: Int

    var occupancyFraction: Float {
        totalFrames > 0 ? Float(occupiedFrames) / Float(totalFrames) : 0
    }
}

struct PoseStabilityReport: Sendable {
    enum Verdict: String, Sendable {
        case stable = "Stable"
        case moderate = "Moderate Drift"
        case unstable = "Unstable"
    }

    let poseLabel: String
    let durationPs: Float
    let temperatureK: Float
    let usedGBSA: Bool
    let backendName: String
    let frames: [StabilityFrameSample]
    let frameLigandPositions: [[SIMD3<Float>]]
    let meanRMSD: Float
    let maxRMSD: Float
    let finalRMSD: Float
    let plifPersistence: [PLIFPersistenceItem]
    let wallSeconds: Double

    var verdict: Verdict {
        if meanRMSD <= 1.5 && finalRMSD <= 2.0 { return .stable }
        if meanRMSD <= 2.5 { return .moderate }
        return .unstable
    }
}

enum PoseStabilityAnalyzer {

    private static let backboneNames: Set<String> = ["N", "CA", "C", "O", "OXT"]

    static var isMetalAvailable: Bool {
        MTLCreateSystemDefaultDevice() != nil
    }

    static var isAvailable: Bool {
        isMetalAvailable || druse_openmm_available()
    }

    static var openMMPlatformName: String {
        String(cString: druse_openmm_platform_name())
    }

    static var preferredBackendLabel: String {
        if isMetalAvailable { return "Metal GPU" }
        if druse_openmm_available() { return "OpenMM \(openMMPlatformName)" }
        return "Unavailable"
    }

    /// Run a short Langevin mini-MD of the ligand inside a tethered binding pocket
    /// (Metal GPU by default with OpenMM CPU fallback), returning RMSD-vs-time,
    /// per-frame ligand coordinates and PLIF interaction persistence.
    static func runStabilityMD(
        proteinAtoms: [Atom],
        proteinBonds: [Bond],
        ligandHeavyAtoms: [Atom],
        ligandHeavyPositions: [SIMD3<Float>],
        ligandBonds: [Bond],
        poseLabel: String,
        ligandName: String,
        durationPs: Float = 50.0,
        temperatureK: Float = 300.0,
        numFrames: Int = 40,
        useGBSA: Bool = true,
        backend: StabilityMDBackend = .auto
    ) -> Result<PoseStabilityReport, Error> {
        let start = Date()
        let nLig = min(ligandHeavyAtoms.count, ligandHeavyPositions.count)
        guard nLig > 0, !proteinAtoms.isEmpty else {
            return .failure(NSError(domain: "PoseStabilityAnalyzer", code: 2,
                                    userInfo: [NSLocalizedDescriptionKey: "Missing protein or ligand heavy atoms"]))
        }

        // Exact spherical pocket cull (8.0 Å around any ligand heavy atom) with fast AABB pre-filter
        let pocketShellRadius: Float = 8.0
        let pocketShellRadius2 = pocketShellRadius * pocketShellRadius
        let mobileSidechainRadius2: Float = 6.5 * 6.5

        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for p in ligandHeavyPositions.prefix(nLig) {
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
        }
        let cullMin = lo - SIMD3<Float>(repeating: pocketShellRadius)
        let cullMax = hi + SIMD3<Float>(repeating: pocketShellRadius)

        struct PocketEntry {
            let origIndex: Int
            let atom: Atom
            let isMobileSidechain: Bool
        }
        var pocketEntries: [PocketEntry] = []
        pocketEntries.reserveCapacity(400)

        for (idx, a) in proteinAtoms.enumerated() where a.element != .H {
            let p = a.position
            guard p.x >= cullMin.x && p.x <= cullMax.x &&
                  p.y >= cullMin.y && p.y <= cullMax.y &&
                  p.z >= cullMin.z && p.z <= cullMax.z else { continue }
            if Residue.isWaterName(a.residueName.trimmingCharacters(in: .whitespaces).uppercased()) { continue }

            var minLigD2: Float = .greatestFiniteMagnitude
            for lp in ligandHeavyPositions.prefix(nLig) {
                let d2 = simd_distance_squared(p, lp)
                if d2 < minLigD2 { minLigD2 = d2 }
            }
            guard minLigD2 <= pocketShellRadius2 else { continue }

            let nameUpper = a.name.trimmingCharacters(in: .whitespaces).uppercased()
            let isBackbone = !a.isHetAtom && backboneNames.contains(nameUpper)
            let isMetal = ProteinPreparation.isStructuralMetalIon(a)
            let isMobileSidechain = !isBackbone && !isMetal && minLigD2 <= mobileSidechainRadius2
            pocketEntries.append(PocketEntry(origIndex: idx, atom: a, isMobileSidechain: isMobileSidechain))
        }

        guard !pocketEntries.isEmpty else {
            return .failure(NSError(domain: "PoseStabilityAnalyzer", code: 3,
                                    userInfo: [NSLocalizedDescriptionKey: "No pocket protein atoms found near ligand"]))
        }

        // Order pocket atoms: mobile sidechains first, frozen backbone/shell second.
        // Contiguous packing enables rigid-shell skipping in Metal MD kernels.
        let mobileEntries = pocketEntries.filter(\.isMobileSidechain)
        let frozenEntries = pocketEntries.filter { !$0.isMobileSidechain }
        let orderedPocket = mobileEntries + frozenEntries
        let localProtAtoms = orderedPocket.map(\.atom)

        var origToLocalProt: [Int: Int] = [:]
        origToLocalProt.reserveCapacity(orderedPocket.count)
        for (localIdx, entry) in orderedPocket.enumerated() {
            origToLocalProt[entry.origIndex] = localIdx
        }

        // Pocket protein bonds (explicit if present in pocket, else distance-inferred within residue)
        var pocketBonds: [(Int, Int, Float)] = []
        var seenProtBonds = Set<UInt64>()
        for b in proteinBonds {
            if let i1 = origToLocalProt[b.atomIndex1], let i2 = origToLocalProt[b.atomIndex2], i1 != i2 {
                let loIdx = min(i1, i2), hiIdx = max(i1, i2)
                let key = (UInt64(loIdx) << 32) | UInt64(hiIdx)
                guard seenProtBonds.insert(key).inserted else { continue }
                let d = simd_distance(localProtAtoms[loIdx].position, localProtAtoms[hiIdx].position)
                if d >= 0.6 && d <= 2.6 {
                    pocketBonds.append((loIdx, hiIdx, d))
                }
            }
        }
        if pocketBonds.isEmpty {
            for i in 0..<localProtAtoms.count {
                let ai = localProtAtoms[i]
                for j in (i + 1)..<localProtAtoms.count {
                    let aj = localProtAtoms[j]
                    guard ai.chainID == aj.chainID && abs(ai.residueSeq - aj.residueSeq) <= 1 else { continue }
                    let d = simd_distance(ai.position, aj.position)
                    if d >= 0.9 && d <= 1.95 {
                        pocketBonds.append((i, j, d))
                    }
                }
            }
        }

        // Try Metal GPU backend first when selected or auto
        if backend == .metal || backend == .auto {
            if let metalOut = runMetalStabilityMD(
                localProtAtoms: localProtAtoms,
                numMobileProt: mobileEntries.count,
                pocketBonds: pocketBonds,
                ligandHeavyAtoms: ligandHeavyAtoms,
                ligandHeavyPositions: ligandHeavyPositions,
                ligandBonds: ligandBonds,
                nLig: nLig,
                durationPs: durationPs,
                temperatureK: temperatureK,
                numFrames: numFrames,
                useGBSA: useGBSA
            ) {
                return .success(buildReport(
                    poseLabel: poseLabel,
                    ligandName: ligandName,
                    durationPs: durationPs,
                    temperatureK: temperatureK,
                    useGBSA: useGBSA,
                    backendName: "Metal GPU",
                    localProtAtoms: localProtAtoms,
                    ligandHeavyAtoms: ligandHeavyAtoms,
                    ligandHeavyPositions: ligandHeavyPositions,
                    nLig: nLig,
                    frameTimesPs: metalOut.frameTimesPs,
                    frameEnergiesKcal: metalOut.frameEnergiesKcal,
                    allPositions: metalOut.ligandTrajectory,
                    wallSeconds: Date().timeIntervalSince(start)
                ))
            } else if backend == .metal {
                return .failure(NSError(domain: "PoseStabilityAnalyzer", code: 6,
                                        userInfo: [NSLocalizedDescriptionKey: "Metal stability MD failed or no Metal device available"]))
            }
        }

        // OpenMM CPU fallback (or explicit backend == .openMM)
        guard druse_openmm_available() else {
            return .failure(NSError(domain: "PoseStabilityAnalyzer", code: 1,
                                    userInfo: [NSLocalizedDescriptionKey: "Neither Metal nor OpenMM is available in this build"]))
        }

        return runOpenMMStabilityMD(
            localProtAtoms: localProtAtoms,
            numMobileProt: mobileEntries.count,
            pocketBonds: pocketBonds,
            ligandHeavyAtoms: ligandHeavyAtoms,
            ligandHeavyPositions: ligandHeavyPositions,
            ligandBonds: ligandBonds,
            nLig: nLig,
            poseLabel: poseLabel,
            ligandName: ligandName,
            durationPs: durationPs,
            temperatureK: temperatureK,
            numFrames: numFrames,
            useGBSA: useGBSA,
            start: start
        )
    }

    // MARK: - Metal GPU Stability Mini-MD

    private static func runMetalStabilityMD(
        localProtAtoms: [Atom],
        numMobileProt: Int,
        pocketBonds: [(Int, Int, Float)],
        ligandHeavyAtoms: [Atom],
        ligandHeavyPositions: [SIMD3<Float>],
        ligandBonds: [Bond],
        nLig: Int,
        durationPs: Float,
        temperatureK: Float,
        numFrames: Int,
        useGBSA: Bool
    ) -> ComplexMDTrajectoryOutput? {
        guard let device = MTLCreateSystemDefaultDevice(),
              let refiner = ComplexRefiner(device: device) else { return nil }

        let nProt = localProtAtoms.count
        let nTotal = nLig + nProt
        let nMobile = nLig + numMobileProt

        var complexAtoms: [ComplexAtomGPU] = []
        var initialPositions: [SIMD4<Float>] = []
        complexAtoms.reserveCapacity(nTotal)
        initialPositions.reserveCapacity(nTotal)

        // 1. Ligand atoms [0 ..< nLig] — mobile, free (tetherK = 0)
        for i in 0..<nLig {
            let a = ligandHeavyAtoms[i]
            let p = ligandHeavyPositions[i]
            let lj = ComplexForceFieldBuilder.ljParams(element: a.element)
            let gb = ComplexForceFieldBuilder.mbondi2Params(element: a.element)
            let q = abs(a.charge) > 1e-4 ? a.charge : Float(a.formalCharge) * 0.6
            let mass = max(1.0, a.element.mass)
            complexAtoms.append(ComplexAtomGPU(
                refPos: p,
                charge: q,
                sigma: lj.sigma,
                epsilon: lj.epsilon,
                bornRadius: gb.bornRadius,
                bornScale: gb.scale,
                vdwRadius: gb.vdw,
                tetherK: 0.0,
                flags: UInt32(COMPLEX_ATOM_LIGAND | COMPLEX_ATOM_MOBILE),
                invMass: 1.0 / mass
            ))
            initialPositions.append(SIMD4<Float>(p.x, p.y, p.z, 0))
        }

        // 2. Pocket atoms: mobile sidechains [nLig ..< nMobile], frozen backbone/shell [nMobile ..< nTotal]
        // 250 kJ/mol/nm² = 0.5975 kcal/mol/Å² soft harmonic tether on mobile pocket sidechains.
        let sidechainTetherK: Float = 0.60
        for idx in 0..<nProt {
            let a = localProtAtoms[idx]
            let p = a.position
            let isMobile = idx < numMobileProt
            let lj = ComplexForceFieldBuilder.ljParams(element: a.element)
            let gb = ComplexForceFieldBuilder.mbondi2Params(element: a.element)
            let q = ComplexForceFieldBuilder.receptorPartialCharge(for: a)
            let mass = max(1.0, a.element.mass)
            var flags: UInt32 = 0
            if isMobile { flags |= UInt32(COMPLEX_ATOM_MOBILE) }
            complexAtoms.append(ComplexAtomGPU(
                refPos: p,
                charge: q,
                sigma: lj.sigma,
                epsilon: lj.epsilon,
                bornRadius: gb.bornRadius,
                bornScale: gb.scale,
                vdwRadius: gb.vdw,
                tetherK: isMobile ? sidechainTetherK : 0.0,
                flags: flags,
                invMass: isMobile ? (1.0 / mass) : 0.0
            ))
            initialPositions.append(SIMD4<Float>(p.x, p.y, p.z, 0))
        }

        // 3. Unified bond graph (full adjacency for 1-2/1-3/1-4 exclusions; mobile-touching bonds for GPU)
        var adj = [[(neighbor: Int, order: Float)]](repeating: [], count: nTotal)
        var bonds: [ComplexBondGPU] = []
        var seenBonds = Set<UInt64>()

        func addBond(_ u: Int, _ v: Int, length: Float, k: Float, order: Float) {
            guard u != v, u >= 0, v >= 0, u < nTotal, v < nTotal else { return }
            let lo = min(u, v), hi = max(u, v)
            let key = (UInt64(lo) << 32) | UInt64(hi)
            guard seenBonds.insert(key).inserted else { return }
            adj[lo].append((hi, order))
            adj[hi].append((lo, order))
            if lo < nMobile || hi < nMobile {
                bonds.append(ComplexBondGPU(a: UInt32(lo), b: UInt32(hi), length: max(length, 0.9), k: k))
            }
        }

        for b in ligandBonds where b.atomIndex1 < nLig && b.atomIndex2 < nLig && b.atomIndex1 != b.atomIndex2 {
            let d = simd_distance(ligandHeavyPositions[b.atomIndex1], ligandHeavyPositions[b.atomIndex2])
            let order: Float = (b.order == .double) ? 2.0 : (b.order == .triple ? 3.0 : (b.order == .aromatic ? 1.5 : 1.0))
            let k: Float = order >= 1.5 ? 460.0 : 320.0
            addBond(b.atomIndex1, b.atomIndex2, length: d > 0.7 ? d : 1.5, k: k, order: order)
        }
        for (u, v, d) in pocketBonds {
            addBond(nLig + u, nLig + v, length: d, k: 310.0, order: 1.0)
        }

        // 4. Harmonic angles touching at least one mobile atom (equilibrium from initial coordinates)
        var angles: [ComplexAngleGPU] = []
        angles.reserveCapacity(bonds.count * 2)
        for center in 0..<nTotal {
            let nbrs = adj[center]
            guard nbrs.count >= 2 else { continue }
            for aIdx in 0..<nbrs.count {
                let i = nbrs[aIdx].neighbor
                for bIdx in (aIdx + 1)..<nbrs.count {
                    let k = nbrs[bIdx].neighbor
                    guard i < nMobile || center < nMobile || k < nMobile else { continue }
                    let pi = complexAtoms[i].refPos
                    let pj = complexAtoms[center].refPos
                    let pk = complexAtoms[k].refPos
                    let v1 = pi - pj
                    let v2 = pk - pj
                    let l1 = simd_length(v1), l2 = simd_length(v2)
                    guard l1 > 1e-4, l2 > 1e-4 else { continue }
                    let cosT = max(-0.999, min(0.999, simd_dot(v1 / l1, v2 / l2)))
                    let theta0 = acos(cosT)
                    let isLigAngle = i < nLig && center < nLig && k < nLig
                    angles.append(ComplexAngleGPU(
                        i: UInt32(i), j: UInt32(center), k: UInt32(k),
                        theta0: theta0, forceK: isLigAngle ? 65.0 : 50.0, _pad0: 0
                    ))
                }
            }
        }

        // 5. Periodic torsions on ligand + mobile sidechain bonds
        var torsions: [ComplexTorsionGPU] = []
        torsions.reserveCapacity(bonds.count)
        for b in bonds {
            let j = Int(b.a), k = Int(b.b)
            guard j < nMobile || k < nMobile else { continue }
            let jNbrs = adj[j].filter { $0.neighbor != k }
            let kNbrs = adj[k].filter { $0.neighbor != j }
            guard let i = jNbrs.first?.neighbor,
                  let l = kNbrs.first(where: { $0.neighbor != i })?.neighbor else { continue }
            let bondOrder = adj[j].first(where: { $0.neighbor == k })?.order ?? 1.0
            let isRigid = bondOrder >= 1.4
            let isLigBond = j < nLig && k < nLig
            let barrier: Float = isRigid ? 4.3 : (isLigBond ? 0.36 : 0.25)
            let period: Float = isRigid ? 2.0 : 3.0
            let phase: Float = isRigid ? Float.pi : 0.0
            torsions.append(ComplexTorsionGPU(
                i: UInt32(i), j: UInt32(j), k: UInt32(k), l: UInt32(l),
                v: barrier, phase: phase, periodicity: period, _pad0: 0
            ))
        }

        // 6. Sorted CSR 1-2 / 1-3 exclusion & 1-4 scaling list (only needed for mobile atoms)
        var exclOffsets = [UInt32](repeating: 0, count: nTotal + 1)
        var exclPairs: [ComplexExclusionPairGPU] = []
        exclPairs.reserveCapacity(nMobile * 12)

        for i in 0..<nTotal {
            exclOffsets[i] = UInt32(exclPairs.count)
            guard i < nMobile else { continue }
            var pairs12 = Set<Int>()
            var pairs13 = Set<Int>()
            var pairs14 = Set<Int>()
            for (n1, _) in adj[i] {
                pairs12.insert(n1)
                for (n2, _) in adj[n1] where n2 != i {
                    pairs13.insert(n2)
                    for (n3, _) in adj[n2] where n3 != n1 && n3 != i {
                        pairs14.insert(n3)
                    }
                }
            }
            pairs13.subtract(pairs12)
            pairs14.subtract(pairs12)
            pairs14.subtract(pairs13)

            var entries: [(partner: Int, lj: Float, elec: Float)] = []
            entries.reserveCapacity(pairs12.count + pairs13.count + pairs14.count)
            for p in pairs12 { entries.append((p, 0.0, 0.0)) }
            for p in pairs13 { entries.append((p, 0.0, 0.0)) }
            for p in pairs14 { entries.append((p, 0.5, 0.8333333)) }
            entries.sort { $0.partner < $1.partner }

            for e in entries {
                exclPairs.append(ComplexExclusionPairGPU(
                    partner: UInt32(e.partner),
                    ljScale: e.lj,
                    elecScale: e.elec,
                    _pad0: 0
                ))
            }
        }
        exclOffsets[nTotal] = UInt32(exclPairs.count)

        let system = ComplexSystem(
            atoms: complexAtoms,
            initialPositions: initialPositions,
            bonds: bonds,
            angles: angles,
            torsions: torsions,
            exclOffsets: exclOffsets,
            exclPairs: exclPairs,
            numLigandAtoms: nLig,
            proteinAtomIndexMap: [],
            ligandRotors: 0
        )

        return refiner.runLangevinMD(
            system: system,
            numMobileAtoms: nMobile,
            durationPs: durationPs,
            temperatureK: temperatureK,
            numFrames: numFrames,
            useGBSA: useGBSA
        )
    }

    // MARK: - OpenMM CPU Stability Mini-MD Fallback

    private static func runOpenMMStabilityMD(
        localProtAtoms: [Atom],
        numMobileProt: Int,
        pocketBonds: [(Int, Int, Float)],
        ligandHeavyAtoms: [Atom],
        ligandHeavyPositions: [SIMD3<Float>],
        ligandBonds: [Bond],
        nLig: Int,
        poseLabel: String,
        ligandName: String,
        durationPs: Float,
        temperatureK: Float,
        numFrames: Int,
        useGBSA: Bool,
        start: Date
    ) -> Result<PoseStabilityReport, Error> {
        var cProtAtoms: [DruseOpenMMAtom] = []
        cProtAtoms.reserveCapacity(localProtAtoms.count)
        for (idx, a) in localProtAtoms.enumerated() {
            let p = a.position
            let (sigNm, epsKJ) = ljParameters(for: a.element)
            let q = ComplexForceFieldBuilder.receptorPartialCharge(for: a)
            cProtAtoms.append(DruseOpenMMAtom(
                x: p.x, y: p.y, z: p.z,
                charge: q,
                sigmaNm: sigNm,
                epsilonKJ: epsKJ,
                mass: max(1.0, a.element.mass),
                atomicNum: Int32(a.element.rawValue),
                isPocket: idx < numMobileProt
            ))
        }

        let cProtBonds: [DruseOpenMMBond] = pocketBonds.map { (i1, i2, d) in
            DruseOpenMMBond(atom1: Int32(i1), atom2: Int32(i2), lengthNm: max(0.09, d / 10.0))
        }

        var cLigAtoms: [DruseOpenMMAtom] = []
        cLigAtoms.reserveCapacity(nLig)
        for i in 0..<nLig {
            let a = ligandHeavyAtoms[i]
            let p = ligandHeavyPositions[i]
            let (sigNm, epsKJ) = ljParameters(for: a.element)
            let q = abs(a.charge) > 1e-4 ? a.charge : Float(a.formalCharge) * 0.6
            cLigAtoms.append(DruseOpenMMAtom(
                x: p.x, y: p.y, z: p.z,
                charge: q,
                sigmaNm: sigNm,
                epsilonKJ: epsKJ,
                mass: max(1.0, a.element.mass),
                atomicNum: Int32(a.element.rawValue),
                isPocket: true
            ))
        }

        var ligAdj = Array(repeating: [Int](), count: nLig)
        var cLigBonds: [DruseOpenMMBond] = []
        for b in ligandBonds where b.atomIndex1 < nLig && b.atomIndex2 < nLig && b.atomIndex1 != b.atomIndex2 {
            let dNm = simd_distance(ligandHeavyPositions[b.atomIndex1], ligandHeavyPositions[b.atomIndex2]) / 10.0
            cLigBonds.append(DruseOpenMMBond(atom1: Int32(b.atomIndex1), atom2: Int32(b.atomIndex2), lengthNm: max(0.10, dNm)))
            ligAdj[b.atomIndex1].append(b.atomIndex2)
            ligAdj[b.atomIndex2].append(b.atomIndex1)
        }

        var cLigAngles: [DruseOpenMMAngle] = []
        for center in 0..<nLig {
            let nbrs = ligAdj[center]
            guard nbrs.count >= 2 else { continue }
            for a in 0..<nbrs.count {
                for b in (a + 1)..<nbrs.count {
                    let i1 = nbrs[a], i3 = nbrs[b]
                    let v1 = simd_normalize(ligandHeavyPositions[i1] - ligandHeavyPositions[center])
                    let v2 = simd_normalize(ligandHeavyPositions[i3] - ligandHeavyPositions[center])
                    let cosA = max(-1.0, min(1.0, simd_dot(v1, v2)))
                    let deg = acos(cosA) * (180.0 / Float.pi)
                    cLigAngles.append(DruseOpenMMAngle(
                        atom1: Int32(i1), atom2: Int32(center), atom3: Int32(i3),
                        angleDegrees: deg, forceConstant: 420.0
                    ))
                }
            }
        }

        var cLigTorsions: [DruseOpenMMTorsion] = []
        for b in ligandBonds where b.atomIndex1 < nLig && b.atomIndex2 < nLig {
            let j = b.atomIndex1, k = b.atomIndex2
            guard let i = ligAdj[j].first(where: { $0 != k }),
                  let l = ligAdj[k].first(where: { $0 != j && $0 != i }) else { continue }
            let period: Int32 = (b.order == .aromatic || b.order == .double) ? 2 : 3
            let kTor: Float = (b.order == .aromatic || b.order == .double) ? 18.0 : 1.5
            let phase: Float = (b.order == .aromatic || b.order == .double) ? 180.0 : 0.0
            cLigTorsions.append(DruseOpenMMTorsion(
                atom1: Int32(i), atom2: Int32(j), atom3: Int32(k), atom4: Int32(l),
                periodicity: period, phaseDegrees: phase, forceConstant: kTor
            ))
        }

        let rawPtr: UnsafeMutablePointer<DruseOpenMMStabilityResult>? = cProtAtoms.withUnsafeBufferPointer { pBuf in
            cProtBonds.withUnsafeBufferPointer { pbBuf in
                cLigAtoms.withUnsafeBufferPointer { lBuf in
                    cLigBonds.withUnsafeBufferPointer { lbBuf in
                        cLigAngles.withUnsafeBufferPointer { laBuf in
                            cLigTorsions.withUnsafeBufferPointer { ltBuf in
                                druse_openmm_stability_md(
                                    pBuf.baseAddress, Int32(cProtAtoms.count),
                                    pbBuf.baseAddress, Int32(cProtBonds.count),
                                    lBuf.baseAddress, Int32(cLigAtoms.count),
                                    lbBuf.baseAddress, Int32(cLigBonds.count),
                                    laBuf.baseAddress, Int32(cLigAngles.count),
                                    ltBuf.baseAddress, Int32(cLigTorsions.count),
                                    durationPs, temperatureK, Int32(numFrames), useGBSA
                                )
                            }
                        }
                    }
                }
            }
        }

        guard let ptr = rawPtr else {
            return .failure(NSError(domain: "PoseStabilityAnalyzer", code: 4,
                                    userInfo: [NSLocalizedDescriptionKey: "OpenMM stability MD returned nil"]))
        }
        defer { druse_free_openmm_stability_result(ptr) }

        let res = ptr.pointee
        guard res.success, res.frameCount > 0, res.ligandAtomCount == nLig,
              let timesPtr = res.frameTimesPs,
              let energiesPtr = res.frameEnergiesKcal,
              let trajPtr = res.ligandTrajectoryXYZ else {
            let msg = withUnsafePointer(to: res.errorMessage) {
                $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) }
            }
            return .failure(NSError(domain: "PoseStabilityAnalyzer", code: 5,
                                    userInfo: [NSLocalizedDescriptionKey: msg.isEmpty ? "OpenMM MD failed" : msg]))
        }

        let fCount = Int(res.frameCount)
        var frameTimes: [Float] = []
        var frameEnergies: [Float] = []
        var allPositions: [[SIMD3<Float>]] = []
        frameTimes.reserveCapacity(fCount)
        frameEnergies.reserveCapacity(fCount)
        allPositions.reserveCapacity(fCount)

        for f in 0..<fCount {
            var pos: [SIMD3<Float>] = []
            pos.reserveCapacity(nLig)
            let base = f * nLig * 3
            for i in 0..<nLig {
                pos.append(SIMD3<Float>(trajPtr[base + 3 * i], trajPtr[base + 3 * i + 1], trajPtr[base + 3 * i + 2]))
            }
            frameTimes.append(timesPtr[f])
            frameEnergies.append(energiesPtr[f])
            allPositions.append(pos)
        }

        return .success(buildReport(
            poseLabel: poseLabel,
            ligandName: ligandName,
            durationPs: durationPs,
            temperatureK: temperatureK,
            useGBSA: useGBSA,
            backendName: "OpenMM \(openMMPlatformName)",
            localProtAtoms: localProtAtoms,
            ligandHeavyAtoms: ligandHeavyAtoms,
            ligandHeavyPositions: ligandHeavyPositions,
            nLig: nLig,
            frameTimesPs: frameTimes,
            frameEnergiesKcal: frameEnergies,
            allPositions: allPositions,
            wallSeconds: Date().timeIntervalSince(start)
        ))
    }

    // MARK: - Trajectory Analysis (RMSD + PLIF Persistence)

    private static func buildReport(
        poseLabel: String,
        ligandName: String,
        durationPs: Float,
        temperatureK: Float,
        useGBSA: Bool,
        backendName: String,
        localProtAtoms: [Atom],
        ligandHeavyAtoms: [Atom],
        ligandHeavyPositions: [SIMD3<Float>],
        nLig: Int,
        frameTimesPs: [Float],
        frameEnergiesKcal: [Float],
        allPositions: [[SIMD3<Float>]],
        wallSeconds: Double
    ) -> PoseStabilityReport {
        let fCount = allPositions.count
        var frames: [StabilityFrameSample] = []
        var bitCounts: [PLIFBitKey: Int] = [:]
        frames.reserveCapacity(fCount)

        for f in 0..<fCount {
            let pos = allPositions[f]
            var sumSq: Float = 0
            for i in 0..<nLig {
                sumSq += simd_distance_squared(pos[i], ligandHeavyPositions[i])
            }
            let rmsd = sqrt(sumSq / Float(nLig))
            frames.append(StabilityFrameSample(
                id: f,
                timePs: frameTimesPs[f],
                rmsdAngstrom: rmsd,
                potentialEnergyKcal: frameEnergiesKcal[f]
            ))

            let fp = PLIFAnalyzer.computeFingerprint(
                proteinAtoms: localProtAtoms,
                ligandHeavyAtoms: ligandHeavyAtoms,
                ligandPositions: pos,
                poseIndex: f,
                ligandName: ligandName,
                score: frameEnergiesKcal[f]
            )
            for bit in fp.bits {
                bitCounts[bit, default: 0] += 1
            }
        }

        let rmsds = frames.map(\.rmsdAngstrom)
        let meanRMSD = rmsds.reduce(0, +) / Float(max(rmsds.count, 1))
        let maxRMSD = rmsds.max() ?? 0
        let finalRMSD = rmsds.last ?? 0
        let persistence = bitCounts.map {
            PLIFPersistenceItem(key: $0.key, occupiedFrames: $0.value, totalFrames: fCount)
        }.sorted {
            $0.occupiedFrames != $1.occupiedFrames ? $0.occupiedFrames > $1.occupiedFrames : $0.key < $1.key
        }

        return PoseStabilityReport(
            poseLabel: poseLabel,
            durationPs: durationPs,
            temperatureK: temperatureK,
            usedGBSA: useGBSA,
            backendName: backendName,
            frames: frames,
            frameLigandPositions: allPositions,
            meanRMSD: meanRMSD,
            maxRMSD: maxRMSD,
            finalRMSD: finalRMSD,
            plifPersistence: persistence,
            wallSeconds: wallSeconds
        )
    }

    private static func ljParameters(for element: Element) -> (sigmaNm: Float, epsilonKJ: Float) {
        switch element {
        case .C:  return (0.340, 0.360)
        case .N:  return (0.325, 0.711)
        case .O:  return (0.296, 0.879)
        case .S:  return (0.356, 1.046)
        case .P:  return (0.374, 0.837)
        case .F:  return (0.312, 0.255)
        case .Cl: return (0.347, 1.109)
        case .Br: return (0.373, 1.339)
        case .I:  return (0.400, 1.674)
        default:  return (0.330, 0.400)
        }
    }
}
