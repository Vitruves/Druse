// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Protein–Ligand Interaction Fingerprints (PLIF, Jalon 5A)

enum PLIFInteractionBit: String, CaseIterable, Sendable, Hashable, Codable {
    case bbHBondDonor    = "bb_hbd"
    case bbHBondAcceptor = "bb_hba"
    case scHBondDonor    = "sc_hbd"
    case scHBondAcceptor = "sc_hba"
    case ionic           = "ionic"
    case piStack         = "pi_stack"
    case piCation        = "pi_cation"
    case halogen         = "halogen"
    case metal           = "metal"
    case hydrophobic     = "hydrophobic"
    case waterBridge     = "water_bridge"

    var displayName: String {
        switch self {
        case .bbHBondDonor:    return "Backbone HBD"
        case .bbHBondAcceptor: return "Backbone HBA"
        case .scHBondDonor:    return "Sidechain HBD"
        case .scHBondAcceptor: return "Sidechain HBA"
        case .ionic:           return "Ionic / Salt Bridge"
        case .piStack:         return "π-π Stacking"
        case .piCation:        return "π-Cation"
        case .halogen:         return "Halogen Bond"
        case .metal:           return "Metal Coord"
        case .hydrophobic:     return "Hydrophobic"
        case .waterBridge:     return "Water Bridge"
        }
    }

    /// Match user shorthand tokens such as `hbd`, `hba`, `hbond`, `ionic`, `pi`, `metal`, `hydrophobic`, `halogen`, `water`.
    func matchesFilter(_ token: String) -> Bool {
        let t = token.lowercased().trimmingCharacters(in: .whitespaces)
        if t == rawValue || t == "*" { return true }
        switch t {
        case "hbd", "donor":
            return self == .bbHBondDonor || self == .scHBondDonor
        case "hba", "acceptor":
            return self == .bbHBondAcceptor || self == .scHBondAcceptor
        case "hbond", "hb":
            return self == .bbHBondDonor || self == .bbHBondAcceptor || self == .scHBondDonor || self == .scHBondAcceptor
        case "salt", "saltbridge", "salt-bridge", "ionic":
            return self == .ionic
        case "pi", "pistack", "pi-stack", "aromatic":
            return self == .piStack || self == .piCation
        case "water", "bridge":
            return self == .waterBridge
        case "hydro", "hyd":
            return self == .hydrophobic
        default:
            return false
        }
    }
}

struct PLIFBitKey: Hashable, Sendable, Codable, Comparable {
    let chainID: String
    let residueName: String
    let residueSeq: Int
    let bit: PLIFInteractionBit

    var canonicalID: String {
        let ch = chainID.isEmpty ? "_" : chainID
        return "\(ch):\(residueName)\(residueSeq):\(bit.rawValue)"
    }

    static func < (lhs: PLIFBitKey, rhs: PLIFBitKey) -> Bool {
        if lhs.chainID != rhs.chainID { return lhs.chainID < rhs.chainID }
        if lhs.residueSeq != rhs.residueSeq { return lhs.residueSeq < rhs.residueSeq }
        return lhs.bit.rawValue < rhs.bit.rawValue
    }
}

struct PLIFPoseFingerprint: Identifiable, Sendable {
    var id: Int { poseIndex }
    let poseIndex: Int
    let ligandName: String
    let score: Float
    let bits: Set<PLIFBitKey>
    var tanimotoToReference: Float?
}

struct PLIFBitSummary: Sendable {
    let key: PLIFBitKey
    let count: Int
    let frequency: Float
}

struct PLIFCluster: Identifiable, Sendable {
    let id: Int
    let representative: PLIFPoseFingerprint
    let memberIndices: [Int]
    let sharedBits: Set<PLIFBitKey>
}

enum PLIFAnalyzer {

    private static let backboneNames: Set<String> = ["N", "CA", "C", "O", "OXT"]
    private static let aromaticResidues: Set<String> = ["PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"]
    private static let posResidues: Set<String> = ["LYS", "ARG", "HIP"]
    private static let negResidues: Set<String> = ["ASP", "GLU"]
    private static let posAtoms: Set<String> = ["NZ", "NH1", "NH2", "NE", "ND1", "NE2"]
    private static let negAtoms: Set<String> = ["OD1", "OD2", "OE1", "OE2"]

    /// Compute the complete 11-bit-per-residue PLIF for one ligand pose against `proteinAtoms`.
    static func computeFingerprint(
        proteinAtoms: [Atom],
        ligandHeavyAtoms: [Atom],
        ligandPositions: [SIMD3<Float>],
        poseIndex: Int,
        ligandName: String,
        score: Float
    ) -> PLIFPoseFingerprint {
        let nLig = min(ligandHeavyAtoms.count, ligandPositions.count)
        guard nLig > 0, !proteinAtoms.isEmpty else {
            return PLIFPoseFingerprint(poseIndex: poseIndex, ligandName: ligandName, score: score, bits: [], tanimotoToReference: nil)
        }

        // Compute ligand bounding sphere for fast spatial culling (cutoff + 5.5 Å)
        var ligMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var ligMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for i in 0..<nLig {
            ligMin = simd_min(ligMin, ligandPositions[i])
            ligMax = simd_max(ligMax, ligandPositions[i])
        }
        let cullMin = ligMin - SIMD3<Float>(repeating: 5.8)
        let cullMax = ligMax + SIMD3<Float>(repeating: 5.8)

        var bits = Set<PLIFBitKey>()
        var waterOxygens: [(chain: String, seq: Int, pos: SIMD3<Float>)] = []
        var nearbyPolarProt: [(atom: Atom, pos: SIMD3<Float>)] = []

        // Pre-index aromatic residue ring centroids near the ligand + flat SoA for NEON extraction
        struct ResKey: Hashable { let chain: String; let name: String; let seq: Int }
        var protAromRings: [ResKey: [SIMD3<Float>]] = [:]

        var resIndexMap: [ResKey: Int32] = [:]
        var resKeys: [ResKey] = []
        resKeys.reserveCapacity(128)

        var px: [Float] = [], py: [Float] = [], pz: [Float] = []
        var pFlags: [UInt16] = []
        var pResIdx: [Int32] = []
        px.reserveCapacity(512); py.reserveCapacity(512); pz.reserveCapacity(512)
        pFlags.reserveCapacity(512); pResIdx.reserveCapacity(512)

        for pAtom in proteinAtoms where pAtom.element != .H {
            let pp = pAtom.position
            guard pp.x >= cullMin.x && pp.x <= cullMax.x &&
                  pp.y >= cullMin.y && pp.y <= cullMax.y &&
                  pp.z >= cullMin.z && pp.z <= cullMax.z else { continue }

            let resUpper = pAtom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            let atomUpper = pAtom.name.trimmingCharacters(in: .whitespaces).uppercased()

            if Residue.isWaterName(resUpper) {
                if pAtom.element == .O { waterOxygens.append((pAtom.chainID, pAtom.residueSeq, pp)) }
                continue
            }

            let rKey = ResKey(chain: pAtom.chainID, name: resUpper, seq: pAtom.residueSeq)
            let rIdx: Int32
            if let existing = resIndexMap[rKey] {
                rIdx = existing
            } else {
                rIdx = Int32(resKeys.count)
                resIndexMap[rKey] = rIdx
                resKeys.append(rKey)
            }

            let isMetal = ProteinPreparation.isStructuralMetalIon(pAtom)
            let isBackbone = !pAtom.isHetAtom && backboneNames.contains(atomUpper)
            let isNO = pAtom.element == .N || pAtom.element == .O
            if isNO {
                nearbyPolarProt.append((pAtom, pp))
            }

            if aromaticResidues.contains(resUpper) && ["CG", "CD1", "CD2", "CE1", "CE2", "CZ", "NE1", "ND1", "NE2"].contains(atomUpper) {
                protAromRings[rKey, default: []].append(pp)
            }

            var pf: UInt16 = 0
            if isMetal { pf |= UInt16(DRUSE_PLIF_P_METAL) }
            if isNO { pf |= UInt16(DRUSE_PLIF_P_NO) }
            if isNO || pAtom.element == .S { pf |= UInt16(DRUSE_PLIF_P_NOS) }
            if pAtom.element == .C || pAtom.element == .S { pf |= UInt16(DRUSE_PLIF_P_CS) }
            if isBackbone {
                if atomUpper == "N" { pf |= UInt16(DRUSE_PLIF_P_BB_N) }
                else if atomUpper == "O" || atomUpper == "OXT" { pf |= UInt16(DRUSE_PLIF_P_BB_O) }
            } else {
                if pAtom.element == .N { pf |= UInt16(DRUSE_PLIF_P_SC_N) }
                if pAtom.element == .O || resUpper == "HIS" || resUpper == "HID" || resUpper == "HIE" {
                    pf |= UInt16(DRUSE_PLIF_P_SC_ACC)
                }
            }
            if posResidues.contains(resUpper) && posAtoms.contains(atomUpper) { pf |= UInt16(DRUSE_PLIF_P_POS) }
            if negResidues.contains(resUpper) && negAtoms.contains(atomUpper) { pf |= UInt16(DRUSE_PLIF_P_NEG) }

            px.append(pp.x); py.append(pp.y); pz.append(pp.z)
            pFlags.append(pf)
            pResIdx.append(rIdx)
        }

        if !px.isEmpty {
            var lx = [Float](repeating: 0, count: nLig)
            var ly = [Float](repeating: 0, count: nLig)
            var lz = [Float](repeating: 0, count: nLig)
            var lFlags = [UInt16](repeating: 0, count: nLig)
            for li in 0..<nLig {
                let la = ligandHeavyAtoms[li]
                let lp = ligandPositions[li]
                lx[li] = lp.x; ly[li] = lp.y; lz[li] = lp.z
                var lf: UInt16 = 0
                if la.element == .N || la.element == .O || la.element == .S { lf |= UInt16(DRUSE_PLIF_L_NOS) }
                if la.element == .N || la.element == .O || la.element == .F { lf |= UInt16(DRUSE_PLIF_L_NOF) }
                if la.formalCharge > 0 || (la.element == .N && la.charge > 0.30) { lf |= UInt16(DRUSE_PLIF_L_POS) }
                if la.formalCharge < 0 || (la.element == .O && la.charge < -0.45) { lf |= UInt16(DRUSE_PLIF_L_NEG) }
                if la.element == .Cl || la.element == .Br || la.element == .I { lf |= UInt16(DRUSE_PLIF_L_HAL) }
                if la.element == .C || la.element == .S || la.element == .Cl || la.element == .Br || la.element == .I {
                    lf |= UInt16(DRUSE_PLIF_L_HYDRO)
                }
                if la.element == .C { lf |= UInt16(DRUSE_PLIF_L_C) }
                lFlags[li] = lf
            }

            var resMasks = [UInt16](repeating: 0, count: resKeys.count)
            druse_neon_plif_extract(
                px, py, pz, pFlags, pResIdx, px.count,
                lx, ly, lz, lFlags, nLig,
                &resMasks, resKeys.count
            )

            for r in 0..<resKeys.count {
                let m = resMasks[r]
                guard m != 0 else { continue }
                let rk = resKeys[r]
                if (m & UInt16(DRUSE_PLIF_BIT_METAL))    != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .metal)) }
                if (m & UInt16(DRUSE_PLIF_BIT_BB_DONOR)) != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .bbHBondDonor)) }
                if (m & UInt16(DRUSE_PLIF_BIT_BB_ACC))   != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .bbHBondAcceptor)) }
                if (m & UInt16(DRUSE_PLIF_BIT_SC_DONOR)) != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .scHBondDonor)) }
                if (m & UInt16(DRUSE_PLIF_BIT_SC_ACC))   != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .scHBondAcceptor)) }
                if (m & UInt16(DRUSE_PLIF_BIT_IONIC))    != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .ionic)) }
                if (m & UInt16(DRUSE_PLIF_BIT_HALOGEN))  != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .halogen)) }
                if (m & UInt16(DRUSE_PLIF_BIT_HYDRO))    != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .hydrophobic)) }
                if (m & UInt16(DRUSE_PLIF_BIT_PICATION)) != 0 { bits.insert(PLIFBitKey(chainID: rk.chain, residueName: rk.name, residueSeq: rk.seq, bit: .piCation)) }
            }
        }

        // 7. Aromatic π-π stacking (protein aromatic ring centroid within 4.6 Å of ligand ring/carbon cluster)
        for (rKey, ringPts) in protAromRings where ringPts.count >= 5 {
            let centroid = ringPts.reduce(SIMD3<Float>.zero, +) / Float(ringPts.count)
            var ligCloseC = 0
            for li in 0..<nLig where ligandHeavyAtoms[li].element == .C || ligandHeavyAtoms[li].element == .N {
                if simd_distance_squared(centroid, ligandPositions[li]) <= 4.6 * 4.6 {
                    ligCloseC += 1
                }
            }
            if ligCloseC >= 3 {
                bits.insert(PLIFBitKey(chainID: rKey.chain, residueName: rKey.name, residueSeq: rKey.seq, bit: .piStack))
            }
        }

        // 8. Water-mediated H-bond bridges
        for w in waterOxygens {
            let touchesLig = (0..<nLig).contains { li in
                let el = ligandHeavyAtoms[li].element
                return (el == .N || el == .O) && simd_distance_squared(w.pos, ligandPositions[li]) <= 3.5 * 3.5
            }
            guard touchesLig else { continue }
            for (pa, pp) in nearbyPolarProt where simd_distance_squared(w.pos, pp) <= 3.5 * 3.5 {
                let resUpper = pa.residueName.trimmingCharacters(in: .whitespaces).uppercased()
                bits.insert(PLIFBitKey(chainID: pa.chainID, residueName: resUpper, residueSeq: pa.residueSeq, bit: .waterBridge))
            }
        }

        return PLIFPoseFingerprint(
            poseIndex: poseIndex,
            ligandName: ligandName,
            score: score,
            bits: bits,
            tanimotoToReference: nil
        )
    }

    /// Exact Tanimoto similarity between two PLIF bitsets (1.0 when both empty).
    static func tanimoto(_ a: Set<PLIFBitKey>, _ b: Set<PLIFBitKey>) -> Float {
        if a.isEmpty && b.isEmpty { return 1.0 }
        let unionCount = a.union(b).count
        guard unionCount > 0 else { return 0 }
        return Float(a.intersection(b).count) / Float(unionCount)
    }

    /// Compute population frequencies of every interaction bit across a set of poses.
    static func summarize(
        _ fingerprints: [PLIFPoseFingerprint],
        minFrequency: Float = 0.0
    ) -> [PLIFBitSummary] {
        guard !fingerprints.isEmpty else { return [] }
        var counts: [PLIFBitKey: Int] = [:]
        for fp in fingerprints {
            for b in fp.bits { counts[b, default: 0] += 1 }
        }
        let n = Float(fingerprints.count)
        return counts.compactMap { key, c in
            let freq = Float(c) / n
            return freq >= minFrequency ? PLIFBitSummary(key: key, count: c, frequency: freq) : nil
        }.sorted { lhs, rhs in
            if lhs.count != rhs.count { return lhs.count > rhs.count }
            return lhs.key < rhs.key
        }
    }

    /// Filter fingerprints by user specs like `"A:ASP189:ionic"`, `"SER195:hba"`, or `"189:hbond"`.
    static func filter(
        _ fingerprints: [PLIFPoseFingerprint],
        specs: [String],
        matchAll: Bool = true
    ) -> [PLIFPoseFingerprint] {
        guard !specs.isEmpty else { return fingerprints }

        func bitMatchesSpec(_ bit: PLIFBitKey, _ rawSpec: String) -> Bool {
            let parts = rawSpec.split(separator: ":").map(String.init)
            let chainFilter: String?
            let resToken: String
            let typeToken: String
            switch parts.count {
            case 3:
                chainFilter = parts[0].uppercased()
                resToken = parts[1].uppercased()
                typeToken = parts[2].lowercased()
            case 2:
                chainFilter = nil
                resToken = parts[0].uppercased()
                typeToken = parts[1].lowercased()
            case 1:
                chainFilter = nil
                resToken = parts[0].uppercased()
                typeToken = "*"
            default:
                return false
            }
            if let ch = chainFilter, ch != "*" && bit.chainID.uppercased() != ch {
                return false
            }
            let fullRes = "\(bit.residueName.uppercased())\(bit.residueSeq)"
            let numStr = "\(bit.residueSeq)"
            guard resToken == "*" || resToken == fullRes || resToken == numStr || resToken == bit.residueName.uppercased() else {
                return false
            }
            return bit.bit.matchesFilter(typeToken)
        }

        return fingerprints.filter { fp in
            if matchAll {
                return specs.allSatisfy { spec in fp.bits.contains { bitMatchesSpec($0, spec) } }
            } else {
                return specs.contains { spec in fp.bits.contains { bitMatchesSpec($0, spec) } }
            }
        }
    }

    /// Greedy leader clustering by PLIF Tanimoto similarity (ordered by score ascending).
    /// Uses packed uint64_t bitsets + ARM64 NEON 128-bit popcount (`vcntq_u8`).
    static func cluster(
        _ fingerprints: [PLIFPoseFingerprint],
        tanimotoThreshold: Float = 0.7
    ) -> [PLIFCluster] {
        guard !fingerprints.isEmpty else { return [] }
        let sorted = fingerprints.sorted { $0.score < $1.score }
        let n = sorted.count

        // Map all distinct PLIFBitKeys to dense bit indices 0..<nUniqueBits
        var keyToBit: [PLIFBitKey: Int] = [:]
        keyToBit.reserveCapacity(128)
        for fp in sorted {
            for b in fp.bits where keyToBit[b] == nil {
                keyToBit[b] = keyToBit.count
            }
        }
        let nBits = max(1, keyToBit.count)
        let nWords = max(2, ((nBits + 127) / 128) * 2) // multiple of 128 bits for NEON

        var packed = [UInt64](repeating: 0, count: n * nWords)
        for i in 0..<n {
            let base = i * nWords
            for b in sorted[i].bits {
                if let bitIdx = keyToBit[b] {
                    packed[base + (bitIdx >> 6)] |= (1 as UInt64) << (bitIdx & 63)
                }
            }
        }

        var clusterIDs = [Int32](repeating: 0, count: n)
        var leaderIdxs = [Int32](repeating: 0, count: n)
        let nClusters = druse_neon_plif_cluster(
            packed, n, nWords, tanimotoThreshold, &clusterIDs, &leaderIdxs
        )

        var groups = [[PLIFPoseFingerprint]](repeating: [], count: nClusters)
        for i in 0..<n {
            groups[Int(clusterIDs[i])].append(sorted[i])
        }

        return (0..<nClusters).map { c in
            let rep = sorted[Int(leaderIdxs[c])]
            let members = groups[c]
            let shared = members.dropFirst().reduce(rep.bits) { $0.intersection($1.bits) }
            return PLIFCluster(
                id: c,
                representative: rep,
                memberIndices: members.map(\.poseIndex),
                sharedBits: shared
            )
        }
    }

    /// Export PLIF matrix as CSV (rows = poses, columns = sorted unique interaction bits).
    static func exportCSV(_ fingerprints: [PLIFPoseFingerprint]) -> String {
        let allBits = Array(Set(fingerprints.flatMap(\.bits))).sorted()
        var lines: [String] = []
        let header = ["pose_index", "ligand", "score", "tanimoto_ref"] + allBits.map(\.canonicalID)
        lines.append(header.joined(separator: ","))
        for fp in fingerprints {
            let tanStr = fp.tanimotoToReference.map { String(format: "%.4f", $0) } ?? ""
            var row = ["\(fp.poseIndex)", fp.ligandName, String(format: "%.3f", fp.score), tanStr]
            for b in allBits {
                row.append(fp.bits.contains(b) ? "1" : "0")
            }
            lines.append(row.joined(separator: ","))
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// Export PLIF fingerprints as pretty-printed JSON.
    static func exportJSON(_ fingerprints: [PLIFPoseFingerprint]) -> String {
        struct ExportRow: Codable {
            let poseIndex: Int
            let ligandName: String
            let score: Float
            let tanimotoToReference: Float?
            let interactions: [String]
        }
        let rows = fingerprints.map { fp in
            ExportRow(
                poseIndex: fp.poseIndex,
                ligandName: fp.ligandName,
                score: fp.score,
                tanimotoToReference: fp.tanimotoToReference,
                interactions: fp.bits.sorted().map(\.canonicalID)
            )
        }
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? enc.encode(rows), let str = String(data: data, encoding: .utf8) else {
            return "[]"
        }
        return str + "\n"
    }
}
