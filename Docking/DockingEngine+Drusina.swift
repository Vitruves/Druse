// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
@preconcurrency import MetalKit
import simd

// MARK: - Drusina v3 State Container

struct DrusinaV3State {
    var ready: Bool = false
    var proteinAtomBuffer: MTLBuffer?
    var ligandAtomBuffer: MTLBuffer?
    var metalBuffer: MTLBuffer?
    var ligandRingBuffer: MTLBuffer?
    var amideBuffer: MTLBuffer?
    var saltBridgeBuffer: MTLBuffer?
    var fluorineBuffer: MTLBuffer?
    var torsionV3Buffer: MTLBuffer?
    var pairs14Buffer: MTLBuffer?
    var paramsBuffer: MTLBuffer?
    var params: DrusinaV3Params = DrusinaV3Params()

    // Protein-side & affinity-map cache across ring conformation variants (zero redundant grid rebuilds!)
    var affinityMapsValid: Bool = false
    var variantGridExtentOverride: SIMD3<Float>? = nil
    var cachedNumProt: UInt32 = 0
    var cachedNumMetals: UInt32 = 0
    var cachedNumAmides: UInt32 = 0
    var cachedNumSB: UInt32 = 0

    var canReuseAffinityMaps: Bool {
        affinityMapsValid && ready && proteinAtomBuffer != nil &&
            metalBuffer != nil && amideBuffer != nil && saltBridgeBuffer != nil
    }
}

// MARK: - Drusina v3 Literature-Calibrated Engine Extension

extension DockingEngine {

    private static let drusinaVinardoRadii: [Float] = [
        2.00, 2.00,                // C_H, C_P (aromatic C adjusted to 1.90)
        1.70, 1.70, 1.70, 1.70,    // N_P, N_D, N_A, N_DA
        1.60, 1.60, 1.60, 1.60,    // O_P, O_D, O_A, O_DA
        2.00, 2.10,                // S_P, P_P
        1.50, 1.80, 2.00, 2.20,    // F, Cl, Br, I
        2.20, 2.30, 1.20           // Si, At, MET_D
    ]

    private static let proteinAromaticAtomKeys: Set<String> = [
        "PHE:CG", "PHE:CD1", "PHE:CD2", "PHE:CE1", "PHE:CE2", "PHE:CZ",
        "TYR:CG", "TYR:CD1", "TYR:CD2", "TYR:CE1", "TYR:CE2", "TYR:CZ",
        "TRP:CG", "TRP:CD1", "TRP:CD2", "TRP:NE1", "TRP:CE2", "TRP:CE3",
        "TRP:CZ2", "TRP:CZ3", "TRP:CH2",
        "HIS:CG", "HIS:ND1", "HIS:CD2", "HIS:CE1", "HIS:NE2",
        "HID:CG", "HID:ND1", "HID:CD2", "HID:CE1", "HID:NE2",
        "HIE:CG", "HIE:ND1", "HIE:CD2", "HIE:CE1", "HIE:NE2",
        "HIP:CG", "HIP:ND1", "HIP:CD2", "HIP:CE1", "HIP:NE2",
        "HSD:CG", "HSD:ND1", "HSD:CD2", "HSD:CE1", "HSD:NE2",
        "HSE:CG", "HSE:ND1", "HSE:CD2", "HSE:CE1", "HSE:NE2",
        "HSP:CG", "HSP:ND1", "HSP:CD2", "HSP:CE1", "HSP:NE2"
    ]

    private static func d3Unit(_ v: SIMD3<Float>) -> SIMD3<Float> {
        let len = simd_length(v)
        return len > 1e-6 ? (v / len) : .zero
    }

    /// Populate exact united-atom MMFF94 partial charges on `gpuLigAtoms` for Drusina's
    /// explicit-H electrostatics and Harder amide-pi dipoles (fallback: Gasteiger).
    func applyDrusinaMMFF94Charges(ligand: Molecule, gpuLigAtoms: inout [DockLigandAtom]) {
        guard !gpuLigAtoms.isEmpty else { return }
        let molBlock = SDFWriter.molBlock(
            name: ligand.name,
            atoms: ligand.atoms,
            bonds: ligand.bonds,
            includeTerminator: false
        )
        var charges = [Float](repeating: 0, count: gpuLigAtoms.count)
        let ok = molBlock.withCString { cStr in
            druse_mmff_heavy_charges_molblock(cStr, Int32(gpuLigAtoms.count), &charges)
        }
        guard ok, charges.allSatisfy({ $0.isFinite }) else { return }
        for i in 0..<gpuLigAtoms.count {
            gpuLigAtoms[i].charge = charges[i]
        }
    }

    /// Standard AMBER ff14SB heavy-atom + explicit polar-H partial charges for protein residues.
    private static func amberExplicitHCharge(resName: String, atomName: String, isHet: Bool) -> (Float, Float) {
        if !isHet {
            switch (resName, atomName) {
            case ("ASP", "CG"): return (0.799, 0.0)
            case ("ASP", "OD1"), ("ASP", "OD2"): return (-0.801, 0.0)
            case ("ASP", "CB"): return (-0.054, 0.0)
            case ("GLU", "CD"): return (0.805, 0.0)
            case ("GLU", "OE1"), ("GLU", "OE2"): return (-0.819, 0.0)
            case ("GLU", "CG"): return (-0.020, 0.0)
            case ("LYS", "NZ"): return (-0.385, 0.330)
            case ("LYS", "CE"): return (0.220, 0.0)
            case ("LYS", "CD"): return (0.120, 0.0)
            case ("ARG", "CZ"): return (0.808, 0.0)
            case ("ARG", "NH1"), ("ARG", "NH2"): return (-0.863, 0.448)
            case ("ARG", "NE"): return (-0.530, 0.348)
            case ("ARG", "CD"): return (0.186, 0.0)
            case ("SER", "OG"): return (-0.655, 0.427)
            case ("SER", "CB"): return (0.281, 0.0)
            case ("THR", "OG1"): return (-0.676, 0.410)
            case ("THR", "CB"): return (0.370, 0.0)
            case ("TYR", "OH"): return (-0.558, 0.399)
            case ("TYR", "CZ"): return (0.323, 0.0)
            case ("ASN", "CG"): return (0.713, 0.0)
            case ("ASN", "OD1"): return (-0.593, 0.0)
            case ("ASN", "ND2"): return (-0.919, 0.420)
            case ("GLN", "CD"): return (0.695, 0.0)
            case ("GLN", "OE1"): return (-0.609, 0.0)
            case ("GLN", "NE2"): return (-0.941, 0.425)
            case ("TRP", "NE1"): return (-0.342, 0.341)
            case ("TRP", "CD1"): return (0.043, 0.0)
            case ("HIS", "ND1"), ("HID", "ND1"), ("HSD", "ND1"): return (-0.381, 0.365)
            case ("HIS", "NE2"), ("HID", "NE2"), ("HSD", "NE2"): return (-0.573, 0.0)
            case ("HIE", "ND1"), ("HSE", "ND1"): return (-0.543, 0.0)
            case ("HIE", "NE2"), ("HSE", "NE2"): return (-0.381, 0.365)
            case ("HIP", "ND1"), ("HIP", "NE2"), ("HSP", "ND1"), ("HSP", "NE2"): return (-0.151, 0.387)
            case ("HIS", "CE1"), ("HID", "CE1"), ("HIE", "CE1"), ("HIP", "CE1"),
                 ("HSD", "CE1"), ("HSE", "CE1"), ("HSP", "CE1"): return (0.340, 0.0)
            case ("CYS", "SG"): return (-0.312, 0.193)
            case ("MET", "SD"): return (-0.274, 0.0)
            case ("MET", "CE"), ("MET", "CG"): return (0.137, 0.0)
            default: break
            }
            switch atomName {
            case "N":   return resName == "PRO" ? (-0.255, 0.0) : (-0.416, 0.272)
            case "CA":  return (0.060, 0.0)
            case "C":   return (0.597, 0.0)
            case "O":   return (-0.568, 0.0)
            case "OXT": return (-0.750, 0.0)
            default:    return (0.0, 0.0)
            }
        }
        return (0.0, 0.0)
    }

    private static func d3MetalOptDist(_ element: Element) -> Float {
        switch element {
        case .Zn, .Cu:      return 2.05
        case .Fe, .Co, .Ni: return 2.08
        case .Mg:           return 2.13
        case .Mn:           return 2.20
        case .Ca:           return 2.46
        case .Na:           return 2.42
        default:            return 2.20
        }
    }

    /// Whether the Drusina v3 Metal pipelines are available.
    var drusinaV3Available: Bool {
        drusinaV3AffinityGridPipeline != nil && drusinaV3ScorePipeline != nil
    }

    /// Build all Drusina v3 GPU buffers (pocket protein directional H-bonds, AutoDock4Zn metal TZ,
    /// Harder 2013 amide dipoles, Donald 2011 multi-atom salt bridges, Bissantz ligand strengths).
    /// When `reuseProtein` is true (e.g. ring conformation variants on the same pocket), preserves
    /// all protein-side GPU buffers and only refreshes the lightweight ligand-side buffers (< 0.2 ms).
    func prepareDrusinaV3Buffers(
        ligandAtoms: [Atom],
        ligandBonds: [Bond],
        gpuLigAtoms: [DockLigandAtom],
        pocket: BindingPocket,
        reuseProtein: Bool = false
    ) {
        drusinaV3State.ready = false
        guard let protein = proteinStructure else { return }

        let numProt: UInt32
        let numMetals: UInt32
        let numAmides: UInt32
        let numSB: UInt32

        if reuseProtein,
           drusinaV3State.proteinAtomBuffer != nil,
           drusinaV3State.metalBuffer != nil,
           drusinaV3State.amideBuffer != nil,
           drusinaV3State.saltBridgeBuffer != nil {
            numProt = drusinaV3State.cachedNumProt
            numMetals = drusinaV3State.cachedNumMetals
            numAmides = drusinaV3State.cachedNumAmides
            numSB = drusinaV3State.cachedNumSB
        } else {
        // Pocket bounding box matching computeGridMaps (+12 Å margin)
        let nx = gridParams.dims.x
        let ny = gridParams.dims.y
        let nz = gridParams.dims.z
        let spacing = gridParams.spacing
        let boxMin = gridParams.origin
        let upperNode = boxMin + SIMD3<Float>(Float(max(nx, 1) - 1), Float(max(ny, 1) - 1), Float(max(nz, 1) - 1)) * spacing
        let cutoff = SIMD3<Float>(repeating: 12.0 + spacing)
        let lower = boxMin - cutoff
        let upper = upperNode + cutoff

        let allAtoms = protein.atoms
        let hydrogensPresent = allAtoms.contains { $0.element == .H }

        // Index explicit hydrogens by residue (from Phase 3 preparation) for exact D-H vectors
        var hByRes: [String: [SIMD3<Float>]] = [:]
        var heavyInPocket: [(origIndex: Int, atom: Atom, vinaType: Int32)] = []
        heavyInPocket.reserveCapacity(1024)

        for (idx, atom) in allAtoms.enumerated() {
            let p = atom.position
            guard p.x >= lower.x && p.y >= lower.y && p.z >= lower.z
                && p.x <= upper.x && p.y <= upper.y && p.z <= upper.z else { continue }
            if atom.element == .H {
                let rKey = "\(atom.chainID):\(atom.residueSeq):\(atom.insertionCode)"
                hByRes[rKey, default: []].append(p)
            } else {
                let vt = vinaProteinAtomType(for: idx, in: protein, hydrogensPresent: hydrogensPresent)
                heavyInPocket.append((idx, atom, vt))
            }
        }

        // Map pocket heavy atoms by residue & atom name for exact antecedent/bisector/plane geometry
        struct ResKey: Hashable, Comparable {
            let chain: String
            let seq: Int
            let icode: String
            static func < (lhs: ResKey, rhs: ResKey) -> Bool {
                if lhs.chain != rhs.chain { return lhs.chain < rhs.chain }
                if lhs.seq != rhs.seq { return lhs.seq < rhs.seq }
                return lhs.icode < rhs.icode
            }
        }

        var byRes: [ResKey: [String: Int]] = [:]
        var resNameByKey: [ResKey: String] = [:]
        var resHKeyByKey: [ResKey: String] = [:]

        for (localIdx, entry) in heavyInPocket.enumerated() {
            let a = entry.atom
            let name = a.name.trimmingCharacters(in: .whitespaces).uppercased()
            let rName = a.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            let rk = ResKey(chain: a.chainID, seq: a.residueSeq, icode: a.insertionCode)
            byRes[rk, default: [:]][name] = localIdx
            resNameByKey[rk] = rName
            resHKeyByKey[rk] = "\(a.chainID):\(a.residueSeq):\(a.insertionCode)"
        }

        // Initialize DrusinaProteinAtomV3 array
        var protV3 = [DrusinaProteinAtomV3]()
        protV3.reserveCapacity(heavyInPocket.count)
        let metalTypeID = Int32(VINA_MET_D.rawValue)

        for entry in heavyInPocket {
            let a = entry.atom
            let vt = entry.vinaType
            let name = a.name.trimmingCharacters(in: .whitespaces).uppercased()
            let rName = a.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            let isArom = Self.proteinAromaticAtomKeys.contains("\(rName):\(name)")
            var vRad: Float = (vt >= 0 && Int(vt) < Self.drusinaVinardoRadii.count)
                ? Self.drusinaVinardoRadii[Int(vt)]
                : 1.90
            if isArom && (vt == Int32(VINA_C_H.rawValue) || vt == Int32(VINA_C_P.rawValue)) {
                vRad = 1.90
            }
            var flags: UInt32 = 0
            var optDist: Float = 2.20
            var amberQ: Float = 0.0
            var amberQH: UInt32 = 0
            if vt == metalTypeID {
                flags |= UInt32(DRUSINA_PROT_IS_METAL)
                optDist = Self.d3MetalOptDist(a.element)
            } else {
                let (qh, qPerH) = Self.amberExplicitHCharge(resName: rName, atomName: name, isHet: a.isHetAtom)
                amberQ = qh
                amberQH = qPerH > 0 ? UInt32((qPerH * 1000.0).rounded()) : 0
            }
            protV3.append(DrusinaProteinAtomV3(
                position: a.position,
                vinardoRadius: vRad,
                donorVec0: .zero,
                donorStrength: 1.0,
                donorVec1: .zero,
                metalOptDist: optDist,
                accAxis: .zero,
                accStrength: 1.0,
                accPlaneNormal: .zero,
                flags: flags,
                vinaType: vt,
                charge: amberQ,
                _pad1: amberQH, _pad2: 0
            ))
        }

        func setProtDonor(_ idx: Int, kind: UInt32, vec0: SIMD3<Float>, vec1: SIMD3<Float> = .zero,
                          hasVec1: Bool = false, strength: Float) {
            protV3[idx].flags |= UInt32(DRUSINA_PROT_HAS_DONOR_GEOM)
            protV3[idx].flags = (protV3[idx].flags & ~(UInt32(DRUSINA_PROT_DONOR_KIND_MASK) << UInt32(DRUSINA_PROT_DONOR_KIND_SHIFT)))
                | ((kind & UInt32(DRUSINA_PROT_DONOR_KIND_MASK)) << UInt32(DRUSINA_PROT_DONOR_KIND_SHIFT))
            if hasVec1 { protV3[idx].flags |= UInt32(DRUSINA_PROT_HAS_DONOR_VEC1) }
            protV3[idx].donorVec0 = vec0
            protV3[idx].donorVec1 = vec1
            protV3[idx].donorStrength = strength
        }

        func setProtAcc(_ idx: Int, kind: UInt32, axisToC: SIMD3<Float>,
                        planeNormal: SIMD3<Float>? = nil, strength: Float) {
            protV3[idx].flags |= UInt32(DRUSINA_PROT_HAS_ACC_GEOM)
            protV3[idx].flags = (protV3[idx].flags & ~(UInt32(DRUSINA_PROT_ACC_KIND_MASK) << UInt32(DRUSINA_PROT_ACC_KIND_SHIFT)))
                | ((kind & UInt32(DRUSINA_PROT_ACC_KIND_MASK)) << UInt32(DRUSINA_PROT_ACC_KIND_SHIFT))
            protV3[idx].accAxis = axisToC
            protV3[idx].accStrength = strength
            if let pn = planeNormal, simd_length_squared(pn) > 0.25 {
                protV3[idx].flags |= UInt32(DRUSINA_PROT_HAS_ACC_PLANE)
                protV3[idx].accPlaneNormal = pn
            }
        }

        let hisResNames: Set<String> = ["HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"]

        // Populate exact protein H-bond geometry (explicit Phase-3 H vectors + exact bisectors + C=O planes)
        var amidesV3: [DrusinaAmideV3] = []
        var sbGroupsV3: [DrusinaSaltBridgeGroupV3] = []
        let allHeavyPositions = proteinAtoms.map(\.position)

        for rk in byRes.keys.sorted() {
            guard let amap = byRes[rk] else { continue }
            let rName = resNameByKey[rk] ?? ""
            let hPts = hByRes[resHKeyByKey[rk] ?? ""] ?? []

            func attachedHVecs(_ localIdx: Int) -> [SIMD3<Float>] {
                let p = protV3[localIdx].position
                var out: [SIMD3<Float>] = []
                for hp in hPts {
                    let v = hp - p
                    let d = simd_length(v)
                    if d > 0.7 && d < 1.28 {
                        out.append(v / d)
                    }
                }
                return out
            }

            // Backbone N (donor, unless PRO)
            if let ni = amap["N"], rName != "PRO" {
                let hs = attachedHVecs(ni)
                if !hs.isEmpty {
                    setProtDonor(ni, kind: 0, vec0: hs[0],
                                 vec1: hs.count > 1 ? hs[1] : .zero,
                                 hasVec1: hs.count > 1, strength: 1.15)
                } else {
                    let prevKey = ResKey(chain: rk.chain, seq: rk.seq - 1, icode: rk.icode)
                    if let prevMap = byRes[prevKey], let ci = prevMap["C"], let cai = amap["CA"],
                       simd_distance(protV3[ci].position, protV3[ni].position) < 1.65 {
                        let bis = Self.d3Unit(protV3[ni].position - 0.5 * (protV3[ci].position + protV3[cai].position))
                        setProtDonor(ni, kind: 0, vec0: bis, strength: 1.15)
                    } else if let cai = amap["CA"] {
                        let ax = Self.d3Unit(protV3[ni].position - protV3[cai].position)
                        setProtDonor(ni, kind: 2, vec0: ax, strength: 1.25)
                    }
                }
            }

            // Backbone O (sp2 carbonyl acceptor + peptide amide plane/dipole for Harder 2013 & C-F...C=O)
            if let oi = amap["O"], let ci = amap["C"] {
                let pO = protV3[oi].position
                let pC = protV3[ci].position
                let oToC = Self.d3Unit(pC - pO)
                var pNorm: SIMD3<Float>? = nil
                let nextKey = ResKey(chain: rk.chain, seq: rk.seq + 1, icode: rk.icode)
                if let nextMap = byRes[nextKey], let ni = nextMap["N"],
                   simd_distance(protV3[ni].position, pC) < 1.65 {
                    let pN = protV3[ni].position
                    let nrm = Self.d3Unit(simd_cross(pO - pC, pN - pC))
                    if simd_length_squared(nrm) > 0.25 {
                        pNorm = nrm
                        amidesV3.append(DrusinaAmideV3(
                            centroid: (pC + pO + pN) / 3.0, _pad0: 0,
                            normal: nrm, _pad1: 0,
                            dipole: Self.d3Unit(pO - pN), _pad2: 0,
                            carbonylC: pC, _pad3: 0,
                            carbonylO: pO, _pad4: 0
                        ))
                    }
                } else if let cai = amap["CA"] {
                    let nrm = Self.d3Unit(simd_cross(pO - pC, protV3[cai].position - pC))
                    if simd_length_squared(nrm) > 0.25 { pNorm = nrm }
                }
                setProtAcc(oi, kind: 0, axisToC: oToC, planeNormal: pNorm, strength: 1.15)
            }

            // Sidechain H-bonds, amides, and Donald 2011 salt bridge groups
            switch rName {
            case "SER":
                if let i = amap["OG"], let c = amap["CB"] {
                    let ax = Self.d3Unit(protV3[i].position - protV3[c].position)
                    setProtDonor(i, kind: 2, vec0: ax, strength: 1.00)
                    setProtAcc(i, kind: 1, axisToC: -ax, strength: 0.90)
                }
            case "THR":
                if let i = amap["OG1"], let c = amap["CB"] {
                    let ax = Self.d3Unit(protV3[i].position - protV3[c].position)
                    setProtDonor(i, kind: 2, vec0: ax, strength: 1.00)
                    setProtAcc(i, kind: 1, axisToC: -ax, strength: 0.90)
                }
            case "TYR":
                if let i = amap["OH"], let c = amap["CZ"] {
                    let ax = Self.d3Unit(protV3[i].position - protV3[c].position)
                    setProtDonor(i, kind: 2, vec0: ax, strength: 1.15)
                    setProtAcc(i, kind: 1, axisToC: -ax, strength: 0.80)
                }
            case "ASN":
                if let ci = amap["CG"], let oi = amap["OD1"] {
                    let pC = protV3[ci].position, pO = protV3[oi].position
                    var pNorm: SIMD3<Float>? = nil
                    if let ni = amap["ND2"] {
                        let pN = protV3[ni].position
                        let nrm = Self.d3Unit(simd_cross(pO - pC, pN - pC))
                        if simd_length_squared(nrm) > 0.25 {
                            pNorm = nrm
                            amidesV3.append(DrusinaAmideV3(
                                centroid: (pC + pO + pN) / 3.0, _pad0: 0,
                                normal: nrm, _pad1: 0,
                                dipole: Self.d3Unit(pO - pN), _pad2: 0,
                                carbonylC: pC, _pad3: 0,
                                carbonylO: pO, _pad4: 0
                            ))
                        }
                        let hs = attachedHVecs(ni)
                        if !hs.isEmpty {
                            setProtDonor(ni, kind: 0, vec0: hs[0], vec1: hs.count > 1 ? hs[1] : .zero,
                                         hasVec1: hs.count > 1, strength: 1.10)
                        } else {
                            setProtDonor(ni, kind: 1, vec0: Self.d3Unit(pN - pC),
                                         vec1: pNorm ?? .zero, hasVec1: false, strength: 1.10)
                        }
                    }
                    setProtAcc(oi, kind: 0, axisToC: Self.d3Unit(pC - pO), planeNormal: pNorm, strength: 1.15)
                }
            case "GLN":
                if let ci = amap["CD"], let oi = amap["OE1"] {
                    let pC = protV3[ci].position, pO = protV3[oi].position
                    var pNorm: SIMD3<Float>? = nil
                    if let ni = amap["NE2"] {
                        let pN = protV3[ni].position
                        let nrm = Self.d3Unit(simd_cross(pO - pC, pN - pC))
                        if simd_length_squared(nrm) > 0.25 {
                            pNorm = nrm
                            amidesV3.append(DrusinaAmideV3(
                                centroid: (pC + pO + pN) / 3.0, _pad0: 0,
                                normal: nrm, _pad1: 0,
                                dipole: Self.d3Unit(pO - pN), _pad2: 0,
                                carbonylC: pC, _pad3: 0,
                                carbonylO: pO, _pad4: 0
                            ))
                        }
                        let hs = attachedHVecs(ni)
                        if !hs.isEmpty {
                            setProtDonor(ni, kind: 0, vec0: hs[0], vec1: hs.count > 1 ? hs[1] : .zero,
                                         hasVec1: hs.count > 1, strength: 1.10)
                        } else {
                            setProtDonor(ni, kind: 1, vec0: Self.d3Unit(pN - pC),
                                         vec1: pNorm ?? .zero, hasVec1: false, strength: 1.10)
                        }
                    }
                    setProtAcc(oi, kind: 0, axisToC: Self.d3Unit(pC - pO), planeNormal: pNorm, strength: 1.15)
                }
            case "ASP":
                if let ci = amap["CG"], let o1 = amap["OD1"], let o2 = amap["OD2"] {
                    let pC = protV3[ci].position, p1 = protV3[o1].position, p2 = protV3[o2].position
                    let pNorm = Self.d3Unit(simd_cross(p1 - pC, p2 - pC))
                    setProtAcc(o1, kind: 0, axisToC: Self.d3Unit(pC - p1), planeNormal: pNorm, strength: 1.30)
                    setProtAcc(o2, kind: 0, axisToC: Self.d3Unit(pC - p2), planeNormal: pNorm, strength: 1.30)
                    if heavyInPocket[o1].atom.formalCharge < 0 || heavyInPocket[o2].atom.formalCharge < 0 {
                        let cent = 0.5 * (p1 + p2)
                        let burial = Self.computeBurialFactor(centroid: cent, allPositions: allHeavyPositions)
                        sbGroupsV3.append(DrusinaSaltBridgeGroupV3(
                            atom0: p1, burialFactor: burial,
                            atom1: p2, chargeSign: -1,
                            atom2: .zero, numAtoms: 2,
                            planeNormal: pNorm, hasPlane: simd_length_squared(pNorm) > 0.25 ? 1 : 0
                        ))
                    }
                }
            case "GLU":
                if let ci = amap["CD"], let o1 = amap["OE1"], let o2 = amap["OE2"] {
                    let pC = protV3[ci].position, p1 = protV3[o1].position, p2 = protV3[o2].position
                    let pNorm = Self.d3Unit(simd_cross(p1 - pC, p2 - pC))
                    setProtAcc(o1, kind: 0, axisToC: Self.d3Unit(pC - p1), planeNormal: pNorm, strength: 1.30)
                    setProtAcc(o2, kind: 0, axisToC: Self.d3Unit(pC - p2), planeNormal: pNorm, strength: 1.30)
                    if heavyInPocket[o1].atom.formalCharge < 0 || heavyInPocket[o2].atom.formalCharge < 0 {
                        let cent = 0.5 * (p1 + p2)
                        let burial = Self.computeBurialFactor(centroid: cent, allPositions: allHeavyPositions)
                        sbGroupsV3.append(DrusinaSaltBridgeGroupV3(
                            atom0: p1, burialFactor: burial,
                            atom1: p2, chargeSign: -1,
                            atom2: .zero, numAtoms: 2,
                            planeNormal: pNorm, hasPlane: simd_length_squared(pNorm) > 0.25 ? 1 : 0
                        ))
                    }
                }
            case let h where hisResNames.contains(h):
                var hisPosAtoms: [SIMD3<Float>] = []
                if let ni = amap["ND1"], let cg = amap["CG"], let ce1 = amap["CE1"] {
                    let bis = Self.d3Unit(protV3[ni].position - 0.5 * (protV3[cg].position + protV3[ce1].position))
                    let hs = attachedHVecs(ni)
                    if !hs.isEmpty || h == "HID" || h == "HIP" || h == "HSD" || h == "HSP" || (hPts.isEmpty && h == "HIS") {
                        setProtDonor(ni, kind: 0, vec0: hs.first ?? bis, strength: 1.15)
                    }
                    if hs.isEmpty && h != "HIP" && h != "HSP" {
                        setProtAcc(ni, kind: 2, axisToC: -bis, strength: 1.15)
                    }
                    if heavyInPocket[ni].atom.formalCharge > 0 || h == "HIP" || h == "HSP" {
                        hisPosAtoms.append(protV3[ni].position)
                    }
                }
                if let ni = amap["NE2"], let cd2 = amap["CD2"], let ce1 = amap["CE1"] {
                    let bis = Self.d3Unit(protV3[ni].position - 0.5 * (protV3[cd2].position + protV3[ce1].position))
                    let hs = attachedHVecs(ni)
                    if !hs.isEmpty || h == "HIE" || h == "HIP" || h == "HSE" || h == "HSP" || (hPts.isEmpty && h == "HIS") {
                        setProtDonor(ni, kind: 0, vec0: hs.first ?? bis, strength: 1.15)
                    }
                    if hs.isEmpty && h != "HIP" && h != "HSP" {
                        setProtAcc(ni, kind: 2, axisToC: -bis, strength: 1.15)
                    }
                    if heavyInPocket[ni].atom.formalCharge > 0 || h == "HIP" || h == "HSP" {
                        hisPosAtoms.append(protV3[ni].position)
                    }
                }
                if !hisPosAtoms.isEmpty {
                    let cent = hisPosAtoms.reduce(.zero, +) / Float(hisPosAtoms.count)
                    let burial = Self.computeBurialFactor(centroid: cent, allPositions: allHeavyPositions)
                    sbGroupsV3.append(DrusinaSaltBridgeGroupV3(
                        atom0: hisPosAtoms[0], burialFactor: burial,
                        atom1: hisPosAtoms.count > 1 ? hisPosAtoms[1] : .zero, chargeSign: 1,
                        atom2: .zero, numAtoms: Int32(min(hisPosAtoms.count, 2)),
                        planeNormal: .zero, hasPlane: 0
                    ))
                }
            case "LYS":
                if let ni = amap["NZ"], let ci = amap["CE"] {
                    setProtDonor(ni, kind: 2, vec0: Self.d3Unit(protV3[ni].position - protV3[ci].position), strength: 1.30)
                    if heavyInPocket[ni].atom.formalCharge > 0 {
                        let p = protV3[ni].position
                        let burial = Self.computeBurialFactor(centroid: p, allPositions: allHeavyPositions)
                        sbGroupsV3.append(DrusinaSaltBridgeGroupV3(
                            atom0: p, burialFactor: burial,
                            atom1: .zero, chargeSign: 1,
                            atom2: .zero, numAtoms: 1,
                            planeNormal: .zero, hasPlane: 0
                        ))
                    }
                }
            case "ARG":
                var pNorm: SIMD3<Float> = .zero
                if let cz = amap["CZ"], let n1 = amap["NH1"], let n2 = amap["NH2"] {
                    pNorm = Self.d3Unit(simd_cross(protV3[n1].position - protV3[cz].position,
                                                   protV3[n2].position - protV3[cz].position))
                }
                if let ni = amap["NE"], let cd = amap["CD"], let cz = amap["CZ"] {
                    let hs = attachedHVecs(ni)
                    let bis = Self.d3Unit(protV3[ni].position - 0.5 * (protV3[cd].position + protV3[cz].position))
                    setProtDonor(ni, kind: 0, vec0: hs.first ?? bis, strength: 1.25)
                }
                for nn in ["NH1", "NH2"] {
                    if let ni = amap[nn], let cz = amap["CZ"] {
                        let hs = attachedHVecs(ni)
                        if !hs.isEmpty {
                            setProtDonor(ni, kind: 0, vec0: hs[0], vec1: hs.count > 1 ? hs[1] : .zero,
                                         hasVec1: hs.count > 1, strength: 1.30)
                        } else {
                            setProtDonor(ni, kind: 1, vec0: Self.d3Unit(protV3[ni].position - protV3[cz].position),
                                         vec1: pNorm, hasVec1: false, strength: 1.30)
                        }
                    }
                }
                let argNKeys = ["NE", "NH1", "NH2"].compactMap { amap[$0] }
                let hasPos = argNKeys.contains { heavyInPocket[$0].atom.formalCharge > 0 }
                    || (amap["CZ"].map { heavyInPocket[$0].atom.formalCharge > 0 } ?? false)
                if argNKeys.count >= 2 && hasPos {
                    let pts = argNKeys.map { protV3[$0].position }
                    let cent = pts.reduce(.zero, +) / Float(pts.count)
                    let burial = Self.computeBurialFactor(centroid: cent, allPositions: allHeavyPositions)
                    sbGroupsV3.append(DrusinaSaltBridgeGroupV3(
                        atom0: pts[0], burialFactor: burial,
                        atom1: pts[1], chargeSign: 1,
                        atom2: pts.count > 2 ? pts[2] : .zero, numAtoms: Int32(min(pts.count, 3)),
                        planeNormal: pNorm, hasPlane: simd_length_squared(pNorm) > 0.25 ? 1 : 0
                    ))
                }
            case "TRP":
                if let ni = amap["NE1"], let cd1 = amap["CD1"], let ce2 = amap["CE2"] {
                    let hs = attachedHVecs(ni)
                    let bis = Self.d3Unit(protV3[ni].position - 0.5 * (protV3[cd1].position + protV3[ce2].position))
                    setProtDonor(ni, kind: 0, vec0: hs.first ?? bis, strength: 1.15)
                }
            default:
                break
            }
        }

        // Identify pocket-facing unsaturated protein donors (NOT already intra-protein H-bonded)
        // for Williams 2013 / Bissantz 2010 blocked protein donor desolvation.
        let protAccIndices = protV3.indices.filter { idx in
            let vt = protV3[idx].vinaType
            return vt == Int32(VINA_N_A.rawValue) || vt == Int32(VINA_N_DA.rawValue)
                || vt == Int32(VINA_O_A.rawValue) || vt == Int32(VINA_O_DA.rawValue)
        }
        func swiftSmoothGate(_ val: Float, _ lo: Float, _ hi: Float) -> Float {
            let t = max(0.0, min(1.0, (val - lo) / (hi - lo)))
            return t * t * (3.0 - 2.0 * t)
        }
        for i in protV3.indices {
            let f = protV3[i].flags
            guard (f & UInt32(DRUSINA_PROT_HAS_DONOR_GEOM)) != 0 else { continue }
            let pPos = protV3[i].position
            let kind = (f >> UInt32(DRUSINA_PROT_DONOR_KIND_SHIFT)) & UInt32(DRUSINA_PROT_DONOR_KIND_MASK)
            var intraSatisfied = false
            for j in protAccIndices where j != i {
                let dv = protV3[j].position - pPos
                let d2 = simd_length_squared(dv)
                guard d2 > 5.29 && d2 < 11.9025 else { continue } // (2.3, 3.45) Å
                let da = dv / sqrt(d2)
                let ang: Float
                if kind == 0 {
                    var c = simd_dot(protV3[i].donorVec0, da)
                    if (f & UInt32(DRUSINA_PROT_HAS_DONOR_VEC1)) != 0 {
                        c = max(c, simd_dot(protV3[i].donorVec1, da))
                    }
                    ang = swiftSmoothGate(c, 0.35, 0.85)
                } else if kind == 1 {
                    let c = simd_dot(protV3[i].donorVec0, da)
                    ang = swiftSmoothGate(c, -0.10, 0.45)
                } else {
                    ang = swiftSmoothGate(simd_dot(protV3[i].donorVec0, da), -0.25, 0.25)
                }
                if ang > 0.45 {
                    intraSatisfied = true
                    break
                }
            }
            if !intraSatisfied {
                protV3[i].flags |= UInt32(DRUSINA_PROT_IS_UNSAT_DONOR)
            }
        }

        // If a donor lacks fixed explicit H vectors (kind != 0), fold H charges into heavy charge so net charge is conserved!
        for idx in protV3.indices {
            let qhInt = protV3[idx]._pad1
            guard qhInt > 0 else { continue }
            let f = protV3[idx].flags
            let hasFixedH = ((f & UInt32(DRUSINA_PROT_HAS_DONOR_GEOM)) != 0)
                && (((f >> UInt32(DRUSINA_PROT_DONOR_KIND_SHIFT)) & UInt32(DRUSINA_PROT_DONOR_KIND_MASK)) == 0)
            if !hasFixedH {
                let qH = Float(qhInt) * 0.001
                let name = heavyInPocket[idx].atom.name.trimmingCharacters(in: .whitespaces).uppercased()
                let nH: Float = (name == "NZ") ? 3.0
                    : ((name == "NH1" || name == "NH2" || name == "ND2" || name == "NE2") ? 2.0 : 1.0)
                protV3[idx].charge += qH * nH
                protV3[idx]._pad1 = 0
            }
        }

        // AutoDock4Zn vacant coordination site vector (TZ) for pocket metals
        // Also mask H-bond acceptor lone-pairs on metal-coordinating HIS ND1/NE2 nitrogens
        // (their single lone pair is covalently bound to the metal ion, not free to accept H-bonds!).
        var metalsV3: [DrusinaMetalV3] = []
        for i in protV3.indices {
            guard (protV3[i].flags & UInt32(DRUSINA_PROT_IS_METAL)) != 0 else { continue }
            let mPos = protV3[i].position
            var coordSum: SIMD3<Float> = .zero
            var coordCount = 0
            for j in protV3.indices where j != i {
                let elem = heavyInPocket[j].atom.element
                guard elem == .N || elem == .O || elem == .S else { continue }
                let v = protV3[j].position - mPos
                let d = simd_length(v)
                if d > 1.5 && d < 2.65 {
                    coordSum += v / d
                    coordCount += 1
                    if d < 2.50 && elem == .N {
                        let rName = heavyInPocket[j].atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
                        let aName = heavyInPocket[j].atom.name.trimmingCharacters(in: .whitespaces).uppercased()
                        if hisResNames.contains(rName) && (aName == "ND1" || aName == "NE2")
                            && protV3[j].vinaType == Int32(VINA_N_A.rawValue) {
                            protV3[j].vinaType = Int32(VINA_N_P.rawValue)
                            protV3[j].flags &= ~UInt32(DRUSINA_PROT_HAS_ACC_GEOM)
                        }
                    }
                }
            }
            var tzVec: SIMD3<Float> = .zero
            var hasTZ: Int32 = 0
            if coordCount >= 2 && coordCount <= 5 && simd_length(coordSum) > 0.25 {
                tzVec = -Self.d3Unit(coordSum)
                hasTZ = 1
                protV3[i].flags |= UInt32(DRUSINA_PROT_HAS_METAL_TZ)
                protV3[i].donorVec1 = tzVec
            }
            metalsV3.append(DrusinaMetalV3(
                position: mPos, optDist: protV3[i].metalOptDist, tzVec: tzVec, hasTZ: hasTZ
            ))
        }

        numProt = UInt32(protV3.count)
        numMetals = UInt32(metalsV3.count)
        numAmides = UInt32(amidesV3.count)
        numSB = UInt32(sbGroupsV3.count)
        drusinaV3State.cachedNumProt = numProt
        drusinaV3State.cachedNumMetals = numMetals
        drusinaV3State.cachedNumAmides = numAmides
        drusinaV3State.cachedNumSB = numSB

        if protV3.isEmpty { protV3.append(DrusinaProteinAtomV3()) }
        if metalsV3.isEmpty { metalsV3.append(DrusinaMetalV3()) }
        if amidesV3.isEmpty { amidesV3.append(DrusinaAmideV3()) }
        if sbGroupsV3.isEmpty { sbGroupsV3.append(DrusinaSaltBridgeGroupV3()) }

        drusinaV3State.proteinAtomBuffer = device.makeBuffer(
            bytes: &protV3, length: protV3.count * MemoryLayout<DrusinaProteinAtomV3>.stride, options: .storageModeShared)
        drusinaV3State.metalBuffer = device.makeBuffer(
            bytes: &metalsV3, length: metalsV3.count * MemoryLayout<DrusinaMetalV3>.stride, options: .storageModeShared)
        drusinaV3State.amideBuffer = device.makeBuffer(
            bytes: &amidesV3, length: amidesV3.count * MemoryLayout<DrusinaAmideV3>.stride, options: .storageModeShared)
        drusinaV3State.saltBridgeBuffer = device.makeBuffer(
            bytes: &sbGroupsV3, length: sbGroupsV3.count * MemoryLayout<DrusinaSaltBridgeGroupV3>.stride, options: .storageModeShared)
        } // end protein-side build

        // --- Ligand v3 metadata (aromatic radii, Bissantz Table 1 strengths, sulfonyl O, C-F, rings) ---
        let nLig = gpuLigAtoms.count
        var adj = [[(nbr: Int, order: BondOrder)]](repeating: [], count: nLig)
        for bond in ligandBonds {
            let a = bond.atomIndex1, b = bond.atomIndex2
            guard a >= 0, b >= 0, a < nLig, b < nLig, a != b else { continue }
            adj[a].append((b, bond.order))
            adj[b].append((a, bond.order))
        }

        let ligRings = InteractionDetector.detectAromaticRings(atoms: ligandAtoms, bonds: ligandBonds)
        var aromaticLigSet = Set<Int>()
        var ligRingsV3: [DrusinaLigandRingV3] = []
        for ring in ligRings {
            var indices: (Int32, Int32, Int32, Int32, Int32, Int32) = (-1, -1, -1, -1, -1, -1)
            let arr = ring.atomIndices.prefix(6)
            var nCount: Int32 = 0
            for (k, aIdx) in arr.enumerated() {
                aromaticLigSet.insert(aIdx)
                if aIdx < ligandAtoms.count && ligandAtoms[aIdx].element == .N { nCount += 1 }
                switch k {
                case 0: indices.0 = Int32(aIdx)
                case 1: indices.1 = Int32(aIdx)
                case 2: indices.2 = Int32(aIdx)
                case 3: indices.3 = Int32(aIdx)
                case 4: indices.4 = Int32(aIdx)
                case 5: indices.5 = Int32(aIdx)
                default: break
                }
            }
            ligRingsV3.append(DrusinaLigandRingV3(
                atomIndices: indices, numAtoms: Int32(arr.count), numNitrogen: nCount
            ))
        }

        func hasCarbonylDoubleBondO(_ cIdx: Int, excluding: Int) -> Bool {
            guard ligandAtoms[cIdx].element == .C else { return false }
            for (nb, ord) in adj[cIdx] where nb != excluding {
                if ligandAtoms[nb].element == .O && (ord == .double || ord == .aromatic) { return true }
            }
            return false
        }

        var ligV3: [DrusinaLigandAtomV3] = []
        ligV3.reserveCapacity(nLig)
        var fluorinesV3: [DrusinaFluorineV3] = []

        for i in 0..<nLig {
            let atom = ligandAtoms[i]
            let gAtom = gpuLigAtoms[i]
            let vt = gAtom.vinaType
            let fc = atom.formalCharge
            let isArom = aromaticLigSet.contains(i) || adj[i].contains { $0.order == .aromatic }
            let nbrs = adj[i].map(\.nbr)

            var vRad: Float = (vt >= 0 && Int(vt) < Self.drusinaVinardoRadii.count)
                ? Self.drusinaVinardoRadii[Int(vt)]
                : 1.90
            if isArom && (vt == Int32(VINA_C_H.rawValue) || vt == Int32(VINA_C_P.rawValue)) {
                vRad = 1.90
            }

            var flags: UInt32 = isArom ? UInt32(DRUSINA_LIG_IS_AROMATIC) : 0
            var donStr: Float = 1.0
            var accStr: Float = 1.0

            if atom.element == .F && nbrs.count == 1 && ligandAtoms[nbrs[0]].element == .C {
                fluorinesV3.append(DrusinaFluorineV3(fluorineIndex: Int32(i), carbonIndex: Int32(nbrs[0])))
            }

            if atom.element == .O && nbrs.count == 1 && ligandAtoms[nbrs[0]].element == .S {
                flags |= UInt32(DRUSINA_LIG_IS_SULFONYL_O)
            }
            if atom.element == .S && nbrs.contains(where: { ligandAtoms[$0].element == .O }) {
                flags |= UInt32(DRUSINA_LIG_IS_SULFONYL_S)
            }
            if atom.element == .N && nbrs.contains(where: { sIdx in
                ligandAtoms[sIdx].element == .S && adj[sIdx].contains(where: { ligandAtoms[$0.nbr].element == .O })
            }) {
                flags |= UInt32(DRUSINA_LIG_IS_SULFONAMIDE_N)
            }

            let isDonor = (vt == Int32(VINA_N_D.rawValue) || vt == Int32(VINA_N_DA.rawValue) ||
                           vt == Int32(VINA_O_D.rawValue) || vt == Int32(VINA_O_DA.rawValue))
            let isAcc = (vt == Int32(VINA_N_A.rawValue) || vt == Int32(VINA_N_DA.rawValue) ||
                         vt == Int32(VINA_O_A.rawValue) || vt == Int32(VINA_O_DA.rawValue))

            if isDonor {
                flags |= UInt32(DRUSINA_LIG_IS_POLAR_DONOR)
                if !nbrs.isEmpty {
                    flags |= UInt32(DRUSINA_LIG_HAS_DONOR_GEOM)
                    let isConjugated = isArom || nbrs.contains { hasCarbonylDoubleBondO($0, excluding: i) || aromaticLigSet.contains($0) }
                    let kind: UInt32
                    if nbrs.count >= 2 && isConjugated {
                        kind = 0 // planar NH bisector (Ar-NH-Ar, amide NH, indole, pyrrole)
                        donStr = fc > 0 ? 1.25 : 1.15
                    } else if nbrs.count == 1 && atom.element == .N && isConjugated {
                        kind = 1 // planar NH2 (amide, guanidinium, aniline)
                        donStr = fc > 0 ? 1.25 : 1.10
                    } else {
                        kind = 2 // sp3 OH, NH3+, R2NH
                        donStr = fc > 0 ? 1.30 : (atom.element == .O ? 1.10 : 1.05)
                    }
                    flags |= (kind << UInt32(DRUSINA_LIG_DONOR_KIND_SHIFT))
                }
            }

            if isAcc {
                if !isDonor { flags |= UInt32(DRUSINA_LIG_IS_POLAR_ACC_ONLY) }
                if !nbrs.isEmpty {
                    flags |= UInt32(DRUSINA_LIG_HAS_ACC_GEOM)
                    var kind: UInt32 = 1
                    accStr = 1.0
                    if atom.element == .O {
                        if nbrs.count == 1 {
                            let nbIdx = nbrs[0]
                            let nbElem = ligandAtoms[nbIdx].element
                            let ord = adj[i][0].order
                            if nbElem == .N {
                                let oCount = adj[nbIdx].filter { ligandAtoms[$0.nbr].element == .O }.count
                                accStr = (ligandAtoms[nbIdx].formalCharge > 0 && oCount >= 2) ? 0.35 : 1.25
                                kind = 0
                            } else if nbElem == .S {
                                accStr = 0.90; kind = 0
                            } else if nbElem == .P {
                                accStr = 1.25; kind = 0
                            } else if nbElem == .C {
                                if ord == .double || ord == .aromatic || fc < 0 {
                                    kind = 0
                                    let oNbrs = adj[nbIdx].filter { ligandAtoms[$0.nbr].element == .O }
                                    let hasN = adj[nbIdx].contains { ligandAtoms[$0.nbr].element == .N }
                                    if fc < 0 || oNbrs.contains(where: { ligandAtoms[$0.nbr].formalCharge < 0 }) {
                                        accStr = 1.30 // carboxylate
                                    } else if hasN {
                                        accStr = 1.15 // amide/urea C=O
                                    } else if oNbrs.count >= 2 {
                                        accStr = 0.95 // ester C=O
                                    } else {
                                        accStr = 1.00 // ketone/aldehyde
                                    }
                                } else {
                                    kind = 1
                                    accStr = aromaticLigSet.contains(nbIdx) ? 0.70 : 0.85
                                }
                            }
                        } else if nbrs.count == 2 {
                            kind = 1
                            if isArom {
                                accStr = 0.25 // furan / isoxazole O
                            } else if nbrs.contains(where: { hasCarbonylDoubleBondO($0, excluding: i) }) {
                                accStr = 0.30 // ester alkoxyl -O-
                            } else if nbrs.contains(where: { aromaticLigSet.contains($0) }) {
                                accStr = 0.45 // aryl ether
                            } else {
                                accStr = 0.80 // aliphatic ether
                            }
                        }
                    } else if atom.element == .N {
                        if isArom && nbrs.count == 2 {
                            kind = 2; accStr = 1.15 // pyridine / pyrimidine / imidazole sp2 N
                        } else if nbrs.count == 1 && adj[i][0].order == .triple {
                            kind = 2; accStr = 0.65 // nitrile
                        } else {
                            kind = 1
                            let deloc = nbrs.contains { hasCarbonylDoubleBondO($0, excluding: i) || aromaticLigSet.contains($0) }
                            accStr = deloc ? 0.30 : 1.00
                        }
                    }
                    flags |= (kind << UInt32(DRUSINA_LIG_ACC_KIND_SHIFT))
                }
            }

            ligV3.append(DrusinaLigandAtomV3(
                vinardoRadius: vRad,
                donorStrength: donStr,
                accStrength: accStr,
                flags: flags,
                nbr0: nbrs.count > 0 ? Int32(nbrs[0]) : -1,
                nbr1: nbrs.count > 1 ? Int32(nbrs[1]) : -1,
                formalCharge: Int32(fc),
                vinaType: vt
            ))
        }

        // --- Pure physical-chemistry ligand torsion preferences & 1-4 steric pairs ---
        // (Bissantz 2010 p. 5065, Schärfer 2013 Torsion Library — absent from Vina!)
        var torsionsV3: [DrusinaTorsionV3] = []
        var pairs14V3: [Drusina14PairV3] = []

        if nLig >= 4 {
            // BFS topological distance matrix (heavy atoms only) + small-ring (<= 7) membership
            var distMat = [[Int]](repeating: [Int](repeating: 99, count: nLig), count: nLig)
            for s in 0..<nLig {
                distMat[s][s] = 0
                var queue: [Int] = [s]
                var head = 0
                while head < queue.count {
                    let u = queue[head]; head += 1
                    let du = distMat[s][u]
                    if du >= 4 { continue }
                    for (v, _) in adj[u] where distMat[s][v] == 99 {
                        distMat[s][v] = du + 1
                        queue.append(v)
                    }
                }
            }
            // Detect whether bond (u, v) is in a cycle of length <= 7 (and collect small rings)
            func inSmallCycle(u: Int, v: Int, maxLen: Int) -> Bool {
                var visited = [Int](repeating: -1, count: nLig)
                visited[u] = 0
                var queue = [u]
                var head = 0
                while head < queue.count {
                    let cur = queue[head]; head += 1
                    let d = visited[cur]
                    if d >= maxLen - 1 { continue }
                    for (nx, _) in adj[cur] {
                        if (cur == u && nx == v) || (cur == v && nx == u) { continue }
                        if nx == v { return true }
                        if visited[nx] == -1 {
                            visited[nx] = d + 1
                            queue.append(nx)
                        }
                    }
                }
                return false
            }

            func vdwRadius(_ elem: Element) -> Float {
                switch elem {
                case .C: return 1.70
                case .N: return 1.55
                case .O: return 1.52
                case .F: return 1.47
                case .P, .S: return 1.80
                case .Cl: return 1.75
                case .Br: return 1.85
                case .I: return 1.98
                default: return 1.70
                }
            }

            // 1-4 heavy pairs (topological distance == 3, not in same small ring <= 7)
            for i in 0..<nLig {
                for j in (i + 1)..<nLig where distMat[i][j] == 3 {
                    // If >= 2 neighbors of i have dist <= 3 to j, then i and j lie in a common <= 7-membered ring.
                    var closeNbrs = 0
                    for (ni, _) in adj[i] where distMat[ni][j] <= 3 {
                        closeNbrs += 1
                    }
                    if closeNbrs < 2 {
                        let rCut = 0.80 * (vdwRadius(ligandAtoms[i].element) + vdwRadius(ligandAtoms[j].element))
                        pairs14V3.append(Drusina14PairV3(atom0: Int32(i), atom1: Int32(j), rCut: rCut, _pad: 0))
                    }
                }
            }

            // Classify acyclic single rotatable bonds for torsion preferences
            func isSp3Atom(_ idx: Int) -> Bool {
                if aromaticLigSet.contains(idx) { return false }
                let e = ligandAtoms[idx].element
                guard e == .C || e == .N || e == .O || e == .S else { return false }
                return !adj[idx].contains { $0.order == .double || $0.order == .triple || $0.order == .aromatic }
            }
            func isCarbonylC(_ idx: Int) -> Bool {
                guard !aromaticLigSet.contains(idx), ligandAtoms[idx].element == .C else { return false }
                // True exocyclic carbonyl C=O / C=S (terminal degree-1 O/S), NEVER ring Kekulé C=N!
                return adj[idx].contains { (nb, ord) in
                    ord == .double && adj[nb].count == 1 && (ligandAtoms[nb].element == .O || ligandAtoms[nb].element == .S)
                }
            }

            for bond in ligandBonds where bond.order == .single {
                let j = bond.atomIndex1, k = bond.atomIndex2
                guard j >= 0, k >= 0, j < nLig, k < nLig, j != k else { continue }
                if inSmallCycle(u: j, v: k, maxLen: 12) { continue }
                let nbj = adj[j].map(\.nbr).filter { $0 != k }
                let nbk = adj[k].map(\.nbr).filter { $0 != j }
                guard !nbj.isEmpty && !nbk.isEmpty else { continue }

                let ej = ligandAtoms[j].element, ek = ligandAtoms[k].element
                let aromJ = aromaticLigSet.contains(j), aromK = aromaticLigSet.contains(k)

                // 1. Amide / ester C(=O)-N or C(=O)-O planarity
                if (isCarbonylC(j) && (ek == .N || ek == .O)) || (isCarbonylC(k) && (ej == .N || ej == .O)) {
                    torsionsV3.append(DrusinaTorsionV3(
                        atom0: Int32(nbj[0]), atom1: Int32(j), atom2: Int32(k), atom3: Int32(nbk[0]),
                        kind: 2, weight: 1.00, _pad0: 0, _pad1: 0))
                    continue
                }
                // 2. sp3-sp3 3-fold staggered preference (exclude conjugated N/O attached to aromatic/carbonyl)
                let sp3J = isSp3Atom(j) && !(ej == .N && adj[j].contains { isCarbonylC($0.nbr) || aromaticLigSet.contains($0.nbr) })
                let sp3K = isSp3Atom(k) && !(ek == .N && adj[k].contains { isCarbonylC($0.nbr) || aromaticLigSet.contains($0.nbr) })
                if sp3J && sp3K {
                    let count = Float(nbj.count * nbk.count)
                    let wPer = 0.25 / max(count, 1.0)
                    for iAtom in nbj {
                        for lAtom in nbk {
                            torsionsV3.append(DrusinaTorsionV3(
                                atom0: Int32(iAtom), atom1: Int32(j), atom2: Int32(k), atom3: Int32(lAtom),
                                kind: 0, weight: wPer, _pad0: 0, _pad1: 0))
                        }
                    }
                    continue
                }
                // 3. Conjugated Ar-C(=O) planarity
                if (aromJ && isCarbonylC(k)) || (aromK && isCarbonylC(j)) {
                    torsionsV3.append(DrusinaTorsionV3(
                        atom0: Int32(nbj[0]), atom1: Int32(j), atom2: Int32(k), atom3: Int32(nbk[0]),
                        kind: 1, weight: 0.45, _pad0: 0, _pad1: 0))
                    continue
                }
                // 4. Conjugated Ar-NH-R / Ar-O-R (degree <= 2)
                if (aromJ && (ek == .N || ek == .O) && adj[k].count <= 2) ||
                   (aromK && (ej == .N || ej == .O) && adj[j].count <= 2) {
                    torsionsV3.append(DrusinaTorsionV3(
                        atom0: Int32(nbj[0]), atom1: Int32(j), atom2: Int32(k), atom3: Int32(nbk[0]),
                        kind: 1, weight: 0.30, _pad0: 0, _pad1: 0))
                    continue
                }
            }
        }

        // Upload ligand buffers cleanly (pad empty arrays with 1 dummy entry, exact count stored in DrusinaV3Params)
        let numLigRings = UInt32(ligRingsV3.count)
        let numFluor = UInt32(fluorinesV3.count)
        let numTorsV3 = UInt32(torsionsV3.count)
        let numPairs14 = UInt32(pairs14V3.count)

        if ligV3.isEmpty { ligV3.append(DrusinaLigandAtomV3()) }
        if ligRingsV3.isEmpty { ligRingsV3.append(DrusinaLigandRingV3()) }
        if fluorinesV3.isEmpty { fluorinesV3.append(DrusinaFluorineV3()) }
        if torsionsV3.isEmpty { torsionsV3.append(DrusinaTorsionV3()) }
        if pairs14V3.isEmpty { pairs14V3.append(Drusina14PairV3()) }

        drusinaV3State.ligandAtomBuffer = device.makeBuffer(
            bytes: &ligV3, length: ligV3.count * MemoryLayout<DrusinaLigandAtomV3>.stride, options: .storageModeShared)
        drusinaV3State.ligandRingBuffer = device.makeBuffer(
            bytes: &ligRingsV3, length: ligRingsV3.count * MemoryLayout<DrusinaLigandRingV3>.stride, options: .storageModeShared)
        drusinaV3State.fluorineBuffer = device.makeBuffer(
            bytes: &fluorinesV3, length: fluorinesV3.count * MemoryLayout<DrusinaFluorineV3>.stride, options: .storageModeShared)
        drusinaV3State.torsionV3Buffer = device.makeBuffer(
            bytes: &torsionsV3, length: torsionsV3.count * MemoryLayout<DrusinaTorsionV3>.stride, options: .storageModeShared)
        drusinaV3State.pairs14Buffer = device.makeBuffer(
            bytes: &pairs14V3, length: pairs14V3.count * MemoryLayout<Drusina14PairV3>.stride, options: .storageModeShared)

        // Reuse proteinRings & halogens from prepareDrusinaBuffers
        let oldParams = drusinaParamsBuffer?.contents().assumingMemoryBound(to: DrusinaParams.self).pointee
        var p3 = DrusinaV3Params(
            numPocketProteinAtoms: numProt,
            numMetals: numMetals,
            numProteinRings: oldParams?.numProteinRings ?? 0,
            numLigandRings: numLigRings,
            numAmides: numAmides,
            numSaltBridgeGroups: numSB,
            numHalogens: oldParams?.numHalogens ?? 0,
            numFluorines: numFluor,
            vinardoBlend: 0.30,
            gridDirHBFloor: 0.45,
            explicitDirHBFloor: 0.00,
            wMetal: 1.95,
            wMetalGrid: 2.15,
            wOORepulsion: 0.18,
            wDesolvDonor: 0.45,
            wDesolvAcceptor: 0.10,
            wPiPi: -0.12,
            wAmidePi: -0.15,
            wSaltBridge: -0.45,
            wHalogen: -0.25,
            wCHPi: -0.08,
            useRepulsiveOnlyIntra: 1,
            wHBExposed: 0.50,
            wHBBuried: 1.95,
            wHydroEncl: 0.04,
            wSurfaceDangling: 0.50,
            wSulfurPi: -0.25,
            wClash14: 1.50,
            nonHBScale: 1.00,
            numTorsionsV3: numTorsV3,
            numPairs14: numPairs14,
            _pad0: 0
        )
        drusinaV3State.params = p3
        drusinaV3State.paramsBuffer = device.makeBuffer(
            bytes: &p3, length: MemoryLayout<DrusinaV3Params>.stride, options: .storageModeShared)

        drusinaV3State.ready = drusinaV3State.proteinAtomBuffer != nil
            && drusinaV3State.ligandAtomBuffer != nil
            && drusinaV3State.paramsBuffer != nil
    }

    /// Build Drusina v3's native GPU affinity maps into `vinaAffinityGridBuffer`.
    /// Runs once before search (~35 ms, identical speed to Vina maps) so REMC + L-BFGS
    /// explores the true Drusina v3 physics landscape at ZERO extra runtime cost.
    func computeDrusinaV3AffinityMaps() -> Bool {
        guard drusinaV3State.ready,
              let pipe = drusinaV3AffinityGridPipeline,
              let affinityBuf = vinaAffinityGridBuffer,
              let affinityTypes = vinaAffinityTypeBuffer,
              let protV3Buf = drusinaV3State.proteinAtomBuffer,
              let d3ParamsBuf = drusinaV3State.paramsBuffer,
              let command = commandQueue.makeCommandBuffer(),
              let encoder = command.makeComputeCommandEncoder() else {
            return false
        }
        var gp = gridParams
        let nx = Int(gp.dims.x), ny = Int(gp.dims.y), nz = Int(gp.dims.z)
        let gridTgSize = MTLSize(width: 8, height: 4, depth: 4)
        let gridTgCount = MTLSize(
            width: (nx + 7) / 8,
            height: (ny + 3) / 4,
            depth: (nz + 3) / 4
        )
        encoder.setComputePipelineState(pipe)
        encoder.setBuffer(affinityBuf, offset: 0, index: 0)
        encoder.setBuffer(protV3Buf, offset: 0, index: 1)
        encoder.setBytes(&gp, length: MemoryLayout<GridParams>.stride, index: 2)
        encoder.setBuffer(affinityTypes, offset: 0, index: 3)
        encoder.setBuffer(d3ParamsBuf, offset: 0, index: 4)
        encoder.dispatchThreadgroups(gridTgCount, threadsPerThreadgroup: gridTgSize)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        return command.status == .completed
    }

    /// Score a pose population with the full explicit Drusina v3 SIMD kernel (32 lanes/pose).
    @discardableResult
    func scorePopulationDrusinaV3(
        buffer: MTLBuffer,
        gridParamsBuffer: MTLBuffer,
        gaParamsBuffer: MTLBuffer,
        populationSize: Int,
        finishAfterStop: Bool = false
    ) -> Bool {
        guard drusinaV3State.ready,
              let pipe = drusinaV3ScorePipeline,
              let ligBuf = ligandAtomBuffer,
              let ligV3Buf = drusinaV3State.ligandAtomBuffer,
              let protV3Buf = drusinaV3State.proteinAtomBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let ipBuf = intraPairsBuffer,
              let d3Buf = drusinaV3State.paramsBuffer,
              let metBuf = drusinaV3State.metalBuffer,
              let prBuf = proteinRingBuffer,
              let lrBuf = drusinaV3State.ligandRingBuffer,
              let amBuf = drusinaV3State.amideBuffer,
              let sbBuf = drusinaV3State.saltBridgeBuffer,
              let halBuf = halogenInfoBuffer,
              let flBuf = drusinaV3State.fluorineBuffer,
              let torsBuf = drusinaV3State.torsionV3Buffer,
              let p14Buf = drusinaV3State.pairs14Buffer else {
            return false
        }
        let pharma = pharmacophoreBindings()
        var buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligBuf, 1), (ligV3Buf, 2), (protV3Buf, 3),
            (gridParamsBuffer, 4), (gaParamsBuffer, 5),
            (teBuf, 6), (miBuf, 7), (ipBuf, 8),
            (d3Buf, 9), (metBuf, 10), (prBuf, 11), (lrBuf, 12),
            (amBuf, 13), (sbBuf, 14), (halBuf, 15), (flBuf, 16),
            (torsBuf, 19), (p14Buf, 20)
        ]
        // Pharmacophore buffers at indices 17, 18 in scorePosesDrusinaV3SIMD
        for (b, slot) in pharma {
            buffers.append((b, slot == 15 ? 17 : 18))
        }
        let tgSize = MTLSize(width: 32, height: 1, depth: 1)
        let tgCount = MTLSize(width: max(populationSize, 1), height: 1, depth: 1)
        return dispatchCompute(pipeline: pipe, buffers: buffers,
                               threadGroups: tgCount, threadGroupSize: tgSize,
                               finishAfterStop: finishAfterStop)
    }

    /// Continuous explicit Drusina v3 SIMD L-BFGS local polish (32 lanes/pose).
    func localOptimizeExplicitDrusinaV3(
        buffer: MTLBuffer,
        gridParamsBuffer: MTLBuffer,
        gaParamsBuffer: MTLBuffer,
        populationSize: Int
    ) {
        guard drusinaV3State.ready,
              let pipe = drusinaV3LocalSearchExplicitPipeline,
              let ligBuf = ligandAtomBuffer,
              let ligV3Buf = drusinaV3State.ligandAtomBuffer,
              let protV3Buf = drusinaV3State.proteinAtomBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let ipBuf = intraPairsBuffer,
              let d3Buf = drusinaV3State.paramsBuffer,
              let p14Buf = drusinaV3State.pairs14Buffer,
              let torsBuf = drusinaV3State.torsionV3Buffer,
              let sbBuf = drusinaV3State.saltBridgeBuffer else {
            return
        }
        var buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligBuf, 1), (ligV3Buf, 2), (protV3Buf, 3),
            (gridParamsBuffer, 4), (gaParamsBuffer, 5),
            (teBuf, 6), (miBuf, 7), (ipBuf, 8), (d3Buf, 9), (p14Buf, 10),
            (torsBuf, 11), (sbBuf, 12)
        ]
        buffers.append(contentsOf: pharmacophoreBindings())
        let tgSize = MTLSize(width: 32, height: 1, depth: 1)
        let tgCount = MTLSize(width: max(populationSize, 1), height: 1, depth: 1)
        dispatchCompute(pipeline: pipe, buffers: buffers,
                        threadGroups: tgCount, threadGroupSize: tgSize)
    }

    /// Deterministically seed half of Drusina's initial REMC walkers into favorable cavity voxels
    /// (and vacant metal TZ sites when a pocket metal exists) so walkers start inside the real
    /// binding site rather than inside solid protein walls. Runs in < 0.5 ms on CPU.
    func seedDrusinaCavityAndMetalPoses(
        buffer: MTLBuffer,
        totalPoses: Int,
        popPerReplica: Int,
        seed: UInt32,
        gpuLigAtoms: [DockLigandAtom]
    ) {
        guard drusinaV3State.ready,
              totalPoses > 0,
              let affBuf = vinaAffinityGridBuffer,
              let typeIdxBuf = vinaTypeIndexBuffer else { return }

        let lookup = typeIdxBuf.contents().bindMemory(to: Int32.self, capacity: 32)
        // Prefer VINA_C_H (0), else first valid affinity map
        var mapSlot = Int(lookup[0])
        if mapSlot < 0 {
            for k in 0..<19 where lookup[k] >= 0 { mapSlot = Int(lookup[k]); break }
        }
        guard mapSlot >= 0 else { return }

        let nx = Int(gridParams.dims.x), ny = Int(gridParams.dims.y), nz = Int(gridParams.dims.z)
        let totalPts = Int(gridParams.totalPoints)
        guard nx > 2, ny > 2, nz > 2, totalPts > 0 else { return }

        let origin = gridParams.origin
        let spacing = gridParams.spacing
        let sMin = gridParams.searchCenter - gridParams.searchHalfExtent + SIMD3<Float>(repeating: 0.75)
        let sMax = gridParams.searchCenter + gridParams.searchHalfExtent - SIMD3<Float>(repeating: 0.75)

        let halfPtr = affBuf.contents().bindMemory(to: Float16.self, capacity: totalPts * max(Int(gridParams.numAffinityTypes), 1))
        let baseOffset = mapSlot * totalPts

        var scoredCavity: [(pos: SIMD3<Float>, val: Float)] = []
        scoredCavity.reserveCapacity(512)
        for iz in stride(from: 1, to: nz - 1, by: 2) {
            let pz = origin.z + Float(iz) * spacing
            if pz < sMin.z || pz > sMax.z { continue }
            for iy in stride(from: 1, to: ny - 1, by: 2) {
                let py = origin.y + Float(iy) * spacing
                if py < sMin.y || py > sMax.y { continue }
                let rowOff = baseOffset + iz * nx * ny + iy * nx
                for ix in stride(from: 1, to: nx - 1, by: 2) {
                    let px = origin.x + Float(ix) * spacing
                    if px < sMin.x || px > sMax.x { continue }
                    let val = Float(halfPtr[rowOff + ix])
                    if val < -0.12 && val > -12.0 {
                        scoredCavity.append((SIMD3<Float>(px, py, pz), val))
                    }
                }
            }
        }
        // Focus cavity seeding on the top 50% deepest concave pocket voxels (other 50% of walkers stay uniform!)
        scoredCavity.sort { $0.val < $1.val }
        let topCount = max(min(scoredCavity.count, 32), scoredCavity.count / 2)
        let cavityPoints = scoredCavity.prefix(topCount).map(\.pos)

        // Collect metal TZ anchor sites if present
        var metalAnchors: [SIMD3<Float>] = []
        if drusinaV3State.params.numMetals > 0, let mBuf = drusinaV3State.metalBuffer {
            let mCount = Int(drusinaV3State.params.numMetals)
            let mPtr = mBuf.contents().bindMemory(to: DrusinaMetalV3.self, capacity: mCount)
            for m in 0..<mCount {
                let met = mPtr[m]
                if met.hasTZ != 0 {
                    metalAnchors.append(met.position + met.optDist * met.tzVec)
                } else {
                    metalAnchors.append(met.position + SIMD3<Float>(0, met.optDist, 0))
                }
            }
        }

        // Candidate ligand metal-coordinating local offsets (centroid-subtracted)
        var coordLocalPos: [SIMD3<Float>] = []
        if !metalAnchors.isEmpty, let ligV3Buf = drusinaV3State.ligandAtomBuffer {
            let ligV3Ptr = ligV3Buf.contents().bindMemory(to: DrusinaLigandAtomV3.self, capacity: max(gpuLigAtoms.count, 1))
            for i in 0..<gpuLigAtoms.count {
                let la = ligV3Ptr[i]
                let t = la.vinaType
                let isCoord = (t == Int32(VINA_N_A.rawValue) || t == Int32(VINA_N_DA.rawValue) ||
                               t == Int32(VINA_N_D.rawValue) || t == Int32(VINA_O_A.rawValue) ||
                               t == Int32(VINA_O_DA.rawValue) || t == Int32(VINA_S_P.rawValue))
                if isCoord && (la.flags & UInt32(DRUSINA_LIG_IS_SULFONYL_O | DRUSINA_LIG_IS_SULFONYL_S)) == 0 {
                    coordLocalPos.append(gpuLigAtoms[i].position)
                }
            }
        }

        let poses = buffer.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
        let boxMin = gridParams.searchCenter - gridParams.searchHalfExtent
        let boxMax = gridParams.searchCenter + gridParams.searchHalfExtent
        var rng = UInt64(seed) ^ 0x9E3779B97F4A7C15
        func nextRand() -> UInt64 {
            rng &+= 0x9E3779B97F4A7C15
            var z = rng
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }

        for i in 0..<totalPoses {
            let localInRep = popPerReplica > 0 ? (i % popPerReplica) : i
            let halfRep = max(popPerReplica / 2, 1)
            let quarterRep = max(popPerReplica / 4, 1)

            if !metalAnchors.isEmpty && !coordLocalPos.isEmpty && localInRep < quarterRep {
                let anchor = metalAnchors[Int(nextRand() % UInt64(metalAnchors.count))]
                let localAtom = coordLocalPos[Int(nextRand() % UInt64(coordLocalPos.count))]
                let q = simd_quatf(ix: poses[i].rotation.x, iy: poses[i].rotation.y,
                                   iz: poses[i].rotation.z, r: poses[i].rotation.w)
                let rotatedAtom = q.act(localAtom)
                let jitter = SIMD3<Float>(
                    (Float(nextRand() & 0xFFFF) / 65535.0 - 0.5) * 0.8,
                    (Float(nextRand() & 0xFFFF) / 65535.0 - 0.5) * 0.8,
                    (Float(nextRand() & 0xFFFF) / 65535.0 - 0.5) * 0.8
                )
                poses[i].translation = simd_clamp(anchor - rotatedAtom + jitter, boxMin, boxMax)
            } else if !cavityPoints.isEmpty && localInRep < halfRep {
                let pt = cavityPoints[Int(nextRand() % UInt64(cavityPoints.count))]
                let jitter = SIMD3<Float>(
                    (Float(nextRand() & 0xFFFF) / 65535.0 - 0.5) * spacing,
                    (Float(nextRand() & 0xFFFF) / 65535.0 - 0.5) * spacing,
                    (Float(nextRand() & 0xFFFF) / 65535.0 - 0.5) * spacing
                )
                poses[i].translation = simd_clamp(pt + jitter, boxMin, boxMax)
            }
        }
    }

    /// Generate systematic 180° single-torsion flip seeds (and optional ±120° gauche rotamer kicks)
    /// around a top cluster leader pose to escape flipped ring/sulfonamide/rotamer traps in < 10 ms on GPU.
    func makeDrusinaFlipVariants(from basePose: DockPose, maxFlips: Int = 12, includeGaucheKicks: Bool = false) -> [DockPose] {
        let nTor = min(max(Int(basePose.numTorsions), 0), 32)
        guard nTor > 0 else { return [] }
        let flips = min(nTor, maxFlips)
        var out: [DockPose] = []
        out.reserveCapacity(flips + (includeGaucheKicks ? min(nTor, 6) * 2 : 0))
        func rotatedPose(_ t: Int, delta: Float) -> DockPose {
            var pose = basePose
            withUnsafeMutablePointer(to: &pose.torsions) { ptr in
                ptr.withMemoryRebound(to: Float.self, capacity: 32) { buf in
                    var ang = buf[t] + delta
                    if ang > Float.pi { ang -= 2.0 * Float.pi }
                    if ang < -Float.pi { ang += 2.0 * Float.pi }
                    buf[t] = ang
                }
            }
            return pose
        }
        for t in 0..<flips {
            out.append(rotatedPose(t, delta: Float.pi))
        }
        if includeGaucheKicks {
            let gCount = min(nTor, 6)
            let twoPiOver3 = Float(2.0 * Double.pi / 3.0)
            for t in 0..<gCount {
                out.append(rotatedPose(t, delta: twoPiOver3))
                out.append(rotatedPose(t, delta: -twoPiOver3))
            }
        }
        return out
    }

    /// Generate 4 deterministic local rigid-body + small-torsion polish kicks around a top full-Drusina
    /// basin leader (Pass 2 focused polish, < 5 ms on GPU) to refine 2.0-2.6 Å near-misses cleanly.
    func makeDrusinaFocusedPolishVariants(from basePose: DockPose) -> [DockPose] {
        let shifts: [SIMD3<Float>] = [
            SIMD3<Float>( 0.45,  0.00,  0.25),
            SIMD3<Float>(-0.45,  0.25,  0.00),
            SIMD3<Float>( 0.00, -0.45,  0.25),
            SIMD3<Float>( 0.25,  0.25, -0.45)
        ]
        let axes: [SIMD3<Float>] = [
            simd_normalize(SIMD3<Float>(1, 0.3, 0)),
            simd_normalize(SIMD3<Float>(0, 1, 0.3)),
            simd_normalize(SIMD3<Float>(0.3, 0, 1)),
            simd_normalize(SIMD3<Float>(1, -1, 1))
        ]
        let nTor = min(max(Int(basePose.numTorsions), 0), 32)
        var out: [DockPose] = []
        out.reserveCapacity(4)
        let baseQ = simd_quatf(ix: basePose.rotation.x, iy: basePose.rotation.y,
                               iz: basePose.rotation.z, r: basePose.rotation.w)
        for k in 0..<4 {
            var p = basePose
            p.translation += shifts[k]
            let dq = simd_quatf(angle: (k % 2 == 0 ? 0.26 : -0.26), axis: axes[k]) // ±15°
            let q = simd_normalize(dq * baseQ)
            p.rotation = SIMD4<Float>(q.imag.x, q.imag.y, q.imag.z, q.real)
            if nTor > 0 {
                let delta: Float = (k % 2 == 0 ? 0.42 : -0.42) // ±24°
                withUnsafeMutablePointer(to: &p.torsions) { ptr in
                    ptr.withMemoryRebound(to: Float.self, capacity: 32) { buf in
                        for t in stride(from: k % 2, to: nTor, by: 2) {
                            var ang = buf[t] + delta
                            if ang > Float.pi { ang -= 2.0 * Float.pi }
                            if ang < -Float.pi { ang += 2.0 * Float.pi }
                            buf[t] = ang
                        }
                    }
                }
            }
            out.append(p)
        }
        return out
    }

    /// Order deduplicated Drusina mode candidates (`.siteCandidates`, >= 0.45 Å apart) using
    /// Boltzmann conformational free energy (Chang, Chen & Gilson 2007) plus a heavy-tailed
    /// contacting-residue site prior for targeted pocket docking (disabled for blind boxes > 32 Å).
    /// Keeps `result.energy` as pure Drusina kcal/mol and collapses into clean final 2.0 Å clusters.
    func rankDrusinaClusters(
        _ candidates: [DockingResult],
        pocket: BindingPocket,
        automorphisms: [[Int]]
    ) async -> [DockingResult] {
        guard !candidates.isEmpty else { return [] }
        var poses = Array(candidates.prefix(256))
        guard poses.count > 1 else {
            return await clusterPoses(poses, automorphisms: automorphisms, scoringMethod: .drusina)
        }

        let kT: Float = 0.0019872 * 298.15 // 0.5924 kcal/mol

        // Group protein residues near the pocket once with bounding spheres for O(1) culling (20x faster!)
        // pocket.size stores half-widths, so full box width is 2 * max(size) and corner distance is simd_length(size).
        let fullBoxMaxDim = 2.0 * max(pocket.size.x, max(pocket.size.y, pocket.size.z))
        let useSitePrior = fullBoxMaxDim <= 32.0
        var residueGroups: [(atoms: [SIMD3<Float>], sumPos: SIMD3<Float>, center: SIMD3<Float>, radius: Float, count: Float)] = []
        if useSitePrior, let protein = proteinStructure {
            let cutoff = simd_length(pocket.size) + 11.0
            let cutoff2 = cutoff * cutoff
            var byRes: [Atom.ResidueKey: [SIMD3<Float>]] = [:]
            for atom in protein.atoms where atom.element != .H && !atom.isHetAtom && !Residue.isWaterName(atom.residueName) {
                let rel = atom.position - pocket.center
                if simd_length_squared(rel) < cutoff2 {
                    byRes[Atom.ResidueKey(atom), default: []].append(rel)
                }
            }
            residueGroups.reserveCapacity(byRes.count)
            for (_, pts) in byRes {
                var sum = SIMD3<Float>.zero
                for p in pts { sum += p }
                let cnt = Float(pts.count)
                let ctr = sum / cnt
                var maxR2: Float = 0.0
                for p in pts {
                    let r2 = simd_distance_squared(p, ctr)
                    if r2 > maxR2 { maxR2 = r2 }
                }
                residueGroups.append((pts, sum, ctr, sqrt(maxR2), cnt))
            }
        }

        func sitePrior(_ positions: [SIMD3<Float>]) -> Float {
            guard useSitePrior, !residueGroups.isEmpty, !positions.isEmpty else { return 0.0 }
            let n = positions.count
            var relPos = [SIMD3<Float>](repeating: .zero, count: n)
            var cent = SIMD3<Float>.zero
            for k in 0..<n {
                let r = positions[k] - pocket.center
                relPos[k] = r
                cent += r
            }
            cent /= Float(n)
            let dCent = simd_length(cent)
            var ligMaxR2: Float = 0.0
            for r in relPos {
                let rr = simd_distance_squared(r, cent)
                if rr > ligMaxR2 { ligMaxR2 = rr }
            }
            let ligRad = sqrt(ligMaxR2)

            var nearSum = SIMD3<Float>.zero, nearW: Float = 0.0
            var farSum = SIMD3<Float>.zero, farW: Float = 0.0
            for grp in residueGroups {
                let cullLim = grp.radius + ligRad + 11.0
                if simd_distance_squared(grp.center, cent) >= cullLim * cullLim { continue }
                var closest2: Float = 121.0
                for p in grp.atoms {
                    for l in relPos {
                        let d2 = simd_distance_squared(p, l)
                        if d2 < closest2 { closest2 = d2 }
                    }
                }
                if closest2 >= 121.0 { continue }
                let d = sqrt(closest2)
                let wn = min(max((9.0 - d) * 0.25, 0.0), 1.0)
                let wf = min(max((11.0 - d) * 0.20, 0.0), 1.0)
                if wn > 0 { nearSum += wn * grp.sumPos; nearW += wn * grp.count }
                if wf > 0 { farSum += wf * grp.sumPos; farW += wf * grp.count }
            }
            let rNear = nearW > 0 ? simd_length(nearSum) / max(nearW, 0.01) : (dCent + 2.0)
            let rFar  = farW > 0  ? simd_length(farSum)  / max(farW, 0.01)  : (dCent + 2.0)
            let radius = 0.5 * (rNear + rFar)
            // Heavy-tailed 3D contacting-residue site prior (disabled for blind boxes > 32 Å).
            return 2.25 * kT * log(1.0 + radius * radius)
        }

        // O(N) ranking over deduplicated Drusina modes using pure Drusina physics energy + contacting-residue site prior
        // Batched 4-wide NEON evaluation for contacting-residue site priors.
        var costs = [Float](repeating: .infinity, count: poses.count)
        var minCost: Float = .infinity

        var validIndices: [Int] = []
        validIndices.reserveCapacity(poses.count)
        var nLigUniform = 0
        for i in poses.indices {
            let posI = poses[i].transformedAtomPositions
            guard poses[i].energy.isFinite, !posI.isEmpty else { continue }
            if nLigUniform == 0 { nLigUniform = posI.count }
            validIndices.append(i)
        }

        let canBatchPrior = useSitePrior && !residueGroups.isEmpty && !validIndices.isEmpty
            && validIndices.allSatisfy { poses[$0].transformedAtomPositions.count == nLigUniform }

        if canBatchPrior {
            let nRes = residueGroups.count
            let totalResAtoms = residueGroups.reduce(0) { $0 + $1.atoms.count }
            var rAx = [Float](repeating: 0, count: totalResAtoms)
            var rAy = [Float](repeating: 0, count: totalResAtoms)
            var rAz = [Float](repeating: 0, count: totalResAtoms)
            var rOff = [Int32](repeating: 0, count: nRes + 1)
            var rCx = [Float](repeating: 0, count: nRes)
            var rCy = [Float](repeating: 0, count: nRes)
            var rCz = [Float](repeating: 0, count: nRes)
            var rRad = [Float](repeating: 0, count: nRes)
            var rSx = [Float](repeating: 0, count: nRes)
            var rSy = [Float](repeating: 0, count: nRes)
            var rSz = [Float](repeating: 0, count: nRes)
            var rCnt = [Float](repeating: 0, count: nRes)
            var cursor = 0
            for (r, grp) in residueGroups.enumerated() {
                rOff[r] = Int32(cursor)
                for p in grp.atoms {
                    rAx[cursor] = p.x; rAy[cursor] = p.y; rAz[cursor] = p.z
                    cursor += 1
                }
                rCx[r] = grp.center.x; rCy[r] = grp.center.y; rCz[r] = grp.center.z
                rRad[r] = grp.radius
                rSx[r] = grp.sumPos.x; rSy[r] = grp.sumPos.y; rSz[r] = grp.sumPos.z
                rCnt[r] = grp.count
            }
            rOff[nRes] = Int32(cursor)

            let nValid = validIndices.count
            var posesXYZ = [Float](repeating: 0, count: nValid * nLigUniform * 3)
            for (vi, pi) in validIndices.enumerated() {
                let pts = poses[pi].transformedAtomPositions
                let base = vi * nLigUniform * 3
                for k in 0..<nLigUniform {
                    posesXYZ[base + 3 * k]     = pts[k].x
                    posesXYZ[base + 3 * k + 1] = pts[k].y
                    posesXYZ[base + 3 * k + 2] = pts[k].z
                }
            }
            var priors = [Float](repeating: 0, count: nValid)
            druse_neon_drusina_site_priors(
                pocket.center.x, pocket.center.y, pocket.center.z, kT,
                rAx, rAy, rAz, rOff, rCx, rCy, rCz, rRad, rSx, rSy, rSz, rCnt, nRes,
                posesXYZ, nValid, nLigUniform, &priors
            )
            for (vi, pi) in validIndices.enumerated() {
                let cost = poses[pi].energy + priors[vi]
                costs[pi] = cost
                if cost < minCost { minCost = cost }
            }
        } else {
            for i in validIndices {
                let cost = poses[i].energy + sitePrior(poses[i].transformedAtomPositions)
                costs[i] = cost
                if cost < minCost { minCost = cost }
            }
        }

        guard minCost.isFinite else {
            return await clusterPoses(poses, automorphisms: automorphisms, scoringMethod: .drusina)
        }
        for i in poses.indices {
            poses[i].siteRankDelta = costs[i].isFinite ? max(costs[i] - minCost, 0.0) : 1e6
        }
        return await clusterPoses(poses, automorphisms: automorphisms)
    }
}
