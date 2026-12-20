// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Complex Force-Field Refinement Modes & Config

enum ComplexRefinementMode: String, CaseIterable, Sendable, Codable {
    case rigid = "Rigid"
    case inducedFit = "Induced Fit"

    var help: String {
        switch self {
        case .rigid: "Minimizes the ligand all-atom geometry inside a rigid receptor with OBC-II GBSA"
        case .inducedFit: "Jointly minimizes ligand and pocket residues under differential backbone/sidechain tethers with OBC-II GBSA"
        }
    }
}

struct ComplexRefinementConfig: Sendable {
    var mode: ComplexRefinementMode = .inducedFit
    var useGBSA: Bool = true
    var topPoses: Int = 10
    var maxIterations: Int = 150
    var sidechainTetherK: Float = 1.0    // kcal/mol/Å² (gentle Induced Fit)
    var backboneTetherK: Float = 15.0    // kcal/mol/Å² (preserves fold)
    var ligandTetherK: Float = 0.0       // 0 = free ligand relaxation
    var pocketCutoff: Float = 8.0        // mobile pocket residue cutoff (Å)
    var shellCutoff: Float = 12.0        // rigid context shell cutoff (Å)
    var rerankByGBWSA: Bool = true
    var updateCoordinates: Bool = true
}

/// Calibrated GBVI/WSA-like rescoring weights (Corbeil, Williams & Labute, JCAMD 2012).
struct GBWSAWeights: Sendable {
    var offset: Float = -0.35
    var alpha: Float = 0.65
    var elecScale: Float = 0.6667        // 2/3 factor on (ΔE_coul + ΔG_GB)
    var saScale: Float = 0.50            // weight on ΔG_SA
    var strainWeight: Float = 0.25       // ligand internal relaxation strain
    var rotorWeight: Float = 0.28        // rotatable-bond entropy penalty

    static let `default` = GBWSAWeights()

    func score(
        dElec: Float,
        dGB: Float,
        dVdw: Float,
        dSA: Float,
        strain: Float,
        rotors: Int
    ) -> Float {
        let nonbonded = elecScale * (dElec + dGB) + dVdw + saScale * dSA
        return offset + alpha * nonbonded + strainWeight * max(strain, 0) + rotorWeight * Float(max(rotors, 0))
    }
}

/// Complete GPU-ready complex topology for joint ligand + pocket minimization and GBSA evaluation.
struct ComplexSystem: Sendable {
    var atoms: [ComplexAtomGPU]
    var initialPositions: [SIMD4<Float>]
    var bonds: [ComplexBondGPU]
    var angles: [ComplexAngleGPU]
    var torsions: [ComplexTorsionGPU]
    var exclOffsets: [UInt32]
    var exclPairs: [ComplexExclusionPairGPU]
    var numLigandAtoms: Int
    /// Mapping from complex atom index (>= numLigandAtoms) back to the original protein atom index.
    var proteinAtomIndexMap: [Int]
    /// Ligand rotatable bond count for GBWSA entropy term.
    var ligandRotors: Int
}

// MARK: - Unified AMBER ff14SB + Ligand Force-Field Topology Builder

enum ComplexForceFieldBuilder {

    private static let backboneNames: Set<String> = ["N", "CA", "C", "O", "H", "HA", "HA2", "HA3", "OXT"]

    /// Intrinsic mbondi2 Born radii (Å) and HCT descreening scale factors (Onufriev et al., Proteins 2004).
    static func mbondi2Params(element: Element, bondedToN: Bool = false) -> (bornRadius: Float, scale: Float, vdw: Float) {
        switch element {
        case .H:  return (bondedToN ? 1.30 : 1.20, 0.85, 1.20)
        case .C:  return (1.70, 0.72, 1.70)
        case .N:  return (1.55, 0.79, 1.55)
        case .O:  return (1.50, 0.85, 1.52)
        case .F:  return (1.50, 0.88, 1.47)
        case .P:  return (1.85, 0.86, 1.80)
        case .S:  return (1.80, 0.96, 1.80)
        case .Cl: return (1.75, 0.80, 1.75)
        case .Br: return (1.85, 0.80, 1.85)
        case .I:  return (1.98, 0.80, 1.98)
        case .Zn: return (1.39, 0.80, 1.39)
        case .Mg: return (1.18, 0.80, 1.18)
        case .Ca: return (1.71, 0.80, 1.71)
        case .Fe: return (1.40, 0.80, 1.40)
        case .Mn: return (1.40, 0.80, 1.40)
        default:  return (1.70, 0.80, 1.70)
        }
    }

    /// AMBER ff14SB / GAFF-consistent Lennard-Jones parameters (sigma in Å, epsilon in kcal/mol).
    static func ljParams(element: Element) -> (sigma: Float, epsilon: Float) {
        switch element {
        case .H:  return (2.471, 0.0157)
        case .C:  return (3.400, 0.0860)
        case .N:  return (3.250, 0.1700)
        case .O:  return (2.960, 0.2100)
        case .F:  return (3.118, 0.0610)
        case .P:  return (3.742, 0.2000)
        case .S:  return (3.564, 0.2500)
        case .Cl: return (3.471, 0.2650)
        case .Br: return (3.956, 0.3200)
        case .I:  return (4.187, 0.4000)
        case .Zn: return (1.960, 0.0125)
        case .Mg: return (1.412, 0.8947)
        case .Ca: return (3.052, 0.4598)
        case .Fe: return (2.138, 0.0550)
        case .Mn: return (2.220, 0.0550)
        default:  return (3.400, 0.1000)
        }
    }

    /// Standard AMBER ff14SB / OL3 partial charges for protein + nucleic acid atoms (fallback to atom.charge).
    static func receptorPartialCharge(for atom: Atom) -> Float {
        if abs(atom.charge) > 1e-4 { return atom.charge }
        let res = atom.residueName.trimmingCharacters(in: .whitespaces).uppercased()
        let name = atom.name.trimmingCharacters(in: .whitespaces).uppercased()
        if Residue.isWaterName(res) {
            return atom.element == .O ? -0.834 : 0.417
        }
        if ProteinPreparation.isStructuralMetalIon(atom) {
            return Float(atom.formalCharge != 0 ? atom.formalCharge : 2)
        }
        // Nucleic acid backbone phosphate + base polar defaults (Jalon 3D compatibility)
        if ["DA", "DT", "DG", "DC", "A", "U", "G", "C", "ADE", "URA", "GUA", "CYT"].contains(res) {
            switch name {
            case "P": return 1.166
            case "OP1", "OP2", "O1P", "O2P": return -0.776
            case "O5'", "O3'": return -0.495
            case "O4'", "O2'": return -0.369
            default: break
            }
        }
        switch (res, name) {
        case ("ASP", "CG"): return 0.799
        case ("ASP", "OD1"), ("ASP", "OD2"): return -0.801
        case ("GLU", "CD"): return 0.805
        case ("GLU", "OE1"), ("GLU", "OE2"): return -0.819
        case ("LYS", "NZ"): return -0.385
        case ("LYS", "HZ1"), ("LYS", "HZ2"), ("LYS", "HZ3"): return 0.340
        case ("ARG", "CZ"): return 0.808
        case ("ARG", "NH1"), ("ARG", "NH2"): return -0.863
        case ("ARG", "NE"): return -0.530
        case ("SER", "OG"): return -0.655
        case ("THR", "OG1"): return -0.676
        case ("TYR", "OH"): return -0.558
        case ("ASN", "OD1"), ("GLN", "OE1"): return -0.600
        case ("ASN", "ND2"), ("GLN", "NE2"): return -0.920
        case ("ASN", "CG"), ("GLN", "CD"): return 0.700
        case ("CYS", "SG"): return -0.312
        case ("HIS", "ND1"), ("HID", "ND1"), ("HIE", "NE2"): return -0.381
        case ("HIS", "NE2"), ("HID", "NE2"), ("HIE", "ND1"): return -0.560
        default: break
        }
        switch name {
        case "N":  return -0.416
        case "H", "HN": return 0.272
        case "CA": return 0.034
        case "C":  return 0.597
        case "O":  return -0.568
        case "OXT": return -0.750
        default:
            return atom.formalCharge != 0 ? Float(atom.formalCharge) : 0.0
        }
    }

    /// Build a complete `ComplexSystem` from protein atoms/bonds, ligand heavy atoms/bonds,
    /// docked ligand heavy positions, and optional covalent bridge bond `(ligandHeavyIdx, proteinAtomIdx)`.
    static func build(
        proteinAtoms: [Atom],
        proteinBonds: [Bond],
        ligandHeavyAtoms: [Atom],
        ligandHeavyBonds: [Bond],
        dockedLigandPositions: [SIMD3<Float>],
        ligandRotors: Int,
        config: ComplexRefinementConfig,
        covalentBridge: (ligandHeavyIndex: Int, proteinAtomIndex: Int, bondLength: Float)? = nil
    ) -> ComplexSystem? {
        let nLig = min(ligandHeavyAtoms.count, dockedLigandPositions.count)
        guard nLig > 0, !proteinAtoms.isEmpty else { return nil }

        // 1. Identify pocket residues (within pocketCutoff) and rigid context shell (within shellCutoff).
        let pocketCut2 = config.pocketCutoff * config.pocketCutoff
        let shellCut2 = config.shellCutoff * config.shellCutoff

        struct ResKey: Hashable { let chain: String; let seq: Int; let ins: String; let isHet: Bool }
        var mobileResidues = Set<ResKey>()
        var shellResidues = Set<ResKey>()

        for atom in proteinAtoms {
            let key = ResKey(chain: atom.chainID, seq: atom.residueSeq, ins: atom.insertionCode, isHet: atom.isHetAtom)
            var minD2: Float = .greatestFiniteMagnitude
            for lp in dockedLigandPositions.prefix(nLig) {
                let d2 = simd_distance_squared(atom.position, lp)
                if d2 < minD2 { minD2 = d2 }
            }
            if minD2 <= pocketCut2 {
                mobileResidues.insert(key)
                shellResidues.insert(key)
            } else if minD2 <= shellCut2 {
                shellResidues.insert(key)
            }
        }

        // Always include the covalent target residue as mobile if present.
        if let bridge = covalentBridge, bridge.proteinAtomIndex >= 0, bridge.proteinAtomIndex < proteinAtoms.count {
            let a = proteinAtoms[bridge.proteinAtomIndex]
            let key = ResKey(chain: a.chainID, seq: a.residueSeq, ins: a.insertionCode, isHet: a.isHetAtom)
            mobileResidues.insert(key)
            shellResidues.insert(key)
        }

        // Collect selected receptor atoms (cap at ~900 atoms for fast GPU dispatch < 10 ms/pose).
        var protIndexToComplex: [Int: Int] = [:]
        var proteinAtomIndexMap: [Int] = []
        var complexAtoms: [ComplexAtomGPU] = []
        var initialPositions: [SIMD4<Float>] = []
        complexAtoms.reserveCapacity(nLig + 600)
        initialPositions.reserveCapacity(nLig + 600)

        // 2. Append ligand atoms first [0 ..< nLig]
        for i in 0..<nLig {
            let a = ligandHeavyAtoms[i]
            let pos = dockedLigandPositions[i]
            let lj = ljParams(element: a.element)
            let gb = mbondi2Params(element: a.element)
            let charge = abs(a.charge) > 1e-4 ? a.charge : Float(a.formalCharge)
            let flags = UInt32(COMPLEX_ATOM_LIGAND | COMPLEX_ATOM_MOBILE)
            complexAtoms.append(ComplexAtomGPU(
                refPos: pos,
                charge: charge,
                sigma: lj.sigma,
                epsilon: lj.epsilon,
                bornRadius: gb.bornRadius,
                bornScale: gb.scale,
                vdwRadius: gb.vdw,
                tetherK: config.ligandTetherK,
                flags: flags,
                invMass: 1.0 / max(a.element.mass, 1.0)
            ))
            initialPositions.append(SIMD4<Float>(pos.x, pos.y, pos.z, 0))
        }

        // 3. Append pocket & shell receptor atoms [nLig ..< total]
        // Include mobile residues first, then shell residues up to atom budget.
        let maxTotalAtoms = 1100
        var orderedProtIndices: [Int] = []
        for (idx, atom) in proteinAtoms.enumerated() {
            let key = ResKey(chain: atom.chainID, seq: atom.residueSeq, ins: atom.insertionCode, isHet: atom.isHetAtom)
            if mobileResidues.contains(key) { orderedProtIndices.append(idx) }
        }
        for (idx, atom) in proteinAtoms.enumerated() {
            let key = ResKey(chain: atom.chainID, seq: atom.residueSeq, ins: atom.insertionCode, isHet: atom.isHetAtom)
            if shellResidues.contains(key) && !mobileResidues.contains(key) {
                orderedProtIndices.append(idx)
            }
        }

        for pIdx in orderedProtIndices {
            if complexAtoms.count >= maxTotalAtoms { break }
            let atom = proteinAtoms[pIdx]
            let key = ResKey(chain: atom.chainID, seq: atom.residueSeq, ins: atom.insertionCode, isHet: atom.isHetAtom)
            let inMobileRes = mobileResidues.contains(key)
            let isBackbone = !atom.isHetAtom && backboneNames.contains(atom.name.trimmingCharacters(in: .whitespaces).uppercased())
            let isMetal = ProteinPreparation.isStructuralMetalIon(atom)
            let isWater = Residue.isWaterName(atom.residueName)

            let isMobile = (config.mode == .inducedFit) && inMobileRes && !isMetal
            let tetherK: Float
            if !isMobile {
                tetherK = 0
            } else if isBackbone {
                tetherK = config.backboneTetherK
            } else if isWater {
                tetherK = max(config.sidechainTetherK * 2.0, 2.0)
            } else {
                tetherK = config.sidechainTetherK
            }

            let lj = ljParams(element: atom.element)
            let gb = mbondi2Params(element: atom.element, bondedToN: atom.name.hasPrefix("H") && atom.name.contains("N"))
            let charge = receptorPartialCharge(for: atom)

            var flags: UInt32 = 0
            if isMobile { flags |= UInt32(COMPLEX_ATOM_MOBILE) }
            if isBackbone { flags |= UInt32(COMPLEX_ATOM_BACKBONE) }
            if isWater { flags |= UInt32(COMPLEX_ATOM_WATER) }

            let cIdx = complexAtoms.count
            protIndexToComplex[pIdx] = cIdx
            proteinAtomIndexMap.append(pIdx)
            complexAtoms.append(ComplexAtomGPU(
                refPos: atom.position,
                charge: charge,
                sigma: lj.sigma,
                epsilon: lj.epsilon,
                bornRadius: gb.bornRadius,
                bornScale: gb.scale,
                vdwRadius: gb.vdw,
                tetherK: tetherK,
                flags: flags,
                invMass: isMobile ? (1.0 / max(atom.element.mass, 1.0)) : 0.0
            ))
            initialPositions.append(SIMD4<Float>(atom.position.x, atom.position.y, atom.position.z, 0))
        }

        let nTotal = complexAtoms.count

        // 4. Build unified bond graph (ligand bonds + receptor pocket bonds + optional covalent bridge)
        var adj = [[(neighbor: Int, order: Float)]](repeating: [], count: nTotal)
        var bonds: [ComplexBondGPU] = []
        var seenBonds = Set<UInt64>()

        func addBond(_ u: Int, _ v: Int, length: Float, k: Float, order: Float) {
            guard u != v, u >= 0, v >= 0, u < nTotal, v < nTotal else { return }
            let lo = min(u, v), hi = max(u, v)
            let key = (UInt64(lo) << 32) | UInt64(hi)
            guard seenBonds.insert(key).inserted else { return }
            bonds.append(ComplexBondGPU(a: UInt32(lo), b: UInt32(hi), length: max(length, 0.8), k: k))
            adj[lo].append((hi, order))
            adj[hi].append((lo, order))
        }

        // Ligand bonds (use reference equilibrium length from prepared ligandHeavyAtoms!)
        for b in ligandHeavyBonds {
            guard b.atomIndex1 < nLig, b.atomIndex2 < nLig else { continue }
            let refLen = simd_distance(ligandHeavyAtoms[b.atomIndex1].position, ligandHeavyAtoms[b.atomIndex2].position)
            let order: Float = (b.order == .double) ? 2.0 : (b.order == .triple ? 3.0 : (b.order == .aromatic ? 1.5 : 1.0))
            let k: Float = order >= 1.5 ? 480.0 : 320.0
            addBond(b.atomIndex1, b.atomIndex2, length: refLen > 0.7 ? refLen : 1.5, k: k, order: order)
        }

        // Receptor bonds (inside the selected complex subset)
        for b in proteinBonds {
            guard let u = protIndexToComplex[b.atomIndex1],
                  let v = protIndexToComplex[b.atomIndex2] else { continue }
            let refLen = simd_distance(complexAtoms[u].refPos, complexAtoms[v].refPos)
            guard refLen > 0.6 && refLen < 2.6 else { continue }
            let k: Float = (complexAtoms[u].vdwRadius < 1.3 || complexAtoms[v].vdwRadius < 1.3) ? 380.0 : 310.0
            addBond(u, v, length: refLen, k: k, order: 1.0)
        }

        // Optional covalent bridge bond (Jalon 3A)
        if let bridge = covalentBridge,
           bridge.ligandHeavyIndex >= 0, bridge.ligandHeavyIndex < nLig,
           let pCIdx = protIndexToComplex[bridge.proteinAtomIndex] {
            addBond(bridge.ligandHeavyIndex, pCIdx, length: bridge.bondLength, k: 300.0, order: 1.0)
        }

        // 5. Generate harmonic bond angles from 1-2-3 paths (for mobile-touching angles)
        var angles: [ComplexAngleGPU] = []
        angles.reserveCapacity(bonds.count * 2)
        for j in 0..<nTotal {
            let nbrs = adj[j]
            guard nbrs.count >= 2 else { continue }
            for aIdx in 0..<nbrs.count {
                let i = nbrs[aIdx].neighbor
                for bIdx in (aIdx + 1)..<nbrs.count {
                    let k = nbrs[bIdx].neighbor
                    let anyMobile = ((complexAtoms[i].flags | complexAtoms[j].flags | complexAtoms[k].flags) & UInt32(COMPLEX_ATOM_MOBILE)) != 0
                    guard anyMobile else { continue }
                    // Equilibrium angle from prepared reference geometry (ligandHeavyAtoms for ligand, refPos for protein)
                    let pi = i < nLig ? ligandHeavyAtoms[i].position : complexAtoms[i].refPos
                    let pj = j < nLig ? ligandHeavyAtoms[j].position : complexAtoms[j].refPos
                    let pk = k < nLig ? ligandHeavyAtoms[k].position : complexAtoms[k].refPos
                    let v1 = pi - pj
                    let v2 = pk - pj
                    guard simd_length_squared(v1) > 1e-10, simd_length_squared(v2) > 1e-10 else { continue }
                    let u1 = simd_normalize(v1)
                    let u2 = simd_normalize(v2)
                    let cosT = max(-0.999, min(0.999, simd_dot(u1, u2)))
                    let theta0 = acos(cosT)
                    let forceK: Float = (i < nLig && j < nLig && k < nLig) ? 65.0 : 55.0
                    angles.append(ComplexAngleGPU(
                        i: UInt32(i), j: UInt32(j), k: UInt32(k),
                        theta0: theta0, forceK: forceK, _pad0: 0
                    ))
                }
            }
        }

        // 6. Generate periodic torsions for conjugated/aromatic/peptide bonds + rotatable barriers
        var torsions: [ComplexTorsionGPU] = []
        torsions.reserveCapacity(bonds.count)
        for b in bonds {
            let j = Int(b.a), k = Int(b.b)
            let anyMobile = ((complexAtoms[j].flags | complexAtoms[k].flags) & UInt32(COMPLEX_ATOM_MOBILE)) != 0
            guard anyMobile else { continue }
            let jNbrs = adj[j].filter { $0.neighbor != k }
            let kNbrs = adj[k].filter { $0.neighbor != j }
            guard !jNbrs.isEmpty, !kNbrs.isEmpty else { continue }

            // Check bond order between j and k
            let bondOrder = adj[j].first(where: { $0.neighbor == k })?.order ?? 1.0
            let isRigidBond = bondOrder >= 1.4
            let barrier: Float = isRigidBond ? 3.5 : 0.25
            let period: Float = isRigidBond ? 2.0 : 3.0
            let phase: Float = isRigidBond ? Float.pi : 0.0

            // Cap dihedral multiplicity per bond to avoid overweighting high-degree centers
            let maxI = min(jNbrs.count, 2)
            let maxL = min(kNbrs.count, 2)
            for ii in 0..<maxI {
                for ll in 0..<maxL {
                    let i = jNbrs[ii].neighbor
                    let l = kNbrs[ll].neighbor
                    guard i != l else { continue }
                    torsions.append(ComplexTorsionGPU(
                        i: UInt32(i), j: UInt32(j), k: UInt32(k), l: UInt32(l),
                        v: barrier / Float(maxI * maxL),
                        phase: phase,
                        periodicity: period,
                        _pad0: 0
                    ))
                }
            }
        }

        // 7. Build sorted CSR 1-2 / 1-3 exclusion & 1-4 scaling lists
        var exclOffsets = [UInt32](repeating: 0, count: nTotal + 1)
        var exclPairs: [ComplexExclusionPairGPU] = []
        exclPairs.reserveCapacity(nTotal * 12)

        for i in 0..<nTotal {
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
            for p in pairs12 { entries.append((p, 0.0, 0.0)) }
            for p in pairs13 { entries.append((p, 0.0, 0.0)) }
            let isLig = i < nLig
            for p in pairs14 {
                let bothLig = isLig && p < nLig
                entries.append((p, bothLig ? 1.0 : 0.5, bothLig ? 0.75 : 0.8333333))
            }
            entries.sort { $0.partner < $1.partner }

            exclOffsets[i] = UInt32(exclPairs.count)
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

        return ComplexSystem(
            atoms: complexAtoms,
            initialPositions: initialPositions,
            bonds: bonds,
            angles: angles,
            torsions: torsions,
            exclOffsets: exclOffsets,
            exclPairs: exclPairs,
            numLigandAtoms: nLig,
            proteinAtomIndexMap: proteinAtomIndexMap,
            ligandRotors: ligandRotors
        )
    }
}
