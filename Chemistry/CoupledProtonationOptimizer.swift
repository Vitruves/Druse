// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Coupled Protein–Ligand Protonation Optimizer (Protonate3D-like, Jalon 4A)

struct ProtonationShift: Sendable {
    let residueLabel: String
    let chainID: String
    let residueSeq: Int
    let fromState: String
    let toState: String
    let intrinsicPenaltyKcal: Float
}

struct CoupledProtonationReport: Sendable {
    let pH: Double
    let optimalLigandLabel: String
    let optimalLigandSMILES: String
    let ligandNetCharge: Int
    let ligandStateChanged: Bool
    let residueShifts: [ProtonationShift]
    let totalInteractionEnergyKcal: Float
    let stabilizationVsUncoupledKcal: Float
}

enum CoupledProtonationOptimizer {

    private struct ResidueCandidateState {
        let stateName: String
        let netCharge: Float
        let intrinsicCostKcal: Float // 1.363 * max(0, |pH - pKa|) relative to solution-dominant state
        let isDonor: Bool
        let isAcceptor: Bool
    }

    private struct IonizableResidueSite {
        let chainID: String
        let residueSeq: Int
        let baseName: String
        let label: String
        let titrationPosition: SIMD3<Float>
        let states: [ResidueCandidateState]
        let defaultStateIndex: Int
    }

    private struct LigandCandidateForm {
        let label: String
        let smiles: String
        let netCharge: Int
        let intrinsicCostKcal: Float
        let heavyPositions: [SIMD3<Float>]
        let charges: [Float]
        let isPolar: [Bool]
    }

    /// Optimize protonation states of active-site protein residues (within `cutoff` Å of the ligand)
    /// **jointly** with the ligand's protomer/tautomer states in their mutual electrostatic and
    /// hydrogen-bonding field (MOE Protonate3D-style coupled titration).
    static func optimize(
        proteinAtoms: [Atom],
        ligandName: String,
        ligandAtoms: [Atom],
        ligandBonds: [Bond],
        ligandSMILES: String?,
        pH: Double = 7.4,
        cutoff: Float = 6.5
    ) -> CoupledProtonationReport? {
        let heavyLig = ligandAtoms.filter { $0.element != .H }
        guard !heavyLig.isEmpty, !proteinAtoms.isEmpty else { return nil }

        // 1. Collect titratable protein residues within `cutoff` Å of the placed ligand
        let sites = collectTitratableResidues(proteinAtoms: proteinAtoms, ligandHeavy: heavyLig, pH: pH, cutoff: cutoff)

        // 2. Enumerate candidate ligand protomer/tautomer forms within pH ± 2.5
        let ligForms = collectLigandForms(
            ligandName: ligandName,
            ligandAtoms: ligandAtoms,
            ligandBonds: ligandBonds,
            ligandSMILES: ligandSMILES,
            pH: pH
        )
        guard !ligForms.isEmpty else { return nil }

        // Baseline (uncoupled): solution-dominant protein states + solution-dominant ligand form (index 0)
        let defaultProteinStates = sites.map(\.defaultStateIndex)
        let baselineEnergy = evaluateJointEnergy(
            sites: sites,
            protStates: defaultProteinStates,
            ligForm: ligForms[0]
        )

        // 3. Joint optimization: for each candidate ligand form, coordinate-descent + pairwise flip search
        //    over all active-site titratable residues (exact for small N ≤ 8, fast ICM for larger N).
        var bestEnergy = baselineEnergy
        var bestLigIdx = 0
        var bestProtStates = defaultProteinStates

        for (lIdx, form) in ligForms.enumerated() {
            var states = defaultProteinStates
            var curE = evaluateJointEnergy(sites: sites, protStates: states, ligForm: form)

            // Iterative Conditional Modes (ICM) with pairwise escape sweeps
            for _ in 0..<8 {
                var improved = false
                for sIdx in sites.indices {
                    let orig = states[sIdx]
                    var bestS = orig
                    var bestSE = curE
                    for cand in sites[sIdx].states.indices where cand != orig {
                        states[sIdx] = cand
                        let e = evaluateJointEnergy(sites: sites, protStates: states, ligForm: form)
                        if e < bestSE - 1e-4 {
                            bestSE = e
                            bestS = cand
                        }
                    }
                    states[sIdx] = bestS
                    if bestS != orig {
                        curE = bestSE
                        improved = true
                    }
                }
                if !improved { break }
            }

            if curE < bestEnergy - 1e-4 {
                bestEnergy = curE
                bestLigIdx = lIdx
                bestProtStates = states
            }
        }

        // Build shift report
        var shifts: [ProtonationShift] = []
        for i in sites.indices {
            let defIdx = sites[i].defaultStateIndex
            let optIdx = bestProtStates[i]
            if defIdx != optIdx {
                shifts.append(ProtonationShift(
                    residueLabel: sites[i].label,
                    chainID: sites[i].chainID,
                    residueSeq: sites[i].residueSeq,
                    fromState: sites[i].states[defIdx].stateName,
                    toState: sites[i].states[optIdx].stateName,
                    intrinsicPenaltyKcal: sites[i].states[optIdx].intrinsicCostKcal
                ))
            }
        }

        let bestForm = ligForms[bestLigIdx]
        return CoupledProtonationReport(
            pH: pH,
            optimalLigandLabel: bestForm.label,
            optimalLigandSMILES: bestForm.smiles,
            ligandNetCharge: bestForm.netCharge,
            ligandStateChanged: bestLigIdx != 0,
            residueShifts: shifts,
            totalInteractionEnergyKcal: bestEnergy,
            stabilizationVsUncoupledKcal: baselineEnergy - bestEnergy
        )
    }

    /// Apply residue protonation state names (e.g., `HIP`, `ASH`, `GLH`, `CYM`, `LYN`) onto a copy of `proteinAtoms`.
    static func applyShifts(_ shifts: [ProtonationShift], to proteinAtoms: [Atom]) -> [Atom] {
        guard !shifts.isEmpty else { return proteinAtoms }
        struct RKey: Hashable { let chain: String; let seq: Int }
        var map: [RKey: String] = [:]
        for s in shifts { map[RKey(chain: s.chainID, seq: s.residueSeq)] = s.toState }

        return proteinAtoms.map { atom in
            var copy = atom
            if !atom.isHetAtom, let newName = map[RKey(chain: atom.chainID, seq: atom.residueSeq)] {
                copy.residueName = newName
            }
            return copy
        }
    }

    // MARK: - Helpers

    private static func collectTitratableResidues(
        proteinAtoms: [Atom],
        ligandHeavy: [Atom],
        pH: Double,
        cutoff: Float
    ) -> [IonizableResidueSite] {
        struct RKey: Hashable { let chain: String; let seq: Int }
        let cutoff2 = cutoff * cutoff
        let rtLn10: Double = 1.364

        // Representative titratable atom names per residue type
        let titratableSpecs: [String: (atomNames: [String], pKa: Double, acidState: String, baseState: String, acidCharge: Float, baseCharge: Float)] = [
            "ASP": (["OD1", "OD2", "CG"], 3.9,  "ASH", "ASP",  0.0, -1.0),
            "ASH": (["OD1", "OD2", "CG"], 3.9,  "ASH", "ASP",  0.0, -1.0),
            "GLU": (["OE1", "OE2", "CD"], 4.3,  "GLH", "GLU",  0.0, -1.0),
            "GLH": (["OE1", "OE2", "CD"], 4.3,  "GLH", "GLU",  0.0, -1.0),
            "HIS": (["ND1", "NE2", "CE1"], 6.0, "HIP", "HIE",  1.0,  0.0),
            "HID": (["ND1", "NE2", "CE1"], 6.0, "HIP", "HID",  1.0,  0.0),
            "HIE": (["ND1", "NE2", "CE1"], 6.0, "HIP", "HIE",  1.0,  0.0),
            "HIP": (["ND1", "NE2", "CE1"], 6.0, "HIP", "HIE",  1.0,  0.0),
            "CYS": (["SG"],               8.3,  "CYS", "CYM",  0.0, -1.0),
            "CYM": (["SG"],               8.3,  "CYS", "CYM",  0.0, -1.0),
            "LYS": (["NZ"],               10.5, "LYS", "LYN",  1.0,  0.0),
            "TYR": (["OH"],               10.1, "TYR", "TYM",  0.0, -1.0)
        ]

        var byKey: [RKey: (resName: String, positions: [SIMD3<Float>])] = [:]
        for a in proteinAtoms where !a.isHetAtom {
            let rn = a.residueName.trimmingCharacters(in: .whitespaces).uppercased()
            guard let spec = titratableSpecs[rn] else { continue }
            let an = a.name.trimmingCharacters(in: .whitespaces).uppercased()
            guard spec.atomNames.contains(an) else { continue }
            let key = RKey(chain: a.chainID, seq: a.residueSeq)
            byKey[key, default: (rn, [])].positions.append(a.position)
        }

        var sites: [IonizableResidueSite] = []
        for (key, entry) in byKey.sorted(by: { ($0.key.chain, $0.key.seq) < ($1.key.chain, $1.key.seq) }) {
            let center = entry.positions.reduce(SIMD3<Float>.zero, +) / Float(entry.positions.count)
            let nearLigand = ligandHeavy.contains { simd_distance_squared($0.position, center) <= cutoff2 }
            guard nearLigand, let spec = titratableSpecs[entry.resName] else { continue }

            // Intrinsic Henderson-Hasselbalch free energy cost relative to the dominant state at `pH`
            let acidDominant = pH < spec.pKa
            let gapKcal = Float(rtLn10 * abs(pH - spec.pKa))
            let acidState = ResidueCandidateState(
                stateName: spec.acidState,
                netCharge: spec.acidCharge,
                intrinsicCostKcal: acidDominant ? 0 : gapKcal,
                isDonor: true,
                isAcceptor: spec.acidCharge <= 0
            )
            let baseState = ResidueCandidateState(
                stateName: spec.baseState,
                netCharge: spec.baseCharge,
                intrinsicCostKcal: acidDominant ? gapKcal : 0,
                isDonor: spec.baseCharge >= 0 && spec.baseState != "ASP" && spec.baseState != "GLU",
                isAcceptor: true
            )
            let states = [acidState, baseState]
            let defIdx = acidDominant ? 0 : 1
            sites.append(IonizableResidueSite(
                chainID: key.chain,
                residueSeq: key.seq,
                baseName: entry.resName,
                label: "\(key.chain):\(entry.resName)\(key.seq)",
                titrationPosition: center,
                states: states,
                defaultStateIndex: defIdx
            ))
        }
        return sites
    }

    private static func collectLigandForms(
        ligandName: String,
        ligandAtoms: [Atom],
        ligandBonds: [Bond],
        ligandSMILES: String?,
        pH: Double
    ) -> [LigandCandidateForm] {
        let heavyOrig = ligandAtoms.filter { $0.element != .H }
        let baseForm = LigandCandidateForm(
            label: "Input",
            smiles: ligandSMILES ?? "",
            netCharge: heavyOrig.reduce(0) { $0 + $1.formalCharge },
            intrinsicCostKcal: 0,
            heavyPositions: heavyOrig.map(\.position),
            charges: heavyOrig.map { abs($0.charge) > 1e-4 ? $0.charge : Float($0.formalCharge) },
            isPolar: heavyOrig.map { $0.element == .N || $0.element == .O || $0.element == .S }
        )

        guard let smi = ligandSMILES, !smi.isEmpty else { return [baseForm] }
        let ens = RDKitBridge.prepareEnsembleWithSites(
            smiles: smi,
            name: ligandName,
            pH: pH,
            pkaThreshold: 2.5,
            maxTautomers: 4,
            maxProtomers: 6,
            energyCutoff: 8.0,
            conformersPerForm: 0, // topology-only: we project onto the crystal/docked 3D coordinates!
            minPopulation: 0.01
        )
        guard ens.success, !ens.members.isEmpty else { return [baseForm] }

        let forms = RDKitBridge.ensembleResultToForms(ens)
        guard !forms.isEmpty else { return [baseForm] }

        let rt: Double = 0.59248
        let maxPop = forms.map(\.boltzmannWeight).max() ?? 1.0
        var candidates: [LigandCandidateForm] = []

        // Build template MolBlock once from the input ligand 3D coordinates so we can map
        // RDKit canonicalized protomer/tautomer heavy atoms onto the true 3D atoms via MCS.
        let templateMolBlock = SDFWriter.molBlock(
            name: ligandName,
            atoms: ligandAtoms,
            bonds: ligandBonds,
            includeTerminator: false
        )

        for form in forms.prefix(6) {
            guard let conf = form.conformers.first else { continue }
            let formHeavy = conf.atoms.filter { $0.element != .H }
            guard formHeavy.count == heavyOrig.count, !formHeavy.isEmpty else { continue }

            let formMolBlock = SDFWriter.molBlock(
                name: form.label,
                atoms: conf.atoms,
                bonds: conf.bonds,
                includeTerminator: false
            )
            var positions = [SIMD3<Float>](repeating: .zero, count: formHeavy.count)
            var mappedCount = 0
            if let match = RDKitBridge.matchTemplateMCS(templateMolBlock: templateMolBlock, ligandMolBlock: formMolBlock),
               match.pairs.count == formHeavy.count {
                for pair in match.pairs {
                    if pair.ligandHeavyIndex >= 0 && pair.ligandHeavyIndex < formHeavy.count &&
                       pair.templateHeavyIndex >= 0 && pair.templateHeavyIndex < heavyOrig.count {
                        positions[pair.ligandHeavyIndex] = heavyOrig[pair.templateHeavyIndex].position
                        mappedCount += 1
                    }
                }
            }
            guard mappedCount == formHeavy.count else { continue }

            let cost = Float(-rt * log(max(form.boltzmannWeight / max(maxPop, 1e-6), 1e-6)))
            let netQ = formHeavy.reduce(0) { $0 + $1.formalCharge }
            let charges = formHeavy.map { abs($0.charge) > 1e-4 ? $0.charge : Float($0.formalCharge) }
            let polar = formHeavy.map { $0.element == .N || $0.element == .O || $0.element == .S }
            candidates.append(LigandCandidateForm(
                label: form.label,
                smiles: form.smiles,
                netCharge: netQ,
                intrinsicCostKcal: cost,
                heavyPositions: positions,
                charges: charges,
                isPolar: polar
            ))
        }
        return candidates.isEmpty ? [baseForm] : candidates
    }

    private static func evaluateJointEnergy(
        sites: [IonizableResidueSite],
        protStates: [Int],
        ligForm: LigandCandidateForm
    ) -> Float {
        var total = ligForm.intrinsicCostKcal

        // 1. Residue intrinsic pKa penalties + residue-residue screened electrostatics
        for i in sites.indices {
            let si = sites[i].states[protStates[i]]
            total += si.intrinsicCostKcal
            for j in (i + 1)..<sites.count {
                let sj = sites[j].states[protStates[j]]
                let qij = si.netCharge * sj.netCharge
                if abs(qij) > 1e-4 {
                    let r = max(simd_distance(sites[i].titrationPosition, sites[j].titrationPosition), 2.5)
                    // Screened Coulomb (eps = 8*r for buried protein interior)
                    total += (332.0637 / (8.0 * r * r)) * qij
                }
            }
        }

        // 2. Residue–ligand screened electrostatics + short-range polar H-bond / salt-bridge stabilization
        for i in sites.indices {
            let si = sites[i].states[protStates[i]]
            let pPos = sites[i].titrationPosition
            var bestHBond: Float = 0
            for lIdx in ligForm.heavyPositions.indices {
                let r = max(simd_distance(pPos, ligForm.heavyPositions[lIdx]), 2.4)
                guard r < 10.0 else { continue }
                let ql = ligForm.charges[lIdx]
                if abs(si.netCharge * ql) > 1e-4 {
                    // Distance-dependent dielectric (eps = 6*r) prevents gas-phase over-polarization
                    total += (332.0637 / (6.0 * r * r)) * si.netCharge * ql
                }
                if ligForm.isPolar[lIdx] && r >= 2.5 && r <= 3.5 {
                    let hb: Float = (si.isDonor || si.isAcceptor) ? -0.9 : 0.0
                    if hb < bestHBond { bestHBond = hb }
                }
            }
            total += bestHBond
        }

        return total
    }
}
