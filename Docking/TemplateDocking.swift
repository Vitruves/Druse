// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Template / Core-Constrained (Tethered) Docking

enum TemplateDockingMode: String, CaseIterable, Sendable, Codable {
    case off = "Off"
    case tethered = "Tethered"
    case hard = "Hard"

    var help: String {
        switch self {
        case .off: return "No template restraint"
        case .tethered: return "Flat-bottom harmonic tether keeps the matched core near the crystal template"
        case .hard: return "Strongly locks the matched core and freezes intra-core torsions; only substituents move"
        }
    }
}

struct TemplateDockingConfig: Sendable {
    var mode: TemplateDockingMode = .off
    var templateAtoms: [Atom] = []
    var templateBonds: [Bond] = []
    var templateName: String = ""
    var smartsOverride: String? = nil
    /// Harmonic force constant (kcal/mol/Å²) applied beyond `flatBottomRadius`.
    var tetherForceConstant: Float = 10.0
    /// Free radius around each template atom before the harmonic penalty activates (Å).
    var flatBottomRadius: Float = 0.5

    var isActive: Bool {
        mode != .off && !templateAtoms.isEmpty
    }

    mutating func clear() {
        mode = .off
        templateAtoms = []
        templateBonds = []
        templateName = ""
        smartsOverride = nil
    }
}

struct TemplateDockingMatch: Sendable {
    let smartsPattern: String
    let pairs: [RDKitBridge.TemplateMatchPair]
    let alignedTranslation: SIMD3<Float>
    let alignedRotation: simd_quatf
    let coreRMSD: Float

    var matchedLigandHeavyIndices: Set<Int> {
        Set(pairs.map(\.ligandHeavyIndex))
    }
}

enum TemplateDockingHelper {

    /// Resolve MCS (or explicit SMARTS) correspondence between `ligand` and `config.templateAtoms`,
    /// compute the optimal Kabsch alignment of the ligand's centered heavy atoms onto the template,
    /// and return a `TemplateDockingMatch`.
    static func match(
        ligandName: String,
        ligandAtoms: [Atom],
        ligandBonds: [Bond],
        centroid: SIMD3<Float>,
        config: TemplateDockingConfig
    ) -> TemplateDockingMatch? {
        guard config.isActive else { return nil }
        let tmplBlock = SDFWriter.molBlock(
            name: config.templateName.isEmpty ? "template" : config.templateName,
            atoms: config.templateAtoms,
            bonds: config.templateBonds,
            includeTerminator: false
        )
        let ligBlock = SDFWriter.molBlock(
            name: ligandName,
            atoms: ligandAtoms,
            bonds: ligandBonds,
            includeTerminator: false
        )
        guard let result = RDKitBridge.matchTemplateMCS(
            templateMolBlock: tmplBlock,
            ligandMolBlock: ligBlock,
            smartsOverride: config.smartsOverride
        ), !result.pairs.isEmpty else {
            return nil
        }

        let heavyLigAtoms = ligandAtoms.filter { $0.element != .H }
        var srcCentered: [SIMD3<Float>] = []
        var dstTargets: [SIMD3<Float>] = []
        var validPairs: [RDKitBridge.TemplateMatchPair] = []
        srcCentered.reserveCapacity(result.pairs.count)
        dstTargets.reserveCapacity(result.pairs.count)
        validPairs.reserveCapacity(result.pairs.count)

        for p in result.pairs where p.ligandHeavyIndex >= 0 && p.ligandHeavyIndex < heavyLigAtoms.count {
            srcCentered.append(heavyLigAtoms[p.ligandHeavyIndex].position - centroid)
            dstTargets.append(p.targetPosition)
            validPairs.append(p)
        }
        guard !validPairs.isEmpty,
              let aligned = TriangleMatcher.kabschAlignment(source: srcCentered, target: dstTargets) else {
            return nil
        }

        return TemplateDockingMatch(
            smartsPattern: result.smartsPattern,
            pairs: validPairs,
            alignedTranslation: aligned.translation,
            alignedRotation: aligned.rotation,
            coreRMSD: aligned.rmsd
        )
    }

    /// Convert matched core atom pairs into ligand-side GPU `PharmacophoreConstraintDef` entries
    /// (flat-bottom harmonic tethers with exact analytical gradients on every Metal scoring kernel).
    static func buildTetherConstraints(
        match: TemplateDockingMatch,
        config: TemplateDockingConfig,
        startingGroupID: Int = 0,
        maxCount: Int = 36
    ) -> [PharmacophoreConstraintDef] {
        let strengthVal: Float = config.mode == .hard ? max(config.tetherForceConstant, 150.0) : config.tetherForceConstant
        let radius: Float = config.mode == .hard ? min(config.flatBottomRadius, 0.15) : config.flatBottomRadius

        // If MCS exceeds GPU budget, pick spatially well-distributed core atoms.
        let chosenPairs: [RDKitBridge.TemplateMatchPair]
        if match.pairs.count <= maxCount {
            chosenPairs = match.pairs
        } else {
            var selected: [RDKitBridge.TemplateMatchPair] = [match.pairs[0]]
            while selected.count < maxCount {
                var bestIdx = -1
                var bestD2: Float = -1
                for i in match.pairs.indices {
                    let p = match.pairs[i]
                    if selected.contains(where: { $0.ligandHeavyIndex == p.ligandHeavyIndex }) { continue }
                    var minD2: Float = .greatestFiniteMagnitude
                    for s in selected {
                        let d2 = simd_distance_squared(p.targetPosition, s.targetPosition)
                        if d2 < minD2 { minD2 = d2 }
                    }
                    if minD2 > bestD2 {
                        bestD2 = minD2
                        bestIdx = i
                    }
                }
                guard bestIdx >= 0 else { break }
                selected.append(match.pairs[bestIdx])
            }
            chosenPairs = selected
        }

        var out: [PharmacophoreConstraintDef] = []
        out.reserveCapacity(chosenPairs.count)
        for (offset, pair) in chosenPairs.enumerated() {
            var c = PharmacophoreConstraintDef(
                targetScope: .atom,
                interactionType: .hydrophobic,
                strength: .soft(kcalPerAngstromSq: strengthVal),
                distanceThreshold: radius,
                sourceType: .ligand,
                ligandAtomIndex: pair.ligandHeavyIndex,
                residueName: "TEMPLATE",
                atomName: "CORE_\(pair.ligandHeavyIndex)"
            )
            c.targetPositions = [pair.targetPosition]
            c.groupID = startingGroupID + offset
            out.append(c)
        }
        return out
    }

    /// Filter out rotatable bonds completely inside the matched core in `.hard` mode
    /// so only substituent torsions are explored.
    static func filterTorsionsForHardCore(
        edges: [TorsionEdge],
        matchedHeavyIndices: Set<Int>
    ) -> [TorsionEdge] {
        edges.filter { edge in
            !(matchedHeavyIndices.contains(Int(edge.atom1)) && matchedHeavyIndices.contains(Int(edge.atom2)))
        }
    }
}
