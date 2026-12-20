// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Analog edit engine
//
// Lead Opt's analog generator. It edits the reference SMILES at the token level
// (`SMILESAtomGraph`), in three families:
//
//   scan         a catalogue group on every aromatic C–H
//   swap         every small substituent replaced by a catalogue group, or removed
//   bioisostere  fixed atom, group and ring-atom swaps (O→S, CO→SO2, CH→N, ring size)
//
// scan and swap draw on `FunctionalGroupCatalog`, so the user's allow and exclude lists steer
// them. Candidates are validated by RDKit, de-duplicated by fingerprint, held to the Tanimoto
// floor and the exclude list, and, when a property direction is set, ranked by how far their
// measured descriptor changes follow it.

enum AnalogEditFamily: String, CaseIterable, Sendable {
    case scan
    case swap
    case bioisostere
    case fluorineScan = "fluorine-scan"
    case escapeFlatness = "escape-flatness"
    case ringClosure = "ring-closure"

    var title: String {
        switch self {
        case .scan:           "Substituent scan"
        case .swap:           "Substituent swap"
        case .bioisostere:    "Bioisosteres"
        case .fluorineScan:   "Fluorine & Magic Methyl"
        case .escapeFlatness: "Escape from flatness (3D)"
        case .ringClosure:    "Local ring closure"
        }
    }

    var summary: String {
        switch self {
        case .scan:           "Add a group on each accessible C–H / exit vector"
        case .swap:           "Replace or remove existing substituents"
        case .bioisostere:    "Swap atoms, small groups and ring atoms (O→S, CO→SO2, CH→N)"
        case .fluorineScan:   "Install F or Me on aromatic & sp³ C–H positions"
        case .escapeFlatness: "Swap flat aryl rings for 3D sp³ bioisosteres (BCP, cPr, azetidine, oxetane)"
        case .ringClosure:    "Rigidify nearby non-bonded atoms (2.6–4.3 Å) into local rings"
        }
    }
}

/// How the generated analogs should move the reference's properties; each axis runs from -1 to +1.
struct AnalogPropertyDirection: Sendable, Equatable {
    var polarity: Float = 0       // -1 less polar … +1 more polar
    var rigidity: Float = 0       // -1 more flexible … +1 more rigid
    var lipophilicity: Float = 0  // -1 hydrophilic … +1 lipophilic
    var size: Float = 0           // -1 smaller … +1 larger

    var isNeutral: Bool { abs(polarity) + abs(rigidity) + abs(lipophilicity) + abs(size) <= 0.01 }

    /// How well the change from `reference` to `analog` follows the requested directions. Each
    /// measured change is scaled by what a typical edit moves it (25 Å² of TPSA, one logP unit,
    /// 40 Da, two rotatable bonds) and clamped to ±1, so no single property dominates.
    func alignment(of analog: LigandDescriptors, over reference: LigandDescriptors) -> Float {
        func scaled(_ change: Float, _ unit: Float) -> Float { max(-1, min(1, change / unit)) }
        return polarity * scaled(analog.tpsa - reference.tpsa, 25)
            + lipophilicity * scaled(analog.logP - reference.logP, 1)
            + size * scaled(analog.molecularWeight - reference.molecularWeight, 40)
            + rigidity * scaled(Float(reference.rotatableBonds - analog.rotatableBonds), 2)
    }
}

struct AnalogEditRequest: Sendable {
    var reference: SMILESAtomGraph
    var count: Int
    var minSimilarity: Float
    /// Never edit ring atoms: no ring-atom swaps, and no substituent that contains a ring is removed.
    var keepScaffold: Bool
    var families: Set<AnalogEditFamily>
    var allowedGroupIDs: Set<String>
    var deniedGroupIDs: Set<String>
    var direction: AnalogPropertyDirection
    /// Optional 3D pocket exit-vector guidance (1B): filters blocked vectors, targets selected sites, and ranks group fit.
    var exitVectorGuidance: ExitVectorGuidance? = nil
    /// Optional 3D heavy-atom positions of the reference pose (used for 3D local ring-closure edits).
    var referenceHeavyPositions: [SIMD3<Float>]? = nil
}

struct GeneratedAnalog: Sendable {
    let label: String
    let smiles: String
    let descriptors: LigandDescriptors
    let family: AnalogEditFamily
    let similarity: Float
}

struct AnalogEditOutcome: Sendable {
    var analogs: [GeneratedAnalog] = []
    /// Candidates the edits produced before validation; 0 means no edit site matched.
    var candidateCount = 0
    var invalidCount = 0
    var dissimilarCount = 0
    var excludedCount = 0
}

enum AnalogEditEngine {

    /// Largest substituent, in heavy atoms, that a swap replaces or removes.
    static let maxSwappedAtoms = 8

    /// Enumerates, validates and ranks analogs of the request's reference. Runs off the main
    /// actor, reports progress from 0 to 1 through `progress`, and stops early on cancellation.
    static func generate(
        _ request: AnalogEditRequest,
        progress: @MainActor @Sendable (Float) -> Void
    ) async -> AnalogEditOutcome {
        let graph = request.reference
        let groups = orderedGroups(request.allowedGroupIDs)
        let guidance = request.exitVectorGuidance
        var families: [[Candidate]] = []
        if request.families.contains(.scan) {
            families.append(scanCandidates(graph, groups: groups, guidance: guidance))
        }
        if request.families.contains(.swap) {
            families.append(swapCandidates(graph, groups: groups, removal: request.allowedGroupIDs.contains("H"),
                                           keepScaffold: request.keepScaffold, guidance: guidance))
        }
        if request.families.contains(.bioisostere) {
            families.append(bioisostereCandidates(graph, keepScaffold: request.keepScaffold))
        }
        if request.families.contains(.fluorineScan) {
            families.append(fluorineMagicMethylCandidates(graph, guidance: guidance))
        }
        if request.families.contains(.escapeFlatness) {
            families.append(escapeFlatnessCandidates(graph, keepScaffold: request.keepScaffold))
        }
        if request.families.contains(.ringClosure) {
            families.append(ringClosureCandidates(graph, positions: request.referenceHeavyPositions))
        }
        let pool = disambiguated(interleaved(families))

        var outcome = AnalogEditOutcome(candidateCount: pool.count)
        let reference = graph.smiles
        let referenceFingerprint = RDKitBridge.morganFingerprint(smiles: reference)
        let referenceDescriptors = RDKitBridge.computeDescriptors(smiles: reference)
        // A group the reference already carries cannot be told apart from one an edit added.
        let excluded = FunctionalGroupCatalog.all.filter {
            request.deniedGroupIDs.contains($0.id) && !RDKitBridge.containsSubstructure(smiles: reference, smarts: $0.denySMARTS)
        }

        // Directed or pocket-guided runs rank a wider window than they return; neutral runs keep the pool's own
        // order, which already spreads over families, sites and groups.
        let hasGuidanceRanking = guidance != nil
        let ranks = (!request.direction.isNeutral && referenceDescriptors != nil) || hasGuidanceRanking
        let window = ranks ? max(4 * request.count, 120) : request.count
        var accepted: [(analog: GeneratedAnalog, alignment: Float)] = []
        var seen: Set<[Float]> = [referenceFingerprint]

        for (i, candidate) in pool.enumerated() {
            if accepted.count >= window || Task.isCancelled { break }
            if i % 16 == 0 { await progress(Float(i) / Float(pool.count)) }

            // RDKit validation rejects edits that break valence or aromaticity.
            let fingerprint = RDKitBridge.morganFingerprint(smiles: candidate.smiles)
            guard let descriptors = RDKitBridge.computeDescriptors(smiles: candidate.smiles), !fingerprint.isEmpty else {
                outcome.invalidCount += 1
                continue
            }
            // Symmetry-equivalent sites give different strings for the same molecule.
            guard seen.insert(fingerprint).inserted else { continue }
            let sim = tanimoto(referenceFingerprint, fingerprint)
            if sim < request.minSimilarity {
                outcome.dissimilarCount += 1
                continue
            }
            if excluded.contains(where: { RDKitBridge.containsSubstructure(smiles: candidate.smiles, smarts: $0.denySMARTS) }) {
                outcome.excludedCount += 1
                continue
            }
            let propAlign = referenceDescriptors.map { request.direction.alignment(of: descriptors, over: $0) } ?? 0
            let totalRankScore = propAlign + 0.35 * candidate.pocketFitBonus
            accepted.append((GeneratedAnalog(label: candidate.label, smiles: candidate.smiles,
                                             descriptors: descriptors, family: candidate.family,
                                             similarity: sim), totalRankScore))
        }

        if ranks {
            // Best alignment first; equal alignments keep the pool's order.
            accepted = accepted.enumerated()
                .sorted { a, b in
                    a.element.alignment != b.element.alignment ? a.element.alignment > b.element.alignment : a.offset < b.offset
                }
                .map { $0.element }
        }
        outcome.analogs = accepted.prefix(request.count).map { $0.analog }
        return outcome
    }

    // MARK: Pool assembly

    private struct Candidate {
        let label: String
        /// First edited atom: told apart in the label when the same edit has several sites.
        let atom: Int
        let smiles: String
        let family: AnalogEditFamily
        var pocketFitBonus: Float = 0
    }

    /// One candidate from each family in turn, so a cut-off anywhere keeps all families represented.
    private static func interleaved(_ families: [[Candidate]]) -> [Candidate] {
        var pool: [Candidate] = []
        for round in 0..<(families.map(\.count).max() ?? 0) {
            for family in families where round < family.count { pool.append(family[round]) }
        }
        return pool
    }

    private static func disambiguated(_ pool: [Candidate]) -> [Candidate] {
        let occurrences = Dictionary(pool.map { ($0.label, 1) }, uniquingKeysWith: +)
        return pool.map { candidate in
            occurrences[candidate.label, default: 1] > 1
                ? Candidate(label: "\(candidate.label)@\(candidate.atom + 1)", atom: candidate.atom,
                            smiles: candidate.smiles, family: candidate.family, pocketFitBonus: candidate.pocketFitBonus)
                : candidate
        }
    }

    /// Sites × options in diagonal order: round r gives site s the option (r + s) mod n. A cut-off
    /// anywhere in the list therefore spreads over sites and over options instead of exhausting one
    /// option at every site first.
    private static func diagonal<Site, Option>(_ sites: [Site], _ options: [Option]) -> [(site: Site, option: Option)] {
        guard !options.isEmpty else { return [] }
        return (0..<options.count).flatMap { round in
            sites.enumerated().map { s, site in (site: site, option: options[(round + s) % options.count]) }
        }
    }

    /// The allowed groups, smallest first (catalogue order within a size), so the first analogs
    /// are the small substituents. "H" is not a group to attach: allowing it enables removal in swaps.
    private static func orderedGroups(_ ids: Set<String>) -> [FunctionalGroup] {
        FunctionalGroupCatalog.all.enumerated()
            .filter { $0.element.id != "H" && ids.contains($0.element.id) }
            .map { (size: SMILESAtomGraph($0.element.attachmentSMILES)?.atoms.count ?? .max, offset: $0.offset, group: $0.element) }
            .sorted { ($0.size, $0.offset) < ($1.size, $1.offset) }
            .map(\.group)
    }

    private static func tanimoto(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var both: Float = 0
        var either: Float = 0
        for (x, y) in zip(a, b) where x > 0 || y > 0 {
            either += 1
            if x > 0 && y > 0 { both += 1 }
        }
        return either == 0 ? 0 : both / either
    }

    // MARK: Scan

    private static func scanCandidates(
        _ graph: SMILESAtomGraph, groups: [FunctionalGroup], guidance: ExitVectorGuidance?
    ) -> [Candidate] {
        let siteByAtom = guidance?.siteByGraphAtom ?? [:]
        var sites: [Int]
        if let g = guidance {
            if !g.targetAtomIndices.isEmpty {
                sites = g.targetAtomIndices.filter { graph.atoms.indices.contains($0) }.sorted()
            } else {
                // Pocket-guided: prioritize aromatic C–H, sp³ C–H, and N–H sites with clearance ≥ minClearance
                sites = g.sites.filter { $0.clearanceAngstrom >= g.minClearance }.map(\.id)
            }
        } else {
            sites = graph.atoms.indices.filter {
                !graph.atoms[$0].isBracket && graph.atoms[$0].symbol == "c" && graph.neighbors[$0].count == 2
            }
        }
        let hostLabels = SMILESAtomGraph.ringLabels(in: graph.smiles)
        return diagonal(sites, groups).compactMap { site, group -> Candidate? in
            guard isPlausibleBond(from: site, to: group, in: graph) else { return nil }
            var bonus: Float = 0
            if let vectorSite = siteByAtom[site] {
                let fit = ExitVectorAnalyzer.compatibilityScore(group: group, site: vectorSite)
                if guidance != nil && guidance!.targetAtomIndices.isEmpty && fit < -1.0 { return nil }
                bonus = fit
            }
            var smiles = graph.smiles
            smiles.insert(contentsOf: "(\(group.attachment(avoidingRingLabelsOf: hostLabels)))",
                          at: graph.endOfRingMarkers(afterAtom: site))
            return Candidate(label: "+\(group.id)", atom: site, smiles: smiles, family: .scan, pocketFitBonus: bonus)
        }
    }

    // MARK: Swap

    /// A substituent a swap can replace: the text it spans, and how it is attached.
    private struct SwapSite {
        let atom: Int
        /// The atom a replacement group bonds to.
        let anchor: Int
        /// Written before the atom it hangs on (the first atom of the SMILES), so a group that
        /// replaces it must be written with its attachment atom last.
        let isLeading: Bool
        let span: Range<String.Index>
        /// What deleting the substituent cuts out: its span plus the bond or branch parentheses around it.
        let removal: Range<String.Index>
        /// Removing a substituent from a bracket atom would leave its explicit hydrogen count short.
        let canRemove: Bool
        let label: String
    }

    private enum SwapOption {
        case remove
        case group(FunctionalGroup)
    }

    private static func swapCandidates(
        _ graph: SMILESAtomGraph, groups: [FunctionalGroup], removal: Bool, keepScaffold: Bool,
        guidance: ExitVectorGuidance? = nil
    ) -> [Candidate] {
        let options: [SwapOption] = (removal ? [.remove] : []) + groups.map { .group($0) }
        let hostLabels = SMILESAtomGraph.ringLabels(in: graph.smiles)
        var sites = swapSites(in: graph, keepScaffold: keepScaffold)
        if let targets = guidance?.targetAtomIndices, !targets.isEmpty {
            sites = sites.filter { targets.contains($0.atom) || targets.contains($0.anchor) }
        }
        let siteByAtom = guidance?.siteByGraphAtom ?? [:]
        return diagonal(sites, options).compactMap { site, option in
            switch option {
            case .remove:
                guard site.canRemove else { return nil }
                return Candidate(label: "\(site.label)→H", atom: site.atom,
                                 smiles: graph.smiles.replacingCharacters(in: site.removal, with: ""),
                                 family: .swap)
            case .group(let group):
                guard isPlausibleBond(from: site.anchor, to: group, in: graph) else { return nil }
                var bonus: Float = 0
                if let vSite = siteByAtom[site.anchor] {
                    bonus = ExitVectorAnalyzer.compatibilityScore(group: group, site: vSite)
                }
                var text = group.attachment(avoidingRingLabelsOf: hostLabels)
                if site.isLeading { text = SMILESAtomGraph.attachingToNextAtom(text) }
                return Candidate(label: "\(site.label)→\(group.id)", atom: site.atom,
                                 smiles: graph.smiles.replacingCharacters(in: site.span, with: text),
                                 family: .swap, pocketFitBonus: bonus)
            }
        }
    }

    /// Bonding two heteroatoms (N–Cl, N–OH, N–NH2, O–F …) gives groups that are unstable or unheard
    /// of in drug-like molecules, so a swap never makes such a bond. The exception is a sulfonyl or
    /// sulfinyl sulfur bonded to nitrogen, as in sulfonamides.
    private static func isPlausibleBond(from anchor: Int, to group: FunctionalGroup, in graph: SMILESAtomGraph) -> Bool {
        func isCarbon(_ symbol: String) -> Bool { symbol.lowercased() == "c" }
        guard let first = SMILESAtomGraph(group.attachmentSMILES)?.atoms.first?.symbol else { return false }
        let host = graph.atoms[anchor].symbol
        if isCarbon(host) || isCarbon(first) { return true }
        let nitrogenAndSulfur = [host.uppercased(), first.uppercased()].sorted() == ["N", "S"]
        guard nitrogenAndSulfur else { return false }
        let sulfurIsOxidized = host.uppercased() == "S"
            ? graph.neighbors[anchor].contains { $0.bond == "=" && graph.atoms[$0.atom].symbol == "O" }
            : group.attachmentSMILES.hasPrefix("S(=O)")
        return sulfurIsOxidized
    }

    /// Every acyclic single bond that cuts off a substituent of at most `maxSwappedAtoms` heavy
    /// atoms, seen from the side written after the bond (the substituent is the rest of its branch
    /// or chain) and, for the start of the SMILES, from the side written before it.
    private static func swapSites(in graph: SMILESAtomGraph, keepScaffold: Bool) -> [SwapSite] {
        let smiles = graph.smiles
        func isPlainSingle(_ k: Int) -> Bool { graph.parentBonds[k] == nil || graph.parentBonds[k] == "-" }
        func touchesScaffold(_ atoms: [Int]) -> Bool { keepScaffold && atoms.contains { graph.inRing[$0] } }
        var sites: [SwapSite] = []

        for k in graph.atoms.indices {
            guard let parent = graph.parents[k], isPlainSingle(k), !graph.isRingBond(parent, k),
                  !(graph.atoms[k].isBracket && graph.atoms[k].symbol == "H") else { continue }
            let start = graph.atoms[k].range.lowerBound
            let end = graph.endOfSubtree(ofAtom: k)
            let covered = graph.atomIndices(in: start..<end)
            guard covered.count <= maxSwappedAtoms, !touchesScaffold(covered) else { continue }

            let bondStart = graph.startOfBond(intoAtom: k)
            var removal = bondStart..<end
            if bondStart > smiles.startIndex, smiles[smiles.index(before: bondStart)] == "(",
               end < smiles.endIndex, smiles[end] == ")" {
                removal = smiles.index(before: bondStart)..<smiles.index(after: end)
            }
            sites.append(SwapSite(atom: k, anchor: parent, isLeading: false, span: start..<end, removal: removal,
                                  canRemove: !graph.atoms[parent].isBracket,
                                  label: substituentLabel(String(smiles[start..<end]), isLeading: false)))
        }

        for k in graph.atoms.indices.dropFirst()
        where graph.components[k] == 0 && graph.depths[k] == 0 && graph.openRingCounts[k] == 0 && k <= maxSwappedAtoms {
            // Nothing but the bond into atom k joins the text before it to the text after it.
            guard graph.parents[k] != nil, isPlainSingle(k), !touchesScaffold(Array(0..<k)) else { continue }
            let cut = graph.startOfBond(intoAtom: k)
            sites.append(SwapSite(atom: 0, anchor: k, isLeading: true, span: smiles.startIndex..<cut,
                                  removal: smiles.startIndex..<graph.atoms[k].range.lowerBound,
                                  canRemove: !graph.atoms[k].isBracket,
                                  label: substituentLabel(String(smiles[..<cut]), isLeading: true)))
        }
        return sites
    }

    private static let groupIDsByAttachment: [String: String] = {
        var ids: [String: String] = [:]
        for group in FunctionalGroupCatalog.all where group.id != "H" && ids[group.attachmentSMILES] == nil {
            ids[group.attachmentSMILES] = group.id
        }
        return ids
    }()

    /// The catalogue id of a substituent's text, or the text itself.
    private static func substituentLabel(_ text: String, isLeading: Bool) -> String {
        groupIDsByAttachment[isLeading ? attachmentFirst(text) : text] ?? text
    }

    /// A substituent written before its attachment atom reads backwards: "CO" at the start of a
    /// SMILES is a methoxy, not a hydroxymethyl. A plain chain of atoms is reversed token by token;
    /// anything with branches, bonds or rings keeps its text.
    private static func attachmentFirst(_ text: String) -> String {
        guard let graph = SMILESAtomGraph(text), graph.atoms.reduce(0, { $0 + text[$1.range].count }) == text.count else {
            return text
        }
        return graph.atoms.reversed().map { String(text[$0.range]) }.joined()
    }

    // MARK: Bioisosteres

    fileprivate enum Bioisostere {
        /// Swap an aliphatic heteroatom that is not in a ring.
        case swapAcyclicAtom(from: String, to: String)
        /// Swap an unsubstituted aromatic ring atom (aza-walk / de-aza).
        case swapAromaticAtom(from: String, to: String)
        /// Textual group replacement anchored on atom tokens; all covered atoms must be
        /// acyclic unless the pattern itself contains a ring closure.
        case replaceGroup(String, String)
    }

    /// `altersScaffold` edits change ring atoms and are skipped while "Keep scaffold" is on.
    private static let bioisosteres: [(edit: Bioisostere, label: String, altersScaffold: Bool)] = [
        // Acyclic heteroatom swaps (amide NH→ester O, carbonyl O→S, ether O→S, …)
        (.swapAcyclicAtom(from: "O", to: "N"), "O→NH", false),
        (.swapAcyclicAtom(from: "N", to: "O"), "NH→O", false),
        (.swapAcyclicAtom(from: "O", to: "S"), "O→S", false),
        (.swapAcyclicAtom(from: "S", to: "O"), "S→O", false),
        // Functional-group swaps on acyclic atoms
        (.replaceGroup("C(=O)O", "C(=O)N"), "CO2→CONH", false),
        (.replaceGroup("C(=O)N", "C(=O)O"), "CONH→CO2", false),
        (.replaceGroup("C(=O)", "S(=O)(=O)"), "CO→SO2", false),
        // Ring-atom edits (aza-walk / de-aza, ring size)
        (.swapAromaticAtom(from: "c", to: "n"), "CH→N", true),
        (.swapAromaticAtom(from: "n", to: "c"), "N→CH", true),
        (.replaceGroup("C1CCCC1", "C1CCCCC1"), "cPent→cHex", true),
        (.replaceGroup("C1CCCCC1", "C1CCCC1"), "cHex→cPent", true)
    ]

    private static func bioisostereCandidates(_ graph: SMILESAtomGraph, keepScaffold: Bool) -> [Candidate] {
        // One site per edit per round keeps the list chemically diverse instead of filling it
        // with every position of the first matching edit.
        let perEdit: [[Candidate]] = bioisosteres.filter { !(keepScaffold && $0.altersScaffold) }.map { entry in
            graph.applying(entry.edit, keepScaffold: keepScaffold).map {
                Candidate(label: entry.label, atom: $0.atom, smiles: $0.smiles, family: .bioisostere)
            }
        }
        return interleaved(perEdit)
    }

    // MARK: Fluorine & Magic Methyl Scan (1C)

    private static func fluorineMagicMethylCandidates(
        _ graph: SMILESAtomGraph, guidance: ExitVectorGuidance?
    ) -> [Candidate] {
        let targets = guidance?.targetAtomIndices ?? []
        let siteByAtom = guidance?.siteByGraphAtom ?? [:]
        var sites = graph.atoms.indices.filter { i in
            let tok = graph.atoms[i]
            guard !tok.isBracket else { return false }
            if tok.symbol == "c" && graph.neighbors[i].count == 2 { return true }
            if tok.symbol == "C" && (1...3).contains(graph.neighbors[i].count) { return true }
            return false
        }
        if !targets.isEmpty {
            sites = sites.filter { targets.contains($0) }
        } else if let g = guidance {
            sites = sites.filter { (siteByAtom[$0]?.clearanceAngstrom ?? 3.0) >= g.minClearance }
        }
        let edits: [(label: String, attach: String)] = [("+F", "(F)"), ("+Me", "(C)"), ("+CF3", "(C(F)(F)F)")]
        return diagonal(sites, edits).map { site, edit in
            var smi = graph.smiles
            smi.insert(contentsOf: edit.attach, at: graph.endOfRingMarkers(afterAtom: site))
            let bonus: Float = siteByAtom[site].map { $0.subpocketPolarity < 0.35 ? 0.6 : 0.1 } ?? 0
            return Candidate(label: edit.label, atom: site, smiles: smi, family: .fluorineScan, pocketFitBonus: bonus)
        }
    }

    // MARK: Escape from Flatness — 3D sp³ Bioisosteres (1C)

    private static let flatTo3DBioisosteres: [(label: String, attachment: String)] = [
        ("Ph→BCP", "C12CC(C1)C2"),      // bicyclo[1.1.1]pentane
        ("Ph→cPr", "C1CC1"),            // cyclopropyl
        ("Ph→Oxet", "C1COC1"),          // oxetane
        ("Ph→Azet", "N1CCC1"),          // azetidine
        ("Ph→Pip", "N1CCCCC1"),         // piperidine
        ("Ph→THP", "C1CCOCC1"),         // tetrahydropyran
        ("Ph→Spiro", "C1CC2(C1)CCC2")   // spiro[3.3]heptane
    ]

    private static func escapeFlatnessCandidates(_ graph: SMILESAtomGraph, keepScaffold: Bool) -> [Candidate] {
        guard !keepScaffold else { return [] }
        let hostLabels = SMILESAtomGraph.ringLabels(in: graph.smiles)
        let arylPatterns = ["c1ccccc1", "c1ccc(F)cc1", "c1ccc(Cl)cc1", "c1cccnc1", "c1ccncc1"]
        var out: [Candidate] = []
        for pattern in arylPatterns {
            var searchStart = graph.smiles.startIndex
            while let range = graph.smiles.range(of: pattern, range: searchStart..<graph.smiles.endIndex) {
                searchStart = graph.smiles.index(after: range.lowerBound)
                guard let first = graph.atoms.firstIndex(where: { $0.range.lowerBound == range.lowerBound }) else { continue }
                for rep in flatTo3DBioisosteres {
                    let safe = SMILESAtomGraph.renumberingRingLabels(in: rep.attachment, avoiding: hostLabels)
                    let edited = graph.smiles.replacingCharacters(in: range, with: safe)
                    out.append(Candidate(label: rep.label, atom: first, smiles: edited, family: .escapeFlatness))
                }
            }
        }
        return out
    }

    // MARK: Local Ring Closure / Rigidification (1C)

    private static func ringClosureCandidates(
        _ graph: SMILESAtomGraph, positions: [SIMD3<Float>]?
    ) -> [Candidate] {
        let n = graph.atoms.count
        guard n >= 5 else { return [] }
        let hostLabels = SMILESAtomGraph.ringLabels(in: graph.smiles)
        let nextRing = ((1...99).first { !hostLabels.contains($0) }) ?? 9
        let ringToken = nextRing >= 10 ? "%\(nextRing)" : "\(nextRing)"

        // Pairwise topological distance (BFS) to find atoms 4 or 5 bonds apart (5/6-membered closure)
        var adj = Array(repeating: [Int](), count: n)
        for i in 0..<n {
            for nb in graph.neighbors[i] { adj[i].append(nb.atom) }
        }

        var pairs: [(Int, Int)] = []
        for i in 0..<n {
            guard !graph.atoms[i].isBracket, graph.atoms[i].symbol.lowercased() == "c",
                  graph.neighbors[i].count <= 2 else { continue }
            var dist = [Int](repeating: -1, count: n)
            dist[i] = 0
            var q = [i]
            var head = 0
            while head < q.count {
                let u = q[head]; head += 1
                if dist[u] >= 5 { continue }
                for v in adj[u] where dist[v] < 0 {
                    dist[v] = dist[u] + 1
                    q.append(v)
                }
            }
            for j in (i + 1)..<n where dist[j] == 4 || dist[j] == 5 {
                guard !graph.atoms[j].isBracket, graph.atoms[j].symbol.lowercased() == "c",
                      graph.neighbors[j].count <= 2 else { continue }
                // At least one atom should be acyclic so we rigidify a rotatable chain/substituent
                guard !graph.inRing[i] || !graph.inRing[j] else { continue }
                if let pos = positions, pos.count == n {
                    let d3 = simd_distance(pos[i], pos[j])
                    guard d3 >= 2.5 && d3 <= 4.4 else { continue }
                }
                pairs.append((i, j))
            }
        }

        var out: [Candidate] = []
        for (i, j) in pairs.prefix(16) {
            // Insert ring closure digit after both atoms (higher index first to preserve String.Index)
            let p1 = graph.endOfRingMarkers(afterAtom: i)
            let p2 = graph.endOfRingMarkers(afterAtom: j)
            guard p1 < p2 else { continue }
            var smi = graph.smiles
            smi.insert(contentsOf: ringToken, at: p2)
            smi.insert(contentsOf: ringToken, at: p1)
            out.append(Candidate(label: "Close@\(i + 1)-\(j + 1)", atom: i, smiles: smi, family: .ringClosure))
        }
        return out
    }
}

// MARK: - Group attachment

extension FunctionalGroup {
    /// The attachment SMILES with its ring-closure labels renumbered away from `hostLabels`
    /// (the labels the molecule it is spliced into uses), so it cannot close one of the host's rings.
    func attachment(avoidingRingLabelsOf hostLabels: Set<Int>) -> String {
        SMILESAtomGraph.renumberingRingLabels(in: attachmentSMILES, avoiding: hostLabels)
    }
}

// MARK: - Bioisostere edits on the token graph

private extension SMILESAtomGraph {
    /// Every site where `edit` applies, as (first edited atom, edited SMILES).
    func applying(_ edit: AnalogEditEngine.Bioisostere, keepScaffold: Bool) -> [(atom: Int, smiles: String)] {
        func replaced(_ range: Range<String.Index>, with text: String) -> String {
            smiles.replacingCharacters(in: range, with: text)
        }
        func plainAtoms(_ symbol: String) -> [Int] {
            atoms.indices.filter { !atoms[$0].isBracket && atoms[$0].symbol == symbol }
        }

        switch edit {
        case .swapAcyclicAtom(let from, let to):
            return plainAtoms(from)
                .filter { !inRing[$0] }
                .map { ($0, replaced(atoms[$0].range, with: to)) }

        case .swapAromaticAtom(let from, let to):
            return plainAtoms(from)
                .filter { neighbors[$0].count == 2 }
                .map { ($0, replaced(atoms[$0].range, with: to)) }

        case .replaceGroup(let pattern, let replacement):
            let patternHasRing = pattern.contains { $0.isNumber }
            var sites: [(atom: Int, smiles: String)] = []
            var searchStart = smiles.startIndex
            while let match = smiles.range(of: pattern, range: searchStart..<smiles.endIndex) {
                searchStart = smiles.index(after: match.lowerBound)
                // Anchor on whole atom tokens: the match must start at an atom token and
                // must not end inside one (e.g. "C" of "Cl", or a ring-closure digit that
                // would leave the ring half-replaced).
                guard let first = atoms.firstIndex(where: { $0.range.lowerBound == match.lowerBound }) else { continue }
                let covered = atoms.indices.filter { match.overlaps(atoms[$0].range) }
                guard covered.allSatisfy({ atoms[$0].range.upperBound <= match.upperBound }) else { continue }
                if match.upperBound < smiles.endIndex, smiles[match.upperBound].isNumber || smiles[match.upperBound] == "%" { continue }
                if !patternHasRing, covered.contains(where: { inRing[$0] }) { continue }
                if keepScaffold, patternHasRing { continue }
                sites.append((first, replaced(match, with: replacement)))
            }
            return sites
        }
    }
}
