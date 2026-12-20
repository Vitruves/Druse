// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

/// Minimal SMILES tokenizer: atom tokens with their text ranges, the bonds between them, ring
/// membership and the order in which the atoms were written. Edits target atom tokens instead of
/// raw substrings, so a methyl homologation can never land inside a ring (raw "CC"→"CCC" turned
/// imatinib's piperazine into a homopiperazine) or inside a bracket atom such as `[NH+]`.
struct SMILESAtomGraph: Sendable {
    struct AtomToken: Sendable {
        let range: Range<String.Index>
        let symbol: String
        let isBracket: Bool
    }

    private struct Edge: Hashable {
        let low: Int
        let high: Int
        init(_ a: Int, _ b: Int) { (low, high) = (min(a, b), max(a, b)) }
    }

    let smiles: String
    private(set) var atoms: [AtomToken] = []
    /// Heavy-atom adjacency with the bond symbol ("-" for implicit single/aromatic).
    private(set) var neighbors: [[(atom: Int, bond: Character)]] = []
    /// The atom each atom was written after (a branch point for the first atom of a branch);
    /// nil for the first atom of a component.
    private(set) var parents: [Int?] = []
    /// The bond symbol written right before each atom, nil when the bond is implicit.
    private(set) var parentBonds: [Character?] = []
    /// Text position of each atom: branch nesting depth, ring labels still open, and the
    /// `.`-separated component it belongs to.
    private(set) var depths: [Int] = []
    private(set) var openRingCounts: [Int] = []
    private(set) var components: [Int] = []
    private(set) var inRing: [Bool] = []
    private var ringBonds: Set<Edge> = []

    init?(_ smiles: String) {
        self.smiles = smiles
        var branchStack: [Int] = []
        var previous: Int?
        var pendingBond: Character?
        var openRings: [Int: (atom: Int, bond: Character?)] = [:]
        var edges: [(Int, Int)] = []
        var component = 0
        var i = smiles.startIndex

        func addAtom(_ range: Range<String.Index>, symbol: String, isBracket: Bool) {
            let index = atoms.count
            atoms.append(AtomToken(range: range, symbol: symbol, isBracket: isBracket))
            neighbors.append([])
            parents.append(previous)
            parentBonds.append(pendingBond)
            depths.append(branchStack.count)
            openRingCounts.append(openRings.count)
            components.append(component)
            if let p = previous { link(p, index, pendingBond) }
            pendingBond = nil
            previous = index
        }
        func link(_ a: Int, _ b: Int, _ bond: Character?) {
            let symbol = bond.map { $0 == "/" || $0 == "\\" ? "-" : $0 } ?? "-"
            neighbors[a].append((b, symbol))
            neighbors[b].append((a, symbol))
            edges.append((a, b))
        }

        while i < smiles.endIndex {
            let ch = smiles[i]
            let next = smiles.index(after: i)
            switch ch {
            case "(":
                guard let p = previous else { return nil }
                branchStack.append(p)
                i = next
            case ")":
                guard let p = branchStack.popLast() else { return nil }
                previous = p
                i = next
            case "-", "=", "#", "$", ":", "/", "\\":
                pendingBond = ch
                i = next
            case ".":
                previous = nil
                pendingBond = nil
                component += 1
                i = next
            case "0"..."9", "%":
                let digitsEnd: String.Index
                if ch == "%" {
                    guard let end = smiles.index(next, offsetBy: 2, limitedBy: smiles.endIndex) else { return nil }
                    digitsEnd = end
                } else {
                    digitsEnd = next
                }
                guard let ring = Int(smiles[(ch == "%" ? next : i)..<digitsEnd]), let p = previous else { return nil }
                if let open = openRings.removeValue(forKey: ring) {
                    link(open.atom, p, pendingBond ?? open.bond)
                } else {
                    openRings[ring] = (p, pendingBond)
                }
                pendingBond = nil
                i = digitsEnd
            case "[":
                guard let close = smiles[i...].firstIndex(of: "]") else { return nil }
                let body = smiles[next..<close].drop { $0.isNumber }
                guard let first = body.first, first.isLetter || first == "*" else { return nil }
                addAtom(i..<smiles.index(after: close), symbol: String(first), isBracket: true)
                i = smiles.index(after: close)
            default:
                let twoLetter = smiles[i...].prefix(2)
                if twoLetter == "Cl" || twoLetter == "Br" {
                    let end = smiles.index(i, offsetBy: 2)
                    addAtom(i..<end, symbol: String(twoLetter), isBracket: false)
                    i = end
                } else if "BCNOPSFIbcnops*".contains(ch) {
                    addAtom(i..<next, symbol: String(ch), isBracket: false)
                    i = next
                } else {
                    return nil
                }
            }
        }
        guard branchStack.isEmpty, openRings.isEmpty else { return nil }

        // A bond is in a ring when its endpoints stay connected without it.
        inRing = Array(repeating: false, count: atoms.count)
        for (a, b) in edges {
            var seen: Set<Int> = [a]
            var queue = [a]
            var connected = false
            while let current = queue.popLast(), !connected {
                for n in neighbors[current] where !seen.contains(n.atom) {
                    if current == a && n.atom == b { continue }
                    if n.atom == b { connected = true; break }
                    seen.insert(n.atom)
                    queue.append(n.atom)
                }
            }
            if connected {
                ringBonds.insert(Edge(a, b))
                inRing[a] = true
                inRing[b] = true
            }
        }
    }

    func isRingBond(_ a: Int, _ b: Int) -> Bool { ringBonds.contains(Edge(a, b)) }

    // MARK: Text positions

    /// Where a branch on atom `k` goes: after its token and the ring-bond markers written right
    /// behind it. A branch must follow them (`c1(F)ccccc1`, never `c(F)1ccccc1`).
    func endOfRingMarkers(afterAtom k: Int) -> String.Index {
        var i = atoms[k].range.upperBound
        while i < smiles.endIndex {
            let c = smiles[i]
            if c.isASCII && c.isNumber {
                i = smiles.index(after: i)
            } else if c == "%", let end = smiles.index(i, offsetBy: 3, limitedBy: smiles.endIndex) {
                i = end
            } else if "-=#$:/\\".contains(c) {
                // A bond symbol is part of the markers only when a ring label follows it.
                let next = smiles.index(after: i)
                guard next < smiles.endIndex, smiles[next] == "%" || (smiles[next].isASCII && smiles[next].isNumber) else { break }
                i = next
            } else {
                break
            }
        }
        return i
    }

    /// Start of the text that bonds atom `k` to its parent: the explicit bond symbol when one is written.
    func startOfBond(intoAtom k: Int) -> String.Index {
        parentBonds[k] == nil ? atoms[k].range.lowerBound : smiles.index(before: atoms[k].range.lowerBound)
    }

    /// Where the text of everything written from atom `k` onward in its scope ends: at the `)` that
    /// closes its branch, at a `.`, or at the end of the string.
    func endOfSubtree(ofAtom k: Int) -> String.Index {
        var depth = 0
        var i = atoms[k].range.lowerBound
        while i < smiles.endIndex {
            switch smiles[i] {
            case "[":
                guard let close = smiles[i...].firstIndex(of: "]") else { return smiles.endIndex }
                i = close
            case "(":
                depth += 1
            case ")":
                if depth == 0 { return i }
                depth -= 1
            case ".":
                if depth == 0 { return i }
            default:
                break
            }
            i = smiles.index(after: i)
        }
        return smiles.endIndex
    }

    /// Atoms whose token lies inside `range`.
    func atomIndices(in range: Range<String.Index>) -> [Int] {
        atoms.indices.filter { atoms[$0].range.lowerBound >= range.lowerBound && atoms[$0].range.upperBound <= range.upperBound }
    }

    // MARK: Aromatic N–H

    /// The SMILES with every explicit `[H]` bonded to a plain aromatic `n` folded into `[nH]`.
    /// RDKit writes hydrogens that are graph atoms as `[H]`; the reference-SMILES repair adds such
    /// atoms only to tell RDKit which nitrogen is pyrrole-type, so they are folded back to keep
    /// the reference free of `[H]` tokens.
    func foldingAromaticNH() -> String {
        var edits: [(range: Range<String.Index>, text: String)] = []
        for (h, token) in atoms.enumerated() where token.isBracket && smiles[token.range] == "[H]" {
            guard neighbors[h].count == 1 else { continue }
            let n = neighbors[h][0].atom
            guard !atoms[n].isBracket, atoms[n].symbol == "n" else { continue }
            var removal = token.range
            if removal.lowerBound > smiles.startIndex, removal.upperBound < smiles.endIndex,
               smiles[smiles.index(before: removal.lowerBound)] == "(", smiles[removal.upperBound] == ")" {
                removal = smiles.index(before: removal.lowerBound)..<smiles.index(after: removal.upperBound)
            } else if removal.lowerBound > smiles.startIndex, smiles[smiles.index(before: removal.lowerBound)] == "-" {
                removal = smiles.index(before: removal.lowerBound)..<removal.upperBound
            }
            edits.append((removal, ""))
            edits.append((atoms[n].range, "[nH]"))
        }
        var result = smiles
        for edit in edits.sorted(by: { $0.range.lowerBound > $1.range.lowerBound }) {
            result.replaceSubrange(edit.range, with: edit.text)
        }
        return result
    }

    // MARK: Ring labels

    /// Ring-closure labels written in `smiles` (`1`…`9`, `%10`…`%99`). Digits inside bracket atoms
    /// are charges and hydrogen counts, not labels.
    static func ringLabels(in smiles: String) -> Set<Int> {
        var labels = Set<Int>()
        _ = mapRingLabels(in: smiles) { labels.insert($0); return $0 }
        return labels
    }

    /// `fragment` with its ring-closure labels renumbered to labels outside `hostLabels`, so that
    /// splicing it into a molecule that has rings open at that point cannot close one of them:
    /// `c1ccccc1` pasted into `c1ccc(…)cc1` would otherwise bond the new ring to the host's first atom.
    static func renumberingRingLabels(in fragment: String, avoiding hostLabels: Set<Int>) -> String {
        var assigned: [Int: Int] = [:]
        var taken = hostLabels
        return mapRingLabels(in: fragment) { label in
            if let renumbered = assigned[label] { return renumbered }
            let renumbered = (1...99).first { !taken.contains($0) } ?? label
            taken.insert(renumbered)
            assigned[label] = renumbered
            return renumbered
        }
    }

    /// `fragment` rewritten so that the atom written right after it bonds to the fragment's first
    /// atom: the chain that continues the first atom moves into a branch (`C(C)C` → `C(C)(C)`).
    /// Used where a group replaces a substituent that is written before its attachment point.
    static func attachingToNextAtom(_ fragment: String) -> String {
        guard let graph = SMILESAtomGraph(fragment), !graph.atoms.isEmpty else { return fragment }
        var i = graph.endOfRingMarkers(afterAtom: 0)
        while i < fragment.endIndex, fragment[i] == "(" {
            var depth = 0
            repeat {
                if fragment[i] == "(" { depth += 1 } else if fragment[i] == ")" { depth -= 1 }
                i = fragment.index(after: i)
            } while depth > 0 && i < fragment.endIndex
        }
        guard i < fragment.endIndex else { return fragment }
        return "\(fragment[..<i])(\(fragment[i...]))"
    }

    private static func mapRingLabels(in smiles: String, _ transform: (Int) -> Int) -> String {
        func text(_ label: Int) -> String { label < 10 ? "\(label)" : "%\(label)" }
        var result = ""
        var i = smiles.startIndex
        while i < smiles.endIndex {
            let c = smiles[i]
            if c == "[" {
                let end = smiles[i...].firstIndex(of: "]").map { smiles.index(after: $0) } ?? smiles.endIndex
                result += smiles[i..<end]
                i = end
            } else if c == "%", let end = smiles.index(i, offsetBy: 3, limitedBy: smiles.endIndex),
                      let label = Int(smiles[smiles.index(after: i)..<end]) {
                result += text(transform(label))
                i = end
            } else if c.isASCII, let digit = c.wholeNumberValue {
                result += text(transform(digit))
                i = smiles.index(after: i)
            } else {
                result.append(c)
                i = smiles.index(after: i)
            }
        }
        return result
    }
}
