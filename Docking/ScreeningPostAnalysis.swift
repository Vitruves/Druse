// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - Post-Analysis 2E: Virtual Screening Enrichment, Consensus Scoring, Diversity & Multi-State Analysis

struct ROCPoint: Identifiable, Sendable {
    let id: Int
    let fpr: Double
    let tpr: Double
}

struct EnrichmentMetrics: Sendable {
    let totalCount: Int
    let activeCount: Int
    let rocAUC: Double
    let prAUC: Double
    let bedroc20: Double
    let bedroc80: Double
    let ef1: Double
    let ef5: Double
    let ef10: Double
    let rocCurve: [ROCPoint]
}

enum ConsensusMode: String, CaseIterable, Sendable, Codable {
    case zScore = "Z-Score"
    case rankByRank = "Rank-by-Rank"
    case rrf = "RRF"
}

struct ConsensusEntry: Identifiable, Sendable {
    let id: String // ligand name or UUID string
    let ligandName: String
    let methodScores: [String: Float]
    let methodRanks: [String: Int]
    let consensusScore: Double
    let consensusRank: Int
}

struct HitEfficiencyMetrics: Sendable {
    let ligandEfficiency: Float       // LE = -ΔG / HA
    let lipophilicEfficiency: Float?  // LLE (LipE) = pKd_est - cLogP
    let lelp: Float?                  // LELP = cLogP / LE
    let apparentAffinity: Float?      // E_dock + RT * ln(1 / formPopulation)
    let statePenalty: Float?
}

struct DiverseHitSelection: Identifiable, Sendable {
    let id: String
    let ligandName: String
    let score: Float
    let scaffoldKey: String
    let plifClusterID: Int?
    let efficiency: HitEfficiencyMetrics
    let originalRank: Int
}

struct CrossDockingRow: Identifiable, Sendable {
    let id: String
    let ligandName: String
    let scoresByTarget: [String: Float]
    let bestTarget: String
    let bestScore: Float
    let selectivityMargin: Float // secondBest - best (positive = more selective for bestTarget)
}

enum ScreeningPostAnalyzer {

    /// RT * ln(10) at 298.15 K (kcal/mol per pKd decade)
    static let kcalPerPKd: Float = 1.36426
    /// RT at 298.15 K (kcal/mol)
    static let rtKcal: Float = 0.59248

    // MARK: - Enrichment (ROC-AUC, PR-AUC, BEDROC, EF)

    /// Compute standard virtual-screening enrichment metrics.
    /// `items` need not be pre-sorted; lower `score` is treated as better (more negative binding energy).
    static func computeEnrichment(
        items: [(name: String, score: Float, isActive: Bool)]
    ) -> EnrichmentMetrics? {
        let n = items.count
        let actives = items.filter(\.isActive).count
        let decoys = n - actives
        guard n >= 2, actives >= 1, decoys >= 1 else { return nil }

        let ranked = items.sorted { $0.score < $1.score }

        // ROC curve & ROC-AUC + PR-AUC
        var rocCurve: [ROCPoint] = [ROCPoint(id: 0, fpr: 0, tpr: 0)]
        var tp = 0
        var fp = 0
        var rocAUC = 0.0
        var prAUC = 0.0
        var prevFPR = 0.0
        var prevTPR = 0.0
        var activeRanks: [Int] = []
        activeRanks.reserveCapacity(actives)

        for (idx, item) in ranked.enumerated() {
            if item.isActive {
                tp += 1
                activeRanks.append(idx + 1)
                let precision = Double(tp) / Double(idx + 1)
                prAUC += precision / Double(actives)
            } else {
                fp += 1
            }
            let tpr = Double(tp) / Double(actives)
            let fpr = Double(fp) / Double(decoys)
            rocAUC += (fpr - prevFPR) * (tpr + prevTPR) * 0.5
            prevFPR = fpr
            prevTPR = tpr
            // Downsample curve points for very large libraries while preserving endpoints
            if n <= 200 || idx % max(1, n / 200) == 0 || idx == n - 1 {
                rocCurve.append(ROCPoint(id: rocCurve.count, fpr: fpr, tpr: tpr))
            }
        }

        let bedroc20 = computeBEDROC(activeRanks: activeRanks, total: n, alpha: 20.0)
        let bedroc80 = computeBEDROC(activeRanks: activeRanks, total: n, alpha: 80.5)

        let ef1 = computeEF(ranked: ranked, totalActives: actives, fraction: 0.01)
        let ef5 = computeEF(ranked: ranked, totalActives: actives, fraction: 0.05)
        let ef10 = computeEF(ranked: ranked, totalActives: actives, fraction: 0.10)

        return EnrichmentMetrics(
            totalCount: n,
            activeCount: actives,
            rocAUC: max(0, min(1, rocAUC)),
            prAUC: max(0, min(1, prAUC)),
            bedroc20: bedroc20,
            bedroc80: bedroc80,
            ef1: ef1,
            ef5: ef5,
            ef10: ef10,
            rocCurve: rocCurve
        )
    }

    /// Exact BEDROC metric (Truchon & Bayly, JCIM 2007, Eq. 36).
    static func computeBEDROC(activeRanks: [Int], total N: Int, alpha: Double) -> Double {
        let n = activeRanks.count
        guard n > 0, N > n, alpha > 0 else { return 0 }
        let nD = Double(n)
        let ND = Double(N)
        let ra = nD / ND

        var expSum = 0.0
        for r in activeRanks {
            expSum += exp(-alpha * Double(r) / ND)
        }
        let denomFactor = (1.0 - exp(-alpha)) / (exp(alpha / ND) - 1.0)
        guard denomFactor > 1e-12 else { return 0 }
        let rie = expSum / (ra * denomFactor)

        let rieMin = (1.0 - exp(alpha * ra)) / (ra * (1.0 - exp(alpha)))
        let rieMax = (1.0 - exp(-alpha * ra)) / (ra * (1.0 - exp(-alpha)))
        let span = rieMax - rieMin
        guard abs(span) > 1e-12 else { return 0 }
        return max(0.0, min(1.0, (rie - rieMin) / span))
    }

    private static func computeEF(
        ranked: [(name: String, score: Float, isActive: Bool)],
        totalActives: Int,
        fraction: Double
    ) -> Double {
        let n = ranked.count
        guard n > 0, totalActives > 0 else { return 0 }
        let k = max(1, Int((Double(n) * fraction).rounded(.up)))
        let hitsInTop = ranked.prefix(k).filter(\.isActive).count
        let randomRate = Double(totalActives) / Double(n)
        return (Double(hitsInTop) / Double(k)) / randomRate
    }

    // MARK: - Multi-Scorer Consensus

    /// Combine multiple scoring methods (each lower = better) via Z-score, Rank-by-Rank or RRF.
    static func computeConsensus(
        ligands: [(id: String, name: String, scores: [String: Float])],
        methods: [String],
        mode: ConsensusMode
    ) -> [ConsensusEntry] {
        guard !ligands.isEmpty, !methods.isEmpty else { return [] }

        // Compute per-method ranks, means and stddevs
        var rankByMethod: [String: [String: Int]] = [:]
        var meanByMethod: [String: Double] = [:]
        var stdByMethod: [String: Double] = [:]

        for m in methods {
            let present = ligands.compactMap { lig -> (String, Double)? in
                guard let v = lig.scores[m], v.isFinite else { return nil }
                return (lig.id, Double(v))
            }.sorted { $0.1 < $1.1 }
            guard !present.isEmpty else { continue }

            var ranks: [String: Int] = [:]
            for (idx, item) in present.enumerated() {
                ranks[item.0] = idx + 1
            }
            rankByMethod[m] = ranks

            let mean = present.reduce(0.0) { $0 + $1.1 } / Double(present.count)
            let variance = present.reduce(0.0) { $0 + pow($1.1 - mean, 2) } / Double(max(present.count, 1))
            meanByMethod[m] = mean
            stdByMethod[m] = max(sqrt(variance), 1e-6)
        }

        let rrfK = 60.0
        var entries: [(id: String, name: String, scores: [String: Float], ranks: [String: Int], combined: Double)] = []
        for lig in ligands {
            var mRanks: [String: Int] = [:]
            var values: [Double] = []
            for m in methods {
                guard let v = lig.scores[m], v.isFinite, let r = rankByMethod[m]?[lig.id] else { continue }
                mRanks[m] = r
                switch mode {
                case .rankByRank:
                    values.append(Double(r))
                case .zScore:
                    let z = (Double(v) - (meanByMethod[m] ?? 0)) / (stdByMethod[m] ?? 1)
                    values.append(z)
                case .rrf:
                    values.append(1.0 / (rrfK + Double(r)))
                }
            }
            guard !values.isEmpty else { continue }
            let combined: Double = switch mode {
            case .rankByRank, .zScore:
                values.reduce(0, +) / Double(values.count)
            case .rrf:
                values.reduce(0, +)
            }
            entries.append((lig.id, lig.name, lig.scores, mRanks, combined))
        }

        // For RRF higher is better; for Z-Score and Rank-by-Rank lower is better
        entries.sort { a, b in
            mode == .rrf ? (a.combined > b.combined) : (a.combined < b.combined)
        }

        return entries.enumerated().map { idx, e in
            ConsensusEntry(
                id: e.id,
                ligandName: e.name,
                methodScores: e.scores,
                methodRanks: e.ranks,
                consensusScore: e.combined,
                consensusRank: idx + 1
            )
        }
    }

    // MARK: - Efficiency, Apparent Affinity & Diversity Selection

    static func efficiencyMetrics(
        score: Float,
        heavyAtoms: Int,
        logP: Float?,
        formPopulation: Float? = nil
    ) -> HitEfficiencyMetrics {
        let ha = max(heavyAtoms, 1)
        let le = -score / Float(ha)
        let estPKd = -score / kcalPerPKd
        let lle = logP.map { estPKd - $0 }
        let lelp: Float? = if let lp = logP, le > 0.01 { lp / le } else { nil }

        let statePenalty: Float?
        let apparent: Float?
        if let pop = formPopulation, pop > 0 && pop <= 1.0 {
            let clampedPop = max(pop, 1e-4)
            let pen = -rtKcal * log(clampedPop)
            statePenalty = pen
            apparent = score + pen
        } else {
            statePenalty = nil
            apparent = nil
        }

        return HitEfficiencyMetrics(
            ligandEfficiency: le,
            lipophilicEfficiency: lle,
            lelp: lelp,
            apparentAffinity: apparent,
            statePenalty: statePenalty
        )
    }

    /// Select top-K chemically and interaction-diverse hits by capping how many hits may come from
    /// the same `(scaffoldKey, plifClusterID)` bucket.
    static func selectDiverseHits(
        candidates: [(id: String, name: String, score: Float, smiles: String, heavyAtoms: Int, logP: Float?, formPop: Float?, plifClusterID: Int?)],
        topK: Int = 20,
        maxPerBucket: Int = 1,
        useScaffold: Bool = true,
        usePLIF: Bool = true
    ) -> [DiverseHitSelection] {
        let ranked = candidates.sorted { $0.score < $1.score }
        var bucketCounts: [String: Int] = [:]
        var chosen: [DiverseHitSelection] = []

        for (idx, c) in ranked.enumerated() {
            if chosen.count >= topK { break }
            let scaf = useScaffold ? murckoScaffoldKey(for: c.smiles) : "any"
            let plifPart = usePLIF ? (c.plifClusterID.map { "P\($0)" } ?? "P-") : "any"
            let bucket = "\(scaf)|\(plifPart)"
            let count = bucketCounts[bucket, default: 0]
            guard count < max(1, maxPerBucket) else { continue }
            bucketCounts[bucket] = count + 1
            chosen.append(DiverseHitSelection(
                id: c.id,
                ligandName: c.name,
                score: c.score,
                scaffoldKey: scaf,
                plifClusterID: c.plifClusterID,
                efficiency: efficiencyMetrics(score: c.score, heavyAtoms: c.heavyAtoms, logP: c.logP, formPopulation: c.formPop),
                originalRank: idx + 1
            ))
        }
        return chosen
    }

    /// Extract a canonical Murcko scaffold signature via `cchem` (rings + linkers + exocyclic =X).
    static func murckoScaffoldKey(for smiles: String) -> String {
        let trimmed = smiles.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "unknown" }
        let scaffold = QSAREngine.murckoScaffold(trimmed)
        if !scaffold.isEmpty {
            return scaffold
        }
        // Distinguish valid acyclic molecules from unparseable inputs
        if QSAREngine.canonicalizeSMILES(trimmed, sanitize: true) != nil {
            return "acyclic"
        }
        guard let graph = SMILESAtomGraph(trimmed) else { return trimmed }
        let ringAtoms = graph.atoms.indices.filter { graph.inRing[$0] }
        guard !ringAtoms.isEmpty else { return "acyclic" }
        let ringSignature = ringAtoms.map { graph.atoms[$0].symbol.lowercased() }.sorted().joined()
        return "R\(ringAtoms.count):\(ringSignature.prefix(24))"
    }

    // MARK: - Cross-Docking / Receptor Ensemble Matrix

    static func buildCrossDockingMatrix(
        scoresByTarget: [String: [String: Float]] // targetName -> [ligandName -> bestScore]
    ) -> [CrossDockingRow] {
        let allLigands = Set(scoresByTarget.values.flatMap(\.keys)).sorted()
        return allLigands.compactMap { lig -> CrossDockingRow? in
            var perTarget: [String: Float] = [:]
            for (target, map) in scoresByTarget {
                if let s = map[lig], s.isFinite { perTarget[target] = s }
            }
            let sorted = perTarget.sorted { $0.value < $1.value }
            guard let best = sorted.first else { return nil }
            let margin: Float = sorted.count >= 2 ? (sorted[1].value - best.value) : 0
            return CrossDockingRow(
                id: lig,
                ligandName: lig,
                scoresByTarget: perTarget,
                bestTarget: best.key,
                bestScore: best.value,
                selectivityMargin: margin
            )
        }.sorted { $0.bestScore < $1.bestScore }
    }
}
