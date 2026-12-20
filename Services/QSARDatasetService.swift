// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - Service Errors

enum QSARDatasetServiceError: LocalizedError {
    case invalidURL
    case httpError(Int, String)
    case emptyResults(String)
    case parseError(String)

    var errorDescription: String? {
        switch self {
        case .invalidURL:
            "Invalid request URL."
        case .httpError(let code, let host):
            "HTTP \(code) from \(host)."
        case .emptyResults(let msg):
            msg
        case .parseError(let msg):
            "Parse error: \(msg)"
        }
    }
}

// MARK: - Dedicated URLSession

private let qsarSession: URLSession = {
    let config = URLSessionConfiguration.default
    config.timeoutIntervalForRequest = 25
    config.timeoutIntervalForResource = 300
    config.httpAdditionalHeaders = [
        "User-Agent": "Druse/1.0 (https://github.com/vitruves/Druse; QSAR Studio)",
        "Accept": "application/json, text/csv, */*"
    ]
    return URLSession(configuration: config)
}()

// MARK: - Dataset Fetcher Actor (ChEMBL, Wikipedia, MoleculeNet, CSV/SDF)

actor QSARDatasetService {
    static let shared = QSARDatasetService()
    private let session = qsarSession

    // MARK: - Cache Directory

    private static var cacheDirectory: URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let dir = base.appendingPathComponent("Druse/qsar", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    // MARK: - Curated Presets

    static let chemblPresets: [ChEMBLTargetHit] = [
        ChEMBLTargetHit(id: "CHEMBL203",  prefName: "Epidermal growth factor receptor erbB1 (EGFR)", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "P00533"),
        ChEMBLTargetHit(id: "CHEMBL4822", prefName: "Beta-secretase 1 (BACE1)", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "P56817"),
        ChEMBLTargetHit(id: "CHEMBL204",  prefName: "Thrombin (F2)", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "P00734"),
        ChEMBLTargetHit(id: "CHEMBL209",  prefName: "Trypsin I (PRSS1)", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "P07477"),
        ChEMBLTargetHit(id: "CHEMBL230",  prefName: "Cyclooxygenase-2 (COX-2)", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "P35354"),
        ChEMBLTargetHit(id: "CHEMBL240",  prefName: "hERG potassium channel (KCNH2)", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "Q12809"),
        ChEMBLTargetHit(id: "CHEMBL2971", prefName: "Tyrosine-protein kinase JAK2", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "O60674"),
        ChEMBLTargetHit(id: "CHEMBL301",  prefName: "Cyclin-dependent kinase 2 (CDK2)", organism: "Homo sapiens", targetType: "SINGLE PROTEIN", uniprotAccession: "P24941")
    ]

    static let wikipediaPresets: [WikipediaSourceHit] = [
        WikipediaSourceHit(id: "Category:Benzodiazepines", title: "Category:Benzodiazepines", kind: .category, summary: "CNS benzodiazepine drugs with Chembox/Drugbox entries"),
        WikipediaSourceHit(id: "Category:Beta blockers", title: "Category:Beta blockers", kind: .category, summary: "Adrenergic beta-receptor antagonists"),
        WikipediaSourceHit(id: "Category:Nonsteroidal anti-inflammatory drugs", title: "Category:Nonsteroidal anti-inflammatory drugs", kind: .category, summary: "NSAID analgesics & COX inhibitors"),
        WikipediaSourceHit(id: "Category:Selective serotonin reuptake inhibitors", title: "Category:Selective serotonin reuptake inhibitors", kind: .category, summary: "SSRI antidepressants"),
        WikipediaSourceHit(id: "Category:Statins", title: "Category:Statins", kind: .category, summary: "HMG-CoA reductase inhibitors"),
        WikipediaSourceHit(id: "Category:Protein kinase inhibitors", title: "Category:Protein kinase inhibitors", kind: .category, summary: "Small-molecule kinase inhibitors"),
        WikipediaSourceHit(id: "Category:Opioids", title: "Category:Opioids", kind: .category, summary: "Opioid receptor agonists & antagonists"),
        WikipediaSourceHit(id: "Category:Local anesthetics", title: "Category:Local anesthetics", kind: .category, summary: "Sodium-channel local anesthetics"),
        WikipediaSourceHit(id: "Category:Barbiturates", title: "Category:Barbiturates", kind: .category, summary: "Barbituric acid derivatives"),
        WikipediaSourceHit(id: "Category:Proton-pump inhibitors", title: "Category:Proton-pump inhibitors", kind: .category, summary: "Gastric H+/K+-ATPase inhibitors"),
        WikipediaSourceHit(id: "Category:Alkanols", title: "Category:Alkanols", kind: .category, summary: "Saturated aliphatic alcohols (Chembox MP, BP, LogP)"),
        WikipediaSourceHit(id: "Category:Phenols", title: "Category:Phenols", kind: .category, summary: "Phenolic compounds (Chembox MP, BP, pKa, LogP)"),
        WikipediaSourceHit(id: "Category:Carboxylic acids", title: "Category:Carboxylic acids", kind: .category, summary: "Organic carboxylic acids (Chembox pKa, MP, BP)"),
        WikipediaSourceHit(id: "Category:Benzoic acids", title: "Category:Benzoic acids", kind: .category, summary: "Substituted benzoic acids (Chembox MP, pKa)")
    ]

    // ========================================================================
    // MARK: - ChEMBL REST API
    // ========================================================================

    func searchChEMBLTargets(query: String) async throws -> [ChEMBLTargetHit] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return Self.chemblPresets }

        // Direct ChEMBL target ID lookup (e.g. "CHEMBL203")
        if trimmed.uppercased().hasPrefix("CHEMBL"), trimmed.count >= 7 {
            let cleanID = trimmed.uppercased()
            guard let url = URL(string: "https://www.ebi.ac.uk/chembl/api/data/target/\(cleanID).json") else {
                throw QSARDatasetServiceError.invalidURL
            }
            let (data, response) = try await session.data(from: url)
            if let http = response as? HTTPURLResponse, http.statusCode == 200,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let hit = Self.parseChEMBLTarget(obj) {
                return [hit]
            }
        }

        var comps = URLComponents(string: "https://www.ebi.ac.uk/chembl/api/data/target/search.json")!
        comps.queryItems = [
            URLQueryItem(name: "q", value: trimmed),
            URLQueryItem(name: "limit", value: "25")
        ]
        guard let url = comps.url else { throw QSARDatasetServiceError.invalidURL }

        let (data, response) = try await session.data(from: url)
        guard let http = response as? HTTPURLResponse else {
            throw QSARDatasetServiceError.httpError(0, "ChEMBL")
        }
        guard http.statusCode == 200 else {
            throw QSARDatasetServiceError.httpError(http.statusCode, "ChEMBL")
        }

        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let targets = root["targets"] as? [[String: Any]] else {
            throw QSARDatasetServiceError.parseError("Unexpected ChEMBL target response.")
        }

        return targets.compactMap(Self.parseChEMBLTarget)
    }

    private static func parseChEMBLTarget(_ obj: [String: Any]) -> ChEMBLTargetHit? {
        guard let id = obj["target_chembl_id"] as? String,
              let name = obj["pref_name"] as? String else { return nil }
        let organism = (obj["organism"] as? String) ?? "Unknown"
        let ttype = (obj["target_type"] as? String) ?? "TARGET"
        var uniprot: String?
        if let components = obj["target_components"] as? [[String: Any]],
           let first = components.first {
            uniprot = first["accession"] as? String
        }
        return ChEMBLTargetHit(
            id: id,
            prefName: name,
            organism: organism,
            targetType: ttype,
            uniprotAccession: uniprot
        )
    }

    func fetchChEMBLDataset(
        target: ChEMBLTargetHit,
        metric: ChEMBLActivityMetric,
        maxRecords: Int = 1500,
        progress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> QSARDataset {
        let targetID = target.id.uppercased()
        let typesParam = metric.apiTypes.joined(separator: ",")
        let pageSize = 500
        var offset = 0
        var totalEstimate = maxRecords

        struct Accum {
            var name: String
            var rawSMILES: String
            var chemblMolID: String
            var values: [Double]
            var types: Set<String>
        }

        var byCanonical: [String: Accum] = [:]
        var fetchedRows = 0

        await MainActor.run {
            ActivityLog.shared.info("[QSAR] Fetching ChEMBL bioactivities for \(targetID) (\(metric.rawValue))…", category: .network)
        }

        while fetchedRows < maxRecords {
            try Task.checkCancellation()
            let limit = min(pageSize, maxRecords - fetchedRows)
            var comps = URLComponents(string: "https://www.ebi.ac.uk/chembl/api/data/activity.json")!
            comps.queryItems = [
                URLQueryItem(name: "target_chembl_id", value: targetID),
                URLQueryItem(name: "standard_type__in", value: typesParam),
                URLQueryItem(name: "pchembl_value__isnull", value: "false"),
                URLQueryItem(name: "standard_relation", value: "="),
                URLQueryItem(name: "limit", value: String(limit)),
                URLQueryItem(name: "offset", value: String(offset))
            ]
            guard let url = comps.url else { throw QSARDatasetServiceError.invalidURL }

            let (data, response) = try await session.data(from: url)
            guard let http = response as? HTTPURLResponse else {
                throw QSARDatasetServiceError.httpError(0, "ChEMBL")
            }
            guard http.statusCode == 200 else {
                throw QSARDatasetServiceError.httpError(http.statusCode, "ChEMBL")
            }

            guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let activities = root["activities"] as? [[String: Any]] else {
                throw QSARDatasetServiceError.parseError("Malformed ChEMBL activity payload.")
            }

            if let meta = root["page_meta"] as? [String: Any],
               let total = meta["total_count"] as? Int {
                totalEstimate = min(total, maxRecords)
            }

            for act in activities {
                guard let smi = act["canonical_smiles"] as? String, !smi.isEmpty else { continue }
                let pVal: Double?
                if let str = act["pchembl_value"] as? String {
                    pVal = Double(str)
                } else if let num = act["pchembl_value"] as? Double {
                    pVal = num
                } else {
                    pVal = nil
                }
                guard let val = pVal, val.isFinite else { continue }

                let molID = (act["molecule_chembl_id"] as? String) ?? ""
                let prefName = (act["molecule_pref_name"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? molID
                let stdType = (act["standard_type"] as? String) ?? ""

                let canonical = QSAREngine.canonicalizeSMILES(smi, sanitize: true) ?? smi
                if var existing = byCanonical[canonical] {
                    existing.values.append(val)
                    if !stdType.isEmpty { existing.types.insert(stdType) }
                    byCanonical[canonical] = existing
                } else {
                    byCanonical[canonical] = Accum(
                        name: prefName.isEmpty ? "CMPD_\(byCanonical.count + 1)" : prefName,
                        rawSMILES: smi,
                        chemblMolID: molID,
                        values: [val],
                        types: stdType.isEmpty ? [] : [stdType]
                    )
                }
            }

            fetchedRows += activities.count
            offset += activities.count
            progress?(fetchedRows, max(totalEstimate, fetchedRows))

            let hasNext = (root["page_meta"] as? [String: Any])?["next"] is String
            if activities.isEmpty || !hasNext { break }
        }

        guard !byCanonical.isEmpty else {
            throw QSARDatasetServiceError.emptyResults("No bioactivities with pChEMBL values found for \(targetID) (\(metric.rawValue)).")
        }

        let compounds: [QSARCompound] = byCanonical.map { canonical, acc in
            let meanVal = acc.values.reduce(0, +) / Double(acc.values.count)
            let scaf = QSAREngine.murckoScaffold(canonical)
            let extra = acc.values.count > 1
                ? "\(acc.types.sorted().joined(separator: "/")) (n=\(acc.values.count) mean)"
                : acc.types.sorted().joined(separator: "/")
            return QSARCompound(
                name: acc.name,
                smiles: acc.rawSMILES,
                canonicalSMILES: canonical,
                scaffoldSMILES: scaf,
                targetValue: meanVal,
                sourceID: acc.chemblMolID,
                extraInfo: extra
            )
        }.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }

        await MainActor.run {
            ActivityLog.shared.success("[QSAR] Loaded \(compounds.count) unique compounds from ChEMBL \(targetID)", category: .network)
        }

        return QSARDataset(
            name: "\(target.prefName) (\(targetID))",
            source: .chembl,
            targetName: "pChEMBL (\(metric.rawValue))",
            targetUnits: "pChEMBL",
            isBinary: false,
            compounds: compounds
        )
    }

    // ========================================================================
    // MARK: - Wikipedia (MediaWiki API — Categories, Lists & Chembox/Drugbox)
    // ========================================================================

    func searchWikipediaSources(query: String) async throws -> [WikipediaSourceHit] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return Self.wikipediaPresets }

        // Search categories (ns=14) and list articles (ns=0) in parallel
        async let catHits = queryMediaWikiSearch(query: trimmed, namespace: 14, kind: .category, limit: 12)
        async let listHits = queryMediaWikiSearch(query: "List of \(trimmed)", namespace: 0, kind: .listPage, limit: 10)

        let combined = (try await catHits) + (try await listHits)
        return combined.isEmpty ? Self.wikipediaPresets : combined
    }

    private func queryMediaWikiSearch(
        query: String,
        namespace: Int,
        kind: WikipediaSourceHit.Kind,
        limit: Int
    ) async throws -> [WikipediaSourceHit] {
        var comps = URLComponents(string: "https://en.wikipedia.org/w/api.php")!
        comps.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "list", value: "search"),
            URLQueryItem(name: "srsearch", value: query),
            URLQueryItem(name: "srnamespace", value: String(namespace)),
            URLQueryItem(name: "srlimit", value: String(limit)),
            URLQueryItem(name: "format", value: "json")
        ]
        guard let url = comps.url else { throw QSARDatasetServiceError.invalidURL }
        let (data, response) = try await session.data(from: url)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw QSARDatasetServiceError.httpError((response as? HTTPURLResponse)?.statusCode ?? 0, "Wikipedia")
        }
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let queryObj = root["query"] as? [String: Any],
              let results = queryObj["search"] as? [[String: Any]] else {
            return []
        }

        return results.compactMap { item in
            guard let title = item["title"] as? String else { return nil }
            let rawSnippet = (item["snippet"] as? String) ?? ""
            let cleanSnippet = rawSnippet.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
            return WikipediaSourceHit(id: title, title: title, kind: kind, summary: cleanSnippet)
        }
    }

    func fetchWikipediaDataset(
        source: WikipediaSourceHit,
        property: WikipediaProperty,
        maxPages: Int = 180,
        progress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> QSARDataset {
        await MainActor.run {
            ActivityLog.shared.info("[QSAR] Fetching Wikipedia pages from '\(source.title)'…", category: .network)
        }

        let titles = try await fetchWikipediaMemberTitles(source: source, limit: maxPages)
        guard !titles.isEmpty else {
            throw QSARDatasetServiceError.emptyResults("No articles found in '\(source.title)'.")
        }

        var compounds: [QSARCompound] = []
        var seenCanonical = Set<String>()
        let batchSize = 20
        var processed = 0

        for start in stride(from: 0, to: titles.count, by: batchSize) {
            try Task.checkCancellation()
            let end = min(start + batchSize, titles.count)
            let batch = Array(titles[start..<end])

            let wikitexts = try await fetchWikipediaWikitextBatch(titles: batch)
            for (title, text) in wikitexts {
                guard let parsed = Self.extractChemboxDrugbox(title: title, wikitext: text, property: property) else {
                    continue
                }
                let canonical = QSAREngine.canonicalizeSMILES(parsed.smiles, sanitize: true) ?? parsed.smiles
                guard seenCanonical.insert(canonical).inserted else { continue }
                let scaf = QSAREngine.murckoScaffold(canonical)
                compounds.append(QSARCompound(
                    name: title,
                    smiles: parsed.smiles,
                    canonicalSMILES: canonical,
                    scaffoldSMILES: scaf,
                    targetValue: parsed.value,
                    sourceID: "enwiki:\(title)",
                    extraInfo: parsed.rawSnippet
                ))
            }

            processed = end
            progress?(processed, titles.count)
        }

        guard !compounds.isEmpty else {
            throw QSARDatasetServiceError.emptyResults(
                "Scanned \(titles.count) Wikipedia articles from '\(source.title)', but none contained both a SMILES and \(property.rawValue) in their Chembox/Drugbox."
            )
        }

        compounds.sort { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        let extractedCount = compounds.count
        await MainActor.run {
            ActivityLog.shared.success("[QSAR] Extracted \(extractedCount) compounds with \(property.rawValue) from Wikipedia '\(source.title)'", category: .network)
        }

        let shortTitle = source.title.replacingOccurrences(of: "Category:", with: "")
        return QSARDataset(
            name: "Wikipedia: \(shortTitle)",
            source: .wikipedia,
            targetName: property.rawValue,
            targetUnits: property.units,
            isBinary: false,
            compounds: compounds
        )
    }

    private func fetchWikipediaMemberTitles(source: WikipediaSourceHit, limit: Int) async throws -> [String] {
        var titles: [String] = []
        var seen = Set<String>()

        switch source.kind {
        case .category:
            var cmcontinue: String?
            while titles.count < limit {
                var comps = URLComponents(string: "https://en.wikipedia.org/w/api.php")!
                var items = [
                    URLQueryItem(name: "action", value: "query"),
                    URLQueryItem(name: "list", value: "categorymembers"),
                    URLQueryItem(name: "cmtitle", value: source.title),
                    URLQueryItem(name: "cmnamespace", value: "0"),
                    URLQueryItem(name: "cmlimit", value: String(min(100, limit - titles.count))),
                    URLQueryItem(name: "format", value: "json")
                ]
                if let cmcontinue { items.append(URLQueryItem(name: "cmcontinue", value: cmcontinue)) }
                comps.queryItems = items
                guard let url = comps.url else { break }

                let (data, response) = try await session.data(from: url)
                guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                    throw QSARDatasetServiceError.httpError((response as? HTTPURLResponse)?.statusCode ?? 0, "Wikipedia")
                }
                guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let query = root["query"] as? [String: Any],
                      let members = query["categorymembers"] as? [[String: Any]] else { break }

                for m in members {
                    if let t = m["title"] as? String, !t.hasPrefix("List of "), seen.insert(t).inserted {
                        titles.append(t)
                    }
                }
                if let cont = root["continue"] as? [String: Any], let next = cont["cmcontinue"] as? String {
                    cmcontinue = next
                } else {
                    break
                }
            }

        case .listPage:
            var plcontinue: String?
            while titles.count < limit {
                var comps = URLComponents(string: "https://en.wikipedia.org/w/api.php")!
                var items = [
                    URLQueryItem(name: "action", value: "query"),
                    URLQueryItem(name: "titles", value: source.title),
                    URLQueryItem(name: "prop", value: "links"),
                    URLQueryItem(name: "plnamespace", value: "0"),
                    URLQueryItem(name: "pllimit", value: String(min(100, limit - titles.count))),
                    URLQueryItem(name: "redirects", value: "1"),
                    URLQueryItem(name: "format", value: "json")
                ]
                if let plcontinue { items.append(URLQueryItem(name: "plcontinue", value: plcontinue)) }
                comps.queryItems = items
                guard let url = comps.url else { break }

                let (data, response) = try await session.data(from: url)
                guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                    throw QSARDatasetServiceError.httpError((response as? HTTPURLResponse)?.statusCode ?? 0, "Wikipedia")
                }
                guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let query = root["query"] as? [String: Any],
                      let pages = query["pages"] as? [String: Any] else { break }

                for (_, pageAny) in pages {
                    if let page = pageAny as? [String: Any],
                       let links = page["links"] as? [[String: Any]] {
                        for l in links {
                            if let t = l["title"] as? String, !t.hasPrefix("List of "), seen.insert(t).inserted {
                                titles.append(t)
                                if titles.count >= limit { break }
                            }
                        }
                    }
                }
                if let cont = root["continue"] as? [String: Any], let next = cont["plcontinue"] as? String {
                    plcontinue = next
                } else {
                    break
                }
            }
        }
        return titles
    }

    private func fetchWikipediaWikitextBatch(titles: [String]) async throws -> [(String, String)] {
        var comps = URLComponents(string: "https://en.wikipedia.org/w/api.php")!
        comps.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "titles", value: titles.joined(separator: "|")),
            URLQueryItem(name: "prop", value: "revisions"),
            URLQueryItem(name: "rvprop", value: "content"),
            URLQueryItem(name: "rvslots", value: "main"),
            URLQueryItem(name: "redirects", value: "1"),
            URLQueryItem(name: "format", value: "json")
        ]
        guard let url = comps.url else { return [] }
        let (data, response) = try await session.data(from: url)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return [] }
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let query = root["query"] as? [String: Any],
              let pages = query["pages"] as? [String: Any] else { return [] }

        var out: [(String, String)] = []
        for (_, pageAny) in pages {
            guard let page = pageAny as? [String: Any],
                  let title = page["title"] as? String,
                  let revs = page["revisions"] as? [[String: Any]],
                  let firstRev = revs.first,
                  let slots = firstRev["slots"] as? [String: Any],
                  let main = slots["main"] as? [String: Any],
                  let text = main["*"] as? String else { continue }
            out.append((title, text))
        }
        return out
    }

    /// Parse key-value fields from Wikipedia `{{Chembox}}` / `{{Infobox drug}}` wikitext.
    static func extractChemboxDrugbox(
        title: String,
        wikitext: String,
        property: WikipediaProperty
    ) -> (smiles: String, value: Double, rawSnippet: String)? {
        let fields = parseInfoboxFields(wikitext)
        guard !fields.isEmpty else { return nil }

        // Extract SMILES (Chembox uses SMILES / SMILES1; Infobox drug uses SMILES / SMILES1 / smiles)
        let smilesKeys = ["smiles", "smiles1", "canonical_smiles"]
        var rawSMILES: String?
        for k in smilesKeys {
            if let v = fields[k], !v.isEmpty {
                rawSMILES = cleanWikipediaSMILES(v)
                if let s = rawSMILES, !s.isEmpty { break }
            }
        }
        guard let smiles = rawSMILES, !smiles.isEmpty else { return nil }

        // Extract requested numeric property
        let targetKeys: [String]
        switch property {
        case .meltingPoint:
            targetKeys = ["meltingptc", "meltingptcl", "meltingpt", "melting_point", "melting_high", "meltingptk", "meltingptf"]
        case .boilingPoint:
            targetKeys = ["boilingptc", "boilingptcl", "boilingpt", "boiling_point", "boilingptk", "boilingptf"]
        case .logP:            targetKeys = ["logp", "xlogp3", "clogp"]
        case .pKa:             targetKeys = ["pka", "pka1", "pkb"]
        case .bioavailability: targetKeys = ["bioavailability"]
        case .halfLife:        targetKeys = ["elimination_half-life", "half-life", "half_life"]
        case .proteinBinding:  targetKeys = ["protein_bound", "protein_binding"]
        case .molecularWeight: targetKeys = ["molarmass", "molecular_weight", "molar_mass"]
        }

        for key in targetKeys {
            guard let raw = fields[key], !raw.isEmpty else { continue }
            if let val = parseWikipediaNumeric(raw: raw, fieldKey: key, property: property) {
                let snippet = raw.replacingOccurrences(of: "\n", with: " ").prefix(48)
                return (smiles, val, String(snippet))
            }
        }
        return nil
    }

    private static func parseInfoboxFields(_ wikitext: String) -> [String: String] {
        // Quick guard: only inspect pages containing Chembox or Infobox drug
        let lower = wikitext.lowercased()
        guard lower.contains("chembox") || lower.contains("infobox drug") || lower.contains("drugbox") else {
            return [:]
        }

        // Remove HTML comments and <ref>...</ref> blocks so they don't pollute field values
        var cleaned = wikitext
        cleaned = cleaned.replacingOccurrences(of: "<!--.*?-->", with: "", options: .regularExpression)
        cleaned = cleaned.replacingOccurrences(of: "<ref[^>]*>.*?</ref>", with: "", options: [.regularExpression, .caseInsensitive])
        cleaned = cleaned.replacingOccurrences(of: "<ref[^/]*/>", with: "", options: [.regularExpression, .caseInsensitive])

        var fields: [String: String] = [:]
        // Parse line-oriented `| key = value` lines inside the infobox header (first ~12 KB is sufficient)
        let prefix = cleaned.prefix(24_000)
        for line in prefix.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard trimmed.hasPrefix("|") else { continue }
            let body = trimmed.dropFirst()
            guard let eqIdx = body.firstIndex(of: "=") else { continue }
            let key = body[..<eqIdx]
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
                .replacingOccurrences(of: " ", with: "_")
            let val = body[body.index(after: eqIdx)...].trimmingCharacters(in: .whitespacesAndNewlines)
            if !key.isEmpty && !val.isEmpty && fields[key] == nil {
                fields[key] = val
            }
        }
        return fields
    }

    private static func cleanWikipediaSMILES(_ raw: String) -> String {
        var s = raw
        // Strip {{nowrap|...}} or {{plainlist|...}} wrappers
        s = s.replacingOccurrences(of: "\\{\\{[^|{}]+\\|", with: "", options: .regularExpression)
        s = s.replacingOccurrences(of: "\\}\\}", with: "", options: .regularExpression)
        s = s.replacingOccurrences(of: "<[^>]+>", with: " ", options: .regularExpression)
        // Take first whitespace-delimited token that looks like SMILES
        let tokens = s.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }
        guard let first = tokens.first else { return "" }
        return first.trimmingCharacters(in: CharacterSet(charactersIn: ",;\"'"))
    }

    private static func parseWikipediaNumeric(raw: String, fieldKey: String, property: WikipediaProperty) -> Double? {
        var text = raw
            .replacingOccurrences(of: "−", with: "-") // Unicode minus
            .replacingOccurrences(of: "–", with: "-") // en-dash
            .replacingOccurrences(of: "—", with: "-") // em-dash
            .replacingOccurrences(of: "&nbsp;", with: " ")
            .replacingOccurrences(of: ",", with: "")

        // Handle {{val|123.4|...}} and {{convert|123|C|F}}
        if let regex = try? NSRegularExpression(pattern: #"\{\{(?:val|convert)\|([+-]?\d+(?:\.\d+)?)"#, options: .caseInsensitive),
           let match = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
           let r = Range(match.range(at: 1), in: text),
           let num = Double(text[r]) {
            return normalizeUnits(num, rawLower: text.lowercased(), fieldKey: fieldKey, property: property)
        }

        // Remove wiki markup brackets and templates
        text = text.replacingOccurrences(of: "\\{\\{[^}]*\\}\\}", with: " ", options: .regularExpression)
        text = text.replacingOccurrences(of: "\\[\\[[^\\]|]*\\|([^\\]]+)\\]\\]", with: "$1", options: .regularExpression)
        text = text.replacingOccurrences(of: "[\\[\\]]", with: "", options: .regularExpression)

        // Check for a range like "120 - 125" or "40-60"
        if let rangeRegex = try? NSRegularExpression(pattern: #"([+-]?\d+(?:\.\d+)?)\s*(?:-|to)\s*([+-]?\d+(?:\.\d+)?)"#, options: .caseInsensitive),
           let m = rangeRegex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
           let r1 = Range(m.range(at: 1), in: text),
           let r2 = Range(m.range(at: 2), in: text),
           let a = Double(text[r1]), let b = Double(text[r2]) {
            let mid = 0.5 * (a + b)
            return normalizeUnits(mid, rawLower: text.lowercased(), fieldKey: fieldKey, property: property)
        }

        // Single number
        if let numRegex = try? NSRegularExpression(pattern: #"([+-]?\d+(?:\.\d+)?)"#),
           let m = numRegex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
           let r = Range(m.range(at: 1), in: text),
           let num = Double(text[r]) {
            return normalizeUnits(num, rawLower: text.lowercased(), fieldKey: fieldKey, property: property)
        }

        return nil
    }

    private static func normalizeUnits(
        _ value: Double,
        rawLower: String,
        fieldKey: String,
        property: WikipediaProperty
    ) -> Double? {
        guard value.isFinite else { return nil }
        switch property {
        case .meltingPoint, .boilingPoint:
            if fieldKey.hasSuffix("k") || rawLower.contains(" k ") || rawLower.hasSuffix(" k") {
                return value - 273.15
            }
            if fieldKey.hasSuffix("f") || rawLower.contains("°f") {
                return (value - 32.0) * 5.0 / 9.0
            }
            guard value >= -273.15 && value <= 4000.0 else { return nil }
            return value
        case .halfLife:
            if rawLower.contains("day") { return value * 24.0 }
            if rawLower.contains("min") { return value / 60.0 }
            guard value > 0 && value < 5000 else { return nil }
            return value
        case .bioavailability, .proteinBinding:
            guard value >= 0 && value <= 100 else { return nil }
            return value
        case .logP:
            guard value >= -15 && value <= 20 else { return nil }
            return value
        case .pKa:
            guard value >= -15 && value <= 50 else { return nil }
            return value
        case .molecularWeight:
            guard value > 1 && value < 50_000 else { return nil }
            return value
        }
    }

    // ========================================================================
    // MARK: - MoleculeNet Standard Benchmarks
    // ========================================================================

    func fetchMoleculeNetBenchmark(
        _ benchmark: MoleculeNetBenchmark,
        progress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> QSARDataset {
        let cacheURL = Self.cacheDirectory.appendingPathComponent("moleculenet_\(benchmark.rawValue).csv")
        let csvString: String

        if let cached = try? String(contentsOf: cacheURL, encoding: .utf8), !cached.isEmpty {
            csvString = cached
            await MainActor.run {
                ActivityLog.shared.debug("[QSAR] Cache hit for MoleculeNet \(benchmark.title)", category: .network)
            }
        } else {
            await MainActor.run {
                ActivityLog.shared.info("[QSAR] Downloading MoleculeNet \(benchmark.title)…", category: .network)
            }
            var fetched: String?
            var lastError: Error?
            for url in benchmark.downloadURLs {
                do {
                    let (data, response) = try await session.data(from: url)
                    if let http = response as? HTTPURLResponse, http.statusCode == 200,
                       let text = String(data: data, encoding: .utf8), !text.isEmpty {
                        fetched = text
                        try? data.write(to: cacheURL, options: .atomic)
                        break
                    }
                } catch {
                    lastError = error
                }
            }
            guard let text = fetched else {
                throw lastError ?? QSARDatasetServiceError.httpError(0, "MoleculeNet")
            }
            csvString = text
        }

        let cols = benchmark.csvColumns
        let compounds = try Self.parseCSVCompounds(
            csvText: csvString,
            smilesColumn: cols.smiles,
            targetColumn: cols.target,
            nameColumn: cols.name,
            progress: progress
        )

        guard !compounds.isEmpty else {
            throw QSARDatasetServiceError.emptyResults("No valid compounds parsed from MoleculeNet \(benchmark.title).")
        }

        await MainActor.run {
            ActivityLog.shared.success("[QSAR] Loaded MoleculeNet \(benchmark.title) (\(compounds.count) compounds)", category: .network)
        }

        return QSARDataset(
            name: benchmark.title,
            source: .moleculeNet,
            targetName: benchmark.targetName,
            targetUnits: benchmark.units,
            isBinary: benchmark.isBinary,
            compounds: compounds
        )
    }

    // ========================================================================
    // MARK: - Massive Local Database Importer (SDF / SMI / TSV / CSV)
    // ========================================================================

    enum FileFormat: String, CaseIterable, Identifiable, Sendable {
        case csv = "CSV"
        case tsv = "TSV"
        case smi = "SMI"
        case sdf = "SDF"

        var id: String { rawValue }

        static func detect(from url: URL) -> FileFormat {
            switch url.pathExtension.lowercased() {
            case "sdf", "sd", "mol":          .sdf
            case "smi", "smiles", "ism", "can": .smi
            case "tsv", "tab":                .tsv
            default:                          .csv
            }
        }

        var datasetSource: QSARDatasetSource {
            switch self {
            case .csv: .csv
            case .tsv: .tsv
            case .smi: .smi
            case .sdf: .sdf
            }
        }
    }

    enum DelimiterOption: String, CaseIterable, Identifiable, Sendable {
        case auto = "Auto"
        case comma = "Comma (,)"
        case tab = "Tab (\\t)"
        case semicolon = "Semicolon (;)"
        case whitespace = "Whitespace"

        var id: String { rawValue }
    }

    static let sdfMolBlockColumn = "<MolBlock Structure>"
    static let sdfTitleColumn = "<Record Title>"

    struct FileImportPreview: Sendable {
        let format: FileFormat
        let fileSizeBytes: Int64
        let detectedDelimiterLabel: String
        let hasHeader: Bool
        let headers: [String]
        let numericColumns: Set<String>
        let sampleRows: [[String]]
        let estimatedRowCount: Int
        let guessedSMILESColumn: String?
        let guessedTargetColumn: String?
        let guessedNameColumn: String?
    }

    struct FileImportOptions: Sendable {
        var format: FileFormat
        var delimiter: DelimiterOption = .auto
        var hasHeader: Bool = true
        var smilesColumn: String
        var targetColumn: String
        var nameColumn: String?
        var maxCompounds: Int = 0        // 0 = all rows
        var deduplicateCanonical: Bool = true
        var computeScaffolds: Bool = true
    }

    /// Inspect only the leading chunk (256 KB) of a potentially multi-gigabyte SDF/SMI/TSV/CSV file.
    static func inspectDatabaseFile(
        url: URL,
        delimiterOverride: DelimiterOption = .auto,
        hasHeaderOverride: Bool? = nil
    ) throws -> FileImportPreview {
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let fileSize = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        let format = FileFormat.detect(from: url)

        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let sampleData = try handle.read(upToCount: 256 * 1024) ?? Data()
        let sampleText = String(decoding: sampleData, as: UTF8.self)

        if format == .sdf {
            return try inspectSDFSample(sampleText: sampleText, fileSize: fileSize)
        } else {
            return try inspectDelimitedSample(
                sampleText: sampleText,
                format: format,
                fileSize: fileSize,
                delimiterOverride: delimiterOverride,
                hasHeaderOverride: hasHeaderOverride
            )
        }
    }

    private static func inspectSDFSample(sampleText: String, fileSize: Int64) throws -> FileImportPreview {
        let rawRecords = sampleText.components(separatedBy: "$$$$")
        // Drop trailing partial record if the chunk ended mid-record
        let completeRecords: [String] = {
            if rawRecords.count > 1 { return Array(rawRecords.dropLast().prefix(25)) }
            return rawRecords.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        }()
        guard !completeRecords.isEmpty else {
            throw QSARDatasetServiceError.parseError("No valid SDF records found in the first 256 KB.")
        }

        var tagOrder: [String] = []
        var seenTags = Set<String>()
        var parsed: [(title: String, props: [String: String])] = []

        for rec in completeRecords {
            let trimmed = rec.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let info = parseSDFRecordMetadata(rec)
            parsed.append((title: info.title, props: info.props))
            for key in info.orderedKeys where seenTags.insert(key).inserted {
                tagOrder.append(key)
            }
        }

        let headers = [sdfMolBlockColumn, sdfTitleColumn] + tagOrder
        var sampleRows: [[String]] = []
        for item in parsed.prefix(8) {
            var row = ["[2D/3D MolBlock]", item.title]
            for tag in tagOrder {
                row.append(item.props[tag] ?? "")
            }
            sampleRows.append(row)
        }

        var numericCols = Set<String>()
        for (colIdx, colName) in headers.enumerated() where colIdx >= 2 {
            let nums = sampleRows.compactMap { row -> Double? in
                guard colIdx < row.count else { return nil }
                return Double(row[colIdx].trimmingCharacters(in: .whitespacesAndNewlines))
            }
            if nums.count >= max(1, sampleRows.count / 2) {
                numericCols.insert(colName)
            }
        }

        let explicitSMITag = tagOrder.first {
            let l = $0.lowercased()
            return l == "smiles" || l == "canonical_smiles" || l.contains("smiles")
        }
        let guessedTarget = tagOrder.first { numericCols.contains($0) && !isLikelyIDTag($0) }
            ?? tagOrder.first { numericCols.contains($0) }
        let guessedName = tagOrder.first { isLikelyIDTag($0) } ?? sdfTitleColumn

        let bytesInComplete = completeRecords.reduce(0) { $0 + $1.utf8.count + 5 }
        let avgRecBytes = max(1, bytesInComplete / max(1, completeRecords.count))
        let estRows = max(parsed.count, Int(fileSize / Int64(avgRecBytes)))

        return FileImportPreview(
            format: .sdf,
            fileSizeBytes: fileSize,
            detectedDelimiterLabel: "SDF ($$$$)",
            hasHeader: true,
            headers: headers,
            numericColumns: numericCols,
            sampleRows: sampleRows,
            estimatedRowCount: estRows,
            guessedSMILESColumn: explicitSMITag ?? sdfMolBlockColumn,
            guessedTargetColumn: guessedTarget,
            guessedNameColumn: guessedName
        )
    }

    private static func isLikelyIDTag(_ name: String) -> Bool {
        let l = name.lowercased()
        return l == "id" || l == "name" || l == "cid" || l == "mol_id" ||
               l == "compound_id" || l == "chembl_id" || l.contains("name") || l.contains("id")
    }

    private static func parseSDFRecordMetadata(_ record: String) -> (title: String, props: [String: String], orderedKeys: [String]) {
        let lines = record.split(separator: "\n", omittingEmptySubsequences: false)
        var title = ""
        for line in lines {
            let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if !t.isEmpty { title = t; break }
        }

        var props: [String: String] = [:]
        var orderedKeys: [String] = []
        var i = 0
        while i < lines.count {
            let line = lines[i]
            if line.hasPrefix(">") {
                if let open = line.firstIndex(of: "<"),
                   let close = line[line.index(after: open)...].firstIndex(of: ">") {
                    let key = String(line[line.index(after: open)..<close]).trimmingCharacters(in: .whitespaces)
                    var valLines: [String] = []
                    i += 1
                    while i < lines.count {
                        let vLine = lines[i].trimmingCharacters(in: .whitespacesAndNewlines)
                        if vLine.isEmpty { break }
                        valLines.append(vLine)
                        i += 1
                    }
                    if !key.isEmpty {
                        if props[key] == nil { orderedKeys.append(key) }
                        props[key] = valLines.joined(separator: " ")
                    }
                    continue
                }
            }
            i += 1
        }
        return (title, props, orderedKeys)
    }

    private static func inspectDelimitedSample(
        sampleText: String,
        format: FileFormat,
        fileSize: Int64,
        delimiterOverride: DelimiterOption,
        hasHeaderOverride: Bool?
    ) throws -> FileImportPreview {
        let (delimMode, delimLabel) = resolveDelimiter(sampleText: sampleText, format: format, override: delimiterOverride)
        let rows = parseDelimitedRows(sampleText, mode: delimMode, maxRows: 14)
        guard !rows.isEmpty else {
            throw QSARDatasetServiceError.parseError("File appears empty.")
        }

        let firstRow = rows[0]
        let detectedHasHeader: Bool
        if let explicit = hasHeaderOverride {
            detectedHasHeader = explicit
        } else if format == .smi {
            // Headerless .smi usually starts with a SMILES token (e.g. "CCO", "c1ccccc1") and numeric columns
            let c0 = firstRow.first?.trimmingCharacters(in: .whitespaces).lowercased() ?? ""
            let looksLikeHeaderWord = c0 == "smiles" || c0 == "canonical_smiles" || c0 == "mol" || c0 == "structure" || c0 == "smi"
            let hasNumericInFirstRow = firstRow.dropFirst().contains { Double($0.trimmingCharacters(in: .whitespaces)) != nil }
            detectedHasHeader = looksLikeHeaderWord || !hasNumericInFirstRow
        } else {
            detectedHasHeader = true
        }

        let maxCols = rows.map(\.count).max() ?? firstRow.count
        let headers: [String]
        let dataRows: [[String]]
        if detectedHasHeader {
            var h = firstRow.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            while h.count < maxCols { h.append("Column \(h.count + 1)") }
            headers = h
            dataRows = Array(rows.dropFirst().prefix(8))
        } else {
            headers = (0..<maxCols).map { idx in
                if idx == 0 { return "Column 1 (SMILES)" }
                if idx == 1 { return "Column 2" }
                return "Column \(idx + 1)"
            }
            dataRows = Array(rows.prefix(8))
        }

        var numericCols = Set<String>()
        for (idx, col) in headers.enumerated() {
            let nums = dataRows.compactMap { r -> Double? in
                guard idx < r.count else { return nil }
                return Double(r[idx].trimmingCharacters(in: .whitespacesAndNewlines))
            }
            if nums.count >= max(1, dataRows.count / 2) {
                numericCols.insert(col)
            }
        }

        let guessedSMI = headers.first {
            let l = $0.lowercased()
            return l == "smiles" || l == "canonical_smiles" || l == "mol" || l.contains("smiles")
        } ?? (format == .smi ? headers.first : nil)

        let guessedName = headers.first { col in
            col != guessedSMI && isLikelyIDTag(col)
        } ?? (format == .smi && headers.count >= 2 && !numericCols.contains(headers[1]) ? headers[1] : nil)

        let guessedTarget = headers.first { col in
            col != guessedSMI && col != guessedName && numericCols.contains(col)
        } ?? headers.first { col in
            col != guessedSMI && numericCols.contains(col)
        }

        // Estimate total row count from byte size of sample lines
        let sampleLines = sampleText.split(separator: "\n", omittingEmptySubsequences: true)
        let avgLineBytes = max(4, sampleText.utf8.count / max(1, sampleLines.count))
        let estRows = max(dataRows.count, Int(fileSize / Int64(avgLineBytes)) - (detectedHasHeader ? 1 : 0))

        return FileImportPreview(
            format: format,
            fileSizeBytes: fileSize,
            detectedDelimiterLabel: delimLabel,
            hasHeader: detectedHasHeader,
            headers: headers,
            numericColumns: numericCols,
            sampleRows: dataRows,
            estimatedRowCount: estRows,
            guessedSMILESColumn: guessedSMI,
            guessedTargetColumn: guessedTarget,
            guessedNameColumn: guessedName
        )
    }

    private enum DelimiterMode: Sendable {
        case char(Character)
        case whitespace
    }

    private static func resolveDelimiter(
        sampleText: String,
        format: FileFormat,
        override: DelimiterOption
    ) -> (DelimiterMode, String) {
        switch override {
        case .comma:      return (.char(","), "Comma (,)")
        case .tab:        return (.char("\t"), "Tab (\\t)")
        case .semicolon:  return (.char(";"), "Semicolon (;)")
        case .whitespace: return (.whitespace, "Whitespace")
        case .auto:
            let firstLine = sampleText.prefix(2048).split(separator: "\n", maxSplits: 1).first ?? ""
            let tabCount = firstLine.filter { $0 == "\t" }.count
            let commaCount = firstLine.filter { $0 == "," }.count
            let semiCount = firstLine.filter { $0 == ";" }.count
            if format == .tsv || (tabCount > 0 && tabCount >= commaCount && tabCount >= semiCount) {
                return (.char("\t"), "Tab (\\t)")
            }
            if format == .smi && commaCount == 0 && semiCount == 0 {
                return (.whitespace, "Whitespace")
            }
            if semiCount > commaCount { return (.char(";"), "Semicolon (;)") }
            if commaCount > 0 { return (.char(","), "Comma (,)") }
            return (.whitespace, "Whitespace")
        }
    }

    private static func parseDelimitedRows(_ text: String, mode: DelimiterMode, maxRows: Int = Int.max) -> [[String]] {
        switch mode {
        case .char(let delim):
            return parseRFC4180CSV(text, forcedDelimiter: delim, maxRows: maxRows)
        case .whitespace:
            var rows: [[String]] = []
            for rawLine in text.split(separator: "\n", omittingEmptySubsequences: true) {
                let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
                if line.isEmpty { continue }
                let parts = line.split(whereSeparator: { $0 == "\t" || $0 == " " }).map(String.init)
                if !parts.isEmpty {
                    rows.append(parts)
                    if rows.count >= maxRows { break }
                }
            }
            if !rows.isEmpty, !rows[0].isEmpty, rows[0][0].hasPrefix("\u{FEFF}") {
                rows[0][0].removeFirst()
            }
            return rows
        }
    }

    /// Streaming loader supporting massive SDF, SMI, TSV, and CSV files with parallel canonicalization.
    static func loadDatabaseFile(
        url: URL,
        options: FileImportOptions,
        progress: (@Sendable (Int64, Int64, Int) -> Void)? = nil
    ) throws -> QSARDataset {
        if options.format == .sdf {
            return try loadSDFStreaming(url: url, options: options, progress: progress)
        } else {
            return try loadDelimitedStreaming(url: url, options: options, progress: progress)
        }
    }

    /// Backwards-compatible CSV loader used by DruseScript `qsar load`.
    static func loadCSV(
        url: URL,
        smilesColumn: String,
        targetColumn: String,
        nameColumn: String?,
        maxCompounds: Int = 0
    ) throws -> QSARDataset {
        let format = FileFormat.detect(from: url)
        let preview = try inspectDatabaseFile(url: url)
        let resolvedSMI: String
        if format == .sdf {
            resolvedSMI = smilesColumn.isEmpty ? (preview.guessedSMILESColumn ?? sdfMolBlockColumn) : smilesColumn
        } else {
            resolvedSMI = smilesColumn
        }
        let opts = FileImportOptions(
            format: format,
            delimiter: .auto,
            hasHeader: preview.hasHeader,
            smilesColumn: resolvedSMI,
            targetColumn: targetColumn,
            nameColumn: nameColumn,
            maxCompounds: maxCompounds,
            deduplicateCanonical: true,
            computeScaffolds: true
        )
        return try loadDatabaseFile(url: url, options: opts)
    }

    private static func loadSDFStreaming(
        url: URL,
        options: FileImportOptions,
        progress: (@Sendable (Int64, Int64, Int) -> Void)?
    ) throws -> QSARDataset {
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let totalBytes = max(1, (attrs[.size] as? NSNumber)?.int64Value ?? 1)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        let chunkSize = 2 * 1024 * 1024 // 2 MB streaming chunks
        var leftover = ""
        var bytesRead: Int64 = 0
        var recordCounter = 0

        struct RawSDFItem: Sendable {
            let name: String
            let molBlock: String?
            let explicitSMILES: String?
            let target: Double
            let sourceID: String
        }

        var pendingBatch: [RawSDFItem] = []
        pendingBatch.reserveCapacity(512)
        var compounds: [QSARCompound] = []
        var seenCanonical = Set<String>()
        let maxLimit = options.maxCompounds > 0 ? options.maxCompounds : Int.max
        let useMolBlock = options.smilesColumn == sdfMolBlockColumn

        func flushBatch() throws {
            guard !pendingBatch.isEmpty else { return }
            try Task.checkCancellation()
            let batch = pendingBatch
            pendingBatch.removeAll(keepingCapacity: true)

            let computeScaf = options.computeScaffolds
            let slots = ParallelSlotBuffer<QSARCompound>(count: batch.count)

            DispatchQueue.concurrentPerform(iterations: batch.count) { i in
                let item = batch[i]
                let rawSMI: String?
                if let explicit = item.explicitSMILES, !explicit.isEmpty {
                    rawSMI = explicit
                } else if let mb = item.molBlock {
                    rawSMI = RDKitBridge.smilesFromMolBlock(mb)
                } else {
                    rawSMI = nil
                }
                guard let smi = rawSMI, !smi.isEmpty else { return }
                let canon = QSAREngine.canonicalizeSMILES(smi, sanitize: true) ?? smi
                let scaf = computeScaf ? QSAREngine.murckoScaffold(canon) : ""
                slots[i] = QSARCompound(
                    name: item.name,
                    smiles: smi,
                    canonicalSMILES: canon,
                    scaffoldSMILES: scaf,
                    targetValue: item.target,
                    sourceID: item.sourceID
                )
            }

            for i in 0..<batch.count {
                guard compounds.count < maxLimit, let comp = slots[i] else { continue }
                if options.deduplicateCanonical {
                    guard seenCanonical.insert(comp.canonicalSMILES).inserted else { continue }
                }
                compounds.append(comp)
            }
        }

        func processRecord(_ rec: String) throws {
            guard compounds.count + pendingBatch.count < maxLimit else { return }
            recordCounter += 1
            let meta = parseSDFRecordMetadata(rec)
            guard let rawTarget = meta.props[options.targetColumn]?.trimmingCharacters(in: .whitespacesAndNewlines),
                  let yVal = Double(rawTarget), yVal.isFinite else { return }

            let name: String
            if let nCol = options.nameColumn, !nCol.isEmpty {
                if nCol == sdfTitleColumn {
                    name = meta.title.isEmpty ? "Mol_\(recordCounter)" : meta.title
                } else {
                    let v = meta.props[nCol]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    name = v.isEmpty ? (meta.title.isEmpty ? "Mol_\(recordCounter)" : meta.title) : v
                }
            } else {
                name = meta.title.isEmpty ? "Mol_\(recordCounter)" : meta.title
            }

            if useMolBlock {
                // Cut right after M  END for compact RDKit molblock input
                let molBlock: String
                if let endRange = rec.range(of: "M  END") {
                    molBlock = String(rec[..<endRange.upperBound]) + "\n"
                } else {
                    molBlock = rec
                }
                pendingBatch.append(RawSDFItem(
                    name: name, molBlock: molBlock, explicitSMILES: nil,
                    target: yVal, sourceID: "sdf_\(recordCounter)"
                ))
            } else {
                let smi = meta.props[options.smilesColumn]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                guard !smi.isEmpty else { return }
                pendingBatch.append(RawSDFItem(
                    name: name, molBlock: nil, explicitSMILES: smi,
                    target: yVal, sourceID: "sdf_\(recordCounter)"
                ))
            }

            if pendingBatch.count >= 512 {
                try flushBatch()
                progress?(bytesRead, totalBytes, compounds.count)
            }
        }

        /// Decode a raw UTF-8 chunk safely without splitting multi-byte sequences at chunk boundaries.
        func decodeUTF8Chunk(_ chunk: Data, carryover: inout Data) -> String {
            var combined: Data
            if carryover.isEmpty {
                combined = chunk
            } else {
                combined = carryover
                combined.append(chunk)
                carryover.removeAll(keepingCapacity: true)
            }
            guard !combined.isEmpty else { return "" }
            // Check up to the last 3 bytes for an incomplete trailing UTF-8 lead byte.
            var validEnd = combined.count
            let scanStart = max(0, combined.count - 3)
            for idx in stride(from: combined.count - 1, through: scanStart, by: -1) {
                let b = combined[idx]
                if (b & 0x80) == 0 { break } // ASCII ends cleanly
                if (b & 0xC0) == 0xC0 {      // Lead byte found
                    let expectedLen: Int
                    if (b & 0xE0) == 0xC0 { expectedLen = 2 }
                    else if (b & 0xF0) == 0xE0 { expectedLen = 3 }
                    else if (b & 0xF8) == 0xF0 { expectedLen = 4 }
                    else { break }
                    if combined.count - idx < expectedLen {
                        carryover = Data(combined[idx..<combined.count])
                        validEnd = idx
                    }
                    break
                }
            }
            if validEnd == 0 { return "" }
            return String(decoding: combined[0..<validEnd], as: UTF8.self)
        }

        var utf8Carryover = Data()
        while compounds.count < maxLimit {
            try Task.checkCancellation()
            guard let chunk = try handle.read(upToCount: chunkSize), !chunk.isEmpty else { break }
            bytesRead += Int64(chunk.count)
            leftover.append(decodeUTF8Chunk(chunk, carryover: &utf8Carryover))

            var start = leftover.startIndex
            while let delimRange = leftover[start...].range(of: "$$$$") {
                let rec = String(leftover[start..<delimRange.lowerBound])
                start = delimRange.upperBound
                if !rec.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    try processRecord(rec)
                }
                if compounds.count >= maxLimit { break }
            }
            if start != leftover.startIndex {
                leftover.removeSubrange(..<start)
            }
            progress?(bytesRead, totalBytes, compounds.count)
        }
        if !utf8Carryover.isEmpty {
            leftover.append(String(decoding: utf8Carryover, as: UTF8.self))
        }

        if compounds.count < maxLimit && !leftover.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            try processRecord(leftover)
        }
        try flushBatch()
        progress?(totalBytes, totalBytes, compounds.count)

        guard !compounds.isEmpty else {
            throw QSARDatasetServiceError.emptyResults("No valid SDF records with numeric '\(options.targetColumn)' found in \(url.lastPathComponent).")
        }

        let uniqueTargets = Set(compounds.map(\.targetValue))
        let isBinary = uniqueTargets.count == 2 && uniqueTargets.isSubset(of: [0.0, 1.0])
        return QSARDataset(
            name: url.deletingPathExtension().lastPathComponent,
            source: .sdf,
            targetName: options.targetColumn,
            targetUnits: "",
            isBinary: isBinary,
            compounds: compounds
        )
    }

    private static func loadDelimitedStreaming(
        url: URL,
        options: FileImportOptions,
        progress: (@Sendable (Int64, Int64, Int) -> Void)?
    ) throws -> QSARDataset {
        let preview = try inspectDatabaseFile(
            url: url,
            delimiterOverride: options.delimiter,
            hasHeaderOverride: options.hasHeader
        )
        let headers = preview.headers
        func findCol(_ name: String) -> Int? {
            if let exact = headers.firstIndex(of: name) { return exact }
            let lower = name.lowercased()
            return headers.firstIndex { $0.trimmingCharacters(in: .whitespaces).lowercased() == lower }
        }
        guard let smiIdx = findCol(options.smilesColumn) else {
            throw QSARDatasetServiceError.parseError("SMILES column '\(options.smilesColumn)' not found.")
        }
        guard let yIdx = findCol(options.targetColumn) else {
            throw QSARDatasetServiceError.parseError("Target column '\(options.targetColumn)' not found.")
        }
        let nameIdx = options.nameColumn.flatMap { $0.isEmpty ? nil : findCol($0) }

        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let totalBytes = max(1, (attrs[.size] as? NSNumber)?.int64Value ?? 1)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        let firstData = try handle.read(upToCount: 4096) ?? Data()
        let firstSample = String(decoding: firstData, as: UTF8.self)
        let (delimMode, _) = resolveDelimiter(sampleText: firstSample, format: options.format, override: options.delimiter)
        try handle.seek(toOffset: 0)

        struct RawRowItem: Sendable {
            let name: String
            let smiles: String
            let target: Double
            let sourceID: String
        }

        let chunkSize = 2 * 1024 * 1024
        var leftover = ""
        var bytesRead: Int64 = 0
        var lineIndex = 0
        var pendingBatch: [RawRowItem] = []
        pendingBatch.reserveCapacity(1024)
        var compounds: [QSARCompound] = []
        var seenCanonical = Set<String>()
        let maxLimit = options.maxCompounds > 0 ? options.maxCompounds : Int.max

        func flushBatch() throws {
            guard !pendingBatch.isEmpty else { return }
            try Task.checkCancellation()
            let batch = pendingBatch
            pendingBatch.removeAll(keepingCapacity: true)

            let computeScaf = options.computeScaffolds
            let slots = ParallelSlotBuffer<QSARCompound>(count: batch.count)

            DispatchQueue.concurrentPerform(iterations: batch.count) { i in
                let item = batch[i]
                let canon = QSAREngine.canonicalizeSMILES(item.smiles, sanitize: true) ?? item.smiles
                let scaf = computeScaf ? QSAREngine.murckoScaffold(canon) : ""
                slots[i] = QSARCompound(
                    name: item.name,
                    smiles: item.smiles,
                    canonicalSMILES: canon,
                    scaffoldSMILES: scaf,
                    targetValue: item.target,
                    sourceID: item.sourceID
                )
            }

            for i in 0..<batch.count {
                guard compounds.count < maxLimit, let comp = slots[i] else { continue }
                if options.deduplicateCanonical {
                    guard seenCanonical.insert(comp.canonicalSMILES).inserted else { continue }
                }
                compounds.append(comp)
            }
        }

        func processLine(_ rawLine: String) throws {
            var line = rawLine
            if line.hasSuffix("\r") { line.removeLast() }
            if lineIndex == 0 && line.hasPrefix("\u{FEFF}") { line.removeFirst() }
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }

            let currentLineNum = lineIndex
            lineIndex += 1
            if options.hasHeader && currentLineNum == 0 { return }
            guard compounds.count + pendingBatch.count < maxLimit else { return }

            let fields: [String]
            switch delimMode {
            case .whitespace:
                fields = trimmed.split(whereSeparator: { $0 == "\t" || $0 == " " }).map(String.init)
            case .char(let sep):
                fields = parseSingleDelimitedLine(line, delimiter: sep)
            }

            guard smiIdx < fields.count, yIdx < fields.count else { return }
            let smi = fields[smiIdx].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !smi.isEmpty else { return }
            let yStr = fields[yIdx].trimmingCharacters(in: .whitespacesAndNewlines)
            guard let yVal = Double(yStr), yVal.isFinite else { return }

            let name: String
            if let nIdx = nameIdx, nIdx < fields.count {
                let raw = fields[nIdx].trimmingCharacters(in: .whitespacesAndNewlines)
                name = raw.isEmpty ? "Mol_\(currentLineNum)" : raw
            } else {
                name = "Mol_\(currentLineNum)"
            }

            pendingBatch.append(RawRowItem(
                name: name, smiles: smi, target: yVal, sourceID: "row_\(currentLineNum)"
            ))

            if pendingBatch.count >= 1024 {
                try flushBatch()
                progress?(bytesRead, totalBytes, compounds.count)
            }
        }

        var utf8Carryover = Data()
        while compounds.count < maxLimit {
            try Task.checkCancellation()
            guard let chunk = try handle.read(upToCount: chunkSize), !chunk.isEmpty else { break }
            bytesRead += Int64(chunk.count)
            var combined: Data
            if utf8Carryover.isEmpty {
                combined = chunk
            } else {
                combined = utf8Carryover
                combined.append(chunk)
                utf8Carryover.removeAll(keepingCapacity: true)
            }
            var validEnd = combined.count
            let scanStart = max(0, combined.count - 3)
            for idx in stride(from: combined.count - 1, through: scanStart, by: -1) {
                let b = combined[idx]
                if (b & 0x80) == 0 { break }
                if (b & 0xC0) == 0xC0 {
                    let expectedLen = (b & 0xE0) == 0xC0 ? 2 : ((b & 0xF0) == 0xE0 ? 3 : ((b & 0xF8) == 0xF0 ? 4 : 0))
                    if expectedLen > 0 && combined.count - idx < expectedLen {
                        utf8Carryover = Data(combined[idx..<combined.count])
                        validEnd = idx
                    }
                    break
                }
            }
            if validEnd > 0 {
                leftover.append(String(decoding: combined[0..<validEnd], as: UTF8.self).replacingOccurrences(of: "\r\n", with: "\n"))
            }

            // Respect RFC-4180 quoted multiline fields while scanning for record-ending newlines.
            var start = leftover.startIndex
            var cursor = start
            var inQuotes = false
            while cursor < leftover.endIndex {
                let ch = leftover[cursor]
                if ch == "\"" {
                    inQuotes.toggle()
                } else if ch == "\n" && !inQuotes {
                    let line = String(leftover[start..<cursor])
                    start = leftover.index(after: cursor)
                    try processLine(line)
                    if compounds.count >= maxLimit { break }
                }
                cursor = leftover.index(after: cursor)
            }
            if start != leftover.startIndex {
                leftover.removeSubrange(..<start)
            }
            progress?(bytesRead, totalBytes, compounds.count)
        }
        if !utf8Carryover.isEmpty {
            leftover.append(String(decoding: utf8Carryover, as: UTF8.self))
        }

        if compounds.count < maxLimit && !leftover.isEmpty {
            try processLine(leftover)
        }
        try flushBatch()
        progress?(totalBytes, totalBytes, compounds.count)

        guard !compounds.isEmpty else {
            throw QSARDatasetServiceError.emptyResults("No rows with valid SMILES and numeric '\(options.targetColumn)' found in \(url.lastPathComponent).")
        }

        let uniqueTargets = Set(compounds.map(\.targetValue))
        let isBinary = uniqueTargets.count == 2 && uniqueTargets.isSubset(of: [0.0, 1.0])
        return QSARDataset(
            name: url.deletingPathExtension().lastPathComponent,
            source: options.format.datasetSource,
            targetName: options.targetColumn,
            targetUnits: "",
            isBinary: isBinary,
            compounds: compounds
        )
    }

    private static func parseSingleDelimitedLine(_ line: String, delimiter: Character) -> [String] {
        // Fast path when no quotes appear
        if !line.contains("\"") {
            return line.split(separator: delimiter, omittingEmptySubsequences: false).map(String.init)
        }
        var fields: [String] = []
        var field = ""
        var inQuotes = false
        var it = line.makeIterator()
        var pending: Character?
        func nextCh() -> Character? {
            if let c = pending { pending = nil; return c }
            return it.next()
        }
        while let ch = nextCh() {
            if inQuotes {
                if ch == "\"" {
                    if let peek = it.next() {
                        if peek == "\"" { field.append("\"") }
                        else { inQuotes = false; pending = peek }
                    } else {
                        inQuotes = false
                    }
                } else {
                    field.append(ch)
                }
            } else {
                if ch == "\"" && field.isEmpty { inQuotes = true }
                else if ch == delimiter { fields.append(field); field = "" }
                else { field.append(ch) }
            }
        }
        fields.append(field)
        return fields
    }

    static func parseCSVCompounds(
        csvText: String,
        smilesColumn: String,
        targetColumn: String,
        nameColumn: String?,
        progress: (@Sendable (Int, Int) -> Void)? = nil
    ) throws -> [QSARCompound] {
        let rows = parseRFC4180CSV(csvText)
        guard let header = rows.first else {
            throw QSARDatasetServiceError.parseError("Empty CSV file.")
        }

        func findCol(_ name: String) -> Int? {
            if let exact = header.firstIndex(of: name) { return exact }
            let lower = name.lowercased()
            return header.firstIndex { $0.trimmingCharacters(in: .whitespaces).lowercased() == lower }
        }

        guard let smiIdx = findCol(smilesColumn) else {
            throw QSARDatasetServiceError.parseError("SMILES column '\(smilesColumn)' not found.")
        }
        guard let yIdx = findCol(targetColumn) else {
            throw QSARDatasetServiceError.parseError("Target column '\(targetColumn)' not found.")
        }
        let nameIdx = nameColumn.flatMap { findCol($0) }

        var compounds: [QSARCompound] = []
        var seen = Set<String>()
        let total = max(1, rows.count - 1)
        compounds.reserveCapacity(total)

        for (i, row) in rows.dropFirst().enumerated() {
            if i % 64 == 0 { try Task.checkCancellation() }
            if i % 100 == 0 { progress?(i, total) }
            guard smiIdx < row.count, yIdx < row.count else { continue }
            let smi = row[smiIdx].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !smi.isEmpty else { continue }
            let yStr = row[yIdx].trimmingCharacters(in: .whitespacesAndNewlines)
            guard let yVal = Double(yStr), yVal.isFinite else { continue }

            let name: String
            if let nIdx = nameIdx, nIdx < row.count {
                let raw = row[nIdx].trimmingCharacters(in: .whitespacesAndNewlines)
                name = raw.isEmpty ? "Mol_\(i + 1)" : raw
            } else {
                name = "Mol_\(i + 1)"
            }

            let canonical = QSAREngine.canonicalizeSMILES(smi, sanitize: true) ?? smi
            guard seen.insert(canonical).inserted else { continue }
            let scaf = QSAREngine.murckoScaffold(canonical)

            compounds.append(QSARCompound(
                name: name,
                smiles: smi,
                canonicalSMILES: canonical,
                scaffoldSMILES: scaf,
                targetValue: yVal,
                sourceID: "row_\(i + 1)"
            ))
        }
        progress?(total, total)
        return compounds
    }

    /// Full RFC-4180 CSV parser (handles quoted fields containing commas, quotes, CRLF, or newlines).
    static func parseRFC4180CSV(_ text: String, forcedDelimiter: Character? = nil, maxRows: Int = Int.max) -> [[String]] {
        let normalized = text.replacingOccurrences(of: "\r\n", with: "\n")
        var rows: [[String]] = []
        var currentRow: [String] = []
        var field = ""
        var inQuotes = false
        var iterator = normalized.makeIterator()
        var pendingChar: Character?

        func nextChar() -> Character? {
            if let c = pendingChar { pendingChar = nil; return c }
            return iterator.next()
        }

        let delimiter: Character = forcedDelimiter ?? {
            let firstLine = normalized.prefix(16384).split(separator: "\n", maxSplits: 1).first ?? ""
            let commaCount = firstLine.filter { $0 == "," }.count
            let semiCount = firstLine.filter { $0 == ";" }.count
            let tabCount = firstLine.filter { $0 == "\t" }.count
            if tabCount > commaCount && tabCount > semiCount { return "\t" }
            if semiCount > commaCount { return ";" }
            return ","
        }()

        while let ch = nextChar() {
            if inQuotes {
                if ch == "\"" {
                    if let peek = iterator.next() {
                        if peek == "\"" {
                            field.append("\"")
                        } else {
                            inQuotes = false
                            pendingChar = peek
                        }
                    } else {
                        inQuotes = false
                    }
                } else {
                    field.append(ch)
                }
            } else {
                if ch == "\"" && field.isEmpty {
                    inQuotes = true
                } else if ch == delimiter {
                    currentRow.append(field)
                    field = ""
                } else if ch == "\r" {
                    continue
                } else if ch == "\n" {
                    currentRow.append(field)
                    field = ""
                    if !(currentRow.count == 1 && currentRow[0].isEmpty) {
                        rows.append(currentRow)
                        if rows.count >= maxRows { return rows }
                    }
                    currentRow = []
                } else {
                    field.append(ch)
                }
            }
        }

        if !field.isEmpty || !currentRow.isEmpty {
            currentRow.append(field)
            if !(currentRow.count == 1 && currentRow[0].isEmpty) {
                rows.append(currentRow)
            }
        }
        // Strip UTF-8 BOM from first header cell if present
        if !rows.isEmpty, !rows[0].isEmpty, rows[0][0].hasPrefix("\u{FEFF}") {
            rows[0][0].removeFirst()
        }
        return rows
    }
}

/// Disjoint-index parallel buffer safe to populate from `DispatchQueue.concurrentPerform`.
private final class ParallelSlotBuffer<Element>: @unchecked Sendable {
    private let buffer: UnsafeMutableBufferPointer<Element?>

    init(count: Int) {
        let ptr = UnsafeMutablePointer<Element?>.allocate(capacity: count)
        ptr.initialize(repeating: nil, count: count)
        self.buffer = UnsafeMutableBufferPointer(start: ptr, count: count)
    }

    deinit {
        buffer.baseAddress?.deinitialize(count: buffer.count)
        buffer.baseAddress?.deallocate()
    }

    subscript(index: Int) -> Element? {
        get { buffer[index] }
        set { buffer[index] = newValue }
    }
}
