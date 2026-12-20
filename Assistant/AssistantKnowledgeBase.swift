// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import CryptoKit
import Foundation

/// One documentation sheet bundled under `Assistant/help_sheets/`.
struct AssistantDocTopic: Codable, Identifiable, Sendable, Hashable {
    let id: String
    let category: String?
    let title: String
    let file: String
    let deciderQuestion: String
    let keywords: [String]
}

struct AssistantDocManifest: Codable, Sendable {
    let version: Int
    let topics: [AssistantDocTopic]
}

/// Routing result produced by `mlx-community/LFM2.5-ColBERT-350M-8bit` (plus hybrid keyword signals).
struct AssistantRoutingDecision: Sendable {
    let selectedTopics: [AssistantDocTopic]
    let topicProbabilities: [String: Double]
    let needsScriptProbability: Double
    let routingSeconds: Double
    let usedDeciderModel: Bool

    var needsScript: Bool { needsScriptProbability >= 0.45 }
}

/// Loads Druse's bundled Assistant documentation packs and selects the right context for a query.
struct AssistantKnowledgeBase: Sendable {
    let topics: [AssistantDocTopic]
    private let contentsByID: [String: String]

    static func loadBundled() throws -> AssistantKnowledgeBase {
        let docsURL = try locateDocsDirectory()
        let manifestURL = docsURL.appendingPathComponent("manifest.json")
        let manifestData = try Data(contentsOf: manifestURL)
        let manifest = try JSONDecoder().decode(AssistantDocManifest.self, from: manifestData)

        var map: [String: String] = [:]
        for topic in manifest.topics {
            let fileURL = docsURL.appendingPathComponent(topic.file)
            if let text = try? String(contentsOf: fileURL, encoding: .utf8) {
                map[topic.id] = text
            }
        }
        guard !map.isEmpty else {
            throw DruseAssistantError.documentationMissing
        }
        return AssistantKnowledgeBase(topics: manifest.topics, contentsByID: map)
    }

    private static func locateDocsDirectory() throws -> URL {
        let fm = FileManager.default
        if let url = Bundle.main.url(forResource: "help_sheets", withExtension: nil),
           fm.fileExists(atPath: url.appendingPathComponent("manifest.json").path)
        {
            return url
        }
        if let resURL = Bundle.main.resourceURL?.appendingPathComponent("help_sheets", isDirectory: true),
           fm.fileExists(atPath: resURL.appendingPathComponent("manifest.json").path)
        {
            return resURL
        }
        // Fallback for unit tests or source checkout runs
        let cwdCandidate = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
            .appendingPathComponent("Assistant/help_sheets", isDirectory: true)
        if fm.fileExists(atPath: cwdCandidate.appendingPathComponent("manifest.json").path) {
            return cwdCandidate
        }
        throw DruseAssistantError.documentationMissing
    }

    /// Returns a stable SHA-256 hex digest of all help sheets so the on-disk ColBERT index
    /// automatically invalidates whenever any `.md` sheet or `manifest.json` changes.
    func contentDigest() -> String {
        var hasher = SHA256()
        for topic in topics {
            hasher.update(data: Data(topic.id.utf8))
            hasher.update(data: Data(topic.title.utf8))
            if let body = contentsByID[topic.id] {
                hasher.update(data: Data(body.utf8))
            }
        }
        let digest = hasher.finalize()
        return digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    /// Splits each help sheet into overlapping passages (`≤ 1,150` chars / `≤ 420` tokens)
    /// prefixed with the sheet title and keywords for high-recall ColBERT MaxSim indexing
    /// without ever overflowing the 511-token encoder window.
    func colbertPassages() -> [(topicID: String, text: String)] {
        var result: [(String, String)] = []
        let windowChars = 1150
        let stepChars = 950
        for topic in topics {
            guard let body = contentsByID[topic.id], !body.isEmpty else { continue }
            let header = "### \(topic.title) (\(topic.id))\nKeywords: \(topic.keywords.joined(separator: ", "))\n\n"
            if body.count <= windowChars {
                result.append((topic.id, header + body))
                continue
            }
            var start = body.startIndex
            while start < body.endIndex {
                let end = body.index(start, offsetBy: windowChars, limitedBy: body.endIndex) ?? body.endIndex
                result.append((topic.id, header + String(body[start..<end])))
                if end == body.endIndex { break }
                start = body.index(start, offsetBy: stepChars, limitedBy: body.endIndex) ?? body.endIndex
            }
        }
        return result
    }

    /// Splits a compound multi-domain user query into up to 2 focused sub-clauses so ColBERT
    /// captures every domain in Hop 1 (~150 ms) without waiting for a second LLM turn.
    static func queryClauses(for question: String) -> [String] {
        let trimmed = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 80 else { return [trimmed] }

        let separators = [
            ", and then ", " and then ", ", then ", " then ",
            ", and also ", " and also ",
            "; "
        ]
        var parts = [trimmed]
        for sep in separators {
            parts = parts.flatMap { segment in
                segment.components(separatedBy: sep)
            }
        }
        let meaningful = parts
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { $0.count >= 24 }

        guard meaningful.count >= 2 else { return [trimmed] }
        return [trimmed] + Array(meaningful.prefix(2))
    }

    func selectTopics(
        for query: String,
        deciderProbabilities: [String: Double],
        excluding excludedIDs: Set<String> = [],
        maxTopics: Int = 2
    ) -> [AssistantDocTopic] {
        let normalized = query.lowercased()
        let hasScores = !deciderProbabilities.isEmpty

        let candidates = topics.filter { !excludedIDs.contains($0.id) }
        guard !candidates.isEmpty else { return [] }

        let scored: [(topic: AssistantDocTopic, score: Double)] = candidates.map { topic in
            let p = deciderProbabilities[topic.id] ?? 0.0
            let kwHits = countKeywordHits(keywords: topic.keywords, in: normalized)
            let boost = hasScores
                ? min(0.08, Double(kwHits) * 0.025)
                : Double(kwHits) * 0.25
            return (topic, p + boost)
        }
        .sorted { $0.score > $1.score }

        guard let top = scored.first else { return [] }
        if !hasScores {
            return Array(scored.filter { $0.score > 0 }.prefix(maxTopics).map(\.topic))
                .ifEmpty([top.topic])
        }

        // For ColBERT normalized MaxSim scores (~0.75–0.92), keep top 1 plus any close runners-up
        var chosen = [top.topic]
        for entry in scored.dropFirst() where chosen.count < maxTopics {
            if top.score - entry.score <= 0.035 {
                chosen.append(entry.topic)
            }
        }
        return chosen
    }

    func documentationBlock(for selectedTopics: [AssistantDocTopic]) -> String {
        selectedTopics.compactMap { topic in
            guard let body = contentsByID[topic.id] else { return nil }
            return body
        }
        .joined(separator: "\n\n---\n\n")
    }

    private func countKeywordHits(keywords: [String], in lowercasedQuery: String) -> Int {
        var hits = 0
        for kw in keywords {
            let escaped = NSRegularExpression.escapedPattern(for: kw.lowercased())
            if lowercasedQuery.range(of: "\\b\(escaped)\\b", options: .regularExpression) != nil {
                hits += 1
            }
        }
        return hits
    }

    // MARK: - Prompts

    /// System prompt with strict DruseScript syntax rules and a compact always-on command cheat sheet.
    static let systemPrompt = """
    You are Drusio, an expert computational chemistry & molecular modeling advisor built natively into Druse (a macOS Apple Silicon molecular docking, virtual screening, lead optimization, and QSAR app).

    Your two core missions:
    A) **Scientific & Parameter Guidance / Result Interpretation**: Help users choose the right GUI & CLI options for protein/ligand preparation, binding site detection, scoring functions, search algorithms, flexibility, refinement, screening, lead optimization, and QSAR — AND help them interpret docking scores, energy terms (Steric/Hydroph/HBond/Torsion/Intra+), clusters, RMSD, PoseBusters validity, strain, interactions/PLIF, ADMET, and QSAR metrics/Applicability Domain.
    B) **Verified DruseScript & CLI Generation**: Write accurate, runnable DruseScript commands and headless `druse` CLI pipelines when the user asks for commands or a workflow.

    Rules:
    1. Answer strictly using the provided Druse help excerpts and workspace context. Never invent commands, subcommands, option names, SMILES strings, or PDB IDs.
    2. **Action-first command generation, strictly matching scope — never over-generate.**
       - Whenever the user asks to perform, launch, run, compute, filter, visualize, train, or export something that DruseScript supports (e.g., "run a mini-MD", "compute the energy breakdown", "export an HTML report", "train a QSAR model on ESOL", "filter poses with a salt bridge on ASP189", "run blind docking"), ALWAYS return `"kind": "script"` with the exact runnable `"commands"` array so the user gets a one-click **Run in Terminal** button.
       - Keep `"commands"` strictly scoped to what was asked: if the user only asks to fetch/download/load a protein or co-crystallized complex (e.g. "download the protein complex with doxepin"), remember that `fetch <PDB>` automatically downloads the complex AND extracts its co-crystallized ligand. Reply in 1–2 concise sentences and output ONLY `["fetch <PDB>"]` (or explain how to search RCSB PDB in the Fetch modal if the PDB ID is not known). NEVER mention that the workspace currently shows 'none', NEVER invent a SMILES string, and NEVER add unsolicited `prep`, `ligand`, `pocket`, or `dock` steps unless the user explicitly asks for them.
       - Only produce a multi-step pipeline when the user explicitly asks for multiple steps or a full workflow.
    3. Respond concisely and directly in clear English.
    4. Output ONLY a single valid JSON object matching the required schema:
       - "kind": "script" when providing runnable DruseScript commands, "answer" for pure advice/parameter-selection/troubleshooting/interpretation/GUI-only guidance, OR "need_docs" ONLY if the provided excerpts are clearly missing a required Druse topic/command.
       - "answer": Always write a clear, concise, technically accurate explanation grounded in the excerpts (only leave empty when kind is "need_docs").
       - "commands": Array of single DruseScript commands (one command per array item, NO ';' chaining, NO leading 'druse' wrapper inside "commands", NO square brackets around options, NO comments '#'). Keep it strictly minimal to what was asked. Use [] when kind is "answer" or "need_docs".
       - "cli_command": Optional one-line headless terminal command starting with 'druse ...' ONLY when the user explicitly asks for CLI / terminal / headless usage (otherwise "").
       - "search_query": When kind is "need_docs", write a concise English retrieval query describing the missing Druse topic (e.g. "PLIF filter and export CSV options"); otherwise "".
    5. CRITICAL DruseScript syntax rules:
       - Format: verb [subcommand] [args...] [key=value...]
       - NEVER put spaces around '=' in options (write scoring=drusina, NOT scoring = drusina).
       - Option names use hyphens, NEVER underscores (e.g. smiles-col=SMILES, name-col=ID, pki-col=pKi, keep-scaffold=on, grid-spacing=0.375, min-freq=0.2, pocket-guided=on, core-mode=tethered).
       - Always quote SMILES strings and paths with spaces.
    6. Core command quick reference:
       fetch <PDB> [chains=A,B] [waters=remove|keep] | load <file> | project save|open <dir> | protein | chain list|remove|keep|extract <id> | residue list|show|delete …
       select residue <res…> | select chain <id> | select within <d> of ligand|pocket|selection | selection info [residues=on] | selection pocket | subset save|select|show|hide <name>
       prep [waters=remove|keep|pocket] [ph=7.4] [charges=gasteiger|eem|qeq|xtb] | prep hydrogens remove | prep pack | prep states type=his|shifted | prep complex-protonate ph=7.4
       ligand smiles "<SMILES>" [name=…] [ph=7.4] | ligand load <file> [smiles-col=…] [name-col=…] [pki-col=…] [prep=on|off] [mode=enumerate|dominant] [ph=7.4] [pka=gnn|rules] [conformers=N] | ligand pka|descriptors|admet <name> | ligand bench3d "<SMILES>" count=20
       pocket detect [method=auto|ligand|ml|geometric] | pocket list | pocket select <n> | pocket box fit around=ligand padding=6 | pocket residues <res…> padding=5 | pocket waters|metals show
       dock [scoring=vina|drusina|drusml1|pignet2] [preset=auto|fast|standard|thorough] [search=auto|ga|remc|fragment] | dock batch ligands=prepared | dock template current|load … mode=tethered|hard | dock covalent residue=A:CYS145 reaction=auto refine=on | dock ensemble-receptors [aggregate=boltzmann]
       flex auto on | flex add <res…> | constraint add <donor|acceptor|salt-bridge|pi-stack|halogen|metal|hydrophobic> residue=<res> radius=3.5 strength=soft|hard
       refine complex mode=induced-fit top=10 solvation=obc rerank=on | refine gfn2 top=5 solvation=alpb | refine openmm top=3 | rescore drusml1|pignet2|gbwsa | strain top=20 threshold=6 weight=0.5 | stability pose=1 ps=50 temp=300 frames=40 gbsa=on backend=auto|metal|openmm
       screen <lib.smi|.sdf> [max=N] [shortlist=0.25] [openmm-top=25] [top=50] | enrichment threshold=6.0 | consensus mode=rrf|zscore|rank top=15 | diverse top=20 per-scaffold=1 | crossdock top=20
       results [top=10] | results clusters | results show <n> | rmsd reference top=5 | interactions pose=1 | interactions diagram <file.svg|.png> pose=1 | validity top=5 | breakdown pose=1 mode=drusina atoms=on color=on | bupa pose=1 | complementarity pose=1
       plif compute [reference=ligand] | plif summary min-freq=0.2 | plif filter <specs…> match=all|any | plif cluster tanimoto=0.7 | plif export <file.csv>
       export poses <file.sdf> top=5 | export results <file.csv> | export complex 1 <file.pdb> | export breakdown <file.csv> pose=1 | export report <file.html|.md> pose=1 | export hits <file.sdf|.csv> top=100 | export analogs <file.sdf|.csv> status=docked
       leadopt reference pose=1 | leadopt vectors view=on | leadopt set count=30 similarity=0.65 keep-scaffold=on pocket-guided=on core-mode=tethered pains=on brenk=on lipinski=on herg=on | leadopt generate | leadopt dock | leadopt list hits=on
       qsar fetch chembl <ID> metric=ic50 max=1000 | qsar fetch wikipedia <cat> property=logp | qsar fetch moleculenet esol|bbbp|bace|freesolv|lipophilicity | qsar load <file> target=<col> | qsar train model=xgb features=auto|wave+autocorr2d|hybrid|cchem boost=ensemble split=scaffold cv=5 | qsar predict "<SMILES>" | qsar export <file.json|.csv>
       view mode=ribbon ligand-mode=ballstick side-chains=interacting | view surface on color=esp opacity=0.45 | view background 0 | view snapshot <file.png> width=2400 height=1600 fit=pocket theme=light | settings set cores=6 | cli install
    """

    func buildUserPrompt(
        question: String,
        selectedTopics: [AssistantDocTopic],
        retrievedChunks: [String]? = nil,
        workspaceSummary: String?,
        allowDocLookup: Bool
    ) -> String {
        var sections: [String] = []

        if let workspaceSummary, !workspaceSummary.isEmpty {
            sections.append("[CURRENT DRUSE WORKSPACE]\n\(workspaceSummary)")
        }

        let docs: String
        let docsHeader: String
        if let retrievedChunks, !retrievedChunks.isEmpty {
            docs = retrievedChunks.joined(separator: "\n\n---\n\n")
            docsHeader = "[DRUSE HELP EXCERPTS]"
        } else {
            docs = documentationBlock(for: selectedTopics)
            docsHeader = "[DRUSE HELP DOCUMENTATION]"
        }
        sections.append("\(docsHeader)\n\(docs)")

        if allowDocLookup {
            sections.append("[ROUTER NOTE]\nIf the excerpts above do not cover a required Druse command or topic, respond with kind=\"need_docs\" and a concise English search_query so the router fetches the missing sheet. Otherwise respond directly with kind=\"answer\" or kind=\"script\".")
        } else {
            sections.append("[ROUTER NOTE]\nAdditional excerpts have been retrieved. Now provide your final response with kind=\"answer\" or kind=\"script\" (do not use need_docs again).")
        }

        sections.append("[USER QUESTION]\n\(question)")

        return sections.joined(separator: "\n\n")
    }
}

private extension Array {
    func ifEmpty(_ fallback: [Element]) -> [Element] {
        isEmpty ? fallback : self
    }
}
