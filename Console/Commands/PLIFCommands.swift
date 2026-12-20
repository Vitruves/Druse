// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - plif (Protein–Ligand Interaction Fingerprints CLI, Jalon 5A)

extension DruseInterpreter {

    static func plifCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "plif",
            summary: "Compute, summarize, filter, cluster and export Protein–Ligand Interaction Fingerprints (PLIF)",
            category: .docking,
            forms: [
                ConsoleForm(path: ["compute"], summary: "Compute PLIF bitvectors for every current docking pose (optionally ranked against a reference pose)",
                            options: [
                                ConsoleParameter(name: "reference", type: .string,
                                                 summary: "Reference for Tanimoto similarity: 'ligand' (input crystal pose) or 'pose:<n>' (default: none)",
                                                 completion: .plifReference)
                            ]) { inv in
                    try runPLIFCompute(inv)
                },
                ConsoleForm(path: ["summary"], summary: "Show interaction frequency histogram across all computed poses",
                            options: [
                                ConsoleParameter(name: "min-freq", type: .float, summary: "Minimum fraction of poses 0–1 (default 0.1)")
                            ]) { inv in
                    let fps = try ensurePLIFs(inv)
                    let minFreq = try positiveFloat(inv, "min-freq", default: 0.1)
                    let summary = PLIFAnalyzer.summarize(fps, minFrequency: minFreq)
                    if summary.isEmpty {
                        inv.emit(.output, "No interactions meet min-freq=\(DockingSettings.format(minFreq))")
                    } else {
                        let rows = summary.map { s in
                            [s.key.canonicalID, s.key.bit.displayName, "\(s.count)/\(fps.count)", String(format: "%.0f%%", s.frequency * 100)]
                        }
                        inv.emit(.output, ConsoleTable.render(["Bit", "Type", "Poses", "Freq"], rows, rightAligned: [2, 3]))
                    }
                },
                ConsoleForm(path: ["filter"], summary: "Filter poses matching required interaction bit specs (e.g. A:ASP189:ionic SER195:hba)",
                            arguments: [
                                ConsoleParameter(name: "specs", type: .string, summary: "Space-separated residue:interaction specs",
                                                 isVariadic: true, completion: .plifBit)
                            ],
                            options: [
                                ConsoleParameter(name: "match", type: .choice(["all", "any"]), summary: "Require all specs (AND, default) or any spec (OR)")
                            ]) { inv in
                    let fps = try ensurePLIFs(inv)
                    let raw = inv.requiredString("specs")
                    let specs = raw.split(whereSeparator: \.isWhitespace).map(String.init)
                    let matchAll = (inv.string("match") ?? "all") != "any"
                    let kept = PLIFAnalyzer.filter(fps, specs: specs, matchAll: matchAll)
                    if kept.isEmpty {
                        inv.emit(.output, "0/\(fps.count) poses matched [\(specs.joined(separator: matchAll ? " AND " : " OR "))]")
                    } else {
                        let rows = kept.map { fp in
                            ["#\(fp.poseIndex + 1)", fp.ligandName, String(format: "%.2f", fp.score), "\(fp.bits.count)",
                             fp.tanimotoToReference.map { String(format: "%.2f", $0) } ?? "—"]
                        }
                        inv.emit(.output, ConsoleTable.render(["Pose", "Ligand", "Score", "Bits", "Tanimoto"], rows, rightAligned: [0, 2, 3, 4]))
                        inv.emit(.success, "\(kept.count)/\(fps.count) pose(s) matched")
                    }
                },
                ConsoleForm(path: ["cluster"], summary: "Cluster poses by PLIF Tanimoto interaction similarity",
                            options: [
                                ConsoleParameter(name: "tanimoto", type: .float, summary: "Minimum Tanimoto similarity within a cluster (default 0.7)")
                            ]) { inv in
                    let fps = try ensurePLIFs(inv)
                    let threshold = try positiveFloat(inv, "tanimoto", default: 0.7)
                    let clusters = PLIFAnalyzer.cluster(fps, tanimotoThreshold: threshold)
                    let rows = clusters.map { c in
                        let shared = c.sharedBits.sorted().prefix(4).map(\.canonicalID).joined(separator: ", ")
                        return [
                            "\(c.id + 1)",
                            "#\(c.representative.poseIndex + 1)",
                            String(format: "%.2f", c.representative.score),
                            "\(c.memberIndices.count)",
                            shared.isEmpty ? "—" : shared
                        ]
                    }
                    inv.emit(.output, ConsoleTable.render(["Cluster", "Rep", "Score", "Size", "Shared Interactions"], rows, rightAligned: [0, 1, 2, 3]))
                    inv.emit(.success, "\(clusters.count) interaction cluster(s) at Tanimoto ≥ \(DockingSettings.format(threshold))")
                },
                ConsoleForm(path: ["export"], summary: "Export the PLIF matrix to CSV or JSON",
                            arguments: [ConsoleParameter(name: "path", type: .path, summary: "Output file path (.csv or .json)",
                                                         completion: .path(extensions: ["csv", "json"]))],
                            options: [
                                ConsoleParameter(name: "format", type: .choice(["auto", "csv", "json"]), summary: "Output format (default auto from extension)")
                            ]) { inv in
                    let fps = try ensurePLIFs(inv)
                    let url = inv.requiredURL("path")
                    let fmt = inv.string("format") ?? "auto"
                    let isJSON = fmt == "json" || (fmt == "auto" && url.pathExtension.lowercased() == "json")
                    let content = isJSON ? PLIFAnalyzer.exportJSON(fps) : PLIFAnalyzer.exportCSV(fps)
                    try content.write(to: url, atomically: true, encoding: .utf8)
                    inv.emit(.success, "Exported PLIF (\(fps.count) pose(s)) to \(url.path)")
                }
            ],
            examples: [
                "plif compute reference=ligand",
                "plif summary min-freq=0.2",
                "plif filter A:ASP189:ionic A:SER195:hba",
                "plif cluster tanimoto=0.75",
                "plif export plif_matrix.csv"
            ]
        )
    }

    private static func computeCurrentPLIFs(_ vm: AppViewModel, referenceSpec: String? = nil) throws -> [PLIFPoseFingerprint] {
        guard let protein = vm.molecules.protein else { throw ConsoleError("load a protein first") }
        let results = vm.docking.dockingResults
        guard !results.isEmpty else { throw ConsoleError("no docking results — run 'dock' first") }
        guard let origLig = vm.docking.originalDockingLigand ?? vm.molecules.ligand else {
            throw ConsoleError("no active ligand found for PLIF calculation")
        }
        let heavyLig = origLig.atoms.filter { $0.element != .H }

        var fps = results.enumerated().map { idx, res in
            PLIFAnalyzer.computeFingerprint(
                proteinAtoms: protein.atoms,
                ligandHeavyAtoms: heavyLig,
                ligandPositions: res.transformedAtomPositions,
                poseIndex: idx,
                ligandName: origLig.name,
                score: res.energy
            )
        }

        // Optional reference Tanimoto calculation
        var refBits: Set<PLIFBitKey>? = nil
        if let ref = referenceSpec?.lowercased(), !ref.isEmpty {
            if ref == "ligand" {
                let refFP = PLIFAnalyzer.computeFingerprint(
                    proteinAtoms: protein.atoms,
                    ligandHeavyAtoms: heavyLig,
                    ligandPositions: heavyLig.map(\.position),
                    poseIndex: -1,
                    ligandName: origLig.name,
                    score: 0
                )
                refBits = refFP.bits
            } else if ref.hasPrefix("pose:"), let idx = Int(ref.dropFirst(5)), fps.indices.contains(idx - 1) {
                refBits = fps[idx - 1].bits
            } else {
                throw ConsoleError("invalid reference '\(ref)' (use 'ligand' or 'pose:<n>')")
            }
        }
        if let refBits {
            for i in fps.indices {
                fps[i].tanimotoToReference = PLIFAnalyzer.tanimoto(fps[i].bits, refBits)
            }
        }
        return fps
    }

    private static func ensurePLIFs(_ inv: ConsoleInvocation) throws -> [PLIFPoseFingerprint] {
        try computeCurrentPLIFs(inv.viewModel, referenceSpec: inv.string("reference"))
    }

    private static func runPLIFCompute(_ inv: ConsoleInvocation) throws {
        let fps = try computeCurrentPLIFs(inv.viewModel, referenceSpec: inv.string("reference"))
        let rows = fps.prefix(20).map { fp in
            let topBits = fp.bits.sorted().prefix(4).map(\.canonicalID).joined(separator: ", ")
            return [
                "#\(fp.poseIndex + 1)",
                String(format: "%.2f", fp.score),
                "\(fp.bits.count)",
                fp.tanimotoToReference.map { String(format: "%.2f", $0) } ?? "—",
                topBits.isEmpty ? "none" : topBits
            ]
        }
        inv.emit(.output, ConsoleTable.render(["Pose", "Score", "Bits", "Tanimoto", "Key Interactions"], rows, rightAligned: [0, 1, 2, 3]))
        inv.emit(.success, "Computed PLIF for \(fps.count) pose(s)")
    }
}
