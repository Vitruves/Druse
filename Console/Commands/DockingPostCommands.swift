// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation

// MARK: - refine, rescore, strain (post-docking operations on the current results)

extension DruseInterpreter {

    // MARK: refine

    /// `refine`: post-docking refinement of the best poses with OpenMM or GFN2-xTB.
    static func refineCommand() -> ConsoleCommand {
        let gfn2 = DockingConfig().gfn2Refinement
        return ConsoleCommand(
            name: "refine",
            summary: "Refine the current docking poses with OpenMM or GFN2-xTB",
            category: .docking,
            forms: [
                ConsoleForm(path: ["openmm"], summary: "OpenMM pocket minimization of the top poses; stores the interaction energy (ranking unchanged)",
                            options: [ConsoleParameter(name: "top", type: .int,
                                                       summary: "Poses to refine (default \(AppViewModel.defaultOpenMMRefinedPoses))")]) { inv in
                    let top = try positiveCount(inv, "top", default: AppViewModel.defaultOpenMMRefinedPoses)
                    let count = try await runPostProcessing { try await inv.viewModel.refineDockingResultsWithOpenMM(top: top) }
                    guard count > 0 else {
                        throw ConsoleError("OpenMM minimization diverged for every pose — poses and receptor left unchanged")
                    }
                    inv.emit(.success, "OpenMM refined \(count) pose(s); the receptor shows the best pose's relaxed pocket — 'results show 1' lists the energy")
                },
                ConsoleForm(path: ["complex"], summary: "Joint Metal ligand+pocket force-field minimization with OBC-II GBSA and GBVI/WSA rescoring",
                            options: [
                                ConsoleParameter(name: "mode", type: .choice(["rigid", "induced-fit"]), summary: "rigid (ligand only) or induced-fit (joint ligand + pocket, default)"),
                                ConsoleParameter(name: "top", type: .int, summary: "Top poses to refine (default 10)"),
                                ConsoleParameter(name: "solvation", type: .choice(["obc", "none"]), summary: "Implicit solvent: obc (OBC-II GBSA, default) or none (vacuum)"),
                                ConsoleParameter(name: "tether-sc", type: .float, summary: "Pocket sidechain tether kcal/mol/Å² (default 1.0)"),
                                ConsoleParameter(name: "tether-bb", type: .float, summary: "Pocket backbone tether kcal/mol/Å² (default 15.0)"),
                                ConsoleParameter(name: "steps", type: .int, summary: "Max L-BFGS iterations (default 150)"),
                                ConsoleParameter(name: "rerank", type: .bool, summary: "Re-rank refined poses by GBVI/WSA score (default on)"),
                                ConsoleParameter(name: "update", type: .bool, summary: "Update pose coordinates with refined geometry (default on)")
                            ]) { inv in
                    try await refineComplex(inv)
                },
                ConsoleForm(path: ["gfn2"], summary: "GFN2-xTB optimization of the top poses with D4 dispersion and implicit solvation; re-ranks by the blended score",
                            options: [
                                ConsoleParameter(name: "top", type: .int, summary: "Poses to optimize (default: dock setting gfn2-top)"),
                                ConsoleParameter(name: "solvation", type: .choice(DockingNames.names(DockingNames.gfn2Solvation)),
                                                 summary: "Implicit solvation (default: gfn2-solvation)"),
                                ConsoleParameter(name: "level", type: .choice(DockingNames.names(DockingNames.gfn2Levels)),
                                                 summary: "Convergence level (default: gfn2-level)"),
                                ConsoleParameter(name: "steps", type: .int, summary: "Maximum optimization steps, 0 = automatic (default: gfn2-steps)"),
                                ConsoleParameter(name: "blend", type: .float, summary: "Weight of the GFN2 energy in the ranking, 0–1 (default \(DockingSettings.format(gfn2.blendWeight)))"),
                                ConsoleParameter(name: "restraint", type: .float, summary: "Positional restraint in Hartree/Å², 0 = none (default: gfn2-restraint)"),
                                ConsoleParameter(name: "max-rmsd", type: .float, summary: "Keep the docked geometry when optimization moves it more, Å (default: gfn2-max-rmsd)"),
                                ConsoleParameter(name: "update", type: .bool, summary: "Use the optimized coordinates (default: gfn2-update)")
                            ]) { inv in
                    try await refineGFN2(inv)
                }
            ],
            examples: ["refine openmm", "refine openmm top=10", "refine gfn2", "refine gfn2 top=5 solvation=gbsa level=tight",
                       "refine gfn2 blend=0 update=off"]
        )
    }

    /// One-off GFN2 settings: the session's `gfn2-*` dock settings overridden by the options.
    private static func refineGFN2(_ inv: ConsoleInvocation) async throws {
        var config = inv.viewModel.docking.dockingConfig.gfn2Refinement
        config.topPosesToRefine = try positiveCount(inv, "top", default: config.topPosesToRefine)
        if let solvation = ConsoleNames.lookup(inv.string("solvation"), in: DockingNames.gfn2Solvation) { config.solvation = solvation }
        if let level = ConsoleNames.lookup(inv.string("level"), in: DockingNames.gfn2Levels) { config.optLevel = level }
        if let steps = inv.int("steps") {
            guard (0...10_000).contains(steps) else { throw ConsoleError("steps must be between 0 and 10000") }
            config.maxSteps = Int32(steps)
        }
        if let blend = inv.double("blend") {
            guard (0...1).contains(blend) else { throw ConsoleError("blend must be between 0 and 1") }
            config.blendWeight = Float(blend)
        }
        config.restraintStrength = try positiveFloat(inv, "restraint", default: config.restraintStrength)
        config.maxRMSD = try positiveFloat(inv, "max-rmsd", default: config.maxRMSD)
        if let update = inv.bool("update") { config.updateCoordinates = update }

        inv.emit(.output, "GFN2-xTB: top \(config.topPosesToRefine) poses, \(config.solvation.rawValue), \(config.optLevel.rawValue.lowercased()) convergence…")
        let (optimized, converged) = try await runPostProcessing { try await inv.viewModel.refineDockingResultsWithGFN2(config: config) }
        guard optimized > 0 else { throw ConsoleError("GFN2-xTB optimized no pose — see the activity log (is xTB available in this build?)") }
        inv.emit(.success, "GFN2-xTB optimized \(optimized) pose(s), \(converged) converged; best now \(bestScore(inv.viewModel))")
    }

    /// Joint Metal complex force-field refinement (`refine complex`).
    private static func refineComplex(_ inv: ConsoleInvocation) async throws {
        var cfg = inv.viewModel.docking.dockingConfig.complexRefinement
        if let modeStr = inv.string("mode") {
            cfg.mode = (modeStr == "rigid") ? .rigid : .inducedFit
        }
        cfg.topPoses = try positiveCount(inv, "top", default: cfg.topPoses)
        if let solv = inv.string("solvation") { cfg.useGBSA = (solv != "none") }
        cfg.sidechainTetherK = try positiveFloat(inv, "tether-sc", default: cfg.sidechainTetherK)
        cfg.backboneTetherK = try positiveFloat(inv, "tether-bb", default: cfg.backboneTetherK)
        if let steps = inv.int("steps") {
            guard (1...2000).contains(steps) else { throw ConsoleError("steps must be between 1 and 2000") }
            cfg.maxIterations = steps
        }
        if let rerank = inv.bool("rerank") { cfg.rerankByGBWSA = rerank }
        if let update = inv.bool("update") { cfg.updateCoordinates = update }

        inv.emit(.output, "Complex FF (\(cfg.mode.rawValue), \(cfg.useGBSA ? "OBC-II GBSA" : "vacuum")): refining top \(cfg.topPoses) pose(s)…")
        let outcome = try await runPostProcessing {
            try await inv.viewModel.refineDockingResultsWithComplexFF(config: cfg, rescoreOnly: false)
        }
        guard outcome.refined > 0 else {
            throw ConsoleError("Complex force-field refinement produced no valid poses")
        }
        let bestStr = outcome.bestGBWSA.map { String(format: "%.2f kcal/mol", $0) } ?? "n/a"
        inv.emit(.success, "Refined \(outcome.refined) pose(s) (\(outcome.converged) converged); best GBWSA \(bestStr)")
    }

    // MARK: rescore

    /// `rescore`: rescoring of the current poses with a neural model or GBVI/WSA, leaving their coordinates unchanged.
    static func rescoreCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "rescore",
            summary: "Rescore the current poses with DrusML1, PIGNet2, or GBVI/WSA without moving them",
            category: .docking,
            forms: [
                ConsoleForm(path: [], summary: "Score poses with drusml1, pignet2, or gbwsa (OBC-II GBSA thermodynamic cycle)",
                            arguments: [ConsoleParameter(name: "model", type: .choice(["drusml1", "pignet2", "gbwsa"]),
                                                         summary: "Relaxed interaction energy (drusml1), physics-informed GNN (pignet2), or GBVI/WSA-like implicit-solvent rescorer (gbwsa)")],
                            options: [
                                ConsoleParameter(name: "top", type: .int, summary: "Poses to evaluate for gbwsa (default 20)"),
                                ConsoleParameter(name: "solvation", type: .choice(["obc", "none"]), summary: "Solvent model for gbwsa (default obc)")
                            ]) { inv in
                    let model = inv.string("model") ?? "drusml1"
                    if model == "gbwsa" {
                        var cfg = inv.viewModel.docking.dockingConfig.complexRefinement
                        cfg.topPoses = try positiveCount(inv, "top", default: 20)
                        if let solv = inv.string("solvation") { cfg.useGBSA = (solv != "none") }
                        cfg.rerankByGBWSA = true
                        cfg.updateCoordinates = false
                        let outcome = try await runPostProcessing {
                            try await inv.viewModel.refineDockingResultsWithComplexFF(config: cfg, rescoreOnly: true)
                        }
                        let bestStr = outcome.bestGBWSA.map { String(format: "%.2f kcal/mol", $0) } ?? "n/a"
                        inv.emit(.success, "Rescored \(outcome.refined) pose(s) with GBVI/WSA; best \(bestStr)")
                    } else {
                        let method: ScoringMethod = model == "pignet2" ? .pignet2 : .drusML1
                        let count = try await runPostProcessing { try await inv.viewModel.rescoreDockingResults(with: method) }
                        inv.emit(.success, "Rescored \(count) poses with \(method.rawValue); best now \(bestScore(inv.viewModel))")
                    }
                }
            ],
            examples: ["rescore drusml1", "rescore pignet2", "rescore gbwsa top=15"]
        )
    }

    // MARK: strain

    /// `strain`: MMFF94 ligand strain of the best poses, optionally added to their scores as a penalty.
    static func strainCommand() -> ConsoleCommand {
        let config = DockingConfig()
        return ConsoleCommand(
            name: "strain",
            summary: "MMFF94 ligand strain of the current poses, with an optional score penalty",
            category: .docking,
            forms: [
                ConsoleForm(path: [], summary: "Compute docked − relaxed MMFF94 energy; poses above the threshold get weight × excess added to their score",
                            options: [
                                ConsoleParameter(name: "top", type: .int, summary: "Poses to evaluate (default 50)"),
                                ConsoleParameter(name: "threshold", type: .float,
                                                 summary: "Tolerated strain in kcal/mol (default: dock setting strain-threshold, \(DockingSettings.format(config.strainPenaltyThreshold)))"),
                                ConsoleParameter(name: "weight", type: .float,
                                                 summary: "Penalty weight, 0 = report only (default: strain-weight, \(DockingSettings.format(config.strainPenaltyWeight)))")
                            ]) { inv in
                    let vm = inv.viewModel
                    let top = try positiveCount(inv, "top", default: 50)
                    let threshold = try positiveFloat(inv, "threshold", default: vm.docking.dockingConfig.strainPenaltyThreshold)
                    var weight = try positiveFloat(inv, "weight", default: vm.docking.dockingConfig.strainPenaltyWeight)
                    if vm.docking.resultScoringMethod == .drusML1 {
                        weight = 0
                        inv.emit(.output, "Strain is reported separately from the DrusML1 interaction energy.")
                    }
                    let (computed, penalized) = try await runPostProcessing {
                        try await vm.applyStrainPenaltiesToDockingResults(top: top, threshold: threshold, weight: weight)
                    }
                    guard computed > 0 else { throw ConsoleError("MMFF94 strain could not be computed — see the activity log") }
                    inv.emit(.success, "Strain for \(computed) pose(s); \(penalized) above \(DockingSettings.format(threshold)) kcal/mol"
                             + (weight > 0 ? " (penalized)" : "") + "; best now \(bestScore(vm))")
                }
            ],
            examples: ["strain", "strain top=20 threshold=4", "strain weight=0"]
        )
    }

    // MARK: stability (Post-Analysis 2F: Short Dynamic Stability Mini-MD)

    static func stabilityCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "stability",
            summary: "Run a short Langevin mini-MD (Metal GPU or OpenMM CPU) of a pose inside the tethered pocket to assess RMSD stability and PLIF persistence",
            category: .docking,
            forms: [
                ConsoleForm(path: [], summary: "Run tethered pocket Langevin dynamics (default 50 ps, 300 K, OBC-II GBSA)",
                            options: [
                                ConsoleParameter(name: "pose", type: .int, summary: "1-based pose rank (default 1)", completion: .pose()),
                                ConsoleParameter(name: "ps", type: .float, summary: "Duration in picoseconds (1–500, default 50)"),
                                ConsoleParameter(name: "temp", type: .float, summary: "Temperature in Kelvin (50–600, default 300)"),
                                ConsoleParameter(name: "frames", type: .int, summary: "Trajectory snapshots to sample (5–200, default 40)"),
                                ConsoleParameter(name: "gbsa", type: .bool, summary: "Use OBC-II GBSA implicit solvent (default on)"),
                                ConsoleParameter(name: "backend", type: .choice(["auto", "metal", "openmm"]), summary: "MD engine: auto (Metal GPU, default), metal, or openmm")
                            ]) { inv in
                    try await runStabilityMD(inv)
                }
            ],
            examples: ["stability", "stability pose=1 ps=50 gbsa=on", "stability ps=20 gbsa=off backend=metal"]
        )
    }

    private static func runStabilityMD(_ inv: ConsoleInvocation) async throws {
        let vm = inv.viewModel
        guard let protein = vm.molecules.protein else { throw ConsoleError("load a protein first") }
        let poseRank = inv.int("pose") ?? (vm.docking.dockingResults.isEmpty ? nil : 1)
        guard let placement = vm.ligandPlacement(pose: poseRank.map { $0 - 1 }) else {
            throw ConsoleError("no docked pose or active ligand available for stability MD")
        }
        let durationPs = Float(inv.double("ps") ?? 50.0)
        let tempK = Float(inv.double("temp") ?? 300.0)
        let frames = inv.int("frames") ?? 40
        let useGBSA = inv.bool("gbsa") ?? true
        let backendStr = inv.string("backend") ?? "auto"
        let backend = StabilityMDBackend(rawValue: backendStr) ?? .auto
        guard (1...500).contains(durationPs) else { throw ConsoleError("ps must be between 1 and 500") }
        guard (50...600).contains(tempK) else { throw ConsoleError("temp must be between 50 and 600 K") }
        guard (5...200).contains(frames) else { throw ConsoleError("frames must be between 5 and 200") }

        let pAtoms = protein.atoms
        let pBonds = protein.bonds
        let ligName = vm.molecules.ligand?.name ?? placement.label
        let engineHint: String = switch backend {
        case .auto: PoseStabilityAnalyzer.preferredBackendLabel
        case .metal: "Metal GPU"
        case .openMM: "OpenMM \(PoseStabilityAnalyzer.openMMPlatformName)"
        }
        inv.emit(.output, String(format: "Mini-MD (%@): %@, %.0f ps at %.0f K (%@, %d frames)…",
                                 engineHint, placement.label, durationPs, tempK, useGBSA ? "OBC-II GBSA" : "implicit ε=4", frames))

        let outcome = await Task.detached(priority: .userInitiated) {
            PoseStabilityAnalyzer.runStabilityMD(
                proteinAtoms: pAtoms,
                proteinBonds: pBonds,
                ligandHeavyAtoms: placement.atoms,
                ligandHeavyPositions: placement.positions,
                ligandBonds: placement.bonds,
                poseLabel: placement.label,
                ligandName: ligName,
                durationPs: durationPs,
                temperatureK: tempK,
                numFrames: frames,
                useGBSA: useGBSA,
                backend: backend
            )
        }.value

        switch outcome {
        case .failure(let err):
            throw ConsoleError(err.localizedDescription)
        case .success(let report):
            let rows: [[String]] = [
                ["Verdict", report.verdict.rawValue],
                ["Engine", report.backendName],
                ["Mean / Max / Final RMSD", String(format: "%.2f / %.2f / %.2f Å", report.meanRMSD, report.maxRMSD, report.finalRMSD)],
                ["Duration / Wall time", String(format: "%.0f ps / %.2f s", report.durationPs, report.wallSeconds)]
            ]
            inv.emit(.output, ConsoleTable.render(["Stability Metric", "Value"], rows))
            if !report.plifPersistence.isEmpty {
                let pRows = report.plifPersistence.prefix(10).map { item in
                    [item.key.canonicalID, item.key.bit.displayName,
                     "\(item.occupiedFrames)/\(item.totalFrames)",
                     String(format: "%.0f%%", item.occupancyFraction * 100)]
                }
                inv.emit(.output, "\n" + ConsoleTable.render(["PLIF Bit", "Interaction", "Frames", "Occupancy"], pRows, rightAligned: [2, 3]))
            }
            inv.emit(report.verdict == .stable ? .success : .warning,
                     String(format: "Stability MD finished: %@ (mean RMSD %.2f Å)", report.verdict.rawValue, report.meanRMSD))
        }
    }

    // MARK: Helpers

    /// Runs a view-model post-processing operation, turning its errors into console errors.
    static func runPostProcessing<T>(_ operation: () async throws -> T) async throws -> T {
        do {
            return try await operation()
        } catch let error as AppViewModel.DockingPostProcessingError {
            throw ConsoleError(error.errorDescription ?? "post-processing failed")
        }
    }

    /// A `name=` count of at least 1, or `fallback` when absent.
    private static func positiveCount(_ inv: ConsoleInvocation, _ name: String, default fallback: Int) throws -> Int {
        guard let value = inv.int(name) else { return fallback }
        guard value >= 1 else { throw ConsoleError("\(name) must be at least 1") }
        return value
    }

    private static func bestScore(_ vm: AppViewModel) -> String {
        vm.docking.dockingResults.first.map { ConsoleFormat.score($0, vm.docking.resultScoringMethod) } ?? "—"
    }
}
