// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - pocket, dock, results, pose, screen (+ flex, constraint, refine, rescore, strain)

extension DruseInterpreter {

    /// Docking vocabulary: site definition, docking runs and their settings, results,
    /// receptor flexibility, constraints, post-docking refinement and virtual screening.
    static func dockingCommands() -> [ConsoleCommand] {
        [pocketCommand(), dockCommand(), resultsCommand(), poseCommand(),
         flexCommand(), constraintCommand(), refineCommand(), rescoreCommand(), strainCommand(), stabilityCommand(),
         screenCommand(), plifCommand()]
    }

    // MARK: pocket

    /// `pocket`: binding-site detection, selection and the docking grid box.
    private static func pocketCommand() -> ConsoleCommand {
        let gridSpacing = DockingSettings.setting("grid-spacing").map { [$0.parameter] } ?? []
        return ConsoleCommand(
            name: "pocket",
            summary: "Detect, list and select binding pockets, or define and fit the docking box",
            category: .docking,
            forms: [
                ConsoleForm(path: ["detect"], summary: "Find pockets and select the best (auto = ML + geometric when the ML model is available)",
                            options: [ConsoleParameter(name: "method", type: .choice(["auto", "geometric", "ml", "ligand"]),
                                                       summary: "auto, geometric only, ML only, or around the current ligand")]) { inv in
                    try await detectPockets(inv)
                },
                ConsoleForm(path: ["list"], summary: "List detected pockets (* = selected)") { inv in
                    guard !inv.viewModel.docking.detectedPockets.isEmpty else {
                        inv.emit(.output, "No pockets — run 'pocket detect' or 'pocket box center=x,y,z size=x,y,z'")
                        return
                    }
                    inv.emit(.output, pocketTable(inv.viewModel))
                },
                ConsoleForm(path: ["select"], summary: "Select a detected pocket for docking",
                            arguments: [ConsoleParameter(name: "n", type: .int, summary: "1-based index from 'pocket list'",
                                                         completion: .pocket)]) { inv in
                    let vm = inv.viewModel
                    let index = inv.requiredInt("n")
                    let pockets = vm.docking.detectedPockets
                    guard pockets.indices.contains(index - 1) else {
                        throw ConsoleError(pockets.isEmpty ? "no pockets detected — run 'pocket detect'"
                                           : "no pocket #\(index) — \(pockets.count) detected")
                    }
                    let pocket = pockets[index - 1]
                    selectPocket(pocket, in: vm)
                    inv.emit(.success, "Selected pocket #\(index): \(String(format: "%.0f", pocket.volume)) Å³, center \(ConsoleFormat.vector(pocket.center))")
                },
                ConsoleForm(path: ["residues"], summary: "Define the pocket around residues (box = their atoms + padding)",
                            arguments: [ConsoleParameter(name: "residues", type: .string,
                                                         summary: "Residues as [chain:][name]number, e.g. A:ASP189 TYR95 120",
                                                         isVariadic: true, completion: .residue(.nonWater))],
                            options: [ConsoleParameter(name: "padding", type: .float, summary: "Margin around the residues in Å (default 4)")]) { inv in
                    try pocketFromResidues(inv)
                },
                ConsoleForm(path: ["box"], summary: "Set the docking box explicitly (size = full edge lengths); keeps the current center or size when omitted",
                            options: [ConsoleParameter(name: "center", type: .vec3, summary: "Box center in Å"),
                                      ConsoleParameter(name: "size", type: .vec3, summary: "Box edge lengths in Å (default: current box, else 20,20,20)")]
                                + gridSpacing) { inv in
                    try setBox(inv)
                },
                ConsoleForm(path: ["box", "show"], summary: "Print the docking box, grid spacing and estimated grid size") { inv in
                    try showBox(inv)
                },
                ConsoleForm(path: ["box", "fit"], summary: "Fit the docking box around the ligand or the selected pocket's residues",
                            options: [ConsoleParameter(name: "around", type: .choice(["ligand", "pocket"]),
                                                       summary: "What to enclose (default: ligand when one is loaded)"),
                                      ConsoleParameter(name: "padding", type: .float, summary: "Margin on every side in Å (default 4)")]
                                + gridSpacing) { inv in
                    try fitBox(inv)
                },
                ConsoleForm(path: ["waters", "show"], summary: "Analyze crystallographic waters inside the pocket and their displacement penalties") { inv in
                    let vm = inv.viewModel
                    try requireProtein(vm)
                    guard let protein = vm.molecules.protein, let pocket = vm.docking.selectedPocket else {
                        throw ConsoleError("select or detect a pocket first")
                    }
                    let waters = WaterDockingAnalyzer.analyzePocketWaters(proteinAtoms: protein.atoms, pocket: pocket)
                    if waters.isEmpty {
                        inv.emit(.output, "No crystallographic waters inside the current binding pocket")
                    } else {
                        let rows = waters.map { w in
                            ["\(w.chainID):HOH\(w.residueSeq)", "\(w.proteinHBondCount)", String(format: "%.2f", w.buriedness),
                             String(format: "+%.2f kcal/mol", w.displacementPenalty), ConsoleFormat.vector(w.oxygenPosition)]
                        }
                        inv.emit(.output, ConsoleTable.render(["Water", "Prot H-bonds", "Buried", "Displace cost", "Position"], rows, rightAligned: [1, 2, 3]))
                    }
                },
                ConsoleForm(path: ["metals", "show"], summary: "Analyze structural metal ions, coordination geometry, and vacant ligand-binding sites") { inv in
                    let vm = inv.viewModel
                    try requireProtein(vm)
                    guard let protein = vm.molecules.protein else { return }
                    let sites = MetalCoordinationAnalyzer.analyze(proteinAtoms: protein.atoms, pocket: vm.docking.selectedPocket)
                    if sites.isEmpty {
                        inv.emit(.output, "No structural metal ions detected in the receptor / active pocket")
                    } else {
                        let rows = sites.map { s in
                            let coordsStr = s.coordinatingAtoms.map { "\($0.residueLabel):\($0.atomName)" }.joined(separator: ", ")
                            let vacantStr = s.vacantSites.map { ConsoleFormat.vector($0) }.joined(separator: "; ")
                            return [
                                "\(s.chainID):\(s.element.symbol)\(s.residueSeq)",
                                s.geometry.rawValue,
                                "\(s.coordinatingAtoms.count)",
                                coordsStr.isEmpty ? "none" : coordsStr,
                                vacantStr.isEmpty ? "none" : vacantStr
                            ]
                        }
                        inv.emit(.output, ConsoleTable.render(["Metal", "Geometry", "Coord#", "Coordinating atoms", "Vacant site(s) Å"], rows, rightAligned: [2]))
                    }
                }
            ],
            examples: ["pocket detect", "pocket detect method=ligand", "pocket list; pocket select 2",
                       "pocket residues A:ASP189 SER195 HIS57 padding=5",
                       "pocket box center=12.5,-3,40.2 size=22,22,22", "pocket box grid-spacing=0.5",
                       "pocket box fit around=ligand padding=6", "pocket box show"]
        )
    }

    /// Runs the chosen pocket detector and selects the best pocket, as the Binding Site step's Detect button does.
    private static func detectPockets(_ inv: ConsoleInvocation) async throws {
        let vm = inv.viewModel
        try requireProtein(vm)
        switch inv.string("method") ?? "auto" {
        case "ligand":
            try requirePlacedLigand(vm, for: "method=ligand")
            guard vm.detectLigandGuidedPocket() else {
                throw ConsoleError("could not define a pocket around \(vm.molecules.ligand?.name ?? "the ligand")")
            }
        case "ml":
            if !vm.pocketDetectorML.isAvailable {
                inv.emit(.warning, "ML pocket model unavailable — using geometric detection")
            }
            await vm.detectPocketsML()?.value
        case "geometric":
            await vm.detectPockets(allowML: false)?.value
        default:
            await vm.detectPockets()?.value
        }
        guard let best = vm.docking.selectedPocket, !vm.docking.detectedPockets.isEmpty else {
            throw ConsoleError("no pockets detected")
        }
        syncGrid(to: best, in: vm)
        inv.emit(.output, pocketTable(vm))
        inv.emit(.success, "\(vm.docking.detectedPockets.count) pocket(s); selected #1: \(String(format: "%.0f", best.volume)) Å³, druggability \(String(format: "%.2f", best.druggability))")
    }

    /// Builds a pocket from explicit residues (`pocket residues`), padded by `padding=`.
    private static func pocketFromResidues(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        try requireProtein(vm)
        guard let protein = vm.molecules.protein else { return }
        let padding = try positiveFloat(inv, "padding", default: 4)
        let indices = try DockingResidueSpec.resolveAll(inv.requiredString("residues"), in: protein)
        let pocket = BindingSiteDetector.pocketFromResidues(protein: protein, residueIndices: indices, padding: padding)
        vm.docking.detectedPockets = [pocket]
        selectPocket(pocket, in: vm)
        inv.emit(.success, "Pocket from \(indices.count) residue(s): center \(ConsoleFormat.vector(pocket.center)), box \(ConsoleFormat.box(pocket.size)) Å")
    }

    /// Sets the grid box centre, size and spacing explicitly (`pocket box`).
    private static func setBox(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        try requireProtein(vm)
        let spacing = try DockingSettings.apply(inv, keys: ["grid-spacing"])
        guard inv.has("center") || inv.has("size") else {
            guard !spacing.isEmpty else {
                throw ConsoleError("pocket box needs center=x,y,z, size=x,y,z or grid-spacing=; 'pocket box show' prints the box")
            }
            inv.emit(.success, "Grid spacing \(DockingSettings.format(vm.docking.dockingConfig.gridSpacing)) Å")
            return
        }
        let current = currentBox(vm)
        guard let center = inv.vec3("center") ?? current?.center else {
            throw ConsoleError("no docking box yet — give center=x,y,z")
        }
        let size = inv.vec3("size") ?? current.map { $0.halfSize * 2 } ?? SIMD3<Float>(repeating: 20)
        guard size.min() > 0 else { throw ConsoleError("size values must be positive") }
        applyBox(center: center, halfSize: size / 2, in: vm)
        inv.emit(.success, "Docking box at \(ConsoleFormat.vector(center)), \(ConsoleFormat.box(size / 2)) Å, "
                 + "grid spacing \(DockingSettings.format(vm.docking.dockingConfig.gridSpacing)) Å")
    }

    /// Prints the effective grid box: centre, edges, volume, spacing, grid points and where it came from.
    private static func showBox(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        guard let box = currentBox(vm) else {
            throw ConsoleError("no docking box — use 'pocket detect', 'pocket box' or 'pocket box fit'")
        }
        let spacing = vm.docking.dockingConfig.gridSpacing
        let edges = box.halfSize * 2
        let points = (0..<3).map { Int((edges[$0] / spacing).rounded(.up)) + 1 }
        let source = vm.docking.selectedPocket.map { $0.residueIndices.isEmpty ? "explicit box" : "pocket #\($0.number), \($0.residueIndices.count) residues" }
            ?? "grid sliders"
        let rows = [
            ["Center", ConsoleFormat.vector(box.center) + " Å"],
            ["Edges", ConsoleFormat.box(box.halfSize) + " Å"],
            ["Volume", String(format: "%.0f Å³", edges.x * edges.y * edges.z)],
            ["Spacing", DockingSettings.format(spacing) + " Å"],
            ["Search grid", "\(points[0])×\(points[1])×\(points[2]) points (the engine adds a ligand-sized margin)"],
            ["Source", source]
        ]
        inv.emit(.output, rows.map { $0[0].padding(toLength: 13, withPad: " ", startingAt: 0) + $0[1] }.joined(separator: "\n"))
    }

    /// Fits the grid box around the ligand, the selection or the current pocket plus padding (`pocket box fit`).
    private static func fitBox(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        try requireProtein(vm)
        try DockingSettings.apply(inv, keys: ["grid-spacing"])
        let padding = try positiveFloat(inv, "padding", default: 4)
        let around = inv.string("around") ?? (vm.molecules.ligand != nil ? "ligand" : "pocket")
        let positions: [SIMD3<Float>]
        let label: String
        if around == "ligand" {
            let ligand = try requirePlacedLigand(vm, for: "around=ligand")
            positions = ligand.atoms.filter { $0.element != .H }.map(\.position)
            label = ligand.name
        } else {
            guard let pocket = vm.docking.selectedPocket, let protein = vm.molecules.protein else {
                throw ConsoleError("around=pocket needs a selected pocket — use 'pocket detect' or 'pocket residues'")
            }
            guard !pocket.residueIndices.isEmpty else {
                throw ConsoleError("the selected pocket is an explicit box with no residues — use around=ligand or 'pocket residues'")
            }
            positions = pocket.residueIndices
                .filter { protein.residues.indices.contains($0) }
                .flatMap { protein.residues[$0].atomIndices }
                .filter { protein.atoms.indices.contains($0) && protein.atoms[$0].element != .H }
                .map { protein.atoms[$0].position }
            label = "pocket #\(pocket.number)"
        }
        guard let first = positions.first else { throw ConsoleError("\(label) has no heavy atoms to fit") }
        let (low, high) = positions.reduce((first, first)) { (simd_min($0.0, $1), simd_max($0.1, $1)) }
        let center = (low + high) / 2
        let halfSize = (high - low) / 2 + SIMD3<Float>(repeating: padding)
        applyBox(center: center, halfSize: halfSize, in: vm)
        inv.emit(.success, "Box fitted around \(label) (+\(DockingSettings.format(padding)) Å): center \(ConsoleFormat.vector(center)), "
                 + "\(ConsoleFormat.box(halfSize)) Å")
    }

    /// The active ligand, provided it sits in the protein (some heavy atom within 6 Å of a protein heavy atom).
    /// A ligand built from SMILES or a prepared conformer lives at the origin, so a box or pocket fitted around it
    /// would land outside the protein; refusing it here turns a silent mis-dock into an explanation.
    @discardableResult
    private static func requirePlacedLigand(_ vm: AppViewModel, for option: String) throws -> Molecule {
        guard let ligand = vm.molecules.ligand else { throw ConsoleError("\(option) needs a ligand — load or build one first") }
        guard let protein = vm.molecules.protein else { return ligand }
        let cutoff: Float = 6 * 6
        let proteinHeavy = protein.atoms.filter { $0.element != .H }.map(\.position)
        let placed = ligand.atoms.contains { atom in
            atom.element != .H && proteinHeavy.contains { simd_distance_squared($0, atom.position) <= cutoff }
        }
        guard placed else {
            throw ConsoleError("\(option): ligand '\(ligand.name)' is not placed in the protein (no protein atom within 6 Å; "
                               + "SMILES-built and prepared conformers sit at the origin) — load a posed ligand file, or use 'pocket detect' / around=pocket")
        }
        return ligand
    }

    /// The docking box in effect: the selected pocket, else the grid sliders once placed.
    private static func currentBox(_ vm: AppViewModel) -> (center: SIMD3<Float>, halfSize: SIMD3<Float>)? {
        if let pocket = vm.docking.selectedPocket { return (pocket.center, pocket.size) }
        return vm.docking.gridInitialized ? (vm.docking.gridCenter, vm.docking.gridHalfSize) : nil
    }

    /// Replaces the site by an explicit box (as the Binding Site step's sliders do).
    private static func applyBox(center: SIMD3<Float>, halfSize: SIMD3<Float>, in vm: AppViewModel) {
        let edges = halfSize * 2
        let pocket = BindingPocket(
            id: 0, center: center, size: halfSize,
            volume: edges.x * edges.y * edges.z,
            buriedness: 0.5, polarity: 0.5, druggability: 0.5,
            residueIndices: [], probePositions: []
        )
        vm.docking.detectedPockets = [pocket]
        selectPocket(pocket, in: vm)
    }

    private static func selectPocket(_ pocket: BindingPocket, in vm: AppViewModel) {
        vm.docking.selectedPocket = pocket
        syncGrid(to: pocket, in: vm)
        vm.showGridBoxForPocket(pocket)
    }

    /// Keeps the Docking tab's grid sliders on the pocket the console chose.
    private static func syncGrid(to pocket: BindingPocket, in vm: AppViewModel) {
        vm.docking.gridCenter = pocket.center
        vm.docking.gridHalfSize = pocket.size
        vm.docking.gridInitialized = true
    }

    /// Table of detected pockets with volume, buriedness, druggability and box; `*` marks the selected one.
    private static func pocketTable(_ vm: AppViewModel) -> String {
        let selectedID = vm.docking.selectedPocket?.id
        let rows = vm.docking.detectedPockets.enumerated().map { i, pocket in
            [
                "\(i + 1)\(pocket.id == selectedID ? "*" : "")",
                String(format: "%.0f", pocket.volume),
                String(format: "%.2f", pocket.buriedness),
                String(format: "%.2f", pocket.druggability),
                "\(pocket.residueIndices.count)",
                ConsoleFormat.vector(pocket.center),
                ConsoleFormat.box(pocket.size)
            ]
        }
        return ConsoleTable.render(["#", "Vol Å³", "Buried", "Drug.", "Res", "Center", "Box Å"], rows,
                                   rightAligned: [0, 1, 2, 3, 4])
    }

    /// A non-negative `name=` float option, or `fallback` when absent.
    static func positiveFloat(_ inv: ConsoleInvocation, _ name: String, default fallback: Float) throws -> Float {
        guard let value = inv.double(name) else { return fallback }
        guard value >= 0 else { throw ConsoleError("\(name) must not be negative") }
        return Float(value)
    }

    // MARK: dock

    /// Settings accepted inline by `dock` and `dock batch` (any setting via `dock set`).
    private static let inlineDockKeys = ["search", "placement", "scoring", "charges", "population", "generations", "runs", "seed"]

    /// `dock`: single-ligand and batch docking runs, session docking settings, run status and cancellation.
    private static func dockCommand() -> ConsoleCommand {
        let preset = ConsoleParameter(
            name: "preset", type: .choice(ConsoleNames.names(ConsoleNames.presets)),
            summary: "Budget preset: " + DockingPreset.allCases.map { "\($0.rawValue.lowercased()) = \($0.help)" }.joined(separator: "; ")
        )
        let inline = [preset] + inlineDockKeys.compactMap { DockingSettings.setting($0)?.parameter }
        let sections = DockingSettingSection.allCases.map(\.rawValue)
        return ConsoleCommand(
            name: "dock",
            summary: "Dock the active ligand or Ligand Database entries; view and change every docking setting",
            category: .docking,
            forms: [
                ConsoleForm(path: [], summary: "Dock the active ligand into the selected pocket; options persist for later runs",
                            options: inline) { inv in
                    try await dockActiveLigand(inv)
                },
                ConsoleForm(path: ["batch"], summary: "Dock Ligand Database entries one after another and rank them",
                            options: [ConsoleParameter(name: "ligands", type: .string,
                                                       summary: "all (default: entries with 3D coordinates), prepared, or comma-separated names",
                                                       completion: .ligandTargets(commaSeparated: true))]
                                + inline) { inv in
                    try await dockBatch(inv)
                },
                ConsoleForm(path: ["set"], summary: "Change docking settings for the session (validated; see 'dock config')",
                            options: [preset] + DockingSettings.all.map(\.parameter)) { inv in
                    try setDockSettings(inv)
                },
                ConsoleForm(path: ["config"], summary: "Print every docking setting by section; * marks values changed from the default",
                            arguments: [ConsoleParameter(name: "section", type: .choice(sections),
                                                         summary: "Only this section", isOptional: true)],
                            options: [ConsoleParameter(name: "changed", type: .bool, summary: "Only settings that differ from the default")]) { inv in
                    let section = inv.string("section").flatMap(DockingSettingSection.init(rawValue:))
                    inv.emit(.output, DockingSettings.report(inv.viewModel, section: section, changedOnly: inv.bool("changed") ?? false))
                },
                ConsoleForm(path: ["config", "reset"], summary: "Restore docking settings (all, or one section) to their defaults",
                            arguments: [ConsoleParameter(name: "section", type: .choice(sections),
                                                         summary: "Only this section", isOptional: true)]) { inv in
                    let section = inv.string("section").flatMap(DockingSettingSection.init(rawValue:))
                    DockingSettings.reset(inv.viewModel, section: section)
                    inv.emit(.success, section.map { "\($0.title) settings reset to defaults" } ?? "All docking settings reset to defaults")
                },
                ConsoleForm(path: ["status"], summary: "Show whether a docking run (e.g. started from the Docking step) is in progress") { inv in
                    inv.emit(.output, dockStatus(inv.viewModel))
                },
                ConsoleForm(path: ["stop"], summary: "Stop a docking or batch docking run started from the Docking step") { inv in
                    let vm = inv.viewModel
                    if vm.docking.isBatchDocking {
                        vm.cancelBatchDocking()
                    } else if vm.docking.isDocking {
                        vm.stopDocking()
                    } else {
                        inv.emit(.output, "No docking run in progress")
                        return
                    }
                    inv.emit(.success, "Stopping docking…")
                },
                ConsoleForm(path: ["template", "current"], summary: "Use the currently loaded 3D ligand as a core-constrained docking template",
                            options: [
                                ConsoleParameter(name: "mode", type: .choice(["tethered", "hard"]), summary: "tethered (default) or hard"),
                                ConsoleParameter(name: "smarts", type: .string, summary: "Optional SMARTS pattern overriding automatic MCS"),
                                ConsoleParameter(name: "tether-k", type: .float, summary: "Harmonic force constant kcal/mol/Å² (default 10)"),
                                ConsoleParameter(name: "radius", type: .float, summary: "Flat-bottom free radius in Å (default 0.5)")
                            ]) { inv in
                    try setTemplateFromCurrent(inv)
                },
                ConsoleForm(path: ["template", "load"], summary: "Load a 3D reference ligand file (SDF/MOL2/PDB) as a docking template",
                            arguments: [ConsoleParameter(name: "path", type: .path, summary: "Path to 3D template ligand file",
                                                         completion: .path(extensions: ["sdf", "mol", "mol2", "pdb"]))],
                            options: [
                                ConsoleParameter(name: "mode", type: .choice(["tethered", "hard"]), summary: "tethered (default) or hard"),
                                ConsoleParameter(name: "smarts", type: .string, summary: "Optional SMARTS pattern overriding automatic MCS"),
                                ConsoleParameter(name: "tether-k", type: .float, summary: "Harmonic force constant kcal/mol/Å² (default 10)"),
                                ConsoleParameter(name: "radius", type: .float, summary: "Flat-bottom free radius in Å (default 0.5)")
                            ]) { inv in
                    try setTemplateFromFile(inv)
                },
                ConsoleForm(path: ["template", "show"], summary: "Show the active template docking configuration") { inv in
                    let cfg = inv.viewModel.docking.templateConfig
                    guard cfg.isActive else {
                        inv.emit(.output, "Template docking: off")
                        return
                    }
                    let smarts = cfg.smartsOverride ?? "auto (MCS)"
                    inv.emit(.output, "Template docking: \(cfg.mode.rawValue) — '\(cfg.templateName)' (\(cfg.templateAtoms.filter { $0.element != .H }.count) heavy atoms), SMARTS=\(smarts), k=\(DockingSettings.format(cfg.tetherForceConstant)) kcal/mol/Å², radius=\(DockingSettings.format(cfg.flatBottomRadius)) Å")
                },
                ConsoleForm(path: ["template", "clear"], summary: "Disable template docking and clear the reference template") { inv in
                    inv.viewModel.docking.templateConfig.clear()
                    inv.emit(.success, "Template docking cleared")
                },
                ConsoleForm(path: ["covalent"], summary: "Covalent docking onto a reactive protein residue (CYS/SER/THR/LYS/TYR/HIS)",
                            options: [
                                ConsoleParameter(name: "residue", type: .string, summary: "Target residue, e.g. A:CYS145 or SER195",
                                                 completion: .residue(.covalent)),
                                ConsoleParameter(name: "reaction", type: .string, summary: "Reaction ID or 'auto' (see 'dock covalent reactions')",
                                                 completion: .covalentReaction),
                                ConsoleParameter(name: "refine", type: .bool, summary: "Run joint covalent complex GBSA refinement (default on)")
                            ]) { inv in
                    try await runCovalentDock(inv)
                },
                ConsoleForm(path: ["covalent", "reactions"], summary: "List built-in covalent warhead reactions") { inv in
                    let rows = CovalentReactionLibrary.all.map { r in
                        [r.id, r.name, r.targetResidues.joined(separator: ","), r.warheadSMARTS]
                    }
                    inv.emit(.output, ConsoleTable.render(["ID", "Reaction", "Residues", "Warhead SMARTS"], rows))
                },
                ConsoleForm(path: ["ensemble-receptors"], summary: "Dock the active ligand against all conformations in the loaded receptor ensemble",
                            options: [
                                ConsoleParameter(name: "aggregate", type: .choice(["best", "boltzmann", "consensus"]),
                                                 summary: "Cross-receptor score aggregation (default boltzmann)")
                            ]) { inv in
                    try await runReceptorEnsembleDock(inv)
                },
                ConsoleForm(path: ["ensemble-receptors", "load"], summary: "Load one or more receptor files (PDB/mmCIF) into the multi-receptor ensemble",
                            arguments: [ConsoleParameter(name: "files", type: .string, summary: "Space-separated PDB/mmCIF paths",
                                                         isVariadic: true, completion: .path(extensions: ["pdb", "ent", "cif", "mmcif"]))]) { inv in
                    try loadReceptorEnsembleFiles(inv)
                },
                ConsoleForm(path: ["ensemble-receptors", "models"], summary: "Load all MODEL frames from a multi-model PDB file into the receptor ensemble",
                            arguments: [ConsoleParameter(name: "file", type: .path, summary: "Multi-model PDB file",
                                                         completion: .path(extensions: ["pdb", "ent"]))]) { inv in
                    try loadReceptorEnsembleModels(inv)
                },
                ConsoleForm(path: ["ensemble-receptors", "align"], summary: "Superpose all ensemble conformations onto the active receptor pocket Cα atoms") { inv in
                    let vm = inv.viewModel
                    guard let ref = vm.molecules.protein else { throw ConsoleError("load a reference protein first") }
                    guard !vm.docking.receptorEnsemble.isEmpty else { throw ConsoleError("receptor ensemble is empty") }
                    let pocketSeqs = Set(vm.docking.selectedPocket?.residueIndices.compactMap {
                        ref.residues.indices.contains($0) ? ref.residues[$0].sequenceNumber : nil
                    } ?? [])
                    vm.docking.receptorEnsemble = ReceptorEnsembleLoader.alignMembers(
                        vm.docking.receptorEnsemble, onto: ref.atoms, pocketResidueSeqs: pocketSeqs
                    )
                    let maxRmsd = vm.docking.receptorEnsemble.map(\.alignmentRMSD).max() ?? 0
                    inv.emit(.success, "Aligned \(vm.docking.receptorEnsemble.count) conformation(s) (max Cα RMSD \(String(format: "%.2f Å", maxRmsd)))")
                },
                ConsoleForm(path: ["ensemble-receptors", "list"], summary: "List conformations in the multi-receptor ensemble") { inv in
                    let ens = inv.viewModel.docking.receptorEnsemble
                    if ens.isEmpty {
                        inv.emit(.output, "Receptor ensemble is empty")
                    } else {
                        let rows = ens.enumerated().map { i, m in
                            ["\(i + 1)", m.name, "\(m.atoms.count)", String(format: "%.2f Å", m.alignmentRMSD)]
                        }
                        inv.emit(.output, ConsoleTable.render(["#", "Model", "Atoms", "Align RMSD"], rows, rightAligned: [0, 2, 3]))
                    }
                },
                ConsoleForm(path: ["ensemble-receptors", "clear"], summary: "Clear the multi-receptor ensemble") { inv in
                    inv.viewModel.docking.receptorEnsemble.removeAll()
                    inv.emit(.success, "Receptor ensemble cleared")
                }
            ],
            examples: ["dock", "dock preset=thorough scoring=drusina", "dock search=fragment runs=5",
                       "dock set population=200 generations=150 runs=4 grid-spacing=0.375",
                       "dock set search=remc remc-replicas=12 remc-tmax=6",
                       "dock set torsion-preset=redocking ls-steps=40 strain=off",
                       "dock set gfn2=on gfn2-top=10 gfn2-solvation=alpb",
                       "dock config; dock config fragment; dock config changed=on", "dock config reset",
                       "dock batch ligands=prepared preset=fast", "dock batch ligands=aspirin,ibuprofen"]
        )
    }

    /// `preset=` first (it resets the budget), then the given setting options; returns what was set.
    @discardableResult
    private static func applyDockOptions(_ inv: ConsoleInvocation, keys: [String]?) throws -> [String] {
        let vm = inv.viewModel
        var applied: [String] = []
        if let preset = ConsoleNames.lookup(inv.string("preset"), in: ConsoleNames.presets) {
            preset.apply(to: &vm.docking.dockingConfig)
            applied.append("preset")
        }
        applied += try DockingSettings.apply(inv, keys: keys)
        return applied
    }

    /// Applies `key=value` docking settings to a draft and commits it only when every value is valid.
    private static func setDockSettings(_ inv: ConsoleInvocation) throws {
        guard !inv.values.isEmpty else {
            throw ConsoleError("dock set needs key=value settings, e.g. 'dock set population=200' — 'dock config' lists them, 'help dock' explains them")
        }
        let vm = inv.viewModel
        let applied = try applyDockOptions(inv, keys: nil)
        var lines: [String] = []
        if applied.contains("preset") {
            let config = vm.docking.dockingConfig
            lines.append("preset = \(inv.string("preset") ?? "") (population \(config.populationSize), generations \(config.generationsPerRun), runs \(config.numRuns))")
        }
        for key in applied where key != "preset" {
            guard let setting = DockingSettings.setting(key) else { continue }
            lines.append("\(key) = \(setting.read(vm.docking))")
        }
        inv.emit(.success, lines.joined(separator: "\n"))
    }

    private static func applyTemplateOptions(_ inv: ConsoleInvocation, to cfg: inout TemplateDockingConfig) throws {
        let modeStr = inv.string("mode") ?? "tethered"
        cfg.mode = (modeStr == "hard") ? .hard : .tethered
        cfg.smartsOverride = inv.string("smarts")
        cfg.tetherForceConstant = try positiveFloat(inv, "tether-k", default: 10.0)
        cfg.flatBottomRadius = try positiveFloat(inv, "radius", default: 0.5)
    }

    private static func setTemplateFromCurrent(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        guard let lig = vm.molecules.ligand else {
            throw ConsoleError("dock template current requires an active 3D ligand — load one first")
        }
        var cfg = TemplateDockingConfig()
        cfg.templateAtoms = lig.atoms
        cfg.templateBonds = lig.bonds
        cfg.templateName = lig.name
        try applyTemplateOptions(inv, to: &cfg)
        vm.docking.templateConfig = cfg
        let heavyCount = cfg.templateAtoms.filter { $0.element != .H }.count
        inv.emit(.success, "Template set from active ligand '\(cfg.templateName)' (\(heavyCount) heavy atoms, mode=\(cfg.mode.rawValue.lowercased()), k=\(DockingSettings.format(cfg.tetherForceConstant)), radius=\(DockingSettings.format(cfg.flatBottomRadius)) Å)")
    }

    private static func setTemplateFromFile(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let url = inv.requiredURL("path")
        try requireReadable(url)
        let ext = url.pathExtension.lowercased()
        let atoms: [Atom]
        let bonds: [Bond]
        let name: String
        switch ext {
        case "sdf", "mol":
            let mols = try SDFParser.parse(url: url)
            guard let first = mols.first, !first.atoms.isEmpty else {
                throw ConsoleError("no valid molecule found in \(url.lastPathComponent)")
            }
            atoms = first.atoms; bonds = first.bonds; name = first.name.isEmpty ? url.deletingPathExtension().lastPathComponent : first.name
        case "mol2":
            let mols = try MOL2Parser.parse(url: url)
            guard let first = mols.first, !first.atoms.isEmpty else {
                throw ConsoleError("no valid molecule found in \(url.lastPathComponent)")
            }
            atoms = first.atoms; bonds = first.bonds; name = first.name.isEmpty ? url.deletingPathExtension().lastPathComponent : first.name
        case "pdb":
            let parsed = try PDBParser.parse(url: url)
            guard let molData = parsed.ligands.first ?? parsed.protein, !molData.atoms.isEmpty else {
                throw ConsoleError("no atoms found in \(url.lastPathComponent)")
            }
            atoms = molData.atoms; bonds = molData.bonds; name = molData.name.isEmpty ? url.deletingPathExtension().lastPathComponent : molData.name
        default:
            throw ConsoleError("unsupported template format '.\(ext)' (expected sdf, mol, mol2 or pdb)")
        }
        var cfg = TemplateDockingConfig()
        cfg.templateAtoms = atoms
        cfg.templateBonds = bonds
        cfg.templateName = name
        try applyTemplateOptions(inv, to: &cfg)
        vm.docking.templateConfig = cfg
        let heavyCount = cfg.templateAtoms.filter { $0.element != .H }.count
        inv.emit(.success, "Loaded template '\(name)' (\(heavyCount) heavy atoms, mode=\(cfg.mode.rawValue.lowercased()), k=\(DockingSettings.format(cfg.tetherForceConstant)), radius=\(DockingSettings.format(cfg.flatBottomRadius)) Å)")
    }

    private static func runCovalentDock(_ inv: ConsoleInvocation) async throws {
        let vm = inv.viewModel
        try requireProtein(vm)
        guard let protein = vm.molecules.protein else { return }
        guard vm.molecules.ligand != nil else { throw ConsoleError("load or build a ligand first") }
        guard let resSpec = inv.string("residue"), !resSpec.isEmpty else {
            throw ConsoleError("dock covalent requires residue=<spec>, e.g. residue=A:CYS145")
        }
        let resolved = try DockingResidueSpec.resolveAll(resSpec, in: protein)
        guard let firstIdx = resolved.first, protein.residues.indices.contains(firstIdx) else {
            throw ConsoleError("residue '\(resSpec)' not found in protein")
        }
        let res = protein.residues[firstIdx]
        let reactionID = inv.string("reaction")
        let refine = inv.bool("refine") ?? true
        let outcome = try await runPostProcessing {
            try await vm.runCovalentDocking(
                chainID: res.chainID,
                residueSeq: res.sequenceNumber,
                reactionID: reactionID,
                refineComplex: refine
            )
        }
        let distStr = outcome.bondDistance.map { String(format: ", covalent distance %.2f Å", $0) } ?? ""
        inv.emit(.success, "Covalent dock (\(outcome.reactionName) @ \(outcome.targetLabel)): \(outcome.poseCount) pose(s), best \(String(format: "%.2f", outcome.bestEnergy)) kcal/mol\(distStr)")
    }

    private static func loadReceptorEnsembleFiles(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let raw = inv.requiredString("files")
        let tokens = raw.split(whereSeparator: \.isWhitespace).map(String.init)
        var added = 0
        for tok in tokens {
            let url = URL(fileURLWithPath: (tok as NSString).expandingTildeInPath)
            try requireReadable(url)
            if let member = try ReceptorEnsembleLoader.loadSingleFile(url: url) {
                vm.docking.receptorEnsemble.append(member)
                added += 1
            }
        }
        inv.emit(.success, "Added \(added) conformation(s) to receptor ensemble (\(vm.docking.receptorEnsemble.count) total)")
    }

    private static func loadReceptorEnsembleModels(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let url = inv.requiredURL("file")
        try requireReadable(url)
        let members = try ReceptorEnsembleLoader.loadPDBModels(url: url)
        guard !members.isEmpty else { throw ConsoleError("no models found in \(url.lastPathComponent)") }
        vm.docking.receptorEnsemble.append(contentsOf: members)
        inv.emit(.success, "Loaded \(members.count) model(s) from \(url.lastPathComponent) (\(vm.docking.receptorEnsemble.count) total)")
    }

    private static func runReceptorEnsembleDock(_ inv: ConsoleInvocation) async throws {
        let vm = inv.viewModel
        let agg: ReceptorEnsembleAggregation
        switch inv.string("aggregate") ?? "boltzmann" {
        case "best": agg = .best
        case "consensus": agg = .consensus
        default: agg = .boltzmann
        }
        let out = try await runPostProcessing {
            try await vm.runReceptorEnsembleDocking(aggregation: agg)
        }
        inv.emit(.success, "Ensemble docked across \(out.receptors) receptor(s): \(out.totalPoses) poses, \(agg.rawValue.lowercased()) score \(String(format: "%.2f", out.aggregateEnergy)) kcal/mol (best: \(out.bestReceptor))")
    }

    /// Whether a docking run is in progress and what it is doing, for `dock status`.
    private static func dockStatus(_ vm: AppViewModel) -> String {
        let d = vm.docking
        if d.isStoppingDocking { return "Stopping docking…" }
        if d.isBatchDocking {
            return "Batch docking: ligand \(d.batchProgress.current + 1)/\(d.batchProgress.total), generation \(d.dockingGeneration)/\(d.dockingTotalGenerations)"
        }
        if d.isDocking {
            let best = d.dockingBestEnergy.isFinite ? String(format: "best %.2f kcal/mol", d.dockingBestEnergy) : "no pose yet"
            return "Docking \(vm.molecules.ligand?.name ?? "ligand"): generation \(d.dockingGeneration)/\(d.dockingTotalGenerations), \(best)"
        }
        if d.dockingResults.isEmpty { return "Idle — no docking results" }
        return "Idle — \(d.dockingResults.count) poses from the last run (\(ConsoleFormat.seconds(d.dockingDuration)))"
    }

    /// Fails early with an actionable message when the protein, pocket or ligand a run needs is missing.
    private static func requireDockingInputs(_ vm: AppViewModel, needsLigand: Bool) throws {
        try requireProtein(vm)
        if needsLigand, vm.molecules.ligand == nil {
            throw ConsoleError("no active ligand — use 'ligand smiles', 'ligand use' or 'load <file.sdf>'")
        }
        guard vm.docking.selectedPocket != nil else {
            throw ConsoleError("no pocket selected — use 'pocket detect', 'pocket residues' or 'pocket box center=x,y,z'")
        }
        guard !vm.docking.isDocking, !vm.docking.isBatchDocking else {
            throw ConsoleError("a docking run is already in progress ('dock stop' stops it)")
        }
    }

    /// Docks the active ligand with the session settings (plus per-run overrides) and awaits the run to report the best pose.
    private static func dockActiveLigand(_ inv: ConsoleInvocation) async throws {
        let vm = inv.viewModel
        try requireDockingInputs(vm, needsLigand: true)
        try applyDockOptions(inv, keys: inlineDockKeys)
        let config = vm.docking.dockingConfig
        let method = vm.docking.scoringMethod
        inv.emit(.output, "Docking \(vm.molecules.ligand?.name ?? "ligand"): search=\(ConsoleNames.search(config.searchMethod)) "
                 + "scoring=\(ConsoleNames.scoring(method)) "
                 + (config.autoMode ? "budget=auto" : "\(config.populationSize)×\(config.generationsPerRun)×\(config.numRuns)"))
        guard let task = vm.runDocking() else {
            throw ConsoleError("docking needs a protein, a ligand and a pocket")
        }
        let succeeded = await inv.withProgress({ dockingProgressLine(vm) }) { await task.value }
        if task.isCancelled { throw CancellationError() }
        guard succeeded, let best = vm.docking.dockingResults.first else {
            throw ConsoleError("docking produced no valid poses — see the activity log")
        }
        let results = vm.docking.dockingResults
        let clusters = Set(results.map(\.clusterID)).count
        let name = vm.docking.originalDockingLigand?.name ?? vm.molecules.ligand?.name ?? "ligand"
        inv.emit(.success, "Docked \(name): best \(ConsoleFormat.score(best, vm.docking.resultScoringMethod)), \(results.count) poses, "
                 + "\(clusters) clusters in \(ConsoleFormat.seconds(vm.docking.dockingDuration))")
    }

    /// Live status of a single docking run: step, percentage and best score so far.
    private static func dockingProgressLine(_ vm: AppViewModel) -> String? {
        let docking = vm.docking
        guard docking.isDocking else { return nil }
        let progress = DockingProgress(docking)
        var line = "Docking: \(progress.summary) (\(progress.percentText))"
        if docking.dockingBestEnergy.isFinite {
            line += String(format: " · best %.2f kcal/mol", docking.dockingBestEnergy)
        }
        return line
    }

    /// Live status of `dock batch`: which ligand, plus the current run's progress.
    private static func batchProgressLine(_ vm: AppViewModel) -> String? {
        let docking = vm.docking
        guard docking.isBatchDocking, docking.batchProgress.total > 0 else { return nil }
        let ligand = min(docking.batchProgress.current + 1, docking.batchProgress.total)
        var line = "Batch docking ligand \(ligand)/\(docking.batchProgress.total)"
        if docking.isDocking {
            line += " · \(DockingProgress(docking).summary)"
        }
        return line
    }

    /// Live status of `screen`: pipeline phase and completed fraction.
    private static func screeningProgressLine(_ vm: AppViewModel) -> String? {
        let phase: String
        switch vm.docking.screeningState {
        case .preparing: phase = "preparing ligands"
        case .docking: phase = "docking"
        case .reranking: phase = "re-ranking hits"
        case .idle, .complete, .failed: return nil
        }
        let percent = Int((min(max(vm.docking.screeningProgress, 0), 1) * 100).rounded(.down))
        return "Screening: \(phase) (\(percent)%)"
    }

    /// Docks the selected Ligand Database entries one after another and prints the ranking.
    private static func dockBatch(_ inv: ConsoleInvocation) async throws {
        let vm = inv.viewModel
        try requireDockingInputs(vm, needsLigand: false)
        let entries = try batchEntries(inv.string("ligands") ?? "all", in: vm)
        try applyDockOptions(inv, keys: inlineDockKeys)
        let start = Date()
        guard let task = vm.dockEntries(entries) else {
            throw ConsoleError("batch docking could not start — see the activity log")
        }
        await inv.withProgress({ batchProgressLine(vm) }) { await task.value }
        if task.isCancelled { throw CancellationError() }
        let method = vm.docking.batchScoringMethod
        let ranked = vm.docking.batchResults.filter { !$0.results.isEmpty }
        guard let best = ranked.first, let bestPose = best.results.first else {
            throw ConsoleError("batch docking produced no poses — see the activity log")
        }
        inv.emit(.output, batchTable(vm, top: 20))
        inv.emit(.success, "Batch docked \(ranked.count)/\(entries.count) ligands in \(ConsoleFormat.seconds(Date().timeIntervalSince(start))); "
                 + "best \(best.ligandName) \(ConsoleFormat.score(bestPose, method))")
    }

    /// Ligand Database entries selected by `ligands=`: all, prepared, or a comma-separated name list
    /// (a source molecule's enumerated forms stand in for the molecule itself).
    private static func batchEntries(_ selector: String, in vm: AppViewModel) throws -> [LigandEntry] {
        let dockable = vm.ligandDB.entries.filter { !$0.atoms.isEmpty }
        var entries: [LigandEntry]
        switch selector.lowercased() {
        case "all":
            entries = dockable
        case "prepared":
            entries = dockable.filter(\.isPrepared)
        default:
            let names = selector.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            var picked: [LigandEntry] = []
            for name in names {
                let entry = try LigandConsole.resolve(name, in: vm.ligandDB)
                let named = [entry] + LigandConsole.forms(of: entry, in: vm.ligandDB)
                let forms = named.filter { !$0.atoms.isEmpty }
                guard !forms.isEmpty else {
                    throw ConsoleError("'\(named[0].name)' has no 3D coordinates — prepare it first ('ligand prep')")
                }
                picked.append(contentsOf: forms.filter { form in !picked.contains { $0.id == form.id } })
            }
            entries = picked
        }
        // An imported molecule keeps its file coordinates after preparation; once it has been
        // enumerated into forms, those forms are what gets docked, not the raw import as well.
        let enumerated = Set(vm.ligandDB.entries.compactMap(\.parentID))
        entries = entries.filter { !enumerated.contains($0.id) }
        guard !entries.isEmpty else {
            throw ConsoleError(selector.lowercased() == "prepared"
                               ? "no prepared Ligand Database entry — prepare entries first or use ligands=all"
                               : "no Ligand Database entry has 3D coordinates — use 'ligand db import' or 'ligand smiles'")
        }
        return entries
    }

    /// Ranking table of the last batch run, best score first.
    private static func batchTable(_ vm: AppViewModel, top: Int) -> String {
        let method = vm.docking.batchScoringMethod
        let rows = vm.docking.batchResults.prefix(top).enumerated().map { i, entry in
            [
                "\(i + 1)",
                entry.ligandName,
                entry.results.first.map { String(format: "%.2f", $0.energy) } ?? "—",
                "\(entry.results.count)",
                "\(Set(entry.results.map(\.clusterID)).count)"
            ]
        }
        return ConsoleTable.render(["Rank", "Ligand", method.unitLabel, "Poses", "Clusters"], rows, rightAligned: [0, 2, 3, 4])
    }

    // MARK: results

    /// `results`: the ranked poses of the last run, one pose in detail, clusters and the batch ranking.
    private static func resultsCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "results",
            summary: "Ranked docking poses, per-pose score breakdown, clusters and batch ranking",
            category: .docking,
            forms: [
                ConsoleForm(path: [], summary: "Table of the best poses with score terms (ranks are those of 'results show' and 'pose show')",
                            options: [ConsoleParameter(name: "top", type: .int, summary: "Number of rows (default 10)"),
                                      ConsoleParameter(name: "sort", type: .choice(["score", "cluster", "rmsd"]),
                                                       summary: "score (default), cluster = best pose of each cluster, rmsd = closest to the input pose"),
                                      ConsoleParameter(name: "cluster", type: .int, summary: "Only the poses of this cluster",
                                                       completion: .cluster)]) { inv in
                    try listResults(inv)
                },
                ConsoleForm(path: ["show"], summary: "Everything known about one pose: score terms, strain, pocket interaction, GFN2-xTB, validity",
                            arguments: [ConsoleParameter(name: "n", type: .int, summary: "1-based rank from 'results'",
                                                         completion: .pose())]) { inv in
                    try showResult(inv)
                },
                ConsoleForm(path: ["clusters"], summary: "Binding-mode clusters (2 Å RMSD leader clustering) with their best and mean scores") { inv in
                    try listClusters(inv)
                },
                ConsoleForm(path: ["compare"], summary: "Multi-pose comparison: pairwise heavy-atom RMSD matrix and per-residue interaction matrix",
                            options: [
                                ConsoleParameter(name: "poses", type: .string, summary: "Comma-separated 1-based pose ranks (e.g. 1,2,3,5); default top=N",
                                                 completion: .pose(commaSeparated: true)),
                                ConsoleParameter(name: "top", type: .int, summary: "Number of top poses when poses= is omitted (default 5)"),
                                ConsoleParameter(name: "mode", type: .choice(["all", "rmsd", "interactions"]), summary: "Output sections: all (default), rmsd, or interactions")
                            ]) { inv in
                    try compareResults(inv)
                },
                ConsoleForm(path: ["batch"], summary: "Ranking of the last 'dock batch' run",
                            options: [ConsoleParameter(name: "top", type: .int, summary: "Number of ligands (default 20)")]) { inv in
                    guard !inv.viewModel.docking.batchResults.isEmpty else {
                        throw ConsoleError("no batch results — run 'dock batch'")
                    }
                    inv.emit(.output, batchTable(inv.viewModel, top: max(1, inv.int("top") ?? 20)))
                }
            ],
            examples: ["results", "results top=25", "results sort=cluster", "results sort=rmsd top=5", "results cluster=0",
                       "results show 1", "results clusters", "results compare top=5", "results compare poses=1,2,4 mode=rmsd",
                       "results batch top=50"]
        )
    }

    private static func requireResults(_ vm: AppViewModel) throws -> [DockingResult] {
        let results = vm.docking.dockingResults
        guard !results.isEmpty else { throw ConsoleError("no docking results — run 'dock'") }
        return results
    }

    /// Prints the top poses, sorted and optionally restricted to cluster representatives.
    private static func listResults(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let results = try requireResults(vm)
        let top = max(1, inv.int("top") ?? 10)
        let reference = vm.inputPoseReference
        var ranked = Array(results.enumerated())
        if let cluster = inv.int("cluster") {
            ranked = ranked.filter { $0.element.clusterID == cluster }
            guard !ranked.isEmpty else {
                let ids = Set(results.map(\.clusterID)).sorted().map(String.init).joined(separator: ", ")
                throw ConsoleError("no cluster \(cluster) — clusters: \(ids)")
            }
        }
        switch inv.string("sort") ?? "score" {
        case "cluster":
            var seen = Set<Int>()
            ranked = ranked.filter { seen.insert($0.element.clusterID).inserted }
        case "rmsd":
            guard let reference else {
                throw ConsoleError("sort=rmsd needs a placed input pose of the docked ligand (none after a project load or batch, or when the ligand was built from SMILES or a prepared conformer)")
            }
            ranked.sort { (rmsd($0.element, reference) ?? .infinity) < (rmsd($1.element, reference) ?? .infinity) }
        default:
            break
        }
        let method = vm.docking.resultScoringMethod
        let name = vm.docking.originalDockingLigand?.name ?? vm.molecules.ligand?.name ?? "ligand"
        inv.emit(.output, "\(name) — \(results.count) poses, \(Set(results.map(\.clusterID)).count) clusters (\(ConsoleNames.scoring(method))):\n"
                 + posesTable(Array(ranked.prefix(top)), method: method, reference: reference))
    }

    /// Shared pose table (score, cluster, RMSD to the input pose, score terms, strain, validity).
    private static func posesTable(_ rows: [(offset: Int, element: DockingResult)], method: ScoringMethod,
                                   reference: [SIMD3<Float>]?) -> String {
        let f = { (value: Float) in String(format: "%.2f", value) }
        let rmsdText = { (r: DockingResult) in reference.flatMap { rmsd(r, $0) }.map { String(format: "%.2f", $0) } ?? "—" }
        let valid = { (r: DockingResult) in r.validity.map { $0.passed ? "ok" : "fail" } ?? "—" }
        if method == .drusML1 {
            let cells = rows.map { i, r in
                ["\(i + 1)", f(r.energy), r.siteRankDelta.map(f) ?? "—", "\(r.clusterID)", rmsdText(r), valid(r)]
            }
            return ConsoleTable.render(["Rank", "kcal/mol", "Pose Δ", "Cluster", "RMSD", "Valid"],
                                       cells, rightAligned: [0, 1, 2, 3, 4])
        }
        let cells = rows.map { i, r in
            ["\(i + 1)", f(r.energy), "\(r.clusterID)", rmsdText(r),
             f(r.stericEnergy), f(r.hydrophobicEnergy), f(r.hbondEnergy), f(r.torsionPenalty), f(r.intraAndOtherEnergy),
             r.strainEnergy.map(f) ?? "—", valid(r)]
        }
        return ConsoleTable.render(
            ["Rank", "kcal/mol", "Cluster", "RMSD", "Steric", "Hydroph", "HBond", "Torsion", "Other", "Strain", "Valid"],
            cells, rightAligned: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        )
    }

    /// Multi-pose comparison: pairwise heavy-atom RMSD matrix and per-residue interaction presence.
    private static func compareResults(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let results = try requireResults(vm)
        let indices: [Int]
        if let spec = inv.string("poses") {
            let parsed = try spec.split(separator: ",").map { token -> Int in
                guard let rank = Int(token.trimmingCharacters(in: .whitespaces)),
                      results.indices.contains(rank - 1) else {
                    throw ConsoleError("invalid pose rank '\(token)' (1...\(results.count))")
                }
                return rank - 1
            }
            var seen = Set<Int>()
            indices = parsed.filter { seen.insert($0).inserted }
        } else {
            let top = min(max(1, inv.int("top") ?? 5), results.count)
            indices = Array(0..<top)
        }
        guard !indices.isEmpty else { throw ConsoleError("no poses selected") }

        let mode = inv.string("mode") ?? "all"
        var sections: [String] = []

        if mode == "all" || mode == "rmsd" {
            if indices.count < 2 {
                sections.append("Pairwise RMSD (Å): need at least 2 poses (\(indices.count) available)")
            } else {
                let matrix = vm.computePairwiseRMSD(indices: indices)
                if matrix.isEmpty {
                    sections.append("Pairwise RMSD (Å): unavailable (poses lack matching transformed heavy-atom coordinates)")
                } else {
                    let headers = ["Pose"] + indices.map { "#\($0 + 1)" }
                    let rows = indices.enumerated().map { rIdx, poseIdx -> [String] in
                        ["#\(poseIdx + 1)"] + matrix[rIdx].map { String(format: "%.2f", $0) }
                    }
                    sections.append("Pairwise Heavy-Atom RMSD (Å):\n" + ConsoleTable.render(
                        headers, rows, rightAligned: Set(1..<headers.count)
                    ))
                }
            }
        }

        if mode == "all" || mode == "interactions" {
            var resOrder: [String] = []
            var resSet = Set<String>()
            var perPose: [[String: Set<String>]] = []
            for idx in indices {
                var map: [String: Set<String>] = [:]
                if let placement = vm.ligandPlacement(pose: idx) {
                    for (inter, protAtom) in vm.interactions(of: placement, allTypes: true) {
                        let ch = protAtom.chainID.isEmpty ? "_" : protAtom.chainID
                        let key = "\(ch):\(protAtom.residueName)\(protAtom.residueSeq)"
                        if resSet.insert(key).inserted { resOrder.append(key) }
                        map[key, default: []].insert(inter.type.label)
                    }
                }
                perPose.append(map)
            }
            if resOrder.isEmpty {
                sections.append("Per-Residue Interactions: none detected")
            } else {
                let headers = ["Residue"] + indices.map { "#\($0 + 1)" }
                let rows = resOrder.map { resKey -> [String] in
                    [resKey] + perPose.map { map in
                        guard let types = map[resKey], !types.isEmpty else { return "·" }
                        return types.sorted().joined(separator: "/")
                    }
                }
                sections.append("Per-Residue Interactions:\n" + ConsoleTable.render(headers, rows))
            }
        }

        inv.emit(.output, sections.joined(separator: "\n\n"))
    }

    /// Everything known about one pose: every score term, ML and refinement annotations, cluster and validity.
    private static func showResult(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let results = try requireResults(vm)
        let n = inv.requiredInt("n")
        guard results.indices.contains(n - 1) else { throw ConsoleError("no pose #\(n) — \(results.count) available") }
        let r = results[n - 1]
        let method = vm.docking.resultScoringMethod
        let f = { (value: Float) in String(format: "%.2f", value) }
        var rows: [[String]] = []
        rows.append(["Score", "\(ConsoleFormat.score(r, method))  (rank \(n)/\(results.count), cluster \(r.clusterID), member \(r.clusterRank + 1))"])
        if method == .drusML1 {
            rows.append(["Prediction", "Receptor–ligand interaction after pocket relaxation"])
        } else {
            rows.append(["Steric", f(r.stericEnergy) + " kcal/mol  (gauss + repulsion)"])
            rows.append(["Hydrophobic", f(r.hydrophobicEnergy) + " kcal/mol"])
            rows.append(["H-bond", f(r.hbondEnergy) + " kcal/mol"])
            rows.append(["Torsion", f(r.torsionPenalty) + " kcal/mol  (rotatable-bond entropy)"])
            rows.append(["Intra/other", f(r.intraAndOtherEnergy) + " kcal/mol  (ligand internal, box/constraint penalties, corrections)"])
            if r.drusinaCorrection != 0 { rows.append(["Drusina corr.", f(r.drusinaCorrection) + " kcal/mol  (π, halogen, metal, salt-bridge terms)"]) }
        }
        if r.constraintPenalty != 0 { rows.append(["Constraints", f(r.constraintPenalty) + " kcal/mol penalty"]) }
        if let delta = r.siteRankDelta {
            rows.append(["\(method.shortLabel) pose ranking", String(format: "Δ %.4f from first pose (relative cost)", delta)])
        }
        rows.append(["Strain", r.strainEnergy.map { f($0) + " kcal/mol (MMFF94 docked − relaxed)" } ?? "not computed ('strain')"])
        rows.append(["Pocket interaction", r.refinementEnergy.map { f($0) + " kcal/mol (annotation)" } ?? "not refined ('refine openmm' or 'refine complex')"])
        if let gbwsa = r.gbwsaEnergy {
            rows.append(["GBVI/WSA dG", f(gbwsa) + " kcal/mol (OBC-II GBSA complex binding score)"])
        }
        if let modelID = r.receptorModelID {
            rows.append(["Receptor model", modelID])
        }
        if let energy = r.gfn2Energy {
            var text = String(format: "%.1f kcal/mol total", energy)
            if let dispersion = r.gfn2DispersionEnergy { text += ", D4 " + f(dispersion) }
            if let solvation = r.gfn2SolvationEnergy { text += ", solvation " + f(solvation) }
            if let converged = r.gfn2Converged { text += converged ? ", converged" : ", not converged" }
            if let steps = r.gfn2OptSteps { text += " in \(steps) steps" }
            rows.append(["GFN2-xTB", text])
        } else {
            rows.append(["GFN2-xTB", "not refined ('refine gfn2')"])
        }
        if let reference = vm.inputPoseReference, let value = rmsd(r, reference) {
            rows.append(["RMSD", String(format: "%.2f Å to the input pose", value)])
        }
        if let form = r.formLabel {
            rows.append(["Form", form + (r.formPopulation.map { String(format: " (%.0f%% population)", $0 * 100) } ?? "")])
        }
        if let validity = r.validity {
            rows.append(["Validity", validity.passed ? "passed all PoseBusters-style checks" : "FAILED: " + validity.failures.joined(separator: ", ")])
            var geometry = String(format: "worst bond ratio %.2f", validity.worstBondRatio)
            if validity.minProteinDistance < .greatestFiniteMagnitude {
                geometry += String(format: ", closest protein atom %.2f Å", validity.minProteinDistance)
            }
            if validity.minInternalDistance < .greatestFiniteMagnitude {
                geometry += String(format: ", closest internal pair %.2f Å", validity.minInternalDistance)
            }
            rows.append(["Geometry", geometry])
        } else {
            rows.append(["Validity", "not checked"])
        }
        if !r.transformedAtomPositions.isEmpty {
            let centroid = r.transformedAtomPositions.reduce(SIMD3<Float>.zero, +) / Float(r.transformedAtomPositions.count)
            rows.append(["Centroid", ConsoleFormat.vector(centroid) + " Å"])
        }
        rows.append(["Torsions", "\(r.pose.torsions.count) rotatable bond(s)" + (r.pose.chiAngles.isEmpty ? "" : ", \(r.pose.chiAngles.count) receptor chi angle(s)")])
        rows.append(["Generation", "\(r.generation)"])
        let name = vm.docking.originalDockingLigand?.name ?? vm.molecules.ligand?.name ?? "ligand"
        inv.emit(.output, "Pose #\(n) — \(name)\n" + rows.map { "  " + $0[0].padding(toLength: 14, withPad: " ", startingAt: 0) + $0[1] }.joined(separator: "\n"))
    }

    /// One row per pose cluster: size, best rank, best and mean score, RMSD of its representative.
    private static func listClusters(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let results = try requireResults(vm)
        let method = vm.docking.resultScoringMethod
        let reference = vm.inputPoseReference
        var order: [Int] = []
        var members: [Int: [(rank: Int, result: DockingResult)]] = [:]
        for (i, r) in results.enumerated() {
            if members[r.clusterID] == nil { order.append(r.clusterID) }
            members[r.clusterID, default: []].append((i + 1, r))
        }
        let rows = order.map { id -> [String] in
            let group = members[id] ?? []
            let scores = group.map { $0.result.energy }
            let best = group[0]
            return [
                "\(id)", "\(group.count)", "\(best.rank)",
                String(format: "%.2f", best.result.energy),
                String(format: "%.2f", scores.reduce(0, +) / Float(max(scores.count, 1))),
                reference.flatMap { rmsd(best.result, $0) }.map { String(format: "%.2f", $0) } ?? "—"
            ]
        }
        inv.emit(.output, ConsoleTable.render(["Cluster", "Poses", "Best rank", "Best \(method.unitLabel)", "Mean", "RMSD"],
                                              rows, rightAligned: [0, 1, 2, 3, 4, 5]))
    }

    /// Heavy-atom positions of the docked ligand's input pose (the crystal pose when redocking).

    /// Heavy-atom RMSD of a pose to `reference` (same atom order, no symmetry correction).
    private static func rmsd(_ result: DockingResult, _ reference: [SIMD3<Float>]) -> Float? {
        let positions = result.transformedAtomPositions
        guard positions.count == reference.count, !positions.isEmpty else { return nil }
        let sum = zip(positions, reference).reduce(Float(0)) { $0 + simd_distance_squared($1.0, $1.1) }
        return sqrt(sum / Float(positions.count))
    }

    // MARK: pose

    /// `pose`: shows one docked pose in the 3D view as the active ligand.
    private static func poseCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "pose",
            summary: "Show a docked pose in the 3D view",
            category: .docking,
            forms: [
                ConsoleForm(path: ["show"], summary: "Display pose n with its interactions",
                            arguments: [ConsoleParameter(name: "n", type: .int, summary: "1-based rank from 'results'", completion: .pose())],
                            isGUIOnly: true) { inv in
                    let vm = inv.viewModel
                    let index = inv.requiredInt("n") - 1
                    guard vm.docking.dockingResults.indices.contains(index) else {
                        throw ConsoleError("no pose #\(index + 1) — \(vm.docking.dockingResults.count) available")
                    }
                    vm.showDockingPose(at: index)
                    inv.emit(.success, "Showing pose #\(index + 1): \(ConsoleFormat.score(vm.docking.dockingResults[index], vm.docking.resultScoringMethod)), \(vm.docking.currentInteractions.count) interactions")
                }
            ],
            examples: ["pose show 1"]
        )
    }

    // MARK: screen

    /// `screen`: virtual screening of a SMILES or SDF library, its hits, and cancellation.
    private static func screenCommand() -> ConsoleCommand {
        let defaults = VirtualScreeningPipeline.ScreeningConfig()
        let options = [
            ConsoleParameter(name: "max", type: .int, summary: "Screen at most this many molecules (default \(defaults.maxMolecules))"),
            ConsoleParameter(name: "max-rotatable", type: .int, summary: "Skip molecules with more rotatable bonds (default \(defaults.maxRotatableBonds))"),
            ConsoleParameter(name: "grid-spacing", type: .float, summary: "Grid spacing in Å (default \(DockingSettings.format(defaults.gridSpacing)), coarser than 'dock')"),
            ConsoleParameter(name: "prescreen-poses", type: .int, summary: "Rigid poses per ligand in the batched Metal prescreen (default \(defaults.batchedPosesPerLigand), min 16)"),
            ConsoleParameter(name: "shortlist", type: .float, summary: "Fraction of prescreened ligands docked with the GA (default \(DockingSettings.format(defaults.gaRefinementFraction)))"),
            ConsoleParameter(name: "shortlist-min", type: .int, summary: "Always GA-dock at least this many ligands (default \(defaults.minimumGARefinementCount))"),
            ConsoleParameter(name: "shortlist-max", type: .int, summary: "Never GA-dock more than this many ligands (default \(defaults.gaRefinementMaxLigands))"),
            ConsoleParameter(name: "population", type: .int, summary: "GA population per ligand (default \(defaults.populationSize), min 20)"),
            ConsoleParameter(name: "generations", type: .int, summary: "GA generations per ligand (default \(defaults.numGenerations), min 10)"),
            ConsoleParameter(name: "strain", type: .bool, summary: "MMFF94 strain penalty on hits (default \(defaults.applyStrainPenalty ? "on" : "off"))"),
            ConsoleParameter(name: "openmm-top", type: .int, summary: "Relax the pocket for the top N hits, 0 = off (default \(defaults.openMMRefineTopN))"),
            ConsoleParameter(name: "pocket-refine", type: .choice(PocketRefinement.allCases.map(\.rawValue)),
                             summary: "Pocket relaxation backend (default Metal, with OpenMM fallback)"),
            ConsoleParameter(name: "gfn2-top", type: .int, summary: "GFN2-xTB single-point energy of the top N hits, 0 = off (default \(defaults.gfn2RefineTopN))"),
            ConsoleParameter(name: "admet", type: .bool, summary: "Predict ADMET properties of the top hits when the models are installed (default \(defaults.admetFilter ? "on" : "off"))"),
            ConsoleParameter(name: "top", type: .int, summary: "Hits to print (default 20)")
        ]
        return ConsoleCommand(
            name: "screen",
            summary: "Virtual screening of a SMILES or SDF library against the selected pocket",
            category: .docking,
            forms: [
                ConsoleForm(path: [], summary: "Prepare (RDKit 3D), prescreen, GA-dock a shortlist, refine and rank a library",
                            arguments: [ConsoleParameter(name: "library", type: .path, summary: "Library file (.smi or .sdf)",
                                                         completion: .path(extensions: ["smi", "smiles", "sdf", "mol"]))],
                            options: options) { inv in
                    try await screenLibrary(inv)
                },
                ConsoleForm(path: ["hits"], summary: "Print the hits of the last screening run",
                            options: [ConsoleParameter(name: "top", type: .int, summary: "Hits to print (default 20)")]) { inv in
                    let hits = inv.viewModel.docking.screeningHits
                    guard !hits.isEmpty else { throw ConsoleError("no screening hits — run 'screen <library>'") }
                    inv.emit(.output, hitsTable(hits, top: max(1, inv.int("top") ?? 20)))
                },
                ConsoleForm(path: ["stop"], summary: "Stop a screening run in progress") { inv in
                    guard inv.viewModel.docking.screeningState.isActive else {
                        inv.emit(.output, "No screening run in progress")
                        return
                    }
                    inv.viewModel.cancelScreening()
                    inv.emit(.success, "Screening stopped")
                }
            ],
            examples: ["screen enamine_subset.smi top=50", "screen library.sdf max=5000 shortlist=0.2 openmm-top=50",
                       "screen hits.smi population=80 generations=60 gfn2-top=10 admet=off", "screen hits top=100"]
        )
    }

    /// Screening configuration from the `screen` options, validated.
    private static func screeningConfig(_ inv: ConsoleInvocation) throws -> VirtualScreeningPipeline.ScreeningConfig {
        var config = VirtualScreeningPipeline.ScreeningConfig()
        func count(_ name: String, min lower: Int, _ assign: (Int) -> Void) throws {
            guard let value = inv.int(name) else { return }
            guard value >= lower else { throw ConsoleError("\(name) must be at least \(lower)") }
            assign(value)
        }
        try count("max", min: 1) { config.maxMolecules = $0 }
        try count("max-rotatable", min: 0) { config.maxRotatableBonds = $0 }
        try count("prescreen-poses", min: 16) { config.batchedPosesPerLigand = $0 }
        try count("shortlist-min", min: 1) { config.minimumGARefinementCount = $0 }
        try count("shortlist-max", min: 1) { config.gaRefinementMaxLigands = $0 }
        try count("population", min: 20) { config.populationSize = $0 }
        try count("generations", min: 10) { config.numGenerations = $0 }
        try count("openmm-top", min: 0) { config.openMMRefineTopN = $0 }
        if let method = inv.string("pocket-refine"), let backend = PocketRefinement(rawValue: method) {
            config.pocketRefinement = backend
        }
        try count("gfn2-top", min: 0) { config.gfn2RefineTopN = $0 }
        if let spacing = inv.double("grid-spacing") {
            guard (0.2...1.0).contains(spacing) else { throw ConsoleError("grid-spacing must be between 0.2 and 1 Å") }
            config.gridSpacing = Float(spacing)
        }
        if let fraction = inv.double("shortlist") {
            guard (0...1).contains(fraction) else { throw ConsoleError("shortlist must be a fraction between 0 and 1") }
            config.gaRefinementFraction = Float(fraction)
        }
        if config.minimumGARefinementCount > config.gaRefinementMaxLigands {
            throw ConsoleError("shortlist-min (\(config.minimumGARefinementCount)) exceeds shortlist-max (\(config.gaRefinementMaxLigands))")
        }
        if let strain = inv.bool("strain") { config.applyStrainPenalty = strain }
        if let admet = inv.bool("admet") { config.admetFilter = admet }
        return config
    }

    /// Runs the screening pipeline on a library file and awaits it before printing the hits.
    private static func screenLibrary(_ inv: ConsoleInvocation) async throws {
        let vm = inv.viewModel
        try requireDockingInputs(vm, needsLigand: false)
        guard !vm.docking.screeningState.isActive else {
            throw ConsoleError("a screening run is already in progress ('screen stop' stops it)")
        }
        let config = try screeningConfig(inv)
        let url = inv.requiredURL("library")
        try requireReadable(url)
        let library = try await readLibrary(url)
        guard !library.isEmpty else { throw ConsoleError("no molecules found in \(url.lastPathComponent)") }

        inv.emit(.output, "Screening \(min(library.count, config.maxMolecules)) molecules from \(url.lastPathComponent)…")
        let start = Date()
        guard let task = vm.startScreening(library: library, config: config) else {
            throw ConsoleError("screening could not start — see the activity log")
        }
        await inv.withProgress({ screeningProgressLine(vm) }) { await task.value }
        if case .failed(let reason) = vm.docking.screeningState {
            throw ConsoleError("screening failed: \(reason)")
        }
        let hits = vm.docking.screeningHits
        guard !hits.isEmpty else { throw ConsoleError("screening produced no hits") }

        inv.emit(.output, hitsTable(hits, top: max(1, inv.int("top") ?? 20)))
        inv.emit(.success, "Screened \(library.count) molecules in \(ConsoleFormat.seconds(Date().timeIntervalSince(start))): \(hits.count) hits")
    }

    /// Table of the best screening hits with score and properties.
    private static func hitsTable(_ hits: [VirtualScreeningPipeline.ScreeningHit], top: Int) -> String {
        // A diverged refinement leaves a non-finite energy, which means "no value" here.
        let f = { (value: Float?) in value.flatMap { $0.isFinite ? String(format: "%.2f", $0) : nil } ?? "—" }
        let rows = hits.prefix(top).enumerated().map { i, hit in
            [
                "\(i + 1)",
                hit.name,
                f(hit.bestEnergy),
                f(hit.prescreenEnergy),
                f(hit.strainEnergy),
                f(hit.openMMEnergy),
                hit.gfn2Energy.flatMap { $0.isFinite ? String(format: "%.1f", $0) : nil } ?? "—",
                hit.smiles.count > 40 ? String(hit.smiles.prefix(39)) + "…" : hit.smiles
            ]
        }
        return ConsoleTable.render(["Rank", "Name", "kcal/mol", "Prescreen", "Strain", "OpenMM", "GFN2", "SMILES"],
                                   rows, rightAligned: [0, 2, 3, 4, 5, 6])
    }

    /// (name, SMILES) pairs: `.smi` lines are "SMILES [name]"; SDF molecules use their SMILES
    /// property or a SMILES derived from the connection table.
    private static func readLibrary(_ url: URL) async throws -> [(name: String, smiles: String)] {
        switch url.pathExtension.lowercased() {
        case "sdf", "mol":
            let molecules = try await Task.detached { try SDFParser.parse(url: url) }.value
            return molecules.enumerated().compactMap { i, molecule in
                guard let smiles = molecule.smiles ?? RDKitBridge.atomsBondsToSMILES(atoms: molecule.atoms, bonds: molecule.bonds) else {
                    return nil
                }
                return (molecule.name.isEmpty ? "Mol_\(i + 1)" : molecule.name, smiles)
            }
        case "smi", "smiles", "txt":
            let content = try String(contentsOf: url, encoding: .utf8)
            return content.components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty && !$0.hasPrefix("#") }
                .enumerated()
                .map { i, line in
                    let parts = line.split(maxSplits: 1, whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
                    return (parts.count > 1 ? parts[1].trimmingCharacters(in: .whitespaces) : "Mol_\(i + 1)", parts[0])
                }
        default:
            throw ConsoleError("unsupported library '.\(url.pathExtension)' (expected smi or sdf)")
        }
    }
}
