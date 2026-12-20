// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - interactions, contacts, rmsd, fingerprint, validity
//
// Pose analysis. Every command works on a docked pose (`pose=N`, the 1-based rank of
// 'results'; pose 1 by default) or, with `ligand=on` or before any docking, on the loaded
// ligand where it stands — e.g. the co-crystallised ligand of a fetched complex.

extension DruseInterpreter {

    /// Registry entry: pose analysis commands.
    static func analysisCommands() -> [ConsoleCommand] {
        [
            interactionsCommand(), contactsCommand(), rmsdCommand(), fingerprintCommand(), validityCommand(),
            breakdownCommand(), bupaCommand(), complementarityCommand(),
            enrichmentCommand(), consensusCommand(), diverseCommand(), crossdockCommand()
        ]
    }

    // MARK: Pose selection

    private static let poseOption = ConsoleParameter(name: "pose", type: .int, summary: "Docked pose to analyse, 1-based rank from 'results' (default 1)",
                                                     completion: .pose())
    private static let ligandOption = ConsoleParameter(name: "ligand", type: .bool,
                                                       summary: "Analyse the loaded ligand where it stands (e.g. the crystal ligand) instead of a docked pose")
    private static let topOption = { (fallback: Int) in
        ConsoleParameter(name: "top", type: .int, summary: "Number of best-ranked poses (default \(fallback))")
    }

    /// The placement a pose-analysis command addresses: `pose=N`, the loaded ligand with
    /// `ligand=on`, otherwise pose 1 — or the loaded ligand when nothing has been docked.
    private static func analysedPlacement(_ inv: ConsoleInvocation) throws -> AppViewModel.LigandPlacement {
        let vm = inv.viewModel
        _ = try loadedProtein(vm)
        if inv.bool("ligand") == true {
            if inv.has("pose") { throw ConsoleError("use either pose= or ligand=on, not both") }
            guard let placement = vm.ligandPlacement(pose: nil) else { throw ConsoleError("no ligand loaded") }
            return placement
        }
        let results = vm.docking.dockingResults
        guard let rank = inv.int("pose") ?? (results.isEmpty ? nil : 1) else {
            guard let placement = vm.ligandPlacement(pose: nil) else {
                throw ConsoleError("no docking results and no ligand loaded — run 'dock' or load a ligand")
            }
            return placement
        }
        guard let placement = vm.ligandPlacement(pose: rank - 1) else {
            throw ConsoleError(results.isEmpty ? "no docking results — run 'dock' first (or use ligand=on)"
                               : "no pose #\(rank) — \(results.count) available")
        }
        return placement
    }

    /// The first `top` result indices, validated.
    private static func topPoseIndices(_ inv: ConsoleInvocation, default fallback: Int) throws -> [Int] {
        let results = inv.viewModel.docking.dockingResults
        guard !results.isEmpty else { throw ConsoleError("no docking results — run 'dock' first") }
        let top = inv.int("top") ?? fallback
        guard top >= 1 else { throw ConsoleError("top must be at least 1") }
        return Array(0..<min(top, results.count))
    }

    /// PDB atom name, or element + 1-based index for unnamed ligand atoms.
    private static func atomLabel(_ atom: Atom, index: Int) -> String {
        let name = atom.name.trimmingCharacters(in: .whitespaces)
        return name.isEmpty ? "\(atom.element.symbol)\(index + 1)" : name
    }

    /// "A:ASP25" for the residue a protein atom belongs to.
    private static func proteinResidueLabel(_ atom: Atom) -> String {
        "\(atom.chainID):\(atom.residueName)\(atom.residueSeq)"
    }

    // MARK: Interaction type names

    /// Console spellings of `MolecularInteraction.InteractionType`, and the short codes used
    /// in fingerprint tables.
    private static let interactionNames: [(name: String, code: String, type: MolecularInteraction.InteractionType)] = [
        ("hbond", "HB", .hbond), ("hydrophobic", "HY", .hydrophobic), ("salt-bridge", "SB", .saltBridge),
        ("pi-stack", "PS", .piStack), ("pi-cation", "PC", .piCation), ("halogen", "XB", .halogen),
        ("metal", "MC", .metalCoord), ("ch-pi", "CP", .chPi), ("amide-pi", "AP", .amideStack), ("chalcogen", "CB", .chalcogen)
    ]

    /// Console spelling of an interaction type.
    private static func interactionName(_ type: MolecularInteraction.InteractionType) -> String {
        interactionNames.first { $0.type == type }?.name ?? type.label
    }

    /// Two-letter fingerprint code of an interaction type.
    private static func interactionCode(_ type: MolecularInteraction.InteractionType) -> String {
        interactionNames.first { $0.type == type }?.code ?? "?"
    }

    private static let allTypesOption = ConsoleParameter(
        name: "all", type: .bool,
        summary: "Report every interaction type, not only those the active scoring function accounts for (default off)")

    // MARK: interactions

    /// `interactions`: the interaction list of the Results step for any pose.
    private static func interactionsCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "interactions",
            summary: "Protein–ligand interactions of a pose: type, residue, atoms and distance",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "List the interactions of a pose (or the loaded ligand), grouped by type",
                            options: [
                                poseOption, ligandOption,
                                ConsoleParameter(name: "type", type: .choice(interactionNames.map(\.name)), summary: "Only this interaction type"),
                                allTypesOption
                            ]) { inv in
                    try listInteractions(inv)
                },
                ConsoleForm(path: ["diagram"], summary: "Write the 2D interaction diagram of a pose (or the loaded ligand) as PNG, PDF or SVG",
                            arguments: [ConsoleParameter(name: "file", type: .path, summary: "Output file (.png, .pdf or .svg)",
                                                         completion: .path(extensions: ["png", "pdf", "svg"]))],
                            options: [poseOption, ligandOption, allTypesOption]) { inv in
                    try writeInteractionDiagram(inv)
                }
            ],
            examples: ["interactions", "interactions pose=3", "interactions type=hbond", "interactions ligand=on all=on",
                       "interactions diagram out/pose1.png", "interactions diagram out/crystal.svg ligand=on all=on"]
        )
    }

    /// Writes the figure the Interaction Diagram window exports: the diagram on white paper with its legend.
    private static func writeInteractionDiagram(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let url = inv.requiredURL("file")
        let format: InteractionDiagramView.ExportFormat
        switch url.pathExtension.lowercased() {
        case "png": format = .png
        case "pdf": format = .pdf
        case "svg": format = .svg
        default: throw ConsoleError("cannot write a diagram as '.\(url.pathExtension)' — use .png, .pdf or .svg")
        }
        let placement = try analysedPlacement(inv)
        let protein = try loadedProtein(vm)
        var atoms = placement.atoms
        for (i, position) in placement.positions.enumerated() where atoms.indices.contains(i) { atoms[i].position = position }
        let contacts = vm.interactions(of: placement, allTypes: inv.bool("all") ?? false).map(\.interaction)
        guard let coords = ligandDepiction(smiles: vm.molecules.ligand?.smiles, atoms: atoms, bonds: placement.bonds),
              let scene = buildDiagramScene(coords: coords, interactions: contacts, ligandAtoms: atoms,
                                            proteinAtoms: protein.atoms.filter { $0.element != .H },
                                            proteinHydrogens: protein.atoms.filter { $0.element == .H }) else {
            throw ConsoleError("RDKit could not lay \(placement.label) out in 2D — load the ligand from SMILES or an SDF with bond orders")
        }
        let data = try InteractionDiagramView.exportData(scene, as: format)
        try writeFile(url) { try data.write(to: url, options: .atomic) }
        inv.emit(.success, "Wrote the interaction diagram of \(placement.label) (\(scene.residues.count) residues, \(contacts.count) interactions) to \(url.path)")
    }

    /// Prints the interactions of the addressed placement, sorted by type then distance, with a per-type summary.
    private static func listInteractions(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let placement = try analysedPlacement(inv)
        let allTypes = inv.bool("all") ?? false
        if !allTypes, vm.docking.resultScoringMethod.accountedInteractionTypes.isEmpty {
            throw ConsoleError("the \(ConsoleNames.scoring(vm.docking.resultScoringMethod)) scoring function has no per-interaction terms — add all=on")
        }
        let wanted = inv.string("type").flatMap { name in interactionNames.first { $0.name == name }?.type }
        let found = vm.interactions(of: placement, allTypes: allTypes)
            .filter { wanted == nil || $0.interaction.type == wanted }
            .sorted { ($0.interaction.type.rawValue, $0.interaction.distance) < ($1.interaction.type.rawValue, $1.interaction.distance) }
        guard !found.isEmpty else {
            inv.emit(.output, "No \(inv.string("type") ?? "") interactions for \(placement.label)"
                     + (allTypes ? "" : " (types counted by \(ConsoleNames.scoring(vm.docking.resultScoringMethod)); all=on shows every type)"))
            return
        }
        let rows = found.map { item -> [String] in
            let ligandIndex = item.interaction.ligandAtomIndex
            let ligandAtom = placement.atoms.indices.contains(ligandIndex)
                ? atomLabel(placement.atoms[ligandIndex], index: ligandIndex) : "ring"
            return [interactionName(item.interaction.type), ligandAtom, proteinResidueLabel(item.proteinAtom),
                    item.proteinAtom.name.trimmingCharacters(in: .whitespaces), String(format: "%.2f", item.interaction.distance)]
        }
        inv.emit(.output, ConsoleTable.render(["Type", "Ligand", "Residue", "Atom", "Å"], rows, rightAligned: [4]))
        var counts: [MolecularInteraction.InteractionType: Int] = [:]
        for item in found { counts[item.interaction.type, default: 0] += 1 }
        let residues = Set(found.map { proteinResidueLabel($0.proteinAtom) }).count
        let summary = counts.sorted { $0.key.rawValue < $1.key.rawValue }.map { "\($0.value) \(interactionName($0.key))" }
        inv.emit(.output, "\(placement.label): \(found.count) interactions with \(residues) residues — " + summary.joined(separator: ", "))
    }

    // MARK: contacts

    /// `contacts`: distance-based residue contacts, independent of interaction typing.
    private static func contactsCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "contacts",
            summary: "Residues in contact with a pose: closest distance and number of atom pairs",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Protein residues with a heavy atom within the cutoff of the ligand's heavy atoms",
                            options: [poseOption, ligandOption,
                                      ConsoleParameter(name: "cutoff", type: .float, summary: "Contact distance in Å (default 4)")]) { inv in
                    try listContacts(inv)
                }
            ],
            examples: ["contacts", "contacts pose=2 cutoff=4.5", "contacts ligand=on cutoff=3.5"]
        )
    }

    /// Prints residues within the cutoff of the placement's heavy atoms, closest first.
    private static func listContacts(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let placement = try analysedPlacement(inv)
        let protein = try loadedProtein(vm)
        let cutoff = Float(inv.double("cutoff") ?? 4)
        guard cutoff > 0, cutoff <= 15 else { throw ConsoleError("cutoff must be between 0 and 15 Å") }
        let cutoffSq = cutoff * cutoff

        /// Closest distance and number of atom pairs between the pose and one residue.
        struct Contact {
            var closest: Float = .greatestFiniteMagnitude
            var pairs = 0
            var ligandAtom = ""
            var proteinAtom = ""
        }
        var contacts: [Int: Contact] = [:]
        for (residueIndex, residue) in protein.residues.enumerated() {
            for atomIndex in residue.atomIndices where atomIndex < protein.atoms.count {
                let atom = protein.atoms[atomIndex]
                guard atom.element != .H else { continue }
                for (ligandIndex, position) in placement.positions.enumerated() {
                    let distanceSq = simd_distance_squared(atom.position, position)
                    guard distanceSq <= cutoffSq else { continue }
                    var contact = contacts[residueIndex, default: Contact()]
                    contact.pairs += 1
                    let distance = distanceSq.squareRoot()
                    if distance < contact.closest {
                        contact.closest = distance
                        contact.ligandAtom = atomLabel(placement.atoms[ligandIndex], index: ligandIndex)
                        contact.proteinAtom = atom.name.trimmingCharacters(in: .whitespaces)
                    }
                    contacts[residueIndex] = contact
                }
            }
        }
        guard !contacts.isEmpty else {
            inv.emit(.output, "No residue within \(String(format: "%.1f", cutoff)) Å of \(placement.label)")
            return
        }
        let rows = contacts.sorted { $0.value.closest < $1.value.closest }.map { index, contact -> [String] in
            [residueLabel(protein.residues[index]), String(format: "%.2f", contact.closest),
             "\(contact.ligandAtom)–\(contact.proteinAtom)", "\(contact.pairs)"]
        }
        inv.emit(.output, ConsoleTable.render(["Residue", "Closest Å", "Atoms", "Pairs"], rows, rightAligned: [1, 3]))
        inv.emit(.output, "\(contacts.count) residues within \(String(format: "%.1f", cutoff)) Å of \(placement.label)")
    }

    // MARK: rmsd

    /// `rmsd`: pose–pose RMSD, the pairwise matrix of the multi-pose analysis, and RMSD to the input ligand.
    private static func rmsdCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "rmsd",
            summary: "Heavy-atom RMSD between poses, or of each pose against the input ligand",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "RMSD between two docked poses",
                            arguments: [ConsoleParameter(name: "a", type: .int, summary: "First pose (1-based rank)", completion: .pose()),
                                        ConsoleParameter(name: "b", type: .int, summary: "Second pose (1-based rank)", completion: .pose())]) { inv in
                    let vm = inv.viewModel
                    let a = inv.requiredInt("a"), b = inv.requiredInt("b")
                    let count = vm.docking.dockingResults.count
                    guard count > 0 else { throw ConsoleError("no docking results — run 'dock' first") }
                    for rank in [a, b] where !(1...count).contains(rank) {
                        throw ConsoleError("no pose #\(rank) — \(count) available")
                    }
                    let matrix = vm.computePairwiseRMSD(indices: [a - 1, b - 1])
                    guard matrix.count == 2 else { throw ConsoleError("these poses have no comparable coordinates") }
                    inv.emit(.output, String(format: "RMSD pose %d – pose %d: %.2f Å", a, b, matrix[0][1]))
                },
                ConsoleForm(path: ["matrix"], summary: "Pairwise RMSD matrix of the best poses", options: [topOption(5)]) { inv in
                    let vm = inv.viewModel
                    let indices = try topPoseIndices(inv, default: 5)
                    let matrix = vm.computePairwiseRMSD(indices: indices)
                    guard matrix.count == indices.count else { throw ConsoleError("the poses have no comparable coordinates") }
                    let rows = indices.enumerated().map { i, index -> [String] in
                        ["\(index + 1)"] + matrix[i].enumerated().map { j, value in i == j ? "—" : String(format: "%.2f", value) }
                    }
                    inv.emit(.output, ConsoleTable.render(["Pose"] + indices.map { "\($0 + 1)" }, rows,
                                                          rightAligned: Set(0...indices.count)))
                },
                ConsoleForm(path: ["reference"], summary: "RMSD of each pose against the input ligand coordinates (redocking RMSD for a crystal ligand)",
                            options: [topOption(10)]) { inv in
                    let vm = inv.viewModel
                    let indices = try topPoseIndices(inv, default: 10)
                    let method = vm.docking.resultScoringMethod
                    let rows = indices.map { index -> [String] in
                        let rmsd = vm.rmsdToInputLigand(pose: index)
                        return ["\(index + 1)", ConsoleFormat.score(vm.docking.dockingResults[index], method),
                                rmsd.map { String(format: "%.2f", $0) } ?? "—", rmsd.map { $0 <= 2 ? "yes" : "" } ?? ""]
                    }
                    guard rows.contains(where: { $0[2] != "—" }) else {
                        throw ConsoleError("no pose is comparable with the input ligand (different atoms)")
                    }
                    inv.emit(.output, ConsoleTable.render(["Pose", "Score", "RMSD Å", "≤ 2 Å"], rows, rightAligned: [0, 1, 2]))
                }
            ],
            examples: ["rmsd 1 2", "rmsd matrix top=3", "rmsd reference top=5"]
        )
    }

    // MARK: fingerprint

    /// `fingerprint`: the multi-pose interaction fingerprint as a residue × pose table.
    private static func fingerprintCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "fingerprint",
            summary: "Residue interaction fingerprints of the best poses",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Residue × pose table of interaction types, with how often each residue is contacted",
                            options: [topOption(5)]) { inv in
                    let vm = inv.viewModel
                    _ = try loadedProtein(vm)
                    let indices = try topPoseIndices(inv, default: 5)
                    let (keys, labels, fingerprints) = vm.computeInteractionFingerprints(indices: indices)
                    guard !keys.isEmpty else {
                        throw ConsoleError("no interactions in the selected poses"
                            + (vm.docking.resultScoringMethod.accountedInteractionTypes.isEmpty ? " (the scoring function reports none)" : ""))
                    }
                    let rows = keys.map { key -> [String] in
                        let cells = fingerprints.map { pose in
                            (pose[key] ?? []).sorted { $0.rawValue < $1.rawValue }.map(interactionCode).joined(separator: "+")
                        }
                        let frequency = cells.filter { !$0.isEmpty }.count
                        return [labels[key] ?? key] + cells.map { $0.isEmpty ? "·" : $0 } + ["\(frequency * 100 / max(indices.count, 1))%"]
                    }
                    inv.emit(.output, ConsoleTable.render(["Residue"] + indices.map { "P\($0 + 1)" } + ["Freq"], rows,
                                                          rightAligned: [indices.count + 1]))
                    let used = Set(fingerprints.flatMap { $0.values.flatMap { $0 } })
                    let legend = interactionNames.filter { used.contains($0.type) }.map { "\($0.code) \($0.name)" }
                    inv.emit(.output, "Legend: " + legend.joined(separator: ", "))
                }
            ],
            examples: ["fingerprint", "fingerprint top=10"]
        )
    }

    // MARK: validity

    /// `validity`: the PoseBusters-style checks run after docking, for chosen poses or the loaded ligand.
    private static func validityCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "validity",
            summary: "PoseBusters-style physical validity checks of poses",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Bond lengths and angles, internal and protein clashes, connectivity and extent of one pose or the best poses",
                            options: [poseOption, ligandOption, topOption(10)]) { inv in
                    try validityReport(inv)
                }
            ],
            examples: ["validity", "validity pose=1", "validity top=20", "validity ligand=on"]
        )
    }

    /// Prints the validity checks of one pose, the best poses or the loaded ligand (recomputed when a pose has none stored).
    private static func validityReport(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let protein = try loadedProtein(vm)
        let proteinHeavy = protein.atoms.filter { $0.element != .H }
        var rows: [[String]] = []

        func row(_ label: String, _ validity: PoseValidity) -> [String] {
            [label, validity.passed ? "pass" : "FAIL",
             String(format: "%.2f", validity.worstBondRatio),
             validity.minInternalDistance < .greatestFiniteMagnitude ? String(format: "%.2f", validity.minInternalDistance) : "—",
             validity.minProteinDistance < .greatestFiniteMagnitude ? String(format: "%.2f", validity.minProteinDistance) : "—",
             validity.failures.joined(separator: ", ")]
        }

        if inv.bool("ligand") == true || (vm.docking.dockingResults.isEmpty && !inv.has("pose") && !inv.has("top")) {
            let placement = try analysedPlacement(inv)
            rows.append(row(placement.label, PoseValidator.validate(
                ligandHeavyAtoms: placement.atoms, ligandHeavyBonds: placement.bonds,
                ligandPositions: placement.positions, proteinHeavyAtoms: proteinHeavy)))
        } else {
            let indices: [Int]
            if let rank = inv.int("pose") {
                if inv.has("top") { throw ConsoleError("use either pose= or top=, not both") }
                guard vm.docking.dockingResults.indices.contains(rank - 1) else {
                    throw ConsoleError(vm.docking.dockingResults.isEmpty ? "no docking results — run 'dock' first"
                                       : "no pose #\(rank) — \(vm.docking.dockingResults.count) available")
                }
                indices = [rank - 1]
            } else {
                indices = try topPoseIndices(inv, default: 10)
            }
            for index in indices {
                let result = vm.docking.dockingResults[index]
                if let validity = result.validity {
                    rows.append(row("pose \(index + 1)", validity))
                } else if let placement = vm.ligandPlacement(pose: index) {
                    rows.append(row("pose \(index + 1)", PoseValidator.validate(
                        ligandHeavyAtoms: placement.atoms, ligandHeavyBonds: placement.bonds,
                        ligandPositions: placement.positions, proteinHeavyAtoms: proteinHeavy)))
                }
            }
        }
        guard !rows.isEmpty else { throw ConsoleError("no pose has coordinates to check") }
        inv.emit(.output, ConsoleTable.render(["Pose", "Valid", "Worst bond", "Min intra Å", "Min protein Å", "Failed checks"],
                                              rows, rightAligned: [2, 3, 4]))
        let failed = rows.filter { $0[1] == "FAIL" }.count
        inv.emit(failed == 0 ? .success : .warning,
                 failed == 0 ? "All \(rows.count) checked pose(s) pass" : "\(failed)/\(rows.count) pose(s) fail at least one check")
    }

    // MARK: breakdown, bupa, complementarity (Post-Analysis 2A & 2B)

    private static func breakdownCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "breakdown",
            summary: "Per-residue energy breakdown and ligand atom contribution map for a pose",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Compute per-residue energy hotspots (and optionally ligand atom contributions or 3D coloring)",
                            options: [
                                poseOption, ligandOption,
                                ConsoleParameter(name: "top", type: .int, summary: "Residues to list (default 15)"),
                                ConsoleParameter(name: "mode", type: .choice(["drusina", "gbsa"]), summary: "Decomposition model: drusina (default) or gbsa"),
                                ConsoleParameter(name: "atoms", type: .bool, summary: "Also print per-ligand-atom contributions (default off)"),
                                ConsoleParameter(name: "color", type: .bool, summary: "Color the 3D scene by energy contribution (default off)")
                            ]) { inv in
                    try runBreakdown(inv)
                }
            ],
            examples: ["breakdown", "breakdown pose=1 top=12", "breakdown atoms=on", "breakdown color=on"]
        )
    }

    private static func runBreakdown(_ inv: ConsoleInvocation) throws {
        let vm = inv.viewModel
        let placement = try analysedPlacement(inv)
        let protein = try loadedProtein(vm)
        let top = max(1, inv.int("top") ?? 15)
        let mode: EnergyBreakdownMode = (inv.string("mode") ?? "drusina").lowercased() == "gbsa" ? .gbsa : .drusina
        let report = PoseEnergyBreakdownAnalyzer.analyze(
            proteinAtoms: protein.atoms,
            proteinResidues: protein.residues,
            ligandHeavyAtoms: placement.atoms,
            ligandHeavyPositions: placement.positions,
            ligandBonds: placement.bonds,
            poseLabel: placement.label,
            pocketProbes: vm.docking.selectedPocket?.probePositions ?? [],
            mode: mode
        )
        guard !report.residueContributions.isEmpty else {
            inv.emit(.output, "No residues within 8 Å of \(placement.label)")
            return
        }
        let rows = report.residueContributions.prefix(top).map { r in
            [
                r.displayLabel,
                String(format: "%+.2f", r.total),
                String(format: "%+.2f", r.steric),
                String(format: "%+.2f", r.hydrophobic),
                String(format: "%+.2f", r.hbond),
                String(format: "%+.2f", r.electrostatic),
                String(format: "%+.2f", r.special),
                String(format: "%+.2f", r.desolvation),
                String(format: "%.2f", r.closestDistance)
            ]
        }
        inv.emit(.output, ConsoleTable.render(
            ["Residue", "Total", "Steric", "Hydro", "HBond", "Elec", "Special", "Desolv", "MinÅ"],
            rows, rightAligned: [1, 2, 3, 4, 5, 6, 7, 8]
        ))
        inv.emit(.output, String(
            format: "%@ (%@): decomposed total %+.2f kcal/mol across %d residues (%d stabilizing, %d destabilizing, %d BUPA)",
            placement.label, mode.rawValue, report.totalDecomposedEnergy,
            report.residueContributions.count, report.topStabilizingResidues.count,
            report.topDestabilizingResidues.count, report.bupas.count
        ))

        if inv.bool("atoms") == true {
            let atomRows = report.ligandContributions.sorted { $0.total < $1.total }.map { a in
                [
                    "#\(a.id + 1) \(a.atomName)",
                    String(format: "%+.2f", a.total),
                    String(format: "%+.2f", a.steric),
                    String(format: "%+.2f", a.hydrophobic),
                    String(format: "%+.2f", a.polar),
                    String(format: "%+.2f", a.desolvation),
                    String(format: "%.0f%%", a.buriedness * 100),
                    a.isBUPA ? "BUPA" : ""
                ]
            }
            inv.emit(.output, "\n" + ConsoleTable.render(
                ["LigAtom", "Total", "Steric", "Hydro", "Polar", "Desolv", "Buried", "Flag"],
                atomRows, rightAligned: [1, 2, 3, 4, 5, 6]
            ))
        }
        if let color = inv.bool("color") {
            if color { vm.applyEnergyContributionColoring(report: report) }
            else { vm.clearEnergyContributionColoring() }
        }
    }

    private static func bupaCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "bupa",
            summary: "Detect buried unsatisfied polar atoms (BUPA) on ligand and pocket",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "List buried donors/acceptors lacking H-bond, salt-bridge, metal or water partners",
                            options: [
                                poseOption, ligandOption,
                                ConsoleParameter(name: "burial", type: .float, summary: "Minimum burial fraction 0–1 (default 0.70)")
                            ]) { inv in
                    let vm = inv.viewModel
                    let placement = try analysedPlacement(inv)
                    let protein = try loadedProtein(vm)
                    let burial = Float(inv.double("burial") ?? 0.70)
                    guard (0.1...1.0).contains(burial) else { throw ConsoleError("burial must be between 0.1 and 1.0") }
                    let report = PoseEnergyBreakdownAnalyzer.analyze(
                        proteinAtoms: protein.atoms,
                        proteinResidues: protein.residues,
                        ligandHeavyAtoms: placement.atoms,
                        ligandHeavyPositions: placement.positions,
                        ligandBonds: placement.bonds,
                        poseLabel: placement.label,
                        burialThreshold: burial
                    )
                    guard !report.bupas.isEmpty else {
                        inv.emit(.success, "\(placement.label): no buried unsatisfied polar atoms at burial ≥ \(Int(burial * 100))%")
                        return
                    }
                    let rows = report.bupas.map { b in
                        [b.side.rawValue, b.label, b.role.rawValue,
                         String(format: "%.0f%%", b.buriedness * 100),
                         String(format: "+%.2f", b.estimatedPenaltyKcal)]
                    }
                    inv.emit(.output, ConsoleTable.render(["Side", "Atom", "Role", "Buried", "Penalty"], rows, rightAligned: [3, 4]))
                    let totalPen = report.bupas.reduce(Float(0)) { $0 + $1.estimatedPenaltyKcal }
                    inv.emit(.warning, String(format: "%d BUPA detected (est. +%.2f kcal/mol desolvation penalty)", report.bupas.count, totalPen))
                }
            ],
            examples: ["bupa", "bupa pose=1 burial=0.65", "bupa ligand=on"]
        )
    }

    private static func complementarityCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "complementarity",
            summary: "Pocket complementarity: ΔSASA, buried apolar/polar fraction, shape fit and unfilled cavity volume",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Evaluate ligand burial (Shrake-Rupley ΔSASA), shape fit and nearby unfilled subpocket volume",
                            options: [poseOption, ligandOption]) { inv in
                    let vm = inv.viewModel
                    let placement = try analysedPlacement(inv)
                    let protein = try loadedProtein(vm)
                    let report = PoseEnergyBreakdownAnalyzer.analyze(
                        proteinAtoms: protein.atoms,
                        proteinResidues: protein.residues,
                        ligandHeavyAtoms: placement.atoms,
                        ligandHeavyPositions: placement.positions,
                        ligandBonds: placement.bonds,
                        poseLabel: placement.label,
                        pocketProbes: vm.docking.selectedPocket?.probePositions ?? []
                    )
                    let c = report.complementarity
                    let rows: [[String]] = [
                        ["Ligand free SASA", String(format: "%.1f Å²", c.ligandFreeSASA)],
                        ["Ligand complex SASA", String(format: "%.1f Å²", c.ligandComplexSASA)],
                        ["ΔSASA (buried)", String(format: "%.1f Å² (%.0f%%)", c.deltaSASA, c.buriedFraction * 100)],
                        ["Apolar / Polar buried", String(format: "%.1f / %.1f Å²", c.buriedApolarSASA, c.buriedPolarSASA)],
                        ["Shape complementarity", String(format: "%.0f%%", c.shapeComplementarity * 100)],
                        ["Unfilled subpocket vol.", String(format: "%.0f Å³ (%d probes)", c.unfilledSubpocketVolume, c.unfilledProbePositions.count)],
                        ["BUPA count", "\(report.bupas.count)"]
                    ]
                    inv.emit(.output, ConsoleTable.render(["Metric", "Value"], rows))
                }
            ],
            examples: ["complementarity", "complementarity pose=1", "complementarity ligand=on"]
        )
    }

    // MARK: enrichment, consensus, diverse (Post-Analysis 2E)

    private static func enrichmentCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "enrichment",
            summary: "Virtual screening enrichment metrics (ROC-AUC, PR-AUC, BEDROC, EF 1%/5%/10%) on batch docking results",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Evaluate active enrichment using Ligand Database pKi/Ki/IC50 values",
                            options: [
                                ConsoleParameter(name: "threshold", type: .float, summary: "Active pKi cutoff (default 6.0)")
                            ]) { inv in
                    let vm = inv.viewModel
                    let cutoff = Float(inv.double("threshold") ?? 6.0)
                    let items: [(name: String, score: Float, isActive: Bool)] = vm.docking.batchResults.compactMap { b in
                        guard let best = b.results.first,
                              let entry = vm.ligandDB.entries.first(where: { $0.id == b.id }) else { return nil }
                        let pKi: Float? = entry.pKi
                            ?? entry.ki.flatMap { $0 > 0 ? -log10($0 * 1e-9) : nil }
                            ?? entry.ic50.flatMap { $0 > 0 ? -log10($0 * 1e-9) : nil }
                        guard let pk = pKi else { return nil }
                        return (b.ligandName, best.energy, pk >= cutoff)
                    }
                    guard let m = ScreeningPostAnalyzer.computeEnrichment(items: items) else {
                        throw ConsoleError("need batch results with both active (pKi ≥ \(cutoff)) and inactive ligands in the Ligand Database")
                    }
                    let rows: [[String]] = [
                        ["Compounds (Actives)", "\(m.totalCount) (\(m.activeCount))"],
                        ["ROC-AUC", String(format: "%.3f", m.rocAUC)],
                        ["PR-AUC", String(format: "%.3f", m.prAUC)],
                        ["BEDROC (α=20)", String(format: "%.3f", m.bedroc20)],
                        ["BEDROC (α=80.5)", String(format: "%.3f", m.bedroc80)],
                        ["EF 1% / 5% / 10%", String(format: "%.1f× / %.1f× / %.1f×", m.ef1, m.ef5, m.ef10)]
                    ]
                    inv.emit(.output, ConsoleTable.render(["Metric", "Value"], rows))
                }
            ],
            examples: ["enrichment", "enrichment threshold=6.5"]
        )
    }

    private static func consensusCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "consensus",
            summary: "Multi-scorer consensus ranking across available docking/rescoring terms",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Combine docking score, GBVI/WSA, pocket refinement and GFN2 energies across batch ligands or poses",
                            options: [
                                ConsoleParameter(name: "mode", type: .choice(["zscore", "rank", "rrf"]), summary: "Combination: zscore (default), rank, or rrf"),
                                ConsoleParameter(name: "top", type: .int, summary: "Rows to display (default 15)")
                            ]) { inv in
                    let vm = inv.viewModel
                    let mode: ConsensusMode = switch (inv.string("mode") ?? "zscore").lowercased() {
                    case "rank": .rankByRank
                    case "rrf": .rrf
                    default: .zScore
                    }
                    let top = max(1, inv.int("top") ?? 15)
                    var methods: [String] = []
                    var inputs: [(id: String, name: String, scores: [String: Float])] = []
                    if !vm.docking.batchResults.isEmpty {
                        let primary = vm.docking.batchScoringMethod.shortLabel
                        for b in vm.docking.batchResults {
                            guard let best = b.results.first else { continue }
                            var m: [String: Float] = [primary: best.energy]
                            if let gb = best.gbwsaEnergy { m["GBVI/WSA"] = gb }
                            if let rf = best.refinementEnergy { m["PocketRef"] = rf }
                            if let gf = best.gfn2Energy { m["GFN2"] = gf }
                            for k in m.keys where !methods.contains(k) { methods.append(k) }
                            inputs.append((b.id.uuidString, b.ligandName, m))
                        }
                    } else if !vm.docking.dockingResults.isEmpty {
                        let primary = vm.docking.resultScoringMethod.shortLabel
                        for (i, r) in vm.docking.dockingResults.enumerated() {
                            var m: [String: Float] = [primary: r.energy]
                            if let gb = r.gbwsaEnergy { m["GBVI/WSA"] = gb }
                            if let rf = r.refinementEnergy { m["PocketRef"] = rf }
                            if let gf = r.gfn2Energy { m["GFN2"] = gf }
                            for k in m.keys where !methods.contains(k) { methods.append(k) }
                            inputs.append(("\(i)", "Pose #\(i + 1)", m))
                        }
                    }
                    let ranked = ScreeningPostAnalyzer.computeConsensus(ligands: inputs, methods: methods, mode: mode)
                    guard !ranked.isEmpty else { throw ConsoleError("no batch or pose results available for consensus scoring") }
                    let rows = ranked.prefix(top).map { r in
                        ["#\(r.consensusRank)", r.ligandName, String(format: "%.3f", r.consensusScore)]
                            + methods.map { m in r.methodScores[m].map { String(format: "%.2f", $0) } ?? "—" }
                    }
                    inv.emit(.output, ConsoleTable.render(["Rank", "Item", mode.rawValue] + methods, rows,
                                                          rightAligned: Set(2...(2 + methods.count))))
                }
            ],
            examples: ["consensus", "consensus mode=rrf top=20"]
        )
    }

    private static func diverseCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "diverse",
            summary: "Select chemically and interaction-diverse top hits with LE, LLE, LELP and apparent affinity",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Pick top-K batch hits capped per Murcko scaffold (and optionally PLIF cluster)",
                            options: [
                                ConsoleParameter(name: "top", type: .int, summary: "Number of diverse hits (default 20)"),
                                ConsoleParameter(name: "per-scaffold", type: .int, summary: "Max hits per scaffold bucket (default 1)")
                            ]) { inv in
                    let vm = inv.viewModel
                    guard !vm.docking.batchResults.isEmpty else { throw ConsoleError("no batch docking results — run 'dock batch' first") }
                    let top = max(1, inv.int("top") ?? 20)
                    let perScaf = max(1, inv.int("per-scaffold") ?? 1)
                    let candidates = vm.docking.batchResults.compactMap { b -> (id: String, name: String, score: Float, smiles: String, heavyAtoms: Int, logP: Float?, formPop: Float?, plifClusterID: Int?)? in
                        guard let best = b.results.first else { return nil }
                        let entry = vm.ligandDB.entries.first { $0.id == b.id }
                        let ha = max(best.transformedAtomPositions.count, entry?.descriptors?.heavyAtomCount ?? 20)
                        return (b.id.uuidString, b.ligandName, best.energy, entry?.smiles ?? "", ha,
                                entry?.descriptors?.logP, best.formPopulation, best.clusterID >= 0 ? best.clusterID : nil)
                    }
                    let hits = ScreeningPostAnalyzer.selectDiverseHits(candidates: candidates, topK: top, maxPerBucket: perScaf, useScaffold: true, usePLIF: false)
                    let rows = hits.map { h in
                        [
                            "#\(h.originalRank)", h.ligandName, String(format: "%.2f", h.score),
                            String(format: "%.2f", h.efficiency.ligandEfficiency),
                            h.efficiency.lipophilicEfficiency.map { String(format: "%.1f", $0) } ?? "—",
                            h.efficiency.lelp.map { String(format: "%.1f", $0) } ?? "—",
                            h.efficiency.apparentAffinity.map { String(format: "%.2f", $0) } ?? "—",
                            h.scaffoldKey
                        ]
                    }
                    inv.emit(.output, ConsoleTable.render(["Orig#", "Ligand", "Score", "LE", "LLE", "LELP", "E_app", "Scaffold"],
                                                          rows, rightAligned: [0, 2, 3, 4, 5, 6]))
                }
            ],
            examples: ["diverse", "diverse top=15 per-scaffold=2"]
        )
    }

    private static func crossdockCommand() -> ConsoleCommand {
        ConsoleCommand(
            name: "crossdock",
            summary: "Multi-state apparent affinity (protomers/tautomers) and cross-mode selectivity matrix",
            category: .analysis,
            forms: [
                ConsoleForm(path: [], summary: "Compute E_app = E_dock − RT ln(p_form) across chemical forms, and selectivity margins across batch modes/states",
                            options: [
                                ConsoleParameter(name: "top", type: .int, summary: "Max rows to show (default 20)")
                            ]) { inv in
                    let vm = inv.viewModel
                    let top = max(1, inv.int("top") ?? 20)
                    if !vm.docking.batchResults.isEmpty {
                        var scoresByGroup: [String: [String: Float]] = [:]
                        for b in vm.docking.batchResults {
                            for r in b.results {
                                let key = r.formLabel ?? (r.clusterID >= 0 ? "Cluster C\(r.clusterID)" : "Site")
                                if let prev = scoresByGroup[key]?[b.ligandName] {
                                    scoresByGroup[key]?[b.ligandName] = min(prev, r.energy)
                                } else {
                                    scoresByGroup[key, default: [:]][b.ligandName] = r.energy
                                }
                            }
                        }
                        let matrix = ScreeningPostAnalyzer.buildCrossDockingMatrix(scoresByTarget: scoresByGroup)
                        guard !matrix.isEmpty else { throw ConsoleError("no batch results available for cross-mode analysis") }
                        let rows = matrix.prefix(top).map { row in
                            [row.ligandName, row.bestTarget, String(format: "%.2f", row.bestScore),
                             String(format: "+%.2f", row.selectivityMargin)]
                        }
                        inv.emit(.output, ConsoleTable.render(["Ligand", "Preferred State/Mode", "Best", "Margin"],
                                                              rows, rightAligned: [2, 3]))
                    } else if !vm.docking.dockingResults.isEmpty {
                        var byForm: [String: (best: Float, pop: Float?, count: Int)] = [:]
                        for r in vm.docking.dockingResults {
                            let label = r.formLabel ?? "Default"
                            if let prev = byForm[label] {
                                byForm[label] = (min(prev.best, r.energy), prev.pop ?? r.formPopulation, prev.count + 1)
                            } else {
                                byForm[label] = (r.energy, r.formPopulation, 1)
                            }
                        }
                        let rows = byForm.map { label, info -> (String, String, String, String, String, Float) in
                            let eff = ScreeningPostAnalyzer.efficiencyMetrics(score: info.best, heavyAtoms: 20, logP: nil, formPopulation: info.pop)
                            let app = eff.apparentAffinity ?? info.best
                            return (
                                label, "\(info.count)", String(format: "%.2f", info.best),
                                info.pop.map { String(format: "%.1f%%", $0 * 100) } ?? "—",
                                eff.statePenalty.map { String(format: "+%.2f", $0) } ?? "—",
                                app
                            )
                        }.sorted { $0.5 < $1.5 }.prefix(top).map {
                            [$0.0, $0.1, $0.2, $0.3, $0.4, String(format: "%.2f", $0.5)]
                        }
                        inv.emit(.output, ConsoleTable.render(["Form", "Poses", "E_dock", "Pop", "ΔG_state", "E_app"],
                                                              rows, rightAligned: [1, 2, 3, 4, 5]))
                    } else {
                        throw ConsoleError("no docking results — run 'dock' or 'dock batch' first")
                    }
                }
            ],
            examples: ["crossdock", "crossdock top=15"]
        )
    }
}
