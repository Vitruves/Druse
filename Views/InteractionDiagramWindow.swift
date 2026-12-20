// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

/// Wrapper that hosts InteractionDiagramView in a standalone macOS window.
/// Reads all required data from the shared AppViewModel and lets the user
/// switch pose (and batch ligand) from the toolbar.
struct InteractionDiagramWindow: View {
    @Environment(AppViewModel.self) private var viewModel

    @State private var cachedOverlayKey: String?
    @State private var cachedOverlay: DiagramEnergyOverlay?
    @State private var cachedProteinID: UUID?
    @State private var cachedProteinHeavy: [Atom] = []
    @State private var cachedProteinHydrogens: [Atom] = []

    private var results: [DockingResult] { viewModel.docking.dockingResults }

    var body: some View {
        Group {
            if let ligand = viewModel.molecules.ligand,
               let protein = viewModel.molecules.protein,
               let idx = viewModel.docking.activePoseIndex, results.indices.contains(idx) {
                let sm = viewModel.docking.resultScoringMethod
                let key = "\(ligand.id.uuidString)|\(protein.id.uuidString)|\(idx)|\(sm.rawValue)"
                let pHeavy = (cachedProteinID == protein.id) ? cachedProteinHeavy : protein.atoms.filter { $0.element != .H }
                let pHydrogens = (cachedProteinID == protein.id) ? cachedProteinHydrogens : protein.atoms.filter { $0.element == .H }
                InteractionDiagramView(
                    interactions: viewModel.docking.currentInteractions,
                    ligandName: ligand.name,
                    ligandAtoms: ligand.atoms.filter { $0.element != .H },
                    ligandBonds: viewModel.buildHeavyBonds(from: ligand),
                    proteinAtoms: pHeavy,
                    proteinHydrogens: pHydrogens,
                    ligandSmiles: ligand.smiles,
                    poseEnergy: results[idx].energy,
                    poseIndex: idx,
                    scoringMethod: sm,
                    onSelectResidue: { key in viewModel.focusDiagramResidue(key, in: protein) },
                    energyOverlay: (cachedOverlayKey == key) ? cachedOverlay : nil,
                    onTargetAtomForLeadOpt: { heavyIdx in
                        viewModel.targetExitVectorFromDiagram(ligandHeavyIndex: heavyIdx, poseIndex: idx)
                    }
                )
                // Each applied pose creates a new ligand, even for the same rank and name.
                .id(ligand.id)
                .task(id: key) {
                    if cachedProteinID != protein.id {
                        cachedProteinHeavy = protein.atoms.filter { $0.element != .H }
                        cachedProteinHydrogens = protein.atoms.filter { $0.element == .H }
                        cachedProteinID = protein.id
                    }
                    let breakdown = viewModel.analyzePoseEnergyBreakdown(pose: idx)
                    cachedOverlay = breakdown.map { rep in
                        DiagramEnergyOverlay(
                            atomEnergies: Dictionary(uniqueKeysWithValues: rep.ligandContributions.map { ($0.id, $0.total) }),
                            bupaAtoms: Set(rep.bupas.filter { $0.side == .ligand }.map(\.atomIndex)),
                            selectedAtomIndex: nil
                        )
                    }
                    cachedOverlayKey = key
                }
            } else {
                DSEmptyState("No Pose Selected",
                             systemImage: "point.3.connected.trianglepath.dotted",
                             description: "Choose a pose in Results to see its 2D interaction map.")
                    .frame(minWidth: 520, maxWidth: .infinity, minHeight: 420, maxHeight: .infinity)
            }
        }
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                if !viewModel.docking.batchResults.isEmpty {
                    ligandPicker
                }
                if !results.isEmpty {
                    posePicker
                }
            }
        }
    }

    // MARK: - Pickers

    private var posePicker: some View {
        let sm = viewModel.docking.resultScoringMethod
        return Picker("Pose", selection: Binding(
            get: { viewModel.docking.activePoseIndex },
            set: { index in
                if let index { viewModel.showDockingPose(at: index) }
            }
        )) {
            if viewModel.docking.activePoseIndex == nil {
                Text("Choose a pose").tag(nil as Int?)
            }
            ForEach(results.indices, id: \.self) { index in
                let result = results[index]
                Text(String(format: "Pose #%d   %.1f %@", index + 1, result.energy, sm.unitLabel))
                    .monospacedDigit()
                    .tag(Optional(index))
            }
        }
        .pickerStyle(.menu)
        .frame(minWidth: 170)
        .help("Choose which docked pose to diagram")
    }

    private var ligandPicker: some View {
        let entries = viewModel.docking.batchResults
        let current = viewModel.activeLigandEntryID.flatMap { id in entries.contains { $0.id == id } ? id : nil }
        return Picker("Ligand", selection: Binding(
            get: { current },
            set: { id in if let id { viewModel.showBatchLigand(id: id) } }
        )) {
            if current == nil { Text("Choose a ligand").tag(nil as UUID?) }
            ForEach(Array(entries.enumerated()), id: \.element.id) { rank, entry in
                Text(verbatim: "#\(rank + 1)  \(entry.ligandName)").tag(Optional(entry.id))
                    .disabled(entry.results.isEmpty)
            }
        }
        .pickerStyle(.menu)
        .frame(minWidth: 150)
        .help("Choose which batch ligand to diagram")
    }
}

/// Uses the saved analog poses without changing the active Results selection.
struct AnalogInteractionDiagramWindow: View {
    static let id = "lead-interaction-diagram"
    @Environment(AppViewModel.self) private var viewModel
    var body: some View {
        let lead = viewModel.leadOpt
        Group {
            if let index = lead.selectedAnalogIndex, lead.analogs.indices.contains(index),
               let protein = viewModel.molecules.protein, protein.id == lead.referenceProteinID,
               !lead.analogs[index].dockingResults.isEmpty {
                AnalogDiagramPicker(index: index, analog: lead.analogs[index], protein: protein,
                                    method: lead.scoringMethod)
                    .id(lead.analogs[index].id)
            } else {
                DSEmptyState("No Analog Pose", systemImage: "point.3.connected.trianglepath.dotted",
                             description: "Select a docked analog in Lead Opt with its reference receptor loaded.")
                    .frame(minWidth: 520, maxWidth: .infinity, minHeight: 420, maxHeight: .infinity)
            }
        }
    }
}

/// Keep the selected rank with its analog, including when a new docking reorders the list.
private struct AnalogDiagramPicker: View {
    let index: Int
    let analog: LeadOptAnalog
    let protein: Molecule
    let method: ScoringMethod
    @State private var poseIndex = 0

    var body: some View {
        let poses = analog.dockingResults
        let rank = poses.indices.contains(poseIndex) ? poseIndex : 0
        AnalogDiagramPose(index: index, analog: analog, rank: rank, protein: protein, method: method)
            .id(poses[rank].transformedAtomPositions)
            .toolbar {
                ToolbarItem(placement: .navigation) {
                    Picker("Pose", selection: Binding(get: { rank }, set: { poseIndex = $0 })) {
                        ForEach(poses.indices, id: \.self) { i in
                            Text(String(format: "Pose #%d   %.2f %@", i + 1,
                                        poses[i].energy, method.unitLabel))
                                .monospacedDigit()
                                .tag(i)
                        }
                    }
                    .pickerStyle(.menu)
                    .frame(minWidth: 170)
                    .accessibilityIdentifier(AccessibilityID.leadDiagramPose)
                    .help("Choose a saved pose of \(analog.name)")
                }
            }
    }
}

private struct AnalogDiagramPose: View {
    @Environment(AppViewModel.self) private var viewModel
    let index: Int
    let analog: LeadOptAnalog
    let rank: Int
    let protein: Molecule
    let method: ScoringMethod
    @State private var snapshot: Snapshot?
    @State private var invalid = false

    private struct Snapshot {
        let atoms: [Atom]
        let bonds: [Bond]
        let receptor: [Atom]
        let interactions: [MolecularInteraction]
    }

    var body: some View {
        Group {
            if let snapshot {
                InteractionDiagramView(
                    interactions: snapshot.interactions,
                    ligandName: analog.name, ligandAtoms: snapshot.atoms, ligandBonds: snapshot.bonds,
                    proteinAtoms: snapshot.receptor,
                    proteinHydrogens: protein.atoms.filter { $0.element == .H }, ligandSmiles: analog.smiles,
                    poseEnergy: analog.dockingResults[rank].energy,
                    poseIndex: rank, scoringMethod: method,
                    onSelectResidue: { key in
                        guard viewModel.molecules.protein?.id == protein.id,
                              let current = viewModel.leadOpt.analogs.firstIndex(where: { $0.id == analog.id }) else { return }
                        viewModel.applyAnalogPose(at: current, poseIndex: rank)
                        viewModel.focusDiagramResidue(key, in: protein)
                    }
                )
            } else if invalid {
                DSEmptyState("Incompatible Pose", systemImage: "exclamationmark.triangle",
                             description: "Redock this analog to rebuild the missing atom coordinates.")
            } else {
                ProgressView("Finding interactions…")
            }
        }
        .frame(minWidth: 650, maxWidth: .infinity, minHeight: 550, maxHeight: .infinity)
        .task {
            guard viewModel.leadOpt.analogs.indices.contains(index),
                  viewModel.leadOpt.analogs[index].id == analog.id,
                  let pose = viewModel.analogPose(at: index, poseIndex: rank) else {
                invalid = true
                return
            }
            let receptor = protein.atoms.filter { $0.element != .H }
            let positions = analog.dockingResults[rank].transformedAtomPositions
            let scoring = method
            let contacts = await Task.detached(priority: .userInitiated) {
                InteractionDetector.detect(ligandAtoms: pose.atoms, ligandPositions: positions, proteinAtoms: receptor,
                                           ligandBonds: pose.bonds, scoringMethod: scoring)
            }.value
            guard !Task.isCancelled else { return }
            snapshot = Snapshot(atoms: pose.atoms, bonds: pose.bonds, receptor: receptor, interactions: contacts)
        }
    }
}

private extension AppViewModel {
    func focusDiagramResidue(_ key: ResidueKey, in protein: Molecule) {
        guard let residue = protein.residues.firstIndex(where: {
            $0.sequenceNumber == key.seq && $0.chainID == key.chain && $0.name == key.name
        }) else { return }
        selectResidues([residue], extend: false)
        centerOnSelection()
    }
}
