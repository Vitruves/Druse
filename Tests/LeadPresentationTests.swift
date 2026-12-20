// SPDX-License-Identifier: Apache-2.0
import AppKit
import Metal
import SwiftUI
import XCTest
@testable import Druse

final class LeadPresentationTests: DockingTestCase {
    @MainActor
    private func render<V: View>(_ root: V, size: CGSize, name: String) async throws {
        let host = NSHostingController(rootView: root.background(Color(nsColor: .windowBackgroundColor)))
        let window = NSWindow(contentViewController: host)
        window.setContentSize(size)
        window.isReleasedWhenClosed = false
        window.orderBack(nil)
        defer { window.close() }
        // Let the SwiftUI .task finish its asynchronous depiction and layout.
        try await Task.sleep(for: .milliseconds(350))
        let view = host.view
        view.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        try saveSnapshot(png, named: name)
    }

    @MainActor
    func testLeadPanelAndSavedContactWindowPreserveTheActiveReference() async throws {
        let vm = AppViewModel()
        let (engine, _, _, pocket) = try inlineTestSystem(ligandSmiles: "CC")
        let smiles = "NC(=O)c1ccc(O)cc1"
        let coords = try XCTUnwrap(RDKitBridge.compute2DCoords(smiles: smiles))
        let atoms = coords.atomicNums.enumerated().map { index, z in
            Atom(id: index, element: Element(rawValue: z) ?? .C,
                 position: SIMD3(Float(coords.positions[index].x), Float(coords.positions[index].y), 0))
        }
        let bonds = coords.bonds.enumerated().map { i, bond in
            Bond(id: i, atomIndex1: bond.0, atomIndex2: bond.1, order: BondOrder(rawValue: bond.2) ?? .single)
        }
        let contacts: [(Int, Element, String, String, Int, Float)] = [
            (0, .O, "OD1", "ASP", 51, 2.8), (2, .N, "NZ", "LYS", 13, 3.1),
            (5, .C, "CB", "VAL", 30, 3.8), (7, .O, "OG", "SER", 14, 2.7),
            (9, .C, "CD1", "LEU", 35, 3.6)
        ]
        let receptor = contacts.enumerated().map { index, c in
            Atom(id: index, element: c.1, position: atoms[c.0].position + SIMD3(0, 0, c.5),
                 name: c.2, residueName: c.3, residueSeq: c.4, chainID: index < 3 ? "A" : "B")
        }
        let protein = Molecule(name: "Receptor", atoms: receptor, bonds: [])
        vm.molecules.protein = protein
        engine.setProtein(receptor, [])
        vm.docking.dockingEngine = engine
        vm.docking.selectedPocket = pocket
        let reference = Molecule(name: "Reference", atoms: atoms, bonds: bonds, smiles: smiles)
        vm.molecules.ligand = reference
        let pose = DockingResult(id: 1, pose: DockPoseSwift(translation: .zero,
            rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), torsions: []),
            energy: -5.2, stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
            torsionPenalty: 0, generation: 1, transformedAtomPositions: atoms.map(\.position))
        vm.docking.dockingResults = [pose]
        vm.docking.activePoseIndex = 0
        vm.optimizeBestPose()
        XCTAssertTrue(vm.leadOpt.hasReference)
        XCTAssertNil(vm.analogDockingBlocker)
        let molecule = MoleculeData(name: "Analog", title: "", atoms: atoms, bonds: bonds)
        var alternative = pose
        alternative.id = 2
        alternative.energy = -4.7
        alternative.transformedAtomPositions = atoms.map { $0.position + SIMD3(0, 0, 0.1) }
        vm.leadOpt.analogs = [
            LeadOptAnalog(id: UUID(), name: "Analog 01", smiles: smiles, molecule: molecule,
                          dockingResults: [pose, alternative], bestScore: pose.energy, status: .docked),
            LeadOptAnalog(id: UUID(), name: "Analog 02", smiles: "CCO"),
            LeadOptAnalog(id: UUID(), name: "Analog 03", smiles: "CCN", status: .filtered)
        ]
        vm.leadOpt.selectedAnalogIndex = 0
        try await render(LeadOptimizationTabView().environment(vm), size: CGSize(width: 300, height: 780),
                         name: "Lead Opt")
        try await render(AnalogInteractionDiagramWindow().environment(vm), size: CGSize(width: 900, height: 650),
                         name: "Analog contacts")
        XCTAssertTrue(vm.molecules.ligand === reference)
        XCTAssertEqual(vm.docking.activePoseIndex, 0)
        XCTAssertEqual(vm.leadOpt.selectedAnalogIndex, 0)
        XCTAssertEqual(vm.docking.dockingResults.count, 1)
    }
}
