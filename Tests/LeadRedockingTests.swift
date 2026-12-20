// SPDX-License-Identifier: Apache-2.0
import XCTest
import simd
@testable import Druse

final class LeadRedockingTests: XCTestCase {
    func testMatchesActiveFormsAndPrefersPreparedCopies() {
        var lead = LeadOptimizationState()
        let new = LeadOptAnalog(id: UUID(), name: "same", smiles: "CC")
        let done = LeadOptAnalog(id: UUID(), name: "same", smiles: "CO", status: .docked)
        let rejected = LeadOptAnalog(id: UUID(), name: "same", smiles: "CN", status: .filtered)
        lead.analogs = [new, done, rejected]
        let raw = LigandEntry(name: "same", smiles: "CC")
        let prepared = LigandEntry(name: "copy", smiles: "CC", atoms: [
            Atom(id: 0, element: .C, position: .zero),
            Atom(id: 1, element: .C, position: SIMD3(1.5, 0, 0))
        ], isPrepared: true)
        let existing = LigandEntry(name: "other", smiles: "CO")
        let filtered = LigandEntry(name: "same", smiles: "CN")
        var changed = LigandEntry(name: "same", smiles: "CC")
        changed.preparedSMILES = "C=C"
        let matches = lead.redockEntries(in: [raw, existing, filtered, prepared, changed])
        XCTAssertEqual(matches.map(\.id), [existing.id, prepared.id])
        XCTAssertEqual(lead.pendingAnalogs.map(\.id), [new.id])
    }

    @MainActor
    func testDiagramUsesSavedRankWithoutReplacingReferenceOrInteractions() throws {
        let vm = AppViewModel()
        let receptor = Molecule(name: "Protein", atoms: [Atom(id: 0, element: .N, position: .zero)], bonds: [])
        vm.molecules.protein = receptor
        vm.leadOpt.referenceProteinID = receptor.id
        let atoms = [Atom(id: 7, element: .C, position: .zero),
                     Atom(id: 8, element: .H, position: SIMD3(1, 0, 0)),
                     Atom(id: 9, element: .O, position: SIMD3(0, 1.4, 0))]
        let bonds = [Bond(id: 0, atomIndex1: 0, atomIndex2: 1), Bond(id: 1, atomIndex1: 0, atomIndex2: 2)]
        let data = MoleculeData(name: "Analog", title: "", atoms: atoms, bonds: bonds)
        let parent = Molecule(name: "Reference", atoms: atoms, bonds: bonds)
        vm.leadOpt.referenceMolecule = parent
        vm.molecules.ligand = parent
        let first = DockingResult(id: 1, pose: DockPoseSwift(translation: .zero,
            rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), torsions: []),
            energy: -3, stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
            torsionPenalty: 0, generation: 1, transformedAtomPositions: [.zero, SIMD3(0, 1.4, 0)])
        var second = first
        second.id = 2
        second.transformedAtomPositions = [SIMD3(3, 0, 0), SIMD3(3, 1.4, 0)]
        vm.leadOpt.referenceResult = first
        vm.docking.dockingResults = [first]
        vm.docking.activePoseIndex = 0
        vm.docking.currentInteractions = [
            MolecularInteraction(id: 42, ligandAtomIndex: 1, proteinAtomIndex: 0, type: .hbond,
                                 distance: 2.8, ligandPosition: SIMD3(0, 2.8, 0), proteinPosition: .zero)
        ]
        vm.leadOpt.analogs = [LeadOptAnalog(id: UUID(), name: data.name, smiles: "CO", molecule: data,
                                            dockingResults: [first, second], status: .docked)]
        let pose = try XCTUnwrap(vm.analogPose(at: 0, poseIndex: 1))
        XCTAssertEqual(pose.atoms.map(\.position), second.transformedAtomPositions)
        XCTAssertEqual(pose.bonds.count, 1)
        XCTAssertEqual(pose.bonds.first?.atomIndex2, 1)
        XCTAssertTrue(vm.molecules.ligand === parent)
        XCTAssertEqual(vm.docking.activePoseIndex, 0)
        XCTAssertEqual(vm.docking.currentInteractions.map(\.id), [42])
        XCTAssertEqual(vm.docking.dockingResults.first?.transformedAtomPositions, first.transformedAtomPositions)
        XCTAssertNil(vm.analogPose(at: -1, poseIndex: 0))
        XCTAssertNil(vm.analogPose(at: 0, poseIndex: 2))
        vm.leadOpt.analogs[0].dockingResults[1].transformedAtomPositions[0].x = .nan
        XCTAssertNil(vm.analogPose(at: 0, poseIndex: 1))
        vm.leadOpt.analogs[0].dockingResults[1].transformedAtomPositions = [.zero]
        XCTAssertNil(vm.analogPose(at: 0, poseIndex: 1))
        vm.molecules.protein = Molecule(name: receptor.name, atoms: receptor.atoms, bonds: [])
        XCTAssertNil(vm.analogPose(at: 0, poseIndex: 0))
    }

    @MainActor
    func testRunningRedockCannotBeClearedOrReentered() {
        let vm = AppViewModel()
        vm.leadOpt.analogs = [LeadOptAnalog(id: UUID(), name: "one", smiles: "CC")]
        vm.leadOpt.isDocking = true
        vm.clearLeadOptimizationAnalogs()
        XCTAssertEqual(vm.leadOpt.analogs.count, 1)
        XCTAssertNil(vm.dockAnalogs())
        XCTAssertNil(vm.runDocking())
        XCTAssertNil(vm.dockEntries([]))
        XCTAssertNil(vm.startScreening(library: []))
        vm.leadOpt.isDocking = false
        vm.clearLeadOptimizationAnalogs()
        XCTAssertTrue(vm.leadOpt.analogs.isEmpty)
    }

    func testCoreRMSDAndConstraintReset() {
        var lead = LeadOptimizationState()
        XCTAssertEqual(lead.coreConstraintMode, .tethered)
        lead.coreConstraintMode = .hard
        lead.coreTetherForceConstant = 35
        lead.coreFlatBottomRadius = 0.2
        lead.resetParameters()
        XCTAssertEqual(lead.coreConstraintMode, .tethered)
        XCTAssertEqual(lead.coreTetherForceConstant, 10.0)
        XCTAssertEqual(lead.coreFlatBottomRadius, 0.5)

        let pairs = [
            RDKitBridge.TemplateMatchPair(ligandHeavyIndex: 0, templateHeavyIndex: 0, targetPosition: SIMD3(0, 0, 0)),
            RDKitBridge.TemplateMatchPair(ligandHeavyIndex: 1, templateHeavyIndex: 1, targetPosition: SIMD3(1, 0, 0))
        ]
        let exact = AppViewModel.computeCoreRMSD(poseHeavyPositions: [SIMD3(0, 0, 0), SIMD3(1, 0, 0)], pairs: pairs)
        XCTAssertEqual(exact ?? -1, 0.0, accuracy: 1e-5)

        let shifted = AppViewModel.computeCoreRMSD(poseHeavyPositions: [SIMD3(0, 1, 0), SIMD3(1, 1, 0)], pairs: pairs)
        XCTAssertEqual(shifted ?? -1, 1.0, accuracy: 1e-5)

        XCTAssertNil(AppViewModel.computeCoreRMSD(poseHeavyPositions: [], pairs: pairs))
    }
}
