// SPDX-License-Identifier: Apache-2.0

import XCTest
import MetalKit
@testable import Druse

final class MoleculeIndexTests: XCTestCase {
    private func atom(_ id: Int, chain: String = "A", name: String = "ALA",
                      insertion: String = "", hetero: Bool = false) -> Atom {
        Atom(id: id, element: .C, position: SIMD3(Float(id), 2, 3), residueName: name,
             residueSeq: 52, chainID: chain, isHetAtom: hetero, insertionCode: insertion)
    }

    func testPreparationCompactsSparseIDsAndPreservesBondsAndAlternativeSites() {
        var atoms = [atom(7), atom(17, insertion: "A"), atom(4, insertion: "A")]
        let bonds = [Bond(id: 5, atomIndex1: 0, atomIndex2: 2, order: .double, isRotatable: true),
                     Bond(id: 8, atomIndex1: 1, atomIndex2: 2), Bond(id: 1, atomIndex1: -1, atomIndex2: 0)]
        let all = ProteinPreparation.selectPreferredAltConformers(atoms: atoms, bonds: bonds)
        XCTAssertEqual(all.atoms.map(\.id), [0, 1, 2])
        XCTAssertEqual(all.bonds.map(\.id), [0, 1])
        XCTAssertEqual(all.atoms.map(\.position), atoms.map(\.position))
        let stable = ProteinPreparation.selectPreferredAltConformers(atoms: all.atoms, bonds: all.bonds)
        XCTAssertEqual(stable.bonds.map(\.atomIndex2), [2, 2])
        let reverse = ProteinPreparation.remapSubstructure(atoms: atoms, bonds: bonds, selectedIndices: [2, 0])
        XCTAssertEqual(reverse.atoms.map(\.position), [atoms[2].position, atoms[0].position])
        XCTAssertEqual(reverse.bonds.map(\.atomIndex1), [1])
        XCTAssertEqual(reverse.bonds.map(\.atomIndex2), [0])
        XCTAssertEqual(reverse.bonds.first?.order, .double)
        XCTAssertEqual(reverse.bonds.first?.isRotatable, true)
        atoms[1].altLoc = "A"
        atoms[1].occupancy = 0.3
        atoms[2].altLoc = "B"
        atoms[2].occupancy = 0.7
        let selected = ProteinPreparation.selectPreferredAltConformers(atoms: atoms, bonds: bonds)
        XCTAssertEqual(selected.removedAtomCount, 1)
        XCTAssertEqual(selected.atoms.map(\.position), [atoms[0].position, atoms[2].position])
        XCTAssertEqual(selected.atoms.map(\.altLoc), ["", ""])
        XCTAssertEqual(selected.bonds.map(\.atomIndex2), [1])
    }

    @MainActor
    func testResiduesIncludeInsertionsAndRecordTypeAfterChainEdits() {
        let atoms = [atom(0), atom(1, insertion: "A"), atom(2, chain: " B "), atom(3, name: "GLY"),
                     atom(4, hetero: true), atom(5, insertion: "A")]
        let molecule = Molecule(name: "Index", atoms: atoms)
        XCTAssertEqual(molecule.chainIDs, ["A", "B"])
        XCTAssertEqual(molecule.residues.map(\.atomIndices), [[0], [1, 5], [2], [3], [4]])
        for i in atoms.indices {
            XCTAssertEqual(molecule.residueIndex(forAtom: i), [0, 1, 2, 3, 4, 1][i])
            XCTAssertTrue(molecule.residue(forAtom: i)?.atomIndices.contains(i) == true)
        }
        molecule.renameChain(from: "B", to: "C")
        XCTAssertEqual(molecule.residue(forAtom: 2)?.chainID, "C")
        molecule.mergeChains(from: "C", into: "A")
        XCTAssertEqual(molecule.chainIDs, ["A"])
        XCTAssertEqual(molecule.residues.map(\.atomIndices), [[0, 2], [1, 5], [3], [4]])
        XCTAssertEqual(molecule.residueIndex(forAtom: 2), 0)
        XCTAssertEqual(molecule.positions, atoms.map(\.position))
    }

    @MainActor
    func testRemoveResiduesCompactsOnceAndRebuildsIndicesAndGeometry() throws {
        let atoms = [atom(0), atom(1, insertion: "A"), atom(2, chain: "B"), atom(3),
                     atom(4, name: "DOD", hetero: true), atom(5, name: "H2O", hetero: true)]
        let bonds = [
            Bond(id: 1, atomIndex1: 0, atomIndex2: 1),
            Bond(id: 2, atomIndex1: 0, atomIndex2: 3, order: .double),
            Bond(id: 3, atomIndex1: 3, atomIndex2: 2, isRotatable: true),
            Bond(id: 4, atomIndex1: -1, atomIndex2: 1)
        ]
        let molecule = Molecule(name: "Remove", atoms: atoms, bonds: bonds)
        XCTAssertEqual(molecule.residues.filter(\.isWater).count, 2)
        for i in [-1, atoms.count] {
            XCTAssertNil(molecule.residue(forAtom: i))
            XCTAssertNil(molecule.residueIndex(forAtom: i))
            XCTAssertTrue(molecule.neighbors(of: i).isEmpty)
            XCTAssertTrue(molecule.atomIndices(forResidueIndex: i).isEmpty)
        }
        molecule.removeResidues(at: [-1, 1, 3, 4, 99])
        XCTAssertEqual(molecule.atoms.map(\.id), [0, 2, 3])
        XCTAssertEqual(molecule.positions, [0, 2, 3].map { atoms[$0].position })
        XCTAssertEqual(molecule.residues.map(\.atomIndices), [[0, 2], [1]])
        XCTAssertEqual(molecule.neighbors(of: 2), [0, 1])
        XCTAssertEqual(molecule.bonds.map(\.id), [2, 3])
        XCTAssertEqual(molecule.bonds.first?.order, .double)
        XCTAssertTrue(try XCTUnwrap(molecule.bonds.last).isRotatable)
        XCTAssertEqual(molecule.residueIndex(forAtom: 2), 0)
        XCTAssertEqual(molecule.residue(forAtom: 1)?.chainID, "B")
        molecule.removeResidues(at: [0, 1])
        XCTAssertTrue(molecule.atoms.isEmpty && molecule.bonds.isEmpty && molecule.chains.isEmpty)
        XCTAssertNil(molecule.residue(forAtom: 0))
        XCTAssertEqual(molecule.center, .zero)
        XCTAssertEqual(molecule.radius, 5)
    }

    func testPDBHeadersAndInsertionsWithCRLF() throws {
        let input = [
            "HEADER    INDEX TEST",
            "TITLE     FIRST PART",
            "TITLE    2SECOND PART",
            "REMARK   2 RESOLUTION.    1.65 ANGSTROMS.",
            "ATOM      1  N   ALA A  52       0.000   0.000   0.000  1.00 10.00           N",
            "ATOM      2  N   ALA A  52A      7.000   0.000   0.000  1.00 10.00           N",
            "HETATM    3  O   HOH A  57       3.000   3.000   2.000  1.00 10.00           O",
            "HETATM    4  O   HOH A  57B      8.000   3.000   2.000  1.00 10.00           O",
            "END"
        ].joined(separator: "\r\n")
        let parsed = PDBParser.parse(input)
        let protein = try XCTUnwrap(parsed.protein)
        XCTAssertEqual(parsed.header.classification, "INDEX TEST")
        XCTAssertEqual(parsed.header.title, "FIRST PART SECOND PART")
        XCTAssertEqual(parsed.header.resolution, 1.65)
        XCTAssertEqual(parsed.waterCount, 2)
        XCTAssertEqual(protein.atoms.map(\.insertionCode), ["", "A", "", "B"])
        XCTAssertEqual(protein.atoms.map(\.position.x), [0, 7, 3, 8])
    }

    @MainActor
    private func pixels(_ renderer: Renderer) throws -> Data {
        let image = try XCTUnwrap(renderer.snapshot(width: 128, height: 128))
        return try XCTUnwrap(image.dataProvider?.data) as Data
    }

    @MainActor
    func testLigandCarbonSwatchesUpdateRibbonAndAtomViews() throws {
        guard let renderer = Renderer.makeWindowless() else { throw XCTSkip("Metal unavailable") }
        let vm = AppViewModel()
        vm.renderer = renderer
        vm.replaceReceptor(Molecule(name: "Receptor", atoms: [atom(3)]))
        vm.setLigandForDocking(Molecule(name: "Ligand", atoms: [atom(0), atom(1)]))
        renderer.fitToContent()
        for mode in [RenderMode.ribbon, .ballAndStick] {
            vm.setRenderMode(mode)
            vm.setColorScheme(.ligandFocus)
            let gold = try pixels(renderer)
            XCTAssertEqual(renderer.ligandCarbonColor, WorkspaceState.focusGold)
            vm.workspace.ligandColorCarbonsOnly = false
            vm.setLigandCarbonColor(WorkspaceState.cpkCarbon)
            XCTAssertTrue(renderer.ligandColorCarbonsOnly)
            XCTAssertNotEqual(try pixels(renderer), gold)
            XCTAssertEqual(renderer.ligandCarbonColor, WorkspaceState.cpkCarbon)
            vm.setLigandCarbonColor(WorkspaceState.focusGold)
            XCTAssertEqual(try pixels(renderer), gold)
            vm.setColorScheme(.element)
            XCTAssertNil(renderer.ligandCarbonColor)
        }
    }

    @MainActor
    func testSurfaceAppearsAndClearsWithLigandOrReceptor() async throws {
        guard let renderer = Renderer.makeWindowless() else { throw XCTSkip("Metal unavailable") }
        let vm = AppViewModel()
        vm.renderer = renderer
        vm.setSurfaceVisible(true)
        XCTAssertFalse(vm.workspace.showSurface)
        for hasReceptor in [false, true] {
            if hasReceptor {
                vm.replaceReceptor(Molecule(name: "Receptor", atoms: [atom(3), atom(4)]))
            }
            vm.setLigandForDocking(Molecule(name: "Ligand", atoms: [atom(0), atom(1)]))
            XCTAssertTrue(vm.molecules.surfaceMolecule === (hasReceptor ? vm.molecules.protein : vm.molecules.ligand))
            renderer.fitToContent()
            let original = try pixels(renderer)
            vm.setSurfaceVisible(true)
            vm.setSurfaceVisible(true)
            await vm.surfaceTask?.value
            XCTAssertTrue(vm.workspace.showSurface)
            XCTAssertFalse(vm.workspace.isGeneratingSurface)
            XCTAssertNotEqual(try pixels(renderer), original)
            vm.setSurfaceColorMode(.hydrophobicity)
            await vm.surfaceTask?.value
            XCTAssertNotNil(vm.workspace.surfaceLegend)
            vm.setSurfaceVisible(false)
            XCTAssertNil(vm.workspace.surfaceLegend)
            XCTAssertEqual(try pixels(renderer), original)

            vm.setSurfaceColorMode(.uniform)
            vm.setSurfaceVisible(true)
            let pending = vm.surfaceTask
            if hasReceptor { vm.clearProtein() } else { vm.clearLigand() }
            await pending?.value
            XCTAssertFalse(vm.workspace.showSurface)
            XCTAssertFalse(vm.workspace.isGeneratingSurface)
            XCTAssertNil(vm.workspace.surfaceLegend)
        }

        let hydrogen = Atom(id: 0, element: .H, position: .zero)
        vm.setLigandForDocking(Molecule(name: "No heavy atoms", atoms: [hydrogen]))
        vm.setSurfaceVisible(true)
        await vm.surfaceTask?.value
        XCTAssertFalse(vm.workspace.showSurface)
        XCTAssertFalse(vm.workspace.isGeneratingSurface)
    }

    @MainActor
    func testVisibleAtomsKeepGlobalIndicesAfterFilteringAndPicking() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let view = MTKView(frame: .zero, device: device)
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = 4
        let renderer = try XCTUnwrap(Renderer(mtkView: view))
        let vm = AppViewModel()
        vm.renderer = renderer
        vm.workspace.renderMode = .ballAndStick
        vm.replaceReceptor(Molecule(name: "Receptor", atoms: [atom(50), atom(51, chain: "B"), atom(52)]))
        vm.setLigandForDocking(Molecule(name: "Ligand", atoms: [atom(0), atom(1)]))
        vm.workspace.showProtein = false
        vm.workspace.showLigand = true
        vm.workspace.hiddenAtomIndices = [3]
        vm.pushToRenderer()
        renderer.camera.target = SIMD3(1, 2, 3)
        let size = SIMD2<Float>(400, 400)
        XCTAssertEqual(renderer.pickAtom(at: size / 2, viewportSize: size), 4)
        XCTAssertEqual(renderer.atomsInRect(rectMin: .zero, rectMax: size, viewportSize: size), [4])
        vm.selectAtom(4)
        XCTAssertEqual(vm.selectedAtom?.residueName, "LIG")
        XCTAssertTrue(vm.workspace.selectedResidueIndices.isEmpty)
        vm.workspace.showProtein = true
        vm.workspace.hiddenChainIDs = ["B"]
        vm.workspace.hiddenAtomIndices = [0]
        vm.pushToRenderer()
        renderer.camera.target = SIMD3(52, 2, 3)
        XCTAssertEqual(renderer.pickAtom(at: size / 2, viewportSize: size), 2)
    }

    @MainActor
    func testLigandSelectionNeverSelectsProteinResidueOrChainWithSameIndex() {
        let vm = AppViewModel()
        vm.replaceReceptor(Molecule(name: "Receptor", atoms: [atom(0, chain: "L")]))
        vm.setLigandForDocking(Molecule(name: "Ligand", atoms: [atom(0), atom(1)]))
        vm.workspace.selectionMode = .residue
        vm.selectAtom(0)
        vm.selectAtom(1, toggle: true)
        XCTAssertEqual(vm.workspace.selectedAtomIndices, [0, 1, 2])
        XCTAssertEqual(vm.workspace.selectedResidueIndices, [0])
        vm.selectAtom(2, toggle: true)
        XCTAssertEqual(vm.workspace.selectedAtomIndices, [0])
        vm.handleBoxSelection(atomIndices: [1], addToExisting: false)
        XCTAssertTrue(vm.workspace.selectedResidueIndices.isEmpty)
        XCTAssertEqual(vm.workspace.selectedAtomIndices, [1, 2])
        vm.selectChainOfAtom(2)
        XCTAssertEqual(vm.workspace.selectedAtomIndices, [1, 2])
    }

    @MainActor
    func testSameNameGroupsRemainIndependentAfterSaveAndDeletion() throws {
        let db = LigandDatabase()
        let a = LigandEntry(name: "same", smiles: "C")
        let b = LigandEntry(name: "same", smiles: "CC")
        var first = LigandEntry(name: "form A", smiles: "C")
        var second = LigandEntry(name: "form B", smiles: "CC")
        first.parentName = a.name
        first.parentID = a.id
        second.parentName = b.name
        second.parentID = b.id
        db.replaceWithProjectEntries([a, b, first, second])
        XCTAssertEqual(db.compoundGroups.map(\.allEntryIDs), [[a.id, first.id], [b.id, second.id]])
        db.replaceWithProjectEntries(try LigandDatabase.decodeEntries(from: db.encodeToData()))
        XCTAssertEqual(db.compoundGroups.map(\.allEntryIDs), [[a.id, first.id], [b.id, second.id]])
        XCTAssertThrowsError(try LigandConsole.resolve("same", in: db))
        db.rename(a, to: "changed")
        XCTAssertEqual(db.entries[2].parentName, "changed")
        XCTAssertEqual(db.entries[3].parentName, "same")
        db.remove(ids: db.compoundGroups[0].allEntryIDs)
        XCTAssertEqual(db.compoundGroups.map(\.allEntryIDs), [[b.id, second.id]])
        XCTAssertEqual(db.entries.map(\.id), [b.id, second.id])
    }

    @MainActor
    func testLegacyDatabaseOnlyLinksUnambiguousParents() throws {
        let db = LigandDatabase()
        let a = LigandEntry(name: "same", smiles: "C")
        let b = LigandEntry(name: "same", smiles: "CC")
        let unique = LigandEntry(name: "unique", smiles: "CO")
        var ambiguous = LigandEntry(name: "form A", smiles: "C")
        var certain = LigandEntry(name: "form B", smiles: "CO")
        ambiguous.parentName = a.name
        certain.parentName = unique.name
        let encoded = try db.encodeToData([a, b, unique, ambiguous, certain])
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        var entries = try XCTUnwrap(json["entries"] as? [[String: Any]])
        for i in entries.indices {
            entries[i].removeValue(forKey: "id")
            entries[i].removeValue(forKey: "parentID")
        }
        json["entries"] = entries
        json["version"] = 6
        let decoded = try LigandDatabase.decodeEntries(from: JSONSerialization.data(withJSONObject: json))
        XCTAssertNil(decoded[3].parentID)
        XCTAssertEqual(decoded[4].parentID, decoded[2].id)
        XCTAssertEqual(CompoundGroup.buildGroups(from: decoded).count, 4)
    }

    @MainActor
    func testBatchQueueSurvivesRejectedLaunchAndDeduplicatesByID() {
        let vm = AppViewModel()
        let site = DockingSite(viewModel: vm)
        vm.replaceReceptor(Molecule(name: "Test", atoms: [atom(0)]))
        let a = LigandEntry(name: "same", smiles: "C", atoms: [atom(0)], isPrepared: true)
        let b = LigandEntry(name: "same", smiles: "CC", atoms: [atom(0), atom(1)], isPrepared: true)
        vm.queueLigandsForBatchDocking([a])
        XCTAssertEqual(site.runTitle, "Run Batch (1)")
        XCTAssertFalse(site.launch())
        XCTAssertEqual(vm.docking.batchQueue.map(\.id), [a.id])
        let first = vm.molecules.ligand
        vm.queueLigandsForBatchDocking([a, b])
        vm.queueLigandsForBatchDocking([])
        XCTAssertTrue(vm.molecules.ligand === first)
        vm.docking.gridInitialized = true
        vm.docking.gridHalfSize = SIMD3(repeating: 8)
        XCTAssertNil(site.launchIssue)
        vm.docking.specializedRun = "Busy"
        XCTAssertFalse(site.launch())
        XCTAssertNil(vm.docking.selectedPocket)
        XCTAssertEqual(vm.docking.batchQueue.map(\.id), [a.id, b.id])
        vm.docking.specializedRun = nil
        site.ensurePocketFromGrid()
        XCTAssertEqual(vm.docking.selectedPocket?.size, SIMD3(repeating: 8))
    }

    @MainActor
    func testCancelledPreparationCannotOverwriteReplacementOrClearNewActivity() async throws {
        let vm = AppViewModel()
        vm.replaceReceptor(Molecule(name: "A", atoms: [atom(0)]))
        let old = try XCTUnwrap(vm.addHydrogens())
        XCTAssertNil(vm.addHydrogens())
        vm.cancelPreparation()
        let b = Molecule(name: "B", atoms: [atom(1)])
        vm.replaceReceptor(b)
        let next = vm.startPreparation { try? await Task.sleep(for: .seconds(5)) }
        await old.value
        XCTAssertTrue(old.isCancelled)
        XCTAssertTrue(vm.molecules.protein === b)
        XCTAssertTrue(vm.molecules.isMinimizing)
        vm.cancelPreparation()
        await next.value
        XCTAssertFalse(vm.molecules.isMinimizing)
        XCTAssertTrue(vm.preparationLog.isEmpty)
    }

    @MainActor
    func testFailedAndCancelledLoadsPreserveInputsAndReplacementClearsDerivedState() async throws {
        let vm = AppViewModel()
        vm.replaceReceptor(Molecule(name: "A", atoms: [atom(0)]), rawPDB: "original")
        vm.setLigandForDocking(Molecule(name: "L", atoms: [atom(0)]), entryID: UUID())
        vm.setLigandConformers([([atom(0)], [], 0)])
        vm.molecules.proteinPrepared = true
        vm.docking.gridInitialized = true
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".sdf")
        let old = try XCTUnwrap(vm.loadFromFile(url: url))
        vm.cancelLoading()
        let current = try XCTUnwrap(vm.loadFromFile(url: url))
        let cancelled = await old.value
        let loaded = await current.value
        XCTAssertFalse(cancelled || loaded)
        XCTAssertFalse(vm.workspace.isLoading)
        XCTAssertNotNil(vm.activeLigandEntryID)
        XCTAssertEqual(vm.workspace.ligandConformers.count, 1)
        let sdf = SDFWriter.write(molecules: [("M", [atom(1)], [], [:])])
        try sdf.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }
        let replacement = try XCTUnwrap(vm.loadFromFile(url: url))
        let accepted = await replacement.value
        XCTAssertTrue(accepted)
        XCTAssertEqual(vm.molecules.ligand?.name, "M")
        XCTAssertNil(vm.activeLigandEntryID)
        XCTAssertTrue(vm.workspace.ligandConformers.isEmpty)
        XCTAssertTrue(vm.docking.gridInitialized)
        vm.replaceReceptor(Molecule(name: "B", atoms: [atom(2)]))
        XCTAssertFalse(vm.docking.gridInitialized)
        XCTAssertFalse(vm.molecules.proteinPrepared)
        XCTAssertNil(vm.molecules.rawPDBContent)
        XCTAssertNil(vm.molecules.ligand)
    }

    @MainActor
    func testFinderScriptsWaitForExplicitActionAcrossLaunch() {
        let delegate = DruseAppDelegate()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("first.druse")
        let later = url.deletingLastPathComponent().appendingPathComponent("second.druse")
        delegate.application(NSApp, open: [url, url.appendingPathExtension("txt")])
        let vm = AppViewModel()
        delegate.viewModel = vm
        XCTAssertEqual(vm.workspace.pendingScripts, [url])
        delegate.application(NSApp, open: [later])
        XCTAssertEqual(vm.workspace.pendingScripts, [url, later])
    }

    @MainActor
    func testReplacingSameLengthResultsInvalidatesSelectionAndRevision() {
        var coordinator = DockingCoordinator()
        let pose = DockingResult(
            id: 0, pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(real: 1, imag: .zero), torsions: []),
            energy: -5, stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
            torsionPenalty: 0, generation: 1, transformedAtomPositions: [.zero])
        coordinator.dockingResults = [pose]
        coordinator.activePoseIndex = 0
        coordinator.selectedPoseIndices = [0]
        let revision = coordinator.resultRevision
        var replacement = pose
        replacement.energy = -4
        coordinator.dockingResults = [replacement]
        XCTAssertNotEqual(coordinator.resultRevision, revision)
        XCTAssertNil(coordinator.activePoseIndex)
        XCTAssertTrue(coordinator.selectedPoseIndices.isEmpty)
    }

    @MainActor
    func testCombinedTemplateConstraintsAreValidatedBeforeBindingAndResetBetweenRuns() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let engine = try XCTUnwrap(DockingEngine(device: device))
        let vm = AppViewModel()
        let protein = Molecule(name: "A", atoms: [atom(0)])
        var target = PharmacophoreConstraintDef(targetScope: .residue, interactionType: .hydrophobic, sourceType: .receptor)
        target.targetPositions = Array(repeating: .zero, count: 48)
        var tether = PharmacophoreConstraintDef(targetScope: .atom, interactionType: .hydrophobic,
                                                sourceType: .ligand, ligandAtomIndex: 0)
        tether.targetPositions = [.zero]
        try vm.attachReceptor(protein, to: engine, constraints: [tether], hardCoreAtoms: [0])
        let other = Molecule(name: "B", atoms: [atom(1)])
        XCTAssertThrowsError(try vm.attachReceptor(other, to: engine, constraints: [target, tether]))
        XCTAssertTrue(engine.proteinStructure === protein)
        XCTAssertEqual(engine.activeTemplateHardCoreAtoms, [0])
        XCTAssertEqual(engine.activeConstraintDefs.map(\.id), [tether.id])
        try vm.attachReceptor(other, to: engine, constraints: [])
        XCTAssertTrue(engine.activeConstraintDefs.isEmpty)
        XCTAssertTrue(engine.activeTemplateHardCoreAtoms.isEmpty)
    }

    @MainActor
    func testNamedLigandMetadataRequiresUnambiguousIdentity() {
        let vm = AppViewModel()
        let first = LigandEntry(name: "same", smiles: "C")
        let second = LigandEntry(name: "same", smiles: "CC")
        vm.ligandDB.replaceWithProjectEntries([first, second])
        let ligand = Molecule(name: "same", atoms: [atom(0)])
        XCTAssertNil(vm.ensureLigandHasSMILES(ligand).smiles)
        vm.activeLigandEntryID = second.id
        XCTAssertEqual(vm.ensureLigandHasSMILES(ligand).smiles, "CC")
    }

    @MainActor
    func testConstraintValidationRejectsInvalidOrOverflowingSetAtomically() {
        let vm = AppViewModel()
        var original = PharmacophoreConstraintDef(targetScope: .atom, interactionType: .hydrophobic, sourceType: .receptor)
        original.targetPositions = [.zero]
        XCTAssertTrue(vm.addPharmacophoreConstraint(original))
        var expanded = PharmacophoreConstraintDef(targetScope: .residue, interactionType: .hydrophobic, sourceType: .receptor)
        expanded.targetPositions = Array(repeating: .zero, count: 48)
        XCTAssertFalse(vm.addPharmacophoreConstraint(expanded))
        XCTAssertEqual(vm.docking.pharmacophoreConstraints.map(\.id), [original.id])
        expanded.targetPositions = [SIMD3(.nan, 0, 0)]
        XCTAssertFalse(vm.applyConstraints([expanded]))
        XCTAssertEqual(vm.docking.pharmacophoreConstraints.map(\.id), [original.id])
        expanded.targetPositions = Array(repeating: .zero, count: 47)
        XCTAssertTrue(vm.addPharmacophoreConstraint(expanded))
        let gpu = PharmacophoreConstraintDef.toGPUBuffers(
            constraints: vm.docking.pharmacophoreConstraints, atoms: [], residues: [])
        XCTAssertEqual(gpu.constraints.count, 48)
        XCTAssertEqual(gpu.params.numGroups, 2)
    }
}
