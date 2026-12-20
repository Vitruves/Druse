// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
@testable import Druse

/// Fast core tests — no GPU, no network. ~10s total.
/// Validates RDKit bridge, parsers, protein preparation, protonation, fragments, and config.
final class CoreTests: XCTestCase {

    func testLeaderClusteringKeepsThresholdsAndRejectsMemberDuplicates() {
        let offsets: [Float] = [0, 0.99, 1, 1.9, 2]
        let poses = offsets.enumerated().map { index, offset in
            DockingResult(id: index, pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(), torsions: []),
                          energy: Float(index), stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
                          torsionPenalty: 0, generation: 0, transformedAtomPositions: [SIMD3(offset, 0, 0)])
        }
        let selected = DockingEngine.leaderClusters(poses.reversed())
        XCTAssertEqual(selected.map(\.id), [0, 2, 4])
        XCTAssertEqual(selected.map(\.clusterID), [0, 0, 1])
        XCTAssertEqual(selected.map(\.clusterRank), [0, 1, 0])
    }

    func testOpenMMReceptorBondsRespectChainResidueDistanceAndOrder() {
        let sites: [(Int, String, Float)] = [
            (4, "A", 0), (4, "B", 1), (6, "A", 1.5), (5, "A", 1),
            (4, "A", 0.5), (4, "A", 1.9), (3, "A", -1)
        ]
        let atoms = sites.enumerated().map { index, site in
            Atom(id: index, element: .C, position: SIMD3(site.2, 0, 0),
                 name: "C", residueSeq: site.0, chainID: site.1)
        }
        let receptor = OpenMMPocketRefiner.shared.prepareReceptor(atoms, center: .zero, halfExtent: .one)
        var expected: [[Int]] = []
        for i in atoms.indices {
            for j in atoms.indices where j > i && atoms[i].chainID == atoms[j].chainID
                && abs(atoms[i].residueSeq - atoms[j].residueSeq) <= 1 {
                let distance = simd_distance(atoms[i].position, atoms[j].position)
                if distance > 0.5 && distance < 1.9 { expected.append([i, j]) }
            }
        }
        XCTAssertEqual(receptor.bonds.map { [Int($0.atom1), Int($0.atom2)] }, expected)
        for bond in receptor.bonds {
            let length = simd_distance(atoms[Int(bond.atom1)].position, atoms[Int(bond.atom2)].position)
            XCTAssertEqual(bond.lengthNm, length / 10, accuracy: 1e-6)
        }
    }

    // MARK: - RDKit Bridge

    func testTemplateMappingDistinguishesEthylFromVinylAtAStereocenter() throws {
        let elements: [Element] = [.C, .F, .C, .C, .C, .C]
        let positions: [SIMD3<Float>] = [
            [0, 0, 0], [1.32, 0, 0.45], [-0.8, 1.25, 0.4], [-1.6, 1.6, -0.5],
            [-0.8, -1.25, 0.4], [-1.5, -2, -0.6]
        ]
        let template = elements.indices.map { Atom(id: $0, element: elements[$0], position: positions[$0]) }
        let target = elements.indices.map { Atom(id: $0, element: elements[$0], position: .zero) }
        func bonds(vinylStart: Int) -> [Bond] {
            [(0, 1), (0, 2), (2, 3), (0, 4), (4, 5)].enumerated().map { id, edge in
                Bond(id: id, atomIndex1: edge.0, atomIndex2: edge.1, order: edge.0 == vinylStart ? .double : .single)
            }
        }
        let result = RDKitBridge.prepareOnTemplate(
            template: (template, bonds(vinylStart: 2)), atoms: target,
            bonds: bonds(vinylStart: 4), name: "Reordered", minimize: false, computeCharges: false)
        let placed = try XCTUnwrap(result.molecule, result.error ?? "")
        XCTAssertEqual(placed.atoms.map(\.position), [0, 1, 4, 5, 2, 3].map { positions[$0] })
    }

    func testTopologyOnlyFormKeepsTemplateHandednessWhenPlacingHydrogen() throws {
        let bonds = (1...3).map { Bond(id: $0 - 1, atomIndex1: 0, atomIndex2: $0) }
        let target = [Element.C, .F, .Cl, .Br, .H].enumerated().map {
            Atom(id: $0.offset, element: $0.element, position: .zero)
        }
        for side in [Float(1), -1] {
            var template = Array(target.prefix(4))
            template[1].position = [1.28, 0, side * 0.45]
            template[2].position = [-0.84, 1.45, side * 0.59]
            template[3].position = [-0.91, -1.58, side * 0.65]
            for minimize in [false, true] {
                let result = RDKitBridge.prepareOnTemplate(
                    template: (template, bonds), atoms: target,
                    bonds: bonds + [Bond(id: 3, atomIndex1: 0, atomIndex2: 4)],
                    name: "Chiral", minimize: minimize, computeCharges: true)
                let placed = try XCTUnwrap(result.molecule, result.error ?? "")
                XCTAssertEqual(placed.atoms.map(\.element), target.map(\.element))
                let p = placed.atoms.map(\.position)
                // Three heavy neighbours form a face above or below carbon.
                // Its hydrogen must point out of the opposite face.
                XCTAssertLessThan(side * (p[4].z - p[0].z), -0.5)
                XCTAssertGreaterThan(side * simd_dot(p[1] - p[0], simd_cross(p[2] - p[0], p[3] - p[0])), 1)
            }
        }
    }

    func testSmilesToMolecule() {
        let (mol, err) = RDKitBridge.smilesToMolecule(
            smiles: "CC(=O)Oc1ccccc1C(=O)O", name: "Aspirin", numConformers: 1, minimize: true)
        XCTAssertNil(err, "RDKit error: \(err ?? "")")
        guard let mol else { XCTFail("No molecule returned"); return }
        XCTAssertEqual(mol.atoms.count, 21, "Aspirin C9H8O4 = 21 atoms with H")
        XCTAssertTrue(mol.bonds.count > 0)
        for atom in mol.atoms {
            XCTAssertFalse(atom.position.x.isNaN || atom.position.y.isNaN || atom.position.z.isNaN,
                "Atom \(atom.id) has NaN position")
        }

        // Invalid SMILES
        let (bad, badErr) = RDKitBridge.smilesToMolecule(smiles: "NOT_A_SMILES")
        XCTAssertNil(bad)
        XCTAssertNotNil(badErr)
    }

    func testDescriptorsAndDrugLikeness() {
        // Caffeine: MW=194, Lipinski pass
        guard let d = RDKitBridge.computeDescriptors(
            smiles: "Cn1c(=O)c2c(ncn2C)n(C)c1=O") else {
            XCTFail("Caffeine descriptors failed"); return
        }
        XCTAssertEqual(d.molecularWeight, 194.19, accuracy: 1.0)
        XCTAssertEqual(d.hbd, 0, "Caffeine has no H-bond donors")
        XCTAssertEqual(d.rings, 2)
        XCTAssertTrue(d.lipinski, "Caffeine should pass Lipinski")
        XCTAssertTrue(d.veber, "Caffeine should pass Veber")

        // Large cyclic peptide: Lipinski fail
        let large = "CC(C)CC1NC(=O)C(CC(C)C)N(C)C(=O)C(CC(C)C)N(C)C(=O)C(CC(C)C)NC(=O)C(C(C)C)NC(=O)C(CC(C)C)N(C)C(=O)C(CC(C)C)NC1=O"
        guard let d2 = RDKitBridge.computeDescriptors(smiles: large) else {
            XCTFail("Large peptide descriptors failed"); return
        }
        XCTAssertTrue(d2.molecularWeight > 500)
        XCTAssertFalse(d2.lipinski)
    }

    func testCSVParserHandlesQuotedFields() {
        let csv = "smiles,name,note\n\"CC(=O)O\",\"Acetic acid, sodium-free\",\"quoted \"\"field\"\"\""
        let rows = LigandDatabase.parseDelimitedRows(csv)
        XCTAssertEqual(rows.count, 2)
        XCTAssertEqual(rows[1][0], "CC(=O)O")
        XCTAssertEqual(rows[1][1], "Acetic acid, sodium-free")
        XCTAssertEqual(rows[1][2], "quoted \"field\"")
    }

    func testGasteigerCharges() {
        let (mol, _, _, err) = RDKitBridge.prepareLigand(
            smiles: "CC(=O)O", name: "AceticAcid", numConformers: 1, computeCharges: true)
        XCTAssertNil(err)
        guard let m = mol else { XCTFail("Prep failed"); return }
        XCTAssertTrue(m.atoms.contains { $0.charge != 0.0 }, "Should compute non-zero charges")
        for o in m.atoms where o.element == .O {
            XCTAssertLessThan(o.charge, 0, "Oxygen should have negative Gasteiger charge, got \(o.charge)")
        }
    }

    func testConformerGeneration() {
        let conformers = RDKitBridge.generateConformers(
            smiles: "CCCCCCCC", name: "Octane", count: 10, minimize: true)
        XCTAssertGreaterThanOrEqual(conformers.count, 5, "Octane should produce ≥5 conformers")
        // Energy-sorted
        for i in 1..<conformers.count {
            XCTAssertGreaterThanOrEqual(conformers[i].energy, conformers[i-1].energy,
                "Conformers not sorted by energy at \(i)")
        }
        // Geometric diversity
        if conformers.count >= 2 {
            let first = conformers[0].molecule.atoms.map(\.position)
            let last = conformers.last!.molecule.atoms.map(\.position)
            let n = min(first.count, last.count)
            var sum: Float = 0
            for i in 0..<n { sum += simd_distance_squared(first[i], last[i]) }
            XCTAssertGreaterThan(sqrt(sum / Float(n)), 0.01, "Conformers should differ geometrically")
        }
    }

    func testTorsionTree() {
        // Butane: flexible
        let butane = RDKitBridge.buildTorsionTree(smiles: "CCCC")
        XCTAssertNotNil(butane)
        XCTAssertGreaterThanOrEqual(butane!.count, 1, "Butane should have ≥1 rotatable bond")
        for edge in butane! {
            XCTAssertNotEqual(edge.atom1, edge.atom2)
            XCTAssertFalse(edge.movingAtoms.isEmpty)
        }
        // Benzene: rigid
        XCTAssertEqual(RDKitBridge.buildTorsionTree(smiles: "c1ccccc1")?.count, 0,
            "Benzene should have 0 rotatable bonds")
        // Ibuprofen: multiple torsions
        XCTAssertGreaterThanOrEqual(
            RDKitBridge.buildTorsionTree(smiles: "CC(C)Cc1ccc(cc1)C(C)C(=O)O")?.count ?? 0, 2,
            "Ibuprofen should have ≥2 rotatable bonds")
    }

    func testMorganFingerprint() {
        let fp = RDKitBridge.morganFingerprint(smiles: "c1ccccc1", radius: 2, nBits: 2048)
        XCTAssertEqual(fp.count, 2048)
        XCTAssertGreaterThan(fp.filter { $0 == 1.0 }.count, 0, "Benzene should have set bits")
        for (i, bit) in fp.enumerated() {
            XCTAssertTrue(bit == 0.0 || bit == 1.0, "Bit \(i) = \(bit), must be 0 or 1")
        }
    }

    // MARK: - Fragment Decomposition & Similarity

    func testFragmentDecomposition() {
        // Benzene: 1 rigid fragment
        guard let benz = RDKitBridge.decomposeFragments(smiles: "c1ccccc1") else {
            XCTFail("Benzene decomposition failed"); return
        }
        XCTAssertEqual(benz.numFragments, 1)
        XCTAssertEqual(benz.connections.count, 0)

        // Ibuprofen: multiple fragments
        guard let ibu = RDKitBridge.decomposeFragments(
            smiles: "CC(C)Cc1ccc(cc1)C(C)C(=O)O") else {
            XCTFail("Ibuprofen decomposition failed"); return
        }
        XCTAssertGreaterThanOrEqual(ibu.numFragments, 2)
        for (i, size) in ibu.fragmentSizes.enumerated() {
            XCTAssertGreaterThan(size, 0, "Fragment \(i) is empty")
        }

        // Imatinib: many rigid fragments
        let imatinib = "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"
        guard let ima = RDKitBridge.decomposeFragments(smiles: imatinib) else {
            XCTFail("Imatinib decomposition failed"); return
        }
        XCTAssertGreaterThanOrEqual(ima.numFragments, 3)
        XCTAssertGreaterThanOrEqual(ima.connections.count, 2)
        let totalAssigned = ima.fragmentSizes.reduce(Int32(0), +)
        XCTAssertEqual(Int(totalAssigned), ima.fragmentMembership.count,
            "All heavy atoms should be assigned to fragments")

        // Invalid SMILES
        XCTAssertNil(RDKitBridge.decomposeFragments(smiles: "NOT_VALID"))
    }

    func testScaffoldMatchingAndSimilarity() {
        // Aspirin contains benzene ring
        guard let match = RDKitBridge.matchScaffold(
            smiles: "CC(=O)Oc1ccccc1C(=O)O", scaffoldSMARTS: "c1ccccc1") else {
            XCTFail("matchScaffold returned nil"); return
        }
        XCTAssertTrue(match.hasMatch, "Aspirin should contain benzene")
        XCTAssertEqual(match.matchedAtomIndices.count, 6)

        // Butane does not contain benzene
        XCTAssertFalse(
            RDKitBridge.matchScaffold(smiles: "CCCC", scaffoldSMARTS: "c1ccccc1")?.hasMatch ?? true)

        // Tanimoto similarity
        XCTAssertEqual(
            RDKitBridge.tanimotoSimilarity(smiles1: "c1ccccc1", smiles2: "c1ccccc1"),
            1.0, accuracy: 0.001, "Identical molecules should have Tanimoto = 1.0")
        XCTAssertLessThan(
            RDKitBridge.tanimotoSimilarity(smiles1: "c1ccccc1", smiles2: "CCCCCCCCCCCCCCCCCCCC"),
            0.3, "Benzene vs long alkane should be very different")
        XCTAssertGreaterThan(
            RDKitBridge.tanimotoSimilarity(
                smiles1: "CC(=O)Oc1ccccc1C(=O)O", smiles2: "OC(=O)c1ccccc1O"),
            0.3, "Aspirin vs salicylic acid should be related")
    }

    // MARK: - AutoTune Search Method

    func testAutoTuneSearchMethodSelection() {
        for torsions in [0, 3, 6, 7, 8, 12, 32] {
            let config = DockingConfig.autoTune(
                proteinAtomCount: 3000, pocketVolume: 800, pocketBuriedness: 0.5,
                ligandHeavyAtoms: 40, ligandRotatableBonds: torsions)
            XCTAssertEqual(config.searchMethod, torsions <= 6 ? .genetic : .parallelTempering)
        }
    }

    func testFragmentDecompositionPreservesHeavyAtomOrderWithoutSMILES() throws {
        // Deliberately shuffled butane with an interleaved explicit hydrogen.
        let elements: [Element] = [.C, .H, .C, .C, .C]
        let atoms = elements.enumerated().map { index, element in
            Atom(id: index, element: element, position: SIMD3(Float(index), 0, 0))
        }
        let bonds = [(0, 4), (4, 2), (2, 3), (0, 1)].enumerated().map {
            Bond(id: $0.offset, atomIndex1: $0.element.0, atomIndex2: $0.element.1)
        }
        let block = SDFWriter.molBlock(name: "test", atoms: atoms, bonds: bonds, includeTerminator: false)
        let axes = [TorsionEdge(atom1: 1, atom2: 3, movingStart: 0, movingCount: 2)]
        let fragments = try XCTUnwrap(RDKitBridge.decomposeFragments(molBlock: block, torsionEdges: axes))
        XCTAssertEqual(fragments.fragmentMembership, [0, 1, 1, 0])
        XCTAssertEqual(fragments.fragmentSizes, [2, 2])
        let connection = try XCTUnwrap(fragments.connections.first)
        XCTAssertEqual(connection.atomA, 3)
        XCTAssertEqual(connection.atomB, 1)
        XCTAssertNil(RDKitBridge.decomposeFragments(molBlock: "invalid", torsionEdges: axes))
        XCTAssertNil(RDKitBridge.decomposeFragments(molBlock: block, torsionEdges: axes + axes))
        let rigid = try XCTUnwrap(RDKitBridge.decomposeFragments(molBlock: block, torsionEdges: []))
        XCTAssertEqual(rigid.fragmentSizes, [4])
        XCTAssertTrue(rigid.connections.isEmpty)
    }

    @MainActor
    func testRenderModeStateKeepsLigandSpecificAndGlobalModesConsistent() {
        let viewModel = AppViewModel()

        XCTAssertEqual(viewModel.workspace.effectiveLigandRenderMode, .ballAndStick)

        viewModel.setLigandRenderMode(.spaceFilling)
        XCTAssertEqual(viewModel.workspace.ligandRenderMode, .spaceFilling)
        XCTAssertEqual(viewModel.workspace.effectiveLigandRenderMode, .spaceFilling)

        viewModel.setRenderMode(.wireframe)
        XCTAssertNil(viewModel.workspace.ligandRenderMode)
        XCTAssertEqual(viewModel.workspace.effectiveLigandRenderMode, .wireframe)

        viewModel.setLigandRenderMode(.spaceFilling)
        viewModel.setRenderMode(.ribbon)
        XCTAssertNil(viewModel.workspace.ligandRenderMode)
        XCTAssertEqual(viewModel.workspace.effectiveLigandRenderMode, .ballAndStick)
    }

    @MainActor
    func testSelectionDefaultsToResidueMode() {
        let viewModel = AppViewModel()
        XCTAssertEqual(viewModel.workspace.selectionMode, .residue)
    }

    @MainActor
    func testBoxSelectionHonorsResidueMode() {
        let viewModel = AppViewModel()
        viewModel.molecules.protein = Molecule(
            name: "Test",
            atoms: [
                Atom(id: 0, element: .C, position: .zero, name: "CA", residueName: "ALA", residueSeq: 1, chainID: "A"),
                Atom(id: 1, element: .N, position: SIMD3<Float>(1, 0, 0), name: "N", residueName: "ALA", residueSeq: 1, chainID: "A"),
                Atom(id: 2, element: .C, position: SIMD3<Float>(2, 0, 0), name: "CA", residueName: "GLY", residueSeq: 2, chainID: "A"),
                Atom(id: 3, element: .O, position: SIMD3<Float>(3, 0, 0), name: "O", residueName: "GLY", residueSeq: 2, chainID: "A"),
            ],
            bonds: []
        )

        viewModel.handleBoxSelection(atomIndices: [0], addToExisting: false)

        XCTAssertEqual(viewModel.workspace.selectedResidueIndices, Set([0]))
        XCTAssertEqual(viewModel.workspace.selectedAtomIndices, Set([0, 1]))
    }

    @MainActor
    func testBoxSelectionHonorsAtomMode() {
        let viewModel = AppViewModel()
        viewModel.workspace.selectionMode = .atom
        viewModel.molecules.protein = Molecule(
            name: "Test",
            atoms: [
                Atom(id: 0, element: .C, position: .zero, name: "CA", residueName: "ALA", residueSeq: 1, chainID: "A"),
                Atom(id: 1, element: .N, position: SIMD3<Float>(1, 0, 0), name: "N", residueName: "ALA", residueSeq: 1, chainID: "A"),
            ],
            bonds: []
        )

        viewModel.handleBoxSelection(atomIndices: [0], addToExisting: false)

        XCTAssertTrue(viewModel.workspace.selectedResidueIndices.isEmpty)
        XCTAssertEqual(viewModel.workspace.selectedAtomIndices, Set([0]))
    }

    // MARK: - PDB / mmCIF Parsing

    @MainActor
    func testPDBParser() {
        // Minimal PDB
        let pdb = """
        HEADER    TEST
        ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 10.00           N
        ATOM      2  CA  ALA A   1       2.000   2.000   3.000  1.00 10.00           C
        ATOM      3  C   ALA A   1       3.000   2.000   3.000  1.00 10.00           C
        ATOM      4  O   ALA A   1       3.500   3.000   3.000  1.00 10.00           O
        ATOM      5  CB  ALA A   1       2.000   1.000   4.000  1.00 10.00           C
        END
        """
        let result = PDBParser.parse(pdb)
        XCTAssertEqual(result.protein?.atoms.count, 5)

        // HETATM extraction
        let pdb2 = """
        ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 10.00           C
        ATOM      2  C   ALA A   1       2.000   2.000   3.000  1.00 10.00           C
        HETATM    3  C1  MK1 B   1      10.000  10.000  10.000  1.00 10.00           C
        HETATM    4  O1  MK1 B   1      11.000  10.000  10.000  1.00 10.00           O
        END
        """
        XCTAssertGreaterThanOrEqual(PDBParser.parse(pdb2).ligands.count, 1,
            "Should extract HETATM as ligand")

        // Water counting
        let pdb3 = """
        ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 10.00           C
        HETATM    2  O   HOH A 100      20.000  20.000  20.000  1.00 10.00           O
        HETATM    3  O   HOH A 101      21.000  20.000  20.000  1.00 10.00           O
        END
        """
        XCTAssertEqual(PDBParser.parse(pdb3).waterCount, 2)

        // Alt loc: highest occupancy wins
        let pdb4 = """
        ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
        ATOM      2  CA AALA A   1       1.000   0.000   0.000  0.40 20.00           C
        ATOM      3  CA BALA A   1       5.000   0.000   0.000  0.60 40.00           C
        ATOM      4  C   ALA A   1       2.200   0.000   0.000  1.00 10.00           C
        END
        """
        let cas = PDBParser.parse(pdb4).protein!.atoms.filter {
            $0.name.trimmingCharacters(in: .whitespaces) == "CA"
        }
        XCTAssertEqual(cas.count, 1)
        XCTAssertEqual(cas[0].position.x, 5.0, accuracy: 0.001,
            "Should select alt loc B (higher occupancy)")
    }

    @MainActor
    func testMMCIFParser() throws {
        let mmcif = """
        data_test
        loop_
        _atom_site.group_PDB
        _atom_site.type_symbol
        _atom_site.label_atom_id
        _atom_site.label_comp_id
        _atom_site.label_asym_id
        _atom_site.label_seq_id
        _atom_site.Cartn_x
        _atom_site.Cartn_y
        _atom_site.Cartn_z
        ATOM N N ALA A 1 1.000 2.000 3.000
        ATOM C CA ALA A 1 2.000 2.000 3.000
        ATOM C C ALA A 1 3.000 2.000 3.000
        ATOM O O ALA A 1 3.500 3.000 3.000
        #
        """
        let parsed = try MMCIFParser.parse(content: mmcif, fileName: "test")
        XCTAssertEqual(parsed.atoms.count, 4)
        XCTAssertEqual(parsed.atoms[0].residueName, "ALA")
        XCTAssertEqual(parsed.atoms[0].chainID, "A")
        XCTAssertGreaterThanOrEqual(parsed.bonds.count, 3)
    }

    // MARK: - Protein Preparation

    func testTorsionsMoveHeavyAtomsBeyondTheAxis() throws {
        for smiles in ["CCC", "[H]C([H])([H])C([H])([H])C([H])([H])[H]"] {
            XCTAssertTrue(try XCTUnwrap(RDKitBridge.buildTorsionTree(smiles: smiles)).isEmpty)
        }
        let butane = try XCTUnwrap(RDKitBridge.buildTorsionTree(smiles: "CCCC"))
        XCTAssertEqual(butane.count, 1)
        let centralBond = try XCTUnwrap(butane.first)
        XCTAssertEqual(Set([centralBond.atom1, centralBond.atom2]), [1, 2])
        XCTAssertEqual(centralBond.movingAtoms.count, 2)
    }

    func testChainBreakCappingPreservesInsertionCodesFromPDB() throws {
        let pdb = """
        ATOM      1  N   ALA A  52       0.000   0.000   0.000  1.00 10.00           N
        ATOM      2  C   ALA A  52       2.400   0.000   0.000  1.00 10.00           C
        ATOM      3  N   ALA A  52A      7.000   0.000   0.000  1.00 10.00           N
        ATOM      4  C   ALA A  52A      9.400   0.000   0.000  1.00 10.00           C
        ATOM      5  N   GLY A  53      10.700   0.000   0.000  1.00 10.00           N
        END
        """
        let parsed = try XCTUnwrap(PDBParser.parse(pdb).protein)
        XCTAssertEqual(parsed.atoms.map(\.insertionCode), ["", "", "A", "A", ""])
        let clean = ProteinPreparation.cleanupStructure(atoms: parsed.atoms, bonds: parsed.bonds)
        XCTAssertEqual(clean.report.chainBreaks.count, 1)
        XCTAssertEqual(clean.report.chainBreaks.first?.isCapped, true)
        XCTAssertEqual(clean.report.addedCappingResidues, 2)
        XCTAssertEqual(clean.atoms.filter { $0.residueName == "ACE" }.map(\.insertionCode), ["A", "A", "A"])
        let nme = try XCTUnwrap(clean.atoms.firstIndex { $0.residueName == "NME" && $0.name == "N" })
        let ace = try XCTUnwrap(clean.atoms.firstIndex { $0.residueName == "ACE" && $0.name == "C" })
        func bonded(_ i: Int, _ j: Int) -> Bool {
            clean.bonds.contains { ($0.atomIndex1 == i && $0.atomIndex2 == j) || ($0.atomIndex2 == i && $0.atomIndex1 == j) }
        }
        XCTAssertTrue(bonded(1, nme))
        XCTAssertTrue(bonded(2, ace))
    }

    func testPeptideConnectivitySurvivesReverseInsertionsAndNumberingGaps() throws {
        let pdb = """
        ATOM      1  N   ALA A   1B      0.000   0.000   0.000  1.00 10.00           N
        ATOM      2  C   ALA A   1B      2.400   0.000   0.000  1.00 10.00           C
        ATOM      3  N   GLY A   1A      3.730   0.000   0.000  1.00 10.00           N
        ATOM      4  C   GLY A   1A      6.130   0.000   0.000  1.00 10.00           C
        ATOM      5  N   SER A   3       7.460   0.000   0.000  1.00 10.00           N
        END
        """
        let protein = try XCTUnwrap(PDBParser.parse(pdb).protein)
        let cleaned = ProteinPreparation.cleanupStructure(atoms: protein.atoms, bonds: protein.bonds)
        XCTAssertTrue(cleaned.report.chainBreaks.isEmpty)
        XCTAssertTrue(ProteinPreparation.detectMissingResidues(in: protein.atoms, bonds: protein.bonds).isEmpty)
        XCTAssertEqual(cleaned.report.addedCappingResidues, 0)
        let states = Protonation.predictResidueStates(atoms: protein.atoms, bonds: protein.bonds)
        XCTAssertEqual(states.first { $0.chemicalKind == .nTerminus }?.insertionCode, "B")
    }

    func testProteinPreparation() {
        // Chain break detection (C-N gap > 1.8 Å)
        let atoms = [
            Atom(id: 0, element: .N, position: SIMD3<Float>(0, 0, 0), name: "N",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .C, position: SIMD3<Float>(1.2, 0, 0), name: "CA",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 2, element: .C, position: SIMD3<Float>(2.4, 0, 0), name: "C",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 3, element: .N, position: SIMD3<Float>(6.2, 0, 0), name: "N",
                 residueName: "GLY", residueSeq: 2, chainID: "A"),
            Atom(id: 4, element: .C, position: SIMD3<Float>(7.4, 0, 0), name: "CA",
                 residueName: "GLY", residueSeq: 2, chainID: "A"),
            Atom(id: 5, element: .C, position: SIMD3<Float>(8.6, 0, 0), name: "C",
                 residueName: "GLY", residueSeq: 2, chainID: "A")
        ]
        let breaks = ProteinPreparation.detectChainBreaks(in: atoms)
        XCTAssertEqual(breaks.count, 1)
        XCTAssertGreaterThan(breaks[0].carbonNitrogenDistance, 1.8)

        // Water removal: keep nearby, remove far
        let waterAtoms = [
            Atom(id: 0, element: .N, position: .zero, name: "N",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .O, position: SIMD3<Float>(1.2, 0, 0), name: "O",
                 residueName: "HOH", residueSeq: 100, chainID: "A", isHetAtom: true),
            Atom(id: 2, element: .O, position: SIMD3<Float>(8, 0, 0), name: "O",
                 residueName: "HOH", residueSeq: 101, chainID: "A", isHetAtom: true)
        ]
        let retained = ProteinPreparation.removeWaters(
            atoms: waterAtoms, bonds: [], keepingNearby: [.zero], within: 2.0)
        XCTAssertEqual(retained.atoms.filter { $0.residueName == "HOH" }.count, 1)
        XCTAssertEqual(retained.removedCount, 1)

        // Non-standard residue removal keeps waters + caps, removes glycerol
        let mixedAtoms = [
            Atom(id: 0, element: .N, position: .zero, name: "N",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .O, position: SIMD3(2, 0, 0), name: "O",
                 residueName: "HOH", residueSeq: 100, chainID: "A", isHetAtom: true),
            Atom(id: 2, element: .C, position: SIMD3(4, 0, 0), name: "C1",
                 residueName: "GOL", residueSeq: 200, chainID: "A", isHetAtom: true),
            Atom(id: 3, element: .C, position: SIMD3(6, 0, 0), name: "C",
                 residueName: "ACE", residueSeq: 1, chainID: "A", isHetAtom: true),
            Atom(id: 4, element: .N, position: SIMD3(8, 0, 0), name: "N",
                 residueName: "NME", residueSeq: 2, chainID: "A", isHetAtom: true)
        ]
        let filtered = ProteinPreparation.removeNonStandardResidues(
            atoms: mixedAtoms, bonds: [], keepingWaters: true, keepingExistingCaps: true)
        XCTAssertFalse(filtered.atoms.contains { $0.residueName == "GOL" })
        XCTAssertTrue(filtered.atoms.contains { $0.residueName == "HOH" })
        XCTAssertTrue(filtered.atoms.contains { $0.residueName == "ACE" })
        XCTAssertTrue(filtered.atoms.contains { $0.residueName == "NME" })

        // Chain break capping adds ACE + NME
        let capAtoms = [
            Atom(id: 0, element: .N, position: SIMD3<Float>(0, 0, 0), name: "N",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .C, position: SIMD3<Float>(1.45, 0, 0), name: "CA",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 2, element: .C, position: SIMD3<Float>(2.55, 0, 0), name: "C",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 3, element: .O, position: SIMD3<Float>(3.30, 0.85, 0), name: "O",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 4, element: .N, position: SIMD3<Float>(6.20, 0, 0), name: "N",
                 residueName: "GLY", residueSeq: 2, chainID: "A"),
            Atom(id: 5, element: .C, position: SIMD3<Float>(7.45, 0, 0), name: "CA",
                 residueName: "GLY", residueSeq: 2, chainID: "A"),
            Atom(id: 6, element: .C, position: SIMD3<Float>(8.55, 0, 0), name: "C",
                 residueName: "GLY", residueSeq: 2, chainID: "A"),
            Atom(id: 7, element: .O, position: SIMD3<Float>(9.30, 0.85, 0), name: "O",
                 residueName: "GLY", residueSeq: 2, chainID: "A")
        ]
        let capBonds = [
            Bond(id: 0, atomIndex1: 0, atomIndex2: 1, order: .single),
            Bond(id: 1, atomIndex1: 1, atomIndex2: 2, order: .single),
            Bond(id: 2, atomIndex1: 2, atomIndex2: 3, order: .double),
            Bond(id: 3, atomIndex1: 4, atomIndex2: 5, order: .single),
            Bond(id: 4, atomIndex1: 5, atomIndex2: 6, order: .single),
            Bond(id: 5, atomIndex1: 6, atomIndex2: 7, order: .double)
        ]
        let cleaned = ProteinPreparation.cleanupStructure(atoms: capAtoms, bonds: capBonds)
        XCTAssertEqual(cleaned.report.addedCappingResidues, 2)
        XCTAssertTrue(cleaned.atoms.contains { $0.residueName == "ACE" })
        XCTAssertTrue(cleaned.atoms.contains { $0.residueName == "NME" })
    }

    // MARK: - Protonation

    func testPredictedSitesRespectTheAqueousProtonationChemistry() throws {
        func dominant(_ smiles: String, site: Int, acid: Bool) throws -> ChemicalForm {
            let proposal = PKaGNNPredictor.SitePrediction(
                atomIdx: site, pKa: acid ? 3 : 11, isAcid: acid,
                ionizableProbability: 1, acidProbability: acid ? 1 : 0)
            let ensemble = RDKitBridge.prepareEnsembleWithSites(
                smiles: smiles, maxTautomers: 1, conformersPerForm: 1, sites: [proposal], dominantOnly: true)
            return try XCTUnwrap(RDKitBridge.ensembleResultToForms(ensemble).first, smiles)
        }
        for (smiles, index, acid) in [("CCF", 2, false), ("CCCl", 2, false),
                                      ("C[C@H](F)CC", 1, true), ("NC(=O)c1ccccc1", 0, false),
                                      ("CC(=O)NCC", 3, false), ("CS(=O)(=O)N", 4, false)] {
            let form = try dominant(smiles, site: index, acid: acid)
            XCTAssertTrue(form.atoms.allSatisfy { $0.formalCharge == 0 }, smiles)
        }
        let amide = RDKitBridge.detectIonizableSites(smiles: "NC(=O)c1ccccc1")
        XCTAssertFalse(amide.contains { $0.atomIdx == 0 && !$0.isAcid })
        XCTAssertTrue(amide.contains { $0.atomIdx == 2 && !$0.isAcid && $0.defaultPKa < 0 })
        let amine = try dominant("NCc1ccccc1", site: 0, acid: false)
        XCTAssertEqual(amine.atoms.filter { $0.formalCharge == 1 }.map(\.element), [.N])
        let carbonAcid = try dominant("N#CCC#N", site: 2, acid: true)
        XCTAssertEqual(carbonAcid.atoms.filter { $0.formalCharge == -1 }.map(\.element), [.C])
    }

    func testBatchedPKaMatchesSingleMoleculePredictions() throws {
        guard PKaGNNPredictor.isAvailable else { throw XCTSkip("pKa weights or Metal unavailable") }
        let smiles = ["CCF", "NCc1ccccc1", "CC(=O)[O-]", "C[C@H](N)C(=O)O", "CCF"]
        let expected = smiles.map { PKaGNNPredictor.predict(smiles: $0, ionThreshold: 0) }
        for _ in 0..<3 {
            let batch = PKaGNNPredictor.predictBatch(smiles: smiles, ionThreshold: 0)
            XCTAssertEqual(batch.count, expected.count)
            for (single, many) in zip(expected, batch) {
                XCTAssertFalse(single.isEmpty)
                XCTAssertEqual(single.map(\.atomIdx), many.map(\.atomIdx))
                for (a, b) in zip(single, many) {
                    XCTAssertEqual(a.pKa, b.pKa, accuracy: 1e-5)
                    XCTAssertEqual(a.ionizableProbability, b.ionizableProbability, accuracy: 1e-6)
                    XCTAssertEqual(a.acidProbability, b.acidProbability, accuracy: 1e-6)
                }
            }
        }
    }

    func testCarboxylIonizationKeepsTheFormylHydrogen() throws {
        for smiles in ["O=CO", "O=C[O-]"] {
            let sites = RDKitBridge.detectIonizableSites(smiles: smiles)
            XCTAssertEqual(sites.map(\.atomIdx), [2])
            let predicted = PKaGNNPredictor.SitePrediction(atomIdx: 2, pKa: 3.8, isAcid: true,
                                                           ionizableProbability: 1, acidProbability: 1)
            for inputs in [[], [predicted]] {
                let result = RDKitBridge.prepareEnsembleWithSites(smiles: smiles, conformersPerForm: 1, sites: inputs)
                let best = try XCTUnwrap(RDKitBridge.ensembleResultToForms(result).first)
                XCTAssertEqual(best.smiles, "O=C[O-]")
                XCTAssertEqual(best.atoms.filter { $0.formalCharge == -1 }.map(\.element), [.O])
            }
        }
        // Carbon acids still exchange a proton at carbon.
        let carbonAcid = RDKitBridge.detectIonizableSites(smiles: "N#CCC#N")
        XCTAssertTrue(carbonAcid.contains { $0.atomIdx == 2 && $0.isAcid })
    }

    func testNeutralBasicSideChainsLoseOneHydrogen() throws {
        for residue in ["LYS", "ARG"] {
            let template = try XCTUnwrap(ProteinResidueReferenceTemplateStore.template(for: residue))
            let atoms = template.heavyAtomNames.enumerated().map { index, name in
                let atom = template.atomsByName[name]!
                return Atom(id: index, element: atom.element, position: atom.idealPosition, name: name,
                            residueName: residue, residueSeq: 1, chainID: "A")
            }
            for pH: Float in [7.4, 14] {
                let result = ProteinPreparation.completePhase23(atoms: atoms, bonds: [], pH: pH, polarOnly: true)
                let names = residue == "LYS" ? ["NZ"] : ["NE", "NH1", "NH2"]
                let counts = names.map { name in
                    result.bonds.filter { bond in
                        let a = result.atoms[bond.atomIndex1], b = result.atoms[bond.atomIndex2]
                        return (a.name == name && b.element == .H) || (b.name == name && a.element == .H)
                    }.count
                }
                XCTAssertEqual(counts, residue == "LYS" ? [pH == 14 ? 2 : 3] : [1, 2, pH == 14 ? 1 : 2])
            }
        }
    }

    func testReconstructionRemovesNonChemicalArginineContact() throws {
        let template = try XCTUnwrap(ProteinResidueReferenceTemplateStore.template(for: "ARG"))
        let names = template.heavyAtomNames
        let atoms = names.enumerated().map { index, name in
            let atom = template.atomsByName[name]!
            return Atom(id: index, element: atom.element, position: atom.idealPosition, name: name,
                        residueName: "ARG", residueSeq: 88, chainID: "A")
        }
        let cg = try XCTUnwrap(names.firstIndex(of: "CG"))
        let ne = try XCTUnwrap(names.firstIndex(of: "NE"))
        let rebuilt = ProteinPreparation.reconstructMissingHeavyAtoms(
            atoms: atoms, bonds: [Bond(id: 0, atomIndex1: cg, atomIndex2: ne)])
        let neighbors = rebuilt.bonds.compactMap { bond -> String? in
            if bond.atomIndex1 == cg { return names[bond.atomIndex2] }
            if bond.atomIndex2 == cg { return names[bond.atomIndex1] }
            return nil
        }
        XCTAssertEqual(Set(neighbors), ["CB", "CD"])
    }

    func testMetalCoordinationConstrainsTheHistidineTautomer() throws {
        let atoms = [
            Atom(id: 0, element: .N, position: .zero, name: "NE2", residueName: "HIS", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .N, position: SIMD3(2.2, 0, 0), name: "ND1", residueName: "HIS", residueSeq: 1, chainID: "A"),
            Atom(id: 2, element: .Zn, position: SIMD3(-2.1, 0, 0), name: "ZN", residueName: "ZN", residueSeq: 2, chainID: "A", isHetAtom: true)
        ]
        XCTAssertEqual(Protonation.applyProtonation(atoms: atoms)[2].formalCharge, 2)
        for pH: Float in [5, 8] {
            let his = try XCTUnwrap(Protonation.predictResidueStates(atoms: atoms, pH: pH).first)
            XCTAssertEqual(his.hydrogenCounts, ["ND1": 1])
            XCTAssertEqual(his.withNeutralHistidineTautomer(.histidineEpsilon).state, .histidineDelta)
        }
    }

    @MainActor
    func testHeavyAtomScoringConservesEthylammoniumCharge() throws {
        let result = RDKitBridge.prepareEnsemble(smiles: "CC[NH3+]", conformersPerForm: 1)
        let form = try XCTUnwrap(RDKitBridge.ensembleResultToForms(result).first)
        let charges = DockingEngine.heavyAtomCharges(atoms: form.atoms, bonds: form.bonds)
        let heavyCharge = form.atoms.indices.filter { form.atoms[$0].element != .H }.reduce(Float.zero) { $0 + charges[$1] }
        XCTAssertEqual(heavyCharge, 1, accuracy: 0.0001)
    }

    func testEquivalentProtonationSitesUseStablePairOrder() {
        let sites = [1, 2].map { residue in
            Atom(id: residue, element: .N, position: SIMD3(Float(residue * 3), 0, 0),
                 name: "NZ", residueName: "LYS", residueSeq: residue, chainID: "A")
        }
        // Bury the two equivalent sites enough to activate their Coulomb term.
        let environment = (0..<160).map { i in
            Atom(id: i + 3, element: .C, position: SIMD3(Float(i % 8), Float(i / 8 % 5), Float(i / 40 + 2)),
                 name: "CB", residueName: "ALA", residueSeq: i + 3, chainID: "B")
        }
        for order in [sites, Array(sites.reversed())] {
            let lysines = Protonation.predictResidueStates(atoms: order + environment)
                .filter { $0.residueName == "LYS" }
            XCTAssertEqual(lysines.map(\.residueSeq), [1, 2])
            guard lysines.count == 2 else { return }
            XCTAssertLessThan(lysines[0].chargeContribution, 0)
            XCTAssertEqual(lysines[1].chargeContribution, 0)
        }
    }

    func testProtonation() {
        // Scoring charge assignment at pH 7.4
        let atoms = [
            Atom(id: 0, element: .N, position: .zero, name: "N",
                 residueName: "ALA", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .N, position: SIMD3<Float>(1, 0, 0), name: "NZ",
                 residueName: "LYS", residueSeq: 2, chainID: "A"),
            Atom(id: 2, element: .O, position: SIMD3<Float>(2, 0, 0), name: "OXT",
                 residueName: "LYS", residueSeq: 2, chainID: "A")
        ]
        let prot = Protonation.applyProtonation(atoms: atoms, pH: 7.4)
        XCTAssertEqual(prot[0].formalCharge, 1, "N-term should be +1")
        XCTAssertEqual(prot[1].formalCharge, 1, "LYS NZ should be +1")
        XCTAssertEqual(prot[2].formalCharge, -1, "C-term OXT should be -1")

        // Histidine: doubly protonated at pH 5, singly at pH 8
        let his = [
            Atom(id: 0, element: .N, position: .zero, name: "ND1",
                 residueName: "HIS", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .N, position: SIMD3(1, 0, 0), name: "NE2",
                 residueName: "HIS", residueSeq: 1, chainID: "A"),
        ]
        XCTAssertEqual(
            Protonation.predictResidueStates(atoms: his, pH: 5.0).first?.state,
            .histidineDoublyProtonated, "HIS should be doubly protonated at pH 5")
        XCTAssertEqual(
            Protonation.predictResidueStates(atoms: his, pH: 8.0).first?.protonatedAtoms.count,
            1, "HIS should have 1 protonated N at pH 8")

        // ASP pKa lowered by backbone NH hydrogen bond
        let aspOnly = [
            Atom(id: 0, element: .O, position: .zero, name: "OD1",
                 residueName: "ASP", residueSeq: 1, chainID: "A"),
            Atom(id: 1, element: .O, position: SIMD3<Float>(0, 1.25, 0), name: "OD2",
                 residueName: "ASP", residueSeq: 1, chainID: "A"),
        ]
        let withBB = aspOnly + [
            Atom(id: 2, element: .N, position: SIMD3<Float>(2.60, 0, 0), name: "N",
                 residueName: "ALA", residueSeq: 2, chainID: "A"),
            Atom(id: 3, element: .H, position: SIMD3<Float>(1.60, 0, 0), name: "H",
                 residueName: "ALA", residueSeq: 2, chainID: "A"),
        ]
        let bbBonds = [Bond(id: 0, atomIndex1: 2, atomIndex2: 3, order: .single)]
        guard let aspAlone = Protonation.predictResidueStates(atoms: aspOnly, bonds: [], pH: 7.4)
                .first(where: { $0.residueName == "ASP" }),
              let aspBB = Protonation.predictResidueStates(atoms: withBB, bonds: bbBonds, pH: 7.4)
                .first(where: { $0.residueName == "ASP" }) else {
            XCTFail("Expected ASP predictions"); return
        }
        XCTAssertLessThan(aspBB.shiftedPKa, aspAlone.shiftedPKa,
            "Backbone NH should lower ASP pKa")
    }

    // MARK: - Tautomer & Protomer Enumeration

    func testTautomerEnumeration() {
        // Warfarin: keto/enol tautomers
        let tautomers = RDKitBridge.enumerateTautomers(
            smiles: "CC(=O)CC1=C(C2=CC=CC=C2OC1=O)O",
            maxTautomers: 10, energyCutoff: 30.0)
        XCTAssertGreaterThanOrEqual(tautomers.count, 2, "Warfarin should have ≥2 tautomers")
        for t in tautomers {
            XCTAssertFalse(t.smiles.isEmpty, "Tautomer SMILES should not be empty")
            XCTAssertNotNil(t.molecule, "Tautomer should have 3D coordinates")
        }
        let unique = Set(tautomers.map(\.smiles))
        XCTAssertEqual(unique.count, tautomers.count, "Tautomers should have unique SMILES")

        // Benzene: no tautomerizable sites
        XCTAssertGreaterThanOrEqual(
            RDKitBridge.enumerateTautomers(smiles: "c1ccccc1").count, 1,
            "Benzene should return at least canonical form")
    }

    func testProtomerEnumeration() {
        // Histamine: 2 ionizable groups (imidazole pKa ~6, amine pKa ~10.5)
        let protomers = RDKitBridge.enumerateProtomers(
            smiles: "NCCc1c[nH]cn1", maxProtomers: 16, pH: 7.4, pkaThreshold: 4.0)
        XCTAssertGreaterThanOrEqual(protomers.count, 2,
            "Histamine should have ≥2 protomers at pH 7.4")
        for p in protomers {
            XCTAssertFalse(p.smiles.isEmpty)
            XCTAssertNotNil(p.molecule)
        }

        // Benzene: no ionizable groups → 1 protomer (parent)
        let benz = RDKitBridge.enumerateProtomers(smiles: "c1ccccc1")
        XCTAssertGreaterThanOrEqual(benz.count, 1)
    }

    func testImatinibEnsemble() {
        // Imatinib: N-methylpiperazine (pKa1 ~8.1, pKa2 ~2.8 due to electrostatic
        // depression), pyridine N, aminopyrimidine. At pH 7.4 with 2.0 threshold,
        // the piperazine monocation is dominant (~82%) and the neutral form (~18%)
        // should also be present. We must get ≥2 forms (protomers or tautomers).
        let imatinib = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
        let result = RDKitBridge.prepareEnsemble(
            smiles: imatinib, name: "Imatinib",
            pH: 7.4, pkaThreshold: 2.0,
            maxTautomers: 10, maxProtomers: 8,
            energyCutoff: 15.0, conformersPerForm: 3
        )
        XCTAssertTrue(result.success, "Imatinib ensemble should succeed: \(result.errorMessage)")
        XCTAssertGreaterThanOrEqual(result.members.count, 2,
            "Imatinib should produce ≥2 ensemble members (protomers + conformers)")

        let forms = RDKitBridge.ensembleResultToForms(result)
        XCTAssertGreaterThanOrEqual(forms.count, 2,
            "Imatinib should have ≥2 chemical forms (monocation + neutral at minimum)")

        // At least one form should be a protomer (kind=2) or tautomer+protomer (kind=3)
        let hasProtomer = forms.contains { $0.kind == .protomer || $0.kind == .tautomerProtomer }
        XCTAssertTrue(hasProtomer, "Imatinib should have at least one protomer form")

        // Dominant form should have >50% population
        if let dominant = forms.first {
            XCTAssertGreaterThan(dominant.boltzmannWeight, 0.5,
                "Dominant imatinib form should have >50% population")
        }

        // All forms should have valid SMILES and atoms
        for form in forms {
            XCTAssertFalse(form.smiles.isEmpty)
            XCTAssertGreaterThan(form.atoms.count, 0)
        }
    }

    func testDoxepinTraceNeutralProtomerCanBeEnumerated() {
        let doxepin = "CN(C)CC/C=C1/c2ccccc2COc2ccccc21"
        let result = RDKitBridge.prepareEnsemble(
            smiles: doxepin, name: "Doxepin",
            pH: 7.4, pkaThreshold: 100.0,
            maxTautomers: 1, maxProtomers: 2,
            energyCutoff: 15.0, conformersPerForm: 1
        )
        XCTAssertTrue(result.success, "Doxepin ensemble should succeed: \(result.errorMessage)")

        let forms = RDKitBridge.ensembleResultToForms(result)
        let formalCharges = Set(forms.map { form in
            form.atoms.reduce(0) { $0 + $1.formalCharge }
        })
        XCTAssertTrue(formalCharges.contains(0), "Neutral doxepin protomer should be present")
        XCTAssertTrue(formalCharges.contains(1), "Protonated doxepin protomer should be present")
    }

    func testPiperazineDetection() {
        // N,N'-dimethylpiperazine: both N should be detected as ionizable sites
        let sites = RDKitBridge.detectIonizableSites(smiles: "CN1CCN(C)CC1")
        let basicN = sites.filter { !$0.isAcid && $0.defaultPKa > 3.0 }
        XCTAssertGreaterThanOrEqual(basicN.count, 2,
            "N,N'-dimethylpiperazine should have ≥2 basic N detected, got \(basicN.count): \(basicN.map { "\($0.groupName) pKa=\($0.defaultPKa)" })")

        // After electrostatic depression, detecting ionizable sites should still
        // find both N but they'll have different effective pKa in the ensemble pipeline
    }
}
