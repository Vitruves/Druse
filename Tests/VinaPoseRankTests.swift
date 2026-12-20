// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
@testable import Druse

final class VinaPoseRankTests: DockingTestCase {
    private func pose(_ id: Int, _ energy: Float, _ xyz: [SIMD3<Float>]) -> DockingResult {
        DockingResult(id: id,
                      pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(real: 1, imag: .zero), torsions: []),
                      energy: energy, stericEnergy: energy, hydrophobicEnergy: 0, hbondEnergy: 0,
                      torsionPenalty: 0, generation: 1, transformedAtomPositions: xyz)
    }

    @MainActor
    func testHeavyAtomMetadataPreservesOriginalOrderAndExplicitHydrogens() throws {
        let atoms = [
            Atom(id: 5, element: .H, position: SIMD3(0, 1, 0)),
            Atom(id: 7, element: .N, position: .zero, formalCharge: 1),
            Atom(id: 2, element: .C, position: SIMD3(-1.45, 0, 0))
        ]
        let bonds = [Bond(id: 0, atomIndex1: 0, atomIndex2: 1), Bond(id: 1, atomIndex1: 1, atomIndex2: 2)]
        let block = SDFWriter.molBlock(name: "Methylammonium", atoms: atoms, bonds: bonds)
        let info = try XCTUnwrap(RDKitBridge.heavyAtomInfo(molBlock: block, heavyCount: 2))
        XCTAssertEqual(info.map(\.atomicNumber), [7, 6])
        XCTAssertEqual(info.map(\.hydrogens), [3, 3])
        XCTAssertEqual(info.map(\.formalCharge), [1, 0])
        XCTAssertNil(RDKitBridge.heavyAtomInfo(molBlock: block, heavyCount: 1))
        XCTAssertNil(RDKitBridge.heavyAtomInfo(molBlock: block, heavyCount: 3))
        XCTAssertNil(RDKitBridge.heavyAtomInfo(molBlock: "", heavyCount: 1))
        let typed = try XCTUnwrap(VinaPoseRanker.ligandAtoms(Molecule(name: "test", atoms: atoms, bonds: bonds)))
        XCTAssertEqual(typed[0].neighbors, SIMD4<UInt32>(2, 0, 0, 0))
        XCTAssertEqual(typed[1].neighbors, SIMD4<UInt32>(1, 0, 0, 0))
        XCTAssertEqual(typed[0].flags, VSR_POLAR | VSR_POSITIVE | VSR_DONOR)
    }

    @MainActor
    func testWholeResiduesAndInsertionCodesRemainDistinct() throws {
        let atoms = [
            Atom(id: 0, element: .C, position: SIMD3(10, 0, 0), residueName: "GLY"),
            Atom(id: 1, element: .C, position: SIMD3(1, 0, 0), residueName: "GLY", insertionCode: "B"),
            Atom(id: 2, element: .C, position: SIMD3(14, 0, 0), residueName: "GLY"),
            Atom(id: 3, element: .C, position: SIMD3(14, 0, 0), residueName: "GLY", chainID: "B"),
            Atom(id: 4, element: .H, position: .zero, residueName: "GLY"),
            Atom(id: 5, element: .O, position: .zero, residueName: "HOH"),
            Atom(id: 6, element: .Zn, position: .zero, residueName: "ZN", isHetAtom: true)
        ]
        let pocket = try XCTUnwrap(VinaPoseRanker.pocketAtoms(atoms, center: .zero, extent: 1))
        XCTAssertEqual(pocket.ranges, [SIMD2(0, 2), SIMD2(2, 3), SIMD2(3, 4)])
        XCTAssertEqual(pocket.atoms.map { $0.position.x }, [10, 14, 1, 0])
        XCTAssertEqual(pocket.atoms[3].flags, VSR_HETERO | VSR_METAL)
    }

    @MainActor
    func testSiteCostsMatchFP64AfterRotationTranslationAndPermutation() async throws {
        // Expected Δ values from Benchmark/vina_rank/reference.py. The far,
        // high-energy pose tests log-sum-exp beyond the FP32 exp range.
        let engine = try sharedDockingEngine()
        let ranker = try XCTUnwrap(engine.vinaRanker)
        let ligand = Molecule(name: "Methylammonium", atoms: [
            Atom(id: 0, element: .C, position: SIMD3(-1.45, 0, 0)),
            Atom(id: 1, element: .N, position: .zero, formalCharge: 1)
        ], bonds: [Bond(id: 0, atomIndex1: 0, atomIndex2: 1)])
        let receptor = [
            Atom(id: 0, element: .O, position: SIMD3(2.85, 0, 0), name: "OD1", residueName: "ASP"),
            Atom(id: 1, element: .C, position: SIMD3(4.1, 0, 0), name: "CG", residueName: "ASP"),
            Atom(id: 2, element: .N, position: SIMD3(0, 5.95, 0), name: "NZ", residueName: "LYS"),
            Atom(id: 3, element: .C, position: SIMD3(0, 7.3, 0), name: "CE", residueName: "LYS"),
            Atom(id: 4, element: .Zn, position: SIMD3(0, -5.2, 0), residueName: "ZN", isHetAtom: true),
            Atom(id: 5, element: .C, position: SIMD3(-4, -5, 1.2), residueName: "ALA"),
            Atom(id: 6, element: .C, position: SIMD3(-3.1, -6.1, 1.8), residueName: "ALA")
        ]
        let candidates = [
            pose(0, -6.4, [SIMD3(-1.45, 0, 0), .zero]), pose(1, -6.8, [SIMD3(1.45, 0, 0), .zero]),
            pose(2, -6.6, [SIMD3(0, 1.45, 0), SIMD3(0, 2.9, 0)]),
            pose(3, -6, [SIMD3(0, -1.45, 0), SIMD3(0, -2.9, 0)]),
            pose(4, -6.7, [SIMD3(0.4, 0.4, 1.45), SIMD3(0.4, 0.4, 0)]),
            pose(5, 42, [SIMD3(40, 0, 1.45), SIMD3(40, 0, 0)])
        ]
        let expected: [Float] = [0, 0.31496873, 1.87878893, 0.93317325, 0.5369816, 55.83195731]
        for transform in [false, true] {
            let center: SIMD3<Float> = transform ? [85, -12, 31] : .zero
            func move(_ p: SIMD3<Float>) -> SIMD3<Float> {
                transform ? SIMD3(p.z, p.x, p.y) + center : p
            }
            var atoms = receptor
            for i in atoms.indices { atoms[i].position = move(atoms[i].position) }
            var poses = candidates
            if transform {
                poses.reverse()
                atoms.reverse()
                for i in poses.indices {
                    poses[i].transformedAtomPositions = poses[i].transformedAtomPositions.map(move)
                    poses[i].energy += 200
                }
            }
            let values = await ranker.scores(for: poses, ligand: ligand, protein: atoms, center: center,
                                             queue: engine.commandQueue)
            let costs = try XCTUnwrap(values)
            XCTAssertEqual(costs.count, expected.count)
            for i in poses.indices { XCTAssertEqual(costs[i], expected[poses[i].id], accuracy: 5e-5) }
        }
        let repeated = Array(repeating: candidates, count: 6).flatMap { $0 }
        let values = await ranker.scores(for: repeated, ligand: ligand, protein: receptor, center: .zero,
                                         queue: engine.commandQueue)
        let costs = try XCTUnwrap(values)
        for i in costs.indices { XCTAssertEqual(costs[i], expected[i % expected.count], accuracy: 5e-5) }
        for invalid in [[], [pose(0, .nan, [.zero, .zero])], [pose(0, -7, [.zero])],
                        [pose(0, -7, [.zero, SIMD3(.nan, 0, 0)])]] {
            let value = await ranker.scores(for: invalid, ligand: ligand, protein: receptor, center: .zero,
                                            queue: engine.commandQueue)
            XCTAssertNil(value)
        }
    }

    @MainActor
    func testSiteRankingPreservesEnergiesAndRebuildsClusterLeaders() {
        var poses = [pose(0, -8, [.zero]), pose(1, -7, [SIMD3(0.4, 0, 0)]),
                     pose(2, -7.5, [SIMD3(1.9, 0, 0)]), pose(3, -7.9, [SIMD3(4, 0, 0)])]
        for i in poses.indices { poses[i].siteRankDelta = [1, 0, 3, 2][i] }
        let ranked = DockingEngine.leaderClusters(poses)
        XCTAssertEqual(ranked.map(\.id), [1, 3, 2])
        XCTAssertEqual(ranked.map(\.energy), [-7, -7.9, -7.5])
        XCTAssertEqual(ranked.map(\.clusterID), [0, 1, 0])
        XCTAssertEqual(ranked.map(\.clusterRank), [0, 0, 1])
        poses[0].siteRankDelta = nil
        XCTAssertEqual(DockingEngine.leaderClusters(poses).first?.id, 0)
    }

    @MainActor
    func testRegularAndSiteOrderingInRealReplicaExchange() async throws {
        let (engine, _, ligand, pocket) = try inlineTestSystem(ligandSmiles: "CC(=O)Oc1ccccc1C(=O)O")
        var config = DockingConfig()
        XCTAssertEqual(config.vinaRanking, .energy)
        config.randomSeed = 17
        config.searchMethod = .parallelTempering
        config.populationSize = 48
        config.localSearchSteps = 6
        config.replicaExchange.numReplicas = 4
        config.replicaExchange.stepsPerReplica = 12
        engine.prepareConstraintBuffers([], atoms: [], residues: [])
        let regular = await engine.runDocking(ligand: ligand, pocket: pocket, config: config)
        XCTAssertFalse(regular.isEmpty)
        XCTAssertTrue(regular.allSatisfy { $0.siteRankDelta == nil })
        XCTAssertEqual(regular.map(\.energy), regular.map(\.energy).sorted())
        let buffer = try XCTUnwrap(engine.electrostaticGridBuffer)
        XCTAssertEqual(buffer.length, 16)
        XCTAssertEqual(Data(bytes: buffer.contents(), count: 16), Data(repeating: 0, count: 16))

        config.vinaRanking = .site
        let results = await engine.runDocking(ligand: ligand, pocket: pocket, config: config)
        let costs = results.compactMap(\.siteRankDelta)
        XCTAssertEqual(engine.gridParams.siteBias, 0)
        let shared = try XCTUnwrap(engine.gridParamsBuffer)
        XCTAssertEqual(shared.contents().load(as: GridParams.self).siteBias, 0)
        XCTAssertTrue(results.allSatisfy { $0.constraintPenalty == 0 })
        XCTAssertEqual(costs.count, results.count)
        XCTAssertEqual(costs.first, 0)
        XCTAssertEqual(costs, costs.sorted())
        for group in Dictionary(grouping: results, by: \.clusterID).values {
            XCTAssertEqual(group.map(\.clusterRank), Array(group.indices))
        }
        let first = try XCTUnwrap(results.first)
        let fields = Dictionary(uniqueKeysWithValues: DockingPoseRecord.fields(rank: 1, result: first, method: .vina))
        XCTAssertEqual(fields["Site_Rank_Delta"], "0.000000")
        XCTAssertEqual(fields["Energy"], fields["Score"])
        let sdf = try SDFWriter.writeDockingPoses([(rank: 1, result: first)], ligand: ligand, method: .vina)
        XCTAssertTrue(sdf.contains("> <Site_Rank_Delta>\n0.000000\n"))
        config.vinaRanking = .energy
        let afterSite = await engine.runDocking(ligand: ligand, pocket: pocket, config: config)
        XCTAssertEqual(afterSite.map(\.energy), regular.map(\.energy))
        XCTAssertEqual(afterSite.map(\.transformedAtomPositions), regular.map(\.transformedAtomPositions))
        config.vinaRanking = .site
        config.explicitRerankTopClusters = 0
        let fallback = await engine.runDocking(ligand: ligand, pocket: pocket, config: config)
        XCTAssertFalse(fallback.isEmpty)
        XCTAssertEqual(fallback.map(\.energy), fallback.map(\.energy).sorted())
        XCTAssertTrue(fallback.allSatisfy { $0.siteRankDelta == nil })
    }

    @MainActor
    func testInvalidCoordinatesNeverCompactLigandOrTorsionIndices() throws {
        let engine = try sharedDockingEngine()
        for element in [Element.C, .H] {
            let atoms = [Atom(id: 0, element: .C, position: .zero),
                         Atom(id: 1, element: element, position: SIMD3(0, .infinity, 0)),
                         Atom(id: 2, element: .O, position: SIMD3(1.4, 0, 0))]
            let molecule = Molecule(name: "Invalid", atoms: atoms, bonds: [Bond(id: 0, atomIndex1: 0, atomIndex2: 2)])
            XCTAssertTrue(engine.prepareLigandGeometry(molecule).heavyAtoms.isEmpty)
        }
    }
}
