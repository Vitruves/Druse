// SPDX-License-Identifier: Apache-2.0
import XCTest
import Metal
@testable import Druse

final class PocketMetalTests: XCTestCase {
    private func solve(metal: Bool, count: Int, limit: Int32 = 250) -> UnsafeMutablePointer<DruseOpenMMResult>? {
        let atoms = (0..<count).map { i in
            DruseOpenMMAtom(x: 2.5 + 1.5 * Float(i), y: 0, z: 0, charge: 0,
                            sigmaNm: 0.3, epsilonKJ: 1, mass: 12, atomicNum: 6, isPocket: true)
        }
        var bond = DruseOpenMMBond(atom1: 0, atom2: 1, lengthNm: 0.15)
        var ligand = DruseOpenMMLigandSite(x: 0, y: 0, z: 0, charge: 0, sigmaNm: 0.3, epsilonKJ: 1)
        if metal {
            return druse_metal_refine(atoms, Int32(count), &bond, Int32(count - 1), &ligand, 1, 600, 8000, limit, nil)
        }
        return druse_openmm_refine(atoms, Int32(count), &bond, Int32(count - 1), &ligand, 1, 600, 8000, limit)
    }

    func testPocketMatchesReferenceWithAndWithoutBond() throws {
        guard MTLCreateSystemDefaultDevice() != nil, druse_openmm_available() else { throw XCTSkip() }
        for count in [1, 2] {
            let ref = try XCTUnwrap(solve(metal: false, count: count))
            defer { druse_free_openmm_result(ref) }
            let gpu = try XCTUnwrap(solve(metal: true, count: count))
            defer { druse_free_openmm_result(gpu) }
            XCTAssertTrue(ref.pointee.success && gpu.pointee.success)
            XCTAssertEqual(gpu.pointee.atomCount, Int32(count))
            XCTAssertEqual(gpu.pointee.interactionEnergyKcal, ref.pointee.interactionEnergyKcal, accuracy: 1e-5)
            XCTAssertGreaterThan(gpu.pointee.refinedPositionsX[0], 2.5)
            for i in 0..<count {
                XCTAssertEqual(gpu.pointee.refinedPositionsX[i], ref.pointee.refinedPositionsX[i], accuracy: 1e-5)
            }
        }
    }

    func testUnconvergedSolveRequestsFallback() {
        let result = solve(metal: true, count: 2, limit: 1)
        defer { druse_free_openmm_result(result) }
        XCTAssertNil(result)
    }

    func testChargedPocketBeyondOneThreadgroupWidth() throws {
        guard MTLCreateSystemDefaultDevice() != nil, druse_openmm_available() else { throw XCTSkip() }
        XCTAssertEqual(DockingConfig().pocketRefinement, .metal)
        // Force at least one lane to own two atoms. The last atom has a close contact.
        var atoms = (0..<1024).map { i in
            DruseOpenMMAtom(x: Float(i % 32) + 10, y: Float(i / 32), z: 8,
                            charge: i.isMultiple(of: 2) ? 0.1 : -0.1,
                            sigmaNm: 0.3, epsilonKJ: 0.45, mass: 12, atomicNum: 6, isPocket: false)
        }
        atoms.append(DruseOpenMMAtom(x: 2.2, y: 0, z: 0, charge: -0.25,
                                    sigmaNm: 0.3, epsilonKJ: 0.35, mass: 16, atomicNum: 8, isPocket: true))
        var site = DruseOpenMMLigandSite(x: 0, y: 0, z: 0, charge: 0.25, sigmaNm: 0.3, epsilonKJ: 0.45)
        var calls: Int32 = 0
        let n = Int32(atoms.count)
        let gpu = try XCTUnwrap(druse_metal_refine(atoms, n, nil, 0, &site, 1, 600, 8000, 250, &calls))
        defer { druse_free_openmm_result(gpu) }
        let ref = try XCTUnwrap(druse_openmm_refine(atoms, n, nil, 0, &site, 1, 600, 8000, 250))
        defer { druse_free_openmm_result(ref) }
        XCTAssertGreaterThan(calls, 1)
        guard ref.pointee.success else { return XCTFail("OpenMM failed") }
        XCTAssertEqual(gpu.pointee.interactionEnergyKcal, ref.pointee.interactionEnergyKcal, accuracy: 1e-5)
        XCTAssertEqual(gpu.pointee.refinedPositionsX[1024], ref.pointee.refinedPositionsX[1024], accuracy: 1e-5)
    }

    func testBatchedMetalPreservesOffsetsAndIsolatesInvalidPose() throws {
        guard MTLCreateSystemDefaultDevice() != nil, druse_openmm_available() else { throw XCTSkip() }
        var atom = DruseOpenMMAtom(x: 2.5, y: 0, z: 0, charge: -0.1, sigmaNm: 0.3,
                                   epsilonKJ: 1, mass: 12, atomicNum: 6, isPocket: true)
        let sites = (0..<4).map { j in
            DruseOpenMMLigandSite(x: j == 1 ? .nan : -0.015 * Float(j), y: Float(j) * 0.02,
                                  z: 0, charge: 0.05, sigmaNm: 0.3, epsilonKJ: 1)
        }
        let offsets: [Int32] = [0, 1, 2, 4]
        var results = [UnsafeMutablePointer<DruseOpenMMResult>?](repeating: nil, count: 3)
        var calls: [Int32] = [-1, -1, -1]
        druse_metal_refine_batch(&atom, 1, nil, 0, sites, offsets, 3, 600, 8000, 250, &results, &calls)
        defer { for result in results { druse_free_openmm_result(result) } }
        XCTAssertNil(results[1])
        XCTAssertEqual(calls[1], 0)
        for i in [0, 2] {
            let pose = Array(sites[Int(offsets[i])..<Int(offsets[i + 1])])
            let gpu = try XCTUnwrap(results[i])
            let ref = try XCTUnwrap(druse_openmm_refine(&atom, 1, nil, 0, pose, Int32(pose.count), 600, 8000, 250))
            defer { druse_free_openmm_result(ref) }
            XCTAssertGreaterThan(calls[i], 0)
            XCTAssertTrue(ref.pointee.success)
            XCTAssertEqual(gpu.pointee.interactionEnergyKcal, ref.pointee.interactionEnergyKcal, accuracy: 1e-5)
            XCTAssertEqual(gpu.pointee.refinedPositionsX[0], ref.pointee.refinedPositionsX[0], accuracy: 1e-5)
            XCTAssertEqual(gpu.pointee.refinedPositionsY[0], ref.pointee.refinedPositionsY[0], accuracy: 1e-5)
        }
        XCTAssertNotEqual(results[0]?.pointee.interactionEnergyKcal, results[2]?.pointee.interactionEnergyKcal)
    }

    func testPocketBatchKeepsRankWhenOneLigandIsTruncated() async throws {
        guard MTLCreateSystemDefaultDevice() != nil, druse_openmm_available() else { throw XCTSkip() }
        let refiner = OpenMMPocketRefiner.shared
        let receptor = refiner.prepareReceptor([Atom(id: 0, element: .C, position: SIMD3(2.5, 0, 0))],
                                               center: .zero, halfExtent: .one)
        let ligand = [Atom(id: 0, element: .O, position: .zero)]
        let poses = [[SIMD3<Float>.zero], [], [SIMD3(-0.2, 0, 0)], [SIMD3(.infinity, 0, 0)]].map {
            OpenMMPocketRefiner.ligandSites(heavyAtoms: ligand, positions: $0)
        }
        let results = await refiner.refine(receptor: receptor, poses: poses, backend: .metal)
        let refs = await refiner.refine(receptor: receptor, poses: poses, backend: .openmm)
        let off = await refiner.refine(receptor: receptor, poses: poses, backend: .off)
        XCTAssertEqual(results.count, 4)
        XCTAssertNil(results[1])
        XCTAssertNil(results[3])
        XCTAssertEqual(off.count, 4)
        XCTAssertTrue(off.allSatisfy { $0 == nil })
        for i in [0, 2] {
            let gpu = try XCTUnwrap(results[i])
            let ref = try XCTUnwrap(refs[i])
            XCTAssertEqual(gpu.interactionEnergyKcal, ref.interactionEnergyKcal, accuracy: 1e-5)
            XCTAssertEqual(gpu.refinedHeavyAtomPositions[0].x, ref.refinedHeavyAtomPositions[0].x, accuracy: 1e-5)
        }
    }

    @MainActor
    func testRelaxedReceptorMatchesAtomIdentityAndMovesBondedHydrogens() throws {
        let first = Atom(id: 0, element: .C, position: .zero, name: "CA", residueName: "GLY", residueSeq: 3)
        var inserted = first
        inserted.insertionCode = "A"
        inserted.position = SIMD3(5, 0, 0)
        let h = Atom(id: 1, element: .H, position: SIMD3(1, 0, 0))
        let extra = Atom(id: 2, element: .N, position: SIMD3(4, 0, 0))
        let protein = Molecule(name: "Original", atoms: [first, h, inserted],
                               bonds: [Bond(id: 0, atomIndex1: 0, atomIndex2: 1)])
        let vm = AppViewModel()
        let scoring = [inserted, extra, first]
        let positions: [SIMD3<Float>] = [SIMD3(6, 0, 0), SIMD3(4, 1, 0), SIMD3(0, 1, 0)]
        let projected = try XCTUnwrap(vm.applyingRefinedHeavyAtomPositions(positions, from: scoring, to: protein))
        XCTAssertEqual(projected.map(\.position), [positions[2], SIMD3(1, 1, 0), positions[0]])
        XCTAssertEqual(protein.atoms[0].position, .zero)
        XCTAssertNil(vm.applyingRefinedHeavyAtomPositions([.zero], from: scoring, to: protein))
        XCTAssertNil(vm.applyingRefinedHeavyAtomPositions([.zero], from: [first], to: protein))
    }
}
