// SPDX-License-Identifier: Apache-2.0
import XCTest
import Metal
import simd
@testable import Druse

final class CavityMetalTests: XCTestCase {
    func testDistanceGridMatchesAllAtomMinimumInProbeShell() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let library = try device.makeDefaultLibrary(bundle: Bundle(for: DockingEngine.self))
        let atoms = [
            PocketAtomGPU(position: SIMD3(-3.3, 0, 0), vdwRadius: 1.7),
            PocketAtomGPU(position: SIMD3(-3.3, 0, 0), vdwRadius: 1.9),
            PocketAtomGPU(position: SIMD3(0, -0.5, 0), vdwRadius: 1.5),
            PocketAtomGPU(position: SIMD3(12, 4, 6), vdwRadius: 2)
        ]
        let nx = 25, ny = 16, nz = 15
        let count = nx * ny * nz
        var params = PocketGridParams(origin: SIMD3(-12, -8, -8), spacing: 1,
                                      dims: SIMD3(UInt32(nx), UInt32(ny), UInt32(nz)),
                                      minProbeDist: 1.2, maxProbeDist: 5.5, rayStep: 1.25, rayMaxDist: 10)
        let distances = try XCTUnwrap(device.makeBuffer(length: count * 4, options: .storageModeShared))
        memset(distances.contents(), 0xff, distances.length)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        let group = MTLSize(width: 128, height: 1, depth: 1)
        let scatter = try XCTUnwrap(library.makeFunction(name: "computePocketDistanceGrid"))
        encoder.setComputePipelineState(try device.makeComputePipelineState(function: scatter))
        encoder.setBuffer(distances, offset: 0, index: 0)
        encoder.setBytes(atoms, length: atoms.count * MemoryLayout<PocketAtomGPU>.stride, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<PocketGridParams>.stride, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: atoms.count, height: 1, depth: 1), threadsPerThreadgroup: group)
        let decode = try XCTUnwrap(library.makeFunction(name: "decodePocketDistances"))
        encoder.setComputePipelineState(try device.makeComputePipelineState(function: decode))
        encoder.setBytes(&params, length: MemoryLayout<PocketGridParams>.stride, index: 1)
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        let actual = distances.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<count {
            let point = params.origin + SIMD3(Float(i % nx), Float(i / nx % ny), Float(i / (nx * ny)))
            let expected = atoms.map { simd_distance(point, $0.position) - $0.vdwRadius }.min()!
            if expected <= params.maxProbeDist {
                XCTAssertEqual(actual[i], expected, accuracy: 1e-5)
            } else {
                XCTAssertGreaterThan(actual[i], params.maxProbeDist)
            }
        }
    }

    private func compare(points: [SIMD3<Float>], positions: [SIMD3<Float>],
                         elements: [Element]) throws -> [Int32] {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let counts = try XCTUnwrap(BindingSiteDetector.cavityRayCounts(
            points: points, positions: positions, elements: elements))
        XCTAssertEqual(counts.count, points.count)
        XCTAssertTrue(counts.allSatisfy { (-2...26).contains($0) })
        let reference = BindingSiteDetector.resolveCavityScores(
            points: points, positions: positions, elements: elements, counts: nil)
        let actual = BindingSiteDetector.resolveCavityScores(
            points: points, positions: positions, elements: elements, counts: counts)
        XCTAssertEqual(actual, reference)
        XCTAssertEqual(BindingSiteDetector.cavityBuriedness(
            points: points, positions: positions, elements: elements), reference)
        return counts
    }

    func testRayCountsMatchCPUAcrossCellsAndPartialThreadgroups() throws {
        var points = [SIMD3<Float>]()
        for i in 0..<513 {
            let x = Float(i % 9) - 4
            let y = Float(i / 9 % 9) - 4
            let z = Float(i / 81) - 3
            points.append(SIMD3(x, y, z))
        }
        let positions: [SIMD3<Float>] = [
            .zero, SIMD3(3.2, -2, 1), SIMD3(-4.3, 5, 0), SIMD3(-7, -4, 3),
            SIMD3(5, 1, 2), SIMD3(0, -6.3, -4.5), SIMD3(25, 30, -40)
        ]
        let counts = try compare(points: points, positions: positions,
                                 elements: [.C, .O, .N, .S, .K, .P, .Cl])
        XCTAssertTrue(counts.contains(-1))
        XCTAssertTrue(counts.contains { $0 > 0 })
        XCTAssertLessThan(counts.filter { $0 == -2 }.count, points.count / 2)
    }

    func testBoundariesAndNearestAtomTiesUseCPUOrder() throws {
        let points: [SIMD3<Float>] = [.zero, SIMD3(1.7, 0, 0), SIMD3(100, 0, 0)]
        let counts = try compare(points: points, positions: [.zero, SIMD3(3.4, 0, 0)], elements: [.C, .O])
        XCTAssertEqual(counts, [-1, -2, 0])
    }

    func testPocketDetectorV4AtomFilteringAndFeatures() {
        let atoms: [Atom] = [
            Atom(id: 0, element: .N, position: SIMD3(0, 0, 0), name: "N", residueName: "ALA", formalCharge: 1),
            Atom(id: 1, element: .O, position: SIMD3(2, 0, 0), name: "OD2", residueName: "ASP", formalCharge: -1),
            Atom(id: 2, element: .S, position: SIMD3(4, 0, 0), name: "SG", residueName: "CYS", formalCharge: -1),
            Atom(id: 3, element: .Zn, position: SIMD3(6, 0, 0), name: "ZN", residueName: "ZN", formalCharge: 2, isHetAtom: true),
            Atom(id: 4, element: .C, position: SIMD3(8, 0, 0), name: "C1A", residueName: "HEM", isHetAtom: true),
            Atom(id: 5, element: .O, position: SIMD3(10, 0, 0), name: "O", residueName: "HOH", isHetAtom: true),
            Atom(id: 6, element: .C, position: SIMD3(12, 0, 0), name: "C1", residueName: "LIG", isHetAtom: true),
            Atom(id: 7, element: .H, position: SIMD3(0, 1, 0), name: "H", residueName: "ALA"),
        ]
        let filtered = PocketDetectorInference.filterProteinAtomsV4(atoms)
        // Keeps ALA N, ASP OD2, CYS SG, ZN metal, HEM cofactor; drops HOH, LIG, H
        XCTAssertEqual(filtered.map(\.id), [0, 1, 2, 3, 4])

        let feats = PocketDetectorInference.computeAtomFeaturesV4(filtered)
        XCTAssertEqual(feats.count, 5 * 14)
        // Atom 0 (ALA N1+): backbone=1, pos_charge=0.5, donor=1
        XCTAssertEqual(feats[0 * 14 + 7], 1.0, accuracy: 1e-5)
        XCTAssertEqual(feats[0 * 14 + 9], 0.5, accuracy: 1e-5)
        XCTAssertEqual(feats[0 * 14 + 12], 1.0, accuracy: 1e-5)
        // Atom 1 (ASP OD2 O1-): neg_charge=0.5, acceptor=1
        XCTAssertEqual(feats[1 * 14 + 10], 0.5, accuracy: 1e-5)
        XCTAssertEqual(feats[1 * 14 + 13], 1.0, accuracy: 1e-5)
        // Atom 2 (CYS SG S1- thiolate): neg_charge=0.5, NOT donor due to formalCharge < 0
        XCTAssertEqual(feats[2 * 14 + 10], 0.5, accuracy: 1e-5)
        XCTAssertEqual(feats[2 * 14 + 12], 0.0, accuracy: 1e-5)
        // Atom 3 (ZN2+): metal=1, pos_charge=1.0
        XCTAssertEqual(feats[3 * 14 + 5], 1.0, accuracy: 1e-5)
        XCTAssertEqual(feats[3 * 14 + 9], 1.0, accuracy: 1e-5)
        // Atom 4 (HEM C): cofactor=1, aromatic=0.5
        XCTAssertEqual(feats[4 * 14 + 6], 1.0, accuracy: 1e-5)
        XCTAssertEqual(feats[4 * 14 + 11], 0.5, accuracy: 1e-5)
    }

    func testPocketDetectorV4TrilinearMassAndTiling() {
        let positions: [SIMD3<Float>] = [SIMD3(1.25, -2.75, 0.5), SIMD3(-3.1, 4.4, -1.8)]
        let atoms = positions.enumerated().map { idx, p in
            Atom(id: idx, element: .C, position: p, name: "CA", residueName: "LEU")
        }
        let feats = PocketDetectorInference.computeAtomFeaturesV4(atoms)
        let grid = PocketDetectorInference.voxelizeTrilinearV4(
            positions: positions, features: feats, center: .zero, gridSize: 64, resolution: 1.0
        )
        let strideC = 64 * 64 * 64
        let ptr = grid.dataPointer.bindMemory(to: Float16.self, capacity: 14 * strideC)
        var mass: Float = 0
        for i in 0..<strideC { mass += Float(ptr[i]) }
        XCTAssertEqual(mass, 2.0, accuracy: 0.02)

        // Small protein -> single tile; large protein (>58 A) -> multiple overlapping tiles
        XCTAssertEqual(PocketDetectorInference.computeTileCentersV4(positions: positions).count, 1)
        let largePositions = stride(from: Float(-45), through: Float(45), by: 5).map { SIMD3<Float>($0, 0, 0) }
        let tiles = PocketDetectorInference.computeTileCentersV4(positions: largePositions)
        XCTAssertGreaterThan(tiles.count, 1)
        XCTAssertLessThanOrEqual(tiles.count, 8)
    }

    func testPocketDetectorV5FeaturesAndTiling() {
        // Atom 0 at origin, Atom 1 at 4 A (within 6 A & 10 A), Atom 2 at 8 A (within 10 A only), Atom 3 at 15 A (outside)
        let positions: [SIMD3<Float>] = [
            SIMD3(0, 0, 0),
            SIMD3(4, 0, 0),
            SIMD3(8, 0, 0),
            SIMD3(15, 0, 0),
        ]
        let atoms = positions.enumerated().map { idx, p in
            Atom(id: idx, element: .C, position: p, name: "CA", residueName: "ALA")
        }
        let feats = PocketDetectorInference.computeAtomFeaturesV5(atoms)
        XCTAssertEqual(feats.count, 4 * 16)
        // Atom 0 has 1 neighbor within 6 A (Atom 1) and 2 neighbors within 10 A (Atoms 1, 2)
        XCTAssertEqual(feats[0 * 16 + 14], 1.0 / 30.0, accuracy: 1e-5)
        XCTAssertEqual(feats[0 * 16 + 15], 2.0 / 100.0, accuracy: 1e-5)
        // Atom 1 (at x=4) has 2 neighbors within 6 A (Atoms 0, 2) and 2 within 10 A
        XCTAssertEqual(feats[1 * 16 + 14], 2.0 / 30.0, accuracy: 1e-5)
        XCTAssertEqual(feats[1 * 16 + 15], 2.0 / 100.0, accuracy: 1e-5)
        // Atom 3 (at x=15) has 0 within 6 A and 1 within 10 A (Atom 2 at dist=7)
        XCTAssertEqual(feats[3 * 16 + 14], 0.0, accuracy: 1e-5)
        XCTAssertEqual(feats[3 * 16 + 15], 1.0 / 100.0, accuracy: 1e-5)

        // Trilinear mass conservation at 1.25 A resolution
        let grid = PocketDetectorInference.voxelizeTrilinearV5(
            positions: positions, features: feats, center: SIMD3(5, 0, 0), gridSize: 64, resolution: 1.25
        )
        let strideC = 64 * 64 * 64
        let ptr = grid.dataPointer.bindMemory(to: Float16.self, capacity: 16 * strideC)
        var mass: Float = 0
        for i in 0..<strideC { mass += Float(ptr[i]) }
        XCTAssertEqual(mass, 4.0, accuracy: 0.04)

        // 70 A span fits in a single v5 80 A tile; 105 A span triggers multi-tile
        let medPositions = stride(from: Float(-35), through: Float(35), by: 5).map { SIMD3<Float>($0, 0, 0) }
        XCTAssertEqual(PocketDetectorInference.computeTileCentersV5(positions: medPositions).count, 1)
        let hugePositions = stride(from: Float(-52.5), through: Float(52.5), by: 5).map { SIMD3<Float>($0, 0, 0) }
        let tiles = PocketDetectorInference.computeTileCentersV5(positions: hugePositions)
        XCTAssertGreaterThan(tiles.count, 1)
        XCTAssertLessThanOrEqual(tiles.count, 8)
    }
}
