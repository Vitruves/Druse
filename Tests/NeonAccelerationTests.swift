// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
@testable import Druse

/// Non-regression tests for C11 + ARM64 NEON kernels wired across Renderer,
/// Docking, Chemistry, and CppCore.
final class NeonAccelerationTests: XCTestCase {

    func testExclusiveScanMatchesScalarReference() {
        let count = 131_077 // exercises parallel 2-pass NEON + tail
        var counts = [UInt32](repeating: 0, count: count)
        for i in 0..<count { counts[i] = UInt32((i * 17 + 3) & 7) }

        var expected = [UInt32](repeating: 0, count: count)
        var running: UInt32 = 0
        for i in 0..<count {
            expected[i] = running
            running &+= counts[i]
        }

        var actual = [UInt32](repeating: 0, count: count)
        let total = druse_neon_exclusive_scan_u32(counts, &actual, count)
        XCTAssertEqual(total, running)
        XCTAssertEqual(actual, expected)
    }

    func testRibbonGenerationMatchesExpectedVertexAndIndexCounts() {
        let n = 40
        var ca: [SIMD3<Float>] = []
        var ss: [SecondaryStructure] = []
        for i in 0..<n {
            let a = Float(i) * 0.5
            ca.append(SIMD3(2.3 * cosf(a), 2.3 * sinf(a), Float(i) * 1.5))
            ss.append(i < 15 ? .helix : (i < 30 ? .sheet : .coil))
        }
        let (verts, idxs) = RibbonMeshGenerator.generate(caPositions: ca, ssAssignments: ss)
        let splineCount = (n - 1) * RibbonMeshGenerator.subdivisionsPerResidue + 1
        let ringSize = RibbonMeshGenerator.radialSegments + 1
        XCTAssertEqual(verts.count, splineCount * ringSize)
        XCTAssertEqual(idxs.count, (splineCount - 1) * RibbonMeshGenerator.radialSegments * 6)
        for v in verts {
            XCTAssertTrue(v.position.x.isFinite && v.normal.x.isFinite)
            let nLen = simd_length(v.normal)
            XCTAssertEqual(nLen, 1.0, accuracy: 1e-3)
        }
    }

    func testBitsetTanimotoAndPLIFClusteringExact() {
        let a: [UInt64] = [0x0F0F_0F0F_0F0F_0F0F, 0x00FF_00FF_00FF_00FF]
        let b: [UInt64] = [0x00FF_00FF_00FF_00FF, 0x00FF_00FF_00FF_00FF]
        // Word 0: inter = 4*4=16 bits, union = 4*12=48 bits
        // Word 1: inter = 32 bits, union = 32 bits -> total 48/80 = 0.6
        let tan = druse_neon_bitset_tanimoto(a, b, 2)
        XCTAssertEqual(tan, 0.6, accuracy: 1e-6)
    }

    func testLeaderClusteringSymmetryAwareParity() {
        // Two poses that are identical under swapping atom 0 <-> atom 1
        let p0 = DockingResult(
            id: 0, pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(), torsions: []),
            energy: -8.0, stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
            torsionPenalty: 0, generation: 0,
            transformedAtomPositions: [SIMD3(0, 0, 0), SIMD3(3, 0, 0), SIMD3(1.5, 2, 0)]
        )
        let p1 = DockingResult(
            id: 1, pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(), torsions: []),
            energy: -7.5, stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
            torsionPenalty: 0, generation: 0,
            transformedAtomPositions: [SIMD3(3, 0, 0), SIMD3(0, 0, 0), SIMD3(1.5, 2, 0)]
        )
        let auts = [[0, 1, 2], [1, 0, 2]]
        let clustered = DockingEngine.leaderClusters([p0, p1], automorphisms: auts)
        // Under symmetry, p1 has 0 RMSD to p0 -> deduplicated into 1 representative
        XCTAssertEqual(clustered.count, 1)
        XCTAssertEqual(clustered[0].id, 0)
    }

    func testDBSCAN3DSeparatesDistinctClusters() {
        var pts: [SIMD3<Float>] = []
        for i in 0..<20 {
            pts.append(SIMD3(Float(i % 4) * 0.5, Float(i / 4) * 0.5, 0))
        }
        for i in 0..<20 {
            pts.append(SIMD3(20.0 + Float(i % 4) * 0.5, Float(i / 4) * 0.5, 0))
        }
        pts.append(SIMD3(100, 100, 100)) // noise

        var labels = [Int32](repeating: -2, count: pts.count)
        let nClusters = pts.withUnsafeBytes { raw in
            druse_neon_dbscan_3d(raw.bindMemory(to: Float.self).baseAddress, 4, pts.count, 1.2, 4, &labels)
        }
        XCTAssertEqual(nClusters, 2)
        for i in 0..<20 { XCTAssertEqual(labels[i], 0) }
        for i in 20..<40 { XCTAssertEqual(labels[i], 1) }
        XCTAssertEqual(labels[40], -1)
    }

    func testBondPerceptionCPUExactCount() {
        // Simple 4-atom linear chain spaced at 1.5 Å
        let atoms = (0..<4).map { i in
            Atom(id: i, element: .C, position: SIMD3(Float(i) * 1.5, 0, 0), name: "C\(i)")
        }
        let bonds = BondPerception.perceiveBondsCPU(in: atoms)
        XCTAssertEqual(bonds.count, 3)
        XCTAssertEqual(bonds.map { [$0.atomIndex1, $0.atomIndex2] }, [[0, 1], [1, 2], [2, 3]])
    }

    func testFASPRGoldsteinDEEEliminatesDominatedRotamer() {
        // Site 0: rot 0 self=-5.0, rot 1 self=+5.0; Site 1: rot 0/1 self=0; small pairs -> rot 1 of site 0 eliminated
        let nrots: [Int32] = [2, 2]
        let selfOff: [Int32] = [0, 2, 4]
        var selfData: [Float] = [-5.0, 5.0, 0.0, 0.0]
        let nbOff: [Int32] = [0, 1, 2]
        let nbSite: [Int32] = [1, 0]
        let pairOff: [Int64] = [0, 4]
        let pairData: [Float] = [0.1, -0.1, 0.2, 0.3, 0.1, 0.2, -0.1, 0.3]

        let elim = druse_neon_faspr_dee_goldstein(
            2, nrots, selfOff, &selfData, nbOff, nbSite, pairOff, pairData, 1e8, 1e9, 0.0
        )
        XCTAssertEqual(elim, 1)
        XCTAssertLessThan(selfData[0], 1e8)
        XCTAssertGreaterThan(selfData[1], 1e8)
    }

    func testHBondExhaustiveFindsGlobalOptimum() {
        let sc: [Int32] = [2, 3]
        let vOff: [Int32] = [0, 2]
        let vData: [Float] = [1.0, 2.0,  0.5, 3.0, 1.0]
        let pOff: [Int32] = [-1, 0, -1, -1]
        // s0=0, s1=1 -> 1+3+5 = 9 (global max); s0=1, s1=2 -> 2+1+4 = 7
        let pData: [Float] = [0.0, 5.0, 0.0,  0.0, 0.0, 4.0]
        var best: [Int32] = [0, 0]
        druse_neon_hbond_exhaustive(2, sc, vOff, vData, pOff, pData, &best)
        XCTAssertEqual(best, [0, 1])
    }
}
