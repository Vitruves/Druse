// SPDX-License-Identifier: Apache-2.0
import XCTest
import Metal
@testable import Druse

final class PIGNet2MetalTests: DockingTestCase {
    /// Independent FP64 values from Benchmark/pignet2_reference.py, using
    /// the bundled weights and synthetic post-GatedGAT embeddings.
    @MainActor
    private func checkScoring(proteinCount p: Int, ligandCount l: Int, count: Int,
                              dense: Bool, expected: [[Float]]) throws {
        let engine = try XCTUnwrap(DockingEngine(device: sharedDockingEngine().device))
        let protein = TestMolecules.alanineDipeptide()
        let pocket = BindingPocket(id: 0, center: .zero, size: SIMD3(repeating: 12),
                                   volume: 200, buriedness: 0.5, polarity: 0.5, druggability: 1,
                                   residueIndices: [], probePositions: [])
        engine.computeGridMaps(protein: protein, pocket: pocket, spacing: 1, requiredVinaTypes: [0])
        let device = engine.device
        func buffer<T>(_ items: [T]) throws -> MTLBuffer {
            try items.withUnsafeBytes { bytes in
                try XCTUnwrap(device.makeBuffer(bytes: XCTUnwrap(bytes.baseAddress),
                                                length: bytes.count, options: .storageModeShared))
            }
        }
        func point(_ i: Int) -> SIMD3<Float> {
            SIMD3(Float(i % 5 - 2), Float(i / 5 % 7 - 3), Float(i / 35 - 2))
        }
        let positions: [Float] = (0..<p).flatMap { i in
            let v = point(i) / (dense ? 8 : 1)
            return [v.x, v.y, v.z]
        }
        let ligand: [DockLigandAtom] = (0..<l).map { i in
            var atom = DockLigandAtom()
            atom.position = point(i) / (dense ? 8 : 2) + SIMD3(2.75, 0, 0)
            return atom
        }
        let aux = (0..<(p + l)).map { i in
            PIGNet2AtomAux(vdwRadius: 1.625, flags: 1 << (i % 4), formalCharge: 0, _pad: 0)
        }
        let hidden = (0..<((p + l) * 128)).map { Float(($0 * 37) % 97 - 48) / 128 }
        let params = PIGNet2Params(numProteinAtoms: UInt32(p), numLigandAtoms: UInt32(l),
                                   numProtIntraEdges: 0, numLigIntraEdges: 0, numRotatableBonds: 5,
                                   numWeightTensors: 61, _pad0: 0, _pad1: 0)
        engine.pignet2ParamsBuffer = try buffer([params])
        engine.pignet2ProtPosBuffer = try buffer(positions)
        engine.pignet2ProtAuxBuffer = try buffer(Array(aux.prefix(p)))
        engine.pignet2LigAuxBuffer = try buffer(Array(aux.suffix(l)))
        engine.pignet2SetupBuffer = try buffer(hidden)
        engine.ligandAtomBuffer = try buffer(ligand)
        engine.torsionEdgeBuffer = try buffer([TorsionEdge()])
        engine.movingIndicesBuffer = try buffer([Int32(0)])
        var ga = GAParams()
        ga.numLigandAtoms = UInt32(l)
        ga.populationSize = UInt32(count)
        let poses = (0..<count).map { i in
            var pose = DockPose()
            pose.rotation.w = 1
            pose.translation.z = [0, 1.25, 7.5][i % expected.count]
            return pose
        }
        let output = try buffer(poses)
        let gaBuffer = try buffer([ga])
        XCTAssertTrue(engine.scorePIGNet2(buffer: output, gaParamsBuffer: gaBuffer))
        XCTAssertLessThanOrEqual(try XCTUnwrap(engine.pignet2ScoreScratchBuffer).length, 48 * 1024 * 1024)
        let results = output.contents().bindMemory(to: DockPose.self, capacity: count)
        for i in 0..<count {
            let pose = results[i]
            let actual = [pose.stericEnergy, pose.hbondEnergy, pose.hydrophobicEnergy,
                          pose.drusinaCorrection, pose.clashPenalty, pose.torsionPenalty, pose.energy]
            for (field, pair) in zip(actual, expected[i % expected.count]).enumerated() {
                let tolerance = max(0.00001, abs(pair.1) * 0.00001)
                if !pair.0.isFinite || abs(pair.0 - pair.1) > tolerance {
                    XCTFail("Pose \(i), term \(field): \(pair.0) vs \(pair.1) ± \(tolerance)")
                    return
                }
            }
        }
        ga.populationSize += 1
        XCTAssertFalse(engine.scorePIGNet2(buffer: output, gaParamsBuffer: try buffer([ga])))
        ga.populationSize -= 1
        ga.numLigandAtoms -= 1
        XCTAssertFalse(engine.scorePIGNet2(buffer: output, gaParamsBuffer: try buffer([ga])))
    }

    @MainActor
    func testUnevenTilesAndBatchBoundariesMatchReference() throws {
        try checkScoring(proteinCount: 11, ligandCount: 5, count: 257, dense: false, expected: [
            [9.703218921, -1.590336694, -0.070214380, -1.303251111, 129.619600022, 1.075199210, 137.662267870],
            [0.682407427, -0.478742957, -0.059318691, -0.221195248, 0, 1.075199210, 0.144345778],
            [-0.000469266, 0, 0, 0, 0, 1.075199210, -0.000469266]
        ])
    }

    @MainActor
    func testAll32768EdgesOfDenseGraphContribute() throws {
        try checkScoring(proteinCount: 256, ligandCount: 128, count: 1, dense: true, expected: [
            [1294.291731399, -2049.163867116, -37.478110042, -1312.266088559, 0, 1.075199210, -792.350245760]
        ])
    }
}
