// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
@testable import Druse

final class ReplicaEpochTests: DockingTestCase {
    /// A fused epoch must match the same sequence of separate dispatches.
    /// Each unfused step starts from committed device memory.
    @MainActor
    func testFusedWalkersAndBestsMatchOneStepDispatches() async throws {
        let (engine, _, ligand, pocket) = try inlineTestSystem(ligandSmiles: "CCCOc1ccccc1C(=O)NCCC")
        var config = DockingConfig()
        config.randomSeed = 17
        config.populationSize = 128
        config.numRuns = 1
        config.generationsPerRun = 4
        config.localSearchSteps = 8
        config.explicitRerankTopClusters = 0
        engine.prepareConstraintBuffers([], atoms: [], residues: [])
        let results = await engine.runDocking(ligand: ligand, pocket: pocket, config: config)
        XCTAssertFalse(results.isEmpty)
        let device = engine.device
        let reference = try XCTUnwrap(engine.activeREMCEpochPipeline)
        var ga = try XCTUnwrap(engine.gaParamsBuffer).contents().load(as: GAParams.self)
        XCTAssertGreaterThan(ga.numTorsions, 0)
        ga.runSeed = 801
        let count = config.populationSize
        let bindings: [(MTLBuffer, Int)] = [
            (try XCTUnwrap(engine.ligandAtomBuffer), 2), (try XCTUnwrap(engine.vinaAffinityGridBuffer), 3),
            (try XCTUnwrap(engine.vinaTypeIndexBuffer), 4)
        ] + engine.kinematicsBindings(includeMeta: false) + engine.pharmacophoreBindings()
        var replicas = ReplicaParams()
        replicas.numReplicas = 2
        replicas.populationPerReplica = UInt32(count / 2)
        replicas.totalPoses = UInt32(count)
        replicas.temperatures.0 = 0.6
        replicas.temperatures.1 = 3.5
        var start = DockPose()
        start.rotation = SIMD4(0, 0, 0, 1)
        start.numTorsions = Int32(ga.numTorsions)
        start.energy = 1e10
        let initial = [DockPose](repeating: start, count: count)
        let bytes = count * MemoryLayout<DockPose>.stride

        func run(steps: Int, fused: Int, bias: Float = 0) throws -> [DockPose] {
            let walkers = try XCTUnwrap(device.makeBuffer(bytes: initial, length: bytes, options: .storageModeShared))
            let best = try XCTUnwrap(device.makeBuffer(bytes: initial, length: bytes, options: .storageModeShared))
            let command = try XCTUnwrap(engine.commandQueue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            encoder.setComputePipelineState(reference)
            encoder.setBuffer(walkers, offset: 0, index: 0)
            encoder.setBuffer(best, offset: 0, index: 1)
            for (buffer, index) in bindings { encoder.setBuffer(buffer, offset: 0, index: index) }
            var params = engine.gridParams
            params.siteBias = bias
            encoder.setBytes(&params, length: MemoryLayout<GridParams>.stride, index: 5)
            encoder.setBytes(&replicas, length: MemoryLayout<ReplicaParams>.stride, index: 7)
            var meta = engine.kinematicsMeta
            for i in stride(from: 0, to: steps, by: fused) {
                ga.generation = UInt32(i)
                meta.epochSteps = UInt32(min(steps - i, fused))
                encoder.setBytes(&ga, length: MemoryLayout<GAParams>.stride, index: 6)
                encoder.setBytes(&meta, length: MemoryLayout<KinematicsMeta>.stride, index: 17)
                encoder.dispatchThreadgroups(MTLSize(width: count, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertNil(command.error)
            return [walkers, best].flatMap { buffer in
                Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: DockPose.self), count: count))
            }
        }
        let ref = try run(steps: 9, fused: 1)
        let fused = try run(steps: 9, fused: 4)
        XCTAssertEqual(ref.count, count * 2)
        for (a, b) in zip(ref, fused) {
            XCTAssertTrue(b.energy.isFinite && b.energy < 1e9)
            XCTAssertEqual(a.generation, b.generation)
            XCTAssertEqual(a.energy, b.energy, accuracy: 1e-5)
            XCTAssertEqual(a.translation, b.translation)
            XCTAssertEqual(a.rotation, b.rotation)
            XCTAssertEqual(engine.torsions(from: a), engine.torsions(from: b))
            XCTAssertEqual(a.stericEnergy, b.stericEnergy, accuracy: 1e-5)
            XCTAssertEqual(a.torsionPenalty, b.torsionPenalty, accuracy: 1e-5)
            XCTAssertEqual(a.clashPenalty, b.clashPenalty, accuracy: 1e-5)
            XCTAssertEqual(b.constraintPenalty, 0)
        }

        // Rebuild every biased pose by the scalar CPU torsion path. A
        // flexible ligand's centroid generally differs from its translation.
        let prepared = engine.prepareLigandGeometry(ligand)
        let bias: Float = 0.05
        let guided = try run(steps: 9, fused: 4, bias: bias)
        XCTAssertTrue(guided.contains { $0.constraintPenalty > 0.01 })
        for pose in guided {
            let xyz = engine.applyPoseTransform(pose, ligandAtoms: prepared.heavyAtoms, centroid: prepared.centroid)
            let expected = bias * simd_distance_squared(centroid(xyz), pocket.center)
            XCTAssertEqual(pose.constraintPenalty, expected, accuracy: 5e-5)
        }
    }
}
