// SPDX-License-Identifier: Apache-2.0
import XCTest
import Metal
import simd
@testable import Druse

final class KinematicsMetalTests: DockingTestCase {
    /// Compare the parallel tree with serial Rodrigues rotations and a direct sum over
    /// each moving set. A star exercises the root and a chain exercises every parent depth.
    @MainActor
    func testCoordinatesAndAllGradientComponentsThroughTorsionLimit() throws {
        let engine = try sharedDockingEngine()
        let device = engine.device
        let library = try device.makeDefaultLibrary(bundle: Bundle(for: Self.self))
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "checkKinematics")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        for star in [false, true] {
            for n in [0, 1, 12, 26, 27, 31, 32] {
                let count = star ? 2 * n + 3 : n + 3
                let atoms = (0..<count).map { i in
                    var atom = DockLigandAtom()
                    let t = Float(i)
                    atom.position = SIMD3(sin(0.7 * t), cos(1.23 * t), sin(1.53 * t)) * 2
                    return atom
                }
                let forces = (0..<count).map { i in
                    SIMD3<Float>(Float(i % 5 - 2), Float(i % 7 - 3), Float(i % 3 - 1)) * 0.125
                }
                var edges: [TorsionEdge] = []
                var moving: [Int32] = []
                for i in 0..<n {
                    let child = star ? 2 * i + 1 : i + 1
                    let end = star ? child + 2 : count
                    edges.append(TorsionEdge(atom1: Int32(star ? 0 : i), atom2: Int32(child),
                                             movingStart: Int32(moving.count), movingCount: Int32(end - child)))
                    moving.append(contentsOf: (child..<end).map(Int32.init))
                }
                engine.prepareKinematicsBuffers(ligandAtoms: atoms, torsionEdges: edges, movingIndices: moving,
                                                numTorsions: n, pairList: [])
                XCTAssertTrue(engine.kinematicsReady)
                guard engine.kinematicsReady else { continue }
                var pose = DockPose()
                pose.translation = SIMD3(3, -6.5, 1.5)
                pose.rotation = SIMD4(0, 0, 0.6, 0.8)
                pose.numTorsions = Int32(n)
                let angles = (0..<n).map { 0.8 * cos(Float($0) * 0.42) }
                withUnsafeMutableBytes(of: &pose.torsions) { bytes in
                    for i in angles.indices { bytes.bindMemory(to: Float.self)[i] = angles[i] }
                }
                let positions = try XCTUnwrap(device.makeBuffer(length: count * MemoryLayout<SIMD3<Float>>.stride))
                let gradient = try XCTUnwrap(device.makeBuffer(length: 64 * MemoryLayout<Float>.stride))
                let command = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
                encoder.setComputePipelineState(pipeline)
                encoder.setBytes(atoms, length: count * MemoryLayout<DockLigandAtom>.stride, index: 0)
                encoder.setBytes(&pose, length: MemoryLayout<DockPose>.stride, index: 1)
                encoder.setBytes(forces, length: count * MemoryLayout<SIMD3<Float>>.stride, index: 2)
                encoder.setBuffer(positions, offset: 0, index: 3)
                encoder.setBuffer(gradient, offset: 0, index: 4)
                var size = UInt32(count)
                encoder.setBytes(&size, length: MemoryLayout<UInt32>.stride, index: 5)
                for (buffer, index) in engine.kinematicsBindings(includeMeta: true) {
                    encoder.setBuffer(buffer, offset: 0, index: index)
                }
                encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                XCTAssertNil(command.error)

                let q = simd_quatf(vector: pose.rotation)
                var expected = atoms.map { q.act($0.position) + pose.translation }
                edges.withUnsafeBufferPointer { ep in
                    moving.withUnsafeBufferPointer { mp in
                        applyTorsionRotations(to: &expected, angles: angles, edges: ep, moving: mp)
                    }
                }
                let actual = positions.contents().assumingMemoryBound(to: SIMD3<Float>.self)
                var force = SIMD3<Float>.zero
                var moment = SIMD3<Float>.zero
                for a in 0..<count {
                    XCTAssertLessThan(simd_distance(actual[a], expected[a]), 0.0002, "atom \(a) / \(n), star \(star)")
                    force -= forces[a]
                    moment -= simd_cross(expected[a] - pose.translation, forces[a])
                }
                var components = [force.x, force.y, force.z, moment.x, moment.y, moment.z]
                for edge in edges {
                    let pivot = expected[Int(edge.atom1)]
                    let axis = simd_normalize(expected[Int(edge.atom2)] - pivot)
                    var torque: Float = 0
                    for k in edge.movingStart..<(edge.movingStart + edge.movingCount) {
                        let a = Int(moving[Int(k)])
                        torque -= simd_dot(simd_cross(expected[a] - pivot, forces[a]), axis)
                    }
                    components.append(torque)
                }
                let values = gradient.contents().assumingMemoryBound(to: Float.self)
                for i in 0..<64 {
                    XCTAssertEqual(values[i], i < components.count ? components[i] : 0, accuracy: 0.0005,
                                   "gradient \(i) / \(n), star \(star)")
                }
            }
        }
    }
}
