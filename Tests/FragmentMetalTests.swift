// SPDX-License-Identifier: Apache-2.0
import XCTest
import Metal
import simd
@testable import Druse

final class FragmentMetalTests: DockingTestCase {
    @MainActor
    func testBeamMatchesGreedySelectionAcrossLanesAndTies() throws {
        let engine = try sharedDockingEngine()
        let device = engine.device
        let library = try device.makeDefaultLibrary(bundle: Bundle(for: DockingEngine.self))
        let kernel = try XCTUnwrap(library.makeFunction(name: "pruneFragmentBeam"))
        let pipeline = try device.makeComputePipelineState(function: kernel)
        for count in [7, 257, 1152] {
            var candidates = (0..<count).map { i in
                var placement = FragmentPlacement()
                placement.valid = i % 9 == 0 ? 0 : 1
                placement.energy = Float((i * 13 + 19) % 17 - 8)
                placement.translation = SIMD3(Float(i % 23), Float(i / 23 % 13), Float(i / 299))
                placement.rotation.w = 1
                placement.parentPlacementIdx = Int32(i)
                return placement
            }
            var params = FragmentSearchParams()
            params.beamWidth = 32
            params.numFragments = 1
            params.numPlacements = UInt32(count)
            params.pruneThreshold = 4
            var atom = FragmentAtom()
            var definition = FragmentDef()
            definition.atomCount = 1
            var expected: [FragmentPlacement] = []
            let ordered = candidates.filter { $0.valid != 0 }.sorted {
                ($0.energy, $0.parentPlacementIdx) < ($1.energy, $1.parentPlacementIdx)
            }
            let cutoff = try XCTUnwrap(ordered.first).energy + params.pruneThreshold
            for candidate in ordered {
                if candidate.energy > cutoff || expected.count == 32 { break }
                if !expected.contains(where: { simd_distance($0.translation, candidate.translation) < 1.5 }) {
                    expected.append(candidate)
                }
            }

            let bytes = MemoryLayout<FragmentPlacement>.stride
            let input = try XCTUnwrap(device.makeBuffer(bytes: &candidates, length: count * bytes))
            let output = try XCTUnwrap(device.makeBuffer(length: 32 * bytes))
            let command = try XCTUnwrap(engine.commandQueue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBytes(&params, length: MemoryLayout<FragmentSearchParams>.stride, index: 1)
            encoder.setBytes(&atom, length: MemoryLayout<FragmentAtom>.stride, index: 2)
            encoder.setBytes(&definition, length: MemoryLayout<FragmentDef>.stride, index: 3)
            encoder.setBuffer(output, offset: 0, index: 4)
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            let beam = output.contents().bindMemory(to: FragmentPlacement.self, capacity: 32)
            for i in 0..<min(32, count) {
                XCTAssertEqual(beam[i].valid, i < expected.count ? 1 : 0)
                if i < expected.count {
                    XCTAssertEqual(beam[i].parentPlacementIdx, expected[i].parentPlacementIdx)
                    XCTAssertEqual(beam[i].energy, expected[i].energy)
                }
            }
        }
    }

    @MainActor
    func testFragmentSearchReplaysSeedWithoutSMILESAndPreservesBonds() async throws {
        let (engine, _, ligand, pocket) = try inlineTestSystem(ligandSmiles: "CCC(CC)CC(=O)NCCC")
        XCTAssertNil(ligand.smiles)
        var config = DockingConfig()
        config.searchMethod = .fragmentBased
        config.populationSize = 32
        config.randomSeed = 17
        config.fragment.anchorSamplingCount = 7
        config.fragment.beamWidth = 16
        config.fragment.torsionSamples = 8
        let first = await engine.runDocking(ligand: ligand, pocket: pocket, config: config)
        let second = await engine.runDocking(ligand: ligand, pocket: pocket, config: config)
        let best = try XCTUnwrap(first.first)
        XCTAssertEqual(first.map(\.energy), second.map(\.energy))
        XCTAssertEqual(first.map(\.transformedAtomPositions), second.map(\.transformedAtomPositions))
        let atoms = ligand.atoms.filter { $0.element != .H }
        let coordinates = best.transformedAtomPositions
        XCTAssertEqual(coordinates.count, atoms.count)
        for bond in heavyBonds(from: ligand.atoms, bonds: ligand.bonds) {
            let i = bond.atomIndex1, j = bond.atomIndex2
            XCTAssertEqual(simd_distance(coordinates[i], coordinates[j]), simd_distance(atoms[i].position, atoms[j].position),
                           accuracy: 0.0001)
        }
    }
}
