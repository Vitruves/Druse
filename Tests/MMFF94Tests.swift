// SPDX-License-Identifier: Apache-2.0
import Metal
import simd
import XCTest
@testable import Druse

final class MMFF94Tests: XCTestCase {
    private func ringFolds(_ smiles: String, copies: Int = 1, useMetal: Bool = true) throws -> (Int, [[SIMD3<Float>]]) {
        let (molecule, error) = RDKitBridge.smilesToMolecule(smiles: smiles, numConformers: 1)
        let ligand = try XCTUnwrap(molecule, error ?? "Missing input geometry")
        let block = SDFWriter.molBlock(name: "ring", atoms: ligand.atoms, bonds: ligand.bonds)
        let xyz = ligand.atoms.map(\.position)
        let positions = Array(repeating: xyz, count: copies).flatMap { $0.flatMap { [$0.x, $0.y, $0.z] } }
        let result = try XCTUnwrap(druse_ring_conformation_variants(
            block, positions, Int32(copies), Int32(xyz.count), 4, 0, useMetal ? 1 : 0))
        defer { druse_free_ring_variant_set(result) }
        let set = result.pointee
        XCTAssertEqual(Int(set.numAtoms), xyz.count)
        XCTAssertTrue((1...4).contains(set.count))
        let folds = (0..<Int(set.count)).map { j in
            xyz.indices.map { i in
                let p = set.positions.advanced(by: (j * xyz.count + i) * 3)
                return SIMD3(p[0], p[1], p[2])
            }
        }
        XCTAssertEqual(folds.first, xyz)
        for (index, fold) in folds.enumerated() {
            XCTAssertTrue(fold.allSatisfy { simd_length_squared($0).isFinite })
            let energy = set.localEnergies[index]
            if set.metalMinimized == 0 {
                XCTAssertTrue(energy.isNaN)
            } else if energy.isFinite {
                var atoms = ligand.atoms
                for i in atoms.indices { atoms[i].position = fold[i] }
                let mol = SDFWriter.molBlock(name: "check", atoms: atoms, bonds: ligand.bonds)
                let cpu = try XCTUnwrap(RDKitBridge.mmffLocalMinEnergy(molBlock: mol, allPairs: true))
                XCTAssertEqual(energy, cpu, accuracy: 0.01)
            }
        }
        return (Int(set.metalMinimized), folds)
    }

    func testRDKitFoldSelectionLeavesStrainCalculationToDrusina() throws {
        let (used, folds) = try ringFolds("C1CCCCCCC1", useMetal: false)
        XCTAssertEqual(used, 0)
        XCTAssertGreaterThan(folds.count, 1)
    }

    func testMetalMinimizesNewFoldsAndKeepsInputFirst() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let (used, folds) = try ringFolds("C1CCCCCCC1")
        XCTAssertGreaterThan(used, 0)
        XCTAssertLessThanOrEqual(used, 17) // 16 candidates and one copy of the input
        XCTAssertGreaterThan(folds.count, 1)
        for fold in folds {
            for i in 0..<8 {
                let distance = simd_distance(fold[i], fold[(i + 1) % 8])
                XCTAssertTrue((1.3...1.7).contains(distance))
            }
        }
    }

    func testRingEnergyBridgeReturnsLocalMinimumWithoutMovingTheInput() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let ligand = try XCTUnwrap(RDKitBridge.smilesToMolecule(smiles: "C1CCCCCCC1", numConformers: 1).molecule)
        let block = SDFWriter.molBlock(name: "ring", atoms: ligand.atoms, bonds: ligand.bonds)
        let input = ligand.atoms.map(\.position)
        let variants = try XCTUnwrap(RDKitBridge.ringConformationVariants(
            molBlock: block, conformers: [input], maxVariants: 4, addMirror: false, useMetal: true))
        XCTAssertEqual(variants.first?.positions, input)
        let energy = try XCTUnwrap(variants.first?.localEnergy)
        XCTAssertEqual(energy, try XCTUnwrap(RDKitBridge.mmffLocalMinEnergy(molBlock: block, allPairs: true)), accuracy: 0.01)
        XCTAssertTrue(variants.contains { $0.source == -1 && $0.localEnergy != nil })
    }

    func testCompatibilityMinimizerIncludesNonbondedInteractions() throws {
        let smiles = "CC(C)CCO"
        let expected = try XCTUnwrap(RDKitBridge.smilesToMolecule(smiles: smiles, numConformers: 1).molecule)
        let result = try XCTUnwrap(druse_minimize_lbfgs(smiles, "alcohol", 1000))
        defer { druse_free_molecule_result(result) }
        let count = Int(result.pointee.atomCount)
        XCTAssertEqual(count, expected.atoms.count)
        let atoms = try XCTUnwrap(result.pointee.atoms)
        for i in 0..<min(count, expected.atoms.count) {
            let position = SIMD3(atoms[i].x, atoms[i].y, atoms[i].z)
            XCTAssertLessThan(simd_distance(position, expected.atoms[i].position), 0.001)
        }
    }

    func testExistingConformersAndAcyclicLigandsSkipEnsembleMinimization() throws {
        XCTAssertEqual(try ringFolds("C1CCCCCCC1", copies: 2).0, 0)
        let (used, folds) = try ringFolds("CCO")
        XCTAssertEqual(used, 0)
        XCTAssertEqual(folds.count, 1)
    }
}
