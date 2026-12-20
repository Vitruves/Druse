// SPDX-License-Identifier: Apache-2.0
import XCTest
import CryptoKit
import Metal
import simd
@testable import Druse

final class DrusML1Tests: DockingTestCase {
    private func pose(_ id: Int, _ xyz: [SIMD3<Float>]) -> DockingResult {
        DockingResult(id: id,
                      pose: DockPoseSwift(translation: .zero, rotation: simd_quatf(real: 1, imag: .zero), torsions: []),
                      energy: -5, stericEnergy: 0, hydrophobicEnergy: 0, hbondEnergy: 0,
                      torsionPenalty: 0, generation: 1, transformedAtomPositions: xyz)
    }

    @MainActor
    func testTopologyExclusionsAcrossAllFourWords() throws {
        let atoms = (0..<128).map { Atom(id: $0, element: .C, position: .zero) }
        let bonds = (0..<127).map { Bond(id: $0, atomIndex1: $0, atomIndex2: $0 + 1) }
        let graph = try XCTUnwrap(DrusML1.topology(atoms: atoms, bonds: bonds.reversed()))
        for i in [0, 31, 32, 63, 94, 127] {
            for j in atoms.indices {
                let bit = UInt32(1) << (j % 32)
                XCTAssertEqual(graph[i].neighbors[j / 32] & bit != 0, abs(i - j) == 1)
                XCTAssertEqual(graph[i].excluded[j / 32] & bit != 0, abs(i - j) <= 3)
            }
        }
        XCTAssertNil(DrusML1.topology(atoms: atoms + [atoms[0]], bonds: bonds))
        XCTAssertNil(DrusML1.topology(atoms: atoms, bonds: bonds + [bonds[5]]))
        XCTAssertNil(DrusML1.topology(atoms: [atoms[0]], bonds: [bonds[0]]))
        XCTAssertNil(DrusML1.topology(atoms: [], bonds: []))
    }

    @MainActor
    func testFeaturesUseDockingGeometryAndNotRankingOrTrainingLabels() async throws {
        let (engine, _, ligand, pocket) = try inlineTestSystem(ligandSmiles: "C[NH3+]")
        let model = try XCTUnwrap(engine.drusML1)
        let prepared = engine.prepareLigandGeometry(ligand)
        let points: [SIMD3<Float>] = [[3, 0, 0], [4.25, 0, 0], [-4, 0, 1], [29, 0, 0]]
        let width = Int(DRUS_ML1_FEATURES)
        XCTAssertEqual(width, 96)
        var original = [Float]()
        for transformed in [false, true] {
            var box = pocket
            box.center = transformed ? [98, -32, 21] : .zero
            func move(_ p: SIMD3<Float>) -> SIMD3<Float> {
                transformed ? SIMD3(p.z, p.x, p.y) + box.center : p
            }
            var atoms = points.enumerated().map { i, point in
                Atom(id: i, element: .O, position: move(point), residueName: "DRU", residueSeq: i,
                     formalCharge: i == 0 ? -1 : 1)
            }
            var poses = [pose(0, [[-1.5, 0, 0], .zero]), pose(1, [[0, 2.5, 0], [0, 1, 0]])]
            if transformed {
                atoms.reverse()
                poses.reverse()
                for i in poses.indices {
                    poses[i].transformedAtomPositions = poses[i].transformedAtomPositions.map(move)
                    poses[i].energy += 200
                }
            }
            let protein = Molecule(name: "synthetic", atoms: atoms, bonds: [])
            let grid = atoms.map { atom in
                GridProteinAtom(position: atom.position, vdwRadius: atom.element.vdwRadius,
                                charge: Float(atom.formalCharge), vinaType: 8, flags: 0, _pad1: 0)
            }
            let buffer = try XCTUnwrap(engine.device.makeBuffer(bytes: grid,
                length: grid.count * MemoryLayout<GridProteinAtom>.stride, options: .storageModeShared))
            let inputs = OpenMMPocketRefiner.shared.inputs(protein: protein, ligand: ligand, pocket: box, poses: poses)
            let computed = await model.features(poses: poses, ligand: prepared, protein: buffer,
                proteinCount: atoms.count, center: box.center, forceField: inputs, queue: engine.commandQueue)
            let tensor = try XCTUnwrap(computed)
            XCTAssertEqual(tensor.poseCount, 2)
            XCTAssertEqual(tensor.atomCount, 2)
            let data = Array(UnsafeBufferPointer(start: tensor.values.contents().assumingMemoryBound(to: Float.self),
                                                count: tensor.values.length / 4))
            XCTAssertEqual(data.count, 4 * width)
            if !transformed { original = data }
            for i in poses.indices {
                for j in 0..<2 {
                    let offset = (2 * i + j) * width
                    let refOffset = (2 * poses[i].id + j) * width
                    for k in 0..<width {
                        let expected = original[refOffset + k]
                        XCTAssertEqual(data[offset + k], expected, accuracy: 3e-5 * max(1, abs(expected)), "channel \(k)")
                    }
                    let site = inputs.sites[i][j]
                    var coulomb = 0.0
                    for atom in inputs.receptor.atoms {
                        let distance = simd_distance(poses[i].transformedAtomPositions[j], SIMD3(atom.x, atom.y, atom.z))
                        coulomb += 138.935456 * 10 * 0.239005736 * Double(site.charge) * Double(atom.charge) / Double(distance)
                    }
                    XCTAssertEqual(Double(data[offset + 80]), coulomb, accuracy: 1e-4)
                    XCTAssertEqual(data[offset + 10], prepared.gpuAtoms[j].charge)
                    XCTAssertEqual(data[offset + 88], site.charge)
                    XCTAssertEqual(data[offset + 89], 1, accuracy: 1e-5)
                }
            }
            for bad in [[], [pose(0, [.zero])], [pose(0, [.zero, [.nan, 1, 2]]), poses[1]]] {
                let result = await model.features(poses: bad, ligand: prepared, protein: buffer,
                    proteinCount: atoms.count, center: box.center, forceField: inputs, queue: engine.commandQueue)
                XCTAssertNil(result)
            }
        }
    }

    @MainActor
    func testReceptorResponseMatchesDoublePrecisionAcrossBatches() async throws {
        let (engine, _, ligand, pocket) = try inlineTestSystem(ligandSmiles: "C[NH3+]")
        let model = try XCTUnwrap(engine.drusML1)
        let prepared = engine.prepareLigandGeometry(ligand)
        let atoms = (0..<35).map { i in
            Atom(id: i, element: .O, position: [Float(i) - 5, 3.2, Float(i % 3)],
                 residueName: "DRU", residueSeq: i, formalCharge: i.isMultiple(of: 3) ? -1 : 1)
        }
        let protein = Molecule(name: "synthetic", atoms: atoms, bonds: [])
        let grid = atoms.map { atom in
            GridProteinAtom(position: atom.position, vdwRadius: atom.element.vdwRadius,
                            charge: Float(atom.formalCharge), vinaType: 8, flags: 0, _pad1: 0)
        }
        let buffer = try XCTUnwrap(engine.device.makeBuffer(bytes: grid,
            length: grid.count * MemoryLayout<GridProteinAtom>.stride, options: .storageModeShared))
        var poses: [DockingResult] = []
        for i in 0..<67 {
            let p = SIMD3<Float>(0.5, -Float(i), 0)
            poses.append(pose(i, [p, p + SIMD3(1.47, 0, 0)]))
        }
        let inputs = OpenMMPocketRefiner.shared.inputs(protein: protein, ligand: ligand, pocket: pocket, poses: poses)
        let computed = await model.features(poses: poses, ligand: prepared, protein: buffer,
            proteinCount: atoms.count, center: pocket.center, forceField: inputs, queue: engine.commandQueue)
        let tensor = try XCTUnwrap(computed)
        let values = tensor.values.contents().assumingMemoryBound(to: Float.self)
        var ratios: [Double] = []
        for i in poses.indices {
            var vdw = [Double](repeating: 0, count: 2)
            var projected = vdw, absolute = vdw
            var sumSq = 0.0
            let kcal = 0.239005736
            for b in inputs.receptor.atoms {
                var gradients: [SIMD3<Double>] = []
                var vdwForce = SIMD3<Double>.zero
                for (j, a) in inputs.sites[i].enumerated() {
                    let r = SIMD3<Double>(poses[i].transformedAtomPositions[j]) - SIMD3(Double(b.x), Double(b.y), Double(b.z))
                    let distance = simd_length(r)
                    let u6 = pow(5 * Double(a.sigmaNm + b.sigmaNm) / distance, 6)
                    let lj = 4 * kcal * sqrt(Double(a.epsilonKJ) * Double(b.epsilonKJ)) * u6
                    vdw[j] += lj * (u6 - 1)
                    let coefficient = 138.935456 * 10 * kcal * Double(a.charge) * Double(b.charge)
                    gradients.append(r * (coefficient / pow(distance, 3)))
                    vdwForce -= r * ((6 * lj * (2 * u6 - 1)) / (distance * distance))
                }
                let force = -(gradients[0] + gradients[1])
                sumSq += simd_length_squared(force + vdwForce)
                let stiffness = (b.isPocket ? 600.0 : 8000.0) * kcal / 100
                let displacement = force / (stiffness + simd_length(force) / 2)
                for j in gradients.indices {
                    let delta = simd_dot(gradients[j], displacement)
                    projected[j] += delta
                    absolute[j] += abs(delta)
                }
            }
            let ratio = sqrt(sumSq / Double(atoms.count + 2)) / kcal
            ratios.append(ratio)
            for j in 0..<2 {
                let expected = [vdw[j], ratio, projected[j], absolute[j]]
                for c in expected.indices {
                    let offset = (2 * i + j) * Int(DRUS_ML1_FEATURES) + 92 + c
                    XCTAssertEqual(Double(values[offset]), expected[c], accuracy: 3e-5 * max(1, abs(expected[c])))
                }
            }
        }
        XCTAssertTrue(ratios.contains { $0 < 1 })
        XCTAssertTrue(ratios.contains { $0 > 1 })
        var mixed = inputs.sites
        mixed[64][1].charge += 1
        let invalid = await model.features(poses: poses, ligand: prepared, protein: buffer,
            proteinCount: atoms.count, center: pocket.center,
            forceField: .init(receptor: inputs.receptor, sites: mixed), queue: engine.commandQueue)
        XCTAssertNil(invalid)
    }

    @MainActor
    func testRelaxedLabelsPreserveSmallResidualOfLargeOpposingCharges() async throws {
        let (engine, _, _, _) = try inlineTestSystem(ligandSmiles: "CO")
        let model = try XCTUnwrap(engine.drusML1)
        // Each SIMD lane sees 512 equal positive charges, a small residual
        // and 512 cancelling charges. Only the residual contributes.
        let residual: Float = 0.00003
        let atoms = (0..<(1025 * 32)).map { i in
            let charge: Float = i / 32 == 512 ? residual : (i / 32 < 512 ? 1 : -1)
            return DruseOpenMMAtom(x: 340, y: -320, z: 0, charge: charge, sigmaNm: 0.3,
                                   epsilonKJ: 0, mass: 12, atomicNum: 6, isPocket: false)
        }
        let site = DruseOpenMMLigandSite(x: 32, y: -32, z: 0, charge: 1, sigmaNm: 0.3, epsilonKJ: 0)
        let inputs = OpenMMPocketRefiner.Inputs(receptor: .init(atoms: atoms, bonds: []), sites: [[site]])
        let energy = Float(32 * Double(residual) * 138.935456 * 0.239005736 / 2)
        let solved = OpenMMPocketRefiner.RefinementResult(
            interactionEnergyKcal: energy, refinedHeavyAtomPositions: Array(repeating: [340, -320, 0], count: atoms.count),
            backend: .metal)
        let labels = await model.relaxedLabels([solved], inputs: inputs, queue: engine.commandQueue)
        XCTAssertEqual(try XCTUnwrap(labels?.first), energy, accuracy: 1e-6)
    }

    @MainActor
    func testRelaxedAtomLabelsSumToEachSolverEnergyAndRespectPoseOrder() async throws {
        guard druse_openmm_available() else { throw XCTSkip("OpenMM unavailable") }
        let (engine, protein, ligand, pocket) = try inlineTestSystem(ligandSmiles: "CO")
        let model = try XCTUnwrap(engine.drusML1)
        let poses = [pose(0, [[1.4, 3.5, 1], [0, 3.5, 1]]), pose(1, [[0, 0, 4.5], [0, 0, 3.1]])]
        let solver = OpenMMPocketRefiner.shared
        let inputs = solver.inputs(protein: protein, ligand: ligand, pocket: pocket, poses: poses)
        var reference = [Float]()
        for backend in [PocketRefinement.openmm, .metal] {
            let results = await solver.refine(receptor: inputs.receptor, poses: inputs.sites, backend: backend)
            var solved = results.compactMap { $0 }
            XCTAssertEqual(solved.count, 2)
            XCTAssertTrue(solved.allSatisfy { $0.backend == backend })
            let energy = await model.relaxedLabels(solved, inputs: inputs, queue: engine.commandQueue)
            let labels = try XCTUnwrap(energy)
            XCTAssertEqual(labels.count, 4)
            if reference.isEmpty { reference = labels }
            for i in labels.indices { XCTAssertEqual(labels[i], reference[i], accuracy: 0.002) }
            for i in poses.indices {
                XCTAssertEqual(labels[2 * i] + labels[2 * i + 1], solved[i].interactionEnergyKcal, accuracy: 0.002)
            }
            solved[0].interactionEnergyKcal += 1
            let mismatch = await model.relaxedLabels(solved, inputs: inputs, queue: engine.commandQueue)
            XCTAssertNil(mismatch)
        }
    }
}

extension DrusML1Tests {
    /// Generate optional fixtures with Benchmark/drusml1/verify.py. This path
    /// exercises the actual packed weights against Torch in double precision.
    @MainActor
    func testLargeSignedEnergiesPreserveTheAsinhTransform() async throws {
        // Route one input through two SiLU layers to the pose head. This
        // exercises the packed weights even without an external Torch fixture.
        let engine = try sharedDockingEngine()
        let library = try engine.device.makeDefaultLibrary(bundle: Bundle(for: DockingEngine.self))
        let n = Int(DRUS_ML1_FEATURES), h = Int(DRUS_ML1_HIDDEN)
        let first = 2 * n, second = first + (n + 1) * h, head = second + (h + 1) * h
        var weights = [Float](repeating: 0, count: head + 2 * (h + 1))
        for i in 0..<n { weights[n + i] = 0.5 }
        weights[first + 80 * h] = -1
        weights[second] = 1
        weights[head + h] = 1
        var bytes = Data("DML1".utf8)
        for value in [Int(DRUS_ML1_SCHEMA), n, h, weights.count] {
            withUnsafeBytes(of: UInt32(value).littleEndian) { bytes.append(contentsOf: $0) }
        }
        weights.withUnsafeBytes { bytes.append(contentsOf: $0) }
        bytes.append(contentsOf: SHA256.hash(data: bytes))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try bytes.write(to: url)
        let model = try XCTUnwrap(DrusML1(device: engine.device, library: library, weightsURL: url))
        let energies: [Float] = [-10_000, -450, -100, -0.5, 0, 0.5, 100, 450, 10_000]
        var features = [Float](repeating: 0, count: energies.count * n)
        for i in energies.indices { features[i * n + 80] = energies[i] }
        let buffer = try XCTUnwrap(engine.device.makeBuffer(bytes: features,
            length: features.count * MemoryLayout<Float>.stride, options: .storageModeShared))
        let inputs = DrusML1.Features(values: buffer, poseCount: energies.count, atomCount: 1)
        let predictions = await model.predict(inputs, queue: engine.commandQueue)
        let output = try XCTUnwrap(predictions)
        func silu(_ x: Double) -> Double { x / (1 + exp(-x)) }
        for (i, energy) in energies.enumerated() {
            let expected = silu(silu(-0.5 * asinh(Double(energy))))
            XCTAssertEqual(Double(output[i].poseLogit), expected, accuracy: 1e-5)
        }
    }

    @MainActor
    func testPredictionParityWithTorch() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["DRUSE_ML1_FIXTURES"] else {
            throw XCTSkip("Set DRUSE_ML1_FIXTURES to the output of verify.py")
        }
        struct Fixture: Decodable {
            let poses, atoms: Int
            let features: Data
            let energy, logit: [Double]
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let fixtures = try JSONDecoder().decode([Fixture].self, from: data)
        let engine = try sharedDockingEngine()
        let library = try engine.device.makeDefaultLibrary(bundle: Bundle(for: DockingEngine.self))
        let url = environment["DRUSE_ML1_WEIGHTS"].map { URL(fileURLWithPath: $0) }
            ?? Bundle.main.url(forResource: "DrusML1", withExtension: "weights")
        let model = try XCTUnwrap(DrusML1(device: engine.device, library: library, weightsURL: url))
        XCTAssertTrue(model.canPredict)
        var maxEnergyError = 0.0, maxLogitError = 0.0, count = 0
        for item in fixtures {
            let values = try XCTUnwrap(item.features.withUnsafeBytes { bytes in
                engine.device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
            })
            let inputs = DrusML1.Features(values: values, poseCount: item.poses, atomCount: item.atoms)
            let computed = await model.predict(inputs, queue: engine.commandQueue)
            let results = try XCTUnwrap(computed)
            XCTAssertEqual(results.count, item.poses)
            for i in results.indices {
                maxEnergyError = max(maxEnergyError, abs(Double(results[i].energyKcal) - item.energy[i]))
                maxLogitError = max(maxLogitError, abs(Double(results[i].poseLogit) - item.logit[i]))
            }
            count += results.count
        }
        XCTAssertGreaterThan(count, 0)
        print("DrusML1 vs Torch FP64: \(count) poses, max errors E=\(maxEnergyError) pose=\(maxLogitError)")
        XCTAssertLessThan(maxEnergyError, 0.005)
        XCTAssertLessThan(maxLogitError, 0.0005)
    }
}

extension DrusML1Tests {
    @MainActor
    func testRankingKeepsEnergyIndependentAndRenumbersLeaders() throws {
        var poses = (0..<4).map { pose($0, [SIMD3(Float($0), 0, 0)]) }
        for i in poses.indices {
            poses[i].clusterID = i % 2
            poses[i].siteRankDelta = Float(i)
            poses[i].stericEnergy = 5
            poses[i].hydrophobicEnergy = 2
            poses[i].torsionPenalty = 2
        }
        let outputs = [DrusML1.Prediction(energyKcal: -5, poseLogit: 1),
                       .init(energyKcal: -8, poseLogit: 0), .init(energyKcal: 2, poseLogit: 5),
                       .init(energyKcal: -6, poseLogit: 1)]
        let ranked = try XCTUnwrap(DrusML1.ranked(poses, predictions: outputs))
        XCTAssertEqual(ranked.map(\.id), [2, 3, 0, 1])
        XCTAssertEqual(ranked.map(\.energy), [2, -6, -5, -8])
        XCTAssertEqual(ranked.map(\.siteRankDelta), [0, 4, 4, 5])
        XCTAssertEqual(ranked.map(\.clusterID), [0, 1, 0, 1])
        XCTAssertEqual(ranked.map(\.clusterRank), [0, 0, 1, 1])
        for result in ranked {
            XCTAssertEqual(result.energy, outputs[result.id].energyKcal)
            XCTAssertEqual(result.transformedAtomPositions, poses[result.id].transformedAtomPositions)
            XCTAssertEqual(result.stericEnergy, 0)
            XCTAssertEqual(result.hydrophobicEnergy, 0)
            XCTAssertEqual(result.torsionPenalty, 0)
        }
        XCTAssertNil(DrusML1.ranked(poses, predictions: []))
        var invalid = outputs
        invalid[0] = .init(energyKcal: .nan, poseLogit: 2)
        XCTAssertNil(DrusML1.ranked(poses, predictions: invalid))
        invalid[0] = .init(energyKcal: -2, poseLogit: .infinity)
        XCTAssertNil(DrusML1.ranked(poses, predictions: invalid))
        invalid[0] = .init(energyKcal: -2, poseLogit: .greatestFiniteMagnitude)
        invalid[1] = .init(energyKcal: -2, poseLogit: -.greatestFiniteMagnitude)
        XCTAssertNil(DrusML1.ranked(poses, predictions: invalid))
    }

    @MainActor
    func testBatchAndCurrentPoseRetainTheirOwnScorers() {
        var state = DockingCoordinator()
        let results = [pose(0, [SIMD3(3, 4, 5)])]
        state.batchScoringMethod = .drusML1
        state.batchResults = [.init(ligand: LigandEntry(name: "prepared", smiles: "C"), results: results)]
        state.scoringMethod = .drusina
        state.replaceResults(results, scoredWith: .vina)
        XCTAssertEqual(state.resultScoringMethod, .vina)
        XCTAssertEqual(state.ligandTableScoringMethod, .drusML1)
        state.replaceResults(results, scoredWith: state.batchScoringMethod)
        XCTAssertEqual(state.resultScoringMethod, .drusML1)
        state.batchResults = []
        state.replaceResults(results, scoredWith: .vina)
        XCTAssertEqual(state.ligandTableScoringMethod, .vina)
    }

    @MainActor
    func testRedockingReusesOriginalBoxAndOrderAcrossSettingsAndProjectReload() async throws {
        let vm = AppViewModel()
        let (engine, receptor, ligand, pocket) = try inlineTestSystem(ligandSmiles: "CCO")
        var next = pocket
        next.center = [33, 2, 1]
        next.size = [7, 9, 8]
        vm.molecules.protein = receptor
        vm.setLigandForDocking(ligand)
        vm.docking.dockingEngine = engine
        vm.docking.originalDockingLigand = ligand
        let coords = ligand.atoms.filter { $0.element != .H }.map(\.position)
        var result = pose(0, coords)
        result.siteRankDelta = 0
        vm.docking.selectedPocket = pocket
        vm.docking.replaceResults([result], scoredWith: .drusML1)
        let revision = vm.docking.resultRevision
        vm.docking.selectedPocket = next
        vm.docking.detectedPockets = [next]
        vm.docking.scoringMethod = .vina
        XCTAssertEqual(vm.docking.resultRevision, revision)
        XCTAssertTrue(vm.selectReferenceForOptimization(result: result, ligand: ligand))
        XCTAssertEqual(vm.leadOpt.referencePocket?.center, pocket.center)
        XCTAssertEqual(vm.leadOpt.scoringMethod, .drusML1)
        XCTAssertNil(vm.analogDockingBlocker)
        let savedClusters = vm.docking.dockingConfig.explicitRerankTopClusters
        vm.docking.dockingConfig.explicitRerankTopClusters = 0
        XCTAssertNotNil(vm.analogDockingBlocker)
        vm.docking.dockingConfig.explicitRerankTopClusters = savedClusters
        vm.docking.dockingConfig.searchMethod = .parallelTempering
        vm.leadOpt.scoringMethod = .vina
        XCTAssertEqual(vm.leadOpt.redockingConfig(from: vm.docking.dockingConfig).vinaRanking, .site)
        vm.leadOpt.referenceResult?.siteRankDelta = nil
        XCTAssertEqual(vm.leadOpt.redockingConfig(from: vm.docking.dockingConfig).vinaRanking, .energy)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".druse")
        defer { try? FileManager.default.removeItem(at: directory) }
        try DruseProjectIO.save(to: directory, viewModel: vm)
        let restored = AppViewModel()
        try await DruseProjectIO.load(from: directory, into: restored)
        XCTAssertEqual(restored.docking.resultScoringMethod, .drusML1)
        XCTAssertEqual(restored.docking.selectedPocket?.center, next.center)
        XCTAssertEqual(restored.docking.resultPocket?.center, pocket.center)
        XCTAssertEqual(restored.docking.resultPocket?.size, pocket.size)
        let url = directory.appendingPathComponent(DruseProjectIO.resultsFile)
        var legacy = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        legacy.removeValue(forKey: "resultPocket")
        try JSONSerialization.data(withJSONObject: legacy).write(to: url)
        try await DruseProjectIO.load(from: directory, into: restored)
        XCTAssertEqual(restored.docking.resultPocket?.center, next.center)
        vm.docking.dockingResults = []
        XCTAssertNil(vm.docking.resultPocket)
        XCTAssertNotEqual(vm.docking.resultRevision, revision)
    }

    @MainActor
    func testBatchSelectionPreservesDuplicateNamesAndSavedTopology() throws {
        let vm = AppViewModel()
        let receptor = TestMolecules.alanineDipeptide()
        vm.molecules.protein = receptor
        let carbon = Atom(id: 0, element: .C, position: .zero)
        let oxygen = Atom(id: 0, element: .O, position: .zero)
        let first = LigandEntry(name: "copy", smiles: "C", atoms: [carbon], isPrepared: true)
        let second = LigandEntry(name: "copy", smiles: "O", atoms: [oxygen], isPrepared: true)
        let a = pose(0, [SIMD3(3, 4, 5)])
        var b = pose(1, [SIMD3(5, 4, 3)])
        b.energy = -17
        vm.docking.batchProteinID = receptor.id
        vm.docking.batchPocket = BindingPocket(id: 1, center: [4, 5, 6], size: [10, 10, 10],
                                               volume: 300, buriedness: 0.5, polarity: 0.5,
                                               druggability: 1, residueIndices: [], probePositions: [])
        vm.docking.batchScoringMethod = .drusML1
        vm.docking.batchResults = [.init(ligand: first, results: [a]), .init(ligand: second, results: [b])]
        let table = vm.bestDockingResultByLigand
        XCTAssertEqual(table[first.id]?.energy, a.energy)
        XCTAssertEqual(table[second.id]?.energy, b.energy)
        // The source database need not still contain the docked form.
        vm.showBatchLigand(id: second.id)
        XCTAssertEqual(vm.docking.resultPocket?.center, vm.docking.batchPocket?.center)
        XCTAssertEqual(vm.activeLigandEntryID, second.id)
        XCTAssertEqual(vm.docking.resultScoringMethod, .drusML1)
        XCTAssertEqual(vm.molecules.ligand?.atoms.first?.element, .O)
        XCTAssertEqual(vm.molecules.ligand?.atoms.first?.position, b.transformedAtomPositions.first)
        vm.showBatchLigand(id: first.id)
        XCTAssertEqual(vm.molecules.ligand?.atoms.first?.element, .C)
        vm.molecules.protein = TestMolecules.alanineDipeptide()
        vm.showBatchLigand(id: second.id)
        XCTAssertEqual(vm.activeLigandEntryID, first.id)
        XCTAssertEqual(vm.docking.dockingResults.first?.energy, a.energy)
    }

    func testTuningKeepsTheRankingAndSearchChoices() {
        var config = DockingConfig()
        config.vinaRanking = .site
        config.searchMethod = .parallelTempering
        config.pocketRefinement = .off
        var budget = DockingConfig()
        budget.populationSize = 192
        budget.localSearchSteps = 21
        config.applySearchBudget(budget)
        XCTAssertEqual(config.populationSize, 192)
        XCTAssertEqual(config.localSearchSteps, 21)
        XCTAssertEqual(config.vinaRanking, .site)
        XCTAssertEqual(config.searchMethod, .parallelTempering)
        XCTAssertEqual(config.pocketRefinement, .off)
    }

    @MainActor
    func testOutputsAndProjectKeepOriginalUnitsAfterSwitchingScorer() throws {
        let vm = AppViewModel()
        let ligand = Molecule(name: "Test, ligand", atoms: [Atom(id: 5, element: .C, position: .zero)], bonds: [])
        var sample = pose(0, [SIMD3(3, 4, 5)])
        sample.energy = -24.125
        sample.siteRankDelta = 0.125
        vm.docking.scoringMethod = .drusML1
        vm.docking.originalDockingLigand = ligand
        vm.docking.dockingResults = [sample]
        vm.docking.scoringMethod = .drusina
        XCTAssertEqual(vm.docking.resultScoringMethod, .drusML1)
        XCTAssertEqual(vm.docking.resultScoringMethod.unitLabel, "kcal/mol")
        let csv = vm.exportResultsCSV()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".sdf")
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(try vm.writeDockingResultsSDF(to: url), 1)
        let sdf = try String(contentsOf: url, encoding: .utf8)
        XCTAssertTrue(csv.contains("\"Test, ligand\""))
        for output in [sdf, csv] {
            for field in ["-24.125", "DrusML1", "kcal/mol", "Pose_Rank_Delta", "0.125000"] {
                XCTAssertTrue(output.contains(field), field)
            }
            for field in ["pKd", "pKi", "ML_Confidence", "Steric", "Intra_and_Other", "Site_Rank_Delta"] {
                XCTAssertFalse(output.contains(field), field)
            }
        }
        let data = try JSONEncoder().encode(SerializedDockingResult(from: sample))
        let restored = try JSONDecoder().decode(SerializedDockingResult.self, from: data).toResult()
        XCTAssertEqual(restored.energy, sample.energy)
        XCTAssertEqual(restored.siteRankDelta, sample.siteRankDelta)
        var legacy = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        legacy.removeValue(forKey: "siteRankDelta")
        let oldData = try JSONSerialization.data(withJSONObject: legacy)
        let oldPose = try JSONDecoder().decode(SerializedDockingResult.self, from: oldData).toResult()
        XCTAssertNil(oldPose.siteRankDelta)
        XCTAssertNil(LigandMetrics.ligandEfficiency(score: sample.energy, method: .drusML1, heavyAtoms: 1))
        vm.docking.dockingResults = []
        XCTAssertEqual(vm.docking.resultScoringMethod, .drusina)
        XCTAssertThrowsError(try SDFWriter.writeDockingPoses([(rank: 1, result: pose(1, []))], ligand: ligand, method: .drusML1))
    }

    @MainActor
    func testSavedRankingOptionsAndRigidRequirements() throws {
        var coordinator = DockingCoordinator()
        coordinator.scoringMethod = .drusML1
        XCTAssertNil(coordinator.drusML1SetupIssue)
        coordinator.dockingConfig.vinaRanking = .site
        let config = SerializedDockingConfig(from: coordinator.dockingConfig)
        let saved = try JSONEncoder().encode(config)
        let restored = try JSONDecoder().decode(SerializedDockingConfig.self, from: saved).toConfig()
        XCTAssertEqual(restored.vinaRanking, .site)
        coordinator.dockingConfig.searchMethod = .fragmentBased
        XCTAssertNil(coordinator.drusML1SetupIssue)
        coordinator.dockingConfig.searchMethod = .parallelTempering
        coordinator.flexibleResidueConfig.flexibleResidueIndices = [2]
        XCTAssertNotNil(coordinator.drusML1SetupIssue)
        coordinator.flexibleResidueConfig.flexibleResidueIndices = []
        coordinator.dockingConfig.explicitRerankTopClusters = 0
        XCTAssertNotNil(coordinator.drusML1SetupIssue)
        coordinator.scoringMethod = .vina
        XCTAssertNil(coordinator.drusML1SetupIssue)
    }

    @MainActor
    func testTruncatedAndDamagedWeightsFailClosed() throws {
        let engine = try sharedDockingEngine()
        let library = try engine.device.makeDefaultLibrary(bundle: Bundle(for: DockingEngine.self))
        let noModel = try XCTUnwrap(DrusML1(device: engine.device, library: library, weightsURL: nil))
        XCTAssertFalse(noModel.canPredict)
        XCTAssertNil(DrusML1.loadWeights(Data(), device: engine.device))
        let path = ProcessInfo.processInfo.environment["DRUSE_ML1_WEIGHTS"].map { URL(fileURLWithPath: $0) }
            ?? Bundle.main.url(forResource: "DrusML1", withExtension: "weights")
        let url = try XCTUnwrap(path)
        var data = try Data(contentsOf: url)
        XCTAssertNotNil(DrusML1.loadWeights(data, device: engine.device))
        XCTAssertNil(DrusML1.loadWeights(data.dropLast(), device: engine.device))
        data[45] ^= 0x40
        XCTAssertNil(DrusML1.loadWeights(data, device: engine.device))
    }
}
