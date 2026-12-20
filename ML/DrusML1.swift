// SPDX-License-Identifier: Apache-2.0

import Foundation
import CryptoKit
@preconcurrency import Metal
import simd

/// Inputs to the DrusML1 neural scorer. Feature extraction is shared by
/// training export and prediction. It operates on the docking grid's packed
/// receptor, including its assigned charges, hydrogen-aware XS types and ions.
@MainActor
final class DrusML1 {
    let device: MTLDevice
    private let receptor, contacts, response, rigid, labels: MTLComputePipelineState
    private let predictAtoms, predictPoses: MTLComputePipelineState
    private let weights: MTLBuffer?
    private var scratchBuffers: [String: MTLBuffer] = [:]
    var canPredict: Bool { weights != nil }

    private func reusableBuffer(key: String, minBytes: Int, options: MTLResourceOptions) -> MTLBuffer? {
        let needed = max(minBytes, 16)
        if let existing = scratchBuffers[key], existing.length >= needed {
            return existing
        }
        let allocSize = max(needed, needed * 3 / 2)
        guard let buf = device.makeBuffer(length: allocSize, options: options) else { return nil }
        scratchBuffers[key] = buf
        return buf
    }

    private func uploadBuffer<T>(key: String, data: [T]) -> MTLBuffer? {
        let bytes = data.count * MemoryLayout<T>.stride
        guard let buf = reusableBuffer(key: key, minBytes: bytes, options: .storageModeShared) else { return nil }
        if bytes > 0 {
            data.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    buf.contents().copyMemory(from: base, byteCount: bytes)
                }
            }
        }
        return buf
    }

    init?(device: MTLDevice, library: MTLLibrary,
          weightsURL: URL? = Bundle.main.url(forResource: "DrusML1", withExtension: "weights")) {
        func pipeline(_ name: String) -> MTLComputePipelineState? {
            guard let function = library.makeFunction(name: name),
                  let state = try? device.makeComputePipelineState(function: function),
                  state.threadExecutionWidth == 32, state.maxTotalThreadsPerThreadgroup >= 32
            else { return nil }
            return state
        }
        guard let receptor = pipeline("drusML1Receptor"), let contacts = pipeline("drusML1Contacts"),
              let response = pipeline("drusML1ReceptorResponse"),
              let rigid = pipeline("drusML1RigidInteractions"), let labels = pipeline("drusML1RelaxedLabels"),
              let predictAtoms = pipeline("drusML1PredictAtoms"), let predictPoses = pipeline("drusML1PredictPoses")
        else { return nil }
        self.device = device
        self.receptor = receptor
        self.contacts = contacts
        self.response = response
        self.rigid = rigid
        self.labels = labels
        self.predictAtoms = predictAtoms
        self.predictPoses = predictPoses
        self.weights = weightsURL.flatMap { try? Data(contentsOf: $0) }.flatMap { Self.loadWeights($0, device: device) }
    }

    /// Fixed-size little-endian layout from Benchmark/drusml1/export.py.
    /// Reject a truncated model, stale input schema or damaged payload before dispatch.
    static func loadWeights(_ data: Data, device: MTLDevice) -> MTLBuffer? {
        let n = Int(DRUS_ML1_FEATURES), h = Int(DRUS_ML1_HIDDEN)
        let count = 2 * n + n * h + h + h * h + h + 2 * h + 2
        let headerSize = 20, bytes = count * MemoryLayout<Float>.stride
        guard data.count == headerSize + bytes + SHA256.byteCount,
              data.prefix(4).elementsEqual("DML1".utf8),
              data.suffix(SHA256.byteCount).elementsEqual(SHA256.hash(data: data.prefix(headerSize + bytes)))
        else { return nil }
        return data.withUnsafeBytes { raw -> MTLBuffer? in
            for (i, value) in [Int(DRUS_ML1_SCHEMA), n, h, count].enumerated() {
                guard raw.loadUnaligned(fromByteOffset: 4 * (i + 1), as: UInt32.self) == UInt32(value) else { return nil }
            }
            guard let start = raw.baseAddress?.advanced(by: headerSize),
                  let buffer = device.makeBuffer(bytes: start, length: bytes, options: .storageModeShared) else { return nil }
            let values = UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count)
            guard values.allSatisfy(\.isFinite), values[n..<(2 * n)].allSatisfy({ $0 > 0 && $0 <= 20.001 })
            else { return nil }
            return buffer
        }
    }

    struct Features {
        let values: MTLBuffer
        let poseCount: Int
        let atomCount: Int
    }

    struct Prediction {
        let energyKcal: Float
        /// Relative pose preference within a ligand. This has no physical unit.
        let poseLogit: Float
    }

    func predict(_ inputs: Features, queue: MTLCommandQueue) async -> [Prediction]? {
        let m = inputs.poseCount, n = inputs.atomCount
        guard let weights, (1...1024).contains(m), (1...128).contains(n),
              inputs.values.length == m * n * Int(DRUS_ML1_FEATURES) * MemoryLayout<Float>.stride,
              let atoms = device.makeBuffer(length: m * n * 8, options: .storageModePrivate),
              let output = device.makeBuffer(length: m * 8, options: .storageModeShared),
              let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
        else { return nil }
        var count = UInt32(n)
        command.label = "DrusML1 energy and pose prediction"
        let group = MTLSize(width: 32, height: 1, depth: 1)
        encoder.setComputePipelineState(predictAtoms)
        encoder.setBuffer(inputs.values, offset: 0, index: 0)
        encoder.setBuffer(weights, offset: 0, index: 1)
        encoder.setBuffer(atoms, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: m * n, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.setComputePipelineState(predictPoses)
        encoder.setBuffer(atoms, offset: 0, index: 0)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.endEncoding()
        command.commit()
        await command.completed()
        guard command.status == .completed else { return nil }
        let raw = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD2<Float>.self), count: m)
        guard raw.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) else { return nil }
        return raw.map { Prediction(energyKcal: $0.x, poseLogit: $0.y) }
    }

    /// Only candidate coordinates are included for the external RMSD evaluator.
    struct Export: Encodable {
        let schema = DRUS_ML1_SCHEMA
        let width = DRUS_ML1_FEATURES
        let pH: Float
        let chargeMethod: String
        let preparedAtoms: Int
        let hydrogens: Int
        let atomicNumbers: [Int]
        let bonds: [[Int]]
        let poseCount: Int
        let positions: [Float]
        let featuresF32LE: Data
        let reference: String
        let solvers: [String]?
        let interactionEnergyKcal: [Float]?
        let atomEnergyKcal: [Float]?
    }

    static func topology(atoms: [Atom], bonds: [Bond]) -> [DrusML1Topology]? {
        guard (1...128).contains(atoms.count) else { return nil }
        var adjacent = [[Int]](repeating: [], count: atoms.count)
        var graph = atoms.map { atom in
            var entry = DrusML1Topology()
            entry.element = UInt32(atom.element.rawValue)
            return entry
        }
        for bond in bonds {
            let a = bond.atomIndex1, b = bond.atomIndex2
            guard atoms.indices.contains(a), atoms.indices.contains(b), a != b,
                  !adjacent[a].contains(b) else { return nil }
            for (i, j) in [(a, b), (b, a)] {
                adjacent[i].append(j)
                graph[i].neighbors[j / 32] |= 1 << (j % 32)
                graph[i].degree += 1
                if bond.order != .single { graph[i].unsaturated = 1 }
                if bond.order == .aromatic { graph[i].aromatic = 1 }
            }
        }
        // Three simultaneous expansions include every path up to length three.
        var excluded = atoms.indices.map { i in
            var mask = SIMD4<UInt32>.zero
            mask[i / 32] = 1 << (i % 32)
            return mask
        }
        for _ in 0..<3 {
            excluded = atoms.indices.map { i in
                adjacent[i].reduce(excluded[i]) { $0 | excluded[$1] }
            }
        }
        for i in atoms.indices { graph[i].excluded = excluded[i] }
        return graph
    }

    /// Fused single-command-buffer feature extraction + MLP prediction (no intermediate
    /// CPU readback or second GPU round-trip; `values` and `atoms` stay in `.storageModePrivate`).
    func predictDirect(poses: [DockingResult], ligand: PreparedDockingLigand, protein: MTLBuffer, proteinCount: Int,
                       center: SIMD3<Float>, forceField: OpenMMPocketRefiner.Inputs, queue: MTLCommandQueue) async -> [Prediction]? {
        let atoms = ligand.heavyAtoms
        let n = atoms.count
        guard let weights, (1...1024).contains(poses.count),
              let graph = Self.topology(atoms: atoms, bonds: ligand.heavyBonds),
              ligand.gpuAtoms.count == n, protein.storageMode == .shared,
              proteinCount > 0, proteinCount <= protein.length / MemoryLayout<GridProteinAtom>.stride,
              proteinCount <= Int(UInt32.max) / 64
        else { return nil }
        let typed = ligand.gpuAtoms
        guard atoms.indices.allSatisfy({ typed[$0].charge.isFinite && typed[$0].vdwRadius.isFinite
            && typed[$0].vdwRadius == atoms[$0].element.vdwRadius }) else { return nil }
        let count = poses.count * n
        var xyz = [SIMD3<Float>]()
        xyz.reserveCapacity(count)
        var extent2: Float = 0
        for pose in poses {
            guard pose.transformedAtomPositions.count == n else { return nil }
            for position in pose.transformedAtomPositions {
                let p = position - center
                let d2 = simd_length_squared(p)
                guard d2.isFinite else { return nil }
                xyz.append(p)
                extent2 = max(extent2, d2)
            }
        }
        let reach = sqrt(extent2) + 13
        var pocket = [GridProteinAtom]()
        let full = protein.contents().assumingMemoryBound(to: GridProteinAtom.self)
        for i in 0..<proteinCount {
            var atom = full[i]
            atom.position -= center
            let d2 = simd_length_squared(atom.position)
            guard d2.isFinite, atom.charge.isFinite, atom.vdwRadius.isFinite else { return nil }
            if d2 <= reach * reach { pocket.append(atom) }
        }
        guard (1...16384).contains(pocket.count) else { return nil }
        let proteinAtoms = forceField.receptor.atoms
        guard proteinAtoms.count == proteinCount, let sites = forceField.sites.first,
              forceField.sites.count == poses.count, forceField.sites.allSatisfy({ $0.count == n }),
              proteinAtoms.allSatisfy({ $0.charge.isFinite && $0.sigmaNm.isFinite && $0.sigmaNm > 0
                  && $0.epsilonKJ.isFinite && $0.epsilonKJ >= 0 })
        else { return nil }
        for (i, row) in forceField.sites.enumerated() {
            for (j, site) in row.enumerated() {
                let position = poses[i].transformedAtomPositions[j]
                guard site.charge.isFinite, site.sigmaNm.isFinite, site.sigmaNm > 0,
                      site.epsilonKJ.isFinite, site.epsilonKJ >= 0,
                      site.charge == sites[j].charge, site.sigmaNm == sites[j].sigmaNm,
                      site.epsilonKJ == sites[j].epsilonKJ,
                      site.x == position.x / 10, site.y == position.y / 10, site.z == position.z / 10
                else { return nil }
            }
        }
        let xyzq = proteinAtoms.map { SIMD4(SIMD3($0.x, $0.y, $0.z) - center, $0.charge) }
        let nonbonded = proteinAtoms.map {
            SIMD4(10 * $0.sigmaNm, sqrt($0.epsilonKJ), $0.isPocket ? 1 : 0,
                  $0.isPocket ? OpenMMPocketRefiner.pocketK : OpenMMPocketRefiner.backboneK)
        }
        let types = sites.map { SIMD4(10 * $0.sigmaNm, sqrt($0.epsilonKJ), $0.charge, 0) }
        let batchSize = min(64, poses.count)
        var rigidCounts = SIMD2(UInt32(n), UInt32(proteinCount))
        var nProtein = UInt32(pocket.count)
        var counts = SIMD2(UInt32(n), nProtein)
        var atomCountU32 = UInt32(n)
        guard let receptorBuffer = uploadBuffer(key: "receptor", data: pocket),
              let ligandBuffer = uploadBuffer(key: "ligand", data: typed),
              let positions = uploadBuffer(key: "positions", data: xyz),
              let topology = uploadBuffer(key: "topology", data: graph),
              let references = uploadBuffer(key: "references", data: xyzq),
              let parameters = uploadBuffer(key: "parameters", data: nonbonded),
              let reaction = reusableBuffer(key: "reaction", minBytes: batchSize * proteinCount * 16, options: .storageModePrivate),
              let geometry = reusableBuffer(key: "geometry", minBytes: pocket.count * 16, options: .storageModePrivate),
              let values = reusableBuffer(key: "values", minBytes: count * Int(DRUS_ML1_FEATURES) * 4, options: .storageModePrivate),
              let atomPreds = reusableBuffer(key: "atomPreds", minBytes: count * 8, options: .storageModePrivate),
              let output = reusableBuffer(key: "output", minBytes: poses.count * 8, options: .storageModeShared),
              let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
        else { return nil }

        command.label = "DrusML1 fused features + prediction"
        let group = MTLSize(width: 32, height: 1, depth: 1)
        encoder.setComputePipelineState(receptor)
        encoder.setBuffer(receptorBuffer, offset: 0, index: 0)
        encoder.setBytes(&nProtein, length: MemoryLayout<UInt32>.stride, index: 1)
        encoder.setBuffer(geometry, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: pocket.count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.setComputePipelineState(contacts)
        encoder.setBuffer(receptorBuffer, offset: 0, index: 0)
        encoder.setBuffer(geometry, offset: 0, index: 1)
        encoder.setBuffer(ligandBuffer, offset: 0, index: 2)
        encoder.setBuffer(topology, offset: 0, index: 3)
        encoder.setBuffer(positions, offset: 0, index: 4)
        encoder.setBytes(&counts, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 5)
        encoder.setBuffer(values, offset: 0, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.setBuffer(references, offset: 0, index: 0)
        encoder.setBuffer(parameters, offset: 0, index: 1)
        encoder.setBytes(types, length: n * 16, index: 2)
        encoder.setBytes(&rigidCounts, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 4)
        for start in stride(from: 0, to: poses.count, by: batchSize) {
            let rows = min(batchSize, poses.count - start)
            encoder.setBuffer(positions, offset: start * n * 16, index: 3)
            encoder.setComputePipelineState(response)
            encoder.setBuffer(reaction, offset: 0, index: 5)
            encoder.dispatchThreads(MTLSize(width: proteinCount, height: rows, depth: 1), threadsPerThreadgroup: group)
            encoder.setComputePipelineState(rigid)
            encoder.setBuffer(values, offset: start * n * Int(DRUS_ML1_FEATURES) * 4, index: 5)
            encoder.setBuffer(reaction, offset: 0, index: 6)
            encoder.dispatchThreadgroups(MTLSize(width: n * rows, height: 1, depth: 1), threadsPerThreadgroup: group)
        }
        encoder.setComputePipelineState(predictAtoms)
        encoder.setBuffer(values, offset: 0, index: 0)
        encoder.setBuffer(weights, offset: 0, index: 1)
        encoder.setBuffer(atomPreds, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.setComputePipelineState(predictPoses)
        encoder.setBuffer(atomPreds, offset: 0, index: 0)
        encoder.setBytes(&atomCountU32, length: MemoryLayout<UInt32>.stride, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: poses.count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.endEncoding()
        command.commit()
        await command.completed()
        guard command.status == .completed else { return nil }
        let raw = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD2<Float>.self), count: poses.count)
        guard raw.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) else { return nil }
        return raw.map { Prediction(energyKcal: $0.x, poseLogit: $0.y) }
    }

    func features(poses: [DockingResult], ligand: PreparedDockingLigand, protein: MTLBuffer, proteinCount: Int,
                  center: SIMD3<Float>, forceField: OpenMMPocketRefiner.Inputs, queue: MTLCommandQueue) async -> Features? {
        let atoms = ligand.heavyAtoms
        let n = atoms.count
        guard (1...1024).contains(poses.count), let graph = Self.topology(atoms: atoms, bonds: ligand.heavyBonds),
              ligand.gpuAtoms.count == n, protein.storageMode == .shared,
              proteinCount > 0, proteinCount <= protein.length / MemoryLayout<GridProteinAtom>.stride,
              proteinCount <= Int(UInt32.max) / 64
        else { return nil }
        let typed = ligand.gpuAtoms
        guard atoms.indices.allSatisfy({ typed[$0].charge.isFinite && typed[$0].vdwRadius.isFinite
            && typed[$0].vdwRadius == atoms[$0].element.vdwRadius }) else { return nil }
        let count = poses.count * n
        var xyz = [SIMD3<Float>]()
        xyz.reserveCapacity(count)
        var extent2: Float = 0
        for pose in poses {
            guard pose.transformedAtomPositions.count == n else { return nil }
            for position in pose.transformedAtomPositions {
                let p = position - center
                let d2 = simd_length_squared(p)
                guard d2.isFinite else { return nil }
                xyz.append(p)
                extent2 = max(extent2, d2)
            }
        }

        // Retain every atom within the 8 Å interaction cutoff plus its
        // complete 5 Å neighborhood for the density and direction kernel.
        let reach = sqrt(extent2) + 13
        var pocket = [GridProteinAtom]()
        let full = protein.contents().assumingMemoryBound(to: GridProteinAtom.self)
        for i in 0..<proteinCount {
            var atom = full[i]
            atom.position -= center
            let d2 = simd_length_squared(atom.position)
            guard d2.isFinite, atom.charge.isFinite, atom.vdwRadius.isFinite else { return nil }
            if d2 <= reach * reach { pocket.append(atom) }
        }
        guard (1...16384).contains(pocket.count) else { return nil }
        let proteinAtoms = forceField.receptor.atoms
        guard proteinAtoms.count == proteinCount, let sites = forceField.sites.first,
              forceField.sites.count == poses.count, forceField.sites.allSatisfy({ $0.count == n }),
              proteinAtoms.allSatisfy({ $0.charge.isFinite && $0.sigmaNm.isFinite && $0.sigmaNm > 0
                  && $0.epsilonKJ.isFinite && $0.epsilonKJ >= 0 })
        else { return nil }
        // The kernels share the ligand parameters between poses. Reject a
        // mixed batch or sites built from a different set of coordinates.
        for (i, row) in forceField.sites.enumerated() {
            for (j, site) in row.enumerated() {
                let position = poses[i].transformedAtomPositions[j]
                guard site.charge.isFinite, site.sigmaNm.isFinite, site.sigmaNm > 0,
                      site.epsilonKJ.isFinite, site.epsilonKJ >= 0,
                      site.charge == sites[j].charge, site.sigmaNm == sites[j].sigmaNm,
                      site.epsilonKJ == sites[j].epsilonKJ,
                      site.x == position.x / 10, site.y == position.y / 10, site.z == position.z / 10
                else { return nil }
            }
        }
        let xyzq = proteinAtoms.map { SIMD4(SIMD3($0.x, $0.y, $0.z) - center, $0.charge) }
        let nonbonded = proteinAtoms.map {
            SIMD4(10 * $0.sigmaNm, sqrt($0.epsilonKJ), $0.isPocket ? 1 : 0,
                  $0.isPocket ? OpenMMPocketRefiner.pocketK : OpenMMPocketRefiner.backboneK)
        }
        let types = sites.map { SIMD4(10 * $0.sigmaNm, sqrt($0.epsilonKJ), $0.charge, 0) }
        let batchSize = min(64, poses.count)
        var rigidCounts = SIMD2(UInt32(n), UInt32(proteinCount))
        var nProtein = UInt32(pocket.count)
        var counts = SIMD2(UInt32(n), nProtein)
        guard let receptorBuffer = device.makeBuffer(bytes: pocket, length: pocket.count * MemoryLayout<GridProteinAtom>.stride),
              let ligandBuffer = device.makeBuffer(bytes: typed, length: n * MemoryLayout<DockLigandAtom>.stride),
              let positions = device.makeBuffer(bytes: xyz, length: count * MemoryLayout<SIMD3<Float>>.stride),
              let topology = device.makeBuffer(bytes: graph, length: n * MemoryLayout<DrusML1Topology>.stride),
              let references = device.makeBuffer(bytes: xyzq, length: proteinCount * 16),
              let parameters = device.makeBuffer(bytes: nonbonded, length: proteinCount * 16),
              let reaction = device.makeBuffer(length: batchSize * proteinCount * 16, options: .storageModePrivate),
              let geometry = device.makeBuffer(length: pocket.count * 16, options: .storageModePrivate),
              let values = device.makeBuffer(length: count * Int(DRUS_ML1_FEATURES) * 4, options: .storageModeShared),
              let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
        else { return nil }

        command.label = "DrusML1 prepared contacts"
        let group = MTLSize(width: 32, height: 1, depth: 1)
        encoder.setComputePipelineState(receptor)
        encoder.setBuffer(receptorBuffer, offset: 0, index: 0)
        encoder.setBytes(&nProtein, length: MemoryLayout<UInt32>.stride, index: 1)
        encoder.setBuffer(geometry, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: pocket.count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.setComputePipelineState(contacts)
        encoder.setBuffer(receptorBuffer, offset: 0, index: 0)
        encoder.setBuffer(geometry, offset: 0, index: 1)
        encoder.setBuffer(ligandBuffer, offset: 0, index: 2)
        encoder.setBuffer(topology, offset: 0, index: 3)
        encoder.setBuffer(positions, offset: 0, index: 4)
        encoder.setBytes(&counts, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 5)
        encoder.setBuffer(values, offset: 0, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.setBuffer(references, offset: 0, index: 0)
        encoder.setBuffer(parameters, offset: 0, index: 1)
        encoder.setBytes(types, length: n * 16, index: 2)
        encoder.setBytes(&rigidCounts, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 4)
        // Reuse a bounded scratch buffer even for large CLI exports.
        for start in stride(from: 0, to: poses.count, by: batchSize) {
            let rows = min(batchSize, poses.count - start)
            encoder.setBuffer(positions, offset: start * n * 16, index: 3)
            encoder.setComputePipelineState(response)
            encoder.setBuffer(reaction, offset: 0, index: 5)
            encoder.dispatchThreads(MTLSize(width: proteinCount, height: rows, depth: 1), threadsPerThreadgroup: group)
            encoder.setComputePipelineState(rigid)
            encoder.setBuffer(values, offset: start * n * Int(DRUS_ML1_FEATURES) * 4, index: 5)
            encoder.setBuffer(reaction, offset: 0, index: 6)
            encoder.dispatchThreadgroups(MTLSize(width: n * rows, height: 1, depth: 1), threadsPerThreadgroup: group)
        }
        encoder.endEncoding()
        command.commit()
        await command.completed()
        guard command.status == .completed else { return nil }
        let raw = UnsafeBufferPointer(start: values.contents().assumingMemoryBound(to: Float.self), count: values.length / 4)
        guard raw.allSatisfy(\.isFinite) else { return nil }
        return Features(values: values, poseCount: poses.count, atomCount: n)
    }

    func relaxedLabels(_ results: [OpenMMPocketRefiner.RefinementResult],
                       inputs: OpenMMPocketRefiner.Inputs, queue: MTLCommandQueue) async -> [Float]? {
        let receptor = inputs.receptor.atoms
        guard (1...1024).contains(results.count), results.count == inputs.sites.count,
              let sites = inputs.sites.first, (1...128).contains(sites.count),
              !receptor.isEmpty, inputs.sites.allSatisfy({ $0.count == sites.count }),
              results.allSatisfy({ $0.refinedHeavyAtomPositions.count == receptor.count })
        else { return nil }
        let xyz = results.flatMap(\.refinedHeavyAtomPositions)
        let parameters = receptor.map { SIMD3($0.charge, $0.sigmaNm, sqrt($0.epsilonKJ)) }
        let positions = inputs.sites.flatMap { $0.map { SIMD3($0.x, $0.y, $0.z) } }
        let types = sites.map { SIMD3($0.charge, $0.sigmaNm, sqrt($0.epsilonKJ)) }
        var counts = SIMD2(UInt32(sites.count), UInt32(receptor.count))
        let stride = MemoryLayout<SIMD3<Float>>.stride
        guard let relaxed = device.makeBuffer(bytes: xyz, length: xyz.count * stride),
              let protein = device.makeBuffer(bytes: parameters, length: parameters.count * stride),
              let ligand = device.makeBuffer(bytes: positions, length: positions.count * stride),
              let output = device.makeBuffer(length: positions.count * 4, options: .storageModeShared),
              let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
        else { return nil }
        command.label = "DrusML1 training reference"
        encoder.setComputePipelineState(labels)
        encoder.setBuffer(relaxed, offset: 0, index: 0)
        encoder.setBuffer(protein, offset: 0, index: 1)
        encoder.setBuffer(ligand, offset: 0, index: 2)
        encoder.setBytes(types, length: types.count * stride, index: 3)
        encoder.setBytes(&counts, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 4)
        encoder.setBuffer(output, offset: 0, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: positions.count, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        await command.completed()
        guard command.status == .completed else { return nil }
        let values = Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self),
                                               count: positions.count))
        for (i, result) in results.enumerated() {
            let row = values[(i * sites.count)..<((i + 1) * sites.count)]
            let sum = row.reduce(0.0) { $0 + Double($1) }
            let total = Double(result.interactionEnergyKcal)
            guard sum.isFinite, total.isFinite, abs(sum - total) <= 0.02 + 1e-4 * abs(total) else {
                ActivityLog.shared.error("DrusML1 pose \(i + 1) atomic sum \(sum) disagrees with \(result.backend.rawValue) energy \(total) kcal/mol", category: .dock)
                return nil
            }
        }
        return values
    }
}

extension DockingEngine {
    func drusML1Features(poses: [DockingResult], ligand: Molecule, pocket: BindingPocket)
        async -> (DrusML1.Features, OpenMMPocketRefiner.Inputs)? {
        guard let drusML1, let proteinAtomBuffer, let proteinStructure,
              gridParamsBuffer != nil, pocket.center == gridParams.searchCenter,
              max(pocket.size, SIMD3<Float>(repeating: 1)) == gridParams.searchHalfExtent,
              flexEngine?.isEnabled != true,
              proteinAtoms.count == Int(gridParams.numProteinAtoms) else { return nil }
        // A conformer, batch or debug run may have reused the engine's ligand
        // buffer. Type the pose template through the same path as runDocking.
        let prepared = prepareLigandGeometry(ligand)
        let inputs = OpenMMPocketRefiner.shared.inputs(protein: proteinStructure, ligand: ligand,
                                                      pocket: pocket, poses: poses)
        guard let tensor = await drusML1.features(
            poses: poses, ligand: prepared, protein: proteinAtomBuffer,
            proteinCount: proteinAtoms.count, center: gridParams.searchCenter, forceField: inputs,
            queue: commandQueue
        ) else { return nil }
        return (tensor, inputs)
    }
}

extension DrusML1 {
    /// Rank within this ligand by geometric pose quality (`poseLogit`). Only the energy
    /// head is in kcal/mol. Keep geometries, identifiers and validation reports, and rebuild
    /// the cluster numbering so the new leader of each cluster is its first member.
    static func ranked(_ poses: [DockingResult], predictions: [Prediction]) -> [DockingResult]? {
        guard poses.count == predictions.count,
              predictions.allSatisfy({ $0.energyKcal.isFinite && $0.poseLogit.isFinite }),
              let bestLogit = predictions.map(\.poseLogit).max() else { return nil }
        var results = poses
        for i in results.indices {
            results[i].energy = predictions[i].energyKcal
            let delta = bestLogit - predictions[i].poseLogit
            guard delta.isFinite else { return nil }
            results[i].siteRankDelta = delta
            results[i].stericEnergy = 0
            results[i].hydrophobicEnergy = 0
            results[i].hbondEnergy = 0
            results[i].torsionPenalty = 0
            results[i].drusinaCorrection = 0
            results[i].constraintPenalty = 0
        }
        results.sort {
            if let a = $0.siteRankDelta, let b = $1.siteRankDelta, a != b { return a < b }
            return $0.energy < $1.energy
        }
        var ids: [Int: Int] = [:]
        var counts: [Int: Int] = [:]
        for i in results.indices {
            let cluster = results[i].clusterID
            let id = ids[cluster] ?? ids.count
            ids[cluster] = id
            results[i].clusterID = id
            results[i].clusterRank = counts[id, default: 0]
            counts[id, default: 0] += 1
        }
        return results
    }
}

extension DockingEngine {
    func rescoreDrusML1(_ poses: [DockingResult], ligand: Molecule, pocket: BindingPocket) async -> [DockingResult]? {
        guard let drusML1, drusML1.canPredict,
              let proteinAtomBuffer, let proteinStructure,
              gridParamsBuffer != nil, pocket.center == gridParams.searchCenter,
              max(pocket.size, SIMD3<Float>(repeating: 1)) == gridParams.searchHalfExtent,
              flexEngine?.isEnabled != true,
              proteinAtoms.count == Int(gridParams.numProteinAtoms) else { return nil }
        let prepared = prepareLigandGeometry(ligand)
        let inputs = OpenMMPocketRefiner.shared.inputs(protein: proteinStructure, ligand: ligand,
                                                      pocket: pocket, poses: poses)
        guard let predictions = await drusML1.predictDirect(
            poses: poses, ligand: prepared, protein: proteinAtomBuffer,
            proteinCount: proteinAtoms.count, center: gridParams.searchCenter,
            forceField: inputs, queue: commandQueue
        ), !Task.isCancelled else { return nil }
        return DrusML1.ranked(poses, predictions: predictions)
    }

    /// The training exporter takes the first 64 site-ranked candidates. Apply
    /// the identical selection once, after pooling any ring conformations.
    func finishSiteRanking(_ candidates: [DockingResult], ligand: Molecule, pocket: BindingPocket,
                           automorphisms: [[Int]], method: ScoringMethod) async -> [DockingResult] {
        let ranked = await rankVinaSite(candidates, ligand: ligand, pocket: pocket, automorphisms: automorphisms)
        guard method == .drusML1 else { return ranked }
        guard ranked.first?.siteRankDelta != nil,
              let scored = await rescoreDrusML1(Array(ranked.prefix(64)), ligand: ligand, pocket: pocket) else {
            ActivityLog.shared.error("DrusML1 could not score these poses. Check the weights and rigid docking inputs.", category: .dock)
            return []
        }
        ActivityLog.shared.info("DrusML1 scored \(scored.count) poses on Metal in kcal/mol", category: .dock)
        return scored
    }
}
