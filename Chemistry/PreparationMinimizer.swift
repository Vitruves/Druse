// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// PreparationMinimizer.swift — Post-preparation energy minimization
//
// Runs L-BFGS minimization with GPU-accelerated energy/gradient evaluation
// after sidechain packing and before hydrogen addition. Uses region-based
// restraints: backbone atoms are strongly restrained, existing sidechains
// moderately, and reconstructed/repacked atoms are free.
//
// Pairwise VDW + positional restraints run on the GPU
// (PreparationMinimizeCompute.metal); harmonic bond terms are added on the CPU.
// Bonded pairs are excluded from the VDW term (1-2, 1-3 skipped; 1-4 scaled) via a
// host-built exclusion list, so covalent geometry is not distorted by LJ.
// ============================================================================

import Foundation
import Metal
import simd

final class PreparationMinimizer: @unchecked Sendable {

    let device: MTLDevice
    let queue: MTLCommandQueue

    private let vdwRestraintPipeline: MTLComputePipelineState
    private let scratchLock = NSLock()
    private var atomScratchBuf: MTLBuffer?
    private var refScratchBuf: MTLBuffer?
    private var energyScratchBuf: MTLBuffer?
    private var gradScratchBuf: MTLBuffer?
    private var exclOffsetScratchBuf: MTLBuffer?
    private var exclPartnerScratchBuf: MTLBuffer?
    private var exclScaleScratchBuf: MTLBuffer?

    /// Must match PREP_TILE_SIZE in PreparationMinimizeCompute.metal.
    private static let tileSize = 128

    // MARK: - Types

    enum AtomRegion: UInt32, Sendable {
        case backbone           = 0   // strong restraint
        case existingSidechain  = 1   // medium restraint
        case reconstructed      = 2   // free
        case hydrogen           = 3   // free
    }

    struct MinimizationInput {
        let atoms: [Atom]
        let bonds: [Bond]
        let atomRegions: [AtomRegion]
    }

    struct MinimizationOutput {
        let positions: [SIMD3<Float>]
        let finalEnergy: Float
        let iterations: Int
        let converged: Bool
    }

    // MARK: - Cached GPU State

    private struct GPUContext {
        let queue: MTLCommandQueue
        let vdwRestraintPipeline: MTLComputePipelineState
    }

    private static let gpuCacheLock = NSLock()
    private nonisolated(unsafe) static var gpuContextCache: [UInt64: GPUContext] = [:]

    private static func cachedGPUContext(for device: MTLDevice) -> GPUContext? {
        let key = device.registryID
        gpuCacheLock.lock()
        defer { gpuCacheLock.unlock() }
        if let cached = gpuContextCache[key] { return cached }
        guard let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let vdwFunction = library.makeFunction(name: "prep_vdw_restraint"),
              let vdwPipeline = try? device.makeComputePipelineState(function: vdwFunction)
        else { return nil }
        let ctx = GPUContext(queue: queue, vdwRestraintPipeline: vdwPipeline)
        gpuContextCache[key] = ctx
        return ctx
    }

    // MARK: - Init

    init?(device: MTLDevice) {
        guard let ctx = Self.cachedGPUContext(for: device) else { return nil }
        self.device = device
        self.queue = ctx.queue
        self.vdwRestraintPipeline = ctx.vdwRestraintPipeline
    }

    // MARK: - Buffer Helpers

    private func ensureScratch(_ slot: inout MTLBuffer?, minBytes: Int) -> MTLBuffer? {
        let needed = max(minBytes, 64)
        if let existing = slot, existing.length >= needed {
            return existing
        }
        let allocBytes = max(needed, (slot?.length ?? 0) * 2)
        guard let buf = device.makeBuffer(length: allocBytes, options: .storageModeShared) else {
            return nil
        }
        slot = buf
        return buf
    }

    private func ensureAndCopy<T>(_ slot: inout MTLBuffer?, data: [T]) -> MTLBuffer? {
        let bytes = max(data.count, 1) * MemoryLayout<T>.stride
        guard let buf = ensureScratch(&slot, minBytes: bytes) else { return nil }
        if !data.isEmpty {
            _ = data.withUnsafeBytes { raw in
                memcpy(buf.contents(), raw.baseAddress!, data.count * MemoryLayout<T>.stride)
            }
        }
        return buf
    }

    // MARK: - Minimize

    func minimize(
        input: MinimizationInput,
        maxIterations: Int = 200,
        gradientTolerance: Float = 0.5,
        restraintK_backbone: Float = 500.0,
        restraintK_existing: Float = 50.0,
        restraintK_reconstructed: Float = 0.0,
        stericCutoff: Float = 8.0
    ) -> MinimizationOutput {

        let atomCount = input.atoms.count
        guard atomCount > 0 else {
            return MinimizationOutput(positions: [], finalEnergy: 0, iterations: 0, converged: true)
        }

        // Flatten positions to [Float] array (3N)
        let n = atomCount * 3
        var x = [Float](repeating: 0, count: n)
        for i in 0..<atomCount {
            x[i * 3] = input.atoms[i].position.x
            x[i * 3 + 1] = input.atoms[i].position.y
            x[i * 3 + 2] = input.atoms[i].position.z
        }

        // Build SoA bond arrays once for 4-wide NEON harmonic evaluation every L-BFGS step
        var bondA1: [Int32] = [], bondA2: [Int32] = []
        var bondLen: [Float] = [], bondK: [Float] = []
        bondA1.reserveCapacity(input.bonds.count); bondA2.reserveCapacity(input.bonds.count)
        bondLen.reserveCapacity(input.bonds.count); bondK.reserveCapacity(input.bonds.count)
        for bond in input.bonds {
            let i1 = bond.atomIndex1, i2 = bond.atomIndex2
            guard i1 < atomCount, i2 < atomCount else { continue }
            let dist = simd_distance(input.atoms[i1].position, input.atoms[i2].position)
            bondA1.append(Int32(i1)); bondA2.append(Int32(i2))
            bondLen.append(max(dist, 0.5)); bondK.append(300.0)
        }

        // Reference atoms carry the restraint anchors plus the per-atom LJ parameters
        // (sigma, element epsilon) and region; they are constant for the run.
        // The kernel mixes sigma_ij = (sigma_i + sigma_j) / 2, so sigma_i must be the
        // like-pair value: the LJ minimum of a like pair is at the contact distance
        // 2 * R_vdW, hence sigma_i = 2 * R_vdW * 2^(-1/6). This puts the LJ minimum
        // of any pair at R_i + R_j (Bondi contact), not at their mean radius.
        let refAtoms: [PrepMinAtom] = input.atoms.indices.map { i in
            let atom = input.atoms[i]
            let region = i < input.atomRegions.count ? input.atomRegions[i] : .existingSidechain
            return PrepMinAtom(
                position: atom.position,
                sigma: 2 * atom.element.vdwRadius * 0.8908987,  // 2^(-1/6) * r_min
                epsilon: elementEpsilon(atom.element),
                region: region.rawValue,
                _pad0: 0
            )
        }

        let params = PrepMinParams(
            atomCount: UInt32(atomCount),
            restraintK_backbone: restraintK_backbone,
            restraintK_existing: restraintK_existing,
            restraintK_reconstructed: restraintK_reconstructed,
            stericCutoff: stericCutoff,
            computeGrad: 1,
            _pad0: 0,
            _pad1: 0
        )

        let exclusions = Self.buildExclusions(atomCount: atomCount, bonds: input.bonds)

        // Reuse persistent grow-only scratch buffers; parameters are passed inline via setBytes.
        scratchLock.lock()
        defer { scratchLock.unlock() }

        guard let atomBuf = ensureAndCopy(&atomScratchBuf, data: refAtoms),
              let refBuf = ensureAndCopy(&refScratchBuf, data: refAtoms),
              let energyBuf = ensureScratch(&energyScratchBuf, minBytes: atomCount * MemoryLayout<Float>.stride),
              let gradBuf = ensureScratch(&gradScratchBuf, minBytes: atomCount * MemoryLayout<SIMD3<Float>>.stride),
              let exclOffsetBuf = ensureAndCopy(&exclOffsetScratchBuf, data: exclusions.offsets),
              let exclPartnerBuf = ensureAndCopy(&exclPartnerScratchBuf, data: exclusions.partners.isEmpty ? [UInt32(0)] : exclusions.partners),
              let exclScaleBuf = ensureAndCopy(&exclScaleScratchBuf, data: exclusions.scales.isEmpty ? [Float(0)] : exclusions.scales)
        else {
            return MinimizationOutput(positions: input.atoms.map(\.position), finalEnergy: 0,
                                      iterations: 0, converged: false)
        }
        let buffers = EvaluationBuffers(atoms: atomBuf, reference: refBuf,
                                        energies: energyBuf, gradients: gradBuf,
                                        exclusionOffsets: exclOffsetBuf,
                                        exclusionPartners: exclPartnerBuf,
                                        exclusionScales: exclScaleBuf)

        // L-BFGS minimization
        let result = LBFGSOptimizer.minimize(
            params: LBFGSOptimizer.Parameters(
                m: 8,
                maxIterations: maxIterations,
                epsilon: gradientTolerance,
                ftol: 1e-4,
                wolfe: 0.9,
                maxLineSearch: 20
            ),
            n: n,
            x0: &x,
            evaluate: { [self] (positions: inout [Float], gradient: inout [Float]) -> Float in
                evaluateEnergyAndGradient(
                    positions: positions,
                    gradient: &gradient,
                    atomCount: atomCount,
                    bondA1: bondA1,
                    bondA2: bondA2,
                    bondLen: bondLen,
                    bondK: bondK,
                    params: params,
                    buffers: buffers
                )
            }
        )

        // Convert back to SIMD3<Float>
        var finalPositions = [SIMD3<Float>](repeating: .zero, count: atomCount)
        for i in 0..<atomCount {
            finalPositions[i] = SIMD3<Float>(x[i*3], x[i*3+1], x[i*3+2])
        }

        return MinimizationOutput(
            positions: finalPositions,
            finalEnergy: result.energy,
            iterations: result.iterations,
            converged: result.converged
        )
    }

    // MARK: - Bonded Exclusions

    /// LJ scale for 1-4 pairs. AMBER force fields divide 1-4 van der Waals by
    /// SCNB = 2.0 (Cornell et al., J. Am. Chem. Soc. 1995, 117, 5179).
    private static let oneFourVDWScale: Float = 0.5

    /// CSR exclusion list: for atom i, partners[offsets[i] ..< offsets[i+1]] in
    /// ascending order, with scale 0 for 1-2/1-3 pairs and `oneFourVDWScale` for 1-4.
    private static func buildExclusions(
        atomCount: Int,
        bonds: [Bond]
    ) -> (offsets: [UInt32], partners: [UInt32], scales: [Float]) {
        var neighbors = [[Int]](repeating: [], count: atomCount)
        for bond in bonds where bond.atomIndex1 < atomCount && bond.atomIndex2 < atomCount
            && bond.atomIndex1 != bond.atomIndex2 {
            neighbors[bond.atomIndex1].append(bond.atomIndex2)
            neighbors[bond.atomIndex2].append(bond.atomIndex1)
        }

        var offsets = [UInt32](repeating: 0, count: atomCount + 1)
        var partners: [UInt32] = []
        var scales: [Float] = []

        for i in 0..<atomCount {
            var pairScale: [Int: Float] = [:]
            for j in neighbors[i] {
                pairScale[j] = 0                                   // 1-2
                for k in neighbors[j] where k != i {
                    pairScale[k] = 0                               // 1-3
                }
            }
            for j in neighbors[i] {
                for k in neighbors[j] where k != i {
                    for l in neighbors[k] where l != i && l != j && pairScale[l] == nil {
                        pairScale[l] = oneFourVDWScale             // 1-4
                    }
                }
            }
            for partner in pairScale.keys.sorted() {
                partners.append(UInt32(partner))
                scales.append(pairScale[partner]!)
            }
            offsets[i + 1] = UInt32(partners.count)
        }

        return (offsets, partners, scales)
    }

    // MARK: - Energy + Gradient Evaluation

    private struct EvaluationBuffers {
        let atoms: MTLBuffer
        let reference: MTLBuffer
        let energies: MTLBuffer
        let gradients: MTLBuffer
        let exclusionOffsets: MTLBuffer
        let exclusionPartners: MTLBuffer
        let exclusionScales: MTLBuffer
    }

    private func evaluateEnergyAndGradient(
        positions: [Float],
        gradient: inout [Float],
        atomCount: Int,
        bondA1: [Int32],
        bondA2: [Int32],
        bondLen: [Float],
        bondK: [Float],
        params: PrepMinParams,
        buffers: EvaluationBuffers
    ) -> Float {
        // Update current positions in place (sigma/epsilon/region stay as initialized)
        let atomPtr = buffers.atoms.contents().bindMemory(to: PrepMinAtom.self, capacity: atomCount)
        for i in 0..<atomCount {
            atomPtr[i].position = SIMD3<Float>(positions[i*3], positions[i*3+1], positions[i*3+2])
        }

        guard let cmdBuf = queue.makeCommandBuffer(),
              let encoder = cmdBuf.makeComputeCommandEncoder()
        else {
            return Float.greatestFiniteMagnitude
        }

        // VDW + Restraint kernel (128-atom tiled threadgroups)
        var localParams = params
        encoder.setComputePipelineState(vdwRestraintPipeline)
        encoder.setBuffer(buffers.atoms, offset: 0, index: 0)
        encoder.setBuffer(buffers.reference, offset: 0, index: 1)
        encoder.setBytes(&localParams, length: MemoryLayout<PrepMinParams>.stride, index: 2)
        encoder.setBuffer(buffers.energies, offset: 0, index: 3)
        encoder.setBuffer(buffers.gradients, offset: 0, index: 4)
        encoder.setBuffer(buffers.exclusionOffsets, offset: 0, index: 5)
        encoder.setBuffer(buffers.exclusionPartners, offset: 0, index: 6)
        encoder.setBuffer(buffers.exclusionScales, offset: 0, index: 7)
        let numGroups = (atomCount + Self.tileSize - 1) / Self.tileSize
        encoder.dispatchThreadgroups(
            MTLSize(width: numGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.tileSize, height: 1, depth: 1)
        )
        encoder.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else {
            return Float.greatestFiniteMagnitude
        }

        // Read back results
        var totalEnergy: Float = 0
        let energyPtr = buffers.energies.contents().bindMemory(to: Float.self, capacity: atomCount)
        for i in 0..<atomCount {
            totalEnergy += energyPtr[i]
        }

        let gradPtr = buffers.gradients.contents().bindMemory(to: SIMD3<Float>.self, capacity: atomCount)
        for i in 0..<atomCount {
            let g = gradPtr[i]
            gradient[i*3]     = g.x
            gradient[i*3 + 1] = g.y
            gradient[i*3 + 2] = g.z
        }

        // Add bond energy & gradient (4-wide ARM64 NEON)
        if !bondA1.isEmpty {
            totalEnergy += druse_neon_harmonic_bonds(
                positions, bondA1, bondA2, bondLen, bondK, bondA1.count, &gradient
            )
        }

        return totalEnergy
    }

    // MARK: - Element VDW Epsilon

    private func elementEpsilon(_ element: Element) -> Float {
        switch element {
        case .C:  return 0.086
        case .N:  return 0.17
        case .O:  return 0.21
        case .S:  return 0.25
        case .H:  return 0.015
        case .F:  return 0.061
        case .Cl: return 0.265
        case .Br: return 0.32
        case .P:  return 0.20
        default:  return 0.10
        }
    }
}

// MARK: - Metal-compatible structs (matching ShaderTypes.h layout)

private struct LoopRefineBond {
    var atom1: UInt32
    var atom2: UInt32
    var length: Float
    var k: Float
}

/// Must match PrepMinAtom in ShaderTypes.h exactly (32 bytes).
struct PrepMinAtom {
    var position: SIMD3<Float>
    var sigma: Float
    var epsilon: Float
    var region: UInt32
    var _pad0: Float
}

/// Must match PrepMinParams in ShaderTypes.h exactly (32 bytes).
struct PrepMinParams {
    var atomCount: UInt32
    var restraintK_backbone: Float
    var restraintK_existing: Float
    var restraintK_reconstructed: Float
    var stericCutoff: Float
    var computeGrad: UInt32
    var _pad0: UInt32
    var _pad1: UInt32
}
