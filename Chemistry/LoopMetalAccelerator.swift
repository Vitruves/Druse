// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// LoopMetalAccelerator.swift — GPU-accelerated loop refinement
//
// Manages Metal compute pipeline states for loop energy/gradient evaluation.
// Drives a steepest descent minimizer on CPU with GPU force evaluation.
//
// Architecture:
//   Swift minimizer loop → Metal compute dispatch (energy + gradient)
//   → CPU steepest-descent update (fixed step factor, per-atom displacement
//     clamped; no line search) → repeat until converged
//
// All computation in float32 / kcal/mol / Angstrom.
// ============================================================================

import Foundation
import Metal
import simd

final class LoopMetalAccelerator: @unchecked Sendable {

    let device: MTLDevice
    let queue: MTLCommandQueue

    private let bondCSRPipeline: MTLComputePipelineState
    private let angleCSRPipeline: MTLComputePipelineState
    private let torsionCSRPipeline: MTLComputePipelineState
    private let stericCSRPipeline: MTLComputePipelineState
    private let sdStepPipeline: MTLComputePipelineState

    /// Persistent grow-only scratch buffers synchronized by `scratchLock`.
    private let scratchLock = NSLock()
    private var atomBuf: MTLBuffer?
    private var loopIdxBuf: MTLBuffer?
    private var bondBuf: MTLBuffer?
    private var bondCSROffBuf: MTLBuffer?
    private var bondCSRIdxBuf: MTLBuffer?
    private var angleBuf: MTLBuffer?
    private var angleCSROffBuf: MTLBuffer?
    private var angleCSRIdxBuf: MTLBuffer?
    private var torsionBuf: MTLBuffer?
    private var torsionCSROffBuf: MTLBuffer?
    private var torsionCSRIdxBuf: MTLBuffer?
    private var energyBuf: MTLBuffer?
    private var gradBuf: MTLBuffer?
    private var exclOffBuf: MTLBuffer?
    private var exclPartnerBuf: MTLBuffer?

    /// Must match LoopCSRParams in LoopRefineCompute.metal (16 bytes).
    private struct LoopCSRParamsGPU {
        var atomCount: UInt32
        var loopAtomCount: UInt32
        var stericCutoff: Float
        var computeGrad: UInt32
    }

    /// Must match LoopSDStepParams in LoopRefineCompute.metal (16 bytes).
    private struct LoopSDStepParamsGPU {
        var loopAtomCount: UInt32
        var stepSize: Float
        var maxDisp: Float
        var _pad0: UInt32
    }

    private struct GPUContext {
        let queue: MTLCommandQueue
        let bondCSRPipeline: MTLComputePipelineState
        let angleCSRPipeline: MTLComputePipelineState
        let torsionCSRPipeline: MTLComputePipelineState
        let stericCSRPipeline: MTLComputePipelineState
        let sdStepPipeline: MTLComputePipelineState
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
              let bondFn = library.makeFunction(name: "loop_bond_energy_csr"),
              let angleFn = library.makeFunction(name: "loop_angle_energy_csr"),
              let torsionFn = library.makeFunction(name: "loop_torsion_energy_csr"),
              let stericFn = library.makeFunction(name: "loop_steric_csr"),
              let sdFn = library.makeFunction(name: "loop_sd_step"),
              let bondPso = try? device.makeComputePipelineState(function: bondFn),
              let anglePso = try? device.makeComputePipelineState(function: angleFn),
              let torsionPso = try? device.makeComputePipelineState(function: torsionFn),
              let stericPso = try? device.makeComputePipelineState(function: stericFn),
              let sdPso = try? device.makeComputePipelineState(function: sdFn)
        else { return nil }
        let ctx = GPUContext(
            queue: queue,
            bondCSRPipeline: bondPso,
            angleCSRPipeline: anglePso,
            torsionCSRPipeline: torsionPso,
            stericCSRPipeline: stericPso,
            sdStepPipeline: sdPso
        )
        gpuContextCache[key] = ctx
        return ctx
    }

    init?(device: MTLDevice) {
        guard let ctx = Self.cachedGPUContext(for: device) else { return nil }
        self.device = device
        self.queue = ctx.queue
        self.bondCSRPipeline = ctx.bondCSRPipeline
        self.angleCSRPipeline = ctx.angleCSRPipeline
        self.torsionCSRPipeline = ctx.torsionCSRPipeline
        self.stericCSRPipeline = ctx.stericCSRPipeline
        self.sdStepPipeline = ctx.sdStepPipeline
    }

    // MARK: - Persistent Scratch Buffer Helpers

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

    private func threadgroupConfig(pipeline: MTLComputePipelineState, count: Int) -> (MTLSize, MTLSize) {
        let threadWidth = min(pipeline.maxTotalThreadsPerThreadgroup, max(1, min(count, 256)))
        return (MTLSize(width: count, height: 1, depth: 1),
                MTLSize(width: threadWidth, height: 1, depth: 1))
    }

    // MARK: - Minimization

    struct LoopRefineInput {
        let atoms: [Atom]
        let bonds: [Bond]
        let isLoopAtom: [Bool]
        // Backbone angles: (atom1, atom2_central, atom3, angleDeg)
        let angles: [(Int, Int, Int, Float)]
        // Omega torsions: (atom1, atom2, atom3, atom4)
        let torsions: [(Int, Int, Int, Int)]
    }

    struct LoopRefineOutput {
        let positions: [SIMD3<Float>]
        let finalEnergy: Float
        let iterations: Int
    }

    /// Run GPU-accelerated loop refinement using CSR per-atom incident lists and
    /// batched GPU steepest-descent steps (32 steps per MTLCommandBuffer).
    func refine(input: LoopRefineInput, maxIterations: Int = 500, tolerance: Float = 0.1) -> LoopRefineOutput {
        let natom = input.atoms.count
        let initialPositions = input.atoms.map(\.position)
        guard natom > 0 else {
            return LoopRefineOutput(positions: initialPositions, finalEnergy: 0, iterations: 0)
        }

        // Collect loop atom indices and global→local mapping
        var loopIndices: [UInt32] = []
        var globalToLocal = [Int](repeating: -1, count: natom)
        for i in 0..<natom where i < input.isLoopAtom.count && input.isLoopAtom[i] {
            globalToLocal[i] = loopIndices.count
            loopIndices.append(UInt32(i))
        }
        let loopCount = loopIndices.count
        guard loopCount > 0 else {
            return LoopRefineOutput(positions: initialPositions, finalEnergy: 0, iterations: 0)
        }

        // Build GPU data structures + CSR incident lists for loop atoms
        let gpuAtoms = buildGPUAtoms(input: input)
        let gpuBonds = buildGPUBonds(input: input)
        let gpuAngles = buildGPUAngles(input: input)
        let gpuTorsions = buildGPUTorsions(input: input)

        let bondCSR = buildCSR(loopCount: loopCount, termCount: gpuBonds.count) { idx, emit in
            let b = gpuBonds[idx]
            let l1 = globalToLocal[Int(b.atom1)]
            let l2 = globalToLocal[Int(b.atom2)]
            if l1 >= 0 { emit(l1) }
            if l2 >= 0 && l2 != l1 { emit(l2) }
        }
        let angleCSR = buildCSR(loopCount: loopCount, termCount: gpuAngles.count) { idx, emit in
            let a = gpuAngles[idx]
            let l1 = globalToLocal[Int(a.atom1)]
            let l2 = globalToLocal[Int(a.atom2)]
            let l3 = globalToLocal[Int(a.atom3)]
            if l1 >= 0 { emit(l1) }
            if l2 >= 0 && l2 != l1 { emit(l2) }
            if l3 >= 0 && l3 != l1 && l3 != l2 { emit(l3) }
        }
        let torsionCSR = buildCSR(loopCount: loopCount, termCount: gpuTorsions.count) { idx, emit in
            let t = gpuTorsions[idx]
            let l1 = globalToLocal[Int(t.atom1)]
            let l2 = globalToLocal[Int(t.atom2)]
            let l3 = globalToLocal[Int(t.atom3)]
            let l4 = globalToLocal[Int(t.atom4)]
            if l1 >= 0 { emit(l1) }
            if l2 >= 0 && l2 != l1 { emit(l2) }
            if l3 >= 0 && l3 != l1 && l3 != l2 { emit(l3) }
            if l4 >= 0 && l4 != l1 && l4 != l2 && l4 != l3 { emit(l4) }
        }

        // Build 1-2 and 1-3 bonded exclusions per loop atom (sorted ascending global atom index)
        var adj = [[Int]](repeating: [], count: natom)
        for bond in input.bonds {
            let a1 = bond.atomIndex1, a2 = bond.atomIndex2
            guard a1 >= 0, a1 < natom, a2 >= 0, a2 < natom, a1 != a2 else { continue }
            adj[a1].append(a2)
            adj[a2].append(a1)
        }
        var exclOffsets = [UInt32](repeating: 0, count: loopCount + 1)
        var exclPartners: [UInt32] = []
        for li in 0..<loopCount {
            let tid = Int(loopIndices[li])
            var excluded = Set<Int>()
            for j in adj[tid] {
                excluded.insert(j)
                for k in adj[j] where k != tid {
                    excluded.insert(k)
                }
            }
            for partner in excluded.sorted() {
                exclPartners.append(UInt32(partner))
            }
            exclOffsets[li + 1] = UInt32(exclPartners.count)
        }

        scratchLock.lock()
        defer { scratchLock.unlock() }

        guard let aBuf = ensureAndCopy(&atomBuf, data: gpuAtoms),
              let liBuf = ensureAndCopy(&loopIdxBuf, data: loopIndices),
              let bBuf = ensureAndCopy(&bondBuf, data: gpuBonds),
              let bOffBuf = ensureAndCopy(&bondCSROffBuf, data: bondCSR.offsets),
              let bIdxBuf = ensureAndCopy(&bondCSRIdxBuf, data: bondCSR.indices),
              let angBuf = ensureAndCopy(&angleBuf, data: gpuAngles),
              let angOffBuf = ensureAndCopy(&angleCSROffBuf, data: angleCSR.offsets),
              let angIdxBuf = ensureAndCopy(&angleCSRIdxBuf, data: angleCSR.indices),
              let torBuf = ensureAndCopy(&torsionBuf, data: gpuTorsions),
              let torOffBuf = ensureAndCopy(&torsionCSROffBuf, data: torsionCSR.offsets),
              let torIdxBuf = ensureAndCopy(&torsionCSRIdxBuf, data: torsionCSR.indices),
              let eBuf = ensureScratch(&energyBuf, minBytes: loopCount * MemoryLayout<Float>.stride),
              let gBuf = ensureScratch(&gradBuf, minBytes: loopCount * MemoryLayout<SIMD3<Float>>.stride),
              let exOffBuf = ensureAndCopy(&exclOffBuf, data: exclOffsets),
              let exPartBuf = ensureAndCopy(&exclPartnerBuf, data: exclPartners.isEmpty ? [UInt32(0)] : exclPartners)
        else {
            return LoopRefineOutput(positions: initialPositions, finalEnergy: .infinity, iterations: 0)
        }

        var csrParams = LoopCSRParamsGPU(
            atomCount: UInt32(natom),
            loopAtomCount: UInt32(loopCount),
            stericCutoff: 8.0,
            computeGrad: 1
        )
        // Stability for steepest descent on harmonic bonds (k up to 360 kcal/mol/Å²,
        // 2-endpoint eigenvalue ~720) requires stepSize < 2 / 720 ≈ 0.0027.
        var sdParams = LoopSDStepParamsGPU(
            loopAtomCount: UInt32(loopCount),
            stepSize: 0.0008,
            maxDisp: 0.05,
            _pad0: 0
        )

        var bestEnergy: Float = .infinity
        var completedIterations = 0
        let batchSize = 32

        while completedIterations < maxIterations {
            let stepsInBatch = min(batchSize, maxIterations - completedIterations)

            guard let cmdBuf = queue.makeCommandBuffer(),
                  let encoder = cmdBuf.makeComputeCommandEncoder() else { break }

            // Encode `stepsInBatch` full force-eval + steepest-descent steps in one command buffer
            for _ in 0..<stepsInBatch {
                encodeCSR(encoder, pipeline: bondCSRPipeline, atomBuf: aBuf, termBuf: bBuf,
                          loopIdxBuf: liBuf, csrOffBuf: bOffBuf, csrIdxBuf: bIdxBuf,
                          params: &csrParams, energyBuf: eBuf, gradBuf: gBuf, loopCount: loopCount)

                if !gpuAngles.isEmpty {
                    encodeCSR(encoder, pipeline: angleCSRPipeline, atomBuf: aBuf, termBuf: angBuf,
                              loopIdxBuf: liBuf, csrOffBuf: angOffBuf, csrIdxBuf: angIdxBuf,
                              params: &csrParams, energyBuf: eBuf, gradBuf: gBuf, loopCount: loopCount)
                }
                if !gpuTorsions.isEmpty {
                    encodeCSR(encoder, pipeline: torsionCSRPipeline, atomBuf: aBuf, termBuf: torBuf,
                              loopIdxBuf: liBuf, csrOffBuf: torOffBuf, csrIdxBuf: torIdxBuf,
                              params: &csrParams, energyBuf: eBuf, gradBuf: gBuf, loopCount: loopCount)
                }

                encoder.setComputePipelineState(stericCSRPipeline)
                encoder.setBuffer(aBuf, offset: 0, index: 0)
                encoder.setBuffer(liBuf, offset: 0, index: 1)
                encoder.setBytes(&csrParams, length: MemoryLayout<LoopCSRParamsGPU>.stride, index: 2)
                encoder.setBuffer(eBuf, offset: 0, index: 3)
                encoder.setBuffer(gBuf, offset: 0, index: 4)
                encoder.setBuffer(exOffBuf, offset: 0, index: 5)
                encoder.setBuffer(exPartBuf, offset: 0, index: 6)
                let (sGrid, sTg) = threadgroupConfig(pipeline: stericCSRPipeline, count: loopCount)
                encoder.dispatchThreads(sGrid, threadsPerThreadgroup: sTg)

                encoder.setComputePipelineState(sdStepPipeline)
                encoder.setBuffer(aBuf, offset: 0, index: 0)
                encoder.setBuffer(liBuf, offset: 0, index: 1)
                encoder.setBuffer(gBuf, offset: 0, index: 2)
                encoder.setBytes(&sdParams, length: MemoryLayout<LoopSDStepParamsGPU>.stride, index: 3)
                let (uGrid, uTg) = threadgroupConfig(pipeline: sdStepPipeline, count: loopCount)
                encoder.dispatchThreads(uGrid, threadsPerThreadgroup: uTg)
            }

            encoder.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            guard cmdBuf.status == .completed else { break }

            completedIterations += stepsInBatch

            // Check convergence after the GPU batch
            let ePtr = eBuf.contents().bindMemory(to: Float.self, capacity: loopCount)
            let gPtr = gBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: loopCount)

            var totalEnergy: Float = 0
            var maxGrad: Float = 0
            for li in 0..<loopCount {
                totalEnergy += ePtr[li]
                maxGrad = max(maxGrad, simd_length(gPtr[li]))
            }
            bestEnergy = totalEnergy
            if maxGrad < tolerance { break }
        }

        // Extract final positions for loop atoms
        let atomPtr = aBuf.contents().bindMemory(to: LoopRefineAtom.self, capacity: natom)
        var positions = initialPositions
        for idx in loopIndices {
            let i = Int(idx)
            positions[i] = atomPtr[i].position
        }

        return LoopRefineOutput(positions: positions, finalEnergy: bestEnergy, iterations: completedIterations)
    }

    // MARK: - CSR Construction & Dispatch

    private func buildCSR(
        loopCount: Int,
        termCount: Int,
        visitTerm: (Int, (Int) -> Void) -> Void
    ) -> (offsets: [UInt32], indices: [UInt32]) {
        var counts = [Int](repeating: 0, count: loopCount)
        for t in 0..<termCount {
            visitTerm(t) { li in counts[li] += 1 }
        }
        var offsets = [UInt32](repeating: 0, count: loopCount + 1)
        var running = 0
        for li in 0..<loopCount {
            offsets[li] = UInt32(running)
            running += counts[li]
        }
        offsets[loopCount] = UInt32(running)

        var indices = [UInt32](repeating: 0, count: max(running, 1))
        var cursor = [Int](repeating: 0, count: loopCount)
        for li in 0..<loopCount { cursor[li] = Int(offsets[li]) }
        for t in 0..<termCount {
            visitTerm(t) { li in
                indices[cursor[li]] = UInt32(t)
                cursor[li] += 1
            }
        }
        return (offsets, indices)
    }

    private func encodeCSR(
        _ encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        atomBuf: MTLBuffer,
        termBuf: MTLBuffer,
        loopIdxBuf: MTLBuffer,
        csrOffBuf: MTLBuffer,
        csrIdxBuf: MTLBuffer,
        params: inout LoopCSRParamsGPU,
        energyBuf: MTLBuffer,
        gradBuf: MTLBuffer,
        loopCount: Int
    ) {
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(atomBuf, offset: 0, index: 0)
        encoder.setBuffer(termBuf, offset: 0, index: 1)
        encoder.setBuffer(loopIdxBuf, offset: 0, index: 2)
        encoder.setBuffer(csrOffBuf, offset: 0, index: 3)
        encoder.setBuffer(csrIdxBuf, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<LoopCSRParamsGPU>.stride, index: 5)
        encoder.setBuffer(energyBuf, offset: 0, index: 6)
        encoder.setBuffer(gradBuf, offset: 0, index: 7)

        let (grid, tg) = threadgroupConfig(pipeline: pipeline, count: loopCount)
        encoder.dispatchThreads(grid, threadsPerThreadgroup: tg)
    }

    // MARK: - Data Conversion

    private func buildGPUAtoms(input: LoopRefineInput) -> [LoopRefineAtom] {
        input.atoms.enumerated().map { (i, atom) in
            LoopRefineAtom(
                position: atom.position,
                mass: atom.element.mass,
                sigma: 2.0 * atom.element.vdwRadius * 0.8909,  // like-pair LJ sigma (2^(-1/6) * 2*R_vdW)
                epsilon: 0.086,                                 // generic kcal/mol
                isLoop: input.isLoopAtom[i] ? 1 : 0,
                _pad0: 0
            )
        }
    }

    private func buildGPUBonds(input: LoopRefineInput) -> [LoopRefineBond] {
        input.bonds.compactMap { bond in
            let a1 = bond.atomIndex1
            let a2 = bond.atomIndex2
            guard a1 >= 0, a1 < input.atoms.count, a2 >= 0, a2 < input.atoms.count else { return nil }
            // Only include bonds involving at least one loop atom
            guard input.isLoopAtom[a1] || input.isLoopAtom[a2] else { return nil }
            // Backbone bonds of a freshly built loop start far from ideal, so their
            // target must be the ideal length (keeping the starting distance would
            // freeze the bad geometry). Other bonds come from ideal templates.
            let length = Self.idealBackboneBondLength(input.atoms[a1], input.atoms[a2])
                ?? simd_distance(input.atoms[a1].position, input.atoms[a2].position)
            return LoopRefineBond(
                atom1: UInt32(a1),
                atom2: UInt32(a2),
                length: length,
                k: estimateBondK(z1: input.atoms[a1].element.rawValue, z2: input.atoms[a2].element.rawValue)
            )
        }
    }

    private func buildGPUAngles(input: LoopRefineInput) -> [LoopRefineAngle] {
        input.angles.map { (a1, a2, a3, angleDeg) in
            LoopRefineAngle(
                atom1: UInt32(a1),
                atom2: UInt32(a2),
                atom3: UInt32(a3),
                angle: angleDeg * .pi / 180.0,
                k: 80.0,  // kcal/mol/rad^2 (typical backbone)
                _pad0: 0, _pad1: 0, _pad2: 0
            )
        }
    }

    private func buildGPUTorsions(input: LoopRefineInput) -> [LoopRefineTorsion] {
        input.torsions.map { (a1, a2, a3, a4) in
            LoopRefineTorsion(
                atom1: UInt32(a1),
                atom2: UInt32(a2),
                atom3: UInt32(a3),
                atom4: UInt32(a4),
                phase: .pi,       // 180 degrees (trans peptide bond)
                k: 10.0,          // kcal/mol
                periodicity: 2,
                _pad0: 0
            )
        }
    }

    private func estimateBondK(z1: Int, z2: Int) -> Float {
        let minZ = min(z1, z2)
        let maxZ = max(z1, z2)
        if minZ == 6 && maxZ == 6  { return 310.0 }  // C-C
        if minZ == 6 && maxZ == 7  { return 337.0 }  // C-N
        if minZ == 6 && maxZ == 8  { return 360.0 }  // C-O
        if minZ == 6 && maxZ == 16 { return 237.0 }  // C-S
        if minZ == 7 && maxZ == 7  { return 337.0 }  // N-N
        return 300.0  // fallback
    }

    /// Ideal backbone bond length (Engh & Huber) for N–CA, CA–C, C=O, CA–CB within
    /// a residue and the C–N peptide bond between residues; nil for other bonds.
    /// Also used for the OpenMM loop refinement bond targets.
    static func idealBackboneBondLength(_ a: Atom, _ b: Atom) -> Float? {
        let names: Set<String> = [a.name.trimmingCharacters(in: .whitespaces),
                                  b.name.trimmingCharacters(in: .whitespaces)]
        let sameResidue = a.chainID == b.chainID && a.residueSeq == b.residueSeq
            && a.insertionCode.trimmingCharacters(in: .whitespaces)
                == b.insertionCode.trimmingCharacters(in: .whitespaces)
        if sameResidue {
            if names == ["N", "CA"] { return 1.458 }
            if names == ["CA", "C"] { return 1.525 }
            if names == ["C", "O"] { return 1.231 }
            if names == ["CA", "CB"] { return 1.530 }
        } else if names == ["C", "N"] {
            return 1.335
        }
        return nil
    }
}
