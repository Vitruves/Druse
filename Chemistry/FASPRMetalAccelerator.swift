// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// FASPRMetalAccelerator.swift — GPU-accelerated FASPR sidechain packing energy
//
// Metal compute dispatch wrapper for FASPR sidechain packing energy kernels.
// Evaluates VDW self-energy (rotamer vs backbone) and pair-energy (rotamer
// vs rotamer) on GPU for rapid dead-end elimination scoring. The kernels use
// the plain combined radius, so callers only send atom pairs for which the
// FASPR H-bond / S-S distance override cannot apply.
//
// Architecture:
//   Swift caller → Metal compute dispatch (self / pair VDW)
//   → CPU readback of per-rotamer or per-pair energies
//
// All computation in float32 / kcal/mol / Angstrom.
// ============================================================================

import Foundation
import Metal
import simd

final class FASPRMetalAccelerator: @unchecked Sendable {

    let device: MTLDevice
    let queue: MTLCommandQueue

    private let selfEnergyPipeline: MTLComputePipelineState
    private let pairEnergyPipeline: MTLComputePipelineState
    private let selfBatchPipeline: MTLComputePipelineState?
    private let pairBatchPipeline: MTLComputePipelineState?

    /// Persistent grow-only scratch buffers synchronized by `scratchLock`.
    private let scratchLock = NSLock()
    private var bufAtomsA: MTLBuffer?
    private var bufAtomsB: MTLBuffer?
    private var bufOffsetsA: MTLBuffer?
    private var bufOffsetsB: MTLBuffer?
    private var bufJobs: MTLBuffer?
    private var bufEnergies: MTLBuffer?

    /// Must match FASPR_TILE_SIZE in FASPREnergyCompute.metal.
    private static let tileSize = 128

    /// Batch job descriptors (matching FASPRBatchSelfJob / FASPRBatchPairJob in FASPREnergyCompute.metal).
    private struct BatchSelfJobGPU {
        var offsetStart: UInt32
        var rotamerCount: UInt32
        var backboneOffset: UInt32
        var backboneCount: UInt32
        var energyOffset: UInt32
        var vdwRepCut: Float
        var dstarMinCut: Float
        var dstarMaxCut: Float
    }

    private struct BatchPairJobGPU {
        var offset1Start: UInt32
        var offset2Start: UInt32
        var rot1Count: UInt32
        var rot2Count: UInt32
        var energyOffset: UInt32
        var vdwRepCut: Float
        var dstarMinCut: Float
        var dstarMaxCut: Float
    }

    struct SelfVDWJob {
        let rotamerAtoms: [FASPRGPUAtom]
        let backboneAtoms: [FASPRGPUAtom]
        let rotamerOffsets: [UInt32]
        let rotamerCount: Int
    }

    struct PairVDWJob {
        let site1Atoms: [FASPRGPUAtom]
        let site2Atoms: [FASPRGPUAtom]
        let offsets1: [UInt32]
        let offsets2: [UInt32]
        let rot1Count: Int
        let rot2Count: Int
    }

    private struct GPUContext {
        let queue: MTLCommandQueue
        let selfEnergyPipeline: MTLComputePipelineState
        let pairEnergyPipeline: MTLComputePipelineState
        let selfBatchPipeline: MTLComputePipelineState?
        let pairBatchPipeline: MTLComputePipelineState?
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
              let selfFn = library.makeFunction(name: "faspr_self_energy"),
              let pairFn = library.makeFunction(name: "faspr_pair_energy"),
              let selfPso = try? device.makeComputePipelineState(function: selfFn),
              let pairPso = try? device.makeComputePipelineState(function: pairFn)
        else { return nil }
        let selfBatchPso = library.makeFunction(name: "faspr_self_energy_batch")
            .flatMap { try? device.makeComputePipelineState(function: $0) }
        let pairBatchPso = library.makeFunction(name: "faspr_pair_energy_batch")
            .flatMap { try? device.makeComputePipelineState(function: $0) }
        let ctx = GPUContext(
            queue: queue,
            selfEnergyPipeline: selfPso,
            pairEnergyPipeline: pairPso,
            selfBatchPipeline: selfBatchPso,
            pairBatchPipeline: pairBatchPso
        )
        gpuContextCache[key] = ctx
        return ctx
    }

    init?(device: MTLDevice) {
        guard let ctx = Self.cachedGPUContext(for: device) else { return nil }
        self.device = device
        self.queue = ctx.queue
        self.selfEnergyPipeline = ctx.selfEnergyPipeline
        self.pairEnergyPipeline = ctx.pairEnergyPipeline
        self.selfBatchPipeline = ctx.selfBatchPipeline
        self.pairBatchPipeline = ctx.pairBatchPipeline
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
        let threadWidth = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        return (MTLSize(width: count, height: 1, depth: 1),
                MTLSize(width: threadWidth, height: 1, depth: 1))
    }

    // MARK: - Self-Energy

    /// Compute self-energy: VDW between each rotamer's sidechain and backbone atoms.
    /// Returns energy per rotamer, or nil if the GPU work could not be set up
    /// (caller falls back to CPU).
    func computeSelfVDW(
        rotamerAtoms: [FASPRGPUAtom],
        backboneAtoms: [FASPRGPUAtom],
        rotamerOffsets: [UInt32],
        rotamerCount: Int
    ) -> [Float]? {
        guard rotamerCount > 0, !rotamerAtoms.isEmpty, !backboneAtoms.isEmpty else { return nil }

        var maxAtomsPerRotamer: UInt32 = 0
        for i in 0..<rotamerCount {
            let count = rotamerOffsets[i + 1] - rotamerOffsets[i]
            maxAtomsPerRotamer = max(maxAtomsPerRotamer, count)
        }

        scratchLock.lock()
        defer { scratchLock.unlock() }

        guard let rotamerAtomBuf = ensureAndCopy(&bufAtomsA, data: rotamerAtoms),
              let backboneBuf = ensureAndCopy(&bufAtomsB, data: backboneAtoms),
              let offsetBuf = ensureAndCopy(&bufOffsetsA, data: rotamerOffsets),
              let energyBuf = ensureScratch(&bufEnergies, minBytes: rotamerCount * MemoryLayout<Float>.stride)
        else { return nil }

        var params = FASPRSelfParams(
            rotamerCount: UInt32(rotamerCount),
            backboneAtomCount: UInt32(backboneAtoms.count),
            maxAtomsPerRotamer: maxAtomsPerRotamer,
            vdwRepCut: 10.0,
            dstarMinCut: 0.015,
            dstarMaxCut: 1.90
        )

        guard let cmdBuf = queue.makeCommandBuffer(),
              let encoder = cmdBuf.makeComputeCommandEncoder() else { return nil }

        encoder.setComputePipelineState(selfEnergyPipeline)
        encoder.setBuffer(rotamerAtomBuf, offset: 0, index: 0)
        encoder.setBuffer(backboneBuf, offset: 0, index: 1)
        encoder.setBuffer(offsetBuf, offset: 0, index: 2)
        encoder.setBytes(&params, length: MemoryLayout<FASPRSelfParams>.stride, index: 3)
        encoder.setBuffer(energyBuf, offset: 0, index: 4)

        let numGroups = (rotamerCount + Self.tileSize - 1) / Self.tileSize
        encoder.dispatchThreadgroups(
            MTLSize(width: numGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.tileSize, height: 1, depth: 1)
        )
        encoder.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else { return nil }

        let ptr = energyBuf.contents().bindMemory(to: Float.self, capacity: rotamerCount)
        return Array(UnsafeBufferPointer(start: ptr, count: rotamerCount))
    }

    /// Batched self-energy dispatch across many sites in a single command buffer.
    func computeSelfVDWBatch(jobs: [SelfVDWJob]) -> [[Float]]? {
        guard !jobs.isEmpty, let batchPipeline = selfBatchPipeline else { return nil }

        var allRotAtoms: [FASPRGPUAtom] = []
        var allBBAtoms: [FASPRGPUAtom] = []
        var allOffsets: [UInt32] = []
        var gpuJobs: [BatchSelfJobGPU] = []
        gpuJobs.reserveCapacity(jobs.count)

        var totalEnergies = 0
        for job in jobs {
            let rotAtomBase = UInt32(allRotAtoms.count)
            let bbBase = UInt32(allBBAtoms.count)
            let offStart = UInt32(allOffsets.count)

            allRotAtoms.append(contentsOf: job.rotamerAtoms)
            allBBAtoms.append(contentsOf: job.backboneAtoms)
            for off in job.rotamerOffsets {
                allOffsets.append(rotAtomBase + off)
            }

            gpuJobs.append(BatchSelfJobGPU(
                offsetStart: offStart,
                rotamerCount: UInt32(job.rotamerCount),
                backboneOffset: bbBase,
                backboneCount: UInt32(job.backboneAtoms.count),
                energyOffset: UInt32(totalEnergies),
                vdwRepCut: 10.0,
                dstarMinCut: 0.015,
                dstarMaxCut: 1.90
            ))
            totalEnergies += job.rotamerCount
        }
        guard totalEnergies > 0 else { return jobs.map { _ in [] } }

        scratchLock.lock()
        defer { scratchLock.unlock() }

        guard let rotBuf = ensureAndCopy(&bufAtomsA, data: allRotAtoms),
              let bbBuf = ensureAndCopy(&bufAtomsB, data: allBBAtoms),
              let offBuf = ensureAndCopy(&bufOffsetsA, data: allOffsets),
              let jobBuf = ensureAndCopy(&bufJobs, data: gpuJobs),
              let energyBuf = ensureScratch(&bufEnergies, minBytes: totalEnergies * MemoryLayout<Float>.stride),
              let cmdBuf = queue.makeCommandBuffer(),
              let encoder = cmdBuf.makeComputeCommandEncoder() else { return nil }

        encoder.setComputePipelineState(batchPipeline)
        encoder.setBuffer(rotBuf, offset: 0, index: 0)
        encoder.setBuffer(bbBuf, offset: 0, index: 1)
        encoder.setBuffer(offBuf, offset: 0, index: 2)
        encoder.setBuffer(jobBuf, offset: 0, index: 3)
        encoder.setBuffer(energyBuf, offset: 0, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: gpuJobs.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.tileSize, height: 1, depth: 1)
        )
        encoder.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else { return nil }

        let ptr = energyBuf.contents().bindMemory(to: Float.self, capacity: totalEnergies)
        return gpuJobs.map { j in
            let start = Int(j.energyOffset)
            let count = Int(j.rotamerCount)
            return Array(UnsafeBufferPointer(start: ptr.advanced(by: start), count: count))
        }
    }

    // MARK: - Pair-Energy

    /// Compute pair-energy: VDW between rotamer pairs from two sites.
    /// Returns flat array [rot1 * rot2Count + rot2], or nil if the GPU work
    /// could not be set up (caller falls back to CPU).
    func computePairVDW(
        site1Atoms: [FASPRGPUAtom],
        site2Atoms: [FASPRGPUAtom],
        offsets1: [UInt32],
        offsets2: [UInt32],
        rot1Count: Int,
        rot2Count: Int
    ) -> [Float]? {
        let totalPairs = rot1Count * rot2Count
        guard totalPairs > 0, !site1Atoms.isEmpty, !site2Atoms.isEmpty else { return nil }

        var maxAtoms1: UInt32 = 0
        for i in 0..<rot1Count {
            let count = offsets1[i + 1] - offsets1[i]
            maxAtoms1 = max(maxAtoms1, count)
        }
        var maxAtoms2: UInt32 = 0
        for i in 0..<rot2Count {
            let count = offsets2[i + 1] - offsets2[i]
            maxAtoms2 = max(maxAtoms2, count)
        }

        scratchLock.lock()
        defer { scratchLock.unlock() }

        guard let site1Buf = ensureAndCopy(&bufAtomsA, data: site1Atoms),
              let site2Buf = ensureAndCopy(&bufAtomsB, data: site2Atoms),
              let offset1Buf = ensureAndCopy(&bufOffsetsA, data: offsets1),
              let offset2Buf = ensureAndCopy(&bufOffsetsB, data: offsets2),
              let energyBuf = ensureScratch(&bufEnergies, minBytes: totalPairs * MemoryLayout<Float>.stride)
        else { return nil }

        var params = FASPRPairParams(
            rot1Count: UInt32(rot1Count),
            rot2Count: UInt32(rot2Count),
            maxAtoms1: maxAtoms1,
            maxAtoms2: maxAtoms2,
            vdwRepCut: 10.0,
            dstarMinCut: 0.015,
            dstarMaxCut: 1.90,
            _pad0: 0
        )

        guard let cmdBuf = queue.makeCommandBuffer(),
              let encoder = cmdBuf.makeComputeCommandEncoder() else { return nil }

        encoder.setComputePipelineState(pairEnergyPipeline)
        encoder.setBuffer(site1Buf, offset: 0, index: 0)
        encoder.setBuffer(site2Buf, offset: 0, index: 1)
        encoder.setBuffer(offset1Buf, offset: 0, index: 2)
        encoder.setBuffer(offset2Buf, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<FASPRPairParams>.stride, index: 4)
        encoder.setBuffer(energyBuf, offset: 0, index: 5)

        let (grid, tg) = threadgroupConfig(pipeline: pairEnergyPipeline, count: totalPairs)
        encoder.dispatchThreads(grid, threadsPerThreadgroup: tg)
        encoder.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else { return nil }

        let ptr = energyBuf.contents().bindMemory(to: Float.self, capacity: totalPairs)
        return Array(UnsafeBufferPointer(start: ptr, count: totalPairs))
    }

    /// Batched pair-energy dispatch across many site pairs in a single command buffer.
    func computePairVDWBatch(jobs: [PairVDWJob]) -> [[Float]]? {
        guard !jobs.isEmpty, let batchPipeline = pairBatchPipeline else { return nil }

        var allSite1: [FASPRGPUAtom] = []
        var allSite2: [FASPRGPUAtom] = []
        var allOff1: [UInt32] = []
        var allOff2: [UInt32] = []
        var gpuJobs: [BatchPairJobGPU] = []
        gpuJobs.reserveCapacity(jobs.count)

        var totalEnergies = 0
        for job in jobs {
            let s1Base = UInt32(allSite1.count)
            let s2Base = UInt32(allSite2.count)
            let off1Start = UInt32(allOff1.count)
            let off2Start = UInt32(allOff2.count)

            allSite1.append(contentsOf: job.site1Atoms)
            allSite2.append(contentsOf: job.site2Atoms)
            for off in job.offsets1 { allOff1.append(s1Base + off) }
            for off in job.offsets2 { allOff2.append(s2Base + off) }

            let pairs = job.rot1Count * job.rot2Count
            gpuJobs.append(BatchPairJobGPU(
                offset1Start: off1Start,
                offset2Start: off2Start,
                rot1Count: UInt32(job.rot1Count),
                rot2Count: UInt32(job.rot2Count),
                energyOffset: UInt32(totalEnergies),
                vdwRepCut: 10.0,
                dstarMinCut: 0.015,
                dstarMaxCut: 1.90
            ))
            totalEnergies += pairs
        }
        guard totalEnergies > 0 else { return jobs.map { _ in [] } }

        scratchLock.lock()
        defer { scratchLock.unlock() }

        guard let s1Buf = ensureAndCopy(&bufAtomsA, data: allSite1),
              let s2Buf = ensureAndCopy(&bufAtomsB, data: allSite2),
              let o1Buf = ensureAndCopy(&bufOffsetsA, data: allOff1),
              let o2Buf = ensureAndCopy(&bufOffsetsB, data: allOff2),
              let jobBuf = ensureAndCopy(&bufJobs, data: gpuJobs),
              let energyBuf = ensureScratch(&bufEnergies, minBytes: totalEnergies * MemoryLayout<Float>.stride),
              let cmdBuf = queue.makeCommandBuffer(),
              let encoder = cmdBuf.makeComputeCommandEncoder() else { return nil }

        encoder.setComputePipelineState(batchPipeline)
        encoder.setBuffer(s1Buf, offset: 0, index: 0)
        encoder.setBuffer(s2Buf, offset: 0, index: 1)
        encoder.setBuffer(o1Buf, offset: 0, index: 2)
        encoder.setBuffer(o2Buf, offset: 0, index: 3)
        encoder.setBuffer(jobBuf, offset: 0, index: 4)
        encoder.setBuffer(energyBuf, offset: 0, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: gpuJobs.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.tileSize, height: 1, depth: 1)
        )
        encoder.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else { return nil }

        let ptr = energyBuf.contents().bindMemory(to: Float.self, capacity: totalEnergies)
        return gpuJobs.map { j in
            let start = Int(j.energyOffset)
            let count = Int(j.rot1Count * j.rot2Count)
            return Array(UnsafeBufferPointer(start: ptr.advanced(by: start), count: count))
        }
    }
}
