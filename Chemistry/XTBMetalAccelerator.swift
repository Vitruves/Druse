// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// XTBMetalAccelerator.swift — GPU dispatch for GFN2-xTB pairwise kernels
//
// Manages Metal compute pipeline states and buffers for offloading O(N²)
// atom-pair computations from the C++ xTB implementation.
//
// Architecture:
//   C++ SCC loop → C function pointers (DruseXTBGPUContext) → this class
//   → Metal compute dispatch → results copied back to C++ (double arrays)
//
// The C++ code uses double precision; Metal uses float. Conversions happen
// at the boundary (here). For drug-sized molecules the float precision is
// adequate for pairwise energy/gradient terms.
// ============================================================================

import Foundation
import Metal
import simd

// MARK: - XTBMetalAccelerator

/// GPU accelerator for GFN2-xTB O(N²) pairwise computations.
/// A lock protects shared scratch buffers until each synchronous GPU dispatch completes.
@MainActor
final class XTBMetalAccelerator {

    // The C context holds an unretained pointer. Keep exactly one accelerator
    // alive for the process and install it only when a calculation can use Metal.
    static let shared: XTBMetalAccelerator? = {
        guard let accelerator = XTBMetalAccelerator() else { return nil }
        accelerator.installGPUContext()
        ActivityLog.shared.info("GFN2-xTB Metal GPU acceleration enabled", category: .system)
        return accelerator
    }()

    static func prepare(atomCount: Int, solvated: Bool = false, gradient: Bool = false) {
        if atomCount >= Int(druse_xtb_metal_threshold(solvated, gradient)) { _ = shared }
    }

    let device: MTLDevice
    let queue: MTLCommandQueue

    // Pipeline states for each kernel
    private let cnPipeline: MTLComputePipelineState
    private let d4Pipeline: MTLComputePipelineState
    private let repPipeline: MTLComputePipelineState
    private let bornPipeline: MTLComputePipelineState
    private let bornEnergyPipeline: MTLComputePipelineState
    private let bornGradientPipeline: MTLComputePipelineState
    private let cnGradPipeline: MTLComputePipelineState

    /// Persistent grow-only Metal scratch buffers synchronized by `scratchLock`.
    private let scratchLock = NSLock()
    private nonisolated(unsafe) var atomScratchBuf: MTLBuffer?
    private nonisolated(unsafe) var scalarScratchBuf: MTLBuffer?
    private nonisolated(unsafe) var bornScratchBuf: MTLBuffer?
    private nonisolated(unsafe) var resultScratchBuf: MTLBuffer?

    private init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary()
        else { return nil }

        self.device = device
        self.queue = queue

        // A missing kernel (e.g. stale metallib) disables GPU offload instead of crashing.
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw XTBMetalAcceleratorError.missingKernel(name)
            }
            return try device.makeComputePipelineState(function: function)
        }

        do {
            cnPipeline = try pipeline("xtb_compute_cn")
            d4Pipeline = try pipeline("xtb_d4_dispersion")
            repPipeline = try pipeline("xtb_repulsion")
            bornPipeline = try pipeline("xtb_born_radii")
            bornEnergyPipeline = try pipeline("xtb_born_energy")
            bornGradientPipeline = try pipeline("xtb_born_gradient")
            cnGradPipeline = try pipeline("xtb_cn_gradient")
        } catch {
            print("[XTBMetalAccelerator] Failed to create pipelines: \(error)")
            return nil
        }
    }

    // MARK: - Persistent Scratch Buffer Helpers

    nonisolated private func ensureScratch(_ slot: inout MTLBuffer?, minBytes: Int) -> MTLBuffer? {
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

    // Each operation uses the same buffer slots. One serial encoder orders all
    // its dispatches, so the intermediate adjoints never go back to the CPU.
    private nonisolated func evaluate<Atom>(
        positions: UnsafePointer<Double>, Z: UnsafePointer<Int32>, natom: Int,
        params: GFN2PairParams = GFN2PairParams(),
        passes: [MTLComputePipelineState],
        makeAtom: (Int, SIMD3<Float>, DruseXTBPairParameters) -> Atom,
        cnOut: UnsafeMutablePointer<Double>? = nil,
        dEdCN: UnsafePointer<Double>? = nil,
        bornOut: (UnsafeMutablePointer<Double>, UnsafeMutablePointer<Double>)? = nil,
        gradient: UnsafeMutablePointer<Double>? = nil
    ) -> Double {
        guard natom > 0, natom <= Int(UInt32.max) / 64 else { return .nan }
        scratchLock.lock()
        defer { scratchLock.unlock() }

        guard let atoms = ensureScratch(&atomScratchBuf, minBytes: natom * MemoryLayout<Atom>.stride),
              let values = ensureScratch(&scalarScratchBuf, minBytes: natom * MemoryLayout<Float>.stride),
              let results = ensureScratch(&resultScratchBuf, minBytes: natom * MemoryLayout<SIMD4<Float>>.stride),
              let state = ensureScratch(&bornScratchBuf, minBytes: 3 * natom * MemoryLayout<Float>.stride)
        else { return .nan }

        let input = atoms.contents().bindMemory(to: Atom.self, capacity: natom)
        let scalars = values.contents().bindMemory(to: Float.self, capacity: natom)
        let rows = results.contents().bindMemory(to: SIMD4<Float>.self, capacity: natom)
        // Subtract a common origin before narrowing to Float. Pair distances
        // should be independent of large absolute coordinates in a structure.
        for i in 0..<natom {
            guard (1...118).contains(Z[i]) else { return .nan }
            let p = SIMD3<Float>(Float(positions[3*i] - positions[0]),
                                 Float(positions[3*i+1] - positions[1]),
                                 Float(positions[3*i+2] - positions[2]))
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return .nan }
            input[i] = makeAtom(i, p, xtbElements[Int(Z[i])])
            if let dEdCN {
                scalars[i] = Float(dEdCN[i])
                rows[i] = .zero
            }
        }

        guard let command = queue.makeCommandBuffer(),
              let encoder = command.makeComputeCommandEncoder() else { return .nan }
        var config = params
        config.atomCount = UInt32(natom)
        config.computeGrad = gradient == nil ? 0 : 1
        encoder.setBuffer(atoms, offset: 0, index: 0)
        encoder.setBytes(&config, length: MemoryLayout<GFN2PairParams>.stride, index: 1)
        encoder.setBuffer(values, offset: 0, index: 2)
        encoder.setBuffer(results, offset: 0, index: 3)
        encoder.setBuffer(state, offset: 0, index: 4)
        for pipeline in passes {
            encoder.setComputePipelineState(pipeline)
            let width = pipeline.threadExecutionWidth
            let groups = min(4, pipeline.maxTotalThreadsPerThreadgroup / width)
            encoder.dispatchThreads(MTLSize(width: width * natom, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: width * groups, height: 1, depth: 1))
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { return .nan }

        // Validate every row before touching caller memory. A failed offload
        // must never double-count a partial gradient on the CPU retry.
        if let cnOut {
            guard (0..<natom).allSatisfy({ scalars[$0].isFinite }) else { return .nan }
            for i in 0..<natom { cnOut[i] = Double(scalars[i]) }
            return 0
        }
        if let (born, sasa) = bornOut {
            let buffer = state.contents().bindMemory(to: Float.self, capacity: 3*natom)
            guard (0..<(3*natom)).allSatisfy({ buffer[$0].isFinite }) else { return .nan }
            for i in 0..<natom {
                born[i] = Double(buffer[3*i])
                sasa[i] = Double(buffer[3*i+2])
            }
            return 0
        }
        var energy = 0.0
        for i in 0..<natom {
            let row = rows[i]
            guard row.x.isFinite, row.y.isFinite, row.z.isFinite, row.w.isFinite else { return .nan }
            energy += Double(row.w)
        }
        if let gradient {
            for i in 0..<natom {
                for axis in 0..<3 { gradient[3*i+axis] += Double(rows[i][axis]) }
            }
        }
        return energy
    }

    nonisolated func computeCN(positions: UnsafePointer<Double>, Z: UnsafePointer<Int32>,
                               natom: Int, cnOut: UnsafeMutablePointer<Double>) {
        _ = evaluate(positions: positions, Z: Z, natom: natom, passes: [cnPipeline],
                     makeAtom: cnAtom, cnOut: cnOut)
    }

    nonisolated private func cnAtom(_ i: Int, _ p: SIMD3<Float>, _ element: DruseXTBPairParameters) -> GFN2CNAtom {
        GFN2CNAtom(position: p, covRadius: element.covRadius, weightedC6Root: 0, cnDelta: 0, qDipole: 0)
    }

    nonisolated func computeCNGradient(positions: UnsafePointer<Double>, Z: UnsafePointer<Int32>,
                                       natom: Int, dEdCN: UnsafePointer<Double>,
                                       gradientOut: UnsafeMutablePointer<Double>) {
        _ = evaluate(positions: positions, Z: Z, natom: natom, passes: [cnGradPipeline],
                     makeAtom: cnAtom, dEdCN: dEdCN, gradient: gradientOut)
    }

    nonisolated func computeD4Dispersion(positions: UnsafePointer<Double>, Z: UnsafePointer<Int32>,
                                         natom: Int, cn: UnsafePointer<Double>,
                                         gradient: UnsafeMutablePointer<Double>?) -> Double {
        evaluate(positions: positions, Z: Z, natom: natom,
                 passes: gradient == nil ? [d4Pipeline] : [d4Pipeline, cnGradPipeline],
                 makeAtom: { i, p, element in
                     let delta = Float(cn[i]) - element.cnRef
                     let weight = exp(-0.5 * delta * delta)
                     return GFN2CNAtom(position: p, covRadius: element.covRadius,
                                       weightedC6Root: sqrt(element.c6) * weight,
                                       cnDelta: delta, qDipole: element.qDipole)
                 }, gradient: gradient)
    }

    nonisolated func computeRepulsion(positions: UnsafePointer<Double>, Z: UnsafePointer<Int32>,
                                      natom: Int, gradient: UnsafeMutablePointer<Double>?) -> Double {
        evaluate(positions: positions, Z: Z, natom: natom, passes: [repPipeline],
                 makeAtom: { i, p, element in
                     GFN2RepAtom(position: p, zeff: element.zeff, arep: element.arep, isLight: Z[i] <= 2 ? 1 : 0)
                 }, gradient: gradient)
    }

    nonisolated func computeBornRadii(positions: UnsafePointer<Double>, Z: UnsafePointer<Int32>,
                                      natom: Int, probeRadBohr: Float, offsetBohr: Float, bornScale: Float,
                                      bradOut: UnsafeMutablePointer<Double>, sasaOut: UnsafeMutablePointer<Double>) {
        let params = GFN2PairParams(atomCount: 0, computeGrad: 0, probeRadius: probeRadBohr,
                                    bornOffset: offsetBohr, bornScale: bornScale, keps: 0, gamma: 0)
        _ = evaluate(positions: positions, Z: Z, natom: natom, params: params, passes: [bornPipeline],
                     makeAtom: { _, p, element in
                         GFN2BornAtom(position: p, vdwRadius: element.vdwRadius, charge: 0)
                     }, bornOut: (bradOut, sasaOut))
    }

    nonisolated func computeSolvation(positions: UnsafePointer<Double>, Z: UnsafePointer<Int32>,
                                      natom: Int, charges: UnsafePointer<Double>, probeRadBohr: Float,
                                      offsetBohr: Float, bornScale: Float, keps: Float, gamma: Float,
                                      gradient: UnsafeMutablePointer<Double>?) -> Double {
        let params = GFN2PairParams(atomCount: 0, computeGrad: 0, probeRadius: probeRadBohr,
                                    bornOffset: offsetBohr, bornScale: bornScale, keps: keps, gamma: gamma)
        var passes = [bornPipeline, bornEnergyPipeline]
        if gradient != nil { passes.append(bornGradientPipeline) }
        return evaluate(positions: positions, Z: Z, natom: natom, params: params, passes: passes,
                        makeAtom: { i, p, element in
                            GFN2BornAtom(position: p, vdwRadius: element.vdwRadius, charge: Float(charges[i]))
                        }, gradient: gradient)
    }

    // MARK: - C-Callable Bridge

    /// Install GPU context into the C++ xTB implementation.
    private nonisolated func installGPUContext() {
        let ctx = UnsafeMutablePointer<DruseXTBGPUContext>.allocate(capacity: 1)
        ctx.initialize(to: DruseXTBGPUContext())
        ctx.pointee.context = Unmanaged.passUnretained(self).toOpaque()

        ctx.pointee.gpu_compute_cn = { (ctxPtr, pos, Z, natom, cnOut) in
            guard let ctxPtr, let pos, let Z, let cnOut else { return }
            let acc = Unmanaged<XTBMetalAccelerator>.fromOpaque(ctxPtr).takeUnretainedValue()
            acc.computeCN(positions: pos, Z: Z, natom: Int(natom), cnOut: cnOut)
        }

        ctx.pointee.gpu_compute_d4 = { (ctxPtr, pos, Z, natom, cn, gradient) -> Double in
            guard let ctxPtr, let pos, let Z, let cn else { return .nan }
            let acc = Unmanaged<XTBMetalAccelerator>.fromOpaque(ctxPtr).takeUnretainedValue()
            return acc.computeD4Dispersion(positions: pos, Z: Z, natom: Int(natom),
                                            cn: cn, gradient: gradient)
        }

        ctx.pointee.gpu_compute_repulsion = { (ctxPtr, pos, Z, natom, gradient) -> Double in
            guard let ctxPtr, let pos, let Z else { return .nan }
            let acc = Unmanaged<XTBMetalAccelerator>.fromOpaque(ctxPtr).takeUnretainedValue()
            return acc.computeRepulsion(positions: pos, Z: Z, natom: Int(natom), gradient: gradient)
        }

        ctx.pointee.gpu_compute_born = { (ctxPtr, pos, Z, natom, probe, offset, scale, brad, sasa) in
            guard let ctxPtr, let pos, let Z, let brad, let sasa else { return }
            let acc = Unmanaged<XTBMetalAccelerator>.fromOpaque(ctxPtr).takeUnretainedValue()
            acc.computeBornRadii(positions: pos, Z: Z, natom: Int(natom),
                                 probeRadBohr: probe, offsetBohr: offset, bornScale: scale,
                                 bradOut: brad, sasaOut: sasa)
        }

        ctx.pointee.gpu_compute_cn_gradient = { (ctxPtr, pos, Z, natom, dEdCN, gradient) in
            guard let ctxPtr, let pos, let Z, let dEdCN, let gradient else { return }
            let acc = Unmanaged<XTBMetalAccelerator>.fromOpaque(ctxPtr).takeUnretainedValue()
            acc.computeCNGradient(positions: pos, Z: Z, natom: Int(natom),
                                  dEdCN: dEdCN, gradientOut: gradient)
        }

        ctx.pointee.gpu_compute_solvation = { ctxPtr, pos, Z, natom, charges, probe, offset, scale, keps, gamma, gradient in
            guard let ctxPtr, let pos, let Z, let charges else { return .nan }
            let acc = Unmanaged<XTBMetalAccelerator>.fromOpaque(ctxPtr).takeUnretainedValue()
            return acc.computeSolvation(positions: pos, Z: Z, natom: Int(natom), charges: charges,
                                        probeRadBohr: probe, offsetBohr: offset, bornScale: scale,
                                        keps: keps, gamma: gamma, gradient: gradient)
        }

        druse_xtb_set_gpu_context(ctx)
    }
}

// Build the lookup table once from the same constants as the double-precision solver.
private let xtbElements = (0...118).map { druse_xtb_pair_parameters(Int32($0)) }

private enum XTBMetalAcceleratorError: Error {
    case missingKernel(String)
}
