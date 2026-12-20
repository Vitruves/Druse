// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Accelerate
import Metal
import simd

// MARK: - QEq Charge Calculator

/// Charge Equilibration method (Rappe & Goddard, J. Phys. Chem., 1991, 95, 3358).
///
/// Off-diagonal interactions use the Klopman–Ohno shielded Coulomb kernel
/// (Klopman, J. Am. Chem. Soc. 1964, 86, 4550; Ohno, Theor. Chim. Acta 1964, 2, 219):
///   J_ij = k / sqrt(r_ij^2 + a_ij^2),  a_ij = k * (1/J_i + 1/J_j) / 2  [Å]
/// with k = e^2/(4πε0) = 14.3996 eV·Å, so J_ij → harmonic mean of J_i, J_j as r → 0
/// and J_ij → k/r at long range. Per-element chi/J are Rappé–Goddard (no hybridization
/// dependence, no charge-dependent hydrogen hardness).
final class QEqChargeCalculator: ChargeCalculator, @unchecked Sendable {

    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private let pipeline: MTLComputePipelineState?

    // MARK: - Rappe-Goddard Parameters (eV)

    /// (chi: electronegativity, J: idempotential / self-Coulomb) per element.
    static let parameters: [Element: (chi: Float, J: Float)] = [
        .H:  (chi: 4.528,  J: 13.890),
        .C:  (chi: 5.343,  J: 10.126),
        .N:  (chi: 6.899,  J: 11.760),
        .O:  (chi: 8.741,  J: 13.364),
        .F:  (chi: 10.874, J: 14.948),
        .P:  (chi: 5.463,  J: 7.733),
        .S:  (chi: 6.928,  J: 8.972),
        .Cl: (chi: 8.564,  J: 9.892),
        .Br: (chi: 7.790,  J: 8.850),
        .I:  (chi: 6.822,  J: 7.524),
        .Zn: (chi: 5.106,  J: 10.59),
        .Fe: (chi: 4.670,  J: 8.860),
        .Mg: (chi: 3.951,  J: 7.335),
        .Ca: (chi: 3.231,  J: 5.710),
        .Mn: (chi: 4.330,  J: 8.440),
    ]

    /// Coulomb constant in eV*Angstrom (e^2 / 4*pi*eps0 in eV*A).
    static let coulombConstant: Float = 14.3996

    // MARK: - Cached GPU State

    private struct GPUContext {
        let queue: MTLCommandQueue
        let pipeline: MTLComputePipelineState
    }

    private static let gpuCacheLock = NSLock()
    private nonisolated(unsafe) static var gpuContextCache: [UInt64: GPUContext] = [:]

    private static func cachedGPUContext(for device: MTLDevice) -> GPUContext? {
        let key = device.registryID
        gpuCacheLock.lock()
        defer { gpuCacheLock.unlock() }
        if let cached = gpuContextCache[key] { return cached }
        guard let q = device.makeCommandQueue(),
              let lib = device.makeDefaultLibrary(),
              let fn = lib.makeFunction(name: "computeQEqMatrix"),
              let pso = try? device.makeComputePipelineState(function: fn) else {
            return nil
        }
        let ctx = GPUContext(queue: q, pipeline: pso)
        gpuContextCache[key] = ctx
        return ctx
    }

    // MARK: - Init

    init(device: MTLDevice? = nil) {
        self.device = device
        if let dev = device, let ctx = Self.cachedGPUContext(for: dev) {
            self.queue = ctx.queue
            self.pipeline = ctx.pipeline
        } else {
            self.queue = nil
            self.pipeline = nil
        }
    }

    // MARK: - ChargeCalculator

    func computeCharges(atoms: [Atom], bonds: [Bond], totalCharge: Int) async throws -> [Float] {
        let n = atoms.count
        guard n >= 2 else { throw ChargeCalculationError.tooFewAtoms }

        // Look up per-atom parameters
        let (chi, J0) = lookupParameters(atoms: atoms)

        // Route to GPU or CPU based on system size
        if n > 256, let device = device, let pipeline = pipeline {
            return try await solveGPU(
                atoms: atoms, chi: chi, J0: J0,
                totalCharge: totalCharge, device: device, pipeline: pipeline
            )
        } else {
            return try solveCPU(atoms: atoms, chi: chi, J0: J0, totalCharge: totalCharge)
        }
    }

    // MARK: - CPU Solve (LAPACK)

    private func solveCPU(
        atoms: [Atom], chi: [Float], J0: [Float], totalCharge: Int
    ) throws -> [Float] {
        let n = atoms.count
        let dim = n + 1

        // Build (N+1)x(N+1) matrix with shielded Coulomb off-diagonals using 4-wide ARM64 NEON
        var A = [Float](repeating: 0.0, count: dim * dim)
        var b = [Float](repeating: 0.0, count: dim)
        var px = [Float](repeating: 0, count: n), py = [Float](repeating: 0, count: n), pz = [Float](repeating: 0, count: n)
        for i in 0..<n { let p = atoms[i].position; px[i] = p.x; py[i] = p.y; pz[i] = p.z }
        druse_neon_qeq_matrix(px, py, pz, J0, chi, n, Self.coulombConstant, Float(totalCharge), &A, &b)

        // Solve symmetric indefinite Ax = b using LAPACK ssysv (Bunch-Kaufman, ~2x faster than sgesv).
        try Self.solveSymmetricIndefinite(matrix: &A, rhs: &b, dim: dim)

        // b[0..<n] = charges, b[n] = equalized electrochemical potential
        return Array(b[0..<n])
    }

    private static func solveSymmetricIndefinite(
        matrix: UnsafeMutablePointer<Float>,
        rhs: UnsafeMutablePointer<Float>,
        dim: Int
    ) throws {
        var uplo: Int8 = Int8(UInt8(ascii: "L"))
        var nLapack = Int32(dim)
        var nrhs = Int32(1)
        var lda = Int32(dim)
        var ipiv = [Int32](repeating: 0, count: dim)
        var ldb = Int32(dim)
        var workQuery: Float = 0
        var lwork = Int32(-1)
        var info = Int32(0)

        ssysv_(&uplo, &nLapack, &nrhs, matrix, &lda, &ipiv, rhs, &ldb, &workQuery, &lwork, &info)
        lwork = max(Int32(workQuery), Int32(dim))
        var work = [Float](repeating: 0, count: Int(lwork))
        ssysv_(&uplo, &nLapack, &nrhs, matrix, &lda, &ipiv, rhs, &ldb, &work, &lwork, &info)

        guard info == 0 else {
            throw ChargeCalculationError.singularMatrix
        }
    }

    // MARK: - GPU Solve

    private func solveGPU(
        atoms: [Atom], chi: [Float], J0: [Float],
        totalCharge: Int, device: MTLDevice, pipeline: MTLComputePipelineState
    ) async throws -> [Float] {
        let n = atoms.count
        let dim = n + 1

        var positions = atoms.map { SIMD3<Float>($0.position) }

        guard let posBuffer = device.makeBuffer(bytes: &positions, length: n * MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared),
              let j0Buffer = device.makeBuffer(bytes: J0, length: n * MemoryLayout<Float>.stride, options: .storageModeShared),
              let chiBuffer = device.makeBuffer(bytes: chi, length: n * MemoryLayout<Float>.stride, options: .storageModeShared),
              let matBuffer = device.makeBuffer(length: dim * dim * MemoryLayout<Float>.stride, options: .storageModeShared),
              let rhsBuffer = device.makeBuffer(length: dim * MemoryLayout<Float>.stride, options: .storageModeShared)
        else {
            return try solveCPU(atoms: atoms, chi: chi, J0: J0, totalCharge: totalCharge)
        }

        var atomCount = UInt32(n)
        var totalChargeF = Float(totalCharge)

        guard let queue = self.queue,
              let cmdBuffer = queue.makeCommandBuffer(),
              let encoder = cmdBuffer.makeComputeCommandEncoder()
        else {
            return try solveCPU(atoms: atoms, chi: chi, J0: J0, totalCharge: totalCharge)
        }

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(posBuffer, offset: 0, index: 0)
        encoder.setBuffer(j0Buffer, offset: 0, index: 1)
        encoder.setBuffer(chiBuffer, offset: 0, index: 2)
        encoder.setBuffer(matBuffer, offset: 0, index: 3)
        encoder.setBuffer(rhsBuffer, offset: 0, index: 4)
        encoder.setBytes(&atomCount, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&totalChargeF, length: MemoryLayout<Float>.stride, index: 6)

        let gridSize = MTLSize(width: dim, height: dim, depth: 1)
        let threadGroupSize = MTLSize(
            width: min(16, pipeline.maxTotalThreadsPerThreadgroup),
            height: min(16, pipeline.maxTotalThreadsPerThreadgroup / 16),
            depth: 1
        )
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadGroupSize)
        encoder.endEncoding()
        cmdBuffer.commit()
        await cmdBuffer.completed()
        guard cmdBuffer.status == .completed else {
            return try solveCPU(atoms: atoms, chi: chi, J0: J0, totalCharge: totalCharge)
        }

        // Solve symmetric indefinite Ax = b in place on shared unified-memory buffers.
        let matPtr = matBuffer.contents().bindMemory(to: Float.self, capacity: dim * dim)
        let rhsPtr = rhsBuffer.contents().bindMemory(to: Float.self, capacity: dim)

        try Self.solveSymmetricIndefinite(matrix: matPtr, rhs: rhsPtr, dim: dim)

        return Array(UnsafeBufferPointer(start: rhsPtr, count: n))
    }

    // MARK: - Parameter Lookup

    /// Look up chi and J0 for each atom. Falls back to carbon-like values for unknown elements.
    func lookupParameters(atoms: [Atom]) -> (chi: [Float], J0: [Float]) {
        var chi = [Float](repeating: 0.0, count: atoms.count)
        var J0 = [Float](repeating: 0.0, count: atoms.count)

        for i in 0..<atoms.count {
            if let params = Self.parameters[atoms[i].element] {
                chi[i] = params.chi
                J0[i] = params.J
            } else {
                // Fallback: use rough electronegativity estimates
                let fallback = Self.fallbackParameters(for: atoms[i].element)
                chi[i] = fallback.chi
                J0[i] = fallback.J
            }
        }

        return (chi, J0)
    }

    /// Fallback parameters for elements not in the Rappe-Goddard table.
    private static func fallbackParameters(for element: Element) -> (chi: Float, J: Float) {
        switch element {
        case .Li: return (chi: 3.006, J: 4.772)
        case .Be: return (chi: 4.900, J: 6.840)
        case .B:  return (chi: 4.290, J: 8.298)
        case .Na: return (chi: 2.843, J: 4.592)
        case .Al: return (chi: 3.230, J: 5.383)
        case .Si: return (chi: 4.168, J: 6.768)
        case .K:  return (chi: 2.421, J: 3.840)
        case .Sc: return (chi: 3.395, J: 6.206)
        case .Ti: return (chi: 3.470, J: 6.820)
        case .V:  return (chi: 3.650, J: 6.740)
        case .Cr: return (chi: 3.720, J: 6.766)
        case .Co: return (chi: 4.105, J: 7.860)
        case .Ni: return (chi: 4.015, J: 7.635)
        case .Cu: return (chi: 4.480, J: 7.726)
        case .Ga: return (chi: 3.200, J: 5.670)
        case .Ge: return (chi: 4.600, J: 7.252)
        case .As: return (chi: 5.300, J: 8.298)
        case .Se: return (chi: 5.890, J: 7.680)
        case .Kr: return (chi: 7.600, J: 13.99)
        case .He: return (chi: 12.30, J: 24.59)
        case .Ne: return (chi: 10.80, J: 21.56)
        case .Ar: return (chi: 7.700, J: 15.76)
        default:
            return (chi: 5.0, J: 10.0)
        }
    }
}
