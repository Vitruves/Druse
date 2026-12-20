// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

// MARK: - Charge Calculator Protocol

/// Protocol for computing partial atomic charges on a molecular system.
protocol ChargeCalculator: Sendable {
    /// Compute partial atomic charges. Returns one charge per atom.
    func computeCharges(
        atoms: [Atom],
        bonds: [Bond],
        totalCharge: Int
    ) async throws -> [Float]
}

// MARK: - Errors

enum ChargeCalculationError: Error, LocalizedError {
    case tooFewAtoms
    case singularMatrix
    case convergenceFailed(iterations: Int)
    case methodUnavailable(String)

    var errorDescription: String? {
        switch self {
        case .tooFewAtoms:
            return "Too few atoms for charge calculation"
        case .singularMatrix:
            return "Singular matrix in charge solver"
        case .convergenceFailed(let n):
            return "Charge calculation did not converge after \(n) iterations"
        case .methodUnavailable(let m):
            return "\(m) is not available"
        }
    }
}

// MARK: - Factory

/// Factory for creating charge calculators.
enum ChargeCalculatorFactory {
    static func calculator(for method: ChargeMethod, device: MTLDevice? = nil) -> ChargeCalculator {
        switch method {
        case .gasteiger: return GasteigerChargeCalculator(device: device)
        case .eem:       return EEMChargeCalculator(device: device)
        case .qeq:       return QEqChargeCalculator(device: device)
        case .xtb:       return XTBChargeCalculator()
        }
    }
}

// MARK: - Gasteiger (Native Metal + RDKit CPU reference/fallback)

struct GasteigerChargeCalculator: ChargeCalculator {
    let device: MTLDevice?

    init(device: MTLDevice? = nil) {
        self.device = device
    }

    func computeCharges(atoms: [Atom], bonds: [Bond], totalCharge: Int) async throws -> [Float] {
        // Use native Metal Gasteiger for large molecular graphs (>= 512 atoms, e.g. proteins),
        // keeping RDKit druse_gasteiger_charges as exact reference and fallback for small/exotic graphs.
        if atoms.count >= 512,
           let gpuDevice = device ?? MTLCreateSystemDefaultDevice(),
           let gpuCharges = Self.computeChargesGPU(atoms: atoms, bonds: bonds, device: gpuDevice) {
            return gpuCharges
        }
        return try Self.computeChargesCPU(atoms: atoms, bonds: bonds)
    }

    /// Reference RDKit Gasteiger-Marsili CPU implementation (`druse_gasteiger_charges`).
    static func computeChargesCPU(atoms: [Atom], bonds: [Bond]) throws -> [Float] {
        let elements = atoms.map { Int32($0.element.rawValue) }
        let formal = atoms.map { Int32($0.formalCharge) }
        let edges = bonds.map {
            DruseBond(atom1: Int32($0.atomIndex1), atom2: Int32($0.atomIndex2), order: Int32($0.order.rawValue))
        }
        var charges = [Float](repeating: 0, count: atoms.count)
        guard druse_gasteiger_charges(elements, formal, Int32(elements.count), edges, Int32(edges.count), &charges) else {
            throw ChargeCalculationError.methodUnavailable("Gasteiger for this molecular graph")
        }
        return charges
    }

    // MARK: - Cached Metal Pipelines

    private struct GPUContext {
        let queue: MTLCommandQueue
        let chiPipeline: MTLComputePipelineState
        let transferPipeline: MTLComputePipelineState
        let finalizePipeline: MTLComputePipelineState
    }

    private static let gpuLock = NSLock()
    private nonisolated(unsafe) static var gpuCache: [UInt64: GPUContext] = [:]

    private static func gpuContext(for device: MTLDevice) -> GPUContext? {
        let key = device.registryID
        gpuLock.lock()
        defer { gpuLock.unlock() }
        if let cached = gpuCache[key] { return cached }
        guard let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let chiFn = library.makeFunction(name: "computeGasteigerChi"),
              let trFn = library.makeFunction(name: "applyGasteigerTransfer"),
              let finFn = library.makeFunction(name: "finalizeGasteigerCharges"),
              let chiPipe = try? device.makeComputePipelineState(function: chiFn),
              let trPipe = try? device.makeComputePipelineState(function: trFn),
              let finPipe = try? device.makeComputePipelineState(function: finFn) else {
            return nil
        }
        let ctx = GPUContext(queue: queue, chiPipeline: chiPipe, transferPipeline: trPipe, finalizePipeline: finPipe)
        gpuCache[key] = ctx
        return ctx
    }

    private static func isMetalElement(_ z: Int) -> Bool {
        z == 11 || z == 12 || (z >= 19 && z <= 30)
    }

    // Hybridization codes: 0=H(*), 1=sp3, 2=sp2, 3=sp, 4=so2
    private static func gasteigerABC(z: Int, mode: UInt8) -> (Float, Float, Float)? {
        switch z {
        case 1:  return (7.17, 6.24, -0.56)
        case 5:  return mode == 2 ? (6.420, 6.807, 1.322) : (5.980, 6.820, 1.605)
        case 6:
            if mode == 3 { return (10.39, 9.45, 0.73) }
            if mode == 2 { return (8.79, 9.32, 1.51) }
            return (7.98, 9.18, 1.88)
        case 7:
            if mode == 3 { return (15.68, 11.7, -0.27) }
            if mode == 2 { return (12.87, 11.15, 0.85) }
            return (11.54, 10.82, 1.36)
        case 8:
            return mode == 2 ? (17.07, 13.79, 0.47) : (14.18, 12.92, 1.39)
        case 9:  return (14.66, 13.85, 2.31)
        case 14:
            if mode == 3 { return (9.065, 7.027, -0.002) }
            if mode == 2 { return (7.905, 6.748, 0.443) }
            return (7.300, 6.567, 0.657)
        case 15: return mode == 2 ? (9.665, 8.530, 0.735) : (8.90, 8.24, 0.96)
        case 16:
            if mode == 4 { return (12.00, 10.81, 1.20) }
            if mode == 2 { return (10.88, 9.49, 1.33) }
            return (10.14, 9.13, 1.38)
        case 17: return (11.00, 9.69, 1.35)
        case 35: return (10.08, 8.47, 1.16)
        case 53: return (9.90, 7.96, 0.96)
        default: return nil
        }
    }

    private static func defaultValence(z: Int, formalCharge fc: Int, explicitOrderHalf: Int) -> Int? {
        // Standard RDKit default valences for organic elements (in full bond-order units)
        switch z {
        case 1: return max(0, 1 + fc)
        case 5: return max(0, 3 - fc)
        case 6: return max(0, 4 - abs(fc))
        case 7: return max(0, 3 + fc)
        case 8: return max(0, 2 + fc)
        case 9, 17, 35, 53: return max(0, 1 + fc)
        case 14: return max(0, 4 - abs(fc))
        case 15:
            let cur = (explicitOrderHalf + 1) / 2
            if cur <= 3 + fc { return max(0, 3 + fc) }
            return max(0, 5 + fc)
        case 16:
            let cur = (explicitOrderHalf + 1) / 2
            if cur <= 2 + fc { return max(0, 2 + fc) }
            if cur <= 4 + fc { return max(0, 4 + fc) }
            return max(0, 6 + fc)
        default: return nil
        }
    }

    /// Native Metal Gasteiger-Marsili (12 iterations) matching RDKit `computeGasteigerCharges`.
    /// Returns `nil` if Metal is unavailable or the molecular graph contains exotic elements/valences
    /// that require RDKit sanitization fallback.
    static func computeChargesGPU(atoms: [Atom], bonds: [Bond], device: MTLDevice) -> [Float]? {
        let n = atoms.count
        guard n > 0, let ctx = gpuContext(for: device) else { return nil }

        // Extract atomic numbers & formal charges
        var zArr = [Int](repeating: 0, count: n)
        var fcArr = [Int](repeating: 0, count: n)
        for i in 0..<n {
            zArr[i] = atoms[i].element.rawValue
            fcArr[i] = atoms[i].formalCharge
        }

        // Pass 1: count covalent degree per atom (skipping metal coordination bonds, matching druse_core_io.cpp)
        var degree = [UInt32](repeating: 0, count: n)
        var totalHalfEdges = 0
        for b in bonds {
            let u = b.atomIndex1, v = b.atomIndex2
            guard u >= 0, u < n, v >= 0, v < n, u != v else { return nil }
            if isMetalElement(zArr[u]) || isMetalElement(zArr[v]) { continue }
            degree[u] &+= 1
            degree[v] &+= 1
            totalHalfEdges += 2
        }

        // Prefix sum for CSR offsets
        var nbrStart = [UInt32](repeating: 0, count: n)
        var running: UInt32 = 0
        for i in 0..<n {
            nbrStart[i] = running
            running &+= degree[i]
        }

        // Pass 2: fill CSR neighbor indices & bond orders (in half-units: 2=single, 3=aromatic, 4=double, 6=triple)
        var cursor = nbrStart
        var nbrIndices = [UInt32](repeating: 0, count: max(totalHalfEdges, 1))
        var nbrOrderHalf = [UInt8](repeating: 0, count: max(totalHalfEdges, 1))
        for b in bonds {
            let u = b.atomIndex1, v = b.atomIndex2
            if isMetalElement(zArr[u]) || isMetalElement(zArr[v]) { continue }
            let orderHalf: UInt8
            switch b.order {
            case .single:   orderHalf = 2
            case .double:   orderHalf = 4
            case .triple:   orderHalf = 6
            case .aromatic: orderHalf = 3
            }
            let pu = Int(cursor[u]); cursor[u] = UInt32(pu + 1)
            nbrIndices[pu] = UInt32(v); nbrOrderHalf[pu] = orderHalf
            let pv = Int(cursor[v]); cursor[v] = UInt32(pv + 1)
            nbrIndices[pv] = UInt32(u); nbrOrderHalf[pv] = orderHalf
        }

        // Hybridization & implicit H perception
        var hyb = [UInt8](repeating: 1, count: n) // 0=H, 1=sp3, 2=sp2, 3=sp, 4=so2
        var implicitH = [UInt32](repeating: 0, count: n)

        for i in 0..<n {
            let z = zArr[i]
            let deg = Int(degree[i])
            if deg == 0 {
                hyb[i] = (z == 1) ? 0 : 1
                continue
            }
            if z == 1 {
                hyb[i] = 0
                continue
            }
            let start = Int(nbrStart[i])
            let end = start + deg
            var maxOrder: UInt8 = 0
            var numDouble = 0
            var numDoubleO = 0
            var hasAromatic = false
            var sumOrderHalf = 0
            for e in start..<end {
                let oh = nbrOrderHalf[e]
                sumOrderHalf += Int(oh)
                if oh > maxOrder { maxOrder = oh }
                if oh == 4 {
                    numDouble += 1
                    if zArr[Int(nbrIndices[e])] == 8 { numDoubleO += 1 }
                } else if oh == 3 {
                    hasAromatic = true
                }
            }
            if z == 16 && numDoubleO >= 2 {
                hyb[i] = 4 // so2
            } else if maxOrder >= 6 || numDouble >= 2 {
                hyb[i] = 3 // sp
            } else if maxOrder >= 3 {
                hyb[i] = 2 // sp2
            } else {
                hyb[i] = 1 // sp3
            }

            guard let targetVal = defaultValence(z: z, formalCharge: fcArr[i], explicitOrderHalf: sumOrderHalf) else {
                return nil
            }
            let curVal = (sumOrderHalf + 1) / 2
            let imp = max(0, targetVal - curVal)
            if hasAromatic && imp > 0 {
                // Let RDKit handle Kekulization/implicit-H counts on incomplete aromatic graphs
                return nil
            }
            implicitH[i] = UInt32(imp)
        }

        // Conjugation promotion (RDKit setHybridization): lone-pair N/O/S single-bonded to sp2/sp center -> sp2
        var hybPromoted = hyb
        for i in 0..<n {
            guard hyb[i] == 1 else { continue }
            let z = zArr[i]
            let totalDeg = Int(degree[i]) + Int(implicitH[i])
            let fc = fcArr[i]
            let hasLonePair = (z == 7 && totalDeg <= 3 && fc <= 0) ||
                              ((z == 8 || z == 16) && totalDeg <= 2 && fc <= 0)
            guard hasLonePair else { continue }
            let start = Int(nbrStart[i])
            let end = start + Int(degree[i])
            for e in start..<end {
                let nb = Int(nbrIndices[e])
                let nbZ = zArr[nb]
                if (hyb[nb] == 2 || hyb[nb] == 3) && (nbZ == 6 || nbZ == 7 || nbZ == 15 || nbZ == 16) {
                    hybPromoted[i] = 2
                    break
                }
            }
        }
        hyb = hybPromoted

        // RDKit formal charge splitting across conjugated sp2 equivalents (e.g., COO-, ARG+, HIS+)
        var initCharges = [Float](repeating: 0, count: n)
        for i in 0..<n { initCharges[i] = Float(fcArr[i]) }
        for nb in 0..<n where hyb[nb] == 2 {
            let start = Int(nbrStart[nb])
            let end = start + Int(degree[nb])
            for e in start..<end {
                let i = Int(nbrIndices[e])
                let fc = fcArr[i]
                guard fc != 0, hyb[i] == 2 else { continue }
                let degI = degree[i] &+ implicitH[i]
                let zI = zArr[i]
                var equivCount = 0
                var allOthersNeutral = true
                for e2 in start..<end {
                    let o = Int(nbrIndices[e2])
                    if zArr[o] == zI && hyb[o] == 2 && (degree[o] &+ implicitH[o]) == degI {
                        equivCount += 1
                        if o != i && fcArr[o] != 0 { allOthersNeutral = false }
                    }
                }
                if equivCount > 1 && allOthersNeutral {
                    let share = Float(fc) / Float(equivCount)
                    for e2 in start..<end {
                        let o = Int(nbrIndices[e2])
                        if zArr[o] == zI && hyb[o] == 2 && (degree[o] &+ implicitH[o]) == degI {
                            initCharges[o] = share
                        }
                    }
                }
            }
        }

        // Build per-atom GPU parameters
        var atomParams = [GasteigerAtomParams]()
        atomParams.reserveCapacity(n)
        var anyImplicitH = false
        for i in 0..<n {
            if degree[i] == 0 {
                // Disconnected atom / metal ion keeps its formal charge untouched
                atomParams.append(GasteigerAtomParams(
                    a: 0, b: 0, c: 0, ionX: 0,
                    nbrStart: nbrStart[i], nbrCount: 0, implicitH: 0, _pad0: 0
                ))
                continue
            }
            guard let (a, b, c) = gasteigerABC(z: zArr[i], mode: hyb[i]) else {
                return nil
            }
            let ionX: Float = (zArr[i] == 1) ? 20.02 : (a + b + c)
            let imp = implicitH[i]
            if imp > 0 { anyImplicitH = true }
            atomParams.append(GasteigerAtomParams(
                a: a, b: b, c: c, ionX: ionX,
                nbrStart: nbrStart[i], nbrCount: degree[i], implicitH: imp, _pad0: 0
            ))
        }

        // Upload buffers & encode all 12 Gasteiger iterations in a single GPU command buffer
        var hCharges = [Float](repeating: 0, count: n)
        guard let paramBuf = device.makeBuffer(
                bytes: &atomParams,
                length: n * MemoryLayout<GasteigerAtomParams>.stride,
                options: .storageModeShared),
              let nbrBuf = device.makeBuffer(
                bytes: &nbrIndices,
                length: nbrIndices.count * MemoryLayout<UInt32>.stride,
                options: .storageModeShared),
              let chargeBuf = device.makeBuffer(
                bytes: &initCharges,
                length: n * MemoryLayout<Float>.stride,
                options: .storageModeShared),
              let hChargeBuf = device.makeBuffer(
                bytes: &hCharges,
                length: n * MemoryLayout<Float>.stride,
                options: .storageModeShared),
              let chiBuf = device.makeBuffer(
                length: n * MemoryLayout<Float>.stride,
                options: .storageModeShared),
              let cmdBuf = ctx.queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else {
            return nil
        }

        let tgWidth = min(256, ctx.chiPipeline.maxTotalThreadsPerThreadgroup, ctx.transferPipeline.maxTotalThreadsPerThreadgroup)
        let tgCount = (n + tgWidth - 1) / tgWidth
        let gridSize = MTLSize(width: tgCount, height: 1, depth: 1)
        let tgSize = MTLSize(width: tgWidth, height: 1, depth: 1)

        var damp: Float = 1.0
        for _ in 0..<12 {
            damp *= 0.5
            var step = GasteigerStepParams(numAtoms: UInt32(n), damp: damp, _pad0: 0, _pad1: 0)

            enc.setComputePipelineState(ctx.chiPipeline)
            enc.setBuffer(paramBuf, offset: 0, index: 0)
            enc.setBuffer(chargeBuf, offset: 0, index: 1)
            enc.setBuffer(chiBuf, offset: 0, index: 2)
            enc.setBytes(&step, length: MemoryLayout<GasteigerStepParams>.stride, index: 3)
            enc.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize)

            enc.setComputePipelineState(ctx.transferPipeline)
            enc.setBuffer(paramBuf, offset: 0, index: 0)
            enc.setBuffer(nbrBuf, offset: 0, index: 1)
            enc.setBuffer(chiBuf, offset: 0, index: 2)
            enc.setBuffer(chargeBuf, offset: 0, index: 3)
            enc.setBuffer(hChargeBuf, offset: 0, index: 4)
            enc.setBytes(&step, length: MemoryLayout<GasteigerStepParams>.stride, index: 5)
            enc.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize)
        }

        if anyImplicitH {
            var step = GasteigerStepParams(numAtoms: UInt32(n), damp: 0, _pad0: 0, _pad1: 0)
            enc.setComputePipelineState(ctx.finalizePipeline)
            enc.setBuffer(paramBuf, offset: 0, index: 0)
            enc.setBuffer(chargeBuf, offset: 0, index: 1)
            enc.setBuffer(hChargeBuf, offset: 0, index: 2)
            enc.setBytes(&step, length: MemoryLayout<GasteigerStepParams>.stride, index: 3)
            enc.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize)
        }

        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else { return nil }

        let ptr = chargeBuf.contents().bindMemory(to: Float.self, capacity: n)
        let result = Array(UnsafeBufferPointer(start: ptr, count: n))
        guard result.allSatisfy(\.isFinite) else { return nil }
        return result
    }
}

// MARK: - xTB (GFN2-xTB via C bridge)

/// GFN2-xTB semi-empirical charge calculator.
/// Calls through to the C API in druse_xtb.h for Mulliken partial charges.
struct XTBChargeCalculator: ChargeCalculator {
    func computeCharges(atoms: [Atom], bonds: [Bond], totalCharge: Int) async throws -> [Float] {
        guard druse_xtb_available() else {
            throw ChargeCalculationError.methodUnavailable("GFN2-xTB")
        }

        let n = atoms.count
        guard n >= 2 else { throw ChargeCalculationError.tooFewAtoms }

        await XTBMetalAccelerator.prepare(atomCount: n)

        // Prepare position array (x0,y0,z0,x1,y1,z1,...)
        var positions = [Float](repeating: 0, count: n * 3)
        var atomicNumbers = [Int32](repeating: 0, count: n)
        for i in 0..<n {
            positions[i * 3]     = atoms[i].position.x
            positions[i * 3 + 1] = atoms[i].position.y
            positions[i * 3 + 2] = atoms[i].position.z
            atomicNumbers[i] = Int32(atoms[i].element.rawValue)
        }

        // Run on background thread (xTB can take ~100ms for large molecules)
        return try await Task.detached(priority: .userInitiated) {
            guard let result = druse_xtb_compute_charges(
                &positions, &atomicNumbers, Int32(n), Int32(totalCharge), 50
            ) else {
                throw ChargeCalculationError.convergenceFailed(iterations: 50)
            }
            defer { druse_xtb_free_result(result) }

            guard result.pointee.success else {
                let msg = withUnsafePointer(to: result.pointee.errorMessage) { ptr in
                    ptr.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
                }
                throw ChargeCalculationError.methodUnavailable(msg)
            }

            guard result.pointee.converged else {
                throw ChargeCalculationError.convergenceFailed(iterations: Int(result.pointee.scfIterations))
            }

            let charges = Array(UnsafeBufferPointer(start: result.pointee.charges, count: n))
            return charges
        }.value
    }
}
