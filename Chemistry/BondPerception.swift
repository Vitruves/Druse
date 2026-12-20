// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

enum BondPerception {

    /// Infer bonds from 3D coordinates using covalent radii and spatial hashing.
    /// Uses native Metal spatial-grid kernel for large structures (>= 2000 atoms),
    /// keeping `perceiveBondsCPU` as exact reference and fallback.
    static func perceiveBonds(
        in atoms: [Atom],
        tolerance: Float = 1.3,
        minDistance: Float = 0.4,
        useGPU: Bool = true
    ) -> [Bond] {
        guard atoms.count > 1 else {
            Task { @MainActor in ActivityLog.shared.debug("[Prep] Bond perception skipped: \(atoms.count) atom(s)", category: .prep) }
            return []
        }

        if useGPU,
           atoms.count >= 2000,
           let gpuBonds = perceiveBondsGPU(in: atoms, tolerance: tolerance, minDistance: minDistance) {
            Task { @MainActor in ActivityLog.shared.debug("[Prep] Bond perception (Metal): \(gpuBonds.count) bonds from \(atoms.count) atoms", category: .prep) }
            return gpuBonds
        }

        return perceiveBondsCPU(in: atoms, tolerance: tolerance, minDistance: minDistance)
    }

    /// Reference CPU spatial-grid bond perception (Flat CSR 3D grid + 4-wide ARM64 NEON, zero sqrt).
    static func perceiveBondsCPU(
        in atoms: [Atom],
        tolerance: Float = 1.3,
        minDistance: Float = 0.4
    ) -> [Bond] {
        let n = atoms.count
        guard n > 1 else { return [] }

        var ax = [Float](repeating: 0, count: n)
        var ay = [Float](repeating: 0, count: n)
        var az = [Float](repeating: 0, count: n)
        var covR = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let p = atoms[i].position
            ax[i] = p.x; ay[i] = p.y; az[i] = p.z
            covR[i] = atoms[i].element.covalentRadius
        }

        var cap = max(64, n * 6)
        var outA = [Int32](repeating: 0, count: cap)
        var outB = [Int32](repeating: 0, count: cap)
        var count = druse_neon_perceive_bonds(ax, ay, az, covR, n, tolerance, minDistance, &outA, &outB, cap)
        if count > cap {
            cap = count
            outA = [Int32](repeating: 0, count: cap)
            outB = [Int32](repeating: 0, count: cap)
            count = druse_neon_perceive_bonds(ax, ay, az, covR, n, tolerance, minDistance, &outA, &outB, cap)
        }

        var bonds: [Bond] = []
        bonds.reserveCapacity(count)
        for k in 0..<count {
            bonds.append(Bond(id: k, atomIndex1: Int(outA[k]), atomIndex2: Int(outB[k])))
        }

        Task { @MainActor in ActivityLog.shared.debug("[Prep] Bond perception: \(bonds.count) bonds from \(atoms.count) atoms", category: .prep) }
        return bonds
    }

    // MARK: - Native Metal Spatial-Grid Bond Perception

    private struct GPUContext {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pipeline: MTLComputePipelineState
    }

    private static let gpuLock = NSLock()
    private nonisolated(unsafe) static var cachedGPU: GPUContext?
    private nonisolated(unsafe) static var gpuInitialized = false

    private static func gpuContext() -> GPUContext? {
        gpuLock.lock()
        defer { gpuLock.unlock() }
        if gpuInitialized { return cachedGPU }
        gpuInitialized = true
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let fn = library.makeFunction(name: "perceiveBondsSpatial"),
              let pipeline = try? device.makeComputePipelineState(function: fn) else {
            return nil
        }
        let ctx = GPUContext(device: device, queue: queue, pipeline: pipeline)
        cachedGPU = ctx
        return ctx
    }

    static func perceiveBondsGPU(
        in atoms: [Atom],
        tolerance: Float = 1.3,
        minDistance: Float = 0.4
    ) -> [Bond]? {
        guard let gpu = gpuContext() else { return nil }

        var rawAtoms = [BondPerceptionAtom]()
        rawAtoms.reserveCapacity(atoms.count)
        var minP = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxP = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var maxCovRad: Float = 0

        for (i, atom) in atoms.enumerated() where isFinite(atom.position) {
            let p = atom.position
            let r = atom.element.covalentRadius
            minP = simd_min(minP, p)
            maxP = simd_max(maxP, p)
            if r > maxCovRad { maxCovRad = r }
            rawAtoms.append(BondPerceptionAtom(
                position: p,
                covalentRadius: r,
                originalIndex: UInt32(i),
                _pad0: 0, _pad1: 0, _pad2: 0
            ))
        }

        let n = rawAtoms.count
        guard n > 1 else { return [] }

        var cellSize: Float = max(5.0, maxCovRad * 2.0 * tolerance + 0.05)
        let origin = minP - SIMD3<Float>(repeating: 0.5)
        let extent = (maxP - origin) + SIMD3<Float>(repeating: 0.5)
        let maxCells: Double = 2_000_000
        let rawVol = Double(max(extent.x, 1)) * Double(max(extent.y, 1)) * Double(max(extent.z, 1))
        if rawVol / pow(Double(cellSize), 3) > maxCells {
            cellSize = max(cellSize, Float(cbrt(rawVol / maxCells)) * 1.05)
        }
        let invCellSize: Float = 1.0 / cellSize
        let nx = max(1, Int(ceilf(extent.x * invCellSize)))
        let ny = max(1, Int(ceilf(extent.y * invCellSize)))
        let nz = max(1, Int(ceilf(extent.z * invCellSize)))
        let numCells = nx * ny * nz

        var cellCounts = [UInt32](repeating: 0, count: numCells)
        var atomCell = [Int](repeating: 0, count: n)
        for i in 0..<n {
            let rel = (rawAtoms[i].position - origin) * invCellSize
            let cx = min(nx - 1, max(0, Int(floorf(rel.x))))
            let cy = min(ny - 1, max(0, Int(floorf(rel.y))))
            let cz = min(nz - 1, max(0, Int(floorf(rel.z))))
            let ci = (cz * ny + cy) * nx + cx
            atomCell[i] = ci
            cellCounts[ci] &+= 1
        }

        var cellStarts = [UInt32](repeating: 0, count: numCells)
        var running: UInt32 = 0
        for c in 0..<numCells {
            cellStarts[c] = running
            running &+= cellCounts[c]
        }

        var cursor = cellStarts
        var sortedAtoms = [BondPerceptionAtom](repeating: rawAtoms[0], count: n)
        for i in 0..<n {
            let ci = atomCell[i]
            let dst = Int(cursor[ci])
            var a = rawAtoms[i]
            a._pad0 = UInt32(ci) // exact CPU cell index for GPU half-stencil parity
            sortedAtoms[dst] = a
            cursor[ci] = UInt32(dst + 1)
        }

        guard let atomBuf = gpu.device.makeBuffer(
                bytes: &sortedAtoms,
                length: n * MemoryLayout<BondPerceptionAtom>.stride,
                options: .storageModeShared),
              let startBuf = gpu.device.makeBuffer(
                bytes: &cellStarts,
                length: numCells * MemoryLayout<UInt32>.stride,
                options: .storageModeShared),
              let countBuf = gpu.device.makeBuffer(
                bytes: &cellCounts,
                length: numCells * MemoryLayout<UInt32>.stride,
                options: .storageModeShared),
              let counterBuf = gpu.device.makeBuffer(
                length: MemoryLayout<UInt32>.stride,
                options: .storageModeShared) else {
            return nil
        }

        var maxBonds = max(n * 4, 4096)
        let tgWidth = min(256, gpu.pipeline.maxTotalThreadsPerThreadgroup)
        let tgCount = (n + tgWidth - 1) / tgWidth

        for attempt in 0..<2 {
            counterBuf.contents().storeBytes(of: UInt32(0), as: UInt32.self)
            guard let bondBuf = gpu.device.makeBuffer(
                    length: maxBonds * MemoryLayout<BondPerceptionPair>.stride,
                    options: .storageModeShared),
                  let cmdBuf = gpu.queue.makeCommandBuffer(),
                  let enc = cmdBuf.makeComputeCommandEncoder() else {
                return nil
            }

            var params = BondPerceptionParams(
                numAtoms: UInt32(n),
                tolerance: tolerance,
                minDistSq: minDistance * minDistance,
                invCellSize: invCellSize,
                gridOrigin: origin,
                maxBonds: UInt32(maxBonds),
                gridDims: SIMD3<UInt32>(UInt32(nx), UInt32(ny), UInt32(nz)),
                numCells: UInt32(numCells)
            )

            enc.setComputePipelineState(gpu.pipeline)
            enc.setBuffer(atomBuf, offset: 0, index: 0)
            enc.setBuffer(startBuf, offset: 0, index: 1)
            enc.setBuffer(countBuf, offset: 0, index: 2)
            enc.setBuffer(bondBuf, offset: 0, index: 3)
            enc.setBuffer(counterBuf, offset: 0, index: 4)
            enc.setBytes(&params, length: MemoryLayout<BondPerceptionParams>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: tgCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
            )
            enc.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            guard cmdBuf.status == .completed else { return nil }

            let totalFound = Int(counterBuf.contents().load(as: UInt32.self))
            if totalFound > maxBonds {
                if attempt == 0 {
                    maxBonds = totalFound + 256
                    continue
                }
                return nil
            }

            let pairPtr = bondBuf.contents().bindMemory(to: BondPerceptionPair.self, capacity: totalFound)
            // Sort packed (atom1, atom2) keys for deterministic bond ordering matching CPU
            var packed = [UInt64]()
            packed.reserveCapacity(totalFound)
            for k in 0..<totalFound {
                let p = pairPtr[k]
                packed.append((UInt64(p.atomIndex1) << 32) | UInt64(p.atomIndex2))
            }
            packed.sort()

            var bonds = [Bond]()
            bonds.reserveCapacity(totalFound)
            for (idx, key) in packed.enumerated() {
                bonds.append(Bond(
                    id: idx,
                    atomIndex1: Int(key >> 32),
                    atomIndex2: Int(key & 0xFFFF_FFFF)
                ))
            }
            return bonds
        }
        return nil
    }

    private static func isFinite(_ p: SIMD3<Float>) -> Bool {
        p.x.isFinite && p.y.isFinite && p.z.isFinite
    }

    private static func cellCoord(_ position: SIMD3<Float>, cellSize: Float) -> SIMD3<Int32> {
        SIMD3<Int32>(
            Int32(floorf(position.x / cellSize)),
            Int32(floorf(position.y / cellSize)),
            Int32(floorf(position.z / cellSize))
        )
    }
}
