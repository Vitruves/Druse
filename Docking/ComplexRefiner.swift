// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

// MARK: - Complex Refinement Result

struct ComplexRefinementOutput: Sendable {
    let converged: Bool
    let iterations: Int
    let finalTotalEnergy: Float
    let initialTotalEnergy: Float
    let gradientNorm: Float
    let refinedLigandPositions: [SIMD3<Float>]
    let refinedPocketPositions: [SIMD3<Float>]
    let proteinAtomIndexMap: [Int]
    // Thermodynamic binding cycle decomposition (complex - receptor - ligand)
    let deltaElec: Float
    let deltaGB: Float
    let deltaVdw: Float
    let deltaSA: Float
    let ligandStrain: Float
    let gbwsaScore: Float
}

struct ComplexEnergyEval: Sendable {
    let total: Float
    let bond: Float
    let angle: Float
    let torsion: Float
    let tether: Float
    let vdw: Float
    let elec: Float
    let gb: Float
    let sa: Float
    let gradients: [SIMD3<Float>]
}

struct ComplexMDTrajectoryOutput: Sendable {
    let frameTimesPs: [Float]
    let frameEnergiesKcal: [Float]
    let ligandTrajectory: [[SIMD3<Float>]]
}

// MARK: - Metal Joint Complex Refiner & GBVI/WSA Scorer

final class ComplexRefiner: @unchecked Sendable {

    let device: MTLDevice
    let commandQueue: MTLCommandQueue

    private let bornRadiiPipeline: MTLComputePipelineState
    private let nonbondedGBPipeline: MTLComputePipelineState
    private let bornChainPipeline: MTLComputePipelineState
    private let zeroBondedPipeline: MTLComputePipelineState
    private let bondedTermsPipeline: MTLComputePipelineState
    private let combineGradPipeline: MTLComputePipelineState
    private let mdInitVelPipeline: MTLComputePipelineState
    private let mdStaticBornPipeline: MTLComputePipelineState
    private let mdBornRadiiPipeline: MTLComputePipelineState
    private let mdNonbondedPipeline: MTLComputePipelineState
    private let mdBornChainPipeline: MTLComputePipelineState
    private let mdCombineKickBPipeline: MTLComputePipelineState
    private let mdBaoaPipeline: MTLComputePipelineState
    private let mdFusedPipeline: MTLComputePipelineState

    private struct GPUContext {
        let commandQueue: MTLCommandQueue
        let bornRadiiPipeline: MTLComputePipelineState
        let nonbondedGBPipeline: MTLComputePipelineState
        let bornChainPipeline: MTLComputePipelineState
        let zeroBondedPipeline: MTLComputePipelineState
        let bondedTermsPipeline: MTLComputePipelineState
        let combineGradPipeline: MTLComputePipelineState
        let mdInitVelPipeline: MTLComputePipelineState
        let mdStaticBornPipeline: MTLComputePipelineState
        let mdBornRadiiPipeline: MTLComputePipelineState
        let mdNonbondedPipeline: MTLComputePipelineState
        let mdBornChainPipeline: MTLComputePipelineState
        let mdCombineKickBPipeline: MTLComputePipelineState
        let mdBaoaPipeline: MTLComputePipelineState
        let mdFusedPipeline: MTLComputePipelineState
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
              let f1 = library.makeFunction(name: "computeBornRadiiKernel"),
              let f2 = library.makeFunction(name: "evaluateNonbondedAndGBKernel"),
              let f3 = library.makeFunction(name: "accumulateBornChainForceKernel"),
              let f4 = library.makeFunction(name: "zeroBondedAccumKernel"),
              let f5 = library.makeFunction(name: "evaluateBondedTermsKernel"),
              let f6 = library.makeFunction(name: "combineGradientsKernel"),
              let f7 = library.makeFunction(name: "mdInitVelocitiesKernel"),
              let f8 = library.makeFunction(name: "mdPrecomputeStaticBornKernel"),
              let f9 = library.makeFunction(name: "mdComputeBornRadiiKernel"),
              let f10 = library.makeFunction(name: "mdEvaluateNonbondedKernel"),
              let f11 = library.makeFunction(name: "mdAccumulateBornChainKernel"),
              let f12 = library.makeFunction(name: "mdCombineAndKickBKernel"),
              let f13 = library.makeFunction(name: "mdBaoaStepKernel"),
              let f14 = library.makeFunction(name: "mdRunStepsFusedKernel"),
              let p1 = try? device.makeComputePipelineState(function: f1),
              let p2 = try? device.makeComputePipelineState(function: f2),
              let p3 = try? device.makeComputePipelineState(function: f3),
              let p4 = try? device.makeComputePipelineState(function: f4),
              let p5 = try? device.makeComputePipelineState(function: f5),
              let p6 = try? device.makeComputePipelineState(function: f6),
              let p7 = try? device.makeComputePipelineState(function: f7),
              let p8 = try? device.makeComputePipelineState(function: f8),
              let p9 = try? device.makeComputePipelineState(function: f9),
              let p10 = try? device.makeComputePipelineState(function: f10),
              let p11 = try? device.makeComputePipelineState(function: f11),
              let p12 = try? device.makeComputePipelineState(function: f12),
              let p13 = try? device.makeComputePipelineState(function: f13),
              let p14 = try? device.makeComputePipelineState(function: f14)
        else { return nil }
        let ctx = GPUContext(
            commandQueue: queue,
            bornRadiiPipeline: p1,
            nonbondedGBPipeline: p2,
            bornChainPipeline: p3,
            zeroBondedPipeline: p4,
            bondedTermsPipeline: p5,
            combineGradPipeline: p6,
            mdInitVelPipeline: p7,
            mdStaticBornPipeline: p8,
            mdBornRadiiPipeline: p9,
            mdNonbondedPipeline: p10,
            mdBornChainPipeline: p11,
            mdCombineKickBPipeline: p12,
            mdBaoaPipeline: p13,
            mdFusedPipeline: p14
        )
        gpuContextCache[key] = ctx
        return ctx
    }

    init?(device: MTLDevice) {
        guard let ctx = Self.cachedGPUContext(for: device) else { return nil }
        self.device = device
        self.commandQueue = ctx.commandQueue
        self.bornRadiiPipeline = ctx.bornRadiiPipeline
        self.nonbondedGBPipeline = ctx.nonbondedGBPipeline
        self.bornChainPipeline = ctx.bornChainPipeline
        self.zeroBondedPipeline = ctx.zeroBondedPipeline
        self.bondedTermsPipeline = ctx.bondedTermsPipeline
        self.combineGradPipeline = ctx.combineGradPipeline
        self.mdInitVelPipeline = ctx.mdInitVelPipeline
        self.mdStaticBornPipeline = ctx.mdStaticBornPipeline
        self.mdBornRadiiPipeline = ctx.mdBornRadiiPipeline
        self.mdNonbondedPipeline = ctx.mdNonbondedPipeline
        self.mdBornChainPipeline = ctx.mdBornChainPipeline
        self.mdCombineKickBPipeline = ctx.mdCombineKickBPipeline
        self.mdBaoaPipeline = ctx.mdBaoaPipeline
        self.mdFusedPipeline = ctx.mdFusedPipeline
    }

    // MARK: - Persistent Buffers for One Complex System

    private struct SystemBuffers {
        let posBuf: MTLBuffer
        let atomBuf: MTLBuffer
        let bondBuf: MTLBuffer
        let angleBuf: MTLBuffer
        let torsionBuf: MTLBuffer
        let exclOffsetBuf: MTLBuffer
        let exclPairBuf: MTLBuffer
        let bornBuf: MTLBuffer
        let obcChainBuf: MTLBuffer
        let gradBuf: MTLBuffer
        let nbEnergyBuf: MTLBuffer
        let bondedAccumBuf: MTLBuffer
        let bondedEnergyBuf: MTLBuffer
    }

    private func makeBuffers(for system: ComplexSystem) -> SystemBuffers? {
        let n = system.atoms.count
        guard n > 0 else { return nil }

        func buf<T>(_ array: [T], minBytes: Int = 64) -> MTLBuffer? {
            let bytes = max(array.count * MemoryLayout<T>.stride, minBytes)
            guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else { return nil }
            if !array.isEmpty {
                array.withUnsafeBytes { raw in
                    memcpy(b.contents(), raw.baseAddress!, array.count * MemoryLayout<T>.stride)
                }
            }
            return b
        }

        guard let posBuf = buf(system.initialPositions),
              let atomBuf = buf(system.atoms),
              let bondBuf = buf(system.bonds),
              let angleBuf = buf(system.angles),
              let torsionBuf = buf(system.torsions),
              let exclOffsetBuf = buf(system.exclOffsets),
              let exclPairBuf = buf(system.exclPairs),
              let bornBuf = device.makeBuffer(length: max(n * MemoryLayout<Float>.stride, 64), options: .storageModePrivate),
              let obcChainBuf = device.makeBuffer(length: max(n * MemoryLayout<Float>.stride, 64), options: .storageModePrivate),
              let gradBuf = device.makeBuffer(length: max(n * MemoryLayout<SIMD4<Float>>.stride, 64), options: .storageModeShared),
              let nbEnergyBuf = device.makeBuffer(length: max(n * MemoryLayout<SIMD4<Float>>.stride, 64), options: .storageModeShared),
              let bondedAccumBuf = device.makeBuffer(length: max(3 * n * MemoryLayout<Int32>.stride, 64), options: .storageModePrivate),
              let bondedEnergyBuf = device.makeBuffer(length: 64, options: .storageModeShared)
        else { return nil }

        return SystemBuffers(
            posBuf: posBuf, atomBuf: atomBuf, bondBuf: bondBuf, angleBuf: angleBuf,
            torsionBuf: torsionBuf, exclOffsetBuf: exclOffsetBuf, exclPairBuf: exclPairBuf,
            bornBuf: bornBuf, obcChainBuf: obcChainBuf, gradBuf: gradBuf,
            nbEnergyBuf: nbEnergyBuf, bondedAccumBuf: bondedAccumBuf, bondedEnergyBuf: bondedEnergyBuf
        )
    }

    // MARK: - Single GPU Energy + Exact Analytical Gradient Evaluation

    private func evaluate(
        positions: [SIMD4<Float>],
        system: ComplexSystem,
        buffers: SystemBuffers,
        useGBSA: Bool,
        subsetMode: UInt32,
        epsIn: Float = 1.0,
        cutoff: Float = 12.0
    ) -> ComplexEnergyEval? {
        let n = system.atoms.count
        positions.withUnsafeBytes { raw in
            memcpy(buffers.posBuf.contents(), raw.baseAddress!, n * MemoryLayout<SIMD4<Float>>.stride)
        }

        var params = ComplexMinParamsGPU(
            numAtoms: UInt32(n),
            numLigandAtoms: UInt32(system.numLigandAtoms),
            numBonds: UInt32(system.bonds.count),
            numAngles: UInt32(system.angles.count),
            numTorsions: UInt32(system.torsions.count),
            maxIterations: 0,
            useGBSA: useGBSA ? 1 : 0,
            subsetMode: subsetMode,
            epsIn: epsIn,
            epsOut: 78.5,
            saGamma: 0.00542,
            cutoff: cutoff
        )

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return nil }

        // Match kCMTile = 64 (multiple of 32) for cooperative threadgroup tiling.
        let tgW = 64
        let tgSize = MTLSize(width: tgW, height: 1, depth: 1)
        let tgCount = MTLSize(width: (n + tgW - 1) / tgW, height: 1, depth: 1)

        // Pass 1: Effective Born radii (only needed when GBSA is enabled)
        if useGBSA {
            enc.setComputePipelineState(bornRadiiPipeline)
            enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
            enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
            enc.setBytes(&params, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 2)
            enc.setBuffer(buffers.bornBuf, offset: 0, index: 3)
            enc.setBuffer(buffers.obcChainBuf, offset: 0, index: 4)
            enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        }

        // Pass 2: Pairwise non-bonded (LJ + Coulomb + GB + SA)
        enc.setComputePipelineState(nonbondedGBPipeline)
        enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
        enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
        enc.setBuffer(buffers.exclOffsetBuf, offset: 0, index: 2)
        enc.setBuffer(buffers.exclPairBuf, offset: 0, index: 3)
        enc.setBuffer(buffers.bornBuf, offset: 0, index: 4)
        enc.setBytes(&params, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 5)
        enc.setBuffer(buffers.gradBuf, offset: 0, index: 6)
        enc.setBuffer(buffers.nbEnergyBuf, offset: 0, index: 7)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)

        // Pass 3: Born radius chain-rule forces
        if useGBSA {
            enc.setComputePipelineState(bornChainPipeline)
            enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
            enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
            enc.setBuffer(buffers.obcChainBuf, offset: 0, index: 2)
            enc.setBytes(&params, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 3)
            enc.setBuffer(buffers.gradBuf, offset: 0, index: 4)
            enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        }

        // Pass 4a: Zero bonded accumulators
        let zCount = max(3 * n, 4)
        enc.setComputePipelineState(zeroBondedPipeline)
        enc.setBuffer(buffers.bondedAccumBuf, offset: 0, index: 0)
        enc.setBuffer(buffers.bondedEnergyBuf, offset: 0, index: 1)
        enc.setBytes(&params, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (zCount + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        // Pass 4b: Bonded terms + tethers (single 256-thread workgroup with tree reduction)
        enc.setComputePipelineState(bondedTermsPipeline)
        enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
        enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
        enc.setBuffer(buffers.bondBuf, offset: 0, index: 2)
        enc.setBuffer(buffers.angleBuf, offset: 0, index: 3)
        enc.setBuffer(buffers.torsionBuf, offset: 0, index: 4)
        enc.setBytes(&params, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 5)
        enc.setBuffer(buffers.bondedAccumBuf, offset: 0, index: 6)
        enc.setBuffer(buffers.bondedEnergyBuf, offset: 0, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // Pass 4c: Combine non-bonded + bonded gradients (and zero frozen atoms)
        enc.setComputePipelineState(combineGradPipeline)
        enc.setBuffer(buffers.atomBuf, offset: 0, index: 0)
        enc.setBuffer(buffers.bondedAccumBuf, offset: 0, index: 1)
        enc.setBytes(&params, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 2)
        enc.setBuffer(buffers.gradBuf, offset: 0, index: 3)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return nil }

        // Read back energies and gradients from shared unified memory
        let nbPtr = buffers.nbEnergyBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
        var vdw: Double = 0, elec: Double = 0, gb: Double = 0, sa: Double = 0
        for i in 0..<n {
            let v = nbPtr[i]
            vdw += Double(v.x); elec += Double(v.y); gb += Double(v.z); sa += Double(v.w)
        }
        let bPtr = buffers.bondedEnergyBuf.contents().bindMemory(to: Float.self, capacity: 4)
        let eBond = bPtr[0], eAngle = bPtr[1], eTor = bPtr[2], eTether = bPtr[3]
        let total = Float(vdw + elec + gb + sa) + eBond + eAngle + eTor + eTether

        let gPtr = buffers.gradBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
        var grads = [SIMD3<Float>](repeating: .zero, count: n)
        for i in 0..<n {
            let g = gPtr[i]
            grads[i] = SIMD3<Float>(g.x, g.y, g.z)
        }

        return ComplexEnergyEval(
            total: total,
            bond: eBond, angle: eAngle, torsion: eTor, tether: eTether,
            vdw: Float(vdw), elec: Float(elec), gb: Float(gb), sa: Float(sa),
            gradients: grads
        )
    }

    // MARK: - Joint L-BFGS Minimization & GBVI/WSA Thermodynamic Binding Cycle

    /// Jointly minimize `system` (ligand + mobile pocket residues) with L-BFGS on Metal,
    /// then evaluate the exact 3-state thermodynamic cycle (complex − receptor − ligand)
    /// to compute the calibrated GBVI/WSA-like binding score.
    func refine(
        system: ComplexSystem,
        maxIterations: Int = 150,
        useGBSA: Bool = true,
        gradTolerance: Float = 0.25,
        weights: GBWSAWeights = .default
    ) -> ComplexRefinementOutput? {
        guard let buffers = makeBuffers(for: system) else { return nil }
        let n = system.atoms.count
        var x = system.initialPositions

        guard var cur = evaluate(positions: x, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 0),
              cur.total.isFinite else { return nil }
        let initialTotal = cur.total

        // L-BFGS state (m = 7)
        let m = 7
        var sHist: [[SIMD3<Float>]] = []
        var yHist: [[SIMD3<Float>]] = []
        var rhoHist: [Double] = []

        func dot3(_ a: [SIMD3<Float>], _ b: [SIMD3<Float>]) -> Double {
            var sum = 0.0
            for i in 0..<a.count {
                sum += Double(a[i].x) * Double(b[i].x) + Double(a[i].y) * Double(b[i].y) + Double(a[i].z) * Double(b[i].z)
            }
            return sum
        }

        let mobileCount = max(system.atoms.filter { ($0.flags & UInt32(COMPLEX_ATOM_MOBILE)) != 0 }.count, 1)
        let invMobile3 = 1.0 / Double(mobileCount * 3)
        func rmsGrad(_ g: [SIMD3<Float>]) -> Float {
            return Float(sqrt(dot3(g, g) * invMobile3))
        }

        var converged = false
        var iter = 0
        var gNorm = rmsGrad(cur.gradients)

        for k in 0..<maxIterations {
            iter = k
            gNorm = rmsGrad(cur.gradients)
            if gNorm < gradTolerance {
                converged = true
                break
            }

            // Two-loop L-BFGS recursion for search direction d = -H_k * g_k
            var q = cur.gradients
            let hCount = sHist.count
            var alphas = [Double](repeating: 0, count: hCount)
            for i in stride(from: hCount - 1, through: 0, by: -1) {
                let a = rhoHist[i] * dot3(sHist[i], q)
                alphas[i] = a
                let af = Float(a)
                for j in 0..<n { q[j] -= af * yHist[i][j] }
            }
            let gamma: Double
            if let lastS = sHist.last, let lastY = yHist.last {
                let yy = dot3(lastY, lastY)
                gamma = yy > 1e-12 ? dot3(lastS, lastY) / yy : 1.0
            } else {
                gamma = min(1.0, 0.1 / max(Double(gNorm), 1e-3))
            }
            var dir = q.map { -Float(gamma) * $0 }
            for i in 0..<hCount {
                let b = rhoHist[i] * dot3(yHist[i], dir)
                let coeff = Float(alphas[i] - b)
                for j in 0..<n { dir[j] += coeff * sHist[i][j] }
            }

            // Ensure descent direction; reset history if curvature corrupted
            var slope = dot3(cur.gradients, dir)
            if !slope.isFinite || slope >= 0 {
                sHist.removeAll(); yHist.removeAll(); rhoHist.removeAll()
                let scale = Float(min(1.0, 0.05 / max(Double(gNorm), 1e-3)))
                dir = cur.gradients.map { -scale * $0 }
                slope = dot3(cur.gradients, dir)
            }

            // Cap maximum per-atom step to 0.35 Å for stability against initial steric clashes
            var maxDisp: Float = 0
            for j in 0..<n {
                let len = simd_length(dir[j])
                if len > maxDisp { maxDisp = len }
            }
            var step: Float = maxDisp > 0.35 ? (0.35 / maxDisp) : 1.0

            // Armijo backtracking line search
            var accepted = false
            var nextEval: ComplexEnergyEval?
            var nextX = x
            for _ in 0..<8 {
                for j in 0..<n {
                    let dx = step * dir[j]
                    nextX[j] = SIMD4<Float>(x[j].x + dx.x, x[j].y + dx.y, x[j].z + dx.z, 0)
                }
                if let cand = evaluate(positions: nextX, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 0),
                   cand.total.isFinite,
                   Double(cand.total) <= Double(cur.total) + 1e-4 * Double(step) * slope {
                    nextEval = cand
                    accepted = true
                    break
                }
                step *= 0.45
            }

            guard accepted, let next = nextEval else {
                if !sHist.isEmpty {
                    sHist.removeAll(); yHist.removeAll(); rhoHist.removeAll()
                    continue
                }
                break
            }

            // Update L-BFGS history
            var s = [SIMD3<Float>](repeating: .zero, count: n)
            var y = [SIMD3<Float>](repeating: .zero, count: n)
            for j in 0..<n {
                s[j] = SIMD3<Float>(nextX[j].x - x[j].x, nextX[j].y - x[j].y, nextX[j].z - x[j].z)
                y[j] = next.gradients[j] - cur.gradients[j]
            }
            let sy = dot3(s, y)
            if sy > 1e-10 {
                if sHist.count >= m {
                    sHist.removeFirst(); yHist.removeFirst(); rhoHist.removeFirst()
                }
                sHist.append(s); yHist.append(y); rhoHist.append(1.0 / sy)
            }

            x = nextX
            cur = next
            iter = k + 1
        }

        // Exact 3-state thermodynamic binding cycle (recomputing Born radii for each state)
        let recEval = evaluate(positions: x, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 1)
        let ligEval = evaluate(positions: x, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 2)

        let dElec = cur.elec - (recEval?.elec ?? 0) - (ligEval?.elec ?? 0)
        let dGB   = cur.gb   - (recEval?.gb ?? 0)   - (ligEval?.gb ?? 0)
        let dVdw  = cur.vdw  - (recEval?.vdw ?? 0)  - (ligEval?.vdw ?? 0)
        let dSA   = cur.sa   - (recEval?.sa ?? 0)   - (ligEval?.sa ?? 0)

        // Internal ligand strain estimate relative to initial (MMFF94-relaxed input) geometry
        let ligInitEval = evaluate(positions: system.initialPositions, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 2)
        let strain = max(0, (ligEval?.total ?? 0) - (ligInitEval?.total ?? 0))

        let gbwsa = weights.score(
            dElec: dElec, dGB: dGB, dVdw: dVdw, dSA: dSA,
            strain: strain, rotors: system.ligandRotors
        )

        let nLig = system.numLigandAtoms
        let refinedLig = (0..<nLig).map { SIMD3<Float>(x[$0].x, x[$0].y, x[$0].z) }
        let refinedPocket = (nLig..<n).map { SIMD3<Float>(x[$0].x, x[$0].y, x[$0].z) }

        return ComplexRefinementOutput(
            converged: converged,
            iterations: iter,
            finalTotalEnergy: cur.total,
            initialTotalEnergy: initialTotal,
            gradientNorm: gNorm,
            refinedLigandPositions: refinedLig,
            refinedPocketPositions: refinedPocket,
            proteinAtomIndexMap: system.proteinAtomIndexMap,
            deltaElec: dElec,
            deltaGB: dGB,
            deltaVdw: dVdw,
            deltaSA: dSA,
            ligandStrain: strain,
            gbwsaScore: gbwsa
        )
    }

    /// Evaluate the calibrated GBVI/WSA score without moving any coordinates (`rescore gbwsa`).
    func rescoreGBWSA(
        system: ComplexSystem,
        useGBSA: Bool = true,
        weights: GBWSAWeights = .default
    ) -> ComplexRefinementOutput? {
        refine(system: system, maxIterations: 0, useGBSA: useGBSA, weights: weights)
    }

    /// Diagnostic / XCTest utility: compare analytical GPU gradients against central finite differences.
    /// Returns maximum absolute gradient discrepancy (kcal/mol/Å) across sampled mobile atoms.
    func verifyAnalyticalGradients(
        system: ComplexSystem,
        useGBSA: Bool = true,
        epsilon: Float = 1e-3,
        maxAtomsToCheck: Int = 8
    ) -> (maxAbsError: Float, maxRelError: Float)? {
        guard let buffers = makeBuffers(for: system),
              let base = evaluate(positions: system.initialPositions, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 0)
        else { return nil }

        let mobileIndices = system.atoms.indices.filter {
            (system.atoms[$0].flags & UInt32(COMPLEX_ATOM_MOBILE)) != 0
        }.prefix(maxAtomsToCheck)

        var maxAbs: Float = 0
        var maxRel: Float = 0
        var x = system.initialPositions

        for idx in mobileIndices {
            let orig = x[idx]
            let ana = base.gradients[idx]
            for dim in 0..<3 {
                var pPlus = orig; pPlus[dim] += epsilon
                var pMinus = orig; pMinus[dim] -= epsilon
                x[idx] = pPlus
                guard let ePlus = evaluate(positions: x, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 0)?.total else { return nil }
                x[idx] = pMinus
                guard let eMinus = evaluate(positions: x, system: system, buffers: buffers, useGBSA: useGBSA, subsetMode: 0)?.total else { return nil }
                x[idx] = orig
                let num = (ePlus - eMinus) / (2 * epsilon)
                let diff = abs(ana[dim] - num)
                let denom = max(abs(num), max(abs(ana[dim]), 1.0))
                maxAbs = max(maxAbs, diff)
                maxRel = max(maxRel, diff / denom)
            }
        }
        return (maxAbs, maxRel)
    }

    // MARK: - Batched Metal Langevin Middle (BAOAB) Mini-MD

    /// Run a short Langevin Middle (BAOAB) molecular dynamics trajectory on Metal.
    ///
    /// Mobile atoms MUST be packed contiguously in `[0 ..< numMobileAtoms]` (with ligand atoms
    /// in `[0 ..< system.numLigandAtoms]`) and frozen shell atoms in `[numMobileAtoms ..< n]`.
    /// All `stepsPerFrame` steps are batched inside a single `MTLCommandBuffer` (chunked at
    /// 1,000 steps for watchdog safety) so CPU↔GPU synchronization happens only once per frame.
    func runLangevinMD(
        system: ComplexSystem,
        numMobileAtoms: Int,
        durationPs: Float = 50.0,
        temperatureK: Float = 300.0,
        numFrames: Int = 40,
        useGBSA: Bool = true,
        frictionInvPs: Float = 2.0,
        seed: UInt32 = 42,
        minimizeSteps: Int = 60
    ) -> ComplexMDTrajectoryOutput? {
        let n = system.atoms.count
        let nLig = system.numLigandAtoms
        let nMob = min(max(numMobileAtoms, nLig), n)
        guard n > 0, nLig > 0, nMob > 0,
              let buffers = makeBuffers(for: system),
              let velBuf = device.makeBuffer(length: max(n * MemoryLayout<SIMD4<Float>>.stride, 64), options: .storageModePrivate),
              let staticBornBuf = device.makeBuffer(length: max(n * MemoryLayout<Float>.stride, 64), options: .storageModePrivate)
        else { return nil }

        let durPs = max(1.0, min(500.0, durationPs))
        let tempK = max(50.0, min(600.0, temperatureK))
        let frames = max(5, min(200, numFrames))
        let epsIn: Float = useGBSA ? 1.0 : 4.0
        let cutoff: Float = 10.0

        // 1. Short L-BFGS clash-removal minimization prior to dynamics
        var x = system.initialPositions
        if minimizeSteps > 0,
           var cur = evaluate(positions: x, system: system, buffers: buffers,
                              useGBSA: useGBSA, subsetMode: 0, epsIn: epsIn, cutoff: cutoff),
           cur.total.isFinite {
            let m = 5
            var sHist: [[SIMD3<Float>]] = []
            var yHist: [[SIMD3<Float>]] = []
            var rhoHist: [Double] = []

            func dotMobile(_ a: [SIMD3<Float>], _ b: [SIMD3<Float>]) -> Double {
                var sum = 0.0
                for i in 0..<nMob {
                    sum += Double(a[i].x) * Double(b[i].x) + Double(a[i].y) * Double(b[i].y) + Double(a[i].z) * Double(b[i].z)
                }
                return sum
            }

            for _ in 0..<minimizeSteps {
                let gNorm = Float(sqrt(dotMobile(cur.gradients, cur.gradients) / Double(max(nMob * 3, 1))))
                if !gNorm.isFinite || gNorm < 0.5 { break }

                var q = cur.gradients
                let hCount = sHist.count
                var alphas = [Double](repeating: 0, count: hCount)
                for i in stride(from: hCount - 1, through: 0, by: -1) {
                    let a = rhoHist[i] * dotMobile(sHist[i], q)
                    alphas[i] = a
                    let af = Float(a)
                    for j in 0..<nMob { q[j] -= af * yHist[i][j] }
                }
                let gamma: Double
                if let lastS = sHist.last, let lastY = yHist.last {
                    let yy = dotMobile(lastY, lastY)
                    gamma = yy > 1e-12 ? dotMobile(lastS, lastY) / yy : 1.0
                } else {
                    gamma = min(1.0, 0.05 / max(Double(gNorm), 1e-3))
                }
                var dir = [SIMD3<Float>](repeating: .zero, count: n)
                for j in 0..<nMob { dir[j] = -Float(gamma) * q[j] }
                for i in 0..<hCount {
                    let b = rhoHist[i] * dotMobile(yHist[i], dir)
                    let coeff = Float(alphas[i] - b)
                    for j in 0..<nMob { dir[j] += coeff * sHist[i][j] }
                }

                var slope = dotMobile(cur.gradients, dir)
                if !slope.isFinite || slope >= 0 {
                    sHist.removeAll(); yHist.removeAll(); rhoHist.removeAll()
                    let scale = Float(min(1.0, 0.05 / max(Double(gNorm), 1e-3)))
                    for j in 0..<nMob { dir[j] = -scale * cur.gradients[j] }
                    slope = dotMobile(cur.gradients, dir)
                }

                var maxDisp: Float = 0
                for j in 0..<nMob { maxDisp = max(maxDisp, simd_length(dir[j])) }
                var step: Float = maxDisp > 0.25 ? (0.25 / maxDisp) : 1.0

                var accepted = false
                var nextEval: ComplexEnergyEval?
                var nextX = x
                for _ in 0..<6 {
                    for j in 0..<nMob {
                        let dx = step * dir[j]
                        nextX[j] = SIMD4<Float>(x[j].x + dx.x, x[j].y + dx.y, x[j].z + dx.z, 0)
                    }
                    if let cand = evaluate(positions: nextX, system: system, buffers: buffers,
                                           useGBSA: useGBSA, subsetMode: 0, epsIn: epsIn, cutoff: cutoff),
                       cand.total.isFinite,
                       Double(cand.total) <= Double(cur.total) + 1e-4 * Double(step) * slope {
                        nextEval = cand
                        accepted = true
                        break
                    }
                    step *= 0.45
                }

                guard accepted, let next = nextEval else {
                    if !sHist.isEmpty { sHist.removeAll(); yHist.removeAll(); rhoHist.removeAll(); continue }
                    break
                }

                var s = [SIMD3<Float>](repeating: .zero, count: n)
                var y = [SIMD3<Float>](repeating: .zero, count: n)
                for j in 0..<nMob {
                    s[j] = SIMD3<Float>(nextX[j].x - x[j].x, nextX[j].y - x[j].y, nextX[j].z - x[j].z)
                    y[j] = next.gradients[j] - cur.gradients[j]
                }
                let sy = dotMobile(s, y)
                if sy > 1e-10 {
                    if sHist.count >= m { sHist.removeFirst(); yHist.removeFirst(); rhoHist.removeFirst() }
                    sHist.append(s); yHist.append(y); rhoHist.append(1.0 / sy)
                }
                x = nextX
                cur = next
            }
        }

        // Upload minimized positions to posBuf
        x.withUnsafeBytes { raw in
            memcpy(buffers.posBuf.contents(), raw.baseAddress!, n * MemoryLayout<SIMD4<Float>>.stride)
        }

        // Heavy-atom models (mass >= 10 Da) are stable at 3.0 fs with LangevinMiddle (BAOAB).
        var maxInvMass: Float = 0
        for i in 0..<nMob { maxInvMass = max(maxInvMass, system.atoms[i].invMass) }
        let dtPs: Float = (maxInvMass <= 0.105) ? 0.003 : 0.0015
        let totalSteps = max(frames, Int((durPs / dtPs).rounded()))
        let stepsPerFrame = max(1, totalSteps / frames)
        let c1 = exp(-frictionInvPs * dtPs)
        let kBT: Float = 0.83144626 * tempK

        var bondedParams = ComplexMinParamsGPU(
            numAtoms: UInt32(n),
            numLigandAtoms: UInt32(nLig),
            numBonds: UInt32(system.bonds.count),
            numAngles: UInt32(system.angles.count),
            numTorsions: UInt32(system.torsions.count),
            maxIterations: 0,
            useGBSA: useGBSA ? 1 : 0,
            subsetMode: 0,
            epsIn: epsIn,
            epsOut: 78.5,
            saGamma: 0.00542,
            cutoff: cutoff
        )

        func makeMDParams(computeEnergy: Bool, doKickB: Bool) -> ComplexMDParamsGPU {
            ComplexMDParamsGPU(
                numAtoms: UInt32(n),
                numMobileAtoms: UInt32(nMob),
                numLigandAtoms: UInt32(nLig),
                numBonds: UInt32(system.bonds.count),
                numAngles: UInt32(system.angles.count),
                numTorsions: UInt32(system.torsions.count),
                useGBSA: useGBSA ? 1 : 0,
                stepIndex: 0,
                rngSeed: seed,
                computeEnergy: computeEnergy ? 1 : 0,
                doKickB: doKickB ? 1 : 0,
                _pad0: 0,
                epsIn: epsIn,
                epsOut: 78.5,
                saGamma: 0.00542,
                cutoff: cutoff,
                dtPs: dtPs,
                c1: c1,
                kBT: kBT,
                maxForce: 5000.0
            )
        }

        let tgW = 64
        let tgSize = MTLSize(width: tgW, height: 1, depth: 1)
        let tgAll = MTLSize(width: (n + tgW - 1) / tgW, height: 1, depth: 1)
        let tgMob = MTLSize(width: (nMob + tgW - 1) / tgW, height: 1, depth: 1)
        let tgNB  = useGBSA ? tgAll : tgMob
        let tgZero = MTLSize(width: (max(3 * n, 4) + tgW - 1) / tgW, height: 1, depth: 1)
        let tgBonded = MTLSize(width: 256, height: 1, depth: 1)
        let oneTG = MTLSize(width: 1, height: 1, depth: 1)

        func encodeForceEval(_ enc: MTLComputeCommandEncoder, mdParams: inout ComplexMDParamsGPU) {
            if useGBSA {
                enc.setComputePipelineState(mdBornRadiiPipeline)
                enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
                enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
                enc.setBuffer(staticBornBuf, offset: 0, index: 2)
                enc.setBytes(&mdParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 3)
                enc.setBuffer(buffers.bornBuf, offset: 0, index: 4)
                enc.setBuffer(buffers.obcChainBuf, offset: 0, index: 5)
                enc.dispatchThreadgroups(tgAll, threadsPerThreadgroup: tgSize)
            }

            enc.setComputePipelineState(mdNonbondedPipeline)
            enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
            enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
            enc.setBuffer(buffers.exclOffsetBuf, offset: 0, index: 2)
            enc.setBuffer(buffers.exclPairBuf, offset: 0, index: 3)
            enc.setBuffer(buffers.bornBuf, offset: 0, index: 4)
            enc.setBytes(&mdParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 5)
            enc.setBuffer(buffers.gradBuf, offset: 0, index: 6)
            enc.setBuffer(buffers.nbEnergyBuf, offset: 0, index: 7)
            enc.dispatchThreadgroups(tgNB, threadsPerThreadgroup: tgSize)

            if useGBSA {
                enc.setComputePipelineState(mdBornChainPipeline)
                enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
                enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
                enc.setBuffer(buffers.obcChainBuf, offset: 0, index: 2)
                enc.setBytes(&mdParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 3)
                enc.setBuffer(buffers.gradBuf, offset: 0, index: 4)
                enc.dispatchThreadgroups(tgMob, threadsPerThreadgroup: tgSize)
            }

            enc.setComputePipelineState(zeroBondedPipeline)
            enc.setBuffer(buffers.bondedAccumBuf, offset: 0, index: 0)
            enc.setBuffer(buffers.bondedEnergyBuf, offset: 0, index: 1)
            enc.setBytes(&bondedParams, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 2)
            enc.dispatchThreadgroups(tgZero, threadsPerThreadgroup: tgSize)

            enc.setComputePipelineState(bondedTermsPipeline)
            enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
            enc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
            enc.setBuffer(buffers.bondBuf, offset: 0, index: 2)
            enc.setBuffer(buffers.angleBuf, offset: 0, index: 3)
            enc.setBuffer(buffers.torsionBuf, offset: 0, index: 4)
            enc.setBytes(&bondedParams, length: MemoryLayout<ComplexMinParamsGPU>.stride, index: 5)
            enc.setBuffer(buffers.bondedAccumBuf, offset: 0, index: 6)
            enc.setBuffer(buffers.bondedEnergyBuf, offset: 0, index: 7)
            enc.dispatchThreadgroups(oneTG, threadsPerThreadgroup: tgBonded)

            enc.setComputePipelineState(mdCombineKickBPipeline)
            enc.setBuffer(buffers.atomBuf, offset: 0, index: 0)
            enc.setBuffer(buffers.bondedAccumBuf, offset: 0, index: 1)
            enc.setBytes(&mdParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 2)
            enc.setBuffer(buffers.gradBuf, offset: 0, index: 3)
            enc.setBuffer(velBuf, offset: 0, index: 4)
            enc.dispatchThreadgroups(tgMob, threadsPerThreadgroup: tgSize)
        }

        // 2. Initialization command buffer: Maxwell-Boltzmann velocities, static Born shell, initial force
        let useFused = (n <= 512) && (mdFusedPipeline.maxTotalThreadsPerThreadgroup >= min(512, max(64, ((n + 31) / 32) * 32)))
        let fusedTGWidth = min(512, max(64, ((n + 31) / 32) * 32))
        let fusedTGSize = MTLSize(width: fusedTGWidth, height: 1, depth: 1)
        guard let frameEnergyBuf = device.makeBuffer(length: 16, options: .storageModeShared) else { return nil }

        func dispatchFused(_ enc: MTLComputeCommandEncoder, mdParams: inout ComplexMDParamsGPU) {
            enc.setComputePipelineState(mdFusedPipeline)
            enc.setBuffer(buffers.posBuf, offset: 0, index: 0)
            enc.setBuffer(velBuf, offset: 0, index: 1)
            enc.setBuffer(buffers.gradBuf, offset: 0, index: 2)
            enc.setBuffer(buffers.atomBuf, offset: 0, index: 3)
            enc.setBuffer(staticBornBuf, offset: 0, index: 4)
            enc.setBuffer(buffers.exclOffsetBuf, offset: 0, index: 5)
            enc.setBuffer(buffers.exclPairBuf, offset: 0, index: 6)
            enc.setBuffer(buffers.bondBuf, offset: 0, index: 7)
            enc.setBuffer(buffers.angleBuf, offset: 0, index: 8)
            enc.setBuffer(buffers.torsionBuf, offset: 0, index: 9)
            enc.setBytes(&mdParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 10)
            enc.setBuffer(frameEnergyBuf, offset: 0, index: 11)
            enc.dispatchThreadgroups(oneTG, threadsPerThreadgroup: fusedTGSize)
        }

        var initParams = makeMDParams(computeEnergy: false, doKickB: false)
        guard let initCmd = commandQueue.makeCommandBuffer(),
              let initEnc = initCmd.makeComputeCommandEncoder() else { return nil }

        initEnc.setComputePipelineState(mdInitVelPipeline)
        initEnc.setBuffer(buffers.atomBuf, offset: 0, index: 0)
        initEnc.setBytes(&initParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 1)
        initEnc.setBuffer(velBuf, offset: 0, index: 2)
        initEnc.dispatchThreadgroups(tgAll, threadsPerThreadgroup: tgSize)

        if useGBSA {
            initEnc.setComputePipelineState(mdStaticBornPipeline)
            initEnc.setBuffer(buffers.posBuf, offset: 0, index: 0)
            initEnc.setBuffer(buffers.atomBuf, offset: 0, index: 1)
            initEnc.setBytes(&initParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 2)
            initEnc.setBuffer(staticBornBuf, offset: 0, index: 3)
            initEnc.dispatchThreadgroups(tgAll, threadsPerThreadgroup: tgSize)
        }

        if useFused {
            initParams._pad0 = 0 // 0 = initial force evaluation only
            dispatchFused(initEnc, mdParams: &initParams)
        } else {
            encodeForceEval(initEnc, mdParams: &initParams)
        }
        initEnc.endEncoding()
        initCmd.commit()
        initCmd.waitUntilCompleted()
        guard initCmd.status == .completed else { return nil }

        // 3. Trajectory integration:
        //    - N <= 512: ONE fused threadgroup dispatch per frame (all steps stay in 24 KB on-chip SRAM)
        //    - N > 512: multi-threadgroup batched fallback
        var innerParams = makeMDParams(computeEnergy: false, doKickB: true)
        var lastParams = makeMDParams(computeEnergy: true, doKickB: true)

        var frameTimes: [Float] = []
        var frameEnergies: [Float] = []
        var trajectory: [[SIMD3<Float>]] = []
        frameTimes.reserveCapacity(frames)
        frameEnergies.reserveCapacity(frames)
        trajectory.reserveCapacity(frames)

        let maxStepsPerBatch = useFused ? 2000 : 1000
        var globalStep: UInt32 = 0
        let energyCount = useGBSA ? n : nMob

        for f in 0..<frames {
            var remaining = stepsPerFrame
            while remaining > 0 {
                let batch = min(remaining, maxStepsPerBatch)
                let isFinalBatch = (remaining == batch)
                guard let cmd = commandQueue.makeCommandBuffer(),
                      let enc = cmd.makeComputeCommandEncoder() else { return nil }

                if useFused {
                    var fusedParams = makeMDParams(computeEnergy: isFinalBatch, doKickB: true)
                    fusedParams.stepIndex = globalStep
                    fusedParams._pad0 = UInt32(batch)
                    globalStep &+= UInt32(batch)
                    dispatchFused(enc, mdParams: &fusedParams)
                } else {
                    for s in 0..<batch {
                        let recordEnergy = isFinalBatch && (s == batch - 1)
                        var stepIdx = globalStep
                        globalStep &+= 1

                        enc.setComputePipelineState(mdBaoaPipeline)
                        enc.setBuffer(buffers.atomBuf, offset: 0, index: 0)
                        enc.setBuffer(buffers.gradBuf, offset: 0, index: 1)
                        enc.setBytes(&innerParams, length: MemoryLayout<ComplexMDParamsGPU>.stride, index: 2)
                        enc.setBytes(&stepIdx, length: MemoryLayout<UInt32>.stride, index: 3)
                        enc.setBuffer(buffers.posBuf, offset: 0, index: 4)
                        enc.setBuffer(velBuf, offset: 0, index: 5)
                        enc.dispatchThreadgroups(tgMob, threadsPerThreadgroup: tgSize)

                        if recordEnergy {
                            encodeForceEval(enc, mdParams: &lastParams)
                        } else {
                            encodeForceEval(enc, mdParams: &innerParams)
                        }
                    }
                }

                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                guard cmd.status == .completed else { return nil }
                remaining -= batch
            }

            // Read ligand coordinates and potential energy from shared unified memory
            let posPtr = buffers.posBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
            var ligPos = [SIMD3<Float>]()
            ligPos.reserveCapacity(nLig)
            for i in 0..<nLig {
                let p = posPtr[i]
                let v = SIMD3<Float>(p.x, p.y, p.z)
                guard v.x.isFinite && v.y.isFinite && v.z.isFinite else { return nil }
                ligPos.append(v)
            }

            let totalEnergy: Float
            if useFused {
                totalEnergy = frameEnergyBuf.contents().bindMemory(to: Float.self, capacity: 1)[0]
            } else {
                let nbPtr = buffers.nbEnergyBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
                var nbSum: Double = 0
                for i in 0..<energyCount {
                    let e = nbPtr[i]
                    nbSum += Double(e.x) + Double(e.y) + Double(e.z) + Double(e.w)
                }
                let bPtr = buffers.bondedEnergyBuf.contents().bindMemory(to: Float.self, capacity: 4)
                totalEnergy = Float(nbSum) + bPtr[0] + bPtr[1] + bPtr[2] + bPtr[3]
            }
            guard totalEnergy.isFinite else { return nil }

            frameTimes.append(Float((f + 1) * stepsPerFrame) * dtPs)
            frameEnergies.append(totalEnergy)
            trajectory.append(ligPos)
        }

        return ComplexMDTrajectoryOutput(
            frameTimesPs: frameTimes,
            frameEnergiesKcal: frameEnergies,
            ligandTrajectory: trajectory
        )
    }
}
