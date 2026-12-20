// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

/// GPU-accelerated MicrostateGPS v2 thermodynamic pKa & protonation ensemble predictor.
///
/// Runs the 3-model MicrostateGPS ensemble (`PkaGNN.weights`, PKM2 v2 float16) on Apple Silicon
/// Metal (`pkaMicrostateGPS`, 1 threadgroup of 160 threads per `(microstate, model)`), then
/// computes exact FP64 Boltzmann partition functions, macroscopic pKa transitions with epistemic
/// uncertainty (`± std`), and microstate populations at any pH.
enum PKaGNNPredictor {

    /// Backwards-compatible per-atom site prediction derived from the thermodynamic transitions.
    struct SitePrediction: Sendable {
        let atomIdx: Int
        let pKa: Double
        let isAcid: Bool
        let ionizableProbability: Float
        let acidProbability: Float
    }

    /// One macroscopic proton-loss transition `level c -> c - 1`.
    struct MacroTransition: Sendable {
        let label: String               // e.g. "pKaH1", "pKa1"
        let fromLevel: Int
        let toLevel: Int
        let fromCharge: Int
        let toCharge: Int
        let pKa: Double
        let std: Double                 // epistemic uncertainty across ensemble members
        let inWaterWindow: Bool         // 0.0 <= pKa <= 14.0
        let dominantFromSMILES: String
        let dominantToSMILES: String
        let siteAtomIdx: Int?           // heavy-atom index in parent where H count changed by -1
    }

    /// One enumerated protonation/tautomer microstate evaluated at a target pH.
    struct MicrostatePrediction: Sendable {
        let smiles: String
        let level: Int
        let formalCharge: Int
        let multiplicity: Int
        let energyPK: Double            // gauge-centered mean free energy (pK units)
        let energyStdPK: Double
        let deltaGKcal: Double          // relative effective free energy at pH (kcal/mol, 0 = dominant)
        let population: Double          // exact Boltzmann fraction in [0, 1] at pH
        let populationStd: Double
    }

    /// Full thermodynamic pKa & microstate ensemble prediction for one molecule.
    struct MoleculePKaResult: Sendable {
        let inputSMILES: String
        let parentSMILES: String
        let qRef: Int
        let pH: Double
        let numTautomers: Int
        let truncated: Bool
        let dominantSMILES: String
        let dominantCharge: Int
        let dominantPopulation: Double
        let expectedCharge: Double
        let transitions: [MacroTransition]
        let microstates: [MicrostatePrediction]
        let sitePredictions: [SitePrediction]
        let parentAtomCount: Int
    }

    /// Matches `PKaGPSMicroDesc` in `PKaGNNCompute.metal` (32 bytes).
    private struct MicroDesc {
        var atomOffset: UInt32
        var numAtoms: UInt32
        var edgeOffset: UInt32
        var numEdges: UInt32
        var spdOffset: UInt32
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
        var pad2: UInt32 = 0
    }

    /// Matches `PKaGPSDispatchParams` in `PKaGNNCompute.metal` (16 bytes).
    private struct DispatchParams {
        var numMicrostates: UInt32
        var numModels: UInt32
        var totalAtoms: UInt32
        var totalEdges: UInt32
    }

    /// Persistent grow-only Metal scratch buffers synchronized by `dispatchLock`.
    private final class ScratchBuffers {
        var atomFeat: MTLBuffer?
        var bondFeat: MTLBuffer?
        var edgeSrc: MTLBuffer?
        var edgeDst: MTLBuffer?
        var spdMat: MTLBuffer?
        var microGlob: MTLBuffer?
        var microDescs: MTLBuffer?
        var scratchNode: MTLBuffer?
        var scratchEdge: MTLBuffer?
        var output: MTLBuffer?

        func ensure(
            _ slot: inout MTLBuffer?,
            device: MTLDevice,
            minBytes: Int,
            options: MTLResourceOptions = .storageModeShared
        ) -> MTLBuffer? {
            let needed = max(minBytes, 64)
            if let existing = slot, existing.length >= needed {
                return existing
            }
            let allocBytes = max(needed, (slot?.length ?? 0) * 2)
            guard let buf = device.makeBuffer(length: allocBytes, options: options) else {
                return nil
            }
            slot = buf
            return buf
        }
    }

    private nonisolated(unsafe) static var pipeline: MTLComputePipelineState?
    private nonisolated(unsafe) static var weights: PKaGNNWeightLoader.LoadedWeights?
    private nonisolated(unsafe) static var device: MTLDevice?
    private nonisolated(unsafe) static var queue: MTLCommandQueue?
    private nonisolated(unsafe) static var initState: InitState = .pending
    private static let initLock = NSLock()
    private static let dispatchLock = NSLock()
    private nonisolated(unsafe) static let scratch = ScratchBuffers()

    private enum InitState { case pending, initialized, failed }

    private static let hiddenDim = PKaGNNWeightLoader.expectedHiddenDim // 160
    private static let atomFeatDim = Int(PKA_GPS_ATOM_FEAT)             // 55
    private static let bondFeatDim = Int(PKA_GPS_BOND_FEAT)             // 14
    private static let globFeatDim = Int(PKA_GPS_GLOB_FEAT)             // 3
    private static let pkToKcal = 1.3642                                // RT ln 10 at 298.15 K

    /// Lazy initialization — called automatically on first prediction.
    @discardableResult
    private static func ensureInitialized() -> Bool {
        initLock.lock()
        defer { initLock.unlock() }

        guard initState == .pending else { return initState == .initialized }

        guard let dev = MTLCreateSystemDefaultDevice() else {
            print("[PKaGNN] No Metal device")
            initState = .failed
            return false
        }
        guard let lib = dev.makeDefaultLibrary() else {
            print("[PKaGNN] No Metal library")
            initState = .failed
            return false
        }
        guard let w = PKaGNNWeightLoader.loadFromBundle(device: dev) else {
            print("[PKaGNN] No PKM2 weights found — MicrostateGPS pKa prediction unavailable")
            initState = .failed
            return false
        }
        guard let fn = lib.makeFunction(name: "pkaMicrostateGPS"),
              let pso = try? dev.makeComputePipelineState(function: fn) else {
            print("[PKaGNN] Failed to create compute pipeline (pkaMicrostateGPS)")
            initState = .failed
            return false
        }
        guard let q = dev.makeCommandQueue() else {
            print("[PKaGNN] Failed to create command queue")
            initState = .failed
            return false
        }

        self.weights = w
        self.pipeline = pso
        self.device = dev
        self.queue = q
        initState = .initialized
        print("[PKaGNN] Initialized MicrostateGPS v2 (\(w.numModels) models) for batched Metal GPU inference")
        return true
    }

    static var isAvailable: Bool { ensureInitialized() }

    // MARK: - Full Thermodynamic Microstate API

    /// Predict macroscopic pKa transitions and Boltzmann microstate ensemble at `pH` for one SMILES.
    static func predictMicrostates(
        smiles: String,
        pH: Double = 7.4,
        maxStates: Int = Int(PKA_GPS_MAX_STATES)
    ) -> MoleculePKaResult? {
        predictMicrostatesBatch(smiles: [smiles], pH: pH, maxStates: maxStates).first ?? nil
    }

    /// Predict macroscopic pKa transitions and Boltzmann microstate ensembles for a batch of SMILES
    /// in a single Metal GPU command buffer (all microstates x all ensemble members in parallel).
    static func predictMicrostatesBatch(
        smiles: [String],
        pH: Double = 7.4,
        maxStates: Int = Int(PKA_GPS_MAX_STATES)
    ) -> [MoleculePKaResult?] {
        guard !smiles.isEmpty else { return [] }
        guard ensureInitialized(),
              let device = self.device,
              let pipeline = self.pipeline,
              let weights = self.weights,
              let queue = self.queue else {
            return Array(repeating: nil, count: smiles.count)
        }

        struct EnumeratedMol {
            let inputIndex: Int
            let inputSMILES: String
            let parentSMILES: String
            let qRef: Int
            let parentNumAtoms: Int
            let numTautomers: Int
            let truncated: Bool
            let microStart: Int
            let numMicros: Int
            let microSmiles: [String]
            let microLevel: [Int]
            let microMult: [Int]
            let microParentHs: [Int32] // [numMicros * parentNumAtoms]
        }

        var results = Array<MoleculePKaResult?>(repeating: nil, count: smiles.count)
        var packedAtoms: [Float] = []
        var packedBonds: [Float] = []
        var packedSrc: [Int32] = []
        var packedDst: [Int32] = []
        var packedSpd: [UInt8] = []
        var packedGlob: [Float] = []
        var microDescs: [MicroDesc] = []
        var mols: [EnumeratedMol] = []
        mols.reserveCapacity(smiles.count)

        for (inputIdx, smi) in smiles.enumerated() {
            guard !smi.isEmpty,
                  let batchPtr = druse_enumerate_microstates_gps(smi, Int32(maxStates)) else { continue }
            defer { druse_free_pka_microstates(batchPtr) }

            let b = batchPtr.pointee
            let M = Int(b.numMicrostates)
            let totA = Int(b.totalAtoms)
            let totE = Int(b.totalEdges)
            let totS = Int(b.totalSpd)
            let parentN = Int(b.parentNumAtoms)
            guard b.success, M > 0, totA > 0, totE > 0, totS > 0,
                  let aFeat = b.atomFeatures,
                  let bFeat = b.bondFeatures,
                  let eSrc = b.edgeSrc,
                  let eDst = b.edgeDst,
                  let spd = b.spdMatrix,
                  let glob = b.microGlob,
                  let mAOff = b.microAtomOffset,
                  let mACnt = b.microAtomCount,
                  let mEOff = b.microEdgeOffset,
                  let mECnt = b.microEdgeCount,
                  let mSOff = b.microSpdOffset,
                  let mLvl = b.microLevel,
                  let mMult = b.microMult,
                  let mSmis = b.microSmiles,
                  let mHs = b.microParentHs else { continue }

            let baseAtom = packedAtoms.count / atomFeatDim
            let baseEdge = packedSrc.count
            let baseSpd = packedSpd.count
            let microStart = microDescs.count

            packedAtoms.append(contentsOf: UnsafeBufferPointer(start: aFeat, count: totA * atomFeatDim))
            packedBonds.append(contentsOf: UnsafeBufferPointer(start: bFeat, count: totE * bondFeatDim))
            packedSrc.append(contentsOf: UnsafeBufferPointer(start: eSrc, count: totE))
            packedDst.append(contentsOf: UnsafeBufferPointer(start: eDst, count: totE))
            packedSpd.append(contentsOf: UnsafeBufferPointer(start: spd, count: totS))
            packedGlob.append(contentsOf: UnsafeBufferPointer(start: glob, count: M * globFeatDim))

            var mSmilesList: [String] = []
            var mLevelList: [Int] = []
            var mMultList: [Int] = []
            mSmilesList.reserveCapacity(M)
            mLevelList.reserveCapacity(M)
            mMultList.reserveCapacity(M)

            for m in 0..<M {
                microDescs.append(MicroDesc(
                    atomOffset: UInt32(baseAtom + Int(mAOff[m])),
                    numAtoms: UInt32(mACnt[m]),
                    edgeOffset: UInt32(baseEdge + Int(mEOff[m])),
                    numEdges: UInt32(mECnt[m]),
                    spdOffset: UInt32(baseSpd + Int(mSOff[m]))
                ))
                mSmilesList.append(mSmis[m].map { String(cString: $0) } ?? "")
                mLevelList.append(Int(mLvl[m]))
                mMultList.append(Int(mMult[m]))
            }

            let parentSmi = withUnsafePointer(to: b.parentSmiles) {
                $0.withMemoryRebound(to: CChar.self, capacity: 512) { String(cString: $0) }
            }
            let hsCopy = Array(UnsafeBufferPointer(start: mHs, count: M * parentN))

            mols.append(EnumeratedMol(
                inputIndex: inputIdx,
                inputSMILES: smi,
                parentSMILES: parentSmi,
                qRef: Int(b.qRef),
                parentNumAtoms: parentN,
                numTautomers: Int(b.numTautomers),
                truncated: b.truncated,
                microStart: microStart,
                numMicros: M,
                microSmiles: mSmilesList,
                microLevel: mLevelList,
                microMult: mMultList,
                microParentHs: hsCopy
            ))
        }

        let totalMicros = microDescs.count
        guard totalMicros > 0 else { return results }

        let totalAtoms = packedAtoms.count / atomFeatDim
        let totalEdges = packedSrc.count
        let totalSpd = packedSpd.count
        let numModels = weights.numModels

        // Dispatch all (microstate, model) pairs in chunks if very large to cap peak GPU scratch
        let rawEnergies = runMetalInference(
            device: device, pipeline: pipeline, weights: weights, queue: queue,
            packedAtoms: packedAtoms, packedBonds: packedBonds,
            packedSrc: packedSrc, packedDst: packedDst,
            packedSpd: packedSpd, packedGlob: packedGlob,
            microDescs: microDescs,
            totalAtoms: totalAtoms, totalEdges: totalEdges, totalSpd: totalSpd
        )
        guard let rawEnergies else { return results }

        // Exact FP64 Boltzmann thermodynamics per molecule
        for mol in mols {
            let M = mol.numMicros
            let logMult = mol.microMult.map { log10(Double(max($0, 1))) }

            // Extract and gauge-center per-member energies [K][M]
            var gMembers = [[Double]](repeating: [Double](repeating: 0.0, count: M), count: numModels)
            for k in 0..<numModels {
                var sum = 0.0
                let rowOff = k * totalMicros + mol.microStart
                for i in 0..<M {
                    let v = Double(rawEnergies[rowOff + i])
                    gMembers[k][i] = v
                    sum += v
                }
                let mean = sum / Double(M)
                for i in 0..<M { gMembers[k][i] -= mean }
            }

            var gMean = [Double](repeating: 0.0, count: M)
            var gStd = [Double](repeating: 0.0, count: M)
            for i in 0..<M {
                var s = 0.0
                for k in 0..<numModels { s += gMembers[k][i] }
                let mu = s / Double(numModels)
                gMean[i] = mu
                if numModels > 1 {
                    var v = 0.0
                    for k in 0..<numModels {
                        let d = gMembers[k][i] - mu
                        v += d * d
                    }
                    gStd[i] = sqrt(v / Double(numModels))
                }
            }

            // Group microstates by charge level
            let uniqueLevels = Array(Set(mol.microLevel)).sorted()
            var indicesByLevel: [Int: [Int]] = [:]
            for (idx, lvl) in mol.microLevel.enumerated() {
                indicesByLevel[lvl, default: []].append(idx)
            }

            func log10Z(_ g: [Double], level: Int) -> Double {
                guard let idxs = indicesByLevel[level], !idxs.isEmpty else { return -.infinity }
                var top = -Double.infinity
                for i in idxs { top = max(top, logMult[i] - g[i]) }
                var sum = 0.0
                for i in idxs { sum += pow(10.0, (logMult[i] - g[i]) - top) }
                return top + log10(max(sum, 1e-300))
            }

            // Dominant microstate index per charge level (for transition site attribution)
            var domIdxByLevel: [Int: Int] = [:]
            for lvl in uniqueLevels {
                guard let idxs = indicesByLevel[lvl] else { continue }
                var bestI = idxs[0]
                var bestScore = logMult[bestI] - gMean[bestI]
                for i in idxs.dropFirst() {
                    let sc = logMult[i] - gMean[i]
                    if sc > bestScore {
                        bestScore = sc
                        bestI = i
                    }
                }
                domIdxByLevel[lvl] = bestI
            }

            // Macroscopic transitions c -> c - 1
            var transitions: [MacroTransition] = []
            for hi in uniqueLevels where indicesByLevel[hi - 1] != nil {
                let lo = hi - 1
                let pkaMean = log10Z(gMean, level: hi) - log10Z(gMean, level: lo)
                var pkaStd = 0.0
                if numModels > 1 {
                    let vals = gMembers.map { log10Z($0, level: hi) - log10Z($0, level: lo) }
                    let mu = vals.reduce(0.0, +) / Double(vals.count)
                    let varSum = vals.reduce(0.0) { $0 + ($1 - mu) * ($1 - mu) }
                    pkaStd = sqrt(varSum / Double(vals.count))
                }

                let hiIdx = domIdxByLevel[hi]!
                let loIdx = domIdxByLevel[lo]!
                // Identify the heavy atom whose H count dropped by 1 between dominant states of hi and lo
                var changedAtom: Int? = nil
                let pN = mol.parentNumAtoms
                let hiBase = hiIdx * pN
                let loBase = loIdx * pN
                for a in 0..<pN {
                    if mol.microParentHs[hiBase + a] - mol.microParentHs[loBase + a] == 1 {
                        changedAtom = a
                        break
                    }
                }

                let label = hi >= 1 ? "pKaH\(hi)" : "pKa\(1 - hi)"
                transitions.append(MacroTransition(
                    label: label,
                    fromLevel: hi,
                    toLevel: lo,
                    fromCharge: mol.qRef + hi,
                    toCharge: mol.qRef + lo,
                    pKa: pkaMean,
                    std: pkaStd,
                    inWaterWindow: pkaMean >= 0.0 && pkaMean <= 14.0,
                    dominantFromSMILES: mol.microSmiles[hiIdx],
                    dominantToSMILES: mol.microSmiles[loIdx],
                    siteAtomIdx: changedAtom
                ))
            }
            transitions.sort { $0.pKa < $1.pKa }

            // Exact Boltzmann populations at target pH
            func populations(_ g: [Double]) -> [Double] {
                var logW = [Double](repeating: 0.0, count: M)
                var top = -Double.infinity
                for i in 0..<M {
                    let lw = logMult[i] - g[i] - Double(mol.microLevel[i]) * pH
                    logW[i] = lw
                    if lw > top { top = lw }
                }
                var w = [Double](repeating: 0.0, count: M)
                var sum = 0.0
                for i in 0..<M {
                    let v = pow(10.0, logW[i] - top)
                    w[i] = v
                    sum += v
                }
                let inv = sum > 0 ? 1.0 / sum : 1.0 / Double(M)
                return w.map { $0 * inv }
            }

            let pops = populations(gMean)
            let memberPops = gMembers.map { populations($0) }
            var popStd = [Double](repeating: 0.0, count: M)
            if numModels > 1 {
                for i in 0..<M {
                    let mu = memberPops.reduce(0.0) { $0 + $1[i] } / Double(numModels)
                    let vs = memberPops.reduce(0.0) { $0 + ($1[i] - mu) * ($1[i] - mu) }
                    popStd[i] = sqrt(vs / Double(numModels))
                }
            }

            var effLogW = [Double](repeating: 0.0, count: M)
            var maxEff = -Double.infinity
            for i in 0..<M {
                let lw = logMult[i] - gMean[i] - Double(mol.microLevel[i]) * pH
                effLogW[i] = lw
                if lw > maxEff { maxEff = lw }
            }

            let sortedIndices = (0..<M).sorted { pops[$0] > pops[$1] }
            let bestIdx = sortedIndices[0]
            var microPreds: [MicrostatePrediction] = []
            microPreds.reserveCapacity(M)
            for idx in sortedIndices {
                microPreds.append(MicrostatePrediction(
                    smiles: mol.microSmiles[idx],
                    level: mol.microLevel[idx],
                    formalCharge: mol.qRef + mol.microLevel[idx],
                    multiplicity: mol.microMult[idx],
                    energyPK: gMean[idx],
                    energyStdPK: gStd[idx],
                    deltaGKcal: (maxEff - effLogW[idx]) * pkToKcal,
                    population: pops[idx],
                    populationStd: popStd[idx]
                ))
            }

            var expectedCharge = 0.0
            for i in 0..<M {
                expectedCharge += pops[i] * Double(mol.qRef + mol.microLevel[i])
            }

            // Derive per-site SitePrediction entries from aqueous-window transitions
            var siteMap: [Int: SitePrediction] = [:]
            for tr in transitions where tr.inWaterWindow {
                guard let aidx = tr.siteAtomIdx else { continue }
                let isAcid = tr.fromLevel <= 0
                if siteMap[aidx] == nil {
                    siteMap[aidx] = SitePrediction(
                        atomIdx: aidx,
                        pKa: tr.pKa,
                        isAcid: isAcid,
                        ionizableProbability: 1.0,
                        acidProbability: isAcid ? 1.0 : 0.0
                    )
                }
            }
            let sitePreds = siteMap.values.sorted { $0.atomIdx < $1.atomIdx }

            results[mol.inputIndex] = MoleculePKaResult(
                inputSMILES: mol.inputSMILES,
                parentSMILES: mol.parentSMILES,
                qRef: mol.qRef,
                pH: pH,
                numTautomers: mol.numTautomers,
                truncated: mol.truncated,
                dominantSMILES: mol.microSmiles[bestIdx],
                dominantCharge: mol.qRef + mol.microLevel[bestIdx],
                dominantPopulation: pops[bestIdx],
                expectedCharge: expectedCharge,
                transitions: transitions,
                microstates: microPreds,
                sitePredictions: sitePreds,
                parentAtomCount: mol.parentNumAtoms
            )
        }

        return results
    }

    // MARK: - Backwards-Compatible Site API

    /// Predict per-atom ionizable sites for a single SMILES.
    static func predict(
        smiles: String,
        ionThreshold: Float = 0.5
    ) -> [SitePrediction] {
        predictBatch(smiles: [smiles], ionThreshold: ionThreshold).first ?? []
    }

    /// Predict per-atom ionizable sites for a batch of SMILES.
    static func predictBatch(
        smiles: [String],
        ionThreshold: Float = 0.5
    ) -> [[SitePrediction]] {
        let microResults = predictMicrostatesBatch(smiles: smiles, pH: 7.4)
        return microResults.map { res in
            guard let res else { return [] }
            if ionThreshold > 0 {
                return res.sitePredictions.filter { $0.ionizableProbability >= ionThreshold }
            }
            // When ionThreshold == 0, return an entry for every heavy atom (preserving legacy contract)
            let byAtom = Dictionary(uniqueKeysWithValues: res.sitePredictions.map { ($0.atomIdx, $0) })
            return (0..<res.parentAtomCount).map { a in
                byAtom[a] ?? SitePrediction(
                    atomIdx: a, pKa: 0.0, isAcid: false,
                    ionizableProbability: 0.0, acidProbability: 0.0
                )
            }
        }
    }

    // MARK: - Metal Dispatch

    private static func runMetalInference(
        device: MTLDevice,
        pipeline: MTLComputePipelineState,
        weights: PKaGNNWeightLoader.LoadedWeights,
        queue: MTLCommandQueue,
        packedAtoms: [Float],
        packedBonds: [Float],
        packedSrc: [Int32],
        packedDst: [Int32],
        packedSpd: [UInt8],
        packedGlob: [Float],
        microDescs: [MicroDesc],
        totalAtoms: Int,
        totalEdges: Int,
        totalSpd: Int
    ) -> [Float]? {
        dispatchLock.lock()
        defer { dispatchLock.unlock() }

        let numMicros = microDescs.count
        let numModels = weights.numModels

        let atomBytes = totalAtoms * atomFeatDim * MemoryLayout<Float>.stride
        let bondBytes = totalEdges * bondFeatDim * MemoryLayout<Float>.stride
        let srcBytes = totalEdges * MemoryLayout<Int32>.stride
        let dstBytes = totalEdges * MemoryLayout<Int32>.stride
        let spdBytes = totalSpd * MemoryLayout<UInt8>.stride
        let globBytes = numMicros * globFeatDim * MemoryLayout<Float>.stride
        let descBytes = numMicros * MemoryLayout<MicroDesc>.stride
        let nodeScratchBytes = numModels * totalAtoms * hiddenDim * 7 * MemoryLayout<Float>.stride
        let edgeScratchBytes = numModels * totalEdges * hiddenDim * MemoryLayout<Float>.stride
        let outBytes = numModels * numMicros * MemoryLayout<Float>.stride

        guard let atomBuf = scratch.ensure(&scratch.atomFeat, device: device, minBytes: atomBytes),
              let bondBuf = scratch.ensure(&scratch.bondFeat, device: device, minBytes: bondBytes),
              let srcBuf = scratch.ensure(&scratch.edgeSrc, device: device, minBytes: srcBytes),
              let dstBuf = scratch.ensure(&scratch.edgeDst, device: device, minBytes: dstBytes),
              let spdBuf = scratch.ensure(&scratch.spdMat, device: device, minBytes: spdBytes),
              let globBuf = scratch.ensure(&scratch.microGlob, device: device, minBytes: globBytes),
              let descBuf = scratch.ensure(&scratch.microDescs, device: device, minBytes: descBytes),
              let nodeBuf = scratch.ensure(&scratch.scratchNode, device: device, minBytes: nodeScratchBytes, options: .storageModePrivate),
              let edgeBuf = scratch.ensure(&scratch.scratchEdge, device: device, minBytes: edgeScratchBytes, options: .storageModePrivate),
              let outBuf = scratch.ensure(&scratch.output, device: device, minBytes: outBytes) else {
            return nil
        }

        _ = packedAtoms.withUnsafeBytes { memcpy(atomBuf.contents(), $0.baseAddress!, atomBytes) }
        _ = packedBonds.withUnsafeBytes { memcpy(bondBuf.contents(), $0.baseAddress!, bondBytes) }
        _ = packedSrc.withUnsafeBytes { memcpy(srcBuf.contents(), $0.baseAddress!, srcBytes) }
        _ = packedDst.withUnsafeBytes { memcpy(dstBuf.contents(), $0.baseAddress!, dstBytes) }
        _ = packedSpd.withUnsafeBytes { memcpy(spdBuf.contents(), $0.baseAddress!, spdBytes) }
        _ = packedGlob.withUnsafeBytes { memcpy(globBuf.contents(), $0.baseAddress!, globBytes) }
        _ = microDescs.withUnsafeBytes { memcpy(descBuf.contents(), $0.baseAddress!, descBytes) }

        var params = DispatchParams(
            numMicrostates: UInt32(numMicros),
            numModels: UInt32(numModels),
            totalAtoms: UInt32(totalAtoms),
            totalEdges: UInt32(totalEdges)
        )

        guard let cmdBuf = queue.makeCommandBuffer(),
              let encoder = cmdBuf.makeComputeCommandEncoder() else {
            return nil
        }

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(atomBuf, offset: 0, index: 0)
        encoder.setBuffer(bondBuf, offset: 0, index: 1)
        encoder.setBuffer(srcBuf, offset: 0, index: 2)
        encoder.setBuffer(dstBuf, offset: 0, index: 3)
        encoder.setBuffer(spdBuf, offset: 0, index: 4)
        encoder.setBuffer(globBuf, offset: 0, index: 5)
        encoder.setBuffer(descBuf, offset: 0, index: 6)
        encoder.setBytes(&params, length: MemoryLayout<DispatchParams>.stride, index: 7)
        encoder.setBuffer(weights.weightBuffer, offset: 0, index: 8)
        encoder.setBuffer(weights.entryBuffer, offset: 0, index: 9)
        encoder.setBuffer(nodeBuf, offset: 0, index: 10)
        encoder.setBuffer(edgeBuf, offset: 0, index: 11)
        encoder.setBuffer(outBuf, offset: 0, index: 12)

        encoder.dispatchThreadgroups(
            MTLSize(width: numMicros, height: numModels, depth: 1),
            threadsPerThreadgroup: MTLSize(width: hiddenDim, height: 1, depth: 1)
        )
        encoder.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        guard cmdBuf.status == .completed else {
            print("[PKaGNN] Command buffer failed: \(cmdBuf.error?.localizedDescription ?? "unknown error")")
            return nil
        }

        let count = numModels * numMicros
        let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: count)
        let out = Array(UnsafeBufferPointer(start: ptr, count: count))
        guard out.allSatisfy(\.isFinite) else {
            print("[PKaGNN] Non-finite energy output from pkaMicrostateGPS")
            return nil
        }
        return out
    }
}
