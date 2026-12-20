// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
@preconcurrency import MetalKit
import simd

// MARK: - DockingEngine Execution (runDocking, GA loop, GPU dispatch, reranking)

@MainActor
extension DockingEngine {

    // MARK: - Rerank Helpers

    private struct RerankRNG {
        private var state: UInt64

        init(seed: UInt64) {
            state = seed &+ 0x9E3779B97F4A7C15
        }

        mutating func nextUInt32() -> UInt32 {
            state = state &* 2862933555777941757 &+ 3037000493
            return UInt32(truncatingIfNeeded: state >> 16)
        }

        mutating func nextFloat() -> Float {
            Float(nextUInt32()) / Float(UInt32.max)
        }

        mutating func signed(amplitude: Float) -> Float {
            (nextFloat() * 2 - 1) * amplitude
        }

        mutating func vectorInUnitSphere(scale: Float) -> SIMD3<Float> {
            for _ in 0..<16 {
                let v = SIMD3<Float>(
                    signed(amplitude: 1),
                    signed(amplitude: 1),
                    signed(amplitude: 1)
                )
                let len2 = simd_length_squared(v)
                if len2 > 1e-4, len2 <= 1 {
                    return v * scale
                }
            }
            return SIMD3<Float>(scale, 0, 0)
        }
    }

    private func wrappedAngle(_ angle: Float) -> Float {
        var wrapped = angle
        while wrapped > .pi { wrapped -= 2 * .pi }
        while wrapped < -.pi { wrapped += 2 * .pi }
        return wrapped
    }

    private struct RerankProfile {
        var variantsPerCluster: Int
        var localSearchSteps: Int
        var translationJitter: Float
        var rotationJitter: Float
        var torsionJitter: Float

        var runsLocalOptimization: Bool { localSearchSteps > 0 }
    }

    private func rerankProfile(for scoringMethod: ScoringMethod) -> RerankProfile {
        switch scoringMethod {
        case .drusina:
            if drusinaV3State.ready && drusinaV3State.params.numMetals == 0 {
                // Continuous explicit Drusina L-BFGS (directional H-bonds, Explicit-H AMBER x MMFF94,
                // Donald salt bridges, 1-4 clashes, Blondel-Karplus torsions) eliminates 0.375 Å grid error
                // and relaxes 180° flips + gauche kicks + Pass-2 focused kicks into true continuous minima.
                // Metal targets keep exact full-Drusina rescoring over sampled basins to preserve flat-top
                // AutoDock4Zn ramp + ligand-side H-bond/desolvation balance.
                return RerankProfile(
                    variantsPerCluster: 2,
                    localSearchSteps: 30,
                    translationJitter: 0.45,
                    rotationJitter: 0.14,
                    torsionJitter: 0.25
                )
            }
            return RerankProfile(
                variantsPerCluster: 1,
                localSearchSteps: 0,
                translationJitter: 0,
                rotationJitter: 0,
                torsionJitter: 0
            )
        default:
            return RerankProfile(
                variantsPerCluster: max(config.explicitRerankVariantsPerCluster, 1),
                localSearchSteps: max(config.explicitRerankLocalSearchSteps, 1),
                translationJitter: 0.75,
                rotationJitter: 0.18,
                torsionJitter: 0.30
            )
        }
    }

    func makeDockPose(from result: DockingResult) -> DockPose {
        var pose = DockPose()
        pose.translation = result.pose.translation
        pose.energy = result.energy
        pose.rotation = SIMD4<Float>(
            result.pose.rotation.imag.x,
            result.pose.rotation.imag.y,
            result.pose.rotation.imag.z,
            result.pose.rotation.real
        )
        let torsions = result.pose.torsions
        withUnsafeMutablePointer(to: &pose.torsions) {
            $0.withMemoryRebound(to: Float.self, capacity: 32) { buffer in
                for i in 0..<min(torsions.count, 32) {
                    buffer[i] = torsions[i]
                }
            }
        }
        pose.numTorsions = Int32(min(torsions.count, 32))
        pose.generation = Int32(result.generation)
        pose.stericEnergy = result.stericEnergy
        pose.hydrophobicEnergy = result.hydrophobicEnergy
        pose.hbondEnergy = result.hbondEnergy
        pose.torsionPenalty = result.torsionPenalty
        pose.clashPenalty = 0
        pose.drusinaCorrection = 0
        pose.constraintPenalty = 0
        return pose
    }

    private func makeRerankSeedPose(
        from result: DockingResult,
        variantIndex: Int,
        profile: RerankProfile
    ) -> DockPose {
        var pose = makeDockPose(from: result)
        guard variantIndex > 0 else { return pose }

        let seed = UInt64(bitPattern: Int64(result.id &* 1_315_423_911
            ^ result.clusterID &* 374_761_393
            ^ variantIndex &* 668_265_263))
        var rng = RerankRNG(seed: seed)

        pose.translation += rng.vectorInUnitSphere(scale: profile.translationJitter)

        let axis = simd_normalize(rng.vectorInUnitSphere(scale: 1))
        let deltaRotation = simd_quatf(angle: rng.signed(amplitude: profile.rotationJitter), axis: axis)
        let currentRotation = simd_quatf(ix: pose.rotation.x, iy: pose.rotation.y, iz: pose.rotation.z, r: pose.rotation.w)
        let updatedRotation = deltaRotation * currentRotation
        pose.rotation = SIMD4<Float>(
            updatedRotation.imag.x,
            updatedRotation.imag.y,
            updatedRotation.imag.z,
            updatedRotation.real
        )

        let torsionCount = max(0, min(Int(pose.numTorsions), 32))
        guard torsionCount > 0 else { return pose }
        withUnsafeMutablePointer(to: &pose.torsions) {
            $0.withMemoryRebound(to: Float.self, capacity: 32) { buffer in
                for index in 0..<torsionCount {
                    buffer[index] = wrappedAngle(buffer[index] + rng.signed(amplitude: profile.torsionJitter))
                }
            }
        }
        return pose
    }

    // MARK: - Explicit Reranking

    func scorePopulationExplicit(
        buffer: MTLBuffer,
        gridParamsBuffer: MTLBuffer,
        gaParamsBuffer: MTLBuffer,
        populationSize: Int,
        finishAfterStop: Bool = false
    ) -> Bool {
        let protBuf = pocketProteinAtomBuffer ?? proteinAtomBuffer!
        let gpBuf = (pocketProteinAtomBuffer != nil ? pocketGridParamsBuffer : nil) ?? gridParamsBuffer
        let simdWidth = explicitScorePipeline.threadExecutionWidth
        let totalThreads = max(populationSize, 1) * simdWidth
        let tgSize = MTLSize(width: simdWidth, height: 1, depth: 1)
        let tgCount = MTLSize(width: (totalThreads + tgSize.width - 1) / tgSize.width, height: 1, depth: 1)
        var buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligandAtomBuffer!, 1), (protBuf, 2),
            (gpBuf, 3), (gaParamsBuffer, 4),
            (torsionEdgeBuffer!, 5), (movingIndicesBuffer!, 6),
            (intraPairsBuffer!, 7)
        ]
        buffers.append(contentsOf: pharmacophoreBindings())
        return dispatchCompute(pipeline: explicitScorePipeline, buffers: buffers,
                        threadGroups: tgCount, threadGroupSize: tgSize, finishAfterStop: finishAfterStop)
    }

    /// Continuous L-BFGS local search against pocket-culled explicit protein atoms (32-lane SIMD per pose).
    func localOptimizeExplicit(
        buffer: MTLBuffer,
        gridParamsBuffer: MTLBuffer,
        gaParamsBuffer: MTLBuffer,
        populationSize: Int
    ) {
        guard let pipe = localSearchExplicitSIMDPipeline,
              let ligBuf = ligandAtomBuffer,
              let protBuf = pocketProteinAtomBuffer ?? proteinAtomBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let ipBuf = intraPairsBuffer else { return }
        let gpBuf = (pocketProteinAtomBuffer != nil ? pocketGridParamsBuffer : nil) ?? gridParamsBuffer
        let tgSize = MTLSize(width: 32, height: 1, depth: 1)
        let tgCount = MTLSize(width: max(populationSize, 1), height: 1, depth: 1)
        var buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligBuf, 1), (protBuf, 2),
            (gpBuf, 3), (gaParamsBuffer, 4),
            (teBuf, 5), (miBuf, 6), (ipBuf, 7)
        ]
        buffers.append(contentsOf: pharmacophoreBindings())
        dispatchCompute(pipeline: pipe, buffers: buffers,
                        threadGroups: tgCount, threadGroupSize: tgSize)
    }

    /// Decompose Vina intermolecular energy into steric/hydrophobic/hbond via explicit
    /// pair evaluation.  Only updates the three decomposition fields; total energy is
    /// left untouched so rankings are not affected.
    func decomposeVinaEnergy(
        buffer: MTLBuffer,
        gaParamsBuffer: MTLBuffer?,
        populationSize: Int
    ) {
        guard let ligBuf = ligandAtomBuffer,
              let paBuf = pocketProteinAtomBuffer ?? proteinAtomBuffer,
              let baseGP = gridParamsBuffer,
              let gaBuf = gaParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer else { return }
        let gpBuf = (pocketProteinAtomBuffer != nil ? pocketGridParamsBuffer : nil) ?? baseGP

        let simdWidth = decomposeVinaEnergyPipeline.threadExecutionWidth
        let totalThreads = max(populationSize, 1) * simdWidth
        let tgSize = MTLSize(width: simdWidth, height: 1, depth: 1)
        let tgCount = MTLSize(width: (totalThreads + tgSize.width - 1) / tgSize.width, height: 1, depth: 1)
        let buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligBuf, 1), (paBuf, 2),
            (gpBuf, 3), (gaBuf, 4),
            (teBuf, 5), (miBuf, 6)
        ]
        dispatchCompute(pipeline: decomposeVinaEnergyPipeline, buffers: buffers,
                        threadGroups: tgCount, threadGroupSize: tgSize)
    }

    func localOptimizeGrid(
        buffer: MTLBuffer,
        gridParamsBuffer: MTLBuffer,
        gaParamsBuffer: MTLBuffer,
        populationSize: Int
    ) {
        let tgSize: MTLSize
        let tgCount: MTLSize
        if localSearchIsSIMD {
            tgSize = MTLSize(width: 32, height: 1, depth: 1)
            tgCount = MTLSize(width: max(populationSize, 1), height: 1, depth: 1)
        } else {
            tgSize = MTLSize(width: min(max(populationSize, 1), 64), height: 1, depth: 1)
            tgCount = MTLSize(width: (max(populationSize, 1) + tgSize.width - 1) / tgSize.width, height: 1, depth: 1)
        }
        var buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligandAtomBuffer!, 1),
            (vinaAffinityGridBuffer!, 2), (vinaTypeIndexBuffer!, 3),
            (gridParamsBuffer, 4), (gaParamsBuffer, 5),
            (torsionEdgeBuffer!, 6), (movingIndicesBuffer!, 7),
            (intraPairsBuffer!, 8)
        ]
        if localSearchIsSIMD {
            buffers.append(contentsOf: kinematicsBindings(includeMeta: true))
        }
        buffers.append(contentsOf: pharmacophoreBindings())
        dispatchCompute(pipeline: activeLocalSearchPipeline, buffers: buffers,
                        threadGroups: tgCount, threadGroupSize: tgSize)
    }

    func rerankClusterRepresentativesExplicit(
        _ results: [DockingResult],
        scoringMethod: ScoringMethod,
        ligandAtoms: [Atom],
        centroid: SIMD3<Float>,
        explicitlyScoredPopulation: [DockingResult]?,
        selection: PoseSelection = .standard,
        automorphisms: [[Int]] = []
    ) async -> [DockingResult] {
        guard isRunning, config.explicitRerankTopClusters > 0,
              proteinAtomBuffer != nil,
              let gridParamsBuffer,
              let gaParamsBuffer,
              !results.isEmpty else {
            return results
        }

        let leaders = results
            .filter { $0.clusterRank == 0 }
            .sorted { $0.energy < $1.energy }
        guard !leaders.isEmpty else { return results }

        let rerankCount = min(scoringMethod == .drusina ? max(config.explicitRerankTopClusters, 36) : config.explicitRerankTopClusters, leaders.count)
        let rerankProfile = rerankProfile(for: scoringMethod)
        let variantsPerCluster = rerankProfile.variantsPerCluster
        let rerankLeaders = Array(leaders.prefix(rerankCount))
        var representativePoses: [DockPose] = []
        var variantClusterIDs: [Int] = []
        representativePoses.reserveCapacity(rerankLeaders.count * variantsPerCluster)
        variantClusterIDs.reserveCapacity(rerankLeaders.count * variantsPerCluster)
        for (leaderIdx, leader) in rerankLeaders.enumerated() {
            let baseSeed = makeRerankSeedPose(from: leader, variantIndex: 0, profile: rerankProfile)
            for variantIndex in 0..<variantsPerCluster {
                representativePoses.append(variantIndex == 0 ? baseSeed : makeRerankSeedPose(
                    from: leader,
                    variantIndex: variantIndex,
                    profile: rerankProfile
                ))
                variantClusterIDs.append(leader.clusterID)
            }
            // For Drusina v3/v4: add systematic 180° single-torsion flips on top 14 cluster leaders
            // (plus ±120° gauche rotamer kicks on top 6 leaders) to escape flipped ring/rotamer traps (< 10 ms on GPU).
            if scoringMethod == .drusina && drusinaV3State.ready && leaderIdx < 14 {
                let flips = makeDrusinaFlipVariants(
                    from: baseSeed,
                    maxFlips: 12,
                    includeGaucheKicks: leaderIdx < 6
                )
                for fp in flips {
                    representativePoses.append(fp)
                    variantClusterIDs.append(leader.clusterID)
                }
            }
        }

        let repBuffer = device.makeBuffer(
            bytes: &representativePoses,
            length: representativePoses.count * MemoryLayout<DockPose>.stride,
            options: .storageModeShared
        )
        guard let repBuffer else { return results }

        let currentGA = gaParamsBuffer.contents().bindMemory(to: GAParams.self, capacity: 1).pointee
        var rerankGA = currentGA
        rerankGA.populationSize = UInt32(representativePoses.count)
        rerankGA.localSearchSteps = UInt32(rerankProfile.localSearchSteps)
        let rerankGABuffer = device.makeBuffer(
            bytes: &rerankGA,
            length: MemoryLayout<GAParams>.stride,
            options: .storageModeShared
        )
        guard let rerankGABuffer else { return results }

        if rerankProfile.runsLocalOptimization {
            // Refine jittered cluster variants on the grid first, then relax into continuous
            // exact explicit-atom minima (eliminating 0.375 Å grid discretization error).
            if variantsPerCluster > 1 && vinaAffinityGridBuffer != nil && vinaTypeIndexBuffer != nil {
                localOptimizeGrid(
                    buffer: repBuffer,
                    gridParamsBuffer: gridParamsBuffer,
                    gaParamsBuffer: rerankGABuffer,
                    populationSize: representativePoses.count
                )
            }
            var explicitLSGA = rerankGA
            explicitLSGA.localSearchSteps = UInt32(min(max(rerankProfile.localSearchSteps, 25), 35))
            rerankGABuffer.contents().copyMemory(from: &explicitLSGA, byteCount: MemoryLayout<GAParams>.stride)
            if scoringMethod == .drusina && drusinaV3State.ready {
                localOptimizeExplicitDrusinaV3(
                    buffer: repBuffer,
                    gridParamsBuffer: gridParamsBuffer,
                    gaParamsBuffer: rerankGABuffer,
                    populationSize: representativePoses.count
                )
            } else {
                localOptimizeExplicit(
                    buffer: repBuffer,
                    gridParamsBuffer: gridParamsBuffer,
                    gaParamsBuffer: rerankGABuffer,
                    populationSize: representativePoses.count
                )
            }
            rerankGABuffer.contents().copyMemory(from: &rerankGA, byteCount: MemoryLayout<GAParams>.stride)
        }
        if scoringMethod == .drusina {
            if drusinaV3State.ready {
                guard scorePopulationDrusinaV3(
                    buffer: repBuffer,
                    gridParamsBuffer: gridParamsBuffer,
                    gaParamsBuffer: rerankGABuffer,
                    populationSize: representativePoses.count
                ) else { return results }
            } else if scorePopulationExplicit(
                buffer: repBuffer,
                gridParamsBuffer: gridParamsBuffer,
                gaParamsBuffer: rerankGABuffer,
                populationSize: representativePoses.count
            ) {
                let tgSize = MTLSize(width: min(representativePoses.count, 256), height: 1, depth: 1)
                let tgCount = MTLSize(width: (representativePoses.count + 255) / 256, height: 1, depth: 1)
                applyDrusinaCorrectionSync(
                    buffer: repBuffer,
                    gaParamsBuffer: rerankGABuffer,
                    tg: tgCount,
                    tgs: tgSize
                )
            } else {
                return results
            }
        } else if scoringMethod == .pignet2 {
            guard scorePIGNet2(buffer: repBuffer, gaParamsBuffer: rerankGABuffer) else {
                // All originals were scored successfully on the same scale.
                return results
            }
        } else {
            guard scorePopulationExplicit(
                buffer: repBuffer,
                gridParamsBuffer: gridParamsBuffer,
                gaParamsBuffer: rerankGABuffer,
                populationSize: representativePoses.count
            ) else { return results }
        }

        let rescoredLeaders = extractAllResults(
            from: repBuffer,
            ligandAtoms: ligandAtoms,
            centroid: centroid,
            idOffset: explicitlyScoredPopulation?.count ?? 0,
            maxPoses: representativePoses.count
        )
        // Pass-2 focused local polish for Drusina: take the top 6 distinct full-Drusina basins
        // and launch 4 small rigid+torsion kicks each (24 poses, < 5 ms on GPU) to snap near-misses cleanly.
        var polishedExtra: [DockingResult] = []
        if scoringMethod == .drusina && drusinaV3State.ready && rerankProfile.runsLocalOptimization {
            let p1Ptr = repBuffer.contents().bindMemory(to: DockPose.self, capacity: representativePoses.count)
            let p1Ordered = (0..<representativePoses.count)
                .filter { p1Ptr[$0].energy.isFinite }
                .sorted { p1Ptr[$0].energy < p1Ptr[$1].energy }
            var distinctSeeds: [DockPose] = []
            for idx in p1Ordered where distinctSeeds.count < 12 {
                let p = p1Ptr[idx]
                let tooClose = distinctSeeds.contains { simd_distance_squared($0.translation, p.translation) < 2.25 }
                if !tooClose { distinctSeeds.append(p) }
            }
            var pass2Poses: [DockPose] = []
            pass2Poses.reserveCapacity(distinctSeeds.count * 4)
            for s in distinctSeeds {
                pass2Poses.append(contentsOf: makeDrusinaFocusedPolishVariants(from: s))
            }
            if !pass2Poses.isEmpty,
               let p2Buf = device.makeBuffer(bytes: &pass2Poses,
                                             length: pass2Poses.count * MemoryLayout<DockPose>.stride,
                                             options: .storageModeShared) {
                var p2GA = currentGA
                p2GA.populationSize = UInt32(pass2Poses.count)
                p2GA.localSearchSteps = 30
                if let p2GABuf = device.makeBuffer(bytes: &p2GA, length: MemoryLayout<GAParams>.stride, options: .storageModeShared) {
                    localOptimizeExplicitDrusinaV3(
                        buffer: p2Buf,
                        gridParamsBuffer: gridParamsBuffer,
                        gaParamsBuffer: p2GABuf,
                        populationSize: pass2Poses.count
                    )
                    if scorePopulationDrusinaV3(
                        buffer: p2Buf,
                        gridParamsBuffer: gridParamsBuffer,
                        gaParamsBuffer: p2GABuf,
                        populationSize: pass2Poses.count
                    ) {
                        polishedExtra = extractAllResults(
                            from: p2Buf,
                            ligandAtoms: ligandAtoms,
                            centroid: centroid,
                            idOffset: (explicitlyScoredPopulation?.count ?? 0) + rescoredLeaders.count,
                            maxPoses: pass2Poses.count
                        )
                    }
                }
            }
        }
        if let explicitlyScoredPopulation {
            // Keep the original minima too: optimizing on the grid can worsen the explicit
            // energy. Select modes from the final geometries on a single energy scale.
            let candidates = explicitlyScoredPopulation + rescoredLeaders + polishedExtra
            return await clusterPoses(
                candidates, automorphisms: automorphisms,
                scoringMethod: scoringMethod, selection: selection
            )
        }
        guard rescoredLeaders.count == representativePoses.count else { return results }

        var representativeByCluster: [Int: DockingResult] = [:]
        for (index, rescored) in rescoredLeaders.enumerated() {
            let sourceClusterID = variantClusterIDs[index]
            var updated = rescored
            updated.clusterID = sourceClusterID
            updated.clusterRank = 0
            if updated.energy < (representativeByCluster[sourceClusterID]?.energy ?? .infinity) {
                representativeByCluster[sourceClusterID] = updated
            }
        }

        let grouped = Dictionary(grouping: results, by: \.clusterID)
        let sortedClusterIDs = leaders
            .map(\.clusterID)
            .sorted {
                let lhs = representativeByCluster[$0]?.energy ?? grouped[$0]?.first?.energy ?? .infinity
                let rhs = representativeByCluster[$1]?.energy ?? grouped[$1]?.first?.energy ?? .infinity
                return lhs < rhs
            }

        var reranked: [DockingResult] = []
        reranked.reserveCapacity(results.count)

        for (newClusterID, oldClusterID) in sortedClusterIDs.enumerated() {
            guard let members = grouped[oldClusterID] else { continue }
            let originalLeader = members.first { $0.clusterRank == 0 }
            var leader = representativeByCluster[oldClusterID] ?? originalLeader ?? members[0]
            leader.clusterID = newClusterID
            leader.clusterRank = 0
            reranked.append(leader)

            var rank = 1
            for member in members.sorted(by: { $0.energy < $1.energy }) where member.clusterRank != 0 {
                var updated = member
                updated.clusterID = newClusterID
                updated.clusterRank = rank
                rank += 1
                reranked.append(updated)
            }
        }

        return reranked
    }

    // MARK: - Run Docking

    func runDocking(
        ligand: Molecule, pocket: BindingPocket, config: DockingConfig = DockingConfig(),
        scoringMethod: ScoringMethod = .vina, deferSiteRanking: Bool = false
    ) async -> [DockingResult] {
        guard !isRunning else { return [] }
        var config = config
        let requestedScoring = scoringMethod
        var scoringMethod = scoringMethod
        if requestedScoring == .drusML1 {
            guard drusML1?.canPredict == true else {
                ActivityLog.shared.error("DrusML1 weights or Metal kernels are unavailable.", category: .dock)
                return []
            }
            guard flexEngine?.isEnabled != true,
                  config.explicitRerankTopClusters > 0 else {
                ActivityLog.shared.error("DrusML1 needs rigid docking with explicit Vina rescoring.", category: .dock)
                return []
            }
            config.vinaRanking = .site
            scoringMethod = .vina
        }
        self.config = config
        isRunning = true
        currentGeneration = 0
        bestEnergy = .infinity

        let preparedLigand = prepareLigandGeometry(ligand)
        let heavyAtoms = preparedLigand.heavyAtoms
        let heavyBonds = preparedLigand.heavyBonds
        let centroid = preparedLigand.centroid
        var gpuLigAtoms = preparedLigand.gpuAtoms

        ActivityLog.shared.info(
            "[Engine] Ligand geometry: \(heavyAtoms.count) heavy atoms, \(heavyBonds.count) heavy bonds, " +
            "\(gpuLigAtoms.count) GPU atoms, centroid=(\(String(format: "%.2f, %.2f, %.2f", centroid.x, centroid.y, centroid.z)))",
            category: .dock
        )

        guard gpuLigAtoms.count > 0 else {
            ActivityLog.shared.error("[Engine] Ligand has no valid heavy atoms — cannot dock", category: .dock)
            isRunning = false
            return []
        }
        guard gpuLigAtoms.count <= 128 else {
            ActivityLog.shared.error("[Engine] Ligand has \(gpuLigAtoms.count) heavy atoms, exceeding the 128-atom GPU limit", category: .dock)
            isRunning = false
            return []
        }

        var ligMin = SIMD3<Float>(repeating: .infinity)
        var ligMax = SIMD3<Float>(repeating: -.infinity)
        var ligandRadiusSquared: Float = 0
        for a in gpuLigAtoms {
            ligMin = simd_min(ligMin, a.position)
            ligMax = simd_max(ligMax, a.position)
            ligandRadiusSquared += simd_length_squared(a.position)
        }
        let ligandHalfExtent = (ligMax - ligMin) * 0.5
        let ligandRadius = max(sqrt(ligandRadiusSquared / Float(max(gpuLigAtoms.count, 1))), 1.0)

        let requiredVinaTypes = Array(Set(gpuLigAtoms.map(\.vinaType).filter { $0 >= 0 && $0 <= maxSupportedVinaType })).sorted()
        if requiredVinaTypes.isEmpty {
            ActivityLog.shared.warn("[Engine] Ligand has no recognized Vina atom types (\(gpuLigAtoms.count) atoms, types: \(Set(gpuLigAtoms.map(\.vinaType)).sorted())) — docking may produce zero scores", category: .dock)
        }
        var canReuseDrusinaV3Grid = false
        let gridProteinRef = proteinStructure ?? (!proteinAtoms.isEmpty ? Molecule(name: "cached", atoms: proteinAtoms, bonds: [], title: "") : nil)
        if let protein = gridProteinRef {
            // When flex docking is active with excluded sidechains, build static affinity grids
            // from the rigid-only receptor so vacated sidechain positions don't leave hard steric walls,
            // while restoring the full protein metadata for interaction analysis and Drusina scoring.
            let skipVinaForDrusina = (scoringMethod == .drusina && drusinaV3Available)
            let effectiveHalfExtent = skipVinaForDrusina
                ? (drusinaV3State.variantGridExtentOverride ?? ligandHalfExtent)
                : ligandHalfExtent
            if let fe = flexEngine, fe.isEnabled, fe.excludedFromGrid, !fe.rigidProteinAtoms.isEmpty {
                let savedProtein = proteinStructure
                let savedHeavy = proteinAtoms
                let rigidProtein = Molecule(
                    name: protein.name,
                    atoms: fe.rigidProteinAtoms,
                    bonds: fe.rigidProteinBonds,
                    title: protein.title
                )
                computeGridMaps(
                    protein: rigidProtein,
                    pocket: pocket,
                    spacing: config.gridSpacing,
                    ligandExtent: effectiveHalfExtent,
                    requiredVinaTypes: requiredVinaTypes,
                    skipVinaAffinityBuild: skipVinaForDrusina
                )
                proteinStructure = savedProtein
                proteinAtoms = savedHeavy
            } else {
                computeGridMaps(
                    protein: protein,
                    pocket: pocket,
                    spacing: config.gridSpacing,
                    ligandExtent: effectiveHalfExtent,
                    requiredVinaTypes: requiredVinaTypes,
                    skipVinaAffinityBuild: skipVinaForDrusina
                )
                canReuseDrusinaV3Grid = skipVinaForDrusina && drusinaV3State.canReuseAffinityMaps
            }
        }

        ligandAtomCount = gpuLigAtoms.count
        // Reuse ligand atom buffer if large enough, otherwise reallocate
        let ligAtomSize = gpuLigAtoms.count * MemoryLayout<DockLigandAtom>.stride
        if ligAtomSize > lastLigandAtomBufferCapacity {
            ligandAtomBuffer = device.makeBuffer(bytes: &gpuLigAtoms, length: ligAtomSize, options: .storageModeShared)
            lastLigandAtomBufferCapacity = ligAtomSize
        } else {
            ligandAtomBuffer?.contents().copyMemory(from: &gpuLigAtoms, byteCount: ligAtomSize)
        }

        var torsionEdges: [TorsionEdge] = []
        var movingIndices: [Int32] = []
        for edge in filteredTorsionTree(for: ligand, heavyBonds: heavyBonds) {
            torsionEdges.append(TorsionEdge(
                atom1: Int32(edge.atom1),
                atom2: Int32(edge.atom2),
                movingStart: Int32(movingIndices.count),
                movingCount: Int32(edge.movingAtoms.count)
            ))
            movingIndices.append(contentsOf: edge.movingAtoms.map { Int32($0) })
        }
        let numTorsions = config.enableFlexibility ? min(torsionEdges.count, 32) : 0

        if torsionEdges.isEmpty {
            torsionEdges.append(TorsionEdge(atom1: 0, atom2: 0, movingStart: 0, movingCount: 0))
        }
        if movingIndices.isEmpty {
            movingIndices.append(0)
        }
        let torsionSize = torsionEdges.count * MemoryLayout<TorsionEdge>.stride
        if torsionSize > lastTorsionEdgeBufferCapacity {
            torsionEdgeBuffer = device.makeBuffer(bytes: &torsionEdges, length: torsionSize, options: .storageModeShared)
            lastTorsionEdgeBufferCapacity = torsionSize
        } else {
            torsionEdgeBuffer?.contents().copyMemory(from: &torsionEdges, byteCount: torsionSize)
        }
        let movingSize = movingIndices.count * MemoryLayout<Int32>.stride
        if movingSize > lastMovingIndicesBufferCapacity {
            movingIndicesBuffer = device.makeBuffer(bytes: &movingIndices, length: movingSize, options: .storageModeShared)
            lastMovingIndicesBufferCapacity = movingSize
        } else {
            movingIndicesBuffer?.contents().copyMemory(from: &movingIndices, byteCount: movingSize)
        }

        // Build flat pair list for intramolecular energy (empty when rigid)
        let pairList = numTorsions > 0
            ? Self.intramolecularPairList(
                atomCount: gpuLigAtoms.count, bonds: heavyBonds,
                torsionEdges: torsionEdges, movingIndices: movingIndices)
            : []
        // The GPU buffer needs at least one element; numIntraPairs (below) keeps the real count.
        var pairStorage = pairList.isEmpty ? [UInt32(0)] : pairList

        let pairSize = pairStorage.count * MemoryLayout<UInt32>.stride
        if pairSize > lastIntraPairsBufferCapacity {
            intraPairsBuffer = device.makeBuffer(bytes: &pairStorage, length: pairSize, options: .storageModeShared)
            lastIntraPairsBufferCapacity = pairSize
        } else {
            intraPairsBuffer?.contents().copyMemory(from: &pairStorage, byteCount: pairSize)
        }
        let referenceIntraEnergy = intramolecularReferenceEnergy(
            ligandAtoms: gpuLigAtoms,
            pairList: pairList
        )
        prepareKinematicsBuffers(
            ligandAtoms: gpuLigAtoms,
            torsionEdges: torsionEdges,
            movingIndices: movingIndices,
            numTorsions: numTorsions,
            pairList: pairList
        )

        ActivityLog.shared.info(
            "[Engine] Torsion tree: \(numTorsions) rotatable bonds, \(movingIndices.count) moving atom indices, refIntraE=\(String(format: "%.3f", referenceIntraEnergy))",
            category: .dock
        )

        // Prepare Drusina buffers lazily: only build now when `.drusina` scoring is active;
        // cache inputs so post-hoc `computeDrusinaDecomposition` can build them on demand.
        let useDrusina = scoringMethod == .drusina && drusinaScorePipeline != nil
        let drusinaPocketRadius = max(pocket.size.x, max(pocket.size.y, pocket.size.z)) + ligandRadius + 6.0
        drusinaBuffersPrepared = false
        lastDrusinaSetupCache = DrusinaSetupCache(
            ligandAtoms: heavyAtoms,
            ligandBonds: heavyBonds,
            gpuLigAtoms: gpuLigAtoms,
            centroid: centroid,
            pocketCenter: pocket.center,
            pocketRadius: drusinaPocketRadius
        )
        if useDrusina {
            prepareDrusinaBuffers(
                ligandAtoms: heavyAtoms,
                ligandBonds: heavyBonds,
                gpuLigAtoms: &gpuLigAtoms,
                centroid: centroid,
                pocketCenter: pocket.center,
                pocketRadius: drusinaPocketRadius
            )
            // Populate exact united-atom MMFF94 partial charges for Drusina electrostatics,
            // OBC Born self-desolvation, and Harder amide-pi dipoles (fallback: Gasteiger).
            applyDrusinaMMFF94Charges(ligand: ligand, gpuLigAtoms: &gpuLigAtoms)
            // Re-upload gpuLigAtoms so LIGATOM_FLAG_AROMATIC and MMFF94 charges reach the GPU.
            ligandAtomBuffer?.contents().copyMemory(from: &gpuLigAtoms, byteCount: ligAtomSize)
            lastDrusinaSetupCache?.gpuLigAtoms = gpuLigAtoms

            if drusinaV3Available {
                prepareDrusinaV3Buffers(
                    ligandAtoms: heavyAtoms,
                    ligandBonds: heavyBonds,
                    gpuLigAtoms: gpuLigAtoms,
                    pocket: pocket,
                    reuseProtein: canReuseDrusinaV3Grid
                )
                if !canReuseDrusinaV3Grid {
                    if computeDrusinaV3AffinityMaps() {
                        drusinaV3State.affinityMapsValid = flexEngine?.isEnabled != true
                    } else {
                        ActivityLog.shared.warn("[Engine] Drusina v3 affinity map build failed — falling back to Vina maps", category: .dock)
                        drusinaV3State.ready = false
                        drusinaV3State.affinityMapsValid = false
                        if let protein = proteinStructure {
                            computeGridMaps(
                                protein: protein, pocket: pocket, spacing: config.gridSpacing,
                                ligandExtent: ligandHalfExtent, requiredVinaTypes: requiredVinaTypes
                            )
                        }
                    }
                }
            }
        }

        // Prepare PIGNet2 physics-informed GNN scoring buffers.
        // PIGNet2 is a pose scorer, not a geometry-stable docking potential, so
        // docking search stays Vina-guided and PIGNet2 is applied as a reranker.
        let pignet2Available = scoringMethod == .pignet2
            && pignet2SetupPipeline != nil && pignet2EncodePipeline != nil
            && pignet2ProjectPipeline != nil && pignet2UpdatePipeline != nil
            && pignet2ScorePipeline != nil && pignet2Weights != nil
        let usePIGNet2Rescore = pignet2Available && preparePIGNet2Buffers(
            ligandAtoms: heavyAtoms,
            ligandBonds: heavyBonds,
            pocket: pocket,
            numRotatableBonds: numTorsions)
        if pignet2Available && !usePIGNet2Rescore {
            ActivityLog.shared.error(
                "[Engine] PIGNet2 setup failed (empty heavy-atom pocket or GPU error) - keeping Vina scores for this run",
                category: .dock
            )
            scoringMethod = .vina
        } else if scoringMethod == .pignet2 && !pignet2Available {
            // User picked PIGNet2 but the kernel failed to JIT-compile (typically
            // XPC_ERROR_CONNECTION_INTERRUPTED on the score kernel). Make this
            // visible; silently falling back to Vina is misleading.
            var missing: [String] = []
            if pignet2SetupPipeline == nil  { missing.append("setup") }
            if pignet2EncodePipeline == nil { missing.append("encode") }
            if pignet2ProjectPipeline == nil { missing.append("project") }
            if pignet2UpdatePipeline == nil { missing.append("update") }
            if pignet2ScorePipeline == nil  { missing.append("score") }
            if pignet2Weights == nil        { missing.append("weights") }
            let detail = missing.isEmpty ? "unknown reason" : "missing \(missing.joined(separator: ", "))"
            ActivityLog.shared.error(
                "PIGNet2 unavailable (\(detail)) - docking with Vina instead.",
                category: .dock
            )
            scoringMethod = .vina
        }
        ActivityLog.shared.info("[Engine] Scoring method: \(scoringMethod.rawValue), Drusina: \(useDrusina), PIGNet2 rerank: \(usePIGNet2Rescore)", category: .dock)

        // Resolve auto search method
        var resolvedSearchMethod: SearchMethod
        if config.searchMethod == .auto {
            resolvedSearchMethod = DockingConfig.automaticSearchMethod(torsions: numTorsions)
            ActivityLog.shared.info("[Engine] Auto search method resolved to: \(resolvedSearchMethod.rawValue) (torsions=\(numTorsions))", category: .dock)
        } else {
            resolvedSearchMethod = config.searchMethod
        }
        // Flexible sidechain scoring/evolution/local-search is only wired into the GA loop.
        // Force `.genetic` when flexible sidechains are active so sidechain atoms removed
        // from the receptor grid are always scored and evolved.
        if flexEngine?.isEnabled == true && resolvedSearchMethod != .genetic {
            ActivityLog.shared.info(
                "[Engine] Switching search method from \(resolvedSearchMethod.rawValue) to genetic for flexible sidechain docking",
                category: .dock
            )
            resolvedSearchMethod = .genetic
        }
        ActivityLog.shared.info("[Engine] Search method: \(resolvedSearchMethod.rawValue)", category: .dock)

        let popSize = config.populationSize
        let totalRuns = max(config.numRuns, 1)
        // Fill the GPU with independent populations. Bound both the work per generation
        // and the per-run parameter array copied by setBytes (4 KiB maximum).
        let batchGA = resolvedSearchMethod == .genetic && !usePIGNet2Rescore
            && flexEngine?.isEnabled != true && config.explorationPhaseRatio < 1
        let runsPerBatch = batchGA ? min(totalRuns, 16, max(1, 1024 / max(popSize, 1))) : 1
        let poseSize = popSize * runsPerBatch * MemoryLayout<DockPose>.stride
        if poseSize > lastPopulationBufferCapacity {
            populationBuffer = device.makeBuffer(length: poseSize, options: .storageModeShared)
            offspringBuffer = device.makeBuffer(length: poseSize, options: .storageModeShared)
            bestPopulationBuffer = device.makeBuffer(length: poseSize, options: .storageModeShared)
            lastPopulationBufferCapacity = poseSize
        }

        var gaParams = GAParams(
            populationSize: UInt32(popSize),
            numLigandAtoms: UInt32(gpuLigAtoms.count),
            numTorsions: UInt32(numTorsions),
            generation: 0,
            localSearchSteps: UInt32(max(config.localSearchSteps, 1)),
            mutationRate: config.mutationRate,
            crossoverRate: config.crossoverRate,
            translationStep: config.translationStep,
            rotationStep: config.rotationStep,
            torsionStep: config.torsionStep,
            gridSpacing: config.gridSpacing,
            ligandRadius: ligandRadius,
            mcTemperature: config.mcTemperature,
            referenceIntraEnergy: referenceIntraEnergy,
            numIntraPairs: UInt32(pairList.count),
            runSeed: 0,
            torsionExactFraction: config.torsionExactFraction,
            torsionLocalFraction: config.torsionLocalFraction,
            torsionLocalAmplitude: config.torsionLocalAmplitude,
            torsionRandomResetProbability: config.torsionRandomResetProbability,
            torsionPerturbationScale: config.torsionPerturbationScale,
            replicaPopSize: 0
        )
        gaParamsBuffer = device.makeBuffer(bytes: &gaParams, length: MemoryLayout<GAParams>.stride, options: .storageModeShared)

        let tgSize = MTLSize(width: min(popSize, 256), height: 1, depth: 1)
        let tgCount = MTLSize(width: (popSize + 255) / 256, height: 1, depth: 1)

        ActivityLog.shared.info(
            "[Engine] GA: pop=\(popSize), torsions=\(gaParams.numTorsions), " +
            "ligAtoms=\(gaParams.numLigandAtoms), lsSteps=\(gaParams.localSearchSteps), " +
            "T=\(String(format: "%.3f", gaParams.mcTemperature)), flex=\(config.enableFlexibility)",
            category: .dock
        )
        ActivityLog.shared.info(
            "[Engine] GPU dispatch: tgSize=\(tgSize.width), tgCount=\(tgCount.width), poseStride=\(MemoryLayout<DockPose>.stride) bytes",
            category: .dock
        )
        ActivityLog.shared.info(
            "[Engine] Buffers: pop=\(populationBuffer != nil), offspring=\(offspringBuffer != nil), " +
            "best=\(bestPopulationBuffer != nil), ligAtom=\(ligandAtomBuffer != nil), " +
            "grid=\(vinaAffinityGridBuffer != nil), gridParams=\(gridParamsBuffer != nil), " +
            "torsion=\(torsionEdgeBuffer != nil), moving=\(movingIndicesBuffer != nil), " +
            "exclusion=\(intraPairsBuffer != nil), gaParams=\(gaParamsBuffer != nil)",
            category: .dock
        )
        if let flexEng = flexEngine, flexEng.isEnabled {
            ActivityLog.shared.info(
                "[Engine] Flex: atoms=\(flexEng.numFlexAtoms), torsions=\(flexEng.numFlexTorsions), " +
                "chiSlots=\(flexEng.numChiSlots), buffers=(atom=\(flexEng.flexAtomBuffer != nil), " +
                "edge=\(flexEng.flexTorsionEdgeBuffer != nil), moving=\(flexEng.flexMovingIndicesBuffer != nil), " +
                "params=\(flexEng.flexParamsBuffer != nil))",
                category: .dock
            )
        }

        // Proposal operator for the standard search loop. `.genetic` runs the real
        // evolutionary step (elitist tournament selection + crossover + mutation across the
        // population, `gaEvolve`); anything else that reaches this loop — parallel tempering
        // falling through because its replica pipelines are unavailable — keeps the
        // single-DOF Metropolis random walk (`mcPerturb`). Both proposals share the same
        // buffer layout, scoring, local search and acceptance stages.
        let proposalPipeline: MTLComputePipelineState = resolvedSearchMethod == .genetic
            ? evolvePipeline
            : mcPerturbPipeline
        if resolvedSearchMethod == .genetic {
            ActivityLog.shared.info(
                "[Engine] GA operators: crossover=\(String(format: "%.2f", config.crossoverRate)), " +
                "mutation=\(String(format: "%.2f", config.explorationMutationRate))→\(String(format: "%.2f", config.mutationRate)), " +
                "tournament k=3, elites=\(max(popSize / 50, 1)), local search every \(max(config.localSearchFrequency, 1)) gen",
                category: .dock
            )
        }

        var aggregatedResults: [DockingResult] = []
        let localSearchFrequency = max(config.localSearchFrequency, 1)
        let liveUpdateFrequency = max(config.liveUpdateFrequency, 1)

        // Vina scores are reported against the best pose's own intra energy (see
        // rereferencedToBestPoseIntra); live poses use the same reference so the
        // "best so far" readout matches the final ranking.
        let usesBestPoseReference = scoringMethod == .vina && !(flexEngine?.isEnabled ?? false)
        let rankBySite = (requestedScoring == .vina || requestedScoring == .drusML1)
            && scoringMethod == .vina && canRankVinaSite
        if requestedScoring == .drusML1 && !rankBySite {
            ActivityLog.shared.error("DrusML1 requires an unconstrained rigid receptor and valid grid maps.", category: .dock)
            isRunning = false
            return []
        }
        func emitLiveUpdate(generation: Int, buffer: MTLBuffer?, count: Int) {
            if var best = extractBestPose(from: buffer, ligandAtoms: heavyAtoms, centroid: centroid, maxPoses: count) {
                // In site mode the only search restraint is the centroid prior.
                // Keep its cost out of the live Vina affinity as well as the final one.
                if rankBySite {
                    best.energy -= best.constraintPenalty
                    best.constraintPenalty = 0
                }
                bestEnergy = min(bestEnergy, best.energy)
                if liveVisualizationEnabled, let onPoseUpdate {
                    let interactions = InteractionDetector.detect(
                        ligandAtoms: heavyAtoms, ligandPositions: best.transformedAtomPositions,
                        proteinAtoms: proteinAtoms, ligandBonds: heavyBonds, scoringMethod: scoringMethod
                    )
                    let shown = usesBestPoseReference
                        ? bestPoseReferenceShift(
                            best, ligandAtoms: gpuLigAtoms, pairList: pairList,
                            inputReferenceIntra: referenceIntraEnergy, numTorsions: numTorsions
                          )?.applied(to: best) ?? best
                        : best
                    onPoseUpdate(shown, interactions)
                }
            }
            onGenerationComplete?(generation, bestEnergy)
        }

        // Validate all critical buffers before entering the GA loop
        guard let popBuf = populationBuffer,
              let offBuf = offspringBuffer,
              let bestBuf = bestPopulationBuffer,
              let ligBuf = ligandAtomBuffer,
              let gpBuf = gridParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let emBuf = intraPairsBuffer,
              let gaBuf = gaParamsBuffer
        else {
            ActivityLog.shared.error("[Engine] Critical buffer nil — cannot start GA. pop=\(populationBuffer != nil) grid=\(gridParamsBuffer != nil) ligand=\(ligandAtomBuffer != nil) torsion=\(torsionEdgeBuffer != nil) moving=\(movingIndicesBuffer != nil) exclusion=\(intraPairsBuffer != nil) ga=\(gaParamsBuffer != nil)", category: .dock)
            isRunning = false
            return []
        }
        let useExplicitOutput = usesBestPoseReference && config.explicitRerankTopClusters > 0 && proteinAtomBuffer != nil
        var outputScoringFailed = false
        func finishVinaScores(_ buffer: MTLBuffer, params: MTLBuffer, count: Int) {
            if useExplicitOutput {
                // On cancellation the saved walkers remain reportable. Finish scoring those
                // poses on the same scale as populations from earlier runs.
                if !scorePopulationExplicit(buffer: buffer, gridParamsBuffer: gpBuf, gaParamsBuffer: params,
                                            populationSize: count, finishAfterStop: true) {
                    outputScoringFailed = true
                }
            } else {
                decomposeVinaEnergy(buffer: buffer, gaParamsBuffer: params, populationSize: count)
            }
        }
        guard let affinityBuf = vinaAffinityGridBuffer, let typeIdxBuf = vinaTypeIndexBuffer else {
            ActivityLog.shared.error("[Engine] Missing Vina affinity grids or type indices.", category: .dock)
            isRunning = false
            return []
        }

        // =====================================================================
        // MARK: Parallel Tempering / Replica Exchange Monte Carlo
        // =====================================================================
        if resolvedSearchMethod == .parallelTempering,
           let perturbPipe = mcPerturbReplicaPipeline,
           let acceptPipe = metropolisAcceptReplicaPipeline,
           let swapPipe = replicaSwapPipeline {

            // At least one replica: popSize / K below would trap on K == 0.
            let K = max(1, min(config.replicaExchange.numReplicas, Int(MAX_REPLICAS)))
            let popPerReplica = max(popSize / K, 4)
            let totalPoses = K * popPerReplica
            let totalPoseSize = totalPoses * MemoryLayout<DockPose>.stride

            var repGAParams = gaParams
            repGAParams.populationSize = UInt32(totalPoses)
            repGAParams.replicaPopSize = UInt32(popPerReplica)
            repGAParams.runSeed = config.randomSeed == 0 ? UInt32.random(in: 0...UInt32.max) : config.randomSeed
            guard let replicaPopBuf = device.makeBuffer(length: totalPoseSize, options: .storageModeShared),
                  let replicaOffBuf = device.makeBuffer(length: totalPoseSize, options: .storageModeShared),
                  let replicaBestBuf = device.makeBuffer(length: totalPoseSize, options: .storageModeShared),
                  let initGABuf = device.makeBuffer(bytes: &repGAParams, length: MemoryLayout<GAParams>.stride, options: .storageModeShared)
            else {
                ActivityLog.shared.error("[Engine] REMC buffer allocation failed (\(totalPoses) poses)", category: .dock)
                isRunning = false
                return []
            }

            do {
                let ptr = replicaBestBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
                for i in 0..<totalPoses { ptr[i].energy = .infinity }
            }

            var repParams = ReplicaParams()
            repParams.numReplicas = UInt32(K)
            repParams.populationPerReplica = UInt32(popPerReplica)
            repParams.totalPoses = UInt32(totalPoses)
            let swapInterval = max(config.replicaExchange.swapInterval, 1)
            repParams.swapInterval = UInt32(swapInterval)
            let tMin = config.replicaExchange.minTemperature
            let tMax = config.replicaExchange.maxTemperature
            withUnsafeMutablePointer(to: &repParams.temperatures) { ptr in
                ptr.withMemoryRebound(to: Float.self, capacity: Int(MAX_REPLICAS)) { temps in
                    for k in 0..<K {
                        let frac = K > 1 ? Float(k) / Float(K - 1) : 0
                        temps[k] = tMin * pow(tMax / max(tMin, 0.01), frac)
                    }
                    for k in K..<Int(MAX_REPLICAS) {
                        temps[k] = tMax
                    }
                }
            }
            guard let repParamsBuf = device.makeBuffer(bytes: &repParams, length: MemoryLayout<ReplicaParams>.stride, options: .storageModeShared) else {
                ActivityLog.shared.error("[Engine] Could not allocate REMC temperature ladder", category: .dock)
                isRunning = false
                return []
            }

            let repTgSize = MTLSize(width: min(totalPoses, 256), height: 1, depth: 1)
            let repTgCount = MTLSize(width: (totalPoses + 255) / 256, height: 1, depth: 1)
            let pharmaBuffers = pharmacophoreBindings()

            // Only bias walkers when every accepted state uses the same
            // analytical objective. Keep the shared grid and the subsequent
            // explicit Vina / Drusina optimization and scoring free of this restraint.
            var searchGrid = gpBuf
            let fullBoxMaxDim = 2.0 * max(pocket.size.x, max(pocket.size.y, pocket.size.z))
            let isDrusinaTargetedSite = useDrusina && drusinaV3State.ready
                && drusinaV3State.params.numMetals == 0
                && fullBoxMaxDim <= 32.0
            if (rankBySite && useExplicitOutput || isDrusinaTargetedSite) && localSearchIsSIMD
                && localSearchFrequency == 1 && config.explorationLocalSearchFrequency == 1 {
                var params = gridParams
                params.siteBias = (rankBySite && useExplicitOutput) ? 0.05 : 0.04  // gentle targeted-site focus
                if let guided = device.makeBuffer(bytes: &params, length: MemoryLayout<GridParams>.stride,
                                                  options: .storageModeShared) {
                    searchGrid = guided
                    ActivityLog.shared.info("[Engine] REMC known-site centroid restraint on grid only", category: .dock)
                }
            }

            // Initialize population (stratified per replica via repGAParams.replicaPopSize),
            // apply Drusina cavity/metal-TZ smart seeding if active, run initial local optimization, and copy to best.
            if let initCmd = commandQueue.makeCommandBuffer() {
                if let enc = initCmd.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(initPopPipeline)
                    enc.setBuffer(replicaPopBuf, offset: 0, index: 0)
                    enc.setBuffer(gpBuf, offset: 0, index: 1)
                    enc.setBytes(&repGAParams, length: MemoryLayout<GAParams>.stride, index: 2)
                    enc.dispatchThreadgroups(repTgCount, threadsPerThreadgroup: repTgSize)
                    enc.endEncoding()
                }
                initCmd.commit()
                await initCmd.completed()
            }
            if useDrusina && drusinaV3State.ready {
                seedDrusinaCavityAndMetalPoses(
                    buffer: replicaPopBuf,
                    totalPoses: totalPoses,
                    popPerReplica: popPerReplica,
                    seed: repGAParams.runSeed,
                    gpuLigAtoms: gpuLigAtoms
                )
            }
            seedTriangleAndConstraintPoses(
                buffer: replicaPopBuf,
                totalPoses: totalPoses,
                stridePerBatch: popPerReplica,
                seed: repGAParams.runSeed,
                gpuLigAtoms: gpuLigAtoms,
                pocket: pocket
            )
            if let initCmd2 = commandQueue.makeCommandBuffer() {
                if let enc = initCmd2.makeComputeCommandEncoder() {
                    let initScoreBuffers: [(MTLBuffer, Int)] = [
                        (replicaPopBuf, 0), (ligBuf, 1), (affinityBuf, 2), (typeIdxBuf, 3),
                        (searchGrid, 4), (teBuf, 6), (miBuf, 7), (emBuf, 8)
                    ] + pharmaBuffers
                    enc.setComputePipelineState(activeLocalSearchPipeline)
                    for (b, s) in initScoreBuffers { enc.setBuffer(b, offset: 0, index: s) }
                    if localSearchIsSIMD {
                        for (b, s) in kinematicsBindings(includeMeta: true) { enc.setBuffer(b, offset: 0, index: s) }
                    }
                    enc.setBytes(&repGAParams, length: MemoryLayout<GAParams>.stride, index: 5)
                    if localSearchIsSIMD {
                        enc.dispatchThreadgroups(MTLSize(width: totalPoses, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        if useDrusina && !drusinaV3State.ready {
                            encodeDrusinaCorrection(encoder: enc, buffer: replicaPopBuf,
                                                    gaParams: &repGAParams, popSize: totalPoses)
                        }
                    } else {
                        enc.dispatchThreadgroups(repTgCount, threadsPerThreadgroup: repTgSize)
                        if useDrusina && !drusinaV3State.ready {
                            encodeDrusinaScore(encoder: enc, buffer: replicaPopBuf,
                                               affinityBuf: affinityBuf, typeIdxBuf: typeIdxBuf,
                                               gaParams: &repGAParams, tg: repTgCount, tgs: repTgSize)
                        } else {
                            enc.setComputePipelineState(scorePipeline)
                            for (b, s) in initScoreBuffers { enc.setBuffer(b, offset: 0, index: s) }
                            enc.setBytes(&repGAParams, length: MemoryLayout<GAParams>.stride, index: 5)
                            enc.dispatchThreadgroups(repTgCount, threadsPerThreadgroup: repTgSize)
                        }
                    }
                    enc.endEncoding()
                }
                if let blit = initCmd2.makeBlitCommandEncoder() {
                    blit.copy(from: replicaPopBuf, sourceOffset: 0, to: replicaBestBuf, destinationOffset: 0, size: totalPoseSize)
                    blit.endEncoding()
                }
                initCmd2.commit()
                await initCmd2.completed()
            }

            ActivityLog.shared.info(
                "[Engine] REMC: \(K) replicas × \(popPerReplica) poses = \(totalPoses) total, T=[\(String(format: "%.2f", tMin))–\(String(format: "%.2f", tMax))]",
                category: .dock
            )

            let stepsPerReplica = config.replicaExchange.stepsPerReplica
            var lastCmdBuf: (any MTLCommandBuffer)?
            let explorationCutoff = Int(Float(stepsPerReplica) * config.explorationPhaseRatio)

            // Multi-basin archive: snapshot diverse top basins periodically so grid decoys
            // cannot overwrite distinct native-like minima over long REMC trajectories.
            let isDrusinaV3 = useDrusina && drusinaV3State.ready
            var remcArchive: [DockPose] = []
            let archiveInterval = isDrusinaV3 ? 100 : 175
            let maxArchiveSize = isDrusinaV3 ? 512 : 256
            func snapshotRemcArchive() {
                let ptr = replicaBestBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
                let popPtr = replicaPopBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
                var bestE: Float = .infinity
                for i in 0..<totalPoses {
                    let e = ptr[i].energy
                    if e.isFinite && e < bestE { bestE = e }
                }
                guard bestE.isFinite else { return }
                let cutoff = bestE + (isDrusinaV3 ? 5.5 : 4.0)
                var candidates: [DockPose] = []
                for i in 0..<totalPoses where ptr[i].energy.isFinite && ptr[i].energy <= cutoff {
                    candidates.append(ptr[i])
                }
                if isDrusinaV3 {
                    let coldLimit = min(totalPoses, popPerReplica * min(K, 4))
                    for i in 0..<coldLimit where popPtr[i].energy.isFinite && popPtr[i].energy <= cutoff {
                        candidates.append(popPtr[i])
                    }
                }
                candidates.sort { $0.energy < $1.energy }
                let maxPerSnap = isDrusinaV3 ? 28 : 16
                var added = 0
                for p in candidates where added < maxPerSnap {
                    let duplicate = remcArchive.contains { existing in
                        simd_distance_squared(existing.translation, p.translation) < 1.5625 // 1.25 Å
                            && abs(existing.energy - p.energy) < 0.25
                    }
                    if !duplicate {
                        remcArchive.append(p)
                        added += 1
                    }
                }
                if remcArchive.count > maxArchiveSize {
                    remcArchive.sort { $0.energy < $1.energy }
                    remcArchive.removeSubrange(maxArchiveSize...)
                }
            }

            var didMidpointDrusinaSnap = false
            func snapshotMidpointFullDrusina() {
                guard isDrusinaV3, !didMidpointDrusinaSnap,
                      let tmpBuf = device.makeBuffer(length: totalPoseSize, options: .storageModeShared) else { return }
                didMidpointDrusinaSnap = true
                tmpBuf.contents().copyMemory(from: replicaBestBuf.contents(), byteCount: totalPoseSize)
                guard scorePopulationDrusinaV3(
                    buffer: tmpBuf, gridParamsBuffer: gpBuf, gaParamsBuffer: initGABuf,
                    populationSize: totalPoses, finishAfterStop: true
                ) else { return }
                let scoredPtr = tmpBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
                let origPtr = replicaBestBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
                let popPtr = replicaPopBuf.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
                var indexed: [(idx: Int, e: Float)] = []
                indexed.reserveCapacity(totalPoses)
                for i in 0..<totalPoses where scoredPtr[i].energy.isFinite {
                    indexed.append((i, scoredPtr[i].energy))
                }
                indexed.sort { $0.e < $1.e }
                var added = 0
                var topDistinct: [DockPose] = []
                for item in indexed where added < 24 {
                    let p = origPtr[item.idx]
                    let duplicate = remcArchive.contains { existing in
                        simd_distance_squared(existing.translation, p.translation) < 1.5625
                            && abs(existing.energy - p.energy) < 0.25
                    }
                    if !duplicate {
                        remcArchive.append(p)
                        added += 1
                    }
                    if topDistinct.count < 4 && !topDistinct.contains(where: { simd_distance_squared($0.translation, p.translation) < 2.25 }) {
                        topDistinct.append(p)
                    }
                }
                // Steer the second half of REMC: inject top 4 distinct full-Drusina basins into the worst
                // slots of the coldest 2 replicas so exploitation refines true full-Drusina minima.
                let coldCount = min(totalPoses, popPerReplica * min(K, 2))
                if !topDistinct.isEmpty && coldCount >= 4 {
                    var coldOrder = (0..<coldCount).map { ($0, popPtr[$0].energy) }
                    coldOrder.sort { $0.1 > $1.1 } // worst first
                    for (slotIdx, basin) in topDistinct.enumerated() where slotIdx < coldOrder.count {
                        popPtr[coldOrder[slotIdx].0] = basin
                    }
                }
            }
            // Generation-only progress callbacks fire asynchronously on command completion with zero GPU stall.
            let fusedEpochPipe: MTLComputePipelineState? = (localSearchIsSIMD
                && localSearchFrequency == 1
                && config.explorationLocalSearchFrequency == 1
                && !(useDrusina && !drusinaV3State.ready)
                && flexEngine?.isEnabled != true)
                ? activeREMCEpochPipeline
                : nil

            var step = 0
            while step < stepsPerReplica {
                guard isRunning else { break }

                let needsLivePose = liveVisualizationEnabled && onPoseUpdate != nil
                let maxBatchSteps = needsLivePose ? 64 : archiveInterval
                var chunkEnd = step
                var needsArchive = false
                var needsUpdate = false
                while chunkEnd < stepsPerReplica && (chunkEnd - step) < maxBatchSteps {
                    let s = chunkEnd
                    let isArchive = s > 0 && s % archiveInterval == 0 && s < stepsPerReplica - 1
                    let isUpdate = needsLivePose && (s % liveUpdateFrequency == 0 || s == stepsPerReplica - 1)
                    if isArchive || isUpdate {
                        needsArchive = isArchive
                        needsUpdate = isUpdate
                        chunkEnd += 1
                        break
                    }
                    chunkEnd += 1
                }

                guard let command = commandQueue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                    if let lastCmdBuf { await lastCmdBuf.completed() }
                    ActivityLog.shared.error("[Engine] Could not encode REMC generation", category: .dock)
                    isRunning = false
                    return []
                }
                func encode(_ pipeline: MTLComputePipelineState, _ buffers: [(MTLBuffer, Int)],
                            paramsAt index: Int, threads: Int, groupWidth: Int) {
                    encoder.setComputePipelineState(pipeline)
                    for (buffer, slot) in buffers { encoder.setBuffer(buffer, offset: 0, index: slot) }
                    encoder.setBytes(&repGAParams, length: MemoryLayout<GAParams>.stride, index: index)
                    encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: groupWidth, height: 1, depth: 1))
                }
                func updateStepSchedule(_ s: Int) {
                    if s < explorationCutoff {
                        repGAParams.translationStep = config.explorationTranslationStep
                        repGAParams.rotationStep = config.explorationRotationStep
                        repGAParams.mutationRate = config.explorationMutationRate
                        repGAParams.localSearchSteps = UInt32(max(config.localSearchSteps / 2, 5))
                    } else {
                        let exploitSteps = stepsPerReplica - explorationCutoff
                        let progress = Float(s - explorationCutoff) / Float(max(exploitSteps, 1))
                        let decay = 1.0 - progress
                        repGAParams.translationStep = config.translationStep + decay * (config.explorationTranslationStep - config.translationStep) * 0.3
                        repGAParams.rotationStep = config.rotationStep + decay * (config.explorationRotationStep - config.rotationStep) * 0.3
                        repGAParams.mutationRate = config.mutationRate + decay * (config.explorationMutationRate - config.mutationRate) * 0.5
                        repGAParams.localSearchSteps = UInt32(max(config.localSearchSteps, 1))
                    }
                }

                if let epochPipe = fusedEpochPipe {
                    let epochBuffers: [(MTLBuffer, Int)] = [
                        (replicaPopBuf, 0), (replicaBestBuf, 1), (ligBuf, 2), (affinityBuf, 3),
                        (typeIdxBuf, 4), (searchGrid, 5), (repParamsBuf, 7)
                    ] + kinematicsBindings(includeMeta: false) + pharmaBuffers
                    var s = step
                    while s < chunkEnd {
                        let phaseLimit = s < explorationCutoff ? min(chunkEnd, explorationCutoff) : chunkEnd
                        let stepsToSwap = K > 1 ? (swapInterval - (s % swapInterval)) : (phaseLimit - s)
                        let epochSteps = max(1, min(phaseLimit - s, stepsToSwap))

                        currentGeneration = s + epochSteps - 1
                        repGAParams.generation = UInt32(s)
                        updateStepSchedule(s)

                        var epMeta = kinematicsMeta
                        epMeta.epochSteps = UInt32(epochSteps)
                        encoder.setComputePipelineState(epochPipe)
                        for (buffer, slot) in epochBuffers { encoder.setBuffer(buffer, offset: 0, index: slot) }
                        encoder.setBytes(&repGAParams, length: MemoryLayout<GAParams>.stride, index: 6)
                        encoder.setBytes(&epMeta, length: MemoryLayout<KinematicsMeta>.stride, index: 17)
                        encoder.dispatchThreadgroups(MTLSize(width: totalPoses, height: 1, depth: 1),
                                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                        s += epochSteps
                        if K > 1 && s.isMultiple(of: swapInterval) {
                            repGAParams.generation = UInt32(s - 1)
                            encode(swapPipe, [(replicaPopBuf, 0), (replicaBestBuf, 1), (repParamsBuf, 2)],
                                   paramsAt: 3, threads: (K / 2) * popPerReplica, groupWidth: repTgSize.width)
                        }
                    }
                } else {
                    let kinBuffers = localSearchIsSIMD ? kinematicsBindings(includeMeta: true) : []
                    for s in step..<chunkEnd {
                        currentGeneration = s
                        repGAParams.generation = UInt32(s)
                        updateStepSchedule(s)

                        let effectiveLSFreq = s < explorationCutoff
                            ? max(config.explorationLocalSearchFrequency, 1)
                            : localSearchFrequency

                        encode(perturbPipe, [(replicaOffBuf, 0), (replicaPopBuf, 1), (gpBuf, 3), (repParamsBuf, 4)],
                               paramsAt: 2, threads: totalPoses, groupWidth: repTgSize.width)

                        let doLocalSearch = s % effectiveLSFreq == 0
                        let scoreBuffers = [(replicaOffBuf, 0), (ligBuf, 1), (affinityBuf, 2), (typeIdxBuf, 3),
                                            (searchGrid, 4), (teBuf, 6), (miBuf, 7), (emBuf, 8)] + pharmaBuffers
                        if doLocalSearch {
                            let lanes = localSearchIsSIMD ? 32 : 1
                            encode(activeLocalSearchPipeline, scoreBuffers + kinBuffers, paramsAt: 5,
                                   threads: totalPoses * lanes, groupWidth: localSearchIsSIMD ? lanes : repTgSize.width)
                            if localSearchIsSIMD && useDrusina && !drusinaV3State.ready {
                                encodeDrusinaCorrection(encoder: encoder, buffer: replicaOffBuf,
                                                        gaParams: &repGAParams, popSize: totalPoses)
                            }
                        }
                        if !(doLocalSearch && localSearchIsSIMD) {
                            if useDrusina && !drusinaV3State.ready {
                                encodeDrusinaScore(encoder: encoder, buffer: replicaOffBuf,
                                                   affinityBuf: affinityBuf, typeIdxBuf: typeIdxBuf,
                                                   gaParams: &repGAParams, tg: repTgCount, tgs: repTgSize)
                            } else {
                                encode(scorePipeline, scoreBuffers, paramsAt: 5, threads: totalPoses, groupWidth: repTgSize.width)
                            }
                        }
                        encode(acceptPipe, [(replicaPopBuf, 0), (replicaOffBuf, 1), (replicaBestBuf, 2), (repParamsBuf, 4)],
                               paramsAt: 3, threads: totalPoses, groupWidth: repTgSize.width)
                        if K > 1 && (s + 1).isMultiple(of: swapInterval) {
                            encode(swapPipe, [(replicaPopBuf, 0), (replicaBestBuf, 1), (repParamsBuf, 2)],
                                   paramsAt: 3, threads: (K / 2) * popPerReplica, groupWidth: repTgSize.width)
                        }
                    }
                }
                encoder.endEncoding()
                if !needsLivePose, let genCallback = onGenerationComplete {
                    let reportedGen = chunkEnd - 1
                    let currentBest = bestEnergy
                    command.addCompletedHandler { _ in
                        genCallback(reportedGen, currentBest)
                    }
                }
                command.commit()
                lastCmdBuf = command

                if needsArchive || needsUpdate {
                    if let buf = lastCmdBuf {
                        await buf.completed()
                        lastCmdBuf = nil
                    }
                    if needsArchive {
                        snapshotRemcArchive()
                        if isDrusinaV3 && !didMidpointDrusinaSnap && chunkEnd >= stepsPerReplica / 2 {
                            snapshotMidpointFullDrusina()
                        }
                    }
                    if needsUpdate {
                        emitLiveUpdate(generation: chunkEnd - 1, buffer: replicaBestBuf, count: totalPoses)
                    }
                }
                step = chunkEnd
                await Task.yield()
            }

            if let buf = lastCmdBuf {
                await buf.completed()
            }

            // Merge multi-basin archive with replicaBestBuf so every archived basin is scored
            // on the exact same final energy scale before clustering.
            let finalRepCount: Int
            let finalRepBuf: MTLBuffer
            let finalRepGABuf: MTLBuffer
            if !remcArchive.isEmpty,
               let mergedBuf = device.makeBuffer(length: (totalPoses + remcArchive.count) * MemoryLayout<DockPose>.stride, options: .storageModeShared) {
                let mergedCount = totalPoses + remcArchive.count
                mergedBuf.contents().copyMemory(from: replicaBestBuf.contents(), byteCount: totalPoseSize)
                remcArchive.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        mergedBuf.contents().advanced(by: totalPoseSize).copyMemory(from: base, byteCount: raw.count)
                    }
                }
                var mergedGA = repGAParams
                mergedGA.populationSize = UInt32(mergedCount)
                finalRepCount = mergedCount
                finalRepBuf = mergedBuf
                guard let mergedParams = device.makeBuffer(bytes: &mergedGA, length: MemoryLayout<GAParams>.stride,
                                                           options: .storageModeShared) else {
                    ActivityLog.shared.error("[Engine] Cannot allocate archived population parameters", category: .dock)
                    isRunning = false
                    return []
                }
                finalRepGABuf = mergedParams
            } else {
                finalRepCount = totalPoses
                finalRepBuf = replicaBestBuf
                finalRepGABuf = initGABuf
            }

            let finalRepTgSize = MTLSize(width: min(finalRepCount, 256), height: 1, depth: 1)
            let finalRepTgCount = MTLSize(width: (finalRepCount + 255) / 256, height: 1, depth: 1)
            if usePIGNet2Rescore {
                guard scorePIGNet2(buffer: finalRepBuf, gaParamsBuffer: finalRepGABuf) else {
                    isRunning = false
                    return []
                }
            } else if useDrusina {
                if drusinaV3State.ready {
                    scorePopulationDrusinaV3(
                        buffer: finalRepBuf, gridParamsBuffer: gpBuf, gaParamsBuffer: finalRepGABuf,
                        populationSize: finalRepCount, finishAfterStop: true
                    )
                } else if proteinAtomBuffer != nil && scorePopulationExplicit(
                    buffer: finalRepBuf, gridParamsBuffer: gpBuf, gaParamsBuffer: finalRepGABuf,
                    populationSize: finalRepCount, finishAfterStop: true
                ) {
                    applyDrusinaCorrectionSync(buffer: finalRepBuf, gaParamsBuffer: finalRepGABuf,
                                               tg: finalRepTgCount, tgs: finalRepTgSize)
                }
            } else {
                finishVinaScores(finalRepBuf, params: finalRepGABuf, count: finalRepCount)
            }

            aggregatedResults = extractAllResults(
                from: finalRepBuf,
                ligandAtoms: heavyAtoms,
                centroid: centroid,
                maxPoses: finalRepCount
            )

            ActivityLog.shared.info("[Engine] REMC completed: \(aggregatedResults.count) poses extracted from \(K) replicas (+\(remcArchive.count) archived basins)", category: .dock)

        } else if resolvedSearchMethod == .fragmentBased {
        // =====================================================================
        // MARK: Fragment-Based Incremental Construction
        // =====================================================================
        guard let fragEng = fragmentEngine, let snap = gridSnapshot() else {
            ActivityLog.shared.error("[Engine] Fragment docking requires available pipelines and grid maps", category: .dock)
            isRunning = false
            return []
        }

        // Preserve the heavy atom indices used by the GPU and torsion tree,
        // including when the input file contains no SMILES or a canonical one.
        let molBlock = SDFWriter.molBlock(name: ligand.name, atoms: ligand.atoms,
                                          bonds: ligand.bonds, includeTerminator: false)
        let fragmentPoses = await fragEng.runFragmentDocking(
            ligandMolBlock: molBlock,
            gpuLigAtoms: gpuLigAtoms,
            gridSnapshot: snap,
            config: config.fragment,
            torsionEdges: Array(torsionEdges.prefix(numTorsions)),
            intraPairs: pairList,
            seed: config.randomSeed == 0 ? UInt32.random(in: 0...UInt32.max) : config.randomSeed
        )

        if fragmentPoses.isEmpty {
            ActivityLog.shared.error("[Engine] Fragment-based docking produced no valid poses", category: .dock)
            isRunning = false
            return []
        }

        // Copy fragment-reconstructed poses into the population buffer (truncate or pad).
        // Extraction and refinement must apply the same torsion count.
        let fragCount = min(fragmentPoses.count, popSize)
        let popPtr = popBuf.contents().bindMemory(to: DockPose.self, capacity: popSize)
        for i in 0..<popSize {
            popPtr[i] = fragmentPoses[i < fragCount ? i : 0]
            popPtr[i].numTorsions = Int32(gaParams.numTorsions)
        }

        ActivityLog.shared.info(
            "[Engine] Fragment search produced \(fragmentPoses.count) poses; refining \(fragCount) with Vina local search",
            category: .dock
        )

        // Local-search refinement + final scoring (matches the post-search refinement of REMC/GA).
        gaParams.localSearchSteps = UInt32(max(config.localSearchSteps, 20))
        gaParamsBuffer?.contents().copyMemory(from: &gaParams, byteCount: MemoryLayout<GAParams>.stride)
        localOptimize(buffer: popBuf, tg: tgCount, tgs: tgSize)
        if useDrusina && drusinaV3State.ready {
            scorePopulationDrusinaV3(buffer: popBuf, gridParamsBuffer: gpBuf, gaParamsBuffer: gaBuf, populationSize: popSize)
        } else if useDrusina {
            scoreDrusina(buffer: popBuf, gaParamsBuffer: gaBuf, tg: tgCount, tgs: tgSize)
        } else {
            scorePopulation(buffer: popBuf, tg: tgCount, tgs: tgSize)
        }
        copyPoseBuffer(from: popBuf, to: bestBuf, poseCount: popSize)

        if usePIGNet2Rescore {
            guard scorePIGNet2(buffer: bestBuf, gaParamsBuffer: gaBuf) else {
                isRunning = false
                return []
            }
        } else if !useDrusina {
            finishVinaScores(bestBuf, params: gaBuf, count: popSize)
        }

        aggregatedResults = extractAllResults(
            from: bestBuf,
            ligandAtoms: heavyAtoms,
            centroid: centroid,
            maxPoses: popSize
        )
        ActivityLog.shared.info("[Engine] Fragment-based docking complete: \(aggregatedResults.count) poses extracted", category: .dock)

        } else {
        // =====================================================================
        // MARK: Standard GA / ILS Search
        // =====================================================================

        let pharmaBuffersGA = pharmacophoreBindings()
        runLoop: for runIndex in stride(from: 0, to: totalRuns, by: runsPerBatch) {
            guard isRunning else { break }

            // Proposal and acceptance use a row per run. Scoring and refinement are
            // independent per pose, so they see a single flat buffer including the tail batch.
            let runCount = min(runsPerBatch, totalRuns - runIndex)
            let batchCount = popSize * runCount
            let runGroups = MTLSize(width: tgCount.width, height: runCount, depth: 1)
            let scoreGroups = MTLSize(width: (batchCount + tgSize.width - 1) / tgSize.width, height: 1, depth: 1)
            var runParams = (runIndex..<(runIndex + runCount)).map { index in
                var params = gaParams
                params.populationSize = UInt32(popSize)
                params.runSeed = UInt32(index) &* 1000003
                    &+ (config.randomSeed == 0 ? UInt32.random(in: 0..<1_000_000) : config.randomSeed)
                return params
            }
            let runBytes = runCount * MemoryLayout<GAParams>.stride
            gaParams.populationSize = UInt32(batchCount)
            gaParams.runSeed = runParams[0].runSeed
            gaParamsBuffer?.contents().copyMemory(from: &gaParams, byteCount: MemoryLayout<GAParams>.stride)

            // Consolidate init + initial local search + initial score + GPU blit copy to bestBuf into 1 command buffer.
            if let initCmd = commandQueue.makeCommandBuffer() {
                if let enc = initCmd.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(initPopPipeline)
                    enc.setBuffer(popBuf, offset: 0, index: 0)
                    enc.setBuffer(gpBuf, offset: 0, index: 1)
                    enc.setBytes(&runParams, length: runBytes, index: 2)
                    enc.dispatchThreadgroups(runGroups, threadsPerThreadgroup: tgSize)
                    enc.endEncoding()
                }
                initCmd.commit()
                await initCmd.completed()
            }
            seedTriangleAndConstraintPoses(
                buffer: popBuf,
                totalPoses: batchCount,
                stridePerBatch: popSize,
                seed: runParams[0].runSeed,
                gpuLigAtoms: gpuLigAtoms,
                pocket: pocket
            )
            if let initCmd = commandQueue.makeCommandBuffer() {
                if let enc = initCmd.makeComputeCommandEncoder() {
                    let initVinaBuffers: [(MTLBuffer, Int)] = [
                        (popBuf, 0), (ligBuf, 1), (affinityBuf, 2), (typeIdxBuf, 3),
                        (gpBuf, 4), (teBuf, 6), (miBuf, 7), (emBuf, 8)
                    ] + pharmaBuffersGA
                    enc.setComputePipelineState(activeLocalSearchPipeline)
                    for (b, s) in initVinaBuffers { enc.setBuffer(b, offset: 0, index: s) }
                    if localSearchIsSIMD {
                        for (b, s) in kinematicsBindings(includeMeta: true) { enc.setBuffer(b, offset: 0, index: s) }
                    }
                    enc.setBytes(&gaParams, length: MemoryLayout<GAParams>.stride, index: 5)
                    if localSearchIsSIMD {
                        enc.dispatchThreadgroups(MTLSize(width: batchCount, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        if useDrusina && !drusinaV3State.ready {
                            encodeDrusinaCorrection(encoder: enc, buffer: popBuf, gaParams: &gaParams, popSize: batchCount)
                        }
                    } else {
                        enc.dispatchThreadgroups(scoreGroups, threadsPerThreadgroup: tgSize)
                        if useDrusina && !drusinaV3State.ready {
                            encodeDrusinaScore(encoder: enc, buffer: popBuf, affinityBuf: affinityBuf, typeIdxBuf: typeIdxBuf,
                                               gaParams: &gaParams, tg: scoreGroups, tgs: tgSize)
                        } else {
                            enc.setComputePipelineState(scorePipeline)
                            for (b, s) in initVinaBuffers { enc.setBuffer(b, offset: 0, index: s) }
                            enc.setBytes(&gaParams, length: MemoryLayout<GAParams>.stride, index: 5)
                            enc.dispatchThreadgroups(scoreGroups, threadsPerThreadgroup: tgSize)
                        }
                    }
                    if let fe = flexEngine, fe.isEnabled {
                        fe.encodeFlexScoring(
                            encoder: enc, populationBuffer: popBuf, ligandAtomBuffer: ligBuf,
                            gaParams: &gaParams, torsionEdgeBuffer: teBuf, movingIndicesBuffer: miBuf,
                            affinityGridBuffer: affinityBuf, typeIndexBuffer: typeIdxBuf, gridParamsBuffer: gpBuf,
                            populationSize: batchCount
                        )
                    }
                    enc.endEncoding()
                }
                if let blit = initCmd.makeBlitCommandEncoder() {
                    blit.copy(from: popBuf, sourceOffset: 0, to: bestBuf, destinationOffset: 0, size: batchCount * MemoryLayout<DockPose>.stride)
                    blit.endEncoding()
                }
                initCmd.commit()
                await initCmd.completed()
            }

            let generationBase = runIndex * config.generationsPerRun

            let explorationCutoff = Int(Float(config.generationsPerRun) * config.explorationPhaseRatio)

            var lastCmdBuf: (any MTLCommandBuffer)?

            var step = 0
            while step < config.generationsPerRun {
                guard isRunning else {
                    if let buf = lastCmdBuf {
                        await buf.completed()
                        lastCmdBuf = nil
                    }
                    finishVinaScores(bestBuf, params: gaBuf, count: batchCount)
                    aggregatedResults.append(contentsOf: extractAllResults(
                        from: bestBuf,
                        ligandAtoms: heavyAtoms,
                        centroid: centroid,
                        idOffset: aggregatedResults.count,
                        maxPoses: batchCount
                    ))
                    break runLoop
                }

                let needsLivePoseGA = liveVisualizationEnabled && onPoseUpdate != nil
                let maxBatchStepsGA = max((needsLivePoseGA ? 64 : 256) / runCount, 1)
                var chunkEnd = step
                var needsUpdate = false
                while chunkEnd < config.generationsPerRun && (chunkEnd - step) < maxBatchStepsGA {
                    let s = chunkEnd
                    let updateFreq = s < explorationCutoff
                        ? max(liveUpdateFrequency * 2 / 3, 1)
                        : liveUpdateFrequency
                    let isUpdate = needsLivePoseGA && (s % updateFreq == 0 || s == config.generationsPerRun - 1)
                    if isUpdate {
                        needsUpdate = true
                        chunkEnd += 1
                        break
                    }
                    chunkEnd += 1
                }

                // Batch multiple generations into ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder.
                guard let command = commandQueue.makeCommandBuffer(),
                      let encoder = command.makeComputeCommandEncoder() else {
                    if let buf = lastCmdBuf { await buf.completed() }
                    ActivityLog.shared.error("[Engine] Could not encode GA generation", category: .dock)
                    isRunning = false
                    return []
                }

                for s in step..<chunkEnd {
                    currentGeneration = generationBase + (s + 1) * runCount - 1
                    gaParams.generation = UInt32(generationBase + s)

                    if s < explorationCutoff {
                        gaParams.translationStep = config.explorationTranslationStep
                        gaParams.rotationStep = config.explorationRotationStep
                        gaParams.mutationRate = config.explorationMutationRate
                        gaParams.mcTemperature = config.mcTemperature
                        gaParams.localSearchSteps = UInt32(max(config.localSearchSteps / 2, 5))
                    } else {
                        let exploitSteps = config.generationsPerRun - explorationCutoff
                        let progress = Float(s - explorationCutoff) / Float(max(exploitSteps, 1))
                        let decay = 1.0 - progress
                        gaParams.translationStep = config.translationStep + decay * (config.explorationTranslationStep - config.translationStep) * 0.3
                        gaParams.rotationStep = config.rotationStep + decay * (config.explorationRotationStep - config.rotationStep) * 0.3
                        gaParams.mutationRate = config.mutationRate + decay * (config.explorationMutationRate - config.mutationRate) * 0.5
                        gaParams.mcTemperature = config.mcTemperature * (0.3 + 0.7 * decay)
                        gaParams.localSearchSteps = UInt32(max(config.localSearchSteps, 1))
                    }

                    let effectiveLSFreq = s < explorationCutoff
                        ? max(config.explorationLocalSearchFrequency, 1)
                        : localSearchFrequency

                    for row in runParams.indices {
                        let seed = runParams[row].runSeed
                        runParams[row] = gaParams
                        runParams[row].populationSize = UInt32(popSize)
                        runParams[row].runSeed = seed
                        runParams[row].generation += UInt32(row * config.generationsPerRun)
                    }

                    // 1. Proposal (gaEvolve or mcPerturb)
                    encoder.setComputePipelineState(proposalPipeline)
                    encoder.setBuffer(offBuf, offset: 0, index: 0)
                    encoder.setBuffer(popBuf, offset: 0, index: 1)
                    encoder.setBytes(&runParams, length: runBytes, index: 2)
                    encoder.setBuffer(gpBuf, offset: 0, index: 3)
                    encoder.dispatchThreadgroups(runGroups, threadsPerThreadgroup: tgSize)

                    let doLocalSearch = s % effectiveLSFreq == 0

                    // 2. Local search and scoring
                    let vinaOffBuffers: [(MTLBuffer, Int)] = [
                        (offBuf, 0), (ligBuf, 1), (affinityBuf, 2), (typeIdxBuf, 3),
                        (gpBuf, 4), (teBuf, 6), (miBuf, 7), (emBuf, 8)
                    ] + pharmaBuffersGA

                    if doLocalSearch && localSearchIsSIMD {
                        encoder.setComputePipelineState(activeLocalSearchPipeline)
                        for (b, slot) in vinaOffBuffers { encoder.setBuffer(b, offset: 0, index: slot) }
                        for (b, slot) in kinematicsBindings(includeMeta: true) { encoder.setBuffer(b, offset: 0, index: slot) }
                        encoder.setBytes(&gaParams, length: MemoryLayout<GAParams>.stride, index: 5)
                        encoder.dispatchThreadgroups(MTLSize(width: batchCount, height: 1, depth: 1),
                                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        if useDrusina && !drusinaV3State.ready {
                            encodeDrusinaCorrection(encoder: encoder, buffer: offBuf,
                                                    gaParams: &gaParams, popSize: batchCount)
                        }
                    } else {
                        if doLocalSearch {
                            encoder.setComputePipelineState(activeLocalSearchPipeline)
                            for (b, slot) in vinaOffBuffers { encoder.setBuffer(b, offset: 0, index: slot) }
                            encoder.setBytes(&gaParams, length: MemoryLayout<GAParams>.stride, index: 5)
                            encoder.dispatchThreadgroups(scoreGroups, threadsPerThreadgroup: tgSize)
                        }
                        if useDrusina && !drusinaV3State.ready {
                            encodeDrusinaScore(encoder: encoder, buffer: offBuf, affinityBuf: affinityBuf, typeIdxBuf: typeIdxBuf,
                                               gaParams: &gaParams, tg: scoreGroups, tgs: tgSize)
                        } else {
                            encoder.setComputePipelineState(scorePipeline)
                            for (b, slot) in vinaOffBuffers { encoder.setBuffer(b, offset: 0, index: slot) }
                            encoder.setBytes(&gaParams, length: MemoryLayout<GAParams>.stride, index: 5)
                            encoder.dispatchThreadgroups(scoreGroups, threadsPerThreadgroup: tgSize)
                        }
                    }

                    // 3. Optional flexible sidechains (encoded into the same compute encoder)
                    if let fe = flexEngine, fe.isEnabled {
                        fe.encodeChiEvolution(
                            encoder: encoder, offspringBuffer: offBuf, populationBuffer: popBuf,
                            gaParams: &gaParams, populationSize: batchCount
                        )
                        fe.encodeFlexScoring(
                            encoder: encoder, populationBuffer: offBuf, ligandAtomBuffer: ligBuf,
                            gaParams: &gaParams, torsionEdgeBuffer: teBuf, movingIndicesBuffer: miBuf,
                            affinityGridBuffer: affinityBuf, typeIndexBuffer: typeIdxBuf, gridParamsBuffer: gpBuf,
                            populationSize: batchCount
                        )
                        if s % effectiveLSFreq == 0 {
                            fe.encodeFlexLocalSearch(
                                encoder: encoder, populationBuffer: offBuf, ligandAtomBuffer: ligBuf,
                                gaParams: &gaParams, torsionEdgeBuffer: teBuf, movingIndicesBuffer: miBuf,
                                affinityGridBuffer: affinityBuf, typeIndexBuffer: typeIdxBuf, gridParamsBuffer: gpBuf,
                                intraPairsBuffer: emBuf, populationSize: batchCount
                            )
                        }
                    }

                    // 4. Acceptance (Metropolis / best tracking)
                    encoder.setComputePipelineState(metropolisAcceptPipeline)
                    encoder.setBuffer(popBuf, offset: 0, index: 0)
                    encoder.setBuffer(offBuf, offset: 0, index: 1)
                    encoder.setBuffer(bestBuf, offset: 0, index: 2)
                    encoder.setBytes(&runParams, length: runBytes, index: 3)
                    encoder.dispatchThreadgroups(runGroups, threadsPerThreadgroup: tgSize)
                }

                encoder.endEncoding()
                if !needsLivePoseGA, let genCallback = onGenerationComplete {
                    let reportedGen = generationBase + chunkEnd * runCount - 1
                    let currentBest = bestEnergy
                    command.addCompletedHandler { _ in
                        genCallback(reportedGen, currentBest)
                    }
                }
                command.commit()
                lastCmdBuf = command

                if needsUpdate {
                    if let buf = lastCmdBuf {
                        await buf.completed()
                        lastCmdBuf = nil
                    }
                    emitLiveUpdate(generation: generationBase + chunkEnd * runCount - 1, buffer: bestBuf, count: batchCount)
                }

                step = chunkEnd
                await Task.yield()
            }

            if let buf = lastCmdBuf {
                await buf.completed()
                lastCmdBuf = nil
            }

            if usePIGNet2Rescore {
                guard scorePIGNet2(buffer: bestBuf, gaParamsBuffer: gaBuf) else {
                    isRunning = false
                    return []
                }
            } else if useDrusina {
                if drusinaV3State.ready {
                    scorePopulationDrusinaV3(
                        buffer: bestBuf, gridParamsBuffer: gpBuf, gaParamsBuffer: gaBuf,
                        populationSize: batchCount, finishAfterStop: true
                    )
                } else if proteinAtomBuffer != nil && scorePopulationExplicit(
                    buffer: bestBuf, gridParamsBuffer: gpBuf, gaParamsBuffer: gaBuf,
                    populationSize: batchCount, finishAfterStop: true
                ) {
                    applyDrusinaCorrectionSync(buffer: bestBuf, gaParamsBuffer: gaBuf, tg: scoreGroups, tgs: tgSize)
                }
            } else {
                finishVinaScores(bestBuf, params: gaBuf, count: batchCount)
            }

            aggregatedResults.append(contentsOf: extractAllResults(
                from: bestPopulationBuffer,
                ligandAtoms: heavyAtoms,
                centroid: centroid,
                idOffset: aggregatedResults.count,
                maxPoses: batchCount
            ))
        }

        } // end else (standard GA/ILS path)

        // Vina-style output selection: only poses within the energy window of the best are
        // clustered (with symmetry-aware RMSD) and reported. Cluster representatives are then
        // explicitly refined and rescored/reranked below.
        if outputScoringFailed {
            isRunning = false
            return []
        }
        lastEvaluatedPoseCount = aggregatedResults.count
        let automorphisms = Self.heavyAtomAutomorphisms(atoms: heavyAtoms, bonds: heavyBonds)
        if requestedScoring == .vina && config.vinaRanking == .site && !rankBySite {
            ActivityLog.shared.warn("[Engine] Site ranking requires unconstrained rigid Vina poses with explicit rescoring. Keeping search order.", category: .dock)
        }
        let useDrusinaSite = useDrusina && drusinaV3State.ready
        let selection: PoseSelection = (rankBySite || useDrusinaSite) ? .siteCandidates : .standard
        let clustered = await clusterPoses(
            aggregatedResults, automorphisms: automorphisms,
            scoringMethod: scoringMethod, selection: selection
        )
        var reranked = await rerankClusterRepresentativesExplicit(
            clustered,
            scoringMethod: scoringMethod,
            ligandAtoms: heavyAtoms,
            centroid: centroid,
            explicitlyScoredPopulation: (useExplicitOutput || (useDrusina && drusinaV3State.ready)) ? aggregatedResults : nil,
            selection: selection, automorphisms: automorphisms
        )

        ActivityLog.shared.info(
            "[Engine] Output selection: \(reranked.count)/\(aggregatedResults.count) candidates kept " +
            "(within \(selection.window) kcal/mol of best, duplicates < \(selection.duplicateRMSD) Å dropped, ≤ \(selection.maxClusters) modes), " +
            "\(Set(reranked.map(\.clusterID)).count) clusters",
            category: .dock
        )

        if usesBestPoseReference {
            reranked = rereferencedToBestPoseIntra(
                reranked,
                ligandAtoms: gpuLigAtoms,
                pairList: pairList,
                inputReferenceIntra: referenceIntraEnergy,
                numTorsions: numTorsions
            )
        }

        if rankBySite && !deferSiteRanking {
            reranked = await finishSiteRanking(reranked, ligand: ligand, pocket: pocket,
                                               automorphisms: automorphisms, method: requestedScoring)
        } else if useDrusinaSite && !deferSiteRanking {
            reranked = await rankDrusinaClusters(
                reranked,
                pocket: pocket,
                automorphisms: automorphisms
            )
        }

        // D4 dispersion single-point for top reranked poses (no SCF required — CN + BJ-damped D4 only)
        if scoringMethod == .drusina, heavyAtoms.count >= 2 {
            if heavyAtoms.count >= 60 {
                XTBMetalAccelerator.prepare(atomCount: heavyAtoms.count)
            }
            let topN = min(reranked.count, 5)
            var posFlat = [Float](repeating: 0, count: heavyAtoms.count * 3)
            var atomicNums = [Int32](repeating: 0, count: heavyAtoms.count)
            for j in 0..<heavyAtoms.count {
                atomicNums[j] = Int32(heavyAtoms[j].element.rawValue)
            }
            for i in 0..<topN {
                let positions = reranked[i].transformedAtomPositions
                guard positions.count == heavyAtoms.count else { continue }
                for j in 0..<positions.count {
                    posFlat[j * 3]     = positions[j].x
                    posFlat[j * 3 + 1] = positions[j].y
                    posFlat[j * 3 + 2] = positions[j].z
                }
                let dispHartree = druse_xtb_compute_d4_dispersion(
                    &posFlat, &atomicNums, Int32(positions.count)
                )
                if dispHartree.isFinite {
                    reranked[i].gfn2DispersionEnergy = dispHartree * 627.509
                }
            }
        }

        lastDiagnostics = computeDiagnostics(
            results: reranked,
            ligandAtoms: heavyAtoms,
            heavyBonds: heavyBonds
        )

        isRunning = false
        onDockingComplete?(reranked)
        return reranked
    }

    func stopDocking() { isRunning = false }

    // MARK: - GPU Dispatch Helpers

    /// Bindings for buffers 15/16, which scorePoses, scorePosesExplicit and every localSearch*
    /// kernel read unconditionally. Without prepared constraints, an empty set (numConstraints = 0)
    /// is created so the kernels never read an unbound argument.
    func pharmacophoreBindings() -> [(MTLBuffer, Int)] {
        if pharmaConstraintBuffer == nil || pharmaParamsBuffer == nil {
            prepareConstraintBuffers([], atoms: [], residues: [])
        }
        guard let pcBuf = pharmaConstraintBuffer, let ppBuf = pharmaParamsBuffer else { return [] }
        return [(pcBuf, 15), (ppBuf, 16)]
    }

    /// Build rigid-segment forward-kinematics and pre-packed intramolecular pair buffers for
    /// the current ligand so SIMD local-search and fused REMC kernels avoid serial torsion
    /// barriers and per-pair XS lookup overhead.
    func prepareKinematicsBuffers(
        ligandAtoms: [DockLigandAtom],
        torsionEdges: [TorsionEdge],
        movingIndices: [Int32],
        numTorsions: Int,
        pairList: [UInt32]
    ) {
        let nA = ligandAtoms.count
        guard nA > 0, nA <= 128, (0...32).contains(numTorsions), numTorsions <= torsionEdges.count else {
            kinematicsReady = false
            kinematicsMeta = KinematicsMeta(maxDepth: 0, maxChildren: 0, numPackedPairs: 0, epochSteps: 1)
            return
        }

        let nSeg = numTorsions + 1
        var atomSeg = [UInt8](repeating: 0, count: nA)
        var segParent = [Int32](repeating: -1, count: nSeg)
        for t in 0..<numTorsions {
            let e = torsionEdges[t]
            let s = t + 1
            let a1 = Int(e.atom1)
            segParent[s] = (a1 >= 0 && a1 < nA) ? Int32(atomSeg[a1]) : 0
            let start = max(Int(e.movingStart), 0)
            let end = min(start + max(Int(e.movingCount), 0), movingIndices.count)
            for k in start..<end {
                let ai = Int(movingIndices[k])
                if ai >= 0 && ai < nA {
                    atomSeg[ai] = UInt8(s)
                }
            }
        }

        var segDepth = [UInt32](repeating: 0, count: nSeg)
        for _ in 0..<nSeg {
            var changed = false
            for s in 1..<nSeg {
                let p = Int(segParent[s])
                let d = (p >= 0 && p < nSeg) ? (segDepth[p] + 1) : 1
                if d != segDepth[s] {
                    segDepth[s] = d
                    changed = true
                }
            }
            if !changed { break }
        }

        var segAtomList: [UInt8] = []
        segAtomList.reserveCapacity(nA)
        var segAtomStart = [UInt16](repeating: 0, count: nSeg)
        var segAtomCount = [UInt16](repeating: 0, count: nSeg)
        for s in 0..<nSeg {
            segAtomStart[s] = UInt16(segAtomList.count)
            for a in 0..<nA where Int(atomSeg[a]) == s {
                segAtomList.append(UInt8(a))
            }
            segAtomCount[s] = UInt16(segAtomList.count) - segAtomStart[s]
        }

        var segChildList: [UInt8] = []
        segChildList.reserveCapacity(max(numTorsions, 1))
        var segChildStart = [UInt16](repeating: 0, count: nSeg)
        var segChildCount = [UInt16](repeating: 0, count: nSeg)
        for s in 0..<nSeg {
            segChildStart[s] = UInt16(segChildList.count)
            for c in 1..<nSeg where Int(segParent[c]) == s {
                segChildList.append(UInt8(c))
            }
            segChildCount[s] = UInt16(segChildList.count) - segChildStart[s]
        }
        if segChildList.isEmpty { segChildList.append(0) }

        var segs: [RigidSegment] = []
        segs.reserveCapacity(nSeg)
        for s in 0..<nSeg {
            var piv = SIMD4<Float>(0, 0, 0, 0)
            var ax = SIMD4<Float>(0, 0, 1, 0)
            var valid: UInt32 = 0
            if s > 0 {
                let e = torsionEdges[s - 1]
                let a1 = Int(e.atom1)
                let a2 = Int(e.atom2)
                if a1 >= 0 && a1 < nA && a2 >= 0 && a2 < nA {
                    let p1 = ligandAtoms[a1].position
                    let vec = ligandAtoms[a2].position - p1
                    let len2 = simd_length_squared(vec)
                    if len2 > 1e-12 {
                        piv = SIMD4<Float>(p1, 0)
                        ax = SIMD4<Float>(vec / sqrt(len2), 0)
                        valid = 1
                    }
                }
            }
            segs.append(RigidSegment(
                localPivot: piv,
                localAxis: ax,
                parentSeg: segParent[s],
                depth: segDepth[s],
                atomStart: segAtomStart[s],
                atomCount: segAtomCount[s],
                childStart: segChildStart[s],
                childCount: segChildCount[s],
                valid: valid,
                _pad0: 0
            ))
        }

        // Pack (i:7, j:7, isHydro:1, isHBond:1, radSum10:16) into 1 UInt32 per valid pair.
        // Skips unsupported XS types (whose Vina pair energy is identically zero).
        var packedPairs: [UInt32] = []
        packedPairs.reserveCapacity(pairList.count)
        for packed in pairList {
            let i = Int(packed & 0xFFFF)
            let j = Int(packed >> 16)
            guard i < nA, j < nA else { continue }
            let t1 = ligandAtoms[i].vinaType
            let t2 = ligandAtoms[j].vinaType
            guard t1 >= 0, t1 <= maxSupportedVinaType, t2 >= 0, t2 <= maxSupportedVinaType else { continue }
            let isHydro: UInt32 = (swiftXSIsHydrophobic(t1) && swiftXSIsHydrophobic(t2)) ? 1 : 0
            let isHBond: UInt32 = ((swiftXSIsDonor(t1) && swiftXSIsAcceptor(t2)) ||
                                   (swiftXSIsDonor(t2) && swiftXSIsAcceptor(t1))) ? 1 : 0
            let radSum10 = UInt32((swiftXSRadius(t1) + swiftXSRadius(t2)) * 10.0 + 0.5)
            packedPairs.append(UInt32(i) | (UInt32(j) << 7) | (isHydro << 14) | (isHBond << 15) | (radSum10 << 16))
        }
        let numPacked = UInt32(packedPairs.count)
        if packedPairs.isEmpty { packedPairs.append(0) }

        let maxDepth = segDepth.max() ?? 0
        let maxChildren = UInt32(segChildCount.max() ?? 0)
        var meta = KinematicsMeta(maxDepth: maxDepth, maxChildren: maxChildren, numPackedPairs: numPacked, epochSteps: 1)

        rigidSegmentBuffer = device.makeBuffer(bytes: &segs, length: segs.count * MemoryLayout<RigidSegment>.stride, options: .storageModeShared)
        atomSegBuffer = device.makeBuffer(bytes: &atomSeg, length: atomSeg.count, options: .storageModeShared)
        segAtomListBuffer = device.makeBuffer(bytes: &segAtomList, length: segAtomList.count, options: .storageModeShared)
        segChildListBuffer = device.makeBuffer(bytes: &segChildList, length: segChildList.count, options: .storageModeShared)
        packedIntraPairsBuffer = device.makeBuffer(bytes: &packedPairs, length: packedPairs.count * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        kinematicsMetaBuffer = device.makeBuffer(bytes: &meta, length: MemoryLayout<KinematicsMeta>.stride, options: .storageModeShared)

        if rigidSegmentBuffer != nil && atomSegBuffer != nil && segAtomListBuffer != nil &&
            segChildListBuffer != nil && packedIntraPairsBuffer != nil && kinematicsMetaBuffer != nil {
            kinematicsMeta = meta
            kinematicsReady = true
        } else {
            kinematicsMeta = KinematicsMeta(maxDepth: 0, maxChildren: 0, numPackedPairs: 0, epochSteps: 1)
            kinematicsReady = false
        }
    }

    func kinematicsBindings(includeMeta: Bool) -> [(MTLBuffer, Int)] {
        guard let segs = rigidSegmentBuffer,
              let aSeg = atomSegBuffer,
              let sAtoms = segAtomListBuffer,
              let sChildren = segChildListBuffer,
              let pPairs = packedIntraPairsBuffer else {
            return []
        }
        var bindings: [(MTLBuffer, Int)] = [
            (segs, 9), (aSeg, 10), (sAtoms, 11), (sChildren, 12), (pPairs, 13)
        ]
        if includeMeta, let metaBuf = kinematicsMetaBuffer {
            bindings.append((metaBuf, 17))
        }
        return bindings
    }

    func localOptimize(buffer: MTLBuffer, tg: MTLSize, tgs: MTLSize) {
        guard let ligBuf = ligandAtomBuffer,
              let affBuf = vinaAffinityGridBuffer,
              let typBuf = vinaTypeIndexBuffer,
              let gpBuf = gridParamsBuffer,
              let gaBuf = gaParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let ipBuf = intraPairsBuffer else {
            ActivityLog.shared.error("[Engine] localOptimize: missing required GPU buffers — aborting docking", category: .dock)
            isRunning = false
            return
        }
        var buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligBuf, 1),
            (affBuf, 2), (typBuf, 3),
            (gpBuf, 4), (gaBuf, 5),
            (teBuf, 6), (miBuf, 7),
            (ipBuf, 8)
        ]
        if localSearchIsSIMD {
            buffers.append(contentsOf: kinematicsBindings(includeMeta: true))
        }
        buffers.append(contentsOf: pharmacophoreBindings())
        // SIMD local search kernel expects 32 threads per threadgroup (one pose per threadgroup)
        let effectiveTg: MTLSize
        let effectiveTgs: MTLSize
        if localSearchIsSIMD {
            let popSize = Int(gaBuf.contents().assumingMemoryBound(to: GAParams.self).pointee.populationSize)
            effectiveTgs = MTLSize(width: 32, height: 1, depth: 1)
            effectiveTg = MTLSize(width: popSize, height: 1, depth: 1)
        } else {
            effectiveTg = tg
            effectiveTgs = tgs
        }
        dispatchCompute(pipeline: activeLocalSearchPipeline, buffers: buffers,
                        threadGroups: effectiveTg, threadGroupSize: effectiveTgs)
    }

    func scorePopulation(buffer: MTLBuffer, tg: MTLSize, tgs: MTLSize) {
        guard let ligBuf = ligandAtomBuffer,
              let affBuf = vinaAffinityGridBuffer,
              let typBuf = vinaTypeIndexBuffer,
              let gpBuf = gridParamsBuffer,
              let gaBuf = gaParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let ipBuf = intraPairsBuffer else {
            ActivityLog.shared.error("[Engine] scorePopulation: missing required GPU buffers — aborting docking", category: .dock)
            isRunning = false
            return
        }
        var buffers: [(MTLBuffer, Int)] = [
            (buffer, 0), (ligBuf, 1),
            (affBuf, 2), (typBuf, 3),
            (gpBuf, 4), (gaBuf, 5),
            (teBuf, 6), (miBuf, 7),
            (ipBuf, 8)
        ]
        if localSearchIsSIMD {
            buffers.append(contentsOf: kinematicsBindings(includeMeta: true))
        }
        buffers.append(contentsOf: pharmacophoreBindings())
        dispatchCompute(pipeline: scorePipeline, buffers: buffers,
                        threadGroups: tg, threadGroupSize: tgs)
    }

    /// Encode `scorePosesDrusina` onto an existing compute encoder (passing `gaParams` via `setBytes`).
    func encodeDrusinaScore(
        encoder enc: MTLComputeCommandEncoder,
        buffer: MTLBuffer,
        affinityBuf: MTLBuffer,
        typeIdxBuf: MTLBuffer,
        gaParams: inout GAParams,
        tg: MTLSize,
        tgs: MTLSize
    ) {
        guard let pipe = drusinaScorePipeline,
              let prBuf = proteinRingBuffer, let lrBuf = ligandRingBuffer,
              let pcBuf = proteinCationBuffer, let dpBuf = drusinaParamsBuffer,
              let paBuf = proteinAtomBuffer, let hiBuf = halogenInfoBuffer,
              let amBuf = proteinAmideBuffer, let chBuf = chalcogenInfoBuffer,
              let sbBuf = saltBridgeGroupBuffer,
              let elecBuf = electrostaticGridBuffer,
              let pchBuf = proteinChalcogenBuffer,
              let tsBuf = torsionStrainBuffer,
              let lhbBuf = ligandHBondInfoBuffer,
              let phbBuf = proteinHBondInfoBuffer,
              let ligBuf = ligandAtomBuffer,
              let gpBuf = gridParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let ipBuf = intraPairsBuffer else { return }

        enc.setComputePipelineState(pipe)
        enc.setBuffer(buffer, offset: 0, index: 0)
        enc.setBuffer(ligBuf, offset: 0, index: 1)
        enc.setBuffer(affinityBuf, offset: 0, index: 2)
        enc.setBuffer(typeIdxBuf, offset: 0, index: 3)
        enc.setBuffer(gpBuf, offset: 0, index: 4)
        enc.setBytes(&gaParams, length: MemoryLayout<GAParams>.stride, index: 5)
        enc.setBuffer(teBuf, offset: 0, index: 6)
        enc.setBuffer(miBuf, offset: 0, index: 7)
        enc.setBuffer(ipBuf, offset: 0, index: 8)
        enc.setBuffer(prBuf, offset: 0, index: 9)
        enc.setBuffer(lrBuf, offset: 0, index: 10)
        enc.setBuffer(pcBuf, offset: 0, index: 11)
        enc.setBuffer(dpBuf, offset: 0, index: 12)
        enc.setBuffer(paBuf, offset: 0, index: 13)
        enc.setBuffer(hiBuf, offset: 0, index: 14)
        enc.setBuffer(amBuf, offset: 0, index: 15)
        enc.setBuffer(chBuf, offset: 0, index: 16)
        enc.setBuffer(sbBuf, offset: 0, index: 17)
        enc.setBuffer(elecBuf, offset: 0, index: 18)
        enc.setBuffer(pchBuf, offset: 0, index: 19)
        enc.setBuffer(tsBuf, offset: 0, index: 20)
        enc.setBuffer(lhbBuf, offset: 0, index: 21)
        enc.setBuffer(phbBuf, offset: 0, index: 22)
        enc.dispatchThreadgroups(tg, threadsPerThreadgroup: tgs)
    }

    /// Encode `applyDrusinaCorrection` onto an existing compute encoder (e.g. right after SIMD local search).
    func encodeDrusinaCorrection(
        encoder enc: MTLComputeCommandEncoder,
        buffer: MTLBuffer,
        gaParams: inout GAParams,
        popSize: Int
    ) {
        guard let pipe = drusinaCorrectionPipeline,
              let prBuf = proteinRingBuffer, let lrBuf = ligandRingBuffer,
              let pcBuf = proteinCationBuffer, let dpBuf = drusinaParamsBuffer,
              let paBuf = pocketProteinAtomBuffer ?? proteinAtomBuffer,
              let hiBuf = halogenInfoBuffer,
              let amBuf = proteinAmideBuffer, let chBuf = chalcogenInfoBuffer,
              let sbBuf = saltBridgeGroupBuffer,
              let elecBuf = electrostaticGridBuffer,
              let pchBuf = proteinChalcogenBuffer,
              let tsBuf = torsionStrainBuffer,
              let lhbBuf = ligandHBondInfoBuffer,
              let phbBuf = proteinHBondInfoBuffer,
              let ligBuf = ligandAtomBuffer,
              let baseGP = gridParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer else { return }
        let gpBuf = (pocketProteinAtomBuffer != nil ? pocketGridParamsBuffer : nil) ?? baseGP
        let tgs = MTLSize(width: min(max(popSize, 1), 256), height: 1, depth: 1)
        let tg = MTLSize(width: (max(popSize, 1) + tgs.width - 1) / tgs.width, height: 1, depth: 1)

        enc.setComputePipelineState(pipe)
        enc.setBuffer(buffer, offset: 0, index: 0)
        enc.setBuffer(ligBuf, offset: 0, index: 1)
        enc.setBytes(&gaParams, length: MemoryLayout<GAParams>.stride, index: 2)
        enc.setBuffer(teBuf, offset: 0, index: 3)
        enc.setBuffer(miBuf, offset: 0, index: 4)
        enc.setBuffer(prBuf, offset: 0, index: 5)
        enc.setBuffer(lrBuf, offset: 0, index: 6)
        enc.setBuffer(pcBuf, offset: 0, index: 7)
        enc.setBuffer(dpBuf, offset: 0, index: 8)
        enc.setBuffer(paBuf, offset: 0, index: 9)
        enc.setBuffer(gpBuf, offset: 0, index: 10)
        enc.setBuffer(hiBuf, offset: 0, index: 11)
        enc.setBuffer(amBuf, offset: 0, index: 12)
        enc.setBuffer(chBuf, offset: 0, index: 13)
        enc.setBuffer(sbBuf, offset: 0, index: 14)
        enc.setBuffer(elecBuf, offset: 0, index: 15)
        enc.setBuffer(pchBuf, offset: 0, index: 16)
        enc.setBuffer(tsBuf, offset: 0, index: 17)
        enc.setBuffer(lhbBuf, offset: 0, index: 18)
        enc.setBuffer(phbBuf, offset: 0, index: 19)
        enc.dispatchThreadgroups(tg, threadsPerThreadgroup: tgs)
    }

    /// Synchronous standalone dispatch of `applyDrusinaCorrection` (e.g. after explicit Vina scoring).
    func applyDrusinaCorrectionSync(buffer: MTLBuffer, gaParamsBuffer: MTLBuffer, tg: MTLSize, tgs: MTLSize) {
        guard let pipe = drusinaCorrectionPipeline,
              let prBuf = proteinRingBuffer, let lrBuf = ligandRingBuffer,
              let pcBuf = proteinCationBuffer, let dpBuf = drusinaParamsBuffer,
              let paBuf = pocketProteinAtomBuffer ?? proteinAtomBuffer,
              let hiBuf = halogenInfoBuffer,
              let amBuf = proteinAmideBuffer, let chBuf = chalcogenInfoBuffer,
              let sbBuf = saltBridgeGroupBuffer,
              let elecBuf = electrostaticGridBuffer,
              let pchBuf = proteinChalcogenBuffer,
              let tsBuf = torsionStrainBuffer,
              let lhbBuf = ligandHBondInfoBuffer,
              let phbBuf = proteinHBondInfoBuffer,
              let ligBuf = ligandAtomBuffer,
              let baseGP = gridParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer else { return }
        let gpBuf = (pocketProteinAtomBuffer != nil ? pocketGridParamsBuffer : nil) ?? baseGP
        dispatchCompute(pipeline: pipe, buffers: [
            (buffer, 0), (ligBuf, 1), (gaParamsBuffer, 2),
            (teBuf, 3), (miBuf, 4),
            (prBuf, 5), (lrBuf, 6), (pcBuf, 7), (dpBuf, 8), (paBuf, 9),
            (gpBuf, 10), (hiBuf, 11), (amBuf, 12), (chBuf, 13), (sbBuf, 14),
            (elecBuf, 15), (pchBuf, 16), (tsBuf, 17), (lhbBuf, 18), (phbBuf, 19)
        ], threadGroups: tg, threadGroupSize: tgs, finishAfterStop: true)
    }

    func scoreDrusina(buffer: MTLBuffer, gaParamsBuffer: MTLBuffer, tg: MTLSize, tgs: MTLSize) {
        guard let pipe = drusinaScorePipeline,
              let prBuf = proteinRingBuffer, let lrBuf = ligandRingBuffer,
              let pcBuf = proteinCationBuffer, let dpBuf = drusinaParamsBuffer,
              let paBuf = proteinAtomBuffer, let hiBuf = halogenInfoBuffer,
              let amBuf = proteinAmideBuffer, let chBuf = chalcogenInfoBuffer,
              let sbBuf = saltBridgeGroupBuffer,
              let elecBuf = electrostaticGridBuffer,
              let pchBuf = proteinChalcogenBuffer,
              let tsBuf = torsionStrainBuffer,
              let lhbBuf = ligandHBondInfoBuffer,
              let phbBuf = proteinHBondInfoBuffer,
              let ligBuf = ligandAtomBuffer,
              let affBuf = vinaAffinityGridBuffer,
              let typBuf = vinaTypeIndexBuffer,
              let gpBuf = gridParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer,
              let ipBuf = intraPairsBuffer else {
            scorePopulation(buffer: buffer, tg: tg, tgs: tgs)
            return
        }
        dispatchCompute(pipeline: pipe, buffers: [
            (buffer, 0), (ligBuf, 1),
            (affBuf, 2), (typBuf, 3),
            (gpBuf, 4), (gaParamsBuffer, 5),
            (teBuf, 6), (miBuf, 7),
            (ipBuf, 8),
            (prBuf, 9), (lrBuf, 10), (pcBuf, 11), (dpBuf, 12), (paBuf, 13), (hiBuf, 14),
            (amBuf, 15), (chBuf, 16), (sbBuf, 17),
            (elecBuf, 18), (pchBuf, 19), (tsBuf, 20),
            (lhbBuf, 21), (phbBuf, 22)
        ], threadGroups: tg, threadGroupSize: tgs)
    }

    /// Score exactly the submitted population, including any archived basins or
    /// cluster variants added since setup. A failed batch invalidates the run.
    func scorePIGNet2(buffer: MTLBuffer, gaParamsBuffer: MTLBuffer) -> Bool {
        guard let encode = pignet2EncodePipeline,
              let project = pignet2ProjectPipeline,
              let update = pignet2UpdatePipeline,
              let score = pignet2ScorePipeline,
              let weights = pignet2Weights,
              let params = pignet2ParamsBuffer,
              let protein = pignet2ProtPosBuffer,
              let setup = pignet2SetupBuffer,
              let protAux = pignet2ProtAuxBuffer,
              let ligAux = pignet2LigAuxBuffer,
              let ligand = ligandAtomBuffer,
              let grid = gridParamsBuffer,
              let edges = torsionEdgeBuffer,
              let moving = movingIndicesBuffer,
              gaParamsBuffer.length >= MemoryLayout<GAParams>.stride else {
            ActivityLog.shared.error("[PIGNet2] Missing scoring resources", category: .dock)
            return false
        }
        let ga = gaParamsBuffer.contents().load(as: GAParams.self)
        let pig = params.contents().load(as: PIGNet2Params.self)
        let count = Int(ga.populationSize)
        let p = Int(pig.numProteinAtoms)
        let l = Int(pig.numLigandAtoms)
        let poseStride = MemoryLayout<DockPose>.stride
        let positionStride = l * 3 * MemoryLayout<Float>.stride
        guard count > 0, count <= buffer.length / poseStride,
              (1...Int(PIG_MAX_PROT)).contains(p), (1...Int(PIG_MAX_LIG)).contains(l),
              ga.numLigandAtoms == pig.numLigandAtoms,
              ligand.length >= l * MemoryLayout<DockLigandAtom>.stride,
              project.threadExecutionWidth == 32, update.threadExecutionWidth == 32,
              score.threadExecutionWidth == 32, score.maxTotalThreadsPerThreadgroup >= 32 else {
            ActivityLog.shared.error("[PIGNet2] Incompatible population or GPU layout", category: .dock)
            return false
        }

        // Two [P+L, 128] matrices per pose, reused across layers and batches.
        // Cap working storage at 48 MiB even for very large populations.
        let batchSize = min(count, 128)
        let scratchBytes = batchSize * 2 * (p + l) * Int(PIG_DIM) * MemoryLayout<Float>.stride
        if (pignet2ScoreScratchBuffer?.length ?? 0) < scratchBytes {
            pignet2ScoreScratchBuffer = device.makeBuffer(length: scratchBytes, options: .storageModePrivate)
        }
        let positionBytes = count * positionStride
        if (pignet2IntermediateBuffer?.length ?? 0) < positionBytes {
            pignet2IntermediateBuffer = device.makeBuffer(length: positionBytes, options: .storageModePrivate)
        }
        guard let scratch = pignet2ScoreScratchBuffer,
              let positions = pignet2IntermediateBuffer,
              let command = commandQueue.makeCommandBuffer(),
              let enc = command.makeComputeCommandEncoder() else {
            ActivityLog.shared.error("[PIGNet2] Cannot allocate scoring buffers or encoder", category: .dock)
            return false
        }

        enc.setComputePipelineState(encode)
        enc.setBuffer(buffer, offset: 0, index: 0)
        enc.setBuffer(ligand, offset: 0, index: 1)
        enc.setBuffer(gaParamsBuffer, offset: 0, index: 2)
        enc.setBuffer(edges, offset: 0, index: 3)
        enc.setBuffer(moving, offset: 0, index: 4)
        enc.setBuffer(params, offset: 0, index: 5)
        enc.setBuffer(positions, offset: 0, index: 6)
        enc.setBuffer(grid, offset: 0, index: 7)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(count, 256, encode.maxTotalThreadsPerThreadgroup),
                                                           height: 1, depth: 1))

        enc.setBuffer(protein, offset: 0, index: 1)
        enc.setBuffer(weights.weightBuffer, offset: 0, index: 2)
        enc.setBuffer(weights.entryBuffer, offset: 0, index: 3)
        enc.setBuffer(params, offset: 0, index: 4)
        enc.setBuffer(setup, offset: 0, index: 6)
        enc.setBuffer(protAux, offset: 0, index: 8)
        enc.setBuffer(ligAux, offset: 0, index: 9)
        enc.setBuffer(scratch, offset: 0, index: 10)

        let tiles = (p + l + 7) / 8
        let headTiles = (p + 7) / 8 + (l + 7) / 8
        let simd = MTLSize(width: 32, height: 1, depth: 1)
        let scoreGroups = min(l, 8, score.maxTotalThreadsPerThreadgroup / 32)
        let scoreThreads = MTLSize(width: scoreGroups * 32, height: 1, depth: 1)
        for start in stride(from: 0, to: count, by: batchSize) {
            let size = min(count - start, batchSize)
            enc.setBuffer(buffer, offset: start * poseStride, index: 0)
            enc.setBuffer(positions, offset: start * positionStride, index: 5)
            for layer in 0...UInt32(PIG_N_GNN) {
                var index = layer
                enc.setBytes(&index, length: MemoryLayout<UInt32>.stride, index: 7)
                // Layer zero uses the same precomputed embeddings for every pose.
                let head = layer == PIG_N_GNN
                let gridSize = MTLSize(width: head ? headTiles : tiles, height: layer == 0 ? 1 : size, depth: 1)
                enc.setComputePipelineState(project)
                enc.dispatchThreadgroups(gridSize, threadsPerThreadgroup: simd)
                if !head {
                    enc.setComputePipelineState(update)
                    enc.dispatchThreadgroups(MTLSize(width: tiles, height: size, depth: 1), threadsPerThreadgroup: simd)
                }
            }
            enc.setComputePipelineState(score)
            enc.dispatchThreadgroups(MTLSize(width: size, height: 1, depth: 1), threadsPerThreadgroup: scoreThreads)
        }
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            ActivityLog.shared.error("[PIGNet2] GPU error: \(command.error?.localizedDescription ?? "unknown")", category: .dock)
            return false
        }
        let poses = buffer.contents().bindMemory(to: DockPose.self, capacity: count)
        guard (0..<count).allSatisfy({ poses[$0].energy.isFinite }) else {
            ActivityLog.shared.error("[PIGNet2] Non-finite energy in scored population", category: .dock)
            return false
        }
        return true
    }

    @discardableResult
    func dispatchCompute(
        pipeline: MTLComputePipelineState,
        buffers: [(MTLBuffer, Int)],
        threadGroups: MTLSize, threadGroupSize: MTLSize,
        finishAfterStop: Bool = false
    ) -> Bool {
        guard isRunning || finishAfterStop else { return false }
        guard threadGroups.width > 0, threadGroups.height > 0, threadGroups.depth > 0,
              threadGroupSize.width > 0, threadGroupSize.height > 0, threadGroupSize.depth > 0
        else {
            ActivityLog.shared.warn("[Engine] Skipped dispatch: zero threadGroups=\(threadGroups.width)×\(threadGroups.height)×\(threadGroups.depth) or threadGroupSize=\(threadGroupSize.width)×\(threadGroupSize.height)×\(threadGroupSize.depth)", category: .dock)
            return false
        }
        guard let cmdBuf = commandQueue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else { return false }
        enc.setComputePipelineState(pipeline)
        for (buf, idx) in buffers { enc.setBuffer(buf, offset: 0, index: idx) }
        enc.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if cmdBuf.status == .error {
            let err = cmdBuf.error?.localizedDescription ?? "unknown"
            ActivityLog.shared.error("[Engine] GPU command buffer error: \(err)", category: .dock)
            isRunning = false
            return false
        }
        return true
    }

    func copyPoseBuffer(from source: MTLBuffer, to destination: MTLBuffer, poseCount: Int) {
        let byteCount = poseCount * MemoryLayout<DockPose>.stride
        destination.contents().copyMemory(from: source.contents(), byteCount: byteCount)
    }

    /// Compute per-term Drusina decomposition for poses in the given buffer.
    /// Returns one DrusinaDecomposition per pose, or nil if buffers are missing.
    /// Lazily prepares Drusina buffers if they were skipped during a non-Drusina run.
    /// Note: bypasses the isRunning guard since this is called after docking completes.
    func computeDrusinaDecomposition(poseBuffer: MTLBuffer, gaParamsBuffer: MTLBuffer, poseCount: Int) -> [DrusinaDecomposition]? {
        if !drusinaBuffersPrepared, var cache = lastDrusinaSetupCache {
            prepareDrusinaBuffers(
                ligandAtoms: cache.ligandAtoms,
                ligandBonds: cache.ligandBonds,
                gpuLigAtoms: &cache.gpuLigAtoms,
                centroid: cache.centroid,
                pocketCenter: cache.pocketCenter,
                pocketRadius: cache.pocketRadius
            )
            let byteCount = cache.gpuLigAtoms.count * MemoryLayout<DockLigandAtom>.stride
            if let ligBuf = ligandAtomBuffer, ligBuf.length >= byteCount {
                ligBuf.contents().copyMemory(from: &cache.gpuLigAtoms, byteCount: byteCount)
            }
            lastDrusinaSetupCache = cache
        }
        guard let pipe = drusinaDecompositionPipeline,
              let prBuf = proteinRingBuffer, let lrBuf = ligandRingBuffer,
              let pcBuf = proteinCationBuffer, let dpBuf = drusinaParamsBuffer,
              let paBuf = pocketProteinAtomBuffer ?? proteinAtomBuffer,
              let hiBuf = halogenInfoBuffer,
              let amBuf = proteinAmideBuffer, let chBuf = chalcogenInfoBuffer,
              let sbBuf = saltBridgeGroupBuffer,
              let elecBuf = electrostaticGridBuffer,
              let pchBuf = proteinChalcogenBuffer,
              let tsBuf = torsionStrainBuffer,
              let lhbBuf = ligandHBondInfoBuffer,
              let phbBuf = proteinHBondInfoBuffer,
              let ligBuf = ligandAtomBuffer,
              let baseGP = gridParamsBuffer,
              let teBuf = torsionEdgeBuffer,
              let miBuf = movingIndicesBuffer else { return nil }
        let gpBuf = (pocketProteinAtomBuffer != nil ? pocketGridParamsBuffer : nil) ?? baseGP

        guard poseCount > 0 else { return [] }
        let decompSize = MemoryLayout<DrusinaDecomposition>.stride * poseCount
        guard let decompBuf = device.makeBuffer(length: max(decompSize, 48), options: .storageModeShared) else { return nil }

        let tgs = MTLSize(width: min(poseCount, 256), height: 1, depth: 1)
        let tg = MTLSize(width: (poseCount + tgs.width - 1) / tgs.width, height: 1, depth: 1)

        // Dispatch directly (not via dispatchCompute which requires isRunning)
        guard let cmdBuf = commandQueue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else { return nil }
        enc.setComputePipelineState(pipe)
        let buffers: [(MTLBuffer, Int)] = [
            (poseBuffer, 0), (ligBuf, 1), (gaParamsBuffer, 2),
            (teBuf, 3), (miBuf, 4),
            (prBuf, 5), (lrBuf, 6), (pcBuf, 7), (dpBuf, 8), (paBuf, 9),
            (gpBuf, 10), (hiBuf, 11), (amBuf, 12), (chBuf, 13), (sbBuf, 14),
            (elecBuf, 15), (pchBuf, 16), (tsBuf, 17), (decompBuf, 18),
            (lhbBuf, 19), (phbBuf, 20)
        ]
        for (buf, idx) in buffers { enc.setBuffer(buf, offset: 0, index: idx) }
        enc.dispatchThreadgroups(tg, threadsPerThreadgroup: tgs)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        guard cmdBuf.status == .completed else {
            ActivityLog.shared.error("[Engine] Drusina decomposition GPU error: \(cmdBuf.error?.localizedDescription ?? "unknown")", category: .dock)
            return nil
        }

        let ptr = decompBuf.contents().bindMemory(to: DrusinaDecomposition.self, capacity: poseCount)
        return Array(UnsafeBufferPointer(start: ptr, count: poseCount))
    }

    // MARK: - MOE-Style Triangle Matcher & Constraint Geometric Seeding

    /// Inject Triangle Matcher (alpha-sphere), Pharmacophore, or Template-aligned geometric seeds
    /// directly into the initialized GPU pose buffer (`storageModeShared`, zero-copy on Apple Silicon).
    func seedTriangleAndConstraintPoses(
        buffer: MTLBuffer,
        totalPoses: Int,
        stridePerBatch: Int,
        seed: UInt32,
        gpuLigAtoms: [DockLigandAtom],
        pocket: BindingPocket
    ) {
        guard totalPoses > 0, !gpuLigAtoms.isEmpty else { return }

        let hasLigandTethers = activeConstraintDefs.contains { $0.isEnabled && $0.ligandAtomIndex != nil }
        let hasPharmaFeatures = activeConstraintDefs.filter { $0.isEnabled && $0.ligandAtomIndex == nil }.count >= 3

        // Random placement mode skips alpha-sphere triangle matching unless explicit template/pharmacophore seeds exist.
        if config.placementMethod == .random && !hasLigandTethers && !hasPharmaFeatures {
            return
        }

        // 1. Direct constraint / template seeds (highest priority)
        var seeds: [PlacementSeed] = []
        if hasLigandTethers || hasPharmaFeatures {
            seeds = TriangleMatcher.generateConstraintSeeds(
                gpuLigAtoms: gpuLigAtoms,
                constraints: activeConstraintDefs,
                affinityGrid: vinaAffinityGridBuffer,
                typeIndexLookup: vinaTypeIndexBuffer,
                gridParams: gridParams,
                maxSeeds: min(max(stridePerBatch, 32), 96),
                seed: seed
            )
        }

        // 2. Alpha-sphere Triangle Matcher seeds (when not purely template-locked)
        if !hasLigandTethers && config.placementMethod != .random {
            var metalAnchors: [SIMD3<Float>] = []
            // Geometry-derived vacant metal coordination sites (tetrahedral/octahedral, Jalon 4C)
            let metalSites = MetalCoordinationAnalyzer.analyze(proteinAtoms: proteinAtoms, pocket: pocket)
            for site in metalSites {
                metalAnchors.append(contentsOf: site.vacantSites)
            }
            if metalAnchors.isEmpty, drusinaV3State.ready && drusinaV3State.params.numMetals > 0, let mBuf = drusinaV3State.metalBuffer {
                let mCount = Int(drusinaV3State.params.numMetals)
                let mPtr = mBuf.contents().bindMemory(to: DrusinaMetalV3.self, capacity: mCount)
                for m in 0..<mCount {
                    let met = mPtr[m]
                    if met.hasTZ != 0 {
                        metalAnchors.append(met.position + met.optDist * met.tzVec)
                    }
                }
            }
            let spheres = AlphaSphereGenerator.generate(
                pocket: pocket,
                proteinAtoms: proteinAtoms,
                affinityGrid: vinaAffinityGridBuffer,
                typeIndexLookup: vinaTypeIndexBuffer,
                gridParams: gridParams,
                metalAnchors: metalAnchors,
                maxSpheres: 48
            )
            lastAlphaSpheres = spheres
            if spheres.count >= 3 {
                let triSeeds = TriangleMatcher.generateAlphaSphereSeeds(
                    gpuLigAtoms: gpuLigAtoms,
                    alphaSpheres: spheres,
                    affinityGrid: vinaAffinityGridBuffer,
                    typeIndexLookup: vinaTypeIndexBuffer,
                    gridParams: gridParams,
                    maxSeeds: min(max(stridePerBatch, 32), 96),
                    seed: seed
                )
                seeds.append(contentsOf: triSeeds)
            }
        }

        guard !seeds.isEmpty else { return }

        let batchStride = max(stridePerBatch, 1)
        let seedFraction: Float
        if hasLigandTethers {
            seedFraction = 0.85
        } else {
            switch config.placementMethod {
            case .triangle: seedFraction = 0.75
            case .hybrid:   seedFraction = 0.45
            case .random:   seedFraction = hasPharmaFeatures ? 0.50 : 0.0
            }
        }
        let seededPerBatch = min(batchStride, max(1, Int(Float(batchStride) * seedFraction)))
        let poses = buffer.contents().bindMemory(to: DockPose.self, capacity: totalPoses)
        let boxMin = gridParams.searchCenter - gridParams.searchHalfExtent
        let boxMax = gridParams.searchCenter + gridParams.searchHalfExtent

        for i in 0..<totalPoses {
            let localIdx = i % batchStride
            guard localIdx < seededPerBatch else { continue }
            let chosen = seeds[localIdx % seeds.count]
            poses[i].translation = simd_clamp(chosen.translation, boxMin, boxMax)
            poses[i].rotation = SIMD4<Float>(
                chosen.rotation.imag.x,
                chosen.rotation.imag.y,
                chosen.rotation.imag.z,
                chosen.rotation.real
            )
        }
    }
}
