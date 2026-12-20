// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
@preconcurrency import MetalKit
import simd

// MARK: - Fragment Decomposition Result (Swift mirror of C++ DruseFragmentResult)

struct FragmentDecomposition: Sendable {
    let numFragments: Int
    let anchorFragmentIdx: Int
    let fragmentMembership: [Int32]     // per-heavy-atom fragment index
    let fragmentSizes: [Int32]          // atoms per fragment
    /// Ordered connections: [parentFrag, childFrag, atomA, atomB] × numConnections
    let connections: [(parent: Int, child: Int, atomA: Int, atomB: Int)]
}

struct ScaffoldMatchResult: Sendable {
    let hasMatch: Bool
    let matchedAtomIndices: [Int32]
    let tanimotoSimilarity: Float
}

// MARK: - RDKitBridge Extensions for Fragment Decomposition

extension RDKitBridge {

    static func decomposeFragments(smiles: String, scaffoldSMARTS: String? = nil) -> FragmentDecomposition? {
        readFragments(druse_decompose_fragments(smiles, scaffoldSMARTS))
    }

    static func decomposeFragments(molBlock: String, torsionEdges: [TorsionEdge],
                                   scaffoldSMARTS: String? = nil) -> FragmentDecomposition? {
        let axes = torsionEdges.flatMap { [$0.atom1, $0.atom2] }
        return readFragments(druse_decompose_fragments_molblock(molBlock, scaffoldSMARTS,
                                                                axes, Int32(torsionEdges.count)))
    }

    private static func readFragments(_ result: UnsafeMutablePointer<DruseFragmentResult>?) -> FragmentDecomposition? {
        guard let result else { return nil }
        defer { druse_free_fragment_result(result) }

        guard result.pointee.success else { return nil }

        let nHeavy = Int(result.pointee.numHeavyAtoms)
        let nFrags = Int(result.pointee.numFragments)
        let nConn = Int(result.pointee.numConnections)

        let membership = Array(UnsafeBufferPointer(start: result.pointee.fragmentMembership, count: nHeavy))
        let sizes = Array(UnsafeBufferPointer(start: result.pointee.fragmentSizes, count: nFrags))

        var connections: [(parent: Int, child: Int, atomA: Int, atomB: Int)] = []
        if let connPtr = result.pointee.connections {
            for i in 0..<nConn {
                connections.append((
                    parent: Int(connPtr[i * 4]),
                    child: Int(connPtr[i * 4 + 1]),
                    atomA: Int(connPtr[i * 4 + 2]),
                    atomB: Int(connPtr[i * 4 + 3])
                ))
            }
        }

        return FragmentDecomposition(
            numFragments: nFrags,
            anchorFragmentIdx: Int(result.pointee.anchorFragmentIdx),
            fragmentMembership: membership,
            fragmentSizes: sizes,
            connections: connections
        )
    }

    static func matchScaffold(smiles: String, scaffoldSMARTS: String) -> ScaffoldMatchResult? {
        guard let result = druse_match_scaffold(smiles, scaffoldSMARTS) else { return nil }
        defer { druse_free_scaffold_match(result) }

        let indices: [Int32]
        if result.pointee.hasMatch, let ptr = result.pointee.matchedAtomIndices {
            indices = Array(UnsafeBufferPointer(start: ptr, count: Int(result.pointee.matchCount)))
        } else {
            indices = []
        }

        return ScaffoldMatchResult(
            hasMatch: result.pointee.hasMatch,
            matchedAtomIndices: indices,
            tanimotoSimilarity: result.pointee.tanimotoSimilarity
        )
    }

    static func tanimotoSimilarity(smiles1: String, smiles2: String) -> Float {
        return druse_tanimoto_similarity(smiles1, smiles2)
    }
}

// MARK: - Fragment Docking Engine

/// Orchestrates fragment-based incremental construction docking on Metal.
///
/// Algorithm:
/// 1. Decompose ligand into rigid fragments at rotatable bonds
/// 2. Place anchor fragment in binding site (GPU parallel sampling)
/// 3. Score anchor placements, prune to beam width
/// 4. Grow next fragment by sampling torsion angles, score, prune
/// 5. Repeat until full ligand reconstructed
/// 6. Final refinement with Vina analytical gradient local search
@MainActor
final class FragmentDockingEngine {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue

    private var initAnchorPipeline: MTLComputePipelineState?
    private var scoreFragmentPipeline: MTLComputePipelineState?
    private var pruneBeamPipeline: MTLComputePipelineState?
    private var growFragmentPipeline: MTLComputePipelineState?

    /// Must match MAX_BEAM_WIDTH in ShaderTypes.h (size of the prune kernel's selection array).
    private static let maxBeamWidth = 256

    init?(device: MTLDevice, commandQueue: MTLCommandQueue) {
        self.device = device
        self.commandQueue = commandQueue

        guard let library = device.makeDefaultLibrary() else { return nil }

        do {
            if let f = library.makeFunction(name: "initAnchorPlacements") {
                initAnchorPipeline = try device.makeComputePipelineState(function: f)
            }
            if let f = library.makeFunction(name: "scoreFragmentPlacements") {
                scoreFragmentPipeline = try device.makeComputePipelineState(function: f)
            }
            if let f = library.makeFunction(name: "pruneFragmentBeam") {
                pruneBeamPipeline = try device.makeComputePipelineState(function: f)
            }
            if let f = library.makeFunction(name: "growFragment") {
                growFragmentPipeline = try device.makeComputePipelineState(function: f)
            }
        } catch {
            ActivityLog.shared.error("[FragmentDocking] Failed to create pipelines: \(error)", category: .dock)
            return nil
        }
    }

    /// Run fragment-based docking.
    ///
    /// - Parameters:
    ///   - ligandMolBlock: Conformer in the same heavy-atom order as gpuLigAtoms.
    ///   - gpuLigAtoms: Prepared GPU ligand atoms (centroid-subtracted input conformer)
    ///   - gridSnapshot: Precomputed Vina affinity grids
    ///   - config: Fragment docking configuration
    /// - Returns: DockPose candidates with the sampled torsions for final refinement.
    func runFragmentDocking(
        ligandMolBlock: String,
        gpuLigAtoms: [DockLigandAtom],
        gridSnapshot: DockingGridSnapshot,
        config: FragmentDockingConfig,
        torsionEdges: [TorsionEdge],
        intraPairs: [UInt32],
        seed: UInt32
    ) async -> [DockPose] {
        guard let initPipe = initAnchorPipeline,
              let scorePipe = scoreFragmentPipeline,
              let prunePipe = pruneBeamPipeline,
              let growPipe = growFragmentPipeline,
              let affinityBuf = gridSnapshot.vinaAffinityGridBuffer,
              let typeIdxBuf = gridSnapshot.vinaTypeIndexBuffer
        else {
            ActivityLog.shared.error("[FragmentDocking] Missing pipelines or grid buffers", category: .dock)
            return []
        }

        let beamWidth = min(max(config.beamWidth, 1), Self.maxBeamWidth)
        let anchorSamples = min(max(config.anchorSamplingCount, 1), 8192)
        let torsionSamples = min(max(config.torsionSamples, 1), 360)

        // Step 1: Decompose ligand into fragments
        let scaffoldSMARTS = config.scaffoldMode == .manual ? config.scaffoldSMARTS : nil
        guard torsionEdges.count <= 32, gpuLigAtoms.count <= 128,
              let decomp = RDKitBridge.decomposeFragments(molBlock: ligandMolBlock, torsionEdges: torsionEdges,
                                                         scaffoldSMARTS: scaffoldSMARTS),
              decomp.numFragments > 0,
              (0..<decomp.numFragments).contains(decomp.anchorFragmentIdx)
        else {
            ActivityLog.shared.error("[FragmentDocking] Fragment decomposition failed", category: .dock)
            return []
        }

        ActivityLog.shared.info(
            "[FragmentDocking] Decomposed into \(decomp.numFragments) fragments, " +
            "anchor=\(decomp.anchorFragmentIdx), connections=\(decomp.connections.count)",
            category: .dock
        )
        guard decomp.fragmentMembership.count == gpuLigAtoms.count,
              decomp.fragmentMembership.allSatisfy({ (0..<decomp.numFragments).contains(Int($0)) }),
              decomp.connections.allSatisfy({ connection in
                  gpuLigAtoms.indices.contains(connection.atomA) && gpuLigAtoms.indices.contains(connection.atomB)
                    && decomp.fragmentMembership[connection.atomA] == connection.parent
                    && decomp.fragmentMembership[connection.atomB] == connection.child
              }) else {
            ActivityLog.shared.error("[FragmentDocking] Inconsistent heavy atom mapping", category: .dock)
            return []
        }

        // Step 2: Build GPU fragment data.
        // The kernels hard-code the anchor as fragment 0 (initAnchorPlacements writes fragmentIdx = 0),
        // so fragments are renumbered in growth (BFS) order with the anchor first. Fragments not
        // reachable from the anchor (e.g. counter-ions) are appended and never grown.
        let growOrderOld = decomp.connections.map(\.child)
        var fragmentOrder = [decomp.anchorFragmentIdx]
        var seen = Set(fragmentOrder)
        for f in growOrderOld + Array(0..<decomp.numFragments) {
            if seen.insert(f).inserted { fragmentOrder.append(f) }
        }
        var newIndex = [Int](repeating: -1, count: decomp.numFragments)
        for (newIdx, oldIdx) in fragmentOrder.enumerated() { newIndex[oldIdx] = newIdx }

        var membersByFragment = [[Int]](repeating: [], count: decomp.numFragments)
        for (heavyIdx, membership) in decomp.fragmentMembership.enumerated() {
            membersByFragment[Int(membership)].append(heavyIdx)
        }
        // Connections are oriented by the decomposition: atomA lies in the parent fragment,
        // atomB in the child. Keep the bond so growth rotates about the real connecting bond.
        var connectionOf = [(parent: Int, child: Int, atomA: Int, atomB: Int)?](repeating: nil, count: decomp.numFragments)
        for conn in decomp.connections { connectionOf[conn.child] = conn }

        var gpuFragAtoms: [FragmentAtom] = []
        var gpuFragDefs: [FragmentDef] = []
        for oldIdx in fragmentOrder {
            let members = membersByFragment[oldIdx]
            // Keep the unrounded coordinates and centroid frame used by the search.
            let centroid = members.isEmpty ? SIMD3<Float>.zero
                : members.reduce(SIMD3<Float>.zero) { $0 + gpuLigAtoms[$1].position } / Float(members.count)
            let atomStart = UInt32(gpuFragAtoms.count)
            for heavyIdx in members {
                let ligAtom = gpuLigAtoms[heavyIdx]
                gpuFragAtoms.append(FragmentAtom(
                    position: ligAtom.position,
                    vdwRadius: ligAtom.vdwRadius,
                    charge: ligAtom.charge,
                    vinaType: ligAtom.vinaType,
                    globalAtomIndex: Int32(heavyIdx),
                    _pad0: 0
                ))
            }
            let connection = connectionOf[oldIdx]
            let parentIdx = connection.map { Int32(newIndex[$0.parent]) } ?? -1
            let bondParent = connection.map { gpuLigAtoms[$0.atomA].position } ?? centroid
            let bondChild = connection.map { gpuLigAtoms[$0.atomB].position } ?? centroid
            gpuFragDefs.append(FragmentDef(
                atomStart: atomStart,
                atomCount: UInt32(members.count),
                parentFragmentIdx: parentIdx,
                _pad0: 0,
                centroid: centroid,
                bondParentAtom: bondParent,
                bondChildAtom: bondChild
            ))
        }
        // Fragment k (k ≥ 1) is grown at step k − 1, so beam level k holds fragment k's placements.
        let growOrder = growOrderOld.map { newIndex[$0] }

        // Create GPU buffers
        guard !gpuFragAtoms.isEmpty, gpuFragDefs[0].atomCount > 0 else { return [] }
        guard let fragAtomBuf = device.makeBuffer(bytes: gpuFragAtoms,
                length: gpuFragAtoms.count * MemoryLayout<FragmentAtom>.stride, options: .storageModeShared),
              let fragDefBuf = device.makeBuffer(bytes: gpuFragDefs,
                length: gpuFragDefs.count * MemoryLayout<FragmentDef>.stride, options: .storageModeShared)
        else { return [] }

        // Use the same nonbonded exclusions as the full search, including pairs
        // separated by two or three bonds across different rigid fragments.
        let atomCount = gpuLigAtoms.count
        var allowed = [UInt8](repeating: 0, count: atomCount * atomCount)
        for pair in intraPairs {
            let i = Int(pair & 0xFFFF)
            let j = Int(pair >> 16)
            guard i < atomCount, j < atomCount else { return [] }
            allowed[i * atomCount + j] = 1
            allowed[j * atomCount + i] = 1
        }

        // All beam levels stay on the GPU. Each prune writes directly into
        // the next history slice. Only read the finished chains back once.
        let placementStride = MemoryLayout<FragmentPlacement>.stride
        let beamBytes = beamWidth * placementStride
        let capacity = max(anchorSamples, beamWidth * torsionSamples)
        let levels = growOrder.count + 1
        guard prunePipe.threadExecutionWidth == 32, prunePipe.maxTotalThreadsPerThreadgroup >= 256,
              let candidates = device.makeBuffer(length: capacity * placementStride, options: .storageModePrivate),
              let history = device.makeBuffer(length: levels * beamBytes, options: .storageModeShared),
              let allowedBuf = device.makeBuffer(bytes: allowed, length: allowed.count, options: .storageModeShared),
              let command = commandQueue.makeCommandBuffer(),
              let enc = command.makeComputeCommandEncoder() else {
            ActivityLog.shared.error("[FragmentDocking] Cannot allocate the search buffers or encoder", category: .dock)
            return []
        }
        let grid = gridSnapshot.gridParamsBuffer
        let threads = MTLSize(width: 256, height: 1, depth: 1)
        var params = FragmentSearchParams(
            numFragments: UInt32(gpuFragDefs.count),
            beamWidth: UInt32(beamWidth),
            currentFragment: 0,
            numPlacements: UInt32(anchorSamples),
            numAnchorSamples: UInt32(anchorSamples),
            torsionSamples: UInt32(torsionSamples),
            pruneThreshold: config.growthPruneThreshold,
            numLigandAtoms: UInt32(atomCount),
            runSeed: seed
        )
        func dispatch(_ pipeline: MTLComputePipelineState, count: Int, parameterIndex: Int) {
            enc.setComputePipelineState(pipeline)
            enc.setBytes(&params, length: MemoryLayout<FragmentSearchParams>.stride, index: parameterIndex)
            enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: threads)
        }
        func prune(level: Int, count: Int) {
            params.numPlacements = UInt32(count)
            enc.setBuffer(fragAtomBuf, offset: 0, index: 2)
            enc.setBuffer(fragDefBuf, offset: 0, index: 3)
            enc.setBuffer(history, offset: level * beamBytes, index: 4)
            dispatch(prunePipe, count: threads.width, parameterIndex: 1)
        }
        enc.setBuffer(candidates, offset: 0, index: 0)
        enc.setBuffer(grid, offset: 0, index: 1)
        dispatch(initPipe, count: anchorSamples, parameterIndex: 2)

        enc.setBuffer(fragAtomBuf, offset: 0, index: 1)
        enc.setBuffer(fragDefBuf, offset: 0, index: 2)
        enc.setBuffer(affinityBuf, offset: 0, index: 3)
        enc.setBuffer(typeIdxBuf, offset: 0, index: 4)
        enc.setBuffer(grid, offset: 0, index: 5)
        dispatch(scorePipe, count: anchorSamples, parameterIndex: 6)
        prune(level: 0, count: anchorSamples)

        var beamCount = min(beamWidth, anchorSamples)
        enc.setBuffer(affinityBuf, offset: 0, index: 5)
        enc.setBuffer(typeIdxBuf, offset: 0, index: 6)
        enc.setBuffer(grid, offset: 0, index: 7)
        enc.setBuffer(history, offset: 0, index: 9)
        let growTgWidth = min(max(((torsionSamples + 31) / 32) * 32, 32), 256)
        for level in growOrder {
            params.currentFragment = UInt32(level)
            params.numPlacements = UInt32(beamCount)
            let expandedCount = beamCount * torsionSamples
            enc.setBuffer(history, offset: (level - 1) * beamBytes, index: 1)
            enc.setBuffer(allowedBuf, offset: 0, index: 4)
            enc.setComputePipelineState(growPipe)
            enc.setBytes(&params, length: MemoryLayout<FragmentSearchParams>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: max(beamCount, 1), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: growTgWidth, height: 1, depth: 1))
            prune(level: level, count: expandedCount)
            beamCount = min(beamWidth, expandedCount)
        }
        enc.endEncoding()
        command.commit()
        await command.completed()
        guard command.status == .completed else {
            ActivityLog.shared.error("[FragmentDocking] GPU error: \(command.error?.localizedDescription ?? "unknown")",
                                     category: .dock)
            return []
        }

        // The largest rigid anchor need not be the fixed fragment of the
        // torsion tree. Recover the rigid transform from that tree's root.
        var movingFragments = Set<Int>()
        var torsionAtLevel = [Int?](repeating: nil, count: levels)
        for level in growOrder {
            guard let connection = connectionOf[fragmentOrder[level]],
                  let t = torsionEdges.firstIndex(where: { edge in
                      (edge.atom1 == connection.atomA && edge.atom2 == connection.atomB)
                          || (edge.atom1 == connection.atomB && edge.atom2 == connection.atomA)
                  }) else { return [] }
            torsionAtLevel[level] = t
            let movingAtom = Int(torsionEdges[t].atom2)
            movingFragments.insert(newIndex[Int(decomp.fragmentMembership[movingAtom])])
        }
        guard let root = (0..<levels).first(where: { !movingFragments.contains($0) }) else { return [] }
        let placements = history.contents().bindMemory(to: FragmentPlacement.self, capacity: levels * beamWidth)
        var poses: [DockPose] = []
        for slot in 0..<beamCount {
            var pose = DockPose()
            var index = slot
            var valid = true
            for level in (0..<levels).reversed() {
                guard (0..<beamWidth).contains(index) else { valid = false; break }
                let placement = placements[level * beamWidth + index]
                guard placement.valid != 0, placement.energy.isFinite, placement.fragmentIdx == level else {
                    valid = false
                    break
                }
                if level == levels - 1 { pose.energy = placement.energy }
                if level == root {
                    pose.rotation = placement.rotation
                    pose.translation = placement.translation - Self.quatRotate(placement.rotation, gpuFragDefs[root].centroid)
                }
                if let t = torsionAtLevel[level] {
                    withUnsafeMutableBytes(of: &pose.torsions) {
                        $0.bindMemory(to: Float.self)[t] = placement.connectingTorsion
                    }
                }
                index = Int(placement.parentPlacementIdx)
            }
            if valid { poses.append(pose) }
        }

        poses.sort { $0.energy < $1.energy }
        ActivityLog.shared.info("[FragmentDocking] Reconstructed \(poses.count) valid poses", category: .dock)
        return poses
    }

    /// Same quaternion rotation as `quatRotate` in FragmentDocking.metal.
    private static func quatRotate(_ q: SIMD4<Float>, _ v: SIMD3<Float>) -> SIMD3<Float> {
        let u = SIMD3<Float>(q.x, q.y, q.z)
        let s = q.w
        return 2 * simd_dot(u, v) * u + (s * s - simd_dot(u, u)) * v + 2 * s * simd_cross(u, v)
    }
}
