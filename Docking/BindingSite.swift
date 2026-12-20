// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

// MARK: - Data Model

/// Represents a detected binding pocket on a protein surface.
struct BindingPocket: Identifiable, Sendable {
    let id: Int
    var center: SIMD3<Float>
    var size: SIMD3<Float>               // half-widths of search box in each dimension
    var volume: Float                     // cubic angstroms
    var buriedness: Float                 // 0-1, fraction of enclosure
    var polarity: Float                   // 0-1, fraction of nearby polar atoms (N, O)
    var druggability: Float               // composite score: volume * buriedness * (1 + polarity)
    var residueIndices: [Int]             // indices into protein.residues
    var probePositions: [SIMD3<Float>]    // retained for visualization
    /// Optional neural confidence score (`log1p(Σ p²)` from PocketDetector v4).
    var mlConfidence: Float? = nil
}

enum PocketSelectionMethod: String, Sendable {
    case geometric
    case ml
}

struct PocketSelectionCandidate: Sendable {
    let pocket: BindingPocket
    let method: PocketSelectionMethod
    let score: Float
    let suspicious: Bool
}

enum PocketSelectionHeuristics {
    /// Smallest cavity (Å³, ligand-accessible volume) treated as able to hold a drug-like
    /// ligand for geometric detection. Real binding sites measure roughly 200–1500 Å³.
    private static let minDrugLikeVolume: Float = 150
    /// Smaller fragment pockets predicted with strong ML confidence can be ~60–140 Å³.
    private static let minMLFragmentVolume: Float = 50

    static func score(_ pocket: BindingPocket, method: PocketSelectionMethod) -> Float {
        let logVolume = log(max(pocket.volume, 1.0))
        let buriedness = max(pocket.buriedness, 0.05)
        let polarity = max(pocket.polarity, 0.25)
        let minExtent = min(pocket.size.x, min(pocket.size.y, pocket.size.z))
        let maxExtent = max(pocket.size.x, max(pocket.size.y, pocket.size.z))
        let residueBonus = 0.04 * Float(min(pocket.residueIndices.count, 30))

        if method == .ml, let mlConf = pocket.mlConfidence {
            var score = 1.95 * mlConf + 0.35 * logVolume * buriedness + residueBonus
            if pocket.buriedness < 0.08 { score -= 3.5 }
            if pocket.volume < minMLFragmentVolume { score -= 2.0 }
            if minExtent < 5.0 { score -= 1.5 }
            if maxExtent > 22.0 { score -= 0.5 }
            return score
        }

        var score = logVolume * buriedness * (1.0 + polarity) + residueBonus

        if pocket.buriedness < 0.12 { score -= 4.0 }
        if pocket.volume < minDrugLikeVolume { score -= 2.0 }
        if minExtent < 5.0 { score -= 1.5 }
        if maxExtent > 18.0 { score -= 0.5 }
        if method == .geometric { score += 0.3 }

        return score
    }

    static func isSuspicious(_ pocket: BindingPocket) -> Bool {
        let minExtent = min(pocket.size.x, min(pocket.size.y, pocket.size.z))
        if let mlConf = pocket.mlConfidence, mlConf >= 1.5 {
            return pocket.buriedness < 0.08 ||
                pocket.volume < minMLFragmentVolume ||
                minExtent < 5.0 ||
                pocket.residueIndices.isEmpty
        }
        return pocket.buriedness < 0.12 ||
            pocket.volume < minDrugLikeVolume ||
            minExtent < 5.0 ||
            pocket.residueIndices.isEmpty
    }

    static func rankedHybridCandidates(
        mlPockets: [BindingPocket],
        geometricPockets: [BindingPocket],
        maxCandidatesPerMethod: Int = 3,
        dedupeDistance: Float = 4.0
    ) -> [PocketSelectionCandidate] {
        var candidates: [PocketSelectionCandidate] = []
        candidates.reserveCapacity(maxCandidatesPerMethod * 2)

        for pocket in mlPockets.prefix(maxCandidatesPerMethod) {
            candidates.append(PocketSelectionCandidate(
                pocket: pocket,
                method: .ml,
                score: score(pocket, method: .ml),
                suspicious: isSuspicious(pocket)
            ))
        }

        for pocket in geometricPockets.prefix(maxCandidatesPerMethod) {
            candidates.append(PocketSelectionCandidate(
                pocket: pocket,
                method: .geometric,
                score: score(pocket, method: .geometric),
                suspicious: isSuspicious(pocket)
            ))
        }

        let sorted = candidates.sorted { lhs, rhs in
            if lhs.suspicious != rhs.suspicious {
                return !lhs.suspicious && rhs.suspicious
            }
            if lhs.score != rhs.score {
                return lhs.score > rhs.score
            }
            return lhs.pocket.druggability > rhs.pocket.druggability
        }

        var deduped: [PocketSelectionCandidate] = []
        deduped.reserveCapacity(sorted.count)
        for candidate in sorted {
            let overlapsExisting = deduped.contains {
                simd_distance($0.pocket.center, candidate.pocket.center) < dedupeDistance
            }
            if !overlapsExisting {
                deduped.append(candidate)
            }
        }

        return deduped.enumerated().map { index, candidate in
            PocketSelectionCandidate(
                pocket: pocketWithID(candidate.pocket, id: index),
                method: candidate.method,
                score: candidate.score,
                suspicious: candidate.suspicious
            )
        }
    }

    static func bestHybridCandidate(
        mlPockets: [BindingPocket],
        geometricPockets: [BindingPocket],
        maxCandidatesPerMethod: Int = 3
    ) -> PocketSelectionCandidate? {
        rankedHybridCandidates(
            mlPockets: mlPockets,
            geometricPockets: geometricPockets,
            maxCandidatesPerMethod: maxCandidatesPerMethod
        ).first
    }

    private static func pocketWithID(_ pocket: BindingPocket, id: Int) -> BindingPocket {
        BindingPocket(
            id: id,
            center: pocket.center,
            size: pocket.size,
            volume: pocket.volume,
            buriedness: pocket.buriedness,
            polarity: pocket.polarity,
            druggability: pocket.druggability,
            residueIndices: pocket.residueIndices,
            probePositions: pocket.probePositions,
            mlConfidence: pocket.mlConfidence
        )
    }
}

// MARK: - Sendable snapshot for off-main-actor computation

/// A lightweight, Sendable snapshot of the protein data needed for pocket detection.
/// Extracted on the main actor from the @MainActor Molecule, then freely used in
/// background computation without holding any reference to the original.
private struct ProteinSnapshot: Sendable {
    let positions: [SIMD3<Float>]         // all heavy atom positions
    let elements: [Element]               // parallel to positions
    let atomResidueIndex: [Int]           // which residue each snapshot atom belongs to (-1 if none)
    let residueAtomIndices: [[Int]]       // residue index -> snapshot atom indices
    let residueIsStandard: [Bool]
}

// MARK: - Spatial Hash

/// Uniform-grid spatial hash for O(1) neighbor lookups in 3D.
private struct SpatialHash: Sendable {
    let cellSize: Float
    private let cells: [CellKey: [Int]]

    /// Hashable 3D cell coordinate.
    struct CellKey: Hashable, Sendable {
        let x: Int32
        let y: Int32
        let z: Int32
    }

    init(positions: [SIMD3<Float>], cellSize: Float) {
        self.cellSize = cellSize
        var map: [CellKey: [Int]] = [:]
        map.reserveCapacity(positions.count / 4)
        for (i, pos) in positions.enumerated() {
            let key = Self.cellKeyFor(pos, cellSize: cellSize)
            map[key, default: []].append(i)
        }
        self.cells = map
    }

    static func cellKeyFor(_ point: SIMD3<Float>, cellSize: Float) -> CellKey {
        CellKey(
            x: Int32(floorf(point.x / cellSize)),
            y: Int32(floorf(point.y / cellSize)),
            z: Int32(floorf(point.z / cellSize))
        )
    }

    /// Returns (squared distance, index) to the nearest position. Index is -1 if none found.
    func nearestDistanceSquared(
        to point: SIMD3<Float>,
        positions: [SIMD3<Float>]
    ) -> (distSq: Float, index: Int) {
        let cell = Self.cellKeyFor(point, cellSize: cellSize)
        var bestDistSq: Float = .infinity
        var bestIdx = -1

        for dx: Int32 in -1 ... 1 {
            for dy: Int32 in -1 ... 1 {
                for dz: Int32 in -1 ... 1 {
                    let neighbor = CellKey(x: cell.x &+ dx, y: cell.y &+ dy, z: cell.z &+ dz)
                    guard let indices = cells[neighbor] else { continue }
                    for i in indices {
                        let diff = point - positions[i]
                        let d2 = simd_dot(diff, diff)
                        if d2 < bestDistSq {
                            bestDistSq = d2
                            bestIdx = i
                        }
                    }
                }
            }
        }
        return (bestDistSq, bestIdx)
    }

    /// Returns all indices within `radius` of `point`.
    func indicesWithin(
        radius: Float,
        of point: SIMD3<Float>,
        positions: [SIMD3<Float>]
    ) -> [Int] {
        let r2 = radius * radius
        let cellsToCheck = Int32(ceilf(radius / cellSize))
        let cell = Self.cellKeyFor(point, cellSize: cellSize)
        var result: [Int] = []

        for dx in -cellsToCheck ... cellsToCheck {
            for dy in -cellsToCheck ... cellsToCheck {
                for dz in -cellsToCheck ... cellsToCheck {
                    let neighbor = CellKey(x: cell.x &+ dx, y: cell.y &+ dy, z: cell.z &+ dz)
                    guard let indices = cells[neighbor] else { continue }
                    for i in indices {
                        let diff = point - positions[i]
                        if simd_dot(diff, diff) <= r2 {
                            result.append(i)
                        }
                    }
                }
            }
        }
        return result
    }
}

// MARK: - Precomputed ray directions

/// 26 directions for buriedness scoring: all non-zero {-1,0,1}^3 combinations, normalized.
/// These cover the 6 face normals, 12 edge midpoints, and 8 cube vertices.
private let buriednessRayDirections: [SIMD3<Float>] = {
    var dirs: [SIMD3<Float>] = []
    dirs.reserveCapacity(26)
    for dx in [-1, 0, 1] {
        for dy in [-1, 0, 1] {
            for dz in [-1, 0, 1] {
                guard dx != 0 || dy != 0 || dz != 0 else { continue }
                let v = SIMD3<Float>(Float(dx), Float(dy), Float(dz))
                dirs.append(simd_normalize(v))
            }
        }
    }
    return dirs
}()

private struct BuriedProbe: Sendable {
    var position: SIMD3<Float>
    var buriedness: Float
}

private final class PocketDetectionMetalAccelerator {
    nonisolated(unsafe) static let shared: PocketDetectionMetalAccelerator? = {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary(),
              let distanceFunction = library.makeFunction(name: "computePocketDistanceGrid"),
              let decodeFunction = library.makeFunction(name: "decodePocketDistances"),
              let buriednessFunction = library.makeFunction(name: "scorePocketBuriedness")
        else { return nil }

        do {
            let distancePipeline = try device.makeComputePipelineState(function: distanceFunction)
            let buriednessPipeline = try device.makeComputePipelineState(function: buriednessFunction)
            return PocketDetectionMetalAccelerator(
                device: device,
                commandQueue: commandQueue,
                distancePipeline: distancePipeline,
                decodePipeline: try device.makeComputePipelineState(function: decodeFunction),
                buriednessPipeline: buriednessPipeline,
                cavityPipeline: library.makeFunction(name: "scoreCavityVoxels").flatMap {
                    try? device.makeComputePipelineState(function: $0)
                }
            )
        } catch {
            return nil
        }
    }()

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let distancePipeline: MTLComputePipelineState
    private let decodePipeline: MTLComputePipelineState
    private let buriednessPipeline: MTLComputePipelineState
    private let cavityPipeline: MTLComputePipelineState?

    private init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        distancePipeline: MTLComputePipelineState,
        decodePipeline: MTLComputePipelineState,
        buriednessPipeline: MTLComputePipelineState,
        cavityPipeline: MTLComputePipelineState?
    ) {
        self.device = device
        self.commandQueue = commandQueue
        self.distancePipeline = distancePipeline
        self.decodePipeline = decodePipeline
        self.buriednessPipeline = buriednessPipeline
        self.cavityPipeline = cavityPipeline
    }

    // All buffers here are local to the prediction. ML and geometric detection
    // can run concurrently without sharing mutable buffers.
    func cavityRayCounts(points: [SIMD3<Float>], positions: [SIMD3<Float>],
                         elements: [Element], rayMaxDist: Float) -> [Int32]? {
        guard let pipeline = cavityPipeline, pipeline.threadExecutionWidth == 32,
              let first = points.first, points.count <= Int(UInt32.max) / 32,
              positions.count == elements.count, positions.count < Int(UInt32.max) else { return nil }

        var low = first, high = first
        for p in points {
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return nil }
            low = simd_min(low, p)
            high = simd_max(high, p)
        }
        // Pad by the ray length and two cells so the full neighborhood of
        // every sample is addressable, including at the voxel grid edges.
        let padding = SIMD3<Float>(repeating: rayMaxDist + 8)
        var origin = low - padding
        let span = (high + padding - origin) / 4
        guard span.max() < 128 else { return nil }
        var dims = SIMD3<UInt32>(UInt32(span.x) + 1, UInt32(span.y) + 1, UInt32(span.z) + 1)
        let cellCount = Int(dims.x * dims.y * dims.z)
        var starts = [UInt32](repeating: 0, count: cellCount + 1)
        var cells = [Int](repeating: -1, count: positions.count)
        for (i, p) in positions.enumerated() {
            let c = (p - origin) / 4
            guard c.x >= 0, c.x < Float(dims.x), c.y >= 0, c.y < Float(dims.y),
                  c.z >= 0, c.z < Float(dims.z) else { continue }
            let cell = (Int(c.z) * Int(dims.y) + Int(c.y)) * Int(dims.x) + Int(c.x)
            cells[i] = cell
            starts[cell + 1] += 1
        }
        for i in 1...cellCount { starts[i] += starts[i - 1] }
        let count = Int(starts[cellCount])
        guard count > 0 else { return Array(repeating: 0, count: points.count) }
        var cursor = starts
        var atoms = [SIMD4<Float>](repeating: .zero, count: count)
        for (i, cell) in cells.enumerated() where cell >= 0 {
            let r = elements[i].vdwRadius
            guard r < 4 else { return nil }
            atoms[Int(cursor[cell])] = SIMD4<Float>(positions[i], r * r)
            cursor[cell] += 1
        }

        // Pass CPU-computed displacements to avoid contraction of the multiply
        // and add at sphere boundaries. The origin is tested once per voxel.
        var steps = UInt32(ceilf(rayMaxDist / 2))
        let offsets = (1...steps).flatMap { step in
            buriednessRayDirections.map { $0 * min(Float(step) * 2, rayMaxDist) }
        }
        func upload<T>(_ values: [T]) -> MTLBuffer? {
            values.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return nil }
                return device.makeBuffer(bytes: base, length: bytes.count, options: .storageModeShared)
            }
        }
        guard let probes = upload(points), let packed = upload(atoms), let ranges = upload(starts),
              let rays = upload(offsets),
              let scores = device.makeBuffer(length: points.count * MemoryLayout<Int32>.stride,
                                             options: .storageModeShared),
              let command = commandQueue.makeCommandBuffer(),
              let encoder = command.makeComputeCommandEncoder() else { return nil }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(probes, offset: 0, index: 0)
        encoder.setBuffer(packed, offset: 0, index: 1)
        encoder.setBuffer(ranges, offset: 0, index: 2)
        encoder.setBytes(&origin, length: MemoryLayout.size(ofValue: origin), index: 3)
        encoder.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 4)
        encoder.setBuffer(rays, offset: 0, index: 5)
        encoder.setBytes(&steps, length: MemoryLayout.size(ofValue: steps), index: 6)
        encoder.setBuffer(scores, offset: 0, index: 7)
        encoder.dispatchThreads(MTLSize(width: points.count * 32, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { return nil }
        let counts = scores.contents().bindMemory(to: Int32.self, capacity: points.count)
        return Array(UnsafeBufferPointer(start: counts, count: points.count))
    }

    func findBuriedProbes(
        positions: [SIMD3<Float>],
        radii: [Float],
        gridMin: SIMD3<Float>,
        spacing: Float,
        dims: SIMD3<UInt32>,
        minProbeDist: Float,
        maxProbeDist: Float,
        buriednessThreshold: Float,
        rayMaxDist: Float
    ) -> [BuriedProbe]? {
        guard !positions.isEmpty, positions.count == radii.count else { return [] }
        guard spacing.isFinite, spacing > 0, dims.min() > 0, positions.count <= Int(UInt32.max),
              UInt64(dims.x) * UInt64(dims.y) <= UInt64(UInt32.max / dims.z) else { return nil }

        let nx = Int(dims.x)
        let ny = Int(dims.y)
        let totalPoints = nx * ny * Int(dims.z)
        let gpuAtoms = zip(positions, radii).map { PocketAtomGPU(position: $0.0, vdwRadius: $0.1) }
        var params = PocketGridParams(
            origin: gridMin,
            spacing: spacing,
            dims: dims,
            minProbeDist: minProbeDist,
            maxProbeDist: maxProbeDist,
            rayStep: max(1.0, min(2.0, spacing * 1.25)),
            rayMaxDist: rayMaxDist
        )

        // Scratch belongs to this detection. Overlapping predictions cannot
        // overwrite one another's distance grids or CPU readback.
        let bytes = totalPoints * MemoryLayout<Float>.stride
        guard bytes <= device.maxBufferLength,
              let atomBuffer = device.makeBuffer(bytes: gpuAtoms,
                                                 length: gpuAtoms.count * MemoryLayout<PocketAtomGPU>.stride,
                                                 options: .storageModeShared),
              let distances = device.makeBuffer(length: bytes, options: .storageModePrivate),
              let scores = device.makeBuffer(length: bytes, options: .storageModeShared),
              let cmd = commandQueue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else { return nil }
        blit.fill(buffer: distances, range: 0..<bytes, value: 0xff)
        blit.endEncoding()
        guard let encoder = cmd.makeComputeCommandEncoder() else { return nil }
        let group = MTLSize(width: 128, height: 1, depth: 1)
        let grid = MTLSize(width: totalPoints, height: 1, depth: 1)
        encoder.setComputePipelineState(distancePipeline)
        encoder.setBuffer(distances, offset: 0, index: 0)
        encoder.setBuffer(atomBuffer, offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: gpuAtoms.count, height: 1, depth: 1), threadsPerThreadgroup: group)
        encoder.setComputePipelineState(decodePipeline)
        encoder.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 1)
        encoder.dispatchThreads(grid, threadsPerThreadgroup: group)
        encoder.setComputePipelineState(buriednessPipeline)
        encoder.setBuffer(scores, offset: 0, index: 0)
        encoder.setBuffer(distances, offset: 0, index: 1)
        encoder.dispatchThreads(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return nil }

        let values = scores.contents().bindMemory(to: Float.self, capacity: totalPoints)
        var buried: [BuriedProbe] = []
        for i in 0..<totalPoints where values[i] >= buriednessThreshold {
            buried.append(BuriedProbe(
                position: Self.probePosition(for: i, origin: gridMin, spacing: spacing, nx: nx, ny: ny),
                buriedness: values[i]))
        }
        return buried
    }

    private static func probePosition(
        for linearIndex: Int,
        origin: SIMD3<Float>,
        spacing: Float,
        nx: Int,
        ny: Int
    ) -> SIMD3<Float> {
        let iz = linearIndex / (nx * ny)
        let iy = (linearIndex - iz * nx * ny) / nx
        let ix = linearIndex - iz * nx * ny - iy * nx
        return origin + SIMD3<Float>(Float(ix), Float(iy), Float(iz)) * spacing
    }
}

// MARK: - BindingSiteDetector

/// Geometric pocket detection using alpha-sphere probes + DBSCAN clustering.
///
/// ## Algorithm
/// 1. Grid probing at ~1 angstrom spacing within bounding box + 6 angstrom padding
/// 2. Spatial hash of protein atoms for O(1) neighbor queries
/// 3. Filter probes: keep those 1.2-5.5 angstroms from nearest atom surface
/// 4. Buriedness scoring: 26-direction ray casting, keep probes with buriedness >= 0.45
/// 5. DBSCAN clustering (eps=3.0, minPts=5) of buried probes
/// 6. Pocket ranking by druggability = volume * buriedness * (1 + polarity)
/// 7. Search box from max probe extent + 4 angstrom padding
///
/// The public methods are `@MainActor` so they can read from `Molecule` directly.
/// All heavy computation uses a `ProteinSnapshot` value type and is nonisolated.
enum BindingSiteDetector {

    /// Ray length (Å) used for every buriedness estimate.
    private static let rayMaxDist: Float = 10.0

    // MARK: - Public API

    /// One score per predicted voxel, in model order. Occupied voxels have
    /// no score and contribute neither volume nor buriedness to a cluster.
    nonisolated static func cavityBuriedness(
        points: [SIMD3<Float>], positions: [SIMD3<Float>], elements: [Element]
    ) -> [Float?] {
        let counts = points.count >= 32 ? cavityRayCounts(points: points, positions: positions, elements: elements) : nil
        return resolveCavityScores(points: points, positions: positions, elements: elements, counts: counts)
    }

    nonisolated static func cavityRayCounts(
        points: [SIMD3<Float>], positions: [SIMD3<Float>], elements: [Element]
    ) -> [Int32]? {
        PocketDetectionMetalAccelerator.shared?.cavityRayCounts(
            points: points, positions: positions, elements: elements, rayMaxDist: rayMaxDist)
    }

    nonisolated static func resolveCavityScores(
        points: [SIMD3<Float>], positions: [SIMD3<Float>], elements: [Element], counts: [Int32]?
    ) -> [Float?] {
        guard !positions.isEmpty, positions.count == elements.count else {
            return Array(repeating: nil, count: points.count)
        }
        // Build the CPU index only on fallback or for numerically ambiguous
        // voxels. Reuse it across all clusters from this prediction.
        lazy var spatialHash = SpatialHash(positions: positions, cellSize: 5.5)
        return points.indices.map { i in
            if let count = counts?[i] {
                if count == -1 { return nil }
                if count >= 0 { return Float(count) / Float(buriednessRayDirections.count) }
            }
            let point = points[i]
            let (distance, index) = spatialHash.nearestDistanceSquared(to: point, positions: positions)
            if index >= 0 {
                let r = elements[index].vdwRadius
                if distance <= r * r { return nil }
            }
            return buriednessAt(point: point, positions: positions, elements: elements,
                                spatialHash: spatialHash, maxRayDist: rayMaxDist)
        }
    }

    /// Keep the mutable molecule on its actor. Metal waits and clustering run on the worker.
    @MainActor
    static func detectPocketsForDisplay(protein: Molecule, excludedChainIDs: Set<String>) async -> [BindingPocket] {
        let snapshot = extractSnapshot(from: protein, excludedChainIDs: excludedChainIDs)
        return await Task.detached(priority: .userInitiated) {
            computePockets(snapshot: snapshot, gridSpacing: 1.5, accelerator: PocketDetectionMetalAccelerator.shared)
        }.value
    }

    /// Detect pockets geometrically using alpha-sphere probes and DBSCAN.
    @MainActor
    static func detectPockets(
        protein: Molecule,
        gridSpacing: Float = 1.5,
        excludedChainIDs: Set<String> = []
    ) -> [BindingPocket] {
        let snapshot = extractSnapshot(from: protein, excludedChainIDs: excludedChainIDs)
        return computePockets(
            snapshot: snapshot,
            gridSpacing: gridSpacing,
            accelerator: PocketDetectionMetalAccelerator.shared
        )
    }

    /// Find the pocket defined by a co-crystallized or docked ligand.
    /// Returns the pocket formed by protein residues within `distance` of any ligand atom.
    @MainActor
    static func ligandGuidedPocket(
        protein: Molecule,
        ligand: Molecule,
        distance: Float = 6.0,
        excludedChainIDs: Set<String> = []
    ) -> BindingPocket? {
        let snapshot = extractSnapshot(from: protein, excludedChainIDs: excludedChainIDs)
        let ligandPositions = ligand.atoms.map(\.position)
        guard !ligandPositions.isEmpty else { return nil }
        return computeLigandGuidedPocket(
            snapshot: snapshot,
            ligandPositions: ligandPositions,
            distance: distance
        )
    }

    /// Build a pocket from a manual residue selection.
    @MainActor
    static func pocketFromResidues(
        protein: Molecule,
        residueIndices: [Int],
        padding: Float = 4.0
    ) -> BindingPocket {
        let snapshot = extractSnapshot(from: protein)
        return computePocketFromResidues(
            snapshot: snapshot,
            residueIndices: residueIndices,
            padding: padding
        )
    }

    // MARK: - Snapshot Extraction (@MainActor)

    @MainActor
    private static func extractSnapshot(from protein: Molecule, excludedChainIDs: Set<String> = []) -> ProteinSnapshot {
        var positions: [SIMD3<Float>] = []
        var elements: [Element] = []
        var atomResidueIndex: [Int] = []
        var residueAtomIndices: [[Int]] = Array(repeating: [], count: protein.residues.count)
        let residueIsStandard: [Bool] = protein.residues.map(\.isStandard)

        positions.reserveCapacity(protein.atoms.count)
        elements.reserveCapacity(protein.atoms.count)
        atomResidueIndex.reserveCapacity(protein.atoms.count)

        for (resIdx, residue) in protein.residues.enumerated() {
            for atomIdx in residue.atomIndices {
                guard atomIdx < protein.atoms.count else { continue }
                let atom = protein.atoms[atomIdx]
                // Skip hydrogens and crystallographic waters: waters are displaced by the
                // ligand, so they must not fill (and hide) the cavity.
                guard atom.element != .H, !residue.isWater else { continue }
                // Skip excluded chains
                if !excludedChainIDs.isEmpty && excludedChainIDs.contains(atom.chainID) { continue }
                let snapshotIdx = positions.count
                positions.append(atom.position)
                elements.append(atom.element)
                atomResidueIndex.append(resIdx)
                residueAtomIndices[resIdx].append(snapshotIdx)
            }
        }

        return ProteinSnapshot(
            positions: positions,
            elements: elements,
            atomResidueIndex: atomResidueIndex,
            residueAtomIndices: residueAtomIndices,
            residueIsStandard: residueIsStandard
        )
    }

    // MARK: - Core Geometric Detection (nonisolated)

    private static func computePockets(
        snapshot snap: ProteinSnapshot,
        gridSpacing: Float,
        accelerator: PocketDetectionMetalAccelerator?
    ) -> [BindingPocket] {
        let positions = snap.positions
        guard positions.count >= 10 else { return [] }

        // ---- Step 1: Bounding box + 6 angstrom padding ----
        let (bbMin, bbMax) = boundingBoxOf(positions)
        let padding: Float = 6.0
        let gridMin = bbMin - SIMD3<Float>(repeating: padding)
        let gridMax = bbMax + SIMD3<Float>(repeating: padding)

        // ---- Step 2: Spatial hash (cell size = max probe distance) ----
        let maxProbeDist: Float = 5.5
        // 1.2 Å from the vdW surface ≈ where a ligand heavy atom's centre sits in contact
        // (r_lig ≈ 1.5–1.7 Å minus tolerated overlap). A larger value (2.0) carved away most
        // of narrow clefts, leaving fragments of the real site.
        let minProbeDist: Float = 1.2
        let spatialHash = SpatialHash(positions: positions, cellSize: maxProbeDist)

        let gridExtent = gridMax - gridMin
        let nx = Int(ceilf(gridExtent.x / gridSpacing)) + 1
        let ny = Int(ceilf(gridExtent.y / gridSpacing)) + 1
        let nz = Int(ceilf(gridExtent.z / gridSpacing)) + 1
        let dims = SIMD3<UInt32>(UInt32(nx), UInt32(ny), UInt32(nz))
        let radii = snap.elements.map(\.vdwRadius)

        let buriednessThreshold: Float = 0.45
        let gpuBuriedProbes = accelerator?.findBuriedProbes(
            positions: positions,
            radii: radii,
            gridMin: gridMin,
            spacing: gridSpacing,
            dims: dims,
            minProbeDist: minProbeDist,
            maxProbeDist: maxProbeDist,
            buriednessThreshold: buriednessThreshold,
            rayMaxDist: rayMaxDist
        )
        let buriedProbes = (gpuBuriedProbes?.isEmpty == false ? gpuBuriedProbes : nil)
            ?? computeBuriedProbesCPU(
                snapshot: snap,
                gridMin: gridMin,
                gridMax: gridMax,
                gridSpacing: gridSpacing,
                spatialHash: spatialHash,
                minProbeDist: minProbeDist,
                maxProbeDist: maxProbeDist,
                buriednessThreshold: buriednessThreshold,
                rayMaxDist: rayMaxDist
            )

        guard !buriedProbes.isEmpty else { return [] }

        // ---- Step 5: DBSCAN clustering ----
        let epsilon: Float = 3.0
        let minPoints = 5
        let probePositions = buriedProbes.map(\.position)
        let probeBuriedness = buriedProbes.map(\.buriedness)

        let clusterLabels = dbscanCluster(
            points: probePositions,
            eps: epsilon,
            minPts: minPoints
        )

        // Group probes by cluster label (label >= 0 means assigned to a cluster)
        var clusterMap: [Int: [Int]] = [:]
        for (i, label) in clusterLabels.enumerated() {
            guard label >= 0 else { continue }
            clusterMap[label, default: []].append(i)
        }

        // ---- Step 6: Build and rank pockets ----
        let contactDistance: Float = 4.5
        var pockets: [BindingPocket] = []
        pockets.reserveCapacity(clusterMap.count)

        for (_, memberIndices) in clusterMap {
            guard memberIndices.count >= minPoints else { continue }

            let clusterPositions = memberIndices.map { probePositions[$0] }
            let clusterBuriedness = memberIndices.map { probeBuriedness[$0] }

            // Centroid
            let center = centroidOf(clusterPositions)

            // Volume = count * gridSpacing^3
            let volume = Float(clusterPositions.count) * powf(gridSpacing, 3)

            // Filter micro-pockets: minimum 100 Å³ (small fragment) to 200 Å³ (drug-like)
            guard volume >= 100.0 else { continue }

            // Mean buriedness
            let avgBuriedness = clusterBuriedness.reduce(0, +) / Float(clusterBuriedness.count)

            // Find protein atoms within contactDistance of any cluster probe
            let pocketExtent = halfExtentsOf(clusterPositions, center: center)
            let searchRadius = max(pocketExtent.x, max(pocketExtent.y, pocketExtent.z)) + contactDistance
            let candidateAtoms = spatialHash.indicesWithin(
                radius: searchRadius, of: center, positions: positions
            )

            // Refine: only keep atoms actually within contactDistance of a cluster probe
            var pocketAtomSet = Set<Int>()
            let contactDistSq = contactDistance * contactDistance
            for atomIdx in candidateAtoms {
                let atomPos = positions[atomIdx]
                for probePos in clusterPositions {
                    if simd_length_squared(atomPos - probePos) <= contactDistSq {
                        pocketAtomSet.insert(atomIdx)
                        break
                    }
                }
            }

            // Polarity and hydrophobicity analysis
            var polarCount = 0
            var hydrophobicCount = 0
            for atomIdx in pocketAtomSet {
                let elem = snap.elements[atomIdx]
                if elem == .N || elem == .O { polarCount += 1 }
                if elem == .C || elem == .S { hydrophobicCount += 1 }
            }
            let totalPocketAtoms = max(Float(pocketAtomSet.count), 1)
            let polarity = Float(polarCount) / totalPocketAtoms
            let hydrophobicity = Float(hydrophobicCount) / totalPocketAtoms

            // Druggability score (fpocket-inspired multi-factor):
            //   - Normalized volume (log scale, caps extreme sizes)
            //   - Buriedness (strongly enclosing pockets rank higher)
            //   - Hydrophobic-polar balance (ideal ~60-70% hydrophobic for drug binding)
            //   - Penalty for very small or very large pockets
            let logVolume = log(max(volume, 1.0))  // normalize extreme volumes
            let hpBalance = 1.0 - abs(hydrophobicity - 0.65) * 2.0  // peak at 65% hydrophobic
            let sizeScore: Float = volume >= 300 && volume <= 2000 ? 1.0 : 0.5  // sweet spot
            let druggability = logVolume * avgBuriedness * (1.0 + Float(hpBalance)) * sizeScore

            // Residue indices: unique standard residues contributing atoms to the pocket
            var residueSet = Set<Int>()
            for atomIdx in pocketAtomSet {
                let resIdx = snap.atomResidueIndex[atomIdx]
                if resIdx >= 0 && resIdx < snap.residueIsStandard.count
                    && snap.residueIsStandard[resIdx]
                {
                    residueSet.insert(resIdx)
                }
            }

            // ---- Step 7: Search box = max extent + 4 angstrom padding ----
            // Enforce minimum half-extent of 7.5A per axis (15A full width) so that
            // even shallow geometric pockets produce a box large enough to dock into.
            let boxPadding: Float = 4.0
            let minHalfExtent: Float = 7.5
            let halfSize = simd_max(
                pocketExtent + SIMD3<Float>(repeating: boxPadding),
                SIMD3<Float>(repeating: minHalfExtent)
            )

            pockets.append(BindingPocket(
                id: 0, // temporary, reassigned after sorting
                center: center,
                size: halfSize,
                volume: volume,
                buriedness: avgBuriedness,
                polarity: polarity,
                druggability: druggability,
                residueIndices: Array(residueSet).sorted(),
                probePositions: clusterPositions
            ))
        }

        // Sort by druggability descending and assign sequential IDs
        pockets.sort { $0.druggability > $1.druggability }
        for i in pockets.indices {
            pockets[i] = BindingPocket(
                id: i,
                center: pockets[i].center,
                size: pockets[i].size,
                volume: pockets[i].volume,
                buriedness: pockets[i].buriedness,
                polarity: pockets[i].polarity,
                druggability: pockets[i].druggability,
                residueIndices: pockets[i].residueIndices,
                probePositions: pockets[i].probePositions
            )
        }

        return pockets
    }

    private static func computeBuriedProbesCPU(
        snapshot snap: ProteinSnapshot,
        gridMin: SIMD3<Float>,
        gridMax: SIMD3<Float>,
        gridSpacing: Float,
        spatialHash: SpatialHash,
        minProbeDist: Float,
        maxProbeDist: Float,
        buriednessThreshold: Float,
        rayMaxDist: Float
    ) -> [BuriedProbe] {
        let positions = snap.positions
        let gridExtent = gridMax - gridMin
        let nx = Int(ceilf(gridExtent.x / gridSpacing)) + 1
        let ny = Int(ceilf(gridExtent.y / gridSpacing)) + 1
        let nz = Int(ceilf(gridExtent.z / gridSpacing)) + 1

        let sliceLock = NSLock()
        nonisolated(unsafe) var allFilteredPositions: [SIMD3<Float>] = []
        allFilteredPositions.reserveCapacity(max(nx * ny * nz / 20, 256))

        CPUBudget.concurrentPerform(iterations: nx) { ix in
            let gx = gridMin.x + Float(ix) * gridSpacing
            var sliceProbes: [SIMD3<Float>] = []
            sliceProbes.reserveCapacity(ny * nz / 10)

            for iy in 0..<ny {
                let gy = gridMin.y + Float(iy) * gridSpacing
                for iz in 0..<nz {
                    let gz = gridMin.z + Float(iz) * gridSpacing
                    let probe = SIMD3<Float>(gx, gy, gz)
                    let (nearDistSq, nearIdx) = spatialHash.nearestDistanceSquared(
                        to: probe, positions: positions
                    )
                    if nearIdx >= 0 {
                        let centerDist = sqrtf(nearDistSq)
                        let vdw = snap.elements[nearIdx].vdwRadius
                        let surfDist = centerDist - vdw
                        if surfDist >= minProbeDist && surfDist <= maxProbeDist {
                            sliceProbes.append(probe)
                        }
                    }
                }
            }

            if !sliceProbes.isEmpty {
                sliceLock.lock()
                allFilteredPositions.append(contentsOf: sliceProbes)
                sliceLock.unlock()
            }
        }

        guard !allFilteredPositions.isEmpty else { return [] }

        let probeCount = allFilteredPositions.count
        let buriedLock = NSLock()
        nonisolated(unsafe) var buriedProbes: [BuriedProbe] = []
        buriedProbes.reserveCapacity(probeCount / 3)

        CPUBudget.concurrentPerform(iterations: probeCount) { i in
            let b = buriednessAt(
                point: allFilteredPositions[i],
                positions: positions,
                elements: snap.elements,
                spatialHash: spatialHash,
                maxRayDist: rayMaxDist
            )
            if b >= buriednessThreshold {
                let probe = BuriedProbe(position: allFilteredPositions[i], buriedness: b)
                buriedLock.lock()
                buriedProbes.append(probe)
                buriedLock.unlock()
            }
        }

        return buriedProbes
    }

    // MARK: - Ligand-Guided Pocket

    private static func computeLigandGuidedPocket(
        snapshot: ProteinSnapshot,
        ligandPositions: [SIMD3<Float>],
        distance: Float
    ) -> BindingPocket? {
        let positions = snapshot.positions
        guard !positions.isEmpty, !ligandPositions.isEmpty else { return nil }

        let spatialHash = SpatialHash(positions: positions, cellSize: distance)

        // Find all protein atoms within distance of any ligand atom
        var pocketAtomSet = Set<Int>()
        for ligPos in ligandPositions {
            let nearby = spatialHash.indicesWithin(
                radius: distance, of: ligPos, positions: positions
            )
            for idx in nearby { pocketAtomSet.insert(idx) }
        }

        guard !pocketAtomSet.isEmpty else { return nil }

        // Identify residues
        var residueSet = Set<Int>()
        for atomIdx in pocketAtomSet {
            let resIdx = snapshot.atomResidueIndex[atomIdx]
            if resIdx >= 0 && resIdx < snapshot.residueIsStandard.count
                && snapshot.residueIsStandard[resIdx]
            {
                residueSet.insert(resIdx)
            }
        }

        let center = centroidOf(ligandPositions)
        let localPocketPositions = pocketAtomSet.compactMap { idx -> SIMD3<Float>? in
            guard idx < positions.count else { return nil }
            return positions[idx]
        }
        let extentSource = (localPocketPositions.isEmpty ? ligandPositions : localPocketPositions) + ligandPositions
        let extent = halfExtentsOf(extentSource, center: center)
        let boxPadding: Float = 4.0
        // Clamp half-extents: allow large pockets (up to 25 Å half-width = 50 Å across)
        // The docking engine applies its own adaptive grid sizing on top of this.
        let clampedExtent = simd_min(extent, SIMD3<Float>(repeating: 25.0))
        let halfSize = clampedExtent + SIMD3<Float>(repeating: boxPadding)

        // Buriedness at the ligand centroid
        let buriedness = buriednessAt(
            point: center,
            positions: positions,
            elements: snapshot.elements,
            spatialHash: spatialHash,
            maxRayDist: rayMaxDist
        )

        // Polarity
        var polarCount = 0
        for atomIdx in pocketAtomSet {
            let elem = snapshot.elements[atomIdx]
            if elem == .N || elem == .O { polarCount += 1 }
        }
        let polarity = Float(polarCount) / Float(pocketAtomSet.count)

        let volume = 8.0 * halfSize.x * halfSize.y * halfSize.z
        let druggability = volume * buriedness * (1.0 + polarity)

        return BindingPocket(
            id: 0,
            center: center,
            size: halfSize,
            volume: volume,
            buriedness: buriedness,
            polarity: polarity,
            druggability: druggability,
            residueIndices: Array(residueSet).sorted(),
            probePositions: ligandPositions
        )
    }

    // MARK: - Manual Residue Selection

    private static func computePocketFromResidues(
        snapshot: ProteinSnapshot,
        residueIndices: [Int],
        padding: Float
    ) -> BindingPocket {
        let positions = snapshot.positions

        // Gather all atom positions for selected residues
        var residuePositions: [SIMD3<Float>] = []
        for resIdx in residueIndices {
            guard resIdx < snapshot.residueAtomIndices.count else { continue }
            for atomIdx in snapshot.residueAtomIndices[resIdx] {
                guard atomIdx < positions.count else { continue }
                residuePositions.append(positions[atomIdx])
            }
        }

        guard !residuePositions.isEmpty else {
            return BindingPocket(
                id: 0, center: .zero, size: SIMD3<Float>(repeating: padding),
                volume: 0, buriedness: 0, polarity: 0, druggability: 0,
                residueIndices: residueIndices, probePositions: []
            )
        }

        let center = centroidOf(residuePositions)
        let extent = halfExtentsOf(residuePositions, center: center)
        let halfSize = extent + SIMD3<Float>(repeating: padding)

        // Polarity from selected residue atoms
        var polarCount = 0
        var totalCount = 0
        for resIdx in residueIndices {
            guard resIdx < snapshot.residueAtomIndices.count else { continue }
            for atomIdx in snapshot.residueAtomIndices[resIdx] {
                guard atomIdx < positions.count else { continue }
                totalCount += 1
                let elem = snapshot.elements[atomIdx]
                if elem == .N || elem == .O { polarCount += 1 }
            }
        }
        let polarity: Float = totalCount > 0 ? Float(polarCount) / Float(totalCount) : 0

        // Buriedness at center
        let spatialHash = SpatialHash(positions: positions, cellSize: 5.5)
        let buriedness = buriednessAt(
            point: center,
            positions: positions,
            elements: snapshot.elements,
            spatialHash: spatialHash,
            maxRayDist: rayMaxDist
        )

        let volume = 8.0 * halfSize.x * halfSize.y * halfSize.z
        let druggability = volume * buriedness * (1.0 + polarity)

        return BindingPocket(
            id: 0,
            center: center,
            size: halfSize,
            volume: volume,
            buriedness: buriedness,
            polarity: polarity,
            druggability: druggability,
            residueIndices: residueIndices,
            probePositions: residuePositions
        )
    }

    // MARK: - Buriedness (26-direction ray casting)

    /// Cast 26 rays from `point`. A ray "hits" if it encounters the VdW sphere of a
    /// protein atom within `maxRayDist`. Buriedness = fraction of rays that hit.
    private static func buriednessAt(
        point: SIMD3<Float>,
        positions: [SIMD3<Float>],
        elements: [Element],
        spatialHash: SpatialHash,
        maxRayDist: Float
    ) -> Float {
        var blockedCount = 0

        for dir in buriednessRayDirections {
            if rayCastsHit(
                origin: point,
                direction: dir,
                maxDist: maxRayDist,
                positions: positions,
                elements: elements,
                spatialHash: spatialHash
            ) {
                blockedCount += 1
            }
        }

        return Float(blockedCount) / Float(buriednessRayDirections.count)
    }

    /// March along a ray in 2 angstrom steps. At each step, check if the nearest atom's
    /// VdW sphere contains the sample point (i.e., the ray passes through the atom).
    private static func rayCastsHit(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        maxDist: Float,
        positions: [SIMD3<Float>],
        elements: [Element],
        spatialHash: SpatialHash
    ) -> Bool {
        let stepSize: Float = 2.0
        let steps = Int(ceilf(maxDist / stepSize))

        for step in 0 ... steps {
            let t = min(Float(step) * stepSize, maxDist)
            let samplePoint = origin + direction * t

            let (nearDistSq, nearIdx) = spatialHash.nearestDistanceSquared(
                to: samplePoint, positions: positions
            )
            if nearIdx >= 0 {
                let vdw = elements[nearIdx].vdwRadius
                if nearDistSq <= vdw * vdw {
                    return true
                }
            }
        }

        return false
    }

    // MARK: - DBSCAN Clustering

    /// Standard DBSCAN. Returns cluster labels parallel to `points`:
    /// label >= 0 is a cluster ID, label == -1 is noise.
    private static func dbscanCluster(
        points: [SIMD3<Float>],
        eps: Float,
        minPts: Int
    ) -> [Int] {
        let n = points.count
        guard n > 0 else { return [] }

        // Build a spatial hash of probe points for fast neighbor queries during clustering
        guard n > 0 else { return [] }
        var labels32 = [Int32](repeating: -1, count: n)
        points.withUnsafeBytes { raw in
            guard let ptr = raw.bindMemory(to: Float.self).baseAddress else { return }
            _ = druse_neon_dbscan_3d(ptr, 4, n, eps, Int32(minPts), &labels32)
        }
        return labels32.map { Int($0) }
    }

    // MARK: - Geometry Helpers

    private static func boundingBoxOf(
        _ positions: [SIMD3<Float>]
    ) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        guard let first = positions.first else { return (.zero, .zero) }
        var lo = first
        var hi = first
        for p in positions {
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
        }
        return (lo, hi)
    }

    private static func centroidOf(_ points: [SIMD3<Float>]) -> SIMD3<Float> {
        guard !points.isEmpty else { return .zero }
        var sum = SIMD3<Float>.zero
        for p in points { sum += p }
        return sum / Float(points.count)
    }

    /// Half-extents: maximum absolute distance from center in each axis direction.
    private static func halfExtentsOf(
        _ points: [SIMD3<Float>],
        center: SIMD3<Float>
    ) -> SIMD3<Float> {
        var maxExt = SIMD3<Float>.zero
        for p in points {
            let diff = simd_abs(p - center)
            maxExt = simd_max(maxExt, diff)
        }
        return maxExt
    }
}
