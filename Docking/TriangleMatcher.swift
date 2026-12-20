// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd

// MARK: - Alpha-Sphere Site Representation

enum AlphaSpherePolarity: UInt8, Sendable, Hashable {
    case hydrophobic = 0
    case hydrophilic = 1
}

/// MOE-style typed cavity sphere representing a sub-pocket anchor point.
struct AlphaSphere: Sendable, Hashable {
    let position: SIMD3<Float>
    let radius: Float
    let polarity: AlphaSpherePolarity
    let buriedness: Float
    let affinityScore: Float
}

/// A rigid placement candidate produced by Triangle Matcher, Pharmacophore Seeding,
/// or Template alignment, ready to inject into a GPU `DockPose` buffer.
struct PlacementSeed: Sendable {
    let translation: SIMD3<Float>
    let rotation: simd_quatf
    let score: Float
}

// MARK: - Alpha-Sphere Generator

enum AlphaSphereGenerator {

    /// Generate typed alpha-spheres inside the binding pocket from affinity grid minima,
    /// pocket probe positions, and optional metal vacant coordination anchors.
    static func generate(
        pocket: BindingPocket,
        proteinAtoms: [Atom],
        affinityGrid: MTLBuffer?,
        typeIndexLookup: MTLBuffer?,
        gridParams: GridParams?,
        metalAnchors: [SIMD3<Float>] = [],
        maxSpheres: Int = 64
    ) -> [AlphaSphere] {
        let heavyProt = proteinAtoms.filter { $0.element != .H && !Residue.isWaterName($0.residueName) }
        guard !heavyProt.isEmpty else { return [] }

        let searchCenter = gridParams?.searchCenter ?? pocket.center
        let searchHalf = gridParams?.searchHalfExtent ?? pocket.size
        let boxMin = searchCenter - searchHalf + SIMD3<Float>(repeating: 0.75)
        let boxMax = searchCenter + searchHalf - SIMD3<Float>(repeating: 0.75)

        // Cull receptor atoms near the pocket box for fast nearest-neighbor checks.
        let cullMin = boxMin - SIMD3<Float>(repeating: 6.5)
        let cullMax = boxMax + SIMD3<Float>(repeating: 6.5)
        var localProtPos: [SIMD3<Float>] = []
        var localProtPolar: [Bool] = []
        localProtPos.reserveCapacity(512)
        localProtPolar.reserveCapacity(512)
        for atom in heavyProt {
            let p = atom.position
            if p.x >= cullMin.x && p.x <= cullMax.x &&
               p.y >= cullMin.y && p.y <= cullMax.y &&
               p.z >= cullMin.z && p.z <= cullMax.z {
                localProtPos.append(p)
                let isPolar = atom.element == .N || atom.element == .O || ProteinPreparation.isStructuralMetalIon(atom)
                localProtPolar.append(isPolar)
            }
        }
        guard !localProtPos.isEmpty else { return [] }

        // Gather candidate cavity centers: metal anchors, pocket probes, and affinity grid minima.
        var candidates: [(pos: SIMD3<Float>, score: Float, forcePolar: Bool)] = []
        candidates.reserveCapacity(1024)

        for anchor in metalAnchors {
            candidates.append((anchor, -5.0, true))
        }

        if let affBuf = affinityGrid,
           let typeBuf = typeIndexLookup,
           let gp = gridParams {
            let lookup = typeBuf.contents().bindMemory(to: Int32.self, capacity: 32)
            var chSlot = Int(lookup[Int(VINA_C_H.rawValue)])
            if chSlot < 0 {
                for k in 0..<19 where lookup[k] >= 0 { chSlot = Int(lookup[k]); break }
            }
            let polarSlots: [Int] = [
                Int(lookup[Int(VINA_O_A.rawValue)]),
                Int(lookup[Int(VINA_O_DA.rawValue)]),
                Int(lookup[Int(VINA_N_D.rawValue)]),
                Int(lookup[Int(VINA_N_DA.rawValue)])
            ].filter { $0 >= 0 }

            let nx = Int(gp.dims.x), ny = Int(gp.dims.y), nz = Int(gp.dims.z)
            let totalPts = Int(gp.totalPoints)
            if chSlot >= 0, nx > 2, ny > 2, nz > 2, totalPts > 0 {
                let halfPtr = affBuf.contents().bindMemory(
                    to: Float16.self,
                    capacity: totalPts * max(Int(gp.numAffinityTypes), 1)
                )
                let chBase = chSlot * totalPts
                let strideStep = max(1, Int(round(0.75 / max(gp.spacing, 0.2))))
                for iz in stride(from: 1, to: nz - 1, by: strideStep) {
                    let pz = gp.origin.z + Float(iz) * gp.spacing
                    if pz < boxMin.z || pz > boxMax.z { continue }
                    for iy in stride(from: 1, to: ny - 1, by: strideStep) {
                        let py = gp.origin.y + Float(iy) * gp.spacing
                        if py < boxMin.y || py > boxMax.y { continue }
                        let row = iz * nx * ny + iy * nx
                        for ix in stride(from: 1, to: nx - 1, by: strideStep) {
                            let px = gp.origin.x + Float(ix) * gp.spacing
                            if px < boxMin.x || px > boxMax.x { continue }
                            let idx = row + ix
                            let chVal = Float(halfPtr[chBase + idx])
                            var bestVal = chVal
                            var polarBetter = false
                            for pSlot in polarSlots {
                                let pv = Float(halfPtr[pSlot * totalPts + idx])
                                if pv < bestVal - 0.15 {
                                    bestVal = pv
                                    polarBetter = true
                                }
                            }
                            if bestVal < -0.10 && bestVal > -15.0 {
                                candidates.append((SIMD3<Float>(px, py, pz), bestVal, polarBetter))
                            }
                        }
                    }
                }
            }
        }

        if candidates.isEmpty {
            for probe in pocket.probePositions {
                if probe.x >= boxMin.x && probe.x <= boxMax.x &&
                   probe.y >= boxMin.y && probe.y <= boxMax.y &&
                   probe.z >= boxMin.z && probe.z <= boxMax.z {
                    candidates.append((probe, -0.5, false))
                }
            }
        }

        // Evaluate alpha-sphere contact radius, buriedness, and polarity for each candidate (4-wide NEON).
        var rawSpheres: [AlphaSphere] = []
        rawSpheres.reserveCapacity(candidates.count)
        if !candidates.isEmpty && !localProtPos.isEmpty {
            let nC = candidates.count
            let nP = localProtPos.count
            var cx = [Float](repeating: 0, count: nC)
            var cy = [Float](repeating: 0, count: nC)
            var cz = [Float](repeating: 0, count: nC)
            for i in 0..<nC {
                let p = candidates[i].pos
                cx[i] = p.x; cy[i] = p.y; cz[i] = p.z
            }
            var px = [Float](repeating: 0, count: nP)
            var py = [Float](repeating: 0, count: nP)
            var pz = [Float](repeating: 0, count: nP)
            var pPol = [UInt8](repeating: 0, count: nP)
            for i in 0..<nP {
                let p = localProtPos[i]
                px[i] = p.x; py[i] = p.y; pz[i] = p.z
                pPol[i] = localProtPolar[i] ? 1 : 0
            }
            var outMinD = [Float](repeating: 0, count: nC)
            var outPol  = [Int32](repeating: 0, count: nC)
            var outNonP = [Int32](repeating: 0, count: nC)
            var outBur  = [Int32](repeating: 0, count: nC)
            druse_neon_alpha_spheres_eval(
                cx, cy, cz, nC,
                px, py, pz, pPol, nP,
                &outMinD, &outPol, &outNonP, &outBur
            )
            for i in 0..<nC {
                let minDist = outMinD[i]
                guard minDist >= 2.4 && minDist <= 5.0 else { continue }
                let polarContacts = Int(outPol[i])
                let nonPolarContacts = Int(outNonP[i])
                let buriedContacts = Int(outBur[i])
                let buriedness = min(1.0, Float(buriedContacts) / 28.0)
                let cand = candidates[i]
                let polarity: AlphaSpherePolarity = (cand.forcePolar || (polarContacts >= 2 && polarContacts * 2 >= nonPolarContacts))
                    ? .hydrophilic : .hydrophobic
                let rankScore = cand.score - 0.25 * buriedness
                rawSpheres.append(AlphaSphere(
                    position: cand.pos,
                    radius: minDist,
                    polarity: polarity,
                    buriedness: buriedness,
                    affinityScore: rankScore
                ))
            }
        }

        // Greedy non-maximum suppression to keep well-spaced sub-pocket anchors.
        rawSpheres.sort { $0.affinityScore < $1.affinityScore }
        var selected: [AlphaSphere] = []
        selected.reserveCapacity(maxSpheres)
        let minSep2: Float = 1.35 * 1.35
        for sphere in rawSpheres {
            if selected.count >= maxSpheres { break }
            var tooClose = false
            for existing in selected {
                if simd_distance_squared(sphere.position, existing.position) < minSep2 {
                    tooClose = true
                    break
                }
            }
            if !tooClose {
                selected.append(sphere)
            }
        }
        return selected
    }
}

// MARK: - Triangle Matcher & Exact 3D Superposition

enum TriangleMatcher {

    /// Fast deterministic PRNG (SplitMix64) for reproducible placement.
    private struct SplitMix64 {
        var state: UInt64
        init(seed: UInt64) { state = seed ^ 0x9E3779B97F4A7C15 }
        mutating func next() -> UInt64 {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
        mutating func nextFloat() -> Float {
            Float(next() >> 40) * (1.0 / 16777216.0)
        }
    }

    // MARK: - Horn Quaternion Superposition (Exact Proper Rotation, det = +1)

    /// Compute the optimal rigid transform `(translation, rotation)` mapping `source[i]`
    /// onto `target[i]` such that `rotation.act(source[i]) + translation ≈ target[i]`.
    /// Uses Horn's 4×4 symmetric quaternion method with Jacobi eigendecomposition.
    static func kabschAlignment(
        source: [SIMD3<Float>],
        target: [SIMD3<Float>]
    ) -> (translation: SIMD3<Float>, rotation: simd_quatf, rmsd: Float)? {
        let n = min(source.count, target.count)
        guard n >= 1 else { return nil }

        var srcMean = SIMD3<Float>.zero
        var dstMean = SIMD3<Float>.zero
        for i in 0..<n {
            srcMean += source[i]
            dstMean += target[i]
        }
        let invN = 1.0 / Float(n)
        srcMean *= invN
        dstMean *= invN

        if n == 1 {
            return (dstMean - srcMean, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), 0)
        }

        if n == 2 {
            let v1 = source[1] - source[0]
            let v2 = target[1] - target[0]
            let l1 = simd_length(v1), l2 = simd_length(v2)
            let q: simd_quatf
            if l1 > 1e-5 && l2 > 1e-5 {
                let u1 = v1 / l1, u2 = v2 / l2
                let d = max(-1.0, min(1.0, simd_dot(u1, u2)))
                if d < -0.9999 {
                    let ortho = abs(u1.x) < 0.9 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
                    q = simd_quatf(angle: .pi, axis: simd_normalize(simd_cross(u1, ortho)))
                } else {
                    q = simd_quatf(from: u1, to: u2)
                }
            } else {
                q = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            }
            let trans = dstMean - q.act(srcMean)
            var sum2: Float = 0
            for i in 0..<n {
                sum2 += simd_distance_squared(q.act(source[i]) + trans, target[i])
            }
            return (trans, simd_normalize(q), sqrt(sum2 * invN))
        }

        // Cross-covariance S = Σ (p_i - p̄)(q_i - q̄)^T in Double for numerical stability.
        var sxx = 0.0, sxy = 0.0, sxz = 0.0
        var syx = 0.0, syy = 0.0, syz = 0.0
        var szx = 0.0, szy = 0.0, szz = 0.0
        for i in 0..<n {
            let p = source[i] - srcMean
            let q = target[i] - dstMean
            let px = Double(p.x), py = Double(p.y), pz = Double(p.z)
            let qx = Double(q.x), qy = Double(q.y), qz = Double(q.z)
            sxx += px * qx; sxy += px * qy; sxz += px * qz
            syx += py * qx; syy += py * qy; syz += py * qz
            szx += pz * qx; szy += pz * qy; szz += pz * qz
        }

        // Symmetric 4×4 Horn matrix N
        var m = [
            sxx + syy + szz, syz - szy,        szx - sxz,        sxy - syx,
            syz - szy,       sxx - syy - szz,  sxy + syx,        szx + sxz,
            szx - sxz,       sxy + syx,       -sxx + syy - szz,  syz + szy,
            sxy - syx,       szx + sxz,        syz + szy,       -sxx - syy + szz
        ]
        var v = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        ]

        // Cyclic Jacobi sweeps for 4×4 symmetric eigenproblem
        for _ in 0..<24 {
            var maxOff = 0.0
            for p in 0..<3 {
                for q in (p + 1)..<4 {
                    let apq = m[p * 4 + q]
                    let absApq = abs(apq)
                    if absApq > maxOff { maxOff = absApq }
                    if absApq < 1e-13 { continue }
                    let app = m[p * 4 + p]
                    let aqq = m[q * 4 + q]
                    let tau = (aqq - app) / (2.0 * apq)
                    let t = (tau >= 0.0)
                        ? 1.0 / (tau + sqrt(1.0 + tau * tau))
                        : -1.0 / (-tau + sqrt(1.0 + tau * tau))
                    let c = 1.0 / sqrt(1.0 + t * t)
                    let s = t * c

                    m[p * 4 + p] = app - t * apq
                    m[q * 4 + q] = aqq + t * apq
                    m[p * 4 + q] = 0.0
                    m[q * 4 + p] = 0.0

                    for r in 0..<4 where r != p && r != q {
                        let arp = m[r * 4 + p]
                        let arq = m[r * 4 + q]
                        let nrp = c * arp - s * arq
                        let nrq = s * arp + c * arq
                        m[r * 4 + p] = nrp; m[p * 4 + r] = nrp
                        m[r * 4 + q] = nrq; m[q * 4 + r] = nrq
                    }
                    for r in 0..<4 {
                        let vrp = v[r * 4 + p]
                        let vrq = v[r * 4 + q]
                        v[r * 4 + p] = c * vrp - s * vrq
                        v[r * 4 + q] = s * vrp + c * vrq
                    }
                }
            }
            if maxOff < 1e-12 { break }
        }

        // Eigenvector of maximum eigenvalue gives optimal unit quaternion (w, x, y, z)
        var bestCol = 0
        var bestVal = m[0]
        for col in 1..<4 {
            let diag = m[col * 4 + col]
            if diag > bestVal {
                bestVal = diag
                bestCol = col
            }
        }
        let w = Float(v[0 * 4 + bestCol])
        let x = Float(v[1 * 4 + bestCol])
        let y = Float(v[2 * 4 + bestCol])
        let z = Float(v[3 * 4 + bestCol])
        var q = simd_quatf(ix: x, iy: y, iz: z, r: w)
        if !q.real.isFinite || simd_length(q.vector) < 1e-6 {
            q = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        } else {
            q = simd_normalize(q)
        }

        let trans = dstMean - q.act(srcMean)
        var sum2: Float = 0
        for i in 0..<n {
            sum2 += simd_distance_squared(q.act(source[i]) + trans, target[i])
        }
        return (trans, q, sqrt(sum2 * invN))
    }

    // MARK: - MOE-Style Triangle Matcher

    private struct TriangleKey: Hashable {
        let b0: Int16
        let b1: Int16
        let b2: Int16
        let polarMask: UInt8 // 3-bit polarity signature for the ordered vertices
    }

    private struct SphereTriplet {
        let i0: Int, i1: Int, i2: Int
        let p0: SIMD3<Float>, p1: SIMD3<Float>, p2: SIMD3<Float>
    }

    /// Generate rigidly aligned placement seeds by matching ligand heavy-atom triplets
    /// onto polarity-compatible pocket alpha-sphere triplets, pre-scored directly on
    /// the GPU-resident affinity maps (`storageModeShared` zero-copy read).
    static func generateAlphaSphereSeeds(
        gpuLigAtoms: [DockLigandAtom],
        alphaSpheres: [AlphaSphere],
        affinityGrid: MTLBuffer?,
        typeIndexLookup: MTLBuffer?,
        gridParams: GridParams?,
        maxSeeds: Int = 96,
        seed: UInt32 = 17
    ) -> [PlacementSeed] {
        guard gpuLigAtoms.count >= 3, alphaSpheres.count >= 3 else { return [] }

        // Select up to 18 representative ligand anchor atoms (prefer polar + spread-out heavy atoms).
        let ligAnchors = selectLigandAnchors(gpuLigAtoms, maxCount: 18)
        guard ligAnchors.count >= 3 else { return [] }

        // Cap alpha spheres for O(1) hashed triplet lookup (< 2 ms).
        let spheres = Array(alphaSpheres.prefix(28))
        let binSize: Float = 0.75
        let minEdge: Float = 2.4
        let maxEdge: Float = 13.5

        // Index alpha-sphere triplets by sorted edge lengths.
        var table: [TriangleKey: [SphereTriplet]] = [:]
        table.reserveCapacity(1024)
        let ns = spheres.count
        for a in 0..<ns {
            for b in (a + 1)..<ns {
                let dab = simd_distance(spheres[a].position, spheres[b].position)
                if dab < minEdge || dab > maxEdge { continue }
                for c in (b + 1)..<ns {
                    let dac = simd_distance(spheres[a].position, spheres[c].position)
                    let dbc = simd_distance(spheres[b].position, spheres[c].position)
                    if dac < minEdge || dac > maxEdge || dbc < minEdge || dbc > maxEdge { continue }
                    // Reject near-collinear triplets (cross product area < 1.2 Å²)
                    let area2 = simd_length_squared(simd_cross(
                        spheres[b].position - spheres[a].position,
                        spheres[c].position - spheres[a].position
                    ))
                    if area2 < 5.76 { continue }

                    // Canonicalize vertex order by opposite edge length ascending so lookups match.
                    let ordered = canonicalTriplet(
                        (a, spheres[a].position, spheres[a].polarity.rawValue, dbc),
                        (b, spheres[b].position, spheres[b].polarity.rawValue, dac),
                        (c, spheres[c].position, spheres[c].polarity.rawValue, dab)
                    )
                    let key = TriangleKey(
                        b0: Int16(ordered.d0 / binSize),
                        b1: Int16(ordered.d1 / binSize),
                        b2: Int16(ordered.d2 / binSize),
                        polarMask: ordered.mask
                    )
                    var list = table[key] ?? []
                    if list.count < 8 {
                        list.append(SphereTriplet(
                            i0: ordered.i0, i1: ordered.i1, i2: ordered.i2,
                            p0: ordered.p0, p1: ordered.p1, p2: ordered.p2
                        ))
                        table[key] = list
                    }
                }
            }
        }
        guard !table.isEmpty else { return [] }

        // Prepare fast grid scorer over shared affinity maps.
        let gridScorer = makeGridScorer(
            affinityGrid: affinityGrid,
            typeIndexLookup: typeIndexLookup,
            gridParams: gridParams
        )

        var rng = SplitMix64(seed: UInt64(seed) &+ 0x517CC1B727220A95)
        var candidates: [PlacementSeed] = []
        candidates.reserveCapacity(512)
        let maxEvaluations = 900
        var evalCount = 0

        let nl = ligAnchors.count
        outer: for i in 0..<nl {
            for j in (i + 1)..<nl {
                let dij = simd_distance(ligAnchors[i].pos, ligAnchors[j].pos)
                if dij < minEdge || dij > maxEdge { continue }
                for k in (j + 1)..<nl {
                    let dik = simd_distance(ligAnchors[i].pos, ligAnchors[k].pos)
                    let djk = simd_distance(ligAnchors[j].pos, ligAnchors[k].pos)
                    if dik < minEdge || dik > maxEdge || djk < minEdge || djk > maxEdge { continue }
                    let area2 = simd_length_squared(simd_cross(
                        ligAnchors[j].pos - ligAnchors[i].pos,
                        ligAnchors[k].pos - ligAnchors[i].pos
                    ))
                    if area2 < 5.76 { continue }

                    let ordered = canonicalTriplet(
                        (i, ligAnchors[i].pos, ligAnchors[i].polar, djk),
                        (j, ligAnchors[j].pos, ligAnchors[j].polar, dik),
                        (k, ligAnchors[k].pos, ligAnchors[k].polar, dij)
                    )
                    let baseKey = TriangleKey(
                        b0: Int16(ordered.d0 / binSize),
                        b1: Int16(ordered.d1 / binSize),
                        b2: Int16(ordered.d2 / binSize),
                        polarMask: ordered.mask
                    )

                    // Look up exact polarity mask first, then allow relaxed polarity match if sparse.
                    var matches = table[baseKey] ?? []
                    if matches.isEmpty {
                        for altMask: UInt8 in 0..<8 where altMask != ordered.mask {
                            if let alt = table[TriangleKey(b0: baseKey.b0, b1: baseKey.b1, b2: baseKey.b2, polarMask: altMask)] {
                                matches.append(contentsOf: alt.prefix(2))
                                if matches.count >= 3 { break }
                            }
                        }
                    }
                    guard !matches.isEmpty else { continue }

                    let srcTri = [ordered.p0, ordered.p1, ordered.p2]
                    for m in matches.prefix(3) {
                        let dstTri = [m.p0, m.p1, m.p2]
                        guard let aligned = kabschAlignment(source: srcTri, target: dstTri),
                              aligned.rmsd < 1.25 else { continue }

                        let score = gridScorer(gpuLigAtoms, aligned.translation, aligned.rotation)
                        if score.isFinite && score < 25.0 {
                            candidates.append(PlacementSeed(
                                translation: aligned.translation,
                                rotation: aligned.rotation,
                                score: score
                            ))
                        }
                        evalCount += 1
                        if evalCount >= maxEvaluations { break outer }
                    }
                }
            }
        }

        // Fallback jittered placements around top alpha spheres if triangle table yielded few hits.
        if candidates.count < maxSeeds / 4 {
            for s in spheres.prefix(min(spheres.count, 16)) {
                for _ in 0..<4 {
                    let u1 = rng.nextFloat(), u2 = rng.nextFloat(), u3 = rng.nextFloat()
                    let q = simd_normalize(simd_quatf(
                        ix: sqrt(1 - u1) * sin(2 * .pi * u2),
                        iy: sqrt(1 - u1) * cos(2 * .pi * u2),
                        iz: sqrt(u1) * sin(2 * .pi * u3),
                        r: sqrt(u1) * cos(2 * .pi * u3)
                    ))
                    let score = gridScorer(gpuLigAtoms, s.position, q)
                    if score.isFinite && score < 30.0 {
                        candidates.append(PlacementSeed(translation: s.position, rotation: q, score: score))
                    }
                }
            }
        }

        return diversifySeeds(candidates, maxSeeds: maxSeeds, minTransSep: 1.0)
    }

    // MARK: - Pharmacophore & Template Direct Geometric Seeding

    /// Generate initial poses directly aligned onto active pharmacophore constraints
    /// (≥ 3 groups) or ligand-atom tethers (template docking).
    static func generateConstraintSeeds(
        gpuLigAtoms: [DockLigandAtom],
        constraints: [PharmacophoreConstraintDef],
        affinityGrid: MTLBuffer?,
        typeIndexLookup: MTLBuffer?,
        gridParams: GridParams?,
        maxSeeds: Int = 64,
        seed: UInt32 = 17
    ) -> [PlacementSeed] {
        let enabled = constraints.filter { $0.isEnabled && !$0.targetPositions.isEmpty }
        guard !enabled.isEmpty, !gpuLigAtoms.isEmpty else { return [] }

        let gridScorer = makeGridScorer(
            affinityGrid: affinityGrid,
            typeIndexLookup: typeIndexLookup,
            gridParams: gridParams
        )

        // Case 1: Ligand-atom-specific tethers (Template / Core-Constrained Docking)
        let ligandTethers = enabled.filter {
            if let idx = $0.ligandAtomIndex { return idx >= 0 && idx < gpuLigAtoms.count }
            return false
        }
        if ligandTethers.count >= 2 {
            let src = ligandTethers.map { gpuLigAtoms[$0.ligandAtomIndex!].position }
            let dst = ligandTethers.map { $0.targetPositions[0] }
            if let aligned = kabschAlignment(source: src, target: dst) {
                var seeds: [PlacementSeed] = []
                let baseScore = gridScorer(gpuLigAtoms, aligned.translation, aligned.rotation)
                seeds.append(PlacementSeed(translation: aligned.translation, rotation: aligned.rotation, score: baseScore))
                var rng = SplitMix64(seed: UInt64(seed) &+ 0xC0DEC0DE)
                for _ in 1..<min(maxSeeds, 24) {
                    let jitterT = SIMD3<Float>(
                        (rng.nextFloat() - 0.5) * 0.35,
                        (rng.nextFloat() - 0.5) * 0.35,
                        (rng.nextFloat() - 0.5) * 0.35
                    )
                    let axis = simd_normalize(SIMD3<Float>(
                        rng.nextFloat() - 0.5, rng.nextFloat() - 0.5, rng.nextFloat() - 0.5
                    ) + SIMD3<Float>(1e-4, 0, 0))
                    let dq = simd_quatf(angle: (rng.nextFloat() - 0.5) * 0.16, axis: axis)
                    let q = simd_normalize(dq * aligned.rotation)
                    let t = aligned.translation + jitterT
                    seeds.append(PlacementSeed(translation: t, rotation: q, score: gridScorer(gpuLigAtoms, t, q)))
                }
                return seeds
            }
        }

        // Case 2: Receptor-space pharmacophore features (align ≥ 3 compatible ligand atoms)
        let receptorFeatures = enabled.filter { $0.ligandAtomIndex == nil }
        guard receptorFeatures.count >= 3 else { return [] }

        // Group by groupID and pick representative target center per group.
        var byGroup: [Int: (pos: SIMD3<Float>, mask: UInt32, tol: Float)] = [:]
        for c in receptorFeatures {
            if byGroup[c.groupID] == nil {
                let avg = c.targetPositions.reduce(SIMD3<Float>.zero, +) / Float(c.targetPositions.count)
                byGroup[c.groupID] = (avg, c.interactionType.compatibleVinaTypes, max(c.distanceThreshold, 1.5))
            }
        }
        let features = byGroup.keys.sorted().compactMap { byGroup[$0] }
        guard features.count >= 3 else { return [] }

        // Build compatible ligand atom lists per feature.
        let compatPerFeature: [[Int]] = features.map { feat in
            gpuLigAtoms.indices.filter { idx in
                let vt = gpuLigAtoms[idx].vinaType
                return vt >= 0 && vt < 32 && ((UInt32(1) << UInt32(vt)) & feat.mask) != 0
            }
        }
        guard compatPerFeature.prefix(3).allSatisfy({ !$0.isEmpty }) else { return [] }

        // Align all distance-compatible triplets of (atom0, atom1, atom2) -> (feat0, feat1, feat2).
        let f0 = features[0], f1 = features[1], f2 = features[2]
        let d01 = simd_distance(f0.pos, f1.pos)
        let d02 = simd_distance(f0.pos, f2.pos)
        let d12 = simd_distance(f1.pos, f2.pos)
        let tol = max(f0.tol, max(f1.tol, f2.tol)) + 1.2

        var candidates: [PlacementSeed] = []
        let targetTri = [f0.pos, f1.pos, f2.pos]
        for a0 in compatPerFeature[0].prefix(12) {
            for a1 in compatPerFeature[1].prefix(12) where a1 != a0 {
                if abs(simd_distance(gpuLigAtoms[a0].position, gpuLigAtoms[a1].position) - d01) > tol { continue }
                for a2 in compatPerFeature[2].prefix(12) where a2 != a0 && a2 != a1 {
                    if abs(simd_distance(gpuLigAtoms[a0].position, gpuLigAtoms[a2].position) - d02) > tol { continue }
                    if abs(simd_distance(gpuLigAtoms[a1].position, gpuLigAtoms[a2].position) - d12) > tol { continue }
                    let srcTri = [gpuLigAtoms[a0].position, gpuLigAtoms[a1].position, gpuLigAtoms[a2].position]
                    guard let aligned = kabschAlignment(source: srcTri, target: targetTri),
                          aligned.rmsd < tol else { continue }
                    let score = gridScorer(gpuLigAtoms, aligned.translation, aligned.rotation)
                    if score.isFinite {
                        candidates.append(PlacementSeed(
                            translation: aligned.translation,
                            rotation: aligned.rotation,
                            score: score + aligned.rmsd
                        ))
                    }
                    if candidates.count >= 256 { break }
                }
                if candidates.count >= 256 { break }
            }
            if candidates.count >= 256 { break }
        }

        return diversifySeeds(candidates, maxSeeds: maxSeeds, minTransSep: 0.75)
    }

    // MARK: - Helpers

    private static func selectLigandAnchors(
        _ atoms: [DockLigandAtom],
        maxCount: Int
    ) -> [(pos: SIMD3<Float>, polar: UInt8)] {
        func isPolar(_ vt: Int32) -> UInt8 {
            switch vt {
            case Int32(VINA_N_D.rawValue), Int32(VINA_N_A.rawValue), Int32(VINA_N_DA.rawValue),
                 Int32(VINA_O_D.rawValue), Int32(VINA_O_A.rawValue), Int32(VINA_O_DA.rawValue):
                return 1
            default:
                return 0
            }
        }
        if atoms.count <= maxCount {
            return atoms.map { ($0.position, isPolar($0.vinaType)) }
        }
        // Farthest-point sampling starting from polar atoms to preserve molecular span.
        var picked: [Int] = []
        picked.reserveCapacity(maxCount)
        for i in atoms.indices where isPolar(atoms[i].vinaType) == 1 {
            picked.append(i)
            if picked.count >= maxCount / 2 { break }
        }
        if picked.isEmpty { picked.append(0) }
        while picked.count < maxCount {
            var bestIdx = -1
            var bestMinD2: Float = -1
            for i in atoms.indices where !picked.contains(i) {
                var minD2: Float = .greatestFiniteMagnitude
                for p in picked {
                    let d2 = simd_distance_squared(atoms[i].position, atoms[p].position)
                    if d2 < minD2 { minD2 = d2 }
                }
                if minD2 > bestMinD2 {
                    bestMinD2 = minD2
                    bestIdx = i
                }
            }
            guard bestIdx >= 0 else { break }
            picked.append(bestIdx)
        }
        return picked.map { (atoms[$0].position, isPolar(atoms[$0].vinaType)) }
    }

    private static func canonicalTriplet(
        _ a: (Int, SIMD3<Float>, UInt8, Float),
        _ b: (Int, SIMD3<Float>, UInt8, Float),
        _ c: (Int, SIMD3<Float>, UInt8, Float)
    ) -> (i0: Int, i1: Int, i2: Int, p0: SIMD3<Float>, p1: SIMD3<Float>, p2: SIMD3<Float>, d0: Float, d1: Float, d2: Float, mask: UInt8) {
        var arr = [a, b, c]
        if arr[0].3 > arr[1].3 { arr.swapAt(0, 1) }
        if arr[1].3 > arr[2].3 { arr.swapAt(1, 2) }
        if arr[0].3 > arr[1].3 { arr.swapAt(0, 1) }
        let mask = (arr[0].2 & 1) | ((arr[1].2 & 1) << 1) | ((arr[2].2 & 1) << 2)
        return (arr[0].0, arr[1].0, arr[2].0, arr[0].1, arr[1].1, arr[2].1, arr[0].3, arr[1].3, arr[2].3, mask)
    }

    private static func makeGridScorer(
        affinityGrid: MTLBuffer?,
        typeIndexLookup: MTLBuffer?,
        gridParams: GridParams?
    ) -> ([DockLigandAtom], SIMD3<Float>, simd_quatf) -> Float {
        guard let affBuf = affinityGrid,
              let typeBuf = typeIndexLookup,
              let gp = gridParams,
              gp.dims.x > 1, gp.dims.y > 1, gp.dims.z > 1 else {
            return { _, _, _ in 0 }
        }
        let nx = Int(gp.dims.x), ny = Int(gp.dims.y), nz = Int(gp.dims.z)
        let totalPts = Int(gp.totalPoints)
        let lookup = Array(UnsafeBufferPointer(
            start: typeBuf.contents().bindMemory(to: Int32.self, capacity: 32),
            count: 32
        ))
        let halfPtr = affBuf.contents().bindMemory(
            to: Float16.self,
            capacity: totalPts * max(Int(gp.numAffinityTypes), 1)
        )
        let origin = gp.origin
        let invSpacing = 1.0 / max(gp.spacing, 1e-4)
        let slice = nx * ny
        return { atoms, trans, rot in
            var sum: Float = 0
            for a in atoms {
                let vt = Int(a.vinaType)
                guard vt >= 0 && vt < 32 else { continue }
                let slot = Int(lookup[vt])
                guard slot >= 0 else { continue }
                let p = rot.act(a.position) + trans
                let gc = (p - origin) * invSpacing
                let ix = Int(gc.x), iy = Int(gc.y), iz = Int(gc.z)
                if ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz {
                    sum += 12.0
                } else {
                    sum += Float(halfPtr[slot * totalPts + iz * slice + iy * nx + ix])
                }
            }
            return sum
        }
    }

    private static func diversifySeeds(
        _ candidates: [PlacementSeed],
        maxSeeds: Int,
        minTransSep: Float
    ) -> [PlacementSeed] {
        guard !candidates.isEmpty else { return [] }
        let sorted = candidates.sorted { $0.score < $1.score }
        var kept: [PlacementSeed] = []
        kept.reserveCapacity(min(maxSeeds, sorted.count))
        let minSep2 = minTransSep * minTransSep
        for cand in sorted {
            if kept.count >= maxSeeds { break }
            var duplicate = false
            for k in kept {
                if simd_distance_squared(cand.translation, k.translation) < minSep2 {
                    let dotQ = abs(simd_dot(cand.rotation.vector, k.rotation.vector))
                    if dotQ > 0.94 { // ~40° rotation similarity
                        duplicate = true
                        break
                    }
                }
            }
            if !duplicate {
                kept.append(cand)
            }
        }
        return kept
    }
}
