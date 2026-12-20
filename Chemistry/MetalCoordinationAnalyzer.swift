// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Metal Coordination Geometry & Vacant Site Analyzer (Jalon 4C)

enum MetalCoordinationGeometry: String, Sendable {
    case tetrahedral = "Tetrahedral"
    case octahedral = "Octahedral"
    case trigonalBipyramidal = "Trigonal Bipyramidal"
    case squarePlanar = "Square Planar"
}

struct MetalSiteAnalysis: Identifiable, Sendable {
    let id: Int
    let atomIndex: Int
    let element: Element
    let chainID: String
    let residueSeq: Int
    let position: SIMD3<Float>
    let optimalBondLength: Float
    let geometry: MetalCoordinationGeometry
    let coordinatingAtoms: [(residueLabel: String, atomName: String, distance: Float, position: SIMD3<Float>)]
    /// Ideal 3D coordinates where a ligand donor atom completes the coordination sphere.
    let vacantSites: [SIMD3<Float>]
}

enum MetalCoordinationAnalyzer {

    static func optimalDistance(for element: Element) -> Float {
        switch element {
        case .Zn, .Cu:      return 2.05
        case .Fe, .Co, .Ni: return 2.08
        case .Mg:           return 2.13
        case .Mn:           return 2.20
        case .Ca:           return 2.46
        case .Na:           return 2.42
        default:            return 2.20
        }
    }

    static func preferredGeometry(for element: Element, existingCount: Int) -> MetalCoordinationGeometry {
        switch element {
        case .Zn:
            return existingCount <= 4 ? .tetrahedral : .octahedral
        case .Cu, .Co:
            return existingCount <= 4 ? .tetrahedral : .octahedral
        case .Ni:
            return existingCount == 4 ? .squarePlanar : .octahedral
        case .Mg, .Ca, .Fe, .Mn:
            return .octahedral
        default:
            return existingCount <= 4 ? .tetrahedral : .octahedral
        }
    }

    /// Canonical unit vectors for ideal coordination polyhedra.
    private static func idealDirections(for geometry: MetalCoordinationGeometry) -> [SIMD3<Float>] {
        switch geometry {
        case .tetrahedral:
            let s: Float = 1.0 / sqrt(3.0)
            return [
                SIMD3<Float>( s,  s,  s),
                SIMD3<Float>( s, -s, -s),
                SIMD3<Float>(-s,  s, -s),
                SIMD3<Float>(-s, -s,  s)
            ]
        case .octahedral:
            return [
                SIMD3<Float>( 1,  0,  0),
                SIMD3<Float>(-1,  0,  0),
                SIMD3<Float>( 0,  1,  0),
                SIMD3<Float>( 0, -1,  0),
                SIMD3<Float>( 0,  0,  1),
                SIMD3<Float>( 0,  0, -1)
            ]
        case .squarePlanar:
            return [
                SIMD3<Float>( 1,  0,  0),
                SIMD3<Float>(-1,  0,  0),
                SIMD3<Float>( 0,  1,  0),
                SIMD3<Float>( 0, -1,  0)
            ]
        case .trigonalBipyramidal:
            let r32: Float = sqrt(3.0) * 0.5
            return [
                SIMD3<Float>( 0,  0,  1),
                SIMD3<Float>( 0,  0, -1),
                SIMD3<Float>( 1,  0,  0),
                SIMD3<Float>(-0.5,  r32, 0),
                SIMD3<Float>(-0.5, -r32, 0)
            ]
        }
    }

    /// Analyze all structural metal ions in `proteinAtoms` (optionally restricted to `pocket`).
    static func analyze(
        proteinAtoms: [Atom],
        pocket: BindingPocket? = nil
    ) -> [MetalSiteAnalysis] {
        var results: [MetalSiteAnalysis] = []
        let boxMin = pocket.map { $0.center - $0.size - SIMD3<Float>(repeating: 2.0) }
        let boxMax = pocket.map { $0.center + $0.size + SIMD3<Float>(repeating: 2.0) }

        var nextID = 0
        for (mIdx, atom) in proteinAtoms.enumerated() where ProteinPreparation.isStructuralMetalIon(atom) {
            let mPos = atom.position
            if let lo = boxMin, let hi = boxMax {
                guard mPos.x >= lo.x && mPos.x <= hi.x &&
                      mPos.y >= lo.y && mPos.y <= hi.y &&
                      mPos.z >= lo.z && mPos.z <= hi.z else { continue }
            }

            let optDist = optimalDistance(for: atom.element)
            let cutoff = optDist + 0.70

            // Find all non-water protein coordinating donor atoms (N, O, S)
            var coords: [(residueLabel: String, atomName: String, distance: Float, position: SIMD3<Float>)] = []
            for (j, other) in proteinAtoms.enumerated() where j != mIdx {
                guard !Residue.isWaterName(other.residueName),
                      other.element == .N || other.element == .O || other.element == .S else { continue }
                let d = simd_distance(mPos, other.position)
                if d >= 1.5 && d <= cutoff {
                    let label = "\(other.chainID):\(other.residueName)\(other.residueSeq)"
                    coords.append((label, other.name, d, other.position))
                }
            }
            coords.sort { $0.distance < $1.distance }

            let geom = preferredGeometry(for: atom.element, existingCount: coords.count)
            let observedDirs = coords.map { simd_normalize($0.position - mPos) }
            let vacantDirs = computeVacantDirections(
                observedDirs: observedDirs,
                geometry: geom,
                metalPos: mPos,
                optDist: optDist,
                proteinAtoms: proteinAtoms,
                metalIndex: mIdx
            )
            let vacantPoints = vacantDirs.map { mPos + $0 * optDist }

            results.append(MetalSiteAnalysis(
                id: nextID,
                atomIndex: mIdx,
                element: atom.element,
                chainID: atom.chainID,
                residueSeq: atom.residueSeq,
                position: mPos,
                optimalBondLength: optDist,
                geometry: geom,
                coordinatingAtoms: coords,
                vacantSites: vacantPoints
            ))
            nextID += 1
        }
        return results
    }

    /// Compute vacant coordination unit vectors by fitting the ideal polyhedron to `observedDirs`
    /// and rejecting directions sterically occluded by receptor atoms.
    private static func computeVacantDirections(
        observedDirs: [SIMD3<Float>],
        geometry: MetalCoordinationGeometry,
        metalPos: SIMD3<Float>,
        optDist: Float,
        proteinAtoms: [Atom],
        metalIndex: Int
    ) -> [SIMD3<Float>] {
        let template = idealDirections(for: geometry)
        guard !observedDirs.isEmpty else {
            return filterStericallyOpen(template, metalPos: metalPos, optDist: optDist, proteinAtoms: proteinAtoms, metalIndex: metalIndex)
        }

        // Special closed-form tetrahedral completion for 3 coordinating ligands (e.g., Zn(His)3 in carbonic anhydrase / MMPs):
        if geometry == .tetrahedral && observedDirs.count == 3 {
            let sum = observedDirs[0] + observedDirs[1] + observedDirs[2]
            if simd_length(sum) > 0.15 {
                let fourth = simd_normalize(-sum)
                return filterStericallyOpen([fourth], metalPos: metalPos, optDist: optDist, proteinAtoms: proteinAtoms, metalIndex: metalIndex)
            }
        }

        // Fit ideal polyhedron orientation via Horn/Kabsch on up to 3 observed vectors.
        let k = min(observedDirs.count, min(3, template.count))
        var bestRot = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var bestScore: Float = -Float.greatestFiniteMagnitude

        // Try alignments of the first k observed directions against candidate subsets of template vertices.
        let obsSub = Array(observedDirs.prefix(k))
        let nT = template.count
        if k == 1 {
            bestRot = simd_quatf(from: template[0], to: obsSub[0])
        } else if k == 2 {
            for a in 0..<nT {
                for b in 0..<nT where b != a {
                    if let align = TriangleMatcher.kabschAlignment(source: [template[a], template[b]], target: obsSub) {
                        let s = scorePolyhedronFit(template: template, rot: align.rotation, observed: observedDirs)
                        if s > bestScore { bestScore = s; bestRot = align.rotation }
                    }
                }
            }
        } else {
            for a in 0..<nT {
                for b in 0..<nT where b != a {
                    for c in 0..<nT where c != a && c != b {
                        if let align = TriangleMatcher.kabschAlignment(source: [template[a], template[b], template[c]], target: obsSub) {
                            let s = scorePolyhedronFit(template: template, rot: align.rotation, observed: observedDirs)
                            if s > bestScore { bestScore = s; bestRot = align.rotation }
                        }
                    }
                }
            }
        }

        // Collect rotated template vertices that are NOT within 42° (cos > 0.74) of an observed ligand.
        var vacant: [SIMD3<Float>] = []
        for v in template {
            let rv = simd_normalize(bestRot.act(v))
            let occupied = observedDirs.contains { simd_dot(rv, $0) > 0.74 }
            if !occupied {
                vacant.append(rv)
            }
        }

        return filterStericallyOpen(vacant, metalPos: metalPos, optDist: optDist, proteinAtoms: proteinAtoms, metalIndex: metalIndex)
    }

    private static func scorePolyhedronFit(
        template: [SIMD3<Float>],
        rot: simd_quatf,
        observed: [SIMD3<Float>]
    ) -> Float {
        var total: Float = 0
        for obs in observed {
            var bestDot: Float = -1
            for v in template {
                let d = simd_dot(rot.act(v), obs)
                if d > bestDot { bestDot = d }
            }
            total += bestDot
        }
        return total
    }

    private static func filterStericallyOpen(
        _ dirs: [SIMD3<Float>],
        metalPos: SIMD3<Float>,
        optDist: Float,
        proteinAtoms: [Atom],
        metalIndex: Int
    ) -> [SIMD3<Float>] {
        dirs.filter { dir in
            let pt = metalPos + dir * optDist
            for (idx, a) in proteinAtoms.enumerated() where idx != metalIndex && a.element != .H && !Residue.isWaterName(a.residueName) {
                if simd_distance_squared(pt, a.position) < 2.1 * 2.1 {
                    return false
                }
            }
            return true
        }
    }
}
