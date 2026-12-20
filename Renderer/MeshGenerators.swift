// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// MARK: - Secondary Structure Colors

private let helixColor  = SIMD4<Float>(0.90, 0.20, 0.30, 1.0)
private let sheetColor  = SIMD4<Float>(0.95, 0.85, 0.15, 1.0)
private let coilColor   = SIMD4<Float>(0.55, 0.55, 0.55, 1.0)
private let turnColor   = SIMD4<Float>(0.30, 0.80, 0.90, 1.0)

// MARK: - Ribbon Generator

enum RibbonMeshGenerator {

    static let subdivisionsPerResidue: Int = 10
    static let radialSegments: Int = 8
    /// Consecutive Cα atoms farther apart than this belong to different backbone
    /// segments (trans peptide Cα–Cα ≈ 3.8 Å; same cutoff as Biopython's CaPPBuilder).
    static let chainBreakCADistance: Float = 4.3

    struct CrossSection {
        var width: Float
        var height: Float
    }

    static func crossSection(for ss: SecondaryStructure) -> CrossSection {
        switch ss {
        case .helix: CrossSection(width: 2.0, height: 0.4)
        case .sheet: CrossSection(width: 2.0, height: 0.2)
        case .coil:  CrossSection(width: 0.3, height: 0.3)
        case .turn:  CrossSection(width: 0.3, height: 0.3)
        }
    }

    static func color(for ss: SecondaryStructure) -> SIMD4<Float> {
        switch ss {
        case .helix: helixColor
        case .sheet: sheetColor
        case .coil:  coilColor
        case .turn:  turnColor
        }
    }

    /// Generate a proper ribbon mesh from Cα positions and SS assignments (C + ARM64 NEON).
    static func generate(
        caPositions: [SIMD3<Float>],
        ssAssignments: [SecondaryStructure],
        selectedResidues: [Bool] = []
    ) -> (vertices: [RibbonVertex], indices: [UInt32]) {
        let n = caPositions.count
        guard n >= 2, ssAssignments.count == n else { return ([], []) }

        let subs = subdivisionsPerResidue
        let radialSegs = radialSegments
        let splineCount = (n - 1) * subs + 1
        let ringSize = radialSegs + 1
        let vertexCount = splineCount * ringSize
        let indexCount = (splineCount - 1) * radialSegs * 6

        var caXYZ = [Float](repeating: 0, count: n * 3)
        var ssBytes = [UInt8](repeating: 0, count: n)
        for i in 0..<n {
            let p = caPositions[i]
            caXYZ[3 * i]     = p.x
            caXYZ[3 * i + 1] = p.y
            caXYZ[3 * i + 2] = p.z
            switch ssAssignments[i] {
            case .coil:  ssBytes[i] = 0
            case .helix: ssBytes[i] = 1
            case .sheet: ssBytes[i] = 2
            case .turn:  ssBytes[i] = 3
            }
        }

        let hasSel = selectedResidues.count == n
        var selBytes = hasSel ? selectedResidues.map { UInt8($0 ? 1 : 0) } : []

        var vertices = [RibbonVertex]()
        var indices = [UInt32]()

        vertices = Array(unsafeUninitializedCapacity: vertexCount) { vBuf, vCount in
            indices = Array(unsafeUninitializedCapacity: indexCount) { iBuf, iCount in
                let written = caXYZ.withUnsafeBufferPointer { caPtr in
                    ssBytes.withUnsafeBufferPointer { ssPtr in
                        if hasSel {
                            return selBytes.withUnsafeBufferPointer { selPtr in
                                druse_neon_generate_ribbon(
                                    caPtr.baseAddress,
                                    ssPtr.baseAddress,
                                    selPtr.baseAddress,
                                    n,
                                    Int32(subs),
                                    Int32(radialSegs),
                                    vBuf.baseAddress,
                                    iBuf.baseAddress
                                )
                            }
                        } else {
                            return druse_neon_generate_ribbon(
                                caPtr.baseAddress,
                                ssPtr.baseAddress,
                                nil,
                                n,
                                Int32(subs),
                                Int32(radialSegs),
                                vBuf.baseAddress,
                                iBuf.baseAddress
                            )
                        }
                    }
                }
                vCount = written
                iCount = written > 0 ? indexCount : 0
            }
        }

        return (vertices, indices)
    }

    /// Generate ribbon mesh for all chains of a molecule using its SS assignments.
    /// When `chainColorMap` is non-empty, each chain is colored by its map entry
    /// instead of using secondary-structure-based colors.
    @MainActor
    static func generateForMolecule(
        _ molecule: Molecule,
        chainColorMap: [String: SIMD3<Float>] = [:],
        selectedResidueKeys: Set<String> = []
    ) -> (vertices: [RibbonVertex], indices: [UInt32]) {
        var allVertices: [RibbonVertex] = []
        var allIndices: [UInt32] = []

        // Single-pass O(N) bucketing of protein Cα atoms and SS intervals by chain ID.
        var caByChain: [String: [(offset: Int, atom: Atom)]] = [:]
        for (idx, atom) in molecule.atoms.enumerated() where atom.element == .C {
            if atom.name == "CA" || atom.name.trimmingCharacters(in: .whitespaces) == "CA" {
                caByChain[atom.chainID, default: []].append((idx, atom))
            }
        }
        var ssByChain: [String: [(start: Int, end: Int, type: SecondaryStructure, chain: String)]] = [:]
        for ssa in molecule.secondaryStructureAssignments {
            ssByChain[ssa.chain, default: []].append(ssa)
        }

        for chain in molecule.chains {
            guard chain.type == .protein else { continue }
            guard let rawCAs = caByChain[chain.id], rawCAs.count >= 2 else { continue }

            // Keep only the first alternate location per residue, in residue order.
            var seenResidues = Set<String>()
            seenResidues.reserveCapacity(rawCAs.count)
            let caAtoms = rawCAs
                .sorted { ($0.atom.residueSeq, $0.offset) < ($1.atom.residueSeq, $1.offset) }
                .map(\.atom)
                .filter { seenResidues.insert("\($0.residueSeq)|\($0.insertionCode)").inserted }

            guard caAtoms.count >= 2 else { continue }

            // Build SS assignments per Cα using only this chain's intervals.
            let chainSS = ssByChain[chain.id] ?? []
            let ssAssignments: [SecondaryStructure] = caAtoms.map { atom in
                for ssa in chainSS where atom.residueSeq >= ssa.start && atom.residueSeq <= ssa.end {
                    return ssa.type
                }
                return .coil
            }

            let selectedResidues = caAtoms.map { atom in
                selectedResidueKeys.contains("\(atom.chainID)|\(atom.residueSeq)")
            }

            // Split at chain breaks so the tube is not drawn straight through missing residues.
            var segmentStart = 0
            for i in 1...caAtoms.count {
                let isBreak = i == caAtoms.count
                    || simd_distance(caAtoms[i - 1].position, caAtoms[i].position) > chainBreakCADistance
                guard isBreak else { continue }
                let range = segmentStart..<i
                segmentStart = i
                guard range.count >= 2 else { continue }

                let (verts, idxs) = generate(
                    caPositions: caAtoms[range].map(\.position),
                    ssAssignments: Array(ssAssignments[range]),
                    selectedResidues: Array(selectedResidues[range])
                )

                // Override vertex colors with per-chain color when chain coloring is active
                var finalVerts = verts
                if let chainColor = chainColorMap[chain.id] {
                    let color4 = SIMD4<Float>(chainColor.x, chainColor.y, chainColor.z, 1.0)
                    for v in finalVerts.indices {
                        finalVerts[v].color = color4
                    }
                }

                // Offset indices in-place without allocating a temporary mapped array
                let vertexOffset = UInt32(allVertices.count)
                allVertices.append(contentsOf: finalVerts)
                allIndices.reserveCapacity(allIndices.count + idxs.count)
                for idx in idxs {
                    allIndices.append(idx &+ vertexOffset)
                }
            }
        }

        return (allVertices, allIndices)
    }
}
