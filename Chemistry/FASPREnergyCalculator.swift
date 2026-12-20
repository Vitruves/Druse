// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// FASPREnergyCalculator.swift — FASPR energy computation orchestrator
//
// Computes self-energy (rotamer vs backbone + fixed sidechains) and pair-energy
// (rotamer vs rotamer) for sidechain packing, following FASPR's energy model:
//   - CHARMM19 VDW with the H-bond / S-S equilibrium-distance override
//   - sidechain–backbone and sidechain–sidechain H-bond and S-S bond terms
//   - rotamer preference from the Dunbrack probability
//   - self-energy pruning (SEC_CUT) before preference/fixed-sidechain terms
//
// VDW pairs whose equilibrium distance can never be overridden (at least one
// atom is non-polar) are evaluated on the GPU via FASPRMetalAccelerator; all
// pairs involving two override-capable atoms, and all polar terms, run on CPU.
//
// Translated from FASPR (Huang 2020, MIT License):
//   temp/FASPR/src/SelfEnergy.cpp
//   temp/FASPR/src/PairEnergy.cpp
// ============================================================================

import Foundation
import Metal
import simd

// MARK: - Site Representation

/// A packing site: one residue that needs sidechain optimization.
struct FASPRSite {
    let siteIndex: Int              // index in the global site array
    let residueType: Character      // one-letter code
    let backbone: [SIMD3<Float>]    // [N, CA, C, O, CB] positions (CB absent for Gly / missing)
    let atomParams: [(radius: Float, depth: Float)]  // VDW params per atom
    let atomTypeIndices: [Int]      // 1-based FASPR atom type per atom
    let isVariable: Bool            // rotamers come from the library (site is being repacked)
    let rotamerProbs: [Float]       // probability per rotamer
    let maxProb: Float              // max probability over the library rotamers
    let rotamerCoords: [[SIMD3<Float>]]  // [rot][atomIdx] sidechain atoms beyond CB, topology order

    var nrots: Int { rotamerCoords.count }

    /// Copy of this site restricted to the given rotamer indices.
    func keepingRotamers(_ keep: [Int]) -> FASPRSite {
        FASPRSite(
            siteIndex: siteIndex, residueType: residueType, backbone: backbone,
            atomParams: atomParams, atomTypeIndices: atomTypeIndices, isVariable: isVariable,
            rotamerProbs: keep.map { rotamerProbs[$0] }, maxProb: maxProb,
            rotamerCoords: keep.map { rotamerCoords[$0] })
    }

    /// Residue types with sidechain H-bond or S-S terms in FASPR.
    private static let polarTypes: Set<Character> = ["C", "D", "E", "H", "K", "N", "Q", "R", "S", "T", "W", "Y"]

    /// Whether rotamer `r` takes part in polar terms: polar residue type with a
    /// backbone including CB and a complete sidechain (the terms index both).
    func polarReady(rotamer r: Int) -> Bool {
        Self.polarTypes.contains(residueType)
            && backbone.count >= 5
            && rotamerCoords[r].count >= (FASPRVDWParameters.sidechainAtomCount[residueType] ?? Int.max)
    }
}

// MARK: - Energy Calculator

final class FASPREnergyCalculator {

    /// Self-energy window above the per-site minimum kept before search (FASPR SEC_CUT).
    private static let selfEnergyCut: Float = 15.0

    let accelerator: FASPRMetalAccelerator?

    init(device: MTLDevice?) {
        if let device = device {
            accelerator = FASPRMetalAccelerator(device: device)
        } else {
            accelerator = nil
        }
    }

    // MARK: - Per-site atom cache

    /// Flattened sidechain atoms of all rotamers of a site, split by whether the
    /// atom type can take part in a VDW equilibrium-distance override.
    private struct SiteAtoms {
        /// Non-polar sidechain atoms of every rotamer (GPU input) and their offsets.
        let nonpolarGPU: [FASPRGPUAtom]
        let nonpolarOffsets: [UInt32]
        /// All sidechain atoms of every rotamer (GPU input) and their offsets.
        let allGPU: [FASPRGPUAtom]
        let allOffsets: [UInt32]
        /// Pre-packed SoA arrays for 4-wide NEON VDW loops (avoids repacking per site pair).
        let allX: [Float]
        let allY: [Float]
        let allZ: [Float]
        let allRad: [Float]
        let allDep: [Float]
        let allType: [Int32]
        /// Per-rotamer `FASPRSite.polarReady`.
        let polarReady: [Bool]

        init(site: FASPRSite) {
            polarReady = (0..<site.nrots).map { site.polarReady(rotamer: $0) }
            var nonpolar: [FASPRGPUAtom] = []
            var nonpolarOff: [UInt32] = [0]
            var all: [FASPRGPUAtom] = []
            var allOff: [UInt32] = [0]
            var sx: [Float] = [], sy: [Float] = [], sz: [Float] = []
            var sRad: [Float] = [], sDep: [Float] = [], sType: [Int32] = []
            for coords in site.rotamerCoords {
                for k in 0..<coords.count where k + 5 < site.atomParams.count {
                    let pos = coords[k]
                    let rad = site.atomParams[k + 5].radius
                    let dep = site.atomParams[k + 5].depth
                    let tIdx = site.atomTypeIndices[k + 5]
                    let atom = FASPRGPUAtom(
                        position: pos,
                        radius: rad,
                        depth: dep,
                        atomTypeIdx: UInt32(tIdx),
                        _pad0: 0)
                    all.append(atom)
                    sx.append(pos.x); sy.append(pos.y); sz.append(pos.z)
                    sRad.append(rad); sDep.append(dep); sType.append(Int32(tIdx))
                    if !FASPRVDWParameters.hasDistanceOverride(tIdx) {
                        nonpolar.append(atom)
                    }
                }
                allOff.append(UInt32(all.count))
                nonpolarOff.append(UInt32(nonpolar.count))
            }
            nonpolarGPU = nonpolar
            nonpolarOffsets = nonpolarOff
            allGPU = all
            allOffsets = allOff
            allX = sx; allY = sy; allZ = sz
            allRad = sRad; allDep = sDep; allType = sType
        }
    }

    // MARK: - Self-Energy (backbone part)

    /// Build neighbour backbone atoms (N, CA, C, O and CB for non-Gly) for a site.
    private func buildNeighborBackboneEnv(allSites: [FASPRSite], neighbors: [Int]) -> [FASPRGPUAtom] {
        var env: [FASPRGPUAtom] = []
        for nb in neighbors {
            let neighbor = allSites[nb]
            let n = min(neighbor.residueType == "G" ? 4 : 5, neighbor.backbone.count, neighbor.atomParams.count)
            for j in 0..<n {
                env.append(FASPRGPUAtom(
                    position: neighbor.backbone[j],
                    radius: neighbor.atomParams[j].radius,
                    depth: neighbor.atomParams[j].depth,
                    atomTypeIdx: UInt32(neighbor.atomTypeIndices[j]),
                    _pad0: 0))
            }
        }
        return env
    }

    /// Sidechain vs. own backbone, neighbour backbones, and sidechain–backbone H-bonds.
    /// Translated from SelfEnergy::EnergySidechainAndBackbone().
    private func sidechainBackboneEnergy(
        site: FASPRSite,
        cache: SiteAtoms,
        allSites: [FASPRSite],
        neighbors: [Int],
        env: [FASPRGPUAtom],
        precomputedVDW: [Float]? = nil
    ) -> [Float] {
        var energies = [Float](repeating: 0, count: site.nrots)
        let types = site.atomTypeIndices
        let params = site.atomParams

        // Residue-internal energy: own N, CA, C, O vs. sidechain atoms beyond CG
        // (CG is 1-3 to CA and is excluded, as in FASPR: j < 4, k >= 6).
        let ownBB = min(4, site.backbone.count)
        for r in 0..<site.nrots {
            let sc = site.rotamerCoords[r]
            var e: Float = 0
            for k in 1..<max(1, sc.count) where k + 5 < params.count {
                for j in 0..<ownBB {
                    e += FASPRVDWParameters.pairVDW(
                        sc[k], types[k + 5], params[k + 5].radius, params[k + 5].depth,
                        site.backbone[j], types[j], params[j].radius, params[j].depth)
                }
            }
            energies[r] = e
        }

        if !env.isEmpty {
            // Non-polar sidechain atoms never trigger the distance override: GPU-eligible.
            var gpuDone = false
            if let vdw = precomputedVDW, vdw.count == site.nrots {
                for r in 0..<site.nrots { energies[r] += vdw[r] }
                gpuDone = true
            } else if let accel = accelerator, site.nrots >= 4, !cache.nonpolarGPU.isEmpty,
                      let vdw = accel.computeSelfVDW(
                          rotamerAtoms: cache.nonpolarGPU, backboneAtoms: env,
                          rotamerOffsets: cache.nonpolarOffsets, rotamerCount: site.nrots) {
                for r in 0..<site.nrots { energies[r] += vdw[r] }
                gpuDone = true
            }

            // Pack environment backbone atoms into SoA once; reuse pre-packed sidechain SoA.
            let nEnv = env.count
            var bx = [Float](repeating: 0, count: nEnv), by = [Float](repeating: 0, count: nEnv), bz = [Float](repeating: 0, count: nEnv)
            var bRad = [Float](repeating: 0, count: nEnv), bDep = [Float](repeating: 0, count: nEnv), bType = [Int32](repeating: 0, count: nEnv)
            for idx in 0..<nEnv {
                let b = env[idx]
                bx[idx] = b.position.x; by[idx] = b.position.y; bz[idx] = b.position.z
                bRad[idx] = b.radius; bDep[idx] = b.depth; bType[idx] = Int32(b.atomTypeIdx)
            }
            let onlyOvr: Int32 = gpuDone ? 1 : 0
            cache.allX.withUnsafeBufferPointer { axP in cache.allY.withUnsafeBufferPointer { ayP in cache.allZ.withUnsafeBufferPointer { azP in
                cache.allRad.withUnsafeBufferPointer { arP in cache.allDep.withUnsafeBufferPointer { adP in cache.allType.withUnsafeBufferPointer { atP in
                    for r in 0..<site.nrots {
                        let start = Int(cache.allOffsets[r])
                        let cnt = Int(cache.allOffsets[r + 1]) - start
                        guard cnt > 0 else { continue }
                        energies[r] += druse_neon_faspr_vdw_pair_sum(
                            axP.baseAddress! + start, ayP.baseAddress! + start, azP.baseAddress! + start,
                            arP.baseAddress! + start, adP.baseAddress! + start, atP.baseAddress! + start, cnt,
                            bx, by, bz, bRad, bDep, bType, nEnv, onlyOvr
                        )
                    }
                }}}
            }}}
        }

        // Sidechain–backbone H-bonds (skipped for sequence neighbours).
        for nb in neighbors {
            let neighbor = allSites[nb]
            guard abs(site.siteIndex - neighbor.siteIndex) > 1, neighbor.backbone.count >= 4 else { continue }
            for r in 0..<site.nrots where cache.polarReady[r] {
                energies[r] += FASPRVDWParameters.polarSidechainBackbone(
                    t1: site.residueType, b1: site.backbone,
                    s1: site.rotamerCoords[r], b2: neighbor.backbone)
            }
        }

        return energies
    }

    // MARK: - Fixed-sidechain contribution

    /// Rotamer sidechain vs. sidechains of fixed (single-rotamer) neighbours.
    /// Translated from SelfEnergy::EnergyRotamerSidechainAndFixedSidechain().
    private func fixedSidechainEnergy(
        site: FASPRSite,
        fixed: FASPRSite,
        energies: inout [Float]
    ) {
        let fixedSC = fixed.rotamerCoords[0]
        let fixedPolar = fixed.polarReady(rotamer: 0)
        for r in 0..<site.nrots {
            let sc = site.rotamerCoords[r]
            var e: Float = 0
            for k in 0..<sc.count where k + 5 < site.atomParams.count {
                for l in 0..<fixedSC.count where l + 5 < fixed.atomParams.count {
                    e += FASPRVDWParameters.pairVDW(
                        sc[k], site.atomTypeIndices[k + 5],
                        site.atomParams[k + 5].radius, site.atomParams[k + 5].depth,
                        fixedSC[l], fixed.atomTypeIndices[l + 5],
                        fixed.atomParams[l + 5].radius, fixed.atomParams[l + 5].depth)
                }
            }
            if fixedPolar && site.polarReady(rotamer: r) {
                e += FASPRVDWParameters.polarSidechainSidechain(
                    t1: site.residueType, b1: site.backbone, s1: sc,
                    t2: fixed.residueType, b2: fixed.backbone, s2: fixedSC)
            }
            energies[r] += e
        }
    }

    // MARK: - Pair-Energy

    /// Compute pair-energy between rotamers of two sites (VDW + polar terms).
    /// Returns nil when every entry is zero (no interaction), as FASPR does.
    /// Translated from PairEnergy::EnergyRotamerSidechainAndRotamerSidechain().
    private func computePairEnergy(
        site1: FASPRSite, cache1: SiteAtoms,
        site2: FASPRSite, cache2: SiteAtoms,
        precomputedVDW: [Float]? = nil
    ) -> [[Float]]? {
        let n1 = site1.nrots
        let n2 = site2.nrots
        var result = [[Float]](repeating: [Float](repeating: 0, count: n2), count: n1)

        // Pairs with a non-polar atom on site 1 are override-free: GPU-eligible.
        var gpuDone = false
        if let flat = precomputedVDW, flat.count == n1 * n2 {
            for r1 in 0..<n1 {
                for r2 in 0..<n2 { result[r1][r2] = flat[r1 * n2 + r2] }
            }
            gpuDone = true
        } else if let accel = accelerator, n1 * n2 >= 8, !cache1.nonpolarGPU.isEmpty, !cache2.allGPU.isEmpty,
                  let flat = accel.computePairVDW(
                      site1Atoms: cache1.nonpolarGPU, site2Atoms: cache2.allGPU,
                      offsets1: cache1.nonpolarOffsets, offsets2: cache2.allOffsets,
                      rot1Count: n1, rot2Count: n2) {
            for r1 in 0..<n1 {
                for r2 in 0..<n2 { result[r1][r2] = flat[r1 * n2 + r2] }
            }
            gpuDone = true
        }

        let onlyOvr: Int32 = gpuDone ? 1 : 0

        cache1.allX.withUnsafeBufferPointer { x1P in cache1.allY.withUnsafeBufferPointer { y1P in cache1.allZ.withUnsafeBufferPointer { z1P in
        cache1.allRad.withUnsafeBufferPointer { r1P in cache1.allDep.withUnsafeBufferPointer { d1P in cache1.allType.withUnsafeBufferPointer { t1P in
        cache2.allX.withUnsafeBufferPointer { x2P in cache2.allY.withUnsafeBufferPointer { y2P in cache2.allZ.withUnsafeBufferPointer { z2P in
        cache2.allRad.withUnsafeBufferPointer { r2P in cache2.allDep.withUnsafeBufferPointer { d2P in cache2.allType.withUnsafeBufferPointer { t2P in
            for r1 in 0..<n1 {
                let s1Start = Int(cache1.allOffsets[r1])
                let s1Cnt = Int(cache1.allOffsets[r1 + 1]) - s1Start
                for r2 in 0..<n2 {
                    let s2Start = Int(cache2.allOffsets[r2])
                    let s2Cnt = Int(cache2.allOffsets[r2 + 1]) - s2Start
                    var e: Float = 0
                    if s1Cnt > 0 && s2Cnt > 0 {
                        e = druse_neon_faspr_vdw_pair_sum(
                            x1P.baseAddress! + s1Start, y1P.baseAddress! + s1Start, z1P.baseAddress! + s1Start,
                            r1P.baseAddress! + s1Start, d1P.baseAddress! + s1Start, t1P.baseAddress! + s1Start, s1Cnt,
                            x2P.baseAddress! + s2Start, y2P.baseAddress! + s2Start, z2P.baseAddress! + s2Start,
                            r2P.baseAddress! + s2Start, d2P.baseAddress! + s2Start, t2P.baseAddress! + s2Start, s2Cnt,
                            onlyOvr
                        )
                    }
                    if cache1.polarReady[r1] && cache2.polarReady[r2] {
                        e += FASPRVDWParameters.polarSidechainSidechain(
                            t1: site1.residueType, b1: site1.backbone, s1: site1.rotamerCoords[r1],
                            t2: site2.residueType, b2: site2.backbone, s2: site2.rotamerCoords[r2])
                    }
                    result[r1][r2] += e
                }
            }
        }}}}}}}}}}}}

        return result.contains(where: { row in row.contains { $0 != 0 } }) ? result : nil
    }

    // MARK: - Full Pipeline

    /// Compute all self-energies and pair-energies for the packing problem.
    ///
    /// Follows SelfEnergy::CalcSelfEnergy(): rotamers whose sidechain–backbone
    /// energy exceeds the site minimum by more than SEC_CUT are removed from
    /// `sites` (a site left with one rotamer becomes fixed), then rotamer
    /// preference and fixed-sidechain interactions are added.
    func computeAllEnergies(
        sites: inout [FASPRSite],
        conMap: [[Int]]
    ) -> (selfEnergies: [[Float]], pairEnergies: [Int: [Int: [[Float]]]]) {
        let nSites = sites.count
        var selfEnergies = [[Float]](repeating: [], count: nSites)

        // 1. Sidechain vs. backbone energy (batched GPU self-VDW), then SEC_CUT pruning.
        let variableIndices = (0..<nSites).filter { sites[$0].nrots >= 2 }
        var initialCaches: [Int: SiteAtoms] = [:]
        var envs: [Int: [FASPRGPUAtom]] = [:]
        var selfBatchSiteIds: [Int] = []
        var selfBatchJobs: [FASPRMetalAccelerator.SelfVDWJob] = []

        for i in variableIndices {
            let cache = SiteAtoms(site: sites[i])
            let env = buildNeighborBackboneEnv(allSites: sites, neighbors: conMap[i])
            initialCaches[i] = cache
            envs[i] = env
            if accelerator != nil, sites[i].nrots >= 4, !cache.nonpolarGPU.isEmpty, !env.isEmpty {
                selfBatchSiteIds.append(i)
                selfBatchJobs.append(FASPRMetalAccelerator.SelfVDWJob(
                    rotamerAtoms: cache.nonpolarGPU,
                    backboneAtoms: env,
                    rotamerOffsets: cache.nonpolarOffsets,
                    rotamerCount: sites[i].nrots
                ))
            }
        }

        var precomputedSelfVDW: [Int: [Float]] = [:]
        if let accel = accelerator, !selfBatchJobs.isEmpty,
           let batchResults = accel.computeSelfVDWBatch(jobs: selfBatchJobs),
           batchResults.count == selfBatchSiteIds.count {
            for (idx, siteId) in selfBatchSiteIds.enumerated() {
                precomputedSelfVDW[siteId] = batchResults[idx]
            }
        }

        for i in variableIndices {
            guard let cache = initialCaches[i], let env = envs[i] else { continue }
            let e = sidechainBackboneEnergy(
                site: sites[i], cache: cache,
                allSites: sites, neighbors: conMap[i],
                env: env, precomputedVDW: precomputedSelfVDW[i])
            let emin = e.min() ?? 0
            let keep = e.indices.filter { e[$0] <= emin + Self.selfEnergyCut }
            if keep.count < e.count {
                sites[i] = sites[i].keepingRotamers(keep)
                selfEnergies[i] = keep.map { e[$0] }
            } else {
                selfEnergies[i] = e
            }
        }

        // 2. Rotamer preference + interactions with fixed sidechains.
        for i in 0..<nSites where sites[i].nrots >= 2 {
            let site = sites[i]
            for r in 0..<site.nrots {
                selfEnergies[i][r] += FASPRVDWParameters.rotamerPreferenceEnergy(
                    probability: site.rotamerProbs[r],
                    maxProbability: site.maxProb,
                    residueType: site.residueType)
            }
            for j in conMap[i] where sites[j].nrots == 1 {
                fixedSidechainEnergy(site: site, fixed: sites[j], energies: &selfEnergies[i])
            }
        }

        // 3. Pair energies between variable neighbours (batched GPU pair-VDW).
        let caches: [SiteAtoms?] = sites.map { $0.nrots >= 2 ? SiteAtoms(site: $0) : nil }
        var pairSpecs: [(i: Int, j: Int)] = []
        var pairBatchIndices: [Int] = []
        var pairBatchJobs: [FASPRMetalAccelerator.PairVDWJob] = []

        for i in 0..<nSites {
            guard let cacheI = caches[i] else { continue }
            for j in conMap[i] where j > i {
                guard let cacheJ = caches[j] else { continue }
                let specIdx = pairSpecs.count
                pairSpecs.append((i, j))
                if accelerator != nil,
                   sites[i].nrots * sites[j].nrots >= 8,
                   !cacheI.nonpolarGPU.isEmpty, !cacheJ.allGPU.isEmpty {
                    pairBatchIndices.append(specIdx)
                    pairBatchJobs.append(FASPRMetalAccelerator.PairVDWJob(
                        site1Atoms: cacheI.nonpolarGPU,
                        site2Atoms: cacheJ.allGPU,
                        offsets1: cacheI.nonpolarOffsets,
                        offsets2: cacheJ.allOffsets,
                        rot1Count: sites[i].nrots,
                        rot2Count: sites[j].nrots
                    ))
                }
            }
        }

        var precomputedPairVDW: [Int: [Float]] = [:]
        if let accel = accelerator, !pairBatchJobs.isEmpty,
           let batchResults = accel.computePairVDWBatch(jobs: pairBatchJobs),
           batchResults.count == pairBatchIndices.count {
            for (idx, specIdx) in pairBatchIndices.enumerated() {
                precomputedPairVDW[specIdx] = batchResults[idx]
            }
        }

        var pairEnergies: [Int: [Int: [[Float]]]] = [:]
        for (specIdx, spec) in pairSpecs.enumerated() {
            let i = spec.i, j = spec.j
            guard let cacheI = caches[i], let cacheJ = caches[j],
                  let pairE = computePairEnergy(
                      site1: sites[i], cache1: cacheI,
                      site2: sites[j], cache2: cacheJ,
                      precomputedVDW: precomputedPairVDW[specIdx])
            else { continue }
            pairEnergies[i, default: [:]][j] = pairE
            var transposed = [[Float]](repeating: [Float](repeating: 0, count: sites[i].nrots),
                                       count: sites[j].nrots)
            for r1 in 0..<sites[i].nrots {
                for r2 in 0..<sites[j].nrots {
                    transposed[r2][r1] = pairE[r1][r2]
                }
            }
            pairEnergies[j, default: [:]][i] = transposed
        }

        return (selfEnergies, pairEnergies)
    }
}

// MARK: - GPU Atom Type (bridge to Metal)

/// FASPRGPUAtom layout matching ShaderTypes.h.
/// This struct must be exactly 32 bytes to match the Metal shader layout.
struct FASPRGPUAtom {
    var position: SIMD3<Float>
    var radius: Float
    var depth: Float
    var atomTypeIdx: UInt32
    var _pad0: UInt32
}
