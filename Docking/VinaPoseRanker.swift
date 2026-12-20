// SPDX-License-Identifier: Apache-2.0

import Foundation
@preconcurrency import Metal
import simd

/// Orders candidate poses of one ligand in a known binding site. The score is a
/// relative cost within this population, never an affinity or a Vina energy.
@MainActor
final class VinaPoseRanker {
    private let device: MTLDevice
    private let receptor, contacts, geometry, rank: MTLComputePipelineState
    private var proteinBuf, rangesBuf, positionsBuf, ligandBuf, energiesBuf, outputBuf: MTLBuffer?
    private var directionsBuf, correctionsBuf, termsBuf: MTLBuffer?

    private func ensureBuffer(_ slot: inout MTLBuffer?, minBytes: Int, options: MTLResourceOptions) -> MTLBuffer? {
        let needed = max(minBytes, 64)
        if let existing = slot, existing.length >= needed { return existing }
        let grown = max(needed, (slot?.length ?? 0) * 2)
        let buf = device.makeBuffer(length: grown, options: options)
        slot = buf
        return buf
    }

    private func uploadInto<T>(_ slot: inout MTLBuffer?, _ values: [T]) -> MTLBuffer? {
        let bytes = values.count * MemoryLayout<T>.stride
        guard let buf = ensureBuffer(&slot, minBytes: bytes, options: .storageModeShared) else { return nil }
        if bytes > 0 {
            values.withUnsafeBytes { raw in
                if let start = raw.baseAddress { memcpy(buf.contents(), start, bytes) }
            }
        }
        return buf
    }

    init?(device: MTLDevice, library: MTLLibrary) {
        func pipeline(_ name: String) -> MTLComputePipelineState? {
            guard let function = library.makeFunction(name: name),
                  let state = try? device.makeComputePipelineState(function: function),
                  state.threadExecutionWidth == 32, state.maxTotalThreadsPerThreadgroup >= 32
            else { return nil }
            return state
        }

        guard MemoryLayout<VinaSiteReceptor>.stride == 32, MemoryLayout<VinaSiteLigand>.stride == 32,
              MemoryLayout<VinaSiteParams>.stride == 20,
              let receptor = pipeline("vinaSiteReceptor"), let contacts = pipeline("vinaSiteContacts"),
              let geometry = pipeline("vinaSiteGeometry"),
              let rank = pipeline("vinaSiteRank") else { return nil }
        self.device = device
        self.receptor = receptor
        self.contacts = contacts
        self.geometry = geometry
        self.rank = rank
    }

    static func ligandAtoms(_ molecule: Molecule) -> [VinaSiteLigand]? {
        // V2000 uses three columns for each count. Keep explicit hydrogens for
        // RDKit, then build masks in exactly the order used by docked poses.
        guard molecule.atoms.count <= 999, molecule.bonds.count <= 999,
              molecule.bonds.allSatisfy({ molecule.atoms.indices.contains($0.atomIndex1)
                  && molecule.atoms.indices.contains($0.atomIndex2) && $0.atomIndex1 != $0.atomIndex2 })
        else { return nil }
        let (atoms, bonds) = SDFWriter.heavyAtomTemplate(molecule)
        let n = atoms.count
        guard (1...128).contains(n) else { return nil }
        let block = SDFWriter.molBlock(name: "Ligand", atoms: molecule.atoms, bonds: molecule.bonds)
        guard let info = RDKitBridge.heavyAtomInfo(molBlock: block, heavyCount: n),
              atoms.indices.allSatisfy({ atoms[$0].element.rawValue == Int(info[$0].atomicNumber) })
        else { return nil }

        var adjacent = [[Int]](repeating: [], count: n)
        var carbonyl = Set<Int>(), unsaturated = Set<Int>()
        for bond in bonds {
            let a = bond.atomIndex1, b = bond.atomIndex2
            adjacent[a].append(b)
            adjacent[b].append(a)
            if bond.order != .single {
                unsaturated.insert(a)
                unsaturated.insert(b)
            }
            if bond.order == .double {
                if atoms[a].element == .C && atoms[b].element == .O { carbonyl.insert(a) }
                if atoms[b].element == .C && atoms[a].element == .O { carbonyl.insert(b) }
            }
        }
        let carboxyl = Set(atoms.indices.filter { i in
            atoms[i].element == .C && adjacent[i].filter { atoms[$0].element == .O && adjacent[$0].count == 1 }.count >= 2
        })

        func mask(_ indices: some Sequence<Int>) -> SIMD4<UInt32> {
            var bits = SIMD4<UInt32>.zero
            for i in indices { bits[i / 32] |= 1 << (i % 32) }
            return bits
        }
        return atoms.indices.map { i in
            let atom = info[i], element = atoms[i].element, neighbors = adjacent[i]
            let polar = element == .N || element == .O
            let amide = element == .N && neighbors.contains(where: carbonyl.contains)
            let basic = element == .N && !amide && atom.aromatic == 0 && !unsaturated.contains(i) && neighbors.count <= 3
            let acidic = element == .O && (neighbors.contains(where: carboxyl.contains) ||
                (neighbors.count == 1 && [.P, .S].contains(atoms[neighbors[0]].element)))
            var flags: UInt32 = 0
            if polar && atom.hydrogens > 0 { flags |= VSR_DONOR }
            if polar && atom.formalCharge <= 0 && !amide && (element == .O || atom.hydrogens == 0) { flags |= VSR_ACCEPTOR }
            if polar { flags |= VSR_POLAR }
            if atom.formalCharge > 0 || basic { flags |= VSR_POSITIVE }
            if atom.formalCharge < 0 || acidic { flags |= VSR_NEGATIVE }

            return VinaSiteLigand(neighbors: mask(neighbors), flags: flags)
        }
    }

    private static func receptorFlags(_ atom: Atom) -> UInt32 {
        let name = atom.name
        let residue = ["HIE", "HID", "HIP", "HSD", "HSE", "HSP"].contains(atom.residueName) ? "HIS" : atom.residueName
        var flags: UInt32 = atom.isHetAtom ? VSR_HETERO : 0
        if (atom.element == .N && !(name == "N" && residue == "PRO")) || ["OG", "OG1", "OH"].contains(name) {
            flags |= VSR_DONOR
        }
        if atom.element == .O || (residue == "HIS" && ["ND1", "NE2"].contains(name)) { flags |= VSR_ACCEPTOR }
        if atom.element == .N || atom.element == .O { flags |= VSR_POLAR }
        if (["ASP", "GLU"].contains(residue) && atom.element == .O && name != "O") || name == "OXT" {
            flags |= VSR_NEGATIVE
        }
        if ["LYS", "ARG"].contains(residue) && atom.element == .N && name != "N" { flags |= VSR_POSITIVE }
        if [.Zn, .Fe, .Mn, .Mg, .Ca, .Cu, .Na, .Ni, .Co].contains(atom.element) { flags |= VSR_METAL }
        return flags
    }

    static func pocketAtoms(_ protein: [Atom], center: SIMD3<Float>, extent: Float)
        -> (atoms: [VinaSiteReceptor], ranges: [SIMD2<UInt32>])? {
        // All atoms within 11 Å of a candidate are needed. This also covers
        // the 5 Å contact shell plus its bond orientation neighbours. Keep
        // whole residues so the geometry kernel can compute their centroids.
        let cutoff = extent + 11
        var selected = Set<Atom.ResidueKey>()
        for atom in protein where atom.element != .H {
            let d2 = simd_distance_squared(atom.position, center)
            guard d2.isFinite else { return nil }
            if d2 < cutoff * cutoff && !Residue.isWaterName(atom.residueName) {
                selected.insert(Atom.ResidueKey(atom))
            }
        }
        var indices: [Atom.ResidueKey: Int] = [:]
        var groups: [[Atom]] = []
        var count = 0
        for atom in protein where atom.element != .H {
            let key = Atom.ResidueKey(atom)
            guard selected.contains(key) else { continue }
            count += 1
            guard count <= 8192 else { return nil }
            let i = indices[key] ?? groups.count
            if i == groups.count {
                indices[key] = i
                groups.append([])
            }
            groups[i].append(atom)
        }
        guard count > 0 else { return nil }
        var atoms = [VinaSiteReceptor](), ranges = [SIMD2<UInt32>]()
        atoms.reserveCapacity(count)
        for group in groups {
            let begin = atoms.count
            for atom in group {
                atoms.append(VinaSiteReceptor(position: atom.position - center, flags: receptorFlags(atom)))
            }
            ranges.append(SIMD2(UInt32(begin), UInt32(atoms.count)))
        }
        return (atoms, ranges)
    }

    func scores(for poses: [DockingResult], ligand: Molecule, protein: [Atom],
                center: SIMD3<Float>, queue: MTLCommandQueue) async -> [Float]? {
        guard (1...1024).contains(poses.count), let atoms = Self.ligandAtoms(ligand) else { return nil }
        let count = poses.count * atoms.count
        var xyz = [SIMD3<Float>]()
        xyz.reserveCapacity(count)
        var extent2: Float = 0
        let torsions = poses[0].pose.torsions.count
        for pose in poses {
            guard pose.transformedAtomPositions.count == atoms.count, pose.energy.isFinite,
                  pose.pose.torsions.count == torsions else { return nil }
            for position in pose.transformedAtomPositions {
                let p = position - center
                let d2 = simd_length_squared(p)
                guard d2.isFinite else { return nil }
                xyz.append(p)
                extent2 = max(extent2, d2)
            }
        }
        guard let pocket = Self.pocketAtoms(protein, center: center, extent: sqrt(extent2)) else { return nil }
        var params = VinaSiteParams(poseCount: UInt32(poses.count), ligandCount: UInt32(atoms.count),
                                    receptorCount: UInt32(pocket.atoms.count), residueCount: UInt32(pocket.ranges.count),
                                    normalization: 1 / (1 + DockingEngine.vinaRotEntropyWeight * Float(torsions)))
        guard let proteinBuffer = uploadInto(&proteinBuf, pocket.atoms),
              let ranges = uploadInto(&rangesBuf, pocket.ranges),
              let positions = uploadInto(&positionsBuf, xyz),
              let ligandBuffer = uploadInto(&ligandBuf, atoms),
              let energies = uploadInto(&energiesBuf, poses.map(\.energy)),
              let directions = ensureBuffer(&directionsBuf, minBytes: 16 * pocket.atoms.count, options: .storageModePrivate),
              let corrections = ensureBuffer(&correctionsBuf, minBytes: 4 * count, options: .storageModePrivate),
              let terms = ensureBuffer(&termsBuf, minBytes: 8 * poses.count, options: .storageModePrivate),
              let output = ensureBuffer(&outputBuf, minBytes: poses.count * 4, options: .storageModeShared),
              let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
        else { return nil }
        command.label = "Vina site ranking"
        func dispatch(_ pipeline: MTLComputePipelineState, _ groups: Int, _ buffers: [MTLBuffer?]) {
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() {
                if let buffer {
                    encoder.setBuffer(buffer, offset: 0, index: index)
                } else {
                    encoder.setBytes(&params, length: MemoryLayout<VinaSiteParams>.stride, index: index)
                }
            }
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        dispatch(receptor, pocket.atoms.count, [proteinBuffer, nil, directions])
        dispatch(contacts, count, [proteinBuffer, nil, directions, positions, ligandBuffer, corrections])
        dispatch(geometry, poses.count, [proteinBuffer, nil, ranges, positions, corrections, energies, terms])
        dispatch(rank, poses.count, [positions, nil, terms, output])
        encoder.endEncoding()
        command.commit()
        await command.completed()
        guard command.status == .completed else { return nil }
        let ptr = output.contents().bindMemory(to: Float.self, capacity: poses.count)
        let costs = UnsafeBufferPointer(start: ptr, count: poses.count)
        guard costs.allSatisfy(\.isFinite), let best = costs.min() else { return nil }
        let relative = costs.map { $0 - best }
        return relative.allSatisfy(\.isFinite) ? relative : nil
    }
}

extension DockingEngine {
    var canRankVinaSite: Bool {
        guard config.vinaRanking == .site, config.explicitRerankTopClusters > 0,
              flexEngine?.isEnabled != true,
              proteinAtomBuffer != nil else { return false }
        if let params = pharmaParamsBuffer {
            return params.contents().load(as: PharmacophoreParams.self).numConstraints == 0
        }
        return true
    }

    /// Run once, after pooling ring variants. Compare energies between
    /// ligands, but use the site ordering within this one population.
    func rankVinaSite(_ candidates: [DockingResult], ligand: Molecule, pocket: BindingPocket,
                      automorphisms: [[Int]]) async -> [DockingResult] {
        guard !candidates.isEmpty else { return [] }
        // Candidates are energy sorted. Bound the quadratic consensus pass
        // for very large multi-run searches.
        var poses = Array(candidates.prefix(1024))
        guard let scores = await vinaRanker?.scores(for: poses, ligand: ligand, protein: proteinAtoms,
                                                    center: pocket.center, queue: commandQueue) else {
            ActivityLog.shared.warn("[Engine] Vina site ranking unavailable. Using energy order.", category: .dock)
            return await clusterPoses(candidates, automorphisms: automorphisms, scoringMethod: .vina)
        }
        for i in poses.indices { poses[i].siteRankDelta = scores[i] }
        let ranked = await clusterPoses(poses, automorphisms: automorphisms)
        ActivityLog.shared.info("[Engine] Vina site consensus on Metal kept \(ranked.count) of \(poses.count) candidates", category: .dock)
        return ranked
    }
}
