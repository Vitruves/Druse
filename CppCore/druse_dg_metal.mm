// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0
//
// Native Metal 4D->3D multi-conformer Distance Geometry generator (Level 2).
// Generates parallel 3D conformers directly on Apple Silicon GPU, verifies
// bond geometry, stereochemistry (tetrahedral & E/Z), and non-collapse,
// and seamlessly hands off to MMFF94.metal. Falls back to RDKit ETKDGv3 only
// for rare bridged cages / macrocycles / unverified conformers.

#import <Metal/Metal.h>
#include <simd/simd.h>
#include "druse_core_internal.h"
#include "../Metal/FastDG.h"
#include <GraphMol/RingInfo.h>
#include <GraphMol/PeriodicTable.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct DGPipeline {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> embed = nil;
    mutable std::mutex scratchMutex;
    mutable id<MTLBuffer> distBuf = nil;
    mutable id<MTLBuffer> chiralBuf = nil;
    mutable id<MTLBuffer> outCoordsBuf = nil;
    mutable id<MTLBuffer> outResBuf = nil;

    DGPipeline() {
        auto fn = [[device newDefaultLibrary] newFunctionWithName:@"fastDGEmbed"];
        if (fn) embed = [device newComputePipelineStateWithFunction:fn error:nil];
    }

    id<MTLBuffer> ensureBuffer(id<MTLBuffer> __strong &slot, size_t minBytes) const {
        size_t needed = std::max(minBytes, size_t(64));
        if (slot && slot.length >= needed) return slot;
        size_t grown = std::max(needed, slot ? slot.length * 2 : size_t(64));
        slot = [device newBufferWithLength:grown options:MTLResourceStorageModeShared];
        return slot;
    }
};

double idealBondLength(const Atom *a, const Atom *b, const Bond *bond) {
    int z1 = a->getAtomicNum(), z2 = b->getAtomicNum();
    if (z1 > z2) std::swap(z1, z2);
    auto bt = bond->getBondType();
    if (z1 == 1) {
        if (z2 == 6) return 1.09;
        if (z2 == 7) return 1.01;
        if (z2 == 8) return 0.96;
        if (z2 == 16) return 1.34;
        return 1.10;
    }
    if (bt == Bond::AROMATIC) {
        if (z1 == 6 && z2 == 6) return 1.395;
        if (z1 == 6 && z2 == 7) return 1.345;
        if (z1 == 6 && z2 == 8) return 1.36;
        if (z1 == 6 && z2 == 16) return 1.71;
        if (z1 == 7 && z2 == 7) return 1.33;
        return 1.39;
    }
    if (bt == Bond::DOUBLE) {
        if (z1 == 6 && z2 == 6) return 1.34;
        if (z1 == 6 && z2 == 7) return 1.28;
        if (z1 == 6 && z2 == 8) return 1.22;
        if (z1 == 7 && z2 == 8) return 1.22;
        if (z1 == 8 && z2 == 16) return 1.44;
        if (z1 == 8 && z2 == 15) return 1.48;
        return 1.32;
    }
    if (bt == Bond::TRIPLE) {
        if (z1 == 6 && z2 == 6) return 1.20;
        if (z1 == 6 && z2 == 7) return 1.16;
        return 1.18;
    }
    // Single bond covalent radius sum adjusted for electronegativity
    auto *pt = PeriodicTable::getTable();
    double r1 = pt->getRcovalent(z1);
    double r2 = pt->getRcovalent(z2);
    double sum = r1 + r2;
    if (z1 == 6 && z2 == 6) return 1.53;
    if (z1 == 6 && z2 == 7) return 1.46;
    if (z1 == 6 && z2 == 8) return 1.43;
    if (z1 == 6 && z2 == 9) return 1.38;
    if (z1 == 6 && z2 == 16) return 1.81;
    if (z1 == 6 && z2 == 17) return 1.77;
    if (z1 == 6 && z2 == 35) return 1.93;
    if (z1 == 6 && z2 == 53) return 2.13;
    return std::clamp(sum, 1.0, 2.3);
}

double idealAngleRad(const ROMol &mol, const Atom *center, unsigned a, unsigned b) {
    // Check smallest shared ring containing (a, center, b)
    if (mol.getRingInfo() && mol.getRingInfo()->isInitialized()) {
        int minRing = 999;
        for (const auto &ring : mol.getRingInfo()->atomRings()) {
            bool hasC = false, hasA = false, hasB = false;
            for (int idx : ring) {
                if ((unsigned)idx == center->getIdx()) hasC = true;
                else if ((unsigned)idx == a) hasA = true;
                else if ((unsigned)idx == b) hasB = true;
            }
            if (hasC && hasA && hasB) minRing = std::min(minRing, (int)ring.size());
        }
        if (minRing == 3) return 60.0 * M_PI / 180.0;
        if (minRing == 4) return 90.0 * M_PI / 180.0;
        if (minRing == 5) return 108.0 * M_PI / 180.0;
        if (minRing == 6) return (center->getHybridization() == Atom::SP2 ? 120.0 : 109.5) * M_PI / 180.0;
    }
    switch (center->getHybridization()) {
        case Atom::SP:  return 178.0 * M_PI / 180.0;
        case Atom::SP2: return 120.0 * M_PI / 180.0;
        default:        return 109.47 * M_PI / 180.0;
    }
}

bool hasComplexCageOrMacrocycle(const ROMol &mol) {
    if (!mol.getRingInfo() || !mol.getRingInfo()->isInitialized()) return false;
    const auto &rings = mol.getRingInfo()->atomRings();
    for (const auto &r : rings) {
        if (r.size() >= 10) return true; // macrocycles use RDKit ETKDGv3 macrocycle rules
    }
    // Bridged cage check: any atom belonging to >= 3 rings
    for (unsigned i = 0; i < mol.getNumAtoms(); ++i) {
        if (mol.getRingInfo()->numAtomRings(i) >= 3) return true;
    }
    return false;
}

bool buildDGConstraints(
    const ROMol &mol,
    std::vector<DGDistBound> &distOut,
    std::vector<DGChiralBound> &chiralOut
) {
    const unsigned n = mol.getNumAtoms();
    if (n < 3 || n > DG_MAX_ATOMS) return false;
    std::vector<int> frags;
    if (MolOps::getMolFrags(mol, frags) != 1) return false;

    const double *topo = MolOps::getDistanceMat(mol);
    auto *pt = PeriodicTable::getTable();

    // Adjacency + ideal 1-2 lengths
    std::vector<std::vector<std::pair<unsigned, double>>> adj(n);
    for (const auto *bond : mol.bonds()) {
        unsigned u = bond->getBeginAtomIdx();
        unsigned v = bond->getEndAtomIdx();
        double len = idealBondLength(bond->getBeginAtom(), bond->getEndAtom(), bond);
        adj[u].push_back({v, len});
        adj[v].push_back({u, len});
        float lo = float(len - 0.025);
        float hi = float(len + 0.025);
        distOut.push_back({uint16_t(u), uint16_t(v), lo * lo, hi * hi, 4.0f});
    }

    // 1-3 angle distance bounds
    for (unsigned j = 0; j < n; ++j) {
        const auto *cj = mol.getAtomWithIdx(j);
        const auto &nbrs = adj[j];
        for (size_t u = 0; u < nbrs.size(); ++u) {
            for (size_t v = u + 1; v < nbrs.size(); ++v) {
                unsigned i = nbrs[u].first, k = nbrs[v].first;
                double r1 = nbrs[u].second, r2 = nbrs[v].second;
                double ang = idealAngleRad(mol, cj, i, k);
                double d13 = std::sqrt(std::max(r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * std::cos(ang), 0.25));
                float tol = (cj->getHybridization() == Atom::SP2) ? 0.04f : 0.08f;
                float lo = std::max(0.5f, float(d13) - tol);
                float hi = float(d13) + tol;
                distOut.push_back({uint16_t(i), uint16_t(k), lo * lo, hi * hi, 2.5f});
            }
        }
    }

    // 1-4 bounds (exact cis/trans for double bonds & aromatic rings, torsion envelope for single bonds)
    for (const auto *bond : mol.bonds()) {
        unsigned j = bond->getBeginAtomIdx(), k = bond->getEndAtomIdx();
        double rjk = idealBondLength(bond->getBeginAtom(), bond->getEndAtom(), bond);
        bool isDouble = (bond->getBondType() == Bond::DOUBLE);
        bool isArom = bond->getIsAromatic();
        auto stereo = bond->getStereo();
        const auto &sAtoms = bond->getStereoAtoms();

        for (const auto &[i, rij] : adj[j]) {
            if (i == k) continue;
            double aj = idealAngleRad(mol, bond->getBeginAtom(), i, k);
            for (const auto &[l, rkl] : adj[k]) {
                if (l == j || l == i || topo[i * n + l] < 2.9) continue;
                double ak = idealAngleRad(mol, bond->getEndAtom(), j, l);
                // Planar cis (phi=0) and trans (phi=pi) 1-4 distances:
                // j at (0,0), k at (rjk,0); angle(i,j,k) = aj -> i at (rij*cos(aj), rij*sin(aj))
                // angle(j,k,l) = ak -> l at (rjk - rkl*cos(ak), rkl*sin(ak))
                double x1 = rij * std::cos(aj), y1 = rij * std::sin(aj);
                double x2 = rjk - rkl * std::cos(ak), y2 = rkl * std::sin(ak);
                double dCis = std::hypot(x2 - x1, y2 - y1);
                double dTrans = std::hypot(x2 - x1, y2 + y1);

                bool forceCis = false, forceTrans = false;
                if (isArom && mol.getRingInfo()->numBondRings(bond->getIdx()) > 0) {
                    // Check if i and l are in the same aromatic ring as j-k
                    for (const auto &ring : mol.getRingInfo()->atomRings()) {
                        bool hi = false, hj = false, hk = false, hl = false;
                        for (int idx : ring) {
                            if ((unsigned)idx == i) hi = true;
                            if ((unsigned)idx == j) hj = true;
                            if ((unsigned)idx == k) hk = true;
                            if ((unsigned)idx == l) hl = true;
                        }
                        if (hi && hj && hk && hl) { forceCis = true; break; }
                    }
                } else if (isDouble && sAtoms.size() == 2 &&
                           (stereo == Bond::STEREOZ || stereo == Bond::STEREOE ||
                            stereo == Bond::STEREOCIS || stereo == Bond::STEREOTRANS)) {
                    bool isCisStereo = (stereo == Bond::STEREOZ || stereo == Bond::STEREOCIS);
                    bool iMatch = ((int)i == sAtoms[0] || (int)i == sAtoms[1]);
                    bool lMatch = ((int)l == sAtoms[0] || (int)l == sAtoms[1]);
                    bool sameRefSide = (iMatch == lMatch);
                    if (sameRefSide ? isCisStereo : !isCisStereo) forceCis = true;
                    else forceTrans = true;
                }

                float lo, hi, w;
                bool heavyPair = (mol.getAtomWithIdx(i)->getAtomicNum() > 1 &&
                                  mol.getAtomWithIdx(l)->getAtomicNum() > 1);
                if (forceCis) {
                    lo = float(dCis - 0.06); hi = float(dCis + 0.06); w = 2.5f;
                } else if (forceTrans) {
                    lo = float(dTrans - 0.06); hi = float(dTrans + 0.06); w = 2.5f;
                } else {
                    lo = float(std::max(heavyPair ? 2.25 : 1.75, dCis - 0.10));
                    hi = float(dTrans + 0.18);
                    w = heavyPair ? 2.0f : 0.7f;
                }
                distOut.push_back({uint16_t(i), uint16_t(l), lo * lo, hi * hi, w});
            }
        }
    }

    // 1-5+ non-bonded steric lower bounds + loose topological upper bounds.
    // Emit pairs in round-robin 1-factorization order (vertex-disjoint rounds) so
    // consecutive 32-lane SIMD threads scatter atomics to distinct atom indices.
    std::vector<double> rvdw(n);
    std::vector<uint8_t> isH(n);
    for (unsigned i = 0; i < n; ++i) {
        int z = mol.getAtomWithIdx(i)->getAtomicNum();
        rvdw[i] = pt->getRvdw(z);
        isH[i] = (z == 1) ? 1 : 0;
    }
    const unsigned m = n + (n & 1u);
    const unsigned halfM = m >> 1u;
    const unsigned rotMod = m - 1u;
    for (unsigned r = 0; r < rotMod; ++r) {
        for (unsigned k = 0; k < halfM; ++k) {
            unsigned a = (k == 0) ? r : (r + k) % rotMod;
            unsigned b = (k == 0) ? rotMod : (r + rotMod - k) % rotMod;
            if (a >= n || b >= n) continue;
            if (a > b) std::swap(a, b);
            double td = topo[a * n + b];
            if (td < 4.0) continue; // 1-2, 1-3, 1-4 already handled
            bool hiH = (isH[a] != 0), hjH = (isH[b] != 0);
            if (hiH && hjH && td > 5.0) continue; // skip far H-H to keep constraint list compact
            bool heavyPair = (!hiH && !hjH);
            float minDist = float(heavyPair
                ? std::max(2.35, 0.78 * (rvdw[a] + rvdw[b]))
                : std::max(1.80, 0.72 * (rvdw[a] + rvdw[b])));
            float maxDist = float(td * 1.60);
            float w = heavyPair ? 3.5f : 0.5f;
            distOut.push_back({uint16_t(a), uint16_t(b), minDist * minDist, maxDist * maxDist, w});
        }
    }

    // Planar sp2/aromatic centers & tetrahedral chiral volume constraints
    for (unsigned j = 0; j < n; ++j) {
        const Atom *aj = mol.getAtomWithIdx(j);
        const auto &nbrs = adj[j];
        if (nbrs.size() == 3 && (aj->getHybridization() == Atom::SP2 || aj->getIsAromatic())) {
            // Planarity: center j lies in plane of (n0, n1, n2) -> V(n0, n1, n2, j) in [-0.015, +0.015]
            chiralOut.push_back({
                uint16_t(nbrs[0].first), uint16_t(nbrs[1].first), uint16_t(nbrs[2].first), uint16_t(j),
                -0.015f, 0.015f, 6.0f, 0.0f
            });
        } else if (nbrs.size() == 4) {
            auto tag = aj->getChiralTag();
            if (tag == Atom::CHI_TETRAHEDRAL_CW || tag == Atom::CHI_TETRAHEDRAL_CCW) {
                // RDKit bond-order CW/CCW sign convention:
                // CW => positive signed volume for ordered neighbors (n0, n1, n2, n3) or negative depending on parity.
                // We verify exact 3D chiral parity after GPU embedding via assignStereochemistryFrom3D,
                // and mirror if needed; here we enforce non-flat tetrahedral volume in the target sign.
                bool positive = (tag == Atom::CHI_TETRAHEDRAL_CCW);
                float loV = positive ? 0.55f : -6.0f;
                float hiV = positive ? 6.0f : -0.55f;
                chiralOut.push_back({
                    uint16_t(nbrs[0].first), uint16_t(nbrs[1].first), uint16_t(nbrs[2].first), uint16_t(nbrs[3].first),
                    loV, hiV, 5.0f, 0.0f
                });
            }
        }
    }
    return true;
}

bool verifyConformerGeometryAndStereo(const ROMol &templateMol, RWMol &checkMol, int confId) {
    const Conformer &conf = checkMol.getConformer(confId);
    if (conformer_is_collapsed(checkMol, conf)) return false;

    // 1. Verify all covalent bond lengths are physically sane (0.72x .. 1.32x ideal)
    for (const auto *bond : checkMol.bonds()) {
        double ideal = idealBondLength(bond->getBeginAtom(), bond->getEndAtom(), bond);
        double actual = (conf.getAtomPos(bond->getBeginAtomIdx()) - conf.getAtomPos(bond->getEndAtomIdx())).length();
        if (!std::isfinite(actual) || actual < 0.72 * ideal || actual > 1.32 * ideal) {
            return false;
        }
    }

    // 2. Verify specified chiral centers & E/Z double bonds match input topology
    bool hasSpecifiedStereo = false;
    for (const auto *a : templateMol.atoms()) {
        auto t = a->getChiralTag();
        if (t == Atom::CHI_TETRAHEDRAL_CW || t == Atom::CHI_TETRAHEDRAL_CCW) { hasSpecifiedStereo = true; break; }
    }
    if (!hasSpecifiedStereo) {
        for (const auto *b : templateMol.bonds()) {
            auto s = b->getStereo();
            if (s == Bond::STEREOE || s == Bond::STEREOZ || s == Bond::STEREOCIS || s == Bond::STEREOTRANS) {
                hasSpecifiedStereo = true; break;
            }
        }
    }
    if (!hasSpecifiedStereo) return true;

    RWMol stereoProbe(templateMol);
    stereoProbe.clearConformers();
    stereoProbe.addConformer(new Conformer(conf), true);
    MolOps::assignStereochemistryFrom3D(stereoProbe, 0, true);

    for (unsigned i = 0; i < templateMol.getNumAtoms(); ++i) {
        auto expected = templateMol.getAtomWithIdx(i)->getChiralTag();
        if (expected == Atom::CHI_TETRAHEDRAL_CW || expected == Atom::CHI_TETRAHEDRAL_CCW) {
            if (stereoProbe.getAtomWithIdx(i)->getChiralTag() != expected) return false;
        }
    }
    for (unsigned bi = 0; bi < templateMol.getNumBonds(); ++bi) {
        auto expected = templateMol.getBondWithIdx(bi)->getStereo();
        if (expected == Bond::STEREOE || expected == Bond::STEREOZ ||
            expected == Bond::STEREOCIS || expected == Bond::STEREOTRANS) {
            if (stereoProbe.getBondWithIdx(bi)->getStereo() != expected) return false;
        }
    }
    return true;
}

} // namespace

std::vector<int> embed_multiple_metal(RWMol &mol, int numConfs, unsigned seed) {
    std::vector<int> acceptedIds;
    if (numConfs <= 0 || mol.getNumAtoms() < 3 || mol.getNumAtoms() > DG_MAX_ATOMS) return acceptedIds;
    if (hasComplexCageOrMacrocycle(mol)) return acceptedIds;

    // Request slight oversampling on GPU (cheap in parallel!) so stereo/residual filtering
    // yields at least `numConfs` verified conformers in a single GPU dispatch.
    const int gpuBatch = std::min(256, std::max(numConfs + 4, (numConfs * 3) / 2));

    std::vector<DGDistBound> distBounds;
    std::vector<DGChiralBound> chiralBounds;
    if (!buildDGConstraints(mol, distBounds, chiralBounds) || distBounds.empty()) return acceptedIds;

    @autoreleasepool {
        static const DGPipeline gpu;
        if (!gpu.queue || !gpu.embed) return acceptedIds;

        const unsigned n = mol.getNumAtoms();
        DGParams params;
        params.atoms = n;
        params.distCount = (uint32_t)distBounds.size();
        params.chiralCount = (uint32_t)chiralBounds.size();
        params.stage1Iters = 160;
        params.stage2Iters = 140;
        params.numConfs = (uint32_t)gpuBatch;
        params.baseSeed = seed;
        params.initRadius = std::max(2.5f, 1.85f * std::cbrt(float(n)));

        std::vector<simd_float3> hostCoords(static_cast<size_t>(gpuBatch) * n);
        std::vector<float> hostResiduals(static_cast<size_t>(gpuBatch));
        {
            std::lock_guard<std::mutex> lock(gpu.scratchMutex);
            const size_t distBytes = distBounds.size() * sizeof(DGDistBound);
            const size_t chiralBytes = std::max(chiralBounds.size(), size_t(1)) * sizeof(DGChiralBound);
            const size_t coordsBytes = hostCoords.size() * sizeof(simd_float3);
            const size_t resBytes = hostResiduals.size() * sizeof(float);

            auto distBuf = gpu.ensureBuffer(gpu.distBuf, distBytes);
            auto chiralBuf = gpu.ensureBuffer(gpu.chiralBuf, chiralBytes);
            auto outCoordsBuf = gpu.ensureBuffer(gpu.outCoordsBuf, coordsBytes);
            auto outResBuf = gpu.ensureBuffer(gpu.outResBuf, resBytes);
            if (!distBuf || !chiralBuf || !outCoordsBuf || !outResBuf) return acceptedIds;

            std::memcpy(distBuf.contents, distBounds.data(), distBytes);
            if (!chiralBounds.empty()) {
                std::memcpy(chiralBuf.contents, chiralBounds.data(), chiralBounds.size() * sizeof(DGChiralBound));
            }

            auto cmd = [gpu.queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc) return acceptedIds;
            [enc setComputePipelineState:gpu.embed];
            [enc setBytes:&params length:sizeof(params) atIndex:0];
            [enc setBuffer:distBuf offset:0 atIndex:1];
            [enc setBuffer:chiralBuf offset:0 atIndex:2];
            [enc setBuffer:outCoordsBuf offset:0 atIndex:3];
            [enc setBuffer:outResBuf offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(gpuBatch, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(DG_MAX_ATOMS, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return acceptedIds;

            std::memcpy(hostCoords.data(), outCoordsBuf.contents, coordsBytes);
            std::memcpy(hostResiduals.data(), outResBuf.contents, resBytes);
        }

        const auto *coords = hostCoords.data();
        const auto *residuals = hostResiduals.data();

        // Sort candidate indices by lowest DG residual first
        std::vector<int> order(gpuBatch);
        for (int i = 0; i < gpuBatch; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            float ra = std::isfinite(residuals[a]) ? residuals[a] : 1e30f;
            float rb = std::isfinite(residuals[b]) ? residuals[b] : 1e30f;
            return ra < rb;
        });

        RWMol templateCopy(mol);
        const bool dbg = (getenv("DRUSE_DG_DEBUG") != nullptr);
        int dbgHighRes = 0, dbgCollapsed = 0, dbgBadBond = 0, dbgBadStereo = 0;
        float dbgMinRes = 1e30f;
        const float maxResidual = std::max(12.0f, 0.8f * float(n));
        for (int cIdx : order) {
            if (std::isfinite(residuals[cIdx])) dbgMinRes = std::min(dbgMinRes, residuals[cIdx]);
            if ((int)acceptedIds.size() >= numConfs) break;
            if (!std::isfinite(residuals[cIdx]) || residuals[cIdx] > maxResidual) { dbgHighRes++; continue; }

            auto *conf = new Conformer(n);
            conf->set3D(true);
            bool finite = true;
            for (unsigned a = 0; a < n; ++a) {
                simd_float3 p = coords[size_t(cIdx) * n + a];
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                    finite = false;
                    break;
                }
                conf->setAtomPos(a, RDGeom::Point3D(p.x, p.y, p.z));
            }
            if (!finite) { delete conf; continue; }

            int cid = (int)mol.addConformer(conf, true);
            if (verifyConformerGeometryAndStereo(templateCopy, mol, cid)) {
                acceptedIds.push_back(cid);
            } else {
                // Mirror-image recovery for single-chirality inversion (flip Z -> -Z)
                Conformer &ref = mol.getConformer(cid);
                for (unsigned a = 0; a < n; ++a) {
                    auto pt = ref.getAtomPos(a);
                    ref.setAtomPos(a, RDGeom::Point3D(pt.x, pt.y, -pt.z));
                }
                if (verifyConformerGeometryAndStereo(templateCopy, mol, cid)) {
                    acceptedIds.push_back(cid);
                } else {
                    if (dbg) {
                        if (conformer_is_collapsed(mol, ref)) dbgCollapsed++;
                        else {
                            bool badB = false;
                            for (const auto *bond : mol.bonds()) {
                                double ideal = idealBondLength(bond->getBeginAtom(), bond->getEndAtom(), bond);
                                double actual = (ref.getAtomPos(bond->getBeginAtomIdx()) - ref.getAtomPos(bond->getEndAtomIdx())).length();
                                if (!std::isfinite(actual) || actual < 0.72 * ideal || actual > 1.32 * ideal) { badB = true; break; }
                            }
                            if (badB) dbgBadBond++; else dbgBadStereo++;
                        }
                    }
                    mol.removeConformer(cid);
                }
            }
        }
        if (dbg) {
            fprintf(stderr, "[FastDG] n=%u dist=%zu chiral=%zu batch=%d accepted=%zu minRes=%.3f highRes=%d collapsed=%d badBond=%d badStereo=%d\n",
                    n, distBounds.size(), chiralBounds.size(), gpuBatch, acceptedIds.size(),
                    dbgMinRes, dbgHighRes, dbgCollapsed, dbgBadBond, dbgBadStereo);
        }
    }

    return acceptedIds;
}

extern "C" bool druse_benchmark_3d_gen(
    const char *smiles,
    int32_t numConfs,
    double *outMetalMs,
    double *outRdkitMs,
    int32_t *outMetalValid,
    int32_t *outRdkitValid
) {
    if (!smiles || !smiles[0] || numConfs <= 0) return false;
    try {
        std::unique_ptr<RWMol> base(SmilesToMol(smiles));
        if (!base) return false;
        MolOps::addHs(*base, false, true);

        // 1. Metal FastDG + MMFF94.metal
        RWMol metalMol(*base);
        auto t0 = std::chrono::steady_clock::now();
        auto mIds = embed_multiple_metal(metalMol, numConfs, 42);
        auto tDg = std::chrono::steady_clock::now();
        std::vector<std::pair<int, double>> mRes;
        if (!mIds.empty()) {
            minimize_confs_mmff_or_uff(metalMol, mRes, 1, 400);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (getenv("DRUSE_DG_DEBUG") != nullptr) {
            fprintf(stderr, "[bench3d] dg=%.1fms mmff=%.1fms\n",
                    std::chrono::duration<double, std::milli>(tDg - t0).count(),
                    std::chrono::duration<double, std::milli>(t1 - tDg).count());
        }

        // 2. RDKit CPU ETKDGv3 + CPU MMFF94
        RWMol cpuMol(*base);
        auto t2 = std::chrono::steady_clock::now();
        DGeomHelpers::EmbedParameters ep = DGeomHelpers::ETKDGv3;
        ep.randomSeed = 42;
        ep.numThreads = 1;
        auto rIds = DGeomHelpers::EmbedMultipleConfs(cpuMol, numConfs, ep);
        std::vector<std::pair<int, double>> rRes;
        if (!rIds.empty()) {
            MMFF::MMFFOptimizeMoleculeConfs(cpuMol, rRes, 1, 400, "MMFF94", 10.0);
        }
        auto t3 = std::chrono::steady_clock::now();

        if (outMetalMs) *outMetalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (outRdkitMs) *outRdkitMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
        if (outMetalValid) *outMetalValid = (int32_t)mIds.size();
        if (outRdkitValid) *outRdkitValid = (int32_t)rIds.size();
        return true;
    } catch (...) {
        return false;
    }
}
