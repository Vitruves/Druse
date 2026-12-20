// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core_internal.h"

// Torsion tree, spatial indices, alignment, energies, and ESP.

#include <GraphMol/RingInfo.h>
#include <GraphMol/Substruct/SubstructMatch.h>
#include <queue>
#include <unordered_set>
#include <Eigen/Dense>

static std::unordered_set<int> bfs_from_excluding(
    const ROMol &mol, int startAtom, int excludeAtom
) {
    std::unordered_set<int> visited;
    std::queue<int> q;
    q.push(startAtom);
    visited.insert(startAtom);
    while (!q.empty()) {
        int cur = q.front(); q.pop();
        for (const auto *bond : mol.atomBonds(mol.getAtomWithIdx(cur))) {
            int nbr = bond->getOtherAtomIdx(cur);
            if (nbr == excludeAtom || mol.getAtomWithIdx(nbr)->getAtomicNum() == 1) continue;
            if (visited.count(nbr)) continue;
            visited.insert(nbr);
            q.push(nbr);
        }
    }
    return visited;
}

static bool is_amide_like_bond(const ROMol &mol, const Bond *bond) {
    if (!bond || bond->getBondType() != Bond::SINGLE) return false;

    const auto *a1 = bond->getBeginAtom();
    const auto *a2 = bond->getEndAtom();
    if (!a1 || !a2) return false;

    const Atom *carbon = nullptr;
    const Atom *nitrogen = nullptr;
    if (a1->getAtomicNum() == 6 && a2->getAtomicNum() == 7) {
        carbon = a1;
        nitrogen = a2;
    } else if (a1->getAtomicNum() == 7 && a2->getAtomicNum() == 6) {
        carbon = a2;
        nitrogen = a1;
    } else {
        return false;
    }

    // Aromatic ring carbons (e.g., 2-aminopyrimidine, 2-aminopyridine, pyrazolopyrimidine)
    // are not amides or acyclic amidinium/guanidinium groups; exocyclic C(ar)-NH-R bonds rotate.
    if (carbon->getIsAromatic()) {
        return false;
    }

    (void)nitrogen;
    int bondedNitrogens = 0;
    for (const auto *neighborBond : mol.atomBonds(carbon)) {
        const auto *neighbor = neighborBond->getOtherAtom(carbon);
        if (!neighbor) continue;
        const int atomicNum = neighbor->getAtomicNum();
        if (atomicNum == 7) bondedNitrogens++;
        if (neighborBond == bond) continue;
        if (neighborBond->getBondType() != Bond::DOUBLE) continue;
        // Amide C(=O)-N, thioamide C(=S)-N, amidine/guanidinium C(=N)-N
        if (atomicNum == 8 || atomicNum == 16 || atomicNum == 7) {
            return true;
        }
    }
    // Resonance-delocalized planar sp2 amidinium/guanidinium C-N bonds
    if (carbon->getHybridization() == Atom::SP2 && bondedNitrogens >= 2) {
        return true;
    }
    return false;
}

static DruseTorsionTree* build_torsion_tree_for_mol(ROMol &mol) {
    struct RotBond {
        int atom1, atom2;
        std::vector<int> movingAtoms;
    };
    std::vector<RotBond> rotBonds;

    for (unsigned int bi = 0; bi < mol.getNumBonds(); bi++) {
        const auto *bond = mol.getBondWithIdx(bi);
        if (bond->getBondType() != Bond::SINGLE) continue;
        if (mol.getRingInfo()->numBondRings(bi) != 0) continue;
        if (is_amide_like_bond(mol, bond)) continue;

        int a1 = bond->getBeginAtomIdx();
        int a2 = bond->getEndAtomIdx();
        const auto *atom1 = mol.getAtomWithIdx(a1);
        const auto *atom2 = mol.getAtomWithIdx(a2);

        if (atom1->getAtomicNum() == 1 || atom2->getAtomicNum() == 1) continue;
        if (atom1->getDegree() <= 1 || atom2->getDegree() <= 1) continue;
        // Linear sp-hybridized bonds (alkynes, nitriles, allenes) have degenerate/meaningless torsions.
        if (atom1->getHybridization() == Atom::SP || atom2->getHybridization() == Atom::SP) continue;

        auto fwd = bfs_from_excluding(mol, a2, a1);
        auto bwd = bfs_from_excluding(mol, a1, a2);
        // Rotating only the axis atom leaves every scored heavy atom in place.
        if (fwd.size() < 2 || bwd.size() < 2) continue;

        RotBond rb;
        if (fwd.size() <= bwd.size()) {
            rb.atom1 = a1;
            rb.atom2 = a2;
            rb.movingAtoms.assign(fwd.begin(), fwd.end());
        } else {
            rb.atom1 = a2;
            rb.atom2 = a1;
            rb.movingAtoms.assign(bwd.begin(), bwd.end());
        }
        std::sort(rb.movingAtoms.begin(), rb.movingAtoms.end());
        rotBonds.push_back(std::move(rb));
    }

    int numAllAtoms = (int)mol.getNumAtoms();
    std::vector<int> fullToHeavy(numAllAtoms, -1);
    int heavyIdx = 0;
    for (int i = 0; i < numAllAtoms; i++) {
        if (mol.getAtomWithIdx(i)->getAtomicNum() != 1) {
            fullToHeavy[i] = heavyIdx++;
        }
    }

    for (auto &rb : rotBonds) {
        rb.atom1 = fullToHeavy[rb.atom1];
        rb.atom2 = fullToHeavy[rb.atom2];
        std::vector<int> heavyMoving;
        heavyMoving.reserve(rb.movingAtoms.size());
        for (int idx : rb.movingAtoms) {
            int hi = fullToHeavy[idx];
            if (hi >= 0) heavyMoving.push_back(hi);
        }
        rb.movingAtoms = std::move(heavyMoving);
    }

    rotBonds.erase(
        std::remove_if(rotBonds.begin(), rotBonds.end(),
            [](const RotBond &rb) { return rb.atom1 < 0 || rb.atom2 < 0 || rb.movingAtoms.empty(); }),
        rotBonds.end());

    int numHeavy = heavyIdx;
    std::vector<int> atomOrder(numHeavy, -1);
    if (numHeavy > 0) {
        std::vector<std::vector<int>> heavyAdj(numHeavy);
        for (unsigned int bi = 0; bi < mol.getNumBonds(); bi++) {
            const auto *bond = mol.getBondWithIdx(bi);
            int ha = fullToHeavy[bond->getBeginAtomIdx()];
            int hb = fullToHeavy[bond->getEndAtomIdx()];
            if (ha >= 0 && hb >= 0) {
                heavyAdj[ha].push_back(hb);
                heavyAdj[hb].push_back(ha);
            }
        }
        std::queue<int> q;
        q.push(0);
        atomOrder[0] = 0;
        int ord = 1;
        while (!q.empty()) {
            int cur = q.front(); q.pop();
            for (int nbr : heavyAdj[cur]) {
                if (atomOrder[nbr] < 0) {
                    atomOrder[nbr] = ord++;
                    q.push(nbr);
                }
            }
        }
    }

    // Sort parent torsions strictly before child torsions: every rotatable bond moves the
    // smaller half (<= N/2), so moving-atom sets form a nested tree family where any ancestor
    // strictly contains its descendants and therefore has a strictly larger moving-atom count.
    std::sort(rotBonds.begin(), rotBonds.end(),
        [&atomOrder](const RotBond &a, const RotBond &b) {
            if (a.movingAtoms.size() != b.movingAtoms.size()) {
                return a.movingAtoms.size() > b.movingAtoms.size();
            }
            return atomOrder[a.atom1] < atomOrder[b.atom1];
        });

    auto *tree = new DruseTorsionTree();
    memset(tree, 0, sizeof(DruseTorsionTree));

    tree->edgeCount = (int32_t)rotBonds.size();
    if (rotBonds.empty()) return tree;

    tree->edges = new DruseTorsionEdge[tree->edgeCount];

    int totalMoving = 0;
    for (const auto &rb : rotBonds) totalMoving += (int)rb.movingAtoms.size();
    tree->totalMovingAtoms = totalMoving;
    tree->movingAtomIndices = new int32_t[totalMoving];

    int offset = 0;
    for (int i = 0; i < tree->edgeCount; i++) {
        tree->edges[i].atom1 = rotBonds[i].atom1;
        tree->edges[i].atom2 = rotBonds[i].atom2;
        tree->edges[i].movingStart = offset;
        tree->edges[i].movingCount = (int32_t)rotBonds[i].movingAtoms.size();
        for (int idx : rotBonds[i].movingAtoms) {
            tree->movingAtomIndices[offset++] = idx;
        }
    }

    return tree;
}

DruseTorsionTree* druse_build_torsion_tree(const char *smiles) {
    if (!smiles || !smiles[0]) return nullptr;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return nullptr;

        MolOps::findSSSR(*mol);
        return build_torsion_tree_for_mol(*mol);
    } catch (...) {
        return nullptr;
    }
}

DruseTorsionTree* druse_build_torsion_tree_molblock(const char *molBlock) {
    if (!molBlock || !molBlock[0]) return nullptr;

    try {
        std::unique_ptr<RWMol> mol(MolBlockToMol(std::string(molBlock), true, false, false));
        if (!mol) return nullptr;

        MolOps::findSSSR(*mol);
        return build_torsion_tree_for_mol(*mol);
    } catch (...) {
        return nullptr;
    }
}

void druse_free_torsion_tree(DruseTorsionTree *tree) {
    if (!tree) return;
    delete[] tree->edges;
    delete[] tree->movingAtomIndices;
    delete tree;
}

// MARK: - Ring conformation variants

namespace {

/// A ring dihedral: four full-molecule atom indices, endocyclic or with one exocyclic
/// heavy substituent (which separates axial from equatorial placements).
struct RingQuad {
    int a, b, c, d;
    bool endocyclic;
};

constexpr double kRingPlanarDeg = 15.0;
constexpr double kRingDihedralToleranceDeg = 30.0;

inline double dihedral_deg(const float * __restrict xyz, const RingQuad &q) {
    const double b1x = (double)xyz[3*q.b]   - (double)xyz[3*q.a];
    const double b1y = (double)xyz[3*q.b+1] - (double)xyz[3*q.a+1];
    const double b1z = (double)xyz[3*q.b+2] - (double)xyz[3*q.a+2];
    const double b2x = (double)xyz[3*q.c]   - (double)xyz[3*q.b];
    const double b2y = (double)xyz[3*q.c+1] - (double)xyz[3*q.b+1];
    const double b2z = (double)xyz[3*q.c+2] - (double)xyz[3*q.b+2];
    const double b3x = (double)xyz[3*q.d]   - (double)xyz[3*q.c];
    const double b3y = (double)xyz[3*q.d+1] - (double)xyz[3*q.c+1];
    const double b3z = (double)xyz[3*q.d+2] - (double)xyz[3*q.c+2];
    const double n1x = b1y*b2z - b1z*b2y, n1y = b1z*b2x - b1x*b2z, n1z = b1x*b2y - b1y*b2x;
    const double n2x = b2y*b3z - b2z*b3y, n2y = b2z*b3x - b2x*b3z, n2z = b2x*b3y - b2y*b3x;
    const double x = n1x*n2x + n1y*n2y + n1z*n2z;
    const double invB2 = 1.0 / std::sqrt(b2x*b2x + b2y*b2y + b2z*b2z);
    const double cx = n1y*n2z - n1z*n2y, cy = n1z*n2x - n1x*n2z, cz = n1x*n2y - n1y*n2x;
    const double y = (cx*b2x + cy*b2y + cz*b2z) * invB2;
    return std::atan2(y, x) * (180.0 / M_PI);
}

int planarity_class(double phi) {
    if (std::fabs(phi) < kRingPlanarDeg) return 0;
    return phi > 0 ? 1 : -1;
}

/// True when conformers `x` and `y` have the same ring conformation under some automorphism.
bool same_ring_conformation(const float *x, const float *y, const std::vector<RingQuad> &quads,
                            const std::vector<std::vector<int>> &automorphisms) {
    const size_t nq = quads.size();
    double pxStack[64];
    int pcStack[64];
    std::vector<double> pxHeap;
    std::vector<int> pcHeap;
    double *pxCache = pxStack;
    int *pcCache = pcStack;
    if (nq > 64) { pxHeap.resize(nq); pcHeap.resize(nq); pxCache = pxHeap.data(); pcCache = pcHeap.data(); }
    for (size_t qi = 0; qi < nq; ++qi) {
        pxCache[qi] = dihedral_deg(x, quads[qi]);
        pcCache[qi] = planarity_class(pxCache[qi]);
    }

    for (const auto &perm : automorphisms) {
        bool match = true;
        for (size_t qi = 0; qi < nq; ++qi) {
            const auto &q = quads[qi];
            const RingQuad mapped{perm[q.a], perm[q.b], perm[q.c], perm[q.d], q.endocyclic};
            const double px = pxCache[qi], py = dihedral_deg(y, mapped);
            double diff = std::fabs(px - py);
            if (diff > 180.0) diff = 360.0 - diff;
            if (diff > kRingDihedralToleranceDeg
                || (q.endocyclic && pcCache[qi] != planarity_class(py))) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

} // namespace

DruseRingVariantSet* druse_ring_conformation_variants(
    const char *molBlock, const float *positions, int32_t numConformers, int32_t numAtoms,
    int32_t maxVariants, int32_t addMirror, int32_t useMetal
) {
    if (!molBlock || !molBlock[0] || !positions || numConformers <= 0 || numAtoms <= 0 || maxVariants <= 0) {
        return nullptr;
    }
    try {
        std::unique_ptr<RWMol> mol(MolBlockToMol(std::string(molBlock), true, false, false));
        if (!mol || (int)mol->getNumAtoms() != numAtoms) return nullptr;
        MolOps::findSSSR(*mol);

        std::vector<RingQuad> quads;
        for (const auto &ring : mol->getRingInfo()->atomRings()) {
            const int k = (int)ring.size();
            if (k < 5) continue;
            if (std::all_of(ring.begin(), ring.end(),
                            [&](int i) { return mol->getAtomWithIdx(i)->getIsAromatic(); })) continue;
            const std::unordered_set<int> inRing(ring.begin(), ring.end());
            for (int i = 0; i < k; i++) {
                const int r0 = ring[i], r1 = ring[(i + 1) % k], r2 = ring[(i + 2) % k];
                quads.push_back({r0, r1, r2, ring[(i + 3) % k], true});
                for (const auto *nbr : mol->atomNeighbors(mol->getAtomWithIdx(r0))) {
                    const int s = (int)nbr->getIdx();
                    if (nbr->getAtomicNum() != 1 && !inRing.count(s)) quads.push_back({s, r0, r1, r2, false});
                }
            }
        }

        const size_t stride = (size_t)numAtoms * 3;
        auto conformer = [&](int i) { return positions + stride * (size_t)i; };
        bool nonPlanar = false;
        for (int i = 0; i < numConformers && !nonPlanar; i++) {
            for (const auto &q : quads) {
                if (q.endocyclic && planarity_class(dihedral_deg(conformer(i), q)) != 0) { nonPlanar = true; break; }
            }
        }

        std::vector<int> sourceIndex;
        std::vector<int> mirrored;
        std::vector<std::vector<float>> coords;
        std::vector<double> localEnergies;
        int metalMinimized = 0;
        auto addVariant = [&](int source, bool mirror, std::vector<float> xyz, double energy = NAN) {
            localEnergies.push_back(energy);
            sourceIndex.push_back(source);
            mirrored.push_back(mirror ? 1 : 0);
            coords.push_back(std::move(xyz));
        };

        if (!nonPlanar) {
            addVariant(0, false, std::vector<float>(conformer(0), conformer(0) + stride));
        } else {
            // Graph automorphisms on heavy atoms, lifted to full-molecule indices
            // (hydrogens never appear in a ring quad).
            std::vector<int> heavyToFull;
            for (const auto *atom : mol->atoms()) {
                if (atom->getAtomicNum() != 1) heavyToFull.push_back((int)atom->getIdx());
            }
            std::unique_ptr<ROMol> heavy(MolOps::removeAllHs(static_cast<const ROMol &>(*mol), false));
            std::vector<std::vector<int>> automorphisms;
            if (heavy && heavy->getNumAtoms() == heavyToFull.size()) {
                SubstructMatchParameters params;
                params.uniquify = false;
                params.maxMatches = 1000;
                for (const auto &match : SubstructMatch(*heavy, *heavy, params)) {
                    std::vector<int> perm(numAtoms);
                    for (int i = 0; i < numAtoms; i++) perm[i] = i;
                    for (const auto &[queryIdx, molIdx] : match) perm[heavyToFull[queryIdx]] = heavyToFull[molIdx];
                    automorphisms.push_back(std::move(perm));
                }
            }
            if (automorphisms.empty()) {
                std::vector<int> identity(numAtoms);
                for (int i = 0; i < numAtoms; i++) identity[i] = i;
                automorphisms.push_back(std::move(identity));
            }

            // Assign 3D stereochemistry (tetrahedral chirality and E/Z double bonds) from conformer 0
            // so mirror checks and fallback ETKDGv3 ring sampling preserve exact input stereochemistry.
            {
                if (mol->getNumConformers() == 0) {
                    auto *c0 = new Conformer(numAtoms);
                    mol->addConformer(c0, true);
                }
                auto &conf = mol->getConformer();
                for (int i = 0; i < numAtoms; i++) {
                    const float *p = conformer(0) + 3 * i;
                    conf.setAtomPos(i, RDGeom::Point3D(p[0], p[1], p[2]));
                }
                conf.set3D(true);
                MolOps::assignStereochemistryFrom3D(*mol);
                MolOps::detectBondStereochemistry(*mol);
            }

            // The mirror image is the same molecule only without tetrahedral stereocentres.
            bool mirrorAllowed = addMirror != 0;
            if (mirrorAllowed) {
                for (const auto *atom : mol->atoms()) {
                    const auto tag = atom->getChiralTag();
                    if (tag == Atom::CHI_TETRAHEDRAL_CW || tag == Atom::CHI_TETRAHEDRAL_CCW) {
                        mirrorAllowed = false;
                        break;
                    }
                }
            }

            auto isNew = [&](const std::vector<float> &xyz) {
                for (const auto &kept : coords) {
                    if (same_ring_conformation(kept.data(), xyz.data(), quads, automorphisms)) return false;
                }
                return true;
            };
            auto tryAdd = [&](int srcIdx, std::vector<float> xyz) {
                if ((int)coords.size() >= maxVariants || !isNew(xyz)) return;
                std::vector<float> mirror;
                if (mirrorAllowed) {
                    double cx = 0;
                    for (int a = 0; a < numAtoms; a++) cx += xyz[3 * a];
                    cx /= numAtoms;
                    mirror = xyz;
                    for (int a = 0; a < numAtoms; a++) mirror[3 * a] = (float)(2 * cx - xyz[3 * a]);
                }
                addVariant(srcIdx, false, std::move(xyz));
                if (!mirror.empty() && (int)coords.size() < maxVariants && isNew(mirror)) {
                    addVariant(srcIdx, true, std::move(mirror));
                }
            };

            for (int i = 0; i < numConformers && (int)coords.size() < maxVariants; i++) {
                tryAdd(i, std::vector<float>(conformer(i), conformer(i) + stride));
            }

            // When only a single conformer was supplied (e.g. a ligand loaded directly from SDF)
            // and the molecule has at least one flexible non-aromatic ring of size >= 6, sample a
            // compact ETKDGv3 + MMFF94/UFF ensemble preserving input stereochemistry and atom order
            // so chiral chair flips and macrocycle folds are explored. Only keep conformers whose
            // endocyclic size >= 6 ring dihedrals genuinely change (> 45° or sign flip) and whose
            // energy is within 3.5 kcal/mol of the lowest-energy conformer.
            std::vector<RingQuad> sixPlusEndoQuads;
            int nonAromSixPlusRings = 0;
            bool hasMacrocycle = false;
            bool hasLargeMacrocycle = false;
            for (const auto &ring : mol->getRingInfo()->atomRings()) {
                const int k = (int)ring.size();
                if (k < 6) continue;
                if (std::all_of(ring.begin(), ring.end(),
                                [&](int idx) { return mol->getAtomWithIdx(idx)->getIsAromatic(); })) continue;
                nonAromSixPlusRings++;
                if (k >= 7) hasMacrocycle = true;
                if (k >= 10) hasLargeMacrocycle = true;
                for (int i = 0; i < k; i++) {
                    sixPlusEndoQuads.push_back({ring[i], ring[(i + 1) % k], ring[(i + 2) % k], ring[(i + 3) % k], true});
                }
            }
            const int autoMaxVariants = hasLargeMacrocycle
                ? maxVariants
                : ((hasMacrocycle || nonAromSixPlusRings >= 2) ? std::min(maxVariants, 4) : std::min(maxVariants, 2));

            auto isDistinctRingFlip = [&](const std::vector<float> &xyz) {
                for (const auto &kept : coords) {
                    bool sameRing = false;
                    for (const auto &perm : automorphisms) {
                        bool match = true;
                        for (const auto &q : sixPlusEndoQuads) {
                            const RingQuad mapped{perm[q.a], perm[q.b], perm[q.c], perm[q.d], true};
                            const double px = dihedral_deg(kept.data(), q);
                            const double py = dihedral_deg(xyz.data(), mapped);
                            double diff = std::fabs(px - py);
                            if (diff > 180.0) diff = 360.0 - diff;
                            if (diff > 45.0 || planarity_class(px) != planarity_class(py)) {
                                match = false;
                                break;
                            }
                        }
                        if (match) { sameRing = true; break; }
                    }
                    if (sameRing) return false;
                }
                return true;
            };

            if (numConformers == 1 && !sixPlusEndoQuads.empty() && (int)coords.size() < autoMaxVariants) {
                RWMol embedMol(*mol);
                bool hasImplicitH = false;
                for (const auto *atom : embedMol.atoms()) {
                    if (atom->getTotalNumHs(false) > 0) {
                        hasImplicitH = true;
                        break;
                    }
                }
                if (hasImplicitH) {
                    MolOps::addHs(embedMol, false, true);
                }
                std::unique_ptr<Conformer> original;
                if (useMetal) original = std::make_unique<Conformer>(embedMol.getConformer());
                embedMol.clearConformers();
                DGeomHelpers::EmbedParameters ep = DGeomHelpers::ETKDGv3;
                ep.randomSeed = 2026;
                ep.useRandomCoords = true;
                ep.numThreads = 0;
                // This search augments a valid input fold. RDKit's default
                // of ten attempts per atom can spend minutes trying to
                // rebuild a strained ring for every requested conformer.
                // Keep the input and every additional successful embedding.
                if (useMetal) ep.maxIterations = 24;
                const bool deepMacrocycle = hasLargeMacrocycle && maxVariants >= 6;
                if (deepMacrocycle) {
                    ep.useMacrocycleTorsions = true;
                    ep.useSmallRingTorsions = true;
                    ep.pruneRmsThresh = 0.5;
                }
                const unsigned int nEmbed = deepMacrocycle ? 64u : ((hasMacrocycle || nonAromSixPlusRings >= 2) ? 16u : 12u);
                const double energyWindow = deepMacrocycle ? 35.0 : 3.5;
                auto cids = DGeomHelpers::EmbedMultipleConfs(embedMol, nEmbed, ep);
                if (!cids.empty()) {
                    std::vector<std::pair<int, double>> ffRes;
                    const int iterations = deepMacrocycle ? 200 : 150;
                    if (useMetal) {
                        // Relax a copy in the same dispatch, excluding it from fold selection.
                        const int inputID = embedMol.addConformer(original.release(), true);
                        metalMinimized = minimize_mmff_metal(embedMol, ffRes, iterations);
                        if (metalMinimized < 0) {
                            embedMol.removeConformer(inputID);
                            minimize_confs_mmff_or_uff(embedMol, ffRes, 0, iterations, kRingMMFFThreshold);
                            metalMinimized = 0;
                        }
                    } else {
                        minimize_confs_mmff_or_uff(embedMol, ffRes, 0, iterations);
                    }
                    // A finite iteration-limited score can select candidate folds,
                    // but only converged MMFF94 minima replace the local strain pass.
                    auto localEnergy = [&](size_t i) -> double {
                        return metalMinimized > 0 && i < ffRes.size() && ffRes[i].first == 0
                            ? ffRes[i].second : NAN;
                    };
                    std::fill(localEnergies.begin(), localEnergies.end(), localEnergy(cids.size()));
                    std::vector<std::pair<int, double>> ranked;
                    ranked.reserve(cids.size());
                    double minE = std::numeric_limits<double>::infinity();
                    for (size_t ci = 0; ci < cids.size(); ci++) {
                        const auto &conf = embedMol.getConformer(cids[ci]);
                        if (conformer_is_collapsed(embedMol, conf)) continue;
                        double e = conformer_mmff_energy(ffRes, (int)ci);
                        if (std::isfinite(e) && e < minE) minE = e;
                        ranked.push_back({(int)ci, e});
                    }
                    std::sort(ranked.begin(), ranked.end(), energy_less_nan_last);
                    if (deepMacrocycle) {
                        // MaxMin farthest-point diversity selection on endocyclic macrocycle dihedrals
                        // so we sample genuinely diverse macrocycle folds instead of vacuum-collapsed balls.
                        const int targetCount = std::min(autoMaxVariants, 6);
                        std::vector<std::vector<float>> poolXyz;
                        std::vector<std::vector<double>> poolDih;
                        for (const auto &[ci, e] : ranked) {
                            if (std::isfinite(minE) && std::isfinite(e) && e > minE + energyWindow) break;
                            const auto &conf = embedMol.getConformer(cids[ci]);
                            std::vector<float> xyz(stride);
                            for (int a = 0; a < numAtoms; a++) {
                                const auto &pt = conf.getAtomPos(a);
                                xyz[3 * a + 0] = (float)pt.x;
                                xyz[3 * a + 1] = (float)pt.y;
                                xyz[3 * a + 2] = (float)pt.z;
                            }
                            std::vector<double> dih;
                            dih.reserve(sixPlusEndoQuads.size());
                            for (const auto &q : sixPlusEndoQuads) dih.push_back(dihedral_deg(xyz.data(), q));
                            poolXyz.push_back(std::move(xyz));
                            poolDih.push_back(std::move(dih));
                        }
                        auto dihDist = [](const std::vector<double> &a, const std::vector<double> &b) {
                            double sumSq = 0.0;
                            for (size_t k = 0; k < a.size(); k++) {
                                double d = std::fabs(a[k] - b[k]);
                                if (d > 180.0) d = 360.0 - d;
                                sumSq += d * d;
                            }
                            return std::sqrt(sumSq / std::max<size_t>(a.size(), 1));
                        };
                        std::vector<std::vector<double>> keptDih;
                        for (const auto &kept : coords) {
                            std::vector<double> dih;
                            dih.reserve(sixPlusEndoQuads.size());
                            for (const auto &q : sixPlusEndoQuads) dih.push_back(dihedral_deg(kept.data(), q));
                            keptDih.push_back(std::move(dih));
                        }
                        std::vector<bool> used(poolXyz.size(), false);
                        while ((int)coords.size() < targetCount) {
                            int bestIdx = -1;
                            double bestMinDist = -1.0;
                            for (size_t pi = 0; pi < poolXyz.size(); pi++) {
                                if (used[pi]) continue;
                                double minD = 1e9;
                                for (const auto &kd : keptDih) {
                                    minD = std::min(minD, dihDist(poolDih[pi], kd));
                                }
                                if (minD > bestMinDist) {
                                    bestMinDist = minD;
                                    bestIdx = (int)pi;
                                }
                            }
                            if (bestIdx < 0 || bestMinDist < 25.0) break;
                            used[bestIdx] = true;
                            keptDih.push_back(poolDih[bestIdx]);
                            addVariant(-1, false, std::move(poolXyz[bestIdx]), localEnergy(ranked[bestIdx].first));
                        }
                    } else {
                        for (const auto &[ci, e] : ranked) {
                            if ((int)coords.size() >= autoMaxVariants) break;
                            if (std::isfinite(minE) && std::isfinite(e) && e > minE + energyWindow) break;
                            const auto &conf = embedMol.getConformer(cids[ci]);
                            std::vector<float> xyz(stride);
                            for (int a = 0; a < numAtoms; a++) {
                                const auto &pt = conf.getAtomPos(a);
                                xyz[3 * a + 0] = (float)pt.x;
                                xyz[3 * a + 1] = (float)pt.y;
                                xyz[3 * a + 2] = (float)pt.z;
                            }
                            if (isDistinctRingFlip(xyz)) {
                                addVariant(-1, false, std::move(xyz), localEnergy(ci));
                            }
                        }
                    }
                }
            }
        }

        std::unique_ptr<DruseRingVariantSet, decltype(&druse_free_ring_variant_set)>
            set(new DruseRingVariantSet(), druse_free_ring_variant_set);
        set->count = (int32_t)coords.size();
        set->numAtoms = numAtoms;
        set->metalMinimized = metalMinimized;
        set->localEnergies = new double[coords.size()];
        std::copy(localEnergies.begin(), localEnergies.end(), set->localEnergies);
        set->sourceIndex = new int32_t[coords.size()];
        set->mirrored = new int32_t[coords.size()];
        set->positions = new float[coords.size() * stride];
        for (size_t v = 0; v < coords.size(); v++) {
            set->sourceIndex[v] = sourceIndex[v];
            set->mirrored[v] = mirrored[v];
            std::copy(coords[v].begin(), coords[v].end(), set->positions + v * stride);
        }
        return set.release();
    } catch (...) {
        return nullptr;
    }
}

void druse_free_ring_variant_set(DruseRingVariantSet *set) {
    if (!set) return;
    delete[] set->sourceIndex;
    delete[] set->localEnergies;
    delete[] set->mirrored;
    delete[] set->positions;
    delete set;
}

DruseMoleculeResult* druse_minimize_lbfgs(const char *smiles, const char *name, int32_t maxIters) {
    if (!smiles || !smiles[0]) return make_error("Empty SMILES");
    if (maxIters <= 0) maxIters = 2000;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return make_error("Failed to parse SMILES");

        MolOps::addHs(*mol);
        if (embed_molecule(*mol) < 0) return make_error("3D embedding failed");

        // The fourth RDKit argument is the nonbonded cutoff in Å.
        auto res = MMFF::MMFFOptimizeMolecule(*mol, maxIters, "MMFF94");
        if (res.first < 0) {
            MMFF::MMFFOptimizeMolecule(*mol, maxIters, "MMFF94s");
        }

        try { computeGasteigerCharges(*mol); } catch (...) {}

        return mol_to_result(*mol, name);
    } catch (const std::exception &e) {
        return make_error(e.what());
    } catch (...) {
        return make_error("Unknown error in L-BFGS minimization");
    }
}

double druse_mmff_strain_energy(const char *smiles, const float *heavyPositions, int32_t numHeavy) {
    if (!smiles || !heavyPositions || numHeavy <= 0) return NAN;
    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return NAN;

        MolOps::addHs(*mol);
        if (embed_molecule(*mol) < 0) return NAN;

        auto &conf = mol->getConformer();
        int heavyIdx = 0;
        for (unsigned i = 0; i < mol->getNumAtoms() && heavyIdx < numHeavy; i++) {
            if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) {
                conf.setAtomPos(i, RDGeom::Point3D(
                    heavyPositions[heavyIdx * 3],
                    heavyPositions[heavyIdx * 3 + 1],
                    heavyPositions[heavyIdx * 3 + 2]
                ));
                heavyIdx++;
            }
        }

        MMFF::MMFFMolProperties mmffProps(*mol);
        if (!mmffProps.isValid()) return NAN;

        std::unique_ptr<ForceFields::ForceField> ff(MMFF::constructForceField(*mol, &mmffProps));
        if (!ff) return NAN;

        for (unsigned i = 0; i < mol->getNumAtoms(); i++) {
            if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) {
                ff->fixedPoints().push_back(i);
            }
        }
        ff->minimize(200);

        return ff->calcEnergy();
    } catch (...) {
        return NAN;
    }
}

double druse_mmff_strain_energy_molblock(const char *molBlock, const float *heavyPositions, int32_t numHeavy) {
    if (!molBlock || !molBlock[0] || !heavyPositions || numHeavy <= 0) return NAN;
    try {
        std::unique_ptr<RWMol> mol(MolBlockToMol(std::string(molBlock), true, false, false));
        if (!mol) return NAN;

        int molHeavyCount = 0;
        for (const auto *atom : mol->atoms()) {
            if (atom->getAtomicNum() > 1) molHeavyCount++;
        }
        if (molHeavyCount != numHeavy) return NAN;

        bool hasImplicitH = false;
        for (const auto *atom : mol->atoms()) {
            if (atom->getTotalNumHs(false) > 0) {
                hasImplicitH = true;
                break;
            }
        }
        if (hasImplicitH) {
            MolOps::addHs(*mol, false, true);
        }
        if (mol->getNumConformers() == 0) {
            if (embed_molecule(*mol) < 0) return NAN;
        }

        auto &conf = mol->getConformer();
        int heavyIdx = 0;
        for (unsigned i = 0; i < mol->getNumAtoms() && heavyIdx < numHeavy; i++) {
            if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) {
                conf.setAtomPos(i, RDGeom::Point3D(
                    heavyPositions[heavyIdx * 3],
                    heavyPositions[heavyIdx * 3 + 1],
                    heavyPositions[heavyIdx * 3 + 2]
                ));
                heavyIdx++;
            }
        }

        MMFF::MMFFMolProperties mmffProps(*mol, "MMFF94");
        if (!mmffProps.isValid()) {
            MMFF::MMFFMolProperties mmffPropsS(*mol, "MMFF94s");
            if (!mmffPropsS.isValid()) return NAN;
            std::unique_ptr<ForceFields::ForceField> ff(MMFF::constructForceField(*mol, &mmffPropsS));
            if (!ff) return NAN;
            for (unsigned i = 0; i < mol->getNumAtoms(); i++) {
                if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) ff->fixedPoints().push_back(i);
            }
            ff->minimize(200);
            return ff->calcEnergy();
        }

        std::unique_ptr<ForceFields::ForceField> ff(MMFF::constructForceField(*mol, &mmffProps));
        if (!ff) return NAN;

        for (unsigned i = 0; i < mol->getNumAtoms(); i++) {
            if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) {
                ff->fixedPoints().push_back(i);
            }
        }
        ff->minimize(200);
        return ff->calcEnergy();
    } catch (...) {
        return NAN;
    }
}

double druse_mmff_local_min_energy_molblock(const char *molBlock, int32_t allPairs) {
    if (!molBlock || !molBlock[0]) return NAN;
    try {
        std::unique_ptr<RWMol> mol(MolBlockToMol(std::string(molBlock), true, false, false));
        if (!mol || mol->getNumConformers() == 0) return NAN;

        bool hasImplicitH = false;
        for (const auto *atom : mol->atoms()) {
            if (atom->getTotalNumHs(false) > 0) {
                hasImplicitH = true;
                break;
            }
        }
        if (hasImplicitH) {
            MolOps::addHs(*mol, false, true);
        }

        const double threshold = allPairs ? kRingMMFFThreshold : kDefaultMMFFThreshold;
        auto res = MMFF::MMFFOptimizeMolecule(*mol, 200, "MMFF94", threshold);
        if (res.first < 0) {
            res = MMFF::MMFFOptimizeMolecule(*mol, 200, "MMFF94s", threshold);
        }
        if (res.first < 0 || !std::isfinite(res.second)) return NAN;
        return res.second;
    } catch (...) {
        return NAN;
    }
}

double druse_mmff_reference_energy(const char *smiles) {
    if (!smiles || !smiles[0]) return NAN;
    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return NAN;

        MolOps::addHs(*mol);
        if (embed_molecule(*mol) < 0) return NAN;
        if (!mmff_minimize_single(*mol)) return NAN;

        MMFF::MMFFMolProperties mmffProps(*mol);
        if (!mmffProps.isValid()) return NAN;

        std::unique_ptr<ForceFields::ForceField> ff(MMFF::constructForceField(*mol, &mmffProps));
        if (!ff) return NAN;

        return ff->calcEnergy();
    } catch (...) {
        return NAN;
    }
}
