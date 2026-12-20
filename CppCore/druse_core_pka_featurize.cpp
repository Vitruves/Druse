// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core_internal.h"

// pKa GNN featurization & native MicrostateGPS enumerator/featurizer —
// reproduces Training/pka_microstate/{templates,microstates,sota_features}.py.

#include <GraphMol/RingInfo.h>
#include <GraphMol/MolStandardize/Charge.h>
#include <GraphMol/MolStandardize/Tautomer.h>
#include <GraphMol/MolOps.h>
#include <GraphMol/PeriodicTable.h>
#include <GraphMol/Substruct/SubstructMatch.h>
#include <GraphMol/PartialCharges/GasteigerCharges.h>
#include <GraphMol/ForceFieldHelpers/MMFF/MMFF.h>
#include <GraphMol/Descriptors/Crippen.h>
#include <GraphMol/Descriptors/MolSurf.h>
#include <GraphMol/Descriptors/EState.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

// Element vocabulary (must match train_pka.py ELEMENT_MAP)
static int elementIndex(int atomicNum) {
    switch (atomicNum) {
        case 1:  return 0;   // H
        case 6:  return 1;   // C
        case 7:  return 2;   // N
        case 8:  return 3;   // O
        case 9:  return 4;   // F
        case 15: return 5;   // P
        case 16: return 6;   // S
        case 17: return 7;   // Cl
        case 35: return 8;   // Br
        case 34: return 9;   // Se
        case 5:  return 10;  // B
        case 14: return 11;  // Si
        case 53: return 12;  // I
        default: return 13;  // other
    }
}

// Pauling electronegativity / 3.98  (must match train_pka.py)
static float scaledEN(int atomicNum) {
    constexpr float MAX_EN = 3.98f;
    switch (atomicNum) {
        case 1:  return 2.20f / MAX_EN;
        case 6:  return 2.55f / MAX_EN;
        case 7:  return 3.04f / MAX_EN;
        case 8:  return 3.44f / MAX_EN;
        case 9:  return 3.98f / MAX_EN;
        case 15: return 2.19f / MAX_EN;
        case 16: return 2.58f / MAX_EN;
        case 17: return 3.16f / MAX_EN;
        case 35: return 2.96f / MAX_EN;
        case 34: return 2.55f / MAX_EN;
        case 5:  return 2.04f / MAX_EN;
        case 14: return 1.90f / MAX_EN;
        case 53: return 2.66f / MAX_EN;
        default: return 2.50f / MAX_EN;
    }
}

DrusePKaGraphResult* druse_featurize_pka_graph(const char *smiles) {
    auto *result = new DrusePKaGraphResult();
    memset(result, 0, sizeof(DrusePKaGraphResult));
    result->atomFeatures = new float[PKA_MAX_ATOMS * PKA_ATOM_FEAT]();
    result->bondFeatures = new float[PKA_MAX_EDGES * PKA_BOND_FEAT]();
    result->edgeSrc = new int32_t[PKA_MAX_EDGES]();
    result->edgeDst = new int32_t[PKA_MAX_EDGES]();

    if (!smiles || !smiles[0]) {
        result->success = false;
        snprintf(result->errorMessage, 256, "Empty SMILES");
        return result;
    }

    try {
        // Keep the input atom order: callers interpret the per-atom predictions
        // as indices into this same SMILES (druse_prepare_ligand_ensemble_ex,
        // druse_detect_ionizable_sites). The message-passing GNN is
        // permutation-equivariant, so canonical reordering is not needed.
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) {
            result->success = false;
            snprintf(result->errorMessage, 256, "Invalid SMILES");
            return result;
        }

        // Predict on the same neutral reference graph that receives the site edits.
        MolStandardize::Uncharger().unchargeInPlace(*mol);
        int nAtoms = mol->getNumAtoms();
        if (nAtoms > PKA_MAX_ATOMS) {
            result->success = false;
            snprintf(result->errorMessage, 256, "Too many atoms: %d (max %d)", nAtoms, PKA_MAX_ATOMS);
            return result;
        }

        const auto *ri = mol->getRingInfo();

        // Atom features [N, 25] — row-major
        for (int i = 0; i < nAtoms; i++) {
            float *feat = &result->atomFeatures[i * PKA_ATOM_FEAT];
            const Atom *atom = mol->getAtomWithIdx(i);
            int an = atom->getAtomicNum();

            // Element one-hot (0-13)
            feat[elementIndex(an)] = 1.0f;

            // Degree / 6 (14)
            feat[14] = std::min((int)atom->getDegree(), 6) / 6.0f;

            // Hybridization (15-17): sp, sp2, sp3
            auto hyb = atom->getHybridization();
            if (hyb == Atom::SP)       feat[15] = 1.0f;
            else if (hyb == Atom::SP2) feat[16] = 1.0f;
            else if (hyb == Atom::SP3) feat[17] = 1.0f;

            // Aromaticity (18)
            feat[18] = atom->getIsAromatic() ? 1.0f : 0.0f;

            // Formal charge / 2, clipped to [-1, 1] (19)
            feat[19] = std::max(-2, std::min(2, atom->getFormalCharge())) / 2.0f;

            // In ring (20)
            feat[20] = (ri && ri->numAtomRings(i) > 0) ? 1.0f : 0.0f;

            // Total Hs / 4 (21)
            feat[21] = std::min((int)atom->getTotalNumHs(), 4) / 4.0f;

            // Electronegativity (22)
            feat[22] = scaledEN(an);

            // Radical electrons / 2 (23)
            feat[23] = std::min((int)atom->getNumRadicalElectrons(), 2) / 2.0f;

            // Is heteroatom (24)
            feat[24] = (an != 1 && an != 6) ? 1.0f : 0.0f;
        }

        // Build edges (both directions per bond)
        int nEdges = 0;
        for (auto bondIt = mol->beginBonds(); bondIt != mol->endBonds(); ++bondIt) {
            if (nEdges + 2 > PKA_MAX_EDGES) break;

            const Bond *bond = *bondIt;
            int a1 = bond->getBeginAtomIdx();
            int a2 = bond->getEndAtomIdx();

            // Bond features [10]
            float bf[PKA_BOND_FEAT] = {};

            // Bond type one-hot (0-3)
            auto bt = bond->getBondType();
            if (bt == Bond::SINGLE)       bf[0] = 1.0f;
            else if (bt == Bond::DOUBLE)  bf[1] = 1.0f;
            else if (bt == Bond::TRIPLE)  bf[2] = 1.0f;
            else if (bt == Bond::AROMATIC) bf[3] = 1.0f;

            // Conjugated (4)
            bf[4] = bond->getIsConjugated() ? 1.0f : 0.0f;

            // In ring (5)
            bool inRing = ri && ri->numBondRings(bond->getIdx()) > 0;
            bf[5] = inRing ? 1.0f : 0.0f;

            // Ring size (6-8): 5, 6, other
            if (inRing && ri) {
                for (const auto &ring : ri->atomRings()) {
                    bool hasA1 = false, hasA2 = false;
                    for (int idx : ring) {
                        if (idx == a1) hasA1 = true;
                        if (idx == a2) hasA2 = true;
                    }
                    if (hasA1 && hasA2) {
                        int rsize = (int)ring.size();
                        if (rsize == 5)      bf[6] = 1.0f;
                        else if (rsize == 6) bf[7] = 1.0f;
                        else                 bf[8] = 1.0f;
                        break;
                    }
                }
            }

            // Stereo (9)
            bf[9] = (bond->getStereo() != Bond::STEREONONE) ? 1.0f : 0.0f;

            // Forward edge
            result->edgeSrc[nEdges] = a1;
            result->edgeDst[nEdges] = a2;
            memcpy(&result->bondFeatures[nEdges * PKA_BOND_FEAT], bf, sizeof(bf));
            nEdges++;

            // Reverse edge
            result->edgeSrc[nEdges] = a2;
            result->edgeDst[nEdges] = a1;
            memcpy(&result->bondFeatures[nEdges * PKA_BOND_FEAT], bf, sizeof(bf));
            nEdges++;
        }

        // Self-loop fallback for single-atom molecules
        if (nEdges == 0 && nAtoms > 0) {
            result->edgeSrc[0] = 0;
            result->edgeDst[0] = 0;
            nEdges = 1;
        }

        result->numAtoms = nAtoms;
        result->numEdges = nEdges;
        result->success = true;

    } catch (const std::exception &e) {
        result->success = false;
        snprintf(result->errorMessage, 256, "%s", e.what());
    } catch (...) {
        result->success = false;
        snprintf(result->errorMessage, 256, "Unknown error");
    }

    return result;
}

void druse_free_pka_graph(DrusePKaGraphResult *result) {
    if (!result) return;
    delete[] result->atomFeatures;
    delete[] result->bondFeatures;
    delete[] result->edgeSrc;
    delete[] result->edgeDst;
    delete result;
}

// ============================================================================
// MARK: - MicrostateGPS Native Enumerator & V3 Featurizer
// ============================================================================

namespace {

constexpr int kGpsMaxTautomers = 8;
constexpr int kGpsMaxProtonations = 3;
constexpr int kGpsMaxDeprotonations = 4;
constexpr int kGpsMaxChanges = 5;
constexpr int kGpsMaxSites = 10;
constexpr int kGpsMaxAtoms = 128;

constexpr uint8_t kSpdMaxDist = 8;
constexpr uint8_t kSpdUnreachable = 9;
constexpr uint8_t kSpdHBond5Ring = 10;
constexpr uint8_t kSpdHBond6Ring = 11;

struct GpsSiteTemplate {
    const char *name;
    bool isAcid;
    const char *smarts;
    int priority;
};

struct CompiledSiteTemplate {
    const char *name;
    bool isAcid;
    int priority;
    std::unique_ptr<RWMol> pattern;
};

const std::vector<CompiledSiteTemplate>& getGpsSiteTemplates() {
    static const std::vector<CompiledSiteTemplate> kCompiled = [] {
        // Exact mirror of Training/pka_microstate/templates.py
        const char *kAcylLike = "$(N-[#6,#16,#15]=[#7,#8,#16])";
        std::string aliphAmine = std::string("[NX3;+0;!") + kAcylLike +
            ";!$(N-a);!$(N-[CX3]=[CX3]);!$(N-[#7,#8]=*);!$(N-C#N)]";
        std::string arylAmine = std::string("[NX3;+0;!") + kAcylLike + "]-a";

        std::vector<std::tuple<const char*, bool, std::string, int>> defs = {
            {"carboxylic",       true,  "[OX2H1;+0][CX3]=[O,S]", 0},
            {"oxyacid_SPB",      true,  "[OX2H1;+0][#16,#15,#5]", 0},
            {"phenol_enol",      true,  "[OX2H1;+0]-[c,$([CX3]=[CX3])]", 1},
            {"thiol",            true,  "[SX2H1;+0]", 1},
            {"selenol",          true,  "[SeX2H1;+0]", 2},
            {"azole_NH",         true,  "[nX3H1;+0]", 1},
            {"sulfonamide_NH",   true,  "[NX3;H1,H2;+0]S(=O)=O", 1},
            {"imide_NH",         true,  "[NX3H1;+0]([CX3]=[O,S])[CX3]=O", 1},
            {"hydroxamic_oxime", true,  "[OX2H1;+0][#7]", 2},
            {"amide_NH",         true,  "[NX3;H1,H2;+0][CX3]=[O,S]", 3},
            {"carbon_acid",      true,  "[CX4;H1,H2;+0]([$([CX3]=O),$(C#N),$([N+](=O)[O-])])[$([CX3]=O),$(C#N),$([N+](=O)[O-])]", 4},
            {"amidine_imine",    false, "[NX2;+0;!a]=[CX3]-[#7]", 0},
            {"pyridine_like",    false, "[nX2;+0]", 0},
            {"aliphatic_amine",  false, aliphAmine, 0},
            {"aryl_amine",       false, arylAmine, 1},
            {"imine",            false, "[NX2;+0;!a]=[#6]", 2},
        };
        // Stable sort by priority ascending (matching templates.py)
        std::stable_sort(defs.begin(), defs.end(), [](const auto &a, const auto &b) {
            return std::get<3>(a) < std::get<3>(b);
        });
        std::vector<CompiledSiteTemplate> out;
        out.reserve(defs.size());
        for (const auto &d : defs) {
            std::unique_ptr<RWMol> pat(SmartsToMol(std::get<2>(d)));
            if (pat) {
                out.push_back({std::get<0>(d), std::get<1>(d), std::get<3>(d), std::move(pat)});
            }
        }
        return out;
    }();
    return kCompiled;
}

const ROMol* getAliphaticEnolPattern() {
    static const std::unique_ptr<RWMol> kPat(SmartsToMol("[OX2H1]-[CX3]=[#6,#7]"));
    return kPat.get();
}

/// Resonance-invariant signature (net charge, canonical isotope-labelled single-bond skeleton).
std::pair<int, std::string> microstateSignature(const ROMol &mol) {
    RWMol graph;
    for (unsigned i = 0; i < mol.getNumAtoms(); i++) {
        const Atom *a = mol.getAtomWithIdx(i);
        Atom node(a->getAtomicNum());
        node.setNoImplicit(true);
        node.setIsotope(1u + a->getTotalNumHs());
        graph.addAtom(&node, true, false);
    }
    for (auto bi = mol.beginBonds(); bi != mol.endBonds(); ++bi) {
        graph.addBond((*bi)->getBeginAtomIdx(), (*bi)->getEndAtomIdx(), Bond::SINGLE);
    }
    return {MolOps::getFormalCharge(mol), MolToSmiles(graph)};
}

bool isPlausibleTautomer(const ROMol &taut, const ROMol &parent) {
    if (taut.getNumAtoms() != parent.getNumAtoms()) return false;
    for (unsigned i = 0; i < parent.getNumAtoms(); i++) {
        const Atom *a = taut.getAtomWithIdx(i);
        const Atom *b = parent.getAtomWithIdx(i);
        if (a->getAtomicNum() != b->getAtomicNum()) return false;
        if (a->getAtomicNum() == 6 && a->getTotalNumHs() != b->getTotalNumHs()) return false;
    }
    if (const ROMol *enol = getAliphaticEnolPattern()) {
        std::vector<MatchVectType> mTaut, mParent;
        SubstructMatch(taut, *enol, mTaut);
        SubstructMatch(parent, *enol, mParent);
        if (mTaut.size() > mParent.size()) return false;
    }
    return true;
}

std::vector<std::unique_ptr<RWMol>> enumerateTautomersGps(const ROMol &parent) {
    std::vector<std::unique_ptr<RWMol>> unique;
    unique.push_back(std::make_unique<RWMol>(parent));
    std::string parentKey = MolToSmiles(parent, false);
    std::set<std::string> seen = {parentKey};

    struct ScoredTaut {
        int score;
        std::string key;
        std::unique_ptr<RWMol> mol;
    };
    std::vector<ScoredTaut> found;

    try {
        MolStandardize::TautomerEnumerator enumerator;
        enumerator.setMaxTautomers(kGpsMaxTautomers * 3);
        enumerator.setMaxTransforms(100);
        auto res = enumerator.enumerate(parent);
        for (const auto &tPtr : res.tautomers()) {
            if (!tPtr) continue;
            auto taut = std::make_unique<RWMol>(*tPtr);
            try {
                MolOps::sanitizeMol(*taut);
            } catch (...) {
                continue;
            }
            if (!isPlausibleTautomer(*taut, parent)) continue;
            std::string key = MolToSmiles(*taut, false);
            if (key != parentKey) {
                int sc = MolStandardize::TautomerScoringFunctions::scoreTautomer(*taut);
                found.push_back({sc, std::move(key), std::move(taut)});
            }
        }
    } catch (...) {
    }

    std::sort(found.begin(), found.end(), [](const ScoredTaut &a, const ScoredTaut &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.key < b.key;
    });
    for (auto &f : found) {
        if ((int)unique.size() >= kGpsMaxTautomers) break;
        if (seen.insert(f.key).second) {
            unique.push_back(std::move(f.mol));
        }
    }
    return unique;
}

std::vector<std::pair<int, bool>> candidateSitesGps(const ROMol &mol) {
    const auto &templates = getGpsSiteTemplates();
    std::map<int, std::pair<int, bool>> taken; // atomIdx -> (rank, isAcid)
    for (int rank = 0; rank < (int)templates.size(); rank++) {
        std::vector<MatchVectType> matches;
        SubstructMatch(mol, *templates[rank].pattern, matches);
        for (const auto &m : matches) {
            if (!m.empty()) {
                int aidx = m[0].second;
                taken.emplace(aidx, std::make_pair(rank, templates[rank].isAcid));
            }
        }
    }
    std::vector<std::tuple<int, int, bool>> ordered;
    ordered.reserve(taken.size());
    for (const auto &kv : taken) {
        ordered.emplace_back(kv.second.first, kv.first, kv.second.second);
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
        if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
        return std::get<1>(a) < std::get<1>(b);
    });
    if ((int)ordered.size() > kGpsMaxSites) ordered.resize(kGpsMaxSites);
    std::vector<std::pair<int, bool>> out;
    out.reserve(ordered.size());
    for (const auto &t : ordered) {
        out.emplace_back(std::get<1>(t), std::get<2>(t));
    }
    return out;
}

std::unique_ptr<RWMol> applySiteEditsGps(
    const ROMol &mol,
    const std::vector<int> &protonate,
    const std::vector<int> &deprotonate
) {
    auto state = std::make_unique<RWMol>(mol);
    for (int idx : protonate) {
        Atom *atom = state->getAtomWithIdx(idx);
        atom->setFormalCharge(atom->getFormalCharge() + 1);
        atom->setNumExplicitHs((unsigned)(atom->getTotalNumHs() + 1));
        atom->setNoImplicit(true);
    }
    for (int idx : deprotonate) {
        Atom *atom = state->getAtomWithIdx(idx);
        int curH = (int)atom->getTotalNumHs();
        if (curH <= 0) return nullptr;
        atom->setFormalCharge(atom->getFormalCharge() - 1);
        atom->setNumExplicitHs((unsigned)(curH - 1));
        atom->setNoImplicit(true);
    }
    try {
        MolOps::sanitizeMol(*state);
    } catch (...) {
        return nullptr;
    }
    return state;
}

void generateCombinations(
    const std::vector<int> &items,
    int k,
    int start,
    std::vector<int> &cur,
    std::vector<std::vector<int>> &out
) {
    if ((int)cur.size() == k) {
        out.push_back(cur);
        return;
    }
    for (int i = start; i <= (int)items.size() - (k - (int)cur.size()); i++) {
        cur.push_back(items[i]);
        generateCombinations(items, k, i + 1, cur, out);
        cur.pop_back();
    }
}

struct FeaturizedMicrostate {
    std::vector<float> x;          // [N * 55]
    std::vector<float> edgeAttr;   // [E * 14] sorted by src
    std::vector<int32_t> edgeSrc;  // [E]
    std::vector<int32_t> edgeDst;  // [E]
    std::vector<uint8_t> spd;      // [N * N]
    float glob[3];
    int nAtoms = 0;
    int nEdges = 0;
};

bool featurizeMicrostateGps(const std::string &smiles, FeaturizedMicrostate &out) {
    std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
    if (!mol) return false;
    int n = (int)mol->getNumAtoms();
    if (n <= 0 || n > kGpsMaxAtoms) return false;

    const auto *ri = mol->getRingInfo();
    std::vector<int> atomRings(n, 0);
    std::vector<std::array<bool, 5>> atomRSize(n, {false, false, false, false, false});
    if (ri) {
        for (const auto &ring : ri->atomRings()) {
            int rlen = (int)ring.size();
            int slot = (rlen >= 3) ? std::min(rlen - 3, 4) : 0;
            for (int idx : ring) {
                if (idx >= 0 && idx < n) {
                    atomRings[idx] += 1;
                    atomRSize[idx][slot] = true;
                }
            }
        }
    }

    int nBonds = (int)mol->getNumBonds();
    std::vector<std::array<bool, 5>> bondRSize(nBonds, {false, false, false, false, false});
    if (ri) {
        for (const auto &bring : ri->bondRings()) {
            int rlen = (int)bring.size();
            int slot = (rlen >= 3) ? std::min(rlen - 3, 4) : 0;
            for (int bidx : bring) {
                if (bidx >= 0 && bidx < nBonds) {
                    bondRSize[bidx][slot] = true;
                }
            }
        }
    }

    // Gasteiger partial charges
    std::vector<float> gasteiger(n, 0.0f);
    try {
        computeGasteigerCharges(*mol);
        for (int i = 0; i < n; i++) {
            const Atom *a = mol->getAtomWithIdx(i);
            if (a->hasProp("_GasteigerCharge")) {
                double q = a->getProp<double>("_GasteigerCharge");
                if (std::isfinite(q)) {
                    gasteiger[i] = (float)std::max(-1.5, std::min(1.5, q));
                }
            }
        }
    } catch (...) {
    }

    // MMFF94 partial charges (fallback to Gasteiger)
    std::vector<float> mmffQ = gasteiger;
    try {
        auto molH = std::make_unique<RWMol>(*mol);
        MolOps::addHs(*molH);
        if (molH) {
            MMFF::MMFFMolProperties mmffProps(*molH, "MMFF94");
            if (mmffProps.isValid()) {
                for (int i = 0; i < n; i++) {
                    double q = mmffProps.getMMFFPartialCharge(i);
                    if (std::isfinite(q)) {
                        mmffQ[i] = (float)std::max(-1.5, std::min(1.5, q));
                    }
                }
            }
        }
    } catch (...) {
    }

    // EState atomic indices
    std::vector<float> estate(n, 0.0f);
    try {
        auto es = Descriptors::calcEStateIndices(*mol);
        for (int i = 0; i < std::min(n, (int)es.size()); i++) {
            if (std::isfinite(es[i])) {
                estate[i] = (float)(std::asinh(es[i]) / 3.0);
            }
        }
    } catch (...) {
    }

    // Atomic LabuteASA contributions
    std::vector<float> labute(n, 0.0f);
    try {
        std::vector<double> vi(n, 0.0);
        double hContrib = 0.0;
        Descriptors::getLabuteAtomContribs(*mol, vi, hContrib);
        for (int i = 0; i < std::min(n, (int)vi.size()); i++) {
            if (std::isfinite(vi[i])) {
                labute[i] = (float)(std::max(0.0, std::min(20.0, vi[i])) / 20.0);
            }
        }
    } catch (...) {
    }

    // Crippen logP & MR atom contribs
    std::vector<double> crippenLogP(n, 0.0), crippenMR(n, 0.0);
    try {
        Descriptors::getCrippenAtomContribs(*mol, crippenLogP, crippenMR);
    } catch (...) {
    }

    // Atomic TPSA contribs
    std::vector<double> tpsaContribs(n, 0.0);
    try {
        Descriptors::getTPSAAtomContribs(*mol, tpsaContribs);
    } catch (...) {
    }

    const PeriodicTable *pt = PeriodicTable::getTable();
    out.x.assign(n * PKA_GPS_ATOM_FEAT, 0.0f);
    std::vector<uint8_t> isDonor(n, 0), isAcceptor(n, 0);
    double totalCharge = 0.0;

    for (int i = 0; i < n; i++) {
        const Atom *atom = mol->getAtomWithIdx(i);
        int z = atom->getAtomicNum();
        int nhRaw = (int)atom->getTotalNumHs();
        int fc = atom->getFormalCharge();
        totalCharge += fc;

        if ((z == 7 || z == 8 || z == 16) && nhRaw > 0) isDonor[i] = 1;
        if ((z == 7 || z == 8 || z == 9 || z == 16) && fc <= 0) {
            if (!(z == 7 && (int)atom->getTotalValence() >= 4)) {
                isAcceptor[i] = 1;
            }
        }

        float *f = &out.x[i * PKA_GPS_ATOM_FEAT];
        f[elementIndex(z)] = 1.0f;
        int deg = std::max(0, std::min(6, (int)atom->getDegree()));
        f[14 + deg] = 1.0f;
        int fcClip = std::max(-2, std::min(2, fc));
        f[21 + (fcClip + 2)] = 1.0f;
        f[26] = fcClip / 2.0f;
        int nhClip = std::max(0, std::min(4, nhRaw));
        f[27 + nhClip] = 1.0f;
        auto hyb = atom->getHybridization();
        int hybIdx = (hyb == Atom::SP) ? 0 : (hyb == Atom::SP2) ? 1 : (hyb == Atom::SP3) ? 2 : 3;
        f[32 + hybIdx] = 1.0f;
        f[36] = atom->getIsAromatic() ? 1.0f : 0.0f;
        f[37] = (ri && ri->numAtomRings(i) > 0) ? 1.0f : 0.0f;
        for (int s = 0; s < 5; s++) {
            if (atomRSize[i][s]) f[38 + s] = 1.0f;
        }
        f[43] = std::min(atomRings[i], 4) / 4.0f;
        f[44] = scaledEN(z);
        double rcov = pt ? pt->getRcovalent(z) : 1.5;
        f[45] = (float)(std::min(rcov, 2.5) / 2.0);
        f[46] = std::min((int)atom->getTotalValence(), 6) / 6.0f;
        f[47] = (z != 1 && z != 6) ? 1.0f : 0.0f;
        f[48] = gasteiger[i];
        double lp = (i < (int)crippenLogP.size()) ? crippenLogP[i] : 0.0;
        double mr = (i < (int)crippenMR.size()) ? crippenMR[i] : 0.0;
        double tp = (i < (int)tpsaContribs.size()) ? tpsaContribs[i] : 0.0;
        f[49] = std::isfinite(lp) ? (float)(std::max(-2.0, std::min(2.0, lp)) / 2.0) : 0.0f;
        f[50] = std::isfinite(mr) ? (float)(std::max(0.0, std::min(10.0, mr)) / 10.0) : 0.0f;
        f[51] = std::isfinite(tp) ? (float)(std::max(0.0, std::min(40.0, tp)) / 40.0) : 0.0f;
        f[52] = mmffQ[i];
        f[53] = estate[i];
        f[54] = labute[i];
    }

    // Build directed edges and sort by src for coalesced CSR traversal on Metal
    struct RawEdge {
        int32_t src;
        int32_t dst;
        float feat[PKA_GPS_BOND_FEAT];
    };
    std::vector<RawEdge> edges;
    edges.reserve(std::max(1, nBonds * 2));
    for (int bidx = 0; bidx < nBonds; bidx++) {
        const Bond *bond = mol->getBondWithIdx(bidx);
        float bf[PKA_GPS_BOND_FEAT] = {};
        auto bt = bond->getBondType();
        int btIdx = (bt == Bond::SINGLE) ? 0 : (bt == Bond::DOUBLE) ? 1
                  : (bt == Bond::TRIPLE) ? 2 : (bt == Bond::AROMATIC) ? 3 : 0;
        bf[btIdx] = 1.0f;
        bf[4] = (float)(std::min(bond->getBondTypeAsDouble(), 3.0) / 3.0);
        bool isConj = bond->getIsConjugated();
        bool inRing = ri && ri->numBondRings(bidx) > 0;
        bf[5] = isConj ? 1.0f : 0.0f;
        bf[6] = inRing ? 1.0f : 0.0f;
        for (int s = 0; s < 5; s++) {
            if (bondRSize[bidx][s]) bf[7 + s] = 1.0f;
        }
        bf[12] = (bond->getStereo() != Bond::STEREONONE) ? 1.0f : 0.0f;
        bf[13] = (!inRing && bt == Bond::SINGLE && !isConj) ? 1.0f : 0.0f;

        int i = (int)bond->getBeginAtomIdx();
        int j = (int)bond->getEndAtomIdx();
        RawEdge e1{i, j, {}};
        memcpy(e1.feat, bf, sizeof(bf));
        RawEdge e2{j, i, {}};
        memcpy(e2.feat, bf, sizeof(bf));
        edges.push_back(e1);
        edges.push_back(e2);
    }
    if (edges.empty()) {
        RawEdge self{0, 0, {}};
        edges.push_back(self);
    }
    std::stable_sort(edges.begin(), edges.end(), [](const RawEdge &a, const RawEdge &b) {
        return a.src < b.src;
    });

    out.nAtoms = n;
    out.nEdges = (int)edges.size();
    out.edgeSrc.resize(out.nEdges);
    out.edgeDst.resize(out.nEdges);
    out.edgeAttr.resize(out.nEdges * PKA_GPS_BOND_FEAT);
    for (int e = 0; e < out.nEdges; e++) {
        out.edgeSrc[e] = edges[e].src;
        out.edgeDst[e] = edges[e].dst;
        memcpy(&out.edgeAttr[e * PKA_GPS_BOND_FEAT], edges[e].feat, sizeof(edges[e].feat));
    }

    // Shortest-path distance matrix + 5/6-membered intramolecular H-bond chelates
    const double *dm = MolOps::getDistanceMat(*mol);
    out.spd.resize(n * n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double d = dm ? dm[i * n + j] : (i == j ? 0.0 : 1e9);
            uint8_t bucket = (d > 1e6) ? kSpdUnreachable : (uint8_t)std::min((int)std::llround(d), (int)kSpdMaxDist);
            bool da = (isDonor[i] && isAcceptor[j]) || (isAcceptor[i] && isDonor[j]);
            if (da) {
                if (bucket == 3) bucket = kSpdHBond5Ring;
                else if (bucket == 4) bucket = kSpdHBond6Ring;
            }
            out.spd[i * n + j] = bucket;
        }
    }

    out.glob[0] = (float)(std::max(-4.0, std::min(4.0, totalCharge)) / 4.0);
    out.glob[1] = (float)(std::min(16.0, totalCharge * totalCharge) / 16.0);
    out.glob[2] = (float)(std::log((double)std::max(n, 1)) / 4.0);
    return true;
}

} // namespace

DrusePKaMicrostateBatch* druse_enumerate_microstates_gps(const char *smiles, int32_t maxStates) {
    auto *out = new DrusePKaMicrostateBatch();
    memset(out, 0, sizeof(DrusePKaMicrostateBatch));

    if (!smiles || !smiles[0]) {
        snprintf(out->errorMessage, sizeof(out->errorMessage), "Empty SMILES");
        return out;
    }
    int stateBudget = (maxStates > 0 && maxStates <= PKA_GPS_MAX_STATES) ? maxStates : PKA_GPS_MAX_STATES;

    try {
        std::unique_ptr<RWMol> rawMol(SmilesToMol(smiles));
        if (!rawMol) {
            snprintf(out->errorMessage, sizeof(out->errorMessage), "Invalid SMILES");
            return out;
        }

        // Largest heavy-atom fragment (preserving input atom order for single-component molecules)
        std::unique_ptr<RWMol> parent;
        auto frags = MolOps::getMolFrags(*rawMol, true);
        if (frags.size() <= 1) {
            parent = std::move(rawMol);
        } else {
            size_t bestIdx = 0;
            unsigned bestHeavy = 0;
            for (size_t i = 0; i < frags.size(); i++) {
                unsigned hc = frags[i]->getNumHeavyAtoms();
                if (hc > bestHeavy) {
                    bestHeavy = hc;
                    bestIdx = i;
                }
            }
            parent = std::make_unique<RWMol>(*frags[bestIdx]);
        }

        MolStandardize::Uncharger().unchargeInPlace(*parent);
        MolOps::sanitizeMol(*parent);
        int parentN = (int)parent->getNumAtoms();
        if (parentN <= 0 || parentN > kGpsMaxAtoms) {
            snprintf(out->errorMessage, sizeof(out->errorMessage), "Atom count %d out of range [1, %d]", parentN, kGpsMaxAtoms);
            return out;
        }

        int qRef = MolOps::getFormalCharge(*parent);
        std::string parentSmi = MolToSmiles(*parent);

        auto tautomers = enumerateTautomersGps(*parent);

        struct Plan {
            int nChanges;
            int order;
            int tautIdx;
            std::vector<int> prot;
            std::vector<int> deprot;
        };
        std::vector<Plan> plans;
        for (int ti = 0; ti < (int)tautomers.size(); ti++) {
            auto sites = candidateSitesGps(*tautomers[ti]);
            std::vector<int> bases, acids;
            for (const auto &s : sites) {
                if (s.second) acids.push_back(s.first);
                else bases.push_back(s.first);
            }
            for (int p = 0; p <= std::min(kGpsMaxProtonations, (int)bases.size()); p++) {
                std::vector<std::vector<int>> protCombos;
                std::vector<int> curP;
                generateCombinations(bases, p, 0, curP, protCombos);
                for (int d = 0; d <= std::min(kGpsMaxDeprotonations, (int)acids.size()); d++) {
                    if (p + d > kGpsMaxChanges) continue;
                    std::vector<std::vector<int>> deprotCombos;
                    std::vector<int> curD;
                    generateCombinations(acids, d, 0, curD, deprotCombos);
                    for (const auto &pc : protCombos) {
                        for (const auto &dc : deprotCombos) {
                            plans.push_back({p + d, (int)plans.size(), ti, pc, dc});
                        }
                    }
                }
            }
        }
        std::sort(plans.begin(), plans.end(), [](const Plan &a, const Plan &b) {
            if (a.nChanges != b.nChanges) return a.nChanges < b.nChanges;
            return a.order < b.order;
        });

        struct RouteEntry {
            int level = 0;
            int bestChargedAtoms = 1 << 20;
            std::string bestSmiles;
            std::vector<int32_t> bestParentHs;
            std::set<std::vector<int32_t>> placements;
        };
        std::map<std::pair<int, std::string>, RouteEntry> routes;
        bool truncated = false;

        for (const auto &plan : plans) {
            std::unique_ptr<RWMol> edited;
            const ROMol *statePtr = nullptr;
            if (!plan.prot.empty() || !plan.deprot.empty()) {
                edited = applySiteEditsGps(*tautomers[plan.tautIdx], plan.prot, plan.deprot);
                if (!edited) continue;
                statePtr = edited.get();
            } else {
                statePtr = tautomers[plan.tautIdx].get();
            }
            auto key = microstateSignature(*statePtr);
            auto it = routes.find(key);
            if (it == routes.end()) {
                if ((int)routes.size() >= stateBudget) {
                    truncated = true;
                    break;
                }
                it = routes.emplace(key, RouteEntry{}).first;
                it->second.level = key.first - qRef;
            }
            int chargedAtoms = 0;
            std::vector<int32_t> hVec(parentN, 0);
            for (int a = 0; a < parentN; a++) {
                const Atom *at = statePtr->getAtomWithIdx(a);
                if (at->getFormalCharge() != 0) chargedAtoms++;
                hVec[a] = (int32_t)at->getTotalNumHs();
            }
            std::string smi = MolToSmiles(*statePtr);
            auto &entry = it->second;
            if (entry.bestSmiles.empty() ||
                chargedAtoms < entry.bestChargedAtoms ||
                (chargedAtoms == entry.bestChargedAtoms && smi < entry.bestSmiles)) {
                entry.bestChargedAtoms = chargedAtoms;
                entry.bestSmiles = std::move(smi);
                entry.bestParentHs = hVec;
            }
            entry.placements.insert(std::move(hVec));
        }

        struct FinalState {
            std::string smiles;
            int level;
            int mult;
            std::vector<int32_t> parentHs;
            FeaturizedMicrostate feat;
        };
        std::vector<FinalState> states;
        states.reserve(routes.size());
        for (auto &kv : routes) {
            FinalState fs;
            fs.smiles = std::move(kv.second.bestSmiles);
            fs.level = kv.second.level;
            fs.mult = (int)kv.second.placements.size();
            fs.parentHs = std::move(kv.second.bestParentHs);
            states.push_back(std::move(fs));
        }
        std::sort(states.begin(), states.end(), [](const FinalState &a, const FinalState &b) {
            if (a.level != b.level) return a.level < b.level;
            return a.smiles < b.smiles;
        });

        // Featurize every surviving microstate
        std::vector<FinalState> validStates;
        validStates.reserve(states.size());
        int totalAtoms = 0, totalEdges = 0, totalSpd = 0;
        for (auto &st : states) {
            if (featurizeMicrostateGps(st.smiles, st.feat)) {
                totalAtoms += st.feat.nAtoms;
                totalEdges += st.feat.nEdges;
                totalSpd += st.feat.nAtoms * st.feat.nAtoms;
                validStates.push_back(std::move(st));
            }
        }
        if (validStates.empty()) {
            snprintf(out->errorMessage, sizeof(out->errorMessage), "No featurizable microstates");
            return out;
        }

        int M = (int)validStates.size();
        out->atomFeatures = new float[totalAtoms * PKA_GPS_ATOM_FEAT]();
        out->bondFeatures = new float[totalEdges * PKA_GPS_BOND_FEAT]();
        out->edgeSrc = new int32_t[totalEdges]();
        out->edgeDst = new int32_t[totalEdges]();
        out->spdMatrix = new uint8_t[totalSpd]();
        out->microGlob = new float[M * PKA_GPS_GLOB_FEAT]();
        out->microAtomOffset = new int32_t[M]();
        out->microAtomCount = new int32_t[M]();
        out->microEdgeOffset = new int32_t[M]();
        out->microEdgeCount = new int32_t[M]();
        out->microSpdOffset = new int32_t[M]();
        out->microLevel = new int32_t[M]();
        out->microMult = new int32_t[M]();
        out->microSmiles = new char*[M]();
        out->microParentHs = new int32_t[M * parentN]();

        int aOff = 0, eOff = 0, sOff = 0;
        for (int m = 0; m < M; m++) {
            const auto &st = validStates[m];
            const auto &ft = st.feat;
            out->microAtomOffset[m] = aOff;
            out->microAtomCount[m] = ft.nAtoms;
            out->microEdgeOffset[m] = eOff;
            out->microEdgeCount[m] = ft.nEdges;
            out->microSpdOffset[m] = sOff;
            out->microLevel[m] = st.level;
            out->microMult[m] = st.mult;
            out->microSmiles[m] = new char[st.smiles.size() + 1];
            memcpy(out->microSmiles[m], st.smiles.c_str(), st.smiles.size() + 1);
            memcpy(&out->microParentHs[m * parentN], st.parentHs.data(), parentN * sizeof(int32_t));
            memcpy(&out->atomFeatures[aOff * PKA_GPS_ATOM_FEAT], ft.x.data(), ft.x.size() * sizeof(float));
            memcpy(&out->bondFeatures[eOff * PKA_GPS_BOND_FEAT], ft.edgeAttr.data(), ft.edgeAttr.size() * sizeof(float));
            memcpy(&out->edgeSrc[eOff], ft.edgeSrc.data(), ft.nEdges * sizeof(int32_t));
            memcpy(&out->edgeDst[eOff], ft.edgeDst.data(), ft.nEdges * sizeof(int32_t));
            memcpy(&out->spdMatrix[sOff], ft.spd.data(), ft.spd.size() * sizeof(uint8_t));
            memcpy(&out->microGlob[m * PKA_GPS_GLOB_FEAT], ft.glob, PKA_GPS_GLOB_FEAT * sizeof(float));
            aOff += ft.nAtoms;
            eOff += ft.nEdges;
            sOff += ft.nAtoms * ft.nAtoms;
        }

        out->numMicrostates = M;
        out->numTautomers = (int)tautomers.size();
        out->totalAtoms = totalAtoms;
        out->totalEdges = totalEdges;
        out->totalSpd = totalSpd;
        out->parentNumAtoms = parentN;
        out->qRef = qRef;
        out->truncated = truncated;
        snprintf(out->parentSmiles, sizeof(out->parentSmiles), "%s", parentSmi.c_str());
        out->success = true;
    } catch (const std::exception &e) {
        out->success = false;
        snprintf(out->errorMessage, sizeof(out->errorMessage), "%s", e.what());
    } catch (...) {
        out->success = false;
        snprintf(out->errorMessage, sizeof(out->errorMessage), "Unknown error in microstate enumeration");
    }

    return out;
}

void druse_free_pka_microstates(DrusePKaMicrostateBatch *batch) {
    if (!batch) return;
    delete[] batch->atomFeatures;
    delete[] batch->bondFeatures;
    delete[] batch->edgeSrc;
    delete[] batch->edgeDst;
    delete[] batch->spdMatrix;
    delete[] batch->microGlob;
    delete[] batch->microAtomOffset;
    delete[] batch->microAtomCount;
    delete[] batch->microEdgeOffset;
    delete[] batch->microEdgeCount;
    delete[] batch->microSpdOffset;
    delete[] batch->microLevel;
    delete[] batch->microMult;
    if (batch->microSmiles) {
        for (int i = 0; i < batch->numMicrostates; i++) {
            delete[] batch->microSmiles[i];
        }
        delete[] batch->microSmiles;
    }
    delete[] batch->microParentHs;
    delete batch;
}
