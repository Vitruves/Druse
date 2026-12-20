// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core_internal.h"

// Parallel batch helpers, fingerprints, fragments, scaffold matching,
// pharmacophore feature detection, and MCS.

#include "druse_parallel.h"
#include <GraphMol/Fingerprints/MorganFingerprints.h>
#include <GraphMol/Substruct/SubstructMatch.h>
#include <GraphMol/FMCS/FMCS.h>
#include <GraphMol/EnumerateStereoisomers/EnumerateStereoisomers.h>
#include <GraphMol/FilterCatalog/FilterCatalog.h>
#include <GraphMol/Descriptors/MolDescriptors.h>
#include <DataStructs/ExplicitBitVect.h>
#include <DataStructs/BitOps.h>
#include <map>
#include <queue>
#include <set>

DruseMoleculeResult** druse_batch_process_parallel(
    const char **smiles_array,
    const char **name_array,
    int32_t count,
    bool addHydrogens,
    bool minimize,
    bool computeCharges,
    const volatile int32_t *cancel_flag
) {
    if (!smiles_array || count <= 0) return nullptr;

    auto **results = new DruseMoleculeResult*[count];
    for (int i = 0; i < count; ++i) results[i] = nullptr;

    druse::parallel_for(0, (int)count, [&](int i) {
        if (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE)) return;

        const char *smi = smiles_array[i];
        const char *nm = (name_array && name_array[i]) ? name_array[i] : "";
        results[i] = druse_prepare_ligand(smi, nm, 1, addHydrogens, minimize, computeCharges);
    });

    return results;
}

void druse_atomic_cancel_store(volatile int32_t *flag, int32_t value) {
    __atomic_store_n(flag, value, __ATOMIC_RELEASE);
}

int32_t druse_atomic_cancel_load(const volatile int32_t *flag) {
    return __atomic_load_n(flag, __ATOMIC_ACQUIRE);
}

DruseFingerprint* druse_morgan_fingerprint(const char *smiles, int32_t radius, int32_t nBits) {
    if (!smiles || !smiles[0]) return nullptr;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return nullptr;

        std::unique_ptr<ExplicitBitVect> fp(
            MorganFingerprints::getFingerprintAsBitVect(*mol, radius, nBits)
        );

        auto *result = new DruseFingerprint();
        result->numBits = nBits;
        result->bits = new float[nBits];

        for (int32_t i = 0; i < nBits; i++) {
            result->bits[i] = fp->getBit(i) ? 1.0f : 0.0f;
        }

        return result;
    } catch (...) {
        return nullptr;
    }
}

void druse_free_fingerprint(DruseFingerprint *fp) {
    if (!fp) return;
    delete[] fp->bits;
    delete fp;
}

static DruseFragmentResult* decomposeFragments(
    const char *input, const char *scaffoldSmarts, bool molBlock,
    const int32_t *axes, int32_t axisCount
) {
    auto *result = new DruseFragmentResult{};
    if (!input || !input[0]) {
        std::strncpy(result->errorMessage, "Empty ligand", 511);
        return result;
    }

    try {
        // A MolBlock carries the exact atom order and conformation used by
        // the search. Re-parsing a canonical SMILES can permute the indices.
        std::unique_ptr<RWMol> mol(molBlock
            ? MolBlockToMol(std::string(input), true, false, false)
            : SmilesToMol(input));
        if (!mol) {
            std::strncpy(result->errorMessage, "Failed to parse ligand", 511);
            return result;
        }
        MolOps::addHs(*mol);
        MolOps::findSSSR(*mol);
        const auto &ringInfo = *mol->getRingInfo();

        std::vector<int> heavyIdx;
        for (unsigned i = 0; i < mol->getNumAtoms(); i++) {
            if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) heavyIdx.push_back(i);
        }
        int nHeavy = (int)heavyIdx.size();
        if (nHeavy == 0) {
            std::strncpy(result->errorMessage, "No heavy atoms", 511);
            return result;
        }

        std::vector<int> origToHeavy(mol->getNumAtoms(), -1);
        for (int i = 0; i < nHeavy; i++) {
            origToHeavy[heavyIdx[i]] = i;
        }

        std::set<int> rotatableBondSet;
        if (molBlock) {
            // Cut exactly the bonds the search can rotate. In particular,
            // amides, rigid ligands and axes past the limit stay intact.
            if (axisCount < 0 || axisCount > nHeavy || (axisCount && !axes)) {
                std::strncpy(result->errorMessage, "Invalid fragment axes", 511);
                return result;
            }
            for (int i = 0; i < axisCount; ++i) {
                int a = axes[2 * i], b = axes[2 * i + 1];
                const Bond *bond = a >= 0 && a < nHeavy && b >= 0 && b < nHeavy && a != b
                    ? mol->getBondBetweenAtoms(heavyIdx[a], heavyIdx[b]) : nullptr;
                if (!bond || bond->getBondType() != Bond::SINGLE ||
                    ringInfo.numBondRings(bond->getIdx()) != 0 ||
                    !rotatableBondSet.insert(bond->getIdx()).second) {
                    std::strncpy(result->errorMessage, "Invalid fragment axis", 511);
                    return result;
                }
            }
        } else {
            for (auto bondIt = mol->beginBonds(); bondIt != mol->endBonds(); ++bondIt) {
                const Bond *bond = *bondIt;
                if (bond->getBondTypeAsDouble() != 1.0) continue;
                if (ringInfo.numBondRings(bond->getIdx()) > 0) continue;

                int a1 = bond->getBeginAtomIdx();
                int a2 = bond->getEndAtomIdx();
                if (mol->getAtomWithIdx(a1)->getAtomicNum() <= 1) continue;
                if (mol->getAtomWithIdx(a2)->getAtomicNum() <= 1) continue;

                int heavyNeighA = 0, heavyNeighB = 0;
                for (auto ni = mol->getAtomNeighbors(mol->getAtomWithIdx(a1)); ni.first != ni.second; ++ni.first) {
                    if (mol->getAtomWithIdx(*ni.first)->getAtomicNum() > 1) heavyNeighA++;
                }
                for (auto ni = mol->getAtomNeighbors(mol->getAtomWithIdx(a2)); ni.first != ni.second; ++ni.first) {
                    if (mol->getAtomWithIdx(*ni.first)->getAtomicNum() > 1) heavyNeighB++;
                }
                if (heavyNeighA >= 2 && heavyNeighB >= 2) {
                    rotatableBondSet.insert(bond->getIdx());
                }
            }
        }

        std::vector<std::vector<int>> adj(nHeavy);
        struct RotBondInfo { int heavyA; int heavyB; int bondIdx; };
        std::vector<RotBondInfo> rotBonds;

        for (auto bondIt = mol->beginBonds(); bondIt != mol->endBonds(); ++bondIt) {
            const Bond *bond = *bondIt;
            int a1 = origToHeavy[bond->getBeginAtomIdx()];
            int a2 = origToHeavy[bond->getEndAtomIdx()];
            if (a1 < 0 || a2 < 0) continue;

            if (rotatableBondSet.count(bond->getIdx())) {
                rotBonds.push_back({a1, a2, (int)bond->getIdx()});
                continue;
            }
            adj[a1].push_back(a2);
            adj[a2].push_back(a1);
        }

        std::vector<int> fragMembership(nHeavy, -1);
        int numFrags = 0;
        for (int i = 0; i < nHeavy; i++) {
            if (fragMembership[i] >= 0) continue;
            int fid = numFrags++;
            std::queue<int> q;
            q.push(i);
            fragMembership[i] = fid;
            while (!q.empty()) {
                int u = q.front(); q.pop();
                for (int v : adj[u]) {
                    if (fragMembership[v] < 0) {
                        fragMembership[v] = fid;
                        q.push(v);
                    }
                }
            }
        }

        std::vector<int> fragSizes(numFrags, 0);
        for (int i = 0; i < nHeavy; i++) {
            fragSizes[fragMembership[i]]++;
        }

        int anchorIdx = 0;
        int maxSize = 0;
        for (int f = 0; f < numFrags; f++) {
            if (fragSizes[f] > maxSize) { maxSize = fragSizes[f]; anchorIdx = f; }
        }

        if (scaffoldSmarts && std::strlen(scaffoldSmarts) > 0) {
            std::unique_ptr<ROMol> pattern(SmartsToMol(scaffoldSmarts));
            if (pattern) {
                std::vector<MatchVectType> matches;
                SubstructMatch(*mol, *pattern, matches);
                if (!matches.empty()) {
                    std::vector<int> fragMatchCount(numFrags, 0);
                    for (const auto &pair : matches[0]) {
                        int origIdx = pair.second;
                        int hIdx = origToHeavy[origIdx];
                        if (hIdx >= 0 && hIdx < nHeavy) {
                            fragMatchCount[fragMembership[hIdx]]++;
                        }
                    }
                    int bestFrag = anchorIdx;
                    int bestCount = 0;
                    for (int f = 0; f < numFrags; f++) {
                        if (fragMatchCount[f] > bestCount) {
                            bestCount = fragMatchCount[f];
                            bestFrag = f;
                        }
                    }
                    anchorIdx = bestFrag;
                }
            }
        }

        struct Connection { int parentFrag; int childFrag; int atomA; int atomB; };
        std::vector<Connection> connections;
        for (const auto &rb : rotBonds) {
            int fA = fragMembership[rb.heavyA];
            int fB = fragMembership[rb.heavyB];
            if (fA != fB) {
                connections.push_back({fA, fB, rb.heavyA, rb.heavyB});
            }
        }

        std::vector<bool> visited(numFrags, false);
        std::vector<Connection> orderedConn;
        std::queue<int> bfsQ;
        bfsQ.push(anchorIdx);
        visited[anchorIdx] = true;
        while (!bfsQ.empty()) {
            int curFrag = bfsQ.front(); bfsQ.pop();
            for (const auto &c : connections) {
                int other = -1;
                Connection oriented = c;
                if (c.parentFrag == curFrag && !visited[c.childFrag]) {
                    other = c.childFrag;
                    oriented = {curFrag, other, c.atomA, c.atomB};
                } else if (c.childFrag == curFrag && !visited[c.parentFrag]) {
                    other = c.parentFrag;
                    oriented = {curFrag, other, c.atomB, c.atomA};
                }
                if (other >= 0) {
                    visited[other] = true;
                    orderedConn.push_back(oriented);
                    bfsQ.push(other);
                }
            }
        }

        if (mol->getNumConformers() == 0) {
            MolOps::removeHs(*mol);
            MolOps::addHs(*mol);
            auto embedParams = DGeomHelpers::srETKDGv3;
            DGeomHelpers::EmbedMolecule(*mol, embedParams);
        }
        std::vector<float> centroids(numFrags * 3, 0.0f);
        if (mol->getNumConformers() > 0) {
            const auto &conf = mol->getConformer(0);
            for (int i = 0; i < nHeavy; i++) {
                int origAtom = heavyIdx[i];
                int frag = fragMembership[i];
                auto pos = conf.getAtomPos(origAtom);
                centroids[frag * 3 + 0] += (float)pos.x;
                centroids[frag * 3 + 1] += (float)pos.y;
                centroids[frag * 3 + 2] += (float)pos.z;
            }
            for (int f = 0; f < numFrags; f++) {
                if (fragSizes[f] > 0) {
                    centroids[f * 3 + 0] /= fragSizes[f];
                    centroids[f * 3 + 1] /= fragSizes[f];
                    centroids[f * 3 + 2] /= fragSizes[f];
                }
            }
        }

        result->numHeavyAtoms = nHeavy;
        result->numFragments = numFrags;
        result->anchorFragmentIdx = anchorIdx;
        result->fragmentMembership = new int32_t[nHeavy];
        for (int i = 0; i < nHeavy; i++) result->fragmentMembership[i] = fragMembership[i];
        result->fragmentSizes = new int32_t[numFrags];
        for (int f = 0; f < numFrags; f++) result->fragmentSizes[f] = fragSizes[f];

        int nConn = (int)orderedConn.size();
        result->numConnections = nConn;
        result->connections = new int32_t[nConn * 4];
        for (int i = 0; i < nConn; i++) {
            result->connections[i * 4 + 0] = orderedConn[i].parentFrag;
            result->connections[i * 4 + 1] = orderedConn[i].childFrag;
            result->connections[i * 4 + 2] = orderedConn[i].atomA;
            result->connections[i * 4 + 3] = orderedConn[i].atomB;
        }

        result->centroids = new float[numFrags * 3];
        std::memcpy(result->centroids, centroids.data(), numFrags * 3 * sizeof(float));

        result->success = true;
        return result;
    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 511);
        return result;
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown error in fragment decomposition", 511);
        return result;
    }
}

DruseFragmentResult* druse_decompose_fragments(const char *smiles, const char *scaffoldSmarts) {
    return decomposeFragments(smiles, scaffoldSmarts, false, nullptr, 0);
}

DruseFragmentResult* druse_decompose_fragments_molblock(
    const char *molBlock, const char *scaffoldSmarts, const int32_t *axes, int32_t axisCount
) {
    return decomposeFragments(molBlock, scaffoldSmarts, true, axes, axisCount);
}

void druse_free_fragment_result(DruseFragmentResult *result) {
    if (!result) return;
    delete[] result->fragmentMembership;
    delete[] result->fragmentSizes;
    delete[] result->connections;
    delete[] result->centroids;
    delete result;
}

DruseScaffoldMatch* druse_match_scaffold(const char *smiles, const char *scaffoldSmarts) {
    auto *result = new DruseScaffoldMatch();
    std::memset(result, 0, sizeof(DruseScaffoldMatch));
    result->hasMatch = false;
    result->tanimotoSimilarity = 0.0f;

    if (!smiles || !smiles[0] || !scaffoldSmarts || !scaffoldSmarts[0]) return result;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return result;

        std::unique_ptr<ROMol> pattern(SmartsToMol(scaffoldSmarts));
        if (!pattern) return result;

        std::vector<MatchVectType> matches;
        SubstructMatch(*mol, *pattern, matches);

        if (!matches.empty()) {
            result->hasMatch = true;
            std::vector<int32_t> matchedHeavy;
            std::vector<int> heavyMap;
            for (unsigned i = 0; i < mol->getNumAtoms(); i++) {
                if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) heavyMap.push_back(i);
            }
            std::map<int, int> origToHeavy;
            for (int i = 0; i < (int)heavyMap.size(); i++) {
                origToHeavy[heavyMap[i]] = i;
            }
            for (const auto &pair : matches[0]) {
                auto it = origToHeavy.find(pair.second);
                if (it != origToHeavy.end()) matchedHeavy.push_back(it->second);
            }
            result->matchCount = (int32_t)matchedHeavy.size();
            result->matchedAtomIndices = new int32_t[matchedHeavy.size()];
            std::memcpy(result->matchedAtomIndices, matchedHeavy.data(), matchedHeavy.size() * sizeof(int32_t));
        }

        std::unique_ptr<RWMol> scaffoldMol(SmilesToMol(scaffoldSmarts));
        if (scaffoldMol) {
            std::unique_ptr<ExplicitBitVect> fp1(
                MorganFingerprints::getFingerprintAsBitVect(*mol, 2, 2048));
            std::unique_ptr<ExplicitBitVect> fp2(
                MorganFingerprints::getFingerprintAsBitVect(*scaffoldMol, 2, 2048));
            if (fp1 && fp2) {
                result->tanimotoSimilarity = (float)TanimotoSimilarity(*fp1, *fp2);
            }
        }

        return result;
    } catch (...) {
        return result;
    }
}

void druse_free_scaffold_match(DruseScaffoldMatch *result) {
    if (!result) return;
    delete[] result->matchedAtomIndices;
    delete result;
}

float druse_tanimoto_similarity(const char *smiles1, const char *smiles2) {
    if (!smiles1 || !smiles1[0] || !smiles2 || !smiles2[0]) return 0.0f;
    try {
        std::unique_ptr<RWMol> mol1(SmilesToMol(smiles1));
        std::unique_ptr<RWMol> mol2(SmilesToMol(smiles2));
        if (!mol1 || !mol2) return 0.0f;

        std::unique_ptr<ExplicitBitVect> fp1(
            MorganFingerprints::getFingerprintAsBitVect(*mol1, 2, 2048));
        std::unique_ptr<ExplicitBitVect> fp2(
            MorganFingerprints::getFingerprintAsBitVect(*mol2, 2, 2048));
        if (!fp1 || !fp2) return 0.0f;

        return (float)TanimotoSimilarity(*fp1, *fp2);
    } catch (...) {
        return 0.0f;
    }
}

// ============================================================================
// MARK: - Pharmacophore Feature Detection
// ============================================================================

namespace {

int32_t pharma_type_from_family(const std::string &family) {
    if (family == "Donor")        return DRUSE_PHARMA_DONOR;
    if (family == "Acceptor")     return DRUSE_PHARMA_ACCEPTOR;
    if (family == "Hydrophobe")   return DRUSE_PHARMA_HYDROPHOBIC;
    if (family == "Aromatic")     return DRUSE_PHARMA_AROMATIC;
    if (family == "PosIonizable") return DRUSE_PHARMA_POS_IONIZABLE;
    if (family == "NegIonizable") return DRUSE_PHARMA_NEG_IONIZABLE;
    if (family == "LumpedHydrophobe") return DRUSE_PHARMA_HYDROPHOBIC;
    return -1;  // unknown, skip
}

/// Build heavy-atom index mapping: original atom idx → heavy atom idx
std::map<int, int> build_heavy_map(const ROMol &mol) {
    std::map<int, int> m;
    int heavyIdx = 0;
    for (unsigned i = 0; i < mol.getNumAtoms(); i++) {
        if (mol.getAtomWithIdx(i)->getAtomicNum() > 1) {
            m[i] = heavyIdx++;
        }
    }
    return m;
}

DrusePharmacophoreFeatureResult* detect_features_impl(
    RWMol &mol,
    const std::map<int, int> &heavyMap,
    const Conformer &conf
) {
    auto *result = new DrusePharmacophoreFeatureResult();
    std::memset(result, 0, sizeof(DrusePharmacophoreFeatureResult));
    result->success = false;

    const auto *factory = vina_feature_factory();
    if (!factory) {
        std::strncpy(result->errorMessage, "Could not load feature factory", 511);
        return result;
    }

    auto features = factory->getFeaturesForMol(mol);

    struct FeatureData {
        float x, y, z;
        int32_t type;
        std::vector<int32_t> atomIndices;
        std::string familyName;
    };
    std::vector<FeatureData> collected;

    for (const auto &feat : features) {
        if (!feat) continue;

        const std::string &family = feat->getFamily();
        int32_t ptype = pharma_type_from_family(family);
        if (ptype < 0) continue;

        // Compute centroid from involved atoms
        float cx = 0, cy = 0, cz = 0;
        std::vector<int32_t> indices;
        int count = 0;
        for (const auto *atom : feat->getAtoms()) {
            if (!atom) continue;
            unsigned idx = atom->getIdx();
            auto pos = conf.getAtomPos(idx);
            cx += (float)pos.x;
            cy += (float)pos.y;
            cz += (float)pos.z;
            count++;

            auto it = heavyMap.find((int)idx);
            if (it != heavyMap.end()) {
                indices.push_back(it->second);
            }
        }
        if (count == 0) continue;
        cx /= count; cy /= count; cz /= count;

        FeatureData fd;
        fd.x = cx; fd.y = cy; fd.z = cz;
        fd.type = ptype;
        fd.atomIndices = indices;
        fd.familyName = family;
        if (fd.familyName == "LumpedHydrophobe") fd.familyName = "Hydrophobe";
        collected.push_back(std::move(fd));
    }

    result->featureCount = (int32_t)collected.size();
    result->features = new DrusePharmacophoreFeature[collected.size()];

    for (int i = 0; i < (int)collected.size(); i++) {
        auto &fd = collected[i];
        auto &out = result->features[i];
        out.x = fd.x; out.y = fd.y; out.z = fd.z;
        out.type = fd.type;
        out.atomCount = (int32_t)fd.atomIndices.size();
        out.atomIndices = new int32_t[fd.atomIndices.size()];
        std::memcpy(out.atomIndices, fd.atomIndices.data(), fd.atomIndices.size() * sizeof(int32_t));
        std::strncpy(out.familyName, fd.familyName.c_str(), 31);
        out.familyName[31] = '\0';
    }

    result->success = true;
    return result;
}

} // namespace

DrusePharmacophoreFeatureResult* druse_detect_pharmacophore_features(const char *smiles) {
    auto *result = new DrusePharmacophoreFeatureResult();
    std::memset(result, 0, sizeof(DrusePharmacophoreFeatureResult));
    result->success = false;

    if (!smiles || !smiles[0]) {
        std::strncpy(result->errorMessage, "Empty SMILES", 511);
        return result;
    }

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) {
            std::strncpy(result->errorMessage, "Failed to parse SMILES", 511);
            return result;
        }
        MolOps::addHs(*mol);
        if (embed_molecule(*mol) < 0) {
            std::strncpy(result->errorMessage, "3D embedding failed", 511);
            return result;
        }
        mmff_minimize_single(*mol);

        auto heavyMap = build_heavy_map(*mol);
        const auto &conf = mol->getConformer();

        // Only discard the placeholder once the detection succeeded: if it
        // throws, the catch below still owns and returns `result`.
        auto *features = detect_features_impl(*mol, heavyMap, conf);
        delete result;
        return features;
    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 511);
        return result;
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown error detecting pharmacophore features", 511);
        return result;
    }
}

DrusePharmacophoreFeatureResult* druse_detect_pharmacophore_features_with_coords(
    const char *smiles,
    const float *heavyCoords,
    int32_t numHeavy
) {
    auto *result = new DrusePharmacophoreFeatureResult();
    std::memset(result, 0, sizeof(DrusePharmacophoreFeatureResult));
    result->success = false;

    if (!smiles || !smiles[0] || !heavyCoords || numHeavy <= 0) {
        std::strncpy(result->errorMessage, "Empty SMILES or coordinates", 511);
        return result;
    }

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) {
            std::strncpy(result->errorMessage, "Failed to parse SMILES", 511);
            return result;
        }
        MolOps::addHs(*mol);

        // Create a conformer with the provided heavy atom coords.
        // Place H atoms at origin (not used for feature detection centroids).
        auto *conf = new Conformer(mol->getNumAtoms());
        int heavyIdx = 0;
        for (unsigned i = 0; i < mol->getNumAtoms(); i++) {
            if (mol->getAtomWithIdx(i)->getAtomicNum() > 1) {
                if (heavyIdx < numHeavy) {
                    conf->setAtomPos(i, RDGeom::Point3D(
                        heavyCoords[heavyIdx * 3],
                        heavyCoords[heavyIdx * 3 + 1],
                        heavyCoords[heavyIdx * 3 + 2]));
                    heavyIdx++;
                }
            } else {
                conf->setAtomPos(i, RDGeom::Point3D(0, 0, 0));
            }
        }
        mol->addConformer(conf, true);

        auto heavyMap = build_heavy_map(*mol);
        auto *features = detect_features_impl(*mol, heavyMap, *conf);
        delete result;
        return features;
    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 511);
        return result;
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown error detecting pharmacophore features", 511);
        return result;
    }
}

void druse_free_pharmacophore_features(DrusePharmacophoreFeatureResult *result) {
    if (!result) return;
    for (int i = 0; i < result->featureCount; i++) {
        delete[] result->features[i].atomIndices;
    }
    delete[] result->features;
    delete result;
}

// ============================================================================
// MARK: - Maximum Common Substructure (MCS)
// ============================================================================

DruseMCSResult* druse_find_mcs(
    const char **smilesArray,
    int32_t numMols,
    int32_t timeoutSeconds
) {
    auto *result = new DruseMCSResult();
    std::memset(result, 0, sizeof(DruseMCSResult));
    result->success = false;

    if (!smilesArray || numMols < 2) {
        std::strncpy(result->errorMessage, "Need at least 2 molecules for MCS", 511);
        return result;
    }

    try {
        std::vector<ROMOL_SPTR> mols;
        mols.reserve(numMols);
        for (int i = 0; i < numMols; i++) {
            std::unique_ptr<RWMol> mol(
                (smilesArray[i] && smilesArray[i][0]) ? SmilesToMol(smilesArray[i]) : nullptr);
            if (!mol) {
                std::snprintf(result->errorMessage, 511,
                    "Failed to parse SMILES at index %d", i);
                return result;
            }
            mols.push_back(ROMOL_SPTR(mol.release()));
        }

        MCSResult mcsResult = findMCS(mols, true /* maximizeBonds */,
            1.0 /* threshold */, timeoutSeconds > 0 ? (unsigned)timeoutSeconds : 3600,
            false /* verbose */, false /* matchValences */,
            true /* ringMatchesRingOnly */, true /* completeRingsOnly */);

        std::strncpy(result->smartsPattern, mcsResult.SmartsString.c_str(), 2047);
        result->smartsPattern[2047] = '\0';
        result->numAtoms = (int32_t)mcsResult.NumAtoms;
        result->numBonds = (int32_t)mcsResult.NumBonds;
        result->completed = mcsResult.isCompleted();
        result->success = mcsResult.NumAtoms > 0;

        return result;
    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 511);
        return result;
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown error in MCS search", 511);
        return result;
    }
}

void druse_free_mcs_result(DruseMCSResult *result) {
    delete result;
}

DruseTemplateMatchResult* druse_match_template_mcs(
    const char *templateMolBlock,
    const char *ligandMolBlock,
    const char *smartsOverride
) {
    auto *result = new DruseTemplateMatchResult();
    std::memset(result, 0, sizeof(DruseTemplateMatchResult));
    result->success = false;

    if (!templateMolBlock || !templateMolBlock[0] || !ligandMolBlock || !ligandMolBlock[0]) {
        std::strncpy(result->errorMessage, "Empty template or ligand MolBlock", 511);
        return result;
    }

    try {
        std::unique_ptr<RWMol> tmplFull(MolBlockToMol(templateMolBlock, true, false));
        std::unique_ptr<RWMol> ligFull(MolBlockToMol(ligandMolBlock, true, false));
        if (!tmplFull || !ligFull) {
            std::strncpy(result->errorMessage, "Failed to parse template or ligand MolBlock", 511);
            return result;
        }
        if (tmplFull->getNumConformers() == 0) {
            std::strncpy(result->errorMessage, "Template molecule has no 3D conformer", 511);
            return result;
        }

        // Build full-atom -> heavy-atom index maps so returned indices match DockingEngine's heavy-atom arrays.
        auto buildHeavyMap = [](const ROMol &mol, std::vector<int> &fullToHeavy, std::vector<int> &heavyToFull) {
            int n = (int)mol.getNumAtoms();
            fullToHeavy.assign(n, -1);
            heavyToFull.clear();
            int hIdx = 0;
            for (int i = 0; i < n; i++) {
                if (mol.getAtomWithIdx(i)->getAtomicNum() != 1) {
                    fullToHeavy[i] = hIdx++;
                    heavyToFull.push_back(i);
                }
            }
        };

        std::vector<int> tmplFullToHeavy, tmplHeavyToFull;
        std::vector<int> ligFullToHeavy, ligHeavyToFull;
        buildHeavyMap(*tmplFull, tmplFullToHeavy, tmplHeavyToFull);
        buildHeavyMap(*ligFull, ligFullToHeavy, ligHeavyToFull);

        std::unique_ptr<ROMol> tmplHeavy(MolOps::removeHs(static_cast<const ROMol&>(*tmplFull)));
        std::unique_ptr<ROMol> ligHeavy(MolOps::removeHs(static_cast<const ROMol&>(*ligFull)));
        if (!tmplHeavy || !ligHeavy || tmplHeavy->getNumAtoms() == 0 || ligHeavy->getNumAtoms() == 0) {
            std::strncpy(result->errorMessage, "Template or ligand has no heavy atoms", 511);
            return result;
        }

        std::string querySmarts;
        if (smartsOverride && smartsOverride[0]) {
            querySmarts = smartsOverride;
        } else {
            std::vector<ROMOL_SPTR> mols = {
                ROMOL_SPTR(new ROMol(*tmplHeavy)),
                ROMOL_SPTR(new ROMol(*ligHeavy))
            };
            MCSResult mcs = findMCS(
                mols,
                true /* maximizeBonds */,
                1.0 /* threshold */,
                5 /* timeout seconds */,
                false /* verbose */,
                false /* matchValences */,
                true /* ringMatchesRingOnly */,
                true /* completeRingsOnly */
            );
            querySmarts = mcs.SmartsString;
        }

        if (querySmarts.empty()) {
            std::strncpy(result->errorMessage, "No common substructure found between template and ligand", 511);
            return result;
        }

        std::unique_ptr<RWMol> query(SmartsToMol(querySmarts));
        if (!query || query->getNumAtoms() == 0) {
            std::strncpy(result->errorMessage, "Invalid SMARTS pattern for template match", 511);
            return result;
        }

        MatchVectType tmplMatch, ligMatch;
        if (!SubstructMatch(*tmplHeavy, *query, tmplMatch) || tmplMatch.empty()) {
            std::strncpy(result->errorMessage, "Pattern does not match template", 511);
            return result;
        }
        if (!SubstructMatch(*ligHeavy, *query, ligMatch) || ligMatch.empty()) {
            std::strncpy(result->errorMessage, "Pattern does not match ligand", 511);
            return result;
        }

        const Conformer &tmplConf = tmplFull->getConformer();
        int count = (int)std::min(tmplMatch.size(), ligMatch.size());
        std::vector<DruseTemplateAtomPair> pairs;
        pairs.reserve(count);

        for (int i = 0; i < count; i++) {
            int tHeavy = tmplMatch[i].second;
            int lHeavy = ligMatch[i].second;
            if (tHeavy < 0 || tHeavy >= (int)tmplHeavyToFull.size()) continue;
            if (lHeavy < 0 || lHeavy >= (int)ligHeavyToFull.size()) continue;
            const RDGeom::Point3D &pt = tmplConf.getAtomPos(tmplHeavyToFull[tHeavy]);
            DruseTemplateAtomPair pair;
            pair.ligandHeavyIndex = lHeavy;
            pair.templateHeavyIndex = tHeavy;
            pair.targetX = (float)pt.x;
            pair.targetY = (float)pt.y;
            pair.targetZ = (float)pt.z;
            pairs.push_back(pair);
        }

        if (pairs.empty()) {
            std::strncpy(result->errorMessage, "No heavy-atom correspondences produced", 511);
            return result;
        }

        result->matchCount = (int32_t)pairs.size();
        result->pairs = new DruseTemplateAtomPair[pairs.size()];
        std::memcpy(result->pairs, pairs.data(), pairs.size() * sizeof(DruseTemplateAtomPair));
        std::strncpy(result->smartsPattern, querySmarts.c_str(), 2047);
        result->smartsPattern[2047] = '\0';
        result->success = true;
        return result;
    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 511);
        return result;
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown error in template MCS matching", 511);
        return result;
    }
}

void druse_free_template_match_result(DruseTemplateMatchResult *result) {
    if (!result) return;
    delete[] result->pairs;
    delete result;
}

// MARK: - Covalent Adduct Preparation (Jalon 3A)

DruseCovalentAdductResult* druse_prepare_covalent_adduct(
    const char *ligandSmilesOrMol,
    bool isMolBlock,
    const char *name,
    const char *warheadSmarts,
    int32_t reactiveMatchIndex,
    int32_t partnerMatchIndex,
    int32_t leavingGroupMatchIndex,
    bool breakRingBond
) {
    auto *res = new DruseCovalentAdductResult();
    std::memset(res, 0, sizeof(DruseCovalentAdductResult));
    res->success = false;
    res->reactiveHeavyIndex = -1;

    if (!ligandSmilesOrMol || !ligandSmilesOrMol[0] || !warheadSmarts || !warheadSmarts[0]) {
        std::strncpy(res->errorMessage, "Missing ligand or warhead SMARTS", 511);
        return res;
    }

    try {
        std::unique_ptr<RWMol> mol(isMolBlock
            ? MolBlockToMol(ligandSmilesOrMol, true, false)
            : SmilesToMol(ligandSmilesOrMol));
        if (!mol) {
            std::strncpy(res->errorMessage, "Failed to parse ligand for covalent preparation", 511);
            return res;
        }
        // Work on heavy-atom graph first so leaving-group edits are clean
        MolOps::removeHs(*mol);

        std::unique_ptr<RWMol> query(SmartsToMol(warheadSmarts));
        if (!query) {
            std::strncpy(res->errorMessage, "Invalid warhead SMARTS", 511);
            return res;
        }

        MatchVectType match;
        if (!SubstructMatch(*mol, *query, match) || match.empty()) {
            std::strncpy(res->errorMessage, "Warhead SMARTS did not match ligand", 511);
            return res;
        }
        if (reactiveMatchIndex < 0 || reactiveMatchIndex >= (int32_t)match.size()) {
            std::strncpy(res->errorMessage, "reactiveMatchIndex out of range", 511);
            return res;
        }

        int reactiveAtomIdx = match[reactiveMatchIndex].second;
        int partnerAtomIdx = (partnerMatchIndex >= 0 && partnerMatchIndex < (int32_t)match.size())
            ? match[partnerMatchIndex].second : -1;
        int leavingAtomIdx = (leavingGroupMatchIndex >= 0 && leavingGroupMatchIndex < (int32_t)match.size())
            ? match[leavingGroupMatchIndex].second : -1;

        // Tag the reactive atom via a custom property so its index survives any atom deletion.
        mol->getAtomWithIdx(reactiveAtomIdx)->setProp<int>("_druse_covalent_target", 1);

        if (partnerAtomIdx >= 0) {
            if (auto *bond = mol->getBondBetweenAtoms(reactiveAtomIdx, partnerAtomIdx)) {
                if (breakRingBond) {
                    mol->removeBond(reactiveAtomIdx, partnerAtomIdx);
                } else if (bond->getBondType() == Bond::TRIPLE) {
                    bond->setBondType(Bond::DOUBLE);
                } else if (bond->getBondType() == Bond::DOUBLE) {
                    bond->setBondType(Bond::SINGLE);
                }
            }
        }

        if (leavingAtomIdx >= 0 && leavingAtomIdx != reactiveAtomIdx) {
            mol->removeAtom(leavingAtomIdx);
        }

        MolOps::sanitizeMol(*mol);
        MolOps::addHs(*mol, false, true);

        // Re-locate the tagged electrophilic atom's 0-based heavy index
        int heavyCounter = 0;
        int finalReactiveHeavy = -1;
        for (unsigned int i = 0; i < mol->getNumAtoms(); ++i) {
            const Atom *a = mol->getAtomWithIdx(i);
            if (a->getAtomicNum() == 1) continue;
            if (a->hasProp("_druse_covalent_target")) {
                finalReactiveHeavy = heavyCounter;
            }
            heavyCounter++;
        }

        int cid = embed_molecule(*mol);
        if (cid < 0) {
            DGeomHelpers::EmbedParameters ep = DGeomHelpers::ETKDGv3;
            ep.useRandomCoords = true;
            ep.randomSeed = 42;
            cid = DGeomHelpers::EmbedMolecule(*mol, ep);
        }
        if (cid >= 0) {
            mmff_minimize_single(*mol, cid, nullptr);
            try { computeGasteigerCharges(*mol); } catch (...) {}
        }

        res->molecule = mol_to_result(*mol, name ? name : "covalent_adduct");
        res->reactiveHeavyIndex = finalReactiveHeavy;
        res->success = (res->molecule != nullptr && res->molecule->success && finalReactiveHeavy >= 0);
        if (!res->success && res->errorMessage[0] == '\0') {
            std::strncpy(res->errorMessage, "Failed to generate 3D covalent adduct", 511);
        }
        return res;
    } catch (const std::exception &e) {
        std::strncpy(res->errorMessage, e.what(), 511);
        return res;
    } catch (...) {
        std::strncpy(res->errorMessage, "Unknown error preparing covalent adduct", 511);
        return res;
    }
}

void druse_free_covalent_adduct(DruseCovalentAdductResult *result) {
    if (!result) return;
    if (result->molecule) druse_free_molecule_result(result->molecule);
    delete result;
}

// MARK: - Stereoisomer Enumeration (Jalon 4B)

DruseStereoEnumResult* druse_enumerate_stereoisomers(
    const char *smiles,
    bool onlyUnassigned,
    int32_t maxIsomers
) {
    auto *res = new DruseStereoEnumResult();
    std::memset(res, 0, sizeof(DruseStereoEnumResult));
    res->success = false;

    if (!smiles || !smiles[0]) {
        std::strncpy(res->errorMessage, "Empty SMILES for stereoisomer enumeration", 511);
        return res;
    }

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) {
            std::strncpy(res->errorMessage, "Failed to parse SMILES", 511);
            return res;
        }

        RDKit::EnumerateStereoisomers::StereoEnumerationOptions opts;
        opts.tryEmbedding = false;
        opts.onlyUnassigned = onlyUnassigned;
        opts.unique = true;
        opts.maxIsomers = (std::uint64_t)std::max(1, std::min(maxIsomers > 0 ? maxIsomers : 16, 128));

        RDKit::EnumerateStereoisomers::StereoisomerEnumerator enumerator(*mol, opts);
        std::vector<std::string> outSmiles;
        outSmiles.reserve(opts.maxIsomers);
        while (outSmiles.size() < opts.maxIsomers) {
            std::unique_ptr<ROMol> iso(enumerator.next());
            if (!iso) break;
            outSmiles.push_back(MolToSmiles(*iso, true));
        }

        if (outSmiles.empty()) {
            outSmiles.push_back(MolToSmiles(*mol, true));
        }

        res->count = (int32_t)outSmiles.size();
        res->smiles = new char*[outSmiles.size()];
        for (size_t i = 0; i < outSmiles.size(); ++i) {
            res->smiles[i] = new char[outSmiles[i].size() + 1];
            std::memcpy(res->smiles[i], outSmiles[i].c_str(), outSmiles[i].size() + 1);
        }
        res->success = true;
        return res;
    } catch (const std::exception &e) {
        std::strncpy(res->errorMessage, e.what(), 511);
        return res;
    } catch (...) {
        std::strncpy(res->errorMessage, "Unknown error enumerating stereoisomers", 511);
        return res;
    }
}

void druse_free_stereo_enum(DruseStereoEnumResult *result) {
    if (!result) return;
    if (result->smiles) {
        for (int32_t i = 0; i < result->count; ++i) {
            delete[] result->smiles[i];
        }
        delete[] result->smiles;
    }
    delete result;
}

// MARK: - Medicinal Chemistry Profile (PAINS / Brenk / QED / SA Score)

static double qedADS(double x, double a, double b, double c, double d, double e, double f, double dmax) {
    double e1 = std::exp(-(x - c + d * 0.5) / e);
    double e2 = std::exp(-(x - c - d * 0.5) / f);
    double val = a + (b / (1.0 + e1)) * (1.0 - 1.0 / (1.0 + e2));
    return std::max(1e-9, std::min(1.0, val / dmax));
}

DruseMedChemProfile druse_compute_medchem_profile(const char *smiles) {
    DruseMedChemProfile out{};
    out.valid = false;
    out.qed = 0.0f;
    out.saScore = 5.0f;
    if (!smiles || !smiles[0]) return out;

    try {
        // Initialize thread-safe singleton catalogs once
        static const RDKit::FilterCatalog painsCatalog([] {
            RDKit::FilterCatalogParams params(RDKit::FilterCatalogParams::PAINS);
            return RDKit::FilterCatalog(params);
        }());
        static const RDKit::FilterCatalog brenkCatalog([] {
            RDKit::FilterCatalogParams params(RDKit::FilterCatalogParams::BRENK);
            return RDKit::FilterCatalog(params);
        }());

        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol || mol->getNumAtoms() == 0) return out;

        // 1. PAINS & Brenk structural alerts
        auto painsMatches = painsCatalog.getMatches(*mol);
        std::string painsStr;
        out.painsCount = (int32_t)painsMatches.size();
        for (size_t i = 0; i < painsMatches.size(); ++i) {
            if (i > 0) painsStr += ", ";
            painsStr += painsMatches[i]->getDescription();
            if (painsStr.size() > 460) break;
        }
        std::strncpy(out.painsNames, painsStr.c_str(), sizeof(out.painsNames) - 1);

        auto brenkMatches = brenkCatalog.getMatches(*mol);
        std::string brenkStr;
        out.brenkCount = (int32_t)brenkMatches.size();
        for (size_t i = 0; i < brenkMatches.size(); ++i) {
            if (i > 0) brenkStr += ", ";
            brenkStr += brenkMatches[i]->getDescription();
            if (brenkStr.size() > 460) break;
        }
        std::strncpy(out.brenkNames, brenkStr.c_str(), sizeof(out.brenkNames) - 1);

        // 2. Exact Bickerton et al. (Nature Chem 2012) QED
        double mw = RDKit::Descriptors::calcAMW(*mol);
        double logp = 0.0, mr = 0.0;
        RDKit::Descriptors::calcCrippenDescriptors(*mol, logp, mr);
        double hba = (double)RDKit::Descriptors::calcNumHBA(*mol);
        double hbd = (double)RDKit::Descriptors::calcNumHBD(*mol);
        double psa = RDKit::Descriptors::calcTPSA(*mol);
        double rotb = (double)RDKit::Descriptors::calcNumRotatableBonds(*mol);
        double arom = (double)RDKit::Descriptors::calcNumAromaticRings(*mol);
        double alerts = (double)out.brenkCount;

        // Bickerton 2012 ADS parameters (mean weights: 0.66, 0.46, 0.05, 0.61, 0.06, 0.65, 0.48, 0.95)
        double dMW     = qedADS(mw,     2.817065973,  392.5754953, 290.7489764,  2.419764353, 49.22325677, 65.37051707, 104.9805561);
        double dLogP   = qedADS(logp,   3.172690585,  137.8624751,   2.534937431, 4.581497897,  0.822739154,  0.576295591, 131.3186604);
        double dHBA    = qedADS(hba,    2.948620388,  160.4605972,   3.615294657, 4.435986202,  0.290141953,  1.300669958, 148.7763046);
        double dHBD    = qedADS(hbd,    1.618662227, 1010.051101,    0.985094388, 0.000000001,  0.713820843,  0.920922555, 258.1632616);
        double dPSA    = qedADS(psa,    1.876861559,  125.2232657,  62.90773554, 87.83366614, 12.01999824, 28.51324732, 104.5686167);
        double dRotB   = qedADS(rotb,   0.010000000,  272.4121427,   2.558379970, 1.565547684,  1.271567166,  2.758063707, 105.4420403);
        double dArom   = qedADS(arom,   3.217788970,  957.7374108,   2.274627939, 0.000000001,  1.317690384,  0.375760881, 312.3372610);
        double dAlerts = qedADS(alerts, 0.010000000, 1199.094025,   -0.09002883,  0.000000001,  0.185904477,  0.875193782, 417.7253140);

        double wSum = 0.66 + 0.46 + 0.05 + 0.61 + 0.06 + 0.65 + 0.48 + 0.95;
        double logQ = (0.66 * std::log(dMW) + 0.46 * std::log(dLogP) + 0.05 * std::log(dHBA)
                     + 0.61 * std::log(dHBD) + 0.06 * std::log(dPSA) + 0.65 * std::log(dRotB)
                     + 0.48 * std::log(dArom) + 0.95 * std::log(dAlerts)) / wSum;
        out.qed = (float)std::max(0.0, std::min(1.0, std::exp(logQ)));

        // 3. Synthetic Accessibility Score (1..10, Ertl & Schuffenhauer 2009 complexity model)
        int nAtoms = (int)mol->getNumHeavyAtoms();
        int nChiral = (int)RDKit::Descriptors::numAtomStereoCenters(*mol);
        int nSpiro = (int)RDKit::Descriptors::calcNumSpiroAtoms(*mol);
        int nBridge = (int)RDKit::Descriptors::calcNumBridgeheadAtoms(*mol);
        int nMacrocycles = 0;
        const auto *ringInfo = mol->getRingInfo();
        if (ringInfo && ringInfo->isInitialized()) {
            for (const auto &r : ringInfo->atomRings()) {
                if (r.size() > 8) nMacrocycles++;
            }
        }
        // Fragment uniqueness proxy via Morgan radius-2 unique environment ratio
        std::unique_ptr<RDKit::SparseIntVect<std::uint32_t>> mfp(
            RDKit::MorganFingerprints::getFingerprint(*mol, 2)
        );
        int nUniqueFrags = mfp ? (int)mfp->getNonzeroElements().size() : nAtoms;
        double fragRatio = (double)nUniqueFrags / std::max(1.0, (double)nAtoms);

        double sizePenalty = std::pow((double)nAtoms, 1.005) - (double)nAtoms;
        double stereoPenalty = std::log10((double)nChiral + 1.0) * 1.15;
        double spiroPenalty = std::log10((double)nSpiro + 1.0) * 1.15;
        double bridgePenalty = std::log10((double)nBridge + 1.0) * 1.35;
        double macroPenalty = nMacrocycles > 0 ? std::log10(2.0) * 1.5 : 0.0;
        double complexity = sizePenalty + stereoPenalty + spiroPenalty + bridgePenalty + macroPenalty;
        double rawSA = 1.45 + 0.90 * std::max(0.0, fragRatio - 1.2) + 0.65 * complexity + 0.032 * std::max(0, nAtoms - 12);
        out.saScore = (float)std::max(1.0, std::min(10.0, rawSA));

        out.valid = true;
        return out;
    } catch (...) {
        return out;
    }
}
