// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core_internal.h"

// Ionizable-site inspection, per-site protomer generation, and ensemble v2.

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include "druse_parallel.h"

static std::vector<double> tautomer_population_weights_ex(const std::vector<int> &scores) {
    std::vector<double> weights(scores.size(), 0.0);
    if (scores.empty()) return weights;

    int maxScore = *std::max_element(scores.begin(), scores.end());
    double partition = 0.0;
    constexpr double scoreScale = 2.302585092994046; // one score point ~= 10x population
    for (size_t i = 0; i < scores.size(); i++) {
        weights[i] = std::exp((scores[i] - maxScore) * scoreScale);
        partition += weights[i];
    }

    if (partition <= 0.0 || !std::isfinite(partition)) {
        double equal = 1.0 / (double)scores.size();
        std::fill(weights.begin(), weights.end(), equal);
        return weights;
    }

    for (double &w : weights) w /= partition;
    return weights;
}

DruseIonSiteResult* druse_detect_ionizable_sites(const char *smiles) {
    auto *result = new DruseIonSiteResult();
    result->sites = nullptr;
    result->count = 0;

    if (!smiles || !smiles[0]) return result;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return result;

        MolStandardize::Uncharger().unchargeInPlace(*mol);
        auto sites = detectIonSitesInternal(*mol);
        if (sites.empty()) return result;

        result->count = (int32_t)sites.size();
        result->sites = new DruseIonSite[sites.size()];

        for (size_t i = 0; i < sites.size(); i++) {
            auto &[atomIdx, groupIdx, isAcid, defaultPKa] = sites[i];
            auto &out = result->sites[i];
            out.atomIdx = atomIdx;
            out.isAcid = isAcid;
            out.defaultPKa = defaultPKa;
            snprintf(out.groupName, sizeof(out.groupName), "%s", kIonizableGroups[groupIdx].name);
        }
    } catch (...) {
    }

    return result;
}

void druse_free_ion_sites(DruseIonSiteResult *result) {
    if (!result) return;
    delete[] result->sites;
    delete result;
}

DruseEnsembleResult* druse_prepare_ligand_ensemble_ex(
    const char *smiles, const char *name,
    double pH, double pkaThreshold,
    int32_t maxTautomers, int32_t maxProtomers,
    double energyCutoff, int32_t conformersPerForm,
    double temperature,
    const DruseIonSiteDef *sites, int32_t nSites
) {
    return druse_prepare_ligand_ensemble_filtered(
        smiles, name, pH, pkaThreshold,
        maxTautomers, maxProtomers,
        energyCutoff, conformersPerForm, temperature,
        sites, nSites,
        /*minPopulation=*/0.0, /*dominantOnly=*/false
    );
}

DruseEnsembleResult* druse_prepare_ligand_ensemble_filtered(
    const char *smiles, const char *name,
    double pH, double pkaThreshold,
    int32_t maxTautomers, int32_t maxProtomers,
    double energyCutoff, int32_t conformersPerForm,
    double temperature,
    const DruseIonSiteDef *sites, int32_t nSites,
    double minPopulation,
    bool dominantOnly
) {
    // No explicit sites → fall back to SMARTS detection (with same pre-3D filters)
    if (!sites || nSites <= 0) {
        return druse_prepare_ligand_ensemble_smarts_filtered(
            smiles, name, pH, pkaThreshold,
            maxTautomers, maxProtomers, energyCutoff, conformersPerForm, temperature,
            minPopulation, dominantOnly
        );
    }

    auto *result = new DruseEnsembleResult();
    memset(result, 0, sizeof(DruseEnsembleResult));
    result->numConformersPerForm = conformersPerForm;

    if (!smiles || !smiles[0]) {
        result->success = false;
        snprintf(result->errorMessage, 512, "Empty SMILES");
        return result;
    }

    try {
        std::unique_ptr<RWMol> parentMol(SmilesToMol(smiles));
        if (!parentMol) {
            result->success = false;
            snprintf(result->errorMessage, 512, "Invalid SMILES: %s", smiles);
            return result;
        }

        // The site logic starts from the neutral molecule: a ligand file that already carries charges (PDBbind
        // writes ammonium and carboxylate as they are in the complex) would otherwise fail its sanitisation
        // when a proton is added to an N+, and every site would silently keep the state of the file.
        MolStandardize::Uncharger().unchargeInPlace(*parentMol);

        // Cross-validate GNN predictions against high-confidence SMARTS anchor rules only
        // (strong acids: sulfonic/phosphoric/carboxylic/tetrazole; strong bases: guanidine/
        // amidine/unconjugated aliphatic amines). Never snap accurate GNN predictions to
        // generic SMARTS rules or backfill generic rules that contradict GNN.
        auto smartsSites = detectIonSitesInternal(*parentMol);
        struct SmartsHit { int groupIdx; double pKa; bool isAcid; };
        std::map<int, SmartsHit> smartsLookup;
        for (const auto &[aIdx, gIdx, isA, pk] : smartsSites) {
            smartsLookup[aIdx] = {gIdx, pk, isA};
        }

        std::vector<IonizableSiteEntry> correctedSites;
        std::set<int> gnnAtomIdx;
        for (int32_t i = 0; i < nSites; i++) {
            int atomIdx = sites[i].atomIdx;
            if (atomIdx < 0 || atomIdx >= (int)parentMol->getNumAtoms()) continue;
            double gnnPKa = sites[i].pKa;
            bool isAcid = sites[i].isAcid;
            int matchedGroup = -1;

            if (!isAcid) atomIdx = basicSiteAtom(*parentMol, atomIdx);
            auto it = smartsLookup.find(atomIdx);
            if (it != smartsLookup.end()) {
                matchedGroup = it->second.groupIdx;
                const bool isAnchor = isHighConfidenceAnchorGroup(matchedGroup);
                const double smartsPk = it->second.pKa;
                const bool smartsIsAcid = it->second.isAcid;
                const double diff = gnnPKa - smartsPk;
                if (smartsIsAcid != isAcid) {
                    const bool gnnAcidImpossible = isAcid && !parentMol->getAtomWithIdx(atomIdx)->getTotalNumHs();
                    if (isAnchor || gnnAcidImpossible) {
                        fprintf(stderr, "[druse] pKa anchor class override: atom %d GNN=%s/%.1f → SMARTS(%s)=%s/%.1f\n",
                                atomIdx, isAcid ? "acid" : "base", gnnPKa,
                                kIonizableGroups[matchedGroup].name,
                                smartsIsAcid ? "acid" : "base", smartsPk);
                        gnnPKa = smartsPk;
                        isAcid = smartsIsAcid;
                    }
                } else if (isAnchor && std::abs(diff) > 4.5) {
                    // Clearly out-of-bounds GNN prediction on a high-specificity strong anchor
                    fprintf(stderr, "[druse] pKa anchor override: atom %d (%s) GNN=%.1f → SMARTS=%.1f\n",
                            atomIdx, kIonizableGroups[matchedGroup].name, gnnPKa, smartsPk);
                    gnnPKa = smartsPk;
                }
            }
            const Atom *atom = parentMol->getAtomWithIdx(atomIdx);
            if (!std::isfinite(gnnPKa)) continue;
            if (isAcid && !atom->getTotalNumHs()) continue;
            if (!isAcid && !canProtonateBaseSite(*parentMol, atomIdx)) continue;
            // The pKa model was trained on specific carbon acids. A high
            // ionization probability alone must not remove an arbitrary C-H
            // (including the H at a stereocenter) or protonate neutral carbon.
            if (atom->getAtomicNum() == 6 &&
                (!isAcid || matchedGroup < 0 || !kIonizableGroups[matchedGroup].isAcid)) continue;
            if (gnnAtomIdx.insert(atomIdx).second)
                correctedSites.push_back({atomIdx, matchedGroup, isAcid, gnnPKa});
        }

        // Backfill ONLY high-confidence strong-acid / strong-base anchors missed by GNN.
        for (const auto &[aIdx, gIdx, isA, pk] : smartsSites) {
            if (gnnAtomIdx.count(aIdx)) continue;
            if (!isHighConfidenceAnchorGroup(gIdx)) continue;
            correctedSites.push_back({aIdx, gIdx, isA, pk});
            fprintf(stderr, "[druse] SMARTS anchor backfill: atom %d (%s) pKa=%.1f %s (missed by GNN)\n",
                    aIdx, kIonizableGroups[gIdx].name, pk, isA ? "(acid)" : "(base)");
        }

        // Apply topological site-site proximity coupling on polyprotic / zwitterionic sites
        // (GNN predicts neutral-molecule micro-pKa without accounting for sequential ionization charges).
        applySiteProximityCoupling(*parentMol, correctedSites);

        struct AmbSite { int atomIdx; bool isAcid; double pKa; };
        std::vector<AmbSite> ambSites;
        for (size_t i = 0; i < correctedSites.size(); i++) {
            double deltaPH = pH - correctedSites[i].pKa;
            if (std::abs(deltaPH) <= pkaThreshold) {
                ambSites.push_back({correctedSites[i].atomIdx,
                                    correctedSites[i].isAcid,
                                    correctedSites[i].pKa});
            }
        }

        // Helper: apply "clearly protonated/deprotonated" sites to a molecule.
        // Skips atoms whose H count differs from the parent — those have been
        // moved by tautomerization and the protonation rule no longer applies.
        auto applyClearProtonation = [&](RWMol &mol) {
            for (const auto &cs : correctedSites) {
                double deltaPH = pH - cs.pKa;
                Atom *parentAtom = parentMol->getAtomWithIdx(cs.atomIdx);
                Atom *atom = mol.getAtomWithIdx(cs.atomIdx);
                if (parentAtom->getTotalNumHs() != atom->getTotalNumHs()) continue;
                if (cs.isAcid && deltaPH > pkaThreshold) {
                    deprotonateAcidSite(mol, cs.atomIdx);
                } else if (!cs.isAcid && deltaPH < -pkaThreshold) {
                    protonateBaseSite(mol, cs.atomIdx);
                }
            }
        };

        // === Tautomer-first enumeration ===
        // Run tautomer enumeration on the *unprotonated* parent so that ring
        // NH ↔ ring N=C rearrangements (e.g. aminopyridazine ↔ pyridazinone)
        // aren't blocked by adjacent charged sites. Atom indices are preserved
        // by RDKit's TautomerEnumerator transformations, so the same site list
        // can be applied to each tautomer.
        struct BaseTautomer {
            std::unique_ptr<RWMol> mol;
            int score;
        };
        std::vector<BaseTautomer> baseTautomers;
        {
            auto rw = std::make_unique<RWMol>(*parentMol);
            int score = 0;
            try { score = MolStandardize::TautomerScoringFunctions::scoreTautomer(*rw); } catch (...) {}
            baseTautomers.push_back({std::move(rw), score});
        }
        // Tautomers are told apart by constitution: RDKit drops the stereo of a centre next to a carbonyl while it
        // enumerates, and that stereo-less copy of the parent is not a tautomer.
        std::set<std::string> tautSeen;
        tautSeen.insert(MolToSmiles(*parentMol, false));
        try {
            MolStandardize::TautomerEnumerator tautEnum;
            tautEnum.setMaxTautomers(std::max(maxTautomers, 2));
            tautEnum.setMaxTransforms(200);
            auto tres = tautEnum.enumerate(*parentMol);
            for (const auto &t : tres) {
                if ((int)baseTautomers.size() >= maxTautomers) break;
                auto rw = std::make_unique<RWMol>(*t);
                try { MolOps::sanitizeMol(*rw); } catch (...) { continue; }
                std::string tSmi = MolToSmiles(*rw, false);
                if (tautSeen.count(tSmi)) continue;
                tautSeen.insert(tSmi);
                int score = 0;
                try { score = MolStandardize::TautomerScoringFunctions::scoreTautomer(*rw); } catch (...) {}
                baseTautomers.push_back({std::move(rw), score});
            }
        } catch (...) {}

        std::vector<int> tautomerScores;
        tautomerScores.reserve(baseTautomers.size());
        for (const auto &taut : baseTautomers) tautomerScores.push_back(taut.score);
        auto tautomerWeights = tautomer_population_weights_ex(tautomerScores);

        struct ChemicalForm {
            std::string smi;
            std::unique_ptr<RWMol> mol;
            std::string label;
            int kind;
            double hhPopulation = 1.0;
        };
        std::vector<ChemicalForm> allForms;
        std::set<std::string> seenSMILES;

        // Combo enumeration is shared across tautomers — same ambiguous sites,
        // same Henderson-Hasselbalch populations.
        int nAmb = std::min((int)ambSites.size(), 10);
        int nTotalCombos = 1 << nAmb;

        struct ComboPop { int combo; double population; };
        std::vector<ComboPop> combosByPop;
        combosByPop.reserve(nTotalCombos);
        for (int combo = 0; combo < nTotalCombos; combo++) {
            double pop = 1.0;
            for (int s = 0; s < nAmb; s++) {
                const auto &site = ambSites[s];
                double fracProt = 1.0 / (1.0 + std::pow(10.0, pH - site.pKa));
                double fracDeprot = 1.0 - fracProt;
                bool toggle = (combo >> s) & 1;
                pop *= !toggle ? (site.isAcid ? fracProt : fracDeprot)
                               : (site.isAcid ? fracDeprot : fracProt);
            }
            combosByPop.push_back({combo, pop});
        }
        std::sort(combosByPop.begin(), combosByPop.end(),
            [](const ComboPop &a, const ComboPop &b) { return a.population > b.population; });
        int nCombos = std::min((int)combosByPop.size(), (int)maxProtomers);

        int maxTotalForms = maxProtomers * maxTautomers;
        if (maxTotalForms > 200) maxTotalForms = 200;

        int referenceCharge = 0;
        bool haveReferenceCharge = false;

        // For each tautomer × each protomer combo, generate one form
        for (size_t ti = 0; ti < baseTautomers.size(); ti++) {
            if ((int)allForms.size() >= maxTotalForms) break;

            auto washedTaut = std::make_unique<RWMol>(*baseTautomers[ti].mol);
            applyClearProtonation(*washedTaut);
            // A form whose protonation states cannot be set is dropped, not kept in the state of the input.
            try { MolOps::sanitizeMol(*washedTaut); } catch (...) { continue; }
            // A tautomer moves protons, it does not change the net charge: one that ends up differently charged
            // from the first form (a site whose H moved was skipped) is not the same ionisation state.
            int washedCharge = 0;
            for (const Atom *a : washedTaut->atoms()) washedCharge += a->getFormalCharge();
            if (!haveReferenceCharge) {
                referenceCharge = washedCharge;
                haveReferenceCharge = true;
            } else if (washedCharge != referenceCharge) {
                continue;
            }

            std::string tautPrefix = (ti == 0) ? "" : ("Taut" + std::to_string(ti) + "_");
            double tautomerWeight = ti < tautomerWeights.size() ? tautomerWeights[ti] : 0.0;

            for (int ci = 0; ci < nCombos; ci++) {
                if ((int)allForms.size() >= maxTotalForms) break;

                int combo = combosByPop[ci].combo;
                auto rw = std::make_unique<RWMol>(*washedTaut);
                std::string comboLabel;
                double hhPop = 1.0;

                for (int s = 0; s < nAmb; s++) {
                    const auto &site = ambSites[s];
                    double fracProt = 1.0 / (1.0 + std::pow(10.0, pH - site.pKa));
                    double fracDeprot = 1.0 - fracProt;

                    bool toggle = (combo >> s) & 1;
                    if (!toggle) {
                        hhPop *= site.isAcid ? fracProt : fracDeprot;
                        continue;
                    }

                    Atom *atom = rw->getAtomWithIdx(site.atomIdx);
                    // Skip if tautomerization moved the H away from this atom
                    Atom *parentAtom = parentMol->getAtomWithIdx(site.atomIdx);
                    if (parentAtom->getTotalNumHs() != atom->getTotalNumHs()) {
                        hhPop *= site.isAcid ? fracProt : fracDeprot;
                        continue;
                    }
                    if (site.isAcid) {
                        deprotonateAcidSite(*rw, site.atomIdx);
                        hhPop *= fracDeprot;
                    } else {
                        if (!protonateBaseSite(*rw, site.atomIdx)) {
                            hhPop *= fracDeprot;
                            continue;
                        }
                        hhPop *= fracProt;
                    }
                    if (!comboLabel.empty()) comboLabel += "+";
                    comboLabel += site.isAcid ? "deprot" : "prot";
                    comboLabel += "_atom" + std::to_string(site.atomIdx);
                }

                try { MolOps::sanitizeMol(*rw); } catch (...) { continue; }
                std::string pSmi = MolToSmiles(*rw);
                if (seenSMILES.count(pSmi)) continue;
                seenSMILES.insert(pSmi);

                std::string label = tautPrefix + (comboLabel.empty() ? "Parent" : comboLabel);
                int kind = (ti == 0)
                    ? (comboLabel.empty() ? 0 : 2)   // 0=parent, 2=protomer
                    : (comboLabel.empty() ? 1 : 3); // 1=tautomer, 3=both
                allForms.push_back({pSmi, std::move(rw), label, kind, hhPop * tautomerWeight});
            }
        }

        if (allForms.empty()) {
            result->success = false;
            snprintf(result->errorMessage, 512, "No valid chemical forms generated");
            return result;
        }

        // Normalize form populations (hhPop * tautomerWeight) and filter BEFORE 3D embedding
        // so low-population forms and non-dominant forms (in dominantOnly mode) never pay
        // ETKDGv3 + MMFF94 conformer generation cost.
        {
            double popSum = 0.0;
            for (const auto &f : allForms) popSum += std::max(0.0, f.hhPopulation);
            if (popSum > 0.0) {
                for (auto &f : allForms) f.hhPopulation = std::max(0.0, f.hhPopulation) / popSum;
            } else {
                double equal = 1.0 / (double)allForms.size();
                for (auto &f : allForms) f.hhPopulation = equal;
            }
            std::stable_sort(allForms.begin(), allForms.end(),
                [](const ChemicalForm &a, const ChemicalForm &b) {
                    return a.hhPopulation > b.hhPopulation;
                });
            if (dominantOnly && allForms.size() > 1) {
                allForms.resize(1);
                allForms[0].hhPopulation = 1.0;
            } else if (minPopulation > 0.0 && allForms.size() > 1) {
                std::vector<ChemicalForm> kept;
                kept.reserve(allForms.size());
                for (size_t i = 0; i < allForms.size(); i++) {
                    if (i == 0 || allForms[i].hhPopulation >= minPopulation) {
                        kept.push_back(std::move(allForms[i]));
                    }
                }
                allForms = std::move(kept);
                double keptSum = 0.0;
                for (const auto &f : allForms) keptSum += f.hhPopulation;
                if (keptSum > 0.0) {
                    for (auto &f : allForms) f.hhPopulation /= keptSum;
                }
            }
        }
        result->numForms = (int)allForms.size();

        struct PreparedConformer {
            std::unique_ptr<RWMol> mol;
            double energy;
            int formIdx;
            int confIdx;
            std::string label;
            std::string smi;
            int kind;
            double hhPopulation;
        };
        std::vector<PreparedConformer> allConformers;
        std::mutex allConformersMutex;

        if (conformersPerForm <= 0) {
            // Fast topology-only path (used when experimental 3D template coordinates
            // will replace heavy-atom positions via druse_prepare_on_template):
            // skip ETKDGv3 and MMFF94 completely.
            allConformers.reserve(allForms.size());
            for (int fi = 0; fi < (int)allForms.size(); fi++) {
                auto &form = allForms[fi];
                auto mol = std::make_unique<RWMol>(*form.mol);
                MolOps::addHs(*mol, false, false);
                auto *conf = new Conformer(mol->getNumAtoms());
                for (unsigned a = 0; a < mol->getNumAtoms(); a++) {
                    conf->setAtomPos(a, RDGeom::Point3D(0.0, 0.0, 0.0));
                }
                mol->addConformer(conf, true);
                try { computeGasteigerCharges(*mol); } catch (...) {}
                allConformers.push_back({
                    std::move(mol), std::numeric_limits<double>::quiet_NaN(),
                    fi, 0, form.label, form.smi, form.kind, form.hhPopulation
                });
            }
        } else {
            // Parallelize across surviving forms. Each form gets its own RWMol so they don't
            // share state. EmbedMultipleConfs / minimization use numThreads=1 internally to
            // avoid nested-parallelism oversubscription; TBB handles the outer loop instead.
            druse::parallel_for(0, (int)allForms.size(), [&](int fi) {
              // An RDKit failure on one form must not abort the whole ensemble
              // (TBB would rethrow it on the calling thread).
              try {
                auto &form = allForms[fi];
                auto mol = std::make_unique<RWMol>(*form.mol);
                MolOps::addHs(*mol, false, true);

                auto cids = embed_multiple_metal(*mol, conformersPerForm, 42);
                if ((int)cids.size() < conformersPerForm) {
                    DGeomHelpers::EmbedParameters ep = DGeomHelpers::ETKDGv3;
                    ep.randomSeed = 42;
                    ep.pruneRmsThresh = 0.25;
                    ep.numThreads = 1;
                    ep.clearConfs = cids.empty();
                    int remaining = conformersPerForm - (int)cids.size();
                    auto extra = DGeomHelpers::EmbedMultipleConfs(*mol, remaining, ep);
                    cids.insert(cids.end(), extra.begin(), extra.end());
                    if (cids.empty()) {
                        int cid = DGeomHelpers::EmbedMolecule(*mol, ep);
                        if (cid >= 0) cids.push_back(cid);
                        else {
                            cid = embed_molecule(*mol);
                            if (cid >= 0) cids.push_back(cid);
                        }
                    }
                }
                if (cids.empty()) return;

                std::vector<std::pair<int, double>> mmffResults;
                minimize_confs_mmff_or_uff(*mol, mmffResults, 1, 1000);
                try { computeGasteigerCharges(*mol); } catch (...) {}

                std::vector<std::pair<int, double>> indexed;
                for (int ci = 0; ci < (int)cids.size(); ci++) {
                    double e = conformer_mmff_energy(mmffResults, ci);
                    if (e > 1e6) continue;

                    if (conformer_is_collapsed(*mol, mol->getConformer(cids[ci]))) continue;
                    indexed.push_back({ci, e});
                }

                if (indexed.empty()) {
                    // Every minimum collapsed: replace the first conformer with a fresh valid
                    // embedding rather than handing a collapsed geometry downstream.
                    double e = std::numeric_limits<double>::quiet_NaN();
                    if (!reembed_valid_conformer(*mol, cids[0], &e)) {
                        fprintf(stderr, "[druse] no valid conformer for form %d (%s), skipping\n",
                                fi, form.smi.c_str());
                        return;
                    }
                    indexed.push_back({0, e});
                }

                std::sort(indexed.begin(), indexed.end(), energy_less_nan_last);

                // Post-minimization heavy-atom RMSD pruning (0.30 A) to eliminate duplicate minima
                constexpr double kPostMinRmsdCutoff = 0.30;
                std::vector<std::pair<int, double>> pruned;
                pruned.reserve(indexed.size());
                for (const auto &cand : indexed) {
                    const auto &candConf = mol->getConformer(cids[cand.first]);
                    bool isDup = false;
                    for (const auto &kept : pruned) {
                        if (heavy_atom_aligned_rmsd(*mol, candConf, mol->getConformer(cids[kept.first])) < kPostMinRmsdCutoff) {
                            isDup = true;
                            break;
                        }
                    }
                    if (!isDup) pruned.push_back(cand);
                }
                indexed = std::move(pruned);

                std::vector<PreparedConformer> localConformers;
                localConformers.reserve(indexed.size());
                for (int ri = 0; ri < (int)indexed.size(); ri++) {
                    int confId = cids[indexed[ri].first];
                    double energy = indexed[ri].second;

                    auto confMol = std::make_unique<RWMol>(*mol);
                    if (confMol->getNumConformers() > 1) {
                        std::vector<unsigned int> toRemove;
                        for (auto it = confMol->beginConformers(); it != confMol->endConformers(); ++it) {
                            if ((int)(*it)->getId() != confId) toRemove.push_back((*it)->getId());
                        }
                        for (auto cid : toRemove) confMol->removeConformer(cid);
                    }

                    std::string confLabel = form.label;
                    if (indexed.size() > 1) confLabel += "_Conf" + std::to_string(ri + 1);

                    localConformers.push_back({
                        std::move(confMol), energy, fi, ri, confLabel, form.smi, form.kind, form.hhPopulation
                    });
                }

                std::lock_guard<std::mutex> lock(allConformersMutex);
                for (auto &c : localConformers) allConformers.push_back(std::move(c));
              } catch (const std::exception &e) {
                fprintf(stderr, "[druse] conformer preparation failed for form %d: %s\n", fi, e.what());
              } catch (...) {
                fprintf(stderr, "[druse] conformer preparation failed for form %d\n", fi);
              }
            });
        }

        std::sort(allConformers.begin(), allConformers.end(),
            [](const PreparedConformer &a, const PreparedConformer &b) {
                return a.formIdx != b.formIdx ? a.formIdx < b.formIdx : a.confIdx < b.confIdx;
            });

        // Energy cutoff is applied PER FORM, not globally. Different tautomer/
        // protomer forms have wildly different MMFF baselines (e.g. amino vs
        // imino aminopyridazine differs by 20+ kcal/mol from RDKit's MMFF).
        // A global cutoff would silently drop entire chemical forms.
        if (energyCutoff > 0 && !allConformers.empty()) {
            std::map<int, double> bestEPerForm;
            for (const auto &c : allConformers) {
                if (std::isnan(c.energy)) continue;
                auto it = bestEPerForm.find(c.formIdx);
                if (it == bestEPerForm.end() || c.energy < it->second) {
                    bestEPerForm[c.formIdx] = c.energy;
                }
            }
            allConformers.erase(
                std::remove_if(allConformers.begin(), allConformers.end(),
                    [&](const PreparedConformer &c) {
                        if (std::isnan(c.energy)) return false;
                        auto it = bestEPerForm.find(c.formIdx);
                        if (it == bestEPerForm.end()) return false;
                        return c.energy > it->second + energyCutoff;
                    }),
                allConformers.end());
        }

        // Per-form Boltzmann weighting. MMFF energies are NOT comparable across
        // different chemical species (tautomers, protomers) — their baselines
        // can differ by 20+ kcal/mol, which makes a global Boltzmann factor
        // collapse all but the global-minimum form to ~0. Instead:
        //   1. Conformers within a single form get Boltzmann weights from
        //      that form's own energy minimum.
        //   2. Each form's contribution is scaled by its Henderson-Hasselbalch
        //      population (already computed during protomer enumeration).
        //   3. All weights are then normalized to sum to 1.0.
        double kBT = 0.001987204 * temperature;
        if (kBT < 1e-10) kBT = 0.593;

        std::map<int, double> minEPerForm;
        for (const auto &c : allConformers) {
            if (std::isnan(c.energy)) continue;
            auto it = minEPerForm.find(c.formIdx);
            if (it == minEPerForm.end() || c.energy < it->second) {
                minEPerForm[c.formIdx] = c.energy;
            }
        }

        std::map<int, double> partitionPerForm;
        std::vector<double> withinFormBoltz(allConformers.size(), 0.0);
        for (size_t i = 0; i < allConformers.size(); i++) {
            const auto &c = allConformers[i];
            auto it = minEPerForm.find(c.formIdx);
            // A form with no finite MMFF energy (no MMFF parameters) has no
            // reference: weight its conformers uniformly within the form.
            double dE = (it == minEPerForm.end()) ? 0.0
                      : std::isnan(c.energy) ? 50.0 : (c.energy - it->second);
            double boltz = std::exp(-dE / kBT);
            withinFormBoltz[i] = boltz;
            partitionPerForm[c.formIdx] += boltz;
        }

        std::vector<double> boltzWeights(allConformers.size(), 0.0);
        double totalWeight = 0.0;
        for (size_t i = 0; i < allConformers.size(); i++) {
            const auto &c = allConformers[i];
            auto it = partitionPerForm.find(c.formIdx);
            if (it == partitionPerForm.end() || it->second <= 0) continue;
            double withinFormFraction = withinFormBoltz[i] / it->second;
            boltzWeights[i] = withinFormFraction * c.hhPopulation;
            totalWeight += boltzWeights[i];
        }
        if (totalWeight > 0) {
            for (auto &w : boltzWeights) w /= totalWeight;
        }

        int count = (int)allConformers.size();
        result->count = count;
        result->members = new DruseEnsembleMember[count]();
        result->success = true;

        for (int i = 0; i < count; i++) {
            auto &c = allConformers[i];
            auto &m = result->members[i];
            m.molecule = mol_to_result(*c.mol, name);
            m.mmffEnergy = c.energy;
            m.boltzmannWeight = boltzWeights[i];
            m.kind = c.kind;
            m.conformerIndex = c.confIdx;
            m.formIndex = c.formIdx;
            snprintf(m.label, sizeof(m.label), "%s", c.label.c_str());
            snprintf(m.smiles, sizeof(m.smiles), "%s", c.smi.c_str());
        }

    } catch (const std::exception &e) {
        result->success = false;
        snprintf(result->errorMessage, 512, "Ensemble preparation failed: %s", e.what());
    } catch (...) {
        result->success = false;
        snprintf(result->errorMessage, 512, "Ensemble preparation failed (unknown error)");
    }

    return result;
}

DruseEnsembleResult* druse_prepare_microstate_ensemble(
    const char *name,
    const DruseMicrostateFormInput *forms,
    int32_t numForms,
    double energyCutoff,
    int32_t conformersPerForm,
    double temperature
) {
    auto *result = new DruseEnsembleResult();
    memset(result, 0, sizeof(DruseEnsembleResult));
    result->numConformersPerForm = conformersPerForm;

    if (!forms || numForms <= 0) {
        result->success = false;
        snprintf(result->errorMessage, sizeof(result->errorMessage), "No microstate forms provided");
        return result;
    }

    try {
        struct FormSpec {
            std::unique_ptr<RWMol> mol;
            std::string smi;
            std::string label;
            int kind;
            double population;
        };
        std::vector<FormSpec> validForms;
        validForms.reserve(numForms);
        double popSum = 0.0;
        for (int i = 0; i < numForms; i++) {
            if (!forms[i].smiles || !forms[i].smiles[0]) continue;
            std::unique_ptr<RWMol> mol(SmilesToMol(forms[i].smiles));
            if (!mol) continue;
            double pop = (std::isfinite(forms[i].population) && forms[i].population > 0.0) ? forms[i].population : 1e-6;
            popSum += pop;
            validForms.push_back({
                std::move(mol),
                std::string(forms[i].smiles),
                forms[i].label ? std::string(forms[i].label) : ("Form" + std::to_string(i + 1)),
                (int)forms[i].kind,
                pop
            });
        }
        if (validForms.empty()) {
            result->success = false;
            snprintf(result->errorMessage, sizeof(result->errorMessage), "No valid microstate SMILES");
            return result;
        }
        if (popSum > 0.0) {
            for (auto &f : validForms) f.population /= popSum;
        }
        result->numForms = (int)validForms.size();

        struct PreparedConf {
            std::unique_ptr<RWMol> mol;
            double energy;
            int formIdx;
            int confIdx;
            std::string label;
            std::string smi;
            int kind;
            double population;
        };
        std::vector<PreparedConf> allConformers;
        std::mutex mtx;

        if (conformersPerForm <= 0) {
            allConformers.reserve(validForms.size());
            for (int fi = 0; fi < (int)validForms.size(); fi++) {
                auto &f = validForms[fi];
                auto mol = std::make_unique<RWMol>(*f.mol);
                MolOps::addHs(*mol, false, false);
                auto *conf = new Conformer(mol->getNumAtoms());
                for (unsigned a = 0; a < mol->getNumAtoms(); a++) {
                    conf->setAtomPos(a, RDGeom::Point3D(0.0, 0.0, 0.0));
                }
                mol->addConformer(conf, true);
                try { computeGasteigerCharges(*mol); } catch (...) {}
                allConformers.push_back({
                    std::move(mol), std::numeric_limits<double>::quiet_NaN(),
                    fi, 0, f.label, f.smi, f.kind, f.population
                });
            }
        } else {
            druse::parallel_for(0, (int)validForms.size(), [&](int fi) {
                try {
                    auto &f = validForms[fi];
                    auto mol = std::make_unique<RWMol>(*f.mol);
                    MolOps::addHs(*mol, false, true);

                    auto cids = embed_multiple_metal(*mol, conformersPerForm, 42);
                    if ((int)cids.size() < conformersPerForm) {
                        DGeomHelpers::EmbedParameters ep = DGeomHelpers::ETKDGv3;
                        ep.randomSeed = 42;
                        ep.pruneRmsThresh = 0.25;
                        ep.numThreads = 1;
                        ep.clearConfs = cids.empty();
                        int remaining = conformersPerForm - (int)cids.size();
                        auto extra = DGeomHelpers::EmbedMultipleConfs(*mol, remaining, ep);
                        cids.insert(cids.end(), extra.begin(), extra.end());
                        if (cids.empty()) {
                            int cid = DGeomHelpers::EmbedMolecule(*mol, ep);
                            if (cid >= 0) cids.push_back(cid);
                            else {
                                cid = embed_molecule(*mol);
                                if (cid >= 0) cids.push_back(cid);
                            }
                        }
                    }
                    if (cids.empty()) return;

                    std::vector<std::pair<int, double>> mmffResults;
                    minimize_confs_mmff_or_uff(*mol, mmffResults, 1, 1000);
                    try { computeGasteigerCharges(*mol); } catch (...) {}

                    std::vector<std::pair<int, double>> indexed;
                    for (int ci = 0; ci < (int)cids.size(); ci++) {
                        double e = conformer_mmff_energy(mmffResults, ci);
                        if (e > 1e6) continue;
                        if (conformer_is_collapsed(*mol, mol->getConformer(cids[ci]))) continue;
                        indexed.push_back({ci, e});
                    }
                    if (indexed.empty()) {
                        double e = std::numeric_limits<double>::quiet_NaN();
                        if (!reembed_valid_conformer(*mol, cids[0], &e)) return;
                        indexed.push_back({0, e});
                    }
                    std::sort(indexed.begin(), indexed.end(), energy_less_nan_last);

                    constexpr double kPostMinRmsdCutoff = 0.30;
                    std::vector<std::pair<int, double>> pruned;
                    for (const auto &cand : indexed) {
                        const auto &candConf = mol->getConformer(cids[cand.first]);
                        bool isDup = false;
                        for (const auto &kept : pruned) {
                            if (heavy_atom_aligned_rmsd(*mol, candConf, mol->getConformer(cids[kept.first])) < kPostMinRmsdCutoff) {
                                isDup = true;
                                break;
                            }
                        }
                        if (!isDup) pruned.push_back(cand);
                    }
                    indexed = std::move(pruned);

                    std::vector<PreparedConf> localConfs;
                    localConfs.reserve(indexed.size());
                    for (int ri = 0; ri < (int)indexed.size(); ri++) {
                        int confId = cids[indexed[ri].first];
                        double energy = indexed[ri].second;
                        auto confMol = std::make_unique<RWMol>(*mol, /*quickCopy=*/true);
                        confMol->addConformer(new RDKit::Conformer(mol->getConformer(confId)), true);
                        std::string confLabel = f.label;
                        if (indexed.size() > 1) confLabel += "_Conf" + std::to_string(ri + 1);
                        localConfs.push_back({
                            std::move(confMol), energy, fi, ri, confLabel, f.smi, f.kind, f.population
                        });
                    }

                    std::lock_guard<std::mutex> lock(mtx);
                    for (auto &c : localConfs) allConformers.push_back(std::move(c));
                } catch (...) {
                }
            });
        }

        std::sort(allConformers.begin(), allConformers.end(), [](const PreparedConf &a, const PreparedConf &b) {
            return a.formIdx != b.formIdx ? a.formIdx < b.formIdx : a.confIdx < b.confIdx;
        });

        if (energyCutoff > 0 && !allConformers.empty()) {
            std::map<int, double> bestE;
            for (const auto &c : allConformers) {
                if (std::isnan(c.energy)) continue;
                auto it = bestE.find(c.formIdx);
                if (it == bestE.end() || c.energy < it->second) bestE[c.formIdx] = c.energy;
            }
            allConformers.erase(
                std::remove_if(allConformers.begin(), allConformers.end(), [&](const PreparedConf &c) {
                    if (std::isnan(c.energy)) return false;
                    auto it = bestE.find(c.formIdx);
                    return it != bestE.end() && c.energy > it->second + energyCutoff;
                }),
                allConformers.end());
        }

        double kBT = 0.001987204 * temperature;
        if (kBT < 1e-10) kBT = 0.593;
        std::map<int, double> minE, partE;
        for (const auto &c : allConformers) {
            if (std::isnan(c.energy)) continue;
            auto it = minE.find(c.formIdx);
            if (it == minE.end() || c.energy < it->second) minE[c.formIdx] = c.energy;
        }
        std::vector<double> within(allConformers.size(), 0.0);
        for (size_t i = 0; i < allConformers.size(); i++) {
            const auto &c = allConformers[i];
            auto it = minE.find(c.formIdx);
            double dE = (it == minE.end()) ? 0.0 : std::isnan(c.energy) ? 50.0 : (c.energy - it->second);
            within[i] = std::exp(-dE / kBT);
            partE[c.formIdx] += within[i];
        }
        std::vector<double> weights(allConformers.size(), 0.0);
        double totalW = 0.0;
        for (size_t i = 0; i < allConformers.size(); i++) {
            double z = partE[allConformers[i].formIdx];
            if (z > 0.0) {
                weights[i] = (within[i] / z) * allConformers[i].population;
                totalW += weights[i];
            }
        }
        if (totalW > 0.0) {
            for (auto &w : weights) w /= totalW;
        }

        int count = (int)allConformers.size();
        result->count = count;
        result->members = new DruseEnsembleMember[count]();
        result->success = true;
        for (int i = 0; i < count; i++) {
            auto &c = allConformers[i];
            auto &m = result->members[i];
            m.molecule = mol_to_result(*c.mol, name);
            m.mmffEnergy = c.energy;
            m.boltzmannWeight = weights[i];
            m.kind = c.kind;
            m.conformerIndex = c.confIdx;
            m.formIndex = c.formIdx;
            snprintf(m.label, sizeof(m.label), "%s", c.label.c_str());
            snprintf(m.smiles, sizeof(m.smiles), "%s", c.smi.c_str());
        }
    } catch (const std::exception &e) {
        result->success = false;
        snprintf(result->errorMessage, sizeof(result->errorMessage), "Microstate ensemble failed: %s", e.what());
    } catch (...) {
        result->success = false;
        snprintf(result->errorMessage, sizeof(result->errorMessage), "Microstate ensemble failed (unknown error)");
    }

    return result;
}
