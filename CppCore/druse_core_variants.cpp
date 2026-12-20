// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core_internal.h"

// Tautomer, protomer, and ensemble preparation.

#include <algorithm>
#include <cmath>
#include <GraphMol/MolStandardize/Tautomer.h>
#include <GraphMol/Substruct/SubstructMatch.h>
#include <map>
#include <mutex>
#include <set>
#include "druse_parallel.h"

static std::vector<double> tautomer_population_weights(const std::vector<int> &scores) {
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

/// Helper: generate 3D for a molecule and return MMFF energy, or NaN on failure.
static double embed_and_minimize(RWMol &mol) {
    MolOps::addHs(mol, false, true);
    int cid = embed_molecule(mol);
    if (cid < 0) {
        try { RDDepict::compute2DCoords(mol); } catch (...) {}
        return NAN;
    }
    double energy = NAN;
    if (!mmff_minimize_single(mol, cid, &energy)) return NAN;
    return energy;
}

DruseVariantSet* druse_enumerate_tautomers(
    const char *smiles, const char *name,
    int32_t maxTautomers, double energyCutoff
) {
    auto *set = new DruseVariantSet();
    memset(set, 0, sizeof(DruseVariantSet));

    (void)energyCutoff;

    if (!smiles || !smiles[0]) return set;

    try {
        std::unique_ptr<ROMol> mol(SmilesToMol(smiles));
        if (!mol) return set;

        struct TautEntry {
            std::string smi;
            std::unique_ptr<RWMol> rwmol;
            double energy;
            int score;
        };
        std::vector<TautEntry> entries;
        std::set<std::string> seen;

        try {
            MolStandardize::TautomerEnumerator enumerator;
            enumerator.setMaxTautomers(std::max(maxTautomers * 2, (int32_t)4));
            enumerator.setMaxTransforms(500);
            auto result = enumerator.enumerate(*mol);

            for (const auto &taut : result) {
                std::string dedupSmi;
                try {
                    RWMol kekulized(*taut);
                    MolOps::Kekulize(kekulized);
                    dedupSmi = MolToSmiles(kekulized);
                } catch (...) {
                    dedupSmi = MolToSmiles(*taut);
                }
                if (seen.count(dedupSmi)) continue;
                seen.insert(dedupSmi);

                auto rw = std::make_unique<RWMol>(*taut);
                int score = MolStandardize::TautomerScoringFunctions::scoreTautomer(*rw);
                double energy = -score;

                std::string displaySmi = MolToSmiles(*taut);
                entries.push_back({displaySmi, std::move(rw), energy, score});
                if ((int)entries.size() >= maxTautomers) break;
            }
        } catch (const std::exception &e) {
            fprintf(stderr, "[druse] tautomer enumeration failed: %s\n", e.what());
        } catch (...) {
            fprintf(stderr, "[druse] tautomer enumeration failed: unknown error\n");
        }

        if (entries.empty()) {
            auto rw = std::make_unique<RWMol>(*mol);
            int score = MolStandardize::TautomerScoringFunctions::scoreTautomer(*rw);
            entries.push_back({MolToSmiles(*mol), std::move(rw), (double)-score, score});
        }

        std::sort(entries.begin(), entries.end(), [](const TautEntry &a, const TautEntry &b) {
            return a.energy < b.energy;
        });

        int count = (int)entries.size();
        if (count == 0) return set;

        set->count = count;
        set->variants = new DruseMoleculeResult*[count]();
        set->scores = new double[count];
        set->infos = new DruseVariantInfo[count];

        for (int i = 0; i < count; i++) {
            set->variants[i] = mol_to_result(*entries[i].rwmol, name);
            set->scores[i] = entries[i].energy;
            set->infos[i].kind = 0;
            snprintf(set->infos[i].label, sizeof(set->infos[i].label),
                     "Tautomer %d (score %d)", i + 1, entries[i].score);
        }
    } catch (...) {
    }

    return set;
}

DruseVariantSet* druse_enumerate_protomers(
    const char *smiles, const char *name,
    int32_t maxProtomers, double pH, double pkaThreshold
) {
    auto *set = new DruseVariantSet();
    memset(set, 0, sizeof(DruseVariantSet));

    if (!smiles || !smiles[0]) return set;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return set;

        MolStandardize::Uncharger().unchargeInPlace(*mol);
        struct IonizableSite {
            int groupIdx;
            int atomIdx;
            std::string label;
        };
        std::vector<IonizableSite> ambiguousSites;
        for (const auto &[index, group, isAcid, pKa] : detectIonSitesInternal(*mol)) {
            if (std::abs(pH - pKa) <= pkaThreshold) {
                ambiguousSites.push_back({group, index, kIonizableGroups[group].name});
            } else if (isAcid && pH > pKa) {
                deprotonateAcidSite(*mol, index);
            } else if (!isAcid && pH < pKa) {
                protonateBaseSite(*mol, index);
            }
        }

        int nSites = std::min((int)ambiguousSites.size(), 10);
        int nCombinations = 1 << nSites;

        struct ComboPopulation { int combo; double population; };
        std::vector<ComboPopulation> combosByPop;
        combosByPop.reserve(nCombinations);
        for (int combo = 0; combo < nCombinations; combo++) {
            double pop = 1.0;
            for (int s = 0; s < nSites; s++) {
                bool toggle = (combo >> s) & 1;
                const auto &grp = kIonizableGroups[ambiguousSites[s].groupIdx];
                double fracProt = 1.0 / (1.0 + std::pow(10.0, pH - grp.pKa));
                double fracDeprot = 1.0 - fracProt;
                pop *= toggle ? (grp.isAcid ? fracDeprot : fracProt)
                              : (grp.isAcid ? fracProt : fracDeprot);
            }
            combosByPop.push_back({combo, pop});
        }
        std::sort(combosByPop.begin(), combosByPop.end(),
            [](const ComboPopulation &a, const ComboPopulation &b) {
                return a.population > b.population;
            });
        int nToTry = std::min((int)combosByPop.size(), (int)maxProtomers);

        struct ProtomerEntry {
            std::string smi;
            std::unique_ptr<RWMol> rwmol;
            double energy;
            std::string label;
        };
        std::vector<ProtomerEntry> entries;
        std::set<std::string> seen;

        for (int ci = 0; ci < nToTry; ci++) {
            int combo = combosByPop[ci].combo;
            auto rw = std::make_unique<RWMol>(*mol);

            std::string comboLabel;
            for (int s = 0; s < nSites; s++) {
                bool toggle = (combo >> s) & 1;
                if (!toggle) continue;

                const auto &site = ambiguousSites[s];
                const auto &grp = kIonizableGroups[site.groupIdx];
                if (grp.isAcid) deprotonateAcidSite(*rw, site.atomIdx);
                else protonateBaseSite(*rw, site.atomIdx);

                if (!comboLabel.empty()) comboLabel += ", ";
                comboLabel += std::string(grp.isAcid ? "deprot " : "prot ") + grp.name;
            }

            try { MolOps::sanitizeMol(*rw); } catch (...) { continue; }

            std::string protSmi = MolToSmiles(*rw);
            if (seen.count(protSmi)) continue;
            seen.insert(protSmi);

            if (comboLabel.empty()) comboLabel = "Parent (as-drawn)";

            double energy = embed_and_minimize(*rw);
            entries.push_back({protSmi, std::move(rw), energy, comboLabel});
        }

        std::sort(entries.begin(), entries.end(), [](const ProtomerEntry &a, const ProtomerEntry &b) {
            if (std::isnan(a.energy)) return false;
            if (std::isnan(b.energy)) return true;
            return a.energy < b.energy;
        });

        int count = std::min((int)entries.size(), (int)maxProtomers);
        if (count == 0) return set;

        set->count = count;
        set->variants = new DruseMoleculeResult*[count]();
        set->scores = new double[count];
        set->infos = new DruseVariantInfo[count];

        for (int i = 0; i < count; i++) {
            set->variants[i] = mol_to_result(*entries[i].rwmol, name);
            set->scores[i] = entries[i].energy;
            set->infos[i].kind = 1;
            snprintf(set->infos[i].label, sizeof(set->infos[i].label), "%s", entries[i].label.c_str());
        }
    } catch (...) {
    }

    return set;
}

void druse_free_variant_set(DruseVariantSet *set) {
    if (!set) return;
    if (set->variants) {
        for (int i = 0; i < set->count; i++) {
            druse_free_molecule_result(set->variants[i]);
        }
        delete[] set->variants;
    }
    delete[] set->scores;
    delete[] set->infos;
    delete set;
}

// ============================================================================
// Unified Ligand Ensemble Preparation
// ============================================================================
//
// Pipeline: SMILES → protomers(pH) → tautomers(each) → dedup → conformers(each)
//           → addH + MMFF minimize + Gasteiger charges → Boltzmann weights

DruseEnsembleResult* druse_prepare_ligand_ensemble(
    const char *smiles, const char *name,
    double pH, double pkaThreshold,
    int32_t maxTautomers, int32_t maxProtomers,
    double energyCutoff, int32_t conformersPerForm,
    double temperature
) {
    return druse_prepare_ligand_ensemble_smarts_filtered(
        smiles, name, pH, pkaThreshold,
        maxTautomers, maxProtomers,
        energyCutoff, conformersPerForm, temperature,
        /*minPopulation=*/0.0, /*dominantOnly=*/false
    );
}

DruseEnsembleResult* druse_prepare_ligand_ensemble_smarts_filtered(
    const char *smiles, const char *name,
    double pH, double pkaThreshold,
    int32_t maxTautomers, int32_t maxProtomers,
    double energyCutoff, int32_t conformersPerForm,
    double temperature,
    double minPopulation,
    bool dominantOnly
) {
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

        struct ChemicalForm {
            std::string smi;
            std::unique_ptr<RWMol> mol;
            std::string label;
            int kind;
            double hhPopulation = 1.0;
        };
        std::vector<ChemicalForm> allForms;
        std::set<std::string> seenSMILES;

        std::vector<IonizableSiteEntry> coupledSites;
        for (const auto &[index, group, isAcid, pKa] : detectIonSitesInternal(*parentMol))
            coupledSites.push_back({index, group, isAcid, pKa});

        applySiteProximityCoupling(*parentMol, coupledSites);

        struct IonSite { int groupIdx; int atomIdx; bool isAcid; double groupPKa; };
        std::vector<IonSite> allSites;
        allSites.reserve(coupledSites.size());
        for (const auto &s : coupledSites) {
            allSites.push_back({s.groupIdx, s.atomIdx, s.isAcid, s.pKa});
        }

        auto washedMol = std::make_unique<RWMol>(*parentMol);
        for (const auto &site : allSites) {
            double deltaPH = pH - site.groupPKa;

            if (site.isAcid && deltaPH > pkaThreshold) {
                deprotonateAcidSite(*washedMol, site.atomIdx);
            } else if (!site.isAcid && deltaPH < -pkaThreshold) {
                protonateBaseSite(*washedMol, site.atomIdx);
            }
        }
        MolOps::sanitizeMol(*washedMol);

        std::vector<IonSite> ambSites;
        for (const auto &site : allSites) {
            double deltaPH = std::abs(pH - site.groupPKa);
            if (deltaPH <= pkaThreshold) {
                ambSites.push_back(site);
            }
        }

        // Diagnostic: log all detected sites and which passed the ambiguity filter
        if (allSites.size() > 0) {
            fprintf(stderr, "[druse] %s: %zu ionizable sites detected, %zu ambiguous (pH=%.1f, threshold=%.1f)\n",
                    name, allSites.size(), ambSites.size(), pH, pkaThreshold);
            for (const auto &site : allSites) {
                double deltaPH = std::abs(pH - site.groupPKa);
                fprintf(stderr, "  atom %d: %s pKa=%.1f %s %s\n",
                        site.atomIdx, kIonizableGroups[site.groupIdx].name,
                        site.groupPKa, site.isAcid ? "(acid)" : "(base)",
                        deltaPH <= pkaThreshold ? "** AMBIGUOUS **" : "");
            }
        }

        // Cap ambiguous sites — 2^N combinations grow exponentially
        // Use 16 to handle large molecules without combinatorial explosion
        int nAmbSites = std::min((int)ambSites.size(), 16);
        int nTotalCombos = 1 << nAmbSites;

        struct ComboPopulation { int combo; double population; };
        std::vector<ComboPopulation> combosByPop;
        combosByPop.reserve(nTotalCombos);
        for (int combo = 0; combo < nTotalCombos; combo++) {
            double pop = 1.0;
            for (int s = 0; s < nAmbSites; s++) {
                const auto &site = ambSites[s];
                double fracProt = 1.0 / (1.0 + std::pow(10.0, pH - site.groupPKa));
                double fracDeprot = 1.0 - fracProt;
                bool toggle = (combo >> s) & 1;
                pop *= !toggle ? (site.isAcid ? fracProt : fracDeprot)
                               : (site.isAcid ? fracDeprot : fracProt);
            }
            combosByPop.push_back({combo, pop});
        }
        std::sort(combosByPop.begin(), combosByPop.end(),
            [](const ComboPopulation &a, const ComboPopulation &b) {
                return a.population > b.population;
            });
        int nCombos = std::min((int)combosByPop.size(), (int)maxProtomers);

        struct ProtomerForm {
            std::string smi;
            std::unique_ptr<RWMol> mol;
            std::string label;
            double hhPopulation;
        };
        std::vector<ProtomerForm> protomers;

        for (int ci = 0; ci < nCombos; ci++) {
            int combo = combosByPop[ci].combo;
            auto rw = std::make_unique<RWMol>(*washedMol);
            std::string comboLabel;
            double hhPop = 1.0;

            for (int s = 0; s < nAmbSites; s++) {
                const auto &site = ambSites[s];
                double fracProt = 1.0 / (1.0 + std::pow(10.0, pH - site.groupPKa));
                double fracDeprot = 1.0 - fracProt;

                bool toggle = (combo >> s) & 1;
                if (!toggle) {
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
                comboLabel += std::string(site.isAcid ? "deprot_" : "prot_") +
                    kIonizableGroups[site.groupIdx].name;
            }

            try { MolOps::sanitizeMol(*rw); } catch (...) { continue; }
            std::string pSmi = MolToSmiles(*rw);
            if (seenSMILES.count(pSmi)) continue;
            seenSMILES.insert(pSmi);

            if (comboLabel.empty()) comboLabel = "Parent";
            protomers.push_back({pSmi, std::move(rw), comboLabel, hhPop});
        }

        if (protomers.empty()) {
            auto rw = std::make_unique<RWMol>(*washedMol);
            std::string wSmi = MolToSmiles(*rw);
            seenSMILES.insert(wSmi);
            protomers.push_back({wSmi, std::move(rw), "Parent", 1.0});
        }

        int maxTotalForms = maxProtomers * maxTautomers;
        if (maxTotalForms > 500) maxTotalForms = 500;

        for (auto &prot : protomers) {
            if ((int)allForms.size() >= maxTotalForms) break;

            struct LocalForm {
                std::string smi;
                std::unique_ptr<RWMol> mol;
                std::string label;
                int kind;
                int tautomerScore;
            };
            std::vector<LocalForm> localForms;

            auto addLocalForm = [&](std::string smi, std::unique_ptr<RWMol> rw,
                                    std::string label, int kind) {
                int score = 0;
                try { score = MolStandardize::TautomerScoringFunctions::scoreTautomer(*rw); } catch (...) {}
                localForms.push_back({std::move(smi), std::move(rw), std::move(label), kind, score});
            };

            if (!seenSMILES.count(prot.smi)) seenSMILES.insert(prot.smi);
            {
                auto rw = std::make_unique<RWMol>(*prot.mol);
                int kind = (prot.label != "Parent") ? 2 : 0;
                addLocalForm(prot.smi, std::move(rw), prot.label, kind);
            }

            try {
                MolStandardize::TautomerEnumerator enumerator;
                // Request more tautomers than needed so filtering still leaves enough
                enumerator.setMaxTautomers(std::max(maxTautomers * 2, 4));
                enumerator.setMaxTransforms(500);
                auto tautResult = enumerator.enumerate(*prot.mol);

                // Tautomers are told apart by constitution: RDKit drops the stereo of a centre next to a carbonyl
                // while it enumerates, and that stereo-less copy of the protomer is not a tautomer.
                const std::string protomerConstitution = MolToSmiles(*prot.mol, false);
                int tautCount = 0;
                for (const auto &taut : tautResult) {
                    if (tautCount >= maxTautomers || (int)allForms.size() >= maxTotalForms) break;
                    auto rw = std::make_unique<RWMol>(*taut);
                    try { MolOps::sanitizeMol(*rw); } catch (...) { continue; }
                    if (MolToSmiles(*rw, false) == protomerConstitution) continue;
                    std::string tSmi = MolToSmiles(*rw);

                    if (seenSMILES.count(tSmi)) continue;
                    seenSMILES.insert(tSmi);

                    bool isFromProtomer = (prot.label != "Parent");
                    int kind = isFromProtomer ? 3 : 1;

                    std::string label = prot.label;
                    if (label != "Parent") label += "_";
                    else label = "";
                    label += "Taut" + std::to_string(tautCount + 1);

                    addLocalForm(tSmi, std::move(rw), label, kind);
                    tautCount++;
                }
            } catch (const std::exception &e) {
                // Log tautomer enumeration failure — don't swallow silently
                fprintf(stderr, "[druse] tautomer enumeration failed for %s: %s\n",
                        prot.label.c_str(), e.what());
            } catch (...) {
                fprintf(stderr, "[druse] tautomer enumeration failed for %s: unknown error\n",
                        prot.label.c_str());
            }

            std::vector<int> tautomerScores;
            tautomerScores.reserve(localForms.size());
            for (const auto &form : localForms) tautomerScores.push_back(form.tautomerScore);
            auto tautomerWeights = tautomer_population_weights(tautomerScores);

            for (size_t i = 0; i < localForms.size() && (int)allForms.size() < maxTotalForms; i++) {
                auto &form = localForms[i];
                double formPopulation = prot.hhPopulation *
                    (i < tautomerWeights.size() ? tautomerWeights[i] : 0.0);
                allForms.push_back({
                    std::move(form.smi), std::move(form.mol), std::move(form.label),
                    form.kind, formPopulation
                });
            }
        }

        if (allForms.empty()) {
            result->success = false;
            snprintf(result->errorMessage, 512, "No valid chemical forms generated");
            return result;
        }

        // Normalize form populations (hhPop * tautomerWeight) and filter BEFORE 3D embedding.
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
            // Parallelize across surviving forms (see druse_core_protonation_tools.cpp for
            // rationale). Inner numThreads=1 to avoid nested-parallelism oversubscription.
            druse::parallel_for(0, (int)allForms.size(), [&](int fi) {
              // An RDKit failure on one form must not abort the whole ensemble
              // (TBB would rethrow it on the calling thread).
              try {
                auto &form = allForms[fi];
                auto mol = std::make_unique<RWMol>(*form.mol);
                MolOps::addHs(*mol, false, true);

                // Automatically enable macrocycle torsion/1-4 geometry rules when a ring has ≥ 10 atoms
                bool hasMacrocycle = false;
                if (mol->getRingInfo() && mol->getRingInfo()->isInitialized()) {
                    for (const auto &ring : mol->getRingInfo()->atomRings()) {
                        if (ring.size() >= 10) { hasMacrocycle = true; break; }
                    }
                }
                std::vector<int> cids;
                if (!hasMacrocycle) {
                    cids = embed_multiple_metal(*mol, conformersPerForm, 42);
                }
                if ((int)cids.size() < conformersPerForm) {
                    DGeomHelpers::EmbedParameters embedParams = DGeomHelpers::ETKDGv3;
                    embedParams.randomSeed = 42;
                    embedParams.pruneRmsThresh = 0.25;
                    embedParams.numThreads = 1;
                    embedParams.clearConfs = cids.empty();
                    if (hasMacrocycle) {
                        embedParams.useMacrocycleTorsions = true;
                        embedParams.useMacrocycle14config = true;
                    }
                    int remaining = conformersPerForm - (int)cids.size();
                    auto extra = DGeomHelpers::EmbedMultipleConfs(*mol, remaining, embedParams);
                    cids.insert(cids.end(), extra.begin(), extra.end());
                    if (cids.empty()) {
                        int cid = DGeomHelpers::EmbedMolecule(*mol, embedParams);
                        if (cid >= 0) cids.push_back(cid);
                        else {
                            cid = embed_molecule(*mol);
                            if (cid >= 0) cids.push_back(cid);
                        }
                    }
                }

                if (cids.empty()) {
                    fprintf(stderr, "[druse] conformer generation failed for form %d (%s), skipping\n",
                            fi, form.smi.c_str());
                    return;
                }

                std::vector<std::pair<int, double>> mmffResults;
                minimize_confs_mmff_or_uff(*mol, mmffResults, /*numThreads=*/1, /*maxIters=*/1000);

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

                    // Quick-copy topology without copying all K conformers (avoids O(K^2 * N) copies),
                    // then attach only the single selected conformer.
                    auto confMol = std::make_unique<RWMol>(*mol, /*quickCopy=*/true);
                    confMol->addConformer(new RDKit::Conformer(mol->getConformer(confId)), true);

                    std::string confLabel = form.label;
                    if (indexed.size() > 1) {
                        confLabel += "_Conf" + std::to_string(ri + 1);
                    }

                    localConformers.push_back({
                        std::move(confMol), energy, fi, ri,
                        confLabel, form.smi, form.kind, form.hhPopulation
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

        // Completion order of the parallel loop is nondeterministic; restore a
        // stable (form, conformer) order so member indices are reproducible.
        std::sort(allConformers.begin(), allConformers.end(),
            [](const PreparedConformer &a, const PreparedConformer &b) {
                return a.formIdx != b.formIdx ? a.formIdx < b.formIdx : a.confIdx < b.confIdx;
            });

        // Per-form energy cutoff (see druse_core_protonation_tools.cpp for rationale).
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
                allConformers.end()
            );
        }

        // Per-form Boltzmann weighting (see druse_core_protonation_tools.cpp).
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

void druse_free_ensemble_result(DruseEnsembleResult *result) {
    if (!result) return;
    if (result->members) {
        for (int i = 0; i < result->count; i++) {
            druse_free_molecule_result(result->members[i].molecule);
        }
        delete[] result->members;
    }
    delete result;
}
