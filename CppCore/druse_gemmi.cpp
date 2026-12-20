// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gemmi/metadata.hpp>
#include <gemmi/mmcif.hpp>
#include <gemmi/mmread.hpp>
#include <gemmi/polyheur.hpp>

namespace {

DruseMoleculeResult* make_structure_error(const char* msg) {
    auto* result = new DruseMoleculeResult();
    std::memset(result, 0, sizeof(DruseMoleculeResult));
    result->success = false;
    if (msg) {
        std::strncpy(result->errorMessage, msg, sizeof(result->errorMessage) - 1);
    }
    return result;
}

template <size_t N>
void copy_fixed(char (&dest)[N], const std::string& src) {
    std::strncpy(dest, src.c_str(), N - 1);
    dest[N - 1] = '\0';
}

gemmi::Structure read_structure_from_text(const char* content) {
    std::string buffer(content);
    return gemmi::read_structure_from_memory(
        buffer.data(),
        buffer.size(),
        "druse_structure",
        gemmi::CoorFormat::Detect
    );
}

int residue_sequence_number(const gemmi::Residue& residue) {
    return residue.seqid.num.has_value() ? *residue.seqid.num : 0;
}

} // namespace

DruseMoleculeResult* druse_parse_structure(const char* content) {
    if (!content || !content[0]) {
        return make_structure_error("Empty structure content");
    }

    try {
        gemmi::Structure structure = read_structure_from_text(content);
        if (structure.models.empty()) {
            return make_structure_error("No coordinate model found");
        }

        gemmi::setup_entities(structure);
        gemmi::assign_het_flags(structure);

        gemmi::Model& model = structure.models.front();
        int32_t atomCount = 0;
        for (gemmi::Chain& chain : model.chains) {
            for (gemmi::Residue& residue : chain.residues) {
                atomCount += static_cast<int32_t>(residue.atoms.size());
            }
        }

        if (atomCount <= 0) {
            return make_structure_error("No atoms found in structure");
        }

        auto* result = new DruseMoleculeResult();
        std::memset(result, 0, sizeof(DruseMoleculeResult));
        result->success = true;
        copy_fixed(result->name, structure.name.empty() ? "structure" : structure.name);
        result->atomCount = atomCount;
        result->atoms = new DruseAtom[atomCount];

        int32_t atomCursor = 0;
        for (gemmi::Chain& chain : model.chains) {
            for (gemmi::Residue& residue : chain.residues) {
                for (gemmi::Atom& atom : residue.atoms) {
                    DruseAtom& out = result->atoms[atomCursor++];
                    std::memset(&out, 0, sizeof(DruseAtom));
                    out.x = static_cast<float>(atom.pos.x);
                    out.y = static_cast<float>(atom.pos.y);
                    out.z = static_cast<float>(atom.pos.z);
                    out.atomicNum = atom.element.atomic_number();
                    out.charge = 0.0f;
                    out.formalCharge = atom.charge;
                    copy_fixed(out.symbol, atom.element.name());
                    copy_fixed(out.name, atom.name);
                    copy_fixed(out.residueName, residue.name);
                    copy_fixed(out.chainID, chain.name.empty() ? "A" : chain.name);
                    out.residueSeq = residue_sequence_number(residue);
                    if (residue.seqid.icode != ' ') out.insertionCode[0] = residue.seqid.icode;
                    out.occupancy = atom.occ;
                    out.tempFactor = atom.b_iso;
                    if (atom.altloc != '\0') {
                        copy_fixed(out.altLoc, std::string(1, atom.altloc));
                    }
                    out.isHetAtom = residue.het_flag == 'H';
                }
            }
        }

        return result;
    } catch (const std::exception& error) {
        return make_structure_error(error.what());
    } catch (...) {
        return make_structure_error("Unknown error parsing structure with gemmi");
    }
}

// ============================================================================
// Entity Sequence Extraction (SEQRES / entity_poly_seq)
// ============================================================================

DruseEntitySequenceResult* druse_get_entity_sequences(const char* content) {
    auto* result = new DruseEntitySequenceResult();
    std::memset(result, 0, sizeof(DruseEntitySequenceResult));

    if (!content || !content[0]) {
        result->success = false;
        std::strncpy(result->errorMessage, "Empty structure content", sizeof(result->errorMessage) - 1);
        return result;
    }

    try {
        gemmi::Structure structure = read_structure_from_text(content);
        if (structure.models.empty()) {
            result->success = false;
            std::strncpy(result->errorMessage, "No coordinate model found", sizeof(result->errorMessage) - 1);
            return result;
        }

        gemmi::setup_entities(structure);

        // Collect per-chain sequences: map author chain ID → sequence of 3-letter codes
        struct ChainSeq {
            std::string chainID;
            std::vector<std::string> residues;
        };
        std::vector<ChainSeq> chainSeqs;

        gemmi::Model& model = structure.models.front();
        for (const gemmi::Chain& chain : model.chains) {
            // Get the polymer subchain for this chain
            auto polymer = chain.get_polymer();
            if (polymer.size() == 0) continue;

            // Find the entity for this polymer's subchain
            std::string subchain = polymer.subchain_id();
            const gemmi::Entity* entity = gemmi::find_entity_of_subchain(subchain, structure.entities);
            if (!entity || entity->full_sequence.empty()) continue;
            if (entity->entity_type != gemmi::EntityType::Polymer) continue;

            ChainSeq cs;
            cs.chainID = chain.name.empty() ? "A" : chain.name;
            cs.residues.reserve(entity->full_sequence.size());
            for (const std::string& mon : entity->full_sequence) {
                cs.residues.push_back(gemmi::Entity::first_mon(mon));
            }
            chainSeqs.push_back(std::move(cs));
        }

        if (chainSeqs.empty()) {
            result->success = true;
            result->chainCount = 0;
            result->chains = nullptr;
            return result;
        }

        result->chainCount = static_cast<int32_t>(chainSeqs.size());
        result->chains = new DruseChainSequence[result->chainCount];

        for (int32_t i = 0; i < result->chainCount; ++i) {
            const auto& cs = chainSeqs[i];
            DruseChainSequence& out = result->chains[i];
            std::memset(&out, 0, sizeof(DruseChainSequence));
            copy_fixed(out.chainID, cs.chainID);
            out.residueCount = static_cast<int32_t>(cs.residues.size());

            if (out.residueCount > 0) {
                out.residueNames = new char[out.residueCount][8];
                for (int32_t j = 0; j < out.residueCount; ++j) {
                    std::memset(out.residueNames[j], 0, 8);
                    std::strncpy(out.residueNames[j], cs.residues[j].c_str(), 7);
                }
            }
        }

        result->success = true;
        return result;

    } catch (const std::exception& error) {
        result->success = false;
        std::strncpy(result->errorMessage, error.what(), sizeof(result->errorMessage) - 1);
        return result;
    } catch (...) {
        result->success = false;
        std::strncpy(result->errorMessage, "Unknown error extracting entity sequences", sizeof(result->errorMessage) - 1);
        return result;
    }
}

void druse_free_entity_sequence_result(DruseEntitySequenceResult* result) {
    if (!result) return;
    if (result->chains) {
        for (int32_t i = 0; i < result->chainCount; ++i) {
            delete[] result->chains[i].residueNames;
        }
        delete[] result->chains;
    }
    delete result;
}
