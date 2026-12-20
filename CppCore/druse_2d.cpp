// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core.h"

#include <GraphMol/GraphMol.h>
#include <GraphMol/SmilesParse/SmilesParse.h>
#include <GraphMol/MolOps.h>
#include <GraphMol/Depictor/RDDepictor.h>
#include <GraphMol/MolDraw2D/MolDraw2DSVG.h>
#include <GraphMol/MolDraw2D/MolDraw2DUtils.h>

#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

using namespace RDKit;

extern "C" {
typedef struct {
    int32_t atomCount;
    float *coords;
    int32_t *atomicNums;
    bool *isAromatic;
    int32_t bondCount;
    DruseBond *bonds;
} DruseCchem2DCoords;

bool druse_cchem_compute_2d_coords_raw(const char *smiles, DruseCchem2DCoords *out);
void druse_cchem_2d_coords_free(DruseCchem2DCoords *res);
char* druse_cchem_mol_to_svg_raw(const char *smiles, int32_t width, int32_t height);
}

static std::mutex g_rdkit_2d_mutex;

// ============================================================================
// 2D Coordinate Generation (cchem ARM NEON primary, RDDepict fallback)
// ============================================================================

static Druse2DResult* compute_2d_coords_rdkit(const char *smiles) {
    std::lock_guard<std::mutex> lock(g_rdkit_2d_mutex);
    Druse2DResult *res = nullptr;
    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return nullptr;

        // Remove explicit Hs for a cleaner 2D depiction (heavy atoms only)
        MolOps::removeAllHs(*mol);

        // Generate 2D coordinates via CoordGen (RDKit's default depiction engine)
        RDDepict::compute2DCoords(*mol);

        if (mol->getNumConformers() == 0) return nullptr;

        const auto &conf = mol->getConformer(0);
        int natoms = (int)mol->getNumAtoms();

        res = new Druse2DResult();
        res->atomCount = natoms;
        res->coords = new float[natoms * 2];   // flat [x0, y0, x1, y1, ...]
        res->atomicNums = new int32_t[natoms];
        res->isAromatic = new bool[natoms];

        // Capture aromaticity BEFORE Kekulization (which clears aromatic flags)
        for (int i = 0; i < natoms; i++) {
            const auto &pos = conf.getAtomPos(i);
            res->coords[i * 2]     = (float)pos.x;
            res->coords[i * 2 + 1] = (float)pos.y;
            res->atomicNums[i] = mol->getAtomWithIdx(i)->getAtomicNum();
            res->isAromatic[i] = mol->getAtomWithIdx(i)->getIsAromatic();
        }

        // Kekulize to get alternating single/double bonds for aromatic rings
        // (standard chemistry depiction instead of bond order 4)
        MolOps::Kekulize(*mol);

        // Bonds
        int nbonds = (int)mol->getNumBonds();
        res->bondCount = nbonds;
        res->bonds = new DruseBond[nbonds];

        for (int i = 0; i < nbonds; i++) {
            const auto *bond = mol->getBondWithIdx(i);
            DruseBond &db = res->bonds[i];
            db.atom1 = bond->getBeginAtomIdx();
            db.atom2 = bond->getEndAtomIdx();
            switch (bond->getBondType()) {
                case Bond::SINGLE:   db.order = 1; break;
                case Bond::DOUBLE:   db.order = 2; break;
                case Bond::TRIPLE:   db.order = 3; break;
                case Bond::AROMATIC: db.order = 4; break;
                default:             db.order = 1; break;
            }
        }

        return res;
    } catch (...) {
        druse_free_2d_result(res);
        return nullptr;
    }
}

Druse2DResult* druse_compute_2d_coords(const char *smiles) {
    if (!smiles || !smiles[0]) return nullptr;

    // Fast path: cchem pure-C11 / ARM NEON 2D layout + exact blossom Kekulization
    DruseCchem2DCoords raw{};
    if (druse_cchem_compute_2d_coords_raw(smiles, &raw) && raw.atomCount > 0) {
        auto *res = new Druse2DResult();
        res->atomCount = raw.atomCount;
        res->bondCount = raw.bondCount;
        res->coords = new float[(size_t)raw.atomCount * 2];
        res->atomicNums = new int32_t[(size_t)raw.atomCount];
        res->isAromatic = new bool[(size_t)raw.atomCount];
        res->bonds = (raw.bondCount > 0) ? new DruseBond[(size_t)raw.bondCount] : nullptr;

        std::memcpy(res->coords, raw.coords, (size_t)raw.atomCount * 2 * sizeof(float));
        std::memcpy(res->atomicNums, raw.atomicNums, (size_t)raw.atomCount * sizeof(int32_t));
        std::memcpy(res->isAromatic, raw.isAromatic, (size_t)raw.atomCount * sizeof(bool));
        if (raw.bondCount > 0) {
            std::memcpy(res->bonds, raw.bonds, (size_t)raw.bondCount * sizeof(DruseBond));
        }
        druse_cchem_2d_coords_free(&raw);
        return res;
    }
    druse_cchem_2d_coords_free(&raw);

    // Fallback: RDKit CoordGen for exotic / organometallic / non-standard SMILES
    return compute_2d_coords_rdkit(smiles);
}

void druse_free_2d_result(Druse2DResult *result) {
    if (!result) return;
    delete[] result->coords;
    delete[] result->atomicNums;
    delete[] result->isAromatic;
    delete[] result->bonds;
    delete result;
}

// ============================================================================
// SVG Depiction (cchem pure-C primary, RDKit MolDraw2DSVG fallback)
// ============================================================================

char* druse_mol_to_svg_cchem(const char *smiles, int32_t width, int32_t height) {
    char *raw = druse_cchem_mol_to_svg_raw(smiles, width, height);
    if (!raw) return nullptr;
    size_t len = std::strlen(raw);
    char *result = new char[len + 1];
    std::memcpy(result, raw, len + 1);
    std::free(raw);
    return result;
}

char* druse_mol_to_svg_rdkit(const char *smiles, int32_t width, int32_t height) {
    if (!smiles || !smiles[0]) return nullptr;
    if (width <= 0 || height <= 0 || width > 4096 || height > 4096) return nullptr;

    // Reject pathological inputs early. Lead-optimization analogs are produced
    // by string substitution, which can yield very long or strange SMILES that
    // make RDKit's drawer crash (not throw — a hardware fault we can't catch).
    size_t smiLen = std::strlen(smiles);
    if (smiLen == 0 || smiLen > 1024) return nullptr;
    for (size_t i = 0; i < smiLen; ++i) {
        unsigned char ch = static_cast<unsigned char>(smiles[i]);
        if (ch < 0x20 || ch >= 0x7F) return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_rdkit_2d_mutex);

    std::unique_ptr<RWMol> mol;
    try {
        SmilesParserParams params;
        params.sanitize = true;
        params.removeHs = true;
        mol.reset(SmilesToMol(std::string(smiles), params));
    } catch (...) {
        return nullptr;
    }
    if (!mol || mol->getNumAtoms() == 0) return nullptr;

    // Re-sanitize defensively — string-substituted SMILES sometimes parse but
    // leave atoms in inconsistent states that crash prepareMolForDrawing.
    try {
        unsigned int failedOp = 0;
        MolOps::sanitizeMol(*mol, failedOp,
            MolOps::SANITIZE_ALL ^ MolOps::SANITIZE_PROPERTIES);
    } catch (...) {
        return nullptr;
    }

    try {
        RDDepict::compute2DCoords(*mol);
    } catch (...) {
        return nullptr;
    }
    if (mol->getNumConformers() == 0) return nullptr;

    try {
        MolDraw2DUtils::prepareMolForDrawing(*mol);
    } catch (...) {
        return nullptr;
    }

    try {
        MolDraw2DSVG drawer(width, height);
        drawer.drawOptions().backgroundColour = DrawColour(1.0, 1.0, 1.0, 1.0);
        drawer.drawOptions().bondLineWidth = 2.0;
        drawer.drawOptions().multipleBondOffset = 0.15;
        drawer.drawOptions().minFontSize = 14;
        drawer.drawOptions().annotationFontScale = 0.75;

        drawer.drawMolecule(*mol);
        drawer.finishDrawing();

        std::string svg = drawer.getDrawingText();
        if (svg.empty()) return nullptr;
        char *result = new char[svg.size() + 1];
        std::memcpy(result, svg.c_str(), svg.size() + 1);
        return result;
    } catch (...) {
        return nullptr;
    }
}

char* druse_mol_to_svg(const char *smiles, int32_t width, int32_t height) {
    if (char *fast = druse_mol_to_svg_cchem(smiles, width, height)) {
        return fast;
    }
    return druse_mol_to_svg_rdkit(smiles, width, height);
}

// druse_free_string already defined in druse_core_io.cpp
