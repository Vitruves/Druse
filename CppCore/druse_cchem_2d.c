// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// Pure-C11 2D coordinate generation and SVG depiction powered by vendored cchem
// (ARM NEON layout + Edmonds blossom Kekulization + tetrahedral stereo wedges/dashes).
// Zero Cairo / libjpeg / RDKit runtime state — 100% thread-safe and parallelizable.

#include "druse_core.h"

#include "cchem/cchem.h"
#include "cchem/canonicalizer/bond.h"
#include "cchem/canonicalizer/element.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/parser.h"
#include "cchem/canonicalizer/ring_finder.h"
#include "cchem/canonicalizer/sanitize.h"
#include "cchem/canonicalizer/stereo.h"
#include "cchem/depictor/colors.h"
#include "cchem/depictor/coords2d.h"
#include "cchem/depictor/layout2d.h"
#include "cchem/depictor/types.h"
#include "third_party/cchem/src/canonicalizer/aromaticity.h"

#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Internal bridge struct shared with druse_2d.cpp
typedef struct {
    int32_t atomCount;
    float *coords;       // flat [x0, y0, ...], +Y up (RDKit convention)
    int32_t *atomicNums;
    bool *isAromatic;
    int32_t bondCount;
    DruseBond *bonds;    // Kekulized bond orders (1, 2, 3)
} DruseCchem2DCoords;

// ============================================================================
// MARK: - Exact Polynomial-Time Kekulization (Blossom Matching)
// ============================================================================

// Localize aromatic bonds into alternating single/double bonds while preserving
// atom->aromatic, bond->aromatic, and ring->aromatic flags.
// Returns true if Kekulization succeeded (or no aromatic bonds were present).
static bool kekulize_molecule_exact(molecule_t *mol, bool allow_greedy_fallback) {
    if (!mol || mol->num_atoms == 0 || mol->num_bonds == 0) return true;

    bool has_arom_bond = false;
    bool has_pi_info = false;
    for (int b = 0; b < mol->num_bonds; b++) {
        bond_type_t t = mol->bonds[b].type;
        if (t == BOND_AROMATIC || t == BOND_RING_AROMATIC) {
            has_arom_bond = true;
            break;
        }
    }
    if (!has_arom_bond) return true;

    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].pi_electrons != 0) {
            has_pi_info = true;
            break;
        }
    }
    if (!has_pi_info) {
        if (!mol->rings_computed) {
            molecule_find_rings(mol);
        }
        molecule_perceive_aromaticity(mol);
    }

    int *mates = (int *)malloc((size_t)mol->num_atoms * sizeof(int));
    if (!mates) return false;
    for (int i = 0; i < mol->num_atoms; i++) mates[i] = -1;

    cchem_status_t status = aromatic_matching(mol, NULL, mates);
    if (status == CCHEM_OK) {
        for (int b = 0; b < mol->num_bonds; b++) {
            bond_t *bond = &mol->bonds[b];
            if (bond->type != BOND_AROMATIC && bond->type != BOND_RING_AROMATIC) continue;
            bool is_dbl = (mates[bond->atom1] == bond->atom2);
            bond->type = is_dbl ? BOND_DOUBLE : BOND_SINGLE;
        }
        free(mates);
        return true;
    }

    free(mates);
    if (!allow_greedy_fallback) return false;

    bool *used = (bool *)calloc((size_t)mol->num_atoms, sizeof(bool));
    if (!used) return false;
    for (int b = 0; b < mol->num_bonds; b++) {
        if (mol->bonds[b].type == BOND_DOUBLE || mol->bonds[b].type == BOND_TRIPLE) {
            used[mol->bonds[b].atom1] = true;
            used[mol->bonds[b].atom2] = true;
        }
    }
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].pi_electrons != 1) {
            used[i] = true;
        }
    }
    for (int b = 0; b < mol->num_bonds; b++) {
        bond_t *bond = &mol->bonds[b];
        if (bond->type != BOND_AROMATIC && bond->type != BOND_RING_AROMATIC) continue;
        if (!used[bond->atom1] && !used[bond->atom2]) {
            bond->type = BOND_DOUBLE;
            used[bond->atom1] = true;
            used[bond->atom2] = true;
        } else {
            bond->type = BOND_SINGLE;
        }
    }
    free(used);
    return true;
}

// ============================================================================
// MARK: - Tetrahedral Stereochemistry (2D Wedge / Dash)
// ============================================================================

static bool is_tetrahedral_chirality(chirality_t c) {
    return c == CHIRALITY_CW || c == CHIRALITY_CCW ||
           c == CHIRALITY_TH1 || c == CHIRALITY_TH2;
}

static double eval_tetrahedral_volume(const mol_coords_t *coords, int center,
                                      const int input[4],
                                      int stereo_nb1, double z1,
                                      int stereo_nb2, double z2) {
    double vx[4], vy[4], vz[4];
    double cx = coords->coords_2d[center].x;
    double cy = coords->coords_2d[center].y;

    for (int k = 0; k < 4; k++) {
        int nb = input[k];
        if (nb < 0) {
            vx[k] = 0.0;
            vy[k] = 0.0;
            vz[k] = 0.0;
        } else {
            double dx = coords->coords_2d[nb].x - cx;
            double dy = -(coords->coords_2d[nb].y - cy); // +Y down in SVG screen frame
            double len = hypot(dx, dy);
            if (len > 1e-9) {
                dx /= len;
                dy /= len;
            }
            vx[k] = dx;
            vy[k] = dy;
            if (nb == stereo_nb1) {
                vz[k] = z1;
            } else if (nb == stereo_nb2) {
                vz[k] = z2;
            } else {
                vz[k] = 0.0;
            }
        }
    }

    double ux = vx[2] - vx[1], uy = vy[2] - vy[1], uz = vz[2] - vz[1];
    double wx = vx[3] - vx[1], wy = vy[3] - vy[1], wz = vz[3] - vz[1];
    double tx = vx[0] - vx[1], ty = vy[0] - vy[1], tz = vz[0] - vz[1];

    double crx = uy * wz - uz * wy;
    double cry = uz * wx - ux * wz;
    double crz = ux * wy - uy * wx;

    return crx * tx + cry * ty + crz * tz;
}

static void add_chiral_bridgehead_hydrogens(molecule_t *mol) {
    if (!mol) return;
    bool saved_rings_computed = mol->rings_computed;
    int orig_n = mol->num_atoms;

    for (int i = 0; i < orig_n; i++) {
        const atom_t *a = &mol->atoms[i];
        if (!is_tetrahedral_chirality(a->chirality)) continue;
        if (a->implicit_h_count != 1 || a->num_neighbors != 3) continue;
        if (a->num_stereo_neighbors != 3) continue;

        bool all_in_ring = true;
        for (int j = 0; j < 3; j++) {
            int bidx = a->neighbor_bonds[j];
            if (bidx < 0 || !mol->bonds[bidx].in_ring) {
                all_in_ring = false;
                break;
            }
        }
        if (!all_in_ring) continue;

        int hpos = a->stereo_has_previous ? 1 : 0;
        int h_idx = molecule_add_atom(mol, ELEM_H);
        if (h_idx < 0) break;
        if (molecule_add_bond(mol, i, h_idx, BOND_SINGLE) < 0) break;

        atom_t *center = &mol->atoms[i];
        center->implicit_h_count = 0;
        if (center->h_count > 0) center->h_count = 0;

        for (int k = center->num_stereo_neighbors; k > hpos; k--) {
            center->stereo_neighbors[k] = center->stereo_neighbors[k - 1];
        }
        center->stereo_neighbors[hpos] = h_idx;
        center->num_stereo_neighbors++;

        mol->atoms[h_idx].implicit_h_count = 0;
        mol->atoms[h_idx].h_count = 0;
    }

    mol->rings_computed = saved_rings_computed;
}

static void assign_stereo_bonds_2d(molecule_t *mol, const mol_coords_t *coords) {
    if (!mol || !coords || !coords->has_2d) return;

    for (int b = 0; b < mol->num_bonds; b++) {
        mol->bonds[b].stereo_type = BOND_NONE;
        mol->bonds[b].stereo_atom = -1;
    }

    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t *atom = &mol->atoms[i];
        if (!is_tetrahedral_chirality(atom->chirality)) continue;
        if (atom->num_neighbors < 3 || atom->num_neighbors > 4) continue;
        if (atom->implicit_h_count > 1) continue;
        if (atom->num_neighbors + atom->implicit_h_count != 4) continue;

        int input[4];
        if (atom->num_stereo_neighbors + atom->implicit_h_count == 4) {
            int hpos = atom->stereo_has_previous ? 1 : 0;
            for (int j = 0, k = 0; j < 4; j++) {
                input[j] = (atom->implicit_h_count == 1 && j == hpos)
                               ? -1
                               : atom->stereo_neighbors[k++];
            }
        } else {
            int k = 0;
            if (atom->implicit_h_count == 1) input[k++] = -1;
            for (int j = 0; j < atom->num_neighbors && k < 4; j++) {
                input[k++] = atom->neighbors[j];
            }
            if (k != 4) continue;
        }

        double want_sign = (atom->chirality == CHIRALITY_CW ||
                            atom->chirality == CHIRALITY_TH1) ? 1.0 : -1.0;

        int best_bond = -1;
        double best_score = -1e18;
        double best_vol_pos = 0.0;

        for (int j = 0; j < atom->num_neighbors; j++) {
            int nb = atom->neighbors[j];
            int bond_idx = atom->neighbor_bonds[j];
            if (bond_idx < 0) continue;

            const bond_t *bond = &mol->bonds[bond_idx];
            if (bond->stereo_type != BOND_NONE) continue;
            if (bond->type == BOND_DOUBLE || bond->type == BOND_TRIPLE) continue;

            double vol_pos = eval_tetrahedral_volume(coords, i, input, nb, 1.0, -2, 0.0);
            double abs_vol = fabs(vol_pos);

            double score = (abs_vol < 0.05) ? -1000.0 : (fmin(abs_vol, 1.5) * 40.0);
            if (!bond->in_ring) score += 200.0;

            const atom_t *nb_atom = &mol->atoms[nb];
            if (nb_atom->element == ELEM_H) score += 80.0;
            else if (nb_atom->num_neighbors == 1) score += 40.0;
            if (!is_tetrahedral_chirality(nb_atom->chirality)) score += 30.0;

            if (score > best_score) {
                best_score = score;
                best_bond = bond_idx;
                best_vol_pos = vol_pos;
            }
        }

        if (best_bond >= 0 && fabs(best_vol_pos) >= 1e-6) {
            bool use_wedge = (best_vol_pos * want_sign > 0.0);
            mol->bonds[best_bond].stereo_type = use_wedge ? BOND_UP : BOND_DOWN;
            mol->bonds[best_bond].stereo_atom = i;
            continue;
        }

        if (atom->num_neighbors == 4) {
            int pair_b1 = -1, pair_b2 = -1;
            double pair_best_vol = 0.0;
            for (int a = 0; a < atom->num_neighbors; a++) {
                int b1 = atom->neighbor_bonds[a];
                if (b1 < 0 || mol->bonds[b1].stereo_type != BOND_NONE ||
                    mol->bonds[b1].type != BOND_SINGLE) continue;
                for (int b = a + 1; b < atom->num_neighbors; b++) {
                    int b2 = atom->neighbor_bonds[b];
                    if (b2 < 0 || mol->bonds[b2].stereo_type != BOND_NONE ||
                        mol->bonds[b2].type != BOND_SINGLE) continue;
                    double v = eval_tetrahedral_volume(coords, i, input,
                                                       atom->neighbors[a], 1.0,
                                                       atom->neighbors[b], -1.0);
                    if (fabs(v) > fabs(pair_best_vol)) {
                        pair_best_vol = v;
                        pair_b1 = b1;
                        pair_b2 = b2;
                    }
                }
            }
            if (pair_b1 >= 0 && pair_b2 >= 0 && fabs(pair_best_vol) > 1e-6) {
                bool first_wedge = (pair_best_vol * want_sign > 0.0);
                mol->bonds[pair_b1].stereo_type = first_wedge ? BOND_UP : BOND_DOWN;
                mol->bonds[pair_b1].stereo_atom = i;
                mol->bonds[pair_b2].stereo_type = first_wedge ? BOND_DOWN : BOND_UP;
                mol->bonds[pair_b2].stereo_atom = i;
            }
        }
    }
}

// ============================================================================
// MARK: - 2D Coordinate Generation (Heavy Atoms, Input SMILES Order)
// ============================================================================

static bool coords_are_valid(const mol_coords_t *coords, const molecule_t *mol) {
    if (!coords || !coords->has_2d || coords->num_atoms != mol->num_atoms) return false;
    for (int i = 0; i < coords->num_atoms; i++) {
        if (!isfinite(coords->coords_2d[i].x) || !isfinite(coords->coords_2d[i].y)) {
            return false;
        }
    }
    if (mol->num_atoms >= 2 && mol->num_bonds > 0) {
        double max_span = 0.0;
        double x0 = coords->coords_2d[0].x, y0 = coords->coords_2d[0].y;
        for (int i = 1; i < coords->num_atoms; i++) {
            double d = hypot(coords->coords_2d[i].x - x0, coords->coords_2d[i].y - y0);
            if (d > max_span) max_span = d;
        }
        if (max_span < 1e-4) return false;
    }
    return true;
}

bool druse_cchem_compute_2d_coords_raw(const char *smiles, DruseCchem2DCoords *out) {
    if (!smiles || !smiles[0] || !out) return false;
    memset(out, 0, sizeof(*out));

    size_t smi_len = strlen(smiles);
    if (smi_len == 0 || smi_len > 2048) return false;

    char err[256] = {0};
    molecule_t *mol = smiles_to_molecule(smiles, err, sizeof(err));
    if (!mol || mol->num_atoms <= 0) {
        molecule_free(mol);
        return false;
    }

    // Strip explicit hydrogens bonded to heavy atoms (matching RDKit removeAllHs)
    // while preserving the exact left-to-right input SMILES heavy-atom order.
    bool has_explicit_h = false;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) {
            has_explicit_h = true;
            break;
        }
    }
    if (has_explicit_h) {
        sanitize_options_t sopt = SANITIZE_OPTIONS_DEFAULT;
        sopt.remove_all_h = true;
        if (molecule_remove_explicit_h(mol, &sopt) != CCHEM_OK || mol->num_atoms <= 0) {
            molecule_free(mol);
            return false;
        }
        // Reject if any explicit H still remained attached to a heavy atom (rare edge case -> RDKit fallback)
        bool has_heavy = false;
        for (int i = 0; i < mol->num_atoms; i++) {
            if (mol->atoms[i].element != ELEM_H) { has_heavy = true; break; }
        }
        if (has_heavy) {
            for (int i = 0; i < mol->num_atoms; i++) {
                if (mol->atoms[i].element == ELEM_H) {
                    molecule_free(mol);
                    return false;
                }
            }
        }
    }

    // Reject unknown/wildcard elements (e.g. '*') so RDKit handles query-like inputs cleanly
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_UNKNOWN) {
            molecule_free(mol);
            return false;
        }
    }

    if (!mol->rings_computed) {
        molecule_find_rings(mol);
        molecule_perceive_aromaticity(mol);
    }

    coords2d_options_t c2d_opts = COORDS2D_OPTIONS_DEFAULT;
    c2d_opts.bond_length = 1.5;
    mol_coords_t *coords = coords2d_generate(mol, &c2d_opts);
    if (!coords_are_valid(coords, mol)) {
        mol_coords_free(coords);
        molecule_free(mol);
        return false;
    }

    // Require exact Kekulization so InteractionDiagramRenderer's bondOrderSum &
    // implicit H / charge calculations never get mismatched aromatic orders.
    if (!kekulize_molecule_exact(mol, false)) {
        mol_coords_free(coords);
        molecule_free(mol);
        return false;
    }

    int natoms = mol->num_atoms;
    int nbonds = mol->num_bonds;

    out->atomCount = natoms;
    out->bondCount = nbonds;
    out->coords = (float *)malloc((size_t)natoms * 2 * sizeof(float));
    out->atomicNums = (int32_t *)malloc((size_t)natoms * sizeof(int32_t));
    out->isAromatic = (bool *)malloc((size_t)natoms * sizeof(bool));
    out->bonds = (nbonds > 0) ? (DruseBond *)malloc((size_t)nbonds * sizeof(DruseBond)) : NULL;

    if (!out->coords || !out->atomicNums || !out->isAromatic || (nbonds > 0 && !out->bonds)) {
        mol_coords_free(coords);
        molecule_free(mol);
        free(out->coords);
        free(out->atomicNums);
        free(out->isAromatic);
        free(out->bonds);
        memset(out, 0, sizeof(*out));
        return false;
    }

    for (int i = 0; i < natoms; i++) {
        out->coords[i * 2]     = (float)coords->coords_2d[i].x;
        // Negate Y to match RDKit's +Y up convention (Swift consumers invert Y for screen space).
        out->coords[i * 2 + 1] = (float)(-coords->coords_2d[i].y);
        out->atomicNums[i] = (int32_t)mol->atoms[i].element;
        out->isAromatic[i] = mol->atoms[i].aromatic;
    }

    for (int b = 0; b < nbonds; b++) {
        const bond_t *bond = &mol->bonds[b];
        out->bonds[b].atom1 = bond->atom1;
        out->bonds[b].atom2 = bond->atom2;
        bond_type_t bt = bond_base_type(bond->type);
        switch (bt) {
            case BOND_DOUBLE:   out->bonds[b].order = 2; break;
            case BOND_TRIPLE:   out->bonds[b].order = 3; break;
            case BOND_AROMATIC: out->bonds[b].order = 4; break;
            default:            out->bonds[b].order = 1; break;
        }
    }

    mol_coords_free(coords);
    molecule_free(mol);
    return true;
}

void druse_cchem_2d_coords_free(DruseCchem2DCoords *res) {
    if (!res) return;
    free(res->coords);
    free(res->atomicNums);
    free(res->isAromatic);
    free(res->bonds);
    memset(res, 0, sizeof(*res));
}

// ============================================================================
// MARK: - Pure-C SVG Depiction (Zero External Rendering Dependencies)
// ============================================================================

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    bool oom;
} svg_buf_t;

static void svg_buf_init(svg_buf_t *b, size_t initial_cap) {
    b->data = (char *)malloc(initial_cap);
    b->len = 0;
    b->cap = b->data ? initial_cap : 0;
    b->oom = (b->data == NULL);
    if (b->data) b->data[0] = '\0';
}

static void svg_buf_appendf(svg_buf_t *b, const char *fmt, ...) {
    if (b->oom) return;
    va_list ap;
    va_start(ap, fmt);
    int needed = vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap);
    va_end(ap);
    if (needed < 0) { b->oom = true; return; }
    if ((size_t)needed >= b->cap - b->len) {
        size_t new_cap = b->cap * 2;
        if (new_cap < b->len + (size_t)needed + 64) {
            new_cap = b->len + (size_t)needed + 256;
        }
        char *next = (char *)realloc(b->data, new_cap);
        if (!next) { b->oom = true; return; }
        b->data = next;
        b->cap = new_cap;
        va_start(ap, fmt);
        vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap);
        va_end(ap);
    }
    b->len += (size_t)needed;
}

static inline rgb_color_t svg_element_color(element_t elem) {
    if (elem == ELEM_C || elem == ELEM_H) {
        return (rgb_color_t){0, 0, 0};
    }
    // Slightly richer green for Fluorine so it stays legible on white & dark paper
    if (elem == ELEM_F) {
        return (rgb_color_t){46, 158, 52};
    }
    return atom_get_color(elem);
}

static inline bool rgb_eq(rgb_color_t a, rgb_color_t b) {
    return a.r == b.r && a.g == b.g && a.b == b.b;
}

static inline void format_hex(rgb_color_t c, char out[8]) {
    snprintf(out, 8, "#%02x%02x%02x", c.r, c.g, c.b);
}

static bool is_allene_center(const molecule_t *mol, int atom_idx) {
    const atom_t *atom = &mol->atoms[atom_idx];
    if (atom->element != ELEM_C || atom->num_neighbors != 2 || atom->ring_count > 0) {
        return false;
    }
    int dbl = 0;
    for (int j = 0; j < 2; j++) {
        int bidx = atom->neighbor_bonds[j];
        if (bidx >= 0 && bond_base_type(mol->bonds[bidx].type) == BOND_DOUBLE) dbl++;
    }
    return dbl == 2;
}

static bool should_show_svg_label(const molecule_t *mol, int atom_idx) {
    const atom_t *atom = &mol->atoms[atom_idx];
    if (atom->element != ELEM_C) return true;
    if (atom->charge != 0) return true;
    if (atom->isotope != 0) return true;
    if (atom->num_neighbors == 0) return true;
    if (is_allene_center(mol, atom_idx)) return true;
    return false;
}

static point2d_t avg_heavy_bond_dir(const molecule_t *mol, int atom_idx, const mol_coords_t *coords) {
    const atom_t *atom = &mol->atoms[atom_idx];
    point2d_t dir = {0.0, 0.0};
    int count = 0;
    for (int j = 0; j < atom->num_neighbors; j++) {
        int nb = atom->neighbors[j];
        if (mol->atoms[nb].element != ELEM_H) {
            dir.x += coords->coords_2d[nb].x - coords->coords_2d[atom_idx].x;
            dir.y += coords->coords_2d[nb].y - coords->coords_2d[atom_idx].y;
            count++;
        }
    }
    if (count > 0) {
        dir.x /= count;
        dir.y /= count;
    }
    return dir;
}

static int pick_double_bond_ring(const molecule_t *mol, const bond_t *bond) {
    int best = bond->ring_ids[0];
    for (int k = 1; k < bond->num_rings; k++) {
        int r = bond->ring_ids[k];
        if (r < 0 || r >= mol->num_rings) continue;
        bool best_ar = mol->rings[best].aromatic;
        bool cur_ar  = mol->rings[r].aromatic;
        if (cur_ar && !best_ar) {
            best = r;
        } else if (cur_ar == best_ar && mol->rings[r].size < mol->rings[best].size) {
            best = r;
        }
    }
    return best;
}

static void shorten_bond_for_labels(point2d_t p1, point2d_t p2,
                                    bool gap1, bool gap2,
                                    double font_size,
                                    point2d_t *out1, point2d_t *out2) {
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double len = hypot(dx, dy);
    if (len < 1e-3) {
        *out1 = p1;
        *out2 = p2;
        return;
    }
    double ux = dx / len;
    double uy = dy / len;
    double gap = font_size * 0.72;
    double t1 = gap1 ? (gap / len) : 0.0;
    double t2 = gap2 ? (gap / len) : 0.0;
    if (t1 + t2 >= 0.78) {
        double sum = t1 + t2;
        t1 = t1 / sum * 0.39;
        t2 = t2 / sum * 0.39;
    }
    out1->x = p1.x + ux * (len * t1);
    out1->y = p1.y + uy * (len * t1);
    out2->x = p2.x - ux * (len * t2);
    out2->y = p2.y - uy * (len * t2);
}

static void svg_emit_line(svg_buf_t *svg, point2d_t p1, point2d_t p2,
                          rgb_color_t c1, rgb_color_t c2, double width) {
    char hex1[8], hex2[8];
    format_hex(c1, hex1);
    if (rgb_eq(c1, c2)) {
        svg_buf_appendf(svg,
            "<line x1=\"%.2f\" y1=\"%.2f\" x2=\"%.2f\" y2=\"%.2f\" stroke=\"%s\" stroke-width=\"%.2f\" stroke-linecap=\"round\"/>\n",
            p1.x, p1.y, p2.x, p2.y, hex1, width);
    } else {
        format_hex(c2, hex2);
        double mx = 0.5 * (p1.x + p2.x);
        double my = 0.5 * (p1.y + p2.y);
        svg_buf_appendf(svg,
            "<line x1=\"%.2f\" y1=\"%.2f\" x2=\"%.2f\" y2=\"%.2f\" stroke=\"%s\" stroke-width=\"%.2f\" stroke-linecap=\"round\"/>\n"
            "<line x1=\"%.2f\" y1=\"%.2f\" x2=\"%.2f\" y2=\"%.2f\" stroke=\"%s\" stroke-width=\"%.2f\" stroke-linecap=\"round\"/>\n",
            p1.x, p1.y, mx, my, hex1, width,
            mx, my, p2.x, p2.y, hex2, width);
    }
}

static void svg_emit_wedge(svg_buf_t *svg, point2d_t p1, point2d_t p2,
                           rgb_color_t c1, rgb_color_t c2,
                           double width, double avg_bond_len) {
    point2d_t dir = point2d_sub(p2, p1);
    double len = point2d_length(dir);
    if (len < 0.01) return;

    point2d_t perp = {-dir.y / len, dir.x / len};
    double wedge_w = fmin(width * 4.2, avg_bond_len * 0.22);
    if (wedge_w < width * 2.0) wedge_w = width * 2.0;

    point2d_t off = point2d_scale(perp, wedge_w * 0.5);
    point2d_t p2a = point2d_add(p2, off);
    point2d_t p2b = point2d_sub(p2, off);

    char hex1[8], hex2[8];
    format_hex(c1, hex1);
    if (rgb_eq(c1, c2)) {
        svg_buf_appendf(svg,
            "<polygon points=\"%.2f,%.2f %.2f,%.2f %.2f,%.2f\" fill=\"%s\"/>\n",
            p1.x, p1.y, p2a.x, p2a.y, p2b.x, p2b.y, hex1);
    } else {
        format_hex(c2, hex2);
        point2d_t mid = {0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y)};
        point2d_t hoff = point2d_scale(off, 0.5);
        point2d_t ma = point2d_add(mid, hoff);
        point2d_t mb = point2d_sub(mid, hoff);
        svg_buf_appendf(svg,
            "<polygon points=\"%.2f,%.2f %.2f,%.2f %.2f,%.2f\" fill=\"%s\"/>\n"
            "<polygon points=\"%.2f,%.2f %.2f,%.2f %.2f,%.2f %.2f,%.2f\" fill=\"%s\"/>\n",
            p1.x, p1.y, ma.x, ma.y, mb.x, mb.y, hex1,
            ma.x, ma.y, p2a.x, p2a.y, p2b.x, p2b.y, mb.x, mb.y, hex2);
    }
}

static void svg_emit_dash(svg_buf_t *svg, point2d_t p1, point2d_t p2,
                          rgb_color_t c1, rgb_color_t c2,
                          double width, double avg_bond_len) {
    point2d_t dir = point2d_sub(p2, p1);
    double len = point2d_length(dir);
    if (len < 0.01) return;

    dir = point2d_scale(dir, 1.0 / len);
    point2d_t perp = point2d_perp(dir);
    double max_hw = fmin(width * 3.8, avg_bond_len * 0.21);
    if (max_hw < width * 1.8) max_hw = width * 1.8;

    int num_hashes = (len < 18.0) ? 5 : 7;
    int split_idx = num_hashes / 2;
    double stroke_w = fmax(0.8, width * 0.78);

    char hex1[8], hex2[8];
    format_hex(c1, hex1);
    format_hex(c2, hex2);

    for (int i = 1; i <= num_hashes; i++) {
        double t = (double)i / (double)num_hashes;
        point2d_t c = point2d_add(p1, point2d_scale(dir, t * len));
        double hw = width * 0.55 + (max_hw - width * 0.55) * t;
        point2d_t off = point2d_scale(perp, hw * 0.5);
        const char *hex = (rgb_eq(c1, c2) || i <= split_idx) ? hex1 : hex2;
        svg_buf_appendf(svg,
            "<line x1=\"%.2f\" y1=\"%.2f\" x2=\"%.2f\" y2=\"%.2f\" stroke=\"%s\" stroke-width=\"%.2f\" stroke-linecap=\"butt\"/>\n",
            c.x + off.x, c.y + off.y, c.x - off.x, c.y - off.y, hex, stroke_w);
    }
}

static double estimate_text_width(const char *s, double font_size) {
    double w = 0.0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p >= 'A' && *p <= 'Z') {
            if (*p == 'I') w += 0.30;
            else if (*p == 'M' || *p == 'W') w += 0.84;
            else w += 0.68;
        } else if (*p >= 'a' && *p <= 'z') {
            if (*p == 'l' || *p == 'i') w += 0.26;
            else w += 0.52;
        } else if (*p >= '0' && *p <= '9') {
            w += 0.52;
        } else if (*p == '+' || *p == '-') {
            w += 0.56;
        } else if (*p == 0xE2 && p[1] == 0x88 && p[2] == 0x92) { // UTF-8 minus U+2212
            w += 0.56;
            p += 2;
        } else {
            w += 0.54;
        }
    }
    return w * font_size;
}

static void svg_emit_atom_label(svg_buf_t *svg, const molecule_t *mol, int idx,
                                const mol_coords_t *coords, double font_size) {
    const atom_t *atom = &mol->atoms[idx];
    if (!should_show_svg_label(mol, idx)) return;

    point2d_t pos = coords->coords_2d[idx];
    const char *sym = element_to_symbol(atom->element);
    if (!sym || !sym[0]) sym = "?";

    char iso[12] = "";
    if (atom->isotope > 0) snprintf(iso, sizeof(iso), "%d", atom->isotope);

    char charge[16] = "";
    if (atom->charge == 1) snprintf(charge, sizeof(charge), "+");
    else if (atom->charge == -1) snprintf(charge, sizeof(charge), "\xE2\x88\x92");
    else if (atom->charge > 1) snprintf(charge, sizeof(charge), "%d+", atom->charge);
    else if (atom->charge < -1) snprintf(charge, sizeof(charge), "%d\xE2\x88\x92", -atom->charge);

    bool is_hetero = (atom->element != ELEM_C && atom->element != ELEM_H);
    bool show_h = (atom->implicit_h_count > 0) && (
        is_hetero || atom->charge != 0 || atom->isotope != 0 || atom->num_neighbors == 0
    );
    int h_count = show_h ? atom->implicit_h_count : 0;

    bool h_on_left = false;
    if (h_count > 0 && atom->num_neighbors > 0 && iso[0] == '\0') {
        point2d_t dir = avg_heavy_bond_dir(mol, idx, coords);
        h_on_left = (dir.x > 0.1);
    }

    char hex[8];
    format_hex(svg_element_color(atom->element), hex);

    double sub_size = font_size * 0.68;
    double sup_size = font_size * 0.68;
    double baseline_y = pos.y + font_size * 0.35;
    double sub_y = baseline_y + font_size * 0.24;
    double sup_y = baseline_y - font_size * 0.44;

    double sym_w = estimate_text_width(sym, font_size);
    double h_w = estimate_text_width("H", font_size);
    char h_num[8] = "";
    double hnum_w = 0.0;
    if (h_count > 1) {
        snprintf(h_num, sizeof(h_num), "%d", h_count);
        hnum_w = estimate_text_width(h_num, sub_size);
    }

    // Main element symbol centered directly on atom vertex
    svg_buf_appendf(svg,
        "<text x=\"%.2f\" y=\"%.2f\" fill=\"%s\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"%.2f\" font-weight=\"600\" text-anchor=\"middle\">%s</text>\n",
        pos.x, baseline_y, hex, font_size, sym);

    double left_edge = pos.x - sym_w * 0.5;
    double right_edge = pos.x + sym_w * 0.5;

    // Isotope superscript on left
    if (iso[0]) {
        double ix = left_edge - font_size * 0.06;
        svg_buf_appendf(svg,
            "<text x=\"%.2f\" y=\"%.2f\" fill=\"%s\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"%.2f\" font-weight=\"600\" text-anchor=\"end\">%s</text>\n",
            ix, sup_y, hex, sup_size, iso);
        left_edge = ix - estimate_text_width(iso, sup_size);
    }

    // Implicit hydrogens (left or right of main symbol)
    if (h_count > 0) {
        if (h_on_left) {
            double h_block = h_w + hnum_w;
            double hx = left_edge - h_block - font_size * 0.01;
            svg_buf_appendf(svg,
                "<text x=\"%.2f\" y=\"%.2f\" fill=\"%s\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"%.2f\" font-weight=\"600\" text-anchor=\"start\">H</text>\n",
                hx, baseline_y, hex, font_size);
            if (h_count > 1) {
                svg_buf_appendf(svg,
                    "<text x=\"%.2f\" y=\"%.2f\" fill=\"%s\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"%.2f\" font-weight=\"600\" text-anchor=\"start\">%s</text>\n",
                    hx + h_w, sub_y, hex, sub_size, h_num);
            }
        } else {
            double hx = right_edge + font_size * 0.01;
            svg_buf_appendf(svg,
                "<text x=\"%.2f\" y=\"%.2f\" fill=\"%s\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"%.2f\" font-weight=\"600\" text-anchor=\"start\">H</text>\n",
                hx, baseline_y, hex, font_size);
            right_edge = hx + h_w;
            if (h_count > 1) {
                svg_buf_appendf(svg,
                    "<text x=\"%.2f\" y=\"%.2f\" fill=\"%s\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"%.2f\" font-weight=\"600\" text-anchor=\"start\">%s</text>\n",
                    right_edge, sub_y, hex, sub_size, h_num);
                right_edge += hnum_w;
            }
        }
    }

    // Formal charge superscript on right
    if (charge[0]) {
        svg_buf_appendf(svg,
            "<text x=\"%.2f\" y=\"%.2f\" fill=\"%s\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"%.2f\" font-weight=\"600\" text-anchor=\"start\">%s</text>\n",
            right_edge + font_size * 0.05, sup_y, hex, sup_size, charge);
    }
}

char *druse_cchem_mol_to_svg_raw(const char *smiles, int32_t width, int32_t height) {
    if (!smiles || !smiles[0]) return NULL;
    if (width <= 0 || height <= 0 || width > 4096 || height > 4096) return NULL;

    size_t smi_len = strlen(smiles);
    if (smi_len == 0 || smi_len > 1024) return NULL;
    for (size_t i = 0; i < smi_len; i++) {
        unsigned char ch = (unsigned char)smiles[i];
        if (ch < 0x20 || ch >= 0x7F) return NULL;
    }

    char err[256] = {0};
    molecule_t *mol = smiles_to_molecule(smiles, err, sizeof(err));
    if (!mol || mol->num_atoms <= 0) {
        molecule_free(mol);
        return NULL;
    }

    // Strip redundant non-chiral explicit Hs (keep stereogenic/isotopic Hs)
    bool has_explicit_h = false;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) { has_explicit_h = true; break; }
    }
    if (has_explicit_h) {
        sanitize_options_t sopt = SANITIZE_OPTIONS_DEFAULT;
        sopt.remove_all_h = false;
        molecule_remove_explicit_h(mol, &sopt);
    }

    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_UNKNOWN) {
            molecule_free(mol);
            return NULL;
        }
    }

    if (!mol->rings_computed) {
        molecule_find_rings(mol);
        molecule_perceive_aromaticity(mol);
    }

    // Materialize explicit H on chiral ring-junction/bridgehead carbons for textbook 2D wedges
    add_chiral_bridgehead_hydrogens(mol);

    coords2d_options_t c2d_opts = COORDS2D_OPTIONS_DEFAULT;
    c2d_opts.bond_length = 1.5;
    mol_coords_t *coords = coords2d_generate(mol, &c2d_opts);
    if (!coords_are_valid(coords, mol)) {
        mol_coords_free(coords);
        molecule_free(mol);
        return NULL;
    }

    if (!kekulize_molecule_exact(mol, true)) {
        mol_coords_free(coords);
        molecule_free(mol);
        return NULL;
    }

    assign_stereo_bonds_2d(mol, coords);

    double min_dim = (double)(width < height ? width : height);
    double margin = fmax(16.0, min_dim * 0.13);
    coords2d_scale_to_fit(coords, (double)width, (double)height, margin);

    // Average rendered bond length in SVG pixels
    double avg_bond_len = 0.0;
    if (mol->num_bonds > 0) {
        for (int b = 0; b < mol->num_bonds; b++) {
            avg_bond_len += point2d_distance(coords->coords_2d[mol->bonds[b].atom1],
                                             coords->coords_2d[mol->bonds[b].atom2]);
        }
        avg_bond_len /= (double)mol->num_bonds;
    } else {
        avg_bond_len = min_dim * 0.24;
    }
    if (avg_bond_len < 6.0) avg_bond_len = 6.0;

    double bond_width = fmin(2.4, fmax(1.55, avg_bond_len * 0.078));
    double font_size = fmin(26.0, fmax(11.0, avg_bond_len * 0.45));
    double dbl_offset = 0.125 * avg_bond_len;
    double trpl_offset = 0.175 * avg_bond_len;

    svg_buf_t svg;
    svg_buf_init(&svg, (size_t)(mol->num_atoms + mol->num_bonds) * 160 + 512);
    svg_buf_appendf(&svg,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\">\n"
        "<rect width=\"%d\" height=\"%d\" fill=\"#ffffff\"/>\n",
        width, height, width, height, width, height);

    // 1. Bonds
    for (int b = 0; b < mol->num_bonds; b++) {
        const bond_t *bond = &mol->bonds[b];
        int i = bond->atom1;
        int j = bond->atom2;
        point2d_t p1 = coords->coords_2d[i];
        point2d_t p2 = coords->coords_2d[j];

        bool gap1 = should_show_svg_label(mol, i);
        bool gap2 = should_show_svg_label(mol, j);
        point2d_t gp1, gp2;
        shorten_bond_for_labels(p1, p2, gap1, gap2, font_size, &gp1, &gp2);

        rgb_color_t c1 = svg_element_color(mol->atoms[i].element);
        rgb_color_t c2 = svg_element_color(mol->atoms[j].element);
        int order = bond_get_int_order(bond);

        if (bond->stereo_type == BOND_UP) {
            point2d_t s1 = gp1, s2 = gp2;
            rgb_color_t sc1 = c1, sc2 = c2;
            if (bond->stereo_atom == j) { s1 = gp2; s2 = gp1; sc1 = c2; sc2 = c1; }
            svg_emit_wedge(&svg, s1, s2, sc1, sc2, bond_width, avg_bond_len);
        } else if (bond->stereo_type == BOND_DOWN) {
            point2d_t s1 = gp1, s2 = gp2;
            rgb_color_t sc1 = c1, sc2 = c2;
            if (bond->stereo_atom == j) { s1 = gp2; s2 = gp1; sc1 = c2; sc2 = c1; }
            svg_emit_dash(&svg, s1, s2, sc1, sc2, bond_width, avg_bond_len);
        } else if (order == 2) {
            point2d_t dir = point2d_sub(p2, p1);
            point2d_t perp = point2d_normalize(point2d_perp(dir));

            if (bond->in_ring && bond->num_rings > 0 && mol->rings_computed) {
                int ring_idx = pick_double_bond_ring(mol, bond);
                const ring_t *ring = &mol->rings[ring_idx];
                point2d_t rcenter = {0.0, 0.0};
                for (int ri = 0; ri < ring->size; ri++) {
                    rcenter = point2d_add(rcenter, coords->coords_2d[ring->atoms[ri]]);
                }
                rcenter = point2d_scale(rcenter, 1.0 / (double)ring->size);

                point2d_t bmid = point2d_scale(point2d_add(p1, p2), 0.5);
                point2d_t to_c = point2d_sub(rcenter, bmid);
                double dot = perp.x * to_c.x + perp.y * to_c.y;
                point2d_t inward = (dot >= 0.0) ? perp : point2d_scale(perp, -1.0);

                point2d_t inner_off = point2d_scale(inward, dbl_offset * 1.65);
                point2d_t shorten = point2d_scale(point2d_sub(gp2, gp1), 0.12);
                point2d_t ip1 = point2d_add(point2d_add(gp1, inner_off), shorten);
                point2d_t ip2 = point2d_sub(point2d_add(gp2, inner_off), shorten);

                svg_emit_line(&svg, gp1, gp2, c1, c2, bond_width);
                svg_emit_line(&svg, ip1, ip2, c1, c2, bond_width);
            } else {
                point2d_t off = point2d_scale(perp, dbl_offset * 0.85);
                svg_emit_line(&svg, point2d_add(gp1, off), point2d_add(gp2, off), c1, c2, bond_width);
                svg_emit_line(&svg, point2d_sub(gp1, off), point2d_sub(gp2, off), c1, c2, bond_width);
            }
        } else if (order == 3) {
            point2d_t dir = point2d_sub(p2, p1);
            point2d_t perp = point2d_normalize(point2d_perp(dir));
            point2d_t off = point2d_scale(perp, trpl_offset * 0.85);

            svg_emit_line(&svg, gp1, gp2, c1, c2, bond_width);
            svg_emit_line(&svg, point2d_add(gp1, off), point2d_add(gp2, off), c1, c2, bond_width);
            svg_emit_line(&svg, point2d_sub(gp1, off), point2d_sub(gp2, off), c1, c2, bond_width);
        } else {
            svg_emit_line(&svg, gp1, gp2, c1, c2, bond_width);
        }
    }

    // 2. Atom labels
    for (int i = 0; i < mol->num_atoms; i++) {
        svg_emit_atom_label(&svg, mol, i, coords, font_size);
    }

    svg_buf_appendf(&svg, "</svg>\n");

    mol_coords_free(coords);
    molecule_free(mol);

    if (svg.oom) {
        free(svg.data);
        return NULL;
    }
    return svg.data;
}
