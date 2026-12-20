/**
 * @file sanitize.c
 * @brief Molecular structure sanitization and normalization
 */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <ctype.h>
#include "cchem/canonicalizer/sanitize.h"
#include "cchem/canonicalizer/canon.h"
#include "cchem/canonicalizer/parser.h"
#include "cchem/canonicalizer/smiles_writer.h"
#include "cchem/canonicalizer/ring_finder.h"
#include "cchem/canonicalizer/stereo.h"

/* Default sanitization options */
const sanitize_options_t SANITIZE_OPTIONS_DEFAULT = {
    .flags = SANITIZE_COMPLETE,
    .keep_all_organic = false,
    .min_fragment_atoms = 3,
    .remove_water = true,
    .neutralize_acids = true,
    .neutralize_bases = true,
    .preserve_quaternary_n = true,
    .normalize_nitro = true,
    .normalize_sulfoxide = true,
    .normalize_phosphate = true,
    .remove_all_h = false,
    .add_explicit_h = false,
    .check_valence = true,
    .check_charges = false
};

/* Strict sanitization options */
const sanitize_options_t SANITIZE_OPTIONS_STRICT = {
    .flags = SANITIZE_ALL,
    .keep_all_organic = false,
    .min_fragment_atoms = 1,
    .remove_water = true,
    .neutralize_acids = true,
    .neutralize_bases = true,
    .preserve_quaternary_n = false,
    .normalize_nitro = true,
    .normalize_sulfoxide = true,
    .normalize_phosphate = true,
    .remove_all_h = true,
    .add_explicit_h = false,
    .check_valence = true,
    .check_charges = true
};

/* Minimal sanitization options */
const sanitize_options_t SANITIZE_OPTIONS_MINIMAL = {
    .flags = SANITIZE_MINIMAL,
    .keep_all_organic = false,
    .min_fragment_atoms = 3,
    .remove_water = false,
    .neutralize_acids = false,
    .neutralize_bases = false,
    .preserve_quaternary_n = true,
    .normalize_nitro = false,
    .normalize_sulfoxide = false,
    .normalize_phosphate = false,
    .remove_all_h = false,
    .add_explicit_h = false,
    .check_valence = false,
    .check_charges = false
};

/* Default tautomer options */
const tautomer_options_t TAUTOMER_OPTIONS_DEFAULT = {
    .max_tautomers = 100,
    .include_input = true,
    .canonical_only = false,
    .consider_rings = true,
    .keto_enol = true,
    .amide_imidic = true,
    .lactam_lactim = true,
    .nitroso_oxime = true,
    .phosphate = false
};

/* Common inorganic ions (single atoms or small fragments) */
static const element_t SALT_CATIONS[] = {
    ELEM_Na, ELEM_K, ELEM_Li, ELEM_Ca, ELEM_Mg, ELEM_Zn,
    ELEM_Fe, ELEM_Cu, ELEM_Mn, ELEM_Co, ELEM_Ni, ELEM_Al,
    ELEM_Ag, ELEM_Ba, ELEM_Sr, ELEM_Cs, ELEM_Rb
};
#define NUM_SALT_CATIONS (sizeof(SALT_CATIONS) / sizeof(SALT_CATIONS[0]))

static const element_t SALT_ANIONS[] = {
    ELEM_Cl, ELEM_Br, ELEM_I, ELEM_F
};
#define NUM_SALT_ANIONS (sizeof(SALT_ANIONS) / sizeof(SALT_ANIONS[0]))

/* Check if element is a common salt cation */
static bool is_salt_cation(element_t elem) {
    for (size_t i = 0; i < NUM_SALT_CATIONS; i++) {
        if (elem == SALT_CATIONS[i]) return true;
    }
    return false;
}

/* Check if element is a common salt anion */
static bool is_salt_anion(element_t elem) {
    for (size_t i = 0; i < NUM_SALT_ANIONS; i++) {
        if (elem == SALT_ANIONS[i]) return true;
    }
    return false;
}

/* Count heavy atoms in a fragment */
static int count_fragment_heavy_atoms(const molecule_t* mol, int fragment_idx) {
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->fragment_ids[i] == fragment_idx &&
            element_is_heavy(mol->atoms[i].element)) {
            count++;
        }
    }
    return count;
}

/* Check if fragment contains carbon */
bool molecule_fragment_is_organic(const molecule_t* mol, int fragment_idx) {
    if (!mol || !mol->fragment_ids || fragment_idx < 0 || fragment_idx >= mol->num_fragments)
        return false;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->fragment_ids[i] == fragment_idx &&
            mol->atoms[i].element == ELEM_C) {
            return true;
        }
    }
    return false;
}

/* Check if fragment is water (H2O or HOH) */
static bool fragment_is_water(const molecule_t* mol, int fragment_idx) {
    int oxygen_count = 0;
    int hydrogen_count = 0;
    int other_count = 0;

    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->fragment_ids[i] == fragment_idx) {
            if (mol->atoms[i].element == ELEM_O) {
                oxygen_count++;
            } else if (mol->atoms[i].element == ELEM_H) {
                hydrogen_count++;
            } else {
                other_count++;
            }
            /* Also count implicit hydrogens */
            hydrogen_count += mol->atoms[i].implicit_h_count;
        }
    }

    return (oxygen_count == 1 && hydrogen_count == 2 && other_count == 0);
}

bool molecule_fragment_is_salt(const molecule_t* mol, int fragment_idx) {
    if (!mol || !mol->fragment_ids) return false;
    if (fragment_idx < 0 || fragment_idx >= mol->num_fragments) return false;

    int atom_count = 0;
    int charged_count = 0;
    bool has_organic = false;

    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->fragment_ids[i] == fragment_idx) {
            atom_count++;
            const atom_t* atom = &mol->atoms[i];

            if (atom->charge != 0) {
                charged_count++;
            }

            /* Check for organic atoms */
            if (atom->element == ELEM_C) {
                has_organic = true;
            }

            /* Single atom ions */
            if (atom_count == 1 && atom->num_neighbors == 0) {
                if (is_salt_cation(atom->element) && atom->charge > 0) {
                    return true;
                }
                if (is_salt_anion(atom->element) && atom->charge < 0) {
                    return true;
                }
            }
        }
    }

    /* Small charged inorganic fragments are likely salts */
    if (!has_organic && atom_count <= 5 && charged_count > 0) {
        return true;
    }

    return false;
}

cchem_status_t molecule_get_fragment_info(molecule_t* mol,
                                          int* num_fragments,
                                          int* largest_fragment_idx,
                                          int* largest_fragment_atoms) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    /* Ensure fragments are computed */
    if (!mol->fragment_ids) {
        cchem_status_t status = molecule_find_fragments(mol);
        if (status != CCHEM_OK) return status;
    }

    if (num_fragments) {
        *num_fragments = mol->num_fragments;
    }

    /* Find largest fragment */
    int max_atoms = 0;
    int max_idx = 0;

    for (int f = 0; f < mol->num_fragments; f++) {
        int count = count_fragment_heavy_atoms(mol, f);
        if (count > max_atoms) {
            max_atoms = count;
            max_idx = f;
        }
    }

    if (largest_fragment_idx) {
        *largest_fragment_idx = max_idx;
    }
    if (largest_fragment_atoms) {
        *largest_fragment_atoms = max_atoms;
    }

    return CCHEM_OK;
}

/* A descriptor can be requested directly after any edit. Commit only
 * a complete graph, with fresh ring indices and fragment IDs. */
static cchem_status_t replace_graph(molecule_t* mol, molecule_t* next) {
    cchem_status_t status = molecule_find_rings(next);
    if (status == CCHEM_OK) {
        molecule_calc_implicit_h(next);
        free(next->canon_order);
        next->canon_order = NULL;
        next->is_canonical = false;
        /* Text descriptors always refer to the original input. */
        free(next->original_smiles);
        next->original_smiles = mol->original_smiles;
        mol->original_smiles = NULL;
        molecule_t old = *mol;
        *mol = *next;
        *next = old;
    }
    molecule_free(next);
    return status;
}

/* Index changes from removing components and from suppressing H need
 * the same remapping, including the input order of stereo neighbors. */
static cchem_status_t filter_atoms(molecule_t* mol, const bool* remove, bool fold_h) {
    int kept = 0;
    for (int i = 0; i < mol->num_atoms; i++) kept += !remove[i];
    if (kept == mol->num_atoms) return CCHEM_OK;
    if (!kept) return CCHEM_ERROR_INVALID_INPUT;

    int* map = malloc(mol->num_atoms * sizeof(*map));
    if (!map) return CCHEM_ERROR_MEMORY;
    for (int i = 0, k = 0; i < mol->num_atoms; i++)
        map[i] = remove[i] ? -1 : k++;

    molecule_t* next = molecule_create_with_capacity(kept, mol->num_bonds);
    if (!next) goto memory_error;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (remove[i]) continue;
        const atom_t* a = &mol->atoms[i];
        atom_t copy = *a;
        copy.num_neighbors = copy.total_bond_order = copy.num_stereo_neighbors = 0;
        for (int j = 0; j < a->num_stereo_neighbors; j++) {
            int neighbor = map[a->stereo_neighbors[j]];
            if (neighbor >= 0) {
                copy.stereo_neighbors[copy.num_stereo_neighbors++] = neighbor;
            } else if (fold_h) {
                /* Virtual H comes first at a root and second elsewhere. */
                if (!j) copy.stereo_has_previous = false;
                if ((j - (int)copy.stereo_has_previous) % 2) stereo_invert_chirality(&copy);
            }
        }
        if (fold_h) {
            for (int j = 0; j < a->num_neighbors; j++)
                copy.implicit_h_count += remove[a->neighbors[j]];
            if (copy.h_count >= 0) copy.h_count = copy.implicit_h_count;
        }
        if (molecule_add_atom_full(next, &copy) < 0) goto memory_error;
    }
    for (int j = 0; j < mol->num_bonds; j++) {
        const bond_t* b = &mol->bonds[j];
        int u = map[b->atom1], v = map[b->atom2];
        if (u < 0 || v < 0) continue;
        int idx = molecule_add_bond(next, u, v, b->type);
        if (idx < 0) goto memory_error;
        next->bonds[idx].stereo = b->stereo;
        next->bonds[idx].stereo_type = b->stereo_type;
        next->bonds[idx].stereo_atom = b->stereo_atom < 0 ? -1 : map[b->stereo_atom];
    }
    free(map);
    if (fold_h) {
        /* Removing H can expose a lower allowed valence, e.g. S(IV)
         * becomes indistinguishable from S(II) without a bracket count. */
        for (int i = 0; i < next->num_atoms; i++) {
            atom_t* a = &next->atoms[i];
            if (a->h_count < 0 && atom_calc_implicit_h(a, next) != a->implicit_h_count)
                a->h_count = a->implicit_h_count;
        }
    }
    return replace_graph(mol, next);

memory_error:
    free(map);
    molecule_free(next);
    return CCHEM_ERROR_MEMORY;
}

cchem_status_t molecule_keep_fragment(molecule_t* mol, int fragment_idx) {
    if (!mol || !mol->fragment_ids || fragment_idx < 0 || fragment_idx >= mol->num_fragments)
        return CCHEM_ERROR_INVALID_INPUT;

    bool* remove = malloc(mol->num_atoms * sizeof(*remove));
    if (!remove) return CCHEM_ERROR_MEMORY;
    for (int i = 0; i < mol->num_atoms; i++)
        remove[i] = mol->fragment_ids[i] != fragment_idx;
    cchem_status_t status = filter_atoms(mol, remove, false);
    free(remove);
    return status;
}

cchem_status_t molecule_unsalt(molecule_t* mol, const sanitize_options_t* options) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    const sanitize_options_t* opts = options ? options : &SANITIZE_OPTIONS_DEFAULT;

    /* Find fragments */
    cchem_status_t status = molecule_find_fragments(mol);
    if (status != CCHEM_OK) return status;

    /* If single fragment, nothing to do */
    if (mol->num_fragments <= 1) {
        return CCHEM_OK;
    }

    /* Calculate implicit hydrogens for water detection */
    molecule_calc_implicit_h(mol);

    /* Find best fragment to keep */
    int best_fragment = -1;
    int best_heavy_atoms = 0;

    for (int f = 0; f < mol->num_fragments; f++) {
        /* Skip salts */
        if (molecule_fragment_is_salt(mol, f)) {
            continue;
        }

        /* Skip water if requested */
        if (opts->remove_water && fragment_is_water(mol, f)) {
            continue;
        }

        /* Skip non-organic if not keeping all organic */
        if (!opts->keep_all_organic && !molecule_fragment_is_organic(mol, f)) {
            continue;
        }

        int heavy_atoms = count_fragment_heavy_atoms(mol, f);

        /* Skip small fragments */
        if (heavy_atoms < opts->min_fragment_atoms) {
            continue;
        }

        /* Track largest */
        if (heavy_atoms > best_heavy_atoms) {
            best_heavy_atoms = heavy_atoms;
            best_fragment = f;
        }
    }

    /* If no good fragment found, keep the largest one overall */
    if (best_fragment < 0) {
        for (int f = 0; f < mol->num_fragments; f++) {
            int heavy_atoms = count_fragment_heavy_atoms(mol, f);
            if (best_fragment < 0 || heavy_atoms > best_heavy_atoms) {
                best_heavy_atoms = heavy_atoms;
                best_fragment = f;
            }
        }
    }

    if (best_fragment < 0) {
        return CCHEM_ERROR_INVALID_INPUT;
    }

    return molecule_keep_fragment(mol, best_fragment);
}

cchem_status_t molecule_aromatize(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    return molecule_perceive_aromaticity(mol);
}

/* Adjacent opposite charges often encode the bonding itself (nitro,
 * amine oxide, azide). Proton transfer would change these groups. */
static bool opposite_neighbor(const molecule_t* mol, const atom_t* a) {
    for (int j = 0; j < a->num_neighbors; j++)
        if (mol->atoms[a->neighbors[j]].charge * a->charge < 0) return true;
    return false;
}

cchem_status_t molecule_neutralize(molecule_t* mol, const sanitize_options_t* options) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    const sanitize_options_t* opts = options ? options : &SANITIZE_OPTIONS_DEFAULT;

    /* Fold only the ordinary H vertices needed for deprotonation. A
     * quaternary ammonium with four heavy neighbors has no such H. */
    bool* fold = NULL;
    if (opts->neutralize_bases) {
        for (int i = 0; i < mol->num_atoms; i++) {
            const atom_t* a = &mol->atoms[i];
            int need = a->charge - a->implicit_h_count;
            if (need <= 0 || (a->element != ELEM_N && a->element != ELEM_O) ||
                opposite_neighbor(mol, a)) continue;
            for (int j = 0; j < a->num_neighbors && need; j++) {
                const atom_t* h = &mol->atoms[a->neighbors[j]];
                if (h->element != ELEM_H || h->charge || h->isotope || h->atom_class ||
                    h->num_neighbors != 1) continue;
                if (!fold) {
                    fold = calloc(mol->num_atoms, sizeof(*fold));
                    if (!fold) return CCHEM_ERROR_MEMORY;
                }
                fold[h->index] = true;
                need--;
            }
        }
        if (fold) {
            cchem_status_t status = filter_atoms(mol, fold, true);
            free(fold);
            if (status != CCHEM_OK) return status;
        }
    }

    for (int i = 0; i < mol->num_atoms; i++) {
        atom_t* a = &mol->atoms[i];
        if (!a->charge || opposite_neighbor(mol, a)) continue;
        bool no = a->element == ELEM_N || a->element == ELEM_O;
        if (a->charge > 0) {
            if (!opts->neutralize_bases || !no || !a->implicit_h_count) continue;
            int n = a->charge < a->implicit_h_count ? a->charge : a->implicit_h_count;
            a->charge -= n;
            a->implicit_h_count -= n;
        } else {
            if (!opts->neutralize_acids || (!no && a->element != ELEM_S)) continue;
            if (a->implicit_h_count - a->charge > MAX_BRACKET_H) continue;
            a->implicit_h_count -= a->charge;
            a->charge = 0;
        }
        /* h_count specifies the same hydrogens as implicit_h_count,
         * never an additional reservoir of protons. */
        a->h_count = -1;
        if (atom_calc_implicit_h(a, mol) != a->implicit_h_count)
            a->h_count = a->implicit_h_count;
        mol->is_canonical = false;
    }
    molecule_calc_implicit_h(mol);
    return CCHEM_OK;
}

/* Use one charge-separated representation for oxohalogen groups
 * (e.g. perchlorate). A carbon-bound hypervalent iodine has different
 * chemistry. Require oxygen neighbors throughout, and preserve net charge. */
static void normalize_oxohalogen(molecule_t* mol, atom_t* atom) {
    int doubles = 0;
    for (int j = 0; j < atom->num_neighbors; j++) {
        const atom_t* other = &mol->atoms[atom->neighbors[j]];
        const bond_t* bond = &mol->bonds[atom->neighbor_bonds[j]];
        if (other->element != ELEM_O) return;
        if (bond->type == BOND_DOUBLE) {
            if (other->charge || other->num_neighbors != 1 || other->h_count > 0) return;
            doubles++;
        } else if (bond_get_order(bond) != 1) return;
    }
    int valence = atom->num_neighbors + doubles;
    if (!doubles || atom->h_count > 0 || (valence != 3 && valence != 5 && valence != 7)) return;
    for (int j = 0; j < atom->num_neighbors; j++) {
        bond_t* bond = &mol->bonds[atom->neighbor_bonds[j]];
        if (bond->type != BOND_DOUBLE) continue;
        bond->type = BOND_SINGLE;
        mol->atoms[atom->neighbors[j]].charge = -1;
        atom->charge++;
    }
}

cchem_status_t molecule_normalize(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    /* Neutral, pentavalent nitrogen is often used for nitro groups and
     * amine oxides in older SMILES. Preserve protonation and already
     * charge-separated structures (including isotope-labelled oxygens). */
    for (int i = 0; i < mol->num_atoms; i++) {
        atom_t* n = &mol->atoms[i];
        if (n->charge) continue;
        if (n->element == ELEM_Cl || n->element == ELEM_Br || n->element == ELEM_I)
            normalize_oxohalogen(mol, n);
        if (n->element != ELEM_N) continue;
        int valence = (n->h_count > 0 ? n->h_count : 0) + (n->aromatic ? 1 : 0);
        int oxide = -1;
        int triple_n = -1;
        for (int j = 0; j < n->num_neighbors; j++) {
            bond_t* bond = &mol->bonds[n->neighbor_bonds[j]];
            atom_t* other = &mol->atoms[n->neighbors[j]];
            valence += bond_get_int_order(bond);
            if (other->element == ELEM_O && !other->charge &&
                other->num_neighbors == 1 && bond->type == BOND_DOUBLE)
                oxide = j;
            else if (other->element == ELEM_N && !other->charge &&
                     other->num_neighbors == 1 && other->h_count <= 0 &&
                     bond->type == BOND_TRIPLE)
                triple_n = j;
        }
        if (valence == 5 && oxide >= 0) {
            n->charge = 1;
            mol->atoms[n->neighbors[oxide]].charge = -1;
            mol->bonds[n->neighbor_bonds[oxide]].type = BOND_SINGLE;
        } else if (valence == 5 && triple_n >= 0 && n->num_neighbors == 2) {
            /* Pentavalent azide / diazo: X=N#N -> X=[N+]=[N-] */
            n->charge = 1;
            atom_t* term = &mol->atoms[n->neighbors[triple_n]];
            term->charge = -1;
            if (term->h_count < 0) term->h_count = 0;
            mol->bonds[n->neighbor_bonds[triple_n]].type = BOND_DOUBLE;
        }
    }

    return CCHEM_OK;
}

cchem_status_t molecule_remove_explicit_h(molecule_t* mol,
                                          const sanitize_options_t* options) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    if (mol->num_atoms < 2) return CCHEM_OK;
    const sanitize_options_t* opts = options ? options : &SANITIZE_OPTIONS_DEFAULT;
    bool* remove = calloc(mol->num_atoms, sizeof(*remove));
    if (!remove) return CCHEM_ERROR_MEMORY;

    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* parent = &mol->atoms[i];
        if (!element_is_heavy(parent->element) || !parent->hydrogen_neighbors) continue;
        if (!opts->remove_all_h && parent->chirality != CHIRALITY_NONE) continue;
        /* Leave any excess H as vertices. [MH10] cannot be read back. */
        int room = MAX_BRACKET_H - parent->implicit_h_count;
        for (int j = 0; j < parent->num_neighbors && room > 0; j++) {
            const atom_t* h = &mol->atoms[parent->neighbors[j]];
            if (h->element != ELEM_H || h->charge || h->num_neighbors != 1) continue;
            const bond_t* b = &mol->bonds[parent->neighbor_bonds[j]];
            if (bond_get_order(b) != 1) continue;
            if (!opts->remove_all_h && (h->isotope || h->atom_class ||
                bond_is_stereo(b->type) || bond_is_stereo(b->stereo_type))) continue;
            remove[h->index] = true;
            room--;
        }
    }
    cchem_status_t status = filter_atoms(mol, remove, true);
    free(remove);
    return status;
}

cchem_status_t molecule_add_explicit_h(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    int total = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        int n = atom_calc_implicit_h(a, mol);
        if (n > MAX_NEIGHBORS - a->num_neighbors) return CCHEM_ERROR_INVALID_INPUT;
        total += n;
    }
    if (!total) return CCHEM_OK;
    if (total > MAX_ATOMS - mol->num_atoms || total > MAX_BONDS - mol->num_bonds)
        return CCHEM_ERROR_INVALID_INPUT;

    molecule_t* next = molecule_clone(mol);
    if (!next) return CCHEM_ERROR_MEMORY;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        int n = atom_calc_implicit_h(a, mol);
        if (!n) continue;
        /* Bracket H is included in implicit_h_count. Clear both forms
         * so a subsequent valence pass cannot add the same H again. */
        if (a->h_count >= 0) next->atoms[i].h_count = 0;
        next->atoms[i].implicit_h_count = 0;
        for (int j = 0; j < n; j++) {
            int h = molecule_add_atom(next, ELEM_H);
            if (h < 0 || molecule_add_bond(next, i, h, BOND_SINGLE) < 0) {
                molecule_free(next);
                return CCHEM_ERROR_MEMORY;
            }
            atom_t* hydrogen = &next->atoms[h];
            hydrogen->h_count = 0;
            hydrogen->stereo_has_previous = true;
            hydrogen->stereo_neighbors[hydrogen->num_stereo_neighbors++] = i;
            atom_t* parent = &next->atoms[i];
            int pos = parent->stereo_has_previous && parent->num_stereo_neighbors ? 1 : 0;
            for (int k = parent->num_stereo_neighbors; k > pos; k--)
                parent->stereo_neighbors[k] = parent->stereo_neighbors[k-1];
            parent->stereo_neighbors[pos] = h;
            parent->num_stereo_neighbors++;
        }
    }
    return replace_graph(mol, next);
}

cchem_status_t molecule_remove_stereo(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    /* Clear atom chirality */
    for (int i = 0; i < mol->num_atoms; i++) {
        mol->atoms[i].chirality = CHIRALITY_NONE;
        mol->atoms[i].chirality_class = 0;
        mol->atoms[i].num_stereo_neighbors = 0;
    }

    /* Clear bond stereo */
    for (int b = 0; b < mol->num_bonds; b++) {
        mol->bonds[b].stereo = STEREO_NONE;
        mol->bonds[b].stereo_type = BOND_NONE;
        mol->bonds[b].stereo_atom = -1;
        if (mol->bonds[b].type == BOND_UP || mol->bonds[b].type == BOND_DOWN) {
            mol->bonds[b].type = BOND_SINGLE;
        }
    }

    return CCHEM_OK;
}

cchem_status_t molecule_remove_isotopes(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    for (int i = 0; i < mol->num_atoms; i++) {
        mol->atoms[i].isotope = 0;
    }
    mol->molecular_weight = molecule_calc_weight(mol);
    mol->is_canonical = false;

    return CCHEM_OK;
}

cchem_status_t molecule_sanitize(molecule_t* mol,
                                 const sanitize_options_t* options,
                                 char* error_buf, size_t error_buf_size) {
    if (!mol) {
        if (error_buf && error_buf_size > 0) {
            snprintf(error_buf, error_buf_size, "NULL molecule");
        }
        return CCHEM_ERROR_INVALID_INPUT;
    }

    const sanitize_options_t* opts = options ? options : &SANITIZE_OPTIONS_DEFAULT;
    cchem_status_t status;

    /* 1. Validate structure first */
    if (opts->flags & SANITIZE_VALIDATE) {
        status = molecule_validate(mol);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Structure validation failed");
            }
            return status;
        }
    }

    /* 2. Remove salts/fragments */
    if (opts->flags & SANITIZE_UNSALT) {
        status = molecule_unsalt(mol, opts);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Salt removal failed");
            }
            return status;
        }
    }

    /* 3. Normalize functional groups */
    if (opts->flags & SANITIZE_NORMALIZE) {
        status = molecule_normalize(mol);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Normalization failed");
            }
            return status;
        }
    }

    /* 4. Neutralize charges */
    if (opts->flags & SANITIZE_NEUTRALIZE) {
        status = molecule_neutralize(mol, opts);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Neutralization failed");
            }
            return status;
        }
    }

    /* 5. Handle aromaticity (mutually exclusive) */
    if (opts->flags & SANITIZE_AROMATIZE) {
        status = molecule_aromatize(mol);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Aromatization failed");
            }
            return status;
        }
    } else if (opts->flags & SANITIZE_KEKULIZE) {
        status = molecule_kekulize(mol);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Kekulization failed");
            }
            return status;
        }
    }

    /* 6. Handle explicit hydrogens */
    if (opts->add_explicit_h) {
        status = molecule_add_explicit_h(mol);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0)
                snprintf(error_buf, error_buf_size, "Hydrogen expansion failed");
            return status;
        }
    } else if (opts->flags & SANITIZE_REMOVE_H) {
        status = molecule_remove_explicit_h(mol, opts);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Hydrogen removal failed");
            }
            return status;
        }
    }

    /* 7. Remove stereochemistry */
    if (opts->flags & SANITIZE_REMOVE_STEREO) {
        status = molecule_remove_stereo(mol);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Stereo removal failed");
            }
            return status;
        }
    }

    /* 8. Remove isotopes */
    if (opts->flags & SANITIZE_REMOVE_ISOTOPES) {
        status = molecule_remove_isotopes(mol);
        if (status != CCHEM_OK) {
            if (error_buf && error_buf_size > 0) {
                snprintf(error_buf, error_buf_size, "Isotope removal failed");
            }
            return status;
        }
    }

    return CCHEM_OK;
}

/* Tautomer enumeration - basic implementation */

/* Tautomeric sites: atoms that can participate in hydrogen shifts */
typedef struct {
    int atom_idx;
    bool is_donor;              /* Can donate H */
    bool is_acceptor;           /* Can accept H */
    int h_count;                /* Current H count */
} tautomer_site_t;

/* Find tautomeric sites in molecule */
static int find_tautomer_sites(const molecule_t* mol, tautomer_site_t* sites, int max_sites) {
    int num_sites = 0;

    for (int i = 0; i < mol->num_atoms && num_sites < max_sites; i++) {
        const atom_t* atom = &mol->atoms[i];

        /* Nitrogen with H */
        if (atom->element == ELEM_N) {
            int total_h = atom->implicit_h_count + atom->h_count;
            if (total_h > 0) {
                sites[num_sites].atom_idx = i;
                sites[num_sites].is_donor = true;
                sites[num_sites].is_acceptor = (atom->num_neighbors < 3);
                sites[num_sites].h_count = total_h;
                num_sites++;
            } else if (atom->num_neighbors < 3) {
                /* N without H but can accept */
                sites[num_sites].atom_idx = i;
                sites[num_sites].is_donor = false;
                sites[num_sites].is_acceptor = true;
                sites[num_sites].h_count = 0;
                num_sites++;
            }
        }
        /* Oxygen with H */
        else if (atom->element == ELEM_O) {
            int total_h = atom->implicit_h_count + atom->h_count;
            if (total_h > 0) {
                sites[num_sites].atom_idx = i;
                sites[num_sites].is_donor = true;
                sites[num_sites].is_acceptor = false;
                sites[num_sites].h_count = total_h;
                num_sites++;
            }
        }
        /* Carbon adjacent to C=O or C=N (keto-enol) */
        else if (atom->element == ELEM_C) {
            bool has_unsaturated_neighbor = false;
            for (int j = 0; j < atom->num_neighbors; j++) {
                int bond_idx = atom->neighbor_bonds[j];
                if (mol->bonds[bond_idx].type == BOND_DOUBLE) {
                    int neighbor = atom->neighbors[j];
                    if (mol->atoms[neighbor].element == ELEM_O ||
                        mol->atoms[neighbor].element == ELEM_N) {
                        has_unsaturated_neighbor = true;
                        break;
                    }
                }
            }

            if (has_unsaturated_neighbor) {
                int total_h = atom->implicit_h_count + atom->h_count;
                if (total_h > 0) {
                    sites[num_sites].atom_idx = i;
                    sites[num_sites].is_donor = true;
                    sites[num_sites].is_acceptor = true;
                    sites[num_sites].h_count = total_h;
                    num_sites++;
                }
            }
        }
    }

    return num_sites;
}

cchem_status_t tautomer_enumerate(const molecule_t* mol,
                                  const tautomer_options_t* options,
                                  tautomer_result_t* result) {
    if (!mol || !result) return CCHEM_ERROR_INVALID_INPUT;

    const tautomer_options_t* opts = options ? options : &TAUTOMER_OPTIONS_DEFAULT;

    memset(result, 0, sizeof(tautomer_result_t));

    /* Find tautomeric sites */
    tautomer_site_t sites[64];
    int num_sites = find_tautomer_sites(mol, sites, 64);

    if (num_sites < 2) {
        /* No tautomerism possible - return just the input */
        if (opts->include_input) {
            result->smiles = (char**)malloc(sizeof(char*));
            result->scores = (double*)malloc(sizeof(double));
            if (!result->smiles || !result->scores) {
                if (result->smiles) free(result->smiles);
                if (result->scores) free(result->scores);
                return CCHEM_ERROR_MEMORY;
            }

            result->smiles[0] = molecule_to_canonical_smiles(mol, NULL);
            result->scores[0] = 0.0;
            result->num_tautomers = 1;
            result->canonical_idx = 0;
        }
        return CCHEM_OK;
    }

    /* Allocate result arrays */
    int max_tautomers = opts->max_tautomers;
    result->smiles = (char**)calloc(max_tautomers, sizeof(char*));
    result->scores = (double*)calloc(max_tautomers, sizeof(double));

    if (!result->smiles || !result->scores) {
        if (result->smiles) free(result->smiles);
        if (result->scores) free(result->scores);
        return CCHEM_ERROR_MEMORY;
    }

    /* Add input tautomer */
    if (opts->include_input) {
        result->smiles[result->num_tautomers] = molecule_to_canonical_smiles(mol, NULL);
        result->scores[result->num_tautomers] = 0.0;
        result->num_tautomers++;
    }

    /* Generate tautomers by H shifts between donor/acceptor pairs */
    /* This is a simplified enumeration - full implementation would use
     * more sophisticated rules and scoring */
    for (int d = 0; d < num_sites && result->num_tautomers < max_tautomers; d++) {
        if (!sites[d].is_donor || sites[d].h_count == 0) continue;

        for (int a = 0; a < num_sites && result->num_tautomers < max_tautomers; a++) {
            if (d == a) continue;
            if (!sites[a].is_acceptor) continue;

            /* Clone molecule and perform H shift */
            molecule_t* taut = molecule_clone(mol);
            if (!taut) continue;

            int donor_idx = sites[d].atom_idx;
            int acceptor_idx = sites[a].atom_idx;

            /* Check if sites are connected (1,3 or 1,5 shift) */
            bool connected = false;
            for (int n = 0; n < taut->atoms[donor_idx].num_neighbors; n++) {
                int intermediate = taut->atoms[donor_idx].neighbors[n];
                for (int m = 0; m < taut->atoms[intermediate].num_neighbors; m++) {
                    if (taut->atoms[intermediate].neighbors[m] == acceptor_idx) {
                        connected = true;
                        break;
                    }
                }
                if (connected) break;
            }

            if (connected) {
                /* Perform H shift: donor loses H, acceptor gains H */
                taut->atoms[donor_idx].implicit_h_count--;
                taut->atoms[acceptor_idx].implicit_h_count++;

                /* Adjust bond orders for keto-enol */
                /* Find bond between donor and intermediate */
                for (int n = 0; n < taut->atoms[donor_idx].num_neighbors; n++) {
                    int intermediate = taut->atoms[donor_idx].neighbors[n];

                    /* Check if intermediate connects to acceptor */
                    int acc_bond = molecule_get_bond_index(taut, intermediate, acceptor_idx);
                    if (acc_bond >= 0) {
                        int don_bond = taut->atoms[donor_idx].neighbor_bonds[n];

                        /* Swap bond orders */
                        if (taut->bonds[acc_bond].type == BOND_DOUBLE) {
                            taut->bonds[acc_bond].type = BOND_SINGLE;
                            taut->bonds[don_bond].type = BOND_DOUBLE;
                        }
                        break;
                    }
                }

                /* Generate SMILES */
                char* smiles = molecule_to_canonical_smiles(taut, NULL);
                if (smiles) {
                    /* Check for duplicates */
                    bool duplicate = false;
                    for (int i = 0; i < result->num_tautomers; i++) {
                        if (strcmp(result->smiles[i], smiles) == 0) {
                            duplicate = true;
                            break;
                        }
                    }

                    if (!duplicate) {
                        result->smiles[result->num_tautomers] = smiles;
                        /* Simple score: prefer keto over enol */
                        result->scores[result->num_tautomers] = 1.0;
                        result->num_tautomers++;
                    } else {
                        free(smiles);
                    }
                }
            }

            molecule_free(taut);
        }
    }

    /* Find canonical tautomer (lowest score, or lexicographically first) */
    double min_score = result->scores[0];
    result->canonical_idx = 0;

    for (int i = 1; i < result->num_tautomers; i++) {
        if (result->scores[i] < min_score ||
            (result->scores[i] == min_score &&
             strcmp(result->smiles[i], result->smiles[result->canonical_idx]) < 0)) {
            min_score = result->scores[i];
            result->canonical_idx = i;
        }
    }

    return CCHEM_OK;
}

char* tautomer_canonical(const char* smiles,
                         const tautomer_options_t* options,
                         char* error_buf, size_t error_buf_size) {
    if (!smiles) {
        if (error_buf && error_buf_size > 0) {
            snprintf(error_buf, error_buf_size, "NULL SMILES");
        }
        return NULL;
    }

    /* Parse molecule */
    molecule_t* mol = smiles_to_molecule(smiles, error_buf, error_buf_size);
    if (!mol) return NULL;

    /* Enumerate tautomers */
    tautomer_options_t opts = options ? *options : TAUTOMER_OPTIONS_DEFAULT;
    opts.canonical_only = true;

    tautomer_result_t result;
    cchem_status_t status = tautomer_enumerate(mol, &opts, &result);
    molecule_free(mol);

    if (status != CCHEM_OK || result.num_tautomers == 0) {
        if (error_buf && error_buf_size > 0) {
            snprintf(error_buf, error_buf_size, "Tautomer enumeration failed");
        }
        tautomer_result_free(&result);
        return NULL;
    }

    /* Extract canonical tautomer */
    char* canonical = strdup(result.smiles[result.canonical_idx]);
    tautomer_result_free(&result);

    return canonical;
}

void tautomer_result_free(tautomer_result_t* result) {
    if (!result) return;

    if (result->smiles) {
        for (int i = 0; i < result->num_tautomers; i++) {
            if (result->smiles[i]) free(result->smiles[i]);
        }
        free(result->smiles);
    }

    if (result->scores) {
        free(result->scores);
    }

    memset(result, 0, sizeof(tautomer_result_t));
}

char* smiles_sanitize(const char* smiles, sanitize_flags_t flags,
                      char* error_buf, size_t error_buf_size) {
    if (!smiles) {
        if (error_buf && error_buf_size > 0) {
            snprintf(error_buf, error_buf_size, "NULL SMILES");
        }
        return NULL;
    }

    /* Parse molecule */
    molecule_t* mol = smiles_to_molecule(smiles, error_buf, error_buf_size);
    if (!mol) return NULL;

    /* Set up options from flags */
    sanitize_options_t options = SANITIZE_OPTIONS_DEFAULT;
    options.flags = flags;

    /* Sanitize */
    cchem_status_t status = molecule_sanitize(mol, &options, error_buf, error_buf_size);
    if (status != CCHEM_OK) {
        molecule_free(mol);
        return NULL;
    }

    /* Generate canonical SMILES */
    char* result = molecule_to_canonical_smiles(mol, NULL);
    molecule_free(mol);

    if (!result && error_buf && error_buf_size > 0) {
        snprintf(error_buf, error_buf_size, "SMILES generation failed");
    }

    return result;
}

cchem_status_t sanitize_parse_flags(const char* str, sanitize_flags_t* flags) {
    if (!str || !flags) return CCHEM_ERROR_INVALID_INPUT;

    *flags = SANITIZE_NONE;

    /* Handle special preset names */
    if (strcasecmp(str, "complete") == 0) {
        *flags = SANITIZE_COMPLETE;
        return CCHEM_OK;
    }
    if (strcasecmp(str, "standard") == 0) {
        *flags = SANITIZE_STANDARD;
        return CCHEM_OK;
    }
    if (strcasecmp(str, "minimal") == 0) {
        *flags = SANITIZE_MINIMAL;
        return CCHEM_OK;
    }
    if (strcasecmp(str, "all") == 0) {
        *flags = SANITIZE_ALL;
        return CCHEM_OK;
    }
    if (strcasecmp(str, "none") == 0) {
        *flags = SANITIZE_NONE;
        return CCHEM_OK;
    }

    /* Parse comma-separated list */
    char* copy = strdup(str);
    if (!copy) return CCHEM_ERROR_MEMORY;

    char* token = strtok(copy, ",");
    while (token) {
        /* Trim whitespace */
        while (*token && isspace(*token)) token++;
        char* end = token + strlen(token) - 1;
        while (end > token && isspace(*end)) *end-- = '\0';

        if (strcasecmp(token, "unsalt") == 0) {
            *flags |= SANITIZE_UNSALT;
        } else if (strcasecmp(token, "aromatize") == 0) {
            *flags |= SANITIZE_AROMATIZE;
        } else if (strcasecmp(token, "kekulize") == 0) {
            *flags |= SANITIZE_KEKULIZE;
        } else if (strcasecmp(token, "neutralize") == 0) {
            *flags |= SANITIZE_NEUTRALIZE;
        } else if (strcasecmp(token, "remove-stereo") == 0 ||
                   strcasecmp(token, "removestereo") == 0) {
            *flags |= SANITIZE_REMOVE_STEREO;
        } else if (strcasecmp(token, "remove-isotopes") == 0 ||
                   strcasecmp(token, "removeisotopes") == 0) {
            *flags |= SANITIZE_REMOVE_ISOTOPES;
        } else if (strcasecmp(token, "remove-h") == 0 ||
                   strcasecmp(token, "removeh") == 0) {
            *flags |= SANITIZE_REMOVE_H;
        } else if (strcasecmp(token, "normalize") == 0) {
            *flags |= SANITIZE_NORMALIZE;
        } else if (strcasecmp(token, "validate") == 0) {
            *flags |= SANITIZE_VALIDATE;
        } else if (strcasecmp(token, "cleanup") == 0) {
            *flags |= SANITIZE_CLEANUP;
        } else {
            free(copy);
            return CCHEM_ERROR_INVALID_INPUT;
        }

        token = strtok(NULL, ",");
    }

    free(copy);
    return CCHEM_OK;
}

void sanitize_flags_to_string(sanitize_flags_t flags, char* buf, size_t buf_size) {
    if (!buf || buf_size == 0) return;

    buf[0] = '\0';
    size_t pos = 0;

    if (flags == SANITIZE_NONE) {
        snprintf(buf, buf_size, "none");
        return;
    }

    if (flags == SANITIZE_ALL) {
        snprintf(buf, buf_size, "all");
        return;
    }

    #define ADD_FLAG(flag, name) \
        if (flags & flag) { \
            if (pos > 0 && pos < buf_size - 1) buf[pos++] = ','; \
            int written = snprintf(buf + pos, buf_size - pos, "%s", name); \
            if (written > 0) pos += written; \
        }

    ADD_FLAG(SANITIZE_UNSALT, "unsalt")
    ADD_FLAG(SANITIZE_AROMATIZE, "aromatize")
    ADD_FLAG(SANITIZE_KEKULIZE, "kekulize")
    ADD_FLAG(SANITIZE_NEUTRALIZE, "neutralize")
    ADD_FLAG(SANITIZE_REMOVE_STEREO, "remove-stereo")
    ADD_FLAG(SANITIZE_REMOVE_ISOTOPES, "remove-isotopes")
    ADD_FLAG(SANITIZE_REMOVE_H, "remove-h")
    ADD_FLAG(SANITIZE_NORMALIZE, "normalize")
    ADD_FLAG(SANITIZE_VALIDATE, "validate")
    ADD_FLAG(SANITIZE_CLEANUP, "cleanup")

    #undef ADD_FLAG
}
