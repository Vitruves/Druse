/**
 * @file stereo.c
 * @brief Stereochemistry detection and canonicalization
 */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "cchem/canonicalizer/stereo.h"

stereo_info_t* stereo_info_create(void) {
    stereo_info_t* info = (stereo_info_t*)calloc(1, sizeof(stereo_info_t));
    if (!info) return NULL;

    info->centers_capacity = 32;
    info->centers = (stereo_center_t*)calloc(info->centers_capacity, sizeof(stereo_center_t));

    info->double_bonds_capacity = 32;
    info->double_bonds = (stereo_double_bond_t*)calloc(info->double_bonds_capacity,
                                                        sizeof(stereo_double_bond_t));

    if (!info->centers || !info->double_bonds) {
        stereo_info_free(info);
        return NULL;
    }

    return info;
}

void stereo_info_free(stereo_info_t* info) {
    if (!info) return;
    if (info->centers) free(info->centers);
    if (info->double_bonds) free(info->double_bonds);
    free(info);
}

/* Check if atom could be a tetrahedral stereocenter */
bool stereo_is_potential_center(const molecule_t* mol, int atom_idx) {
    if (!mol) return false;

    const atom_t* atom = molecule_get_atom_const(mol, atom_idx);
    if (!atom) return false;

    /* Must have 4 distinct neighbors (including implicit H) */
    int total_neighbors = atom->num_neighbors + atom->implicit_h_count;
    if (total_neighbors != 4) return false;

    /* Check for 4 distinct substituents */
    if (atom->num_neighbors < 3) return false;  /* Need at least 3 explicit neighbors */

    /* Typical stereocenter elements */
    if (atom->element != ELEM_C && atom->element != ELEM_N &&
        atom->element != ELEM_P && atom->element != ELEM_S &&
        atom->element != ELEM_Si) {
        return false;
    }

    /* For now, just check number of neighbors */
    return true;
}

/* Check if bond could be E/Z stereocenter */
bool stereo_is_potential_double_bond(const molecule_t* mol, int bond_idx) {
    if (!mol || bond_idx < 0 || bond_idx >= mol->num_bonds) return false;

    const bond_t* bond = &mol->bonds[bond_idx];

    /* Must be double bond */
    if (bond->type != BOND_DOUBLE) return false;

    /* Can't be in ring (ring double bonds are usually fixed) */
    if (bond->in_ring) return false;

    /* Check both atoms have at least one other substituent */
    const atom_t* atom1 = molecule_get_atom_const(mol, bond->atom1);
    const atom_t* atom2 = molecule_get_atom_const(mol, bond->atom2);

    if (!atom1 || !atom2) return false;

    /* Each atom needs at least one other neighbor */
    if (atom1->num_neighbors < 2 || atom2->num_neighbors < 2) return false;

    return true;
}

cchem_status_t stereo_detect_tetrahedral(molecule_t* mol, stereo_info_t* info) {
    if (!mol || !info) return CCHEM_ERROR_INVALID_INPUT;

    for (int i = 0; i < mol->num_atoms; i++) {
        if (!stereo_is_potential_center(mol, i)) continue;

        atom_t* atom = molecule_get_atom(mol, i);

        /* Create stereocenter entry */
        if (info->num_centers >= info->centers_capacity) {
            int new_cap = info->centers_capacity * 2;
            stereo_center_t* new_centers = (stereo_center_t*)realloc(info->centers,
                                            new_cap * sizeof(stereo_center_t));
            if (!new_centers) return CCHEM_ERROR_MEMORY;
            info->centers = new_centers;
            info->centers_capacity = new_cap;
        }

        stereo_center_t* center = &info->centers[info->num_centers];
        memset(center, 0, sizeof(stereo_center_t));

        center->type = STEREO_CENTER_TETRAHEDRAL;
        center->center_atom = i;
        center->chirality = atom->chirality;
        center->is_specified = (atom->chirality != CHIRALITY_NONE);
        center->can_be_stereo = true;

        /* Store neighbors in order */
        center->num_atoms = 0;
        for (int j = 0; j < atom->num_stereo_neighbors && center->num_atoms < 4; j++) {
            center->atoms[center->num_atoms++] = atom->stereo_neighbors[j];
        }

        /* Add implicit hydrogen as "virtual" neighbor if needed */
        if (center->num_atoms < 4 && atom->implicit_h_count > 0) {
            center->atoms[center->num_atoms++] = -1;  /* -1 indicates implicit H */
        }

        info->num_centers++;
    }

    return CCHEM_OK;
}

cchem_status_t stereo_detect_double_bonds(molecule_t* mol, stereo_info_t* info) {
    if (!mol || !info) return CCHEM_ERROR_INVALID_INPUT;

    for (int i = 0; i < mol->num_bonds; i++) {
        if (!stereo_is_potential_double_bond(mol, i)) continue;

        bond_t* bond = &mol->bonds[i];

        /* Create double bond stereo entry */
        if (info->num_double_bonds >= info->double_bonds_capacity) {
            int new_cap = info->double_bonds_capacity * 2;
            stereo_double_bond_t* new_db = (stereo_double_bond_t*)realloc(info->double_bonds,
                                            new_cap * sizeof(stereo_double_bond_t));
            if (!new_db) return CCHEM_ERROR_MEMORY;
            info->double_bonds = new_db;
            info->double_bonds_capacity = new_cap;
        }

        stereo_double_bond_t* db = &info->double_bonds[info->num_double_bonds];
        memset(db, 0, sizeof(stereo_double_bond_t));

        db->bond_idx = i;
        db->atom1 = bond->atom1;
        db->atom2 = bond->atom2;

        /* Find reference atoms for E/Z determination */
        atom_t* a1 = molecule_get_atom(mol, bond->atom1);
        atom_t* a2 = molecule_get_atom(mol, bond->atom2);

        /* Pick first non-double-bond neighbor as reference */
        db->ref_atom1 = -1;
        db->ref_atom2 = -1;

        for (int j = 0; j < a1->num_neighbors; j++) {
            if (a1->neighbors[j] != bond->atom2) {
                db->ref_atom1 = a1->neighbors[j];
                break;
            }
        }

        for (int j = 0; j < a2->num_neighbors; j++) {
            if (a2->neighbors[j] != bond->atom1) {
                db->ref_atom2 = a2->neighbors[j];
                break;
            }
        }

        db->stereo = bond->stereo != STEREO_NONE ? bond->stereo :
                     stereo_calc_ez(mol, i, db->ref_atom1, db->ref_atom2);
        db->is_specified = db->stereo != STEREO_NONE;
        info->num_double_bonds++;
    }

    return CCHEM_OK;
}

cchem_status_t stereo_detect_centers(molecule_t* mol, stereo_info_t* info) {
    if (!mol || !info) return CCHEM_ERROR_INVALID_INPUT;

    info->num_centers = 0;
    info->num_double_bonds = 0;

    cchem_status_t status = stereo_detect_tetrahedral(mol, info);
    if (status != CCHEM_OK) return status;

    status = stereo_detect_double_bonds(mol, info);
    if (status != CCHEM_OK) return status;

    return CCHEM_OK;
}

/* Determine chirality based on neighbor ordering */
chirality_t stereo_calc_chirality(const molecule_t* mol, int center_atom,
                                  const int* neighbors, int num_neighbors) {
    const atom_t* a = molecule_get_atom_const(mol, center_atom);
    if (!a || a->chirality == CHIRALITY_NONE || !neighbors || a->implicit_h_count > 1 ||
        num_neighbors < 1 || num_neighbors > 4 ||
        num_neighbors != a->num_stereo_neighbors + a->implicit_h_count)
        return CHIRALITY_NONE;

    /* For [C@H] at a component start the H precedes all neighbors.
     * Else it follows the incoming bond. Only the original parse can
     * tell us which, independently of the output traversal. */
    int input[4];
    int hpos = a->stereo_has_previous ? 1 : 0;
    for (int j = 0, k = 0; j < num_neighbors; j++)
        input[j] = a->implicit_h_count && j == hpos ? -1 : a->stereo_neighbors[k++];
    return stereo_permute_chirality(a->chirality, input, neighbors, num_neighbors);
}

/* Read a directional bond from either endpoint. */
static int bond_direction(const bond_t* b, int from) {
    bond_type_t type = bond_is_stereo(b->stereo_type) ? b->stereo_type : b->type;
    if (!bond_is_stereo(type)) return 0;
    int direction = type == BOND_UP ? 1 : -1;
    return (b->stereo_atom >= 0 ? b->stereo_atom : b->atom1) == from ? direction : -direction;
}

/* Read a slash relative to the double-bond end and the requested
 * substituent. The two substituents point in opposite directions. */
static int substituent_direction(const molecule_t* mol, int center, int other, int ref) {
    const atom_t* a = &mol->atoms[center];
    if (ref == other || !atom_is_bonded_to(a, ref)) return 0;
    int direction = 0;
    for (int j = 0; j < a->num_neighbors; j++) {
        if (a->neighbors[j] == other) continue;
        const bond_t* b = &mol->bonds[a->neighbor_bonds[j]];
        int sign = bond_direction(b, center);
        if (!sign) continue;
        if (a->neighbors[j] != ref) sign = -sign;
        if (direction && direction != sign) return 0;
        direction = sign;
    }
    return direction;
}

stereo_ez_t stereo_calc_ez(const molecule_t* mol, int bond_idx, int ref1, int ref2) {
    const bond_t* b = molecule_get_bond_const(mol, bond_idx);
    if (!b || b->type != BOND_DOUBLE) return STEREO_NONE;
    int left = substituent_direction(mol, b->atom1, b->atom2, ref1);
    int right = substituent_direction(mol, b->atom2, b->atom1, ref2);
    if (!left || !right) return STEREO_NONE;
    return left == right ? STEREO_CIS : STEREO_TRANS;
}

void stereo_invert_chirality(atom_t* atom) {
    if (!atom) return;

    switch (atom->chirality) {
        case CHIRALITY_CW:
            atom->chirality = CHIRALITY_CCW;
            break;
        case CHIRALITY_CCW:
            atom->chirality = CHIRALITY_CW;
            break;
        case CHIRALITY_TH1:
            atom->chirality = CHIRALITY_TH2;
            break;
        case CHIRALITY_TH2:
            atom->chirality = CHIRALITY_TH1;
            break;
        default:
            break;
    }
}

chirality_t stereo_permute_chirality(chirality_t orig, const int* old_order,
                                     const int* new_order, int n) {
    if (orig == CHIRALITY_NONE || !old_order || !new_order || n < 1 || n > MAX_NEIGHBORS)
        return CHIRALITY_NONE;
    int perm[MAX_NEIGHBORS];
    bool odd = false;
    for (int i = 0; i < n; i++) {
        int j = 0;
        while (j < n && old_order[i] != new_order[j]) j++;
        if (j == n) return CHIRALITY_NONE;
        perm[i] = j;
        for (int k = 0; k < i; k++) {
            if (perm[k] == j) return CHIRALITY_NONE;
            if (perm[k] > j) odd = !odd;
        }
    }
    if (!odd) return orig;
    switch (orig) {
        case CHIRALITY_CW: return CHIRALITY_CCW;
        case CHIRALITY_CCW: return CHIRALITY_CW;
        case CHIRALITY_TH1: return CHIRALITY_TH2;
        case CHIRALITY_TH2: return CHIRALITY_TH1;
        default: return orig;
    }
}

chirality_t stereo_get_canonical_chirality(const molecule_t* mol, int atom_idx,
                                           int from_atom, const bool* visited) {
    const atom_t* atom = molecule_get_atom_const(mol, atom_idx);
    if (!atom || atom->chirality == CHIRALITY_NONE) return CHIRALITY_NONE;

    if (atom_get_degree(atom) > 4) return CHIRALITY_NONE;

    /*
     * Build canonical neighbor order based on SMILES output order.
     * IMPORTANT: In SMILES output, the order is:
     * 1. From-atom (implicit, we came from there in DFS)
     * 2. H (if implicit, written explicitly in bracket)
     * 3. Ring closures (to VISITED atoms) - these come before branches in SMILES syntax
     * 4. Branches/chain (to UNVISITED atoms), sorted by rank
     *
     * This is critical for correct stereo: ring closures appear in SMILES
     * immediately after the atom symbol, before any branch parentheses.
     */
    int canon_neighbors[4];
    int num_canon = 0;

    /* From-atom first */
    if (from_atom >= 0) {
        canon_neighbors[num_canon++] = from_atom;
    }

    /* H second (for atoms with implicit H) */
    if (atom->implicit_h_count > 0) {
        canon_neighbors[num_canon++] = -1;
    }

    /* Collect neighbors excluding from_atom, split into ring closures and unvisited */
    int ring_closures[4];
    int num_ring = 0;
    int unvisited_neighbors[4];
    int num_unvisited = 0;

    for (int i = 0; i < atom->num_neighbors; i++) {
        int neighbor = atom->neighbors[i];
        if (neighbor == from_atom) continue;

        if (visited && visited[neighbor]) {
            /* Already visited = ring closure */
            ring_closures[num_ring++] = neighbor;
        } else {
            /* Not visited = will be branch or chain */
            unvisited_neighbors[num_unvisited++] = neighbor;
        }
    }

    /* Sort ring closures by rank (they appear in rank order in the output) */
    for (int i = 0; i < num_ring - 1; i++) {
        for (int j = i + 1; j < num_ring; j++) {
            if (mol->atoms[ring_closures[i]].canon_rank > mol->atoms[ring_closures[j]].canon_rank) {
                int tmp = ring_closures[i];
                ring_closures[i] = ring_closures[j];
                ring_closures[j] = tmp;
            }
        }
    }

    /* Sort unvisited neighbors by rank */
    for (int i = 0; i < num_unvisited - 1; i++) {
        for (int j = i + 1; j < num_unvisited; j++) {
            if (mol->atoms[unvisited_neighbors[i]].canon_rank > mol->atoms[unvisited_neighbors[j]].canon_rank) {
                int tmp = unvisited_neighbors[i];
                unvisited_neighbors[i] = unvisited_neighbors[j];
                unvisited_neighbors[j] = tmp;
            }
        }
    }

    /* Add ring closures first (they appear before branches in SMILES) */
    for (int i = 0; i < num_ring && num_canon < 4; i++) {
        canon_neighbors[num_canon++] = ring_closures[i];
    }

    /* Then add unvisited neighbors (branches and chain) */
    for (int i = 0; i < num_unvisited && num_canon < 4; i++) {
        canon_neighbors[num_canon++] = unvisited_neighbors[i];
    }

    return stereo_calc_chirality(mol, atom_idx, canon_neighbors, num_canon);
}

cchem_status_t stereo_canonicalize(molecule_t* mol, stereo_info_t* info,
                                   const int* canon_order) {
    if (!mol || !info) return CCHEM_ERROR_INVALID_INPUT;
    if (!canon_order) return CCHEM_OK;
    /* Explicit directions may also occur in large rings, which are not
     * included in the potential acyclic stereocenter count. */
    int marked = 0;
    while (marked < mol->num_bonds && !bond_direction(&mol->bonds[marked], mol->bonds[marked].atom1))
        marked++;
    if (marked == mol->num_bonds) return CCHEM_OK;

    /* Reversing every slash around a double bond preserves E/Z. A slash
     * shared by conjugated alkenes couples their choices, so orient each
     * connected set together. Tetrahedral parity still depends on the
     * writer's actual traversal and is handled there. */
    enum { EZ_PENDING = 1, EZ_KEEP, EZ_FLIP };
    int* state = calloc(2 * mol->num_atoms, sizeof(*state));
    if (!state) return CCHEM_ERROR_MEMORY;
    int* queue = state + mol->num_atoms;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* b = &mol->bonds[i];
        if (b->type == BOND_DOUBLE) state[b->atom1] = state[b->atom2] = EZ_PENDING;
    }

    for (int k = 0; k < mol->num_atoms; k++) {
        int root = canon_order[k];
        if (root < 0 || root >= mol->num_atoms) {
            free(state);
            return CCHEM_ERROR_INVALID_INPUT;
        }
        if (state[root] != EZ_PENDING) continue;
        const atom_t* a = &mol->atoms[root];
        int ref = -1, direction = 0;
        for (int j = 0; j < a->num_neighbors; j++) {
            int sign = bond_direction(&mol->bonds[a->neighbor_bonds[j]], root);
            int rank = mol->atoms[a->neighbors[j]].canon_rank;
            if (sign && (ref < 0 || rank < ref)) {
                ref = rank;
                direction = sign;
            }
        }
        if (!direction) continue;
        /* The first marked neighbor in canonical order points up when
         * viewed from the lower-ranked endpoint. */
        state[root] = (direction > 0) == (a->canon_rank < ref) ? EZ_KEEP : EZ_FLIP;
        int tail = 0;
        queue[tail++] = root;
        for (int head = 0; head < tail; head++) {
            int i = queue[head];
            const atom_t* center = &mol->atoms[i];
            for (int j = 0; j < center->num_neighbors; j++) {
                int next = center->neighbors[j];
                if (state[next] != EZ_PENDING) continue;
                const bond_t* b = &mol->bonds[center->neighbor_bonds[j]];
                if (b->type != BOND_DOUBLE && !bond_direction(b, i)) continue;
                state[next] = state[root];
                queue[tail++] = next;
            }
        }
    }

    for (int i = 0; i < mol->num_bonds; i++) {
        bond_t* b = &mol->bonds[i];
        if (state[b->atom1] != EZ_FLIP && state[b->atom2] != EZ_FLIP) continue;
        if (bond_is_stereo(b->stereo_type))
            b->stereo_type = b->stereo_type == BOND_UP ? BOND_DOWN : BOND_UP;
        if (bond_is_stereo(b->type))
            b->type = b->type == BOND_UP ? BOND_DOWN : BOND_UP;
    }
    free(state);
    return CCHEM_OK;
}
