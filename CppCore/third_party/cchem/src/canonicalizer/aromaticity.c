/* Perceive aromatic atoms and bonds from a common set of pi donors,
 * independently of ring traversal order and Kekule bond placement. */
#include <stdlib.h>
#include "aromaticity.h"
#include "cchem/canonicalizer/ring_finder.h"
#include "cchem/canonicalizer/sanitize.h"

/* A lower-case atom can require a Kekule double bond even when its
 * radical or valence excludes the ring from aromaticity perception. */
enum { LOCALIZE_ONLY = -2 };

/* A negative result means the atom interrupts conjugation. A vacant
 * p orbital (0) can participate but supplies no electrons, e.g. C=O
 * in 2-pyridone. Two exocyclic carbonyls leave a quinone with 4 pi e-. */
static int pi_donor(const molecule_t* mol, const atom_t* a) {
    if (!a->ring_count || a->num_neighbors > 3) return -1;
    int multiple = 0;
    bool withdrawing = false;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        if (b->type != BOND_DOUBLE && b->type != BOND_TRIPLE) continue;
        multiple++;
        if (!b->in_ring) {
            element_t e = mol->atoms[a->neighbors[k]].element;
            withdrawing = e == ELEM_O || e == ELEM_N || e == ELEM_S || e == ELEM_Se || e == ELEM_Te;
        }
    }
    /* A bracket H and a separate H vertex occupy the same sigma site.
     * Inferred H is recomputed once the aromatic bonds are assigned. */
    int degree = a->num_neighbors + (a->h_count > 0 ? a->h_count : 0);
    if (multiple > 1 || degree > 3) return -1;
    bool pi = multiple || a->aromatic;
    int localize = a->aromatic && !multiple ? LOCALIZE_ONLY : -1;
    switch (a->element) {
        case ELEM_B:
            if (a->charge == 1 && degree == 2 && !multiple) return 0;
            if (a->charge == -1 && withdrawing) return 0;
            /* Borabenzene has two sigma bonds. The borate analogue
             * has a third substituent, which may be hydrogen. */
            if (pi && degree == 2 - a->charge) return 1;
            return degree == 2 && a->charge == -1 ? localize : -1;
        case ELEM_C: case ELEM_Si:
            /* An anion with three sigma bonds is already at its default
             * valence. A further pi bond (e.g. [SiH-]=) is hypervalent. */
            if (a->charge < 0 && degree == 3 && multiple) return -1;
            if (withdrawing) return 0;
            if (a->charge && degree == 3 && !multiple) return a->charge < 0 ? 2 : 0;
            if (a->charge > 0 || (a->element == ELEM_Si && !a->charge && degree == 2))
                return localize;
            return pi ? 1 : -1;
        case ELEM_N: case ELEM_P:
            /* A positively charged N or P with its pi bond to an
             * exocyclic acceptor has no electron left for the ring. */
            if (a->charge > 0 && withdrawing) return 0;
            if (a->charge > 0) return degree == 3 && pi ? 1 : localize;
            if (a->charge < 0) return degree == 2 && !multiple ? 2 : -1;
            if (multiple) return degree == 2 ? 1 : -1;
            if (degree == 2 && a->aromatic && a->pi_electrons != 2) return 1;
            if (degree == 2 && a->h_count >= 0) return -1; /* [N] radical, not NH */
            return 2;
        case ELEM_As:
            return degree == 2 && !a->charge ? localize : -1;
        case ELEM_O: case ELEM_S: case ELEM_Se: case ELEM_Te:
            /* A tricoordinate onium center with three sigma bonds still
             * has a lone pair. A two-coordinate pyrylium-type center
             * instead needs a localized double bond. Hypervalent
             * tricoordinate sulfur (e.g. dioxathiapentalene) localizes
             * one double bond to reach valence 4. */
            if (a->charge == 1 && degree == 3 && !multiple) return 2;
            if (a->charge == 1 && degree == 2 && pi) return 1;
            if (!a->charge && degree == 2 && !multiple) return 2;
            return a->element == ELEM_S && !a->charge && degree == 3 &&
                   a->aromatic && !multiple ? LOCALIZE_ONLY : -1;
        default: return -1;
    }
}

int ring_finder_count_pi_electrons(const molecule_t* mol, const ring_t* ring) {
    if (!mol || !ring) return 0;
    int pi = 0;
    for (int i = 0; i < ring->size; i++) {
        int p = pi_donor(mol, &mol->atoms[ring->atoms[i]]);
        if (p < 0) return 0;
        pi += p;
    }
    return pi;
}

bool ring_finder_is_aromatic_ring(const molecule_t* mol, const ring_t* ring) {
    return ring_finder_count_pi_electrons(mol, ring) % 4 == 2;
}

#define MAX_FUSED_TEST 6
typedef struct {
    int selected[MAX_FUSED_TEST];
    unsigned char* atom_count;
    unsigned char* bond_count;
} perimeter_t;

static bool fused(const ring_t* a, const ring_t* b) {
    int shared = 0;
    for (int i = 0; i < a->size; i++)
        for (int j = 0; j < b->size; j++) shared += a->bonds[i] == b->bonds[j];
    return shared == 1;
}

/* Test connected sets of fused rings. Only bonds on their perimeter
 * acquire aromaticity. An internal shared bond may be aromatic through
 * another valid perimeter, or remain single (as in azulene). */
static void test_perimeter(molecule_t* mol, perimeter_t* p, int id, int depth, int pi) {
    const ring_t* r = &mol->rings[id];
    for (int i = 0; i < r->size; i++)
        if (mol->atoms[r->atoms[i]].pi_electrons < 0) return;
    p->selected[depth] = id;
    for (int i = 0; i < r->size; i++) {
        int a = r->atoms[i];
        int n = ++p->atom_count[a];
        if (n == 1) pi += mol->atoms[a].pi_electrons;
        if (n == 3) pi -= mol->atoms[a].pi_electrons;
        p->bond_count[r->bonds[i]]++;
    }
    if (pi % 4 == 2) {
        for (int j = 0; j <= depth; j++) {
            const ring_t* item = &mol->rings[p->selected[j]];
            for (int i = 0; i < item->size; i++) {
                int b = item->bonds[i];
                if (p->bond_count[b] == 1) mol->bonds[b].aromatic = true;
            }
        }
    }
    if (depth + 1 < MAX_FUSED_TEST && r->size <= 24) {
        for (int k = 0; k <= depth; k++) {
            const ring_t* parent = &mol->rings[p->selected[k]];
            for (int i = 0; i < parent->size; i++) {
                const bond_t* b = &mol->bonds[parent->bonds[i]];
                if (b->num_rings != 2 || p->bond_count[b->index] != 1) continue;
                int next = b->ring_ids[0] == parent->index ? b->ring_ids[1] : b->ring_ids[0];
                if (next <= p->selected[0] || mol->rings[next].size > 24) continue;
                if (!fused(parent, &mol->rings[next])) continue;
                /* If the ring was already reachable, visit it only in
                 * increasing order with respect to the other choices. */
                bool skip = false;
                for (int j = 0; j <= depth; j++) {
                    if (p->selected[j] == next) skip = true;
                    if (j < k && fused(&mol->rings[p->selected[j]], &mol->rings[next])) skip = true;
                    if (j > k && p->selected[j] > next) skip = true;
                }
                if (!skip) test_perimeter(mol, p, next, depth + 1, pi);
            }
        }
    }
    for (int i = 0; i < r->size; i++) {
        p->atom_count[r->atoms[i]]--;
        p->bond_count[r->bonds[i]]--;
    }
}

static bool bond_is_aromatic(const bond_t* bond) {
    return bond->type == BOND_AROMATIC || bond->type == BOND_RING_AROMATIC;
}

/* Each one-electron donor needs exactly one localized pi bond, unless
 * an explicit multiple bond already uses it. Treat the eligible bonds
 * as a matching problem. A greedy pass suffices for most molecules.
 * Edmonds' alternating paths handle fused odd rings without recursive
 * enumeration of all single/double bond assignments. */
typedef struct {
    int neighbor[MAX_NEIGHBORS], degree;
    int mate, parent, base, queue;
    bool needed, outer, marked, blossom, preferred;
} pi_vertex_t;

static void mark_path(pi_vertex_t* v, int a, int base, int child) {
    while (v[a].base != base) {
        int b = v[a].mate;
        v[v[a].base].blossom = v[v[b].base].blossom = true;
        v[a].parent = child;
        child = b;
        a = v[b].parent;
    }
}

/* Contract an odd cycle at the lowest common ancestor of its two
 * alternating paths. The queue contains the outer (even-depth) nodes. */
static void contract_cycle(pi_vertex_t* v, int n, int a, int b, int* tail) {
    for (int i = 0; i < n; i++) v[i].marked = v[i].blossom = false;
    int x = v[a].base;
    for (;;) {
        v[x].marked = true;
        if (v[x].mate < 0) break;
        x = v[v[v[x].mate].parent].base;
    }
    int base = v[b].base;
    while (!v[base].marked) base = v[v[v[base].mate].parent].base;
    mark_path(v, a, base, b);
    mark_path(v, b, base, a);
    for (int i = 0; i < n; i++) {
        if (!v[v[i].base].blossom) continue;
        v[i].base = base;
        if (!v[i].outer) {
            v[i].outer = true;
            v[(*tail)++].queue = i;
        }
    }
}

static bool augment(pi_vertex_t* v, int n, int root, bool preserve) {
    for (int i = 0; i < n; i++) {
        v[i].base = i;
        v[i].parent = -1;
        v[i].outer = i == root;
    }
    int tail = 1;
    v[0].queue = root;
    for (int head = 0; head < tail; head++) {
        int a = v[head].queue;
        for (int i = 0; i < v[a].degree; i++) {
            int b = v[a].neighbor[i];
            if (preserve && v[b].preferred) continue;
            if (v[a].base == v[b].base || v[a].mate == b) continue;
            if (v[b].outer) {
                contract_cycle(v, n, a, b, &tail);
            } else if (v[b].parent < 0) {
                v[b].parent = a;
                int c = v[b].mate;
                if (c < 0) {
                    /* An exposed endpoint completes the alternating path. */
                    while (b >= 0) {
                        int p = v[b].parent;
                        int next = v[p].mate;
                        v[b].mate = p;
                        v[p].mate = b;
                        v[b].preferred = v[p].preferred = false;
                        b = next;
                    }
                    return true;
                }
                v[c].outer = true;
                v[tail++].queue = c;
            }
        }
    }
    return false;
}

static cchem_status_t match_donors(const molecule_t* mol, const bool* retained,
                                   bool hetero_first, pi_vertex_t** result) {
    int n = mol->num_atoms;
    pi_vertex_t* v = calloc(n, sizeof(*v));
    if (!v) return CCHEM_ERROR_MEMORY;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        v[i].mate = -1;
        v[i].needed = (a->pi_electrons == 1 || a->pi_electrons == LOCALIZE_ONLY) &&
                      (!retained || !retained[i]);
        for (int j = 0; v[i].needed && j < a->num_neighbors; j++)
            if (bond_get_int_order(&mol->bonds[a->neighbor_bonds[j]]) > 1)
                v[i].needed = false;
    }
    for (int i = 0; i < n; i++) {
        if (!v[i].needed) continue;
        const atom_t* a = &mol->atoms[i];
        for (int j = 0; j < a->num_neighbors; j++) {
            int b = a->neighbors[j];
            const bond_t* bond = &mol->bonds[a->neighbor_bonds[j]];
            if (!v[b].needed || !bond_is_aromatic(bond)) continue;
            /* An unretained aromatic bond between two retained rings
             * becomes single. Exposed donors pair only with each other. */
            if (!bond->aromatic && (a->aromatic || mol->atoms[b].aromatic)) continue;
            int k = v[i].degree++;
            while (k && mol->atoms[v[i].neighbor[k - 1]].canon_rank > mol->atoms[b].canon_rank) {
                v[i].neighbor[k] = v[i].neighbor[k - 1];
                k--;
            }
            v[i].neighbor[k] = b;
        }
    }
    /* For the saturated ETA reference, start with heteroatom pairs.
     * The augmenting paths below can undo these choices if needed. */
    if (hetero_first) {
        for (int i = 0; i < n; i++) {
            if (v[i].mate >= 0 || mol->atoms[i].element == ELEM_C) continue;
            for (int k = 0; k < v[i].degree; k++) {
                int j = v[i].neighbor[k];
                if (v[j].mate >= 0 || mol->atoms[j].element == ELEM_C) continue;
                v[i].mate = j;
                v[j].mate = i;
                v[i].preferred = v[j].preferred = true;
                break;
            }
        }
    }
    for (int j = 0; j < n; j++) {
        int i = mol->canon_order ? mol->canon_order[j] : j;
        if (!v[i].needed || v[i].mate >= 0) continue;
        for (int k = 0; k < v[i].degree; k++) {
            int b = v[i].neighbor[k];
            if (v[b].mate < 0) {
                v[i].mate = b;
                v[b].mate = i;
                break;
            }
        }
    }
    for (int j = 0; j < n; j++) {
        int i = mol->canon_order ? mol->canon_order[j] : j;
        if (!v[i].needed || v[i].mate >= 0) continue;
        if (hetero_first && augment(v, n, i, true)) continue;
        if (!augment(v, n, i, false)) {
            free(v);
            return CCHEM_ERROR_INVALID_SMILES;
        }
    }
    *result = v;
    return CCHEM_OK;
}

cchem_status_t aromatic_matching(const molecule_t* mol, const bool* retained, int* mates) {
    pi_vertex_t* v;
    cchem_status_t status = match_donors(mol, retained, false, &v);
    if (status != CCHEM_OK) return status;
    for (int i = 0; i < mol->num_atoms; i++) mates[i] = v[i].mate;
    free(v);
    return CCHEM_OK;
}

int aromatic_carbon_pairs(const molecule_t* mol) {
    pi_vertex_t* v;
    if (match_donors(mol, NULL, true, &v) != CCHEM_OK) return -1;
    int pairs = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        int j = v[i].mate;
        if (j > i && mol->atoms[i].element == ELEM_C && mol->atoms[j].element == ELEM_C)
            pairs++;
    }
    free(v);
    return pairs;
}

static cchem_status_t localize_bonds(molecule_t* mol, bool kekulize) {
    pi_vertex_t* v;
    cchem_status_t status = match_donors(mol, NULL, false, &v);
    if (status != CCHEM_OK) return status;
    /* Commit only after finding a complete assignment. Perception
     * retains aromatic bonds. An explicit Kekule output localizes all. */
    for (int i = 0; i < mol->num_bonds; i++) {
        bond_t* b = &mol->bonds[i];
        if (!bond_is_aromatic(b) || (b->aromatic && !kekulize)) continue;
        b->type = v[b->atom1].mate == b->atom2 ? BOND_DOUBLE : BOND_SINGLE;
        b->aromatic = false;
    }
    free(v);
    return CCHEM_OK;
}

cchem_status_t molecule_kekulize(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    if (!mol->num_bonds) return CCHEM_OK;
    cchem_status_t status = localize_bonds(mol, true);
    if (status != CCHEM_OK) return status;
    for (int i = 0; i < mol->num_atoms; i++) {
        atom_t* a = &mol->atoms[i];
        a->aromatic = false;
        a->pi_electrons = 0;
        a->total_bond_order = atom_bond_valence(a, mol);
    }
    for (int i = 0; i < mol->num_rings; i++) mol->rings[i].aromatic = false;
    return CCHEM_OK;
}

cchem_status_t molecule_perceive_aromaticity(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    if (!mol->rings_computed) {
        cchem_status_t status = molecule_find_rings(mol);
        if (status != CCHEM_OK) return status;
    }
    if (!mol->num_rings) return CCHEM_OK;
    unsigned char* counts = calloc(mol->num_atoms + mol->num_bonds, sizeof(*counts));
    if (!counts) return CCHEM_ERROR_MEMORY;
    perimeter_t p = {.atom_count = counts, .bond_count = counts + mol->num_atoms};
    for (int i = 0; i < mol->num_atoms; i++) {
        atom_t* a = &mol->atoms[i];
        a->pi_electrons = pi_donor(mol, a);
        a->aromatic = false;
    }
    for (int i = 0; i < mol->num_bonds; i++) mol->bonds[i].aromatic = false;
    for (int i = 0; i < mol->num_rings; i++) test_perimeter(mol, &p, i, 0, 0);
    free(counts);
    bool aromatic_bonds = false;
    for (int i = 0; i < mol->num_bonds; i++) {
        bond_t* b = &mol->bonds[i];
        if (b->aromatic) {
            b->type = BOND_AROMATIC;
            mol->atoms[b->atom1].aromatic = mol->atoms[b->atom2].aromatic = true;
        }
        aromatic_bonds |= bond_is_aromatic(b);
    }
    if (aromatic_bonds) {
        cchem_status_t status = localize_bonds(mol, false);
        if (status != CCHEM_OK) return status;
    }
    for (int i = 0; i < mol->num_atoms; i++) {
        atom_t* a = &mol->atoms[i];
        a->total_bond_order = 0;
        for (int j = 0; j < a->num_neighbors; j++)
            a->total_bond_order += bond_get_int_order(&mol->bonds[a->neighbor_bonds[j]]);
        /* A retained exocyclic double bond already accounts for this
         * electron. Only report contributions to the delocalized bonds. */
        if (!a->aromatic || (a->pi_electrons == 1 && a->total_bond_order > a->num_neighbors))
            a->pi_electrons = 0;
    }
    for (int i = 0; i < mol->num_rings; i++) {
        ring_t* r = &mol->rings[i];
        r->aromatic = true;
        for (int j = 0; j < r->size; j++)
            if (!mol->bonds[r->bonds[j]].aromatic) r->aromatic = false;
    }
    return CCHEM_OK;
}
