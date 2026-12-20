/**
 * @file invariant.c
 * @brief Atom invariant calculation for canonicalization (Morgan algorithm)
 */

#include "cchem/compat.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "cchem/canonicalizer/invariant.h"
#include "cchem/canonicalizer/stereo.h"
#include "canon_internal.h"
#include "environment.h"

/* Thread-local scratch for invariant operations (avoid malloc per call) */
#define INV_SCRATCH_MAX_ATOMS 1024
static __thread uint64_t tl_inv_scratch[INV_SCRATCH_MAX_ATOMS];
typedef struct {
    uint64_t key, previous;
    int index;
} refinement_t;
static __thread refinement_t tl_refinement[INV_SCRATCH_MAX_ATOMS];

/*
 * Initial invariant encoding (packed into 64-bit integer):
 * Bits 56-63: Number of connections (8 bits)
 * Bits 48-55: Number of attached hydrogens (8 bits)
 * Bits 40-47: Sign + formal charge (8 bits)
 * Bits 32-39: Atomic number (8 bits)
 * Bits 24-31: Mass difference from natural (8 bits)
 * Bits 16-23: Number of rings (8 bits)
 * Bits 8-15:  Aromatic flag (8 bits)
 * Bits 0-7:   Reserved
 */

uint64_t invariant_pack(const invariant_components_t* comp) {
    uint64_t inv = 0;

    inv |= ((uint64_t)(comp->num_connections & 0xFF)) << 56;
    inv |= ((uint64_t)(comp->num_h & 0xFF)) << 48;
    inv |= ((uint64_t)((comp->charge + 128) & 0xFF)) << 40;
    inv |= ((uint64_t)(comp->atomic_num & 0xFF)) << 32;
    inv |= ((uint64_t)(comp->mass & 0xFF)) << 24;
    inv |= ((uint64_t)(comp->num_rings & 0xFF)) << 16;
    inv |= ((uint64_t)(comp->aromatic ? 1 : 0)) << 8;

    return inv;
}

void invariant_unpack(uint64_t inv, invariant_components_t* comp) {
    comp->num_connections = (inv >> 56) & 0xFF;
    comp->num_h = (inv >> 48) & 0xFF;
    comp->charge = ((inv >> 40) & 0xFF) - 128;
    comp->atomic_num = (inv >> 32) & 0xFF;
    comp->mass = (inv >> 24) & 0xFF;
    comp->num_rings = (inv >> 16) & 0xFF;
    comp->aromatic = ((inv >> 8) & 0xFF) != 0;
}

uint64_t invariant_calc_atom(const molecule_t* mol, int atom_idx) {
    const atom_t* atom = molecule_get_atom_const(mol, atom_idx);
    if (!atom) return 0;

    invariant_components_t comp;

    comp.num_connections = (uint8_t)atom->num_neighbors;
    comp.num_h = (uint8_t)(atom->implicit_h_count >= 0 ? atom->implicit_h_count : 0);
    comp.charge = (int8_t)atom->charge;
    comp.atomic_num = (uint8_t)atom->element;
    comp.mass = (uint8_t)(atom->isotope > 0 ? atom->isotope : 0);
    comp.num_rings = (uint8_t)atom->ring_count;
    comp.aromatic = atom->aromatic;

    return invariant_pack(&comp);
}

cchem_status_t invariant_calc_initial(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    /* Ensure rings are computed for ring count */
    if (!mol->rings_computed) {
        cchem_status_t status = molecule_find_rings(mol);
        if (status != CCHEM_OK) return status;
    }

    /* Calculate initial invariant for each atom */
    for (int i = 0; i < mol->num_atoms; i++) {
        mol->atoms[i].invariant = invariant_calc_atom(mol, i);
    }

    return CCHEM_OK;
}

/*
 * Hash combine function for refinement.
 * Using a variant of boost::hash_combine.
 */
static uint64_t hash_combine(uint64_t seed, uint64_t value) {
    return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

/* Refinement is a multiset operation. Preserve repeated neighbors. */
static uint64_t combine_sorted(uint64_t hash, uint64_t* neighbors, int count) {
    for (int j = 1; j < count; j++) {
        uint64_t key = neighbors[j];
        int k = j;
        while (k && neighbors[k - 1] > key) {
            neighbors[k] = neighbors[k - 1];
            k--;
        }
        neighbors[k] = key;
    }
    for (int j = 0; j < count; j++) hash = hash_combine(hash, neighbors[j]);
    return hash;
}

/* SplitMix64 finalizer. Mix all packed fields into the low bits so that
 * folding identifiers modulo a power of two does not discard atom types. */
static uint64_t fingerprint_id(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static uint64_t initial_environment(const molecule_t* mol, int i) {
    const atom_t* a = &mol->atoms[i];
    int h = 0, labeled = 0;
    uint64_t isotopes[MAX_NEIGHBORS];
    for (int k = 0; k < a->num_neighbors; k++) {
        const atom_t* x = &mol->atoms[a->neighbors[k]];
        if (x->element != ELEM_H) continue;
        h++;
        if (x->isotope) isotopes[labeled++] = x->isotope;
    }
    invariant_components_t c;
    invariant_unpack(invariant_calc_atom(mol, i), &c);
    c.num_h += h;
    c.num_connections -= h;
    uint64_t key = invariant_pack(&c);
    if (a->isotope > UINT8_MAX) key = hash_combine(key, a->isotope);
    return fingerprint_id(combine_sorted(key, isotopes, labeled));
}

static uint64_t expand_environment(const molecule_t* mol, int i, const uint64_t* prev, int radius) {
    const atom_t* a = &mol->atoms[i];
    uint64_t neighbors[MAX_NEIGHBORS];
    int degree = 0;
    for (int k = 0; k < a->num_neighbors; k++) {
        int j = a->neighbors[k];
        if (mol->atoms[j].element == ELEM_H) continue;
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        int type = b->aromatic ? 4 : bond_get_int_order(b);
        neighbors[degree++] = hash_combine(prev[j], type);
    }
    return fingerprint_id(combine_sorted(hash_combine(prev[i], radius), neighbors, degree));
}

int environment_fingerprint(const molecule_t* mol, int radius, uint64_t* ids, size_t capacity,
                            uint64_t (*seed)(const molecule_t*, int)) {
    if (!mol || radius < 0 || radius > CCHEM_MAX_FP_RADIUS || !mol->rings_computed)
        return CCHEM_ERROR_INVALID_INPUT;
    int n = mol->num_atoms;
    int heavy = 0;
    for (int i = 0; i < n; i++) heavy += mol->atoms[i].element != ELEM_H;
    int count = heavy * (radius + 1);
    if (!ids || !count) return count;
    if (capacity < (size_t)count) return CCHEM_ERROR_INVALID_INPUT;

    /* Unlike canonical ranks, a fingerprint retains each radius, skips
     * explicit H vertices, distinguishes aromatic bonds, and never mutates
     * the input molecule. */
    uint64_t* work = malloc(2 * n * sizeof(*work));
    if (!work) return CCHEM_ERROR_MEMORY;
    uint64_t* prev = work;
    uint64_t* next = work + n;
    int pos = 0;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        prev[i] = ids[pos++] = seed(mol, i);
    }
    for (int r = 1; r <= radius; r++) {
        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[i];
            if (a->element == ELEM_H) continue;
            next[i] = ids[pos++] = expand_environment(mol, i, prev, r);
        }
        uint64_t* temp = next;
        next = prev;
        prev = temp;
    }
    free(work);
    return pos;
}

int molecule_circular_fingerprint(const molecule_t* mol, int radius,
                                  uint64_t* ids, size_t capacity) {
    return environment_fingerprint(mol, radius, ids, capacity, initial_environment);
}

/* A refinement may split an existing class but must never merge two
 * classes. In C1OS1 the folded neighbor keys of O and S coincide.
 * Use the previous class as a secondary key so a collision cannot make
 * the number of classes decrease and be mistaken for an allocation error. */
static int compare_refinements(const void* a, const void* b) {
    const refinement_t* x = a;
    const refinement_t* y = b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return (x->previous > y->previous) - (x->previous < y->previous);
}

static inline uint32_t bond_canon_code(const bond_t* bond) {
    if (bond->aromatic) return 4u;
    bond_type_t bt = bond_base_type(bond->type);
    return bt == BOND_AROMATIC ? 4u : (uint32_t)bt;
}

int invariant_refine_step(molecule_t* mol) {
    if (!mol || mol->num_atoms == 0) return 0;
    int n = mol->num_atoms;
    refinement_t* rows = n > INV_SCRATCH_MAX_ATOMS ? malloc(n * sizeof(*rows)) : tl_refinement;
    if (!rows) return -1;

    int before = invariant_count_distinct(mol);
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        uint64_t neighbors[MAX_NEIGHBORS];
        for (int j = 0; j < a->num_neighbors; j++) {
            const bond_t* bond = &mol->bonds[a->neighbor_bonds[j]];
            uint64_t label = mol->atoms[a->neighbors[j]].invariant;
            neighbors[j] = hash_combine(label, bond_canon_code(bond));
        }
        rows[i] = (refinement_t){
            .key = combine_sorted(a->invariant, neighbors, a->num_neighbors),
            .previous = a->invariant, .index = i
        };
    }
    qsort(rows, n, sizeof(*rows), compare_refinements);
    int classes = 0;
    bool collision = false;
    for (int i = 0; i < n; i++) {
        if (i == 0 || compare_refinements(&rows[i - 1], &rows[i])) {
            classes++;
            if (i && rows[i - 1].key == rows[i].key) collision = true;
        }
        mol->atoms[rows[i].index].invariant = classes;
    }
    /* Preserve the established traversal order in subsequent iterations
     * when the folded keys themselves can represent the partition. */
    if (!collision)
        for (int i = 0; i < n; i++) mol->atoms[rows[i].index].invariant = rows[i].key;
    if (rows != tl_refinement) free(rows);
    return classes - before;
}

cchem_status_t invariant_refine(molecule_t* mol, int max_iterations) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    if (max_iterations <= 0) {
        max_iterations = mol->num_atoms;  /* Default: at most n iterations */
    }

    /* Iterate until no change or max iterations */
    for (int iter = 0; iter < max_iterations; iter++) {
        int change = invariant_refine_step(mol);

        if (change < 0) {
            return CCHEM_ERROR_MEMORY;
        }

        /* Stop if no improvement in distinguishing power */
        if (change == 0) {
            break;
        }

        /* Stop if all atoms are unique */
        if (invariant_all_unique(mol)) {
            break;
        }
    }

    return CCHEM_OK;
}

/* Comparison function for sorting */
typedef struct {
    int index;
    uint64_t invariant;
} inv_pair_t;

/* Comparison for descending order (higher invariant = lower rank) */
static int inv_pair_compare_desc(const void* a, const void* b) {
    const inv_pair_t* pa = (const inv_pair_t*)a;
    const inv_pair_t* pb = (const inv_pair_t*)b;

    if (pa->invariant > pb->invariant) return -1;
    if (pa->invariant < pb->invariant) return 1;
    return 0;
}

cchem_status_t invariant_to_ranks(molecule_t* mol) {
    if (!mol || mol->num_atoms == 0) return CCHEM_ERROR_INVALID_INPUT;

    /* Create pairs of (index, invariant) */
    inv_pair_t* pairs = (inv_pair_t*)calloc(mol->num_atoms, sizeof(inv_pair_t));
    if (!pairs) return CCHEM_ERROR_MEMORY;

    for (int i = 0; i < mol->num_atoms; i++) {
        pairs[i].index = i;
        pairs[i].invariant = mol->atoms[i].invariant;
    }

    /* Sort by invariant (descending - higher invariant = lower rank) */
    qsort(pairs, mol->num_atoms, sizeof(inv_pair_t), inv_pair_compare_desc);

    /* Assign ranks (equal invariants get same rank) */
    int current_rank = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (i > 0 && pairs[i].invariant != pairs[i - 1].invariant) {
            current_rank = i;
        }
        mol->atoms[pairs[i].index].canon_rank = current_rank;
    }

    free(pairs);
    return CCHEM_OK;
}

/* Comparison for qsort */
static int uint64_compare(const void* a, const void* b) {
    uint64_t va = *(const uint64_t*)a;
    uint64_t vb = *(const uint64_t*)b;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
}

int environment_classes(const molecule_t* mol, uint64_t* classes) {
    return environment_classes_tagged(mol, classes, NULL);
}

int environment_classes_tagged(const molecule_t* mol, uint64_t* classes,
                               const uint64_t* tags) {
    if (!mol || !classes) return CCHEM_ERROR_INVALID_INPUT;
    int n = mol->num_atoms;
    uint64_t* scratch = malloc(2 * n * sizeof(*scratch));
    if (!scratch) return CCHEM_ERROR_MEMORY;
    uint64_t* current = classes;
    uint64_t* next = scratch;
    uint64_t* sorted = scratch + n;
    int count = 0;
    for (int radius = 0; radius <= n; radius++) {
        int t = 0;
        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[i];
            if (a->element == ELEM_H) continue;
            uint64_t key = radius ? expand_environment(mol, i, current, radius)
                                  : initial_environment(mol, i);
            if (!radius && tags && tags[i]) key = hash_combine(key, tags[i]);
            sorted[t++] = next[i] = key;
        }
        uint64_t* swap = current;
        current = next;
        next = swap;
        qsort(sorted, t, sizeof(*sorted), uint64_compare);
        int previous = count;
        count = t > 0;
        for (int i = 1; i < t; i++) count += sorted[i] != sorted[i-1];
        if (count == previous || count == t) break;
    }
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        classes[i] = a->element == ELEM_H ? (uint64_t)a->isotope : current[i];
    }
    free(scratch);
    return count;
}

int invariant_count_distinct(const molecule_t* mol) {
    if (!mol || mol->num_atoms == 0) return 0;

    int n = mol->num_atoms;

    /* Use thread-local scratch for small molecules, heap for large */
    uint64_t* sorted;
    bool use_heap = (n > INV_SCRATCH_MAX_ATOMS);

    if (use_heap) {
        sorted = (uint64_t*)malloc(n * sizeof(uint64_t));
        if (!sorted) return 0;
    } else {
        sorted = tl_inv_scratch;
    }

    /* Copy invariants */
    for (int i = 0; i < n; i++) {
        sorted[i] = mol->atoms[i].invariant;
    }

    /* Sort O(n log n) */
    qsort(sorted, n, sizeof(uint64_t), uint64_compare);

    /* Count distinct in O(n) */
    int count = 1;
    for (int i = 1; i < n; i++) {
        if (sorted[i] != sorted[i - 1]) {
            count++;
        }
    }

    if (use_heap) {
        free(sorted);
    }

    return count;
}

bool invariant_all_unique(const molecule_t* mol) {
    if (!mol) return false;
    return invariant_count_distinct(mol) == mol->num_atoms;
}

/* ============================================================================
 * Collision-free 1-WL partition refinement, stereo refinement, and iterative
 * symmetry tie-breaking (Weininger / McKay / RDKit Canon style)
 * ============================================================================ */

#define CANON_STACK_ATOMS 256

typedef struct {
    int atom;
    uint64_t key;
    int atom_class;
} init_entry_t;

typedef struct {
    int atom;
    int deg;
    uint32_t nbr[MAX_NEIGHBORS];
} wl_sig_t;

typedef struct {
    int u, v;
    int un[2], nu;
    int vn[2], nv;
    int rel; /* +1 = CIS (un[0], vn[0]), -1 = TRANS */
} canon_ez_t;

typedef struct {
    int* order;
    int* rank;
    int* class_size;
    int num_classes;
} part_state_t;

static int init_entry_cmp(const void* a, const void* b) {
    const init_entry_t* x = (const init_entry_t*)a;
    const init_entry_t* y = (const init_entry_t*)b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    if (x->atom_class != y->atom_class) return x->atom_class < y->atom_class ? -1 : 1;
    return 0;
}

static inline int wl_sig_cmp_inline(const wl_sig_t* x, const wl_sig_t* y) {
    if (x->deg != y->deg) return x->deg - y->deg;
    for (int i = 0; i < x->deg; i++) {
        if (x->nbr[i] != y->nbr[i]) return x->nbr[i] < y->nbr[i] ? -1 : 1;
    }
    return 0;
}

static int wl_sig_cmp(const void* a, const void* b) {
    return wl_sig_cmp_inline((const wl_sig_t*)a, (const wl_sig_t*)b);
}

static uint64_t canon_initial_key(const atom_t* a, int min_r, int max_r,
                                  const canon_options_t* opts) {
    uint64_t deg = (uint64_t)(a->num_neighbors < 15 ? a->num_neighbors : 15);
    uint64_t z   = (uint64_t)(a->element & 0x7F);
    uint64_t ar  = (uint64_t)(a->aromatic ? 1 : 0);
    uint64_t rc  = (uint64_t)(a->ring_count < 63 ? a->ring_count : 63);
    uint64_t mr  = (uint64_t)(min_r < 63 ? min_r : 63);
    uint64_t xr  = (uint64_t)(max_r < 63 ? max_r : 63);
    uint64_t h   = (uint64_t)(a->implicit_h_count > 0 ? (a->implicit_h_count < 15 ? a->implicit_h_count : 15) : 0);
    uint64_t chg = (uint64_t)((opts->use_charges ? (a->charge + 32) : 32) & 0x3F);
    uint64_t iso = (uint64_t)((opts->use_isotopes && a->isotope > 0) ? (a->isotope & 0x3FF) : 0);
    uint64_t cls = (uint64_t)((!opts->remove_atom_maps && a->atom_class > 0) ? (a->atom_class & 0xFF) : 0);
    return (deg << 60) | (z << 53) | (ar << 52) | (rc << 46) | (mr << 40) |
           (xr << 34) | (h << 30) | (chg << 24) | (iso << 14) | cls;
}

/* Exact collision-free 1-WL partition refinement. Only visits classes of size > 1. */
static void refine_wl(const molecule_t* mol, part_state_t* st,
                      int* prev_rank, wl_sig_t* sigs) {
    int n = mol->num_atoms;
    while (st->num_classes < n) {
        bool changed = false;
        memcpy(prev_rank, st->rank, (size_t)n * sizeof(int));

        for (int r = 0; r < n; ) {
            int sz = st->class_size[r];
            if (sz <= 1) {
                r += 1;
                continue;
            }
            for (int k = 0; k < sz; k++) {
                int idx = st->order[r + k];
                const atom_t* a = &mol->atoms[idx];
                int deg = a->num_neighbors;
                sigs[k].atom = idx;
                sigs[k].deg = deg;
                uint32_t* nbr = sigs[k].nbr;
                for (int j = 0; j < deg; j++) {
                    const bond_t* b = &mol->bonds[a->neighbor_bonds[j]];
                    uint32_t code = ((uint32_t)prev_rank[a->neighbors[j]] << 3) | bond_canon_code(b);
                    int p = j;
                    while (p > 0 && nbr[p - 1] > code) {
                        nbr[p] = nbr[p - 1];
                        p--;
                    }
                    nbr[p] = code;
                }
            }

            if (sz <= 16) {
                for (int k = 1; k < sz; k++) {
                    wl_sig_t tmp = sigs[k];
                    int j = k;
                    while (j > 0 && wl_sig_cmp_inline(&sigs[j - 1], &tmp) > 0) {
                        sigs[j] = sigs[j - 1];
                        j--;
                    }
                    sigs[j] = tmp;
                }
            } else {
                qsort(sigs, (size_t)sz, sizeof(wl_sig_t), wl_sig_cmp);
            }

            /* Scan sorted signatures to split class [r, r + sz) */
            int sub_start = 0;
            int splits = 0;
            for (int k = 0; k < sz; k++) {
                st->order[r + k] = sigs[k].atom;
                if (k > 0 && wl_sig_cmp_inline(&sigs[k - 1], &sigs[k]) != 0) {
                    int sub_len = k - sub_start;
                    int class_r = r + sub_start;
                    st->class_size[class_r] = sub_len;
                    for (int q = sub_start; q < k; q++) st->rank[sigs[q].atom] = class_r;
                    sub_start = k;
                    splits++;
                }
            }
            if (splits > 0) {
                int sub_len = sz - sub_start;
                int class_r = r + sub_start;
                st->class_size[class_r] = sub_len;
                for (int q = sub_start; q < sz; q++) st->rank[sigs[q].atom] = class_r;
                st->num_classes += splits;
                changed = true;
            }
            r += sz;
        }
        if (!changed) break;
    }
}

/* Compute rank-ordered tetrahedral chirality if all neighbors currently have distinct ranks.
 * Returns 1 (CW/TH1), 2 (CCW/TH2), or 0 (unresolved or invalid). */
static int chiral_rank_code(const molecule_t* mol, int atom_idx, const int* rank) {
    const atom_t* a = &mol->atoms[atom_idx];
    int deg = a->num_neighbors + a->implicit_h_count;
    if (deg < 3 || deg > 4 || a->implicit_h_count > 1) return 0;

    int nbrs[4];
    int nrank[4];
    int count = 0;
    if (a->implicit_h_count) {
        nbrs[count] = -1;
        nrank[count] = -1;
        count++;
    }
    for (int j = 0; j < a->num_neighbors; j++) {
        int nb = a->neighbors[j];
        int nr = rank[nb];
        int p = count++;
        while (p > 0 && nrank[p - 1] > nr) {
            nrank[p] = nrank[p - 1];
            nbrs[p] = nbrs[p - 1];
            p--;
        }
        nrank[p] = nr;
        nbrs[p] = nb;
    }
    for (int j = 1; j < count; j++) {
        if (nrank[j] == nrank[j - 1]) return 0; /* Tied neighbors */
    }
    chirality_t ch = stereo_calc_chirality(mol, atom_idx, nbrs, count);
    if (ch == CHIRALITY_CW || ch == CHIRALITY_TH1) return 1;
    if (ch == CHIRALITY_CCW || ch == CHIRALITY_TH2) return 2;
    return 0;
}

typedef struct {
    const int* chiral_atoms;
    int num_chiral;
    const canon_ez_t* ez_bonds;
    int num_ez;
} stereo_meta_t;

/* Refine classes using resolved chiralities and E/Z parities, alternating with 1-WL. */
static void refine_stereo(const molecule_t* mol, part_state_t* st,
                          const stereo_meta_t* sm,
                          int* prev_rank, wl_sig_t* sigs, uint32_t* stag) {
    if (sm->num_chiral == 0 && sm->num_ez == 0) return;
    int n = mol->num_atoms;

    while (st->num_classes < n) {
        memset(stag, 0, (size_t)n * sizeof(uint32_t));

        for (int k = 0; k < sm->num_chiral; k++) {
            int ci = sm->chiral_atoms[k];
            int code = chiral_rank_code(mol, ci, st->rank);
            if (code) stag[ci] |= (uint32_t)code;
        }
        for (int k = 0; k < sm->num_ez; k++) {
            const canon_ez_t* ez = &sm->ez_bonds[k];
            if (ez->nu == 2 && st->rank[ez->un[0]] == st->rank[ez->un[1]]) continue;
            if (ez->nv == 2 && st->rank[ez->vn[0]] == st->rank[ez->vn[1]]) continue;
            int ru = (ez->nu == 2 && st->rank[ez->un[1]] < st->rank[ez->un[0]]) ? ez->un[1] : ez->un[0];
            int rv = (ez->nv == 2 && st->rank[ez->vn[1]] < st->rank[ez->vn[0]]) ? ez->vn[1] : ez->vn[0];
            int rel = ez->rel * (ru == ez->un[0] ? 1 : -1) * (rv == ez->vn[0] ? 1 : -1);
            uint32_t bit = (rel > 0) ? 4u : 8u;
            stag[ez->u] |= bit;
            stag[ez->v] |= bit;
        }

        bool changed = false;
        for (int r = 0; r < n; ) {
            int sz = st->class_size[r];
            if (sz <= 1) {
                r += 1;
                continue;
            }
            uint32_t first = stag[st->order[r]];
            bool varies = false;
            for (int k = 1; k < sz; k++) {
                if (stag[st->order[r + k]] != first) {
                    varies = true;
                    break;
                }
            }
            if (varies) {
                /* Insertion sort class [r, r + sz) by stag ascending */
                for (int k = 1; k < sz; k++) {
                    int atom = st->order[r + k];
                    uint32_t key = stag[atom];
                    int j = k;
                    while (j > 0 && stag[st->order[r + j - 1]] > key) {
                        st->order[r + j] = st->order[r + j - 1];
                        j--;
                    }
                    st->order[r + j] = atom;
                }
                int sub_start = 0;
                int splits = 0;
                for (int k = 1; k < sz; k++) {
                    if (stag[st->order[r + k]] != stag[st->order[r + k - 1]]) {
                        int class_r = r + sub_start;
                        st->class_size[class_r] = k - sub_start;
                        for (int q = sub_start; q < k; q++) st->rank[st->order[r + q]] = class_r;
                        sub_start = k;
                        splits++;
                    }
                }
                if (splits > 0) {
                    int class_r = r + sub_start;
                    st->class_size[class_r] = sz - sub_start;
                    for (int q = sub_start; q < sz; q++) st->rank[st->order[r + q]] = class_r;
                    st->num_classes += splits;
                    changed = true;
                }
            }
            r += sz;
        }

        if (!changed) break;
        refine_wl(mol, st, prev_rank, sigs);
    }
}

static bool has_unresolved_chiral(const molecule_t* mol, const stereo_meta_t* sm, const int* rank) {
    for (int k = 0; k < sm->num_chiral; k++) {
        if (chiral_rank_code(mol, sm->chiral_atoms[k], rank) == 0) return true;
    }
    return false;
}

static void split_singleton(part_state_t* st, int r, int pick_offset) {
    int sz = st->class_size[r];
    if (pick_offset > 0) {
        int tmp = st->order[r];
        st->order[r] = st->order[r + pick_offset];
        st->order[r + pick_offset] = tmp;
    }
    st->class_size[r] = 1;
    st->rank[st->order[r]] = r;
    st->class_size[r + 1] = sz - 1;
    for (int k = 1; k < sz; k++) st->rank[st->order[r + k]] = r + 1;
    st->num_classes++;
}

static int first_tied_class(const part_state_t* st, int n) {
    for (int r = 0; r < n; ) {
        if (st->class_size[r] > 1) return r;
        r += 1;
    }
    return -1;
}

/* Finish all remaining ties greedily (fast path for non-stereo or already-resolved stereo). */
static void finish_ties_fast(const molecule_t* mol, part_state_t* st,
                             const stereo_meta_t* sm,
                             int* prev_rank, wl_sig_t* sigs, uint32_t* stag) {
    int n = mol->num_atoms;
    while (st->num_classes < n) {
        int r = first_tied_class(st, n);
        if (r < 0) break;
        split_singleton(st, r, 0);
        refine_wl(mol, st, prev_rank, sigs);
        if (sm->num_chiral > 0 || sm->num_ez > 0) {
            refine_stereo(mol, st, sm, prev_rank, sigs, stag);
        }
    }
}

/* Compare two fully-ranked states by their canonical stereo signature (chiral centers in rank order).
 * Returns <0 if a is lexicographically smaller than b, >0 if larger, 0 if equal. */
static int compare_stereo_states(const molecule_t* mol, const stereo_meta_t* sm,
                                 const part_state_t* a, const part_state_t* b) {
    int n = mol->num_atoms;
    for (int p = 0; p < n; p++) {
        int aa = a->order[p], bb = b->order[p];
        int ca = (mol->atoms[aa].chirality != CHIRALITY_NONE) ? chiral_rank_code(mol, aa, a->rank) : 0;
        int cb = (mol->atoms[bb].chirality != CHIRALITY_NONE) ? chiral_rank_code(mol, bb, b->rank) : 0;
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    (void)sm;
    return 0;
}

/* Find the lowest-rank tied class containing a neighbor of an unresolved chiral center,
 * falling back to the lowest-rank tied class overall. Always permutation-invariant. */
static int first_chiral_tied_class(const molecule_t* mol, const stereo_meta_t* sm,
                                   const part_state_t* st) {
    int n = mol->num_atoms;
    int best_r = -1;
    for (int k = 0; k < sm->num_chiral; k++) {
        int ci = sm->chiral_atoms[k];
        if (chiral_rank_code(mol, ci, st->rank) != 0) continue;
        const atom_t* a = &mol->atoms[ci];
        for (int j = 0; j < a->num_neighbors; j++) {
            int r = st->rank[a->neighbors[j]];
            if (st->class_size[r] > 1 && (best_r < 0 || r < best_r)) {
                best_r = r;
            }
        }
    }
    return best_r >= 0 ? best_r : first_tied_class(st, n);
}

/* Stereo-consistent symmetry tie-breaking: tries candidates in the first chiral-relevant
 * tied class when unresolved chiral centers exist, selecting the canonical orientation with
 * lexicographically smallest chiral signature. Bounded recursion guarantees fast runtime. */
static void break_ties_stereo(const molecule_t* mol, part_state_t* st,
                              const stereo_meta_t* sm,
                              int* prev_rank, wl_sig_t* sigs, uint32_t* stag,
                              int depth, int* budget) {
    int n = mol->num_atoms;
    if (st->num_classes >= n) return;
    if (!has_unresolved_chiral(mol, sm, st->rank) || depth >= 6 || *budget <= 0) {
        finish_ties_fast(mol, st, sm, prev_rank, sigs, stag);
        return;
    }

    int r = first_chiral_tied_class(mol, sm, st);
    if (r < 0) return;
    int sz = st->class_size[r];
    if (sz > 8) {
        split_singleton(st, r, 0);
        refine_wl(mol, st, prev_rank, sigs);
        refine_stereo(mol, st, sm, prev_rank, sigs, stag);
        break_ties_stereo(mol, st, sm, prev_rank, sigs, stag, depth + 1, budget);
        return;
    }

    int* buf = (int*)malloc((size_t)n * 6 * sizeof(int));
    if (!buf) {
        finish_ties_fast(mol, st, sm, prev_rank, sigs, stag);
        return;
    }
    part_state_t best = {buf, buf + n, buf + 2 * n, 0};
    part_state_t cand = {buf + 3 * n, buf + 4 * n, buf + 5 * n, 0};
    bool has_best = false;

    for (int c = 0; c < sz && *budget > 0; c++) {
        (*budget)--;
        memcpy(cand.order, st->order, (size_t)n * sizeof(int));
        memcpy(cand.rank, st->rank, (size_t)n * sizeof(int));
        memcpy(cand.class_size, st->class_size, (size_t)n * sizeof(int));
        cand.num_classes = st->num_classes;

        split_singleton(&cand, r, c);
        refine_wl(mol, &cand, prev_rank, sigs);
        refine_stereo(mol, &cand, sm, prev_rank, sigs, stag);
        break_ties_stereo(mol, &cand, sm, prev_rank, sigs, stag, depth + 1, budget);

        if (!has_best || compare_stereo_states(mol, sm, &cand, &best) < 0) {
            memcpy(best.order, cand.order, (size_t)n * sizeof(int));
            memcpy(best.rank, cand.rank, (size_t)n * sizeof(int));
            memcpy(best.class_size, cand.class_size, (size_t)n * sizeof(int));
            best.num_classes = cand.num_classes;
            has_best = true;
        }
    }

    if (has_best) {
        memcpy(st->order, best.order, (size_t)n * sizeof(int));
        memcpy(st->rank, best.rank, (size_t)n * sizeof(int));
        memcpy(st->class_size, best.class_size, (size_t)n * sizeof(int));
        st->num_classes = best.num_classes;
    } else {
        finish_ties_fast(mol, st, sm, prev_rank, sigs, stag);
    }
    free(buf);
}

cchem_status_t canon_rank_atoms_internal(molecule_t* mol,
                                         const canon_options_t* options,
                                         int* sym_classes) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    int n = mol->num_atoms;
    if (n <= 0) {
        mol->is_canonical = true;
        return CCHEM_OK;
    }

    if (!mol->rings_computed) {
        cchem_status_t st = molecule_find_rings(mol);
        if (st != CCHEM_OK) return st;
    }

    if (!mol->canon_order) {
        mol->canon_order = (int*)malloc((size_t)n * sizeof(int));
        if (!mol->canon_order) return CCHEM_ERROR_MEMORY;
    }

    if (n == 1) {
        mol->atoms[0].canon_rank = 0;
        mol->canon_order[0] = 0;
        if (sym_classes) sym_classes[0] = 0;
        mol->is_canonical = true;
        return CCHEM_OK;
    }

    canon_options_t opts = options ? *options : CANON_OPTIONS_DEFAULT;
    bool use_stereo = opts.preserve_stereo && opts.use_isomeric;

    /* Stack buffers for common molecules (<= 256 atoms) to avoid heap churn */
    int s_order[CANON_STACK_ATOMS];
    int s_rank[CANON_STACK_ATOMS];
    int s_csize[CANON_STACK_ATOMS];
    int s_prev[CANON_STACK_ATOMS];
    uint32_t s_stag[CANON_STACK_ATOMS];
    init_entry_t s_init[CANON_STACK_ATOMS];
    wl_sig_t s_sigs[CANON_STACK_ATOMS];
    int s_chiral[CANON_STACK_ATOMS];
    canon_ez_t s_ez[CANON_STACK_ATOMS];

    int* order = s_order;
    int* rank = s_rank;
    int* class_size = s_csize;
    int* prev_rank = s_prev;
    uint32_t* stag = s_stag;
    init_entry_t* init = s_init;
    wl_sig_t* sigs = s_sigs;
    int* chiral_atoms = s_chiral;
    canon_ez_t* ez_bonds = s_ez;
    void* heap_block = NULL;
    canon_ez_t* ez_heap = NULL;

    if (n > CANON_STACK_ATOMS) {
        size_t sz_ints = (size_t)n * 5 * sizeof(int);
        size_t sz_stag = (size_t)n * sizeof(uint32_t);
        size_t sz_init = (size_t)n * sizeof(init_entry_t);
        size_t sz_sigs = (size_t)n * sizeof(wl_sig_t);
        heap_block = malloc(sz_ints + sz_stag + sz_init + sz_sigs + 64);
        if (!heap_block) return CCHEM_ERROR_MEMORY;
        char* ptr = (char*)heap_block;
        order = (int*)ptr; ptr += (size_t)n * sizeof(int);
        rank = (int*)ptr; ptr += (size_t)n * sizeof(int);
        class_size = (int*)ptr; ptr += (size_t)n * sizeof(int);
        prev_rank = (int*)ptr; ptr += (size_t)n * sizeof(int);
        chiral_atoms = (int*)ptr; ptr += (size_t)n * sizeof(int);
        stag = (uint32_t*)ptr; ptr += sz_stag;
        /* Align pointer to 8 bytes */
        ptr = (char*)(((uintptr_t)ptr + 7u) & ~(uintptr_t)7u);
        init = (init_entry_t*)ptr; ptr += sz_init;
        sigs = (wl_sig_t*)ptr;
    }

    /* Collect stereo metadata only when stereo is enabled and present */
    int num_chiral = 0;
    int num_ez = 0;
    if (use_stereo) {
        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[i];
            if (a->chirality != CHIRALITY_NONE && a->implicit_h_count <= 1 &&
                a->num_neighbors + a->implicit_h_count <= 4 &&
                a->num_neighbors + a->implicit_h_count == a->num_stereo_neighbors + a->implicit_h_count) {
                chiral_atoms[num_chiral++] = i;
            }
        }
        bool has_dir_bond = false;
        for (int b = 0; b < mol->num_bonds; b++) {
            if (bond_is_stereo(mol->bonds[b].stereo_type) || bond_is_stereo(mol->bonds[b].type)) {
                has_dir_bond = true;
                break;
            }
        }
        if (has_dir_bond) {
            if (mol->num_bonds > CANON_STACK_ATOMS) {
                ez_heap = (canon_ez_t*)malloc((size_t)mol->num_bonds * sizeof(canon_ez_t));
                if (!ez_heap) {
                    free(heap_block);
                    return CCHEM_ERROR_MEMORY;
                }
                ez_bonds = ez_heap;
            }
            for (int b = 0; b < mol->num_bonds; b++) {
                const bond_t* bond = &mol->bonds[b];
                if (bond->type != BOND_DOUBLE) continue;
                int u = bond->atom1, v = bond->atom2;
                const atom_t* au = &mol->atoms[u];
                const atom_t* av = &mol->atoms[v];
                int un[2], nu = 0, vn[2], nv = 0;
                for (int j = 0; j < au->num_neighbors && nu < 2; j++) {
                    int nb = au->neighbors[j];
                    if (nb == v) continue;
                    bond_type_t sbt = bond_base_type(mol->bonds[au->neighbor_bonds[j]].type);
                    if (sbt != BOND_DOUBLE && sbt != BOND_TRIPLE) un[nu++] = nb;
                }
                for (int j = 0; j < av->num_neighbors && nv < 2; j++) {
                    int nb = av->neighbors[j];
                    if (nb == u) continue;
                    bond_type_t sbt = bond_base_type(mol->bonds[av->neighbor_bonds[j]].type);
                    if (sbt != BOND_DOUBLE && sbt != BOND_TRIPLE) vn[nv++] = nb;
                }
                if (nu < 1 || nv < 1) continue;
                stereo_ez_t ez = stereo_calc_ez(mol, b, un[0], vn[0]);
                if (ez != STEREO_NONE) {
                    ez_bonds[num_ez++] = (canon_ez_t){
                        .u = u, .v = v,
                        .un = {un[0], nu > 1 ? un[1] : -1}, .nu = nu,
                        .vn = {vn[0], nv > 1 ? vn[1] : -1}, .nv = nv,
                        .rel = (ez == STEREO_CIS) ? 1 : -1
                    };
                }
            }
        }
    }

    /* Step 1: Initial partition (include smallest & largest ring sizes per atom) */
    uint8_t s_minr[CANON_STACK_ATOMS], s_maxr[CANON_STACK_ATOMS];
    uint8_t* min_r = (n <= CANON_STACK_ATOMS) ? s_minr : (uint8_t*)calloc((size_t)n, 1);
    uint8_t* max_r = (n <= CANON_STACK_ATOMS) ? s_maxr : (uint8_t*)calloc((size_t)n, 1);
    if (!min_r || !max_r) {
        if (min_r != s_minr) free(min_r);
        if (max_r != s_maxr) free(max_r);
        free(ez_heap);
        free(heap_block);
        return CCHEM_ERROR_MEMORY;
    }
    if (n <= CANON_STACK_ATOMS) {
        memset(min_r, 0, (size_t)n);
        memset(max_r, 0, (size_t)n);
    }
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        uint8_t sz = (uint8_t)(ring->size < 63 ? ring->size : 63);
        for (int k = 0; k < ring->size; k++) {
            int ai = ring->atoms[k];
            if (min_r[ai] == 0 || sz < min_r[ai]) min_r[ai] = sz;
            if (sz > max_r[ai]) max_r[ai] = sz;
        }
    }
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        init[i].atom = i;
        init[i].key = canon_initial_key(a, min_r[i], max_r[i], &opts);
        init[i].atom_class = opts.remove_atom_maps ? 0 : a->atom_class;
    }
    if (min_r != s_minr) free(min_r);
    if (max_r != s_maxr) free(max_r);
    if (n <= 24) {
        for (int i = 1; i < n; i++) {
            init_entry_t tmp = init[i];
            int j = i;
            while (j > 0 && init_entry_cmp(&init[j - 1], &tmp) > 0) {
                init[j] = init[j - 1];
                j--;
            }
            init[j] = tmp;
        }
    } else {
        qsort(init, (size_t)n, sizeof(init_entry_t), init_entry_cmp);
    }

    part_state_t st = {order, rank, class_size, 0};
    int sub_start = 0;
    for (int i = 0; i < n; i++) {
        order[i] = init[i].atom;
        if (i > 0 && init_entry_cmp(&init[i - 1], &init[i]) != 0) {
            class_size[sub_start] = i - sub_start;
            for (int q = sub_start; q < i; q++) rank[order[q]] = sub_start;
            st.num_classes++;
            sub_start = i;
        }
    }
    class_size[sub_start] = n - sub_start;
    for (int q = sub_start; q < n; q++) rank[order[q]] = sub_start;
    st.num_classes++;

    /* Step 2: 1-WL + stereo-aware refinement */
    stereo_meta_t sm = {chiral_atoms, num_chiral, ez_bonds, num_ez};
    refine_wl(mol, &st, prev_rank, sigs);
    if (num_chiral > 0 || num_ez > 0) {
        refine_stereo(mol, &st, &sm, prev_rank, sigs, stag);
    }

    /* Save true pre-tiebreak symmetry classes before breaking remaining symmetries */
    if (sym_classes) {
        memcpy(sym_classes, st.rank, (size_t)n * sizeof(int));
    }

    /* Step 3: Iterative symmetry tie-breaking */
    if (st.num_classes < n) {
        if (num_chiral > 0 && has_unresolved_chiral(mol, &sm, st.rank)) {
            int budget = 32;
            break_ties_stereo(mol, &st, &sm, prev_rank, sigs, stag, 0, &budget);
        } else {
            finish_ties_fast(mol, &st, &sm, prev_rank, sigs, stag);
        }
    }

    /* Commit final unique ranks and canonical order */
    for (int i = 0; i < n; i++) {
        int a = st.order[i];
        mol->canon_order[i] = a;
        mol->atoms[a].canon_rank = i;
    }
    mol->is_canonical = true;

    free(ez_heap);
    free(heap_block);
    return CCHEM_OK;
}

cchem_status_t invariant_break_ties(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    return canon_rank_atoms_internal(mol, NULL, NULL);
}
