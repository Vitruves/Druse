/* Symmetrized smallest rings. A cycle that contains a shortcut splits
 * into shorter cycles. Hence any relevant cycle consists of two shortest
 * paths from its lowest-index atom, meeting at an opposite vertex (even)
 * or an opposite bond (odd). Keep all equally short alternatives. */
#include <stdlib.h>
#include <string.h>
#include "cchem/canonicalizer/ring_finder.h"

typedef struct {
    int distance, queue;
    unsigned branches;
} bfs_node_t;

static cchem_status_t add_candidate(molecule_t* mol, const int* path, int n) {
    /* The number of shortest paths in a graph can be exponential. */
    if (mol->num_rings >= MAX_RINGS * MAX_RING_SIZE) return CCHEM_ERROR_RING_CLOSURE;
    if (mol->num_rings == mol->rings_capacity) {
        int capacity = 2 * mol->rings_capacity;
        ring_t* rings = realloc(mol->rings, capacity * sizeof(*rings));
        if (!rings) return CCHEM_ERROR_MEMORY;
        mol->rings = rings;
        mol->rings_capacity = capacity;
    }
    ring_t* r = &mol->rings[mol->num_rings++];
    r->size = n;
    memcpy(r->atoms, path, n * sizeof(int));
    for (int k = 0; k < n; k++)
        r->bonds[k] = molecule_get_bond_index(mol, path[k], path[(k + 1) % n]);
    return CCHEM_OK;
}

/* Walk both arms back one level at a time. Two paths can intersect
 * only at the same level. Branch masks prune paths that must meet before
 * the root. Recursion depth is bounded by MAX_RING_SIZE / 2. */
static cchem_status_t close_cycle(molecule_t* mol, const bfs_node_t* v,
                                  int left, int right, int* path, int n) {
    unsigned mask = v[left].branches | v[right].branches;
    if (left == right || !v[left].branches || !v[right].branches || !(mask & (mask - 1)))
        return CCHEM_OK;
    int d = v[left].distance;
    path[d] = left;
    path[n - d] = right;
    if (d == 1) return add_candidate(mol, path, n);
    const atom_t* a = &mol->atoms[left];
    const atom_t* b = &mol->atoms[right];
    for (int i = 0; i < a->num_neighbors; i++) {
        int x = a->neighbors[i];
        if (v[x].distance != d - 1) continue;
        for (int j = 0; j < b->num_neighbors; j++) {
            int y = b->neighbors[j];
            if (v[y].distance != d - 1) continue;
            cchem_status_t status = close_cycle(mol, v, x, y, path, n);
            if (status != CCHEM_OK) return status;
        }
    }
    return CCHEM_OK;
}

static cchem_status_t candidates_from(molecule_t* mol, int root, bfs_node_t* v) {
    for (int i = 0; i < mol->num_atoms; i++) {
        v[i].distance = -1;
        v[i].branches = 0;
    }
    v[root].distance = 0;
    v[0].queue = root;
    int head = 0, tail = 1;
    while (head < tail) {
        int i = v[head++].queue;
        if (v[i].distance >= MAX_RING_SIZE / 2) continue;
        const atom_t* a = &mol->atoms[i];
        for (int k = 0; k < a->num_neighbors; k++) {
            int j = a->neighbors[k];
            if (mol->atoms[j].num_neighbors < 2) continue;
            if (v[j].distance == -1) {
                v[j].distance = v[i].distance + 1;
                v[tail++].queue = j;
            }
            if (j > root && v[j].distance == v[i].distance + 1)
                v[j].branches |= i == root ? 1u << k : v[i].branches;
        }
    }
    int path[MAX_RING_SIZE] = {root};
    for (int k = 1; k < tail; k++) {
        int i = v[k].queue;
        int d = v[i].distance;
        if (!v[i].branches) continue;
        const atom_t* a = &mol->atoms[i];
        for (int j = 0; j < a->num_neighbors; j++) {
            int x = a->neighbors[j];
            if (v[x].distance == d && i < x && 2 * d + 1 <= MAX_RING_SIZE) {
                cchem_status_t status = close_cycle(mol, v, i, x, path, 2 * d + 1);
                if (status != CCHEM_OK) return status;
            }
            if (d < 2 || v[x].distance != d - 1) continue;
            for (int m = 0; m < j; m++) {
                int y = a->neighbors[m];
                if (v[y].distance != d - 1) continue;
                path[d] = i;
                cchem_status_t status = close_cycle(mol, v, x, y, path, 2 * d);
                if (status != CCHEM_OK) return status;
            }
        }
    }
    return CCHEM_OK;
}

static int by_size(const void* lhs, const void* rhs) {
    const ring_t* a = lhs;
    const ring_t* b = rhs;
    return a->size - b->size;
}

/* Gaussian elimination over GF(2) on bond-incidence vectors. The first
 * pivot of the same size already proves independence from shorter rings. */
static cchem_status_t select_rings(molecule_t* mol, int rank) {
    int words = (mol->num_bonds + 63) / 64;
    uint64_t* basis = calloc((size_t)(rank + 1) * words, sizeof(*basis));
    int* pivot = calloc(mol->num_bonds, sizeof(*pivot));
    int* length = calloc(rank + 1, sizeof(*length));
    if (!basis || !pivot || !length) {
        free(basis);
        free(pivot);
        free(length);
        return CCHEM_ERROR_MEMORY;
    }
    qsort(mol->rings, mol->num_rings, sizeof(*mol->rings), by_size);
    int kept = 0, dim = 0;
    for (int k = 0; k < mol->num_rings; k++) {
        ring_t* r = &mol->rings[k];
        if (dim == rank && r->size > length[dim]) break;
        uint64_t* row = basis;
        memset(row, 0, words * sizeof(*row));
        for (int i = 0; i < r->size; i++) {
            int b = r->bonds[i];
            row[b / 64] |= UINT64_C(1) << (b % 64);
        }
        bool relevant = false;
        for (int b = 0; b < mol->num_bonds; b++) {
            if (!(row[b / 64] & (UINT64_C(1) << (b % 64)))) continue;
            int p = pivot[b];
            if (!p) {
                if (dim == rank) break;
                pivot[b] = ++dim;
                length[dim] = r->size;
                memcpy(basis + dim * words, row, words * sizeof(*row));
                relevant = true;
                break;
            }
            if (length[p] == r->size) relevant = true;
            for (int j = b / 64; j < words; j++) row[j] ^= basis[p * words + j];
        }
        if (relevant) mol->rings[kept++] = *r;
    }
    free(basis);
    free(pivot);
    free(length);
    if (dim != rank || kept > MAX_RINGS) return CCHEM_ERROR_RING_CLOSURE;
    mol->num_rings = kept;
    for (int k = 0; k < kept; k++) {
        ring_t* r = &mol->rings[k];
        r->index = k;
        r->aromatic = true;
        for (int i = 0; i < r->size; i++) {
            mol->atoms[r->atoms[i]].ring_count++;
            bond_t* b = &mol->bonds[r->bonds[i]];
            b->in_ring = true;
            b->ring_ids[b->num_rings++] = k;
            if (!b->aromatic) r->aromatic = false;
        }
    }
    return CCHEM_OK;
}

cchem_status_t ring_finder_sssr(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    mol->rings_computed = false;
    mol->num_rings = 0;
    for (int i = 0; i < mol->num_atoms; i++) mol->atoms[i].ring_count = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        mol->bonds[i].in_ring = false;
        mol->bonds[i].num_rings = 0;
    }
    cchem_status_t status = molecule_find_fragments(mol);
    if (status != CCHEM_OK) return status;
    int rank = mol->num_bonds - mol->num_atoms + mol->num_fragments;
    if (rank > MAX_RINGS) return CCHEM_ERROR_RING_CLOSURE;
    if (rank > 0) {
        bfs_node_t* v = malloc(mol->num_atoms * sizeof(*v));
        if (!v) return CCHEM_ERROR_MEMORY;
        for (int root = 0; root < mol->num_atoms && status == CCHEM_OK; root++) {
            if (mol->atoms[root].num_neighbors >= 2) status = candidates_from(mol, root, v);
        }
        free(v);
        if (status == CCHEM_OK) status = select_rings(mol, rank);
        if (status != CCHEM_OK) {
            mol->num_rings = 0;
            return status;
        }
    }
    mol->rings_computed = true;
    return CCHEM_OK;
}

cchem_status_t molecule_find_rings(molecule_t* mol) {
    return ring_finder_sssr(mol);
}

int ring_finder_atom_ring_count(const molecule_t* mol, int atom_idx) {
    if (!mol || atom_idx < 0 || atom_idx >= mol->num_atoms) return 0;
    return mol->atoms[atom_idx].ring_count;
}

int ring_finder_bond_ring_count(const molecule_t* mol, int bond_idx) {
    if (!mol || bond_idx < 0 || bond_idx >= mol->num_bonds) return 0;
    return mol->bonds[bond_idx].num_rings;
}

cchem_status_t ring_finder_perceive_aromaticity(molecule_t* mol) {
    return molecule_perceive_aromaticity(mol);
}
