/* QED-specific graph properties, following the RDKit implementation of
 * Bickerton et al. (2012). The number of alerts is a count of matched
 * queries, whereas the acceptor count sums all matches of each pattern.
 * All queries are fixed at build time. See pycchem/LICENSE-RDKit.txt. */
#include <stdint.h>
#include <string.h>
#include "chemistry.h"

enum { Q_DEFAULT, Q_ANY, Q_DOUBLE, Q_TRIPLE, Q_RING, Q_CHAIN_DOUBLE, Q_BOND_COUNT };
typedef struct {
    uint8_t test;
    int8_t parent;
    uint8_t bond;
    int8_t closure;
} query_step_t;

static bool qed_match(const molecule_t* mol, int query, int anchor);
#include "qed_patterns.h"

static bool bond_matches(const bond_t* bond, int test) {
    if (!bond) return false;
    switch (test) {
        case Q_DEFAULT: return bond->aromatic || bond_get_order(bond) <= 1.5;
        case Q_DOUBLE: return !bond->aromatic && bond->type == BOND_DOUBLE;
        case Q_TRIPLE: return bond->type == BOND_TRIPLE;
        case Q_RING: return bond->in_ring;
        case Q_CHAIN_DOUBLE: return !bond->in_ring && bond->type == BOND_DOUBLE;
        case Q_ANY: return true;
    }
    return false;
}

/* 64-bit bitboard accelerator for molecules with <= 64 atoms (99.9% of drugs).
 * Precomputes per-bond-type adjacency bitmasks once and lazily caches the
 * matching atom bitmask for each of the 104 SMARTS atom tests. */
enum { QED_NUM_TESTS = 104 };
typedef struct {
    const molecule_t* mol;
    uint64_t heavy_mask;
    uint64_t adj[Q_BOND_COUNT][64];
    uint64_t test_mask[QED_NUM_TESTS];
    uint64_t test_ready[2];
} qed_bitboard_t;

static _Thread_local qed_bitboard_t* g_qed_bb = NULL;

static inline uint64_t bb_get_test_mask(qed_bitboard_t* bb, int test) {
    if ((unsigned)test >= QED_NUM_TESTS) return 0ULL;
    uint64_t bit = 1ULL << (test & 63);
    int word = test >> 6;
    if (bb->test_ready[word] & bit) return bb->test_mask[test];

    uint64_t m = 0ULL;
    uint64_t rem = bb->heavy_mask;
    const molecule_t* mol = bb->mol;
    while (rem) {
        int i = __builtin_ctzll(rem);
        rem &= rem - 1;
        if (atom_matches(mol, &mol->atoms[i], test)) m |= (1ULL << i);
    }
    bb->test_mask[test] = m;
    bb->test_ready[word] |= bit;
    return m;
}

static bool extend_match_bb(qed_bitboard_t* bb, int query, int anchor, int depth,
                            int* map, uint64_t used, const uint64_t* step_masks) {
    const query_step_t* step = &qed_patterns[query].steps[depth];
    uint64_t cand = step_masks[depth] & ~used;
    if (depth == 0 && anchor >= 0) {
        cand &= (1ULL << anchor);
    } else if (step->parent >= 0) {
        cand &= bb->adj[step->bond][map[step->parent]];
    }
    if (step->closure >= 0) {
        cand &= bb->adj[Q_DEFAULT][map[step->closure]];
    }
    int n = qed_patterns[query].n;
    while (cand) {
        int idx = __builtin_ctzll(cand);
        cand &= cand - 1;
        map[depth] = idx;
        if (depth + 1 == n ||
            extend_match_bb(bb, query, anchor, depth + 1, map, used | (1ULL << idx), step_masks))
            return true;
    }
    return false;
}

static bool qed_match_bb(qed_bitboard_t* bb, int query, int anchor) {
    int n = qed_patterns[query].n;
    uint64_t step_masks[QED_MAX_ATOMS];
    uint64_t union_mask = 0ULL;
    for (int s = 0; s < n; s++) {
        uint64_t m = bb_get_test_mask(bb, qed_patterns[query].steps[s].test);
        if (!m) return false;
        step_masks[s] = m;
        union_mask |= m;
    }
    if (anchor >= 0 && !(step_masks[0] & (1ULL << anchor))) return false;
    if (__builtin_popcountll(union_mask) < n) return false;
    int map[QED_MAX_ATOMS];
    return extend_match_bb(bb, query, anchor, 0, map, 0ULL, step_masks);
}

/* Fallback for molecules with > 64 atoms: exact original backtracking search. */
static bool extend_match(const molecule_t* mol, int query, int anchor, int depth, int* map) {
    const query_step_t* step = &qed_patterns[query].steps[depth];
    const atom_t* parent = step->parent < 0 ? NULL : &mol->atoms[map[step->parent]];
    int limit = parent ? parent->num_neighbors : mol->num_atoms;
    int begin = 0;
    if (depth == 0 && anchor >= 0) {
        begin = anchor;
        limit = anchor + 1;
    }
    for (int j = begin; j < limit; j++) {
        int idx = parent ? parent->neighbors[j] : j;
        const atom_t* a = &mol->atoms[idx];
        if (a->element == ELEM_H) continue;
        if (parent && !bond_matches(&mol->bonds[parent->neighbor_bonds[j]], step->bond)) continue;
        if (!atom_matches(mol, a, step->test)) continue;
        if (step->closure >= 0 &&
            !bond_matches(molecule_get_bond_between_const(mol, idx, map[step->closure]), Q_DEFAULT))
            continue;
        int k = 0;
        while (k < depth && map[k] != idx) k++;
        if (k < depth) continue;
        map[depth] = idx;
        if (depth + 1 == qed_patterns[query].n ||
            extend_match(mol, query, anchor, depth + 1, map)) return true;
    }
    return false;
}

static bool qed_match(const molecule_t* mol, int query, int anchor) {
    if (g_qed_bb && g_qed_bb->mol == mol) {
        return qed_match_bb(g_qed_bb, query, anchor);
    }
    int map[QED_MAX_ATOMS];
    return extend_match(mol, query, anchor, 0, map);
}

static int root(int* parent, int i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

/* The QED AROM term is the cycle rank of the graph left after removing
 * matches of [$([A;R][!a])]. This can differ from NumAromaticRings.
 * Each edge inside an existing component contributes one independent cycle. */
static int qed_ring_count(const molecule_t* mol) {
    int parent[MAX_ATOMS];
    int cycles = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        parent[i] = a->element == ELEM_H || qed_match(mol, QED_ALERTS + QED_ACCEPTORS, i) ? -1 : i;
    }
    for (int j = 0; j < mol->num_bonds; j++) {
        const bond_t* b = &mol->bonds[j];
        if (parent[b->atom1] < 0 || parent[b->atom2] < 0) continue;
        int x = root(parent, b->atom1), y = root(parent, b->atom2);
        if (x == y) cycles++;
        else parent[x] = y;
    }
    return cycles;
}

qed_counts_t qed_counts(const molecule_t* mol) {
    qed_counts_t counts = {0};
    qed_bitboard_t bb;
    qed_bitboard_t* prev_bb = g_qed_bb;

    if (mol->num_atoms > 0 && mol->num_atoms <= 64) {
        bb.mol = mol;
        bb.heavy_mask = 0ULL;
        bb.test_ready[0] = 0ULL;
        bb.test_ready[1] = 0ULL;
        memset(bb.adj, 0, sizeof(bb.adj));
        for (int i = 0; i < mol->num_atoms; i++) {
            if (mol->atoms[i].element != ELEM_H) bb.heavy_mask |= (1ULL << i);
        }
        for (int b = 0; b < mol->num_bonds; b++) {
            const bond_t* bond = &mol->bonds[b];
            int u = bond->atom1, v = bond->atom2;
            uint64_t bu = 1ULL << u, bv = 1ULL << v;
            if (!((bb.heavy_mask & bu) && (bb.heavy_mask & bv))) continue;
            bb.adj[Q_ANY][u] |= bv;
            bb.adj[Q_ANY][v] |= bu;
            if (bond->aromatic || bond_get_order(bond) <= 1.5) {
                bb.adj[Q_DEFAULT][u] |= bv;
                bb.adj[Q_DEFAULT][v] |= bu;
            }
            if (!bond->aromatic && bond->type == BOND_DOUBLE) {
                bb.adj[Q_DOUBLE][u] |= bv;
                bb.adj[Q_DOUBLE][v] |= bu;
            }
            if (bond->type == BOND_TRIPLE) {
                bb.adj[Q_TRIPLE][u] |= bv;
                bb.adj[Q_TRIPLE][v] |= bu;
            }
            if (bond->in_ring) {
                bb.adj[Q_RING][u] |= bv;
                bb.adj[Q_RING][v] |= bu;
            }
            if (!bond->in_ring && bond->type == BOND_DOUBLE) {
                bb.adj[Q_CHAIN_DOUBLE][u] |= bv;
                bb.adj[Q_CHAIN_DOUBLE][v] |= bu;
            }
        }
        g_qed_bb = &bb;

        for (int q = 0; q < QED_ALERTS; q++) {
            counts.alerts += qed_match_bb(&bb, q, -1);
        }
        for (int q = QED_ALERTS; q < QED_ALERTS + QED_ACCEPTORS; q++) {
            uint64_t anchors = bb_get_test_mask(&bb, qed_patterns[q].steps[0].test);
            while (anchors) {
                int i = __builtin_ctzll(anchors);
                anchors &= anchors - 1;
                counts.acceptors += qed_match_bb(&bb, q, i);
            }
        }
        counts.aromatic = qed_ring_count(mol);
        g_qed_bb = prev_bb;
        return counts;
    }

    for (int q = 0; q < QED_ALERTS; q++)
        counts.alerts += qed_match(mol, q, -1);
    for (int q = QED_ALERTS; q < QED_ALERTS + QED_ACCEPTORS; q++)
        for (int i = 0; i < mol->num_atoms; i++)
            counts.acceptors += qed_match(mol, q, i);
    counts.aromatic = qed_ring_count(mol);
    return counts;
}
