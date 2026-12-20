/* Graph paths, local information content and eigenvector indices:
 *
 * 1. Simple & Bond-Order-Weighted Path Counts (PathCount):
 *    MPC2..MPC8, TMPC8 (simple heavy-atom paths of length 2..8 & total 0..8)
 *    piPC1..piPC8, TpiPC8 (log(1 + bond-order-weighted path sums))
 * 2. Basak Weighted Information Content (InformationContent, full H graph):
 *    MIC0..MIC2 (mass-weighted), ZMIC0..ZMIC2 (Z*ag-weighted),
 *    BIC0..BIC2 (bonding information content IC_m / log2(sum BO))
 * 3. Leading-Eigenvector Matrix Indices (Adjacency A, Distance D, Barysz DzZ):
 *    VE1_A, VE2_A, VR1_A, VR2_A
 *    VE1_D, VE2_D, VR1_D, VR2_D
 *    VE1_DzZ, VE2_DzZ, VR1_DzZ, VR2_DzZ
 *
 * Weighted paths use order 1.5 for aromatic bonds. The information
 * indices include all H and retain aromatic symmetry in each shell. */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "fast_linalg.h"
#include "properties.h"
#include "cchem/utils/descriptors.h"

#define QSAR_CLASSIC2_COLUMNS(X) \
    X(MPC2, INT, "Simple heavy-atom path count of length 2") \
    X(MPC3, INT, "Simple heavy-atom path count of length 3") \
    X(MPC4, INT, "Simple heavy-atom path count of length 4") \
    X(MPC5, INT, "Simple heavy-atom path count of length 5") \
    X(MPC6, INT, "Simple heavy-atom path count of length 6") \
    X(MPC7, INT, "Simple heavy-atom path count of length 7") \
    X(MPC8, INT, "Simple heavy-atom path count of length 8") \
    X(TMPC8, INT, "Total simple heavy-atom path count (orders 0 to 8)") \
    X(piPC1, DOUBLE, "Log bond-order-weighted path count of length 1") \
    X(piPC2, DOUBLE, "Log bond-order-weighted path count of length 2") \
    X(piPC3, DOUBLE, "Log bond-order-weighted path count of length 3") \
    X(piPC4, DOUBLE, "Log bond-order-weighted path count of length 4") \
    X(piPC5, DOUBLE, "Log bond-order-weighted path count of length 5") \
    X(piPC6, DOUBLE, "Log bond-order-weighted path count of length 6") \
    X(piPC7, DOUBLE, "Log bond-order-weighted path count of length 7") \
    X(piPC8, DOUBLE, "Log bond-order-weighted path count of length 8") \
    X(TpiPC8, DOUBLE, "Log total bond-order-weighted path count (orders 0 to 8)") \
    X(MIC0, DOUBLE, "0-ordered mass-weighted modified information content") \
    X(MIC1, DOUBLE, "1-ordered mass-weighted modified information content") \
    X(MIC2, DOUBLE, "2-ordered mass-weighted modified information content") \
    X(ZMIC0, DOUBLE, "0-ordered Z-modified information content") \
    X(ZMIC1, DOUBLE, "1-ordered Z-modified information content") \
    X(ZMIC2, DOUBLE, "2-ordered Z-modified information content") \
    X(BIC0, DOUBLE, "0-ordered bonding information content (IC0 / log2(B))") \
    X(BIC1, DOUBLE, "1-ordered bonding information content (IC1 / log2(B))") \
    X(BIC2, DOUBLE, "2-ordered bonding information content (IC2 / log2(B))") \
    X(VE1_A, DOUBLE, "Leading eigenvector coefficient sum of adjacency matrix") \
    X(VE2_A, DOUBLE, "Average leading eigenvector coefficient of adjacency matrix") \
    X(VR1_A, DOUBLE, "Randic-like leading eigenvector index of adjacency matrix") \
    X(VR2_A, DOUBLE, "Normalized Randic-like eigenvector index of adjacency matrix") \
    X(VE1_D, DOUBLE, "Leading eigenvector coefficient sum of distance matrix") \
    X(VE2_D, DOUBLE, "Average leading eigenvector coefficient of distance matrix") \
    X(VR1_D, DOUBLE, "Randic-like leading eigenvector index of distance matrix") \
    X(VR2_D, DOUBLE, "Normalized Randic-like eigenvector index of distance matrix") \
    X(VE1_DzZ, DOUBLE, "Leading eigenvector coefficient sum of Z-Barysz matrix") \
    X(VE2_DzZ, DOUBLE, "Average leading eigenvector coefficient of Z-Barysz matrix") \
    X(VR1_DzZ, DOUBLE, "Randic-like leading eigenvector index of Z-Barysz matrix") \
    X(VR2_DzZ, DOUBLE, "Normalized Randic-like eigenvector index of Z-Barysz matrix")

enum {
#define ENUM_ENTRY(col, type, text) Q2_##col,
    QSAR_CLASSIC2_COLUMNS(ENUM_ENTRY)
#undef ENUM_ENTRY
    NUM_QSAR_CLASSIC2_DESCRIPTORS
};

typedef struct {
    descriptor_value_t values[NUM_QSAR_CLASSIC2_DESCRIPTORS];
    bool path_done;
    bool ic_done;
    bool eig_done[3];
} qsar_classic2_cache_t;

/* ============================================================================
 * Stage 1: Simple & Bond-Order-Weighted Path Counts (MPC2..8, piPC1..8)
 * ============================================================================ */

static cchem_status_t compute_paths(const molecule_t* mol, qsar_classic2_cache_t* cache) {
    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return CCHEM_ERROR_MEMORY;
    if (!fast_graph_ensure_paths(g)) return CCHEM_ERROR_INVALID_INPUT;
    descriptor_value_t* v = cache->values;
    int64_t total = g->paths[0];
    double weighted_total = g->weighted_paths[0];
    for (int k = 1; k <= 8; k++) {
        if (k >= 2) v[Q2_MPC2 + k - 2].i = g->paths[k];
        v[Q2_piPC1 + k - 1].d = log1p(g->weighted_paths[k]);
        total += g->paths[k];
        weighted_total += g->weighted_paths[k];
    }
    v[Q2_TMPC8].i = total;
    v[Q2_TpiPC8].d = log1p(weighted_total);
    cache->path_done = true;
    return CCHEM_OK;
}

/* ============================================================================
 * Stage 2: Basak Weighted Information Content (MIC0..2, ZMIC0..2, BIC0..2)
 * ============================================================================ */

typedef struct {
    int neighbor;
    bond_type_t bond;
} ic_edge_t;

typedef struct {
    int z, degree, seen;
    int64_t mass_nd;
    ic_edge_t* edges;
} ic_vertex_t;

/* A trail records bond type, atomic number and full degree at each hop.
 * Compare the sorted trails themselves so distinct classes cannot collide. */
typedef struct {
    uint8_t parts[6];
} ic_trail_t;

typedef struct {
    int z, degree, count;
    int64_t mass_nd;
    ic_trail_t* trails;
} ic_key_t;

static int cmp_trail(const void* a, const void* b) {
    return memcmp(a, b, sizeof(ic_trail_t));
}

static int cmp_ic_key(const void* a, const void* b) {
    const ic_key_t* u = a;
    const ic_key_t* v = b;
    if (u->z != v->z) return u->z - v->z;
    if (u->degree != v->degree) return u->degree - v->degree;
    if (u->count != v->count) return u->count - v->count;
    return memcmp(u->trails, v->trails, (size_t)u->count * sizeof(ic_trail_t));
}

static void summarize_ic_order(ic_key_t* keys, int n, double log2_b,
                               descriptor_value_t* v, int order) {
    qsort(keys, (size_t)n, sizeof(*keys), cmp_ic_key);
    double ic = 0.0, mic = 0.0, zmic = 0.0;
    for (int i = 0; i < n; ) {
        int j = i + 1;
        int64_t mass = keys[i].mass_nd;
        while (j < n && cmp_ic_key(&keys[i], &keys[j]) == 0) mass += keys[j++].mass_nd;
        int count = j - i;
        double p = (double)count / n;
        double term = -p * log2(p);
        ic += term;
        /* Isotopes share a structural class. Each atom contributes its own
         * mass, so the class weight is independent of sorting and H spelling. */
        mic += (mass / (1e9 * count)) * term;
        zmic += (double)count * keys[i].z * term;
        i = j;
    }
    v[Q2_MIC0 + order].d = mic;
    v[Q2_ZMIC0 + order].d = zmic;
    v[Q2_BIC0 + order].d = log2_b > 0.0 ? ic / log2_b : 0.0;
}

static cchem_status_t compute_basak_ic(const molecule_t* mol, qsar_classic2_cache_t* cache) {
    int na = mol->num_atoms;
    if (na <= 0) return CCHEM_OK;
    int nh = 0;
    size_t trail_cap = 0;
    for (int i = 0; i < na; i++) {
        const atom_t* a = &mol->atoms[i];
        int degree = atom_get_degree(a);
        if (a->implicit_h_count < 0 || degree > UINT8_MAX) return CCHEM_ERROR_INVALID_INPUT;
        nh += a->implicit_h_count;
        /* An edge i -> j contributes at most degree(j) trails. Summing
         * over all roots gives sum(degree^2), including each new H. */
        trail_cap += (size_t)degree * degree + a->implicit_h_count;
    }
    int n = na + nh;
    ic_vertex_t* atoms = calloc((size_t)n, sizeof(*atoms));
    ic_edge_t* edges = malloc((2 * (size_t)(mol->num_bonds + nh) + 1) * sizeof(*edges));
    ic_trail_t* trails = malloc((trail_cap + 1) * sizeof(*trails));
    ic_key_t* keys = malloc((size_t)n * sizeof(*keys));
    if (!atoms || !edges || !trails || !keys) {
        free(atoms); free(edges); free(trails); free(keys);
        return CCHEM_ERROR_MEMORY;
    }

    /* Build the full graph once. Each implicit H has one reverse edge. */
    const atom_t hydrogen = {.element = ELEM_H};
    int64_t h_mass = llround(atom_mass(&hydrogen, false) * 1e9);
    int next_h = na;
    ic_edge_t* next = edges;
    for (int i = 0; i < na; i++) {
        const atom_t* a = &mol->atoms[i];
        atoms[i] = (ic_vertex_t){.z = a->element, .degree = atom_get_degree(a),
            .mass_nd = llround(atom_mass(a, false) * 1e9), .edges = next};
        next += atoms[i].degree;
        for (int k = 0; k < a->num_neighbors; k++) {
            const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
            bond_type_t type = b->aromatic ? BOND_AROMATIC : bond_base_type(b->type);
            atoms[i].edges[k] = (ic_edge_t){a->neighbors[k], type};
        }
        for (int k = a->num_neighbors; k < atoms[i].degree; k++, next_h++) {
            atoms[i].edges[k] = (ic_edge_t){next_h, BOND_SINGLE};
            atoms[next_h] = (ic_vertex_t){.z = ELEM_H, .degree = 1, .mass_nd = h_mass, .edges = next};
            *next++ = (ic_edge_t){i, BOND_SINGLE};
        }
    }

    /* BIC uses the sum of formal bond orders. Summing 1.5 for all
     * aromatic edges would give 11.5 instead of 11 for furan. */
    int bond_sum = nh + mol->num_bonds + graph_pi_bonds(mol);
    double log2_b = bond_sum > 1 ? log2((double)bond_sum) : 0.0;
    for (int order = 0; order <= 2; order++) {
        ic_trail_t* end = trails;
        for (int i = 0; i < n; i++) {
            ic_vertex_t* root = &atoms[i];
            keys[i] = (ic_key_t){.z = root->z, .mass_nd = root->mass_nd, .trails = end};
            if (order == 0) continue;
            keys[i].degree = root->degree;
            if (order == 2) {
                /* Exclude all vertices already within the first shell.
                 * Keep both shortest trails to a shared second neighbor. */
                root->seen = i + 1;
                for (int k = 0; k < root->degree; k++) atoms[root->edges[k].neighbor].seen = i + 1;
            }
            for (int k = 0; k < root->degree; k++) {
                ic_edge_t e = root->edges[k];
                const ic_vertex_t* u = &atoms[e.neighbor];
                ic_trail_t* start = end;
                if (order == 2) {
                    for (int l = 0; l < u->degree; l++) {
                        ic_edge_t f = u->edges[l];
                        const ic_vertex_t* w = &atoms[f.neighbor];
                        if (w->seen == i + 1) continue;
                        *end++ = (ic_trail_t){{e.bond, u->z, u->degree, f.bond, w->z, w->degree}};
                    }
                }
                if (start == end) *end++ = (ic_trail_t){{e.bond, u->z, u->degree}};
            }
            keys[i].count = (int)(end - keys[i].trails);
            qsort(keys[i].trails, (size_t)keys[i].count, sizeof(*trails), cmp_trail);
        }
        summarize_ic_order(keys, n, log2_b, cache->values, order);
    }
    free(atoms); free(edges); free(trails); free(keys);
    return CCHEM_OK;
}

/* ============================================================================
 * Stage 3: Leading-Eigenvector Indices via Shared NEON Power Iteration
 * ============================================================================ */

static void summarize_eigvec_fast(const fast_graph_t* g, const double* vec,
                                  double* ve1, double* ve2, double* vr1, double* vr2) {
    int n = g->n;
    double s1 = 0.0;
    for (int i = 0; i < n; i++) s1 += fabs(vec[i]);
    double r1 = 0.0;
    for (int u = 0; u < n; u++) {
        double vu = fabs(vec[u]);
        if (vu == 0.) continue;
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int w = g->adj_to[e];
            if (w <= u) continue;
            double vw = fabs(vec[w]);
            if (vw > 0.) r1 += 1.0 / (sqrt(vu) * sqrt(vw));
        }
    }
    *ve1 = s1;
    *ve2 = s1 / (double)n;
    *vr1 = isfinite(r1) ? r1 : NAN;
    *vr2 = *vr1 / n;
}

static cchem_status_t compute_eigenvector_indices(const molecule_t* mol, int index,
                                                  qsar_classic2_cache_t* cache) {
    int group = (index - Q2_VE1_A) / 4;
    if (cache->eig_done[group]) return CCHEM_OK;
    descriptor_value_t* v = &cache->values[Q2_VE1_A + 4*group];
    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return CCHEM_ERROR_MEMORY;
    if (g->n <= 0) return CCHEM_OK;
    if (g->n > MAX_SPECTRUM_ATOMS || (group == 2 && g->has_dummy)) {
        for (int k = 0; k < 4; k++) v[k].d = NAN;
    } else {
        const double* vec;
        if (group == 0) {
            if (!fast_graph_ensure_adj_vec(g)) return CCHEM_ERROR_MEMORY;
            vec = g->adj_vec;
        } else if (group == 1) {
            if (!fast_graph_ensure_dist_vec(g)) return CCHEM_ERROR_MEMORY;
            vec = g->dist_vec;
        } else {
            if (!fast_graph_ensure_dzz_vec(mol, g)) return CCHEM_ERROR_MEMORY;
            vec = g->dzz_vec;
        }
        summarize_eigvec_fast(g, vec, &v[0].d, &v[1].d, &v[2].d, &v[3].d);
    }
    cache->eig_done[group] = true;
    return CCHEM_OK;
}

/* ============================================================================
 * Thread-Local Batch Cache & Registration
 * ============================================================================ */

static cchem_status_t qsar_classic2_value(const molecule_t* mol, int index,
                                          descriptor_value_t* value) {
    static _Thread_local qsar_classic2_cache_t cache;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;

    if (!mol || !value || index < 0 || index >= NUM_QSAR_CLASSIC2_DESCRIPTORS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
    uint64_t token = descriptor_cache_generation();
    if (!token || generation != token || owner != mol) {
        generation = 0;
        memset(&cache, 0, sizeof(cache));
        owner = mol;
        generation = token;
    }
    if (index <= Q2_TpiPC8) {
        if (!cache.path_done) {
            cchem_status_t status = compute_paths(mol, &cache);
            if (status != CCHEM_OK) return status;
        }
    } else if (index <= Q2_BIC2) {
        if (!cache.ic_done) {
            cchem_status_t status = compute_basak_ic(mol, &cache);
            if (status != CCHEM_OK) return status;
            cache.ic_done = true;
        }
    } else {
        cchem_status_t status = compute_eigenvector_indices(mol, index, &cache);
        if (status != CCHEM_OK) return status;
    }
    *value = cache.values[index];
    return CCHEM_OK;
}

#define ACCESSOR(col, type, text) \
static cchem_status_t desc_q2_##col(const molecule_t* mol, descriptor_value_t* value) { \
    return qsar_classic2_value(mol, Q2_##col, value); \
}
QSAR_CLASSIC2_COLUMNS(ACCESSOR)
#undef ACCESSOR

void descriptors_register_qsar_classic2(void) {
#define DEF(col, type, text) \
    { .name = #col, .description = text, .category = DESC_CATEGORY_CUSTOM, \
      .value_type = DESC_VALUE_##type, .compute = desc_q2_##col },
    static const descriptor_def_t defs[] = { QSAR_CLASSIC2_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_CLASSIC2_DESCRIPTORS,
                   "QSAR classic2 descriptor count mismatch");
    for (int i = 0; i < NUM_QSAR_CLASSIC2_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
