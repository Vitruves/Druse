/**
 * @file chi.c
 * @brief Extended Chi connectivity indices
 *
 * Kier-Hall molecular connectivity indices at multiple orders:
 * - Chi0-Chi4: Simple connectivity
 * - Chi0v-Chi4v: Valence connectivity
 * - Chi3c, Chi4c: Cluster (branching) indices
 * - Chi4pc: Path-cluster index
 *
 * Reference: Kier & Hall, Molecular Connectivity in Chemistry and Drug Research
 *
 * All O(n^2) or better complexity.
 */

#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <stdlib.h>
#include "cache.h"
#include "chemistry.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"

/* ============================================================================
 * Helper Functions
 * ============================================================================ */

/* Enumerate each undirected heavy-atom path once. A path can finish by
 * closing a ring. For a closed ring count one starting point and direction. */
typedef struct {
    double simple, valence;
} path_weight_t;

typedef struct {
    int path[5];
    int count[5];
    path_weight_t sum[5];
    double y, x, t;
    path_weight_t* weight;
} paths_t;

static void extend_path(const molecule_t* mol, paths_t* p, int depth, path_weight_t w) {
    const atom_t* a = &mol->atoms[p->path[depth]];
    int length = depth + 1;
    for (int j = 0; j < a->num_neighbors; j++) {
        int next = a->neighbors[j];
        if (mol->atoms[next].element == ELEM_H) continue;
        if (depth && next == p->path[depth - 1]) continue;
        int previous = 0;
        while (previous < depth && p->path[previous] != next) previous++;
        bool closed = previous < depth;
        bool take = p->path[0] < next;
        path_weight_t product = w;
        if (closed && previous == 0) {
            take = p->path[1] < p->path[depth];
            for (int k = 1; k <= depth; k++)
                if (p->path[k] < next) take = false;
        } else {
            /* The only remaining closure through order 4 is a pendant
             * bond followed by a triangle. */
            if (closed) take = p->path[2] < p->path[3];
            product.simple *= p->weight[next].simple;
            product.valence *= p->weight[next].valence;
        }
        if (take) {
            p->count[length]++;
            /* Simple path indices exclude rings. RDKit valence Chi
             * and Kappa use the bond-path convention, including closures. */
            if (!closed) p->sum[length].simple += product.simple;
            p->sum[length].valence += product.valence;
        }
        if (!closed && length < 4) {
            p->path[length] = next;
            extend_path(mol, p, length, product);
        }
    }
}

/* A Y has a unique degree-three center. Extend each Y along one
 * of its arms for a T, or at the center for a four-arm star. */
static void clusters(const molecule_t* mol, paths_t* p, int center) {
    const atom_t* a = &mol->atoms[center];
    if (a->num_neighbors < 3) return;
    int arm[MAX_NEIGHBORS], n = 0;
    for (int i = 0; i < a->num_neighbors; i++) {
        int b = a->neighbors[i];
        if (mol->atoms[b].element != ELEM_H) arm[n++] = b;
    }
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            for (int k = j + 1; k < n; k++) {
                int ends[] = {arm[i], arm[j], arm[k]};
                double y = p->weight[center].simple;
                for (int h = 0; h < 3; h++) y *= p->weight[ends[h]].simple;
                p->y += y;
                for (int l = k + 1; l < n; l++) p->x += y * p->weight[arm[l]].simple;
                for (int h = 0; h < 3; h++) {
                    const atom_t* end = &mol->atoms[ends[h]];
                    for (int m = 0; m < end->num_neighbors; m++) {
                        int b = end->neighbors[m];
                        if (b == center || b == ends[0] || b == ends[1] || b == ends[2]) continue;
                        p->t += y * p->weight[b].simple;  /* H weights are zero */
                    }
                }
            }
        }
    }
}

static double shape(double numerator, double paths) {
    return fabs(paths) < 1e-12 ? 0 : numerator / (paths * paths);
}

static int compute_paths(const molecule_t* mol, descriptor_value_t* values) {
    if (mol->num_atoms <= 0) {
        memset(values, 0, 13 * sizeof(*values));
        return 13;
    }
    paths_t p = {0};
    path_weight_t stack_weight[128];
    p.weight = (mol->num_atoms <= 128) ? stack_weight : calloc(mol->num_atoms, sizeof(*p.weight));
    if (!p.weight) return -1;
    if (p.weight == stack_weight) memset(p.weight, 0, (size_t)mol->num_atoms * sizeof(*p.weight));
    int heavy = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_H) continue;
        heavy++;
        double degree = heavy_degree(mol, atom);
        double delta = valence_delta(mol, atom);
        if (degree > 0) p.weight[i].simple = 1 / sqrt(degree);
        if (delta > 0) p.weight[i].valence = 1 / sqrt(delta);
    }
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        p.path[0] = i;
        extend_path(mol, &p, 0, p.weight[i]);
        clusters(mol, &p, i);
    }
    if (p.weight != stack_weight) free(p.weight);
    for (int i = 2; i <= 4; i++) {
        values[i - 2].d = p.sum[i].simple;
        values[i + 1].d = p.sum[i].valence;
    }
    double alpha = hall_kier_alpha(mol);
    double n = heavy + alpha;
    values[6].d = shape(n * (n - 1) * (n - 1), p.count[1] + alpha);
    values[7].d = shape((n - 1) * (n - 2) * (n - 2), p.count[2] + alpha);
    values[8].d = shape((n - (heavy % 2 ? 1 : 2)) * (n - 3) * (n - 3), p.count[3] + alpha);
    values[9].d = p.y;
    values[10].d = p.x;
    values[11].d = p.t;
    values[12].d = heavy ? values[6].d * values[7].d / heavy : 0;
    return 13;
}

DEFINE_DESCRIPTOR_CACHE(compute_paths, 13)

cchem_status_t kier_flexibility(const molecule_t* mol, descriptor_value_t* value) {
    return cached_value(mol, 12, value);
}
#define PATH_FN(name, index) \
static cchem_status_t name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, index, value); \
}
PATH_FN(chi_2, 0)
PATH_FN(chi_3p, 1)
PATH_FN(chi_4p, 2)
PATH_FN(chi_2v, 3)
PATH_FN(chi_3v, 4)
PATH_FN(chi_4v, 5)
PATH_FN(kappa_1, 6)
PATH_FN(kappa_2, 7)
PATH_FN(kappa_3, 8)

PATH_FN(chi_3c, 9)
PATH_FN(chi_4c, 10)
PATH_FN(chi_4pc, 11)

#define REGISTER_CHI(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_chi(void) {
    /* Simple Chi indices */
    REGISTER_CHI("Chi2", "Second-order path connectivity", chi_2);
    REGISTER_CHI("Chi3p", "Third-order path connectivity", chi_3p);
    REGISTER_CHI("Chi4p", "Fourth-order path connectivity", chi_4p);

    /* Valence Chi indices */
    REGISTER_CHI("Chi2v", "Second-order valence connectivity", chi_2v);
    REGISTER_CHI("Chi3v", "Third-order valence connectivity", chi_3v);
    REGISTER_CHI("Chi4v", "Fourth-order valence connectivity", chi_4v);

    /* Cluster indices */
    REGISTER_CHI("Chi3c", "3-cluster (Y-branching)", chi_3c);
    REGISTER_CHI("Chi4c", "4-cluster (X-branching)", chi_4c);
    REGISTER_CHI("Chi4pc", "Path-cluster (T-junction)", chi_4pc);

    /* Kappa shape indices */
    REGISTER_CHI("Kappa1", "First shape index", kappa_1);
    REGISTER_CHI("Kappa2", "Second shape index", kappa_2);
    REGISTER_CHI("Kappa3", "Third shape index", kappa_3);
}
