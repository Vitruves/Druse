/**
 * @file infocontent.c
 * @brief Information Content and Molecular Complexity Descriptors
 *
 * Based on Shannon entropy theory applied to molecular structure:
 * - IC: Information content based on atom equivalence classes
 * - SIC: Structural information content
 * - CIC: Complementary information content
 * - BIC: Bonding information content
 * - Neighborhood complexity measures
 *
 * Total: 24 descriptors
 */

#include "cchem/compat.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "cache.h"
#include "chemistry.h"
#include "distances.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"

#define NUM_IC_DESCRIPTORS 24
#include "cchem/canonicalizer/invariant.h"

/* ============================================================================
 * Shannon Entropy Calculation
 * H = -Σ(p_i * log2(p_i))
 * ============================================================================ */

static double shannon_entropy(const int* counts, int n_classes, int total) {
    if (total <= 0) return 0.0;

    double h = 0.0;
    for (int i = 0; i < n_classes; i++) {
        if (counts[i] > 0) {
            double p = (double)counts[i] / total;
            h -= p * log2(p);
        }
    }
    return h;
}

/* ============================================================================
 * Atom Equivalence Classes (based on Morgan algorithm iteration)
 * ============================================================================ */

static int compare_ids(const void* left, const void* right) {
    uint64_t a = *(const uint64_t*)left, b = *(const uint64_t*)right;
    return (a > b) - (a < b);
}

static double environment_entropy(uint64_t* ids, int n) {
    if (n <= 48) {
        for (int i = 1; i < n; i++) {
            uint64_t x = ids[i];
            int j = i - 1;
            while (j >= 0 && ids[j] > x) { ids[j + 1] = ids[j]; j--; }
            ids[j + 1] = x;
        }
    } else {
        qsort(ids, (size_t)n, sizeof(*ids), compare_ids);
    }
    double entropy = 0;
    for (int i = 0; i < n; ) {
        int j = i + 1;
        while (j < n && ids[i] == ids[j]) j++;
        double p = (double)(j - i) / n;
        entropy -= p * log2(p);
        i = j;
    }
    return entropy;
}

static int count_heavy_atoms(const molecule_t* mol) {
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element != ELEM_H) count++;
    }
    return count;
}

/* ============================================================================
 * Batch Computation
 * ============================================================================ */

/* Bertz CT (JACS 103, 3599–3601). Use aromatic bond orders, and
 * equivalence classes of weighted distances, as in RDKit GraphDescriptors.
 * A connection is either two bonds about a center or two parts of one
 * multiple bond. Class zero is reserved for the latter. */
typedef struct {
    int left, center, right;
    double weight;
} connection_t;

static int compare_connections(const void* a, const void* b) {
    const connection_t* x = a;
    const connection_t* y = b;
    if (x->left != y->left) return x->left - y->left;
    if (x->center != y->center) return x->center - y->center;
    return x->right - y->right;
}

static connection_t connection(int x, int center, int y, double weight) {
    return (connection_t){x < y ? x : y, center, x < y ? y : x, weight};
}

static bool bertz_connections(const molecule_t* mol, double* result) {
    int n = mol->num_atoms;
    int capacity = mol->num_bonds;
    for (int i = 0; i < n; i++) {
        int d = mol->atoms[i].num_neighbors;
        capacity += d * (d - 1) / 2;
    }
    *result = 0;
    if (!capacity) return true;
    int stack_group[128];
    connection_t stack_data[512];
    int* group = (n <= 128) ? stack_group : malloc((size_t)n * sizeof(*group));
    connection_t* data = (capacity <= 512) ? stack_data : malloc((size_t)capacity * sizeof(*data));
    if (!group || !data || !weighted_distance_classes(mol, group)) {
        if (group && group != stack_group) free(group);
        if (data && data != stack_data) free(data);
        return false;
    }
    int count = 0;
    for (int i = 0; i < n; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_H) continue;
        for (int j = 0; j < atom->num_neighbors; j++) {
            int u = atom->neighbors[j];
            if (mol->atoms[u].element == ELEM_H) continue;
            const bond_t* a = &mol->bonds[atom->neighbor_bonds[j]];
            double p = a->aromatic ? 1.5 : bond_get_order(a);
            if (p > 1 && u > i)
                data[count++] = connection(group[u], 0, group[i], p * (p - 1) / 2);
            for (int k = 0; k < j; k++) {
                int w = atom->neighbors[k];
                if (mol->atoms[w].element == ELEM_H) continue;
                const bond_t* b = &mol->bonds[atom->neighbor_bonds[k]];
                double q = b->aromatic ? 1.5 : bond_get_order(b);
                data[count++] = connection(group[u], group[i], group[w], p * q);
            }
        }
    }
    if (group != stack_group) free(group);
    qsort(data, count, sizeof(*data), compare_connections);
    double total = 0, entropy = 0;
    for (int i = 0; i < count; ) {
        int j = i + 1;
        double weight = data[i].weight;
        while (j < count && !compare_connections(data + i, data + j))
            weight += data[j++].weight;
        total += weight;
        if (weight) entropy -= weight * log2(weight);
        i = j;
    }
    if (total) *result = 2 * total * log2(total) + entropy;
    if (data != stack_data) free(data);
    return true;
}

int descriptors_compute_ic_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;

    for (int i = 0; i < NUM_IC_DESCRIPTORS; i++) {
        values[i].d = 0.0;
    }

    int n = mol->num_atoms;
    int n_heavy = count_heavy_atoms(mol);

    if (!n_heavy) return NUM_IC_DESCRIPTORS;
    int elem_counts[ELEM_Og + 1] = {0};
    for (int i = 0; i < n; i++) {
        element_t e = mol->atoms[i].element;
        if (e != ELEM_H && e >= 0 && e <= ELEM_Og) elem_counts[e]++;
    }
    double IC[6];
    IC[0] = shannon_entropy(elem_counts, ELEM_Og + 1, n_heavy);

    /* A neighbor sum cannot distinguish e.g. C + O from two N atoms.
     * Use the same sorted multiset refinement as circular fingerprints. */
    size_t count = (size_t)n_heavy * 6;
    uint64_t stack_ids[128 * 6];
    uint64_t* ids = (n_heavy <= 128) ? stack_ids : malloc(count * sizeof(*ids));
    if (!ids) return -1;
    if (molecule_circular_fingerprint(mol, 5, ids, count) != (int)count) {
        if (ids != stack_ids) free(ids);
        return -1;
    }
    for (int order = 1; order <= 5; order++)
        IC[order] = environment_entropy(ids + order * n_heavy, n_heavy);
    if (ids != stack_ids) free(ids);

    double log2n = log2((double)n_heavy);
    double SIC0 = log2n > 0 ? IC[0] / log2n : 0;
    double SIC1 = log2n > 0 ? IC[1] / log2n : 0;
    double SIC2 = log2n > 0 ? IC[2] / log2n : 0;

    /* ===== CIC: Complementary Information Content ===== */
    /* CIC = log2(n) - IC */
    double CIC0 = log2n - IC[0];
    double CIC1 = log2n - IC[1];
    double CIC2 = log2n - IC[2];

    /* ===== TIC: Total Information Content ===== */
    /* TIC = n * IC */
    double TIC0 = n_heavy * IC[0];
    double TIC1 = n_heavy * IC[1];
    double TIC2 = n_heavy * IC[2];

    /* ===== BIC: Bonding Information Content ===== */
    /* Based on bond type distribution */
    int edges = 0, bond_counts[4] = {0};  /* single, double, triple, aromatic, etc. */
    for (int b = 0; b < mol->num_bonds; b++) {
        const bond_t* bond = &mol->bonds[b];
        if (mol->atoms[bond->atom1].element == ELEM_H ||
            mol->atoms[bond->atom2].element == ELEM_H) continue;
        edges++;
        int idx = 0;
        if (bond->aromatic) idx = 3;
        else if (bond->type == BOND_TRIPLE) idx = 2;
        else if (bond->type == BOND_DOUBLE) idx = 1;
        else idx = 0;
        bond_counts[idx]++;
    }
    double BIC = shannon_entropy(bond_counts, 4, edges);

    /* ===== Neighborhood Complexity ===== */
    /* Based on degree distribution */
    int degree_counts[MAX_NEIGHBORS + 1] = {0};
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        int d = heavy_degree(mol, &mol->atoms[i]);
        degree_counts[d]++;
    }
    double NC = shannon_entropy(degree_counts, MAX_NEIGHBORS + 1, n_heavy);

    /* ===== Ring Information Content ===== */
    /* Based on ring size distribution */
    int ring_counts[MAX_RING_SIZE + 1] = {0};
    for (int r = 0; r < mol->num_rings; r++) {
        int size = mol->rings[r].size;
        if (size >= 3 && size <= MAX_RING_SIZE) ring_counts[size]++;
    }
    double RIC = shannon_entropy(ring_counts, MAX_RING_SIZE + 1, mol->num_rings);

    /* ===== Heteroatom Information Content ===== */
    /* Based on heteroatom type distribution */
    int n_hetero = n_heavy - elem_counts[ELEM_C];
    elem_counts[ELEM_C] = 0;
    double HIC = shannon_entropy(elem_counts, ELEM_Og + 1, n_hetero);

    double connections;
    if (!bertz_connections(mol, &connections)) return -1;

    /* Store results */
    int idx = 0;
    values[idx++].d = IC[0];    /* 0: IC0 */
    values[idx++].d = IC[1];    /* 1: IC1 */
    values[idx++].d = IC[2];    /* 2: IC2 */
    values[idx++].d = IC[3];    /* 3: IC3 */
    values[idx++].d = IC[4];    /* 4: IC4 */
    values[idx++].d = IC[5];    /* 5: IC5 */
    values[idx++].d = SIC0;     /* 6: SIC0 */
    values[idx++].d = SIC1;     /* 7: SIC1 */
    values[idx++].d = SIC2;     /* 8: SIC2 */
    values[idx++].d = CIC0;     /* 9: CIC0 */
    values[idx++].d = CIC1;     /* 10: CIC1 */
    values[idx++].d = CIC2;     /* 11: CIC2 */
    values[idx++].d = TIC0;     /* 12: TIC0 */
    values[idx++].d = TIC1;     /* 13: TIC1 */
    values[idx++].d = TIC2;     /* 14: TIC2 */
    values[idx++].d = BIC;      /* 15: BIC */
    values[idx++].d = NC;       /* 16: Neighborhood Complexity */
    values[idx++].d = RIC;      /* 17: Ring Info Content */
    values[idx++].d = HIC;      /* 18: Heteroatom Info Content */
    values[idx++].d = TIC0 + connections;    /* 19: Bertz Complexity */
    values[idx++].d = (double)n_heavy;              /* 20: n for reference */
    values[idx++].d = log2n;                        /* 21: log2(n) */
    values[idx++].d = (n_heavy > 0) ? IC[1] * n_heavy : 0.0;  /* 22: Scaled IC1 */
    values[idx++].d = (n_heavy > 0) ? NC * n_heavy : 0.0;     /* 23: Scaled NC */

    return NUM_IC_DESCRIPTORS;
}

/* ============================================================================
 * Individual Descriptor Functions with Caching
 * ============================================================================ */

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_ic_all, NUM_IC_DESCRIPTORS)

#define DEFINE_IC_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

DEFINE_IC_FUNC(ic0, 0)
DEFINE_IC_FUNC(ic1, 1)
DEFINE_IC_FUNC(ic2, 2)
DEFINE_IC_FUNC(ic3, 3)
DEFINE_IC_FUNC(ic4, 4)
DEFINE_IC_FUNC(ic5, 5)
DEFINE_IC_FUNC(sic0, 6)
DEFINE_IC_FUNC(sic1, 7)
DEFINE_IC_FUNC(sic2, 8)
DEFINE_IC_FUNC(cic0, 9)
DEFINE_IC_FUNC(cic1, 10)
DEFINE_IC_FUNC(cic2, 11)
DEFINE_IC_FUNC(tic0, 12)
DEFINE_IC_FUNC(tic1, 13)
DEFINE_IC_FUNC(tic2, 14)
DEFINE_IC_FUNC(bic, 15)
DEFINE_IC_FUNC(nc, 16)
DEFINE_IC_FUNC(ric, 17)
DEFINE_IC_FUNC(hic, 18)
cchem_status_t descriptor_bertz(const molecule_t* mol, descriptor_value_t* value) {
    return cached_value(mol, 19, value);
}
DEFINE_IC_FUNC(ic_n, 20)
DEFINE_IC_FUNC(ic_log2n, 21)
DEFINE_IC_FUNC(ic1_scaled, 22)
DEFINE_IC_FUNC(nc_scaled, 23)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_IC(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_infocontent(void) {
    /* Information Content orders 0-5 */
    REGISTER_IC("IC0", "Information content order 0", desc_ic0);
    REGISTER_IC("IC1", "Information content order 1", desc_ic1);
    REGISTER_IC("IC2", "Information content order 2", desc_ic2);
    REGISTER_IC("IC3", "Information content order 3", desc_ic3);
    REGISTER_IC("IC4", "Information content order 4", desc_ic4);
    REGISTER_IC("IC5", "Information content order 5", desc_ic5);

    /* Structural Information Content */
    REGISTER_IC("SIC0", "Structural IC order 0", desc_sic0);
    REGISTER_IC("SIC1", "Structural IC order 1", desc_sic1);
    REGISTER_IC("SIC2", "Structural IC order 2", desc_sic2);

    /* Complementary Information Content */
    REGISTER_IC("CIC0", "Complementary IC order 0", desc_cic0);
    REGISTER_IC("CIC1", "Complementary IC order 1", desc_cic1);
    REGISTER_IC("CIC2", "Complementary IC order 2", desc_cic2);

    /* Total Information Content */
    REGISTER_IC("TIC0", "Total IC order 0", desc_tic0);
    REGISTER_IC("TIC1", "Total IC order 1", desc_tic1);
    REGISTER_IC("TIC2", "Total IC order 2", desc_tic2);

    /* Bonding and complexity */
    REGISTER_IC("BIC", "Bonding information content", desc_bic);
    REGISTER_IC("NeighborComplexity", "Neighborhood complexity", desc_nc);
    REGISTER_IC("RingIC", "Ring information content", desc_ric);
    REGISTER_IC("HeteroIC", "Heteroatom information content", desc_hic);
    REGISTER_IC("BertzCT", "Bertz complexity index", descriptor_bertz);

    /* Reference values */
    REGISTER_IC("IC_N", "Number of atoms for IC", desc_ic_n);
    REGISTER_IC("IC_Log2N", "Log2(n) for IC normalization", desc_ic_log2n);
    REGISTER_IC("IC1_Scaled", "Scaled IC1 (IC1 * n)", desc_ic1_scaled);
    REGISTER_IC("NC_Scaled", "Scaled neighborhood complexity", desc_nc_scaled);
}
