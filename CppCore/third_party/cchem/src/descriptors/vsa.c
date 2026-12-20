/* Labute approximate surface area and atom-property partitions.
 * P. Labute, J. Mol. Graph. Model. 18 (2000), 464-477.
 * Radii, overlap approximation and bin boundaries follow RDKit (BSD). */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#include "cache.h"
#include "chemistry.h"
#include "charges.h"
#include "crippen.h"
#include "distances.h"

static const double logp_bins[] = {-0.4, -0.2, 0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6};
static const double mr_bins[] = {1.29, 1.82, 2.24, 2.45, 2.75, 3.05, 3.63, 3.8, 4};
static const double charge_bins[] = {-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0,
                                     0.05, 0.10, 0.15, 0.20, 0.25, 0.30};
static const double estate_bins[] = {-0.39, 0.29, 0.717, 1.165, 1.54, 1.807, 2.05, 4.69, 9.17, 15};
static const double area_bins[] = {4.78, 5, 5.41, 5.74, 6, 6.07, 6.45, 7, 11};

#define N_BINS(bounds) (1 + sizeof(bounds) / sizeof((bounds)[0]))
enum {
    SlogP_VSA = 0,
    SMR_VSA = SlogP_VSA + N_BINS(logp_bins),
    PEOE_VSA = SMR_VSA + N_BINS(mr_bins),
    EState_VSA = PEOE_VSA + N_BINS(charge_bins),
    VSA_EState = EState_VSA + N_BINS(estate_bins),
    LabuteASA = VSA_EState + N_BINS(area_bins),
    NUM_VSA
};

/* Left-closed, right-open intervals. */
static int bin(double x, const double* bounds, int n) {
    int i = 0;
    /* Sums such as E-State may equal a bin edge analytically but
     * differ by a few ulps depending on the order of the atoms. */
    while (i < n - 1 && x >= bounds[i] - 8 * DBL_EPSILON * fabs(bounds[i])) i++;
    return i;
}

static double overlap(double r, double other, double d) {
    return d > 0 ? other * other - (r - d) * (r - d) / d : 0;
}

static double labute_atom_area_uncached(const molecule_t* mol, const atom_t* a, double* h_overlap) {
    const double pi = 3.14159265358979323846;
    const double rh = bond_radius(ELEM_H);
    double r = bond_radius(a->element);
    /* Labute's H correction is applied once per heavy atom. Its
     * separate contribution belongs to the total, not the bins. */
    double loss = overlap(r, rh, r + rh);
    if (h_overlap) *h_overlap += overlap(rh, r, r + rh);
    for (int j = 0; j < a->num_neighbors; j++) {
        const atom_t* other = &mol->atoms[a->neighbors[j]];
        if (other->element == ELEM_H) continue;
        const bond_t* b = &mol->bonds[a->neighbor_bonds[j]];
        double shift = b->aromatic ? 0.1 : b->type == BOND_DOUBLE ? 0.2 :
                       b->type == BOND_TRIPLE ? 0.3 : 0;
        double rj = bond_radius(other->element);
        loss += overlap(r, rj, fmax(fabs(r - rj), r + rj - shift));
    }
    return pi * r * (4 * r - loss);
}

/* Shared per-molecule Labute atom area cache (reused across vsa.c and cpsa.c). */
typedef struct {
    const molecule_t* owner;
    uint64_t generation;
    int num_atoms;
    double h_overlap;
    double areas[MAX_ATOMS];
} labute_cache_t;

static _Thread_local labute_cache_t g_labute_cache;

static bool labute_ensure_cache(const molecule_t* mol) {
    uint64_t token = descriptor_cache_generation();
    if (!token || !mol || mol->num_atoms > MAX_ATOMS) return false;
    if (g_labute_cache.generation == token && g_labute_cache.owner == mol) return true;

    g_labute_cache.generation = 0;
    double h_ov = 0.0;
    int n = mol->num_atoms;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        g_labute_cache.areas[i] = (a->element == ELEM_H) ? 0.0
                                  : labute_atom_area_uncached(mol, a, &h_ov);
    }
    g_labute_cache.h_overlap = h_ov;
    g_labute_cache.num_atoms = n;
    g_labute_cache.owner = mol;
    g_labute_cache.generation = token;
    return true;
}

double labute_atom_area(const molecule_t* mol, const atom_t* a, double* h_overlap) {
    if (a && a->element != ELEM_H && labute_ensure_cache(mol)) {
        ptrdiff_t idx = a - mol->atoms;
        if (idx >= 0 && idx < g_labute_cache.num_atoms) {
            if (h_overlap) {
                const double rh = bond_radius(ELEM_H);
                double r = bond_radius(a->element);
                *h_overlap += overlap(rh, r, r + rh);
            }
            return g_labute_cache.areas[idx];
        }
    }
    return labute_atom_area_uncached(mol, a, h_overlap);
}

double labute_h_area(double h_overlap) {
    const double pi = 3.14159265358979323846;
    const double rh = bond_radius(ELEM_H);
    return fabs(h_overlap) > 1e-4 ? pi * rh * (4 * rh - h_overlap) : 0;
}

static int compute_vsa(const molecule_t* mol, descriptor_value_t* values) {
    const double* charges = gasteiger_charges(mol);
    const distance_stats_t* stats = distance_stats(mol);
    if (!charges || !stats) return -1;
    memset(values, 0, NUM_VSA * sizeof(*values));
    bool cached = labute_ensure_cache(mol);
    double h_overlap = cached ? g_labute_cache.h_overlap : 0.0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        double area = cached ? g_labute_cache.areas[i] : labute_atom_area_uncached(mol, a, &h_overlap);
        wc_contribution_t wc = wc_contributions[wc_atom_type(mol, a)];
        values[SlogP_VSA + bin(wc.logp, logp_bins, N_BINS(logp_bins))].d += area;
        values[SMR_VSA + bin(wc.mr, mr_bins, N_BINS(mr_bins))].d += area;
        values[PEOE_VSA + bin(charges[i], charge_bins, N_BINS(charge_bins))].d += area;
        values[EState_VSA + bin(stats->estate[i], estate_bins, N_BINS(estate_bins))].d += area;
        values[VSA_EState + bin(area, area_bins, N_BINS(area_bins))].d += stats->estate[i];
        values[LabuteASA].d += area;
    }
    values[LabuteASA].d += labute_h_area(h_overlap);
    return NUM_VSA;
}

DEFINE_DESCRIPTOR_CACHE(compute_vsa, NUM_VSA)

#define TEN_BINS(X, group) \
    X(group, 1) X(group, 2) X(group, 3) X(group, 4) X(group, 5) \
    X(group, 6) X(group, 7) X(group, 8) X(group, 9) X(group, 10)
#define VSA_BINS(X) \
    TEN_BINS(X, SlogP_VSA) X(SlogP_VSA, 11) X(SlogP_VSA, 12) \
    TEN_BINS(X, SMR_VSA) \
    TEN_BINS(X, PEOE_VSA) X(PEOE_VSA, 11) X(PEOE_VSA, 12) X(PEOE_VSA, 13) X(PEOE_VSA, 14) \
    TEN_BINS(X, EState_VSA) X(EState_VSA, 11) \
    TEN_BINS(X, VSA_EState)

#define VSA_FUNC(group, n) \
static cchem_status_t desc_##group##n(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, group + n - 1, value); \
}
VSA_BINS(VSA_FUNC)

static cchem_status_t desc_labute_asa(const molecule_t* mol, descriptor_value_t* value) {
    return cached_value(mol, LabuteASA, value);
}

void descriptors_register_vsa(void) {
#define REGISTER_BIN(group, n) { .name = #group #n, .description = #group " bin " #n, \
    .category = DESC_CATEGORY_STERIC, .value_type = DESC_VALUE_DOUBLE, .compute = desc_##group##n },
    static const descriptor_def_t defs[] = {
        VSA_BINS(REGISTER_BIN)
        { .name = "LabuteASA", .description = "Labute approximate surface area (A^2)",
          .category = DESC_CATEGORY_STERIC, .value_type = DESC_VALUE_DOUBLE, .compute = desc_labute_asa }
    };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_VSA, "Missing VSA bins");
    for (int i = 0; i < NUM_VSA; i++) descriptor_register(&defs[i]);
}
