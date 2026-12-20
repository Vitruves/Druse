/* Extended topochemical atom indices (Roy & Chatterjee).
 * Follow the Mordred ETA definitions. Alpha and epsilon depend on the
 * periodic table. The reference molecule is the all-carbon, all-single
 * skeleton. Epsilon 4 instead saturates C-C bonds in the actual solute. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "chemistry.h"
#include "fast_linalg.h"
#include "../canonicalizer/aromaticity.h"

enum { NUM_ETA_DESCRIPTORS = 24 };

typedef struct {
    double alpha, epsilon, beta, root_gamma, root_reference;
} eta_atom_t;

static double epsilon_mean(double heavy, int n, int h) {
    return (heavy + .3*h) / (n + h);
}

int descriptors_compute_eta_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    for (int k = 0; k < NUM_ETA_DESCRIPTORS; k++) values[k].d = NAN;
    if (mol->num_fragments > 1 || !mol->num_atoms) return NUM_ETA_DESCRIPTORS;
    eta_atom_t stack_v[128];
    eta_atom_t* v = (mol->num_atoms <= 128) ? stack_v : calloc(mol->num_atoms, sizeof(*v));
    if (!v) return -1;
    if (v == stack_v) memset(v, 0, (size_t)mol->num_atoms * sizeof(*v));

    int n = 0, h = 0, hetero_h = 0, saturated_h = 0, reference_h = 0;
    double alpha = 0, eps = 0, shape[5] = {0}, sigma = 0, non_sigma = 0;
    bool reference = true, aromatic = false;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        int outer = outer_electrons(a->element), period = element_period(a->element);
        if (!outer || period <= 1) goto done;
        int d = heavy_degree(mol, a), nh = attached_h(mol, a);
        n++;
        h += nh;
        /* Refill open valences on the hypothetical saturated molecule.
         * This affects radicals, while the actual epsilon values above
         * retain exactly the H count given in the input. */
        if (a->h_count >= 0) {
            int target_h;
            if (a->element == ELEM_C && a->charge > 0) {
                int valence = 4 - a->charge;
                int bond_sum = atom_bond_valence(a, mol);
                target_h = (bond_sum >= 0 && valence > bond_sum) ? valence - bond_sum : 0;
            } else {
                atom_t filled = *a;
                filled.h_count = -1;
                target_h = atom_calc_implicit_h(&filled, mol);
            }
            int extra = target_h - a->implicit_h_count;
            if (extra > 0) saturated_h += extra;
        }
        if (a->element != ELEM_C) hetero_h += nh;
        reference_h += 4 - d;
        if (d > 4) reference = false;
        v[i].alpha = (double)(a->element - outer) / (outer * (period - 1));
        v[i].epsilon = .3*outer - v[i].alpha;
        alpha += v[i].alpha;
        eps += v[i].epsilon;
        if (d <= 4) shape[d] += v[i].alpha;
        v[i].root_reference = d ? 1 / sqrt((double)d) : 0;

        /* A localized aromatic pi bond has weight 2. Each of its two
         * donors contributes one to the molecular non-sigma total. */
        if (a->aromatic && a->pi_electrons == 1) {
            aromatic = true;
            v[i].beta += 2;
            non_sigma += 1;
        }
        /* A conjugating non-ring lone pair contributes once per atom. */
        if (!a->ring_count && outer > atom_bond_valence(a, mol) + a->implicit_h_count) {
            for (int j = 0; j < a->num_neighbors; j++) {
                if (!mol->atoms[a->neighbors[j]].aromatic) continue;
                non_sigma += .5;
                v[i].beta += .5;
                break;
            }
        }
    }
    if (!n) goto done;
    int pairs = aromatic ? aromatic_carbon_pairs(mol) : 0;
    if (pairs < 0) {
        if (v != stack_v) free(v);
        return -1;
    }
    saturated_h += 2*pairs;
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        int i = b->atom1, j = b->atom2;
        element_t x = mol->atoms[i].element, y = mol->atoms[j].element;
        if (x == ELEM_H || y == ELEM_H) continue;
        /* The cutoff is strict. Exactly 0.3 (e.g. Cr-N) belongs in
         * the lower bin, with or without fused multiply-add. */
        bool polar = fabs(v[i].epsilon - v[j].epsilon) > .3 + 1e-12;
        double s = polar ? .75 : .5;
        int pi = b->aromatic ? 0 : bond_get_int_order(b) - 1;
        double ns = pi * (polar ? 1.5 : 1);
        if (x == ELEM_C && y == ELEM_C) saturated_h += 2*pi;
        sigma += s;
        non_sigma += ns;
        v[i].beta += s + ns;
        v[j].beta += s + ns;
    }

    double eta = 0, eta_r = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        if (v[i].beta > 0) v[i].root_gamma = sqrt(v[i].alpha / v[i].beta);
    fast_graph_t* g = fast_graph_get(mol);
    if (!g || !fast_graph_ensure_bfs(g)) {
        if (v != stack_v) free(v);
        return -1;
    }
    int nh = g->n;
    for (int hi = 0; hi < nh; hi++) {
        int i = g->h2a[hi];
        double gi = v[i].root_gamma;
        double ri = v[i].root_reference;
        const int16_t* row = g->dist + (size_t)hi * (size_t)nh;
        for (int hj = hi + 1; hj < nh; hj++) {
            int d = row[hj];
            if (d <= 0) continue;
            int j = g->h2a[hj];
            eta += gi * v[j].root_gamma / d;
            eta_r += ri * v[j].root_reference / d;
        }
    }

    values[0].d = shape[3] / alpha;
    values[1].d = shape[4] / alpha;
    values[2].d = shape[1] / alpha;
    values[3].d = reference ? fmax(alpha / n - .5, 0) : NAN;
    values[4].d = reference ? fmax(.5 - alpha / n, 0) : NAN;
    values[5].d = epsilon_mean(eps, n, h);
    values[6].d = eps / n;
    values[7].d = reference ? epsilon_mean(.7*n, n, reference_h) : NAN;
    values[8].d = epsilon_mean(eps, n, h + saturated_h);
    values[9].d = epsilon_mean(eps, n, hetero_h);
    values[10].d = sigma;
    values[11].d = non_sigma;
    values[12].d = eps ? alpha / eps : NAN;
    values[13].d = non_sigma - sigma;
    values[14].d = values[5].d - values[7].d;
    values[15].d = eta;
    values[16].d = reference ? eta_r : NAN;
    values[17].d = eta / n;
    values[18].d = values[16].d - eta;
    values[19].d = alpha;
    values[20].d = alpha / n;
    values[21].d = values[3].d + values[4].d;
    values[22].d = values[5].d + values[6].d + values[7].d;
    values[23].d = eta;
done:
    if (v != stack_v) free(v);
    return NUM_ETA_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_eta_all, NUM_ETA_DESCRIPTORS)

#define ETA_COLUMNS(X) \
    X(Shape_Y, 0, "Core fraction on degree-three atoms") \
    X(Shape_X, 1, "Core fraction on degree-four atoms") \
    X(Shape_P, 2, "Core fraction on terminal atoms") \
    X(dAlpha_A, 3, "Positive excess mean core count over carbon") \
    X(dAlpha_B, 4, "Positive deficit in mean core count relative to carbon") \
    X(Epsilon_1, 5, "Mean epsilon including H") \
    X(Epsilon_2, 6, "Mean epsilon of heavy atoms") \
    X(Epsilon_3, 7, "Mean epsilon of the saturated carbon reference including H") \
    X(Epsilon_4, 8, "Mean epsilon after saturation of C-C bonds including H") \
    X(Epsilon_5, 9, "Mean epsilon including only heteroatom-bound H") \
    X(BetaS, 10, "Sigma valence electron mobility") \
    X(BetaNS, 11, "Non-sigma valence electron mobility including conjugation") \
    X(Psi_1, 12, "Mean core count divided by heavy-atom epsilon") \
    X(dBeta, 13, "Non-sigma minus sigma mobility") \
    X(dEpsilon, 14, "Epsilon 1 minus epsilon 3 (type A)") \
    X(Eta, 15, "Global composite index") \
    X(EtaR, 16, "Global composite index on the carbon reference") \
    X(EtaP, 17, "Composite index per heavy atom") \
    X(EtaF, 18, "Functionality index (reference minus actual)") \
    X(Alpha, 19, "Total core count") \
    X(AlphaMean, 20, "Mean core count per heavy atom") \
    X(dAlpha, 21, "Absolute difference between mean and carbon core counts") \
    X(EpsilonSum, 22, "Sum of epsilon 1, 2 and 3") \
    X(EtaTotal, 23, "Global composite index (alias of ETA_Eta)")

#define ACCESSOR(name, i, text) \
static cchem_status_t eta_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, i, value); \
}
ETA_COLUMNS(ACCESSOR)

void descriptors_register_eta(void) {
#define DEF(key, i, text) { .name = "ETA_" #key, .description = text, \
    .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE, .compute = eta_##key },
    static const descriptor_def_t defs[] = { ETA_COLUMNS(DEF) };
#undef DEF
    for (int i = 0; i < NUM_ETA_DESCRIPTORS; i++) descriptor_register(&defs[i]);
}
