/* Gasteiger & Marsili, Tetrahedron 36 (1980), 3219-3228.
 * Parameters and 12-step convention from RDKit (BSD, see LICENSE-RDKit.txt).
 * Atoms without parameters keep their formal charge. */
#include <stdlib.h>
#include <string.h>
#include "cchem/utils/descriptors.h"
#include "chemistry.h"
#include "charges.h"

typedef struct { double a, b, c; } params_t;
static const params_t hydrogen = {7.17, 6.24, -0.56};
static const double hydrogen_ionization = 20.02;

static params_t parameters(element_t e, int hyb) {
    switch (e) {
        case ELEM_H: return hydrogen;
        case ELEM_C:
            if (hyb == 1) return (params_t){10.39, 9.45, 0.73};
            if (hyb == 2) return (params_t){8.79, 9.32, 1.51};
            return (params_t){7.98, 9.18, 1.88};
        case ELEM_N:
            if (hyb == 1) return (params_t){15.68, 11.7, -0.27};
            if (hyb == 2) return (params_t){12.87, 11.15, 0.85};
            return (params_t){11.54, 10.82, 1.36};
        case ELEM_O:
            if (hyb == 2) return (params_t){17.07, 13.79, 0.47};
            return (params_t){14.18, 12.92, 1.39};
        case ELEM_F:  return (params_t){14.66, 13.85, 2.31};
        case ELEM_Cl: return (params_t){11.00, 9.69, 1.35};
        case ELEM_Br: return (params_t){10.08, 8.47, 1.16};
        case ELEM_I:  return (params_t){9.90, 7.96, 0.96};
        case ELEM_S:
            if (hyb == 2) return (params_t){10.88, 9.49, 1.33};
            return (params_t){10.14, 9.13, 1.38};
        case ELEM_P:
            if (hyb == 2) return (params_t){9.665, 8.530, 0.735};
            return (params_t){8.90, 8.24, 0.96};
        case ELEM_Si:
            if (hyb == 1) return (params_t){9.065, 7.027, -0.002};
            if (hyb == 2) return (params_t){7.905, 6.748, 0.443};
            return (params_t){7.300, 6.567, 0.657};
        case ELEM_B:
            if (hyb == 2) return (params_t){6.420, 6.807, 1.322};
            return (params_t){5.980, 6.820, 1.605};
        case ELEM_Be:
            if (hyb == 2) return (params_t){4.005, 6.725, 3.035};
            return (params_t){3.845, 6.755, 3.165};
        case ELEM_Mg:
            if (hyb == 1) return (params_t){4.040, 5.472, 1.823};
            if (hyb == 2) return (params_t){3.565, 5.572, 2.197};
            return (params_t){3.300, 5.587, 2.447};
        case ELEM_Al:
            if (hyb == 2) return (params_t){5.795, 5.020, 0.695};
            return (params_t){5.375, 4.953, 0.867};
        default: return (params_t){0};
    }
}

typedef struct {
    params_t p;
    double inv_ion, energy, h_charge;
} site_t;

/* Distribute charge between conjugated atoms of the same element
 * separated by two bonds, e.g. O-C=O, N-C=N or the O atoms in a nitro group. */
static void initial_charges(const molecule_t* mol, double* q) {
    memset(q, 0, mol->num_atoms * sizeof(*q));
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (!a->charge) continue;
        int group[1 + MAX_NEIGHBORS * MAX_NEIGHBORS] = {i};
        int count = 1;
        for (int j = 0; j < a->num_neighbors; j++) {
            if (!conjugated_bond(mol, &mol->bonds[a->neighbor_bonds[j]])) continue;
            const atom_t* c = &mol->atoms[a->neighbors[j]];
            for (int k = 0; k < c->num_neighbors; k++) {
                int other = c->neighbors[k];
                if (other == i || a->element != mol->atoms[other].element ||
                    !conjugated_bond(mol, &mol->bonds[c->neighbor_bonds[k]])) continue;
                bool seen = false;
                for (int p = 1; p < count; p++) seen |= group[p] == other;
                if (!seen) group[count++] = other;
            }
        }
        /* Distribute each formal charge once. Conjugated neighborhoods
         * can overlap, so overwriting a previous share would both lose
         * charge and make the result depend on input atom order. */
        for (int j = 0; j < count; j++) q[group[j]] += (double)a->charge / count;
    }
}

static inline double energy(params_t p, double q) {
    return p.a + q * (p.b + p.c * q);
}

static _Thread_local double g_q_heavy[MAX_ATOMS];
static _Thread_local double g_q_imph[MAX_ATOMS];
static _Thread_local const molecule_t* g_q_owner;
static _Thread_local uint64_t g_q_generation;

const double* gasteiger_charges(const molecule_t* mol) {
    uint64_t token = descriptor_cache_generation();
    if (token && g_q_generation == token && g_q_owner == mol) return g_q_heavy;
    int n = mol->num_atoms;
    if (n < 0 || n > MAX_ATOMS) return NULL;
    if (n == 0) {
        g_q_generation = token;
        g_q_owner = mol;
        return g_q_heavy;
    }
    double* q = g_q_heavy;
    site_t stack_sites[128];
    site_t* sites = (n <= 128) ? stack_sites : calloc((size_t)n, sizeof(*sites));
    if (!sites) return NULL;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        params_t p = parameters(a->element, local_hybridization(mol, a));
        sites[i].p = p;
        double ion = a->element == ELEM_H ? hydrogen_ionization : p.a + p.b + p.c;
        sites[i].inv_ion = (ion != 0.0) ? (1.0 / ion) : 0.0;
        sites[i].energy = 0.0;
        sites[i].h_charge = 0.0;
    }
    initial_charges(mol, q);
    const double inv_h_ion = 1.0 / hydrogen_ionization;
    double damping = 0.5;
    for (int step = 0; step < 12; step++, damping *= 0.5) {
        /* Evaluate all energies before changing any charge. */
        for (int i = 0; i < n; i++) sites[i].energy = energy(sites[i].p, q[i]);
        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[i];
            site_t* s = &sites[i];
            double si = s->inv_ion;
            if (si == 0.0) continue;
            double se = s->energy;
            double delta = 0.0;
            int nnb = a->num_neighbors;
            for (int k = 0; k < nnb; k++) {
                const site_t* t = &sites[a->neighbors[k]];
                double ti = t->inv_ion;
                if (ti == 0.0) continue;
                double diff = t->energy - se;
                delta += diff * (diff < 0.0 ? ti : si);
            }
            if (a->implicit_h_count) {
                double diff = energy(hydrogen, s->h_charge) - se;
                double dq = diff * (diff < 0.0 ? inv_h_ion : si);
                delta += a->implicit_h_count * dq;
                s->h_charge -= damping * dq;
            }
            q[i] += damping * delta;
        }
    }
    for (int i = 0; i < n; i++) {
        g_q_imph[i] = mol->atoms[i].implicit_h_count ? sites[i].h_charge : 0.0;
    }
    if (sites != stack_sites) free(sites);
    g_q_generation = token;
    g_q_owner = mol;
    return q;
}

const double* gasteiger_h_charges(const molecule_t* mol) {
    if (!gasteiger_charges(mol)) return NULL;
    return g_q_imph;
}
