/* Burden matrices on the hydrogen-suppressed graph. The BCUT2D
 * convention uses 1/sqrt(bond order) for edges and 0.001 elsewhere.
 * Keep the original three high/low ranks for every property. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "charges.h"
#include "chemistry.h"
#include "crippen.h"
#include "fast_linalg.h"
#include "spectrum.h"

#include "properties.h"

/* Common oxidation states (most common positive) */
static const double BCUT_OXIDATION[ELEM_Og + 1] = {
    [ELEM_H]  = 1,   [ELEM_C]  = 4,   [ELEM_N]  = 3,
    [ELEM_O]  = -2,  [ELEM_F]  = -1,  [ELEM_P]  = 5,
    [ELEM_S]  = 6,   [ELEM_Cl] = -1,  [ELEM_Br] = -1,
    [ELEM_I]  = -1,  [ELEM_Si] = 4,   [ELEM_B]  = 3,
    [ELEM_Se] = 4,   [ELEM_As] = 5,
};

/* Expected lone pairs at neutral state */
static const double BCUT_LONE_PAIRS[ELEM_Og + 1] = {
    [ELEM_H]  = 0,  [ELEM_C]  = 0,  [ELEM_N]  = 1,
    [ELEM_O]  = 2,  [ELEM_F]  = 3,  [ELEM_P]  = 1,
    [ELEM_S]  = 2,  [ELEM_Cl] = 3,  [ELEM_Br] = 3,
    [ELEM_I]  = 3,  [ELEM_Si] = 0,  [ELEM_B]  = 0,
    [ELEM_Se] = 2,  [ELEM_As] = 1,
};

typedef enum {
    MASS, CHARGE, EN, POL, IP, DONOR, ACCEPTOR, LOGP,
    EA, RADIUS, VALENCE, VOLUME, OXIDATION, PAIRS, AROMATIC, RINGS,
    MR, PROPERTY_COUNT
} property_t;

static double diagonal(const molecule_t* mol, int i, property_t property, const double* charge) {
    const atom_t* a = &mol->atoms[i];
    element_t e = a->element;
    switch (property) {
        case MASS: return atom_mass(a, false);
        case CHARGE: return charge[i];
        case DONOR: return hbond_donor(mol, a);
        case ACCEPTOR: return hbond_acceptor(mol, a);
        case LOGP: return wc_contributions[wc_atom_type(mol, a)].logp;
        case MR: return wc_contributions[wc_atom_type(mol, a)].mr;
        case VALENCE: return outer_electrons(e);
        case AROMATIC: return a->aromatic;
        case RINGS: return a->ring_count;
        default: break;
    }
    const elem_props_t* p = get_elem_props(e);
    switch (property) {
        case EN: return p->sanderson;
        case POL: return p->polz;
        case IP: return p->ie;
        case EA: return p->ea;
        case RADIUS: return p->rcov;
        case VOLUME: return p->vdw;
        case OXIDATION: return (e >= ELEM_H && e <= ELEM_Og && BCUT_OXIDATION[e]) ? BCUT_OXIDATION[e] : NAN;
        case PAIRS: return (e >= ELEM_H && e <= ELEM_Og && BCUT_OXIDATION[e]) ? BCUT_LONE_PAIRS[e] : NAN;
        default: return NAN;
    }
}

/* Shared per-molecule Burden base matrix (off-diagonal B_0, cached once per molecule)
 * and reusable scratch buffers so 17 BCUT properties do zero malloc/free churn
 * and constant-diagonal properties reuse lambda(B_0) + c without an extra eigensolve. */
typedef struct {
    const molecule_t* owner;
    uint64_t generation;
    int n;
    bool base_eig_done;
    double base_extrema[6];
    bool wc_done;
    int cap_n;
    int cap_n2;
    int* wc_types;
    double* base;
    double* work;
    double* work2;
    double* eig;
} bcut_arena_t;

static _Thread_local bcut_arena_t g_bcut;

static inline double inv_sqrt_bond_order(const bond_t* b) {
    double bo = bond_get_order(b);
    if (bo == 1.0) return 1.0;
    if (bo == 1.5) return 0.81649658092772603273; /* 1 / sqrt(1.5) */
    if (bo == 2.0) return 0.70710678118654752440; /* 1 / sqrt(2.0) */
    if (bo == 3.0) return 0.57735026918962576451; /* 1 / sqrt(3.0) */
    return bo > 0.0 ? 1.0 / sqrt(bo) : 0.001;
}

static bool bcut_ensure_base(const molecule_t* mol, fast_graph_t* g, uint64_t gen) {
    if (gen && g_bcut.generation == gen && g_bcut.owner == mol) return true;
    int n = g->n;
    g_bcut.generation = 0;
    g_bcut.n = n;
    g_bcut.base_eig_done = false;
    g_bcut.wc_done = false;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) {
        g_bcut.owner = mol;
        g_bcut.generation = gen;
        return true;
    }
    if (n > g_bcut.cap_n) {
        int nc = n < 64 ? 64 : n * 2;
        int* wt = realloc(g_bcut.wc_types, (size_t)nc * sizeof(int));
        double* eg = realloc(g_bcut.eig, (size_t)nc * sizeof(double));
        if (!wt || !eg) {
            if (wt) g_bcut.wc_types = wt;
            if (eg) g_bcut.eig = eg;
            return false;
        }
        g_bcut.wc_types = wt;
        g_bcut.eig = eg;
        g_bcut.cap_n = nc;
    }
    int n2 = n * n;
    if (n2 > g_bcut.cap_n2) {
        int nc = n2 < 4096 ? 4096 : n2;
        double* b  = realloc(g_bcut.base,  (size_t)nc * sizeof(double));
        double* w  = realloc(g_bcut.work,  (size_t)nc * sizeof(double));
        double* w2 = realloc(g_bcut.work2, (size_t)nc * sizeof(double));
        if (!b || !w || !w2) {
            if (b)  g_bcut.base = b;
            if (w)  g_bcut.work = w;
            if (w2) g_bcut.work2 = w2;
            return false;
        }
        g_bcut.base = b;
        g_bcut.work = w;
        g_bcut.work2 = w2;
        g_bcut.cap_n2 = nc;
    }
    double* base = g_bcut.base;
    for (int i = 0; i < n; i++) {
        double* row = base + (size_t)i * (size_t)n;
        row[i] = 0.0;
        for (int j = i + 1; j < n; j++) row[j] = 0.001;
    }
    const int* a2h = g->a2h;
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        int i = a2h[b->atom1], j = a2h[b->atom2];
        if (i < 0 || j < 0) continue;
        int lo = i < j ? i : j;
        int hi = i < j ? j : i;
        base[(size_t)lo * (size_t)n + (size_t)hi] = inv_sqrt_bond_order(b);
    }
    g_bcut.owner = mol;
    g_bcut.generation = gen;
    return true;
}

/* Fill diag[0..n-1] for `property`. Returns:
 *   0 = normal varying diagonal, 1 = constant diagonal (all == diag[0]), -1 = contains NAN. */
static int fill_diag(const molecule_t* mol, const fast_graph_t* g, property_t property,
                     const double* charge, double* diag) {
    int n = g->n;
    if ((property == LOGP || property == MR) && !g_bcut.wc_done) {
        for (int r = 0; r < n; r++) {
            g_bcut.wc_types[r] = wc_atom_type(mol, &mol->atoms[g->h2a[r]]);
        }
        g_bcut.wc_done = true;
    }
    bool all_equal = true;
    for (int r = 0; r < n; r++) {
        double d;
        if (property == LOGP) {
            d = wc_contributions[g_bcut.wc_types[r]].logp;
        } else if (property == MR) {
            d = wc_contributions[g_bcut.wc_types[r]].mr;
        } else {
            d = diagonal(mol, g->h2a[r], property, charge);
        }
        if (!isfinite(d)) return -1;
        diag[r] = d;
        if (r > 0 && d != diag[0]) all_equal = false;
    }
    return all_equal ? 1 : 0;
}

static cchem_status_t solve_const_diag(int n, double c, double* result) {
    if (!g_bcut.base_eig_done) {
        memcpy(g_bcut.work, g_bcut.base, (size_t)n * (size_t)n * sizeof(double));
        cchem_status_t st = fast_symmetric_extrema6(g_bcut.work, n, g_bcut.base_extrema);
        if (st != CCHEM_OK) return st;
        g_bcut.base_eig_done = true;
    }
    for (int i = 0; i < 6; i++) result[i] = 0.0;
    for (int i = 0; i < n && i < 3; i++) {
        result[i] = g_bcut.base_extrema[i] + c;
        result[3 + i] = g_bcut.base_extrema[3 + i] + c;
    }
    return CCHEM_OK;
}

static bool bcut_quad_group(property_t p, property_t grp[4]) {
    switch (p) {
        case MASS: case EN: case POL: case IP:
            grp[0] = MASS; grp[1] = EN; grp[2] = POL; grp[3] = IP; return true;
        case EA: case RADIUS: case VALENCE: case VOLUME:
            grp[0] = EA; grp[1] = RADIUS; grp[2] = VALENCE; grp[3] = VOLUME; return true;
        case LOGP: case MR: case OXIDATION: case PAIRS:
            grp[0] = LOGP; grp[1] = MR; grp[2] = OXIDATION; grp[3] = PAIRS; return true;
        case DONOR: case ACCEPTOR: case AROMATIC: case RINGS:
            grp[0] = DONOR; grp[1] = ACCEPTOR; grp[2] = AROMATIC; grp[3] = RINGS; return true;
        default:
            return false;
    }
}

static property_t bcut_partner(property_t p) {
    switch (p) {
        case MASS:      return EN;
        case EN:        return MASS;
        case POL:       return IP;
        case IP:        return POL;
        case EA:        return RADIUS;
        case RADIUS:    return EA;
        case VALENCE:   return VOLUME;
        case VOLUME:    return VALENCE;
        case LOGP:      return MR;
        case MR:        return LOGP;
        case OXIDATION: return PAIRS;
        case PAIRS:     return OXIDATION;
        case DONOR:     return ACCEPTOR;
        case ACCEPTOR:  return DONOR;
        case AROMATIC:  return RINGS;
        case RINGS:     return AROMATIC;
        default:        return PROPERTY_COUNT; /* CHARGE stays unpaired */
    }
}

static cchem_status_t calculate_one(const molecule_t* mol, fast_graph_t* g,
                                    property_t property, double* result) {
    int n = g->n;
    const double* charge = property == CHARGE ? gasteiger_charges(mol) : NULL;
    if (property == CHARGE && !charge) return CCHEM_ERROR_MEMORY;

    double stack_diag[128];
    double* diag = (n <= 128) ? stack_diag : malloc((size_t)n * sizeof(double));
    if (!diag) return CCHEM_ERROR_MEMORY;

    int kind = fill_diag(mol, g, property, charge, diag);
    if (kind < 0) {
        for (int j = 0; j < 6; j++) result[j] = NAN;
        if (diag != stack_diag) free(diag);
        return CCHEM_OK;
    }
    if (kind > 0) {
        double c = diag[0];
        if (diag != stack_diag) free(diag);
        return solve_const_diag(n, c, result);
    }

    double* work = g_bcut.work;
    memcpy(work, g_bcut.base, (size_t)n * (size_t)n * sizeof(double));
    for (int r = 0; r < n; r++) work[(size_t)r * (size_t)n + (size_t)r] = diag[r];
    if (diag != stack_diag) free(diag);

    return fast_symmetric_extrema6(work, n, result);
}

/* Asking for two extrema of one matrix solves just that matrix when standalone.
 * Inside an active batch (generation != 0), cheap element-table property pairs
 * share a single 2-lane SoA NEON Householder pass (~1.7x faster per matrix). */
static cchem_status_t bcut(const molecule_t* mol, property_t property, int rank,
                           descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    static _Thread_local struct {
        const molecule_t* owner;
        uint64_t generation;
        double result[6];
    } cache[PROPERTY_COUNT];
    uint64_t generation = descriptor_cache_generation();
    if (!generation || cache[property].generation != generation || cache[property].owner != mol) {
        cache[property].generation = 0;
        fast_graph_t* g = fast_graph_get(mol);
        if (!g) return CCHEM_ERROR_MEMORY;
        int n = g->n;
        for (int i = 0; i < 6; i++) cache[property].result[i] = n > MAX_SPECTRUM_ATOMS ? NAN : 0.0;
        if (n > 0 && n <= MAX_SPECTRUM_ATOMS) {
            if (!bcut_ensure_base(mol, g, generation)) return CCHEM_ERROR_MEMORY;
            /* Inside an active batch, solve 4 BCUT matrices sharing g_bcut.base
             * simultaneously via 4-lane Quad-SoA NEON Householder (zero base memcpy). */
            property_t grp[4];
            if (generation && n > 8 && bcut_quad_group(property, grp)) {
                bool all_uncached = true;
                for (int q = 0; q < 4; q++) {
                    if (cache[grp[q]].generation == generation && cache[grp[q]].owner == mol) {
                        all_uncached = false;
                        break;
                    }
                }
                if (all_uncached) {
                    double stack_qd[512];
                    double* qd = (n <= 128) ? stack_qd : malloc((size_t)(4 * n) * sizeof(double));
                    if (!qd) return CCHEM_ERROR_MEMORY;
                    double* d0 = qd;
                    double* d1 = qd + n;
                    double* d2 = qd + 2 * n;
                    double* d3 = qd + 3 * n;
                    int k0 = fill_diag(mol, g, grp[0], NULL, d0);
                    int k1 = fill_diag(mol, g, grp[1], NULL, d1);
                    int k2 = fill_diag(mol, g, grp[2], NULL, d2);
                    int k3 = fill_diag(mol, g, grp[3], NULL, d3);
                    if (k0 == 0 && k1 == 0 && k2 == 0 && k3 == 0) {
                        cchem_status_t st = fast_bcut_quad_extrema6(
                            g_bcut.base, d0, d1, d2, d3, n,
                            cache[grp[0]].result, cache[grp[1]].result,
                            cache[grp[2]].result, cache[grp[3]].result);
                        if (qd != stack_qd) free(qd);
                        if (st != CCHEM_OK) return st;
                        for (int q = 0; q < 4; q++) {
                            cache[grp[q]].generation = generation;
                            cache[grp[q]].owner = mol;
                        }
                        value->d = cache[property].result[rank];
                        return CCHEM_OK;
                    }
                    if (qd != stack_qd) free(qd);
                }
            }
            property_t partner = generation ? bcut_partner(property) : PROPERTY_COUNT;
            bool try_pair = (partner < PROPERTY_COUNT && n > 8 &&
                             (cache[partner].generation != generation || cache[partner].owner != mol));
            if (try_pair) {
                double stack_d0[128], stack_d1[128];
                double* d0 = (n <= 128) ? stack_d0 : malloc((size_t)n * sizeof(double));
                double* d1 = (n <= 128) ? stack_d1 : malloc((size_t)n * sizeof(double));
                if (!d0 || !d1) {
                    if (d0 && d0 != stack_d0) free(d0);
                    if (d1 && d1 != stack_d1) free(d1);
                    return CCHEM_ERROR_MEMORY;
                }
                int k0 = fill_diag(mol, g, property, NULL, d0);
                int k1 = fill_diag(mol, g, partner, NULL, d1);
                if (k0 == 0 && k1 == 0) {
                    size_t nn = (size_t)n * (size_t)n;
                    double* w0 = g_bcut.work;
                    double* w1 = g_bcut.work2;
                    memcpy(w0, g_bcut.base, nn * sizeof(double));
                    memcpy(w1, g_bcut.base, nn * sizeof(double));
                    for (int r = 0; r < n; r++) {
                        w0[(size_t)r * (size_t)n + (size_t)r] = d0[r];
                        w1[(size_t)r * (size_t)n + (size_t)r] = d1[r];
                    }
                    if (d0 != stack_d0) free(d0);
                    if (d1 != stack_d1) free(d1);
                    cchem_status_t st = fast_symmetric_extrema6_pair(
                        w0, w1, n, cache[property].result, cache[partner].result);
                    if (st != CCHEM_OK) return st;
                    cache[property].generation = generation;
                    cache[property].owner = mol;
                    cache[partner].generation = generation;
                    cache[partner].owner = mol;
                    value->d = cache[property].result[rank];
                    return CCHEM_OK;
                }
                if (d0 != stack_d0) free(d0);
                if (d1 != stack_d1) free(d1);
            }
            cchem_status_t status = calculate_one(mol, g, property, cache[property].result);
            if (status != CCHEM_OK) return status;
        }
        cache[property].generation = generation;
        cache[property].owner = mol;
    }
    value->d = cache[property].result[rank];
    return CCHEM_OK;
}

#define ENTRY(prop, rank) \
static cchem_status_t prop##_##rank(const molecule_t* mol, descriptor_value_t* v) { \
    return bcut(mol, prop, rank, v); \
}
#define PROPERTY(prop) \
    ENTRY(prop, 0) ENTRY(prop, 1) ENTRY(prop, 2) ENTRY(prop, 3) ENTRY(prop, 4) ENTRY(prop, 5)
PROPERTY(MASS)
PROPERTY(CHARGE)
PROPERTY(EN)
PROPERTY(POL)
PROPERTY(IP)
PROPERTY(DONOR)
PROPERTY(ACCEPTOR)
PROPERTY(LOGP)
PROPERTY(EA)
PROPERTY(RADIUS)
PROPERTY(VALENCE)
PROPERTY(VOLUME)
PROPERTY(OXIDATION)
PROPERTY(PAIRS)
PROPERTY(AROMATIC)
PROPERTY(RINGS)
PROPERTY(MR)

#define FIELD(p, tag, title) [p] = {tag, title, {p##_0, p##_1, p##_2, p##_3, p##_4, p##_5}}
static const struct {
    const char* tag;
    const char* title;
    descriptor_compute_fn compute[6];
} fields[PROPERTY_COUNT] = {
    FIELD(MASS, "m", "Atomic mass"), FIELD(CHARGE, "c", "Gasteiger charge"),
    FIELD(EN, "e", "Electronegativity"), FIELD(POL, "p", "Polarizability"),
    FIELD(IP, "i", "Ionization potential"), FIELD(DONOR, "d", "H-bond donor"),
    FIELD(ACCEPTOR, "a", "H-bond acceptor"), FIELD(LOGP, "l", "Crippen logP"),
    FIELD(EA, "ea", "Electron affinity"), FIELD(RADIUS, "r", "Covalent radius"),
    FIELD(VALENCE, "v", "Valence electrons"), FIELD(VOLUME, "vdw", "Van der Waals volume"),
    FIELD(OXIDATION, "ox", "Common oxidation state"), FIELD(PAIRS, "lp", "Lone pairs"),
    FIELD(AROMATIC, "ar", "Aromatic flag"), FIELD(RINGS, "rc", "Ring membership count"),
    FIELD(MR, "mr", "Crippen molar refractivity")
};

static void register_field(property_t property) {
    for (int k = 0; k < 6; k++) {
        descriptor_def_t def = {
            .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE,
            .compute = fields[property].compute[k]
        };
        snprintf(def.name, sizeof(def.name), "BCUT%s_%s%d", fields[property].tag,
                 k < 3 ? "hi" : "lo", k % 3 + 1);
        snprintf(def.description, sizeof(def.description), "%s BCUT eigenvalue, rank %d from %s",
                 fields[property].title, k % 3 + 1, k < 3 ? "highest" : "lowest");
        descriptor_register(&def);
    }
}

void descriptors_register_bcut(void) {
    for (int i = MASS; i <= LOGP; i++) register_field((property_t)i);
    register_field(MR);
}

void descriptors_register_bcut_ext(void) {
    for (int i = EA; i <= RINGS; i++) register_field((property_t)i);
}
