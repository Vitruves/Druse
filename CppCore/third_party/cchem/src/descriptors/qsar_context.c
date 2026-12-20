/* Chemical context on the hydrogen-suppressed graph. Each site has equal
 * weight, independent of the number of atoms in its neighborhood. For
 * competing sites, only non-site atoms with both roles reachable vote. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cache.h"
#include "charges.h"
#include "chemistry.h"
#include "crippen.h"
#include "fast_linalg.h"
#include "properties.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CCHEM_QSAR_CONTEXT_DISABLE_NEON)
#include <arm_neon.h>
#define CONTEXT_NEON 1
#else
#define CONTEXT_NEON 0
#endif

enum role { HBA, HBD, Base, CO, O, N, Hal, ArCH, ArHet, CH2, Me, Fork, Methine, Ipso, PolarC, Ether, ROLES };
enum field { LogP, MR, PSA, Charge, H, Arom, Degree, AbsQ, FIELDS };
enum operation { SiteShell, SiteDrop, SiteVar, SiteEdge, SiteCurve, SiteLead, SiteTie, SiteLipo, SiteCharge, SitePSA, SiteH };

#define CONTEXT_LIST(X) \
    X(SiteShell, HBD, LogP) \
    X(SiteShell, O, H) \
    X(SiteShell, CH2, LogP) \
    X(SiteShell, Fork, LogP) \
    X(SiteShell, Fork, PSA) \
    X(SiteDrop, HBA, Degree) \
    X(SiteDrop, HBD, MR) \
    X(SiteDrop, HBD, H) \
    X(SiteDrop, Base, Arom) \
    X(SiteDrop, O, MR) \
    X(SiteDrop, Hal, LogP) \
    X(SiteDrop, Hal, Charge) \
    X(SiteDrop, ArCH, Charge) \
    X(SiteDrop, CH2, MR) \
    X(SiteDrop, CH2, AbsQ) \
    X(SiteDrop, Me, Arom) \
    X(SiteDrop, Fork, Charge) \
    X(SiteDrop, Fork, Arom) \
    X(SiteDrop, Methine, PSA) \
    X(SiteDrop, Ipso, LogP) \
    X(SiteDrop, Ipso, Degree) \
    X(SiteDrop, PolarC, LogP) \
    X(SiteDrop, PolarC, H) \
    X(SiteDrop, Ether, Degree) \
    X(SiteVar, HBA, H) \
    X(SiteVar, CH2, PSA) \
    X(SiteVar, Fork, H) \
    X(SiteEdge, HBA, Arom) \
    X(SiteEdge, HBA, AbsQ) \
    X(SiteEdge, HBD, Degree) \
    X(SiteEdge, O, MR) \
    X(SiteEdge, CH2, Charge) \
    X(SiteEdge, CH2, H) \
    X(SiteEdge, Methine, PSA) \
    X(SiteEdge, Ipso, MR) \
    X(SiteEdge, Ipso, AbsQ) \
    X(SiteEdge, PolarC, MR) \
    X(SiteEdge, PolarC, Arom) \
    X(SiteCurve, HBD, Arom) \
    X(SiteCurve, ArCH, H) \
    X(SiteCurve, ArHet, Arom) \
    X(SiteCurve, PolarC, AbsQ) \
    X(SiteCurve, Ether, PSA) \
    X(SiteLead, HBA, O) \
    X(SiteLead, HBD, Methine) \
    X(SiteLead, HBD, Ether) \
    X(SiteLead, N, Me) \
    X(SiteLead, N, Fork) \
    X(SiteLead, ArCH, ArHet) \
    X(SiteTie, HBD, CH2) \
    X(SiteTie, HBD, Me) \
    X(SiteTie, Base, Me) \
    X(SiteTie, CO, CH2) \
    X(SiteTie, CO, Me) \
    X(SiteTie, CO, Ether) \
    X(SiteTie, N, Hal) \
    X(SiteTie, N, ArCH) \
    X(SiteTie, N, Ipso) \
    X(SiteTie, Hal, Me) \
    X(SiteTie, Hal, Methine) \
    X(SiteTie, ArCH, Me) \
    X(SiteTie, ArCH, PolarC) \
    X(SiteTie, ArHet, CH2) \
    X(SiteTie, CH2, Methine) \
    X(SiteTie, CH2, Ipso) \
    X(SiteTie, Me, PolarC) \
    X(SiteLipo, HBA, ArHet) \
    X(SiteLipo, HBA, Ether) \
    X(SiteLipo, HBD, CO) \
    X(SiteLipo, HBD, Hal) \
    X(SiteLipo, HBD, CH2) \
    X(SiteLipo, Base, Me) \
    X(SiteLipo, CO, Ipso) \
    X(SiteLipo, O, CH2) \
    X(SiteLipo, N, ArCH) \
    X(SiteLipo, Hal, Me) \
    X(SiteLipo, ArCH, CH2) \
    X(SiteLipo, ArCH, Me) \
    X(SiteLipo, ArCH, PolarC) \
    X(SiteLipo, CH2, Me) \
    X(SiteLipo, Fork, Methine) \
    X(SiteCharge, HBA, ArCH) \
    X(SiteCharge, HBA, Fork) \
    X(SiteCharge, HBD, O) \
    X(SiteCharge, CO, O) \
    X(SiteCharge, O, Hal) \
    X(SiteCharge, O, Me) \
    X(SiteCharge, N, Ether) \
    X(SiteCharge, Hal, Me) \
    X(SitePSA, HBA, CH2) \
    X(SitePSA, HBD, N) \
    X(SitePSA, HBD, CH2) \
    X(SitePSA, CO, N) \
    X(SitePSA, CO, CH2) \
    X(SitePSA, O, ArCH) \
    X(SitePSA, Fork, PolarC) \
    X(SiteH, HBA, Ipso) \
    X(SiteH, HBD, Base) \
    X(SiteH, HBD, Hal) \
    X(SiteH, CO, Ether) \
    X(SiteH, O, Fork) \
    X(SiteH, N, CH2) \
    X(SiteH, ArCH, CH2) \
    X(SiteH, ArCH, PolarC) \
    X(SiteH, Me, Ether)

#define SLOT(op, a, b) IDX_##op##_##a##_##b,
enum { CONTEXT_LIST(SLOT) CONTEXT_COUNT };

#define SPEC(op, a, b) {op, a, b},
static const struct {
    enum operation op;
    int a, b;  /* role and field for shells, two roles for competition */
} specs[] = { CONTEXT_LIST(SPEC) };

typedef struct {
    uint16_t absent[ROLES];
    double field[FIELDS];
} site_t;

static site_t make_site(const molecule_t* mol, int idx, int degree, double charge) {
    const atom_t* a = &mol->atoms[idx];
    element_t z = a->element;
    int h = attached_h(mol, a);
    wc_contribution_t wc = wc_contributions[wc_atom_type(mol, a)];
    bool polar_c = false;
    int carbon_neighbors = 0;
    for (int j = 0; j < a->num_neighbors; j++) {
        element_t e = mol->atoms[a->neighbors[j]].element;
        if (e == ELEM_O || e == ELEM_N) polar_c = true;
        if (e == ELEM_C) carbon_neighbors++;
    }
    bool role[ROLES] = {
        [HBA] = hbond_acceptor(mol, a),
        [HBD] = hbond_donor(mol, a),
        [Base] = basic_nitrogen_site(mol, a),
        [CO] = z == ELEM_O && !a->aromatic && has_double_bond_to(mol, a, ELEM_C),
        [O] = z == ELEM_O,
        [N] = z == ELEM_N,
        [Hal] = get_elem_props(z)->flags & ELEM_FLAG_HALOGEN,
        [ArCH] = a->aromatic && z == ELEM_C && h == 1,
        [ArHet] = a->aromatic && z != ELEM_C,
        [CH2] = z == ELEM_C && h == 2 && degree == 2,
        [Me] = z == ELEM_C && h == 3 && degree == 1,
        [Fork] = z == ELEM_C && degree >= 3,
        [Methine] = z == ELEM_C && h == 1 && degree == 3 && !a->aromatic,
        [Ipso] = z == ELEM_C && a->aromatic && degree == 3,
        [PolarC] = z == ELEM_C && polar_c,
        [Ether] = z == ELEM_O && !a->aromatic && !a->charge && degree == 2 &&
                  carbon_neighbors == 2 && !acyl_neighbors(mol, a)
    };
    site_t site = {
        .field = {
            [LogP] = wc.logp, [MR] = wc.mr, [PSA] = ertl_tpsa(mol, a),
            [Charge] = charge, [H] = h, [Arom] = a->aromatic, [Degree] = degree, [AbsQ] = fabs(charge)
        }
    };
    for (int r = 0; r < ROLES; r++) site.absent[r] = role[r] ? 0 : UINT16_MAX;
    return site;
}

/* OR a missing role into the distance to exclude it from the lane minimum. */
static inline void update_nearest(uint16_t* best, const uint16_t* absent, uint16_t d) {
#if CONTEXT_NEON
    _Static_assert(ROLES % 8 == 0, "Roles must fill NEON vectors");
    uint16x8_t dist = vdupq_n_u16(d);
    for (int r = 0; r < ROLES; r += 8) {
        uint16x8_t candidate = vorrq_u16(dist, vld1q_u16(absent + r));
        vst1q_u16(best + r, vminq_u16(vld1q_u16(best + r), candidate));
    }
#else
    for (int r = 0; r < ROLES; r++)
        if (!absent[r] && d < best[r]) best[r] = d;
#endif
}

static inline void add_fields(double* sum, double* square, const double* fields) {
#if CONTEXT_NEON
    _Static_assert(FIELDS % 2 == 0, "Fields must fill NEON pairs");
    for (int f = 0; f < FIELDS; f += 2) {
        float64x2_t x = vld1q_f64(fields + f);
        vst1q_f64(sum + f, vaddq_f64(vld1q_f64(sum + f), x));
        if (square) vst1q_f64(square + f, vfmaq_f64(vld1q_f64(square + f), x, x));
    }
#else
    for (int f = 0; f < FIELDS; f++) {
        sum[f] += fields[f];
        if (square) square[f] += fields[f] * fields[f];
    }
#endif
}

static int compute_context(const molecule_t* mol, descriptor_value_t* out) {
    memset(out, 0, CONTEXT_COUNT * sizeof(*out));
    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return -1;
    if (g->n < 2) return CONTEXT_COUNT;
    if (!fast_graph_ensure_bfs(g)) return -1;
    const double* charge = gasteiger_charges(mol);
    if (!charge) return -1;
    enum { STACK_SITES = 128 };
    site_t local[STACK_SITES];
    site_t* sites = g->n <= STACK_SITES ? local : malloc((size_t)g->n * sizeof(*sites));
    if (!sites) return -1;
    for (int i = 0; i < g->n; i++)
        sites[i] = make_site(mol, g->h2a[i], g->deg[i], charge[g->h2a[i]]);

    /* Skip sites with missing shells. An empty average is defined as zero. */
    int count[CONTEXT_COUNT] = {0};
    for (int i = 0; i < g->n; i++) {
        uint16_t nearest[ROLES];
        memset(nearest, 0xff, sizeof(nearest));
        double second[FIELDS] = {0}, inner[FIELDS] = {0}, outer[FIELDS] = {0}, square[FIELDS] = {0};
        double third[FIELDS] = {0};
        int ns = 0, ni = 0, no = 0, nt = 0;
        const int16_t* dist = g->dist + (size_t)i * g->n;
        for (int j = 0; j < g->n; j++) {
            int d = dist[j];
            if (d < 0) continue;
            update_nearest(nearest, sites[j].absent, (uint16_t)d);
            if (d == 0 || d > 4) continue;
            if (d == 2) {
                ns++;
                add_fields(second, NULL, sites[j].field);
            }
            if (d <= 2) {
                ni++;
                add_fields(inner, square, sites[j].field);
            } else {
                if (d == 3) {
                    nt++;
                    add_fields(third, NULL, sites[j].field);
                }
                no++;
                add_fields(outer, NULL, sites[j].field);
            }
        }
        for (int k = 0; k < CONTEXT_COUNT; k++) {
            int a = specs[k].a, b = specs[k].b;
            enum operation op = specs[k].op;
            double x;
            if (op <= SiteCurve) {
                if (sites[i].absent[a] || !ni) continue;
                if (op == SiteShell) {
                    if (!ns) continue;
                    x = second[b] / ns;
                } else if (op == SiteDrop) {
                    if (!no) continue;
                    x = inner[b] / ni - outer[b] / no;
                } else if (op == SiteEdge || op == SiteCurve) {
                    if (!ns || (op == SiteCurve && !nt)) continue;
                    x = (inner[b] - second[b]) / (ni - ns) - second[b] / ns;
                    if (op == SiteCurve) x += third[b] / nt - second[b] / ns;
                } else {
                    double mean = inner[b] / ni;
                    x = fmax(0.0, square[b] / ni - mean * mean);
                }
            } else {
                int da = nearest[a], db = nearest[b];
                if (!da || !db || da == UINT16_MAX || db == UINT16_MAX) continue;
                int lead = (da < db) - (da > db);
                if (op == SiteTie) x = da == db;
                else if (op == SiteLead) x = lead;
                else {
                    static const enum field weight[] = {
                        [SiteLipo] = LogP, [SiteCharge] = Charge, [SitePSA] = PSA, [SiteH] = H
                    };
                    x = lead * sites[i].field[weight[op]];
                }
            }
            out[k].d += x;
            count[k]++;
        }
    }
    if (sites != local) free(sites);
    for (int k = 0; k < CONTEXT_COUNT; k++) {
        if (count[k]) out[k].d /= count[k];
        if (fabs(out[k].d) < 1e-14) out[k].d = 0;
    }
    return CONTEXT_COUNT;
}

DEFINE_DESCRIPTOR_CACHE(compute_context, CONTEXT_COUNT)

#define ACCESSOR(op, a, b) \
static cchem_status_t get_##op##_##a##_##b(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, IDX_##op##_##a##_##b, value); \
}
CONTEXT_LIST(ACCESSOR)

#define ABOUT_SiteShell(a, b) "Mean " #b " two bonds from " #a " sites"
#define ABOUT_SiteDrop(a, b) "Mean " #b " at 1-2 minus 3-4 bonds from " #a " sites"
#define ABOUT_SiteVar(a, b) "Mean local " #b " variance at 1-2 bonds from " #a " sites"
#define ABOUT_SiteEdge(a, b) "Mean " #b " at one minus two bonds from " #a " sites"
#define ABOUT_SiteCurve(a, b) "Mean second difference of " #b " at 1, 2 and 3 bonds from " #a " sites"
#define ABOUT_SitePSA(a, b) "Mean atom TPSA signed by proximity to " #a " (+) vs " #b " (-)"
#define ABOUT_SiteH(a, b) "Mean H count signed by proximity to " #a " (+) vs " #b " (-)"
#define ABOUT_SiteLead(a, b) "Fraction nearer " #a " minus fraction nearer " #b " among non-sites"
#define ABOUT_SiteTie(a, b) "Fraction equidistant from " #a " and " #b " among non-sites"
#define ABOUT_SiteLipo(a, b) "Mean atomic logP signed by proximity to " #a " (+) vs " #b " (-)"
#define ABOUT_SiteCharge(a, b) "Mean PEOE charge signed by proximity to " #a " (+) vs " #b " (-)"

void descriptors_register_qsar_context(void) {
#define DEF(op, a, b) \
    { .name = #op "_" #a "_" #b, .description = ABOUT_##op(a, b), \
      .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE, \
      .compute = get_##op##_##a##_##b },
    static const descriptor_def_t defs[] = { CONTEXT_LIST(DEF) };
    for (int k = 0; k < CONTEXT_COUNT; k++) descriptor_register(&defs[k]);
}
