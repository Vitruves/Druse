/* Two-dimensional partial surface descriptors. All groups partition
 * Labute heavy-atom contributions. The separate hydrogen correction is
 * included only in the molecular LabuteASA, not in these atom bins. */
#include <math.h>
#include <string.h>
#include "cache.h"
#include "chemistry.h"
#include "charges.h"
#include "crippen.h"
#include "properties.h"

enum { CPSA, HBSA = 14, LPSA = 28, POL = 42, EN = 50, IP = 56, EA = 63, NUM_SURFACE = 70 };

static double ratio(double numerator, double denominator) {
    return denominator ? numerator / denominator : 0;
}

/* Within each property: three bins, first moment, weighted mean and
 * weighted population variance. EA places its fraction before variance. */
static void accumulate(double* bins, double x, double area, double low, double high) {
    if (!isfinite(x)) {
        for (int i = 0; i < 6; i++) bins[i] = NAN;
        return;
    }
    bins[x < low ? 0 : x < high ? 1 : 2] += area;
    bins[3] += area * x;
    bins[5] += area * x * x;
}

static void finish(double* bins, double total) {
    bins[4] = ratio(bins[3], total);
    double variance = ratio(bins[5], total) - bins[4] * bins[4];
    bins[5] = variance < 0 ? 0 : variance;
}

static int partial_surfaces(const molecule_t* mol, descriptor_value_t* values) {
    const double* charge = gasteiger_charges(mol);
    if (!charge) return -1;
    double v[NUM_SURFACE] = {0}, total = 0;
    double *c = v + CPSA, *h = v + HBSA, *l = v + LPSA;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        if (e == ELEM_H) continue;
        double area = labute_atom_area(mol, a, NULL);
        total += area;
        double q = charge[i];
        if (q > 0) c[0] += area;
        if (q < 0) c[1] += area;
        if (q > .2) c[2] += area;
        if (q < -.2) c[3] += area;
        if (q > .3) c[4] += area;
        if (q < -.3) c[5] += area;
        if (fabs(q) < .1) c[6] += area;
        else if (fabs(q) < .2) c[7] += area;
        if (q > 0) c[10] += q * area;
        if (q < 0) c[11] -= q * area;

        bool donor = hbond_donor(mol, a), acceptor = hbond_acceptor(mol, a);
        if (donor) {
            h[0] += area;
            h[6] += q * area;
            h[q > .2 ? 8 : 10] += area;
        }
        if (acceptor) {
            h[1] += area;
            h[7] += q * area;
            h[q < -.2 ? 9 : 11] += area;
        }
        if (donor || acceptor) {
            h[2] += area;
            h[a->aromatic ? 12 : 13] += area;
        }

        double logp = wc_contributions[wc_atom_type(mol, a)].logp;
        bool hal = e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I;
        if (e == ELEM_C || hal) l[0] += area;
        if (e == ELEM_N || e == ELEM_O || e == ELEM_S) l[1] += area;
        l[4] += logp * area;
        if (logp > 0) l[5] += area;
        if (logp < 0) l[6] += area;
        if (e == ELEM_C) l[a->aromatic ? 7 : 8] += area;
        if (hal) l[9] += area;
        l[e == ELEM_C ? 10 : 11] += area;
        const elem_props_t* p = get_elem_props(e);
        accumulate(v + POL, p->polz, area, 1, 2.5);
        accumulate(v + EN, p->en, area, 2.5, 3);
        accumulate(v + IP, p->ie, area, 10, 12);
        accumulate(v + EA, p->ea, area, .5, 2);
    }
    c[8] = ratio(c[0], total);
    c[9] = ratio(c[1], total);
    c[12] = c[10] + c[11];
    c[13] = c[10] - c[11];
    h[3] = ratio(h[0], total);
    h[4] = ratio(h[1], total);
    h[5] = ratio(h[0], h[1]);
    l[2] = ratio(l[0], total);
    l[3] = ratio(l[1], total);
    l[12] = ratio(l[0], l[1]);
    l[13] = ratio(l[5] - l[6], total);
    finish(v + POL, total);
    finish(v + EN, total);
    finish(v + IP, total);
    finish(v + EA, total);
    v[POL + 6] = ratio(v[POL], total);
    v[POL + 7] = ratio(v[POL + 2], total);
    v[IP + 6] = ratio(v[IP], total);
    v[EA + 6] = v[EA + 5];
    v[EA + 5] = ratio(v[EA + 2], total);
    for (int i = 0; i < NUM_SURFACE; i++) values[i].d = v[i];
    return NUM_SURFACE;
}

DEFINE_DESCRIPTOR_CACHE(partial_surfaces, NUM_SURFACE)

#define SURFACE_GROUPS(X) \
    X(0, CPSA_1, "Total positive surface area (q>0)") \
    X(1, CPSA_2, "Total negative surface area (q<0)") \
    X(2, CPSA_3, "Partial positive surface (q>0.2)") \
    X(3, CPSA_4, "Partial negative surface (q<-0.2)") \
    X(4, CPSA_5, "Highly positive surface (q>0.3)") \
    X(5, CPSA_6, "Highly negative surface (q<-0.3)") \
    X(6, CPSA_7, "Near-neutral surface (|q|<0.1)") \
    X(7, CPSA_8, "Weakly polar surface (0.1<=|q|<0.2)") \
    X(8, CPSA_9, "Relative positive SA (pos/total)") \
    X(9, CPSA_10, "Relative negative SA (neg/total)") \
    X(10, CPSA_11, "Charge-weighted positive SA") \
    X(11, CPSA_12, "Charge-weighted negative SA") \
    X(12, CPSA_13, "Total charge-weighted SA") \
    X(13, CPSA_14, "Charge imbalance SA") \
    X(14, HBSA_1, "H-bond donor surface area") \
    X(15, HBSA_2, "H-bond acceptor surface area") \
    X(16, HBSA_3, "Union of donor and acceptor areas") \
    X(17, HBSA_4, "Relative donor SA (donor/total)") \
    X(18, HBSA_5, "Relative acceptor SA (acceptor/total)") \
    X(19, HBSA_6, "Donor/acceptor SA ratio") \
    X(20, HBSA_7, "Charge-weighted donor SA") \
    X(21, HBSA_8, "Charge-weighted acceptor SA") \
    X(22, HBSA_9, "Strong H-bond donor SA (q>0.2)") \
    X(23, HBSA_10, "Strong H-bond acceptor SA (q<-0.2)") \
    X(24, HBSA_11, "Weak H-bond donor SA") \
    X(25, HBSA_12, "Weak H-bond acceptor SA") \
    X(26, HBSA_13, "Aromatic H-bond SA") \
    X(27, HBSA_14, "Aliphatic H-bond SA") \
    X(28, LPSA_1, "Hydrophobic surface area (C,Hal)") \
    X(29, LPSA_2, "Hydrophilic surface area (N,O,S)") \
    X(30, LPSA_3, "Relative hydrophobic SA") \
    X(31, LPSA_4, "Relative hydrophilic SA") \
    X(32, LPSA_5, "LogP-weighted surface area") \
    X(33, LPSA_6, "Positive LogP surface (logP>0)") \
    X(34, LPSA_7, "Negative LogP surface (logP<0)") \
    X(35, LPSA_8, "Aromatic hydrophobic SA") \
    X(36, LPSA_9, "Aliphatic hydrophobic SA") \
    X(37, LPSA_10, "Halogen surface area") \
    X(38, LPSA_11, "Carbon-only surface area") \
    X(39, LPSA_12, "Heteroatom surface area") \
    X(40, LPSA_13, "Amphiphilic balance (hydrophobic/hydrophilic)") \
    X(41, LPSA_14, "LogP SA asymmetry") \
    X(42, PSA_Pol1, "Low polarizability SA (pol<1.0)") \
    X(43, PSA_Pol2, "Medium polarizability SA (1.0<=pol<2.5)") \
    X(44, PSA_Pol3, "High polarizability SA (pol>=2.5)") \
    X(45, PSA_Pol4, "Polarizability-weighted total SA") \
    X(46, PSA_Pol5, "Mean polarizability per SA") \
    X(47, PSA_Pol6, "Polarizability SA variance") \
    X(48, PSA_Pol7, "Relative low-pol SA") \
    X(49, PSA_Pol8, "Relative high-pol SA") \
    X(50, PSA_EN1, "Low EN surface (EN<2.5)") \
    X(51, PSA_EN2, "Medium EN surface (2.5<=EN<3.0)") \
    X(52, PSA_EN3, "High EN surface (EN>=3.0)") \
    X(53, PSA_EN4, "EN-weighted total SA") \
    X(54, PSA_EN5, "Mean EN per SA") \
    X(55, PSA_EN6, "EN SA variance") \
    X(56, PSA_IP1, "Low IP surface area (IP<10eV)") \
    X(57, PSA_IP2, "Medium IP surface area (10<=IP<12)") \
    X(58, PSA_IP3, "High IP surface area (IP>=12eV)") \
    X(59, PSA_IP4, "IP-weighted total SA") \
    X(60, PSA_IP5, "Mean IP per SA") \
    X(61, PSA_IP6, "IP SA variance") \
    X(62, PSA_IP7, "Relative low-IP SA") \
    X(63, PSA_EA1, "Low EA surface (EA<0.5eV)") \
    X(64, PSA_EA2, "Medium EA surface (0.5<=EA<2.0)") \
    X(65, PSA_EA3, "High EA surface (EA>=2.0eV)") \
    X(66, PSA_EA4, "EA-weighted total SA") \
    X(67, PSA_EA5, "Mean EA per SA") \
    X(68, PSA_EA6, "Relative high-EA SA") \
    X(69, PSA_EA7, "EA SA variance")

#define SURFACE_FN(i, name, text) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, i, value); \
}
SURFACE_GROUPS(SURFACE_FN)

void descriptors_register_cpsa(void) {
#define SURFACE_DEF(i, key, text) \
    { .name = #key, .description = text, .category = DESC_CATEGORY_STERIC, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { SURFACE_GROUPS(SURFACE_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_SURFACE, "Missing partial surface bins");
    for (int i = 0; i < NUM_SURFACE; i++) descriptor_register(&defs[i]);
}
