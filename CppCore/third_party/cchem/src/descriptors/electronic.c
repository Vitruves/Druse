/**
 * @file electronic.c
 * @brief Electronic molecular descriptors
 *
 * Ultra-fast electronic descriptors based on Gasteiger-Marsili partial charges,
 * Kier-Hall E-States, and electronegativity-weighted topological indices.
 *
 * Group A: Gasteiger-Marsili Partial Charges (PEOE)
 * Group B: Electronegativity Weighted Topology
 * Group C: Electrotopological States (E-States)
 * Group D: Polarizability and Refractivity
 * Group E: Electronic Connectivity & Dipoles
 */

#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "cchem/utils/descriptors.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"
#include "cache.h"
#include "chemistry.h"
#include "distances.h"
#include "charges.h"

#include "properties.h"
#include "crippen.h"

#define NUM_ELECTRONIC_DESCRIPTORS 30

/* Batch compute ALL electronic descriptors - computes charges/estates once */
int descriptors_compute_electronic_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;

    int n = mol->num_atoms;
    int idx = 0;

    if (n == 0) {
        memset(values, 0, NUM_ELECTRONIC_DESCRIPTORS * sizeof(*values));
        return NUM_ELECTRONIC_DESCRIPTORS;
    }

    const double* charges = gasteiger_charges(mol);
    const distance_stats_t* stats = distance_stats(mol);
    if (!charges || !stats) return -1;

    /* Pre-compute charge statistics */
    double sum_pos = 0.0, sum_neg = 0.0;
    double max_pos = 0.0, max_neg = 0.0;
    double sum_q = 0.0, sum_q_sq = 0.0;
    double sum_abs_q = 0.0;

    int heavy = 0;
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        heavy++;
        double q = charges[i];
        if (q > 0) { sum_pos += q; if (q > max_pos) max_pos = q; }
        else { sum_neg += q; if (q < max_neg) max_neg = q; }
        sum_q += q;
        sum_q_sq += q * q;
        sum_abs_q += fabs(q);
    }
    double mean_q = heavy ? sum_q / heavy : 0;
    double var_q = heavy ? fmax(0, sum_q_sq / heavy - mean_q * mean_q) : 0;
    double total_abs = sum_pos - sum_neg;

    double sum_e = 0, sum_e_sq = 0, max_e = -INFINITY, min_e = INFINITY;
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        double e = stats->estate[i];
        sum_e += e;
        sum_e_sq += e * e;
        if (e > max_e) max_e = e;
        if (e < min_e) min_e = e;
    }
    if (!heavy) min_e = max_e = 0;
    double mean_e = heavy ? sum_e / heavy : 0;
    double var_e = heavy ? fmax(0, sum_e_sq / heavy - mean_e * mean_e) : 0;

    /* Pre-compute electronegativity/polarizability sums */
    double sum_chi = 0, sum_heavy_pol = 0;
    double sum_mr = wc_total(mol).mr;
    int hydrogens = 0, bonds = 0;
    double sum_chi_path = 0.0, sum_chi_asym = 0.0;
    double sum_chi_branch = 0.0, sum_chi_ring = 0.0;
    double sum_bond_chi = 0.0;
    double sum_elec_chi = 0.0, sum_elec_topo = 0.0, sum_polar_surface = 0.0;
    double dipole_proxy = 0.0;

    for (int i = 0; i < n; i++) {
        const atom_t* atom = &mol->atoms[i];
        element_t elem = atom->element;
        hydrogens += atom->implicit_h_count + (elem == ELEM_H);
        if (elem == ELEM_H) continue;
        const elem_props_t* p = get_elem_props(elem);
        double chi = p->en, pol = p->polz;
        sum_chi += chi;
        sum_heavy_pol += pol;
        int degree = heavy_degree(mol, atom);
        if (degree >= 3) sum_chi_branch += chi * (degree - 2);

        /* Ring index */
        if (atom->ring_count > 0) sum_chi_ring += chi * atom->ring_count;

        /* Electronic topo sum */
        if (degree) sum_elec_topo += chi / degree;

        /* Polar surface proxy */
        if (elem == ELEM_N || elem == ELEM_O || elem == ELEM_S || elem == ELEM_P) {
            sum_polar_surface += chi * pol;
        }
    }

    double sum_pol = sum_heavy_pol + hydrogens * get_elem_props(ELEM_H)->polz;
    /* Bond-based computations */
    for (int b = 0; b < mol->num_bonds; b++) {
        const atom_t* a1 = &mol->atoms[mol->bonds[b].atom1];
        const atom_t* a2 = &mol->atoms[mol->bonds[b].atom2];
        if (a1->element == ELEM_H || a2->element == ELEM_H) continue;
        bonds++;
        double chi1 = get_elem_props(a1->element)->en;
        double chi2 = get_elem_props(a2->element)->en;

        sum_chi_path += sqrt(chi1 * chi2);
        sum_chi_asym += fabs(chi1 - chi2);
        dipole_proxy += fabs(charges[mol->bonds[b].atom1] - charges[mol->bonds[b].atom2]);
        sum_bond_chi += (chi1 + chi2) / 2.0;

        int deg1 = a1->num_neighbors + a1->implicit_h_count;
        int deg2 = a2->num_neighbors + a2->implicit_h_count;
        if (deg1 > 0 && deg2 > 0) {
            sum_elec_chi += 1.0 / sqrt(deg1 * deg2) * sqrt(chi1 * chi2) / 2.55;
        }
    }

    /* Group A: Gasteiger-Marsili Partial Charges (8) */
    values[idx++].d = sum_pos;                                              /* TotalPositiveCharge */
    values[idx++].d = sum_neg;                                              /* TotalNegativeCharge */
    values[idx++].d = max_pos;                                              /* MaxPositiveCharge */
    values[idx++].d = max_neg;                                              /* MaxNegativeCharge */
    values[idx++].d = max_pos - max_neg;                                    /* ChargeRangePEOE */
    values[idx++].d = heavy ? sum_abs_q / heavy : 0;                                        /* MeanAbsCharge */
    values[idx++].d = var_q;                                                /* ChargeVariance */
    values[idx++].d = (total_abs > 0.001) ? sum_pos / total_abs : 0.5;     /* RelativePositiveCharge */

    /* Group B: Electronegativity Weighted Topology (6) */
    values[idx++].d = sum_chi;                                              /* SumChi */
    values[idx++].d = sum_chi_path;                                         /* ChiPathSum */
    values[idx++].d = sum_chi_asym;                                         /* ChiAsymmetry */
    values[idx++].d = sum_chi_branch;                                       /* ChiBranching */
    values[idx++].d = sum_chi_ring;                                         /* ChiRingIndex */
    values[idx++].d = bonds ? sum_bond_chi / bonds : 0.0; /* MeanBondChi */

    /* Group C: Electrotopological States (6) */
    values[idx++].d = sum_e;                                                /* SumEState */
    values[idx++].d = max_e;                                                /* MaxEState */
    values[idx++].d = min_e;                                                /* MinEState */
    values[idx++].d = max_e - min_e;                                        /* EStateRange */
    values[idx++].d = mean_e;                                               /* MeanEState */
    values[idx++].d = var_e;                                                /* EStateVariance */

    /* Group D: Polarizability and Refractivity (5) */
    values[idx++].d = sum_pol;                                              /* TotalPolarizability */
    values[idx++].d = sum_mr;                                               /* TotalMolarRefractivity */
    values[idx++].d = (heavy + hydrogens) ? sum_pol / (heavy + hydrogens) : 0.0; /* MeanPolarizability */
    values[idx++].d = (sum_mr > 0.001) ? sum_pol / sum_mr : 0.0;           /* PolMRRatio */
    values[idx++].d = sum_heavy_pol;                                        /* HeavyPolarizability */

    /* Group E: Electronic Connectivity & Dipoles (5) */
    values[idx++].d = sum_elec_chi;                                         /* ElectronicChi */
    values[idx++].d = dipole_proxy;                                           /* DipoleProxy */
    values[idx++].d = sum_elec_topo;                                        /* ElectronicTopoSum */
    values[idx++].d = sum_polar_surface;                                    /* PolarSurfaceProxy */
    values[idx++].d = max_pos * fabs(max_neg);                             /* ChargeSeparation */

    return NUM_ELECTRONIC_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_electronic_all, NUM_ELECTRONIC_DESCRIPTORS)

#define ELECTRONIC_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

ELECTRONIC_FUNC(total_positive_charge, 0)
ELECTRONIC_FUNC(total_negative_charge, 1)
ELECTRONIC_FUNC(max_positive_charge, 2)
ELECTRONIC_FUNC(max_negative_charge, 3)
ELECTRONIC_FUNC(charge_range, 4)
ELECTRONIC_FUNC(mean_abs_charge, 5)
ELECTRONIC_FUNC(charge_variance, 6)
ELECTRONIC_FUNC(relative_positive_charge, 7)
ELECTRONIC_FUNC(sum_chi, 8)
ELECTRONIC_FUNC(chi_path_sum, 9)
ELECTRONIC_FUNC(chi_asymmetry, 10)
ELECTRONIC_FUNC(chi_branching, 11)
ELECTRONIC_FUNC(chi_ring_index, 12)
ELECTRONIC_FUNC(mean_bond_chi, 13)
ELECTRONIC_FUNC(sum_estate, 14)
ELECTRONIC_FUNC(max_estate, 15)
ELECTRONIC_FUNC(min_estate, 16)
ELECTRONIC_FUNC(estate_range, 17)
ELECTRONIC_FUNC(mean_estate, 18)
ELECTRONIC_FUNC(estate_variance, 19)
ELECTRONIC_FUNC(total_polarizability, 20)
ELECTRONIC_FUNC(total_mr, 21)
ELECTRONIC_FUNC(mean_polarizability, 22)
ELECTRONIC_FUNC(pol_mr_ratio, 23)
ELECTRONIC_FUNC(heavy_polarizability, 24)
ELECTRONIC_FUNC(electronic_chi, 25)
ELECTRONIC_FUNC(dipole_proxy, 26)
ELECTRONIC_FUNC(electronic_topo_sum, 27)
ELECTRONIC_FUNC(polar_surface_proxy, 28)
ELECTRONIC_FUNC(charge_separation, 29)

/* Unlike MaxPositiveCharge and MaxNegativeCharge, these extrema
 * also retain the sign when all heavy atoms carry like charges. */
static cchem_status_t partial_extreme(const molecule_t* mol, descriptor_value_t* value,
                                       bool maximum) {
    const double* q = gasteiger_charges(mol);
    if (!q) return CCHEM_ERROR_MEMORY;
    double result = maximum ? -INFINITY : INFINITY;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element != ELEM_H)
            result = maximum ? fmax(result, q[i]) : fmin(result, q[i]);
    }
    value->d = isfinite(result) ? result : 0;
    return CCHEM_OK;
}

static cchem_status_t desc_max_partial_charge(const molecule_t* mol, descriptor_value_t* value) {
    return partial_extreme(mol, value, true);
}

static cchem_status_t desc_min_partial_charge(const molecule_t* mol, descriptor_value_t* value) {
    return partial_extreme(mol, value, false);
}

#define REGISTER_ELECTRONIC_DESC(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_ELECTRONIC; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_electronic(void) {
    /* Group A: Gasteiger-Marsili Partial Charges */
    REGISTER_ELECTRONIC_DESC("TotalPositiveCharge", "Sum of positive PEOE charges", desc_total_positive_charge);
    REGISTER_ELECTRONIC_DESC("TotalNegativeCharge", "Sum of negative PEOE charges", desc_total_negative_charge);
    REGISTER_ELECTRONIC_DESC("MaxPositiveCharge", "Maximum positive PEOE charge", desc_max_positive_charge);
    REGISTER_ELECTRONIC_DESC("MaxNegativeCharge", "Maximum negative PEOE charge", desc_max_negative_charge);
    REGISTER_ELECTRONIC_DESC("ChargeRangePEOE", "Max - min PEOE charge", desc_charge_range);
    REGISTER_ELECTRONIC_DESC("MeanAbsCharge", "Mean absolute PEOE charge", desc_mean_abs_charge);
    REGISTER_ELECTRONIC_DESC("ChargeVariance", "Variance of PEOE charges", desc_charge_variance);
    REGISTER_ELECTRONIC_DESC("RelativePositiveCharge", "Positive charge fraction", desc_relative_positive_charge);

    REGISTER_ELECTRONIC_DESC("MaxPartialCharge", "Largest heavy-atom PEOE charge", desc_max_partial_charge);
    REGISTER_ELECTRONIC_DESC("MinPartialCharge", "Smallest heavy-atom PEOE charge", desc_min_partial_charge);

    /* Group B: Electronegativity Weighted Topology */
    REGISTER_ELECTRONIC_DESC("SumChi", "Sum of Pauling electronegativities", desc_sum_chi);
    REGISTER_ELECTRONIC_DESC("ChiPathSum", "Chi-weighted first-order path sum", desc_chi_path_sum);
    REGISTER_ELECTRONIC_DESC("ChiAsymmetry", "Bond electronegativity asymmetry", desc_chi_asymmetry);
    REGISTER_ELECTRONIC_DESC("ChiBranching", "Chi-weighted branching index", desc_chi_branching);
    REGISTER_ELECTRONIC_DESC("ChiRingIndex", "Chi-weighted ring membership", desc_chi_ring_index);
    REGISTER_ELECTRONIC_DESC("MeanBondChi", "Mean bond electronegativity", desc_mean_bond_chi);

    /* Group C: Electrotopological States */
    REGISTER_ELECTRONIC_DESC("SumEState", "Sum of E-State indices", desc_sum_estate);
    REGISTER_ELECTRONIC_DESC("MaxEState", "Maximum E-State index", desc_max_estate);
    REGISTER_ELECTRONIC_DESC("MinEState", "Minimum E-State index", desc_min_estate);
    REGISTER_ELECTRONIC_DESC("EStateRange", "E-State range", desc_estate_range);
    REGISTER_ELECTRONIC_DESC("MeanEState", "Mean E-State index", desc_mean_estate);
    REGISTER_ELECTRONIC_DESC("EStateVariance", "E-State variance", desc_estate_variance);

    /* Group D: Polarizability and Refractivity */
    REGISTER_ELECTRONIC_DESC("TotalPolarizability", "Sum of atomic polarizabilities", desc_total_polarizability);
    REGISTER_ELECTRONIC_DESC("TotalMolarRefractivity", "Sum of molar refractivity", desc_total_mr);
    REGISTER_ELECTRONIC_DESC("MeanPolarizability", "Mean atomic polarizability", desc_mean_polarizability);
    REGISTER_ELECTRONIC_DESC("PolMRRatio", "Polarizability/MR ratio", desc_pol_mr_ratio);
    REGISTER_ELECTRONIC_DESC("HeavyPolarizability", "Heavy atom polarizability", desc_heavy_polarizability);

    /* Group E: Electronic Connectivity & Dipoles */
    REGISTER_ELECTRONIC_DESC("ElectronicChi", "Electronic connectivity index", desc_electronic_chi);
    REGISTER_ELECTRONIC_DESC("DipoleProxy", "Sum of absolute bond charge differences", desc_dipole_proxy);
    REGISTER_ELECTRONIC_DESC("ElectronicTopoSum", "Electronic topological sum", desc_electronic_topo_sum);
    REGISTER_ELECTRONIC_DESC("PolarSurfaceProxy", "Chi-weighted polar surface", desc_polar_surface_proxy);
    REGISTER_ELECTRONIC_DESC("ChargeSeparation", "Charge separation index", desc_charge_separation);
}
