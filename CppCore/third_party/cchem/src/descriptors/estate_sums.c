/**
 * @file estate_sums.c
 * @brief E-State Index Sums and Statistics
 *
 * Computes actual Kier-Hall electrotopological state (E-State) indices and
 * provides sums by atom type, min/max/mean statistics.
 *
 * E-State index: S_i = I_i + ΔI_i
 * where I_i = intrinsic state, ΔI_i = perturbation from neighbors
 *
 * Descriptors:
 * - Sum of E-States by atom type (C, N, O, S, etc.)
 * - Min/Max/Mean E-State values
 * - E-State range and variance
 * - Hydrogen E-States (attached to heteroatoms)
 *
 * Total: 32 descriptors
 */

#include "cchem/compat.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "cache.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"

#define NUM_ESTATE_SUM_DESCRIPTORS 32
#include "chemistry.h"
#include "distances.h"

int descriptors_compute_estate_sums_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;

    for (int i = 0; i < NUM_ESTATE_SUM_DESCRIPTORS; i++) {
        values[i].d = 0.0;
    }

    int n = mol->num_atoms;
    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return -1;
    const double* estates = stats->estate;

    /* Collect statistics */
    double sum_C = 0.0, sum_N = 0.0, sum_O = 0.0, sum_S = 0.0;
    double sum_P = 0.0, sum_F = 0.0, sum_Cl = 0.0, sum_Br = 0.0;
    double sum_hal = 0.0, sum_hetero = 0.0;
    double sum_all = 0.0, sum_sq = 0.0;
    double min_e = 1e10, max_e = -1e10;
    int n_heavy = 0;
    int n_C = 0, n_N = 0, n_O = 0, n_S = 0;

    for (int i = 0; i < n; i++) {
        element_t elem = mol->atoms[i].element;
        if (!element_is_heavy(elem)) continue;

        double e = estates[i];
        n_heavy++;
        sum_all += e;
        sum_sq += e * e;
        if (e < min_e) min_e = e;
        if (e > max_e) max_e = e;

        switch (elem) {
            case ELEM_C:  sum_C += e; n_C++; break;
            case ELEM_N:  sum_N += e; sum_hetero += e; n_N++; break;
            case ELEM_O:  sum_O += e; sum_hetero += e; n_O++; break;
            case ELEM_S:  sum_S += e; sum_hetero += e; n_S++; break;
            case ELEM_P:  sum_P += e; sum_hetero += e; break;
            case ELEM_F:  sum_F += e; sum_hal += e; break;
            case ELEM_Cl: sum_Cl += e; sum_hal += e; break;
            case ELEM_Br: sum_Br += e; sum_hal += e; break;
            case ELEM_I:  sum_hal += e; break;
            default: sum_hetero += e; break;
        }
    }

    sum_hetero += sum_hal;
    /* Compute statistics */
    if (!n_heavy) return NUM_ESTATE_SUM_DESCRIPTORS;
    double mean_e = sum_all / n_heavy;
    double var_e = fmax(0.0, sum_sq / n_heavy - mean_e * mean_e);
    double range_e = max_e - min_e;

    double sum_h_on_het = stats->hydrogen_hetero_estate;
    int n_h_on_het = 0;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element != ELEM_C && element_is_heavy(a->element))
            n_h_on_het += attached_h(mol, a);
    }

    /* Max positive and negative E-states */
    double max_pos = 0.0, max_neg = 0.0;
    for (int i = 0; i < n; i++) {
        if (!element_is_heavy(mol->atoms[i].element)) continue;
        if (estates[i] > max_pos) max_pos = estates[i];
        if (estates[i] < max_neg) max_neg = estates[i];
    }

    /* Store results */
    int idx = 0;
    values[idx++].d = sum_C;      /* 0: Sum E-State carbons */
    values[idx++].d = sum_N;      /* 1: Sum E-State nitrogens */
    values[idx++].d = sum_O;      /* 2: Sum E-State oxygens */
    values[idx++].d = sum_S;      /* 3: Sum E-State sulfurs */
    values[idx++].d = sum_P;      /* 4: Sum E-State phosphorus */
    values[idx++].d = sum_F;      /* 5: Sum E-State fluorines */
    values[idx++].d = sum_Cl;     /* 6: Sum E-State chlorines */
    values[idx++].d = sum_Br;     /* 7: Sum E-State bromines */
    values[idx++].d = sum_hal;    /* 8: Sum E-State halogens */
    values[idx++].d = sum_hetero; /* 9: Sum E-State heteroatoms */
    values[idx++].d = sum_all;    /* 10: Total E-State sum */

    values[idx++].d = min_e < 1e9 ? min_e : 0.0;  /* 11: Min E-State */
    values[idx++].d = max_e > -1e9 ? max_e : 0.0; /* 12: Max E-State */
    values[idx++].d = mean_e;     /* 13: Mean E-State */
    values[idx++].d = var_e;      /* 14: E-State variance */
    values[idx++].d = range_e > 0 && range_e < 1e9 ? range_e : 0.0; /* 15: E-State range */

    values[idx++].d = max_pos;    /* 16: Max positive E-State */
    values[idx++].d = max_neg;    /* 17: Max negative E-State */
    values[idx++].d = max_pos - max_neg;  /* 18: E-State polarity */

    values[idx++].d = sum_h_on_het;  /* 19: H E-State on heteroatoms */
    values[idx++].d = (double)n_h_on_het;  /* 20: Count H on heteroatoms */

    /* Average E-States by atom type */
    values[idx++].d = n_C > 0 ? sum_C / n_C : 0.0;  /* 21: Avg E-State C */
    values[idx++].d = n_N > 0 ? sum_N / n_N : 0.0;  /* 22: Avg E-State N */
    values[idx++].d = n_O > 0 ? sum_O / n_O : 0.0;  /* 23: Avg E-State O */
    values[idx++].d = n_S > 0 ? sum_S / n_S : 0.0;  /* 24: Avg E-State S */

    /* E-State ratios */
    values[idx++].d = sum_all != 0 ? sum_C / sum_all : 0.0;  /* 25: C E-State fraction */
    values[idx++].d = sum_all != 0 ? sum_hetero / sum_all : 0.0;  /* 26: Hetero E-State fraction */

    /* Standard deviation */
    values[idx++].d = var_e > 0 ? sqrt(var_e) : 0.0;  /* 27: E-State std dev */

    /* Population skewness */
    double skew = 0.0;
    if (var_e > 1e-14 && n_heavy > 2) {
        for (int i = 0; i < n; i++) {
            if (element_is_heavy(mol->atoms[i].element)) {
                double z = (estates[i] - mean_e) / sqrt(var_e);
                skew += z * z * z;
            }
        }
        skew /= n_heavy;
    }
    values[idx++].d = skew;  /* 28: E-State skewness */

    /* Absolute sum (ignoring sign) */
    double abs_sum = 0.0;
    for (int i = 0; i < n; i++) {
        if (element_is_heavy(mol->atoms[i].element)) {
            abs_sum += fabs(estates[i]);
        }
    }
    values[idx++].d = abs_sum;  /* 29: Absolute E-State sum */

    /* E-State index counts */
    values[idx++].d = (double)n_heavy;  /* 30: Heavy atom count */
    values[idx++].d = n_heavy > 0 ? abs_sum / n_heavy : 0.0;  /* 31: Mean abs E-State */

    return NUM_ESTATE_SUM_DESCRIPTORS;
}

/* ============================================================================
 * Individual Descriptor Functions with Caching
 * ============================================================================ */

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_estate_sums_all, NUM_ESTATE_SUM_DESCRIPTORS)

#define DEFINE_ES_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

DEFINE_ES_FUNC(es_sum_c, 0)
DEFINE_ES_FUNC(es_sum_n, 1)
DEFINE_ES_FUNC(es_sum_o, 2)
DEFINE_ES_FUNC(es_sum_s, 3)
DEFINE_ES_FUNC(es_sum_p, 4)
DEFINE_ES_FUNC(es_sum_f, 5)
DEFINE_ES_FUNC(es_sum_cl, 6)
DEFINE_ES_FUNC(es_sum_br, 7)
DEFINE_ES_FUNC(es_sum_hal, 8)
DEFINE_ES_FUNC(es_sum_het, 9)
DEFINE_ES_FUNC(es_sum_all, 10)
DEFINE_ES_FUNC(es_min, 11)
DEFINE_ES_FUNC(es_max, 12)
DEFINE_ES_FUNC(es_mean, 13)
DEFINE_ES_FUNC(es_var, 14)
DEFINE_ES_FUNC(es_range, 15)
DEFINE_ES_FUNC(es_max_pos, 16)
DEFINE_ES_FUNC(es_max_neg, 17)
DEFINE_ES_FUNC(es_polarity, 18)
DEFINE_ES_FUNC(es_h_het, 19)
DEFINE_ES_FUNC(es_n_h_het, 20)
DEFINE_ES_FUNC(es_avg_c, 21)
DEFINE_ES_FUNC(es_avg_n, 22)
DEFINE_ES_FUNC(es_avg_o, 23)
DEFINE_ES_FUNC(es_avg_s, 24)
DEFINE_ES_FUNC(es_frac_c, 25)
DEFINE_ES_FUNC(es_frac_het, 26)
DEFINE_ES_FUNC(es_std, 27)
DEFINE_ES_FUNC(es_skew, 28)
DEFINE_ES_FUNC(es_abs_sum, 29)
DEFINE_ES_FUNC(es_n_heavy, 30)
DEFINE_ES_FUNC(es_mean_abs, 31)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_ES(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_ELECTRONIC; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_estate_sums(void) {
    /* E-State sums by element */
    REGISTER_ES("EState_Sum_C", "Sum of E-State indices for C", desc_es_sum_c);
    REGISTER_ES("EState_Sum_N", "Sum of E-State indices for N", desc_es_sum_n);
    REGISTER_ES("EState_Sum_O", "Sum of E-State indices for O", desc_es_sum_o);
    REGISTER_ES("EState_Sum_S", "Sum of E-State indices for S", desc_es_sum_s);
    REGISTER_ES("EState_Sum_P", "Sum of E-State indices for P", desc_es_sum_p);
    REGISTER_ES("EState_Sum_F", "Sum of E-State indices for F", desc_es_sum_f);
    REGISTER_ES("EState_Sum_Cl", "Sum of E-State indices for Cl", desc_es_sum_cl);
    REGISTER_ES("EState_Sum_Br", "Sum of E-State indices for Br", desc_es_sum_br);
    REGISTER_ES("EState_Sum_Hal", "Sum of E-State halogen", desc_es_sum_hal);
    REGISTER_ES("EState_Sum_Het", "Sum of E-State heteroatoms", desc_es_sum_het);
    REGISTER_ES("EState_Sum_All", "Total E-State sum", desc_es_sum_all);

    /* Statistics */
    REGISTER_ES("EState_Min", "Minimum E-State index", desc_es_min);
    REGISTER_ES("EState_Max", "Maximum E-State index", desc_es_max);
    REGISTER_ES("EState_Mean", "Mean E-State index", desc_es_mean);
    REGISTER_ES("EState_Var", "E-State variance", desc_es_var);
    REGISTER_ES("EState_Range", "E-State range (max-min)", desc_es_range);
    REGISTER_ES("EState_MaxPos", "Max positive E-State", desc_es_max_pos);
    REGISTER_ES("EState_MaxNeg", "Max negative E-State", desc_es_max_neg);
    REGISTER_ES("EState_Polarity", "E-State polarity", desc_es_polarity);

    /* Hydrogen E-states */
    REGISTER_ES("EState_H_Het", "E-State of H on heteroatoms", desc_es_h_het);
    REGISTER_ES("EState_nH_Het", "Count H on heteroatoms", desc_es_n_h_het);

    /* Averages */
    REGISTER_ES("EState_Avg_C", "Average E-State for C", desc_es_avg_c);
    REGISTER_ES("EState_Avg_N", "Average E-State for N", desc_es_avg_n);
    REGISTER_ES("EState_Avg_O", "Average E-State for O", desc_es_avg_o);
    REGISTER_ES("EState_Avg_S", "Average E-State for S", desc_es_avg_s);

    /* Fractions and derived */
    REGISTER_ES("EState_Frac_C", "Carbon E-State fraction", desc_es_frac_c);
    REGISTER_ES("EState_Frac_Het", "Heteroatom E-State fraction", desc_es_frac_het);
    REGISTER_ES("EState_Std", "E-State std deviation", desc_es_std);
    REGISTER_ES("EState_Skew", "E-State skewness", desc_es_skew);
    REGISTER_ES("EState_AbsSum", "Absolute E-State sum", desc_es_abs_sum);
    REGISTER_ES("EState_nHeavy", "Heavy atom count", desc_es_n_heavy);
    REGISTER_ES("EState_MeanAbs", "Mean absolute E-State", desc_es_mean_abs);
}
