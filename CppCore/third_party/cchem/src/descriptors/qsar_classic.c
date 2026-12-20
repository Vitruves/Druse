/* Universal classic QSAR/QSPR descriptor blocks (Mordred/Dragon/PaDEL exact):
 *
 * 1. Galvez Topological Charge Indices (Galvez et al., JCICS 1994, 34, 520):
 *    GGI1..GGI10 (raw charge transfer), JGI1..JGI10 (mean), JGT10 (global)
 * 2. Molecular Distance-Edge (MDE) Vector (Liu, Cao & Li, JCICS 1998, 38, 387):
 *    MDEC_11..MDEC_44 (10), MDEO_11..MDEO_22 (3), MDEN_11..MDEN_33 (6)
 * 3. Barysz Heteroatom- & Bond-Order-Weighted Matrix Spectral Descriptors
 *    (Barysz et al. 1983): SpMax/SpAbs/SpAD/SpMAD/SpDiam on DzZ, plus
 *    SpMax/SpAbs on Dzp (polarizability) and Dzse (Sanderson EN)
 * 4. Distance & Adjacency Matrix Spectral Invariants:
 *    SpMax_D, SpAbs_D, SpAD_D, SpMAD_D, SpDiam_D, SpAD_A, SpMAD_A, SpDiam_A
 *
 * Accelerated via shared fast_graph_t BFS/spectral cache and ARM NEON SIMD. */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "fast_linalg.h"
#include "properties.h"
#include "cchem/utils/descriptors.h"

#define QSAR_CLASSIC_COLUMNS(X) \
    X(GGI1, DOUBLE, "Galvez 1-ordered raw topological charge index") \
    X(GGI2, DOUBLE, "Galvez 2-ordered raw topological charge index") \
    X(GGI3, DOUBLE, "Galvez 3-ordered raw topological charge index") \
    X(GGI4, DOUBLE, "Galvez 4-ordered raw topological charge index") \
    X(GGI5, DOUBLE, "Galvez 5-ordered raw topological charge index") \
    X(GGI6, DOUBLE, "Galvez 6-ordered raw topological charge index") \
    X(GGI7, DOUBLE, "Galvez 7-ordered raw topological charge index") \
    X(GGI8, DOUBLE, "Galvez 8-ordered raw topological charge index") \
    X(GGI9, DOUBLE, "Galvez 9-ordered raw topological charge index") \
    X(GGI10, DOUBLE, "Galvez 10-ordered raw topological charge index") \
    X(JGI1, DOUBLE, "Galvez 1-ordered mean topological charge index") \
    X(JGI2, DOUBLE, "Galvez 2-ordered mean topological charge index") \
    X(JGI3, DOUBLE, "Galvez 3-ordered mean topological charge index") \
    X(JGI4, DOUBLE, "Galvez 4-ordered mean topological charge index") \
    X(JGI5, DOUBLE, "Galvez 5-ordered mean topological charge index") \
    X(JGI6, DOUBLE, "Galvez 6-ordered mean topological charge index") \
    X(JGI7, DOUBLE, "Galvez 7-ordered mean topological charge index") \
    X(JGI8, DOUBLE, "Galvez 8-ordered mean topological charge index") \
    X(JGI9, DOUBLE, "Galvez 9-ordered mean topological charge index") \
    X(JGI10, DOUBLE, "Galvez 10-ordered mean topological charge index") \
    X(JGT10, DOUBLE, "Galvez global topological charge index (sum JGI1..JGI10)") \
    X(MDEC_11, DOUBLE, "Molecular distance edge between primary and primary C") \
    X(MDEC_12, DOUBLE, "Molecular distance edge between primary and secondary C") \
    X(MDEC_13, DOUBLE, "Molecular distance edge between primary and tertiary C") \
    X(MDEC_14, DOUBLE, "Molecular distance edge between primary and quaternary C") \
    X(MDEC_22, DOUBLE, "Molecular distance edge between secondary and secondary C") \
    X(MDEC_23, DOUBLE, "Molecular distance edge between secondary and tertiary C") \
    X(MDEC_24, DOUBLE, "Molecular distance edge between secondary and quaternary C") \
    X(MDEC_33, DOUBLE, "Molecular distance edge between tertiary and tertiary C") \
    X(MDEC_34, DOUBLE, "Molecular distance edge between tertiary and quaternary C") \
    X(MDEC_44, DOUBLE, "Molecular distance edge between quaternary and quaternary C") \
    X(MDEO_11, DOUBLE, "Molecular distance edge between primary and primary O") \
    X(MDEO_12, DOUBLE, "Molecular distance edge between primary and secondary O") \
    X(MDEO_22, DOUBLE, "Molecular distance edge between secondary and secondary O") \
    X(MDEN_11, DOUBLE, "Molecular distance edge between primary and primary N") \
    X(MDEN_12, DOUBLE, "Molecular distance edge between primary and secondary N") \
    X(MDEN_13, DOUBLE, "Molecular distance edge between primary and tertiary N") \
    X(MDEN_22, DOUBLE, "Molecular distance edge between secondary and secondary N") \
    X(MDEN_23, DOUBLE, "Molecular distance edge between secondary and tertiary N") \
    X(MDEN_33, DOUBLE, "Molecular distance edge between tertiary and tertiary N") \
    X(SpMax_DzZ, DOUBLE, "Leading eigenvalue of Z-weighted Barysz matrix") \
    X(SpAbs_DzZ, DOUBLE, "Graph energy (sum |lambda|) of Z-weighted Barysz matrix") \
    X(SpAD_DzZ, DOUBLE, "Spectral absolute deviation of Z-weighted Barysz matrix") \
    X(SpMAD_DzZ, DOUBLE, "Spectral mean absolute deviation of Z-weighted Barysz matrix") \
    X(SpDiam_DzZ, DOUBLE, "Spectral diameter (max - min) of Z-weighted Barysz matrix") \
    X(SpMax_Dzp, DOUBLE, "Leading eigenvalue of polarizability-weighted Barysz matrix") \
    X(SpAbs_Dzp, DOUBLE, "Graph energy of polarizability-weighted Barysz matrix") \
    X(SpMax_Dzse, DOUBLE, "Leading eigenvalue of Sanderson EN-weighted Barysz matrix") \
    X(SpAbs_Dzse, DOUBLE, "Graph energy of Sanderson EN-weighted Barysz matrix") \
    X(SpMax_D, DOUBLE, "Leading eigenvalue of topological distance matrix") \
    X(SpAbs_D, DOUBLE, "Graph energy of topological distance matrix") \
    X(SpAD_D, DOUBLE, "Spectral absolute deviation of topological distance matrix") \
    X(SpMAD_D, DOUBLE, "Spectral mean absolute deviation of topological distance matrix") \
    X(SpDiam_D, DOUBLE, "Spectral diameter of topological distance matrix") \
    X(SpAD_A, DOUBLE, "Spectral absolute deviation of adjacency matrix") \
    X(SpMAD_A, DOUBLE, "Spectral mean absolute deviation of adjacency matrix") \
    X(SpDiam_A, DOUBLE, "Spectral diameter of adjacency matrix")

enum {
#define ENUM_ENTRY(col, type, text) QC_##col,
    QSAR_CLASSIC_COLUMNS(ENUM_ENTRY)
#undef ENUM_ENTRY
    NUM_QSAR_CLASSIC_DESCRIPTORS
};

typedef struct {
    descriptor_value_t values[NUM_QSAR_CLASSIC_DESCRIPTORS];
    bool galvez_mde_done;
    bool dzz_done;
    bool weighted_done;
    bool d_spec_done;
    bool a_spec_done;
} qsar_classic_cache_t;

typedef struct {
    double sp_max, sp_abs, sp_ad, sp_mad, sp_diam;
} spec_summary_t;

static spec_summary_t summarize_spectrum(const double* eig, int n) {
    spec_summary_t out = {0};
    if (n <= 0) return out;
    double sum = 0.0, abs_sum = 0.0;
    double emin = eig[0], emax = eig[n - 1];
    for (int i = 0; i < n; i++) {
        double e = eig[i];
        sum += e;
        abs_sum += fabs(e);
    }
    double mean = sum / (double)n;
    double ad = 0.0;
    for (int i = 0; i < n; i++) ad += fabs(eig[i] - mean);
    out.sp_max = emax;
    out.sp_abs = abs_sum;
    out.sp_ad = ad;
    out.sp_mad = ad / (double)n;
    out.sp_diam = emax - emin;
    return out;
}

static int mde_carbon_slot(int v1, int v2) {
    if (v1 > v2) { int t = v1; v1 = v2; v2 = t; }
    static const int lut[5][5] = {
        {-1, -1, -1, -1, -1},
        {-1,  0,  1,  2,  3},
        {-1,  1,  4,  5,  6},
        {-1,  2,  5,  7,  8},
        {-1,  3,  6,  8,  9}
    };
    return (v1 >= 1 && v1 <= 4 && v2 >= 1 && v2 <= 4) ? lut[v1][v2] : -1;
}

static int mde_oxygen_slot(int v1, int v2) {
    if (v1 > v2) { int t = v1; v1 = v2; v2 = t; }
    if (v1 == 1 && v2 == 1) return 10;
    if (v1 == 1 && v2 == 2) return 11;
    if (v1 == 2 && v2 == 2) return 12;
    return -1;
}

static int mde_nitrogen_slot(int v1, int v2) {
    if (v1 > v2) { int t = v1; v1 = v2; v2 = t; }
    if (v1 == 1 && v2 == 1) return 13;
    if (v1 == 1 && v2 == 2) return 14;
    if (v1 == 1 && v2 == 3) return 15;
    if (v1 == 2 && v2 == 2) return 16;
    if (v1 == 2 && v2 == 3) return 17;
    if (v1 == 3 && v2 == 3) return 18;
    return -1;
}

static void compute_galvez_and_mde(const molecule_t* mol, fast_graph_t* g,
                                   qsar_classic_cache_t* cache) {
    descriptor_value_t* v = cache->values;
    cache->galvez_mde_done = true;

    int n = g->n;
    if (n < 2) return;

    /* A neighbor of one endpoint of a d <= 10 pair lies at most 11
     * hops from the other. LCM(1..11)^2 makes all inverse squares
     * exact, including cancellations in symmetric neighborhoods. */
    enum { SCALE = 27720 * 27720 };
    static const int inv_sq[] = {
        0, SCALE, SCALE/4, SCALE/9, SCALE/16, SCALE/25,
        SCALE/36, SCALE/49, SCALE/64, SCALE/81, SCALE/100, SCALE/121
    };
    _Static_assert((int64_t)MAX_ATOMS * MAX_ATOMS / 2 * MAX_NEIGHBORS <= INT64_MAX / SCALE,
                   "Scaled Galvez sums can overflow");
    int64_t ggi[11] = {0};
    int64_t pair_cnt[11] = {0};
    double mde_logsum[19] = {0};
    double mde_correction[19] = {0};
    int64_t mde_cnt[19] = {0};

    const int16_t* dist = g->dist;
    for (int i = 0; i < n; i++) {
        const int16_t* di = dist + (size_t)i * (size_t)n;
        element_t ei = mol->atoms[g->h2a[i]].element;
        int deg_i = g->deg[i];
        int ei0 = g->adj_off[i], ei1 = g->adj_off[i + 1];

        for (int j = i + 1; j < n; j++) {
            int d = di[j];
            if (d <= 0) continue;

            if (d <= 10) {
                int64_t mij = 0;
                for (int e = ei0; e < ei1; e++) {
                    int dn = dist[(size_t)g->adj_to[e] * (size_t)n + (size_t)j];
                    mij += inv_sq[dn];
                }
                int64_t mji = 0;
                int ej0 = g->adj_off[j], ej1 = g->adj_off[j + 1];
                for (int e = ej0; e < ej1; e++) {
                    int dn = di[g->adj_to[e]];
                    mji += inv_sq[dn];
                }
                ggi[d] += llabs(mij - mji);
                pair_cnt[d]++;
            }

            element_t ej = mol->atoms[g->h2a[j]].element;
            if (ei == ej) {
                int slot = -1;
                if (ei == ELEM_C) slot = mde_carbon_slot(deg_i, g->deg[j]);
                else if (ei == ELEM_O) slot = mde_oxygen_slot(deg_i, g->deg[j]);
                else if (ei == ELEM_N) slot = mde_nitrogen_slot(deg_i, g->deg[j]);
                if (slot >= 0) {
                    /* Kahan summation keeps the geometric mean stable
                     * when a degree class contains millions of pairs. */
                    double term = log((double)d) - mde_correction[slot];
                    double sum = mde_logsum[slot] + term;
                    mde_correction[slot] = (sum - mde_logsum[slot]) - term;
                    mde_logsum[slot] = sum;
                    mde_cnt[slot]++;
                }
            }
        }
    }

    double jgt = 0.0;
    for (int k = 1; k <= 10; k++) {
        double raw = (double)ggi[k] / SCALE;
        double jgi_k = pair_cnt[k] > 0 ? raw / (double)pair_cnt[k] : 0.0;
        v[QC_GGI1 + (k - 1)].d = raw;
        v[QC_JGI1 + (k - 1)].d = jgi_k;
        jgt += jgi_k;
    }
    v[QC_JGT10].d = jgt;

    for (int s = 0; s < 19; s++) {
        if (mde_cnt[s] > 0) {
            v[QC_MDEC_11 + s].d = (double)mde_cnt[s] / exp(mde_logsum[s] / (double)mde_cnt[s]);
        } else {
            v[QC_MDEC_11 + s].d = 0.0;
        }
    }
}

static bool barysz_scales(const molecule_t* mol, const fast_graph_t* g, bool polar,
                          double* scale) {
    const elem_props_t* carbon = get_elem_props(ELEM_C);
    double ref = polar ? carbon->polz : carbon->sanderson;
    for (int i = 0; i < g->n; i++) {
        const elem_props_t* p = get_elem_props(mol->atoms[g->h2a[i]].element);
        double value = polar ? p->polz : p->sanderson;
        if (!isfinite(value) || value <= 0.) return false;
        scale[i] = ref / value;
    }
    return true;
}

/* Parameter coverage differs for the two tables. Only an available
 * matrix may enter the eigensolver, even when both were requested. */
static bool weighted_spectra(const molecule_t* mol, fast_graph_t* g, descriptor_value_t* v) {
    int n = g->n;
    bool all_c = true;
    for (int i = 0; i < n; i++)
        if (mol->atoms[g->h2a[i]].element != ELEM_C) { all_c = false; break; }
    if (all_c) {
        if (!fast_graph_ensure_dzz_eig(mol, g)) return false;
        spec_summary_t s = summarize_spectrum(g->dzz_eig, n);
        v[QC_SpMax_Dzp].d = v[QC_SpMax_Dzse].d = s.sp_max;
        v[QC_SpAbs_Dzp].d = v[QC_SpAbs_Dzse].d = s.sp_abs;
        return true;
    }
    double scale[MAX_SPECTRUM_ATOMS];
    size_t nn = (size_t)n * n;
    double* buf = malloc(2 * (nn + n) * sizeof(*buf));
    if (!buf) return false;
    double* pol = buf;
    double* se = buf + nn;
    double* ep = buf + 2*nn;
    double* es = ep + n;
    bool has_pol = barysz_scales(mol, g, true, scale);
    if (has_pol) fast_graph_barysz(g, scale, pol);
    bool has_se = barysz_scales(mol, g, false, scale);
    if (has_se) fast_graph_barysz(g, scale, se);
    cchem_status_t status = CCHEM_OK;
    if (has_pol && has_se) status = fast_symmetric_eigenvalues_pair(pol, se, n, ep, es);
    else if (has_pol) status = fast_symmetric_eigenvalues(pol, n, ep);
    else if (has_se) status = fast_symmetric_eigenvalues(se, n, es);
    if (status == CCHEM_OK) {
        v[QC_SpMax_Dzp].d = has_pol ? ep[n-1] : NAN;
        v[QC_SpAbs_Dzp].d = has_pol ? summarize_spectrum(ep, n).sp_abs : NAN;
        v[QC_SpMax_Dzse].d = has_se ? es[n-1] : NAN;
        v[QC_SpAbs_Dzse].d = has_se ? summarize_spectrum(es, n).sp_abs : NAN;
    }
    free(buf);
    return status == CCHEM_OK;
}

static void store_spectrum(descriptor_value_t* v, const double* eig, int n) {
    spec_summary_t s = summarize_spectrum(eig, n);
    v[0].d = s.sp_max;
    v[1].d = s.sp_abs;
    v[2].d = s.sp_ad;
    v[3].d = s.sp_mad;
    v[4].d = s.sp_diam;
}

static cchem_status_t qsar_classic_value(const molecule_t* mol, int index,
                                         descriptor_value_t* value) {
    static _Thread_local qsar_classic_cache_t cache;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;

    if (!mol || !value || index < 0 || index >= NUM_QSAR_CLASSIC_DESCRIPTORS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
    uint64_t token = descriptor_cache_generation();
    if (!token || generation != token || owner != mol) {
        generation = 0;
        memset(&cache, 0, sizeof(cache));
        owner = mol;
        generation = token;
    }

    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return CCHEM_ERROR_MEMORY;

    if (index <= QC_MDEN_33) {
        if (!cache.galvez_mde_done) {
            if (!fast_graph_ensure_bfs(g)) return CCHEM_ERROR_MEMORY;
            compute_galvez_and_mde(mol, g, &cache);
        }
    } else if (g->n == 0) {
        value->d = 0.;
        return CCHEM_OK;
    } else if (g->n > MAX_SPECTRUM_ATOMS || (g->has_dummy && index <= QC_SpAbs_Dzse)) {
        value->d = NAN;
        return CCHEM_OK;
    } else if (index <= QC_SpDiam_DzZ) {
        if (!cache.dzz_done) {
            if (token && !cache.d_spec_done) {
                if (!fast_graph_ensure_dzz_and_dist_eig(mol, g)) return CCHEM_ERROR_MEMORY;
                store_spectrum(&cache.values[QC_SpMax_D], g->dist_eig, g->n);
                cache.d_spec_done = true;
            } else if (!fast_graph_ensure_dzz_eig(mol, g)) {
                return CCHEM_ERROR_MEMORY;
            }
            store_spectrum(&cache.values[QC_SpMax_DzZ], g->dzz_eig, g->n);
            cache.dzz_done = true;
        }
    } else if (index <= QC_SpAbs_Dzse) {
        if (!cache.weighted_done) {
            if (!weighted_spectra(mol, g, cache.values)) return CCHEM_ERROR_MEMORY;
            cache.weighted_done = true;
        }
    } else if (index <= QC_SpDiam_D) {
        if (!cache.d_spec_done) {
            if (!fast_graph_ensure_dist_eig(g)) return CCHEM_ERROR_MEMORY;
            store_spectrum(&cache.values[QC_SpMax_D], g->dist_eig, g->n);
            cache.d_spec_done = true;
        }
    } else if (!cache.a_spec_done) {
        if (!fast_graph_ensure_adj_eig(g)) return CCHEM_ERROR_MEMORY;
        spec_summary_t s = summarize_spectrum(g->adj_eig, g->n);
        cache.values[QC_SpAD_A].d = s.sp_ad;
        cache.values[QC_SpMAD_A].d = s.sp_mad;
        cache.values[QC_SpDiam_A].d = s.sp_diam;
        cache.a_spec_done = true;
    }

    *value = cache.values[index];
    return CCHEM_OK;
}

#define ACCESSOR(col, type, text) \
static cchem_status_t desc_qc_##col(const molecule_t* mol, descriptor_value_t* value) { \
    return qsar_classic_value(mol, QC_##col, value); \
}
QSAR_CLASSIC_COLUMNS(ACCESSOR)
#undef ACCESSOR

void descriptors_register_qsar_classic(void) {
#define DEF(col, type, text) \
    { .name = #col, .description = text, .category = DESC_CATEGORY_CUSTOM, \
      .value_type = DESC_VALUE_##type, .compute = desc_qc_##col },
    static const descriptor_def_t defs[] = { QSAR_CLASSIC_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_CLASSIC_DESCRIPTORS,
                   "QSAR classic descriptor count mismatch");
    for (int i = 0; i < NUM_QSAR_CLASSIC_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
