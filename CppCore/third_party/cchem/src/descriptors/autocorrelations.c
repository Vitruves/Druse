/* Heavy-atom Broto–Moreau autocorrelations. Each unordered pair
 * contributes once at its shortest topological separation. Lag zero
 * consists of the self products. Empty bins and normalized statistics
 * with no variance use zero. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "charges.h"
#include "distances.h"
#include "fast_linalg.h"
#include "properties.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define AC_HAVE_NEON 1
#else
#define AC_HAVE_NEON 0
#endif

enum {
    PROPS = 6, LAGS = 8,
    ATS_OFFSET = 0,
    AATS_OFFSET = PROPS * (LAGS + 1),
    ATSC_OFFSET = AATS_OFFSET + PROPS * LAGS,
    MATS_OFFSET = ATSC_OFFSET + PROPS * LAGS,
    GATS_OFFSET = MATS_OFFSET + PROPS * LAGS,
    NUM_AUTOCORR_DESCRIPTORS = GATS_OFFSET + PROPS * LAGS
};

int descriptors_compute_autocorr_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    memset(values, 0, NUM_AUTOCORR_DESCRIPTORS * sizeof(*values));
    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return -1;
    const int n = g->n;
    if (!n) return NUM_AUTOCORR_DESCRIPTORS;
    const double* charge = gasteiger_charges(mol);
    if (!charge) return -1;
    if (!fast_graph_ensure_bfs(g)) return -1;

    double stack_x[128 * PROPS];
    double stack_xc[128 * PROPS];
    double* x  = (n <= 128) ? stack_x  : malloc((size_t)n * PROPS * sizeof(double));
    double* xc = (n <= 128) ? stack_xc : malloc((size_t)n * PROPS * sizeof(double));
    if (!x || !xc) {
        if (x  && x  != stack_x)  free(x);
        if (xc && xc != stack_xc) free(xc);
        return -1;
    }

    double mu[PROPS] = {0}, ss[PROPS] = {0};
    double ats[LAGS][PROPS] = {{0}}, atsc[LAGS][PROPS] = {{0}}, diff[LAGS][PROPS] = {{0}};
    double ats0[PROPS] = {0};
    int count[LAGS] = {0};

    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* e = get_elem_props(a->element);
        double* xi = x + (size_t)i * PROPS;
        xi[0] = atom_mass(a, false);
        xi[1] = e->vdw;
        xi[2] = e->sanderson;
        xi[3] = e->polz;
        xi[4] = e->ie;
        xi[5] = charge[ai];
        for (int p = 0; p < PROPS; p++) {
            mu[p] += xi[p];
            ats0[p] += xi[p] * xi[p];
        }
    }
    for (int p = 0; p < PROPS; p++) {
        mu[p] /= n;
        values[p * (LAGS + 1)].d = ats0[p];
    }

    for (int i = 0; i < n; i++) {
        const double* xi = x + (size_t)i * PROPS;
        double* xci = xc + (size_t)i * PROPS;
        for (int p = 0; p < PROPS; p++) {
            double dev = xi[p] - mu[p];
            xci[p] = dev;
            ss[p] += dev * dev;
        }
    }

    /* Sweep upper triangle of cached BFS distance matrix with 6-property NEON FMA */
    const int16_t* dist = g->dist;
    for (int i = 0; i < n; i++) {
        const int16_t* drow = dist + (size_t)i * (size_t)n;
        const double* xi  = x  + (size_t)i * PROPS;
        const double* xci = xc + (size_t)i * PROPS;
#if AC_HAVE_NEON
        float64x2_t xi0 = vld1q_f64(xi);
        float64x2_t xi1 = vld1q_f64(xi + 2);
        float64x2_t xi2 = vld1q_f64(xi + 4);
        float64x2_t ci0 = vld1q_f64(xci);
        float64x2_t ci1 = vld1q_f64(xci + 2);
        float64x2_t ci2 = vld1q_f64(xci + 4);
#endif
        for (int j = i + 1; j < n; j++) {
            int lag = (int)drow[j];
            if ((unsigned)(lag - 1) >= (unsigned)LAGS) continue;
            int idx = lag - 1;
            count[idx]++;
            const double* xj  = x  + (size_t)j * PROPS;
            const double* xcj = xc + (size_t)j * PROPS;
#if AC_HAVE_NEON
            float64x2_t xj0 = vld1q_f64(xj);
            float64x2_t xj1 = vld1q_f64(xj + 2);
            float64x2_t xj2 = vld1q_f64(xj + 4);
            float64x2_t cj0 = vld1q_f64(xcj);
            float64x2_t cj1 = vld1q_f64(xcj + 2);
            float64x2_t cj2 = vld1q_f64(xcj + 4);
            float64x2_t df0 = vsubq_f64(xi0, xj0);
            float64x2_t df1 = vsubq_f64(xi1, xj1);
            float64x2_t df2 = vsubq_f64(xi2, xj2);
            double* ap = ats[idx];
            double* cp = atsc[idx];
            double* dp = diff[idx];
            vst1q_f64(ap,     vfmaq_f64(vld1q_f64(ap),     xi0, xj0));
            vst1q_f64(ap + 2, vfmaq_f64(vld1q_f64(ap + 2), xi1, xj1));
            vst1q_f64(ap + 4, vfmaq_f64(vld1q_f64(ap + 4), xi2, xj2));
            vst1q_f64(cp,     vfmaq_f64(vld1q_f64(cp),     ci0, cj0));
            vst1q_f64(cp + 2, vfmaq_f64(vld1q_f64(cp + 2), ci1, cj1));
            vst1q_f64(cp + 4, vfmaq_f64(vld1q_f64(cp + 4), ci2, cj2));
            vst1q_f64(dp,     vfmaq_f64(vld1q_f64(dp),     df0, df0));
            vst1q_f64(dp + 2, vfmaq_f64(vld1q_f64(dp + 2), df1, df1));
            vst1q_f64(dp + 4, vfmaq_f64(vld1q_f64(dp + 4), df2, df2));
#else
            for (int p = 0; p < PROPS; p++) {
                double a = xi[p], b = xj[p];
                ats[idx][p]  += a * b;
                atsc[idx][p] += xci[p] * xcj[p];
                double d = a - b;
                diff[idx][p] += d * d;
            }
#endif
        }
    }

    if (x  != stack_x)  free(x);
    if (xc != stack_xc) free(xc);

    for (int p = 0; p < PROPS; p++) {
        for (int lag = 1; lag <= LAGS; lag++) {
            int idx = lag - 1;
            int pos = p * LAGS + idx;
            int pairs = count[idx];
            values[p * (LAGS + 1) + lag].d = ats[idx][p];
            values[ATSC_OFFSET + pos].d = atsc[idx][p];
            if (!pairs) continue;
            values[AATS_OFFSET + pos].d = ats[idx][p] / pairs;
            if (ss[p] <= 1e-24 * n) continue;
            values[MATS_OFFSET + pos].d = n * atsc[idx][p] / (pairs * ss[p]);
            values[GATS_OFFSET + pos].d = (n - 1) * diff[idx][p] / (2 * pairs * ss[p]);
        }
    }
    return NUM_AUTOCORR_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_autocorr_all, NUM_AUTOCORR_DESCRIPTORS)

/* Macro for generating individual ATS descriptor functions (has lag 0) */
#define DEFINE_ATS_FUNC(name, prop_idx, lag) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, ATS_OFFSET + (prop_idx) * 9 + (lag), value); \
}

/* Macro for generating AATS descriptor functions (lags 1-8 only) */
#define DEFINE_AATS_FUNC(name, prop_idx, lag) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, AATS_OFFSET + (prop_idx) * 8 + ((lag) - 1), value); \
}

/* Macro for generating ATSC descriptor functions (lags 1-8 only) */
#define DEFINE_ATSC_FUNC(name, prop_idx, lag) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, ATSC_OFFSET + (prop_idx) * 8 + ((lag) - 1), value); \
}

/* Macro for generating MATS descriptor functions (lags 1-8 only) */
#define DEFINE_MATS_FUNC(name, prop_idx, lag) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, MATS_OFFSET + (prop_idx) * 8 + ((lag) - 1), value); \
}

/* Macro for generating GATS descriptor functions (lags 1-8 only) */
#define DEFINE_GATS_FUNC(name, prop_idx, lag) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, GATS_OFFSET + (prop_idx) * 8 + ((lag) - 1), value); \
}

/* ATSm: Mass-weighted (property index 0) */
DEFINE_ATS_FUNC(ats_m0, 0, 0)
DEFINE_ATS_FUNC(ats_m1, 0, 1)
DEFINE_ATS_FUNC(ats_m2, 0, 2)
DEFINE_ATS_FUNC(ats_m3, 0, 3)
DEFINE_ATS_FUNC(ats_m4, 0, 4)
DEFINE_ATS_FUNC(ats_m5, 0, 5)
DEFINE_ATS_FUNC(ats_m6, 0, 6)
DEFINE_ATS_FUNC(ats_m7, 0, 7)
DEFINE_ATS_FUNC(ats_m8, 0, 8)

/* ATSv: Volume-weighted (property index 1) */
DEFINE_ATS_FUNC(ats_v0, 1, 0)
DEFINE_ATS_FUNC(ats_v1, 1, 1)
DEFINE_ATS_FUNC(ats_v2, 1, 2)
DEFINE_ATS_FUNC(ats_v3, 1, 3)
DEFINE_ATS_FUNC(ats_v4, 1, 4)
DEFINE_ATS_FUNC(ats_v5, 1, 5)
DEFINE_ATS_FUNC(ats_v6, 1, 6)
DEFINE_ATS_FUNC(ats_v7, 1, 7)
DEFINE_ATS_FUNC(ats_v8, 1, 8)

/* ATSe: Electronegativity-weighted (property index 2) */
DEFINE_ATS_FUNC(ats_e0, 2, 0)
DEFINE_ATS_FUNC(ats_e1, 2, 1)
DEFINE_ATS_FUNC(ats_e2, 2, 2)
DEFINE_ATS_FUNC(ats_e3, 2, 3)
DEFINE_ATS_FUNC(ats_e4, 2, 4)
DEFINE_ATS_FUNC(ats_e5, 2, 5)
DEFINE_ATS_FUNC(ats_e6, 2, 6)
DEFINE_ATS_FUNC(ats_e7, 2, 7)
DEFINE_ATS_FUNC(ats_e8, 2, 8)

/* ATSp: Polarizability-weighted (property index 3) */
DEFINE_ATS_FUNC(ats_p0, 3, 0)
DEFINE_ATS_FUNC(ats_p1, 3, 1)
DEFINE_ATS_FUNC(ats_p2, 3, 2)
DEFINE_ATS_FUNC(ats_p3, 3, 3)
DEFINE_ATS_FUNC(ats_p4, 3, 4)
DEFINE_ATS_FUNC(ats_p5, 3, 5)
DEFINE_ATS_FUNC(ats_p6, 3, 6)
DEFINE_ATS_FUNC(ats_p7, 3, 7)
DEFINE_ATS_FUNC(ats_p8, 3, 8)

/* ATSi: Ionization potential-weighted (property index 4) */
DEFINE_ATS_FUNC(ats_i0, 4, 0)
DEFINE_ATS_FUNC(ats_i1, 4, 1)
DEFINE_ATS_FUNC(ats_i2, 4, 2)
DEFINE_ATS_FUNC(ats_i3, 4, 3)
DEFINE_ATS_FUNC(ats_i4, 4, 4)
DEFINE_ATS_FUNC(ats_i5, 4, 5)
DEFINE_ATS_FUNC(ats_i6, 4, 6)
DEFINE_ATS_FUNC(ats_i7, 4, 7)
DEFINE_ATS_FUNC(ats_i8, 4, 8)

/* ATSc: Charge-weighted (property index 5) */
DEFINE_ATS_FUNC(ats_c0, 5, 0)
DEFINE_ATS_FUNC(ats_c1, 5, 1)
DEFINE_ATS_FUNC(ats_c2, 5, 2)
DEFINE_ATS_FUNC(ats_c3, 5, 3)
DEFINE_ATS_FUNC(ats_c4, 5, 4)
DEFINE_ATS_FUNC(ats_c5, 5, 5)
DEFINE_ATS_FUNC(ats_c6, 5, 6)
DEFINE_ATS_FUNC(ats_c7, 5, 7)
DEFINE_ATS_FUNC(ats_c8, 5, 8)

/* ============================================================================
 * AATS: Average Autocorrelations (lags 1-8 only)
 * ============================================================================ */

/* AATSm: Mass-weighted (property index 0) */
DEFINE_AATS_FUNC(aats_m1, 0, 1)
DEFINE_AATS_FUNC(aats_m2, 0, 2)
DEFINE_AATS_FUNC(aats_m3, 0, 3)
DEFINE_AATS_FUNC(aats_m4, 0, 4)
DEFINE_AATS_FUNC(aats_m5, 0, 5)
DEFINE_AATS_FUNC(aats_m6, 0, 6)
DEFINE_AATS_FUNC(aats_m7, 0, 7)
DEFINE_AATS_FUNC(aats_m8, 0, 8)

/* AATSv: Volume-weighted (property index 1) */
DEFINE_AATS_FUNC(aats_v1, 1, 1)
DEFINE_AATS_FUNC(aats_v2, 1, 2)
DEFINE_AATS_FUNC(aats_v3, 1, 3)
DEFINE_AATS_FUNC(aats_v4, 1, 4)
DEFINE_AATS_FUNC(aats_v5, 1, 5)
DEFINE_AATS_FUNC(aats_v6, 1, 6)
DEFINE_AATS_FUNC(aats_v7, 1, 7)
DEFINE_AATS_FUNC(aats_v8, 1, 8)

/* AATSe: Electronegativity-weighted (property index 2) */
DEFINE_AATS_FUNC(aats_e1, 2, 1)
DEFINE_AATS_FUNC(aats_e2, 2, 2)
DEFINE_AATS_FUNC(aats_e3, 2, 3)
DEFINE_AATS_FUNC(aats_e4, 2, 4)
DEFINE_AATS_FUNC(aats_e5, 2, 5)
DEFINE_AATS_FUNC(aats_e6, 2, 6)
DEFINE_AATS_FUNC(aats_e7, 2, 7)
DEFINE_AATS_FUNC(aats_e8, 2, 8)

/* AATSp: Polarizability-weighted (property index 3) */
DEFINE_AATS_FUNC(aats_p1, 3, 1)
DEFINE_AATS_FUNC(aats_p2, 3, 2)
DEFINE_AATS_FUNC(aats_p3, 3, 3)
DEFINE_AATS_FUNC(aats_p4, 3, 4)
DEFINE_AATS_FUNC(aats_p5, 3, 5)
DEFINE_AATS_FUNC(aats_p6, 3, 6)
DEFINE_AATS_FUNC(aats_p7, 3, 7)
DEFINE_AATS_FUNC(aats_p8, 3, 8)

/* AATSi: Ionization potential-weighted (property index 4) */
DEFINE_AATS_FUNC(aats_i1, 4, 1)
DEFINE_AATS_FUNC(aats_i2, 4, 2)
DEFINE_AATS_FUNC(aats_i3, 4, 3)
DEFINE_AATS_FUNC(aats_i4, 4, 4)
DEFINE_AATS_FUNC(aats_i5, 4, 5)
DEFINE_AATS_FUNC(aats_i6, 4, 6)
DEFINE_AATS_FUNC(aats_i7, 4, 7)
DEFINE_AATS_FUNC(aats_i8, 4, 8)

/* AATSc: Charge-weighted (property index 5) */
DEFINE_AATS_FUNC(aats_c1, 5, 1)
DEFINE_AATS_FUNC(aats_c2, 5, 2)
DEFINE_AATS_FUNC(aats_c3, 5, 3)
DEFINE_AATS_FUNC(aats_c4, 5, 4)
DEFINE_AATS_FUNC(aats_c5, 5, 5)
DEFINE_AATS_FUNC(aats_c6, 5, 6)
DEFINE_AATS_FUNC(aats_c7, 5, 7)
DEFINE_AATS_FUNC(aats_c8, 5, 8)

/* ============================================================================
 * ATSC: Centered Autocorrelations (lags 1-8 only)
 * ============================================================================ */

/* ATSCm: Mass-weighted (property index 0) */
DEFINE_ATSC_FUNC(atsc_m1, 0, 1)
DEFINE_ATSC_FUNC(atsc_m2, 0, 2)
DEFINE_ATSC_FUNC(atsc_m3, 0, 3)
DEFINE_ATSC_FUNC(atsc_m4, 0, 4)
DEFINE_ATSC_FUNC(atsc_m5, 0, 5)
DEFINE_ATSC_FUNC(atsc_m6, 0, 6)
DEFINE_ATSC_FUNC(atsc_m7, 0, 7)
DEFINE_ATSC_FUNC(atsc_m8, 0, 8)

/* ATSCv: Volume-weighted (property index 1) */
DEFINE_ATSC_FUNC(atsc_v1, 1, 1)
DEFINE_ATSC_FUNC(atsc_v2, 1, 2)
DEFINE_ATSC_FUNC(atsc_v3, 1, 3)
DEFINE_ATSC_FUNC(atsc_v4, 1, 4)
DEFINE_ATSC_FUNC(atsc_v5, 1, 5)
DEFINE_ATSC_FUNC(atsc_v6, 1, 6)
DEFINE_ATSC_FUNC(atsc_v7, 1, 7)
DEFINE_ATSC_FUNC(atsc_v8, 1, 8)

/* ATSCe: Electronegativity-weighted (property index 2) */
DEFINE_ATSC_FUNC(atsc_e1, 2, 1)
DEFINE_ATSC_FUNC(atsc_e2, 2, 2)
DEFINE_ATSC_FUNC(atsc_e3, 2, 3)
DEFINE_ATSC_FUNC(atsc_e4, 2, 4)
DEFINE_ATSC_FUNC(atsc_e5, 2, 5)
DEFINE_ATSC_FUNC(atsc_e6, 2, 6)
DEFINE_ATSC_FUNC(atsc_e7, 2, 7)
DEFINE_ATSC_FUNC(atsc_e8, 2, 8)

/* ATSCp: Polarizability-weighted (property index 3) */
DEFINE_ATSC_FUNC(atsc_p1, 3, 1)
DEFINE_ATSC_FUNC(atsc_p2, 3, 2)
DEFINE_ATSC_FUNC(atsc_p3, 3, 3)
DEFINE_ATSC_FUNC(atsc_p4, 3, 4)
DEFINE_ATSC_FUNC(atsc_p5, 3, 5)
DEFINE_ATSC_FUNC(atsc_p6, 3, 6)
DEFINE_ATSC_FUNC(atsc_p7, 3, 7)
DEFINE_ATSC_FUNC(atsc_p8, 3, 8)

/* ATSCi: Ionization potential-weighted (property index 4) */
DEFINE_ATSC_FUNC(atsc_i1, 4, 1)
DEFINE_ATSC_FUNC(atsc_i2, 4, 2)
DEFINE_ATSC_FUNC(atsc_i3, 4, 3)
DEFINE_ATSC_FUNC(atsc_i4, 4, 4)
DEFINE_ATSC_FUNC(atsc_i5, 4, 5)
DEFINE_ATSC_FUNC(atsc_i6, 4, 6)
DEFINE_ATSC_FUNC(atsc_i7, 4, 7)
DEFINE_ATSC_FUNC(atsc_i8, 4, 8)

/* ATSCc: Charge-weighted (property index 5) */
DEFINE_ATSC_FUNC(atsc_c1, 5, 1)
DEFINE_ATSC_FUNC(atsc_c2, 5, 2)
DEFINE_ATSC_FUNC(atsc_c3, 5, 3)
DEFINE_ATSC_FUNC(atsc_c4, 5, 4)
DEFINE_ATSC_FUNC(atsc_c5, 5, 5)
DEFINE_ATSC_FUNC(atsc_c6, 5, 6)
DEFINE_ATSC_FUNC(atsc_c7, 5, 7)
DEFINE_ATSC_FUNC(atsc_c8, 5, 8)

/* ============================================================================
 * MATS: Moran Autocorrelations (lags 1-8 only)
 * ============================================================================ */

/* MATSm: Mass-weighted (property index 0) */
DEFINE_MATS_FUNC(mats_m1, 0, 1)
DEFINE_MATS_FUNC(mats_m2, 0, 2)
DEFINE_MATS_FUNC(mats_m3, 0, 3)
DEFINE_MATS_FUNC(mats_m4, 0, 4)
DEFINE_MATS_FUNC(mats_m5, 0, 5)
DEFINE_MATS_FUNC(mats_m6, 0, 6)
DEFINE_MATS_FUNC(mats_m7, 0, 7)
DEFINE_MATS_FUNC(mats_m8, 0, 8)

/* MATSv: Volume-weighted (property index 1) */
DEFINE_MATS_FUNC(mats_v1, 1, 1)
DEFINE_MATS_FUNC(mats_v2, 1, 2)
DEFINE_MATS_FUNC(mats_v3, 1, 3)
DEFINE_MATS_FUNC(mats_v4, 1, 4)
DEFINE_MATS_FUNC(mats_v5, 1, 5)
DEFINE_MATS_FUNC(mats_v6, 1, 6)
DEFINE_MATS_FUNC(mats_v7, 1, 7)
DEFINE_MATS_FUNC(mats_v8, 1, 8)

/* MATSe: Electronegativity-weighted (property index 2) */
DEFINE_MATS_FUNC(mats_e1, 2, 1)
DEFINE_MATS_FUNC(mats_e2, 2, 2)
DEFINE_MATS_FUNC(mats_e3, 2, 3)
DEFINE_MATS_FUNC(mats_e4, 2, 4)
DEFINE_MATS_FUNC(mats_e5, 2, 5)
DEFINE_MATS_FUNC(mats_e6, 2, 6)
DEFINE_MATS_FUNC(mats_e7, 2, 7)
DEFINE_MATS_FUNC(mats_e8, 2, 8)

/* MATSp: Polarizability-weighted (property index 3) */
DEFINE_MATS_FUNC(mats_p1, 3, 1)
DEFINE_MATS_FUNC(mats_p2, 3, 2)
DEFINE_MATS_FUNC(mats_p3, 3, 3)
DEFINE_MATS_FUNC(mats_p4, 3, 4)
DEFINE_MATS_FUNC(mats_p5, 3, 5)
DEFINE_MATS_FUNC(mats_p6, 3, 6)
DEFINE_MATS_FUNC(mats_p7, 3, 7)
DEFINE_MATS_FUNC(mats_p8, 3, 8)

/* MATSi: Ionization potential-weighted (property index 4) */
DEFINE_MATS_FUNC(mats_i1, 4, 1)
DEFINE_MATS_FUNC(mats_i2, 4, 2)
DEFINE_MATS_FUNC(mats_i3, 4, 3)
DEFINE_MATS_FUNC(mats_i4, 4, 4)
DEFINE_MATS_FUNC(mats_i5, 4, 5)
DEFINE_MATS_FUNC(mats_i6, 4, 6)
DEFINE_MATS_FUNC(mats_i7, 4, 7)
DEFINE_MATS_FUNC(mats_i8, 4, 8)

/* MATSc: Charge-weighted (property index 5) */
DEFINE_MATS_FUNC(mats_c1, 5, 1)
DEFINE_MATS_FUNC(mats_c2, 5, 2)
DEFINE_MATS_FUNC(mats_c3, 5, 3)
DEFINE_MATS_FUNC(mats_c4, 5, 4)
DEFINE_MATS_FUNC(mats_c5, 5, 5)
DEFINE_MATS_FUNC(mats_c6, 5, 6)
DEFINE_MATS_FUNC(mats_c7, 5, 7)
DEFINE_MATS_FUNC(mats_c8, 5, 8)

/* ============================================================================
 * GATS: Geary Autocorrelations (lags 1-8 only)
 * ============================================================================ */

/* GATSm: Mass-weighted (property index 0) */
DEFINE_GATS_FUNC(gats_m1, 0, 1)
DEFINE_GATS_FUNC(gats_m2, 0, 2)
DEFINE_GATS_FUNC(gats_m3, 0, 3)
DEFINE_GATS_FUNC(gats_m4, 0, 4)
DEFINE_GATS_FUNC(gats_m5, 0, 5)
DEFINE_GATS_FUNC(gats_m6, 0, 6)
DEFINE_GATS_FUNC(gats_m7, 0, 7)
DEFINE_GATS_FUNC(gats_m8, 0, 8)

/* GATSv: Volume-weighted (property index 1) */
DEFINE_GATS_FUNC(gats_v1, 1, 1)
DEFINE_GATS_FUNC(gats_v2, 1, 2)
DEFINE_GATS_FUNC(gats_v3, 1, 3)
DEFINE_GATS_FUNC(gats_v4, 1, 4)
DEFINE_GATS_FUNC(gats_v5, 1, 5)
DEFINE_GATS_FUNC(gats_v6, 1, 6)
DEFINE_GATS_FUNC(gats_v7, 1, 7)
DEFINE_GATS_FUNC(gats_v8, 1, 8)

/* GATSe: Electronegativity-weighted (property index 2) */
DEFINE_GATS_FUNC(gats_e1, 2, 1)
DEFINE_GATS_FUNC(gats_e2, 2, 2)
DEFINE_GATS_FUNC(gats_e3, 2, 3)
DEFINE_GATS_FUNC(gats_e4, 2, 4)
DEFINE_GATS_FUNC(gats_e5, 2, 5)
DEFINE_GATS_FUNC(gats_e6, 2, 6)
DEFINE_GATS_FUNC(gats_e7, 2, 7)
DEFINE_GATS_FUNC(gats_e8, 2, 8)

/* GATSp: Polarizability-weighted (property index 3) */
DEFINE_GATS_FUNC(gats_p1, 3, 1)
DEFINE_GATS_FUNC(gats_p2, 3, 2)
DEFINE_GATS_FUNC(gats_p3, 3, 3)
DEFINE_GATS_FUNC(gats_p4, 3, 4)
DEFINE_GATS_FUNC(gats_p5, 3, 5)
DEFINE_GATS_FUNC(gats_p6, 3, 6)
DEFINE_GATS_FUNC(gats_p7, 3, 7)
DEFINE_GATS_FUNC(gats_p8, 3, 8)

/* GATSi: Ionization potential-weighted (property index 4) */
DEFINE_GATS_FUNC(gats_i1, 4, 1)
DEFINE_GATS_FUNC(gats_i2, 4, 2)
DEFINE_GATS_FUNC(gats_i3, 4, 3)
DEFINE_GATS_FUNC(gats_i4, 4, 4)
DEFINE_GATS_FUNC(gats_i5, 4, 5)
DEFINE_GATS_FUNC(gats_i6, 4, 6)
DEFINE_GATS_FUNC(gats_i7, 4, 7)
DEFINE_GATS_FUNC(gats_i8, 4, 8)

/* GATSc: Charge-weighted (property index 5) */
DEFINE_GATS_FUNC(gats_c1, 5, 1)
DEFINE_GATS_FUNC(gats_c2, 5, 2)
DEFINE_GATS_FUNC(gats_c3, 5, 3)
DEFINE_GATS_FUNC(gats_c4, 5, 4)
DEFINE_GATS_FUNC(gats_c5, 5, 5)
DEFINE_GATS_FUNC(gats_c6, 5, 6)
DEFINE_GATS_FUNC(gats_c7, 5, 7)
DEFINE_GATS_FUNC(gats_c8, 5, 8)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_AUTOCORR_DESC(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_autocorrelations(void) {
    /* ATSm: Mass-weighted autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSm0", "Mass autocorr lag 0", desc_ats_m0);
    REGISTER_AUTOCORR_DESC("ATSm1", "Mass autocorr lag 1", desc_ats_m1);
    REGISTER_AUTOCORR_DESC("ATSm2", "Mass autocorr lag 2", desc_ats_m2);
    REGISTER_AUTOCORR_DESC("ATSm3", "Mass autocorr lag 3", desc_ats_m3);
    REGISTER_AUTOCORR_DESC("ATSm4", "Mass autocorr lag 4", desc_ats_m4);
    REGISTER_AUTOCORR_DESC("ATSm5", "Mass autocorr lag 5", desc_ats_m5);
    REGISTER_AUTOCORR_DESC("ATSm6", "Mass autocorr lag 6", desc_ats_m6);
    REGISTER_AUTOCORR_DESC("ATSm7", "Mass autocorr lag 7", desc_ats_m7);
    REGISTER_AUTOCORR_DESC("ATSm8", "Mass autocorr lag 8", desc_ats_m8);

    /* ATSv: Volume-weighted autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSv0", "Volume autocorr lag 0", desc_ats_v0);
    REGISTER_AUTOCORR_DESC("ATSv1", "Volume autocorr lag 1", desc_ats_v1);
    REGISTER_AUTOCORR_DESC("ATSv2", "Volume autocorr lag 2", desc_ats_v2);
    REGISTER_AUTOCORR_DESC("ATSv3", "Volume autocorr lag 3", desc_ats_v3);
    REGISTER_AUTOCORR_DESC("ATSv4", "Volume autocorr lag 4", desc_ats_v4);
    REGISTER_AUTOCORR_DESC("ATSv5", "Volume autocorr lag 5", desc_ats_v5);
    REGISTER_AUTOCORR_DESC("ATSv6", "Volume autocorr lag 6", desc_ats_v6);
    REGISTER_AUTOCORR_DESC("ATSv7", "Volume autocorr lag 7", desc_ats_v7);
    REGISTER_AUTOCORR_DESC("ATSv8", "Volume autocorr lag 8", desc_ats_v8);

    /* ATSe: Electronegativity-weighted autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSe0", "Electronegativity autocorr lag 0", desc_ats_e0);
    REGISTER_AUTOCORR_DESC("ATSe1", "Electronegativity autocorr lag 1", desc_ats_e1);
    REGISTER_AUTOCORR_DESC("ATSe2", "Electronegativity autocorr lag 2", desc_ats_e2);
    REGISTER_AUTOCORR_DESC("ATSe3", "Electronegativity autocorr lag 3", desc_ats_e3);
    REGISTER_AUTOCORR_DESC("ATSe4", "Electronegativity autocorr lag 4", desc_ats_e4);
    REGISTER_AUTOCORR_DESC("ATSe5", "Electronegativity autocorr lag 5", desc_ats_e5);
    REGISTER_AUTOCORR_DESC("ATSe6", "Electronegativity autocorr lag 6", desc_ats_e6);
    REGISTER_AUTOCORR_DESC("ATSe7", "Electronegativity autocorr lag 7", desc_ats_e7);
    REGISTER_AUTOCORR_DESC("ATSe8", "Electronegativity autocorr lag 8", desc_ats_e8);

    /* ATSp: Polarizability-weighted autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSp0", "Polarizability autocorr lag 0", desc_ats_p0);
    REGISTER_AUTOCORR_DESC("ATSp1", "Polarizability autocorr lag 1", desc_ats_p1);
    REGISTER_AUTOCORR_DESC("ATSp2", "Polarizability autocorr lag 2", desc_ats_p2);
    REGISTER_AUTOCORR_DESC("ATSp3", "Polarizability autocorr lag 3", desc_ats_p3);
    REGISTER_AUTOCORR_DESC("ATSp4", "Polarizability autocorr lag 4", desc_ats_p4);
    REGISTER_AUTOCORR_DESC("ATSp5", "Polarizability autocorr lag 5", desc_ats_p5);
    REGISTER_AUTOCORR_DESC("ATSp6", "Polarizability autocorr lag 6", desc_ats_p6);
    REGISTER_AUTOCORR_DESC("ATSp7", "Polarizability autocorr lag 7", desc_ats_p7);
    REGISTER_AUTOCORR_DESC("ATSp8", "Polarizability autocorr lag 8", desc_ats_p8);

    /* ATSi: Ionization potential-weighted autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSi0", "Ionization potential autocorr lag 0", desc_ats_i0);
    REGISTER_AUTOCORR_DESC("ATSi1", "Ionization potential autocorr lag 1", desc_ats_i1);
    REGISTER_AUTOCORR_DESC("ATSi2", "Ionization potential autocorr lag 2", desc_ats_i2);
    REGISTER_AUTOCORR_DESC("ATSi3", "Ionization potential autocorr lag 3", desc_ats_i3);
    REGISTER_AUTOCORR_DESC("ATSi4", "Ionization potential autocorr lag 4", desc_ats_i4);
    REGISTER_AUTOCORR_DESC("ATSi5", "Ionization potential autocorr lag 5", desc_ats_i5);
    REGISTER_AUTOCORR_DESC("ATSi6", "Ionization potential autocorr lag 6", desc_ats_i6);
    REGISTER_AUTOCORR_DESC("ATSi7", "Ionization potential autocorr lag 7", desc_ats_i7);
    REGISTER_AUTOCORR_DESC("ATSi8", "Ionization potential autocorr lag 8", desc_ats_i8);

    /* ATSc: Charge-weighted autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSc0", "Charge autocorr lag 0", desc_ats_c0);
    REGISTER_AUTOCORR_DESC("ATSc1", "Charge autocorr lag 1", desc_ats_c1);
    REGISTER_AUTOCORR_DESC("ATSc2", "Charge autocorr lag 2", desc_ats_c2);
    REGISTER_AUTOCORR_DESC("ATSc3", "Charge autocorr lag 3", desc_ats_c3);
    REGISTER_AUTOCORR_DESC("ATSc4", "Charge autocorr lag 4", desc_ats_c4);
    REGISTER_AUTOCORR_DESC("ATSc5", "Charge autocorr lag 5", desc_ats_c5);
    REGISTER_AUTOCORR_DESC("ATSc6", "Charge autocorr lag 6", desc_ats_c6);
    REGISTER_AUTOCORR_DESC("ATSc7", "Charge autocorr lag 7", desc_ats_c7);
    REGISTER_AUTOCORR_DESC("ATSc8", "Charge autocorr lag 8", desc_ats_c8);

    /* ========== AATS: Average Autocorrelations ========== */

    /* AATSm: Mass-weighted average autocorrelations */
    REGISTER_AUTOCORR_DESC("AATSm1", "Avg mass autocorr lag 1", desc_aats_m1);
    REGISTER_AUTOCORR_DESC("AATSm2", "Avg mass autocorr lag 2", desc_aats_m2);
    REGISTER_AUTOCORR_DESC("AATSm3", "Avg mass autocorr lag 3", desc_aats_m3);
    REGISTER_AUTOCORR_DESC("AATSm4", "Avg mass autocorr lag 4", desc_aats_m4);
    REGISTER_AUTOCORR_DESC("AATSm5", "Avg mass autocorr lag 5", desc_aats_m5);
    REGISTER_AUTOCORR_DESC("AATSm6", "Avg mass autocorr lag 6", desc_aats_m6);
    REGISTER_AUTOCORR_DESC("AATSm7", "Avg mass autocorr lag 7", desc_aats_m7);
    REGISTER_AUTOCORR_DESC("AATSm8", "Avg mass autocorr lag 8", desc_aats_m8);

    /* AATSv: Volume-weighted average autocorrelations */
    REGISTER_AUTOCORR_DESC("AATSv1", "Avg volume autocorr lag 1", desc_aats_v1);
    REGISTER_AUTOCORR_DESC("AATSv2", "Avg volume autocorr lag 2", desc_aats_v2);
    REGISTER_AUTOCORR_DESC("AATSv3", "Avg volume autocorr lag 3", desc_aats_v3);
    REGISTER_AUTOCORR_DESC("AATSv4", "Avg volume autocorr lag 4", desc_aats_v4);
    REGISTER_AUTOCORR_DESC("AATSv5", "Avg volume autocorr lag 5", desc_aats_v5);
    REGISTER_AUTOCORR_DESC("AATSv6", "Avg volume autocorr lag 6", desc_aats_v6);
    REGISTER_AUTOCORR_DESC("AATSv7", "Avg volume autocorr lag 7", desc_aats_v7);
    REGISTER_AUTOCORR_DESC("AATSv8", "Avg volume autocorr lag 8", desc_aats_v8);

    /* AATSe: Electronegativity-weighted average autocorrelations */
    REGISTER_AUTOCORR_DESC("AATSe1", "Avg EN autocorr lag 1", desc_aats_e1);
    REGISTER_AUTOCORR_DESC("AATSe2", "Avg EN autocorr lag 2", desc_aats_e2);
    REGISTER_AUTOCORR_DESC("AATSe3", "Avg EN autocorr lag 3", desc_aats_e3);
    REGISTER_AUTOCORR_DESC("AATSe4", "Avg EN autocorr lag 4", desc_aats_e4);
    REGISTER_AUTOCORR_DESC("AATSe5", "Avg EN autocorr lag 5", desc_aats_e5);
    REGISTER_AUTOCORR_DESC("AATSe6", "Avg EN autocorr lag 6", desc_aats_e6);
    REGISTER_AUTOCORR_DESC("AATSe7", "Avg EN autocorr lag 7", desc_aats_e7);
    REGISTER_AUTOCORR_DESC("AATSe8", "Avg EN autocorr lag 8", desc_aats_e8);

    /* AATSp: Polarizability-weighted average autocorrelations */
    REGISTER_AUTOCORR_DESC("AATSp1", "Avg polariz autocorr lag 1", desc_aats_p1);
    REGISTER_AUTOCORR_DESC("AATSp2", "Avg polariz autocorr lag 2", desc_aats_p2);
    REGISTER_AUTOCORR_DESC("AATSp3", "Avg polariz autocorr lag 3", desc_aats_p3);
    REGISTER_AUTOCORR_DESC("AATSp4", "Avg polariz autocorr lag 4", desc_aats_p4);
    REGISTER_AUTOCORR_DESC("AATSp5", "Avg polariz autocorr lag 5", desc_aats_p5);
    REGISTER_AUTOCORR_DESC("AATSp6", "Avg polariz autocorr lag 6", desc_aats_p6);
    REGISTER_AUTOCORR_DESC("AATSp7", "Avg polariz autocorr lag 7", desc_aats_p7);
    REGISTER_AUTOCORR_DESC("AATSp8", "Avg polariz autocorr lag 8", desc_aats_p8);

    /* AATSi: Ionization potential-weighted average autocorrelations */
    REGISTER_AUTOCORR_DESC("AATSi1", "Avg IP autocorr lag 1", desc_aats_i1);
    REGISTER_AUTOCORR_DESC("AATSi2", "Avg IP autocorr lag 2", desc_aats_i2);
    REGISTER_AUTOCORR_DESC("AATSi3", "Avg IP autocorr lag 3", desc_aats_i3);
    REGISTER_AUTOCORR_DESC("AATSi4", "Avg IP autocorr lag 4", desc_aats_i4);
    REGISTER_AUTOCORR_DESC("AATSi5", "Avg IP autocorr lag 5", desc_aats_i5);
    REGISTER_AUTOCORR_DESC("AATSi6", "Avg IP autocorr lag 6", desc_aats_i6);
    REGISTER_AUTOCORR_DESC("AATSi7", "Avg IP autocorr lag 7", desc_aats_i7);
    REGISTER_AUTOCORR_DESC("AATSi8", "Avg IP autocorr lag 8", desc_aats_i8);

    /* AATSc: Charge-weighted average autocorrelations */
    REGISTER_AUTOCORR_DESC("AATSc1", "Avg charge autocorr lag 1", desc_aats_c1);
    REGISTER_AUTOCORR_DESC("AATSc2", "Avg charge autocorr lag 2", desc_aats_c2);
    REGISTER_AUTOCORR_DESC("AATSc3", "Avg charge autocorr lag 3", desc_aats_c3);
    REGISTER_AUTOCORR_DESC("AATSc4", "Avg charge autocorr lag 4", desc_aats_c4);
    REGISTER_AUTOCORR_DESC("AATSc5", "Avg charge autocorr lag 5", desc_aats_c5);
    REGISTER_AUTOCORR_DESC("AATSc6", "Avg charge autocorr lag 6", desc_aats_c6);
    REGISTER_AUTOCORR_DESC("AATSc7", "Avg charge autocorr lag 7", desc_aats_c7);
    REGISTER_AUTOCORR_DESC("AATSc8", "Avg charge autocorr lag 8", desc_aats_c8);

    /* ========== ATSC: Centered Autocorrelations ========== */

    /* ATSCm: Mass-weighted centered autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSCm1", "Centered mass autocorr lag 1", desc_atsc_m1);
    REGISTER_AUTOCORR_DESC("ATSCm2", "Centered mass autocorr lag 2", desc_atsc_m2);
    REGISTER_AUTOCORR_DESC("ATSCm3", "Centered mass autocorr lag 3", desc_atsc_m3);
    REGISTER_AUTOCORR_DESC("ATSCm4", "Centered mass autocorr lag 4", desc_atsc_m4);
    REGISTER_AUTOCORR_DESC("ATSCm5", "Centered mass autocorr lag 5", desc_atsc_m5);
    REGISTER_AUTOCORR_DESC("ATSCm6", "Centered mass autocorr lag 6", desc_atsc_m6);
    REGISTER_AUTOCORR_DESC("ATSCm7", "Centered mass autocorr lag 7", desc_atsc_m7);
    REGISTER_AUTOCORR_DESC("ATSCm8", "Centered mass autocorr lag 8", desc_atsc_m8);

    /* ATSCv: Volume-weighted centered autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSCv1", "Centered volume autocorr lag 1", desc_atsc_v1);
    REGISTER_AUTOCORR_DESC("ATSCv2", "Centered volume autocorr lag 2", desc_atsc_v2);
    REGISTER_AUTOCORR_DESC("ATSCv3", "Centered volume autocorr lag 3", desc_atsc_v3);
    REGISTER_AUTOCORR_DESC("ATSCv4", "Centered volume autocorr lag 4", desc_atsc_v4);
    REGISTER_AUTOCORR_DESC("ATSCv5", "Centered volume autocorr lag 5", desc_atsc_v5);
    REGISTER_AUTOCORR_DESC("ATSCv6", "Centered volume autocorr lag 6", desc_atsc_v6);
    REGISTER_AUTOCORR_DESC("ATSCv7", "Centered volume autocorr lag 7", desc_atsc_v7);
    REGISTER_AUTOCORR_DESC("ATSCv8", "Centered volume autocorr lag 8", desc_atsc_v8);

    /* ATSCe: Electronegativity-weighted centered autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSCe1", "Centered EN autocorr lag 1", desc_atsc_e1);
    REGISTER_AUTOCORR_DESC("ATSCe2", "Centered EN autocorr lag 2", desc_atsc_e2);
    REGISTER_AUTOCORR_DESC("ATSCe3", "Centered EN autocorr lag 3", desc_atsc_e3);
    REGISTER_AUTOCORR_DESC("ATSCe4", "Centered EN autocorr lag 4", desc_atsc_e4);
    REGISTER_AUTOCORR_DESC("ATSCe5", "Centered EN autocorr lag 5", desc_atsc_e5);
    REGISTER_AUTOCORR_DESC("ATSCe6", "Centered EN autocorr lag 6", desc_atsc_e6);
    REGISTER_AUTOCORR_DESC("ATSCe7", "Centered EN autocorr lag 7", desc_atsc_e7);
    REGISTER_AUTOCORR_DESC("ATSCe8", "Centered EN autocorr lag 8", desc_atsc_e8);

    /* ATSCp: Polarizability-weighted centered autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSCp1", "Centered polariz autocorr lag 1", desc_atsc_p1);
    REGISTER_AUTOCORR_DESC("ATSCp2", "Centered polariz autocorr lag 2", desc_atsc_p2);
    REGISTER_AUTOCORR_DESC("ATSCp3", "Centered polariz autocorr lag 3", desc_atsc_p3);
    REGISTER_AUTOCORR_DESC("ATSCp4", "Centered polariz autocorr lag 4", desc_atsc_p4);
    REGISTER_AUTOCORR_DESC("ATSCp5", "Centered polariz autocorr lag 5", desc_atsc_p5);
    REGISTER_AUTOCORR_DESC("ATSCp6", "Centered polariz autocorr lag 6", desc_atsc_p6);
    REGISTER_AUTOCORR_DESC("ATSCp7", "Centered polariz autocorr lag 7", desc_atsc_p7);
    REGISTER_AUTOCORR_DESC("ATSCp8", "Centered polariz autocorr lag 8", desc_atsc_p8);

    /* ATSCi: Ionization potential-weighted centered autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSCi1", "Centered IP autocorr lag 1", desc_atsc_i1);
    REGISTER_AUTOCORR_DESC("ATSCi2", "Centered IP autocorr lag 2", desc_atsc_i2);
    REGISTER_AUTOCORR_DESC("ATSCi3", "Centered IP autocorr lag 3", desc_atsc_i3);
    REGISTER_AUTOCORR_DESC("ATSCi4", "Centered IP autocorr lag 4", desc_atsc_i4);
    REGISTER_AUTOCORR_DESC("ATSCi5", "Centered IP autocorr lag 5", desc_atsc_i5);
    REGISTER_AUTOCORR_DESC("ATSCi6", "Centered IP autocorr lag 6", desc_atsc_i6);
    REGISTER_AUTOCORR_DESC("ATSCi7", "Centered IP autocorr lag 7", desc_atsc_i7);
    REGISTER_AUTOCORR_DESC("ATSCi8", "Centered IP autocorr lag 8", desc_atsc_i8);

    /* ATSCc: Charge-weighted centered autocorrelations */
    REGISTER_AUTOCORR_DESC("ATSCc1", "Centered charge autocorr lag 1", desc_atsc_c1);
    REGISTER_AUTOCORR_DESC("ATSCc2", "Centered charge autocorr lag 2", desc_atsc_c2);
    REGISTER_AUTOCORR_DESC("ATSCc3", "Centered charge autocorr lag 3", desc_atsc_c3);
    REGISTER_AUTOCORR_DESC("ATSCc4", "Centered charge autocorr lag 4", desc_atsc_c4);
    REGISTER_AUTOCORR_DESC("ATSCc5", "Centered charge autocorr lag 5", desc_atsc_c5);
    REGISTER_AUTOCORR_DESC("ATSCc6", "Centered charge autocorr lag 6", desc_atsc_c6);
    REGISTER_AUTOCORR_DESC("ATSCc7", "Centered charge autocorr lag 7", desc_atsc_c7);
    REGISTER_AUTOCORR_DESC("ATSCc8", "Centered charge autocorr lag 8", desc_atsc_c8);

    /* ========== MATS: Moran Autocorrelations ========== */

    /* MATSm: Mass-weighted Moran autocorrelations */
    REGISTER_AUTOCORR_DESC("MATSm1", "Moran mass autocorr lag 1", desc_mats_m1);
    REGISTER_AUTOCORR_DESC("MATSm2", "Moran mass autocorr lag 2", desc_mats_m2);
    REGISTER_AUTOCORR_DESC("MATSm3", "Moran mass autocorr lag 3", desc_mats_m3);
    REGISTER_AUTOCORR_DESC("MATSm4", "Moran mass autocorr lag 4", desc_mats_m4);
    REGISTER_AUTOCORR_DESC("MATSm5", "Moran mass autocorr lag 5", desc_mats_m5);
    REGISTER_AUTOCORR_DESC("MATSm6", "Moran mass autocorr lag 6", desc_mats_m6);
    REGISTER_AUTOCORR_DESC("MATSm7", "Moran mass autocorr lag 7", desc_mats_m7);
    REGISTER_AUTOCORR_DESC("MATSm8", "Moran mass autocorr lag 8", desc_mats_m8);

    /* MATSv: Volume-weighted Moran autocorrelations */
    REGISTER_AUTOCORR_DESC("MATSv1", "Moran volume autocorr lag 1", desc_mats_v1);
    REGISTER_AUTOCORR_DESC("MATSv2", "Moran volume autocorr lag 2", desc_mats_v2);
    REGISTER_AUTOCORR_DESC("MATSv3", "Moran volume autocorr lag 3", desc_mats_v3);
    REGISTER_AUTOCORR_DESC("MATSv4", "Moran volume autocorr lag 4", desc_mats_v4);
    REGISTER_AUTOCORR_DESC("MATSv5", "Moran volume autocorr lag 5", desc_mats_v5);
    REGISTER_AUTOCORR_DESC("MATSv6", "Moran volume autocorr lag 6", desc_mats_v6);
    REGISTER_AUTOCORR_DESC("MATSv7", "Moran volume autocorr lag 7", desc_mats_v7);
    REGISTER_AUTOCORR_DESC("MATSv8", "Moran volume autocorr lag 8", desc_mats_v8);

    /* MATSe: Electronegativity-weighted Moran autocorrelations */
    REGISTER_AUTOCORR_DESC("MATSe1", "Moran EN autocorr lag 1", desc_mats_e1);
    REGISTER_AUTOCORR_DESC("MATSe2", "Moran EN autocorr lag 2", desc_mats_e2);
    REGISTER_AUTOCORR_DESC("MATSe3", "Moran EN autocorr lag 3", desc_mats_e3);
    REGISTER_AUTOCORR_DESC("MATSe4", "Moran EN autocorr lag 4", desc_mats_e4);
    REGISTER_AUTOCORR_DESC("MATSe5", "Moran EN autocorr lag 5", desc_mats_e5);
    REGISTER_AUTOCORR_DESC("MATSe6", "Moran EN autocorr lag 6", desc_mats_e6);
    REGISTER_AUTOCORR_DESC("MATSe7", "Moran EN autocorr lag 7", desc_mats_e7);
    REGISTER_AUTOCORR_DESC("MATSe8", "Moran EN autocorr lag 8", desc_mats_e8);

    /* MATSp: Polarizability-weighted Moran autocorrelations */
    REGISTER_AUTOCORR_DESC("MATSp1", "Moran polariz autocorr lag 1", desc_mats_p1);
    REGISTER_AUTOCORR_DESC("MATSp2", "Moran polariz autocorr lag 2", desc_mats_p2);
    REGISTER_AUTOCORR_DESC("MATSp3", "Moran polariz autocorr lag 3", desc_mats_p3);
    REGISTER_AUTOCORR_DESC("MATSp4", "Moran polariz autocorr lag 4", desc_mats_p4);
    REGISTER_AUTOCORR_DESC("MATSp5", "Moran polariz autocorr lag 5", desc_mats_p5);
    REGISTER_AUTOCORR_DESC("MATSp6", "Moran polariz autocorr lag 6", desc_mats_p6);
    REGISTER_AUTOCORR_DESC("MATSp7", "Moran polariz autocorr lag 7", desc_mats_p7);
    REGISTER_AUTOCORR_DESC("MATSp8", "Moran polariz autocorr lag 8", desc_mats_p8);

    /* MATSi: Ionization potential-weighted Moran autocorrelations */
    REGISTER_AUTOCORR_DESC("MATSi1", "Moran IP autocorr lag 1", desc_mats_i1);
    REGISTER_AUTOCORR_DESC("MATSi2", "Moran IP autocorr lag 2", desc_mats_i2);
    REGISTER_AUTOCORR_DESC("MATSi3", "Moran IP autocorr lag 3", desc_mats_i3);
    REGISTER_AUTOCORR_DESC("MATSi4", "Moran IP autocorr lag 4", desc_mats_i4);
    REGISTER_AUTOCORR_DESC("MATSi5", "Moran IP autocorr lag 5", desc_mats_i5);
    REGISTER_AUTOCORR_DESC("MATSi6", "Moran IP autocorr lag 6", desc_mats_i6);
    REGISTER_AUTOCORR_DESC("MATSi7", "Moran IP autocorr lag 7", desc_mats_i7);
    REGISTER_AUTOCORR_DESC("MATSi8", "Moran IP autocorr lag 8", desc_mats_i8);

    /* MATSc: Charge-weighted Moran autocorrelations */
    REGISTER_AUTOCORR_DESC("MATSc1", "Moran charge autocorr lag 1", desc_mats_c1);
    REGISTER_AUTOCORR_DESC("MATSc2", "Moran charge autocorr lag 2", desc_mats_c2);
    REGISTER_AUTOCORR_DESC("MATSc3", "Moran charge autocorr lag 3", desc_mats_c3);
    REGISTER_AUTOCORR_DESC("MATSc4", "Moran charge autocorr lag 4", desc_mats_c4);
    REGISTER_AUTOCORR_DESC("MATSc5", "Moran charge autocorr lag 5", desc_mats_c5);
    REGISTER_AUTOCORR_DESC("MATSc6", "Moran charge autocorr lag 6", desc_mats_c6);
    REGISTER_AUTOCORR_DESC("MATSc7", "Moran charge autocorr lag 7", desc_mats_c7);
    REGISTER_AUTOCORR_DESC("MATSc8", "Moran charge autocorr lag 8", desc_mats_c8);

    /* ========== GATS: Geary Autocorrelations ========== */

    /* GATSm: Mass-weighted Geary autocorrelations */
    REGISTER_AUTOCORR_DESC("GATSm1", "Geary mass autocorr lag 1", desc_gats_m1);
    REGISTER_AUTOCORR_DESC("GATSm2", "Geary mass autocorr lag 2", desc_gats_m2);
    REGISTER_AUTOCORR_DESC("GATSm3", "Geary mass autocorr lag 3", desc_gats_m3);
    REGISTER_AUTOCORR_DESC("GATSm4", "Geary mass autocorr lag 4", desc_gats_m4);
    REGISTER_AUTOCORR_DESC("GATSm5", "Geary mass autocorr lag 5", desc_gats_m5);
    REGISTER_AUTOCORR_DESC("GATSm6", "Geary mass autocorr lag 6", desc_gats_m6);
    REGISTER_AUTOCORR_DESC("GATSm7", "Geary mass autocorr lag 7", desc_gats_m7);
    REGISTER_AUTOCORR_DESC("GATSm8", "Geary mass autocorr lag 8", desc_gats_m8);

    /* GATSv: Volume-weighted Geary autocorrelations */
    REGISTER_AUTOCORR_DESC("GATSv1", "Geary volume autocorr lag 1", desc_gats_v1);
    REGISTER_AUTOCORR_DESC("GATSv2", "Geary volume autocorr lag 2", desc_gats_v2);
    REGISTER_AUTOCORR_DESC("GATSv3", "Geary volume autocorr lag 3", desc_gats_v3);
    REGISTER_AUTOCORR_DESC("GATSv4", "Geary volume autocorr lag 4", desc_gats_v4);
    REGISTER_AUTOCORR_DESC("GATSv5", "Geary volume autocorr lag 5", desc_gats_v5);
    REGISTER_AUTOCORR_DESC("GATSv6", "Geary volume autocorr lag 6", desc_gats_v6);
    REGISTER_AUTOCORR_DESC("GATSv7", "Geary volume autocorr lag 7", desc_gats_v7);
    REGISTER_AUTOCORR_DESC("GATSv8", "Geary volume autocorr lag 8", desc_gats_v8);

    /* GATSe: Electronegativity-weighted Geary autocorrelations */
    REGISTER_AUTOCORR_DESC("GATSe1", "Geary EN autocorr lag 1", desc_gats_e1);
    REGISTER_AUTOCORR_DESC("GATSe2", "Geary EN autocorr lag 2", desc_gats_e2);
    REGISTER_AUTOCORR_DESC("GATSe3", "Geary EN autocorr lag 3", desc_gats_e3);
    REGISTER_AUTOCORR_DESC("GATSe4", "Geary EN autocorr lag 4", desc_gats_e4);
    REGISTER_AUTOCORR_DESC("GATSe5", "Geary EN autocorr lag 5", desc_gats_e5);
    REGISTER_AUTOCORR_DESC("GATSe6", "Geary EN autocorr lag 6", desc_gats_e6);
    REGISTER_AUTOCORR_DESC("GATSe7", "Geary EN autocorr lag 7", desc_gats_e7);
    REGISTER_AUTOCORR_DESC("GATSe8", "Geary EN autocorr lag 8", desc_gats_e8);

    /* GATSp: Polarizability-weighted Geary autocorrelations */
    REGISTER_AUTOCORR_DESC("GATSp1", "Geary polariz autocorr lag 1", desc_gats_p1);
    REGISTER_AUTOCORR_DESC("GATSp2", "Geary polariz autocorr lag 2", desc_gats_p2);
    REGISTER_AUTOCORR_DESC("GATSp3", "Geary polariz autocorr lag 3", desc_gats_p3);
    REGISTER_AUTOCORR_DESC("GATSp4", "Geary polariz autocorr lag 4", desc_gats_p4);
    REGISTER_AUTOCORR_DESC("GATSp5", "Geary polariz autocorr lag 5", desc_gats_p5);
    REGISTER_AUTOCORR_DESC("GATSp6", "Geary polariz autocorr lag 6", desc_gats_p6);
    REGISTER_AUTOCORR_DESC("GATSp7", "Geary polariz autocorr lag 7", desc_gats_p7);
    REGISTER_AUTOCORR_DESC("GATSp8", "Geary polariz autocorr lag 8", desc_gats_p8);

    /* GATSi: Ionization potential-weighted Geary autocorrelations */
    REGISTER_AUTOCORR_DESC("GATSi1", "Geary IP autocorr lag 1", desc_gats_i1);
    REGISTER_AUTOCORR_DESC("GATSi2", "Geary IP autocorr lag 2", desc_gats_i2);
    REGISTER_AUTOCORR_DESC("GATSi3", "Geary IP autocorr lag 3", desc_gats_i3);
    REGISTER_AUTOCORR_DESC("GATSi4", "Geary IP autocorr lag 4", desc_gats_i4);
    REGISTER_AUTOCORR_DESC("GATSi5", "Geary IP autocorr lag 5", desc_gats_i5);
    REGISTER_AUTOCORR_DESC("GATSi6", "Geary IP autocorr lag 6", desc_gats_i6);
    REGISTER_AUTOCORR_DESC("GATSi7", "Geary IP autocorr lag 7", desc_gats_i7);
    REGISTER_AUTOCORR_DESC("GATSi8", "Geary IP autocorr lag 8", desc_gats_i8);

    /* GATSc: Charge-weighted Geary autocorrelations */
    REGISTER_AUTOCORR_DESC("GATSc1", "Geary charge autocorr lag 1", desc_gats_c1);
    REGISTER_AUTOCORR_DESC("GATSc2", "Geary charge autocorr lag 2", desc_gats_c2);
    REGISTER_AUTOCORR_DESC("GATSc3", "Geary charge autocorr lag 3", desc_gats_c3);
    REGISTER_AUTOCORR_DESC("GATSc4", "Geary charge autocorr lag 4", desc_gats_c4);
    REGISTER_AUTOCORR_DESC("GATSc5", "Geary charge autocorr lag 5", desc_gats_c5);
    REGISTER_AUTOCORR_DESC("GATSc6", "Geary charge autocorr lag 6", desc_gats_c6);
    REGISTER_AUTOCORR_DESC("GATSc7", "Geary charge autocorr lag 7", desc_gats_c7);
    REGISTER_AUTOCORR_DESC("GATSc8", "Geary charge autocorr lag 8", desc_gats_c8);
}
