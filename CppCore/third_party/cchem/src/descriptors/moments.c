/**
 * @file moments.c
 * @brief Property Moment Descriptors - Statistical moments of atomic properties
 *
 * Higher-order statistical moments for 7 atomic properties:
 * - Mass (atomic weight)
 * - EN (electronegativity)
 * - Pol (polarizability)
 * - IP (ionization potential)
 * - EA (electron affinity)
 * - VdW (van der Waals volume)
 * - Val (valence electrons)
 *
 * For each property, compute:
 * - Skewness (3rd standardized moment)
 * - Kurtosis (4th standardized moment - 3, excess kurtosis)
 * - Median (middle value)
 * - IQR (interquartile range, Q3 - Q1)
 * - Entropy (Shannon entropy of binned distribution)
 * - Gini (Gini coefficient of inequality)
 *
 * Total: 7 properties × 6 statistics = 42 descriptors
 */

#include "cchem/compat.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "cache.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define MOMENTS_HAVE_NEON 1
#else
#define MOMENTS_HAVE_NEON 0
#endif

/* Number of statistics per property */
#define NUM_STATS 6

/* Number of properties */
#define NUM_PROPERTIES 7

/* Total moments descriptors */
#define NUM_MOMENTS_DESCRIPTORS (NUM_PROPERTIES * NUM_STATS)

/* Maximum atoms for stack allocation */
#define MAX_ATOMS_STACK 256

/* Number of bins for entropy calculation */
#define NUM_ENTROPY_BINS 10

#include "properties.h"

/* Comparison function for qsort */
static int compare_doubles(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

/* ============================================================================
 * Statistical Functions
 * ============================================================================ */

/* Fast sort: insertion sort for <= 48 elements avoids qsort callback overhead. */
static void sort_doubles(double* arr, int n) {
    if (n <= 48) {
        for (int i = 1; i < n; i++) {
            double x = arr[i];
            int j = i - 1;
            while (j >= 0 && arr[j] > x) { arr[j + 1] = arr[j]; j--; }
            arr[j + 1] = x;
        }
    } else {
        qsort(arr, (size_t)n, sizeof(double), compare_doubles);
    }
}

/* Fused single-pass NEON variance + 3rd + 4th central moments (eliminates 2
 * extra passes and 2*n divisions per property). */
static void compute_central_moments(const double* restrict vals, int n, double mean,
                                    double* out_std, double* out_skew, double* out_kurt) {
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    int i = 0;
#if MOMENTS_HAVE_NEON
    float64x2_t vmu = vdupq_n_f64(mean);
    float64x2_t s2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0);
    float64x2_t s4 = vdupq_n_f64(0.0);
    for (; i + 1 < n; i += 2) {
        float64x2_t d  = vsubq_f64(vld1q_f64(vals + i), vmu);
        float64x2_t d2 = vmulq_f64(d, d);
        s2 = vaddq_f64(s2, d2);
        s3 = vfmaq_f64(s3, d2, d);
        s4 = vfmaq_f64(s4, d2, d2);
    }
    m2 = vaddvq_f64(s2);
    m3 = vaddvq_f64(s3);
    m4 = vaddvq_f64(s4);
#endif
    for (; i < n; i++) {
        double d = vals[i] - mean;
        double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    double var = m2 / (double)n;
    double std = sqrt(var);
    *out_std = std;
    if (std < 1e-10) {
        *out_skew = 0.0;
        *out_kurt = 0.0;
    } else {
        double inv_std = 1.0 / std;
        double inv_var = inv_std * inv_std;
        *out_skew = (n >= 3) ? (m3 / (double)n) * (inv_var * inv_std) : 0.0;
        *out_kurt = (n >= 2) ? (m4 / (double)n) * (inv_var * inv_var) - 3.0 : 0.0;
    }
}

/* Compute median from sorted array */
static double compute_median(const double* sorted, int n) {
    if (n == 0) return 0.0;
    if (n % 2 == 0) {
        return (sorted[n/2 - 1] + sorted[n/2]) / 2.0;
    } else {
        return sorted[n/2];
    }
}

/* Compute quartile (0.25 for Q1, 0.75 for Q3) from sorted array */
static double compute_quartile(const double* sorted, int n, double q) {
    if (n == 0) return 0.0;
    if (n == 1) return sorted[0];

    double idx = q * (n - 1);
    int lo = (int)floor(idx);
    int hi = (int)ceil(idx);

    if (lo == hi || hi >= n) return sorted[lo];

    double frac = idx - lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

/* Compute IQR (interquartile range) */
static double compute_iqr(const double* sorted, int n) {
    return compute_quartile(sorted, n, 0.75) - compute_quartile(sorted, n, 0.25);
}

/* Compute Shannon entropy using binned distribution */
static double compute_entropy(const double* values, int n, double min_val, double max_val) {
    if (n == 0 || max_val - min_val < 1e-10) return 0.0;

    int bins[NUM_ENTROPY_BINS] = {0};
    double bin_width = (max_val - min_val) / NUM_ENTROPY_BINS;

    for (int i = 0; i < n; i++) {
        /* Interior bins are closed on the left. Dividing first can
         * put an exact boundary just below its integer bin number. */
        double position = (values[i] - min_val) / bin_width;
        double boundary = round(position);
        int bin = (int)(fabs(position - boundary) < 1e-12 ? boundary : position);
        if (bin >= NUM_ENTROPY_BINS) bin = NUM_ENTROPY_BINS - 1;
        if (bin < 0) bin = 0;
        bins[bin]++;
    }

    double entropy = 0.0;
    for (int i = 0; i < NUM_ENTROPY_BINS; i++) {
        if (bins[i] > 0) {
            double p = (double)bins[i] / n;
            entropy -= p * log(p);
        }
    }

    /* Normalize to [0, 1] */
    double max_entropy = log((double)NUM_ENTROPY_BINS);
    return max_entropy > 0 ? entropy / max_entropy : 0.0;
}

/* Compute Gini coefficient (NEON-vectorized linear rank weighting) */
static double compute_gini(const double* sorted, int n) {
    if (n <= 1) return 0.0;

    double shift = fmin(0.0, sorted[0]);
    double sum = 0.0;
    double total = 0.0;
    int i = 0;
#if MOMENTS_HAVE_NEON
    float64x2_t vshift = vdupq_n_f64(shift);
    float64x2_t vw = vsetq_lane_f64(3.0 - (double)n, vdupq_n_f64(1.0 - (double)n), 1);
    float64x2_t vstep = vdupq_n_f64(4.0);
    float64x2_t vsum = vdupq_n_f64(0.0);
    float64x2_t vtot = vdupq_n_f64(0.0);
    for (; i + 1 < n; i += 2) {
        float64x2_t v = vsubq_f64(vld1q_f64(sorted + i), vshift);
        vsum = vfmaq_f64(vsum, vw, v);
        vtot = vaddq_f64(vtot, v);
        vw   = vaddq_f64(vw, vstep);
    }
    sum = vaddvq_f64(vsum);
    total = vaddvq_f64(vtot);
#endif
    for (; i < n; i++) {
        double v = sorted[i] - shift;
        sum += (2.0 * (i + 1) - n - 1) * v;
        total += v;
    }

    if (total < 1e-10) return 0.0;
    return sum / (n * total);
}

/* ============================================================================
 * Main Computation
 * ============================================================================ */

int descriptors_compute_moments_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;

    for (int i = 0; i < NUM_MOMENTS_DESCRIPTORS; i++) {
        values[i].d = 0.0;
    }

    /* Count heavy atoms */
    int n_heavy = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element != ELEM_H) n_heavy++;
    }

    if (n_heavy == 0) return NUM_MOMENTS_DESCRIPTORS;

    size_t n = (size_t)n_heavy;
    double stack_buf[(NUM_PROPERTIES + 1) * MAX_ATOMS_STACK];
    double* buf = (n_heavy <= MAX_ATOMS_STACK)
        ? stack_buf
        : (double*)malloc((size_t)(NUM_PROPERTIES + 1) * n * sizeof(double));
    if (!buf) return -1;

    double* sorted = buf + (size_t)NUM_PROPERTIES * n;
    double sums[NUM_PROPERTIES] = {0};
    double mins[NUM_PROPERTIES], maxs[NUM_PROPERTIES];
    for (int p = 0; p < NUM_PROPERTIES; p++) {
        mins[p] = 1e30;
        maxs[p] = -1e30;
    }

    /* Single pass over all heavy atoms collecting all 7 property arrays */
    int idx = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        const elem_props_t* ep = get_elem_props(a->element);
        double pv[NUM_PROPERTIES] = {
            atom_mass(a, false), ep->en, ep->polz, ep->ie, ep->ea, ep->vdw, ep->val
        };
        for (int p = 0; p < NUM_PROPERTIES; p++) {
            double v = pv[p];
            buf[(size_t)p * n + (size_t)idx] = v;
            sums[p] += v;
            if (v < mins[p]) mins[p] = v;
            if (v > maxs[p]) maxs[p] = v;
        }
        idx++;
    }

    int out_idx = 0;
    for (int p = 0; p < NUM_PROPERTIES; p++) {
        const double* pv = buf + (size_t)p * n;
        if (!isfinite(sums[p])) {
            for (int j = 0; j < NUM_STATS; j++) values[out_idx++].d = NAN;
            continue;
        }
        double mean = sums[p] / (double)n;
        double std = 0.0, skew = 0.0, kurt = 0.0;
        compute_central_moments(pv, n_heavy, mean, &std, &skew, &kurt);

        memcpy(sorted, pv, n * sizeof(double));
        sort_doubles(sorted, n_heavy);

        values[out_idx++].d = skew;
        values[out_idx++].d = kurt;
        values[out_idx++].d = compute_median(sorted, n_heavy);
        values[out_idx++].d = compute_iqr(sorted, n_heavy);
        values[out_idx++].d = compute_entropy(pv, n_heavy, mins[p], maxs[p]);
        values[out_idx++].d = compute_gini(sorted, n_heavy);
    }

    if (buf != stack_buf) free(buf);
    return NUM_MOMENTS_DESCRIPTORS;
}

/* ============================================================================
 * Individual Descriptor Functions with Caching
 * ============================================================================ */

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_moments_all, NUM_MOMENTS_DESCRIPTORS)

#define DEFINE_MOMENTS_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

/* Mass moments: idx 0-5 */
DEFINE_MOMENTS_FUNC(mass_skew, 0)
DEFINE_MOMENTS_FUNC(mass_kurt, 1)
DEFINE_MOMENTS_FUNC(mass_median, 2)
DEFINE_MOMENTS_FUNC(mass_iqr, 3)
DEFINE_MOMENTS_FUNC(mass_entropy, 4)
DEFINE_MOMENTS_FUNC(mass_gini, 5)

/* EN moments: idx 6-11 */
DEFINE_MOMENTS_FUNC(en_skew, 6)
DEFINE_MOMENTS_FUNC(en_kurt, 7)
DEFINE_MOMENTS_FUNC(en_median, 8)
DEFINE_MOMENTS_FUNC(en_iqr, 9)
DEFINE_MOMENTS_FUNC(en_entropy, 10)
DEFINE_MOMENTS_FUNC(en_gini, 11)

/* Polarizability moments: idx 12-17 */
DEFINE_MOMENTS_FUNC(pol_skew, 12)
DEFINE_MOMENTS_FUNC(pol_kurt, 13)
DEFINE_MOMENTS_FUNC(pol_median, 14)
DEFINE_MOMENTS_FUNC(pol_iqr, 15)
DEFINE_MOMENTS_FUNC(pol_entropy, 16)
DEFINE_MOMENTS_FUNC(pol_gini, 17)

/* IP moments: idx 18-23 */
DEFINE_MOMENTS_FUNC(ip_skew, 18)
DEFINE_MOMENTS_FUNC(ip_kurt, 19)
DEFINE_MOMENTS_FUNC(ip_median, 20)
DEFINE_MOMENTS_FUNC(ip_iqr, 21)
DEFINE_MOMENTS_FUNC(ip_entropy, 22)
DEFINE_MOMENTS_FUNC(ip_gini, 23)

/* EA moments: idx 24-29 */
DEFINE_MOMENTS_FUNC(ea_skew, 24)
DEFINE_MOMENTS_FUNC(ea_kurt, 25)
DEFINE_MOMENTS_FUNC(ea_median, 26)
DEFINE_MOMENTS_FUNC(ea_iqr, 27)
DEFINE_MOMENTS_FUNC(ea_entropy, 28)
DEFINE_MOMENTS_FUNC(ea_gini, 29)

/* VdW moments: idx 30-35 */
DEFINE_MOMENTS_FUNC(vdw_skew, 30)
DEFINE_MOMENTS_FUNC(vdw_kurt, 31)
DEFINE_MOMENTS_FUNC(vdw_median, 32)
DEFINE_MOMENTS_FUNC(vdw_iqr, 33)
DEFINE_MOMENTS_FUNC(vdw_entropy, 34)
DEFINE_MOMENTS_FUNC(vdw_gini, 35)

/* Valence moments: idx 36-41 */
DEFINE_MOMENTS_FUNC(val_skew, 36)
DEFINE_MOMENTS_FUNC(val_kurt, 37)
DEFINE_MOMENTS_FUNC(val_median, 38)
DEFINE_MOMENTS_FUNC(val_iqr, 39)
DEFINE_MOMENTS_FUNC(val_entropy, 40)
DEFINE_MOMENTS_FUNC(val_gini, 41)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_MOMENT(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_moments(void) {
    /* Mass moments */
    REGISTER_MOMENT("Mass_Skew", "Skewness of atomic mass distribution", desc_mass_skew);
    REGISTER_MOMENT("Mass_Kurt", "Kurtosis of atomic mass distribution", desc_mass_kurt);
    REGISTER_MOMENT("Mass_Median", "Median atomic mass", desc_mass_median);
    REGISTER_MOMENT("Mass_IQR", "IQR of atomic mass", desc_mass_iqr);
    REGISTER_MOMENT("Mass_Entropy", "Entropy of atomic mass distribution", desc_mass_entropy);
    REGISTER_MOMENT("Mass_Gini", "Gini coefficient of atomic mass", desc_mass_gini);

    /* EN moments */
    REGISTER_MOMENT("EN_Skew", "Skewness of electronegativity distribution", desc_en_skew);
    REGISTER_MOMENT("EN_Kurt", "Kurtosis of electronegativity distribution", desc_en_kurt);
    REGISTER_MOMENT("EN_Median", "Median electronegativity", desc_en_median);
    REGISTER_MOMENT("EN_IQR", "IQR of electronegativity", desc_en_iqr);
    REGISTER_MOMENT("EN_Entropy", "Entropy of electronegativity distribution", desc_en_entropy);
    REGISTER_MOMENT("EN_Gini", "Gini coefficient of electronegativity", desc_en_gini);

    /* Polarizability moments */
    REGISTER_MOMENT("Pol_Skew", "Skewness of polarizability distribution", desc_pol_skew);
    REGISTER_MOMENT("Pol_Kurt", "Kurtosis of polarizability distribution", desc_pol_kurt);
    REGISTER_MOMENT("Pol_Median", "Median polarizability", desc_pol_median);
    REGISTER_MOMENT("Pol_IQR", "IQR of polarizability", desc_pol_iqr);
    REGISTER_MOMENT("Pol_Entropy", "Entropy of polarizability distribution", desc_pol_entropy);
    REGISTER_MOMENT("Pol_Gini", "Gini coefficient of polarizability", desc_pol_gini);

    /* IP moments */
    REGISTER_MOMENT("IP_Skew", "Skewness of ionization potential distribution", desc_ip_skew);
    REGISTER_MOMENT("IP_Kurt", "Kurtosis of ionization potential distribution", desc_ip_kurt);
    REGISTER_MOMENT("IP_Median", "Median ionization potential", desc_ip_median);
    REGISTER_MOMENT("IP_IQR", "IQR of ionization potential", desc_ip_iqr);
    REGISTER_MOMENT("IP_Entropy", "Entropy of ionization potential distribution", desc_ip_entropy);
    REGISTER_MOMENT("IP_Gini", "Gini coefficient of ionization potential", desc_ip_gini);

    /* EA moments */
    REGISTER_MOMENT("EA_Skew", "Skewness of electron affinity distribution", desc_ea_skew);
    REGISTER_MOMENT("EA_Kurt", "Kurtosis of electron affinity distribution", desc_ea_kurt);
    REGISTER_MOMENT("EA_Median", "Median electron affinity", desc_ea_median);
    REGISTER_MOMENT("EA_IQR", "IQR of electron affinity", desc_ea_iqr);
    REGISTER_MOMENT("EA_Entropy", "Entropy of electron affinity distribution", desc_ea_entropy);
    REGISTER_MOMENT("EA_Gini", "Gini coefficient of electron affinity", desc_ea_gini);

    /* VdW moments */
    REGISTER_MOMENT("VdW_Skew", "Skewness of VdW volume distribution", desc_vdw_skew);
    REGISTER_MOMENT("VdW_Kurt", "Kurtosis of VdW volume distribution", desc_vdw_kurt);
    REGISTER_MOMENT("VdW_Median", "Median VdW volume", desc_vdw_median);
    REGISTER_MOMENT("VdW_IQR", "IQR of VdW volume", desc_vdw_iqr);
    REGISTER_MOMENT("VdW_Entropy", "Entropy of VdW volume distribution", desc_vdw_entropy);
    REGISTER_MOMENT("VdW_Gini", "Gini coefficient of VdW volume", desc_vdw_gini);

    /* Valence moments */
    REGISTER_MOMENT("Val_Skew", "Skewness of valence electron distribution", desc_val_skew);
    REGISTER_MOMENT("Val_Kurt", "Kurtosis of valence electron distribution", desc_val_kurt);
    REGISTER_MOMENT("Val_Median", "Median valence electrons", desc_val_median);
    REGISTER_MOMENT("Val_IQR", "IQR of valence electrons", desc_val_iqr);
    REGISTER_MOMENT("Val_Entropy", "Entropy of valence electron distribution", desc_val_entropy);
    REGISTER_MOMENT("Val_Gini", "Gini coefficient of valence electrons", desc_val_gini);
}
