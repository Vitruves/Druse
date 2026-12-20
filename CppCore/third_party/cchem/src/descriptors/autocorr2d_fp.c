/**
 * @file autocorr2d_fp.c
 * @brief Bit-Parallel 2D Property Autocorrelation Fingerprint (Literature)
 *
 * Implements the classic 2D topological autocorrelation families from QSAR
 * literature (Broto-Moreau 1984, Moran 1950, Geary 1954, Todeschini &
 * Consonni 2000) in ultra-fast pure C11:
 *
 *   For each of 10 physicochemical atomic weighting schemes w_p:
 *     0: Wildman-Crippen LogP contribution (including attached H)
 *     1: Wildman-Crippen Molar Refractivity (including attached H)
 *     2: Ertl Topological Polar Surface Area (scaled)
 *     3: Pauling Electronegativity
 *     4: Atomic Polarizability
 *     5: McGowan Atomic Volume (including attached H, scaled)
 *     6: Hydrogen-Bond Polarity (HBD - HBA)
 *     7: Physiological Ionization & Aromaticity
 *     8: Kier-Hall Intrinsic State
 *     9: 2-Step Inductive Partial Charge
 *
 *   Computes 31 features per weighting scheme (310 floats total):
 *     - Linear property sum:                 sum_u w_u               (1)
 *     - Broto-Moreau ATS (lags d = 0..7):    sum_{d(u,v)=d} w_u w_v  (8)
 *     - Centered ATSC    (lags d = 0..7):    sum_{d(u,v)=d} c_u c_v  (8)
 *     - Moran MATS       (lags d = 1..7):    (N / P_d) * ATSC_d / V  (7)
 *     - Geary GATS       (lags d = 1..7):    ((N-1)/(2*P_d)) * G_d/V (7)
 *
 * Uses a 64-bit word-parallel BFS engine (for <= 64 heavy atoms) and
 * algebraically factored lag sums for ~10-15 us/molecule single-core speed.
 */

#include "cchem/compat.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cchem/utils/descriptors.h"
#include "cchem/canonicalizer/element.h"
#include "properties.h"
#include "chemistry.h"
#include "crippen.h"

#define AC_TL_MAX_ATOMS 256
#define AC_PROPS        10
#define AC_MAX_LAG      7

static inline int ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int)idx;
#else
    return __builtin_ctzll(x);
#endif
}

static inline double ac_safe_d(double v, double fallback) {
    return isfinite(v) ? v : fallback;
}

static _Thread_local int    tl_ac_a2h[AC_TL_MAX_ATOMS];
static _Thread_local int    tl_ac_h2a[AC_TL_MAX_ATOMS];
static _Thread_local double tl_ac_en[AC_TL_MAX_ATOMS];
static _Thread_local double tl_ac_q0[AC_TL_MAX_ATOMS];
static _Thread_local double tl_ac_q1[AC_TL_MAX_ATOMS];
static _Thread_local double tl_ac_W[AC_TL_MAX_ATOMS][AC_PROPS];

int molecule_autocorr2d_fingerprint(const molecule_t* mol, float* out, size_t capacity) {
    if (!mol || !mol->rings_computed) return CCHEM_ERROR_INVALID_INPUT;
    if (!out) return CCHEM_AUTOCORR2D_FP_SIZE;
    if (capacity < CCHEM_AUTOCORR2D_FP_SIZE) return CCHEM_ERROR_INVALID_INPUT;

    memset(out, 0, CCHEM_AUTOCORR2D_FP_SIZE * sizeof(float));

    int n = mol->num_atoms;
    int nv = 0;
    for (int i = 0; i < n; i++) nv += (mol->atoms[i].element != ELEM_H);
    if (nv == 0) return CCHEM_AUTOCORR2D_FP_SIZE;

    int use_heap = (n > AC_TL_MAX_ATOMS);
    int *a2h = tl_ac_a2h, *h2a = tl_ac_h2a;
    double *en_arr = tl_ac_en, *q0 = tl_ac_q0, *q1 = tl_ac_q1;
    double (*W)[AC_PROPS] = tl_ac_W;

    if (use_heap) {
        a2h    = (int*)malloc((size_t)n * sizeof(int));
        h2a    = (int*)malloc((size_t)nv * sizeof(int));
        en_arr = (double*)malloc((size_t)nv * sizeof(double));
        q0     = (double*)malloc((size_t)nv * sizeof(double));
        q1     = (double*)malloc((size_t)nv * sizeof(double));
        W      = (double (*)[AC_PROPS])malloc((size_t)nv * sizeof(*W));
        if (!a2h || !h2a || !en_arr || !q0 || !q1 || !W) {
            free(a2h); free(h2a); free(en_arr); free(q0); free(q1); free(W);
            return CCHEM_ERROR_MEMORY;
        }
    }

    int pos = 0;
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element != ELEM_H) {
            a2h[i] = pos;
            h2a[pos] = i;
            const atom_t* a = &mol->atoms[i];
            en_arr[pos] = ac_safe_d(get_elem_props(a->element)->en - 2.55, 0.0) + 0.55 * (double)a->charge;
            q0[pos] = (double)a->charge;
            pos++;
        } else {
            a2h[i] = -1;
        }
    }

    /* Fast 2-step electronegativity equalization (inductive partial charge) */
    for (int iter = 0; iter < 2; iter++) {
        double damp = (iter == 0) ? 0.28 : 0.14;
        const double* qs = (iter == 0) ? q0 : q1;
        double* qd       = (iter == 0) ? q1 : q0;
        for (int u = 0; u < nv; u++) {
            const atom_t* a = &mol->atoms[h2a[u]];
            double eu = en_arr[u] + 0.65 * qs[u];
            double dq = 0.0;
            int hd = 0;
            for (int j = 0; j < a->num_neighbors; j++) {
                int v = a2h[a->neighbors[j]];
                if (v < 0) continue;
                dq += (en_arr[v] + 0.65 * qs[v]) - eu;
                hd++;
            }
            qd[u] = qs[u] + damp * dq / (double)(hd + 1);
        }
    }

    /* Compute the 10 atomic weighting vectors */
    double sum_p[AC_PROPS] = {0};
    for (int u = 0; u < nv; u++) {
        const atom_t* a = &mol->atoms[h2a[u]];
        const elem_props_t* ep = get_elem_props(a->element);
        int h_cnt = attached_h(mol, a);
        int hdeg = heavy_degree(mol, a);

        wc_type_t wt = wc_atom_type(mol, a);
        double lip  = wc_contributions[wt].logp;
        double mr_c = wc_contributions[wt].mr;
        if (h_cnt > 0) {
            wc_type_t ht = wc_hydrogen_type(mol, a);
            lip  += h_cnt * wc_contributions[ht].logp;
            mr_c += h_cnt * wc_contributions[ht].mr;
        }

        int polarity = pharmacophore_polarity(mol, a);
        double hbd = hbond_donor(mol, a) ? (double)h_cnt : 0.0;
        double hba = hbond_acceptor(mol, a) ? 1.0 : 0.0;

        int per = element_period(a->element);
        double dv = (double)(ep->val - h_cnt);
        if (dv < 0.0) dv = 0.0;
        double kr = 2.0 / (double)per;
        double istate = (kr * kr * dv + 1.0) / (double)(hdeg > 0 ? hdeg : 1);

        W[u][0] = ac_safe_d(lip, 0.0);
        W[u][1] = ac_safe_d(mr_c, 2.5);
        W[u][2] = ac_safe_d(ertl_tpsa(mol, a), 0.0) * 0.05;
        W[u][3] = ac_safe_d(ep->en, 2.55);
        W[u][4] = ac_safe_d(ep->polz, 1.76);
        W[u][5] = (ac_safe_d(ep->mcgowan, 16.35) + (double)h_cnt * 8.71) * 0.05;
        W[u][6] = hbd - hba;
        W[u][7] = 1.5 * polarity + (a->aromatic ? 0.5 : 0.0);
        W[u][8] = istate;
        W[u][9] = q0[u];

        for (int p = 0; p < AC_PROPS; p++) sum_p[p] += W[u][p];
    }

    double mean_p[AC_PROPS];
    double var_p[AC_PROPS] = {0};
    double C64[64][AC_PROPS];
    for (int p = 0; p < AC_PROPS; p++) mean_p[p] = sum_p[p] / (double)nv;

    double ats[AC_PROPS][AC_MAX_LAG + 1];
    double atsc[AC_PROPS][AC_MAX_LAG + 1];
    double geary[AC_PROPS][AC_MAX_LAG + 1];
    int pairs_at_d[AC_MAX_LAG + 1];
    memset(ats, 0, sizeof(ats));
    memset(atsc, 0, sizeof(atsc));
    memset(geary, 0, sizeof(geary));
    memset(pairs_at_d, 0, sizeof(pairs_at_d));

    /* Lag 0 */
    pairs_at_d[0] = nv;
    for (int u = 0; u < nv; u++) {
        for (int p = 0; p < AC_PROPS; p++) {
            double w = W[u][p];
            double c = w - mean_p[p];
            if (nv <= 64) C64[u][p] = c;
            var_p[p]   += c * c;
            ats[p][0]  += w * w;
            atsc[p][0] += c * c;
        }
    }

    /* Fast path: 64-bit word-parallel BFS for nv <= 64 */
    if (nv <= 64) {
        uint64_t adj64[64];
        for (int u = 0; u < nv; u++) {
            uint64_t m = 0;
            const atom_t* a = &mol->atoms[h2a[u]];
            for (int j = 0; j < a->num_neighbors; j++) {
                int v = a2h[a->neighbors[j]];
                if (v >= 0) m |= (UINT64_C(1) << v);
            }
            adj64[u] = m;
        }

        for (int src = 0; src < nv; src++) {
            uint64_t vis = UINT64_C(1) << src;
            uint64_t fr  = vis;
            uint64_t up  = (src == 63) ? UINT64_C(0) : (~((UINT64_C(1) << (src + 1)) - 1));
            const double* wu = W[src];
            const double* cu = C64[src];

            for (int d = 1; d <= AC_MAX_LAG && fr; d++) {
                uint64_t nx = 0, f = fr;
                while (f) {
                    int u = ctz64(f);
                    f &= f - 1;
                    nx |= adj64[u];
                }
                nx &= ~vis;
                vis |= nx;
                fr = nx;

                uint64_t tgt = nx & up;
                if (!tgt) continue;

                double sw[AC_PROPS]  = {0};
                double sc[AC_PROPS]  = {0};
                double sw2[AC_PROPS] = {0};
                int cnt = 0;
                while (tgt) {
                    int v = ctz64(tgt);
                    tgt &= tgt - 1;
                    cnt++;
                    const double* wv = W[v];
                    const double* cv = C64[v];
                    for (int p = 0; p < AC_PROPS; p++) {
                        sw[p]  += wv[p];
                        sc[p]  += cv[p];
                        sw2[p] += wv[p] * wv[p];
                    }
                }
                pairs_at_d[d] += cnt;
                double dcnt = (double)cnt;
                for (int p = 0; p < AC_PROPS; p++) {
                    ats[p][d]   += wu[p] * sw[p];
                    atsc[p][d]  += cu[p] * sc[p];
                    double gval = dcnt * wu[p] * wu[p] - 2.0 * wu[p] * sw[p] + sw2[p];
                    geary[p][d] += gval > 0.0 ? gval : 0.0;
                }
            }
        }
    } else {
        /* General BFS fallback for > 64 heavy atoms */
        int* q    = (int*)malloc((size_t)nv * sizeof(int));
        int* dist = (int*)malloc((size_t)nv * sizeof(int));
        if (!q || !dist) {
            free(q); free(dist);
            if (use_heap) { free(a2h); free(h2a); free(en_arr); free(q0); free(q1); free(W); }
            return CCHEM_ERROR_MEMORY;
        }
        for (int src = 0; src < nv; src++) {
            for (int i = 0; i < nv; i++) dist[i] = -1;
            dist[src] = 0;
            int head = 0, tail = 0;
            q[tail++] = src;
            while (head < tail) {
                int u = q[head++];
                int du = dist[u];
                if (du >= AC_MAX_LAG) continue;
                int nd = du + 1;
                const atom_t* au = &mol->atoms[h2a[u]];
                for (int j = 0; j < au->num_neighbors; j++) {
                    int v = a2h[au->neighbors[j]];
                    if (v >= 0 && dist[v] < 0) {
                        dist[v] = nd;
                        q[tail++] = v;
                        if (v > src) {
                            pairs_at_d[nd]++;
                            for (int p = 0; p < AC_PROPS; p++) {
                                double wu = W[src][p], wv = W[v][p];
                                double cu = wu - mean_p[p], cv = wv - mean_p[p];
                                double diff = wu - wv;
                                ats[p][nd]   += wu * wv;
                                atsc[p][nd]  += cu * cv;
                                geary[p][nd] += diff * diff;
                            }
                        }
                    }
                }
            }
        }
        free(q);
        free(dist);
    }

    int idx = 0;
    for (int p = 0; p < AC_PROPS; p++) {
        double denom = var_p[p];
        out[idx++] = (float)sum_p[p];
        for (int d = 0; d <= AC_MAX_LAG; d++) out[idx++] = (float)ats[p][d];
        for (int d = 0; d <= AC_MAX_LAG; d++) out[idx++] = (float)atsc[p][d];
        for (int d = 1; d <= AC_MAX_LAG; d++) {
            double val = (pairs_at_d[d] > 0 && denom > 1e-12)
                         ? ((double)nv * atsc[p][d]) / ((double)pairs_at_d[d] * denom) : 0.0;
            out[idx++] = (float)val;
        }
        for (int d = 1; d <= AC_MAX_LAG; d++) {
            double val = (pairs_at_d[d] > 0 && denom > 1e-12 && nv > 1)
                         ? ((double)(nv - 1) * geary[p][d]) / (2.0 * (double)pairs_at_d[d] * denom) : 0.0;
            out[idx++] = (float)val;
        }
    }

    if (use_heap) {
        free(a2h); free(h2a); free(en_arr); free(q0); free(q1); free(W);
    }
    return CCHEM_AUTOCORR2D_FP_SIZE;
}
