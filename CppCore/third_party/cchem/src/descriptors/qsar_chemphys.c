/* Original First-Principles Specialized-Chemistry ARM NEON Descriptors (50 Champions).
 *
 * Selected from 300 original candidates across 10 specialized chemistry domains via
 * strict collinearity screening against 3,767 existing descriptors (r_old < 0.85,
 * mean 0.635; internal r_self < 0.80, mean 0.525) and 5-fold CV multi-domain GBDT
 * residual gain + OOF permutation importance across ESOL, BACE, Lipophilicity & EGFR.
 *
 * 100% SELF-CONTAINED: zero dependence on any other descriptor (no wc_logp,
 * no ertl_tpsa, no gasteiger_charges, no descriptor_compute). Computed strictly
 * from the raw molecular graph (atoms, bonds, fast_graph_t) and fundamental
 * periodic-table constants (Z, valence electrons, Pauling EN, rcov, vdW, polz, IE, EA).
 *
 *  1. VSEPR_    (5): Tolman cone solid angle, Bent's rule s-char & SN transitions.
 *  2. Strain_   (2): Baeyer ring angle strain Gini & core-vs-rim differential.
 *  3. NBO_      (5): n->pi* stereoelectronic delocalization, acceptor shielding,
 *                    vicinal lone pairs & cross-conjugation density.
 *  4. HSAB_     (2): Parr electrophilicity rim differential & NEON HSAB EE charge skew.
 *  5. CovMet_   (4): Schomaker-Stevenson covalent bond contraction, metric mass density,
 *                    bond-length assortativity & Pauling ionic-bond clustering.
 *  6. PiCirc_   (4): Conjugated pi-island metric span/density, core-rim & Clar sextets.
 *  7. SterCone_ (8): 2D Verloop Sterimol (L_skew, Bmin), SambVca %V_bur (all/het/LP)
 *                    & diametric half-volume asymmetry.
 *  8. DipVSEPR_ (7): VSEPR vector-summed local atomic dipoles (cancellation, assortativity,
 *                    Rg, 3-hop alignment), Clausius-Mossotti & NEON London C6 rim diff.
 *  9. GordyVib_ (4): Gordy spectroscopic bond force constants (assortativity, ring ratio,
 *                    skewness) & Einstein stiff-core fraction.
 * 10. ChemSite_ (9): Pure Pauling protic H-acidity spectrum, 3-hop inductive cascade,
 *                    Lewis delta+ skewness & chemoselective hotspot Gini.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cache.h"
#include "chemistry.h"
#include "fast_linalg.h"
#include "properties.h"

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_CHEMPHYS_DISABLE_NEON)
#include <arm_neon.h>
#define QCP_HAVE_NEON 1
#else
#define QCP_HAVE_NEON 0
#endif

#define QCP_STACK_ATOMS 128

enum {
    /* 1. VSEPR_ (5) */
    QCP_VSEPR_TolmanOmega_Mean = 0, QCP_VSEPR_BentS_EdgeDiffMean, QCP_VSEPR_BentS_Skew,
    QCP_VSEPR_TolmanOmega_RimDiff, QCP_VSEPR_SN_Trans43_Frac,
    /* 2. Strain_ (2) */
    QCP_Strain_Baeyer_CoreRimDiff, QCP_Strain_Baeyer_Gini,
    /* 3. NBO_ (5) */
    QCP_NBO_AcceptorShield_Mean, QCP_NBO_NPiStar_Dens, QCP_NBO_VicLP_Dens,
    QCP_NBO_NPiStar_Mean, QCP_NBO_CrossConj_Dens,
    /* 4. HSAB_ (2) */
    QCP_HSAB_Omega_RimDiff, QCP_HSAB_EE_ChargeSkew,
    /* 5. CovMet_ (4) */
    QCP_CovMet_MassPerAngstrom, QCP_CovMet_Contraction_Mean,
    QCP_CovMet_BondLen_Assort, QCP_CovMet_Ion_ClusterFrac,
    /* 6. PiCirc_ (4) */
    QCP_PiCirc_IslandSpanA_Mean, QCP_PiCirc_PiCoreRimDiff,
    QCP_PiCirc_IslandDens, QCP_PiCirc_ClarSextet_Frac,
    /* 7. SterCone_ (8) */
    QCP_SterCone_HalfVolAsym, QCP_SterCone_RadVolSkew, QCP_SterCone_L_Skew,
    QCP_SterCone_Vbur_AllGini, QCP_SterCone_Vbur_LPMean,
    QCP_SterCone_Bmin_Mean, QCP_SterCone_Bmin_Std, QCP_SterCone_Vbur_HetStd,
    /* 8. DipVSEPR_ (7) */
    QCP_DipVSEPR_MuRg_Norm, QCP_DipVSEPR_C6_RimDiff, QCP_DipVSEPR_CancelRatio,
    QCP_DipVSEPR_Dip3Hop_Align, QCP_DipVSEPR_CM_RimDiff,
    QCP_DipVSEPR_Assort, QCP_DipVSEPR_RimDiff,
    /* 9. GordyVib_ (4) */
    QCP_GordyVib_K_Assort, QCP_GordyVib_StiffCore_Frac,
    QCP_GordyVib_K_RingRatio, QCP_GordyVib_K_Skew,
    /* 10. ChemSite_ (9) */
    QCP_ChemSite_ProtH_Std, QCP_ChemSite_Ind3_Assort, QCP_ChemSite_Hotspot_Gini,
    QCP_ChemSite_ProtH_Mean, QCP_ChemSite_ProtH_CountFrac, QCP_ChemSite_Ind3_Skew,
    QCP_ChemSite_LewisPos_Skew, QCP_ChemSite_ProtH_Skew, QCP_ChemSite_ProtH_RimFrac,

    NUM_QSAR_CHEMPHYS_DESCRIPTORS
};

static inline double qcp_clean(double x) {
    return isfinite(x) ? x : 0.0;
}

static int cmp_dbl_asc(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static double qcp_gini(const double* x, int n) {
    if (n <= 1) return 0.0;
    double st[QCP_STACK_ATOMS];
    double* s = (n <= QCP_STACK_ATOMS) ? st : malloc((size_t)n * sizeof(double));
    if (!s) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n; i++) { s[i] = x[i] > 0.0 ? x[i] : 0.0; sum += s[i]; }
    if (sum <= 1e-12) { if (s != st) free(s); return 0.0; }
    qsort(s, (size_t)n, sizeof(double), cmp_dbl_asc);
    double num = 0.0;
    for (int i = 0; i < n; i++) num += (double)(2 * i + 1 - n) * s[i];
    if (s != st) free(s);
    return num / ((double)n * sum);
}

static void qcp_stats(const double* x, int n, double* mu, double* sd, double* sk) {
    if (n <= 0) { *mu = *sd = *sk = 0.0; return; }
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i];
    double m = s / (double)n;
    double m2 = 0.0, m3 = 0.0;
    for (int i = 0; i < n; i++) {
        double d = x[i] - m;
        m2 += d * d; m3 += d * d * d;
    }
    m2 /= (double)n; m3 /= (double)n;
    *mu = m;
    *sd = (n > 1 && m2 > 1e-15) ? sqrt(m2) : 0.0;
    *sk = (n > 2 && m2 > 1e-12) ? (m3 / (m2 * sqrt(m2))) : 0.0;
}

static double qcp_assort(const fast_graph_t* g, const double* x) {
    double s1 = 0.0, s2 = 0.0, sp = 0.0;
    int m = 0;
    for (int u = 0; u < g->n; u++) {
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            if (u < v) {
                double a = x[u], b = x[v];
                s1 += a + b; s2 += a * a + b * b; sp += 2.0 * a * b; m += 2;
            }
        }
    }
    if (m < 4) return 0.0;
    double mu = s1 / (double)m;
    double var = s2 / (double)m - mu * mu;
    return (var > 1e-12) ? ((sp / (double)m - mu * mu) / var) : 0.0;
}

static int qcp_valence_electrons(element_t el) {
    switch (el) {
        case ELEM_H: case ELEM_Li: case ELEM_Na: case ELEM_K: return 1;
        case ELEM_Be: case ELEM_Mg: case ELEM_Ca: return 2;
        case ELEM_B: case ELEM_Al: return 3;
        case ELEM_C: case ELEM_Si: case ELEM_Ge: return 4;
        case ELEM_N: case ELEM_P: case ELEM_As: return 5;
        case ELEM_O: case ELEM_S: case ELEM_Se: return 6;
        case ELEM_F: case ELEM_Cl: case ELEM_Br: case ELEM_I: return 7;
        default: return 4;
    }
}

static int qcp_min_ring_edge(const fast_graph_t* g, int u, int v, int* q, int* dist) {
    const int n = g->n;
    for (int i = 0; i < n; i++) dist[i] = -1;
    int h = 0, t = 0;
    dist[u] = 0; q[t++] = u;
    while (h < t) {
        int x = q[h++];
        int dx = dist[x];
        if (dx >= 7) continue;
        for (int e = g->adj_off[x]; e < g->adj_off[x + 1]; e++) {
            int y = g->adj_to[e];
            if ((x == u && y == v) || (x == v && y == u)) continue;
            if (y == v) return dx + 2;
            if (dist[y] < 0) { dist[y] = dx + 1; q[t++] = y; }
        }
    }
    return 0;
}

/* NEON London C6 inner kernel: accumulates sum_j c6_coeff[j] / (d_j^6 + 1) */
static double qcp_c6_row(const double* drow, const double* ie, const double* polz,
                         int i, int n) {
    const double ie_i = ie[i], pol_i = polz[i];
#if QCP_HAVE_NEON
    float64x2_t vie = vdupq_n_f64(ie_i);
    float64x2_t vpo = vdupq_n_f64(pol_i);
    float64x2_t v15 = vdupq_n_f64(1.5);
    float64x2_t vone = vdupq_n_f64(1.0);
    float64x2_t acc = vdupq_n_f64(0.0);
    int j = 0;
    for (; j + 1 < n; j += 2) {
        if (j == i || j + 1 == i) {
            for (int k = j; k < j + 2; k++) {
                if (k == i) continue;
                double d = drow[k];
                if (d >= 0.5) {
                    double d2 = d * d, d6 = d2 * d2 * d2;
                    acc = vsetq_lane_f64(vgetq_lane_f64(acc, 0) +
                        1.5 * (ie_i * ie[k] / (ie_i + ie[k])) * pol_i * polz[k] / (d6 + 1.0), acc, 0);
                }
            }
            continue;
        }
        float64x2_t vd = vld1q_f64(drow + j);
        uint64x2_t mask = vcgeq_f64(vd, vdupq_n_f64(0.5));
        float64x2_t vd2 = vmulq_f64(vd, vd);
        float64x2_t vd6 = vmulq_f64(vmulq_f64(vd2, vd2), vd2);
        float64x2_t vden = vaddq_f64(vd6, vone);
        float64x2_t viej = vld1q_f64(ie + j);
        float64x2_t vpj  = vld1q_f64(polz + j);
        float64x2_t vnum = vmulq_f64(vmulq_f64(v15, vdivq_f64(vmulq_f64(vie, viej), vaddq_f64(vie, viej))),
                                     vmulq_f64(vpo, vpj));
        float64x2_t vterm = vdivq_f64(vnum, vden);
        vterm = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vterm), mask));
        acc = vaddq_f64(acc, vterm);
    }
    double sum = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
    for (; j < n; j++) {
        if (j == i) continue;
        double d = drow[j];
        if (d >= 0.5) {
            double d2 = d * d, d6 = d2 * d2 * d2;
            sum += 1.5 * (ie_i * ie[j] / (ie_i + ie[j])) * pol_i * polz[j] / (d6 + 1.0);
        }
    }
    return sum;
#else
    double sum = 0.0;
    for (int j = 0; j < n; j++) {
        if (j == i) continue;
        double d = drow[j];
        if (d >= 0.5) {
            double d2 = d * d, d6 = d2 * d2 * d2;
            sum += 1.5 * (ie_i * ie[j] / (ie_i + ie[j])) * pol_i * polz[j] / (d6 + 1.0);
        }
    }
    return sum;
#endif
}

/* ============================================================================
 * Main Compute Engine (50 Champions)
 * ============================================================================ */

static int compute_qsar_chemphys_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int i = 0; i < NUM_QSAR_CHEMPHYS_DESCRIPTORS; i++) values[i].d = 0.0;
    if (!mol || mol->num_atoms == 0) return NUM_QSAR_CHEMPHYS_DESCRIPTORS;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0 || !fast_graph_ensure_bfs(g)) return NUM_QSAR_CHEMPHYS_DESCRIPTORS;

    const int n = g->n;
    const size_t sn = (size_t)n;
    const int m = g->heavy_edges;
    const int m2 = 2 * m;

    /* Per-atom double scratch: 27 * n */
    double stack_d[QCP_STACK_ATOMS * 27];
    double* db = (n <= QCP_STACK_ATOMS) ? stack_d : calloc(sn * 27u, sizeof(double));
    int stack_i[QCP_STACK_ATOMS * 9];
    int* ib = (n <= QCP_STACK_ATOMS) ? stack_i : calloc(sn * 9u, sizeof(int));
    double stack_e[512 * 4];
    double* eb = (m2 + 4 <= 512) ? stack_e : calloc((size_t)(m2 + 4) * 4u, sizeof(double));
    int stack_er[512];
    int* er_size = (m2 + 4 <= 512) ? stack_er : calloc((size_t)(m2 + 4), sizeof(int));

    if (!db || !ib || !eb || !er_size) {
        if (db && db != stack_d) free(db);
        if (ib && ib != stack_i) free(ib);
        if (eb && eb != stack_e) free(eb);
        if (er_size && er_size != stack_er) free(er_size);
        return NUM_QSAR_CHEMPHYS_DESCRIPTORS;
    }

    double* en       = db + 0u * sn;
    double* rcov     = db + 1u * sn;
    double* rvdw     = db + 2u * sn;
    double* vdw      = db + 3u * sn;
    double* polz     = db + 4u * sn;
    double* ie       = db + 5u * sn;
    double* ea       = db + 6u * sn;
    double* mass     = db + 7u * sn;
    double* rfrac    = db + 8u * sn;
    double* lp_d     = db + 9u * sn;
    double* sn_d     = db + 10u * sn;
    double* th_vsepr = db + 11u * sn;
    double* bent_s   = db + 12u * sn;
    double* omega_t  = db + 13u * sn;
    double* baeyer   = db + 14u * sn;
    double* eta0     = db + 15u * sn;
    double* chi0     = db + 16u * sn;
    double* parr_w   = db + 17u * sn;
    double* q_hsab   = db + 18u * sn;
    double* loc_mu   = db + 19u * sn;
    double* cm_dens  = db + 20u * sn;
    double* vbur_a   = db + 21u * sn;
    double* lewis_p  = db + 22u * sn;
    double* ind3     = db + 23u * sn;
    double* ph_arr   = db + 24u * sn;
    double* hotspot  = db + 25u * sn;
    double* tmp_d    = db + 26u * sn;

    int* nh_arr  = ib + 0u * sn;
    int* is_ring = ib + 1u * sn;
    int* is_arom = ib + 2u * sn;
    int* is_sp2  = ib + 3u * sn;
    int* min_r   = ib + 4u * sn;
    int* ecc     = ib + 5u * sn;
    int* bfs_q   = ib + 6u * sn;
    int* vis     = ib + 7u * sn;
    int* is_pi   = ib + 8u * sn;

    size_t ecap = (size_t)(m2 + 4);
    double* dir_len = eb + 0u * ecap;
    double* dir_ion = eb + 1u * ecap;
    double* dir_k   = eb + 2u * ecap;
    double* ek_undir= eb + 3u * ecap;

    /* === Pass 0: Fundamental atomic constants & VSEPR geometry === */
    double tot_mass = 0.0;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[g->h2a[i]];
        const elem_props_t* ep = get_elem_props(a->element);
        en[i]   = (ep->en > 0.1) ? ep->en : 2.55;
        rcov[i] = (ep->rcov > 0.2) ? ep->rcov : 0.77;
        vdw[i]  = (ep->vdw > 1.0) ? ep->vdw : 18.0;
        rvdw[i] = cbrt(vdw[i] * 3.0 / (4.0 * 3.141592653589793));
        polz[i] = (ep->polz > 0.05) ? ep->polz : 1.76;
        ie[i]   = (ep->ie > 1.0) ? ep->ie : 11.26;
        ea[i]   = (isfinite(ep->ea) && ep->ea > -1.0) ? ep->ea : 1.26;
        nh_arr[i] = attached_h(mol, a);
        double am = element_atomic_mass(a->element);
        mass[i] = (am > 1.0) ? (am + 1.008 * nh_arr[i]) : 12.011;
        tot_mass += mass[i];

        chi0[i]   = 0.5 * (ie[i] + ea[i]);
        eta0[i]   = fmax(0.5 * (ie[i] - ea[i]), 1.5);
        parr_w[i] = (chi0[i] * chi0[i]) / (2.0 * eta0[i]);

        int rb = 0; double max_bo = 1.0, sum_bo = 0.0;
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int j = g->adj_to[e];
            double bo = g->adj_bo[e];
            sum_bo += bo;
            if (bo > max_bo) max_bo = bo;
            int bidx = atom_get_bond_to(a, g->h2a[j]);
            if (bidx >= 0 && mol->bonds[bidx].in_ring) rb++;
        }
        is_ring[i] = (rb > 0) ? 1 : 0;
        is_arom[i] = a->aromatic ? 1 : 0;
        is_sp2[i]  = (a->aromatic || max_bo >= 1.8) ? 1 : 0;

        int val_e = qcp_valence_electrons(a->element) - a->charge;
        double bo_tot = sum_bo + (double)nh_arr[i];
        int lp = (int)floor(0.5 * fmax(0.0, (double)val_e - bo_tot) + 1e-6);
        if (lp < 0) lp = 0;
        int sn_i = g->deg[i] + nh_arr[i] + lp;
        if (sn_i < 2) sn_i = 2;
        lp_d[i] = (double)lp;
        sn_d[i] = (double)sn_i;

        double th = 109.4712;
        if (sn_i == 2) th = 180.0;
        else if (sn_i == 3) th = (lp == 0) ? 120.0 : 116.0;
        else if (sn_i == 4) th = (lp == 0) ? 109.4712 : ((lp == 1) ? 107.0 : 104.5);
        else if (sn_i == 5) th = 105.0;
        else if (sn_i >= 6) th = 90.0;
        th_vsepr[i] = th;
    }

    /* Radial depth rfrac[i] */
    int min_ecc = 1000000;
    for (int i = 0; i < n; i++) {
        const int16_t* dr = g->dist + (size_t)i * sn;
        int ei = 0;
        for (int j = 0; j < n; j++) if (dr[j] > ei) ei = dr[j];
        ecc[i] = ei;
        if (ei < min_ecc) min_ecc = ei;
    }
    double rad = (min_ecc > 0) ? (double)min_ecc : 1.0;
    for (int i = 0; i < n; i++) {
        int dc = 1000000;
        const int16_t* dr = g->dist + (size_t)i * sn;
        for (int c = 0; c < n; c++) if (ecc[c] == min_ecc && dr[c] >= 0 && dr[c] < dc) dc = dr[c];
        rfrac[i] = (dc < 100000) ? ((double)dc / rad) : 0.0;
    }

    /* Smallest ring size per edge & atom + Schomaker-Stevenson lengths, ionicity, Gordy k */
    for (int i = 0; i < n; i++) min_r[i] = 0;
    int e_und = 0;
    for (int u = 0; u < n; u++) {
        const atom_t* au = &mol->atoms[g->h2a[u]];
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            int rsz = 0;
            if (is_ring[u] && is_ring[v]) {
                int bidx = atom_get_bond_to(au, g->h2a[v]);
                if (bidx >= 0 && mol->bonds[bidx].in_ring) rsz = qcp_min_ring_edge(g, u, v, bfs_q, vis);
            }
            er_size[e] = rsz;
            if (rsz > 0 && (min_r[u] == 0 || rsz < min_r[u])) min_r[u] = rsz;

            double bo = g->adj_bo[e];
            double dchi = fabs(en[u] - en[v]);
            double L = fmax(0.85, rcov[u] + rcov[v] - 0.09 * dchi - 0.13 * log(fmax(bo, 1.0)));
            double fion = 1.0 - exp(-0.25 * dchi * dchi);
            double kg = 1.67 * bo * pow((en[u] * en[v]) / (L * L), 0.75) + 0.30;
            dir_len[e] = L;
            dir_ion[e] = fion;
            dir_k[e]   = kg;
            if (u < v && e_und < m) ek_undir[e_und++] = kg;
        }
    }

    /* Exact covalent-metric shortest paths D_cov (Angstroms) via ARM NEON FP64 Floyd-Warshall */
    double stack_dcov[64 * 64];
    double* dcov = (n <= 64) ? stack_dcov : malloc(sn * sn * sizeof(double));
    if (dcov) {
        const size_t n2 = sn * sn;
        for (size_t idx = 0; idx < n2; idx++) dcov[idx] = 1e9;
        for (int u = 0; u < n; u++) {
            dcov[(size_t)u * sn + (size_t)u] = 0.0;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                double w = dir_len[e];
                size_t cell = (size_t)u * sn + (size_t)v;
                if (w < dcov[cell]) dcov[cell] = w;
            }
        }
        for (int k = 0; k < n; k++) {
            const double* dk = dcov + (size_t)k * sn;
            for (int i = 0; i < n; i++) {
                double dik = dcov[(size_t)i * sn + (size_t)k];
                if (dik > 1e8) continue;
                double* di = dcov + (size_t)i * sn;
                int j = 0;
#if QCP_HAVE_NEON
                float64x2_t vdik = vdupq_n_f64(dik);
                for (; j + 3 < n; j += 4) {
                    float64x2_t a0 = vld1q_f64(di + j);
                    float64x2_t a1 = vld1q_f64(di + j + 2);
                    float64x2_t b0 = vaddq_f64(vdik, vld1q_f64(dk + j));
                    float64x2_t b1 = vaddq_f64(vdik, vld1q_f64(dk + j + 2));
                    vst1q_f64(di + j,     vminq_f64(a0, b0));
                    vst1q_f64(di + j + 2, vminq_f64(a1, b1));
                }
                for (; j + 1 < n; j += 2) {
                    vst1q_f64(di + j, vminq_f64(vld1q_f64(di + j), vaddq_f64(vdik, vld1q_f64(dk + j))));
                }
#endif
                for (; j < n; j++) {
                    double cand = dik + dk[j];
                    if (cand < di[j]) di[j] = cand;
                }
            }
        }
        for (size_t idx = 0; idx < n2; idx++) {
            if (dcov[idx] > 1e8) dcov[idx] = 0.0;
        }
    }

    /* =========================================================================
     * 1. VSEPR_ (5 Champions)
     * ========================================================================= */
    {
        double om_rim = 0.0, om_core = 0.0; int n_or = 0, n_oc = 0;
        for (int i = 0; i < n; i++) {
            double en_sum = (double)nh_arr[i] * 2.20;
            int tot_sig = g->deg[i] + nh_arr[i];
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) en_sum += en[g->adj_to[e]];
            double en_avg = (tot_sig > 0) ? (en_sum / (double)tot_sig) : en[i];
            double s0 = 1.0 / sn_d[i];
            double s_avg = 0.0, om = 0.0; int nb = 0;
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                int j = g->adj_to[e];
                double sij = s0 * (1.0 - 0.18 * (en[j] - en_avg));
                if (sij < 0.05) sij = 0.05; if (sij > 0.70) sij = 0.70;
                s_avg += sij; nb++;
                double L = dir_len[e];
                double ratio = fmin(0.98, rvdw[j] / sqrt(L * L + rvdw[j] * rvdw[j]));
                om += 6.283185307179586 * (1.0 - sqrt(1.0 - ratio * ratio));
            }
            om += (double)nh_arr[i] * 0.85;
            bent_s[i]  = (nb > 0) ? (s_avg / nb) : s0;
            omega_t[i] = om;
            if (rfrac[i] >= 0.65) { om_rim += om; n_or++; }
            else if (rfrac[i] <= 0.50) { om_core += om; n_oc++; }
        }
        double bs_ediff_s = 0.0; int bs_ecnt = 0, tr43 = 0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    bs_ediff_s += fabs(bent_s[u] - bent_s[v]); bs_ecnt++;
                    int s1 = (int)sn_d[u], s2 = (int)sn_d[v];
                    if ((s1 == 4 && s2 == 3) || (s1 == 3 && s2 == 4)) tr43++;
                }
            }
        }
        double mu, sd, sk;
        qcp_stats(omega_t, n, &mu, &sd, &sk);
        values[QCP_VSEPR_TolmanOmega_Mean].d    = qcp_clean(mu);
        values[QCP_VSEPR_TolmanOmega_RimDiff].d = (n_or > 0 && n_oc > 0) ? qcp_clean(om_rim / n_or - om_core / n_oc) : 0.0;
        qcp_stats(bent_s, n, &mu, &sd, &sk);
        values[QCP_VSEPR_BentS_Skew].d          = qcp_clean(sk);
        values[QCP_VSEPR_BentS_EdgeDiffMean].d  = (bs_ecnt > 0) ? qcp_clean(bs_ediff_s / bs_ecnt) : 0.0;
        values[QCP_VSEPR_SN_Trans43_Frac].d     = (m > 0) ? qcp_clean((double)tr43 / m) : 0.0;
    }

    /* =========================================================================
     * 2. Strain_ (2 Champions)
     * ========================================================================= */
    {
        double baey_core = 0.0, baey_rim = 0.0; int n_bc = 0, n_br = 0;
        for (int i = 0; i < n; i++) {
            baeyer[i] = 0.0;
            if (!is_ring[i] || min_r[i] < 3) continue;
            int r = min_r[i];
            double eff_ang = 180.0 * (1.0 - 2.0 / (double)r);
            if (!is_sp2[i] && r == 6) eff_ang = 109.5;
            else if (!is_sp2[i] && r == 5) eff_ang = 104.5;
            else if (!is_sp2[i] && r == 7) eff_ang = 113.0;
            double dth = (eff_ang - th_vsepr[i]) * (3.141592653589793 / 180.0);
            double eb = 35.0 * dth * dth;
            baeyer[i] = eb;
            if (rfrac[i] <= 0.50) { baey_core += eb; n_bc++; }
            else if (rfrac[i] >= 0.65) { baey_rim += eb; n_br++; }
        }
        values[QCP_Strain_Baeyer_CoreRimDiff].d = (n_bc > 0 && n_br > 0) ? qcp_clean(baey_core / n_bc - baey_rim / n_br) : 0.0;
        values[QCP_Strain_Baeyer_Gini].d        = qcp_clean(qcp_gini(baeyer, n));
    }

    /* =========================================================================
     * 3. NBO_ (5 Champions)
     * ========================================================================= */
    {
        double npi_s = 0.0, acc_sh = 0.0;
        int npi_n = 0, acc_n = 0, vlp = 0, xconj = 0;
        for (int i = 0; i < n; i++) {
            if (is_sp2[i]) {
                int sp2_nb = 0;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) if (is_sp2[g->adj_to[e]]) sp2_nb++;
                if (sp2_nb >= 3) xconj++;
            }
            if (lp_d[i] > 0.5) {
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    int c = g->adj_to[e];
                    if (!is_sp2[c] && g->adj_bo[e] < 1.3) {
                        for (int e2 = g->adj_off[c]; e2 < g->adj_off[c + 1]; e2++) {
                            int x = g->adj_to[e2];
                            if (x != i && g->adj_bo[e2] < 1.3 && en[x] > en[c] + 0.35) { acc_sh += omega_t[c]; acc_n++; }
                        }
                    }
                    if (is_sp2[c] && g->adj_bo[e] < 1.8) {
                        for (int e2 = g->adj_off[c]; e2 < g->adj_off[c + 1]; e2++) {
                            int y = g->adj_to[e2];
                            if (y == i || g->adj_bo[e2] < 1.3) continue;
                            double gap = fmax(1.5, ie[i] - ea[y] + 1.5);
                            npi_s += lp_d[i] * (1.0 + fmax(0.0, en[y] - en[c])) * 10.0 / gap;
                            npi_n++;
                            acc_sh += omega_t[c]; acc_n++;
                        }
                    }
                }
                const int16_t* dr = g->dist + (size_t)i * sn;
                for (int j = i + 1; j < n; j++) if (lp_d[j] > 0.5 && dr[j] == 3) vlp++;
            }
        }
        values[QCP_NBO_AcceptorShield_Mean].d = (acc_n > 0) ? qcp_clean(acc_sh / acc_n) : 0.0;
        values[QCP_NBO_NPiStar_Dens].d        = qcp_clean((double)npi_n / n);
        values[QCP_NBO_NPiStar_Mean].d        = (npi_n > 0) ? qcp_clean(npi_s / npi_n) : 0.0;
        values[QCP_NBO_VicLP_Dens].d          = qcp_clean((double)vlp / n);
        values[QCP_NBO_CrossConj_Dens].d      = qcp_clean((double)xconj / n);
    }

    /* =========================================================================
     * 4. HSAB_ (2 Champions, NEON Electronegativity Equalization)
     * ========================================================================= */
    {
        for (int i = 0; i < n; i++) q_hsab[i] = 0.0;
        for (int it = 0; it < 10; it++) {
            for (int u = 0; u < n; u++) {
                double chi_u = chi0[u] + 2.0 * eta0[u] * q_hsab[u];
                double dq = 0.0;
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    double chi_v = chi0[v] + 2.0 * eta0[v] * q_hsab[v];
                    dq += (chi_v - chi_u) / (2.0 * (eta0[u] + eta0[v]) * dir_len[e]);
                }
                tmp_d[u] = q_hsab[u] - 0.35 * dq;
            }
            double s = 0.0;
            for (int i = 0; i < n; i++) s += tmp_d[i];
            double avg = s / (double)n;
#if QCP_HAVE_NEON
            float64x2_t va = vdupq_n_f64(avg);
            int i = 0;
            for (; i + 1 < n; i += 2) vst1q_f64(q_hsab + i, vsubq_f64(vld1q_f64(tmp_d + i), va));
            for (; i < n; i++) q_hsab[i] = tmp_d[i] - avg;
#else
            for (int i = 0; i < n; i++) q_hsab[i] = tmp_d[i] - avg;
#endif
        }
        double om_rim = 0.0, om_core = 0.0; int n_or = 0, n_oc = 0;
        for (int i = 0; i < n; i++) {
            if (rfrac[i] >= 0.65) { om_rim += parr_w[i]; n_or++; }
            else if (rfrac[i] <= 0.50) { om_core += parr_w[i]; n_oc++; }
        }
        double mu, sd, sk;
        qcp_stats(q_hsab, n, &mu, &sd, &sk);
        values[QCP_HSAB_Omega_RimDiff].d  = (n_or > 0 && n_oc > 0) ? qcp_clean(om_rim / n_or - om_core / n_oc) : 0.0;
        values[QCP_HSAB_EE_ChargeSkew].d  = qcp_clean(sk);
    }

    /* =========================================================================
     * 5. CovMet_ (4 Champions)
     * ========================================================================= */
    {
        double cont_s = 0.0; int ion_cl = 0, ion_tot = 0;
        for (int u = 0; u < n; u++) {
            double ls = 0.0; int lc = 0, pdeg = 0;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                ls += dir_len[e]; lc++;
                if (dir_ion[e] > 0.05) pdeg++;
                if (u < v) {
                    if (dir_ion[e] > 0.05) ion_tot++;
                    double raw_l = rcov[u] + rcov[v];
                    cont_s += (raw_l - dir_len[e]) / fmax(raw_l, 0.5);
                }
            }
            tmp_d[u] = (lc > 0) ? (ls / lc) : 0.0;
            if (pdeg >= 2) ion_cl++;
        }
        double diam_a = 0.0;
        if (dcov) {
            for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
                double d = dcov[(size_t)i * sn + (size_t)j];
                if (d > diam_a) diam_a = d;
            }
        }
        values[QCP_CovMet_MassPerAngstrom].d  = (diam_a > 0.5) ? qcp_clean(tot_mass / diam_a) : qcp_clean(tot_mass);
        values[QCP_CovMet_Contraction_Mean].d = (m > 0) ? qcp_clean(cont_s / m) : 0.0;
        values[QCP_CovMet_BondLen_Assort].d   = qcp_clean(qcp_assort(g, tmp_d));
        values[QCP_CovMet_Ion_ClusterFrac].d  = (ion_tot > 0) ? qcp_clean((double)ion_cl / n) : 0.0;
    }

    /* =========================================================================
     * 6. PiCirc_ (4 Champions)
     * ========================================================================= */
    {
        int n_pi_a = 0, clar_a = 0, n_pc = 0, n_pr = 0;
        double pi_core = 0.0, pi_rim = 0.0;
        for (int i = 0; i < n; i++) {
            is_pi[i] = 0;
            bool adj_sp2 = false;
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) if (is_sp2[g->adj_to[e]]) adj_sp2 = true;
            if (is_sp2[i]) { is_pi[i] = 1; n_pi_a++; }
            else if (lp_d[i] > 0.5 && adj_sp2) { is_pi[i] = 2; n_pi_a++; }
            if (is_pi[i]) {
                if (rfrac[i] <= 0.50) pi_core += 1.0; else if (rfrac[i] >= 0.65) pi_rim += 1.0;
                if (is_arom[i] && min_r[i] == 6) clar_a++;
            }
            if (rfrac[i] <= 0.50) n_pc++; else if (rfrac[i] >= 0.65) n_pr++;
        }
        for (int i = 0; i < n; i++) vis[i] = 0;
        int n_isl = 0; double ispan_s = 0.0;
        for (int i = 0; i < n; i++) {
            if (!is_pi[i] || vis[i]) continue;
            int h = 0, t = 0;
            vis[i] = 1; bfs_q[t++] = i;
            while (h < t) {
                int u = bfs_q[h++];
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    if (is_pi[v] && !vis[v]) { vis[v] = 1; bfs_q[t++] = v; }
                }
            }
            double sp = 0.0;
            if (dcov) {
                for (int a = 0; a < t; a++) for (int b = a + 1; b < t; b++) {
                    double d = dcov[(size_t)bfs_q[a] * sn + (size_t)bfs_q[b]];
                    if (d > sp) sp = d;
                }
            }
            ispan_s += sp; n_isl++;
        }
        values[QCP_PiCirc_IslandSpanA_Mean].d = (n_isl > 0) ? qcp_clean(ispan_s / n_isl) : 0.0;
        values[QCP_PiCirc_PiCoreRimDiff].d    = (n_pc > 0 && n_pr > 0) ? qcp_clean(pi_core / n_pc - pi_rim / n_pr) : 0.0;
        values[QCP_PiCirc_IslandDens].d       = qcp_clean((double)n_isl / n);
        values[QCP_PiCirc_ClarSextet_Frac].d  = (n_pi_a > 0) ? qcp_clean((double)clar_a / n_pi_a) : 0.0;
    }

    /* =========================================================================
     * 7. SterCone_ (8 Champions — strictly order-invariant diametric tie-avg!)
     * ========================================================================= */
    {
        int sub_cap = (m2 + 4 > 128) ? (m2 + 4) : 128;
        double stack_sub[256];
        double* sub_L  = (sub_cap <= 128) ? stack_sub : malloc((size_t)sub_cap * 2u * sizeof(double));
        double* sub_B1 = sub_L ? (sub_L + (size_t)sub_cap) : NULL;
        int n_sub = 0;
        if (sub_L && sub_B1) {
            for (int u = 0; u < n; u++) {
                if (!is_ring[u] && g->deg[u] < 3) continue;
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    if (is_ring[v] || er_size[e] > 0) continue;
                    for (int j = 0; j < n; j++) vis[j] = 0;
                    vis[u] = 1; vis[v] = 1;
                    int h = 0, t = 0; bfs_q[t++] = v;
                    double Lmax = dir_len[e] + rvdw[v];
                    while (h < t) {
                        int x = bfs_q[h++];
                        double dx = dcov ? (dcov[(size_t)u * sn + (size_t)x] + rvdw[x]) : (1.5 * g->dist[(size_t)u * sn + (size_t)x] + rvdw[x]);
                        if (dx > Lmax) Lmax = dx;
                        for (int ex = g->adj_off[x]; ex < g->adj_off[x + 1]; ex++) {
                            int y = g->adj_to[ex];
                            if (!vis[y] && !is_ring[y]) { vis[y] = 1; bfs_q[t++] = y; }
                        }
                    }
                    double B1 = rvdw[v] * (1.0 + 0.15 * (double)(g->deg[v] - 1));
                    if (n_sub < sub_cap) { sub_L[n_sub] = Lmax; sub_B1[n_sub] = B1; n_sub++; }
                }
            }
        }

        const double sphere_v = (4.0 / 3.0) * 3.141592653589793 * 3.5 * 3.5 * 3.5;
        double het_s = 0.0, het_s2 = 0.0, lp_s = 0.0;
        int het_n = 0, lp_n = 0;
        for (int i = 0; i < n; i++) {
            double bur = 0.0;
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                double d = dcov ? dcov[(size_t)i * sn + (size_t)j] : 1.5 * g->dist[(size_t)i * sn + (size_t)j];
                if (d > 0.0 && d <= 3.5) bur += vdw[j] * (1.0 - 0.18 * d);
            }
            double pct = fmin(1.0, bur / sphere_v);
            vbur_a[i] = pct;
            if (mol->atoms[g->h2a[i]].element != ELEM_C) { het_s += pct; het_s2 += pct * pct; het_n++; }
            if (lp_d[i] > 0.5) { lp_s += pct; lp_n++; }
            tmp_d[i] = rfrac[i] * vdw[i];
        }

        /* Strictly order-invariant diametric half-volume asymmetry (averaged over all tied diametric pairs) */
        double dmax = -1.0;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            double d = dcov ? dcov[(size_t)i * sn + (size_t)j] : (double)g->dist[(size_t)i * sn + (size_t)j];
            if (d > dmax) dmax = d;
        }
        double asym_s = 0.0; int asym_n = 0;
        if (dcov && dmax > 0.1) {
            for (int p1 = 0; p1 < n; p1++) for (int p2 = p1 + 1; p2 < n; p2++) {
                if (dcov[(size_t)p1 * sn + (size_t)p2] >= dmax - 1e-6) {
                    double v1 = 0.0, v2 = 0.0;
                    for (int i = 0; i < n; i++) {
                        double d1 = dcov[(size_t)p1 * sn + (size_t)i], d2 = dcov[(size_t)p2 * sn + (size_t)i];
                        if (d1 < d2 - 1e-6) v1 += vdw[i];
                        else if (d2 < d1 - 1e-6) v2 += vdw[i];
                    }
                    if (v1 + v2 > 1e-6) { asym_s += fabs(v1 - v2) / (v1 + v2); asym_n++; }
                }
            }
        }

        double mu, sd, sk;
        values[QCP_SterCone_HalfVolAsym].d = (asym_n > 0) ? qcp_clean(asym_s / asym_n) : 0.0;
        qcp_stats(tmp_d, n, &mu, &sd, &sk);
        values[QCP_SterCone_RadVolSkew].d  = qcp_clean(sk);
        if (sub_L && sub_B1) {
            qcp_stats(sub_L, n_sub, &mu, &sd, &sk);
            values[QCP_SterCone_L_Skew].d    = qcp_clean(sk);
            qcp_stats(sub_B1, n_sub, &mu, &sd, &sk);
            values[QCP_SterCone_Bmin_Mean].d = qcp_clean(mu);
            values[QCP_SterCone_Bmin_Std].d  = qcp_clean(sd);
            if (sub_L != stack_sub) free(sub_L);
        }
        values[QCP_SterCone_Vbur_AllGini].d = qcp_clean(qcp_gini(vbur_a, n));
        values[QCP_SterCone_Vbur_LPMean].d  = (lp_n > 0) ? qcp_clean(lp_s / lp_n) : 0.0;
        double hm = (het_n > 0) ? (het_s / het_n) : 0.0;
        double hv = (het_n > 1) ? (het_s2 / het_n - hm * hm) : 0.0;
        values[QCP_SterCone_Vbur_HetStd].d  = qcp_clean(hv > 0.0 ? sqrt(hv) : 0.0);
    }

    /* =========================================================================
     * 8. DipVSEPR_ (7 Champions, NEON London C6 Kernel)
     * ========================================================================= */
    {
        double sum_bond_mu = 0.0, sum_vec_mu = 0.0;
        double mu_rim = 0.0, mu_core = 0.0, cm_rim = 0.0, cm_core = 0.0;
        double c6_rim = 0.0, c6_core = 0.0;
        double mrg_num = 0.0, mrg_den = 0.0, d3_al = 0.0;
        int n_r = 0, n_c = 0, d3_n = 0;

        for (int i = 0; i < n; i++) {
            double bmu[12]; int k = 0;
            double cos_th = cos(th_vsepr[i] * (3.141592653589793 / 180.0));
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1] && k < 12; e++) {
                int j = g->adj_to[e];
                double bm = ((en[j] >= en[i]) ? 1.0 : -1.0) * dir_ion[e] * dir_len[e];
                bmu[k++] = bm; sum_bond_mu += fabs(bm);
            }
            if (nh_arr[i] > 0) {
                double dchi_h = fabs(en[i] - 2.20);
                double f_h = 1.0 - exp(-0.25 * dchi_h * dchi_h);
                double bm_h = ((2.20 >= en[i]) ? 1.0 : -1.0) * f_h * (rcov[i] + 0.31);
                for (int h = 0; h < nh_arr[i] && k < 12; h++) { bmu[k++] = bm_h; sum_bond_mu += fabs(bm_h); }
            }
            double mag2 = 0.0;
            for (int a = 0; a < k; a++) {
                mag2 += bmu[a] * bmu[a];
                for (int b = a + 1; b < k; b++) mag2 += 2.0 * cos_th * bmu[a] * bmu[b];
            }
            double lmu = (mag2 > 0.0) ? sqrt(mag2) : 0.0;
            loc_mu[i]  = lmu;
            sum_vec_mu += lmu;
            cm_dens[i] = polz[i] / vdw[i];
            mrg_num += lmu * rfrac[i] * rfrac[i]; mrg_den += lmu;

            double c6i = dcov ? qcp_c6_row(dcov + (size_t)i * sn, ie, polz, i, n) : 0.0;
            if (rfrac[i] >= 0.65) { mu_rim += lmu; cm_rim += cm_dens[i]; c6_rim += c6i; n_r++; }
            else if (rfrac[i] <= 0.50) { mu_core += lmu; cm_core += cm_dens[i]; c6_core += c6i; n_c++; }
        }
        for (int i = 0; i < n; i++) {
            const int16_t* dr = g->dist + (size_t)i * sn;
            for (int j = i + 1; j < n; j++) if (dr[j] == 3) { d3_al += loc_mu[i] * loc_mu[j]; d3_n++; }
        }
        values[QCP_DipVSEPR_MuRg_Norm].d     = (mrg_den > 1e-9) ? qcp_clean(sqrt(mrg_num / mrg_den)) : 0.0;
        values[QCP_DipVSEPR_C6_RimDiff].d    = (n_r > 0 && n_c > 0) ? qcp_clean(c6_rim / n_r - c6_core / n_c) : 0.0;
        values[QCP_DipVSEPR_CancelRatio].d   = (sum_bond_mu > 1e-9) ? qcp_clean(sum_vec_mu / sum_bond_mu) : 0.0;
        values[QCP_DipVSEPR_Dip3Hop_Align].d = (d3_n > 0) ? qcp_clean(d3_al / d3_n) : 0.0;
        values[QCP_DipVSEPR_CM_RimDiff].d    = (n_r > 0 && n_c > 0) ? qcp_clean(cm_rim / n_r - cm_core / n_c) : 0.0;
        values[QCP_DipVSEPR_Assort].d        = qcp_clean(qcp_assort(g, loc_mu));
        values[QCP_DipVSEPR_RimDiff].d       = (n_r > 0 && n_c > 0) ? qcp_clean(mu_rim / n_r - mu_core / n_c) : 0.0;
    }

    /* =========================================================================
     * 9. GordyVib_ (4 Champions)
     * ========================================================================= */
    {
        double k_ring = 0.0, k_acyc = 0.0, stiff_core = 0.0;
        int n_kr = 0, n_ka = 0, stiff_n = 0;
        for (int u = 0; u < n; u++) {
            double ks = 0.0; int kc = 0;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                double kv = dir_k[e];
                ks += kv; kc++;
                if (u < v) {
                    if (er_size[e] > 0) { k_ring += kv; n_kr++; }
                    else               { k_acyc += kv; n_ka++; }
                }
            }
            tmp_d[u] = (kc > 0) ? (ks / kc) : 0.0;
            double the = sqrt(fmax(0.0, ks / mass[u]));
            if (the > 0.9) { stiff_n++; if (rfrac[u] <= 0.50) stiff_core += 1.0; }
        }
        double mu, sd, sk;
        qcp_stats(ek_undir, e_und, &mu, &sd, &sk);
        values[QCP_GordyVib_K_Assort].d       = qcp_clean(qcp_assort(g, tmp_d));
        values[QCP_GordyVib_StiffCore_Frac].d = (stiff_n > 0) ? qcp_clean(stiff_core / stiff_n) : 0.0;
        values[QCP_GordyVib_K_RingRatio].d    = (n_kr > 0 && n_ka > 0) ? qcp_clean((k_ring / n_kr) / fmax(k_acyc / n_ka, 0.1)) : 1.0;
        values[QCP_GordyVib_K_Skew].d         = qcp_clean(sk);
    }

    /* =========================================================================
     * 10. ChemSite_ (9 Champions)
     * ========================================================================= */
    {
        int ph_cnt = 0, ph_rim = 0;
        for (int i = 0; i < n; i++) {
            double lp_pos = 0.0;
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                int j = g->adj_to[e];
                if (en[j] > en[i]) lp_pos += dir_ion[e] * g->adj_bo[e];
            }
            lewis_p[i] = lp_pos;
            double open_el = lp_pos / (1.0 + 0.25 * omega_t[i]);
            double nuc = (lp_d[i] > 0.5) ? (lp_d[i] * (12.0 / ie[i]) / (1.0 + 0.25 * omega_t[i])) : 0.0;

            const int16_t* dr = g->dist + (size_t)i * sn;
            double ic = 0.0;
            for (int j = 0; j < n; j++) {
                int d = dr[j];
                if (d == 1) ic += (en[j] - 2.55);
                else if (d == 2) ic += 0.45 * (en[j] - 2.55);
                else if (d == 3) ic += 0.20 * (en[j] - 2.55);
            }
            ind3[i] = ic;

            double ph = 0.0;
            if (nh_arr[i] > 0) {
                ph = (en[i] - 2.20) + 0.25 * ic;
                if (ph > 0.35) {
                    ph_arr[ph_cnt++] = ph;
                    if (rfrac[i] >= 0.65) ph_rim++;
                } else ph = 0.0;
            }
            hotspot[i] = open_el + nuc + ph;
        }
        double mu, sd, sk;
        qcp_stats(ph_arr, ph_cnt, &mu, &sd, &sk);
        values[QCP_ChemSite_ProtH_Mean].d      = qcp_clean(mu);
        values[QCP_ChemSite_ProtH_Std].d       = qcp_clean(sd);
        values[QCP_ChemSite_ProtH_Skew].d      = qcp_clean(sk);
        values[QCP_ChemSite_ProtH_CountFrac].d = qcp_clean((double)ph_cnt / n);
        values[QCP_ChemSite_ProtH_RimFrac].d   = (ph_cnt > 0) ? qcp_clean((double)ph_rim / ph_cnt) : 0.0;

        qcp_stats(ind3, n, &mu, &sd, &sk);
        values[QCP_ChemSite_Ind3_Assort].d     = qcp_clean(qcp_assort(g, ind3));
        values[QCP_ChemSite_Ind3_Skew].d       = qcp_clean(sk);
        qcp_stats(lewis_p, n, &mu, &sd, &sk);
        values[QCP_ChemSite_LewisPos_Skew].d   = qcp_clean(sk);
        values[QCP_ChemSite_Hotspot_Gini].d    = qcp_clean(qcp_gini(hotspot, n));
    }

    if (dcov && dcov != stack_dcov) free(dcov);
    if (db != stack_d) free(db);
    if (ib != stack_i) free(ib);
    if (eb != stack_e) free(eb);
    if (er_size != stack_er) free(er_size);
    return NUM_QSAR_CHEMPHYS_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_chemphys_all, NUM_QSAR_CHEMPHYS_DESCRIPTORS)

#define QSAR_CHEMPHYS_LIST(X) \
    /* 1. VSEPR_ (5) */ \
    X(VSEPR_TolmanOmega_Mean,     DESC_CATEGORY_STERIC,     "Mean VSEPR Tolman solid-angle steric crowding per atom") \
    X(VSEPR_BentS_EdgeDiffMean,   DESC_CATEGORY_ELECTRONIC, "Mean Bent-rule s-character jump across covalent bonds") \
    X(VSEPR_BentS_Skew,           DESC_CATEGORY_ELECTRONIC, "Skewness of Bent-rule hybrid s-character across atoms") \
    X(VSEPR_TolmanOmega_RimDiff,  DESC_CATEGORY_STERIC,     "Outer-rim minus inner-core VSEPR Tolman cone crowding") \
    X(VSEPR_SN_Trans43_Frac,      DESC_CATEGORY_STERIC,     "Fraction of bonds bridging VSEPR steric number 4 and 3") \
    /* 2. Strain_ (2) */ \
    X(Strain_Baeyer_CoreRimDiff,  DESC_CATEGORY_ENERGETIC,  "Core minus rim Baeyer ring angle strain energy (kcal/mol)") \
    X(Strain_Baeyer_Gini,         DESC_CATEGORY_ENERGETIC,  "Gini concentration of Baeyer ring angle strain across atoms") \
    /* 3. NBO_ (5) */ \
    X(NBO_AcceptorShield_Mean,    DESC_CATEGORY_STERIC,     "Mean Tolman steric shielding of NBO n->sigma*/pi* acceptors") \
    X(NBO_NPiStar_Dens,           DESC_CATEGORY_ELECTRONIC, "Density of lone-pair n->pi* stereoelectronic delocalizations") \
    X(NBO_VicLP_Dens,             DESC_CATEGORY_ELECTRONIC, "Density of vicinal (d=3) lone-pair stereoelectronic pairs") \
    X(NBO_NPiStar_Mean,           DESC_CATEGORY_ENERGETIC,  "Mean 2nd-order NBO n->pi* perturbation stabilization energy") \
    X(NBO_CrossConj_Dens,         DESC_CATEGORY_ELECTRONIC, "Density of cross-conjugated branched sp2 pi junctions") \
    /* 4. HSAB_ (2) */ \
    X(HSAB_Omega_RimDiff,         DESC_CATEGORY_ELECTRONIC, "Outer-rim minus inner-core Parr DFT electrophilicity omega") \
    X(HSAB_EE_ChargeSkew,         DESC_CATEGORY_ELECTRONIC, "Skewness of NEON Pearson-HSAB equalized atomic charges") \
    /* 5. CovMet_ (4) */ \
    X(CovMet_MassPerAngstrom,     DESC_CATEGORY_STERIC,     "Linear mass density along Schomaker-Stevenson metric diameter") \
    X(CovMet_Contraction_Mean,    DESC_CATEGORY_STERIC,     "Mean Pauling-Schomaker-Stevenson covalent bond contraction") \
    X(CovMet_BondLen_Assort,      DESC_CATEGORY_STERIC,     "Edge-level assortativity of covalent bond lengths (Angstroms)") \
    X(CovMet_Ion_ClusterFrac,     DESC_CATEGORY_ELECTRONIC, "Fraction of atoms clustering >=2 Pauling-ionic bonds") \
    /* 6. PiCirc_ (4) */ \
    X(PiCirc_IslandSpanA_Mean,    DESC_CATEGORY_STERIC,     "Mean Angstrom metric span of conjugated pi-electron islands") \
    X(PiCirc_PiCoreRimDiff,       DESC_CATEGORY_ELECTRONIC, "Core minus outer-rim conjugated pi-system occupancy") \
    X(PiCirc_IslandDens,          DESC_CATEGORY_ELECTRONIC, "Number of disconnected conjugated pi-islands per heavy atom") \
    X(PiCirc_ClarSextet_Frac,     DESC_CATEGORY_ELECTRONIC, "Fraction of pi-system atoms embedded in 6-ring Clar sextets") \
    /* 7. SterCone_ (8) */ \
    X(SterCone_HalfVolAsym,       DESC_CATEGORY_STERIC,     "Volume asymmetry across diametric principal molecular halves") \
    X(SterCone_RadVolSkew,        DESC_CATEGORY_STERIC,     "Skewness of radial-weighted atomic vdW volume distribution") \
    X(SterCone_L_Skew,            DESC_CATEGORY_STERIC,     "Skewness of 2D Verloop Sterimol substituent reach L (Angstroms)") \
    X(SterCone_Vbur_AllGini,      DESC_CATEGORY_STERIC,     "Gini inequality of SambVca 3.5A buried volume %V_bur") \
    X(SterCone_Vbur_LPMean,       DESC_CATEGORY_STERIC,     "Mean SambVca 3.5A buried volume %V_bur around lone-pair atoms") \
    X(SterCone_Bmin_Mean,         DESC_CATEGORY_STERIC,     "Mean 2D Sterimol neck width B1 across exocyclic substituents") \
    X(SterCone_Bmin_Std,          DESC_CATEGORY_STERIC,     "Std of 2D Sterimol neck width B1 across exocyclic substituents") \
    X(SterCone_Vbur_HetStd,       DESC_CATEGORY_STERIC,     "Std of SambVca 3.5A buried volume %V_bur across heteroatoms") \
    /* 8. DipVSEPR_ (7) */ \
    X(DipVSEPR_MuRg_Norm,         DESC_CATEGORY_ELECTRONIC, "Normalized radius of gyration of VSEPR vector-summed dipoles") \
    X(DipVSEPR_C6_RimDiff,        DESC_CATEGORY_ENERGETIC,  "Rim minus core NEON London C6 dispersion cohesion per atom") \
    X(DipVSEPR_CancelRatio,       DESC_CATEGORY_ELECTRONIC, "VSEPR local vector-dipole retention vs scalar bond-dipole sum") \
    X(DipVSEPR_Dip3Hop_Align,     DESC_CATEGORY_ELECTRONIC, "Mean 3-hop product coupling of VSEPR local atomic dipoles") \
    X(DipVSEPR_CM_RimDiff,        DESC_CATEGORY_ELECTRONIC, "Outer-rim minus inner-core Clausius-Mossotti polarizability") \
    X(DipVSEPR_Assort,            DESC_CATEGORY_ELECTRONIC, "Edge-level assortativity of VSEPR local atomic dipoles") \
    X(DipVSEPR_RimDiff,           DESC_CATEGORY_ELECTRONIC, "Outer-rim minus inner-core VSEPR local atomic dipole magnitude") \
    /* 9. GordyVib_ (4) */ \
    X(GordyVib_K_Assort,          DESC_CATEGORY_ENERGETIC,  "Edge-level assortativity of Gordy spectroscopic force constants") \
    X(GordyVib_StiffCore_Frac,    DESC_CATEGORY_ENERGETIC,  "Inner-core fraction of high-Einstein-temperature stiff atoms") \
    X(GordyVib_K_RingRatio,       DESC_CATEGORY_ENERGETIC,  "Ratio of cyclic to acyclic Gordy bond force constants") \
    X(GordyVib_K_Skew,            DESC_CATEGORY_ENERGETIC,  "Skewness of Gordy spectroscopic bond force constants") \
    /* 10. ChemSite_ (9) */ \
    X(ChemSite_ProtH_Std,         DESC_CATEGORY_ELECTRONIC, "Std of pure Pauling-EN protic X-H acidity spectrum") \
    X(ChemSite_Ind3_Assort,       DESC_CATEGORY_ELECTRONIC, "Edge-level assortativity of 3-hop pure Pauling inductive field") \
    X(ChemSite_Hotspot_Gini,      DESC_CATEGORY_ELECTRONIC, "Gini concentration of unified electrophile/nucleophile hotspots") \
    X(ChemSite_ProtH_Mean,        DESC_CATEGORY_ELECTRONIC, "Mean pure Pauling-EN protic X-H donor acidity") \
    X(ChemSite_ProtH_CountFrac,   DESC_CATEGORY_PROPERTIES, "Fraction of heavy atoms bearing Pauling-activated protic H") \
    X(ChemSite_Ind3_Skew,         DESC_CATEGORY_ELECTRONIC, "Skewness of 3-hop pure Pauling inductive cascade field") \
    X(ChemSite_LewisPos_Skew,     DESC_CATEGORY_ELECTRONIC, "Skewness of Pauling-ionic Lewis acid delta+ deficiency") \
    X(ChemSite_ProtH_Skew,        DESC_CATEGORY_ELECTRONIC, "Skewness of pure Pauling-EN protic X-H acidity spectrum") \
    X(ChemSite_ProtH_RimFrac,     DESC_CATEGORY_STERIC,     "Outer-rim fraction of Pauling-activated protic X-H donors")

#define DEFINE_QCP_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QCP_##key, value); \
}
QSAR_CHEMPHYS_LIST(DEFINE_QCP_FN)

void descriptors_register_qsar_chemphys(void) {
#define DEFINE_QCP_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_CHEMPHYS_LIST(DEFINE_QCP_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_CHEMPHYS_DESCRIPTORS,
                   "Missing QSAR chemphys descriptor definition");
    for (int i = 0; i < NUM_QSAR_CHEMPHYS_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
