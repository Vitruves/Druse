/* SIMD NEON-native universal QSAR/QSPR descriptors (64 descriptors).
 *
 * Four complementary, first-principles families designed for dense vector
 * execution (ARM NEON float64x2_t with exact scalar fallback) and zero-cost
 * cache sharing (reusing fast_graph_t->dist, gasteiger_charges, wc_atom_type,
 * distance_stats->estate, labute_atom_area, and ertl_tpsa):
 *
 *  1. 2D Topological Radial Distribution Functions (RDF-2D, 20):
 *     Hemmer-Steinhauer-Gasteiger Gaussian shells at R in {1.5, 2.5, 3.5, 4.5, 5.5}
 *     (beta = 2.0) for unweighted, Gasteiger charge, Crippen LogP, and polarizability.
 *
 *  2. Centered Topological Cross-Correlations (CrossCorr, 16):
 *     Mean centered cross-covariances across 4 orthogonal property pairs:
 *     (LogP x TPSA), (Charge x Polarizability), (Charge x LogP), (E-State x LabuteArea)
 *     at topological lags 1, 2, 3, and pharmacophore shell 4..6.
 *
 *  3. Multiscale Graph Diffusion & Band-Pass Wavelet Fields (16):
 *     Normalized Laplacian Dirichlet smoothness, 2-step & 4-step symmetric
 *     normalized diffusion retention (P = D^-1/2 A D^-1/2), and graph-wavelet
 *     band-pass energy ||(P - P^3) x|| / ||x|| across (Charge, LogP, E-State, EN).
 *
 *  4. Topological Electrostatics, Screened Yukawa, Dispersion & 2D Moments (12):
 *     Coulomb (total/attractive/repulsive), Yukawa screened energy (kappa=0.5),
 *     charge span, topological dipole moment, lipophilic & polar 2D moments,
 *     London dispersion (alpha_i alpha_j / d^3), Harary charge/LogP gradients,
 *     and Debye charge-induced-dipole energy ((q_i^2 alpha_j + q_j^2 alpha_i)/d^2).
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cache.h"
#include "charges.h"
#include "chemistry.h"
#include "crippen.h"
#include "distances.h"
#include "fast_linalg.h"
#include "properties.h"

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_SIMD_DISABLE_NEON)
#include <arm_neon.h>
#define QSIMD_HAVE_NEON 1
#else
#define QSIMD_HAVE_NEON 0
#endif

#define QSIMD_MAX_RDF_DIST 12
#define QSIMD_TBL_MAX      128
#define QSIMD_STACK_ATOMS  128

enum {
    /* 1. RDF-2D (20) */
    QS_RDF2D_u_15 = 0, QS_RDF2D_u_25, QS_RDF2D_u_35, QS_RDF2D_u_45, QS_RDF2D_u_55,
    QS_RDF2D_q_15,     QS_RDF2D_q_25, QS_RDF2D_q_35, QS_RDF2D_q_45, QS_RDF2D_q_55,
    QS_RDF2D_l_15,     QS_RDF2D_l_25, QS_RDF2D_l_35, QS_RDF2D_l_45, QS_RDF2D_l_55,
    QS_RDF2D_p_15,     QS_RDF2D_p_25, QS_RDF2D_p_35, QS_RDF2D_p_45, QS_RDF2D_p_55,

    /* 2. Cross-Correlations (16) */
    QS_CrossCorr_LP_1, QS_CrossCorr_LP_2, QS_CrossCorr_LP_3, QS_CrossCorr_LP_46,
    QS_CrossCorr_QP_1, QS_CrossCorr_QP_2, QS_CrossCorr_QP_3, QS_CrossCorr_QP_46,
    QS_CrossCorr_QL_1, QS_CrossCorr_QL_2, QS_CrossCorr_QL_3, QS_CrossCorr_QL_46,
    QS_CrossCorr_ES_1, QS_CrossCorr_ES_2, QS_CrossCorr_ES_3, QS_CrossCorr_ES_46,

    /* 3. Multiscale Graph Diffusion & Wavelet Fields (16) */
    QS_FieldDirichlet_Q, QS_FieldDirichlet_LogP, QS_FieldDirichlet_EState, QS_FieldDirichlet_EN,
    QS_DiffRetain2_Q,    QS_DiffRetain2_LogP,    QS_DiffRetain2_EState,    QS_DiffRetain2_EN,
    QS_DiffRetain4_Q,    QS_DiffRetain4_LogP,    QS_DiffRetain4_EState,    QS_DiffRetain4_EN,
    QS_WaveletBand_Q,    QS_WaveletBand_LogP,    QS_WaveletBand_EState,    QS_WaveletBand_EN,

    /* 4. Topological Electrostatics, Dispersion & 2D Moments (12) */
    QS_TopoCoulomb_Total,
    QS_TopoCoulomb_Attr,
    QS_TopoCoulomb_Repul,
    QS_TopoYukawa_Energy,
    QS_TopoChargeSpan,
    QS_TopoDipoleMoment,
    QS_TopoLipophilicMoment,
    QS_TopoPolarMoment,
    QS_TopoLondon_Disp,
    QS_TopoHarary_Charge,
    QS_TopoHarary_LogP,
    QS_TopoDebye_Ind,

    NUM_QSAR_SIMD_DESCRIPTORS
};

/* Precomputed distance kernel tables (initialized once, read-only thereafter).
 * inv1_yuk packs {1/d, exp(-0.5*d)/d} in 16 bytes so NEON loads both in a single
 * vld1q_f64 and derives inv2, inv3, d1, d2 in registers without extra memory traffic. */
typedef struct {
    double rdf_k[QSIMD_MAX_RDF_DIST + 1][5];
    double inv1_yuk[QSIMD_TBL_MAX][2];
    bool initialized;
} qsimd_tables_t;

static _Thread_local qsimd_tables_t g_tables;

static void qsimd_ensure_tables(void) {
    if (g_tables.initialized) return;
    static const double radii[5] = {1.5, 2.5, 3.5, 4.5, 5.5};
    memset(&g_tables, 0, sizeof(g_tables));
    for (int d = 1; d <= QSIMD_MAX_RDF_DIST; d++) {
        for (int k = 0; k < 5; k++) {
            double diff = (double)d - radii[k];
            g_tables.rdf_k[d][k] = exp(-2.0 * diff * diff);
        }
    }
    /* Slot 0 stays {0.0, 0.0} so disconnected pairs (d <= 0 -> idx 0) contribute 0. */
    for (int d = 1; d < QSIMD_TBL_MAX; d++) {
        double dd = (double)d;
        double inv = 1.0 / dd;
        g_tables.inv1_yuk[d][0] = inv;
        g_tables.inv1_yuk[d][1] = exp(-0.5 * dd) * inv;
    }
    g_tables.initialized = true;
}

/* One sparse symmetric normalized diffusion step: out = D^-1/2 A D^-1/2 in
 * on 4 packed physicochemical signals per heavy atom. */
static void diffuse_step_4(const fast_graph_t* g, const double* restrict inv_sqrt_deg,
                           const double* restrict in4, double* restrict scaled4,
                           double* restrict out4) {
    const int n = g->n;
    for (int i = 0; i < n; i++) {
        double r = inv_sqrt_deg[i];
        const double* src = in4 + (size_t)i * 4;
        double* dst = scaled4 + (size_t)i * 4;
#if QSIMD_HAVE_NEON
        float64x2_t vr = vdupq_n_f64(r);
        vst1q_f64(dst,     vmulq_f64(vld1q_f64(src),     vr));
        vst1q_f64(dst + 2, vmulq_f64(vld1q_f64(src + 2), vr));
#else
        dst[0] = src[0] * r;
        dst[1] = src[1] * r;
        dst[2] = src[2] * r;
        dst[3] = src[3] * r;
#endif
    }
    const int* adj_off = g->adj_off;
    const int* adj_to  = g->adj_to;
    for (int u = 0; u < n; u++) {
        int e0 = adj_off[u], e1 = adj_off[u + 1];
        double ru = inv_sqrt_deg[u];
        double* dst = out4 + (size_t)u * 4;
#if QSIMD_HAVE_NEON
        float64x2_t s0 = vdupq_n_f64(0.0);
        float64x2_t s1 = vdupq_n_f64(0.0);
        for (int e = e0; e < e1; e++) {
            const double* sv = scaled4 + (size_t)adj_to[e] * 4;
            s0 = vaddq_f64(s0, vld1q_f64(sv));
            s1 = vaddq_f64(s1, vld1q_f64(sv + 2));
        }
        float64x2_t vru = vdupq_n_f64(ru);
        vst1q_f64(dst,     vmulq_f64(s0, vru));
        vst1q_f64(dst + 2, vmulq_f64(s1, vru));
#else
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int e = e0; e < e1; e++) {
            const double* sv = scaled4 + (size_t)adj_to[e] * 4;
            s0 += sv[0]; s1 += sv[1]; s2 += sv[2]; s3 += sv[3];
        }
        dst[0] = s0 * ru;
        dst[1] = s1 * ru;
        dst[2] = s2 * ru;
        dst[3] = s3 * ru;
#endif
    }
}

static void vec4_norm2(const double* restrict x4, int n, double out[4]) {
#if QSIMD_HAVE_NEON
    float64x2_t a0 = vdupq_n_f64(0.0);
    float64x2_t a1 = vdupq_n_f64(0.0);
    for (int i = 0; i < n; i++) {
        const double* p = x4 + (size_t)i * 4;
        float64x2_t v0 = vld1q_f64(p);
        float64x2_t v1 = vld1q_f64(p + 2);
        a0 = vfmaq_f64(a0, v0, v0);
        a1 = vfmaq_f64(a1, v1, v1);
    }
    vst1q_f64(out,     a0);
    vst1q_f64(out + 2, a1);
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int i = 0; i < n; i++) {
        const double* p = x4 + (size_t)i * 4;
        s0 += p[0] * p[0];
        s1 += p[1] * p[1];
        s2 += p[2] * p[2];
        s3 += p[3] * p[3];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

static void vec4_diff_norm2(const double* restrict a4, const double* restrict b4,
                            int n, double out[4]) {
#if QSIMD_HAVE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (int i = 0; i < n; i++) {
        const double* pa = a4 + (size_t)i * 4;
        const double* pb = b4 + (size_t)i * 4;
        float64x2_t d0 = vsubq_f64(vld1q_f64(pa),     vld1q_f64(pb));
        float64x2_t d1 = vsubq_f64(vld1q_f64(pa + 2), vld1q_f64(pb + 2));
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
    }
    vst1q_f64(out,     acc0);
    vst1q_f64(out + 2, acc1);
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int i = 0; i < n; i++) {
        const double* pa = a4 + (size_t)i * 4;
        const double* pb = b4 + (size_t)i * 4;
        double d0 = pa[0] - pb[0], d1 = pa[1] - pb[1];
        double d2 = pa[2] - pb[2], d3 = pa[3] - pb[3];
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

static int compute_qsar_simd_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    memset(values, 0, NUM_QSAR_SIMD_DESCRIPTORS * sizeof(*values));

    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return -1;
    const int n = g->n;
    if (n <= 0) return NUM_QSAR_SIMD_DESCRIPTORS;

    const double* charges = gasteiger_charges(mol);
    const distance_stats_t* dstats = distance_stats(mol);
    if (!charges || !dstats) return -1;
    if (!fast_graph_ensure_bfs(g)) return -1;

    qsimd_ensure_tables();

    /* Single contiguous work buffer (stack for <= 128 heavy atoms, heap above).
     * Per atom: 8 scalar SoA arrays (q, q2, lp, tp, pol, en, es, ar, inv_sqrt_deg) = 9 doubles,
     *           3 packed 4-wide arrays (w_rdf, cc_a, cc_b) = 12 doubles,
     *           5 diffusion buffers (x0, x1, x2, x3, x4, xs) = 24 doubles -> 45 doubles/atom. */
    const size_t stride = (size_t)n;
    const size_t total_doubles = stride * 45u;
    double stack_buf[QSIMD_STACK_ATOMS * 45];
    double* buf = (n <= QSIMD_STACK_ATOMS) ? stack_buf : malloc(total_doubles * sizeof(double));
    if (!buf) return -1;

    double* q      = buf + stride * 0;
    double* q2     = buf + stride * 1;
    double* lp     = buf + stride * 2;
    double* tp     = buf + stride * 3;
    double* pol    = buf + stride * 4;
    double* en     = buf + stride * 5;
    double* es     = buf + stride * 6;
    double* ar     = buf + stride * 7;
    double* rdeg   = buf + stride * 8;
    double* w_rdf  = buf + stride * 9;   /* n * 4 */
    double* cc_a   = buf + stride * 13;  /* n * 4 */
    double* cc_b   = buf + stride * 17;  /* n * 4 */
    double* x0     = buf + stride * 21;  /* n * 4 */
    double* x1     = buf + stride * 25;  /* n * 4 */
    double* x2     = buf + stride * 29;  /* n * 4 */
    double* x3     = buf + stride * 33;  /* n * 4 */
    double* x4     = buf + stride * 37;  /* n * 4 */
    double* xs     = buf + stride * 41;  /* n * 4 */

    double sum_q = 0.0, sum_lp = 0.0, sum_tp = 0.0, sum_pol = 0.0;
    double sum_en = 0.0, sum_es = 0.0, sum_ar = 0.0;

    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);
        double qi   = charges[ai];
        double lpi  = wc_contributions[wc_atom_type(mol, a)].logp;
        double tpi  = ertl_tpsa(mol, a);
        double poli = ep->polz;
        double eni  = ep->sanderson;
        double esi  = dstats->estate[ai];
        double ari  = labute_atom_area(mol, a, NULL);

        q[i]    = qi;
        q2[i]   = qi * qi;
        lp[i]   = lpi;
        tp[i]   = tpi;
        pol[i]  = poli;
        en[i]   = eni;
        es[i]   = esi;
        ar[i]   = ari;
        rdeg[i] = g->deg[i] > 0 ? 1.0 / sqrt((double)g->deg[i]) : 0.0;

        double* wr = w_rdf + (size_t)i * 4;
        wr[0] = 1.0;
        wr[1] = qi;
        wr[2] = lpi;
        wr[3] = poli;

        sum_q   += qi;
        sum_lp  += lpi;
        sum_tp  += tpi;
        sum_pol += poli;
        sum_en  += eni;
        sum_es  += esi;
        sum_ar  += ari;
    }

    double inv_n = 1.0 / (double)n;
    double mu_q   = sum_q   * inv_n;
    double mu_lp  = sum_lp  * inv_n;
    double mu_tp  = sum_tp  * inv_n;
    double mu_pol = sum_pol * inv_n;
    double mu_en  = sum_en  * inv_n;
    double mu_es  = sum_es  * inv_n;
    double mu_ar  = sum_ar  * inv_n;

    for (int i = 0; i < n; i++) {
        double dq   = q[i]   - mu_q;
        double dlp  = lp[i]  - mu_lp;
        double dtp  = tp[i]  - mu_tp;
        double dpol = pol[i] - mu_pol;
        double den  = en[i]  - mu_en;
        double des  = es[i]  - mu_es;
        double dar  = ar[i]  - mu_ar;

        /* Cross-correlation factor packs:
         * (cc_a[i] * cc_b[j] + cc_b[i] * cc_a[j]) gives [LP, QP, QL, ES] in 4 lanes. */
        double* ca = cc_a + (size_t)i * 4;
        double* cb = cc_b + (size_t)i * 4;
        ca[0] = dlp;  cb[0] = dtp;
        ca[1] = dq;   cb[1] = dpol;
        ca[2] = dq;   cb[2] = dlp;
        ca[3] = des;  cb[3] = dar;

        /* Centered diffusion signal pack: [Q, LogP, EState, EN]. */
        double* px = x0 + (size_t)i * 4;
        px[0] = dq;
        px[1] = dlp;
        px[2] = des;
        px[3] = den;
    }

    /* ========================================================================
     * Family 3: Multiscale Graph Diffusion & Wavelet Fields (O(M) NEON SpMV)
     * ======================================================================== */
    double norm0_sq[4];
    vec4_norm2(x0, n, norm0_sq);

    /* Dirichlet smoothness: sum_{(u,v) in E} (x_u - x_v)^2 / ||x||^2 */
    double dir_num[4] = {0.0, 0.0, 0.0, 0.0};
    {
        const int* adj_off = g->adj_off;
        const int* adj_to  = g->adj_to;
#if QSIMD_HAVE_NEON
        float64x2_t dacc0 = vdupq_n_f64(0.0);
        float64x2_t dacc1 = vdupq_n_f64(0.0);
        for (int u = 0; u < n; u++) {
            const double* pu = x0 + (size_t)u * 4;
            float64x2_t xu0 = vld1q_f64(pu);
            float64x2_t xu1 = vld1q_f64(pu + 2);
            int e0 = adj_off[u], e1 = adj_off[u + 1];
            for (int e = e0; e < e1; e++) {
                int v = adj_to[e];
                if (v <= u) continue;
                const double* pv = x0 + (size_t)v * 4;
                float64x2_t df0 = vsubq_f64(xu0, vld1q_f64(pv));
                float64x2_t df1 = vsubq_f64(xu1, vld1q_f64(pv + 2));
                dacc0 = vfmaq_f64(dacc0, df0, df0);
                dacc1 = vfmaq_f64(dacc1, df1, df1);
            }
        }
        vst1q_f64(dir_num,     dacc0);
        vst1q_f64(dir_num + 2, dacc1);
#else
        for (int u = 0; u < n; u++) {
            const double* pu = x0 + (size_t)u * 4;
            int e0 = adj_off[u], e1 = adj_off[u + 1];
            for (int e = e0; e < e1; e++) {
                int v = adj_to[e];
                if (v <= u) continue;
                const double* pv = x0 + (size_t)v * 4;
                for (int c = 0; c < 4; c++) {
                    double df = pu[c] - pv[c];
                    dir_num[c] += df * df;
                }
            }
        }
#endif
    }

    diffuse_step_4(g, rdeg, x0, xs, x1);
    diffuse_step_4(g, rdeg, x1, xs, x2);
    diffuse_step_4(g, rdeg, x2, xs, x3);
    diffuse_step_4(g, rdeg, x3, xs, x4);

    double norm2_sq[4], norm4_sq[4], wav_sq[4];
    vec4_norm2(x2, n, norm2_sq);
    vec4_norm2(x4, n, norm4_sq);
    vec4_diff_norm2(x1, x3, n, wav_sq);

    for (int c = 0; c < 4; c++) {
        if (norm0_sq[c] > 1e-24) {
            double inv_n0 = 1.0 / norm0_sq[c];
            values[QS_FieldDirichlet_Q + c].d = dir_num[c] * inv_n0;
            values[QS_DiffRetain2_Q    + c].d = sqrt(norm2_sq[c] * inv_n0);
            values[QS_DiffRetain4_Q    + c].d = sqrt(norm4_sq[c] * inv_n0);
            values[QS_WaveletBand_Q    + c].d = sqrt(wav_sq[c]   * inv_n0);
        }
    }

    /* ========================================================================
     * Families 1, 2 & 4: Pairwise Upper-Triangle Sweep on Cached fast_graph_t
     * ======================================================================== */
    double rdf_bin[QSIMD_MAX_RDF_DIST + 1][4];
    double cc_bin[QSIMD_MAX_RDF_DIST + 1][4];
    int    cnt_bin[QSIMD_MAX_RDF_DIST + 1];
    memset(rdf_bin, 0, sizeof(rdf_bin));
    memset(cc_bin,  0, sizeof(cc_bin));
    memset(cnt_bin, 0, sizeof(cnt_bin));

    double coul_attr = 0.0, coul_repul = 0.0, yukawa = 0.0;
    double qspan_num = 0.0, qspan_den = 0.0, dipole_sq = 0.0;
    double lipo_num = 0.0, polar_num = 0.0, dist_sum = 0.0;
    double london = 0.0, harary_q = 0.0, harary_lp = 0.0, debye = 0.0;

    const int16_t* dist = g->dist;
    const double (*tbl_iy)[2] = g_tables.inv1_yuk;

#if QSIMD_HAVE_NEON
    float64x2_t v_coul_attr  = vdupq_n_f64(0.0);
    float64x2_t v_coul_repul = vdupq_n_f64(0.0);
    float64x2_t v_yukawa     = vdupq_n_f64(0.0);
    float64x2_t v_qspan_num  = vdupq_n_f64(0.0);
    float64x2_t v_qspan_den  = vdupq_n_f64(0.0);
    float64x2_t v_dipole_sq  = vdupq_n_f64(0.0);
    float64x2_t v_lipo_num   = vdupq_n_f64(0.0);
    float64x2_t v_polar_num  = vdupq_n_f64(0.0);
    float64x2_t v_dist_sum   = vdupq_n_f64(0.0);
    float64x2_t v_london     = vdupq_n_f64(0.0);
    float64x2_t v_harary_q   = vdupq_n_f64(0.0);
    float64x2_t v_harary_lp  = vdupq_n_f64(0.0);
    float64x2_t v_debye      = vdupq_n_f64(0.0);
    const float64x2_t vzero  = vdupq_n_f64(0.0);
#endif

    for (int i = 0; i < n - 1; i++) {
        const int16_t* row = dist + (size_t)i * (size_t)n;
        const double* wri = w_rdf + (size_t)i * 4;
        const double* cai = cc_a  + (size_t)i * 4;
        const double* cbi = cc_b  + (size_t)i * 4;

#if QSIMD_HAVE_NEON
        /* Pass A (6 live NEON regs, zero spills): RDF-2D & Cross-Correlation binning */
        {
            float64x2_t wri0 = vld1q_f64(wri);
            float64x2_t wri1 = vld1q_f64(wri + 2);
            float64x2_t cai0 = vld1q_f64(cai);
            float64x2_t cai1 = vld1q_f64(cai + 2);
            float64x2_t cbi0 = vld1q_f64(cbi);
            float64x2_t cbi1 = vld1q_f64(cbi + 2);
            for (int j = i + 1; j < n; j++) {
                int d = row[j];
                if ((unsigned)(d - 1) >= (unsigned)QSIMD_MAX_RDF_DIST) continue;
                cnt_bin[d]++;
                const double* wrj = w_rdf + (size_t)j * 4;
                double* rb = rdf_bin[d];
                vst1q_f64(rb,     vfmaq_f64(vld1q_f64(rb),     wri0, vld1q_f64(wrj)));
                vst1q_f64(rb + 2, vfmaq_f64(vld1q_f64(rb + 2), wri1, vld1q_f64(wrj + 2)));
                if (d <= 6) {
                    const double* caj = cc_a + (size_t)j * 4;
                    const double* cbj = cc_b + (size_t)j * 4;
                    double* cb = cc_bin[d];
                    float64x2_t t0 = vfmaq_f64(vmulq_f64(cai0, vld1q_f64(cbj)),     cbi0, vld1q_f64(caj));
                    float64x2_t t1 = vfmaq_f64(vmulq_f64(cai1, vld1q_f64(cbj + 2)), cbi1, vld1q_f64(caj + 2));
                    vst1q_f64(cb,     vaddq_f64(vld1q_f64(cb),     t0));
                    vst1q_f64(cb + 2, vaddq_f64(vld1q_f64(cb + 2), t1));
                }
            }
        }

        /* Pass B (branchless 2-atom-wide NEON, zero register spills):
         * electrostatics, Yukawa, dispersion, Harary gradients, Debye & 2D moments. */
        double qi = q[i], q2i = q2[i], lpi = lp[i], tpi = tp[i], poli = pol[i];
        float64x2_t vqi   = vdupq_n_f64(qi);
        float64x2_t vq2i  = vdupq_n_f64(q2i);
        float64x2_t vlpi  = vdupq_n_f64(lpi);
        float64x2_t vtpi  = vdupq_n_f64(tpi);
        float64x2_t vpoli = vdupq_n_f64(poli);

        int j = i + 1;
        if (n <= QSIMD_TBL_MAX && g->num_comps == 1) {
            /* Fast connected path: every row[j] >= 1, zero csel and zero conn-mask. */
            for (; j + 1 < n; j += 2) {
                int d0 = row[j], d1 = row[j + 1];
                float64x2_t p0    = vld1q_f64(tbl_iy[d0]);
                float64x2_t p1    = vld1q_f64(tbl_iy[d1]);
                float64x2_t vinv1 = vuzp1q_f64(p0, p1);
                float64x2_t vyuk  = vuzp2q_f64(p0, p1);
                float64x2_t vinv2 = vmulq_f64(vinv1, vinv1);
                float64x2_t vinv3 = vmulq_f64(vinv2, vinv1);
                float64x2_t vd1   = vcvtq_f64_s64(vsetq_lane_s64((int64_t)d1, vdupq_n_s64((int64_t)d0), 1));
                float64x2_t vd2   = vmulq_f64(vd1, vd1);

                float64x2_t vqj   = vld1q_f64(q   + j);
                float64x2_t vq2j  = vld1q_f64(q2  + j);
                float64x2_t vlpj  = vld1q_f64(lp  + j);
                float64x2_t vtpj  = vld1q_f64(tp  + j);
                float64x2_t vpolj = vld1q_f64(pol + j);

                float64x2_t vqq     = vmulq_f64(vqi, vqj);
                float64x2_t vabs_qq = vabsq_f64(vqq);
                float64x2_t vneg_qq = vmaxq_f64(vnegq_f64(vqq), vzero);
                float64x2_t vpos_qq = vmaxq_f64(vqq, vzero);

                v_coul_attr  = vfmaq_f64(v_coul_attr,  vneg_qq, vinv1);
                v_coul_repul = vfmaq_f64(v_coul_repul, vpos_qq, vinv1);
                v_yukawa     = vfmaq_f64(v_yukawa,     vqq,     vyuk);
                v_qspan_num  = vfmaq_f64(v_qspan_num,  vabs_qq, vd2);
                v_qspan_den  = vaddq_f64(v_qspan_den,  vabs_qq);
                v_dipole_sq  = vfmaq_f64(v_dipole_sq,  vneg_qq, vd2);

                float64x2_t vdlp = vabdq_f64(vlpi, vlpj);
                float64x2_t vdtp = vabdq_f64(vtpi, vtpj);
                float64x2_t vdq  = vabdq_f64(vqi,  vqj);

                v_lipo_num   = vfmaq_f64(v_lipo_num,  vdlp, vd1);
                v_polar_num  = vfmaq_f64(v_polar_num, vdtp, vd1);
                v_dist_sum   = vaddq_f64(v_dist_sum,  vd1);

                v_london     = vfmaq_f64(v_london,    vmulq_f64(vpoli, vpolj), vinv3);
                v_harary_q   = vfmaq_f64(v_harary_q,  vdq,  vinv2);
                v_harary_lp  = vfmaq_f64(v_harary_lp, vdlp, vinv2);

                float64x2_t vind = vfmaq_f64(vmulq_f64(vq2i, vpolj), vq2j, vpoli);
                v_debye      = vfmaq_f64(v_debye, vind, vinv2);
            }
        } else if (n <= QSIMD_TBL_MAX) {
            /* Disconnected graph path (salts/mixtures): d <= 0 maps to slot 0 ({0, 0}). */
            for (; j + 1 < n; j += 2) {
                int d0 = row[j], d1 = row[j + 1];
                int k0 = d0 > 0 ? d0 : 0;
                int k1 = d1 > 0 ? d1 : 0;
                float64x2_t p0    = vld1q_f64(tbl_iy[k0]);
                float64x2_t p1    = vld1q_f64(tbl_iy[k1]);
                float64x2_t vinv1 = vuzp1q_f64(p0, p1);
                float64x2_t vyuk  = vuzp2q_f64(p0, p1);
                float64x2_t vinv2 = vmulq_f64(vinv1, vinv1);
                float64x2_t vinv3 = vmulq_f64(vinv2, vinv1);
                float64x2_t vd1   = vcvtq_f64_s64(vsetq_lane_s64((int64_t)k1, vdupq_n_s64((int64_t)k0), 1));
                float64x2_t vd2   = vmulq_f64(vd1, vd1);

                float64x2_t vqj   = vld1q_f64(q   + j);
                float64x2_t vq2j  = vld1q_f64(q2  + j);
                float64x2_t vlpj  = vld1q_f64(lp  + j);
                float64x2_t vtpj  = vld1q_f64(tp  + j);
                float64x2_t vpolj = vld1q_f64(pol + j);

                float64x2_t vqq     = vmulq_f64(vqi, vqj);
                float64x2_t vabs_qq = vabsq_f64(vqq);
                float64x2_t vneg_qq = vmaxq_f64(vnegq_f64(vqq), vzero);
                float64x2_t vpos_qq = vmaxq_f64(vqq, vzero);

                v_coul_attr  = vfmaq_f64(v_coul_attr,  vneg_qq, vinv1);
                v_coul_repul = vfmaq_f64(v_coul_repul, vpos_qq, vinv1);
                v_yukawa     = vfmaq_f64(v_yukawa,     vqq,     vyuk);
                v_qspan_num  = vfmaq_f64(v_qspan_num,  vabs_qq, vd2);
                v_qspan_den  = vfmaq_f64(v_qspan_den,  vabs_qq, vmulq_f64(vd1, vinv1));
                v_dipole_sq  = vfmaq_f64(v_dipole_sq,  vneg_qq, vd2);

                float64x2_t vdlp = vabdq_f64(vlpi, vlpj);
                float64x2_t vdtp = vabdq_f64(vtpi, vtpj);
                float64x2_t vdq  = vabdq_f64(vqi,  vqj);

                v_lipo_num   = vfmaq_f64(v_lipo_num,  vdlp, vd1);
                v_polar_num  = vfmaq_f64(v_polar_num, vdtp, vd1);
                v_dist_sum   = vaddq_f64(v_dist_sum,  vd1);

                v_london     = vfmaq_f64(v_london,    vmulq_f64(vpoli, vpolj), vinv3);
                v_harary_q   = vfmaq_f64(v_harary_q,  vdq,  vinv2);
                v_harary_lp  = vfmaq_f64(v_harary_lp, vdlp, vinv2);

                float64x2_t vind = vfmaq_f64(vmulq_f64(vq2i, vpolj), vq2j, vpoli);
                v_debye      = vfmaq_f64(v_debye, vind, vinv2);
            }
        }
        for (; j < n; j++) {
            int d = row[j];
            if (d <= 0) continue;
            double dd = (double)d, d2 = dd * dd, inv1, yuk;
            if (d < QSIMD_TBL_MAX) {
                inv1 = tbl_iy[d][0]; yuk = tbl_iy[d][1];
            } else {
                inv1 = 1.0 / dd; yuk = exp(-0.5 * dd) * inv1;
            }
            double inv2 = inv1 * inv1, inv3 = inv2 * inv1;
            double qq = qi * q[j];
            double abs_qq = fabs(qq);
            if (qq < 0.0) {
                coul_attr += (-qq) * inv1;
                dipole_sq += (-qq) * d2;
            } else {
                coul_repul += qq * inv1;
            }
            yukawa    += qq * yuk;
            qspan_num += abs_qq * d2;
            qspan_den += abs_qq;
            double dlp = fabs(lpi - lp[j]);
            double dtp = fabs(tpi - tp[j]);
            double dq  = fabs(qi  - q[j]);
            lipo_num  += dlp * dd;
            polar_num += dtp * dd;
            dist_sum  += dd;
            london    += (poli * pol[j]) * inv3;
            harary_q  += dq  * inv2;
            harary_lp += dlp * inv2;
            debye     += (q2i * pol[j] + q2[j] * poli) * inv2;
        }
#else
        double qi = q[i], q2i = q2[i], lpi = lp[i], tpi = tp[i], poli = pol[i];
        for (int j = i + 1; j < n; j++) {
            int d = row[j];
            if (d <= 0) continue;
            if (d <= QSIMD_MAX_RDF_DIST) {
                cnt_bin[d]++;
                const double* wrj = w_rdf + (size_t)j * 4;
                double* rb = rdf_bin[d];
                rb[0] += wri[0] * wrj[0];
                rb[1] += wri[1] * wrj[1];
                rb[2] += wri[2] * wrj[2];
                rb[3] += wri[3] * wrj[3];
                if (d <= 6) {
                    const double* caj = cc_a + (size_t)j * 4;
                    const double* cbj = cc_b + (size_t)j * 4;
                    double* cb = cc_bin[d];
                    cb[0] += cai[0] * cbj[0] + cbi[0] * caj[0];
                    cb[1] += cai[1] * cbj[1] + cbi[1] * caj[1];
                    cb[2] += cai[2] * cbj[2] + cbi[2] * caj[2];
                    cb[3] += cai[3] * cbj[3] + cbi[3] * caj[3];
                }
            }
            double dd = (double)d, d2 = dd * dd, inv1, yuk;
            if (d < QSIMD_TBL_MAX) {
                inv1 = tbl_iy[d][0]; yuk = tbl_iy[d][1];
            } else {
                inv1 = 1.0 / dd; yuk = exp(-0.5 * dd) * inv1;
            }
            double inv2 = inv1 * inv1, inv3 = inv2 * inv1;
            double qq = qi * q[j];
            double abs_qq = fabs(qq);
            if (qq < 0.0) {
                coul_attr += (-qq) * inv1;
                dipole_sq += (-qq) * d2;
            } else {
                coul_repul += qq * inv1;
            }
            yukawa    += qq * yuk;
            qspan_num += abs_qq * d2;
            qspan_den += abs_qq;
            double dlp = fabs(lpi - lp[j]);
            double dtp = fabs(tpi - tp[j]);
            double dq  = fabs(qi  - q[j]);
            lipo_num  += dlp * dd;
            polar_num += dtp * dd;
            dist_sum  += dd;
            london    += (poli * pol[j]) * inv3;
            harary_q  += dq  * inv2;
            harary_lp += dlp * inv2;
            debye     += (q2i * pol[j] + q2[j] * poli) * inv2;
        }
#endif
    }

#if QSIMD_HAVE_NEON
    coul_attr  += vaddvq_f64(v_coul_attr);
    coul_repul += vaddvq_f64(v_coul_repul);
    yukawa     += vaddvq_f64(v_yukawa);
    qspan_num  += vaddvq_f64(v_qspan_num);
    qspan_den  += vaddvq_f64(v_qspan_den);
    dipole_sq  += vaddvq_f64(v_dipole_sq);
    lipo_num   += vaddvq_f64(v_lipo_num);
    polar_num  += vaddvq_f64(v_polar_num);
    dist_sum   += vaddvq_f64(v_dist_sum);
    london     += vaddvq_f64(v_london);
    harary_q   += vaddvq_f64(v_harary_q);
    harary_lp  += vaddvq_f64(v_harary_lp);
    debye      += vaddvq_f64(v_debye);
#endif

    /* Contract RDF-2D distance bins against precomputed 12x5 Gaussian kernel */
    for (int k = 0; k < 5; k++) {
#if QSIMD_HAVE_NEON
        float64x2_t s0 = vdupq_n_f64(0.0);
        float64x2_t s1 = vdupq_n_f64(0.0);
        for (int d = 1; d <= QSIMD_MAX_RDF_DIST; d++) {
            float64x2_t vk = vdupq_n_f64(g_tables.rdf_k[d][k]);
            s0 = vfmaq_f64(s0, vld1q_f64(rdf_bin[d]),     vk);
            s1 = vfmaq_f64(s1, vld1q_f64(rdf_bin[d] + 2), vk);
        }
        double tmp[4];
        vst1q_f64(tmp,     s0);
        vst1q_f64(tmp + 2, s1);
        values[QS_RDF2D_u_15 + k].d = tmp[0];
        values[QS_RDF2D_q_15 + k].d = tmp[1];
        values[QS_RDF2D_l_15 + k].d = tmp[2];
        values[QS_RDF2D_p_15 + k].d = tmp[3];
#else
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int d = 1; d <= QSIMD_MAX_RDF_DIST; d++) {
            double wk = g_tables.rdf_k[d][k];
            s0 += rdf_bin[d][0] * wk;
            s1 += rdf_bin[d][1] * wk;
            s2 += rdf_bin[d][2] * wk;
            s3 += rdf_bin[d][3] * wk;
        }
        values[QS_RDF2D_u_15 + k].d = s0;
        values[QS_RDF2D_q_15 + k].d = s1;
        values[QS_RDF2D_l_15 + k].d = s2;
        values[QS_RDF2D_p_15 + k].d = s3;
#endif
    }

    /* Finalize Cross-Correlations (mean centered cross-covariance per shell) */
    int cnt46 = cnt_bin[4] + cnt_bin[5] + cnt_bin[6];
    for (int c = 0; c < 4; c++) {
        int base = QS_CrossCorr_LP_1 + c * 4;
        values[base + 0].d = cnt_bin[1] > 0 ? cc_bin[1][c] / (double)cnt_bin[1] : 0.0;
        values[base + 1].d = cnt_bin[2] > 0 ? cc_bin[2][c] / (double)cnt_bin[2] : 0.0;
        values[base + 2].d = cnt_bin[3] > 0 ? cc_bin[3][c] / (double)cnt_bin[3] : 0.0;
        values[base + 3].d = cnt46 > 0
            ? (cc_bin[4][c] + cc_bin[5][c] + cc_bin[6][c]) / (double)cnt46
            : 0.0;
    }

    /* Finalize Family 4: Topological Electrostatics, Dispersion & 2D Moments */
    values[QS_TopoCoulomb_Total].d    = coul_repul - coul_attr;
    values[QS_TopoCoulomb_Attr].d     = coul_attr;
    values[QS_TopoCoulomb_Repul].d    = coul_repul;
    values[QS_TopoYukawa_Energy].d    = yukawa;
    values[QS_TopoChargeSpan].d       = qspan_den > 1e-24 ? sqrt(qspan_num / qspan_den) : 0.0;
    values[QS_TopoDipoleMoment].d     = dipole_sq > 0.0   ? sqrt(dipole_sq) : 0.0;
    values[QS_TopoLipophilicMoment].d = dist_sum  > 0.0   ? lipo_num  / dist_sum : 0.0;
    values[QS_TopoPolarMoment].d      = dist_sum  > 0.0   ? polar_num / dist_sum : 0.0;
    values[QS_TopoLondon_Disp].d      = london;
    values[QS_TopoHarary_Charge].d    = harary_q;
    values[QS_TopoHarary_LogP].d      = harary_lp;
    values[QS_TopoDebye_Ind].d        = debye;

    if (buf != stack_buf) free(buf);
    return NUM_QSAR_SIMD_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_simd_all, NUM_QSAR_SIMD_DESCRIPTORS)

/* ============================================================================
 * Descriptor Registration Table (64 descriptors)
 * ============================================================================ */

#define QSAR_SIMD_LIST(X) \
    /* 1. RDF-2D (20) */ \
    X(RDF2D_u_15, DESC_CATEGORY_PROPERTIES, "2D RDF unweighted shell R=1.5") \
    X(RDF2D_u_25, DESC_CATEGORY_PROPERTIES, "2D RDF unweighted shell R=2.5") \
    X(RDF2D_u_35, DESC_CATEGORY_PROPERTIES, "2D RDF unweighted shell R=3.5") \
    X(RDF2D_u_45, DESC_CATEGORY_PROPERTIES, "2D RDF unweighted shell R=4.5") \
    X(RDF2D_u_55, DESC_CATEGORY_PROPERTIES, "2D RDF unweighted shell R=5.5") \
    X(RDF2D_q_15, DESC_CATEGORY_ELECTRONIC, "2D RDF Gasteiger charge shell R=1.5") \
    X(RDF2D_q_25, DESC_CATEGORY_ELECTRONIC, "2D RDF Gasteiger charge shell R=2.5") \
    X(RDF2D_q_35, DESC_CATEGORY_ELECTRONIC, "2D RDF Gasteiger charge shell R=3.5") \
    X(RDF2D_q_45, DESC_CATEGORY_ELECTRONIC, "2D RDF Gasteiger charge shell R=4.5") \
    X(RDF2D_q_55, DESC_CATEGORY_ELECTRONIC, "2D RDF Gasteiger charge shell R=5.5") \
    X(RDF2D_l_15, DESC_CATEGORY_PROPERTIES, "2D RDF Crippen LogP shell R=1.5") \
    X(RDF2D_l_25, DESC_CATEGORY_PROPERTIES, "2D RDF Crippen LogP shell R=2.5") \
    X(RDF2D_l_35, DESC_CATEGORY_PROPERTIES, "2D RDF Crippen LogP shell R=3.5") \
    X(RDF2D_l_45, DESC_CATEGORY_PROPERTIES, "2D RDF Crippen LogP shell R=4.5") \
    X(RDF2D_l_55, DESC_CATEGORY_PROPERTIES, "2D RDF Crippen LogP shell R=5.5") \
    X(RDF2D_p_15, DESC_CATEGORY_ELECTRONIC, "2D RDF atomic polarizability shell R=1.5") \
    X(RDF2D_p_25, DESC_CATEGORY_ELECTRONIC, "2D RDF atomic polarizability shell R=2.5") \
    X(RDF2D_p_35, DESC_CATEGORY_ELECTRONIC, "2D RDF atomic polarizability shell R=3.5") \
    X(RDF2D_p_45, DESC_CATEGORY_ELECTRONIC, "2D RDF atomic polarizability shell R=4.5") \
    X(RDF2D_p_55, DESC_CATEGORY_ELECTRONIC, "2D RDF atomic polarizability shell R=5.5") \
    /* 2. Centered Cross-Correlations (16) */ \
    X(CrossCorr_LP_1,  DESC_CATEGORY_PROPERTIES, "Centered LogP-TPSA topological cross-correlation lag 1") \
    X(CrossCorr_LP_2,  DESC_CATEGORY_PROPERTIES, "Centered LogP-TPSA topological cross-correlation lag 2") \
    X(CrossCorr_LP_3,  DESC_CATEGORY_PROPERTIES, "Centered LogP-TPSA topological cross-correlation lag 3") \
    X(CrossCorr_LP_46, DESC_CATEGORY_PROPERTIES, "Centered LogP-TPSA topological cross-correlation shell 4-6") \
    X(CrossCorr_QP_1,  DESC_CATEGORY_ELECTRONIC, "Centered Charge-Polarizability cross-correlation lag 1") \
    X(CrossCorr_QP_2,  DESC_CATEGORY_ELECTRONIC, "Centered Charge-Polarizability cross-correlation lag 2") \
    X(CrossCorr_QP_3,  DESC_CATEGORY_ELECTRONIC, "Centered Charge-Polarizability cross-correlation lag 3") \
    X(CrossCorr_QP_46, DESC_CATEGORY_ELECTRONIC, "Centered Charge-Polarizability cross-correlation shell 4-6") \
    X(CrossCorr_QL_1,  DESC_CATEGORY_ELECTRONIC, "Centered Charge-LogP topological cross-correlation lag 1") \
    X(CrossCorr_QL_2,  DESC_CATEGORY_ELECTRONIC, "Centered Charge-LogP topological cross-correlation lag 2") \
    X(CrossCorr_QL_3,  DESC_CATEGORY_ELECTRONIC, "Centered Charge-LogP topological cross-correlation lag 3") \
    X(CrossCorr_QL_46, DESC_CATEGORY_ELECTRONIC, "Centered Charge-LogP topological cross-correlation shell 4-6") \
    X(CrossCorr_ES_1,  DESC_CATEGORY_STERIC,     "Centered E-State-LabuteArea cross-correlation lag 1") \
    X(CrossCorr_ES_2,  DESC_CATEGORY_STERIC,     "Centered E-State-LabuteArea cross-correlation lag 2") \
    X(CrossCorr_ES_3,  DESC_CATEGORY_STERIC,     "Centered E-State-LabuteArea cross-correlation lag 3") \
    X(CrossCorr_ES_46, DESC_CATEGORY_STERIC,     "Centered E-State-LabuteArea cross-correlation shell 4-6") \
    /* 3. Multiscale Graph Diffusion & Wavelet Fields (16) */ \
    X(FieldDirichlet_Q,      DESC_CATEGORY_ELECTRONIC, "Normalized Laplacian Dirichlet energy of Gasteiger charge") \
    X(FieldDirichlet_LogP,   DESC_CATEGORY_PROPERTIES, "Normalized Laplacian Dirichlet energy of Crippen LogP") \
    X(FieldDirichlet_EState, DESC_CATEGORY_ELECTRONIC, "Normalized Laplacian Dirichlet energy of Kier-Hall E-State") \
    X(FieldDirichlet_EN,     DESC_CATEGORY_ELECTRONIC, "Normalized Laplacian Dirichlet energy of Sanderson EN") \
    X(DiffRetain2_Q,         DESC_CATEGORY_ELECTRONIC, "2-step symmetric graph diffusion retention of charge") \
    X(DiffRetain2_LogP,      DESC_CATEGORY_PROPERTIES, "2-step symmetric graph diffusion retention of LogP") \
    X(DiffRetain2_EState,    DESC_CATEGORY_ELECTRONIC, "2-step symmetric graph diffusion retention of E-State") \
    X(DiffRetain2_EN,        DESC_CATEGORY_ELECTRONIC, "2-step symmetric graph diffusion retention of EN") \
    X(DiffRetain4_Q,         DESC_CATEGORY_ELECTRONIC, "4-step symmetric graph diffusion retention of charge") \
    X(DiffRetain4_LogP,      DESC_CATEGORY_PROPERTIES, "4-step symmetric graph diffusion retention of LogP") \
    X(DiffRetain4_EState,    DESC_CATEGORY_ELECTRONIC, "4-step symmetric graph diffusion retention of E-State") \
    X(DiffRetain4_EN,        DESC_CATEGORY_ELECTRONIC, "4-step symmetric graph diffusion retention of EN") \
    X(WaveletBand_Q,         DESC_CATEGORY_ELECTRONIC, "Graph wavelet band-pass energy (P - P^3) of charge") \
    X(WaveletBand_LogP,      DESC_CATEGORY_PROPERTIES, "Graph wavelet band-pass energy (P - P^3) of LogP") \
    X(WaveletBand_EState,    DESC_CATEGORY_ELECTRONIC, "Graph wavelet band-pass energy (P - P^3) of E-State") \
    X(WaveletBand_EN,        DESC_CATEGORY_ELECTRONIC, "Graph wavelet band-pass energy (P - P^3) of EN") \
    /* 4. Topological Electrostatics, Dispersion & 2D Moments (12) */ \
    X(TopoCoulomb_Total,    DESC_CATEGORY_ENERGETIC,  "Topological Coulomb electrostatic energy sum(q_i*q_j/d_ij)") \
    X(TopoCoulomb_Attr,     DESC_CATEGORY_ENERGETIC,  "Attractive topological Coulomb energy sum(-q_i*q_j/d_ij, q_i*q_j<0)") \
    X(TopoCoulomb_Repul,    DESC_CATEGORY_ENERGETIC,  "Repulsive topological Coulomb energy sum(q_i*q_j/d_ij, q_i*q_j>0)") \
    X(TopoYukawa_Energy,    DESC_CATEGORY_ENERGETIC,  "Screened Yukawa electrostatic energy sum(q_i*q_j*exp(-0.5*d)/d)") \
    X(TopoChargeSpan,       DESC_CATEGORY_ELECTRONIC, "Charge-weighted RMS topological separation sqrt(sum|q_i*q_j|d^2/sum|q_i*q_j|)") \
    X(TopoDipoleMoment,     DESC_CATEGORY_ELECTRONIC, "Topological opposite-charge dipole moment sqrt(sum max(0,-q_i*q_j)*d^2)") \
    X(TopoLipophilicMoment, DESC_CATEGORY_PROPERTIES, "2D topological lipophilic asymmetry moment sum(|logP_i-logP_j|*d)/sum(d)") \
    X(TopoPolarMoment,      DESC_CATEGORY_PROPERTIES, "2D topological polar asymmetry moment sum(|TPSA_i-TPSA_j|*d)/sum(d)") \
    X(TopoLondon_Disp,      DESC_CATEGORY_ENERGETIC,  "Topological London dispersion self-energy sum(alpha_i*alpha_j/d^3)") \
    X(TopoHarary_Charge,    DESC_CATEGORY_ELECTRONIC, "Topological charge gradient Harary index sum(|q_i-q_j|/d^2)") \
    X(TopoHarary_LogP,      DESC_CATEGORY_PROPERTIES, "Topological lipophilic gradient Harary index sum(|logP_i-logP_j|/d^2)") \
    X(TopoDebye_Ind,        DESC_CATEGORY_ENERGETIC,  "Topological Debye charge-induced-dipole energy sum((q_i^2*a_j+q_j^2*a_i)/d^2)")

#define DEFINE_QS_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QS_##key, value); \
}
QSAR_SIMD_LIST(DEFINE_QS_FN)

void descriptors_register_qsar_simd(void) {
#define DEFINE_QS_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_SIMD_LIST(DEFINE_QS_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_SIMD_DESCRIPTORS,
                   "Missing QSAR SIMD descriptor definition");
    for (int i = 0; i < NUM_QSAR_SIMD_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
