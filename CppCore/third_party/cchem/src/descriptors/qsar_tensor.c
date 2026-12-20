/* Original NEON-Native Role-Interaction Tensor, Anisotropic Multi-Hop Message Passing
 * & Variational Quad-SoA Chemical-Patch Spectral Descriptors (234 descriptors).
 *
 * Designed via strict Bemis-Murcko train-CV iteration on Kinase ATP-binding inhibition
 * (EGFR) and cross-checked on Aqueous Solubility (ESOL) with zero hashes, zero ML weights,
 * strict atom-order / Kekule / explicit-H invariance, shared fast_graph_t / Gasteiger /
 * Crippen / Ertl-TPSA / Labute caching, and native ARM NEON (float64x2_t + Quad-SoA)
 * acceleration with exact scalar fallback:
 *
 *  1. Universal 12-Role Sharp-Lag Interaction Tensor (RT_S, 68):
 *     Exact integer-lag d=1..4 entries of C^(d) = E^T 1_{D=d} E across 12 disjoint
 *     first-principles atomic chemical roles (AromN, AromHetD, ExoNH, ExoNTert, PiHet,
 *     AromCFus, AromCSub, HalF, HalHvy, UnsatC, AliphO, Sp3CRing).
 *
 *  2. Universal 12-Role Yukawa-Screened Interaction Tensor (RT_Y, 78):
 *     Full symmetric upper triangle (12 x 13 / 2) of Y = E^T exp(-0.5 D) E computed
 *     via grouped role-block NEON vaddq_f64 reductions fused with RT_S.
 *
 *  3. 3-Hop Anisotropic Bond-Order Message Passing (MP_H1/H2/H3/D1/D2, 56):
 *     Row-normalized Kekule-invariant bond-order propagation H_{t} = W_bo H_{t-1}
 *     over 8 packed physicochemical channels (q, LogP, TPSA, Pol, EN, VdW, HBD-HBA, Arom)
 *     using 4-register NEON float64x2_t CSR FMA, pooling std, span, top2/bot2, and
 *     1-hop / 2-hop local band-pass contrast.
 *
 *  4. 4-Lane Quad-SoA Variational Chemical-Patch Eigensolver (PQ_Yuk & PQ_BO, 32):
 *     Two 4-lane Quad-SoA NEON Householder + Sturm calls (fast_bcut_quad_extrema6) on
 *     Yukawa spatial coupling (0.5 exp(-0.5 D)) and bond-order Huckel coupling (0.35 A_bo)
 *     with standardized chemical diagonals, extracting top/bottom patch energies,
 *     monopole-vs-bipole gap (hi1 - hi2), and patch contrast span (hi1 - lo1).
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
#include "fast_linalg.h"
#include "properties.h"

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_TENSOR_DISABLE_NEON)
#include <arm_neon.h>
#define QTENS_HAVE_NEON 1
#else
#define QTENS_HAVE_NEON 0
#endif

#define QTENS_NUM_ROLES    12
#define QTENS_YUK_TBL_MAX  128
#define QTENS_STACK_ATOMS  128
#define QTENS_STACK_SPEC   64
#define QTENS_MAX_SPECTRAL 256

/* Atomic chemical roles (disjoint 0..11; -1 for plain acyclic sp3 C / other) */
enum {
    ROLE_AROM_N    = 0,  /* Aromatic N with 0 H (pyridine/pyrimidine/quinazoline HBA) */
    ROLE_AROM_HETD = 1,  /* Aromatic N with >=1 H, or aromatic O/S (pyrrole/indole/furan/thiophene) */
    ROLE_EXO_NH    = 2,  /* Non-aromatic N with >=1 H (aniline, amide NH, amine NH/NH2) */
    ROLE_EXO_NTERT = 3,  /* Non-aromatic N with 0 H and non-triple bonded (NMe2, NR3, amide NR2) */
    ROLE_PI_HET    = 4,  /* Non-aromatic multiply-bonded O/S or nitrile N (C=O, S=O, C#N) */
    ROLE_AROM_CFUS = 5,  /* Aromatic C shared by >=2 rings (fused bicyclic/polycyclic bridgehead) */
    ROLE_AROM_CSUB = 6,  /* Non-bridgehead aromatic C with exocyclic bond or heavy degree >= 3 */
    ROLE_HAL_F     = 7,  /* Fluorine */
    ROLE_HAL_HVY   = 8,  /* Cl, Br, I */
    ROLE_UNSAT_C   = 9,  /* Non-aromatic sp2/sp C (alkene, alkyne, carbonyl/nitrile C) */
    ROLE_ALIPH_O   = 10, /* Non-aromatic single-bonded O/S (-OH, -OR, -S-) */
    ROLE_SP3C_RING = 11  /* Non-aromatic sp3 C in a ring (piperidine, cycloalkyl, etc.) */
};

enum {
    /* 1. Sharp-Lag Role-Role Tensor RT_S (68) */
    /* d=1 (18) */
    QT_RT_S_d1_0_5 = 0, QT_RT_S_d1_0_6,  QT_RT_S_d1_1_5,  QT_RT_S_d1_1_6,
    QT_RT_S_d1_2_6,     QT_RT_S_d1_2_9,  QT_RT_S_d1_3_6,  QT_RT_S_d1_3_9,
    QT_RT_S_d1_3_11,    QT_RT_S_d1_4_9,  QT_RT_S_d1_5_5,  QT_RT_S_d1_5_6,
    QT_RT_S_d1_6_7,     QT_RT_S_d1_6_8,  QT_RT_S_d1_6_10, QT_RT_S_d1_6_11,
    QT_RT_S_d1_9_9,     QT_RT_S_d1_10_11,
    /* d=2 (22) */
    QT_RT_S_d2_0_0,     QT_RT_S_d2_0_1,  QT_RT_S_d2_0_2,  QT_RT_S_d2_0_5,
    QT_RT_S_d2_0_6,     QT_RT_S_d2_0_3,  QT_RT_S_d2_1_2,  QT_RT_S_d2_1_5,
    QT_RT_S_d2_2_4,     QT_RT_S_d2_2_5,  QT_RT_S_d2_2_6,  QT_RT_S_d2_3_4,
    QT_RT_S_d2_3_5,     QT_RT_S_d2_4_9,  QT_RT_S_d2_5_6,  QT_RT_S_d2_5_10,
    QT_RT_S_d2_6_6,     QT_RT_S_d2_7_8,  QT_RT_S_d2_7_7,  QT_RT_S_d2_8_8,
    QT_RT_S_d2_10_10,   QT_RT_S_d2_9_6,
    /* d=3 (16) */
    QT_RT_S_d3_0_2,     QT_RT_S_d3_0_3,  QT_RT_S_d3_0_5,  QT_RT_S_d3_0_8,
    QT_RT_S_d3_0_10,    QT_RT_S_d3_1_2,  QT_RT_S_d3_2_5,  QT_RT_S_d3_2_7,
    QT_RT_S_d3_2_8,     QT_RT_S_d3_2_10, QT_RT_S_d3_3_5,  QT_RT_S_d3_4_6,
    QT_RT_S_d3_5_10,    QT_RT_S_d3_6_8,  QT_RT_S_d3_7_8,  QT_RT_S_d3_10_10,
    /* d=4 (12) */
    QT_RT_S_d4_0_2,     QT_RT_S_d4_0_3,  QT_RT_S_d4_0_8,  QT_RT_S_d4_0_10,
    QT_RT_S_d4_2_7,     QT_RT_S_d4_2_8,  QT_RT_S_d4_2_10, QT_RT_S_d4_3_8,
    QT_RT_S_d4_5_8,     QT_RT_S_d4_5_10, QT_RT_S_d4_6_8,  QT_RT_S_d4_10_11,

    /* 2. Yukawa-Screened 12-Role Upper-Triangle Tensor RT_Y (78) */
    QT_RT_Y_0_0,  QT_RT_Y_0_1,  QT_RT_Y_0_2,  QT_RT_Y_0_3,  QT_RT_Y_0_4,  QT_RT_Y_0_5,
    QT_RT_Y_0_6,  QT_RT_Y_0_7,  QT_RT_Y_0_8,  QT_RT_Y_0_9,  QT_RT_Y_0_10, QT_RT_Y_0_11,
    QT_RT_Y_1_1,  QT_RT_Y_1_2,  QT_RT_Y_1_3,  QT_RT_Y_1_4,  QT_RT_Y_1_5,  QT_RT_Y_1_6,
    QT_RT_Y_1_7,  QT_RT_Y_1_8,  QT_RT_Y_1_9,  QT_RT_Y_1_10, QT_RT_Y_1_11,
    QT_RT_Y_2_2,  QT_RT_Y_2_3,  QT_RT_Y_2_4,  QT_RT_Y_2_5,  QT_RT_Y_2_6,  QT_RT_Y_2_7,
    QT_RT_Y_2_8,  QT_RT_Y_2_9,  QT_RT_Y_2_10, QT_RT_Y_2_11,
    QT_RT_Y_3_3,  QT_RT_Y_3_4,  QT_RT_Y_3_5,  QT_RT_Y_3_6,  QT_RT_Y_3_7,  QT_RT_Y_3_8,
    QT_RT_Y_3_9,  QT_RT_Y_3_10, QT_RT_Y_3_11,
    QT_RT_Y_4_4,  QT_RT_Y_4_5,  QT_RT_Y_4_6,  QT_RT_Y_4_7,  QT_RT_Y_4_8,  QT_RT_Y_4_9,
    QT_RT_Y_4_10, QT_RT_Y_4_11,
    QT_RT_Y_5_5,  QT_RT_Y_5_6,  QT_RT_Y_5_7,  QT_RT_Y_5_8,  QT_RT_Y_5_9,  QT_RT_Y_5_10,
    QT_RT_Y_5_11,
    QT_RT_Y_6_6,  QT_RT_Y_6_7,  QT_RT_Y_6_8,  QT_RT_Y_6_9,  QT_RT_Y_6_10, QT_RT_Y_6_11,
    QT_RT_Y_7_7,  QT_RT_Y_7_8,  QT_RT_Y_7_9,  QT_RT_Y_7_10, QT_RT_Y_7_11,
    QT_RT_Y_8_8,  QT_RT_Y_8_9,  QT_RT_Y_8_10, QT_RT_Y_8_11,
    QT_RT_Y_9_9,  QT_RT_Y_9_10, QT_RT_Y_9_11,
    QT_RT_Y_10_10, QT_RT_Y_10_11,
    QT_RT_Y_11_11,

    /* 3. 3-Hop Anisotropic Bond-Order Message Passing MP_Hop (56) */
    /* H1 std, span, top2 for Q, Lipo, TPSA, EN (12) */
    QT_MP_H1_Q_Std,    QT_MP_H1_Q_Span,    QT_MP_H1_Q_Top2,
    QT_MP_H1_Lipo_Std, QT_MP_H1_Lipo_Span, QT_MP_H1_Lipo_Top2,
    QT_MP_H1_TPSA_Std, QT_MP_H1_TPSA_Span, QT_MP_H1_TPSA_Top2,
    QT_MP_H1_EN_Std,   QT_MP_H1_EN_Span,   QT_MP_H1_EN_Top2,
    /* H2 std, span, top2, bot2 for Q, Lipo, TPSA, Pol, EN, HB (24) */
    QT_MP_H2_Q_Std,    QT_MP_H2_Q_Span,    QT_MP_H2_Q_Top2,    QT_MP_H2_Q_Bot2,
    QT_MP_H2_Lipo_Std, QT_MP_H2_Lipo_Span, QT_MP_H2_Lipo_Top2, QT_MP_H2_Lipo_Bot2,
    QT_MP_H2_TPSA_Std, QT_MP_H2_TPSA_Span, QT_MP_H2_TPSA_Top2, QT_MP_H2_TPSA_Bot2,
    QT_MP_H2_Pol_Std,  QT_MP_H2_Pol_Span,  QT_MP_H2_Pol_Top2,  QT_MP_H2_Pol_Bot2,
    QT_MP_H2_EN_Std,   QT_MP_H2_EN_Span,   QT_MP_H2_EN_Top2,   QT_MP_H2_EN_Bot2,
    QT_MP_H2_HB_Std,   QT_MP_H2_HB_Span,   QT_MP_H2_HB_Top2,   QT_MP_H2_HB_Bot2,
    /* H3 std, span for Q, Lipo, TPSA, EN, Arom (10) */
    QT_MP_H3_Q_Std,    QT_MP_H3_Q_Span,
    QT_MP_H3_Lipo_Std, QT_MP_H3_Lipo_Span,
    QT_MP_H3_TPSA_Std, QT_MP_H3_TPSA_Span,
    QT_MP_H3_EN_Std,   QT_MP_H3_EN_Span,
    QT_MP_H3_Arom_Std, QT_MP_H3_Arom_Span,
    /* D1 RMS & D2 MaxAbs for Q, Lipo, TPSA, Pol, EN (10) */
    QT_MP_D1_Q_RMS,    QT_MP_D2_Q_MaxAbs,
    QT_MP_D1_Lipo_RMS, QT_MP_D2_Lipo_MaxAbs,
    QT_MP_D1_TPSA_RMS, QT_MP_D2_TPSA_MaxAbs,
    QT_MP_D1_Pol_RMS,  QT_MP_D2_Pol_MaxAbs,
    QT_MP_D1_EN_RMS,   QT_MP_D2_EN_MaxAbs,

    /* 4. 4-Lane Quad-SoA Variational Chemical-Patch Eigensolver PQ (32) */
    QT_PQ_Yuk_Q_Hi1,    QT_PQ_Yuk_Q_Lo1,    QT_PQ_Yuk_Q_Gap12,    QT_PQ_Yuk_Q_Span,
    QT_PQ_Yuk_Lipo_Hi1, QT_PQ_Yuk_Lipo_Lo1, QT_PQ_Yuk_Lipo_Gap12, QT_PQ_Yuk_Lipo_Span,
    QT_PQ_Yuk_TPSA_Hi1, QT_PQ_Yuk_TPSA_Lo1, QT_PQ_Yuk_TPSA_Gap12, QT_PQ_Yuk_TPSA_Span,
    QT_PQ_Yuk_EN_Hi1,   QT_PQ_Yuk_EN_Lo1,   QT_PQ_Yuk_EN_Gap12,   QT_PQ_Yuk_EN_Span,
    QT_PQ_BO_Q_Hi1,     QT_PQ_BO_Q_Lo1,     QT_PQ_BO_Q_Gap12,     QT_PQ_BO_Q_Span,
    QT_PQ_BO_Lipo_Hi1,  QT_PQ_BO_Lipo_Lo1,  QT_PQ_BO_Lipo_Gap12,  QT_PQ_BO_Lipo_Span,
    QT_PQ_BO_TPSA_Hi1,  QT_PQ_BO_TPSA_Lo1,  QT_PQ_BO_TPSA_Gap12,  QT_PQ_BO_TPSA_Span,
    QT_PQ_BO_Pol_Hi1,   QT_PQ_BO_Pol_Lo1,   QT_PQ_BO_Pol_Gap12,   QT_PQ_BO_Pol_Span,

    NUM_QSAR_TENSOR_DESCRIPTORS
};

static _Thread_local double g_yuk_tbl[QTENS_YUK_TBL_MAX];
static _Thread_local bool g_yuk_ready = false;

static void qtens_ensure_tables(void) {
    if (g_yuk_ready) return;
    g_yuk_tbl[0] = 0.0;
    for (int d = 1; d < QTENS_YUK_TBL_MAX; d++) {
        g_yuk_tbl[d] = exp(-0.5 * (double)d);
    }
    g_yuk_ready = true;
}

static inline double qtens_yuk_lookup(int d) {
    if (d <= 0) return 0.0;
    if (d < QTENS_YUK_TBL_MAX) return g_yuk_tbl[d];
    return exp(-0.5 * (double)d);
}

static inline double qtens_clean(double v) {
    return isfinite(v) ? v : 0.0;
}

/* Classify heavy atom into one of 12 universal, Kekule/atom-order/explicit-H
 * invariant atomic chemical roles (-1 for plain acyclic sp3 C / other). */
static int classify_atom_role(const molecule_t* mol, const atom_t* a) {
    element_t elem = a->element;
    int nh = attached_h(mol, a);
    int hdeg = heavy_degree(mol, a);

    int max_nonarom_bo = 1;
    bool has_exo_heavy = false;
    for (int j = 0; j < a->num_neighbors; j++) {
        int nb = a->neighbors[j];
        if (mol->atoms[nb].element == ELEM_H) continue;
        const bond_t* b = &mol->bonds[a->neighbor_bonds[j]];
        if (!b->in_ring) has_exo_heavy = true;
        if (!b->aromatic && b->type != BOND_AROMATIC) {
            bond_type_t bt = bond_base_type(b->type);
            int bo = (bt == BOND_TRIPLE) ? 3 : (bt == BOND_DOUBLE) ? 2 : 1;
            if (bo > max_nonarom_bo) max_nonarom_bo = bo;
        }
    }

    if (a->aromatic) {
        if (elem == ELEM_N) {
            return (nh == 0) ? ROLE_AROM_N : ROLE_AROM_HETD;
        }
        if (elem == ELEM_O || elem == ELEM_S) {
            return ROLE_AROM_HETD;
        }
        if (elem == ELEM_C) {
            if (a->ring_count >= 2) return ROLE_AROM_CFUS;
            if (has_exo_heavy || hdeg >= 3) return ROLE_AROM_CSUB;
        }
        return -1;
    }

    if (elem == ELEM_N) {
        if (nh > 0) return ROLE_EXO_NH;
        if (max_nonarom_bo >= 3) return ROLE_PI_HET; /* Nitrile N */
        return ROLE_EXO_NTERT;
    }
    if (elem == ELEM_O || elem == ELEM_S) {
        if (max_nonarom_bo >= 2) return ROLE_PI_HET;
        /* Charge-separated oxo (e.g. [N+](=O)[O-] / [S+]([O-])) treated Kekule-invariantly */
        if (elem == ELEM_O && a->charge < 0 && hdeg == 1) {
            for (int j = 0; j < a->num_neighbors; j++) {
                const atom_t* nb = &mol->atoms[a->neighbors[j]];
                if (nb->element != ELEM_H && nb->charge > 0 &&
                    (nb->element == ELEM_N || nb->element == ELEM_S || nb->element == ELEM_P)) {
                    return ROLE_PI_HET;
                }
            }
        }
        return ROLE_ALIPH_O;
    }
    if (elem == ELEM_F) return ROLE_HAL_F;
    if (elem == ELEM_Cl || elem == ELEM_Br || elem == ELEM_I) return ROLE_HAL_HVY;
    if (elem == ELEM_C) {
        if (max_nonarom_bo >= 2) return ROLE_UNSAT_C;
        if (a->ring_count >= 1) return ROLE_SP3C_RING;
    }
    return -1;
}

/* One sparse row-normalized anisotropic bond-order message-passing step on
 * 8 packed channels per heavy atom (4 NEON float64x2_t registers per atom). */
static void mp_step_8(const fast_graph_t* g, const double* restrict inv_bo_deg,
                      const double* restrict in8, double* restrict out8) {
    const int n = g->n;
    const int* adj_off = g->adj_off;
    const int* adj_to  = g->adj_to;
    const double* adj_bo = g->adj_bo;

    for (int u = 0; u < n; u++) {
        int e0 = adj_off[u], e1 = adj_off[u + 1];
        double invd = inv_bo_deg[u];
        double* dst = out8 + (size_t)u * 8u;
#if QTENS_HAVE_NEON
        float64x2_t s0 = vdupq_n_f64(0.0);
        float64x2_t s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0);
        float64x2_t s3 = vdupq_n_f64(0.0);
        for (int e = e0; e < e1; e++) {
            float64x2_t vw = vdupq_n_f64(adj_bo[e]);
            const double* sv = in8 + (size_t)adj_to[e] * 8u;
            s0 = vfmaq_f64(s0, vw, vld1q_f64(sv));
            s1 = vfmaq_f64(s1, vw, vld1q_f64(sv + 2));
            s2 = vfmaq_f64(s2, vw, vld1q_f64(sv + 4));
            s3 = vfmaq_f64(s3, vw, vld1q_f64(sv + 6));
        }
        float64x2_t vi = vdupq_n_f64(invd);
        vst1q_f64(dst,     vmulq_f64(s0, vi));
        vst1q_f64(dst + 2, vmulq_f64(s1, vi));
        vst1q_f64(dst + 4, vmulq_f64(s2, vi));
        vst1q_f64(dst + 6, vmulq_f64(s3, vi));
#else
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
        for (int e = e0; e < e1; e++) {
            double w = adj_bo[e];
            const double* sv = in8 + (size_t)adj_to[e] * 8u;
            s0 += w * sv[0]; s1 += w * sv[1]; s2 += w * sv[2]; s3 += w * sv[3];
            s4 += w * sv[4]; s5 += w * sv[5]; s6 += w * sv[6]; s7 += w * sv[7];
        }
        dst[0] = s0 * invd; dst[1] = s1 * invd; dst[2] = s2 * invd; dst[3] = s3 * invd;
        dst[4] = s4 * invd; dst[5] = s5 * invd; dst[6] = s6 * invd; dst[7] = s7 * invd;
#endif
    }
}

/* Compute per-channel statistics (std, span, top2_mean, bot2_mean) across n rows
 * of an 8-wide row-major array using NEON accumulators for sums & sums-of-squares. */
typedef struct {
    double std[8];
    double span[8];
    double top2[8];
    double bot2[8];
} mp_stats8_t;

static void compute_mp_stats8(const double* restrict h8, int n, mp_stats8_t* st) {
    memset(st, 0, sizeof(*st));
    if (n <= 0) return;

    double sum[8] = {0}, sum2[8] = {0};
#if QTENS_HAVE_NEON
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    float64x2_t q0 = vdupq_n_f64(0.0), q1 = vdupq_n_f64(0.0);
    float64x2_t q2 = vdupq_n_f64(0.0), q3 = vdupq_n_f64(0.0);
    for (int i = 0; i < n; i++) {
        const double* p = h8 + (size_t)i * 8u;
        float64x2_t v0 = vld1q_f64(p);
        float64x2_t v1 = vld1q_f64(p + 2);
        float64x2_t v2 = vld1q_f64(p + 4);
        float64x2_t v3 = vld1q_f64(p + 6);
        a0 = vaddq_f64(a0, v0); a1 = vaddq_f64(a1, v1);
        a2 = vaddq_f64(a2, v2); a3 = vaddq_f64(a3, v3);
        q0 = vfmaq_f64(q0, v0, v0); q1 = vfmaq_f64(q1, v1, v1);
        q2 = vfmaq_f64(q2, v2, v2); q3 = vfmaq_f64(q3, v3, v3);
    }
    vst1q_f64(sum,      a0); vst1q_f64(sum + 2,  a1);
    vst1q_f64(sum + 4,  a2); vst1q_f64(sum + 6,  a3);
    vst1q_f64(sum2,     q0); vst1q_f64(sum2 + 2, q1);
    vst1q_f64(sum2 + 4, q2); vst1q_f64(sum2 + 6, q3);
#else
    for (int i = 0; i < n; i++) {
        const double* p = h8 + (size_t)i * 8u;
        for (int c = 0; c < 8; c++) {
            double v = p[c];
            sum[c]  += v;
            sum2[c] += v * v;
        }
    }
#endif

    double hi1[8], hi2[8], lo1[8], lo2[8];
    for (int c = 0; c < 8; c++) {
        hi1[c] = -1e300; hi2[c] = -1e300;
        lo1[c] =  1e300; lo2[c] =  1e300;
    }
    for (int i = 0; i < n; i++) {
        const double* p = h8 + (size_t)i * 8u;
        for (int c = 0; c < 8; c++) {
            double v = p[c];
            if (v > hi1[c]) { hi2[c] = hi1[c]; hi1[c] = v; }
            else if (v > hi2[c]) { hi2[c] = v; }
            if (v < lo1[c]) { lo2[c] = lo1[c]; lo1[c] = v; }
            else if (v < lo2[c]) { lo2[c] = v; }
        }
    }

    double inv_n = 1.0 / (double)n;
    for (int c = 0; c < 8; c++) {
        double mu = sum[c] * inv_n;
        double var = sum2[c] * inv_n - mu * mu;
        st->std[c]  = (var > 0.0) ? sqrt(var) : 0.0;
        st->span[c] = hi1[c] - lo1[c];
        st->top2[c] = (n >= 2) ? 0.5 * (hi1[c] + hi2[c]) : hi1[c];
        st->bot2[c] = (n >= 2) ? 0.5 * (lo1[c] + lo2[c]) : lo1[c];
    }
}

/* Compute RMS(a - b) and MaxAbs(c - d) over 8 packed channels using NEON. */
static void compute_mp_diff_stats8(const double* restrict x0,
                                   const double* restrict h1,
                                   const double* restrict h2,
                                   int n,
                                   double d1_rms[8],
                                   double d2_maxabs[8]) {
    memset(d1_rms, 0, 8 * sizeof(double));
    memset(d2_maxabs, 0, 8 * sizeof(double));
    if (n <= 0) return;

#if QTENS_HAVE_NEON
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    float64x2_t m0 = vdupq_n_f64(0.0), m1 = vdupq_n_f64(0.0);
    float64x2_t m2 = vdupq_n_f64(0.0), m3 = vdupq_n_f64(0.0);
    for (int i = 0; i < n; i++) {
        const double* p0 = x0 + (size_t)i * 8u;
        const double* p1 = h1 + (size_t)i * 8u;
        const double* p2 = h2 + (size_t)i * 8u;

        float64x2_t a0 = vsubq_f64(vld1q_f64(p0),     vld1q_f64(p1));
        float64x2_t a1 = vsubq_f64(vld1q_f64(p0 + 2), vld1q_f64(p1 + 2));
        float64x2_t a2 = vsubq_f64(vld1q_f64(p0 + 4), vld1q_f64(p1 + 4));
        float64x2_t a3 = vsubq_f64(vld1q_f64(p0 + 6), vld1q_f64(p1 + 6));
        s0 = vfmaq_f64(s0, a0, a0); s1 = vfmaq_f64(s1, a1, a1);
        s2 = vfmaq_f64(s2, a2, a2); s3 = vfmaq_f64(s3, a3, a3);

        float64x2_t b0 = vabsq_f64(vsubq_f64(vld1q_f64(p1),     vld1q_f64(p2)));
        float64x2_t b1 = vabsq_f64(vsubq_f64(vld1q_f64(p1 + 2), vld1q_f64(p2 + 2)));
        float64x2_t b2 = vabsq_f64(vsubq_f64(vld1q_f64(p1 + 4), vld1q_f64(p2 + 4)));
        float64x2_t b3 = vabsq_f64(vsubq_f64(vld1q_f64(p1 + 6), vld1q_f64(p2 + 6)));
        m0 = vmaxq_f64(m0, b0); m1 = vmaxq_f64(m1, b1);
        m2 = vmaxq_f64(m2, b2); m3 = vmaxq_f64(m3, b3);
    }
    double sq[8];
    vst1q_f64(sq,      s0); vst1q_f64(sq + 2,  s1);
    vst1q_f64(sq + 4,  s2); vst1q_f64(sq + 6,  s3);
    vst1q_f64(d2_maxabs,     m0); vst1q_f64(d2_maxabs + 2, m1);
    vst1q_f64(d2_maxabs + 4, m2); vst1q_f64(d2_maxabs + 6, m3);
    double inv_n = 1.0 / (double)n;
    for (int c = 0; c < 8; c++) d1_rms[c] = sqrt(sq[c] * inv_n);
#else
    double sq[8] = {0};
    for (int i = 0; i < n; i++) {
        const double* p0 = x0 + (size_t)i * 8u;
        const double* p1 = h1 + (size_t)i * 8u;
        const double* p2 = h2 + (size_t)i * 8u;
        for (int c = 0; c < 8; c++) {
            double d1 = p0[c] - p1[c];
            sq[c] += d1 * d1;
            double d2 = fabs(p1[c] - p2[c]);
            if (d2 > d2_maxabs[c]) d2_maxabs[c] = d2;
        }
    }
    double inv_n = 1.0 / (double)n;
    for (int c = 0; c < 8; c++) d1_rms[c] = sqrt(sq[c] * inv_n);
#endif
}

/* Sum Yukawa kernel & sharp-lag counts between two role atom index arrays.
 * For same-role (r1 == r2), scans upper triangle i < j and doubles to match E^T K E. */
static void accum_role_pair(const int16_t* restrict dist, int n,
                            const int* restrict list_a, int cnt_a,
                            const int* restrict list_b, int cnt_b,
                            bool same_role,
                            double* out_yuk,
                            double out_sharp[5]) {
    double yuk = 0.0;
    double sh[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    if (same_role) {
        for (int ia = 0; ia < cnt_a; ia++) {
            const int16_t* row = dist + (size_t)list_a[ia] * (size_t)n;
            int jb = ia + 1;
#if QTENS_HAVE_NEON
            float64x2_t vy = vdupq_n_f64(0.0);
            for (; jb + 1 < cnt_a; jb += 2) {
                int d0 = row[list_a[jb]];
                int d1 = row[list_a[jb + 1]];
                if ((unsigned)(d0 - 1) < 4u) sh[d0] += 1.0;
                if ((unsigned)(d1 - 1) < 4u) sh[d1] += 1.0;
                float64x2_t pair_y = vsetq_lane_f64(qtens_yuk_lookup(d1),
                                                    vdupq_n_f64(qtens_yuk_lookup(d0)), 1);
                vy = vaddq_f64(vy, pair_y);
            }
            yuk += vgetq_lane_f64(vy, 0) + vgetq_lane_f64(vy, 1);
#endif
            for (; jb < cnt_a; jb++) {
                int d = row[list_a[jb]];
                if ((unsigned)(d - 1) < 4u) sh[d] += 1.0;
                yuk += qtens_yuk_lookup(d);
            }
        }
        *out_yuk = 2.0 * yuk;
        for (int k = 1; k <= 4; k++) out_sharp[k] = 2.0 * sh[k];
    } else {
        for (int ia = 0; ia < cnt_a; ia++) {
            const int16_t* row = dist + (size_t)list_a[ia] * (size_t)n;
            int jb = 0;
#if QTENS_HAVE_NEON
            float64x2_t vy = vdupq_n_f64(0.0);
            for (; jb + 1 < cnt_b; jb += 2) {
                int d0 = row[list_b[jb]];
                int d1 = row[list_b[jb + 1]];
                if ((unsigned)(d0 - 1) < 4u) sh[d0] += 1.0;
                if ((unsigned)(d1 - 1) < 4u) sh[d1] += 1.0;
                float64x2_t pair_y = vsetq_lane_f64(qtens_yuk_lookup(d1),
                                                    vdupq_n_f64(qtens_yuk_lookup(d0)), 1);
                vy = vaddq_f64(vy, pair_y);
            }
            yuk += vgetq_lane_f64(vy, 0) + vgetq_lane_f64(vy, 1);
#endif
            for (; jb < cnt_b; jb++) {
                int d = row[list_b[jb]];
                if ((unsigned)(d - 1) < 4u) sh[d] += 1.0;
                yuk += qtens_yuk_lookup(d);
            }
        }
        *out_yuk = yuk;
        for (int k = 1; k <= 4; k++) out_sharp[k] = sh[k];
    }
}

static inline void store_pq4(descriptor_value_t* values, int base_idx,
                             const double ext6[6], int n) {
    double hi1 = qtens_clean(ext6[0]);
    double hi2 = (n >= 2) ? qtens_clean(ext6[1]) : 0.0;
    double lo1 = qtens_clean(ext6[3]);
    values[base_idx + 0].d = hi1;
    values[base_idx + 1].d = lo1;
    values[base_idx + 2].d = (n >= 2) ? qtens_clean(hi1 - hi2) : 0.0;
    values[base_idx + 3].d = qtens_clean(hi1 - lo1);
}

static int compute_qsar_tensor_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    memset(values, 0, NUM_QSAR_TENSOR_DESCRIPTORS * sizeof(*values));

    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return -1;
    const int n = g->n;
    if (n <= 0) return NUM_QSAR_TENSOR_DESCRIPTORS;

    const double* charges = gasteiger_charges(mol);
    if (!charges) return -1;
    if (!fast_graph_ensure_bfs(g)) return -1;

    qtens_ensure_tables();

    /* Per-atom work buffer (stack for n <= 128, heap above):
     *   4 * (n * 8) doubles for x0, h1, h2, h3  (32 * n)
     *   6 * n doubles for inv_bo_deg, d0..d4    ( 6 * n)  -> 38 * n doubles
     * Plus int buffer for grouped role lists: n ints. */
    const size_t sn = (size_t)n;
    double stack_dbuf[QTENS_STACK_ATOMS * 38];
    int stack_ibuf[QTENS_STACK_ATOMS * 2];
    double* dbuf = (n <= QTENS_STACK_ATOMS) ? stack_dbuf : malloc(sn * 38u * sizeof(double));
    int* ibuf    = (n <= QTENS_STACK_ATOMS) ? stack_ibuf : malloc(sn * 2u * sizeof(int));
    if (!dbuf || !ibuf) {
        if (dbuf != stack_dbuf) free(dbuf);
        if (ibuf != stack_ibuf) free(ibuf);
        return -1;
    }

    double* x0         = dbuf + sn * 0u;   /* n * 8 */
    double* h1         = dbuf + sn * 8u;   /* n * 8 */
    double* h2         = dbuf + sn * 16u;  /* n * 8 */
    double* h3         = dbuf + sn * 24u;  /* n * 8 */
    double* inv_bo_deg = dbuf + sn * 32u;  /* n */
    double* diag_q     = dbuf + sn * 33u;  /* n */
    double* diag_lipo  = dbuf + sn * 34u;  /* n */
    double* diag_tpsa  = dbuf + sn * 35u;  /* n */
    double* diag_en    = dbuf + sn * 36u;  /* n */
    double* diag_pol   = dbuf + sn * 37u;  /* n */

    int* atom_role = ibuf;
    int* role_pool = ibuf + n;
    int role_cnt[QTENS_NUM_ROLES] = {0};
    int role_off[QTENS_NUM_ROLES + 1];

    /* 1. Extract atomic signals + classify 12 disjoint roles */
    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);

        double qi   = isfinite(charges[ai]) ? charges[ai] : 0.0;
        double lpi  = wc_contributions[wc_atom_type(mol, a)].logp;
        double tpi  = ertl_tpsa(mol, a);
        double poli = ep->polz;
        double eni  = ep->en - 2.55;
        double vdwi = labute_atom_area(mol, a, NULL);

        int nh = attached_h(mol, a);
        double hbd = ((a->element == ELEM_N || a->element == ELEM_O || a->element == ELEM_S) && nh > 0)
                     ? (double)nh : 0.0;
        double hba = 0.0;
        if ((a->element == ELEM_N || a->element == ELEM_O || a->element == ELEM_F) && a->charge <= 0) {
            if (!(a->element == ELEM_N && a->aromatic && nh > 0)) {
                hba = 1.0;
            }
        }

        double* row = x0 + (size_t)i * 8u;
        row[0] = qi;
        row[1] = lpi;
        row[2] = tpi * 0.05;
        row[3] = poli;
        row[4] = eni;
        row[5] = vdwi * 0.1;
        row[6] = hbd - hba;
        row[7] = a->aromatic ? 1.0 : 0.0;

        diag_q[i]    = qi * 4.0;
        diag_lipo[i] = lpi;
        diag_tpsa[i] = tpi / 15.0;
        diag_en[i]   = eni * 2.0;
        diag_pol[i]  = poli;

        double bo_sum = 0.0;
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            bo_sum += g->adj_bo[e];
        }
        inv_bo_deg[i] = (bo_sum > 1e-12) ? (1.0 / bo_sum) : 0.0;

        int r = classify_atom_role(mol, a);
        atom_role[i] = r;
        if (r >= 0) role_cnt[r]++;
    }

    /* Compact CSR-like grouping of atoms by role */
    role_off[0] = 0;
    for (int r = 0; r < QTENS_NUM_ROLES; r++) {
        role_off[r + 1] = role_off[r] + role_cnt[r];
    }
    int role_cur[QTENS_NUM_ROLES];
    memcpy(role_cur, role_off, sizeof(role_cur));
    for (int i = 0; i < n; i++) {
        int r = atom_role[i];
        if (r >= 0) role_pool[role_cur[r]++] = i;
    }

    /* =========================================================================
     * Engines 1 & 2: Fused NEON 12-Role Yukawa & Sharp-Lag Tensor (146 descs)
     * ========================================================================= */
    double sharp_mat[5][QTENS_NUM_ROLES][QTENS_NUM_ROLES];
    memset(sharp_mat, 0, sizeof(sharp_mat));

    int yuk_slot = QT_RT_Y_0_0;
    for (int r1 = 0; r1 < QTENS_NUM_ROLES; r1++) {
        const int* la = role_pool + role_off[r1];
        int ca = role_cnt[r1];
        for (int r2 = r1; r2 < QTENS_NUM_ROLES; r2++) {
            const int* lb = role_pool + role_off[r2];
            int cb = role_cnt[r2];
            double yval = 0.0;
            if (ca > 0 && cb > 0) {
                double sh[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                accum_role_pair(g->dist, n, la, ca, lb, cb, (r1 == r2), &yval, sh);
                for (int k = 1; k <= 4; k++) {
                    sharp_mat[k][r1][r2] = sh[k];
                    sharp_mat[k][r2][r1] = sh[k];
                }
            }
            values[yuk_slot++].d = qtens_clean(yval);
        }
    }

    /* Populate the 68 curated universal sharp-lag tensor entries */
    static const uint8_t sharp_spec[68][3] = {
        /* d=1 (18) */
        {1, 0, 5}, {1, 0, 6}, {1, 1, 5}, {1, 1, 6}, {1, 2, 6}, {1, 2, 9},
        {1, 3, 6}, {1, 3, 9}, {1, 3, 11}, {1, 4, 9}, {1, 5, 5}, {1, 5, 6},
        {1, 6, 7}, {1, 6, 8}, {1, 6, 10}, {1, 6, 11}, {1, 9, 9}, {1, 10, 11},
        /* d=2 (22) */
        {2, 0, 0}, {2, 0, 1}, {2, 0, 2}, {2, 0, 5}, {2, 0, 6}, {2, 0, 3},
        {2, 1, 2}, {2, 1, 5}, {2, 2, 4}, {2, 2, 5}, {2, 2, 6}, {2, 3, 4},
        {2, 3, 5}, {2, 4, 9}, {2, 5, 6}, {2, 5, 10}, {2, 6, 6}, {2, 7, 8},
        {2, 7, 7}, {2, 8, 8}, {2, 10, 10}, {2, 9, 6},
        /* d=3 (16) */
        {3, 0, 2}, {3, 0, 3}, {3, 0, 5}, {3, 0, 8}, {3, 0, 10}, {3, 1, 2},
        {3, 2, 5}, {3, 2, 7}, {3, 2, 8}, {3, 2, 10}, {3, 3, 5}, {3, 4, 6},
        {3, 5, 10}, {3, 6, 8}, {3, 7, 8}, {3, 10, 10},
        /* d=4 (12) */
        {4, 0, 2}, {4, 0, 3}, {4, 0, 8}, {4, 0, 10}, {4, 2, 7}, {4, 2, 8},
        {4, 2, 10}, {4, 3, 8}, {4, 5, 8}, {4, 5, 10}, {4, 6, 8}, {4, 10, 11}
    };
    for (int k = 0; k < 68; k++) {
        values[QT_RT_S_d1_0_5 + k].d =
            sharp_mat[sharp_spec[k][0]][sharp_spec[k][1]][sharp_spec[k][2]];
    }

    /* =========================================================================
     * Engine 3: 3-Hop Anisotropic Bond-Order Message Passing (56 descs)
     * ========================================================================= */
    mp_step_8(g, inv_bo_deg, x0, h1);
    mp_step_8(g, inv_bo_deg, h1, h2);
    mp_step_8(g, inv_bo_deg, h2, h3);

    mp_stats8_t st1, st2, st3;
    compute_mp_stats8(h1, n, &st1);
    compute_mp_stats8(h2, n, &st2);
    compute_mp_stats8(h3, n, &st3);

    double d1_rms[8], d2_maxabs[8];
    compute_mp_diff_stats8(x0, h1, h2, n, d1_rms, d2_maxabs);

    /* H1 (12): Q, Lipo, TPSA, EN -> std, span, top2 */
    static const int h1_ch[4] = {0, 1, 2, 4};
    for (int k = 0; k < 4; k++) {
        int c = h1_ch[k];
        int base = QT_MP_H1_Q_Std + k * 3;
        values[base + 0].d = qtens_clean(st1.std[c]);
        values[base + 1].d = qtens_clean(st1.span[c]);
        values[base + 2].d = qtens_clean(st1.top2[c]);
    }
    /* H2 (24): Q, Lipo, TPSA, Pol, EN, HB -> std, span, top2, bot2 */
    static const int h2_ch[6] = {0, 1, 2, 3, 4, 6};
    for (int k = 0; k < 6; k++) {
        int c = h2_ch[k];
        int base = QT_MP_H2_Q_Std + k * 4;
        values[base + 0].d = qtens_clean(st2.std[c]);
        values[base + 1].d = qtens_clean(st2.span[c]);
        values[base + 2].d = qtens_clean(st2.top2[c]);
        values[base + 3].d = qtens_clean(st2.bot2[c]);
    }
    /* H3 (10): Q, Lipo, TPSA, EN, Arom -> std, span */
    static const int h3_ch[5] = {0, 1, 2, 4, 7};
    for (int k = 0; k < 5; k++) {
        int c = h3_ch[k];
        int base = QT_MP_H3_Q_Std + k * 2;
        values[base + 0].d = qtens_clean(st3.std[c]);
        values[base + 1].d = qtens_clean(st3.span[c]);
    }
    /* D1 RMS & D2 MaxAbs (10): Q, Lipo, TPSA, Pol, EN */
    static const int d_ch[5] = {0, 1, 2, 3, 4};
    for (int k = 0; k < 5; k++) {
        int c = d_ch[k];
        int base = QT_MP_D1_Q_RMS + k * 2;
        values[base + 0].d = qtens_clean(d1_rms[c]);
        values[base + 1].d = qtens_clean(d2_maxabs[c]);
    }

    /* =========================================================================
     * Engine 4: 4-Lane Quad-SoA NEON Variational Chemical-Patch Eigensolver (32)
     * ========================================================================= */
    if (n <= QTENS_MAX_SPECTRAL) {
        double stack_mat[QTENS_STACK_SPEC * QTENS_STACK_SPEC];
        double* mat = (n <= QTENS_STACK_SPEC)
                      ? stack_mat
                      : malloc(sn * sn * sizeof(double));
        if (mat) {
            double o0[6], o1[6], o2[6], o3[6];

            /* Quad 1: Yukawa Spatial Patch Hamiltonian B_yuk = 0.5 * exp(-0.5 D) */
            for (int i = 0; i < n; i++) {
                const int16_t* drow = g->dist + (size_t)i * sn;
                double* mrow = mat + (size_t)i * sn;
                mrow[i] = 0.0;
                for (int j = i + 1; j < n; j++) {
                    double v = 0.5 * qtens_yuk_lookup(drow[j]);
                    mrow[j] = v;
                    mat[(size_t)j * sn + (size_t)i] = v;
                }
            }
            if (fast_bcut_quad_extrema6(mat, diag_q, diag_lipo, diag_tpsa, diag_en,
                                        n, o0, o1, o2, o3) == CCHEM_OK) {
                store_pq4(values, QT_PQ_Yuk_Q_Hi1,    o0, n);
                store_pq4(values, QT_PQ_Yuk_Lipo_Hi1, o1, n);
                store_pq4(values, QT_PQ_Yuk_TPSA_Hi1, o2, n);
                store_pq4(values, QT_PQ_Yuk_EN_Hi1,   o3, n);
            }

            /* Quad 2: Bond-Order Huckel Patch Hamiltonian B_bo = 0.35 * A_bo */
            memset(mat, 0, sn * sn * sizeof(double));
            for (int u = 0; u < n; u++) {
                double* mrow = mat + (size_t)u * sn;
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    mrow[g->adj_to[e]] = 0.35 * g->adj_bo[e];
                }
            }
            if (fast_bcut_quad_extrema6(mat, diag_q, diag_lipo, diag_tpsa, diag_pol,
                                        n, o0, o1, o2, o3) == CCHEM_OK) {
                store_pq4(values, QT_PQ_BO_Q_Hi1,    o0, n);
                store_pq4(values, QT_PQ_BO_Lipo_Hi1, o1, n);
                store_pq4(values, QT_PQ_BO_TPSA_Hi1, o2, n);
                store_pq4(values, QT_PQ_BO_Pol_Hi1,  o3, n);
            }

            if (mat != stack_mat) free(mat);
        }
    }

    if (dbuf != stack_dbuf) free(dbuf);
    if (ibuf != stack_ibuf) free(ibuf);
    return NUM_QSAR_TENSOR_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_tensor_all, NUM_QSAR_TENSOR_DESCRIPTORS)

#define QSAR_TENSOR_LIST(X) \
    /* 1. Sharp-Lag 12-Role Interaction Tensor (68) */ \
    X(RT_S_d1_0_5,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromN-AromCFus") \
    X(RT_S_d1_0_6,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromN-AromCSub") \
    X(RT_S_d1_1_5,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromHetD-AromCFus") \
    X(RT_S_d1_1_6,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromHetD-AromCSub") \
    X(RT_S_d1_2_6,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor ExoNH-AromCSub") \
    X(RT_S_d1_2_9,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor ExoNH-UnsatC") \
    X(RT_S_d1_3_6,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor ExoNTert-AromCSub") \
    X(RT_S_d1_3_9,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor ExoNTert-UnsatC") \
    X(RT_S_d1_3_11,   DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor ExoNTert-Sp3CRing") \
    X(RT_S_d1_4_9,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor PiHet-UnsatC") \
    X(RT_S_d1_5_5,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromCFus-AromCFus") \
    X(RT_S_d1_5_6,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromCFus-AromCSub") \
    X(RT_S_d1_6_7,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromCSub-HalF") \
    X(RT_S_d1_6_8,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromCSub-HalHvy") \
    X(RT_S_d1_6_10,   DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromCSub-AliphO") \
    X(RT_S_d1_6_11,   DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AromCSub-Sp3CRing") \
    X(RT_S_d1_9_9,    DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor UnsatC-UnsatC") \
    X(RT_S_d1_10_11,  DESC_CATEGORY_COUNTS,     "Sharp d=1 role-tensor AliphO-Sp3CRing") \
    X(RT_S_d2_0_0,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromN-AromN") \
    X(RT_S_d2_0_1,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromN-AromHetD") \
    X(RT_S_d2_0_2,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromN-ExoNH") \
    X(RT_S_d2_0_5,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromN-AromCFus") \
    X(RT_S_d2_0_6,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromN-AromCSub") \
    X(RT_S_d2_0_3,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromN-ExoNTert") \
    X(RT_S_d2_1_2,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromHetD-ExoNH") \
    X(RT_S_d2_1_5,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromHetD-AromCFus") \
    X(RT_S_d2_2_4,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor ExoNH-PiHet") \
    X(RT_S_d2_2_5,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor ExoNH-AromCFus") \
    X(RT_S_d2_2_6,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor ExoNH-AromCSub") \
    X(RT_S_d2_3_4,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor ExoNTert-PiHet") \
    X(RT_S_d2_3_5,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor ExoNTert-AromCFus") \
    X(RT_S_d2_4_9,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor PiHet-UnsatC") \
    X(RT_S_d2_5_6,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromCFus-AromCSub") \
    X(RT_S_d2_5_10,   DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromCFus-AliphO") \
    X(RT_S_d2_6_6,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AromCSub-AromCSub") \
    X(RT_S_d2_7_8,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor HalF-HalHvy") \
    X(RT_S_d2_7_7,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor HalF-HalF") \
    X(RT_S_d2_8_8,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor HalHvy-HalHvy") \
    X(RT_S_d2_10_10,  DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor AliphO-AliphO") \
    X(RT_S_d2_9_6,    DESC_CATEGORY_COUNTS,     "Sharp d=2 role-tensor UnsatC-AromCSub") \
    X(RT_S_d3_0_2,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromN-ExoNH") \
    X(RT_S_d3_0_3,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromN-ExoNTert") \
    X(RT_S_d3_0_5,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromN-AromCFus") \
    X(RT_S_d3_0_8,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromN-HalHvy") \
    X(RT_S_d3_0_10,   DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromN-AliphO") \
    X(RT_S_d3_1_2,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromHetD-ExoNH") \
    X(RT_S_d3_2_5,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor ExoNH-AromCFus") \
    X(RT_S_d3_2_7,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor ExoNH-HalF") \
    X(RT_S_d3_2_8,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor ExoNH-HalHvy") \
    X(RT_S_d3_2_10,   DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor ExoNH-AliphO") \
    X(RT_S_d3_3_5,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor ExoNTert-AromCFus") \
    X(RT_S_d3_4_6,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor PiHet-AromCSub") \
    X(RT_S_d3_5_10,   DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromCFus-AliphO") \
    X(RT_S_d3_6_8,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AromCSub-HalHvy") \
    X(RT_S_d3_7_8,    DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor HalF-HalHvy") \
    X(RT_S_d3_10_10,  DESC_CATEGORY_COUNTS,     "Sharp d=3 role-tensor AliphO-AliphO") \
    X(RT_S_d4_0_2,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AromN-ExoNH") \
    X(RT_S_d4_0_3,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AromN-ExoNTert") \
    X(RT_S_d4_0_8,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AromN-HalHvy") \
    X(RT_S_d4_0_10,   DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AromN-AliphO") \
    X(RT_S_d4_2_7,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor ExoNH-HalF") \
    X(RT_S_d4_2_8,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor ExoNH-HalHvy") \
    X(RT_S_d4_2_10,   DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor ExoNH-AliphO") \
    X(RT_S_d4_3_8,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor ExoNTert-HalHvy") \
    X(RT_S_d4_5_8,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AromCFus-HalHvy") \
    X(RT_S_d4_5_10,   DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AromCFus-AliphO") \
    X(RT_S_d4_6_8,    DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AromCSub-HalHvy") \
    X(RT_S_d4_10_11,  DESC_CATEGORY_COUNTS,     "Sharp d=4 role-tensor AliphO-Sp3CRing") \
    /* 2. Yukawa-Screened 12-Role Upper-Triangle Tensor (78) */ \
    X(RT_Y_0_0,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-AromN") \
    X(RT_Y_0_1,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-AromHetD") \
    X(RT_Y_0_2,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-ExoNH") \
    X(RT_Y_0_3,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-ExoNTert") \
    X(RT_Y_0_4,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-PiHet") \
    X(RT_Y_0_5,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-AromCFus") \
    X(RT_Y_0_6,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-AromCSub") \
    X(RT_Y_0_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-HalF") \
    X(RT_Y_0_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-HalHvy") \
    X(RT_Y_0_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-UnsatC") \
    X(RT_Y_0_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-AliphO") \
    X(RT_Y_0_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromN-Sp3CRing") \
    X(RT_Y_1_1,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-AromHetD") \
    X(RT_Y_1_2,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-ExoNH") \
    X(RT_Y_1_3,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-ExoNTert") \
    X(RT_Y_1_4,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-PiHet") \
    X(RT_Y_1_5,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-AromCFus") \
    X(RT_Y_1_6,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-AromCSub") \
    X(RT_Y_1_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-HalF") \
    X(RT_Y_1_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-HalHvy") \
    X(RT_Y_1_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-UnsatC") \
    X(RT_Y_1_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-AliphO") \
    X(RT_Y_1_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromHetD-Sp3CRing") \
    X(RT_Y_2_2,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-ExoNH") \
    X(RT_Y_2_3,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-ExoNTert") \
    X(RT_Y_2_4,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-PiHet") \
    X(RT_Y_2_5,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-AromCFus") \
    X(RT_Y_2_6,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-AromCSub") \
    X(RT_Y_2_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-HalF") \
    X(RT_Y_2_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-HalHvy") \
    X(RT_Y_2_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-UnsatC") \
    X(RT_Y_2_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-AliphO") \
    X(RT_Y_2_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNH-Sp3CRing") \
    X(RT_Y_3_3,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-ExoNTert") \
    X(RT_Y_3_4,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-PiHet") \
    X(RT_Y_3_5,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-AromCFus") \
    X(RT_Y_3_6,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-AromCSub") \
    X(RT_Y_3_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-HalF") \
    X(RT_Y_3_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-HalHvy") \
    X(RT_Y_3_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-UnsatC") \
    X(RT_Y_3_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-AliphO") \
    X(RT_Y_3_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor ExoNTert-Sp3CRing") \
    X(RT_Y_4_4,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-PiHet") \
    X(RT_Y_4_5,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-AromCFus") \
    X(RT_Y_4_6,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-AromCSub") \
    X(RT_Y_4_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-HalF") \
    X(RT_Y_4_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-HalHvy") \
    X(RT_Y_4_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-UnsatC") \
    X(RT_Y_4_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-AliphO") \
    X(RT_Y_4_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor PiHet-Sp3CRing") \
    X(RT_Y_5_5,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCFus-AromCFus") \
    X(RT_Y_5_6,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCFus-AromCSub") \
    X(RT_Y_5_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCFus-HalF") \
    X(RT_Y_5_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCFus-HalHvy") \
    X(RT_Y_5_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCFus-UnsatC") \
    X(RT_Y_5_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCFus-AliphO") \
    X(RT_Y_5_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCFus-Sp3CRing") \
    X(RT_Y_6_6,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCSub-AromCSub") \
    X(RT_Y_6_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCSub-HalF") \
    X(RT_Y_6_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCSub-HalHvy") \
    X(RT_Y_6_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCSub-UnsatC") \
    X(RT_Y_6_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCSub-AliphO") \
    X(RT_Y_6_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AromCSub-Sp3CRing") \
    X(RT_Y_7_7,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalF-HalF") \
    X(RT_Y_7_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalF-HalHvy") \
    X(RT_Y_7_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalF-UnsatC") \
    X(RT_Y_7_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalF-AliphO") \
    X(RT_Y_7_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalF-Sp3CRing") \
    X(RT_Y_8_8,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalHvy-HalHvy") \
    X(RT_Y_8_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalHvy-UnsatC") \
    X(RT_Y_8_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalHvy-AliphO") \
    X(RT_Y_8_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor HalHvy-Sp3CRing") \
    X(RT_Y_9_9,   DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor UnsatC-UnsatC") \
    X(RT_Y_9_10,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor UnsatC-AliphO") \
    X(RT_Y_9_11,  DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor UnsatC-Sp3CRing") \
    X(RT_Y_10_10, DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AliphO-AliphO") \
    X(RT_Y_10_11, DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor AliphO-Sp3CRing") \
    X(RT_Y_11_11, DESC_CATEGORY_PROPERTIES, "Yukawa role-tensor Sp3CRing-Sp3CRing") \
    /* 3. 3-Hop Anisotropic Bond-Order Message Passing (56) */ \
    X(MP_H1_Q_Std,       DESC_CATEGORY_ELECTRONIC, "1-hop bond-order MP charge std") \
    X(MP_H1_Q_Span,      DESC_CATEGORY_ELECTRONIC, "1-hop bond-order MP charge span") \
    X(MP_H1_Q_Top2,      DESC_CATEGORY_ELECTRONIC, "1-hop bond-order MP charge top-2 mean") \
    X(MP_H1_Lipo_Std,    DESC_CATEGORY_PROPERTIES, "1-hop bond-order MP LogP std") \
    X(MP_H1_Lipo_Span,   DESC_CATEGORY_PROPERTIES, "1-hop bond-order MP LogP span") \
    X(MP_H1_Lipo_Top2,   DESC_CATEGORY_PROPERTIES, "1-hop bond-order MP LogP top-2 mean") \
    X(MP_H1_TPSA_Std,    DESC_CATEGORY_PROPERTIES, "1-hop bond-order MP TPSA std") \
    X(MP_H1_TPSA_Span,   DESC_CATEGORY_PROPERTIES, "1-hop bond-order MP TPSA span") \
    X(MP_H1_TPSA_Top2,   DESC_CATEGORY_PROPERTIES, "1-hop bond-order MP TPSA top-2 mean") \
    X(MP_H1_EN_Std,      DESC_CATEGORY_ELECTRONIC, "1-hop bond-order MP Pauling EN std") \
    X(MP_H1_EN_Span,     DESC_CATEGORY_ELECTRONIC, "1-hop bond-order MP Pauling EN span") \
    X(MP_H1_EN_Top2,     DESC_CATEGORY_ELECTRONIC, "1-hop bond-order MP Pauling EN top-2 mean") \
    X(MP_H2_Q_Std,       DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP charge std") \
    X(MP_H2_Q_Span,      DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP charge span") \
    X(MP_H2_Q_Top2,      DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP charge top-2 mean") \
    X(MP_H2_Q_Bot2,      DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP charge bottom-2 mean") \
    X(MP_H2_Lipo_Std,    DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP LogP std") \
    X(MP_H2_Lipo_Span,   DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP LogP span") \
    X(MP_H2_Lipo_Top2,   DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP LogP top-2 mean") \
    X(MP_H2_Lipo_Bot2,   DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP LogP bottom-2 mean") \
    X(MP_H2_TPSA_Std,    DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP TPSA std") \
    X(MP_H2_TPSA_Span,   DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP TPSA span") \
    X(MP_H2_TPSA_Top2,   DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP TPSA top-2 mean") \
    X(MP_H2_TPSA_Bot2,   DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP TPSA bottom-2 mean") \
    X(MP_H2_Pol_Std,     DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP polarizability std") \
    X(MP_H2_Pol_Span,    DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP polarizability span") \
    X(MP_H2_Pol_Top2,    DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP polarizability top-2 mean") \
    X(MP_H2_Pol_Bot2,    DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP polarizability bottom-2 mean") \
    X(MP_H2_EN_Std,      DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP Pauling EN std") \
    X(MP_H2_EN_Span,     DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP Pauling EN span") \
    X(MP_H2_EN_Top2,     DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP Pauling EN top-2 mean") \
    X(MP_H2_EN_Bot2,     DESC_CATEGORY_ELECTRONIC, "2-hop bond-order MP Pauling EN bottom-2 mean") \
    X(MP_H2_HB_Std,      DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP H-bond balance std") \
    X(MP_H2_HB_Span,     DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP H-bond balance span") \
    X(MP_H2_HB_Top2,     DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP H-bond balance top-2 mean") \
    X(MP_H2_HB_Bot2,     DESC_CATEGORY_PROPERTIES, "2-hop bond-order MP H-bond balance bottom-2 mean") \
    X(MP_H3_Q_Std,       DESC_CATEGORY_ELECTRONIC, "3-hop bond-order MP charge std") \
    X(MP_H3_Q_Span,      DESC_CATEGORY_ELECTRONIC, "3-hop bond-order MP charge span") \
    X(MP_H3_Lipo_Std,    DESC_CATEGORY_PROPERTIES, "3-hop bond-order MP LogP std") \
    X(MP_H3_Lipo_Span,   DESC_CATEGORY_PROPERTIES, "3-hop bond-order MP LogP span") \
    X(MP_H3_TPSA_Std,    DESC_CATEGORY_PROPERTIES, "3-hop bond-order MP TPSA std") \
    X(MP_H3_TPSA_Span,   DESC_CATEGORY_PROPERTIES, "3-hop bond-order MP TPSA span") \
    X(MP_H3_EN_Std,      DESC_CATEGORY_ELECTRONIC, "3-hop bond-order MP Pauling EN std") \
    X(MP_H3_EN_Span,     DESC_CATEGORY_ELECTRONIC, "3-hop bond-order MP Pauling EN span") \
    X(MP_H3_Arom_Std,    DESC_CATEGORY_PROPERTIES, "3-hop bond-order MP aromaticity std") \
    X(MP_H3_Arom_Span,   DESC_CATEGORY_PROPERTIES, "3-hop bond-order MP aromaticity span") \
    X(MP_D1_Q_RMS,       DESC_CATEGORY_ELECTRONIC, "1-hop local contrast RMS charge") \
    X(MP_D2_Q_MaxAbs,    DESC_CATEGORY_ELECTRONIC, "2-hop band-pass contrast max-abs charge") \
    X(MP_D1_Lipo_RMS,    DESC_CATEGORY_PROPERTIES, "1-hop local contrast RMS LogP") \
    X(MP_D2_Lipo_MaxAbs, DESC_CATEGORY_PROPERTIES, "2-hop band-pass contrast max-abs LogP") \
    X(MP_D1_TPSA_RMS,    DESC_CATEGORY_PROPERTIES, "1-hop local contrast RMS TPSA") \
    X(MP_D2_TPSA_MaxAbs, DESC_CATEGORY_PROPERTIES, "2-hop band-pass contrast max-abs TPSA") \
    X(MP_D1_Pol_RMS,     DESC_CATEGORY_ELECTRONIC, "1-hop local contrast RMS polarizability") \
    X(MP_D2_Pol_MaxAbs,  DESC_CATEGORY_ELECTRONIC, "2-hop band-pass contrast max-abs polarizability") \
    X(MP_D1_EN_RMS,      DESC_CATEGORY_ELECTRONIC, "1-hop local contrast RMS Pauling EN") \
    X(MP_D2_EN_MaxAbs,   DESC_CATEGORY_ELECTRONIC, "2-hop band-pass contrast max-abs Pauling EN") \
    /* 4. 4-Lane Quad-SoA Variational Chemical-Patch Eigensolver (32) */ \
    X(PQ_Yuk_Q_Hi1,      DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian charge hi1") \
    X(PQ_Yuk_Q_Lo1,      DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian charge lo1") \
    X(PQ_Yuk_Q_Gap12,    DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian charge monopole-bipole gap") \
    X(PQ_Yuk_Q_Span,     DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian charge spectral span") \
    X(PQ_Yuk_Lipo_Hi1,   DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian LogP hi1") \
    X(PQ_Yuk_Lipo_Lo1,   DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian LogP lo1") \
    X(PQ_Yuk_Lipo_Gap12, DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian LogP monopole-bipole gap") \
    X(PQ_Yuk_Lipo_Span,  DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian LogP spectral span") \
    X(PQ_Yuk_TPSA_Hi1,   DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian TPSA hi1") \
    X(PQ_Yuk_TPSA_Lo1,   DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian TPSA lo1") \
    X(PQ_Yuk_TPSA_Gap12, DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian TPSA monopole-bipole gap") \
    X(PQ_Yuk_TPSA_Span,  DESC_CATEGORY_PROPERTIES, "Yukawa patch Hamiltonian TPSA spectral span") \
    X(PQ_Yuk_EN_Hi1,     DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian EN hi1") \
    X(PQ_Yuk_EN_Lo1,     DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian EN lo1") \
    X(PQ_Yuk_EN_Gap12,   DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian EN monopole-bipole gap") \
    X(PQ_Yuk_EN_Span,    DESC_CATEGORY_ELECTRONIC, "Yukawa patch Hamiltonian EN spectral span") \
    X(PQ_BO_Q_Hi1,       DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian charge hi1") \
    X(PQ_BO_Q_Lo1,       DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian charge lo1") \
    X(PQ_BO_Q_Gap12,     DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian charge gap12") \
    X(PQ_BO_Q_Span,      DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian charge span") \
    X(PQ_BO_Lipo_Hi1,    DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian LogP hi1") \
    X(PQ_BO_Lipo_Lo1,    DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian LogP lo1") \
    X(PQ_BO_Lipo_Gap12,  DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian LogP gap12") \
    X(PQ_BO_Lipo_Span,   DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian LogP span") \
    X(PQ_BO_TPSA_Hi1,    DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian TPSA hi1") \
    X(PQ_BO_TPSA_Lo1,    DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian TPSA lo1") \
    X(PQ_BO_TPSA_Gap12,  DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian TPSA gap12") \
    X(PQ_BO_TPSA_Span,   DESC_CATEGORY_PROPERTIES, "Bond-order patch Hamiltonian TPSA span") \
    X(PQ_BO_Pol_Hi1,     DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian polarizability hi1") \
    X(PQ_BO_Pol_Lo1,     DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian polarizability lo1") \
    X(PQ_BO_Pol_Gap12,   DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian polarizability gap12") \
    X(PQ_BO_Pol_Span,    DESC_CATEGORY_ELECTRONIC, "Bond-order patch Hamiltonian polarizability span")

#define DEFINE_QT_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QT_##key, value); \
}
QSAR_TENSOR_LIST(DEFINE_QT_FN)

void descriptors_register_qsar_tensor(void) {
#define DEFINE_QT_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_TENSOR_LIST(DEFINE_QT_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_TENSOR_DESCRIPTORS,
                   "Missing QSAR tensor descriptor definition");
    for (int i = 0; i < NUM_QSAR_TENSOR_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
