/* Original Frontier Multi-Domain Low-Collinearity ARM NEON Descriptors (104).
 *
 * Six genuinely orthogonal chemical, stereoelectronic, conformational, metabolic,
 * protomeric, and higher-order graph-dynamical worlds screened for low collinearity
 * (max |r_old| < 0.85 against all 3,449 existing descriptors and low mutual overlap)
 * and strong multi-domain QSAR signal, vectorized with ARM NEON (float64x2_t FMA)
 * with exact scalar fallback and strict atom-order, Kekule, and explicit-H invariance:
 *
 *  1. Chiral3D_ (16): Topological stereocenter branch-property asymmetry, inter-ring
 *     3D sp3-elbow hinges & substituent polarity/span, out-of-plane sp3 ring exits,
 *     and stereocenter-to-pharmacophore coupling.
 *  2. MetabSOM_ (14): CYP450 C-H BDE lability, soft-spot steric shielding, radial
 *     rim accessibility, lipophilicity contrast, polar anchoring, and halogen blocking.
 *  3. TautPka_ (11): Micro-pKa ionization entropy, acid-base gap & dipole span,
 *     endosomal pH 5.0 basicity, dielectric microenvironment, radial exposure, and
 *     prototropic tautomerism.
 *  4. AnisoNC_ (22): Aromatic quadrupole moments Theta_zz (min/max/span/grad/core-rim),
 *     activated polarized C-H...O donors & hinge alignment, intramolecular push-pull
 *     conjugation, halogen polar microenvironment, 1,4/1,5 chalcogen locks, and
 *     cation-pi / anion-pi potentials.
 *  5. InfoWalk_ (21): Dual 4-channel NEON Personalized Chemical PageRank (8 channels:
 *     Polar/Lipo/HBD/Arom + EWG/EDG/Hal/RingSp3, multi-scale damping shift alpha=0.45
 *     vs 0.85, cross-channel cosine/KL/spill/Gini) + exact non-backtracking Hashimoto
 *     6-cycle return spectrum & return Gini asymmetry.
 *  6. TopoShape_ (20): Iterative 2-core vs R-group frond physicochemical contrast &
 *     inter-frond diversity, center-to-rim radial shell ratios & linear radial slopes
 *     (LogP, TPSA, volume), eccentricity skewness, and branch-depth dispersion.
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

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_FRONTIER_DISABLE_NEON)
#include <arm_neon.h>
#define QFR_HAVE_NEON 1
#else
#define QFR_HAVE_NEON 0
#endif

#define QFR_STACK_ATOMS  128
#define QFR_MAX_RINGS    32
#define QFR_MAX_NB_EDGES 512

enum {
    /* 1. Chiral3D_ (16) */
    QFR_Chiral3D_StereoDensity = 0, QFR_Chiral3D_RingStereoFrac, QFR_Chiral3D_AdjStereoPairs,
    QFR_Chiral3D_BranchMassStd, QFR_Chiral3D_MaxBranchContrast,
    QFR_Chiral3D_MinDistHBD, QFR_Chiral3D_MinDistBase, QFR_Chiral3D_MinDistArom,
    QFR_Chiral3D_Sp3ElbowFrac, QFR_Chiral3D_Sp3ElbowLipo, QFR_Chiral3D_ProchiralCnt,
    QFR_Chiral3D_ElbowPolMean, QFR_Chiral3D_ElbowRingSpan,
    QFR_Chiral3D_OutOfPlaneSubst, QFR_Chiral3D_StereoPolContrast,
    QFR_Chiral3D_FlatTo3D_Boundary,

    /* 2. MetabSOM_ (14) */
    QFR_MetabSOM_AllylicCH_Cnt, QFR_MetabSOM_AlphaN_CH, QFR_MetabSOM_AromRichCH,
    QFR_MetabSOM_MinBDE, QFR_MetabSOM_MeanSoftBDE, QFR_MetabSOM_SoftSpotFrac,
    QFR_MetabSOM_SoftShieldMean, QFR_MetabSOM_SoftDispersion, QFR_MetabSOM_DealkylRatio,
    QFR_MetabSOM_MetabStabilityIdx, QFR_MetabSOM_SoftLipoContrast, QFR_MetabSOM_SoftRimFrac,
    QFR_MetabSOM_SoftPolDist, QFR_MetabSOM_AromBlockRatio,

    /* 3. TautPka_ (11) */
    QFR_TautPka_AcidBaseGap, QFR_TautPka_ZwitterFrac74, QFR_TautPka_IonEntropy74,
    QFR_TautPka_PosFrac50, QFR_TautPka_IonSiteDensity, QFR_TautPka_KetoEnolCnt,
    QFR_TautPka_AmidineShiftCnt, QFR_TautPka_TautEntropy,
    QFR_TautPka_IonRimFrac, QFR_TautPka_IonLipoEnv, QFR_TautPka_AcidBaseDist,

    /* 4. AnisoNC_ (22) */
    QFR_AnisoNC_QuadMin, QFR_AnisoNC_QuadMax, QFR_AnisoNC_QuadSpan, QFR_AnisoNC_QuadMean,
    QFR_AnisoNC_QuadPosFrac, QFR_AnisoNC_PolarCH_Cnt, QFR_AnisoNC_PolarCH_Strength,
    QFR_AnisoNC_PolarCH_MaxAct, QFR_AnisoNC_PolarCH_AromFrac,
    QFR_AnisoNC_ChalcLock14, QFR_AnisoNC_ChalcLock15, QFR_AnisoNC_CationPi_Pot,
    QFR_AnisoNC_PolarCH_LipoMean, QFR_AnisoNC_PolarCH_MinDistHBA, QFR_AnisoNC_PolarCH_RingFrac,
    QFR_AnisoNC_QuadGradMax, QFR_AnisoNC_QuadCoreRimDiff, QFR_AnisoNC_AromCH_DipoleAlign,
    QFR_AnisoNC_PushPullPathMax, QFR_AnisoNC_PushPullMeanDist, QFR_AnisoNC_HalPolarityEnv,
    QFR_AnisoNC_AnionPi_Pot,

    /* 5. InfoWalk_ (21) */
    QFR_InfoWalk_PR_CosPolLipo, QFR_InfoWalk_PR_CosHBDArom, QFR_InfoWalk_PR_KL_PolLipo,
    QFR_InfoWalk_PR_EntLipo, QFR_InfoWalk_PR_GiniPol, QFR_InfoWalk_PR_GiniLipo,
    QFR_InfoWalk_PR_AromSpill, QFR_InfoWalk_PR_PolSpill, QFR_InfoWalk_PR_Top1Pol,
    QFR_InfoWalk_NB_Ret6, QFR_InfoWalk_NB_EvenOddRatio,
    QFR_InfoWalk_PR_CosEwgEdg, QFR_InfoWalk_PR_EwgSpill, QFR_InfoWalk_PR_EdgSpill,
    QFR_InfoWalk_PR_Top1Ewg, QFR_InfoWalk_PR_Top1Edg, QFR_InfoWalk_PR_CosHalPol,
    QFR_InfoWalk_PR_CosSp3Arom, QFR_InfoWalk_PR_ScaleShiftPol, QFR_InfoWalk_PR_ScaleShiftLipo,
    QFR_InfoWalk_NB_RetAsym,

    /* 6. TopoShape_ (20) */
    QFR_TopoShape_FrondLenMean, QFR_TopoShape_FrondLenStd, QFR_TopoShape_FrondLipoMean,
    QFR_TopoShape_CoreFrond_PolDiff, QFR_TopoShape_CoreFrond_VolRatio, QFR_TopoShape_CoreMassFrac,
    QFR_TopoShape_RimPolarRatio, QFR_TopoShape_RimLipoRatio, QFR_TopoShape_RimChargeAsym,
    QFR_TopoShape_BranchDepthStd, QFR_TopoShape_CoreAromRatio, QFR_TopoShape_RimHBD_Ratio,
    QFR_TopoShape_RimHBA_Ratio, QFR_TopoShape_RadialLipoSlope, QFR_TopoShape_RadialPolSlope,
    QFR_TopoShape_RadialVolSlope, QFR_TopoShape_EccSkewness, QFR_TopoShape_CenterFrac,
    QFR_TopoShape_FrondPolarityStd, QFR_TopoShape_FrondLipoSpan,

    NUM_QSAR_FRONTIER_DESCRIPTORS
};

static inline double qfr_clean(double x) {
    return isfinite(x) ? x : 0.0;
}

static inline uint64_t qfr_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

typedef struct {
    int atoms[6];
    uint64_t sig;
} qfr_arom6_t;

static int qfr_find_arom6(const molecule_t* mol, const fast_graph_t* g,
                          qfr_arom6_t* out, int cap) {
    const int n = g->n;
    int nr = 0;
    for (int a0 = 0; a0 < n && nr < cap; a0++) {
        if (!mol->atoms[g->h2a[a0]].aromatic) continue;
        for (int e0 = g->adj_off[a0]; e0 < g->adj_off[a0 + 1] && nr < cap; e0++) {
            int a1 = g->adj_to[e0];
            if (a1 <= a0 || !mol->atoms[g->h2a[a1]].aromatic) continue;
            for (int e1 = g->adj_off[a1]; e1 < g->adj_off[a1 + 1] && nr < cap; e1++) {
                int a2 = g->adj_to[e1];
                if (a2 <= a0 || a2 == a1 || !mol->atoms[g->h2a[a2]].aromatic) continue;
                for (int e2 = g->adj_off[a2]; e2 < g->adj_off[a2 + 1] && nr < cap; e2++) {
                    int a3 = g->adj_to[e2];
                    if (a3 <= a0 || a3 == a1 || a3 == a2 || !mol->atoms[g->h2a[a3]].aromatic) continue;
                    for (int e3 = g->adj_off[a3]; e3 < g->adj_off[a3 + 1] && nr < cap; e3++) {
                        int a4 = g->adj_to[e3];
                        if (a4 <= a0 || a4 == a1 || a4 == a2 || a4 == a3 || !mol->atoms[g->h2a[a4]].aromatic) continue;
                        for (int e4 = g->adj_off[a4]; e4 < g->adj_off[a4 + 1] && nr < cap; e4++) {
                            int a5 = g->adj_to[e4];
                            if (a5 <= a1 || a5 == a2 || a5 == a3 || a5 == a4 || !mol->atoms[g->h2a[a5]].aromatic) continue;
                            bool closes = false;
                            for (int e5 = g->adj_off[a5]; e5 < g->adj_off[a5 + 1]; e5++) {
                                if (g->adj_to[e5] == a0) { closes = true; break; }
                            }
                            if (!closes) continue;
                            int s[6] = { a0, a1, a2, a3, a4, a5 };
                            for (int p = 1; p < 6; p++) {
                                int key = s[p], q = p - 1;
                                while (q >= 0 && s[q] > key) { s[q + 1] = s[q]; q--; }
                                s[q + 1] = key;
                            }
                            uint64_t sig = 0;
                            for (int p = 0; p < 6; p++) sig = sig * 1315423911ULL ^ (uint64_t)(s[p] + 1);
                            bool dup = false;
                            for (int r = 0; r < nr; r++) if (out[r].sig == sig) { dup = true; break; }
                            if (!dup) {
                                out[nr].atoms[0] = a0; out[nr].atoms[1] = a1;
                                out[nr].atoms[2] = a2; out[nr].atoms[3] = a3;
                                out[nr].atoms[4] = a4; out[nr].atoms[5] = a5;
                                out[nr].sig = sig;
                                nr++;
                            }
                        }
                    }
                }
            }
        }
    }
    return nr;
}

static int cmp_dbl_asc(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static double gini_coeff(const double* x, int n) {
    if (n <= 1) return 0.0;
    double stack_s[QFR_MAX_NB_EDGES];
    double* s = (n <= QFR_MAX_NB_EDGES) ? stack_s : malloc((size_t)n * sizeof(double));
    if (!s) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n; i++) { s[i] = x[i] > 0.0 ? x[i] : 0.0; sum += s[i]; }
    if (sum <= 1e-12) { if (s != stack_s) free(s); return 0.0; }
    qsort(s, (size_t)n, sizeof(double), cmp_dbl_asc);
    double num = 0.0;
    for (int i = 0; i < n; i++) num += (double)(2 * i + 1 - n) * s[i];
    if (s != stack_s) free(s);
    return num / ((double)n * sum);
}

/* 4-channel NEON Personalized PageRank step: dst = (1-alpha)*seed + alpha * P^T * src */
static void pr4_step(const fast_graph_t* g, const double* inv_deg,
                     const double* seed, const double* src, double* dst, double alpha) {
    const int n = g->n;
    const double oma = 1.0 - alpha;
    for (int u = 0; u < n; u++) {
        const double* su = seed + (size_t)u * 4u;
        double* du = dst + (size_t)u * 4u;
#if QFR_HAVE_NEON
        float64x2_t voma = vdupq_n_f64(oma);
        float64x2_t a0 = vmulq_f64(vld1q_f64(su), voma);
        float64x2_t a1 = vmulq_f64(vld1q_f64(su + 2), voma);
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            float64x2_t vw = vdupq_n_f64(alpha * inv_deg[v]);
            const double* pv = src + (size_t)v * 4u;
            a0 = vfmaq_f64(a0, vw, vld1q_f64(pv));
            a1 = vfmaq_f64(a1, vw, vld1q_f64(pv + 2));
        }
        vst1q_f64(du, a0);
        vst1q_f64(du + 2, a1);
#else
        double a0 = oma * su[0], a1 = oma * su[1], a2 = oma * su[2], a3 = oma * su[3];
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            double w = alpha * inv_deg[v];
            const double* pv = src + (size_t)v * 4u;
            a0 += w * pv[0]; a1 += w * pv[1]; a2 += w * pv[2]; a3 += w * pv[3];
        }
        du[0] = a0; du[1] = a1; du[2] = a2; du[3] = a3;
#endif
    }
}

/* ============================================================================
 * Main Compute Engine
 * ============================================================================ */

static int compute_qsar_frontier_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int i = 0; i < NUM_QSAR_FRONTIER_DESCRIPTORS; i++) values[i].d = 0.0;
    if (!mol || mol->num_atoms == 0) return NUM_QSAR_FRONTIER_DESCRIPTORS;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0) return NUM_QSAR_FRONTIER_DESCRIPTORS;
    if (!fast_graph_ensure_bfs(g)) return NUM_QSAR_FRONTIER_DESCRIPTORS;

    const int n = g->n;
    const size_t sn = (size_t)n;

    /* Per-atom double scratch:
     * q, lipo, tpsa, vol, mass, inv_deg, ewg, rfrac (8 * n)
     * plus 4-ch PageRank buffers: pr_seed, pr_a, pr_b, pr_short (16 * n) = 24 * n doubles */
    double stack_d[QFR_STACK_ATOMS * 24];
    double* dbuf = (n <= QFR_STACK_ATOMS) ? stack_d : malloc(sn * 24u * sizeof(double));
    uint8_t stack_u8[QFR_STACK_ATOMS * 11];
    uint8_t* u8buf = (n <= QFR_STACK_ATOMS) ? stack_u8 : malloc(sn * 11u * sizeof(uint8_t));
    int stack_i[QFR_STACK_ATOMS * 5];
    int* ibuf = (n <= QFR_STACK_ATOMS) ? stack_i : malloc(sn * 5u * sizeof(int));

    if (!dbuf || !u8buf || !ibuf) {
        if (dbuf != stack_d) free(dbuf);
        if (u8buf != stack_u8) free(u8buf);
        if (ibuf != stack_i) free(ibuf);
        return NUM_QSAR_FRONTIER_DESCRIPTORS;
    }

    double* q        = dbuf + 0u * sn;
    double* lipo     = dbuf + 1u * sn;
    double* tpsa     = dbuf + 2u * sn;
    double* vol      = dbuf + 3u * sn;
    double* mass     = dbuf + 4u * sn;
    double* inv_deg  = dbuf + 5u * sn;
    double* ewg      = dbuf + 6u * sn;
    double* rfrac    = dbuf + 7u * sn;
    double* pr_seed  = dbuf + 8u * sn;   /* 4 * n */
    double* pr_a     = dbuf + 12u * sn;  /* 4 * n */
    double* pr_b     = dbuf + 16u * sn;  /* 4 * n */
    double* pr_short = dbuf + 20u * sn;  /* 4 * n */

    uint8_t* is_hbd   = u8buf + 0u * sn;
    uint8_t* is_hba   = u8buf + 1u * sn;
    uint8_t* is_base  = u8buf + 2u * sn;
    uint8_t* is_arom  = u8buf + 3u * sn;
    uint8_t* is_sp2   = u8buf + 4u * sn;
    uint8_t* is_ring  = u8buf + 5u * sn;
    uint8_t* is_stereo= u8buf + 6u * sn;
    uint8_t* is_core2 = u8buf + 7u * sn;
    uint8_t* is_soft  = u8buf + 8u * sn;
    uint8_t* is_ion_a = u8buf + 9u * sn;
    uint8_t* is_ion_b = u8buf + 10u * sn;

    int* bfs_q = ibuf + 0u * sn;
    int* vis   = ibuf + 1u * sn;
    int* deg_c = ibuf + 2u * sn;
    int* ecc   = ibuf + 3u * sn;
    int* d_cen = ibuf + 4u * sn;

    const double* charges = gasteiger_charges(mol);
    double seed_sum[4] = {0, 0, 0, 0};

    /* =========================================================================
     * Pass 1: Atomic chemical & electronic properties + Radial geometry
     * ========================================================================= */
    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);
        int deg = g->deg[i];
        int nh = attached_h(mol, a);

        q[i]       = (charges && isfinite(charges[ai])) ? charges[ai] : 0.0;
        lipo[i]    = wc_contributions[wc_atom_type(mol, a)].logp;
        tpsa[i]    = ertl_tpsa(mol, a);
        vol[i]     = (ep->vdw > 1.0) ? ep->vdw : 18.0;
        double am  = element_atomic_mass(a->element);
        mass[i]    = (am > 1.0) ? (am + 1.008 * (double)nh) : 12.011;
        inv_deg[i] = (deg > 0) ? (1.0 / (double)deg) : 0.0;
        deg_c[i]   = deg;

        double max_bo = 1.0;
        int rb = 0, n_f = 0, n_o = 0;
        bool has_dbl_o = false, has_trp_n = false, bonded_to_carbonyl = false, has_arom_nbr = false;
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int j = g->adj_to[e];
            double bo = g->adj_bo[e];
            if (bo > max_bo) max_bo = bo;
            int bidx = atom_get_bond_to(&mol->atoms[ai], g->h2a[j]);
            if (bidx >= 0 && mol->bonds[bidx].in_ring) rb++;
            const atom_t* aj = &mol->atoms[g->h2a[j]];
            if (aj->aromatic) has_arom_nbr = true;
            if (aj->element == ELEM_F) n_f++;
            if (aj->element == ELEM_O) { n_o++; if (bo >= 1.8 || (aj->charge < 0 && g->deg[j] == 1)) has_dbl_o = true; }
            if (aj->element == ELEM_N && bo >= 2.5) has_trp_n = true;
            if (aj->element == ELEM_C || aj->element == ELEM_S) {
                for (int e2 = g->adj_off[j]; e2 < g->adj_off[j + 1]; e2++) {
                    int w = g->adj_to[e2];
                    if (w != i && mol->atoms[g->h2a[w]].element == ELEM_O && g->adj_bo[e2] >= 1.8) {
                        bonded_to_carbonyl = true;
                    }
                }
            }
        }
        is_ring[i] = (rb > 0) ? 1 : 0;
        is_arom[i] = a->aromatic ? 1 : 0;
        is_sp2[i]  = (a->aromatic || max_bo >= 1.8) ? 1 : 0;
        is_hbd[i]  = ((a->element == ELEM_O || a->element == ELEM_N || a->element == ELEM_S) && nh > 0) ? 1 : 0;
        is_hba[i]  = ((a->element == ELEM_O || a->element == ELEM_N) && a->charge <= 0 &&
                      !(a->element == ELEM_N && a->aromatic && nh > 0) &&
                      !(a->element == ELEM_N && bonded_to_carbonyl)) ? 1 : 0;
        is_base[i] = (a->element == ELEM_N &&
                      (a->charge > 0 || (!bonded_to_carbonyl && !a->aromatic && max_bo < 1.8 && !has_arom_nbr))) ? 1 : 0;

        /* Taft electron-withdrawing strength (>0 EWG, <0 EDG) */
        double ew = 0.0;
        if (a->element == ELEM_F) ew = +0.52;
        else if (a->element == ELEM_Cl) ew = +0.47;
        else if (a->element == ELEM_Br) ew = +0.45;
        else if (a->element == ELEM_I)  ew = +0.39;
        else if (a->element == ELEM_O)  ew = (has_dbl_o || (deg == 1 && max_bo >= 1.8)) ? +0.45 : -0.18;
        else if (a->element == ELEM_N)  ew = (n_o >= 2) ? +0.78 : (a->charge > 0 ? +0.85 : (a->aromatic && nh == 0 ? +0.40 : -0.35));
        else if (a->element == ELEM_S)  ew = (n_o >= 2) ? +0.68 : (n_o == 1 ? +0.48 : 0.05);
        else if (a->element == ELEM_C)  ew = (n_f >= 3) ? +0.50 : (has_trp_n ? +0.62 : (has_dbl_o ? +0.40 : (deg == 1 && !a->aromatic ? -0.12 : 0.0)));
        ewg[i] = ew;

        is_stereo[i] = 0;
        is_soft[i]   = 0;
        is_ion_a[i]  = 0;
        is_ion_b[i]  = 0;

        /* 4-channel PageRank Set 1 priors: { Polar, Lipo+, HBD, Arom } */
        double* s4 = pr_seed + (size_t)i * 4u;
        s4[0] = (tpsa[i] > 0.0) ? tpsa[i] : 0.0;
        s4[1] = (lipo[i] > 0.0) ? lipo[i] : 0.0;
        s4[2] = is_hbd[i] ? 1.0 : 0.0;
        s4[3] = is_arom[i] ? 1.0 : 0.0;
        for (int c = 0; c < 4; c++) seed_sum[c] += s4[c];
    }

    for (int i = 0; i < n; i++) {
        double* s4 = pr_seed + (size_t)i * 4u;
        for (int c = 0; c < 4; c++) {
            s4[c] = (seed_sum[c] > 1e-12) ? (s4[c] / seed_sum[c]) : 0.0;
        }
    }

    /* Precompute eccentricity & center-to-rim normalized radius rfrac[i] in [0, 1+] */
    int min_ecc = 1000000, max_ecc = 0;
    for (int i = 0; i < n; i++) {
        const int16_t* drow = g->dist + (size_t)i * sn;
        int e_i = 0;
        for (int j = 0; j < n; j++) if (drow[j] > e_i) e_i = drow[j];
        ecc[i] = e_i;
        if (e_i < min_ecc) min_ecc = e_i;
        if (e_i > max_ecc) max_ecc = e_i;
    }
    double rad = (min_ecc > 0) ? (double)min_ecc : 1.0;
    int n_center = 0;
    for (int i = 0; i < n; i++) {
        if (ecc[i] == min_ecc) n_center++;
        int dc = 1000000;
        const int16_t* drow = g->dist + (size_t)i * sn;
        for (int c = 0; c < n; c++) {
            if (ecc[c] == min_ecc && drow[c] >= 0 && drow[c] < dc) dc = drow[c];
        }
        if (dc > 100000) dc = 0;
        d_cen[i] = dc;
        rfrac[i] = (double)dc / rad;
    }

    /* =========================================================================
     * 1. Chiral3D_: Stereocenters, 3D Sp3-Elbows & Out-of-Plane Exits (18)
     * ========================================================================= */
    {
        int n_stereo = 0, n_ring_st = 0, n_prochiral = 0;
        int n_sp3_elbow = 0, n_sp3_tot = 0;
        int n_oop_subst = 0, n_ring_subst = 0;
        int n_sp23_ring = 0, n_sp23_tot = 0;
        double elbow_lipo = 0.0, elbow_pol = 0.0, elbow_rspan = 0.0;
        double bm_std_s = 0.0, max_bcont = 0.0, st_pol_c = 0.0;
        int n_tetra = 0;

        for (int u = 0; u < n; u++) {
            const atom_t* au = &mol->atoms[g->h2a[u]];
            int deg = g->deg[u];
            int nh = attached_h(mol, au);
            if (!is_sp2[u] && au->element == ELEM_C) n_sp3_tot++;

            /* Out-of-plane ring exits & sp2-sp3 boundary */
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (is_ring[u] && !is_ring[v]) {
                    n_ring_subst++;
                    if (!is_sp2[u]) n_oop_subst++;
                }
                if (u < v && is_sp2[u] != is_sp2[v]) {
                    n_sp23_tot++;
                    int bidx = atom_get_bond_to(au, g->h2a[v]);
                    if (bidx >= 0 && mol->bonds[bidx].in_ring) n_sp23_ring++;
                }
            }

            /* 3D sp3-elbow hinge: non-ring, non-sp2 atom bridging >= 2 ring/aromatic atoms */
            if (!is_sp2[u] && !is_ring[u] && deg >= 2) {
                int ar_nbrs[8];
                int ar_cnt = 0;
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    if ((is_arom[v] || is_ring[v]) && ar_cnt < 8) ar_nbrs[ar_cnt++] = v;
                }
                if (ar_cnt >= 2) {
                    n_sp3_elbow++;
                    elbow_lipo += lipo[u];
                    elbow_pol  += tpsa[u];
                    /* Contrast between the two bridged ring neighborhoods (3-hop mass) */
                    double m_min = 1e9, m_max = -1e9;
                    for (int k = 0; k < ar_cnt; k++) {
                        int v = ar_nbrs[k];
                        double sm = 0.0;
                        const int16_t* dr = g->dist + (size_t)v * sn;
                        for (int j = 0; j < n; j++) {
                            if (dr[j] >= 0 && dr[j] <= 2 && g->dist[(size_t)u * sn + (size_t)j] > dr[j]) {
                                sm += mass[j];
                            }
                        }
                        if (sm < m_min) m_min = sm;
                        if (sm > m_max) m_max = sm;
                    }
                    elbow_rspan += (m_max - m_min) / (m_max + m_min + 1.0);
                }
            }

            /* Tetrahedral sp3 carbon with deg >= 3 and deg + nh == 4 */
            if (au->element == ELEM_C && !is_sp2[u] && deg >= 3 && deg + nh == 4) {
                double bm[4] = {0}, bl[4] = {0}, bp[4] = {0};
                uint64_t bh[4] = {0};
                int nb = 0;
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1] && nb < 4; e++) {
                    int v = g->adj_to[e];
                    memset(vis, 0, sn * sizeof(int));
                    vis[u] = -1; vis[v] = 1;
                    int head = 0, tail = 0;
                    bfs_q[tail++] = v;
                    double m_b = 0.0, l_b = 0.0, p_b = 0.0;
                    uint64_t h_sum = 0;
                    while (head < tail) {
                        int x = bfs_q[head++];
                        int step = vis[x];
                        double w = 1.0 / (double)step;
                        m_b += mass[x] * w;
                        l_b += lipo[x] * w;
                        p_b += tpsa[x] * w;
                        const atom_t* ax = &mol->atoms[g->h2a[x]];
                        uint64_t tok = ((uint64_t)(unsigned)ax->element) |
                                       ((uint64_t)(step & 7) << 8) |
                                       ((uint64_t)(g->deg[x] & 15) << 12) |
                                       ((uint64_t)(ax->aromatic ? 1 : 0) << 16) |
                                       ((uint64_t)(attached_h(mol, ax) & 7) << 18);
                        h_sum += qfr_mix64(tok);
                        if (step < 3) {
                            for (int ex = g->adj_off[x]; ex < g->adj_off[x + 1]; ex++) {
                                int y = g->adj_to[ex];
                                if (vis[y] == 0) { vis[y] = step + 1; bfs_q[tail++] = y; }
                            }
                        }
                    }
                    bm[nb] = m_b; bl[nb] = l_b; bp[nb] = p_b;
                    bh[nb] = h_sum;
                    nb++;
                }
                if (nh == 1 && nb == 3) {
                    bm[3] = 1.008; bl[3] = 0.0; bp[3] = 0.0;
                    bh[3] = 0x1111111111111111ULL;
                    nb = 4;
                }
                int n_dist = 0;
                for (int a = 0; a < nb; a++) {
                    bool seen = false;
                    for (int b = 0; b < a; b++) if (bh[a] == bh[b]) { seen = true; break; }
                    if (!seen) n_dist++;
                }
                if (n_dist == 4) {
                    is_stereo[u] = 1;
                    n_stereo++;
                    if (is_ring[u]) n_ring_st++;
                } else if (n_dist == 3) {
                    n_prochiral++;
                }
                if (n_dist >= 3) {
                    double mm = 0.0, ms2 = 0.0, psum = 0.0;
                    double lmin = bl[0], lmax = bl[0], pmin = bp[0], pmax = bp[0];
                    for (int a = 0; a < nb; a++) {
                        mm += bm[a]; ms2 += bm[a] * bm[a]; psum += bp[a];
                        if (bl[a] < lmin) lmin = bl[a]; if (bl[a] > lmax) lmax = bl[a];
                        if (bp[a] < pmin) pmin = bp[a]; if (bp[a] > pmax) pmax = bp[a];
                    }
                    mm /= (double)nb;
                    double mvar = ms2 / (double)nb - mm * mm;
                    double mstd = (mvar > 0.0 && mm > 1e-6) ? (sqrt(mvar) / mm) : 0.0;
                    double lsp = lmax - lmin, psp = pmax - pmin;
                    bm_std_s += mstd;
                    double cont = lsp + 0.05 * psp + mstd;
                    if (cont > max_bcont) max_bcont = cont;
                    st_pol_c += psp / (psum + 10.0);
                    n_tetra++;
                }
            }
        }

        int adj_st = 0;
        double md_hbd = 1e9, md_bas = 1e9, md_ar = 1e9;
        for (int u = 0; u < n; u++) {
            if (!is_stereo[u]) continue;
            const int16_t* drow = g->dist + (size_t)u * sn;
            for (int v = u + 1; v < n; v++) {
                if (is_stereo[v] && drow[v] == 1) adj_st++;
            }
            for (int v = 0; v < n; v++) {
                int d = drow[v];
                if (d <= 0) continue;
                if (is_hbd[v]  && (double)d < md_hbd) md_hbd = (double)d;
                if (is_base[v] && (double)d < md_bas) md_bas = (double)d;
                if (is_arom[v] && (double)d < md_ar)  md_ar  = (double)d;
            }
        }
        values[QFR_Chiral3D_StereoDensity].d      = qfr_clean((double)n_stereo / (double)n);
        values[QFR_Chiral3D_RingStereoFrac].d     = (n_stereo > 0) ? qfr_clean((double)n_ring_st / (double)n_stereo) : 0.0;
        values[QFR_Chiral3D_AdjStereoPairs].d     = (double)adj_st;
        values[QFR_Chiral3D_BranchMassStd].d      = (n_tetra > 0) ? qfr_clean(bm_std_s / (double)n_tetra) : 0.0;
        values[QFR_Chiral3D_MaxBranchContrast].d  = qfr_clean(max_bcont);
        values[QFR_Chiral3D_MinDistHBD].d         = (md_hbd < 1e8) ? qfr_clean(md_hbd) : 0.0;
        values[QFR_Chiral3D_MinDistBase].d        = (md_bas < 1e8) ? qfr_clean(md_bas) : 0.0;
        values[QFR_Chiral3D_MinDistArom].d        = (md_ar  < 1e8) ? qfr_clean(md_ar)  : 0.0;
        values[QFR_Chiral3D_Sp3ElbowFrac].d       = (n_sp3_tot > 0) ? qfr_clean((double)n_sp3_elbow / (double)n_sp3_tot) : 0.0;
        values[QFR_Chiral3D_Sp3ElbowLipo].d       = (n_sp3_elbow > 0) ? qfr_clean(elbow_lipo / (double)n_sp3_elbow) : 0.0;
        values[QFR_Chiral3D_ProchiralCnt].d       = (double)n_prochiral;
        values[QFR_Chiral3D_ElbowPolMean].d       = (n_sp3_elbow > 0) ? qfr_clean(elbow_pol / (double)n_sp3_elbow) : 0.0;
        values[QFR_Chiral3D_ElbowRingSpan].d      = (n_sp3_elbow > 0) ? qfr_clean(elbow_rspan / (double)n_sp3_elbow) : 0.0;
        values[QFR_Chiral3D_OutOfPlaneSubst].d    = (n_ring_subst > 0) ? qfr_clean((double)n_oop_subst / (double)n_ring_subst) : 0.0;
        values[QFR_Chiral3D_StereoPolContrast].d  = (n_tetra > 0) ? qfr_clean(st_pol_c / (double)n_tetra) : 0.0;
        values[QFR_Chiral3D_FlatTo3D_Boundary].d  = (n_sp23_tot > 0) ? qfr_clean((double)n_sp23_ring / (double)n_sp23_tot) : 0.0;
    }

    /* =========================================================================
     * 2. MetabSOM_: CYP450 C-H BDE Lability, Shielding & Accessibility (14)
     * ========================================================================= */
    {
        int ally_ch = 0, alphan_ch = 0, alphao_ch = 0;
        int arom_rich = 0, arom_blocked = 0, soft_cnt = 0;
        double min_bde = 110.0, soft_bde_s = 0.0, soft_shield_s = 0.0, ox_load = 0.0;

        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[g->h2a[i]];
            int nh = attached_h(mol, a);
            double bde = 105.0;

            if (a->element == ELEM_C && !is_sp2[i] && nh > 0) {
                bool adj_ar = false, adj_db = false, adj_n = false, adj_o = false;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    int v = g->adj_to[e];
                    const atom_t* av = &mol->atoms[g->h2a[v]];
                    if (av->aromatic) adj_ar = true;
                    else if (av->element == ELEM_C && is_sp2[v]) adj_db = true;
                    else if (av->element == ELEM_N) adj_n = true;
                    else if (av->element == ELEM_O) adj_o = true;
                }
                if (adj_ar) bde = (nh == 3) ? 89.5 : ((nh == 2) ? 86.0 : 83.5);
                else if (adj_db) { ally_ch++; bde = (nh == 3) ? 88.5 : 85.0; }
                if (adj_n) { alphan_ch++; if (87.0 < bde) bde = 87.0; }
                if (adj_o) { alphao_ch++; if (90.0 < bde) bde = 90.0; }
                if (!adj_ar && !adj_db && !adj_n && !adj_o) {
                    bde = (nh == 1) ? 95.5 : ((nh == 2) ? 98.5 : 101.0);
                }
                if (bde <= 92.0) {
                    is_soft[i] = 1; soft_cnt++;
                    soft_bde_s += bde;
                    ox_load += (95.0 - bde) * 0.1;
                }
                if (bde < min_bde) min_bde = bde;
            } else if (a->element == ELEM_C && a->aromatic) {
                bool has_hal_block = false;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    element_t ve = mol->atoms[g->h2a[g->adj_to[e]]].element;
                    if (ve == ELEM_F || ve == ELEM_Cl) has_hal_block = true;
                }
                if (has_hal_block) arom_blocked++;
                if (nh > 0) {
                    bool edg_act = false;
                    const int16_t* drow = g->dist + (size_t)i * sn;
                    for (int j = 0; j < n; j++) {
                        int d = drow[j];
                        if ((d == 2 || d == 4) && ewg[j] < -0.15) { edg_act = true; break; }
                    }
                    if (edg_act) {
                        arom_rich++;
                        is_soft[i] = 1; soft_cnt++;
                        soft_bde_s += 91.0;
                        ox_load += 0.45;
                        if (91.0 < min_bde) min_bde = 91.0;
                    }
                }
            } else if (a->element == ELEM_C && is_sp2[i]) {
                bool has_co = false, has_or = false;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    int v = g->adj_to[e];
                    if (mol->atoms[g->h2a[v]].element == ELEM_O) {
                        if (g->adj_bo[e] >= 1.8) has_co = true;
                        else if (g->deg[v] >= 2) has_or = true;
                    }
                }
                if (has_co && has_or) ox_load += 0.5;
            }
        }

        double soft_disp = 0.0, soft_lipo = 0.0, nonsoft_lipo = 0.0, soft_pol_d = 0.0;
        int soft_pairs = 0, soft_rim = 0, nonsoft_cnt = 0, soft_pol_n = 0;
        for (int i = 0; i < n; i++) {
            if (!is_soft[i]) { nonsoft_lipo += lipo[i]; nonsoft_cnt++; continue; }
            soft_lipo += lipo[i];
            if (rfrac[i] >= 0.65) soft_rim++;
            const int16_t* drow = g->dist + (size_t)i * sn;
            double sh = 0.0;
            int min_pd = 1000000;
            for (int j = 0; j < n; j++) {
                int d = drow[j];
                if (d == 1) sh += vol[j] * 0.05;
                else if (d == 2) sh += vol[j] * 0.025;
                if (j > i && is_soft[j] && d > 0) { soft_disp += (double)d; soft_pairs++; }
                if (tpsa[j] > 5.0 && d > 0 && d < min_pd) min_pd = d;
            }
            soft_shield_s += sh;
            if (min_pd < 100000) { soft_pol_d += (double)min_pd; soft_pol_n++; }
        }
        double sl_mu = (soft_cnt > 0) ? (soft_lipo / (double)soft_cnt) : 0.0;
        double nl_mu = (nonsoft_cnt > 0) ? (nonsoft_lipo / (double)nonsoft_cnt) : 0.0;

        values[QFR_MetabSOM_AllylicCH_Cnt].d     = (double)ally_ch;
        values[QFR_MetabSOM_AlphaN_CH].d         = (double)alphan_ch;
        values[QFR_MetabSOM_AromRichCH].d        = (double)arom_rich;
        values[QFR_MetabSOM_MinBDE].d            = (min_bde < 109.0) ? qfr_clean(min_bde) : 105.0;
        values[QFR_MetabSOM_MeanSoftBDE].d       = (soft_cnt > 0) ? qfr_clean(soft_bde_s / (double)soft_cnt) : 105.0;
        values[QFR_MetabSOM_SoftSpotFrac].d      = qfr_clean((double)soft_cnt / (double)n);
        values[QFR_MetabSOM_SoftShieldMean].d    = (soft_cnt > 0) ? qfr_clean(soft_shield_s / (double)soft_cnt) : 0.0;
        values[QFR_MetabSOM_SoftDispersion].d    = (soft_pairs > 0) ? qfr_clean(soft_disp / (double)soft_pairs) : 0.0;
        values[QFR_MetabSOM_DealkylRatio].d      = (soft_cnt > 0) ? qfr_clean((double)(alphan_ch + alphao_ch) / (double)soft_cnt) : 0.0;
        values[QFR_MetabSOM_MetabStabilityIdx].d = qfr_clean(1.0 / (1.0 + ox_load));
        values[QFR_MetabSOM_SoftLipoContrast].d  = (soft_cnt > 0 && nonsoft_cnt > 0) ? qfr_clean(sl_mu - nl_mu) : 0.0;
        values[QFR_MetabSOM_SoftRimFrac].d       = (soft_cnt > 0) ? qfr_clean((double)soft_rim / (double)soft_cnt) : 0.0;
        values[QFR_MetabSOM_SoftPolDist].d       = (soft_pol_n > 0) ? qfr_clean(soft_pol_d / (double)soft_pol_n) : 0.0;
        values[QFR_MetabSOM_AromBlockRatio].d    = qfr_clean((double)arom_blocked / (double)(arom_rich + 1));
    }

    /* =========================================================================
     * 3. TautPka_: Micro-pKa Equilibria, Dielectric Env & Tautomerism (11)
     * ========================================================================= */
    {
        double min_acid = 15.0, max_base = -2.0;
        double pos74 = 0.0, neg74 = 0.0, pos50 = 0.0, ion_ent74 = 0.0;
        int n_ion = 0, n_acid_s = 0, n_base_s = 0;

        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[g->h2a[i]];
            int nh = attached_h(mol, a);
            int deg = g->deg[i];
            const int16_t* drow = g->dist + (size_t)i * sn;
            double ind_s = 0.0;
            for (int j = 0; j < n; j++) {
                int d = drow[j];
                if (d == 1) ind_s += ewg[j];
                else if (d == 2) ind_s += 0.42 * ewg[j];
            }

            double pka_a = -99.0;
            if (a->element == ELEM_O && (nh > 0 || a->charge < 0) && deg == 1) {
                int p = g->adj_to[g->adj_off[i]];
                const atom_t* ap = &mol->atoms[g->h2a[p]];
                bool p_dbl_o = false;
                for (int e = g->adj_off[p]; e < g->adj_off[p + 1]; e++) {
                    int w = g->adj_to[e];
                    if (w != i && mol->atoms[g->h2a[w]].element == ELEM_O && g->adj_bo[e] >= 1.8) p_dbl_o = true;
                }
                if (ap->element == ELEM_S && p_dbl_o)      pka_a = -0.5;
                else if (ap->element == ELEM_P && p_dbl_o) pka_a = 2.1;
                else if (ap->element == ELEM_C && p_dbl_o) pka_a = 4.3 - 1.8 * ind_s;
                else if (ap->aromatic)                     pka_a = 9.9 - 2.2 * ind_s;
            } else if (a->element == ELEM_N && nh > 0) {
                int n_co = 0, n_so2 = 0;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    int p = g->adj_to[e];
                    const atom_t* ap = &mol->atoms[g->h2a[p]];
                    int d_o = 0;
                    for (int e2 = g->adj_off[p]; e2 < g->adj_off[p + 1]; e2++) {
                        if (mol->atoms[g->h2a[g->adj_to[e2]]].element == ELEM_O && g->adj_bo[e2] >= 1.8) d_o++;
                    }
                    if (ap->element == ELEM_S && d_o >= 2) n_so2++;
                    if (ap->element == ELEM_C && d_o >= 1) n_co++;
                }
                if (n_so2 > 0 && n_co > 0) pka_a = 4.8 - 1.2 * ind_s;
                else if (n_so2 > 0)        pka_a = 9.6 - 1.5 * ind_s;
                else if (n_co >= 2)        pka_a = 9.2 - 1.2 * ind_s;
            } else if (a->element == ELEM_S && nh > 0) {
                pka_a = 8.8 - 1.5 * ind_s;
            }
            if (pka_a > -50.0) {
                if (pka_a < -2.0) pka_a = -2.0;
                if (pka_a > 14.0) pka_a = 14.0;
                if (pka_a < min_acid) min_acid = pka_a;
                double f74 = 1.0 / (1.0 + pow(10.0, pka_a - 7.4));
                neg74 += f74;
                if (f74 > 1e-9 && f74 < 1.0 - 1e-9) ion_ent74 -= f74 * log(f74) + (1.0 - f74) * log(1.0 - f74);
                is_ion_a[i] = 1;
                n_ion++; n_acid_s++;
            }

            double pka_b = -99.0;
            if (a->element == ELEM_N) {
                bool adj_co_so = false, adj_ar = false, is_amid_guan = false;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    int p = g->adj_to[e];
                    const atom_t* ap = &mol->atoms[g->h2a[p]];
                    if (ap->aromatic) adj_ar = true;
                    int n_n = 0;
                    for (int e2 = g->adj_off[p]; e2 < g->adj_off[p + 1]; e2++) {
                        int w = g->adj_to[e2];
                        element_t we = mol->atoms[g->h2a[w]].element;
                        if (we == ELEM_O && g->adj_bo[e2] >= 1.8) adj_co_so = true;
                        if (we == ELEM_N && w != i && g->adj_bo[e2] >= 1.8) n_n++;
                    }
                    if (ap->element == ELEM_C && !ap->aromatic && n_n >= 1 && !adj_co_so) is_amid_guan = true;
                }
                if (a->charge > 0 && deg == 4 && nh == 0) pka_b = 14.0;
                else if (is_amid_guan) pka_b = 12.2 - 1.5 * ind_s;
                else if (a->charge > 0 || (!adj_co_so && !a->aromatic && !is_sp2[i] && !adj_ar)) pka_b = 9.8 - 2.2 * ind_s;
                else if (a->aromatic && nh == 0 && deg == 2) pka_b = 5.4 - 2.0 * ind_s;
                else if (!adj_co_so && !a->aromatic && adj_ar && !is_sp2[i]) pka_b = 4.6 - 2.2 * ind_s;
            }
            if (pka_b > -50.0) {
                if (pka_b < -2.0) pka_b = -2.0;
                if (pka_b > 14.0) pka_b = 14.0;
                if (pka_b > max_base) max_base = pka_b;
                double f74 = 1.0 / (1.0 + pow(10.0, 7.4 - pka_b));
                double f50 = 1.0 / (1.0 + pow(10.0, 5.0 - pka_b));
                pos74 += f74;
                pos50 += f50;
                if (f74 > 1e-9 && f74 < 1.0 - 1e-9) ion_ent74 -= f74 * log(f74) + (1.0 - f74) * log(1.0 - f74);
                is_ion_b[i] = 1;
                n_ion++; n_base_s++;
            }
        }

        double zwit74 = (pos74 > 0.0 && neg74 > 0.0) ? ((pos74 < neg74 ? pos74 : neg74) / (1.0 + fabs(pos74 - neg74))) : 0.0;

        /* Ionizable radial rim exposure, local lipophilic microenvironment & acid-base span */
        int ion_rim = 0, ion_uniq = 0, ab_pairs = 0;
        double ion_lipo_env = 0.0, ab_dist = 0.0;
        for (int i = 0; i < n; i++) {
            if (!is_ion_a[i] && !is_ion_b[i]) continue;
            ion_uniq++;
            if (rfrac[i] >= 0.65) ion_rim++;
            const int16_t* drow = g->dist + (size_t)i * sn;
            double env = 0.0; int ecnt = 0;
            for (int j = 0; j < n; j++) {
                int d = drow[j];
                if (d == 1 || d == 2) { env += lipo[j]; ecnt++; }
                if (is_ion_a[i] && is_ion_b[j] && d > 0) { ab_dist += (double)d; ab_pairs++; }
            }
            if (ecnt > 0) ion_lipo_env += env / (double)ecnt;
        }

        int keto_enol = 0, lac_lac = 0, amid_sh = 0;
        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[g->h2a[i]];
            if (a->element != ELEM_C || !is_sp2[i]) continue;
            bool has_o = false, has_ch = false, has_nh = false;
            int n_dbl_cnt = 0, n_nh_cnt = 0, n_both_cnt = 0;
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                int v = g->adj_to[e];
                const atom_t* av = &mol->atoms[g->h2a[v]];
                int vh = attached_h(mol, av);
                if (av->element == ELEM_O && g->adj_bo[e] >= 1.8) has_o = true;
                if (av->element == ELEM_C && !is_sp2[v] && vh > 0) has_ch = true;
                if (av->element == ELEM_N) {
                    bool is_dbl_n = (g->adj_bo[e] >= 1.8) || (g->adj_bo[e] >= 1.3 && vh == 0);
                    bool is_nh_n  = (vh > 0);
                    if (is_nh_n) { has_nh = true; n_nh_cnt++; }
                    if (is_dbl_n) n_dbl_cnt++;
                    if (is_dbl_n && is_nh_n) n_both_cnt++;
                }
            }
            if (has_o && has_ch) keto_enol++;
            if (has_o && has_nh) lac_lac++;
            /* Require two distinct nitrogens: one =N / arom-n and one -NH */
            if (n_dbl_cnt > 0 && n_nh_cnt > 0 && (n_dbl_cnt + n_nh_cnt - n_both_cnt) >= 2) amid_sh++;
        }
        int tot_taut = keto_enol + lac_lac + amid_sh;

        values[QFR_TautPka_AcidBaseGap].d     = (n_acid_s > 0 && n_base_s > 0) ? qfr_clean(min_acid - max_base) : 15.0;
        values[QFR_TautPka_ZwitterFrac74].d   = qfr_clean(zwit74);
        values[QFR_TautPka_IonEntropy74].d    = qfr_clean(ion_ent74);
        values[QFR_TautPka_PosFrac50].d       = qfr_clean(pos50);
        values[QFR_TautPka_IonSiteDensity].d  = qfr_clean((double)n_ion / (double)n);
        values[QFR_TautPka_KetoEnolCnt].d     = (double)keto_enol;
        values[QFR_TautPka_AmidineShiftCnt].d = (double)amid_sh;
        values[QFR_TautPka_TautEntropy].d     = qfr_clean(log(1.0 + (double)tot_taut));
        values[QFR_TautPka_IonRimFrac].d      = (ion_uniq > 0) ? qfr_clean((double)ion_rim / (double)ion_uniq) : 0.0;
        values[QFR_TautPka_IonLipoEnv].d      = (ion_uniq > 0) ? qfr_clean(ion_lipo_env / (double)ion_uniq) : 0.0;
        values[QFR_TautPka_AcidBaseDist].d    = (ab_pairs > 0) ? qfr_clean(ab_dist / (double)ab_pairs) : 0.0;
    }

    /* =========================================================================
     * 4. AnisoNC_: Quadrupole, Polarized C-H, Push-Pull & Chalcogen Locks (22)
     * ========================================================================= */
    {
        qfr_arom6_t rings[QFR_MAX_RINGS];
        int nr = qfr_find_arom6(mol, g, rings, QFR_MAX_RINGS);
        double qmin = 1e9, qmax = -1e9, qsum = 0.0;
        int qpos = 0;
        double ring_quad[QFR_MAX_RINGS], ring_rad[QFR_MAX_RINGS];
        double q_core_s = 0.0, q_rim_s = 0.0;
        int n_qcore = 0, n_qrim = 0;
        for (int r = 0; r < nr; r++) {
            double th = -0.35, rr = 0.0;
            for (int p = 0; p < 6; p++) {
                int u = rings[r].atoms[p];
                rr += rfrac[u];
                if (mol->atoms[g->h2a[u]].element == ELEM_N) th += 0.35;
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int s = g->adj_to[e];
                    bool in_r = false;
                    for (int k = 0; k < 6; k++) if (rings[r].atoms[k] == s) { in_r = true; break; }
                    if (!in_r) th += 0.40 * ewg[s];
                }
            }
            ring_quad[r] = th;
            ring_rad[r] = rr / 6.0;
            if (ring_rad[r] <= 0.55) { q_core_s += th; n_qcore++; }
            else                     { q_rim_s  += th; n_qrim++; }
            qsum += th;
            if (th < qmin) qmin = th;
            if (th > qmax) qmax = th;
            if (th > 0.0) qpos++;
        }

        double qgrad_max = 0.0;
        for (int r1 = 0; r1 < nr; r1++) {
            for (int r2 = r1 + 1; r2 < nr; r2++) {
                int md = 1000000;
                for (int p1 = 0; p1 < 6; p1++) {
                    const int16_t* dr = g->dist + (size_t)rings[r1].atoms[p1] * sn;
                    for (int p2 = 0; p2 < 6; p2++) {
                        int d = dr[rings[r2].atoms[p2]];
                        if (d >= 0 && d < md) md = d;
                    }
                }
                if (md < 100000) {
                    double gr = fabs(ring_quad[r1] - ring_quad[r2]) / (1.0 + (double)md);
                    if (gr > qgrad_max) qgrad_max = gr;
                }
            }
        }

        int pch_cnt = 0, pch_ar = 0, pch_ring = 0;
        double pch_str = 0.0, pch_max = 0.0, pch_lipo = 0.0, pch_md_hba = 1e9;
        int cl14 = 0, cl15 = 0;
        int arom_ch_tot = 0, arom_ch_dip = 0;
        double hal_pol_s = 0.0; int hal_cnt = 0;

        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[g->h2a[i]];
            int nh = attached_h(mol, a);
            if (a->element == ELEM_C && nh > 0) {
                if (a->aromatic) {
                    arom_ch_tot++;
                    bool ortho_dip = false;
                    for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                        int v = g->adj_to[e];
                        const atom_t* av = &mol->atoms[g->h2a[v]];
                        if (av->element == ELEM_N && av->aromatic) ortho_dip = true;
                        for (int e2 = g->adj_off[v]; e2 < g->adj_off[v + 1]; e2++) {
                            element_t we = mol->atoms[g->h2a[g->adj_to[e2]]].element;
                            if (we == ELEM_F || we == ELEM_Cl) ortho_dip = true;
                        }
                    }
                    if (ortho_dip) arom_ch_dip++;
                }
                double act = 0.0;
                double nl = 0.0; int nlc = 0;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    int v = g->adj_to[e];
                    const atom_t* av = &mol->atoms[g->h2a[v]];
                    nl += lipo[v]; nlc++;
                    if (g->adj_bo[e] >= 2.5) act += 0.85;
                    if (av->charge > 0) act += 0.90;
                    if (ewg[v] > 0.30) act += ewg[v];
                }
                if (act >= 0.35) {
                    pch_cnt++;
                    if (a->aromatic) pch_ar++;
                    if (is_ring[i]) pch_ring++;
                    pch_str += act * (double)nh;
                    if (act > pch_max) pch_max = act;
                    if (nlc > 0) pch_lipo += nl / (double)nlc;
                    const int16_t* dr = g->dist + (size_t)i * sn;
                    for (int j = 0; j < n; j++) {
                        if (is_hba[j] && dr[j] >= 2 && (double)dr[j] < pch_md_hba) pch_md_hba = (double)dr[j];
                    }
                }
            } else if (a->element == ELEM_F || a->element == ELEM_Cl || a->element == ELEM_Br || a->element == ELEM_I) {
                const int16_t* dr = g->dist + (size_t)i * sn;
                double pe = 0.0; int pc = 0;
                for (int j = 0; j < n; j++) {
                    if (dr[j] == 1 || dr[j] == 2) { pe += tpsa[j]; pc++; }
                }
                if (pc > 0) { hal_pol_s += pe / (double)pc; hal_cnt++; }
            } else if (a->element == ELEM_S && g->deg[i] == 2) {
                const int16_t* drow = g->dist + (size_t)i * sn;
                for (int j = 0; j < n; j++) {
                    element_t je = mol->atoms[g->h2a[j]].element;
                    if (je == ELEM_O || (je == ELEM_N && is_hba[j])) {
                        if (drow[j] == 3) cl14++;
                        else if (drow[j] == 4) cl15++;
                    }
                }
            }
        }

        /* Intramolecular push-pull conjugation & EWG-EDG lever arm */
        double pp_max = 0.0, pp_dist_s = 0.0;
        int pp_pairs = 0;
        for (int i = 0; i < n; i++) {
            if (ewg[i] <= 0.35) continue;
            const int16_t* dr = g->dist + (size_t)i * sn;
            for (int j = 0; j < n; j++) {
                if (ewg[j] >= -0.15) continue;
                int d = dr[j];
                if (d <= 0) continue;
                pp_dist_s += (double)d;
                pp_pairs++;
                if (is_sp2[i] || is_sp2[j]) {
                    double v = (ewg[i] - ewg[j]) / (1.0 + (double)d);
                    if (v > pp_max) pp_max = v;
                }
            }
        }

        /* Intramolecular cation-pi & anion-pi potentials */
        double cpi_pot = 0.0, api_pot = 0.0;
        for (int i = 0; i < n; i++) {
            if (is_base[i]) {
                for (int r = 0; r < nr; r++) {
                    if (ring_quad[r] >= 0.0) continue;
                    double rd = 0.0;
                    for (int p = 0; p < 6; p++) {
                        int dd = g->dist[(size_t)i * sn + (size_t)rings[r].atoms[p]];
                        rd += (dd > 0) ? (double)dd : 10.0;
                    }
                    cpi_pot += (-ring_quad[r]) / (1.0 + rd / 6.0);
                }
            }
            if (is_hba[i] && q[i] < -0.10) {
                for (int r = 0; r < nr; r++) {
                    if (ring_quad[r] <= 0.0) continue;
                    double rd = 0.0;
                    for (int p = 0; p < 6; p++) {
                        int dd = g->dist[(size_t)i * sn + (size_t)rings[r].atoms[p]];
                        rd += (dd > 0) ? (double)dd : 10.0;
                    }
                    api_pot += ring_quad[r] * (-q[i]) / (1.0 + rd / 6.0);
                }
            }
        }

        values[QFR_AnisoNC_QuadMin].d           = (nr > 0) ? qfr_clean(qmin) : 0.0;
        values[QFR_AnisoNC_QuadMax].d           = (nr > 0) ? qfr_clean(qmax) : 0.0;
        values[QFR_AnisoNC_QuadSpan].d          = (nr > 0) ? qfr_clean(qmax - qmin) : 0.0;
        values[QFR_AnisoNC_QuadMean].d          = (nr > 0) ? qfr_clean(qsum / (double)nr) : 0.0;
        values[QFR_AnisoNC_QuadPosFrac].d       = (nr > 0) ? qfr_clean((double)qpos / (double)nr) : 0.0;
        values[QFR_AnisoNC_PolarCH_Cnt].d       = (double)pch_cnt;
        values[QFR_AnisoNC_PolarCH_Strength].d  = qfr_clean(pch_str);
        values[QFR_AnisoNC_PolarCH_MaxAct].d    = qfr_clean(pch_max);
        values[QFR_AnisoNC_PolarCH_AromFrac].d  = (pch_cnt > 0) ? qfr_clean((double)pch_ar / (double)pch_cnt) : 0.0;
        values[QFR_AnisoNC_ChalcLock14].d       = (double)cl14;
        values[QFR_AnisoNC_ChalcLock15].d       = (double)cl15;
        values[QFR_AnisoNC_CationPi_Pot].d      = qfr_clean(cpi_pot);
        values[QFR_AnisoNC_PolarCH_LipoMean].d  = (pch_cnt > 0) ? qfr_clean(pch_lipo / (double)pch_cnt) : 0.0;
        values[QFR_AnisoNC_PolarCH_MinDistHBA].d= (pch_md_hba < 1e8) ? qfr_clean(pch_md_hba) : 0.0;
        values[QFR_AnisoNC_PolarCH_RingFrac].d  = (pch_cnt > 0) ? qfr_clean((double)pch_ring / (double)pch_cnt) : 0.0;
        values[QFR_AnisoNC_QuadGradMax].d       = qfr_clean(qgrad_max);
        values[QFR_AnisoNC_QuadCoreRimDiff].d   = (n_qcore > 0 && n_qrim > 0) ? qfr_clean(q_core_s / n_qcore - q_rim_s / n_qrim) : 0.0;
        values[QFR_AnisoNC_AromCH_DipoleAlign].d= (arom_ch_tot > 0) ? qfr_clean((double)arom_ch_dip / (double)arom_ch_tot) : 0.0;
        values[QFR_AnisoNC_PushPullPathMax].d   = qfr_clean(pp_max);
        values[QFR_AnisoNC_PushPullMeanDist].d  = (pp_pairs > 0) ? qfr_clean(pp_dist_s / (double)pp_pairs) : 0.0;
        values[QFR_AnisoNC_HalPolarityEnv].d    = (hal_cnt > 0) ? qfr_clean(hal_pol_s / (double)hal_cnt) : 0.0;
        values[QFR_AnisoNC_AnionPi_Pot].d       = qfr_clean(api_pot);
    }

    /* =========================================================================
     * 5. InfoWalk_: Dual 4-Channel NEON PageRank + Non-Backtracking Spectrum (23)
     * ========================================================================= */
    if (g->heavy_edges > 0) {
        const size_t n4 = sn * 4u;

        /* Set 1 Short-range (alpha=0.45, 5 iters) for multi-scale damping shift */
        memcpy(pr_a, pr_seed, n4 * sizeof(double));
        for (int it = 0; it < 5; it++) {
            pr4_step(g, inv_deg, pr_seed, pr_a, pr_b, 0.45);
            double* tmp = pr_a; pr_a = pr_b; pr_b = tmp;
        }
        memcpy(pr_short, pr_a, n4 * sizeof(double));

        /* Set 1 Long-range (alpha=0.85, 10 iters): { Pol, Lipo+, HBD, Arom } */
        memcpy(pr_a, pr_seed, n4 * sizeof(double));
        for (int it = 0; it < 10; it++) {
            pr4_step(g, inv_deg, pr_seed, pr_a, pr_b, 0.85);
            double* tmp = pr_a; pr_a = pr_b; pr_b = tmp;
        }

        double dot_pl = 0.0, n_p = 0.0, n_l = 0.0;
        double dot_da = 0.0, n_d = 0.0, n_a = 0.0;
        double kl_pl = 0.0, ent_l = 0.0;
        double arom_spill = 0.0, pol_spill = 0.0;
        double top1_p = 0.0, shift_pol = 0.0, shift_lipo = 0.0;
        double stack_ch0[QFR_STACK_ATOMS], stack_ch1[QFR_STACK_ATOMS];
        double* ch0 = (n <= QFR_STACK_ATOMS) ? stack_ch0 : malloc(sn * sizeof(double));
        double* ch1 = (n <= QFR_STACK_ATOMS) ? stack_ch1 : malloc(sn * sizeof(double));

        for (int i = 0; i < n; i++) {
            const double* p = pr_a + (size_t)i * 4u;
            const double* ps = pr_short + (size_t)i * 4u;
            double p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
            if (ch0) ch0[i] = p0;
            if (ch1) ch1[i] = p1;
            dot_pl += p0 * p1; n_p += p0 * p0; n_l += p1 * p1;
            dot_da += p2 * p3; n_d += p2 * p2; n_a += p3 * p3;
            if (p1 > 1e-12) ent_l -= p1 * log(p1);
            if (p0 > 1e-12 && p1 > 1e-12) kl_pl += 0.5 * (p0 * log(p0 / p1) + p1 * log(p1 / p0));
            if (!is_arom[i]) arom_spill += p3;
            if (tpsa[i] <= 0.0) pol_spill += p0;
            if (p0 > top1_p) top1_p = p0;
            shift_pol  += fabs(p0 - ps[0]);
            shift_lipo += fabs(p1 - ps[1]);
        }
        double inv_ln = (n > 1) ? (1.0 / log((double)n)) : 0.0;
        values[QFR_InfoWalk_PR_CosPolLipo].d     = (n_p > 1e-12 && n_l > 1e-12) ? qfr_clean(dot_pl / sqrt(n_p * n_l)) : 0.0;
        values[QFR_InfoWalk_PR_CosHBDArom].d     = (n_d > 1e-12 && n_a > 1e-12) ? qfr_clean(dot_da / sqrt(n_d * n_a)) : 0.0;
        values[QFR_InfoWalk_PR_KL_PolLipo].d     = qfr_clean(kl_pl);
        values[QFR_InfoWalk_PR_EntLipo].d        = qfr_clean(ent_l * inv_ln);
        values[QFR_InfoWalk_PR_GiniPol].d        = ch0 ? qfr_clean(gini_coeff(ch0, n)) : 0.0;
        values[QFR_InfoWalk_PR_GiniLipo].d       = ch1 ? qfr_clean(gini_coeff(ch1, n)) : 0.0;
        values[QFR_InfoWalk_PR_AromSpill].d      = qfr_clean(arom_spill);
        values[QFR_InfoWalk_PR_PolSpill].d       = qfr_clean(pol_spill);
        values[QFR_InfoWalk_PR_Top1Pol].d        = qfr_clean(top1_p);
        values[QFR_InfoWalk_PR_ScaleShiftPol].d  = qfr_clean(shift_pol);
        values[QFR_InfoWalk_PR_ScaleShiftLipo].d = qfr_clean(shift_lipo);
        if (ch0 && ch0 != stack_ch0) free(ch0);
        if (ch1 && ch1 != stack_ch1) free(ch1);

        /* Save Set 1 {Pol, Arom} in pr_short slots [0, 3] before running Set 2 */
        for (int i = 0; i < n; i++) {
            pr_short[(size_t)i * 4u + 0] = pr_a[(size_t)i * 4u + 0]; /* Pol */
            pr_short[(size_t)i * 4u + 3] = pr_a[(size_t)i * 4u + 3]; /* Arom */
        }

        /* Set 2 4-channel NEON PageRank: { EWG+, EDG-, Hal/S/P, RingSp3 } */
        double s2_sum[4] = {0, 0, 0, 0};
        for (int i = 0; i < n; i++) {
            element_t el = mol->atoms[g->h2a[i]].element;
            double* s4 = pr_seed + (size_t)i * 4u;
            s4[0] = (ewg[i] > 0.0) ? ewg[i] : 0.0;
            s4[1] = (ewg[i] < 0.0) ? (-ewg[i]) : 0.0;
            s4[2] = (el == ELEM_F || el == ELEM_Cl || el == ELEM_Br || el == ELEM_I ||
                     el == ELEM_S || el == ELEM_P) ? 1.0 : 0.0;
            s4[3] = (is_ring[i] && !is_sp2[i]) ? 1.0 : 0.0;
            for (int c = 0; c < 4; c++) s2_sum[c] += s4[c];
        }
        for (int i = 0; i < n; i++) {
            double* s4 = pr_seed + (size_t)i * 4u;
            for (int c = 0; c < 4; c++) s4[c] = (s2_sum[c] > 1e-12) ? (s4[c] / s2_sum[c]) : 0.0;
        }
        memcpy(pr_a, pr_seed, n4 * sizeof(double));
        for (int it = 0; it < 10; it++) {
            pr4_step(g, inv_deg, pr_seed, pr_a, pr_b, 0.85);
            double* tmp = pr_a; pr_a = pr_b; pr_b = tmp;
        }

        double dot_ee = 0.0, n_ew = 0.0, n_ed = 0.0;
        double dot_hp = 0.0, n_hl = 0.0, dot_sa = 0.0, n_s3 = 0.0;
        double ewg_spill = 0.0, edg_spill = 0.0, top1_ewg = 0.0, top1_edg = 0.0;
        for (int i = 0; i < n; i++) {
            const double* p = pr_a + (size_t)i * 4u;
            double pe = p[0], pd = p[1], ph = p[2], ps3 = p[3];
            double p_pol  = pr_short[(size_t)i * 4u + 0];
            double p_arom = pr_short[(size_t)i * 4u + 3];
            dot_ee += pe * pd;   n_ew += pe * pe;   n_ed += pd * pd;
            dot_hp += ph * p_pol; n_hl += ph * ph;
            dot_sa += ps3 * p_arom; n_s3 += ps3 * ps3;
            if (ewg[i] <= 0.0) ewg_spill += pe;
            if (ewg[i] >= 0.0) edg_spill += pd;
            if (pe > top1_ewg) top1_ewg = pe;
            if (pd > top1_edg) top1_edg = pd;
        }
        values[QFR_InfoWalk_PR_CosEwgEdg].d  = (n_ew > 1e-12 && n_ed > 1e-12) ? qfr_clean(dot_ee / sqrt(n_ew * n_ed)) : 0.0;
        values[QFR_InfoWalk_PR_EwgSpill].d   = qfr_clean(ewg_spill);
        values[QFR_InfoWalk_PR_EdgSpill].d   = qfr_clean(edg_spill);
        values[QFR_InfoWalk_PR_Top1Ewg].d    = qfr_clean(top1_ewg);
        values[QFR_InfoWalk_PR_Top1Edg].d    = qfr_clean(top1_edg);
        values[QFR_InfoWalk_PR_CosHalPol].d  = (n_hl > 1e-12 && n_p > 1e-12) ? qfr_clean(dot_hp / sqrt(n_hl * n_p)) : 0.0;
        values[QFR_InfoWalk_PR_CosSp3Arom].d = (n_s3 > 1e-12 && n_a > 1e-12) ? qfr_clean(dot_sa / sqrt(n_s3 * n_a)) : 0.0;

        /* Non-backtracking Hashimoto closed returns (sparse active-edge list) */
        int m2 = 2 * g->heavy_edges;
        if (m2 > 0 && m2 <= QFR_MAX_NB_EDGES) {
            int de_u[QFR_MAX_NB_EDGES], de_v[QFR_MAX_NB_EDGES];
            int idx = 0;
            for (int u = 0; u < n; u++) {
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    de_u[idx] = u;
                    de_v[idx] = v;
                    idx++;
                }
            }
            double x0[QFR_MAX_NB_EDGES], x1[QFR_MAX_NB_EDGES], edge_ret6[QFR_MAX_NB_EDGES];
            int act0[QFR_MAX_NB_EDGES], act1[QFR_MAX_NB_EDGES];
            memset(x0, 0, (size_t)m2 * sizeof(double));
            memset(x1, 0, (size_t)m2 * sizeof(double));
            double ret[7] = {0};
            for (int start_e = 0; start_e < m2; start_e++) {
                x0[start_e] = 1.0;
                act0[0] = start_e;
                int na0 = 1;
                double er6 = 0.0;
                for (int step = 1; step <= 6 && na0 > 0; step++) {
                    int na1 = 0;
                    for (int a = 0; a < na0; a++) {
                        int e = act0[a];
                        double val = x0[e];
                        x0[e] = 0.0;
                        int u = de_u[e], v = de_v[e];
                        for (int k = g->adj_off[v]; k < g->adj_off[v + 1]; k++) {
                            if (g->adj_to[k] != u) {
                                if (x1[k] == 0.0) act1[na1++] = k;
                                x1[k] += val;
                            }
                        }
                    }
                    if (step >= 3) ret[step] += x1[start_e];
                    if (step == 6) er6 = x1[start_e];
                    if (step < 6) {
                        for (int a = 0; a < na1; a++) {
                            int k = act1[a];
                            x0[k] = x1[k];
                            x1[k] = 0.0;
                            act0[a] = k;
                        }
                        na0 = na1;
                    } else {
                        for (int a = 0; a < na1; a++) x1[act1[a]] = 0.0;
                        na0 = 0;
                    }
                }
                edge_ret6[start_e] = er6;
            }
            double inv_m2 = 1.0 / (double)m2;
            values[QFR_InfoWalk_NB_Ret6].d         = qfr_clean(ret[6] * inv_m2);
            double even_r = ret[4] + ret[6], odd_r = ret[3] + ret[5];
            values[QFR_InfoWalk_NB_EvenOddRatio].d = qfr_clean((even_r + 1.0) / (odd_r + 1.0));
            values[QFR_InfoWalk_NB_RetAsym].d      = qfr_clean(gini_coeff(edge_ret6, m2));
        }
    }

    /* =========================================================================
     * 6. TopoShape_: 2-Core vs Fronds, Radial Shells & Slopes (20)
     * ========================================================================= */
    {
        /* Iterative 2-core peeling */
        for (int i = 0; i < n; i++) is_core2[i] = 1;
        int head = 0, tail = 0;
        for (int i = 0; i < n; i++) {
            if (deg_c[i] <= 1) { is_core2[i] = 0; bfs_q[tail++] = i; }
        }
        while (head < tail) {
            int u = bfs_q[head++];
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (is_core2[v]) {
                    deg_c[v]--;
                    if (deg_c[v] <= 1) { is_core2[v] = 0; bfs_q[tail++] = v; }
                }
            }
        }
        int n_core2 = 0, n_frond_atoms = 0;
        double f_lipo = 0.0, c_pol = 0.0, f_pol = 0.0, c_vol = 0.0, f_vol = 0.0;
        for (int i = 0; i < n; i++) {
            if (is_core2[i]) { n_core2++; c_pol += tpsa[i]; c_vol += vol[i]; }
            else             { n_frond_atoms++; f_lipo += lipo[i]; f_pol += tpsa[i]; f_vol += vol[i]; }
        }

        /* Connected acyclic frond components hanging off the 2-core */
        memset(vis, 0, sn * sizeof(int));
        int frond_cnt = 0;
        double flen_s = 0.0, flen_s2 = 0.0;
        double fpol_s = 0.0, fpol_s2 = 0.0;
        double flip_min = 1e9, flip_max = -1e9;
        for (int i = 0; i < n; i++) {
            if (is_core2[i] || vis[i]) continue;
            int h = 0, t = 0;
            vis[i] = 1; bfs_q[t++] = i;
            double comp_pol = 0.0, comp_lipo = 0.0;
            while (h < t) {
                int u = bfs_q[h++];
                comp_pol += tpsa[u];
                comp_lipo += lipo[u];
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    if (!is_core2[v] && !vis[v]) { vis[v] = 1; bfs_q[t++] = v; }
                }
            }
            frond_cnt++;
            double fl = (double)t;
            double mp = comp_pol / fl;
            double ml = comp_lipo / fl;
            flen_s += fl; flen_s2 += fl * fl;
            fpol_s += mp; fpol_s2 += mp * mp;
            if (ml < flip_min) flip_min = ml;
            if (ml > flip_max) flip_max = ml;
        }
        double fl_mu = (frond_cnt > 0) ? (flen_s / (double)frond_cnt) : 0.0;
        double fl_var = (frond_cnt > 0) ? (flen_s2 / (double)frond_cnt - fl_mu * fl_mu) : 0.0;
        double fp_mu = (frond_cnt > 0) ? (fpol_s / (double)frond_cnt) : 0.0;
        double fp_var = (frond_cnt > 0) ? (fpol_s2 / (double)frond_cnt - fp_mu * fp_mu) : 0.0;

        values[QFR_TopoShape_FrondLenMean].d      = qfr_clean(fl_mu);
        values[QFR_TopoShape_FrondLenStd].d       = qfr_clean(fl_var > 0.0 ? sqrt(fl_var) : 0.0);
        values[QFR_TopoShape_FrondLipoMean].d     = (n_frond_atoms > 0) ? qfr_clean(f_lipo / (double)n_frond_atoms) : 0.0;
        double cp_m = (n_core2 > 0)       ? (c_pol / (double)n_core2)       : 0.0;
        double fp_m = (n_frond_atoms > 0) ? (f_pol / (double)n_frond_atoms) : 0.0;
        values[QFR_TopoShape_CoreFrond_PolDiff].d = (n_core2 > 0 && n_frond_atoms > 0) ? qfr_clean(cp_m - fp_m) : 0.0;
        values[QFR_TopoShape_CoreFrond_VolRatio].d= qfr_clean((c_vol + 1.0) / (f_vol + 1.0));
        values[QFR_TopoShape_FrondPolarityStd].d  = qfr_clean(fp_var > 0.0 ? sqrt(fp_var) : 0.0);
        values[QFR_TopoShape_FrondLipoSpan].d     = (frond_cnt >= 2) ? qfr_clean(flip_max - flip_min) : 0.0;

        /* Radial shell ratios & linear slopes of LogP, TPSA, volume vs rfrac */
        double core_m = 0.0, tot_m = 0.0;
        double rim_pol = 0.0, tot_pol = 0.0, rim_lipo = 0.0, tot_lipo = 0.0;
        double rim_q = 0.0, core_q = 0.0;
        int core_ar = 0, tot_ar = 0, rim_hbd = 0, tot_hbd = 0, rim_hba = 0, tot_hba = 0;
        double bd_s = 0.0, bd_s2 = 0.0; int n_leaves = 0;

        double sr = 0.0, sr2 = 0.0;
        double sl = 0.0, srl = 0.0, sp = 0.0, srp = 0.0, sv = 0.0, srv = 0.0;
        double ecc_s = 0.0;
        for (int i = 0; i < n; i++) {
            double rf = rfrac[i];
            tot_m += mass[i];
            if (rf <= 0.50) { core_m += mass[i]; core_q += fabs(q[i]); if (is_arom[i]) core_ar++; }
            if (is_arom[i]) tot_ar++;
            double lp_p = lipo[i] > 0.0 ? lipo[i] : 0.0;
            tot_pol += tpsa[i]; tot_lipo += lp_p;
            if (is_hbd[i]) tot_hbd++;
            if (is_hba[i]) tot_hba++;
            if (rf >= 0.65) {
                rim_pol += tpsa[i]; rim_lipo += lp_p; rim_q += fabs(q[i]);
                if (is_hbd[i]) rim_hbd++;
                if (is_hba[i]) rim_hba++;
            }
            if (g->deg[i] == 1) { bd_s += (double)d_cen[i]; bd_s2 += (double)d_cen[i] * (double)d_cen[i]; n_leaves++; }
            sr += rf; sr2 += rf * rf;
            sl += lipo[i]; srl += rf * lipo[i];
            sp += tpsa[i]; srp += rf * tpsa[i];
            sv += vol[i];  srv += rf * vol[i];
            ecc_s += (double)ecc[i];
        }
        double bd_var = (n_leaves > 0) ? (bd_s2 / (double)n_leaves - (bd_s / (double)n_leaves) * (bd_s / (double)n_leaves)) : 0.0;
        double r_var = sr2 - sr * sr / (double)n;
        double slope_l = (r_var > 1e-9) ? ((srl - sr * sl / (double)n) / r_var) : 0.0;
        double slope_p = (r_var > 1e-9) ? ((srp - sr * sp / (double)n) / r_var) : 0.0;
        double slope_v = (r_var > 1e-9) ? ((srv - sr * sv / (double)n) / r_var) : 0.0;

        /* Eccentricity skewness */
        double ecc_mu = ecc_s / (double)n;
        double em2 = 0.0, em3 = 0.0;
        for (int i = 0; i < n; i++) {
            double de = (double)ecc[i] - ecc_mu;
            em2 += de * de;
            em3 += de * de * de;
        }
        em2 /= (double)n; em3 /= (double)n;
        double ecc_skew = (em2 > 1e-9) ? (em3 / (em2 * sqrt(em2))) : 0.0;

        values[QFR_TopoShape_CoreMassFrac].d    = (tot_m > 1e-6) ? qfr_clean(core_m / tot_m) : 0.0;
        values[QFR_TopoShape_RimPolarRatio].d   = (tot_pol > 1e-6) ? qfr_clean(rim_pol / tot_pol) : 0.0;
        values[QFR_TopoShape_RimLipoRatio].d    = (tot_lipo > 1e-6) ? qfr_clean(rim_lipo / tot_lipo) : 0.0;
        values[QFR_TopoShape_RimChargeAsym].d   = qfr_clean((rim_q - core_q) / (rim_q + core_q + 1e-6));
        values[QFR_TopoShape_BranchDepthStd].d  = qfr_clean(bd_var > 0.0 ? sqrt(bd_var) : 0.0);
        values[QFR_TopoShape_CoreAromRatio].d   = (tot_ar > 0) ? qfr_clean((double)core_ar / (double)tot_ar) : 0.0;
        values[QFR_TopoShape_RimHBD_Ratio].d    = (tot_hbd > 0) ? qfr_clean((double)rim_hbd / (double)tot_hbd) : 0.0;
        values[QFR_TopoShape_RimHBA_Ratio].d    = (tot_hba > 0) ? qfr_clean((double)rim_hba / (double)tot_hba) : 0.0;
        values[QFR_TopoShape_RadialLipoSlope].d = qfr_clean(slope_l);
        values[QFR_TopoShape_RadialPolSlope].d  = qfr_clean(slope_p);
        values[QFR_TopoShape_RadialVolSlope].d  = qfr_clean(slope_v);
        values[QFR_TopoShape_EccSkewness].d     = qfr_clean(ecc_skew);
        values[QFR_TopoShape_CenterFrac].d      = qfr_clean((double)n_center / (double)n);
    }

    if (dbuf != stack_d) free(dbuf);
    if (u8buf != stack_u8) free(u8buf);
    if (ibuf != stack_i) free(ibuf);
    return NUM_QSAR_FRONTIER_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_frontier_all, NUM_QSAR_FRONTIER_DESCRIPTORS)

#define QSAR_FRONTIER_LIST(X) \
    /* 1. Chiral3D_ (16) */ \
    X(Chiral3D_StereoDensity,      DESC_CATEGORY_STERIC,     "Fraction of heavy atoms that are stereogenic centers") \
    X(Chiral3D_RingStereoFrac,     DESC_CATEGORY_STERIC,     "Fraction of stereogenic centers embedded in rings") \
    X(Chiral3D_AdjStereoPairs,     DESC_CATEGORY_STERIC,     "Count of vicinal directly-bonded stereocenter pairs") \
    X(Chiral3D_BranchMassStd,      DESC_CATEGORY_STERIC,     "Relative mass std across branches of tetrahedral centers") \
    X(Chiral3D_MaxBranchContrast,  DESC_CATEGORY_PROPERTIES, "Max physicochemical branch contrast at tetrahedral centers") \
    X(Chiral3D_MinDistHBD,         DESC_CATEGORY_STERIC,     "Shortest distance from any stereocenter to an H-bond donor") \
    X(Chiral3D_MinDistBase,        DESC_CATEGORY_STERIC,     "Shortest distance from any stereocenter to a basic amine") \
    X(Chiral3D_MinDistArom,        DESC_CATEGORY_STERIC,     "Shortest distance from any stereocenter to an aromatic ring") \
    X(Chiral3D_Sp3ElbowFrac,       DESC_CATEGORY_STERIC,     "Fraction of sp3 carbons acting as inter-ring 3D elbows") \
    X(Chiral3D_Sp3ElbowLipo,       DESC_CATEGORY_PROPERTIES, "Mean lipophilicity of inter-ring sp3 3D elbow atoms") \
    X(Chiral3D_ProchiralCnt,       DESC_CATEGORY_STERIC,     "Count of prochiral tetrahedral centers (3 distinct branches)") \
    X(Chiral3D_ElbowPolMean,       DESC_CATEGORY_PROPERTIES, "Mean Ertl TPSA of acyclic inter-ring sp3 elbow atoms") \
    X(Chiral3D_ElbowRingSpan,      DESC_CATEGORY_STERIC,     "Relative mass asymmetry of ring systems bridged by sp3 elbows") \
    X(Chiral3D_OutOfPlaneSubst,    DESC_CATEGORY_STERIC,     "Fraction of ring substituents exiting from sp3 ring atoms") \
    X(Chiral3D_StereoPolContrast,  DESC_CATEGORY_PROPERTIES, "Relative polar branch asymmetry at tetrahedral centers") \
    X(Chiral3D_FlatTo3D_Boundary,  DESC_CATEGORY_STERIC,     "Ring fraction of sp2-sp3 hybridization junction bonds") \
    /* 2. MetabSOM_ (14) */ \
    X(MetabSOM_AllylicCH_Cnt,      DESC_CATEGORY_PROPERTIES, "Allylic C-H CYP450 oxidation soft-spot count") \
    X(MetabSOM_AlphaN_CH,          DESC_CATEGORY_PROPERTIES, "Alpha-N C-H N-dealkylation soft-spot count") \
    X(MetabSOM_AromRichCH,         DESC_CATEGORY_PROPERTIES, "Electron-rich unsubstituted aromatic oxidation cH count") \
    X(MetabSOM_MinBDE,             DESC_CATEGORY_ENERGETIC,  "Estimated minimum C-H bond dissociation energy (kcal/mol)") \
    X(MetabSOM_MeanSoftBDE,        DESC_CATEGORY_ENERGETIC,  "Mean C-H BDE across CYP450 metabolic soft spots (kcal/mol)") \
    X(MetabSOM_SoftSpotFrac,       DESC_CATEGORY_PROPERTIES, "Fraction of heavy atoms that are oxidative soft spots") \
    X(MetabSOM_SoftShieldMean,     DESC_CATEGORY_STERIC,     "Mean 1-2 hop steric shielding around metabolic soft spots") \
    X(MetabSOM_SoftDispersion,     DESC_CATEGORY_STERIC,     "Mean topological distance between metabolic soft spots") \
    X(MetabSOM_DealkylRatio,       DESC_CATEGORY_PROPERTIES, "Fraction of soft spots due to N/O-dealkylation") \
    X(MetabSOM_MetabStabilityIdx,  DESC_CATEGORY_PROPERTIES, "Inverse oxidative metabolic stability index 1/(1+load)") \
    X(MetabSOM_SoftLipoContrast,   DESC_CATEGORY_PROPERTIES, "Mean LogP of soft-spot atoms minus non-soft-spot atoms") \
    X(MetabSOM_SoftRimFrac,        DESC_CATEGORY_STERIC,     "Fraction of metabolic soft spots on outer 35% radial rim") \
    X(MetabSOM_SoftPolDist,        DESC_CATEGORY_STERIC,     "Mean shortest distance from soft spots to polar anchor") \
    X(MetabSOM_AromBlockRatio,     DESC_CATEGORY_PROPERTIES, "Ratio of F/Cl-blocked aryl carbons to vulnerable rich cH") \
    /* 3. TautPka_ (11) */ \
    X(TautPka_AcidBaseGap,         DESC_CATEGORY_ELECTRONIC, "Micro-pKa gap between strongest acid and strongest base") \
    X(TautPka_ZwitterFrac74,       DESC_CATEGORY_PROPERTIES, "Zwitterionic microspecies probability index at pH 7.4") \
    X(TautPka_IonEntropy74,        DESC_CATEGORY_ENERGETIC,  "Protonation state Shannon entropy at pH 7.4") \
    X(TautPka_PosFrac50,           DESC_CATEGORY_ELECTRONIC, "Expected positive protonated charge at endosomal pH 5.0") \
    X(TautPka_IonSiteDensity,      DESC_CATEGORY_PROPERTIES, "Fraction of heavy atoms that are pKa-ionizable sites") \
    X(TautPka_KetoEnolCnt,         DESC_CATEGORY_PROPERTIES, "Count of keto-enol prototropic tautomer motifs") \
    X(TautPka_AmidineShiftCnt,     DESC_CATEGORY_PROPERTIES, "Count of amidine/guanidine/imidazole 1,3-H shift motifs") \
    X(TautPka_TautEntropy,         DESC_CATEGORY_ENERGETIC,  "Log tautomeric conformational entropy ln(1 + paths)") \
    X(TautPka_IonRimFrac,          DESC_CATEGORY_STERIC,     "Fraction of ionizable pKa sites on outer 35% radial rim") \
    X(TautPka_IonLipoEnv,          DESC_CATEGORY_PROPERTIES, "Mean LogP of 1-2 hop microenvironment around pKa sites") \
    X(TautPka_AcidBaseDist,        DESC_CATEGORY_STERIC,     "Mean topological distance between acidic and basic sites") \
    /* 4. AnisoNC_ (22) */ \
    X(AnisoNC_QuadMin,             DESC_CATEGORY_ELECTRONIC, "Most electron-rich aryl quadrupole Theta_zz (cation-pi)") \
    X(AnisoNC_QuadMax,             DESC_CATEGORY_ELECTRONIC, "Most electron-poor aryl quadrupole Theta_zz (anion-pi)") \
    X(AnisoNC_QuadSpan,            DESC_CATEGORY_ELECTRONIC, "Aromatic quadrupole span (max - min) for pi-pi complementarity") \
    X(AnisoNC_QuadMean,            DESC_CATEGORY_ELECTRONIC, "Mean aromatic ring quadrupole moment proxy Theta_zz") \
    X(AnisoNC_QuadPosFrac,         DESC_CATEGORY_ELECTRONIC, "Fraction of aryl rings with electron-poor positive Theta_zz") \
    X(AnisoNC_PolarCH_Cnt,         DESC_CATEGORY_PROPERTIES, "Count of EWG/cation-activated polarized C-H...O donors") \
    X(AnisoNC_PolarCH_Strength,    DESC_CATEGORY_ELECTRONIC, "Total activation strength of polarized C-H...O donors") \
    X(AnisoNC_PolarCH_MaxAct,      DESC_CATEGORY_ELECTRONIC, "Peak single-site polarized C-H...O donor activation") \
    X(AnisoNC_PolarCH_AromFrac,    DESC_CATEGORY_PROPERTIES, "Aromatic fraction of activated polarized C-H donors") \
    X(AnisoNC_ChalcLock14,         DESC_CATEGORY_STERIC,     "Count of 1,4-S...O/N intramolecular chalcogen locks") \
    X(AnisoNC_ChalcLock15,         DESC_CATEGORY_STERIC,     "Count of 1,5-S...O/N intramolecular chalcogen locks") \
    X(AnisoNC_CationPi_Pot,        DESC_CATEGORY_ENERGETIC,  "Intramolecular cation-pi folding attraction potential") \
    X(AnisoNC_PolarCH_LipoMean,    DESC_CATEGORY_PROPERTIES, "Mean 1-hop neighbor LogP around polarized C-H donors") \
    X(AnisoNC_PolarCH_MinDistHBA,  DESC_CATEGORY_STERIC,     "Shortest distance from polarized C-H donor to HBA lock") \
    X(AnisoNC_PolarCH_RingFrac,    DESC_CATEGORY_PROPERTIES, "Ring fraction of activated polarized C-H...O donors") \
    X(AnisoNC_QuadGradMax,         DESC_CATEGORY_ELECTRONIC, "Peak inter-ring aryl quadrupole gradient |dTheta|/(1+d)") \
    X(AnisoNC_QuadCoreRimDiff,     DESC_CATEGORY_ELECTRONIC, "Core minus peripheral aromatic ring quadrupole difference") \
    X(AnisoNC_AromCH_DipoleAlign,  DESC_CATEGORY_ELECTRONIC, "Fraction of aryl cH ortho to aza-N or C-F/C-Cl dipoles") \
    X(AnisoNC_PushPullPathMax,     DESC_CATEGORY_ELECTRONIC, "Peak conjugated push-pull charge-transfer gradient") \
    X(AnisoNC_PushPullMeanDist,    DESC_CATEGORY_STERIC,     "Mean topological lever arm between strong EWG and EDG") \
    X(AnisoNC_HalPolarityEnv,      DESC_CATEGORY_PROPERTIES, "Mean 1-2 hop Ertl TPSA surrounding halogen atoms") \
    X(AnisoNC_AnionPi_Pot,         DESC_CATEGORY_ENERGETIC,  "Intramolecular anion-pi interaction potential with aryls") \
    /* 5. InfoWalk_ (21) */ \
    X(InfoWalk_PR_CosPolLipo,      DESC_CATEGORY_PROPERTIES, "NEON Personalized PageRank cosine overlap Polar vs Lipo") \
    X(InfoWalk_PR_CosHBDArom,      DESC_CATEGORY_PROPERTIES, "NEON Personalized PageRank cosine overlap HBD vs Arom") \
    X(InfoWalk_PR_KL_PolLipo,      DESC_CATEGORY_PROPERTIES, "Symmetric KL divergence between Polar and Lipo PageRank") \
    X(InfoWalk_PR_EntLipo,         DESC_CATEGORY_PROPERTIES, "Normalized Shannon entropy of Lipo Personalized PageRank") \
    X(InfoWalk_PR_GiniPol,         DESC_CATEGORY_PROPERTIES, "Gini concentration index of Polar Personalized PageRank") \
    X(InfoWalk_PR_GiniLipo,        DESC_CATEGORY_PROPERTIES, "Gini concentration index of Lipo Personalized PageRank") \
    X(InfoWalk_PR_AromSpill,       DESC_CATEGORY_PROPERTIES, "Aromatic PageRank probability spilling onto non-arom atoms") \
    X(InfoWalk_PR_PolSpill,        DESC_CATEGORY_PROPERTIES, "Polar PageRank probability spilling onto nonpolar atoms") \
    X(InfoWalk_PR_Top1Pol,         DESC_CATEGORY_PROPERTIES, "Peak single-atom concentration of Polar PageRank") \
    X(InfoWalk_NB_Ret6,            DESC_CATEGORY_STERIC,     "Non-backtracking Hashimoto 6-step closed return density") \
    X(InfoWalk_NB_EvenOddRatio,    DESC_CATEGORY_STERIC,     "Even-to-odd non-backtracking cycle return ratio") \
    X(InfoWalk_PR_CosEwgEdg,       DESC_CATEGORY_ELECTRONIC, "NEON PageRank push-pull cosine overlap EWG vs EDG") \
    X(InfoWalk_PR_EwgSpill,        DESC_CATEGORY_ELECTRONIC, "EWG PageRank probability spilling onto neutral/EDG atoms") \
    X(InfoWalk_PR_EdgSpill,        DESC_CATEGORY_ELECTRONIC, "EDG PageRank probability spilling onto neutral/EWG atoms") \
    X(InfoWalk_PR_Top1Ewg,         DESC_CATEGORY_ELECTRONIC, "Peak single-atom concentration of EWG PageRank") \
    X(InfoWalk_PR_Top1Edg,         DESC_CATEGORY_ELECTRONIC, "Peak single-atom concentration of EDG PageRank") \
    X(InfoWalk_PR_CosHalPol,       DESC_CATEGORY_PROPERTIES, "NEON PageRank cosine overlap Halogen/S/P vs Polar") \
    X(InfoWalk_PR_CosSp3Arom,      DESC_CATEGORY_STERIC,     "NEON PageRank cosine overlap Ring-sp3 vs Aromatic") \
    X(InfoWalk_PR_ScaleShiftPol,   DESC_CATEGORY_PROPERTIES, "L1 shift of Polar PageRank from alpha=0.45 to alpha=0.85") \
    X(InfoWalk_PR_ScaleShiftLipo,  DESC_CATEGORY_PROPERTIES, "L1 shift of Lipo PageRank from alpha=0.45 to alpha=0.85") \
    X(InfoWalk_NB_RetAsym,         DESC_CATEGORY_STERIC,     "Gini asymmetry of per-edge 6-step non-backtracking returns") \
    /* 6. TopoShape_ (20) */ \
    X(TopoShape_FrondLenMean,      DESC_CATEGORY_STERIC,     "Mean atom size of acyclic substituent fronds off 2-core") \
    X(TopoShape_FrondLenStd,       DESC_CATEGORY_STERIC,     "Std of acyclic substituent frond sizes off 2-core") \
    X(TopoShape_FrondLipoMean,     DESC_CATEGORY_PROPERTIES, "Mean Crippen LogP of acyclic R-group frond atoms") \
    X(TopoShape_CoreFrond_PolDiff, DESC_CATEGORY_PROPERTIES, "2-core scaffold minus R-group frond mean TPSA contrast") \
    X(TopoShape_CoreFrond_VolRatio,DESC_CATEGORY_STERIC,     "vdW volume ratio of 2-core scaffold to acyclic fronds") \
    X(TopoShape_CoreMassFrac,      DESC_CATEGORY_STERIC,     "Fraction of molecular mass within inner 50% of radius") \
    X(TopoShape_RimPolarRatio,     DESC_CATEGORY_PROPERTIES, "Fraction of TPSA located on outer 35% radial rim") \
    X(TopoShape_RimLipoRatio,      DESC_CATEGORY_PROPERTIES, "Fraction of positive LogP located on outer 35% radial rim") \
    X(TopoShape_RimChargeAsym,     DESC_CATEGORY_ELECTRONIC, "Outer-rim minus inner-core charge magnitude asymmetry") \
    X(TopoShape_BranchDepthStd,    DESC_CATEGORY_STERIC,     "Std of leaf distances from topological center(s)") \
    X(TopoShape_CoreAromRatio,     DESC_CATEGORY_STERIC,     "Fraction of aromatic atoms within inner 50% radial core") \
    X(TopoShape_RimHBD_Ratio,      DESC_CATEGORY_PROPERTIES, "Fraction of H-bond donors located on outer 35% radial rim") \
    X(TopoShape_RimHBA_Ratio,      DESC_CATEGORY_PROPERTIES, "Fraction of H-bond acceptors on outer 35% radial rim") \
    X(TopoShape_RadialLipoSlope,   DESC_CATEGORY_PROPERTIES, "Linear slope of atomic LogP from topological center to rim") \
    X(TopoShape_RadialPolSlope,    DESC_CATEGORY_PROPERTIES, "Linear slope of atomic TPSA from topological center to rim") \
    X(TopoShape_RadialVolSlope,    DESC_CATEGORY_STERIC,     "Linear slope of atomic vdW volume from center to rim") \
    X(TopoShape_EccSkewness,       DESC_CATEGORY_STERIC,     "Skewness of atomic graph eccentricity distribution") \
    X(TopoShape_CenterFrac,        DESC_CATEGORY_STERIC,     "Fraction of heavy atoms on the topological center") \
    X(TopoShape_FrondPolarityStd,  DESC_CATEGORY_PROPERTIES, "Std of mean Ertl TPSA across distinct R-group fronds") \
    X(TopoShape_FrondLipoSpan,     DESC_CATEGORY_PROPERTIES, "Max minus min mean LogP across distinct R-group fronds")

#define DEFINE_QFR_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QFR_##key, value); \
}
QSAR_FRONTIER_LIST(DEFINE_QFR_FN)

void descriptors_register_qsar_frontier(void) {
#define DEFINE_QFR_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_FRONTIER_LIST(DEFINE_QFR_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_FRONTIER_DESCRIPTORS,
                   "Missing QSAR frontier descriptor definition");
    for (int i = 0; i < NUM_QSAR_FRONTIER_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
