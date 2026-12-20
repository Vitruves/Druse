/* Original Frontier-2 Multi-Domain Low-Collinearity ARM NEON Descriptors (107).
 *
 * Six genuinely orthogonal mathematical, dynamical, solvation, and conformational
 * worlds screened for low collinearity (max |r_old| < 0.85 against all existing
 * descriptors, max |r_self| < 0.90) and strong multi-domain QSAR signal, vectorized
 * with ARM NEON (float64x2_t FMA) with exact scalar fallback and strict atom-order,
 * Kekule, and explicit-H invariance:
 *
 *  1. HodgeFlow_ (19): Discrete Helmholtz-Hodge decomposition of weighted molecular
 *     bond flows into conservative gradient vs cyclic curl energy (NEON CG) + signed
 *     phase-boundary cuts & signed-Laplacian frustration energies.
 *  2. WaterShell_ (21): First-hydration-shell steric frustration, hydrophobic clathrate
 *     disruption, contiguous hydrophobic/polar patch topology & inter-patch variance,
 *     open 1-water bridges (d=3,4), and core-vs-rim dewetting.
 *  3. RotFlex_ (19): 0-1 BFS rotatable-bond distance matrix & rigid-body partition,
 *     pre-organized rigid pharmacophore lock fractions (rdist==0), rotor radial
 *     centrality, mass-balanced hinge load, and polar rotor microenvironment.
 *  4. MotifGeo_ (17): Intra-ring ortho/meta/para substituent geometry & substituent
 *     property contrasts, ring-N lone-pair exposure, inter-ring linker chemistry,
 *     branching hub properties, hinge H-bond triads, and aryl-vs-alkyl halogens.
 *  5. SpecMoment_ (17): Scale-invariant normalized-Laplacian Rayleigh smoothness
 *     quotients, spectral frequency centroids ||L^2 x||/||L x||, and covalent bond-
 *     gradient cosines x^T L_sym y across physicochemical fields (ARM NEON).
 *  6. GraphDyn_ (15): Edge-level property assortativity (LogP, TPSA, EWG, ring,
 *     weighted degree), distance histogram peak/Gini/skewness, leaf-parent chemistry,
 *     and exact Tarjan articulation cut-vertex topology & physicochemical contrast.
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

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_FRONTIER2_DISABLE_NEON)
#include <arm_neon.h>
#define QF2_HAVE_NEON 1
#else
#define QF2_HAVE_NEON 0
#endif

#define QF2_STACK_ATOMS 128

enum {
    /* 1. HodgeFlow_ (19) */
    QF2_Hodge_CurlEnergy_BOQ = 0, QF2_Hodge_CurlFrac_BOLipo,
    QF2_Hodge_CurlFrac_VolEN, QF2_Hodge_CurlFrac_TPSAEwg, QF2_Hodge_CurlFrac_MassPol,
    QF2_Hodge_PhiSpan_BOQ, QF2_Hodge_PhiSkew_BOQ, QF2_Hodge_PhiSkew_BOLipo,
    QF2_Hodge_PhiGradRatio_Lipo, QF2_Hodge_CurlGini_BOQ,
    QF2_Hodge_DivSkew_EN, QF2_Hodge_DivSinkRatio_Q,
    QF2_Hodge_SignCut_Lipo, QF2_Hodge_SignCut_Charge, QF2_Hodge_SignCut_EWG,
    QF2_Hodge_SignFrust_Lipo, QF2_Hodge_SignFrust_Q,
    QF2_Hodge_PhaseBoundaryDeg, QF2_Hodge_SignBoundaryPol,

    /* 2. WaterShell_ (21) */
    QF2_WaterShell_PolFrustMean, QF2_WaterShell_PolFrustMax, QF2_WaterShell_PolFrustStd,
    QF2_WaterShell_LipoDisruptFrac, QF2_WaterShell_LipoDisrupt2Hop,
    QF2_WaterShell_HydroPatchDens, QF2_WaterShell_HydroMaxPatchFrac, QF2_WaterShell_HydroPatchEnt,
    QF2_WaterShell_HydroPatchLipoStd,
    QF2_WaterShell_PolarClusterMaxFrac, QF2_WaterShell_PolarClusterEnt, QF2_WaterShell_PolarClusterPolStd,
    QF2_WaterShell_WaterBridge3_Dens, QF2_WaterShell_WaterBridge4_Dens,
    QF2_WaterShell_WaterBridge_Shield, QF2_WaterShell_HBA_WaterAccess, QF2_WaterShell_AccessAsym,
    QF2_WaterShell_AmphiphileQuad, QF2_WaterShell_DewetRiskIdx,
    QF2_WaterShell_CoreDewetFrac, QF2_WaterShell_RimPolFrustDiff,

    /* 3. RotFlex_ (19) */
    QF2_RotFlex_RigidCorePolFrac, QF2_RotFlex_RigidCoreLipoFrac,
    QF2_RotFlex_RigidBodyPolStd, QF2_RotFlex_RigidBodyVolRatio, QF2_RotFlex_RigidBodyMassCV,
    QF2_RotFlex_RotorRadMean, QF2_RotFlex_RotorRadStd, QF2_RotFlex_CentralRotorFrac,
    QF2_RotFlex_LockedHBD_HBA_Frac, QF2_RotFlex_LockedArom_Pol_Frac,
    QF2_RotFlex_LockedHBD_Arom_Frac, QF2_RotFlex_LockedBase_HBA_Frac,
    QF2_RotFlex_MeanRot_HBD_HBA,
    QF2_RotFlex_RotPerDist_Pol, QF2_RotFlex_RotPerDist_Lipo, QF2_RotFlex_RotPerDist_Arom,
    QF2_RotFlex_FloppyPolFrac, QF2_RotFlex_RotorAsymLoad, QF2_RotFlex_RotorPolEnv,

    /* 4. MotifGeo_ (17) */
    QF2_MotifGeo_AromHeteroPosAsym, QF2_MotifGeo_RingN_LonePairExp,
    QF2_MotifGeo_RingSubstOrthoFrac, QF2_MotifGeo_RingSubstMetaFrac, QF2_MotifGeo_RingSubstParaFrac,
    QF2_MotifGeo_RingSubstLipoDiff, QF2_MotifGeo_RingSubstPolDiff,
    QF2_MotifGeo_LinkerSp2Frac, QF2_MotifGeo_LinkerLipoMean,
    QF2_MotifGeo_TerminalCapVol,
    QF2_MotifGeo_BranchPtPol, QF2_MotifGeo_BranchPtLipo, QF2_MotifGeo_BranchPtSp3Frac,
    QF2_MotifGeo_HBondTriad_Dens, QF2_MotifGeo_AmidePlanarFrac, QF2_MotifGeo_HalAromVsAliph,

    /* 5. SpecMoment_ (17) */
    QF2_SpecMom_Rayleigh_EWG, QF2_SpecMom_Rayleigh_Vol, QF2_SpecMom_Rayleigh_Rad,
    QF2_SpecMom_Freq_Lipo, QF2_SpecMom_Freq_EWG, QF2_SpecMom_Freq_Vol, QF2_SpecMom_Freq_Rad,
    QF2_SpecMom_GradCos_LipoTPSA, QF2_SpecMom_GradCos_QVol, QF2_SpecMom_GradCos_LipoQ,
    QF2_SpecMom_GradCos_EwgVol, QF2_SpecMom_GradCos_LipoRad, QF2_SpecMom_GradCos_PolRad,
    QF2_SpecMom_GradCos_EwgRad, QF2_SpecMom_GradCos_VolRad, QF2_SpecMom_GradCos_LipoEwg,

    /* 6. GraphDyn_ (15) */
    QF2_GraphDyn_ShellPeakFrac, QF2_GraphDyn_DistGini, QF2_GraphDyn_ShellSkew, QF2_GraphDyn_EccCV,
    QF2_GraphDyn_DegAssort_Weighted, QF2_GraphDyn_LipoAssort, QF2_GraphDyn_PolAssort,
    QF2_GraphDyn_EwgAssort, QF2_GraphDyn_RingAssort,
    QF2_GraphDyn_LeafParentDegMean, QF2_GraphDyn_LeafParentPol, QF2_GraphDyn_LeafParentLipo,
    QF2_GraphDyn_ArticFrac, QF2_GraphDyn_ArticPolFrac, QF2_GraphDyn_ArticLipoDiff, QF2_GraphDyn_ArticRadMean,

    NUM_QSAR_FRONTIER2_DESCRIPTORS
};

static inline double qf2_clean(double x) {
    return isfinite(x) ? x : 0.0;
}

static int cmp_dbl_asc(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static double qf2_gini(const double* x, int n) {
    if (n <= 1) return 0.0;
    double stack_s[512];
    double* s = (n <= 512) ? stack_s : malloc((size_t)n * sizeof(double));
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

static double qf2_skewness(const double* x, int n) {
    if (n <= 2) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i];
    double mu = s / (double)n;
    double m2 = 0.0, m3 = 0.0;
    for (int i = 0; i < n; i++) {
        double d = x[i] - mu;
        m2 += d * d;
        m3 += d * d * d;
    }
    m2 /= (double)n; m3 /= (double)n;
    return (m2 > 1e-12) ? (m3 / (m2 * sqrt(m2))) : 0.0;
}

static double qf2_dot(const double* a, const double* b, int n) {
#if QF2_HAVE_NEON
    float64x2_t acc = vdupq_n_f64(0.0);
    int i = 0;
    for (; i + 1 < n; i += 2) {
        acc = vfmaq_f64(acc, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double s = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static void qf2_axpy(double* y, const double* x, double alpha, int n) {
#if QF2_HAVE_NEON
    float64x2_t va = vdupq_n_f64(alpha);
    int i = 0;
    for (; i + 1 < n; i += 2) {
        float64x2_t vy = vld1q_f64(y + i);
        vy = vfmaq_f64(vy, va, vld1q_f64(x + i));
        vst1q_f64(y + i, vy);
    }
    for (; i < n; i++) y[i] += alpha * x[i];
#else
    for (int i = 0; i < n; i++) y[i] += alpha * x[i];
#endif
}

static void qf2_xpay(double* y, const double* x, double beta, int n) {
#if QF2_HAVE_NEON
    float64x2_t vb = vdupq_n_f64(beta);
    int i = 0;
    for (; i + 1 < n; i += 2) {
        float64x2_t vy = vld1q_f64(y + i);
        float64x2_t vx = vld1q_f64(x + i);
        vst1q_f64(y + i, vfmaq_f64(vx, vb, vy));
    }
    for (; i < n; i++) y[i] = x[i] + beta * y[i];
#else
    for (int i = 0; i < n; i++) y[i] = x[i] + beta * y[i];
#endif
}

static void qf2_lap_mv(const fast_graph_t* g, const double* x, double* y) {
    const int n = g->n;
    for (int u = 0; u < n; u++) {
        double s = (double)g->deg[u] * x[u];
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            s -= x[g->adj_to[e]];
        }
        y[u] = s;
    }
}

static void qf2_solve_hodge_cg(const fast_graph_t* g, const double* b, double* phi,
                               double* r, double* p, double* Ap) {
    const int n = g->n;
    memset(phi, 0, (size_t)n * sizeof(double));
    memcpy(r, b, (size_t)n * sizeof(double));
    memcpy(p, b, (size_t)n * sizeof(double));
    double rs_old = qf2_dot(r, r, n);
    if (rs_old < 1e-24) return;
    int max_it = (n < 64) ? (n + 8) : 64;
    for (int it = 0; it < max_it; it++) {
        qf2_lap_mv(g, p, Ap);
        double pAp = qf2_dot(p, Ap, n);
        if (pAp <= 1e-28) break;
        double alpha = rs_old / pAp;
        qf2_axpy(phi, p, alpha, n);
        qf2_axpy(r, Ap, -alpha, n);
        double rs_new = qf2_dot(r, r, n);
        if (rs_new < 1e-26) break;
        qf2_xpay(p, r, rs_new / rs_old, n);
        rs_old = rs_new;
    }
}

static void qf2_lsym4_mv(const fast_graph_t* g, const double* inv_sqrt_deg,
                         const double* src, double* dst) {
    const int n = g->n;
    for (int u = 0; u < n; u++) {
        const double* xu = src + (size_t)u * 4u;
        double* du = dst + (size_t)u * 4u;
        double isu = inv_sqrt_deg[u];
        if (g->deg[u] == 0) {
            du[0] = du[1] = du[2] = du[3] = 0.0;
            continue;
        }
#if QF2_HAVE_NEON
        float64x2_t a0 = vld1q_f64(xu);
        float64x2_t a1 = vld1q_f64(xu + 2);
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            float64x2_t vw = vdupq_n_f64(-(isu * inv_sqrt_deg[v]));
            const double* xv = src + (size_t)v * 4u;
            a0 = vfmaq_f64(a0, vw, vld1q_f64(xv));
            a1 = vfmaq_f64(a1, vw, vld1q_f64(xv + 2));
        }
        vst1q_f64(du, a0);
        vst1q_f64(du + 2, a1);
#else
        double a0 = xu[0], a1 = xu[1], a2 = xu[2], a3 = xu[3];
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            double w = isu * inv_sqrt_deg[v];
            const double* xv = src + (size_t)v * 4u;
            a0 -= w * xv[0]; a1 -= w * xv[1]; a2 -= w * xv[2]; a3 -= w * xv[3];
        }
        du[0] = a0; du[1] = a1; du[2] = a2; du[3] = a3;
#endif
    }
}

static double qf2_edge_assort(const fast_graph_t* g, const double* x) {
    double s1 = 0.0, s2 = 0.0, sp = 0.0;
    int m = 0;
    for (int u = 0; u < g->n; u++) {
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            if (u < v) {
                double a = x[u], b = x[v];
                s1 += a + b;
                s2 += a * a + b * b;
                sp += 2.0 * a * b;
                m += 2;
            }
        }
    }
    if (m < 4) return 0.0;
    double mu = s1 / (double)m;
    double var = s2 / (double)m - mu * mu;
    if (var <= 1e-12) return 0.0;
    return (sp / (double)m - mu * mu) / var;
}

typedef struct {
    const fast_graph_t* g;
    int* disc;
    int* low;
    int* parent;
    uint8_t* is_art;
    int timer;
} tarjan_art_t;

static void tarjan_art_dfs(tarjan_art_t* t, int u) {
    t->disc[u] = t->low[u] = ++t->timer;
    int children = 0;
    for (int e = t->g->adj_off[u]; e < t->g->adj_off[u + 1]; e++) {
        int v = t->g->adj_to[e];
        if (t->disc[v] == 0) {
            children++;
            t->parent[v] = u;
            tarjan_art_dfs(t, v);
            if (t->low[v] < t->low[u]) t->low[u] = t->low[v];
            if ((t->parent[u] == -1 && children > 1) ||
                (t->parent[u] != -1 && t->low[v] >= t->disc[u])) {
                t->is_art[u] = 1;
            }
        } else if (v != t->parent[u] && t->disc[v] < t->low[u]) {
            t->low[u] = t->disc[v];
        }
    }
}

/* ============================================================================
 * Main Compute Engine
 * ============================================================================ */

static int compute_qsar_frontier2_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int i = 0; i < NUM_QSAR_FRONTIER2_DESCRIPTORS; i++) values[i].d = 0.0;
    if (!mol || mol->num_atoms == 0) return NUM_QSAR_FRONTIER2_DESCRIPTORS;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0) return NUM_QSAR_FRONTIER2_DESCRIPTORS;
    if (!fast_graph_ensure_bfs(g)) return NUM_QSAR_FRONTIER2_DESCRIPTORS;

    const int n = g->n;
    const size_t sn = (size_t)n;
    const int m = g->heavy_edges;

    double stack_d[QF2_STACK_ATOMS * 28];
    double* dbuf = (n <= QF2_STACK_ATOMS) ? stack_d : malloc(sn * 28u * sizeof(double));
    uint8_t stack_u8[QF2_STACK_ATOMS * 9];
    uint8_t* u8buf = (n <= QF2_STACK_ATOMS) ? stack_u8 : malloc(sn * 9u * sizeof(uint8_t));
    int stack_i[QF2_STACK_ATOMS * 7];
    int* ibuf = (n <= QF2_STACK_ATOMS) ? stack_i : malloc(sn * 7u * sizeof(int));

    if (!dbuf || !u8buf || !ibuf) {
        if (dbuf != stack_d) free(dbuf);
        if (u8buf != stack_u8) free(u8buf);
        if (ibuf != stack_i) free(ibuf);
        return NUM_QSAR_FRONTIER2_DESCRIPTORS;
    }

    double* q       = dbuf + 0u * sn;
    double* lipo    = dbuf + 1u * sn;
    double* tpsa    = dbuf + 2u * sn;
    double* vol     = dbuf + 3u * sn;
    double* mass    = dbuf + 4u * sn;
    double* en      = dbuf + 5u * sn;
    double* ewg     = dbuf + 6u * sn;
    double* rfrac   = dbuf + 7u * sn;
    double* isd     = dbuf + 8u * sn;
    double* wdeg    = dbuf + 9u * sn;
    double* ring_d  = dbuf + 10u * sn;
    double* cg_b    = dbuf + 11u * sn;
    double* cg_phi  = dbuf + 12u * sn;
    double* cg_r    = dbuf + 13u * sn;
    double* cg_p    = dbuf + 14u * sn;
    double* cg_Ap   = dbuf + 15u * sn;
    double* f4      = dbuf + 16u * sn; /* 4 * n */
    double* Lf4     = dbuf + 20u * sn; /* 4 * n */
    double* L2f4    = dbuf + 24u * sn; /* 4 * n */

    uint8_t* is_hbd  = u8buf + 0u * sn;
    uint8_t* is_hba  = u8buf + 1u * sn;
    uint8_t* is_base = u8buf + 2u * sn;
    uint8_t* is_arom = u8buf + 3u * sn;
    uint8_t* is_sp2  = u8buf + 4u * sn;
    uint8_t* is_ring = u8buf + 5u * sn;
    uint8_t* is_art  = u8buf + 6u * sn;
    uint8_t* is_link = u8buf + 7u * sn;
    uint8_t* tmp_u8  = u8buf + 8u * sn;

    int* bfs_q   = ibuf + 0u * sn;
    int* vis     = ibuf + 1u * sn;
    int* ecc     = ibuf + 2u * sn;
    int* comp_id = ibuf + 3u * sn;
    int* disc    = ibuf + 4u * sn;
    int* low     = ibuf + 5u * sn;
    int* parent  = ibuf + 6u * sn;

    const double* charges = gasteiger_charges(mol);

    /* Pass 1: Atomic chemical & electronic properties */
    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);
        int deg = g->deg[i];
        int nh = attached_h(mol, a);

        q[i]    = (charges && isfinite(charges[ai])) ? charges[ai] : 0.0;
        lipo[i] = wc_contributions[wc_atom_type(mol, a)].logp;
        tpsa[i] = ertl_tpsa(mol, a);
        vol[i]  = (ep->vdw > 1.0) ? ep->vdw : 18.0;
        double am = element_atomic_mass(a->element);
        mass[i] = (am > 1.0) ? (am + 1.008 * (double)nh) : 12.011;
        en[i]   = (ep->en > 0.1) ? ep->en : 2.55;
        isd[i]  = (deg > 0) ? (1.0 / sqrt((double)deg)) : 0.0;

        double max_bo = 1.0, wd = 0.0;
        int rb = 0, n_f = 0, n_o = 0;
        bool has_dbl_o = false, has_trp_n = false, bonded_to_co = false, has_arom_nbr = false;
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int j = g->adj_to[e];
            double bo = g->adj_bo[e];
            wd += bo;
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
                    if (w != i && mol->atoms[g->h2a[w]].element == ELEM_O && g->adj_bo[e2] >= 1.8) bonded_to_co = true;
                }
            }
        }
        wdeg[i]    = wd;
        is_ring[i] = (rb > 0) ? 1 : 0;
        ring_d[i]  = is_ring[i] ? 1.0 : 0.0;
        is_arom[i] = a->aromatic ? 1 : 0;
        is_sp2[i]  = (a->aromatic || max_bo >= 1.8) ? 1 : 0;
        is_hbd[i]  = ((a->element == ELEM_O || a->element == ELEM_N || a->element == ELEM_S) && nh > 0) ? 1 : 0;
        is_hba[i]  = ((a->element == ELEM_O || a->element == ELEM_N) && a->charge <= 0 &&
                      !(a->element == ELEM_N && a->aromatic && nh > 0) &&
                      !(a->element == ELEM_N && bonded_to_co)) ? 1 : 0;
        is_base[i] = (a->element == ELEM_N &&
                      (a->charge > 0 || (!bonded_to_co && !a->aromatic && max_bo < 1.8 && !has_arom_nbr))) ? 1 : 0;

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
    }

    int min_ecc = 1000000, max_ecc = 0;
    for (int i = 0; i < n; i++) {
        const int16_t* dr = g->dist + (size_t)i * sn;
        int ei = 0;
        for (int j = 0; j < n; j++) if (dr[j] > ei) ei = dr[j];
        ecc[i] = ei;
        if (ei < min_ecc) min_ecc = ei;
        if (ei > max_ecc) max_ecc = ei;
    }
    double rad = (min_ecc > 0) ? (double)min_ecc : 1.0;
    for (int i = 0; i < n; i++) {
        int dc = 1000000;
        const int16_t* dr = g->dist + (size_t)i * sn;
        for (int c = 0; c < n; c++) if (ecc[c] == min_ecc && dr[c] >= 0 && dr[c] < dc) dc = dr[c];
        if (dc > 100000) dc = 0;
        rfrac[i] = (double)dc / rad;
    }

    const int m2 = 2 * m;
    uint8_t stack_rot[512];
    uint8_t* rot_e = (m2 <= 512) ? stack_rot : calloc((size_t)(m2 > 0 ? m2 : 1), 1);
    if (rot_e) {
        memset(rot_e, 0, (size_t)(m2 > 0 ? m2 : 1));
        for (int u = 0; u < n; u++) {
            int au = g->h2a[u];
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (g->adj_bo[e] < 1.3 && g->deg[u] > 1 && g->deg[v] > 1) {
                    int bidx = atom_get_bond_to(&mol->atoms[au], g->h2a[v]);
                    if (bidx >= 0 && !mol->bonds[bidx].in_ring) {
                        const atom_t* a1 = &mol->atoms[au];
                        const atom_t* a2 = &mol->atoms[g->h2a[v]];
                        bool amide = false;
                        if ((a1->element == ELEM_C && a2->element == ELEM_N) ||
                            (a1->element == ELEM_N && a2->element == ELEM_C)) {
                            int c_idx = (a1->element == ELEM_C) ? u : v;
                            for (int ec = g->adj_off[c_idx]; ec < g->adj_off[c_idx + 1]; ec++) {
                                if (mol->atoms[g->h2a[g->adj_to[ec]]].element == ELEM_O && g->adj_bo[ec] >= 1.8) {
                                    amide = true; break;
                                }
                            }
                        }
                        if (!amide) rot_e[e] = 1;
                    }
                }
            }
        }
    }

    /* =========================================================================
     * 1. HodgeFlow_: Discrete Helmholtz-Hodge Decomposition & Signed Cuts (20)
     * ========================================================================= */
    if (m > 0) {
        double* edge_curl = (m <= 512) ? NULL : malloc((size_t)m * sizeof(double));
        double stack_ec[512];
        double* ec_buf = edge_curl ? edge_curl : stack_ec;

        /* Flow 0: bo * (q_v - q_u) */
        memset(cg_b, 0, sn * sizeof(double));
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = g->adj_bo[e] * (q[v] - q[u]);
                    cg_b[u] -= f; cg_b[v] += f;
                }
            }
        }
        qf2_solve_hodge_cg(g, cg_b, cg_phi, cg_r, cg_p, cg_Ap);
        double e_curl_boq = 0.0;
        int e_idx = 0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = g->adj_bo[e] * (q[v] - q[u]);
                    double fc = fabs(f - (cg_phi[v] - cg_phi[u]));
                    if (fc < 1e-9) fc = 0.0;
                    e_curl_boq += fc * fc;
                    if (e_idx < m) ec_buf[e_idx++] = fc;
                }
            }
        }
        double pmin = cg_phi[0], pmax = cg_phi[0];
        for (int i = 1; i < n; i++) { if (cg_phi[i] < pmin) pmin = cg_phi[i]; if (cg_phi[i] > pmax) pmax = cg_phi[i]; }
        values[QF2_Hodge_CurlEnergy_BOQ].d = qf2_clean(sqrt(e_curl_boq / (double)m));
        values[QF2_Hodge_PhiSpan_BOQ].d    = qf2_clean(pmax - pmin);
        values[QF2_Hodge_PhiSkew_BOQ].d    = qf2_clean(qf2_skewness(cg_phi, n));
        values[QF2_Hodge_CurlGini_BOQ].d   = (e_curl_boq > 1e-12) ? qf2_clean(qf2_gini(ec_buf, e_idx)) : 0.0;

        /* Flow 1: bo * (lipo_v - lipo_u) */
        memset(cg_b, 0, sn * sizeof(double));
        double e_tot_bl = 0.0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = g->adj_bo[e] * (lipo[v] - lipo[u]);
                    cg_b[u] -= f; cg_b[v] += f;
                    e_tot_bl += f * f;
                }
            }
        }
        qf2_solve_hodge_cg(g, cg_b, cg_phi, cg_r, cg_p, cg_Ap);
        double e_curl_bl = 0.0, ring_g = 0.0, acyc_g = 0.0;
        int n_rg = 0, n_ag = 0;
        for (int u = 0; u < n; u++) {
            int au = g->h2a[u];
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = g->adj_bo[e] * (lipo[v] - lipo[u]);
                    double fg = cg_phi[v] - cg_phi[u];
                    double fc = f - fg;
                    e_curl_bl += fc * fc;
                    int bidx = atom_get_bond_to(&mol->atoms[au], g->h2a[v]);
                    if (bidx >= 0 && mol->bonds[bidx].in_ring) { ring_g += fabs(fg); n_rg++; }
                    else { acyc_g += fabs(fg); n_ag++; }
                }
            }
        }
        values[QF2_Hodge_CurlFrac_BOLipo].d   = (e_tot_bl > 1e-12) ? qf2_clean(e_curl_bl / e_tot_bl) : 0.0;
        values[QF2_Hodge_PhiSkew_BOLipo].d    = qf2_clean(qf2_skewness(cg_phi, n));
        double rg_m = (n_rg > 0) ? (ring_g / n_rg) : 0.0;
        double ag_m = (n_ag > 0) ? (acyc_g / n_ag) : 0.0;
        values[QF2_Hodge_PhiGradRatio_Lipo].d = qf2_clean((rg_m + 0.05) / (ag_m + 0.05));

        /* Flow 2: vol_avg * (EN_v - EN_u) */
        memset(cg_b, 0, sn * sizeof(double));
        double e_tot_ve = 0.0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = 0.5 * (vol[u] + vol[v]) * (en[v] - en[u]);
                    cg_b[u] -= f; cg_b[v] += f;
                    e_tot_ve += f * f;
                }
            }
        }
        values[QF2_Hodge_DivSkew_EN].d = qf2_clean(qf2_skewness(cg_b, n));
        qf2_solve_hodge_cg(g, cg_b, cg_phi, cg_r, cg_p, cg_Ap);
        double e_curl_ve = 0.0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = 0.5 * (vol[u] + vol[v]) * (en[v] - en[u]);
                    double fc = f - (cg_phi[v] - cg_phi[u]);
                    e_curl_ve += fc * fc;
                }
            }
        }
        values[QF2_Hodge_CurlFrac_VolEN].d = (e_tot_ve > 1e-12) ? qf2_clean(e_curl_ve / e_tot_ve) : 0.0;

        /* Flow 3: (tpsa_u + tpsa_v + 1) * (ewg_v - ewg_u) */
        memset(cg_b, 0, sn * sizeof(double));
        double e_tot_te = 0.0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = (tpsa[u] + tpsa[v] + 1.0) * (ewg[v] - ewg[u]);
                    cg_b[u] -= f; cg_b[v] += f;
                    e_tot_te += f * f;
                }
            }
        }
        qf2_solve_hodge_cg(g, cg_b, cg_phi, cg_r, cg_p, cg_Ap);
        double e_curl_te = 0.0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = (tpsa[u] + tpsa[v] + 1.0) * (ewg[v] - ewg[u]);
                    double fc = f - (cg_phi[v] - cg_phi[u]);
                    e_curl_te += fc * fc;
                }
            }
        }
        values[QF2_Hodge_CurlFrac_TPSAEwg].d = (e_tot_te > 1e-12) ? qf2_clean(e_curl_te / e_tot_te) : 0.0;

        /* Flow 4: 0.5*(mass_u + mass_v) * (tpsa_v - tpsa_u) */
        memset(cg_b, 0, sn * sizeof(double));
        double e_tot_mp = 0.0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = 0.5 * (mass[u] + mass[v]) * (tpsa[v] - tpsa[u]);
                    cg_b[u] -= f; cg_b[v] += f;
                    e_tot_mp += f * f;
                }
            }
        }
        qf2_solve_hodge_cg(g, cg_b, cg_phi, cg_r, cg_p, cg_Ap);
        double e_curl_mp = 0.0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v) {
                    double f = 0.5 * (mass[u] + mass[v]) * (tpsa[v] - tpsa[u]);
                    double fc = f - (cg_phi[v] - cg_phi[u]);
                    e_curl_mp += fc * fc;
                }
            }
        }
        values[QF2_Hodge_CurlFrac_MassPol].d = (e_tot_mp > 1e-12) ? qf2_clean(e_curl_mp / e_tot_mp) : 0.0;

        /* Signed phase-boundary cuts & frustration */
        int pos_div = 0, nz_div = 0, cut_lipo = 0, cut_q = 0, cut_ewg = 0;
        double frust_lipo = 0.0, norm_lipo = 0.0, frust_q = 0.0, norm_q = 0.0;
        memset(tmp_u8, 0, sn);
        for (int u = 0; u < n; u++) {
            double dq = 0.0;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                dq += g->adj_bo[e] * (q[v] - q[u]);
                if (u < v) {
                    double sl = (lipo[u] * lipo[v] < 0.0) ? -1.0 : 1.0;
                    double sq = (q[u] * q[v] < 0.0) ? -1.0 : 1.0;
                    if (sl < 0.0) { cut_lipo++; tmp_u8[u] = 1; tmp_u8[v] = 1; }
                    if (sq < 0.0) cut_q++;
                    if (ewg[u] * ewg[v] < 0.0) cut_ewg++;
                    double dl = lipo[u] - sl * lipo[v];
                    double dqv = q[u] - sq * q[v];
                    frust_lipo += dl * dl;
                    frust_q    += dqv * dqv;
                }
            }
            norm_lipo += (double)g->deg[u] * lipo[u] * lipo[u];
            norm_q    += (double)g->deg[u] * q[u] * q[u];
            if (fabs(dq) > 1e-6) { nz_div++; if (dq > 0.0) pos_div++; }
        }
        double bnd_deg = 0.0, int_deg = 0.0, bnd_pol = 0.0, int_pol = 0.0;
        int n_bnd = 0, n_int = 0;
        for (int i = 0; i < n; i++) {
            if (tmp_u8[i]) { bnd_deg += (double)g->deg[i]; bnd_pol += tpsa[i]; n_bnd++; }
            else           { int_deg += (double)g->deg[i]; int_pol += tpsa[i]; n_int++; }
        }
        values[QF2_Hodge_DivSinkRatio_Q].d   = (nz_div > 0) ? qf2_clean((double)pos_div / (double)nz_div) : 0.5;
        values[QF2_Hodge_SignCut_Lipo].d     = qf2_clean((double)cut_lipo / (double)m);
        values[QF2_Hodge_SignCut_Charge].d   = qf2_clean((double)cut_q / (double)m);
        values[QF2_Hodge_SignCut_EWG].d      = qf2_clean((double)cut_ewg / (double)m);
        values[QF2_Hodge_SignFrust_Lipo].d   = (norm_lipo > 1e-9) ? qf2_clean(frust_lipo / (2.0 * norm_lipo)) : 0.0;
        values[QF2_Hodge_SignFrust_Q].d      = (norm_q > 1e-9) ? qf2_clean(frust_q / (2.0 * norm_q)) : 0.0;
        values[QF2_Hodge_PhaseBoundaryDeg].d = (n_bnd > 0 && n_int > 0) ? qf2_clean((bnd_deg / n_bnd) - (int_deg / n_int)) : 0.0;
        values[QF2_Hodge_SignBoundaryPol].d  = (n_bnd > 0 && n_int > 0) ? qf2_clean((bnd_pol / n_bnd) - (int_pol / n_int)) : 0.0;

        if (edge_curl) free(edge_curl);
    }

    /* =========================================================================
     * 2. WaterShell_: Hydration Frustration, Patches & Dewetting (21)
     * ========================================================================= */
    {
        double pfrust_s = 0.0, pfrust_s2 = 0.0, pfrust_max = 0.0;
        double rim_pf = 0.0, core_pf = 0.0;
        int n_pol = 0, n_rim_p = 0, n_core_p = 0;
        int n_lipo = 0, lipo_dis1 = 0, dewet_cnt = 0, core_lipo = 0, core_dewet = 0;
        double lipo_dis2_s = 0.0, hbd_acc = 0.0, hba_acc = 0.0;
        int n_hbd = 0, n_hba = 0;

        for (int i = 0; i < n; i++) {
            const int16_t* dr = g->dist + (size_t)i * sn;
            if (tpsa[i] > 1.0) {
                n_pol++;
                double crowd = 0.0;
                for (int j = 0; j < n; j++) {
                    int d = dr[j];
                    if ((d == 1 || d == 2) && lipo[j] > 0.0) crowd += (lipo[j] + 0.02 * vol[j]) / (double)d;
                }
                pfrust_s += crowd; pfrust_s2 += crowd * crowd;
                if (crowd > pfrust_max) pfrust_max = crowd;
                if (rfrac[i] >= 0.65) { rim_pf += crowd; n_rim_p++; }
                else if (rfrac[i] <= 0.50) { core_pf += crowd; n_core_p++; }
            }
            if (lipo[i] > 0.0 && tpsa[i] <= 1.0) {
                n_lipo++;
                bool adj_pol = false, near_pol = false;
                double p2 = 0.0;
                for (int j = 0; j < n; j++) {
                    int d = dr[j];
                    if (d == 1 && tpsa[j] > 5.0) adj_pol = true;
                    if ((d == 1 || d == 2) && tpsa[j] > 5.0) { near_pol = true; p2 += tpsa[j] / (double)d; }
                }
                if (adj_pol) lipo_dis1++;
                if (!near_pol) dewet_cnt++;
                if (rfrac[i] <= 0.50) { core_lipo++; if (!near_pol) core_dewet++; }
                lipo_dis2_s += p2;
            }
            if (is_hbd[i] || is_hba[i]) {
                double cr = 0.0;
                for (int j = 0; j < n; j++) {
                    int d = dr[j];
                    if (d == 1) cr += vol[j] * 0.04;
                    else if (d == 2) cr += vol[j] * 0.02;
                }
                double acc = 1.0 / (1.0 + cr);
                if (is_hbd[i]) { hbd_acc += acc; n_hbd++; }
                if (is_hba[i]) { hba_acc += acc; n_hba++; }
            }
        }
        double pf_mu = (n_pol > 0) ? (pfrust_s / (double)n_pol) : 0.0;
        double pf_var = (n_pol > 0) ? (pfrust_s2 / (double)n_pol - pf_mu * pf_mu) : 0.0;

        /* Connected hydrophobic patches */
        memset(vis, 0, sn * sizeof(int));
        int hpatch_cnt = 0, hpatch_max = 0;
        double hpatch_ent = 0.0, hp_ls = 0.0, hp_ls2 = 0.0;
        for (int i = 0; i < n; i++) {
            if (vis[i] || !(lipo[i] > 0.0 && tpsa[i] <= 1.0)) continue;
            int h = 0, t = 0;
            vis[i] = 1; bfs_q[t++] = i;
            double cl = 0.0;
            while (h < t) {
                int u = bfs_q[h++];
                cl += lipo[u];
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    if (!vis[v] && lipo[v] > 0.0 && tpsa[v] <= 1.0) { vis[v] = 1; bfs_q[t++] = v; }
                }
            }
            hpatch_cnt++;
            if (t > hpatch_max) hpatch_max = t;
            double ml = cl / (double)t;
            hp_ls += ml; hp_ls2 += ml * ml;
            if (n_lipo > 0) {
                double p = (double)t / (double)n_lipo;
                if (p > 1e-12) hpatch_ent -= p * log(p);
            }
        }
        double hp_lvar = (hpatch_cnt > 1) ? (hp_ls2 / hpatch_cnt - (hp_ls / hpatch_cnt) * (hp_ls / hpatch_cnt)) : 0.0;

        /* Polar clusters (d <= 2) */
        memset(vis, 0, sn * sizeof(int));
        int pclust_cnt = 0, pclust_max = 0;
        double pclust_ent = 0.0, pc_ps = 0.0, pc_ps2 = 0.0;
        for (int i = 0; i < n; i++) {
            if (vis[i] || tpsa[i] <= 1.0) continue;
            int h = 0, t = 0;
            vis[i] = 1; bfs_q[t++] = i;
            double cp = 0.0;
            while (h < t) {
                int u = bfs_q[h++];
                cp += tpsa[u];
                const int16_t* dr = g->dist + (size_t)u * sn;
                for (int v = 0; v < n; v++) {
                    if (!vis[v] && tpsa[v] > 1.0 && dr[v] >= 1 && dr[v] <= 2) { vis[v] = 1; bfs_q[t++] = v; }
                }
            }
            pclust_cnt++;
            if (t > pclust_max) pclust_max = t;
            double mp = cp / (double)t;
            pc_ps += mp; pc_ps2 += mp * mp;
            if (n_pol > 0) {
                double p = (double)t / (double)n_pol;
                if (p > 1e-12) pclust_ent -= p * log(p);
            }
        }
        double pc_pvar = (pclust_cnt > 1) ? (pc_ps2 / pclust_cnt - (pc_ps / pclust_cnt) * (pc_ps / pclust_cnt)) : 0.0;

        int wb3 = 0, wb4 = 0, wb_tot = 0;
        double wb_sh_s = 0.0;
        for (int i = 0; i < n; i++) {
            if (!is_hbd[i] && !is_hba[i]) continue;
            const int16_t* dr = g->dist + (size_t)i * sn;
            for (int j = i + 1; j < n; j++) {
                if (!is_hbd[j] && !is_hba[j]) continue;
                int d = dr[j];
                if (d == 3 || d == 4) {
                    if (d == 3) wb3++; else wb4++;
                    double sh = 0.0; int sc = 0;
                    const int16_t* drj = g->dist + (size_t)j * sn;
                    for (int w = 0; w < n; w++) {
                        if (w != i && w != j && dr[w] > 0 && drj[w] > 0 && dr[w] + drj[w] == d) { sh += (double)g->deg[w]; sc++; }
                    }
                    wb_sh_s += (sc > 0) ? (sh / (double)sc) : 2.0;
                    wb_tot++;
                }
            }
        }

        double mu_l = 0.0, mu_p = 0.0;
        for (int i = 0; i < n; i++) { mu_l += lipo[i]; mu_p += tpsa[i]; }
        mu_l /= (double)n; mu_p /= (double)n;
        double aq_num = 0.0, aq_den = 0.0;
        for (int i = 0; i < n; i++) {
            const int16_t* dr = g->dist + (size_t)i * sn;
            double dl = lipo[i] - mu_l;
            for (int j = 0; j < n; j++) {
                if (dr[j] > 0) {
                    double dp = tpsa[j] - mu_p;
                    aq_num += dl * dp * (double)dr[j];
                    aq_den += fabs(dl * dp) + 1e-6;
                }
            }
        }

        double hbd_a = (n_hbd > 0) ? (hbd_acc / (double)n_hbd) : 0.0;
        double hba_a = (n_hba > 0) ? (hba_acc / (double)n_hba) : 0.0;
        values[QF2_WaterShell_PolFrustMean].d        = qf2_clean(pf_mu);
        values[QF2_WaterShell_PolFrustMax].d         = qf2_clean(pfrust_max);
        values[QF2_WaterShell_PolFrustStd].d         = qf2_clean(pf_var > 0.0 ? sqrt(pf_var) : 0.0);
        values[QF2_WaterShell_LipoDisruptFrac].d     = (n_lipo > 0) ? qf2_clean((double)lipo_dis1 / (double)n_lipo) : 0.0;
        values[QF2_WaterShell_LipoDisrupt2Hop].d     = (n_lipo > 0) ? qf2_clean(lipo_dis2_s / (double)n_lipo) : 0.0;
        values[QF2_WaterShell_HydroPatchDens].d      = qf2_clean((double)hpatch_cnt / (double)n);
        values[QF2_WaterShell_HydroMaxPatchFrac].d   = (n_lipo > 0) ? qf2_clean((double)hpatch_max / (double)n_lipo) : 0.0;
        values[QF2_WaterShell_HydroPatchEnt].d       = qf2_clean(hpatch_ent);
        values[QF2_WaterShell_HydroPatchLipoStd].d   = qf2_clean(hp_lvar > 0.0 ? sqrt(hp_lvar) : 0.0);
        values[QF2_WaterShell_PolarClusterMaxFrac].d = (n_pol > 0) ? qf2_clean((double)pclust_max / (double)n_pol) : 0.0;
        values[QF2_WaterShell_PolarClusterEnt].d     = qf2_clean(pclust_ent);
        values[QF2_WaterShell_PolarClusterPolStd].d  = qf2_clean(pc_pvar > 0.0 ? sqrt(pc_pvar) : 0.0);
        values[QF2_WaterShell_WaterBridge3_Dens].d   = qf2_clean((double)wb3 / (double)n);
        values[QF2_WaterShell_WaterBridge4_Dens].d   = qf2_clean((double)wb4 / (double)n);
        values[QF2_WaterShell_WaterBridge_Shield].d  = (wb_tot > 0) ? qf2_clean(wb_sh_s / (double)wb_tot) : 0.0;
        values[QF2_WaterShell_HBA_WaterAccess].d     = qf2_clean(hba_a);
        values[QF2_WaterShell_AccessAsym].d          = qf2_clean(hba_a - hbd_a);
        values[QF2_WaterShell_AmphiphileQuad].d      = (aq_den > 1e-6) ? qf2_clean(aq_num / (aq_den * (double)(max_ecc > 0 ? max_ecc : 1))) : 0.0;
        values[QF2_WaterShell_DewetRiskIdx].d        = (n_lipo > 0) ? qf2_clean((double)dewet_cnt / (double)n_lipo) : 0.0;
        values[QF2_WaterShell_CoreDewetFrac].d       = (core_lipo > 0) ? qf2_clean((double)core_dewet / (double)core_lipo) : 0.0;
        values[QF2_WaterShell_RimPolFrustDiff].d     = (n_rim_p > 0 && n_core_p > 0) ? qf2_clean((rim_pf / n_rim_p) - (core_pf / n_core_p)) : 0.0;
    }

    /* =========================================================================
     * 3. RotFlex_: 0-1 BFS Rigid-Body Decomposition & Pre-Organization (19)
     * ========================================================================= */
    if (rot_e) {
        memset(vis, 0, sn * sizeof(int));
        int n_rb = 0, n_best_rb = 0;
        double tot_pol = 0.0, tot_lipo = 0.0;
        for (int i = 0; i < n; i++) { tot_pol += tpsa[i]; if (lipo[i] > 0.0) tot_lipo += lipo[i]; }
        double max_rb_m = -1.0, max_rb_v = 0.0, sec_rb_v = 0.0;
        double best_rb_pol = 0.0, best_rb_lipo = 0.0;
        double rb_pol_s = 0.0, rb_pol_s2 = 0.0, rb_ms = 0.0, rb_ms2 = 0.0;
        double stack_rbm[QF2_STACK_ATOMS];
        double* rb_mass = (n <= QF2_STACK_ATOMS) ? stack_rbm : malloc(sn * sizeof(double));

        for (int i = 0; i < n; i++) {
            if (vis[i]) continue;
            int h = 0, t = 0;
            vis[i] = 1; comp_id[i] = n_rb; bfs_q[t++] = i;
            double cm = 0.0, cp = 0.0, cl = 0.0, cv = 0.0;
            while (h < t) {
                int u = bfs_q[h++];
                cm += mass[u]; cp += tpsa[u]; cv += vol[u];
                if (lipo[u] > 0.0) cl += lipo[u];
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    if (rot_e[e]) continue;
                    int v = g->adj_to[e];
                    if (!vis[v]) { vis[v] = 1; comp_id[v] = n_rb; bfs_q[t++] = v; }
                }
            }
            if (rb_mass) rb_mass[n_rb] = cm;
            if (cm > max_rb_m + 1e-9) { max_rb_m = cm; best_rb_pol = cp; best_rb_lipo = cl; n_best_rb = 1; }
            else if (fabs(cm - max_rb_m) <= 1e-9) { best_rb_pol += cp; best_rb_lipo += cl; n_best_rb++; }
            if (cv >= max_rb_v) { sec_rb_v = max_rb_v; max_rb_v = cv; }
            else if (cv > sec_rb_v) { sec_rb_v = cv; }
            double mp = cp / (double)t;
            rb_pol_s += mp; rb_pol_s2 += mp * mp;
            rb_ms += cm; rb_ms2 += cm * cm;
            n_rb++;
        }
        double rbp_mu = (n_rb > 0) ? (rb_pol_s / (double)n_rb) : 0.0;
        double rbp_var = (n_rb > 1) ? (rb_pol_s2 / (double)n_rb - rbp_mu * rbp_mu) : 0.0;
        double rbm_mu = (n_rb > 0) ? (rb_ms / (double)n_rb) : 0.0;
        double rbm_var = (n_rb > 1) ? (rb_ms2 / (double)n_rb - rbm_mu * rbm_mu) : 0.0;

        double rrad_s = 0.0, rrad_s2 = 0.0, rasym_s = 0.0, rpol_env = 0.0;
        int n_rot = 0, n_cen_rot = 0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (u < v && rot_e[e]) {
                    n_rot++;
                    double rf = 0.5 * (rfrac[u] + rfrac[v]);
                    rrad_s += rf; rrad_s2 += rf * rf;
                    if (rf <= 0.50) n_cen_rot++;
                    rpol_env += 0.5 * (tpsa[u] + tpsa[v]);
                    int su = 0, sv = 0;
                    const int16_t* du = g->dist + (size_t)u * sn;
                    const int16_t* dv = g->dist + (size_t)v * sn;
                    for (int w = 0; w < n; w++) {
                        if (du[w] >= 0 && dv[w] >= 0) {
                            if (du[w] < dv[w]) su++;
                            else if (dv[w] < du[w]) sv++;
                        }
                    }
                    int mn = (su < sv) ? su : sv;
                    if (su + sv > 0) rasym_s += (double)mn / (double)(su + sv);
                }
            }
        }
        double rr_mu = (n_rot > 0) ? (rrad_s / (double)n_rot) : 0.0;
        double rr_var = (n_rot > 0) ? (rrad_s2 / (double)n_rot - rr_mu * rr_mu) : 0.0;

        int stack_dq[QF2_STACK_ATOMS * 2 + 8];
        int* dq = (n <= QF2_STACK_ATOMS) ? stack_dq : malloc((size_t)(2 * n + 8) * sizeof(int));
        int lock_da = 0, tot_da = 0, lock_rp = 0, tot_rp = 0;
        int lock_dr = 0, tot_dr = 0, lock_ba = 0, tot_ba = 0;
        double r_da = 0.0, rpd_pol = 0.0, rpd_lip = 0.0, rpd_ar = 0.0;
        int n_rpd_pol = 0, n_rpd_lip = 0, n_rpd_ar = 0;
        double floppy_pol = 0.0;

        if (dq) {
            for (int src = 0; src < n; src++) {
                bool interesting = is_hbd[src] || is_hba[src] || is_arom[src] || is_base[src] ||
                                   (tpsa[src] > 1.0) || (lipo[src] > 0.25);
                if (!interesting) continue;
                for (int j = 0; j < n; j++) vis[j] = 1000000;
                int front = n + 2, back = n + 2;
                vis[src] = 0;
                dq[back++] = src;
                while (front < back) {
                    int u = dq[front++];
                    int du = vis[u];
                    for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                        int v = g->adj_to[e];
                        int w = rot_e[e];
                        if (du + w < vis[v]) {
                            vis[v] = du + w;
                            if (w == 0) dq[--front] = v;
                            else        dq[back++] = v;
                        }
                    }
                }
                const int16_t* dr = g->dist + (size_t)src * sn;
                if (tpsa[src] > 1.0 && rb_mass && n_best_rb > 0) {
                    int min_to_core = 1000000;
                    for (int j = 0; j < n; j++) {
                        if (rb_mass[comp_id[j]] >= max_rb_m - 1e-9 && vis[j] < min_to_core) min_to_core = vis[j];
                    }
                    if (min_to_core >= 2 && min_to_core < 100000) floppy_pol += tpsa[src];
                }
                for (int j = src + 1; j < n; j++) {
                    int rd = vis[j];
                    int dd = dr[j];
                    if (rd >= 100000 || dd <= 0) continue;
                    if ((is_hbd[src] && is_hba[j]) || (is_hba[src] && is_hbd[j])) {
                        tot_da++; r_da += (double)rd; if (rd == 0) lock_da++;
                    }
                    if ((is_arom[src] && tpsa[j] > 1.0) || (tpsa[src] > 1.0 && is_arom[j])) {
                        tot_rp++; if (rd == 0) lock_rp++;
                    }
                    if ((is_hbd[src] && is_arom[j]) || (is_arom[src] && is_hbd[j])) {
                        tot_dr++; if (rd == 0) lock_dr++;
                    }
                    if ((is_base[src] && is_hba[j]) || (is_hba[src] && is_base[j])) {
                        tot_ba++; if (rd == 0) lock_ba++;
                    }
                    if (tpsa[src] > 1.0 && tpsa[j] > 1.0) { rpd_pol += (double)rd / (double)dd; n_rpd_pol++; }
                    if (lipo[src] > 0.25 && lipo[j] > 0.25) { rpd_lip += (double)rd / (double)dd; n_rpd_lip++; }
                    if (is_arom[src] && is_arom[j] && dd >= 4) { rpd_ar += (double)rd / (double)dd; n_rpd_ar++; }
                }
            }
            if (dq != stack_dq) free(dq);
        }

        double avg_best_pol = (n_best_rb > 0) ? (best_rb_pol / (double)n_best_rb) : 0.0;
        double avg_best_lip = (n_best_rb > 0) ? (best_rb_lipo / (double)n_best_rb) : 0.0;
        values[QF2_RotFlex_RigidCorePolFrac].d    = (tot_pol > 1e-6) ? qf2_clean(avg_best_pol / tot_pol) : 0.0;
        values[QF2_RotFlex_RigidCoreLipoFrac].d   = (tot_lipo > 1e-6) ? qf2_clean(avg_best_lip / tot_lipo) : 0.0;
        values[QF2_RotFlex_RigidBodyPolStd].d     = qf2_clean(rbp_var > 0.0 ? sqrt(rbp_var) : 0.0);
        values[QF2_RotFlex_RigidBodyVolRatio].d   = (max_rb_v > 1e-6) ? qf2_clean(sec_rb_v / max_rb_v) : 0.0;
        values[QF2_RotFlex_RigidBodyMassCV].d     = (rbm_mu > 1e-6 && rbm_var > 0.0) ? qf2_clean(sqrt(rbm_var) / rbm_mu) : 0.0;
        values[QF2_RotFlex_RotorRadMean].d        = qf2_clean(rr_mu);
        values[QF2_RotFlex_RotorRadStd].d         = qf2_clean(rr_var > 0.0 ? sqrt(rr_var) : 0.0);
        values[QF2_RotFlex_CentralRotorFrac].d    = (n_rot > 0) ? qf2_clean((double)n_cen_rot / (double)n_rot) : 0.0;
        values[QF2_RotFlex_LockedHBD_HBA_Frac].d  = (tot_da > 0) ? qf2_clean((double)lock_da / (double)tot_da) : 0.0;
        values[QF2_RotFlex_LockedArom_Pol_Frac].d = (tot_rp > 0) ? qf2_clean((double)lock_rp / (double)tot_rp) : 0.0;
        values[QF2_RotFlex_LockedHBD_Arom_Frac].d = (tot_dr > 0) ? qf2_clean((double)lock_dr / (double)tot_dr) : 0.0;
        values[QF2_RotFlex_LockedBase_HBA_Frac].d = (tot_ba > 0) ? qf2_clean((double)lock_ba / (double)tot_ba) : 0.0;
        values[QF2_RotFlex_MeanRot_HBD_HBA].d     = (tot_da > 0) ? qf2_clean(r_da / (double)tot_da) : 0.0;
        values[QF2_RotFlex_RotPerDist_Pol].d      = (n_rpd_pol > 0) ? qf2_clean(rpd_pol / (double)n_rpd_pol) : 0.0;
        values[QF2_RotFlex_RotPerDist_Lipo].d     = (n_rpd_lip > 0) ? qf2_clean(rpd_lip / (double)n_rpd_lip) : 0.0;
        values[QF2_RotFlex_RotPerDist_Arom].d     = (n_rpd_ar > 0) ? qf2_clean(rpd_ar / (double)n_rpd_ar) : 0.0;
        values[QF2_RotFlex_FloppyPolFrac].d       = (tot_pol > 1e-6) ? qf2_clean(floppy_pol / tot_pol) : 0.0;
        values[QF2_RotFlex_RotorAsymLoad].d       = (n_rot > 0) ? qf2_clean(rasym_s / (double)n_rot) : 0.0;
        values[QF2_RotFlex_RotorPolEnv].d         = (n_rot > 0) ? qf2_clean(rpol_env / (double)n_rot) : 0.0;
        if (rb_mass && rb_mass != stack_rbm) free(rb_mass);
    }

    /* =========================================================================
     * 4. MotifGeo_: Ring Regiochemistry, Linkers, Hubs & Triads (16)
     * ========================================================================= */
    {
        memset(vis, 0, sn * sizeof(int));
        for (int i = 0; i < n; i++) comp_id[i] = -1;
        int n_rsys = 0;
        for (int i = 0; i < n; i++) {
            if (!is_ring[i] || vis[i]) continue;
            int h = 0, t = 0;
            vis[i] = 1; comp_id[i] = n_rsys; bfs_q[t++] = i;
            while (h < t) {
                int u = bfs_q[h++];
                int au = g->h2a[u];
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    if (vis[v] || !is_ring[v]) continue;
                    int bidx = atom_get_bond_to(&mol->atoms[au], g->h2a[v]);
                    if (bidx >= 0 && mol->bonds[bidx].in_ring) { vis[v] = 1; comp_id[v] = n_rsys; bfs_q[t++] = v; }
                }
            }
            n_rsys++;
        }

        memset(is_link, 0, sn);
        for (int r1 = 0; r1 < n_rsys; r1++) {
            for (int r2 = r1 + 1; r2 < n_rsys; r2++) {
                int md = 1000000;
                for (int i = 0; i < n; i++) {
                    if (comp_id[i] != r1) continue;
                    const int16_t* dr = g->dist + (size_t)i * sn;
                    for (int j = 0; j < n; j++) if (comp_id[j] == r2 && dr[j] > 0 && dr[j] < md) md = dr[j];
                }
                if (md >= 2 && md < 100000) {
                    for (int i = 0; i < n; i++) {
                        if (comp_id[i] != r1) continue;
                        const int16_t* dri = g->dist + (size_t)i * sn;
                        for (int j = 0; j < n; j++) {
                            if (comp_id[j] != r2 || dri[j] != md) continue;
                            const int16_t* drj = g->dist + (size_t)j * sn;
                            for (int w = 0; w < n; w++) {
                                if (!is_ring[w] && dri[w] > 0 && drj[w] > 0 && dri[w] + drj[w] == md) is_link[w] = 1;
                            }
                        }
                    }
                }
            }
        }

        int n_link = 0, link_sp2 = 0, arom_n_tot = 0, arom_n_lp = 0;
        int n_term = 0, n_hub = 0, hub_sp3 = 0, n_co = 0, n_amide_est = 0, hal_tot = 0, hal_ar = 0;
        double link_lipo = 0.0, term_vol = 0.0, hub_pol = 0.0, hub_lipo = 0.0;
        double ring_l_s = 0.0, ring_p_s = 0.0, exo_l_s = 0.0, exo_p_s = 0.0;
        int n_ring_a = 0, n_exo = 0;

        memset(tmp_u8, 0, sn);
        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[g->h2a[i]];
            int deg = g->deg[i];
            int nh = attached_h(mol, a);
            if (is_link[i]) { n_link++; link_lipo += lipo[i]; if (is_sp2[i]) link_sp2++; }
            if (is_ring[i]) {
                n_ring_a++; ring_l_s += lipo[i]; ring_p_s += tpsa[i];
                bool has_exo = false;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    int v = g->adj_to[e];
                    int bidx = atom_get_bond_to(a, g->h2a[v]);
                    if (!(bidx >= 0 && mol->bonds[bidx].in_ring)) {
                        has_exo = true;
                        exo_l_s += lipo[v]; exo_p_s += tpsa[v]; n_exo++;
                    }
                }
                if (has_exo) tmp_u8[i] = 1;
                if (a->element == ELEM_N) {
                    arom_n_tot++;
                    if (a->aromatic && nh == 0 && deg == 2) arom_n_lp++;
                }
            }
            if (deg == 1) { n_term++; term_vol += vol[i]; }
            if (deg >= 3) { n_hub++; hub_pol += tpsa[i]; hub_lipo += lipo[i]; if (!is_sp2[i]) hub_sp3++; }
            if (a->element == ELEM_C && !a->aromatic) {
                bool dbl_o = false, adj_no = false;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    element_t ve = mol->atoms[g->h2a[g->adj_to[e]]].element;
                    if (ve == ELEM_O && g->adj_bo[e] >= 1.8) dbl_o = true;
                    else if (ve == ELEM_N || ve == ELEM_O) adj_no = true;
                }
                if (dbl_o) { n_co++; if (adj_no) n_amide_est++; }
            }
            if (a->element == ELEM_F || a->element == ELEM_Cl || a->element == ELEM_Br || a->element == ELEM_I) {
                hal_tot++;
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    if (is_arom[g->adj_to[e]]) { hal_ar++; break; }
                }
            }
        }

        int sub_pairs = 0, sub_o = 0, sub_m = 0, sub_p = 0, ah_pairs = 0;
        double ah_d_s = 0.0, ah_d_s2 = 0.0;
        for (int i = 0; i < n; i++) {
            if (comp_id[i] < 0) continue;
            const int16_t* dr = g->dist + (size_t)i * sn;
            bool ah_i = is_arom[i] && (mol->atoms[g->h2a[i]].element != ELEM_C);
            for (int j = i + 1; j < n; j++) {
                if (comp_id[j] != comp_id[i]) continue;
                int d = dr[j];
                if (tmp_u8[i] && tmp_u8[j] && d >= 1 && d <= 3) {
                    sub_pairs++;
                    if (d == 1) sub_o++; else if (d == 2) sub_m++; else if (d == 3) sub_p++;
                }
                if (ah_i && is_arom[j] && mol->atoms[g->h2a[j]].element != ELEM_C && d > 0) {
                    ah_pairs++; ah_d_s += (double)d; ah_d_s2 += (double)d * (double)d;
                }
            }
        }
        double ah_var = (ah_pairs > 0) ? (ah_d_s2 / ah_pairs - (ah_d_s / ah_pairs) * (ah_d_s / ah_pairs)) : 0.0;

        int triads = 0;
        for (int i = 0; i < n; i++) {
            if (!is_hbd[i] && !is_hba[i]) continue;
            const int16_t* dr = g->dist + (size_t)i * sn;
            int opp = 0;
            for (int j = 0; j < n; j++) {
                if (j == i || dr[j] <= 0 || dr[j] > 3) continue;
                if ((is_hbd[i] && is_hba[j]) || (is_hba[i] && is_hbd[j])) opp++;
            }
            if (opp >= 2) triads += (opp * (opp - 1)) / 2;
        }

        values[QF2_MotifGeo_AromHeteroPosAsym].d  = qf2_clean(ah_var > 0.0 ? sqrt(ah_var) : 0.0);
        values[QF2_MotifGeo_RingN_LonePairExp].d  = (arom_n_tot > 0) ? qf2_clean((double)arom_n_lp / (double)arom_n_tot) : 0.0;
        values[QF2_MotifGeo_RingSubstOrthoFrac].d = (sub_pairs > 0) ? qf2_clean((double)sub_o / (double)sub_pairs) : 0.0;
        values[QF2_MotifGeo_RingSubstMetaFrac].d  = (sub_pairs > 0) ? qf2_clean((double)sub_m / (double)sub_pairs) : 0.0;
        values[QF2_MotifGeo_RingSubstParaFrac].d  = (sub_pairs > 0) ? qf2_clean((double)sub_p / (double)sub_pairs) : 0.0;
        values[QF2_MotifGeo_RingSubstLipoDiff].d  = (n_exo > 0 && n_ring_a > 0) ? qf2_clean((exo_l_s / n_exo) - (ring_l_s / n_ring_a)) : 0.0;
        values[QF2_MotifGeo_RingSubstPolDiff].d   = (n_exo > 0 && n_ring_a > 0) ? qf2_clean((exo_p_s / n_exo) - (ring_p_s / n_ring_a)) : 0.0;
        values[QF2_MotifGeo_LinkerSp2Frac].d      = (n_link > 0) ? qf2_clean((double)link_sp2 / (double)n_link) : 0.0;
        values[QF2_MotifGeo_LinkerLipoMean].d     = (n_link > 0) ? qf2_clean(link_lipo / (double)n_link) : 0.0;
        values[QF2_MotifGeo_TerminalCapVol].d     = (n_term > 0) ? qf2_clean(term_vol / (double)n_term) : 0.0;
        values[QF2_MotifGeo_BranchPtPol].d        = (n_hub > 0) ? qf2_clean(hub_pol / (double)n_hub) : 0.0;
        values[QF2_MotifGeo_BranchPtLipo].d       = (n_hub > 0) ? qf2_clean(hub_lipo / (double)n_hub) : 0.0;
        values[QF2_MotifGeo_BranchPtSp3Frac].d    = (n_hub > 0) ? qf2_clean((double)hub_sp3 / (double)n_hub) : 0.0;
        values[QF2_MotifGeo_HBondTriad_Dens].d    = qf2_clean((double)triads / (double)n);
        values[QF2_MotifGeo_AmidePlanarFrac].d    = (n_co > 0) ? qf2_clean((double)n_amide_est / (double)n_co) : 0.0;
        values[QF2_MotifGeo_HalAromVsAliph].d     = (hal_tot > 0) ? qf2_clean((double)hal_ar / (double)hal_tot) : 0.0;
    }

    /* =========================================================================
     * 5. SpecMoment_: NEON Normalized Laplacian Rayleigh, Freq & GradCos (16)
     * ========================================================================= */
    if (m > 0) {
        /* Batch A: { Lipo, TPSA, Q, EWG } */
        for (int i = 0; i < n; i++) {
            double* x = f4 + (size_t)i * 4u;
            x[0] = lipo[i]; x[1] = tpsa[i]; x[2] = q[i]; x[3] = ewg[i];
        }
        qf2_lsym4_mv(g, isd, f4, Lf4);
        qf2_lsym4_mv(g, isd, Lf4, L2f4);

        double xx[4] = {0}, xLx[4] = {0}, LxLx[4] = {0}, L2x[4] = {0};
        double xLy_lt = 0.0, xLy_lq = 0.0, xLy_le = 0.0;
        for (int i = 0; i < n; i++) {
            const double* x = f4 + (size_t)i * 4u;
            const double* lx = Lf4 + (size_t)i * 4u;
            const double* l2 = L2f4 + (size_t)i * 4u;
            for (int c = 0; c < 4; c++) {
                xx[c]   += x[c] * x[c];
                xLx[c]  += x[c] * lx[c];
                LxLx[c] += lx[c] * lx[c];
                L2x[c]  += l2[c] * l2[c];
            }
            xLy_lt += x[0] * lx[1];
            xLy_lq += x[0] * lx[2];
            xLy_le += x[0] * lx[3];
        }
        values[QF2_SpecMom_Rayleigh_EWG].d     = (xx[3] > 1e-12) ? qf2_clean(xLx[3] / xx[3]) : 0.0;
        values[QF2_SpecMom_Freq_Lipo].d        = (LxLx[0] > 1e-12) ? qf2_clean(sqrt(L2x[0] / LxLx[0])) : 0.0;
        values[QF2_SpecMom_Freq_EWG].d         = (LxLx[3] > 1e-12) ? qf2_clean(sqrt(L2x[3] / LxLx[3])) : 0.0;
        values[QF2_SpecMom_GradCos_LipoTPSA].d = (xLx[0] > 1e-12 && xLx[1] > 1e-12) ? qf2_clean(xLy_lt / sqrt(xLx[0] * xLx[1])) : 0.0;
        values[QF2_SpecMom_GradCos_LipoQ].d    = (xLx[0] > 1e-12 && xLx[2] > 1e-12) ? qf2_clean(xLy_lq / sqrt(xLx[0] * xLx[2])) : 0.0;
        values[QF2_SpecMom_GradCos_LipoEwg].d  = (xLx[0] > 1e-12 && xLx[3] > 1e-12) ? qf2_clean(xLy_le / sqrt(xLx[0] * xLx[3])) : 0.0;

        for (int i = 0; i < n; i++) {
            cg_b[i]   = Lf4[(size_t)i * 4u + 0];
            cg_phi[i] = Lf4[(size_t)i * 4u + 1];
            cg_r[i]   = Lf4[(size_t)i * 4u + 2];
            cg_p[i]   = Lf4[(size_t)i * 4u + 3];
        }
        double xLx_lipo = xLx[0], xLx_tpsa = xLx[1], xLx_q = xLx[2], xLx_ewg = xLx[3];

        /* Batch B: { Vol, rfrac, 0, 0 } */
        for (int i = 0; i < n; i++) {
            double* x = f4 + (size_t)i * 4u;
            x[0] = vol[i]; x[1] = rfrac[i]; x[2] = 0.0; x[3] = 0.0;
        }
        qf2_lsym4_mv(g, isd, f4, Lf4);
        qf2_lsym4_mv(g, isd, Lf4, L2f4);

        double xx2[2] = {0}, xLx2[2] = {0}, LxLx2[2] = {0}, L2x2[2] = {0};
        double xLy_qv = 0.0, xLy_ev = 0.0, xLy_lr = 0.0, xLy_pr = 0.0, xLy_er = 0.0, xLy_vr = 0.0;
        for (int i = 0; i < n; i++) {
            const double* x = f4 + (size_t)i * 4u;
            const double* lx = Lf4 + (size_t)i * 4u;
            const double* l2 = L2f4 + (size_t)i * 4u;
            for (int c = 0; c < 2; c++) {
                xx2[c]   += x[c] * x[c];
                xLx2[c]  += x[c] * lx[c];
                LxLx2[c] += lx[c] * lx[c];
                L2x2[c]  += l2[c] * l2[c];
            }
            xLy_qv += x[0] * cg_r[i];
            xLy_ev += x[0] * cg_p[i];
            xLy_lr += x[1] * cg_b[i];
            xLy_pr += x[1] * cg_phi[i];
            xLy_er += x[1] * cg_p[i];
            xLy_vr += x[0] * lx[1];
        }

        values[QF2_SpecMom_Rayleigh_Vol].d    = (xx2[0] > 1e-12) ? qf2_clean(xLx2[0] / xx2[0]) : 0.0;
        values[QF2_SpecMom_Rayleigh_Rad].d    = (xx2[1] > 1e-12) ? qf2_clean(xLx2[1] / xx2[1]) : 0.0;
        values[QF2_SpecMom_Freq_Vol].d        = (LxLx2[0] > 1e-12) ? qf2_clean(sqrt(L2x2[0] / LxLx2[0])) : 0.0;
        values[QF2_SpecMom_Freq_Rad].d        = (LxLx2[1] > 1e-12) ? qf2_clean(sqrt(L2x2[1] / LxLx2[1])) : 0.0;
        values[QF2_SpecMom_GradCos_QVol].d    = (xLx_q > 1e-12 && xLx2[0] > 1e-12) ? qf2_clean(xLy_qv / sqrt(xLx_q * xLx2[0])) : 0.0;
        values[QF2_SpecMom_GradCos_EwgVol].d  = (xLx_ewg > 1e-12 && xLx2[0] > 1e-12) ? qf2_clean(xLy_ev / sqrt(xLx_ewg * xLx2[0])) : 0.0;
        values[QF2_SpecMom_GradCos_LipoRad].d = (xLx_lipo > 1e-12 && xLx2[1] > 1e-12) ? qf2_clean(xLy_lr / sqrt(xLx_lipo * xLx2[1])) : 0.0;
        values[QF2_SpecMom_GradCos_PolRad].d  = (xLx_tpsa > 1e-12 && xLx2[1] > 1e-12) ? qf2_clean(xLy_pr / sqrt(xLx_tpsa * xLx2[1])) : 0.0;
        values[QF2_SpecMom_GradCos_EwgRad].d  = (xLx_ewg > 1e-12 && xLx2[1] > 1e-12) ? qf2_clean(xLy_er / sqrt(xLx_ewg * xLx2[1])) : 0.0;
        values[QF2_SpecMom_GradCos_VolRad].d  = (xLx2[0] > 1e-12 && xLx2[1] > 1e-12) ? qf2_clean(xLy_vr / sqrt(xLx2[0] * xLx2[1])) : 0.0;
    }

    /* =========================================================================
     * 6. GraphDyn_: Assortativity, Shells, Leaf Parents & Tarjan Cut-Vertices (16)
     * ========================================================================= */
    {
        int dhist[64] = {0};
        int max_d_seen = 0;
        for (int i = 0; i < n; i++) {
            const int16_t* dr = g->dist + (size_t)i * sn;
            for (int j = i + 1; j < n; j++) {
                int d = dr[j];
                if (d > 0) {
                    if (d < 64) dhist[d]++;
                    if (d > max_d_seen) max_d_seen = d;
                }
            }
        }
        int peak_d = 0, peak_c = -1;
        double dhist_d[64];
        int nh = (max_d_seen < 63) ? max_d_seen : 63;
        for (int d = 1; d <= nh; d++) {
            dhist_d[d - 1] = (double)dhist[d];
            if (dhist[d] > peak_c) { peak_c = dhist[d]; peak_d = d; }
        }
        double ecc_s = 0.0, ecc_s2 = 0.0;
        for (int i = 0; i < n; i++) { ecc_s += (double)ecc[i]; ecc_s2 += (double)ecc[i] * (double)ecc[i]; }
        double ecc_mu = ecc_s / (double)n;
        double ecc_var = ecc_s2 / (double)n - ecc_mu * ecc_mu;

        double lp_deg = 0.0, lp_pol = 0.0, lp_lipo = 0.0;
        int n_leaves = 0;
        for (int i = 0; i < n; i++) {
            if (g->deg[i] == 1 && g->adj_off[i] < g->adj_off[i + 1]) {
                int p = g->adj_to[g->adj_off[i]];
                lp_deg  += (double)g->deg[p];
                lp_pol  += tpsa[p];
                lp_lipo += lipo[p];
                n_leaves++;
            }
        }

        /* Exact Tarjan articulation cut-vertices */
        memset(disc, 0, sn * sizeof(int));
        memset(low, 0, sn * sizeof(int));
        memset(is_art, 0, sn);
        for (int i = 0; i < n; i++) parent[i] = -1;
        tarjan_art_t tj = { g, disc, low, parent, is_art, 0 };
        for (int i = 0; i < n; i++) if (disc[i] == 0) tarjan_art_dfs(&tj, i);

        int n_art = 0, art_pol = 0, n_nonart = 0;
        double art_lipo = 0.0, nonart_lipo = 0.0, art_rad = 0.0;
        for (int i = 0; i < n; i++) {
            if (is_art[i]) {
                n_art++;
                if (tpsa[i] > 1.0) art_pol++;
                art_lipo += lipo[i];
                art_rad  += rfrac[i];
            } else {
                n_nonart++;
                nonart_lipo += lipo[i];
            }
        }

        values[QF2_GraphDyn_ShellPeakFrac].d    = (max_d_seen > 0) ? qf2_clean((double)peak_d / (double)max_d_seen) : 0.0;
        values[QF2_GraphDyn_DistGini].d         = (nh >= 2) ? qf2_clean(qf2_gini(dhist_d, nh)) : 0.0;
        values[QF2_GraphDyn_ShellSkew].d        = (nh >= 3) ? qf2_clean(qf2_skewness(dhist_d, nh)) : 0.0;
        values[QF2_GraphDyn_EccCV].d            = (ecc_mu > 1e-6 && ecc_var > 0.0) ? qf2_clean(sqrt(ecc_var) / ecc_mu) : 0.0;
        values[QF2_GraphDyn_DegAssort_Weighted].d = qf2_clean(qf2_edge_assort(g, wdeg));
        values[QF2_GraphDyn_LipoAssort].d       = qf2_clean(qf2_edge_assort(g, lipo));
        values[QF2_GraphDyn_PolAssort].d        = qf2_clean(qf2_edge_assort(g, tpsa));
        values[QF2_GraphDyn_EwgAssort].d        = qf2_clean(qf2_edge_assort(g, ewg));
        values[QF2_GraphDyn_RingAssort].d       = qf2_clean(qf2_edge_assort(g, ring_d));
        values[QF2_GraphDyn_LeafParentDegMean].d= (n_leaves > 0) ? qf2_clean(lp_deg / (double)n_leaves) : 0.0;
        values[QF2_GraphDyn_LeafParentPol].d    = (n_leaves > 0) ? qf2_clean(lp_pol / (double)n_leaves) : 0.0;
        values[QF2_GraphDyn_LeafParentLipo].d   = (n_leaves > 0) ? qf2_clean(lp_lipo / (double)n_leaves) : 0.0;
        values[QF2_GraphDyn_ArticFrac].d        = qf2_clean((double)n_art / (double)n);
        values[QF2_GraphDyn_ArticPolFrac].d     = (n_art > 0) ? qf2_clean((double)art_pol / (double)n_art) : 0.0;
        values[QF2_GraphDyn_ArticLipoDiff].d    = (n_art > 0 && n_nonart > 0) ? qf2_clean((art_lipo / n_art) - (nonart_lipo / n_nonart)) : 0.0;
        values[QF2_GraphDyn_ArticRadMean].d     = (n_art > 0) ? qf2_clean(art_rad / (double)n_art) : 0.0;
    }

    if (rot_e && rot_e != stack_rot) free(rot_e);
    if (dbuf != stack_d) free(dbuf);
    if (u8buf != stack_u8) free(u8buf);
    if (ibuf != stack_i) free(ibuf);
    return NUM_QSAR_FRONTIER2_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_frontier2_all, NUM_QSAR_FRONTIER2_DESCRIPTORS)

#define QSAR_FRONTIER2_LIST(X) \
    /* 1. HodgeFlow_ (19) */ \
    X(Hodge_CurlEnergy_BOQ,         DESC_CATEGORY_ELECTRONIC, "RMS cyclic curl energy of bond-order weighted charge flow") \
    X(Hodge_CurlFrac_BOLipo,        DESC_CATEGORY_PROPERTIES, "Helmholtz-Hodge cyclic curl fraction of bo*dLogP bond flow") \
    X(Hodge_CurlFrac_VolEN,         DESC_CATEGORY_ELECTRONIC, "Helmholtz-Hodge cyclic curl fraction of vol*dEN bond flow") \
    X(Hodge_CurlFrac_TPSAEwg,       DESC_CATEGORY_ELECTRONIC, "Helmholtz-Hodge cyclic curl fraction of polar*dEWG flow") \
    X(Hodge_CurlFrac_MassPol,       DESC_CATEGORY_PROPERTIES, "Helmholtz-Hodge cyclic curl fraction of mass*dTPSA flow") \
    X(Hodge_PhiSpan_BOQ,            DESC_CATEGORY_ELECTRONIC, "Span of harmonic Hodge potential for bo*dQ bond flow") \
    X(Hodge_PhiSkew_BOQ,            DESC_CATEGORY_ELECTRONIC, "Skewness of harmonic Hodge potential for bo*dQ bond flow") \
    X(Hodge_PhiSkew_BOLipo,         DESC_CATEGORY_PROPERTIES, "Skewness of harmonic Hodge potential for bo*dLogP bond flow") \
    X(Hodge_PhiGradRatio_Lipo,      DESC_CATEGORY_PROPERTIES, "Ring-to-acyclic ratio of Hodge gradient flow for LogP") \
    X(Hodge_CurlGini_BOQ,           DESC_CATEGORY_ELECTRONIC, "Gini concentration of cyclic curl circulation across bonds") \
    X(Hodge_DivSkew_EN,             DESC_CATEGORY_ELECTRONIC, "Skewness of discrete electronegativity flow divergence") \
    X(Hodge_DivSinkRatio_Q,         DESC_CATEGORY_ELECTRONIC, "Fraction of nonzero charge-flow divergence sites that are sources") \
    X(Hodge_SignCut_Lipo,           DESC_CATEGORY_PROPERTIES, "Fraction of bonds crossing lipophilic/hydrophilic sign boundary") \
    X(Hodge_SignCut_Charge,         DESC_CATEGORY_ELECTRONIC, "Fraction of bonds crossing electrostatic charge sign boundary") \
    X(Hodge_SignCut_EWG,            DESC_CATEGORY_ELECTRONIC, "Fraction of bonds crossing EWG/EDG electronic sign boundary") \
    X(Hodge_SignFrust_Lipo,         DESC_CATEGORY_PROPERTIES, "Signed Laplacian frustration energy of lipophilicity sign graph") \
    X(Hodge_SignFrust_Q,            DESC_CATEGORY_ELECTRONIC, "Signed Laplacian frustration energy of charge sign graph") \
    X(Hodge_PhaseBoundaryDeg,       DESC_CATEGORY_STERIC,     "Mean degree contrast between amphiphilic boundary and interior atoms") \
    X(Hodge_SignBoundaryPol,        DESC_CATEGORY_PROPERTIES, "Mean TPSA contrast between amphiphilic boundary and interior atoms") \
    /* 2. WaterShell_ (21) */ \
    X(WaterShell_PolFrustMean,      DESC_CATEGORY_PROPERTIES, "Mean 1-2 hop lipophilic steric frustration around polar atoms") \
    X(WaterShell_PolFrustMax,       DESC_CATEGORY_PROPERTIES, "Peak hydration steric frustration at most buried polar atom") \
    X(WaterShell_PolFrustStd,       DESC_CATEGORY_PROPERTIES, "Heterogeneity of hydration steric frustration across polar sites") \
    X(WaterShell_LipoDisruptFrac,   DESC_CATEGORY_PROPERTIES, "Fraction of lipophilic atoms adjacent to polar clathrate breakers") \
    X(WaterShell_LipoDisrupt2Hop,   DESC_CATEGORY_PROPERTIES, "Mean 1-2 hop polar TPSA disrupting lipophilic hydration shells") \
    X(WaterShell_HydroPatchDens,    DESC_CATEGORY_PROPERTIES, "Density of disconnected hydrophobic patch components per atom") \
    X(WaterShell_HydroMaxPatchFrac, DESC_CATEGORY_PROPERTIES, "Fraction of hydrophobic atoms in largest contiguous patch") \
    X(WaterShell_HydroPatchEnt,     DESC_CATEGORY_PROPERTIES, "Shannon entropy of contiguous hydrophobic patch size distribution") \
    X(WaterShell_HydroPatchLipoStd, DESC_CATEGORY_PROPERTIES, "Std of mean LogP across distinct contiguous hydrophobic patches") \
    X(WaterShell_PolarClusterMaxFrac, DESC_CATEGORY_PROPERTIES, "Fraction of polar atoms in largest d<=2 polar cluster") \
    X(WaterShell_PolarClusterEnt,   DESC_CATEGORY_PROPERTIES, "Shannon entropy of d<=2 polar cluster size distribution") \
    X(WaterShell_PolarClusterPolStd,DESC_CATEGORY_PROPERTIES, "Std of mean TPSA across distinct d<=2 polar clusters") \
    X(WaterShell_WaterBridge3_Dens, DESC_CATEGORY_PROPERTIES, "Density of d=3 HBD/HBA pairs compatible with a 1-water bridge") \
    X(WaterShell_WaterBridge4_Dens, DESC_CATEGORY_PROPERTIES, "Density of d=4 HBD/HBA pairs compatible with a 1-water bridge") \
    X(WaterShell_WaterBridge_Shield,DESC_CATEGORY_STERIC,     "Mean shortest-path steric degree along water-bridgeable pairs") \
    X(WaterShell_HBA_WaterAccess,   DESC_CATEGORY_PROPERTIES, "Mean steric water-shell accessibility of H-bond acceptors") \
    X(WaterShell_AccessAsym,        DESC_CATEGORY_PROPERTIES, "Water-shell accessibility asymmetry (HBA minus HBD)") \
    X(WaterShell_AmphiphileQuad,    DESC_CATEGORY_PROPERTIES, "Topological amphiphilic quadrupole moment of LogP vs TPSA") \
    X(WaterShell_DewetRiskIdx,      DESC_CATEGORY_PROPERTIES, "Fraction of hydrophobic atoms fully shielded from polar sites (d>2)") \
    X(WaterShell_CoreDewetFrac,     DESC_CATEGORY_PROPERTIES, "Dewetting fraction among inner-core hydrophobic atoms (r<=0.5)") \
    X(WaterShell_RimPolFrustDiff,   DESC_CATEGORY_PROPERTIES, "Outer-rim minus inner-core steric hydration frustration of polar sites") \
    /* 3. RotFlex_ (19) */ \
    X(RotFlex_RigidCorePolFrac,     DESC_CATEGORY_PROPERTIES, "Fraction of TPSA residing on the primary rigid body") \
    X(RotFlex_RigidCoreLipoFrac,    DESC_CATEGORY_PROPERTIES, "Fraction of positive LogP residing on the primary rigid body") \
    X(RotFlex_RigidBodyPolStd,      DESC_CATEGORY_PROPERTIES, "Std of mean TPSA across distinct rigid bodies") \
    X(RotFlex_RigidBodyVolRatio,    DESC_CATEGORY_STERIC,     "Volume ratio of second-largest to largest rigid body") \
    X(RotFlex_RigidBodyMassCV,      DESC_CATEGORY_STERIC,     "Coefficient of variation of rigid-body masses") \
    X(RotFlex_RotorRadMean,         DESC_CATEGORY_STERIC,     "Mean normalized radial depth of rotatable bonds (core vs rim)") \
    X(RotFlex_RotorRadStd,          DESC_CATEGORY_STERIC,     "Radial dispersion of rotatable bond positions") \
    X(RotFlex_CentralRotorFrac,     DESC_CATEGORY_STERIC,     "Fraction of rotatable bonds located inside inner 50% core") \
    X(RotFlex_LockedHBD_HBA_Frac,   DESC_CATEGORY_PROPERTIES, "Fraction of HBD-HBA pairs rigidly locked (0 rotatable bonds)") \
    X(RotFlex_LockedArom_Pol_Frac,  DESC_CATEGORY_PROPERTIES, "Fraction of aromatic-polar pairs rigidly locked (0 rotors)") \
    X(RotFlex_LockedHBD_Arom_Frac,  DESC_CATEGORY_PROPERTIES, "Fraction of HBD-aromatic pairs rigidly locked (0 rotors)") \
    X(RotFlex_LockedBase_HBA_Frac,  DESC_CATEGORY_PROPERTIES, "Fraction of basic-N to HBA pairs rigidly locked (0 rotors)") \
    X(RotFlex_MeanRot_HBD_HBA,      DESC_CATEGORY_STERIC,     "Mean rotatable bonds separating HBD and HBA pairs") \
    X(RotFlex_RotPerDist_Pol,       DESC_CATEGORY_STERIC,     "Mean rotor-to-distance flexibility density between polar atoms") \
    X(RotFlex_RotPerDist_Lipo,      DESC_CATEGORY_STERIC,     "Mean rotor-to-distance flexibility density between lipophilic atoms") \
    X(RotFlex_RotPerDist_Arom,      DESC_CATEGORY_STERIC,     "Mean rotor-to-distance flexibility density between distant aromatics") \
    X(RotFlex_FloppyPolFrac,        DESC_CATEGORY_PROPERTIES, "Fraction of TPSA separated by >=2 rotors from primary rigid body") \
    X(RotFlex_RotorAsymLoad,        DESC_CATEGORY_STERIC,     "Mean mass-balance hinge load min(A,B)/(A+B) across rotors") \
    X(RotFlex_RotorPolEnv,          DESC_CATEGORY_PROPERTIES, "Mean Ertl TPSA of rotatable bond endpoint atoms") \
    /* 4. MotifGeo_ (16) */ \
    X(MotifGeo_AromHeteroPosAsym,   DESC_CATEGORY_ELECTRONIC, "Std of intra-ring distances between aromatic heteroatoms") \
    X(MotifGeo_RingN_LonePairExp,   DESC_CATEGORY_ELECTRONIC, "Fraction of ring nitrogens with exposed in-plane sp2 lone pair") \
    X(MotifGeo_RingSubstOrthoFrac,  DESC_CATEGORY_STERIC,     "Fraction of intra-ring substituent pairs in ortho (d=1) geometry") \
    X(MotifGeo_RingSubstMetaFrac,   DESC_CATEGORY_STERIC,     "Fraction of intra-ring substituent pairs in meta (d=2) geometry") \
    X(MotifGeo_RingSubstParaFrac,   DESC_CATEGORY_STERIC,     "Fraction of intra-ring substituent pairs in para (d=3) geometry") \
    X(MotifGeo_RingSubstLipoDiff,   DESC_CATEGORY_PROPERTIES, "Mean LogP of exocyclic ring-attached atoms minus ring atoms") \
    X(MotifGeo_RingSubstPolDiff,    DESC_CATEGORY_PROPERTIES, "Mean TPSA of exocyclic ring-attached atoms minus ring atoms") \
    X(MotifGeo_LinkerSp2Frac,       DESC_CATEGORY_STERIC,     "Sp2 conjugated fraction of inter-ring shortest-path linkers") \
    X(MotifGeo_LinkerLipoMean,      DESC_CATEGORY_PROPERTIES, "Mean Crippen LogP of inter-ring shortest-path linker atoms") \
    X(MotifGeo_TerminalCapVol,      DESC_CATEGORY_STERIC,     "Mean vdW volume of degree-1 terminal cap atoms") \
    X(MotifGeo_BranchPtPol,         DESC_CATEGORY_PROPERTIES, "Mean Ertl TPSA of degree>=3 branching hub atoms") \
    X(MotifGeo_BranchPtLipo,        DESC_CATEGORY_PROPERTIES, "Mean Crippen LogP of degree>=3 branching hub atoms") \
    X(MotifGeo_BranchPtSp3Frac,     DESC_CATEGORY_STERIC,     "Sp3 tetrahedral fraction of degree>=3 branching hubs") \
    X(MotifGeo_HBondTriad_Dens,     DESC_CATEGORY_PROPERTIES, "Density of contiguous D-A-D / A-D-A H-bond hinge triads") \
    X(MotifGeo_AmidePlanarFrac,     DESC_CATEGORY_PROPERTIES, "Fraction of non-aromatic carbonyls conjugated to N/O") \
    X(MotifGeo_HalAromVsAliph,      DESC_CATEGORY_ELECTRONIC, "Aromatic-attached fraction of halogen atoms vs aliphatic") \
    /* 5. SpecMoment_ (16) */ \
    X(SpecMom_Rayleigh_EWG,         DESC_CATEGORY_ELECTRONIC, "Normalized Laplacian Rayleigh smoothness of Taft EWG field") \
    X(SpecMom_Rayleigh_Vol,         DESC_CATEGORY_STERIC,     "Normalized Laplacian Rayleigh smoothness of vdW volume field") \
    X(SpecMom_Rayleigh_Rad,         DESC_CATEGORY_STERIC,     "Normalized Laplacian Rayleigh smoothness of radial depth") \
    X(SpecMom_Freq_Lipo,            DESC_CATEGORY_PROPERTIES, "Spectral frequency centroid ||L^2 x||/||Lx|| of LogP field") \
    X(SpecMom_Freq_EWG,             DESC_CATEGORY_ELECTRONIC, "Spectral frequency centroid ||L^2 x||/||Lx|| of EWG field") \
    X(SpecMom_Freq_Vol,             DESC_CATEGORY_STERIC,     "Spectral frequency centroid ||L^2 x||/||Lx|| of vdW volume field") \
    X(SpecMom_Freq_Rad,             DESC_CATEGORY_STERIC,     "Spectral frequency centroid ||L^2 x||/||Lx|| of radial depth") \
    X(SpecMom_GradCos_LipoTPSA,     DESC_CATEGORY_PROPERTIES, "Covalent bond-gradient cosine between LogP and TPSA fields") \
    X(SpecMom_GradCos_QVol,         DESC_CATEGORY_ELECTRONIC, "Covalent bond-gradient cosine between charge and vdW volume") \
    X(SpecMom_GradCos_LipoQ,        DESC_CATEGORY_PROPERTIES, "Covalent bond-gradient cosine between LogP and charge fields") \
    X(SpecMom_GradCos_EwgVol,       DESC_CATEGORY_ELECTRONIC, "Covalent bond-gradient cosine between EWG and vdW volume") \
    X(SpecMom_GradCos_LipoRad,      DESC_CATEGORY_PROPERTIES, "Covalent bond-gradient cosine between LogP and radial depth") \
    X(SpecMom_GradCos_PolRad,       DESC_CATEGORY_PROPERTIES, "Covalent bond-gradient cosine between TPSA and radial depth") \
    X(SpecMom_GradCos_EwgRad,       DESC_CATEGORY_ELECTRONIC, "Covalent bond-gradient cosine between Taft EWG and radial depth") \
    X(SpecMom_GradCos_VolRad,       DESC_CATEGORY_STERIC,     "Covalent bond-gradient cosine between vdW volume and radial depth") \
    X(SpecMom_GradCos_LipoEwg,      DESC_CATEGORY_PROPERTIES, "Covalent bond-gradient cosine between LogP and Taft EWG fields") \
    /* 6. GraphDyn_ (16) */ \
    X(GraphDyn_ShellPeakFrac,       DESC_CATEGORY_STERIC,     "Normalized graph distance where atom-pair histogram peaks") \
    X(GraphDyn_DistGini,            DESC_CATEGORY_STERIC,     "Gini inequality of shortest-path distance histogram") \
    X(GraphDyn_ShellSkew,           DESC_CATEGORY_STERIC,     "Skewness of shortest-path atom-pair distance histogram") \
    X(GraphDyn_EccCV,               DESC_CATEGORY_STERIC,     "Coefficient of variation of atomic graph eccentricities") \
    X(GraphDyn_DegAssort_Weighted,  DESC_CATEGORY_STERIC,     "Bond-order weighted degree assortativity across covalent edges") \
    X(GraphDyn_LipoAssort,          DESC_CATEGORY_PROPERTIES, "Edge-level Pearson assortativity of atomic Crippen LogP") \
    X(GraphDyn_PolAssort,           DESC_CATEGORY_PROPERTIES, "Edge-level Pearson assortativity of atomic Ertl TPSA") \
    X(GraphDyn_EwgAssort,           DESC_CATEGORY_ELECTRONIC, "Edge-level Pearson assortativity of Taft EWG strength") \
    X(GraphDyn_RingAssort,          DESC_CATEGORY_STERIC,     "Edge-level Pearson assortativity of ring membership indicator") \
    X(GraphDyn_LeafParentDegMean,   DESC_CATEGORY_STERIC,     "Mean heavy-atom degree of parent atoms attached to leaves") \
    X(GraphDyn_LeafParentPol,       DESC_CATEGORY_PROPERTIES, "Mean Ertl TPSA of parent atoms attached to degree-1 leaves") \
    X(GraphDyn_LeafParentLipo,      DESC_CATEGORY_PROPERTIES, "Mean Crippen LogP of parent atoms attached to degree-1 leaves") \
    X(GraphDyn_ArticFrac,           DESC_CATEGORY_STERIC,     "Fraction of heavy atoms that are Tarjan articulation cut-vertices") \
    X(GraphDyn_ArticPolFrac,        DESC_CATEGORY_PROPERTIES, "Polar fraction of Tarjan articulation cut-vertex pivots") \
    X(GraphDyn_ArticLipoDiff,       DESC_CATEGORY_PROPERTIES, "Mean LogP of Tarjan articulation pivots minus non-articulation atoms") \
    X(GraphDyn_ArticRadMean,        DESC_CATEGORY_STERIC,     "Mean normalized radial depth of Tarjan articulation cut-vertices")

#define DEFINE_QF2_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QF2_##key, value); \
}
QSAR_FRONTIER2_LIST(DEFINE_QF2_FN)

void descriptors_register_qsar_frontier2(void) {
#define DEFINE_QF2_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_FRONTIER2_LIST(DEFINE_QF2_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_FRONTIER2_DESCRIPTORS,
                   "Missing QSAR frontier2 descriptor definition");
    for (int i = 0; i < NUM_QSAR_FRONTIER2_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
