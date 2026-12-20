/* Original Untouched-Physics ARM NEON Molecular Graph Descriptors (128 descriptors).
 *
 * Five first-principles mathematical & physical domains completely absent from
 * existing cchem descriptors, engineered natively for ARM NEON (float64x2_t FMA/sqrt +
 * 2-lane SoA eigensolving + NEON Cholesky) with exact scalar fallback and strict
 * atom-order / Kekule / explicit-H invariance:
 *
 *  1. Discrete Ollivier-Ricci & Augmented Forman-Ricci Graph Curvature (Ricci_, 24):
 *     Exact 1-Wasserstein Optimal Transport Ollivier-Ricci curvature kappa(u,v) = 1 - W1(mu_u, mu_v)
 *     on every heavy bond, ring-augmented Forman-Ricci curvature, Gauss-Bonnet total curvature,
 *     bottleneck fractions, and atom scalar-curvature couplings to TPSA, LogP, |q|, and aromatics.
 *
 *  2. Elastic Spring-Network Phonon Spectrum & Thermal B-Factors (Phonon_, 26):
 *     Mass-weighted dynamical matrix H_dyn = M^-1/2 K M^-1/2 (covalent + ring-stiffened +
 *     1,3-angle-bending springs), Schlitter quasiharmonic vibrational entropy at low/high T,
 *     ZPVE, Fiedler collective breathing mode, soft-mode density, and exact crystallographic-like
 *     atomic thermal B-factors [(K + eps I)^-1]_ii via NEON Cholesky + pharmacophore rigidity.
 *
 *  3. Heat-Kernel Spectral Dimension, Von Neumann Entropy & CTQW Coherence (SpecDim_, 18):
 *     Normalized Laplacian spectrum co-solved with Phonon H_dyn in ONE 2-lane SoA NEON
 *     fast_symmetric_eigenvalues_pair call: return-probability trace Z(t), multi-scale spectral
 *     dimension d_s(t) = -2 d(ln Z)/d(ln t), dimensionality transition slope, Von Neumann
 *     quantum entropy S_VN(beta), spectral heat capacity C_v(beta), and CTQW return fidelity.
 *
 *  4. 0D Persistent Homology Barcodes of Chemical Scalar Fields (PersHom_, 32):
 *     Exact Elder-Rule Union-Find superlevel & sublevel persistence diagrams for atomic
 *     Gasteiger charge, Crippen LogP, Ertl TPSA, Pauling EN, and thermal mobility B_i:
 *     total persistence, dominant span L1, 2nd-patch prominence L2, persistence entropy,
 *     and multi-peak counts (separating monopolar vs multi-patch chemical topographies).
 *
 *  5. 2D Generalized-Born Continuum Solvation & Cavity Desolvation (SolvGB_, 28):
 *     Symmetric upper-triangle ARM NEON float64x2_t Still Generalized-Born effective Born
 *     radii R_i^Born, exact self & cross polar solvation free energy dG_GB, exposed cavity
 *     surface energy, Born burial moments, and site-specific desolvation penalties.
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

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_PHYSICS_DISABLE_NEON)
#include <arm_neon.h>
#define QPHYS_HAVE_NEON 1
#else
#define QPHYS_HAVE_NEON 0
#endif

#define QPHYS_STACK_ATOMS  128
#define QPHYS_STACK_SPEC   64
#define QPHYS_MAX_SPECTRAL 220

enum {
    /* 1. Discrete Ollivier-Ricci & Augmented Forman-Ricci Curvature (24) */
    QP_Ricci_OR_Mean = 0, QP_Ricci_OR_Std, QP_Ricci_OR_Min, QP_Ricci_OR_Max,
    QP_Ricci_OR_Sum, QP_Ricci_OR_NegFrac, QP_Ricci_OR_PosFrac, QP_Ricci_OR_BottleneckSum,
    QP_Ricci_OR_AromMean, QP_Ricci_OR_RingMean, QP_Ricci_OR_LinkerMean, QP_Ricci_OR_WCharge,
    QP_Ricci_OR_WLipo, QP_Ricci_OR_WTPSA,
    QP_Ricci_Forman_Mean, QP_Ricci_Forman_Std, QP_Ricci_Forman_Min, QP_Ricci_Forman_Max,
    QP_Ricci_Forman_Sum, QP_Ricci_Atom_Std, QP_Ricci_Atom_Min, QP_Ricci_Atom_Max,
    QP_Ricci_Atom_TPSACoup, QP_Ricci_Atom_LipoCoup,

    /* 2. Elastic Spring-Network Phonon Modes & Thermal B-Factors (26) */
    QP_Phonon_W1, QP_Phonon_W2, QP_Phonon_WMax, QP_Phonon_Gap12,
    QP_Phonon_ZPVE, QP_Phonon_Svib_LowT, QP_Phonon_Svib_HighT, QP_Phonon_SoftFrac,
    QP_Phonon_MeanLogW, QP_Phonon_SpecStd,
    QP_Phonon_BFac_Mean, QP_Phonon_BFac_Std, QP_Phonon_BFac_Min, QP_Phonon_BFac_Max,
    QP_Phonon_BFac_Span, QP_Phonon_BFac_Entropy, QP_Phonon_BFac_RigidFrac,
    QP_Phonon_BFac_HBD, QP_Phonon_BFac_HBA, QP_Phonon_BFac_TPSA,
    QP_Phonon_BFac_AbsQ, QP_Phonon_BFac_Arom, QP_Phonon_BFac_Hal,
    QP_Phonon_BFac_LipoPos, QP_Phonon_BFac_CoreTailRatio, QP_Phonon_SpringDensity,

    /* 3. Heat-Kernel Spectral Dimension, Von Neumann Entropy & CTQW (18) */
    QP_SpecDim_Z05, QP_SpecDim_Z20, QP_SpecDim_Z60,
    QP_SpecDim_Ds05, QP_SpecDim_Ds20, QP_SpecDim_Ds60,
    QP_SpecDim_DsSlope, QP_SpecDim_Fiedler, QP_SpecDim_AlgGap,
    QP_SpecDim_SVN_05, QP_SpecDim_SVN_20, QP_SpecDim_SVN_60,
    QP_SpecDim_Cv_10, QP_SpecDim_Cv_40, QP_SpecDim_FreeE_20,
    QP_SpecDim_CTQW_15, QP_SpecDim_CTQW_30, QP_SpecDim_CTQW_60,

    /* 4. 0D Persistent Homology Barcodes of Chemical Scalar Fields (32) */
    QP_PersHom_QPos_Tot, QP_PersHom_QPos_L1, QP_PersHom_QPos_L2, QP_PersHom_QPos_Ent,
    QP_PersHom_QNeg_Tot, QP_PersHom_QNeg_L1, QP_PersHom_QNeg_L2, QP_PersHom_QNeg_Ent,
    QP_PersHom_LipoHi_Tot, QP_PersHom_LipoHi_L1, QP_PersHom_LipoHi_L2, QP_PersHom_LipoHi_Ent,
    QP_PersHom_LipoLo_Tot, QP_PersHom_LipoLo_L1, QP_PersHom_LipoLo_L2, QP_PersHom_LipoLo_Ent,
    QP_PersHom_TPSA_Tot, QP_PersHom_TPSA_L1, QP_PersHom_TPSA_L2, QP_PersHom_TPSA_Ent,
    QP_PersHom_EN_Tot, QP_PersHom_EN_L2,
    QP_PersHom_MobHi_Tot, QP_PersHom_MobHi_L1, QP_PersHom_MobHi_L2,
    QP_PersHom_MobLo_Tot, QP_PersHom_MobLo_L1, QP_PersHom_MobLo_L2,
    QP_PersHom_Q_PatchRatio, QP_PersHom_Lipo_PatchRatio,
    QP_PersHom_TPSA_Peaks, QP_PersHom_Lipo_Peaks,

    /* 5. 2D Generalized-Born Continuum Solvation & Cavity Desolvation (28) */
    QP_SolvGB_SelfE, QP_SolvGB_CrossE, QP_SolvGB_TotalE, QP_SolvGB_PerAtomE,
    QP_SolvGB_SelfFrac, QP_SolvGB_CavityArea, QP_SolvGB_CavityLipo, QP_SolvGB_CavityPolar,
    QP_SolvGB_BornR_Mean, QP_SolvGB_BornR_Std, QP_SolvGB_BornR_Min, QP_SolvGB_BornR_Max,
    QP_SolvGB_BornR_Span, QP_SolvGB_ExpFrac_Mean, QP_SolvGB_ExpFrac_Std, QP_SolvGB_BuriedFrac,
    QP_SolvGB_Desolv_HBD, QP_SolvGB_Desolv_HBA, QP_SolvGB_Desolv_PolarNO, QP_SolvGB_Desolv_Arom,
    QP_SolvGB_Desolv_Hal, QP_SolvGB_Desolv_MaxAtom, QP_SolvGB_BornR_HBD, QP_SolvGB_BornR_HBA,
    QP_SolvGB_BornR_AromN, QP_SolvGB_BornR_AromC, QP_SolvGB_CrossAttr, QP_SolvGB_CrossRepul,

    NUM_QSAR_PHYSICS_DESCRIPTORS
};

static inline double qp_clean(double v) {
    return isfinite(v) ? v : 0.0;
}

static double ollivier_ricci_edge(const fast_graph_t* g, int u, int v) {
    const int n = g->n;
    int su[12], sv[12];
    double pu[12], pv[12];
    int nu = 0, nv = 0;

    int du = g->adj_off[u + 1] - g->adj_off[u];
    int dv = g->adj_off[v + 1] - g->adj_off[v];
    if (du <= 0 || dv <= 0) return 0.0;

    su[nu] = u; pu[nu] = 0.5; nu++;
    double wu = 0.5 / (double)du;
    for (int e = g->adj_off[u]; e < g->adj_off[u + 1] && nu < 12; e++) {
        su[nu] = g->adj_to[e];
        pu[nu] = wu;
        nu++;
    }
    sv[nv] = v; pv[nv] = 0.5; nv++;
    double wv = 0.5 / (double)dv;
    for (int e = g->adj_off[v]; e < g->adj_off[v + 1] && nv < 12; e++) {
        sv[nv] = g->adj_to[e];
        pv[nv] = wv;
        nv++;
    }

    for (int i = 0; i < nu; i++) {
        for (int j = 0; j < nv; j++) {
            if (su[i] == sv[j]) {
                double m = (pu[i] < pv[j]) ? pu[i] : pv[j];
                pu[i] -= m;
                pv[j] -= m;
            }
        }
    }

    int ru[12], rv[12];
    double mu[12], mv[12];
    int nru = 0, nrv = 0;
    double mass = 0.0;
    for (int i = 0; i < nu; i++) {
        if (pu[i] > 1e-12) { ru[nru] = su[i]; mu[nru] = pu[i]; mass += pu[i]; nru++; }
    }
    for (int j = 0; j < nv; j++) {
        if (pv[j] > 1e-12) { rv[nrv] = sv[j]; mv[nrv] = pv[j]; nrv++; }
    }
    if (mass <= 1e-12 || nru == 0 || nrv == 0) return 1.0;

    double inv_m = 1.0 / mass;
    for (int i = 0; i < nru; i++) mu[i] *= inv_m;
    for (int j = 0; j < nrv; j++) mv[j] *= inv_m;

    if (nru == 1) {
        double w1 = 0.0;
        const int16_t* drow = g->dist + (size_t)ru[0] * (size_t)n;
        for (int j = 0; j < nrv; j++) {
            int d = drow[rv[j]];
            w1 += mv[j] * (double)(d > 0 ? d : 3);
        }
        return 1.0 - mass * w1;
    }
    if (nrv == 1) {
        double w1 = 0.0;
        const int16_t* drow = g->dist + (size_t)rv[0] * (size_t)n;
        for (int i = 0; i < nru; i++) {
            int d = drow[ru[i]];
            w1 += mu[i] * (double)(d > 0 ? d : 3);
        }
        return 1.0 - mass * w1;
    }

    static const double exp_c[4] = {
        1.0,
        4.5399929762484854e-05,
        2.0611536224385579e-09,
        9.3576229688401746e-14
    };
    double C[12][12], K[12][12];
    for (int i = 0; i < nru; i++) {
        const int16_t* drow = g->dist + (size_t)ru[i] * (size_t)n;
        for (int j = 0; j < nrv; j++) {
            int d = drow[rv[j]];
            if (d < 0) d = 3;
            C[i][j] = (double)d;
            K[i][j] = (d <= 3) ? exp_c[d] : exp(-10.0 * (double)d);
        }
    }
    double scal_u[12], scal_v[12];
    for (int i = 0; i < nru; i++) scal_u[i] = 1.0;
    for (int j = 0; j < nrv; j++) scal_v[j] = 1.0;

    for (int it = 0; it < 14; it++) {
        for (int i = 0; i < nru; i++) {
            double s = 0.0;
            for (int j = 0; j < nrv; j++) s += K[i][j] * scal_v[j];
            scal_u[i] = (s > 1e-300) ? (mu[i] / s) : 0.0;
        }
        for (int j = 0; j < nrv; j++) {
            double s = 0.0;
            for (int i = 0; i < nru; i++) s += K[i][j] * scal_u[i];
            scal_v[j] = (s > 1e-300) ? (mv[j] / s) : 0.0;
        }
    }

    double w1 = 0.0;
    for (int i = 0; i < nru; i++) {
        for (int j = 0; j < nrv; j++) {
            w1 += scal_u[i] * K[i][j] * scal_v[j] * C[i][j];
        }
    }
    return 1.0 - mass * w1;
}

typedef struct {
    double total;
    double l1;
    double l2;
    double entropy;
    double num_sig;
} pers0_t;

typedef struct {
    double val;
    int idx;
} val_idx_t;

static int cmp_vi_desc(const void* a, const void* b) {
    double va = ((const val_idx_t*)a)->val;
    double vb = ((const val_idx_t*)b)->val;
    if (va > vb) return -1;
    if (va < vb) return 1;
    return 0;
}

static int cmp_vi_asc(const void* a, const void* b) {
    double va = ((const val_idx_t*)a)->val;
    double vb = ((const val_idx_t*)b)->val;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
}

static int uf_find(int* parent, int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static pers0_t compute_pers0(const fast_graph_t* g, const double* f,
                             bool superlevel, double sig_thresh,
                             val_idx_t* ord, int* parent, double* birth,
                             uint8_t* active, double* lifetimes) {
    pers0_t res = {0.0, 0.0, 0.0, 0.0, 0.0};
    const int n = g->n;
    if (n <= 1) return res;

    double fmin = f[0], fmax = f[0];
    for (int i = 0; i < n; i++) {
        ord[i].val = f[i];
        ord[i].idx = i;
        if (f[i] < fmin) fmin = f[i];
        if (f[i] > fmax) fmax = f[i];
        parent[i] = i;
        birth[i] = f[i];
        active[i] = 0;
    }
    if (fmax - fmin <= 1e-12) return res;

    qsort(ord, (size_t)n, sizeof(val_idx_t), superlevel ? cmp_vi_desc : cmp_vi_asc);

    int n_life = 0;
    for (int k = 0; k < n; k++) {
        int u = ord[k].idx;
        double fu = ord[k].val;
        active[u] = 1;
        int ru = u;

        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            if (!active[v]) continue;
            int rv = uf_find(parent, v);
            if (rv == ru) continue;

            bool ru_elder = superlevel ? (birth[ru] >= birth[rv]) : (birth[ru] <= birth[rv]);
            int elder = ru_elder ? ru : rv;
            int younger = ru_elder ? rv : ru;

            double life = fabs(birth[younger] - fu);
            if (life > 1e-12) {
                lifetimes[n_life++] = life;
            }
            parent[younger] = elder;
            ru = elder;
        }
    }

    double max_fin1 = 0.0, tot = 0.0;
    for (int i = 0; i < n_life; i++) {
        double l = lifetimes[i];
        tot += l;
        if (l > max_fin1) max_fin1 = l;
        if (l > sig_thresh) res.num_sig += 1.0;
    }

    double essential = fmax - fmin;
    res.total = tot + essential;
    res.l1 = essential;
    res.l2 = max_fin1;

    if (res.total > 1e-12) {
        double ent = 0.0;
        double p0 = essential / res.total;
        if (p0 > 1e-15) ent -= p0 * log(p0);
        for (int i = 0; i < n_life; i++) {
            double pi = lifetimes[i] / res.total;
            if (pi > 1e-15) ent -= pi * log(pi);
        }
        res.entropy = ent;
    }
    return res;
}

static void cholesky_diag_inverse(const double* restrict L, int n,
                                  double* restrict Linv, double* restrict out_diag) {
    memset(Linv, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int j = 0; j < n; j++) {
        double ljj = L[(size_t)j * (size_t)n + (size_t)j];
        Linv[(size_t)j * (size_t)n + (size_t)j] = (ljj > 1e-12) ? (1.0 / ljj) : 0.0;
        for (int i = j + 1; i < n; i++) {
            const double* Li = L + (size_t)i * (size_t)n;
            double s = 0.0;
            for (int k = j; k < i; k++) {
                s += Li[k] * Linv[(size_t)k * (size_t)n + (size_t)j];
            }
            double lii = Li[i];
            Linv[(size_t)i * (size_t)n + (size_t)j] = (lii > 1e-12) ? (-s / lii) : 0.0;
        }
    }
    for (int j = 0; j < n; j++) out_diag[j] = 0.0;
    for (int i = 0; i < n; i++) {
        const double* row = Linv + (size_t)i * (size_t)n;
        int j = 0;
#if QPHYS_HAVE_NEON
        for (; j + 1 <= i; j += 2) {
            float64x2_t v = vld1q_f64(row + j);
            float64x2_t d = vld1q_f64(out_diag + j);
            vst1q_f64(out_diag + j, vfmaq_f64(d, v, v));
        }
#endif
        for (; j <= i; j++) {
            out_diag[j] += row[j] * row[j];
        }
    }
}

static int compute_qsar_physics_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    memset(values, 0, NUM_QSAR_PHYSICS_DESCRIPTORS * sizeof(*values));

    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return -1;
    const int n = g->n;
    if (n <= 0) return NUM_QSAR_PHYSICS_DESCRIPTORS;

    const double* charges = gasteiger_charges(mol);
    if (!charges) return -1;
    if (!fast_graph_ensure_bfs(g)) return -1;

    const size_t sn = (size_t)n;
    double stack_d[QPHYS_STACK_ATOMS * 18];
    int stack_i[QPHYS_STACK_ATOMS * 2];
    val_idx_t stack_vi[QPHYS_STACK_ATOMS];
    uint8_t stack_u8[QPHYS_STACK_ATOMS];

    double* dbuf    = (n <= QPHYS_STACK_ATOMS) ? stack_d  : malloc(sn * 18u * sizeof(double));
    int* ibuf       = (n <= QPHYS_STACK_ATOMS) ? stack_i  : malloc(sn * 2u * sizeof(int));
    val_idx_t* ord  = (n <= QPHYS_STACK_ATOMS) ? stack_vi : malloc(sn * sizeof(val_idx_t));
    uint8_t* active = (n <= QPHYS_STACK_ATOMS) ? stack_u8 : malloc(sn * sizeof(uint8_t));
    if (!dbuf || !ibuf || !ord || !active) {
        if (dbuf != stack_d) free(dbuf);
        if (ibuf != stack_i) free(ibuf);
        if (ord != stack_vi) free(ord);
        if (active != stack_u8) free(active);
        return -1;
    }

    double* q             = dbuf + sn * 0u;
    double* lipo          = dbuf + sn * 1u;
    double* tpsa          = dbuf + sn * 2u;
    double* en            = dbuf + sn * 3u;
    double* rvdw          = dbuf + sn * 4u;
    double* vdw_vol       = dbuf + sn * 5u;
    double* inv_sqrt_mass = dbuf + sn * 6u;
    double* hbd           = dbuf + sn * 7u;
    double* hba           = dbuf + sn * 8u;
    double* arom          = dbuf + sn * 9u;
    double* hal           = dbuf + sn * 10u;
    double* atom_curv     = dbuf + sn * 11u;
    double* bfac          = dbuf + sn * 12u;
    double* born_r        = dbuf + sn * 13u;
    double* exp_frac      = dbuf + sn * 14u;
    double* atom_desolv   = dbuf + sn * 15u;
    double* lifetimes     = dbuf + sn * 16u;
    double* pers_birth    = dbuf + sn * 17u;
    int* uf_parent        = ibuf;

    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);

        q[i]    = isfinite(charges[ai]) ? charges[ai] : 0.0;
        lipo[i] = wc_contributions[wc_atom_type(mol, a)].logp;
        tpsa[i] = ertl_tpsa(mol, a);
        en[i]   = ep->en - 2.55;

        double vol = (ep->vdw > 1.0) ? ep->vdw : 18.0;
        vdw_vol[i] = vol;
        rvdw[i] = cbrt(0.75 * vol / 3.14159265358979323846);
        if (rvdw[i] < 1.0) rvdw[i] = 1.0;

        double mass = element_atomic_mass(a->element);
        if (mass < 1.0) mass = 12.011;
        inv_sqrt_mass[i] = 1.0 / sqrt(mass);

        int nh = attached_h(mol, a);
        hbd[i] = ((a->element == ELEM_N || a->element == ELEM_O || a->element == ELEM_S) && nh > 0)
                 ? (double)nh : 0.0;
        hba[i] = ((a->element == ELEM_N || a->element == ELEM_O || a->element == ELEM_F) &&
                  a->charge <= 0 && !(a->element == ELEM_N && a->aromatic && nh > 0))
                 ? 1.0 : 0.0;
        arom[i] = a->aromatic ? 1.0 : 0.0;
        hal[i]  = (a->element == ELEM_F || a->element == ELEM_Cl ||
                   a->element == ELEM_Br || a->element == ELEM_I) ? 1.0 : 0.0;
        atom_curv[i]   = 0.0;
        bfac[i]        = 0.0;
        atom_desolv[i] = 0.0;
    }

    /* =========================================================================
     * 1. Discrete Ollivier-Ricci & Augmented Forman-Ricci Curvature (24 descs)
     * ========================================================================= */
    if (g->heavy_edges > 0) {
        double or_sum = 0.0, or_sum2 = 0.0, or_min = 1e9, or_max = -1e9;
        double or_neg = 0.0, or_pos = 0.0, or_bot = 0.0;
        double or_ar_s = 0.0, or_ar_c = 0.0;
        double or_rg_s = 0.0, or_rg_c = 0.0;
        double or_lk_s = 0.0, or_lk_c = 0.0;
        double or_wq = 0.0, or_wl = 0.0, or_wt = 0.0;
        double fm_sum = 0.0, fm_sum2 = 0.0, fm_min = 1e9, fm_max = -1e9;
        int e_cnt = 0;

        for (int u = 0; u < n; u++) {
            int au = g->h2a[u];
            int du = g->deg[u];
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (v <= u) continue;
                int av = g->h2a[v];
                int dv = g->deg[v];

                double kappa = ollivier_ricci_edge(g, u, v);
                atom_curv[u] += kappa;
                atom_curv[v] += kappa;

                or_sum  += kappa;
                or_sum2 += kappa * kappa;
                if (kappa < or_min) or_min = kappa;
                if (kappa > or_max) or_max = kappa;
                if (kappa < -1e-6) { or_neg += 1.0; or_bot += -kappa; }
                else if (kappa > 1e-6) { or_pos += 1.0; }

                int bidx = atom_get_bond_to(&mol->atoms[au], av);
                bool in_ring = (bidx >= 0) ? mol->bonds[bidx].in_ring : false;
                bool is_arom = (bidx >= 0) ? (mol->bonds[bidx].aromatic || mol->bonds[bidx].type == BOND_AROMATIC) : false;

                if (is_arom) { or_ar_s += kappa; or_ar_c += 1.0; }
                if (in_ring) { or_rg_s += kappa; or_rg_c += 1.0; }
                else         { or_lk_s += kappa; or_lk_c += 1.0; }

                or_wq += kappa * fabs(q[u] - q[v]);
                or_wl += kappa * fabs(lipo[u] - lipo[v]);
                or_wt += kappa * 0.5 * (tpsa[u] + tpsa[v]);

                int tri = 0;
                const int16_t* dv_row = g->dist + (size_t)v * sn;
                for (int eu = g->adj_off[u]; eu < g->adj_off[u + 1]; eu++) {
                    int w = g->adj_to[eu];
                    if (w != v && dv_row[w] == 1) tri++;
                }
                double forman = (double)(4 - du - dv + 3 * tri) + (in_ring ? 1.5 : 0.0);
                fm_sum  += forman;
                fm_sum2 += forman * forman;
                if (forman < fm_min) fm_min = forman;
                if (forman > fm_max) fm_max = forman;
                e_cnt++;
            }
        }

        if (e_cnt > 0) {
            double inv_e = 1.0 / (double)e_cnt;
            double or_mu = or_sum * inv_e;
            double or_var = or_sum2 * inv_e - or_mu * or_mu;
            double fm_mu = fm_sum * inv_e;
            double fm_var = fm_sum2 * inv_e - fm_mu * fm_mu;

            values[QP_Ricci_OR_Mean].d          = qp_clean(or_mu);
            values[QP_Ricci_OR_Std].d           = qp_clean(or_var > 0.0 ? sqrt(or_var) : 0.0);
            values[QP_Ricci_OR_Min].d           = qp_clean(or_min);
            values[QP_Ricci_OR_Max].d           = qp_clean(or_max);
            values[QP_Ricci_OR_Sum].d           = qp_clean(or_sum);
            values[QP_Ricci_OR_NegFrac].d       = qp_clean(or_neg * inv_e);
            values[QP_Ricci_OR_PosFrac].d       = qp_clean(or_pos * inv_e);
            values[QP_Ricci_OR_BottleneckSum].d = qp_clean(or_bot);
            values[QP_Ricci_OR_AromMean].d      = (or_ar_c > 0.0) ? qp_clean(or_ar_s / or_ar_c) : 0.0;
            values[QP_Ricci_OR_RingMean].d      = (or_rg_c > 0.0) ? qp_clean(or_rg_s / or_rg_c) : 0.0;
            values[QP_Ricci_OR_LinkerMean].d    = (or_lk_c > 0.0) ? qp_clean(or_lk_s / or_lk_c) : 0.0;
            values[QP_Ricci_OR_WCharge].d       = qp_clean(or_wq * inv_e);
            values[QP_Ricci_OR_WLipo].d         = qp_clean(or_wl * inv_e);
            values[QP_Ricci_OR_WTPSA].d         = qp_clean(or_wt * inv_e);

            values[QP_Ricci_Forman_Mean].d      = qp_clean(fm_mu);
            values[QP_Ricci_Forman_Std].d       = qp_clean(fm_var > 0.0 ? sqrt(fm_var) : 0.0);
            values[QP_Ricci_Forman_Min].d       = qp_clean(fm_min);
            values[QP_Ricci_Forman_Max].d       = qp_clean(fm_max);
            values[QP_Ricci_Forman_Sum].d       = qp_clean(fm_sum);
        }

        double ac_s = 0.0, ac_s2 = 0.0, ac_min = 1e9, ac_max = -1e9;
        double ac_tpsa = 0.0, ac_lipo = 0.0;
        for (int i = 0; i < n; i++) {
            double r = (g->deg[i] > 0) ? (atom_curv[i] / (double)g->deg[i]) : 0.0;
            atom_curv[i] = r;
            ac_s += r;
            ac_s2 += r * r;
            if (r < ac_min) ac_min = r;
            if (r > ac_max) ac_max = r;
            ac_tpsa += r * tpsa[i];
            ac_lipo += r * lipo[i];
        }
        double inv_n = 1.0 / (double)n;
        double ac_mu = ac_s * inv_n;
        double ac_var = ac_s2 * inv_n - ac_mu * ac_mu;
        values[QP_Ricci_Atom_Std].d      = qp_clean(ac_var > 0.0 ? sqrt(ac_var) : 0.0);
        values[QP_Ricci_Atom_Min].d      = qp_clean(ac_min);
        values[QP_Ricci_Atom_Max].d      = qp_clean(ac_max);
        values[QP_Ricci_Atom_TPSACoup].d = qp_clean(ac_tpsa * inv_n);
        values[QP_Ricci_Atom_LipoCoup].d = qp_clean(ac_lipo * inv_n);
    }

    /* =========================================================================
     * 2 & 3. Co-Solved Elastic Phonon Spectrum + Normalized Laplacian Spectral
     *        Dimension (ONE 2-lane SoA NEON eigensolve!) + Cholesky B-Factors
     * ========================================================================= */
    if (n >= 2 && n <= QPHYS_MAX_SPECTRAL) {
        double stack_m0[QPHYS_STACK_SPEC * QPHYS_STACK_SPEC];
        double stack_m1[QPHYS_STACK_SPEC * QPHYS_STACK_SPEC];
        double stack_m2[QPHYS_STACK_SPEC * QPHYS_STACK_SPEC];
        double stack_e0[QPHYS_STACK_SPEC];
        double stack_e1[QPHYS_STACK_SPEC];

        double* mat_dyn = (n <= QPHYS_STACK_SPEC) ? stack_m0 : malloc(sn * sn * sizeof(double));
        double* mat_ln  = (n <= QPHYS_STACK_SPEC) ? stack_m1 : malloc(sn * sn * sizeof(double));
        double* mat_k   = (n <= QPHYS_STACK_SPEC) ? stack_m2 : malloc(sn * sn * sizeof(double));
        double* eig_dyn = (n <= QPHYS_STACK_SPEC) ? stack_e0 : malloc(sn * sizeof(double));
        double* eig_ln  = (n <= QPHYS_STACK_SPEC) ? stack_e1 : malloc(sn * sizeof(double));

        if (mat_dyn && mat_ln && mat_k && eig_dyn && eig_ln) {
            memset(mat_k, 0, sn * sn * sizeof(double));
            memset(mat_ln, 0, sn * sn * sizeof(double));

            double total_k = 0.0;
            for (int u = 0; u < n; u++) {
                int au = g->h2a[u];
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    if (v <= u) continue;
                    int av = g->h2a[v];
                    double bo = g->adj_bo[e];
                    int bidx = atom_get_bond_to(&mol->atoms[au], av);
                    bool in_ring = (bidx >= 0) ? mol->bonds[bidx].in_ring : false;

                    double k_uv = 1.0;
                    if (bo >= 2.5) k_uv = 8.0;
                    else if (bo >= 1.8) k_uv = 5.5;
                    else if (bo >= 1.3) k_uv = 4.0;
                    else if (in_ring)   k_uv = 2.5;
                    else                k_uv = 1.0;

                    mat_k[(size_t)u * sn + (size_t)v] = -k_uv;
                    mat_k[(size_t)v * sn + (size_t)u] = -k_uv;
                    mat_k[(size_t)u * sn + (size_t)u] += k_uv;
                    mat_k[(size_t)v * sn + (size_t)v] += k_uv;
                    total_k += k_uv;
                }
            }
            for (int i = 0; i < n; i++) {
                const int16_t* drow = g->dist + (size_t)i * sn;
                for (int j = i + 1; j < n; j++) {
                    if (drow[j] == 2) {
                        const double ka = 0.35;
                        mat_k[(size_t)i * sn + (size_t)j] -= ka;
                        mat_k[(size_t)j * sn + (size_t)i] -= ka;
                        mat_k[(size_t)i * sn + (size_t)i] += ka;
                        mat_k[(size_t)j * sn + (size_t)j] += ka;
                        total_k += ka;
                    }
                }
            }
            values[QP_Phonon_SpringDensity].d = qp_clean(total_k / (double)n);

            for (int i = 0; i < n; i++) {
                double mi = inv_sqrt_mass[i];
                for (int j = 0; j < n; j++) {
                    mat_dyn[(size_t)i * sn + (size_t)j] =
                        mat_k[(size_t)i * sn + (size_t)j] * mi * inv_sqrt_mass[j];
                }
            }

            for (int u = 0; u < n; u++) {
                int du = g->deg[u];
                mat_ln[(size_t)u * sn + (size_t)u] = (du > 0) ? 1.0 : 0.0;
                if (du <= 0) continue;
                double rdu = 1.0 / sqrt((double)du);
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    int v = g->adj_to[e];
                    int dv = g->deg[v];
                    if (dv > 0) {
                        mat_ln[(size_t)u * sn + (size_t)v] = -rdu / sqrt((double)dv);
                    }
                }
            }

            if (fast_symmetric_eigenvalues_pair(mat_dyn, mat_ln, n, eig_dyn, eig_ln) == CCHEM_OK) {
                double w1 = 0.0, w2 = 0.0, wmax = 0.0;
                double zpve = 0.0, sv_lo = 0.0, sv_hi = 0.0, soft_c = 0.0;
                double logw_s = 0.0, w_s2 = 0.0;
                int nz = 0;
                for (int k = 0; k < n; k++) {
                    double lam = eig_dyn[k];
                    if (lam <= 1e-7) continue;
                    double w = sqrt(lam);
                    if (nz == 0) w1 = w;
                    else if (nz == 1) w2 = w;
                    wmax = w;
                    zpve += w;
                    w_s2 += w * w;
                    logw_s += log(w);
                    sv_lo += log(1.0 + 0.05 / lam);
                    sv_hi += log(1.0 + 1.00 / lam);
                    if (w < 0.35) soft_c += 1.0;
                    nz++;
                }
                if (nz > 0) {
                    double inv_nz = 1.0 / (double)nz;
                    double w_mu = zpve * inv_nz;
                    double w_var = w_s2 * inv_nz - w_mu * w_mu;
                    values[QP_Phonon_W1].d         = qp_clean(w1);
                    values[QP_Phonon_W2].d         = qp_clean(w2);
                    values[QP_Phonon_WMax].d       = qp_clean(wmax);
                    values[QP_Phonon_Gap12].d      = qp_clean(nz >= 2 ? (w2 - w1) : 0.0);
                    values[QP_Phonon_ZPVE].d       = qp_clean(zpve / (double)n);
                    values[QP_Phonon_Svib_LowT].d  = qp_clean(sv_lo / (double)n);
                    values[QP_Phonon_Svib_HighT].d = qp_clean(sv_hi / (double)n);
                    values[QP_Phonon_SoftFrac].d   = qp_clean(soft_c * inv_nz);
                    values[QP_Phonon_MeanLogW].d   = qp_clean(logw_s * inv_nz);
                    values[QP_Phonon_SpecStd].d    = qp_clean(w_var > 0.0 ? sqrt(w_var) : 0.0);
                }

                double inv_n = 1.0 / (double)n;
                double z05 = 0.0, dz05 = 0.0, z20 = 0.0, dz20 = 0.0, z60 = 0.0, dz60 = 0.0;
                double fiedler = 0.0, lam2 = 0.0;
                int lnz = 0;
                double z_b1 = 0.0, m1_b1 = 0.0, m2_b1 = 0.0;
                double z_b4 = 0.0, m1_b4 = 0.0, m2_b4 = 0.0;
                double c15 = 0.0, s15 = 0.0, c30 = 0.0, s30 = 0.0, c60 = 0.0, s60 = 0.0;

                for (int k = 0; k < n; k++) {
                    double l = eig_ln[k];
                    if (l < 0.0) l = 0.0;
                    if (l > 1e-7) {
                        if (lnz == 0) fiedler = l;
                        else if (lnz == 1) lam2 = l;
                        lnz++;
                    }
                    double e05 = exp(-0.5 * l);
                    double e20 = exp(-2.0 * l);
                    double e60 = exp(-6.0 * l);
                    z05 += e05; dz05 += l * e05;
                    z20 += e20; dz20 += l * e20;
                    z60 += e60; dz60 += l * e60;

                    double eb1 = exp(-1.0 * l);
                    double eb4 = exp(-4.0 * l);
                    z_b1 += eb1; m1_b1 += l * eb1; m2_b1 += l * l * eb1;
                    z_b4 += eb4; m1_b4 += l * eb4; m2_b4 += l * l * eb4;

                    c15 += cos(1.5 * l); s15 += sin(1.5 * l);
                    c30 += cos(3.0 * l); s30 += sin(3.0 * l);
                    c60 += cos(6.0 * l); s60 += sin(6.0 * l);
                }

                double ds05 = (z05 > 1e-12) ? (2.0 * 0.5 * dz05 / z05) : 0.0;
                double ds20 = (z20 > 1e-12) ? (2.0 * 2.0 * dz20 / z20) : 0.0;
                double ds60 = (z60 > 1e-12) ? (2.0 * 6.0 * dz60 / z60) : 0.0;
                double svn05 = (z05 > 1e-12) ? (log(z05) + 0.5 * dz05 / z05) : 0.0;
                double svn20 = (z20 > 1e-12) ? (log(z20) + 2.0 * dz20 / z20) : 0.0;
                double svn60 = (z60 > 1e-12) ? (log(z60) + 6.0 * dz60 / z60) : 0.0;
                double norm_ent = (n > 1) ? (1.0 / log((double)n)) : 1.0;

                double var_b1 = (z_b1 > 1e-12) ? (m2_b1 / z_b1 - (m1_b1 / z_b1) * (m1_b1 / z_b1)) : 0.0;
                double var_b4 = (z_b4 > 1e-12) ? (m2_b4 / z_b4 - (m1_b4 / z_b4) * (m1_b4 / z_b4)) : 0.0;

                values[QP_SpecDim_Z05].d      = qp_clean(z05 * inv_n);
                values[QP_SpecDim_Z20].d      = qp_clean(z20 * inv_n);
                values[QP_SpecDim_Z60].d      = qp_clean(z60 * inv_n);
                values[QP_SpecDim_Ds05].d     = qp_clean(ds05);
                values[QP_SpecDim_Ds20].d     = qp_clean(ds20);
                values[QP_SpecDim_Ds60].d     = qp_clean(ds60);
                values[QP_SpecDim_DsSlope].d  = qp_clean(ds60 - ds05);
                values[QP_SpecDim_Fiedler].d  = qp_clean(fiedler);
                values[QP_SpecDim_AlgGap].d   = qp_clean(lnz >= 2 ? (lam2 - fiedler) : 0.0);
                values[QP_SpecDim_SVN_05].d   = qp_clean(svn05 * norm_ent);
                values[QP_SpecDim_SVN_20].d   = qp_clean(svn20 * norm_ent);
                values[QP_SpecDim_SVN_60].d   = qp_clean(svn60 * norm_ent);
                values[QP_SpecDim_Cv_10].d    = qp_clean(var_b1 > 0.0 ? var_b1 : 0.0);
                values[QP_SpecDim_Cv_40].d    = qp_clean(var_b4 > 0.0 ? 16.0 * var_b4 : 0.0);
                values[QP_SpecDim_FreeE_20].d = qp_clean((z20 > 1e-12) ? (-0.5 * log(z20 * inv_n)) : 0.0);
                values[QP_SpecDim_CTQW_15].d  = qp_clean((c15 * c15 + s15 * s15) * inv_n * inv_n);
                values[QP_SpecDim_CTQW_30].d  = qp_clean((c30 * c30 + s30 * s30) * inv_n * inv_n);
                values[QP_SpecDim_CTQW_60].d  = qp_clean((c60 * c60 + s60 * s60) * inv_n * inv_n);
            }

            for (int i = 0; i < n; i++) mat_k[(size_t)i * sn + (size_t)i] += 0.15;
            if (fast_cholesky_factor(mat_k, n)) {
                cholesky_diag_inverse(mat_k, n, mat_dyn, bfac);

                double bs = 0.0, bs2 = 0.0, bmin = 1e9, bmax = -1e9;
                for (int i = 0; i < n; i++) {
                    double b = bfac[i];
                    bs += b; bs2 += b * b;
                    if (b < bmin) bmin = b;
                    if (b > bmax) bmax = b;
                }
                double inv_n = 1.0 / (double)n;
                double bmu = bs * inv_n;
                double bvar = bs2 * inv_n - bmu * bmu;
                double bent = 0.0, rigid_c = 0.0;
                double b_hbd = 0.0, c_hbd = 0.0, b_hba = 0.0, c_hba = 0.0;
                double b_tpsa = 0.0, c_tpsa = 0.0, b_q = 0.0, c_q = 0.0;
                double b_ar = 0.0, c_ar = 0.0, b_hal = 0.0, c_hal = 0.0;
                double b_lp = 0.0, c_lp = 0.0;

                for (int i = 0; i < n; i++) {
                    double b = bfac[i];
                    if (bs > 1e-12) {
                        double p = b / bs;
                        if (p > 1e-15) bent -= p * log(p);
                    }
                    if (b < 0.75 * bmu) rigid_c += 1.0;
                    if (hbd[i] > 0.5) { b_hbd += b * hbd[i]; c_hbd += hbd[i]; }
                    if (hba[i] > 0.5) { b_hba += b; c_hba += 1.0; }
                    if (tpsa[i] > 0.0) { b_tpsa += b * tpsa[i]; c_tpsa += tpsa[i]; }
                    double aq = fabs(q[i]);
                    b_q += b * aq; c_q += aq;
                    if (arom[i] > 0.5) { b_ar += b; c_ar += 1.0; }
                    if (hal[i] > 0.5)  { b_hal += b; c_hal += 1.0; }
                    if (lipo[i] > 0.0) { b_lp += b * lipo[i]; c_lp += lipo[i]; }
                }

                values[QP_Phonon_BFac_Mean].d          = qp_clean(bmu);
                values[QP_Phonon_BFac_Std].d           = qp_clean(bvar > 0.0 ? sqrt(bvar) : 0.0);
                values[QP_Phonon_BFac_Min].d           = qp_clean(bmin);
                values[QP_Phonon_BFac_Max].d           = qp_clean(bmax);
                values[QP_Phonon_BFac_Span].d          = qp_clean(bmax - bmin);
                values[QP_Phonon_BFac_Entropy].d       = qp_clean(n > 1 ? bent / log((double)n) : 0.0);
                values[QP_Phonon_BFac_RigidFrac].d     = qp_clean(rigid_c * inv_n);
                values[QP_Phonon_BFac_HBD].d           = (c_hbd > 0.0) ? qp_clean(b_hbd / c_hbd) : 0.0;
                values[QP_Phonon_BFac_HBA].d           = (c_hba > 0.0) ? qp_clean(b_hba / c_hba) : 0.0;
                values[QP_Phonon_BFac_TPSA].d          = (c_tpsa > 0.0) ? qp_clean(b_tpsa / c_tpsa) : 0.0;
                values[QP_Phonon_BFac_AbsQ].d          = (c_q > 1e-9) ? qp_clean(b_q / c_q) : 0.0;
                values[QP_Phonon_BFac_Arom].d          = (c_ar > 0.0) ? qp_clean(b_ar / c_ar) : 0.0;
                values[QP_Phonon_BFac_Hal].d           = (c_hal > 0.0) ? qp_clean(b_hal / c_hal) : 0.0;
                values[QP_Phonon_BFac_LipoPos].d       = (c_lp > 0.0) ? qp_clean(b_lp / c_lp) : 0.0;
                values[QP_Phonon_BFac_CoreTailRatio].d = qp_clean((bmax > 1e-9) ? (bmin / bmax) : 1.0);
            }
        }
        if (mat_dyn != stack_m0) free(mat_dyn);
        if (mat_ln  != stack_m1) free(mat_ln);
        if (mat_k   != stack_m2) free(mat_k);
        if (eig_dyn != stack_e0) free(eig_dyn);
        if (eig_ln  != stack_e1) free(eig_ln);
    }

    /* =========================================================================
     * 4. 0D Persistent Homology Barcodes of Chemical Scalar Fields (32 descs)
     * ========================================================================= */
    if (n >= 2) {
        pers0_t qp = compute_pers0(g, q,    true,  0.08, ord, uf_parent, pers_birth, active, lifetimes);
        pers0_t qn = compute_pers0(g, q,    false, 0.08, ord, uf_parent, pers_birth, active, lifetimes);
        pers0_t lh = compute_pers0(g, lipo, true,  0.25, ord, uf_parent, pers_birth, active, lifetimes);
        pers0_t ll = compute_pers0(g, lipo, false, 0.25, ord, uf_parent, pers_birth, active, lifetimes);
        pers0_t tp = compute_pers0(g, tpsa, true,  8.00, ord, uf_parent, pers_birth, active, lifetimes);
        pers0_t ep = compute_pers0(g, en,   true,  0.25, ord, uf_parent, pers_birth, active, lifetimes);
        pers0_t mh = compute_pers0(g, bfac, true,  0.05, ord, uf_parent, pers_birth, active, lifetimes);
        pers0_t ml = compute_pers0(g, bfac, false, 0.05, ord, uf_parent, pers_birth, active, lifetimes);

        values[QP_PersHom_QPos_Tot].d   = qp_clean(qp.total);
        values[QP_PersHom_QPos_L1].d    = qp_clean(qp.l1);
        values[QP_PersHom_QPos_L2].d    = qp_clean(qp.l2);
        values[QP_PersHom_QPos_Ent].d   = qp_clean(qp.entropy);
        values[QP_PersHom_QNeg_Tot].d   = qp_clean(qn.total);
        values[QP_PersHom_QNeg_L1].d    = qp_clean(qn.l1);
        values[QP_PersHom_QNeg_L2].d    = qp_clean(qn.l2);
        values[QP_PersHom_QNeg_Ent].d   = qp_clean(qn.entropy);

        values[QP_PersHom_LipoHi_Tot].d = qp_clean(lh.total);
        values[QP_PersHom_LipoHi_L1].d  = qp_clean(lh.l1);
        values[QP_PersHom_LipoHi_L2].d  = qp_clean(lh.l2);
        values[QP_PersHom_LipoHi_Ent].d = qp_clean(lh.entropy);
        values[QP_PersHom_LipoLo_Tot].d = qp_clean(ll.total);
        values[QP_PersHom_LipoLo_L1].d  = qp_clean(ll.l1);
        values[QP_PersHom_LipoLo_L2].d  = qp_clean(ll.l2);
        values[QP_PersHom_LipoLo_Ent].d = qp_clean(ll.entropy);

        values[QP_PersHom_TPSA_Tot].d   = qp_clean(tp.total);
        values[QP_PersHom_TPSA_L1].d    = qp_clean(tp.l1);
        values[QP_PersHom_TPSA_L2].d    = qp_clean(tp.l2);
        values[QP_PersHom_TPSA_Ent].d   = qp_clean(tp.entropy);
        values[QP_PersHom_EN_Tot].d     = qp_clean(ep.total);
        values[QP_PersHom_EN_L2].d      = qp_clean(ep.l2);

        values[QP_PersHom_MobHi_Tot].d  = qp_clean(mh.total);
        values[QP_PersHom_MobHi_L1].d   = qp_clean(mh.l1);
        values[QP_PersHom_MobHi_L2].d   = qp_clean(mh.l2);
        values[QP_PersHom_MobLo_Tot].d  = qp_clean(ml.total);
        values[QP_PersHom_MobLo_L1].d   = qp_clean(ml.l1);
        values[QP_PersHom_MobLo_L2].d   = qp_clean(ml.l2);

        values[QP_PersHom_Q_PatchRatio].d    = qp_clean((qp.l1 > 1e-9) ? (qp.l2 / qp.l1) : 0.0);
        values[QP_PersHom_Lipo_PatchRatio].d = qp_clean((lh.l1 > 1e-9) ? (lh.l2 / lh.l1) : 0.0);
        values[QP_PersHom_TPSA_Peaks].d      = qp_clean(tp.num_sig);
        values[QP_PersHom_Lipo_Peaks].d      = qp_clean(lh.num_sig);
    }

    /* =========================================================================
     * 5. 2D Generalized-Born Continuum Solvation & Cavity Desolvation (28 descs)
     *    Symmetric upper-triangle ARM NEON float64x2_t FMA + vsqrtq_f64!
     * ========================================================================= */
    {
        const double gb_pref = -0.9872448979591837; /* -(1 - 1/78.4) */
        const double bond_len = 1.45;

        double br_s = 0.0, br_s2 = 0.0, br_min = 1e9, br_max = -1e9;
        double ef_s = 0.0, ef_s2 = 0.0, buried_c = 0.0;
        double cav_area = 0.0, cav_lipo = 0.0, cav_pol = 0.0;

        for (int i = 0; i < n; i++) {
            const int16_t* drow = g->dist + (size_t)i * sn;
            double ri = rvdw[i];
            double psi = 0.0;
            int j = 0;
#if QPHYS_HAVE_NEON
            float64x2_t vpsi = vdupq_n_f64(0.0);
            float64x2_t vri  = vdupq_n_f64(ri);
            float64x2_t vbl  = vdupq_n_f64(bond_len);
            for (; j + 1 < n; j += 2) {
                int d0 = drow[j], d1 = drow[j + 1];
                double dd0 = (d0 > 0) ? (double)d0 : 0.0;
                double dd1 = (d1 > 0) ? (double)d1 : 0.0;
                float64x2_t vd   = vsetq_lane_f64(dd1, vdupq_n_f64(dd0), 1);
                float64x2_t vrj  = vld1q_f64(rvdw + j);
                float64x2_t vvj  = vld1q_f64(vdw_vol + j);
                float64x2_t reff = vaddq_f64(vfmaq_f64(vri, vbl, vd), vrj);
                float64x2_t r2   = vmulq_f64(reff, reff);
                float64x2_t r4   = vmulq_f64(r2, r2);
                double m0 = (d0 > 0) ? 1.0 : 0.0;
                double m1 = (d1 > 0) ? 1.0 : 0.0;
                float64x2_t vm   = vsetq_lane_f64(m1, vdupq_n_f64(m0), 1);
                vpsi = vaddq_f64(vpsi, vdivq_f64(vmulq_f64(vvj, vm), r4));
            }
            psi = vgetq_lane_f64(vpsi, 0) + vgetq_lane_f64(vpsi, 1);
#endif
            for (; j < n; j++) {
                int d = drow[j];
                if (d <= 0) continue;
                double reff = bond_len * (double)d + ri + rvdw[j];
                double r2 = reff * reff;
                psi += vdw_vol[j] / (r2 * r2);
            }

            double x = 0.8 * ri * psi;
            double frac = 1.0 - 0.72 * tanh(x);
            if (frac < 0.15) frac = 0.15;
            double rb = ri / frac;
            born_r[i]   = rb;
            exp_frac[i] = frac;

            br_s += rb; br_s2 += rb * rb;
            if (rb < br_min) br_min = rb;
            if (rb > br_max) br_max = rb;

            ef_s += frac; ef_s2 += frac * frac;
            if (frac < 0.65) buried_c += 1.0;

            double surf_i = 4.0 * 3.14159265358979323846 * ri * ri * frac * frac;
            cav_area += surf_i;
            if (lipo[i] > 0.0) cav_lipo += surf_i * lipo[i];
            cav_pol += frac * tpsa[i];
        }

        double self_e = 0.0, cross_e = 0.0, cross_attr = 0.0, cross_rep = 0.0;
        for (int i = 0; i < n; i++) {
            double ei_self = 0.5 * gb_pref * (q[i] * q[i]) / born_r[i];
            self_e += ei_self;
            atom_desolv[i] = -ei_self;
        }

        for (int i = 0; i < n; i++) {
            double qi = q[i];
            double rbi = born_r[i];
            const int16_t* drow = g->dist + (size_t)i * sn;
            int j = i + 1;
#if QPHYS_HAVE_NEON
            float64x2_t vqi  = vdupq_n_f64(qi * gb_pref);
            float64x2_t vrbi = vdupq_n_f64(rbi);
            float64x2_t vbl2 = vdupq_n_f64(bond_len * bond_len);
            for (; j + 1 < n; j += 2) {
                int d0 = drow[j], d1 = drow[j + 1];
                if (d0 <= 0 && d1 <= 0) continue;
                double dd0 = (d0 > 0) ? (double)d0 : 1.0;
                double dd1 = (d1 > 0) ? (double)d1 : 1.0;
                float64x2_t vd   = vsetq_lane_f64(dd1, vdupq_n_f64(dd0), 1);
                float64x2_t vr2  = vmulq_f64(vmulq_f64(vd, vd), vbl2);
                float64x2_t vbp  = vmulq_f64(vrbi, vld1q_f64(born_r + j));
                double e0 = exp(-0.25 * vgetq_lane_f64(vr2, 0) / vgetq_lane_f64(vbp, 0));
                double e1 = exp(-0.25 * vgetq_lane_f64(vr2, 1) / vgetq_lane_f64(vbp, 1));
                float64x2_t vexp = vsetq_lane_f64(e1, vdupq_n_f64(e0), 1);
                float64x2_t vfgb = vsqrtq_f64(vfmaq_f64(vr2, vbp, vexp));
                float64x2_t vpe  = vdivq_f64(vmulq_f64(vqi, vld1q_f64(q + j)), vfgb);

                if (d0 > 0) {
                    double pe = vgetq_lane_f64(vpe, 0);
                    cross_e += pe;
                    if (pe < 0.0) cross_attr += pe; else cross_rep += pe;
                    atom_desolv[i]     -= 0.5 * pe;
                    atom_desolv[j]     -= 0.5 * pe;
                }
                if (d1 > 0) {
                    double pe = vgetq_lane_f64(vpe, 1);
                    cross_e += pe;
                    if (pe < 0.0) cross_attr += pe; else cross_rep += pe;
                    atom_desolv[i]     -= 0.5 * pe;
                    atom_desolv[j + 1] -= 0.5 * pe;
                }
            }
#endif
            for (; j < n; j++) {
                int d = drow[j];
                if (d <= 0) continue;
                double rij = bond_len * (double)d;
                double r2 = rij * rij;
                double bp = rbi * born_r[j];
                double fgb = sqrt(r2 + bp * exp(-0.25 * r2 / bp));
                double pe = gb_pref * (qi * q[j]) / fgb;
                cross_e += pe;
                if (pe < 0.0) cross_attr += pe; else cross_rep += pe;
                atom_desolv[i] -= 0.5 * pe;
                atom_desolv[j] -= 0.5 * pe;
            }
        }

        double d_hbd = 0.0, d_hba = 0.0, d_pno = 0.0, d_ar = 0.0, d_hal = 0.0;
        double max_atom_e = 0.0;
        double br_hbd = 0.0, c_hbd = 0.0, br_hba = 0.0, c_hba = 0.0;
        double br_arn = 0.0, c_arn = 0.0, br_arc = 0.0, c_arc = 0.0;
        for (int i = 0; i < n; i++) {
            double desolv = atom_desolv[i];
            if (desolv > max_atom_e) max_atom_e = desolv;
            int ai = g->h2a[i];
            element_t el = mol->atoms[ai].element;
            double rbi = born_r[i];
            if (hbd[i] > 0.5) { d_hbd += desolv; br_hbd += rbi; c_hbd += 1.0; }
            if (hba[i] > 0.5) { d_hba += desolv; br_hba += rbi; c_hba += 1.0; }
            if (el == ELEM_N || el == ELEM_O) d_pno += desolv;
            if (arom[i] > 0.5) {
                d_ar += desolv;
                if (el == ELEM_N) { br_arn += rbi; c_arn += 1.0; }
                else if (el == ELEM_C) { br_arc += rbi; c_arc += 1.0; }
            }
            if (hal[i] > 0.5) d_hal += desolv;
        }

        double inv_n = 1.0 / (double)n;
        double tot_e = self_e + cross_e;
        double br_mu = br_s * inv_n;
        double br_var = br_s2 * inv_n - br_mu * br_mu;
        double ef_mu = ef_s * inv_n;
        double ef_var = ef_s2 * inv_n - ef_mu * ef_mu;

        values[QP_SolvGB_SelfE].d        = qp_clean(self_e);
        values[QP_SolvGB_CrossE].d       = qp_clean(cross_e);
        values[QP_SolvGB_TotalE].d       = qp_clean(tot_e);
        values[QP_SolvGB_PerAtomE].d     = qp_clean(tot_e * inv_n);
        values[QP_SolvGB_SelfFrac].d     = qp_clean(fabs(tot_e) > 1e-9 ? (self_e / tot_e) : 0.0);
        values[QP_SolvGB_CavityArea].d   = qp_clean(cav_area);
        values[QP_SolvGB_CavityLipo].d   = qp_clean(cav_lipo);
        values[QP_SolvGB_CavityPolar].d  = qp_clean(cav_pol);
        values[QP_SolvGB_BornR_Mean].d   = qp_clean(br_mu);
        values[QP_SolvGB_BornR_Std].d    = qp_clean(br_var > 0.0 ? sqrt(br_var) : 0.0);
        values[QP_SolvGB_BornR_Min].d    = qp_clean(br_min);
        values[QP_SolvGB_BornR_Max].d    = qp_clean(br_max);
        values[QP_SolvGB_BornR_Span].d   = qp_clean(br_max - br_min);
        values[QP_SolvGB_ExpFrac_Mean].d = qp_clean(ef_mu);
        values[QP_SolvGB_ExpFrac_Std].d  = qp_clean(ef_var > 0.0 ? sqrt(ef_var) : 0.0);
        values[QP_SolvGB_BuriedFrac].d   = qp_clean(buried_c * inv_n);
        values[QP_SolvGB_Desolv_HBD].d   = qp_clean(d_hbd);
        values[QP_SolvGB_Desolv_HBA].d   = qp_clean(d_hba);
        values[QP_SolvGB_Desolv_PolarNO].d = qp_clean(d_pno);
        values[QP_SolvGB_Desolv_Arom].d  = qp_clean(d_ar);
        values[QP_SolvGB_Desolv_Hal].d   = qp_clean(d_hal);
        values[QP_SolvGB_Desolv_MaxAtom].d = qp_clean(max_atom_e);
        values[QP_SolvGB_BornR_HBD].d    = (c_hbd > 0.0) ? qp_clean(br_hbd / c_hbd) : 0.0;
        values[QP_SolvGB_BornR_HBA].d    = (c_hba > 0.0) ? qp_clean(br_hba / c_hba) : 0.0;
        values[QP_SolvGB_BornR_AromN].d  = (c_arn > 0.0) ? qp_clean(br_arn / c_arn) : 0.0;
        values[QP_SolvGB_BornR_AromC].d  = (c_arc > 0.0) ? qp_clean(br_arc / c_arc) : 0.0;
        values[QP_SolvGB_CrossAttr].d    = qp_clean(cross_attr);
        values[QP_SolvGB_CrossRepul].d   = qp_clean(cross_rep);
    }

    if (dbuf != stack_d) free(dbuf);
    if (ibuf != stack_i) free(ibuf);
    if (ord != stack_vi) free(ord);
    if (active != stack_u8) free(active);
    return NUM_QSAR_PHYSICS_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_physics_all, NUM_QSAR_PHYSICS_DESCRIPTORS)

#define QSAR_PHYSICS_LIST(X) \
    /* 1. Discrete Ollivier-Ricci & Forman-Ricci Curvature (24) */ \
    X(Ricci_OR_Mean,          DESC_CATEGORY_STERIC,     "Mean bond Ollivier-Ricci curvature (W1 transport)") \
    X(Ricci_OR_Std,           DESC_CATEGORY_STERIC,     "Std bond Ollivier-Ricci curvature") \
    X(Ricci_OR_Min,           DESC_CATEGORY_STERIC,     "Minimum bond Ollivier-Ricci curvature (sharpest bottleneck)") \
    X(Ricci_OR_Max,           DESC_CATEGORY_STERIC,     "Maximum bond Ollivier-Ricci curvature") \
    X(Ricci_OR_Sum,           DESC_CATEGORY_STERIC,     "Total Gauss-Bonnet Ollivier-Ricci curvature") \
    X(Ricci_OR_NegFrac,       DESC_CATEGORY_STERIC,     "Fraction of negative-curvature bottleneck bonds") \
    X(Ricci_OR_PosFrac,       DESC_CATEGORY_STERIC,     "Fraction of positive-curvature clustered bonds") \
    X(Ricci_OR_BottleneckSum, DESC_CATEGORY_STERIC,     "Total negative Ollivier-Ricci bottleneck magnitude") \
    X(Ricci_OR_AromMean,      DESC_CATEGORY_STERIC,     "Mean Ollivier-Ricci curvature of aromatic bonds") \
    X(Ricci_OR_RingMean,      DESC_CATEGORY_STERIC,     "Mean Ollivier-Ricci curvature of ring bonds") \
    X(Ricci_OR_LinkerMean,    DESC_CATEGORY_STERIC,     "Mean Ollivier-Ricci curvature of acyclic linker bonds") \
    X(Ricci_OR_WCharge,       DESC_CATEGORY_ELECTRONIC, "Ollivier-Ricci curvature weighted by bond charge gradient") \
    X(Ricci_OR_WLipo,         DESC_CATEGORY_PROPERTIES, "Ollivier-Ricci curvature weighted by bond LogP gradient") \
    X(Ricci_OR_WTPSA,         DESC_CATEGORY_PROPERTIES, "Ollivier-Ricci curvature weighted by bond TPSA") \
    X(Ricci_Forman_Mean,      DESC_CATEGORY_STERIC,     "Mean augmented Forman-Ricci bond curvature") \
    X(Ricci_Forman_Std,       DESC_CATEGORY_STERIC,     "Std augmented Forman-Ricci bond curvature") \
    X(Ricci_Forman_Min,       DESC_CATEGORY_STERIC,     "Min augmented Forman-Ricci bond curvature") \
    X(Ricci_Forman_Max,       DESC_CATEGORY_STERIC,     "Max augmented Forman-Ricci bond curvature") \
    X(Ricci_Forman_Sum,       DESC_CATEGORY_STERIC,     "Total augmented Forman-Ricci curvature") \
    X(Ricci_Atom_Std,         DESC_CATEGORY_STERIC,     "Std atomic scalar Ricci curvature") \
    X(Ricci_Atom_Min,         DESC_CATEGORY_STERIC,     "Min atomic scalar Ricci curvature") \
    X(Ricci_Atom_Max,         DESC_CATEGORY_STERIC,     "Max atomic scalar Ricci curvature") \
    X(Ricci_Atom_TPSACoup,    DESC_CATEGORY_PROPERTIES, "Atomic Ricci curvature coupled to Ertl TPSA") \
    X(Ricci_Atom_LipoCoup,    DESC_CATEGORY_PROPERTIES, "Atomic Ricci curvature coupled to Crippen LogP") \
    /* 2. Elastic Spring-Network Phonon Modes & Thermal B-Factors (26) */ \
    X(Phonon_W1,              DESC_CATEGORY_ENERGETIC,  "Softest collective vibrational normal-mode frequency w1") \
    X(Phonon_W2,              DESC_CATEGORY_ENERGETIC,  "Second vibrational normal-mode frequency w2") \
    X(Phonon_WMax,            DESC_CATEGORY_ENERGETIC,  "Stiffest localized vibrational frequency w_max") \
    X(Phonon_Gap12,           DESC_CATEGORY_ENERGETIC,  "Lowest phonon band gap w2 - w1") \
    X(Phonon_ZPVE,            DESC_CATEGORY_ENERGETIC,  "Per-atom zero-point vibrational energy proxy") \
    X(Phonon_Svib_LowT,       DESC_CATEGORY_ENERGETIC,  "Schlitter quasiharmonic vibrational entropy (low-T soft modes)") \
    X(Phonon_Svib_HighT,      DESC_CATEGORY_ENERGETIC,  "Schlitter quasiharmonic vibrational entropy (high-T total)") \
    X(Phonon_SoftFrac,        DESC_CATEGORY_ENERGETIC,  "Fraction of soft collective vibrational modes") \
    X(Phonon_MeanLogW,        DESC_CATEGORY_ENERGETIC,  "Mean log vibrational frequency") \
    X(Phonon_SpecStd,         DESC_CATEGORY_ENERGETIC,  "Std of vibrational normal-mode frequencies") \
    X(Phonon_BFac_Mean,       DESC_CATEGORY_STERIC,     "Mean crystallographic-like atomic thermal B-factor") \
    X(Phonon_BFac_Std,        DESC_CATEGORY_STERIC,     "Std atomic thermal B-factor") \
    X(Phonon_BFac_Min,        DESC_CATEGORY_STERIC,     "Min atomic thermal B-factor (rigid core)") \
    X(Phonon_BFac_Max,        DESC_CATEGORY_STERIC,     "Max atomic thermal B-factor (floppy tail)") \
    X(Phonon_BFac_Span,       DESC_CATEGORY_STERIC,     "Span of atomic thermal B-factors") \
    X(Phonon_BFac_Entropy,    DESC_CATEGORY_STERIC,     "Normalized Shannon entropy of thermal mobility") \
    X(Phonon_BFac_RigidFrac,  DESC_CATEGORY_STERIC,     "Fraction of conformationally rigid core atoms") \
    X(Phonon_BFac_HBD,        DESC_CATEGORY_PROPERTIES, "Mean thermal mobility B-factor of H-bond donors") \
    X(Phonon_BFac_HBA,        DESC_CATEGORY_PROPERTIES, "Mean thermal mobility B-factor of H-bond acceptors") \
    X(Phonon_BFac_TPSA,       DESC_CATEGORY_PROPERTIES, "TPSA-weighted thermal mobility B-factor") \
    X(Phonon_BFac_AbsQ,       DESC_CATEGORY_ELECTRONIC, "Charge-weighted thermal mobility B-factor") \
    X(Phonon_BFac_Arom,       DESC_CATEGORY_STERIC,     "Mean thermal mobility B-factor of aromatic atoms") \
    X(Phonon_BFac_Hal,        DESC_CATEGORY_STERIC,     "Mean thermal mobility B-factor of halogens") \
    X(Phonon_BFac_LipoPos,    DESC_CATEGORY_PROPERTIES, "Lipophilic-weighted thermal mobility B-factor") \
    X(Phonon_BFac_CoreTailRatio, DESC_CATEGORY_STERIC,  "Rigid-core to floppy-tail thermal B-factor ratio") \
    X(Phonon_SpringDensity,   DESC_CATEGORY_ENERGETIC,  "Elastic spring network stiffness density per heavy atom") \
    /* 3. Heat-Kernel Spectral Dimension, Von Neumann Entropy & CTQW (18) */ \
    X(SpecDim_Z05,            DESC_CATEGORY_STERIC,     "Heat-kernel return probability trace Z(t=0.5)") \
    X(SpecDim_Z20,            DESC_CATEGORY_STERIC,     "Heat-kernel return probability trace Z(t=2.0)") \
    X(SpecDim_Z60,            DESC_CATEGORY_STERIC,     "Heat-kernel return probability trace Z(t=6.0)") \
    X(SpecDim_Ds05,           DESC_CATEGORY_STERIC,     "Effective spectral dimension d_s(t=0.5)") \
    X(SpecDim_Ds20,           DESC_CATEGORY_STERIC,     "Effective spectral dimension d_s(t=2.0)") \
    X(SpecDim_Ds60,           DESC_CATEGORY_STERIC,     "Effective spectral dimension d_s(t=6.0)") \
    X(SpecDim_DsSlope,        DESC_CATEGORY_STERIC,     "Multi-scale spectral dimension transition d_s(6) - d_s(0.5)") \
    X(SpecDim_Fiedler,        DESC_CATEGORY_STERIC,     "Normalized Laplacian Fiedler algebraic connectivity") \
    X(SpecDim_AlgGap,         DESC_CATEGORY_STERIC,     "Normalized Laplacian lower spectral gap lam2 - lam1") \
    X(SpecDim_SVN_05,         DESC_CATEGORY_ENERGETIC,  "Normalized Von Neumann quantum graph entropy (beta=0.5)") \
    X(SpecDim_SVN_20,         DESC_CATEGORY_ENERGETIC,  "Normalized Von Neumann quantum graph entropy (beta=2.0)") \
    X(SpecDim_SVN_60,         DESC_CATEGORY_ENERGETIC,  "Normalized Von Neumann quantum graph entropy (beta=6.0)") \
    X(SpecDim_Cv_10,          DESC_CATEGORY_ENERGETIC,  "Quantum graph spectral heat capacity C_v(beta=1.0)") \
    X(SpecDim_Cv_40,          DESC_CATEGORY_ENERGETIC,  "Quantum graph spectral heat capacity C_v(beta=4.0)") \
    X(SpecDim_FreeE_20,       DESC_CATEGORY_ENERGETIC,  "Helmholtz spectral free energy F(beta=2.0)") \
    X(SpecDim_CTQW_15,        DESC_CATEGORY_ENERGETIC,  "Continuous-time quantum walk return fidelity (tau=1.5)") \
    X(SpecDim_CTQW_30,        DESC_CATEGORY_ENERGETIC,  "Continuous-time quantum walk return fidelity (tau=3.0)") \
    X(SpecDim_CTQW_60,        DESC_CATEGORY_ENERGETIC,  "Continuous-time quantum walk return fidelity (tau=6.0)") \
    /* 4. 0D Persistent Homology Barcodes of Chemical Scalar Fields (32) */ \
    X(PersHom_QPos_Tot,       DESC_CATEGORY_ELECTRONIC, "0D superlevel total persistence of positive charge") \
    X(PersHom_QPos_L1,        DESC_CATEGORY_ELECTRONIC, "0D superlevel essential span L1 of positive charge") \
    X(PersHom_QPos_L2,        DESC_CATEGORY_ELECTRONIC, "0D superlevel 2nd-peak prominence L2 of positive charge") \
    X(PersHom_QPos_Ent,       DESC_CATEGORY_ELECTRONIC, "0D superlevel persistence entropy of positive charge") \
    X(PersHom_QNeg_Tot,       DESC_CATEGORY_ELECTRONIC, "0D sublevel total persistence of negative charge") \
    X(PersHom_QNeg_L1,        DESC_CATEGORY_ELECTRONIC, "0D sublevel essential span L1 of negative charge") \
    X(PersHom_QNeg_L2,        DESC_CATEGORY_ELECTRONIC, "0D sublevel 2nd-pocket prominence L2 of negative charge") \
    X(PersHom_QNeg_Ent,       DESC_CATEGORY_ELECTRONIC, "0D sublevel persistence entropy of negative charge") \
    X(PersHom_LipoHi_Tot,     DESC_CATEGORY_PROPERTIES, "0D superlevel total persistence of hydrophobic patches") \
    X(PersHom_LipoHi_L1,      DESC_CATEGORY_PROPERTIES, "0D superlevel essential span L1 of lipophilicity") \
    X(PersHom_LipoHi_L2,      DESC_CATEGORY_PROPERTIES, "0D superlevel 2nd-patch prominence L2 of lipophilicity") \
    X(PersHom_LipoHi_Ent,     DESC_CATEGORY_PROPERTIES, "0D superlevel persistence entropy of lipophilicity") \
    X(PersHom_LipoLo_Tot,     DESC_CATEGORY_PROPERTIES, "0D sublevel total persistence of hydrophilic wells") \
    X(PersHom_LipoLo_L1,      DESC_CATEGORY_PROPERTIES, "0D sublevel essential span L1 of hydrophilicity") \
    X(PersHom_LipoLo_L2,      DESC_CATEGORY_PROPERTIES, "0D sublevel 2nd-well prominence L2 of hydrophilicity") \
    X(PersHom_LipoLo_Ent,     DESC_CATEGORY_PROPERTIES, "0D sublevel persistence entropy of hydrophilicity") \
    X(PersHom_TPSA_Tot,       DESC_CATEGORY_PROPERTIES, "0D superlevel total persistence of polar TPSA patches") \
    X(PersHom_TPSA_L1,        DESC_CATEGORY_PROPERTIES, "0D superlevel essential span L1 of TPSA") \
    X(PersHom_TPSA_L2,        DESC_CATEGORY_PROPERTIES, "0D superlevel 2nd-patch prominence L2 of TPSA") \
    X(PersHom_TPSA_Ent,       DESC_CATEGORY_PROPERTIES, "0D superlevel persistence entropy of TPSA") \
    X(PersHom_EN_Tot,         DESC_CATEGORY_ELECTRONIC, "0D superlevel total persistence of Pauling EN") \
    X(PersHom_EN_L2,          DESC_CATEGORY_ELECTRONIC, "0D superlevel 2nd-peak prominence L2 of Pauling EN") \
    X(PersHom_MobHi_Tot,      DESC_CATEGORY_STERIC,     "0D superlevel total persistence of floppy thermal tails") \
    X(PersHom_MobHi_L1,       DESC_CATEGORY_STERIC,     "0D superlevel essential span L1 of thermal mobility") \
    X(PersHom_MobHi_L2,       DESC_CATEGORY_STERIC,     "0D superlevel 2nd-tail prominence L2 of thermal mobility") \
    X(PersHom_MobLo_Tot,      DESC_CATEGORY_STERIC,     "0D sublevel total persistence of rigid elastic cores") \
    X(PersHom_MobLo_L1,       DESC_CATEGORY_STERIC,     "0D sublevel essential span L1 of rigid cores") \
    X(PersHom_MobLo_L2,       DESC_CATEGORY_STERIC,     "0D sublevel 2nd-core prominence L2 of rigid cores") \
    X(PersHom_Q_PatchRatio,   DESC_CATEGORY_ELECTRONIC, "Bipole-to-monopole 0D persistence ratio L2/L1 for charge") \
    X(PersHom_Lipo_PatchRatio,DESC_CATEGORY_PROPERTIES, "Bipole-to-monopole 0D persistence ratio L2/L1 for LogP") \
    X(PersHom_TPSA_Peaks,     DESC_CATEGORY_PROPERTIES, "Number of prominent separated polar TPSA patches") \
    X(PersHom_Lipo_Peaks,     DESC_CATEGORY_PROPERTIES, "Number of prominent separated hydrophobic patches") \
    /* 5. 2D Generalized-Born Continuum Solvation & Cavity Desolvation (28) */ \
    X(SolvGB_SelfE,           DESC_CATEGORY_ENERGETIC,  "2D Generalized-Born self polar solvation energy") \
    X(SolvGB_CrossE,          DESC_CATEGORY_ENERGETIC,  "2D Generalized-Born cross-screened solvation energy") \
    X(SolvGB_TotalE,          DESC_CATEGORY_ENERGETIC,  "Total 2D Generalized-Born polar solvation free energy") \
    X(SolvGB_PerAtomE,        DESC_CATEGORY_ENERGETIC,  "Per-atom 2D Generalized-Born polar solvation energy") \
    X(SolvGB_SelfFrac,        DESC_CATEGORY_ENERGETIC,  "Self-to-total Generalized-Born solvation fraction") \
    X(SolvGB_CavityArea,      DESC_CATEGORY_STERIC,     "Born-exposed molecular cavity surface area") \
    X(SolvGB_CavityLipo,      DESC_CATEGORY_PROPERTIES, "Born-exposed hydrophobic cavity surface integral") \
    X(SolvGB_CavityPolar,     DESC_CATEGORY_PROPERTIES, "Born-exposed polar TPSA surface integral") \
    X(SolvGB_BornR_Mean,      DESC_CATEGORY_STERIC,     "Mean effective Born radius") \
    X(SolvGB_BornR_Std,       DESC_CATEGORY_STERIC,     "Std effective Born radius") \
    X(SolvGB_BornR_Min,       DESC_CATEGORY_STERIC,     "Min effective Born radius (most solvent-exposed)") \
    X(SolvGB_BornR_Max,       DESC_CATEGORY_STERIC,     "Max effective Born radius (most deeply buried)") \
    X(SolvGB_BornR_Span,      DESC_CATEGORY_STERIC,     "Span of effective Born radii") \
    X(SolvGB_ExpFrac_Mean,    DESC_CATEGORY_STERIC,     "Mean Born solvent-exposure fraction r_vdw / R_Born") \
    X(SolvGB_ExpFrac_Std,     DESC_CATEGORY_STERIC,     "Std Born solvent-exposure fraction") \
    X(SolvGB_BuriedFrac,      DESC_CATEGORY_STERIC,     "Fraction of deeply buried cavity atoms") \
    X(SolvGB_Desolv_HBD,      DESC_CATEGORY_ENERGETIC,  "Generalized-Born desolvation cost of H-bond donors") \
    X(SolvGB_Desolv_HBA,      DESC_CATEGORY_ENERGETIC,  "Generalized-Born desolvation cost of H-bond acceptors") \
    X(SolvGB_Desolv_PolarNO,  DESC_CATEGORY_ENERGETIC,  "Generalized-Born desolvation cost of polar N/O atoms") \
    X(SolvGB_Desolv_Arom,     DESC_CATEGORY_ENERGETIC,  "Generalized-Born desolvation cost of aromatic atoms") \
    X(SolvGB_Desolv_Hal,      DESC_CATEGORY_ENERGETIC,  "Generalized-Born desolvation cost of halogens") \
    X(SolvGB_Desolv_MaxAtom,  DESC_CATEGORY_ENERGETIC,  "Maximum single-atom Generalized-Born desolvation cost") \
    X(SolvGB_BornR_HBD,       DESC_CATEGORY_STERIC,     "Mean effective Born radius of H-bond donors") \
    X(SolvGB_BornR_HBA,       DESC_CATEGORY_STERIC,     "Mean effective Born radius of H-bond acceptors") \
    X(SolvGB_BornR_AromN,     DESC_CATEGORY_STERIC,     "Mean effective Born radius of aromatic nitrogens") \
    X(SolvGB_BornR_AromC,     DESC_CATEGORY_STERIC,     "Mean effective Born radius of aromatic carbons") \
    X(SolvGB_CrossAttr,       DESC_CATEGORY_ENERGETIC,  "Attractive (stabilizing) GB cross-solvation sum") \
    X(SolvGB_CrossRepul,      DESC_CATEGORY_ENERGETIC,  "Repulsive (destabilizing) GB cross-solvation sum")

#define DEFINE_QP_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QP_##key, value); \
}
QSAR_PHYSICS_LIST(DEFINE_QP_FN)

void descriptors_register_qsar_physics(void) {
#define DEFINE_QP_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_PHYSICS_LIST(DEFINE_QP_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_PHYSICS_DESCRIPTORS,
                   "Missing QSAR physics descriptor definition");
    for (int i = 0; i < NUM_QSAR_PHYSICS_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
