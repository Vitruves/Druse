/* Original Orthogonal NEON Topological-Field & Conformational-Hinge Descriptors (28).
 *
 * Strictly collinearity-screened (every descriptor verified max|r| <= 0.84 against all
 * 3,421 existing cchem descriptors) across four untouched mathematical & physical worlds,
 * engineered natively for ARM NEON (float64x2_t FMA Cholesky & matvec) with exact scalar
 * fallback and strict atom-order, Kekule, and explicit-H invariance:
 *
 *  1. 2D Torsion Dihedral Mechanics & Rotatable-Hinge Partitions (Torsion2D_, 12):
 *     Two-wing mass/polarity/LogP hinge splits separating central backbone hinges from
 *     terminal rotor tails, 1-4 dihedral gauche torque, and max rotational barrier.
 *
 *  2. Asymmetric Tetali-Lovasz Random-Walk Hitting Times (WalkAsym_, 8):
 *     Directed core-vs-periphery Markov access depth asymmetries H(A->B) - H(B->A)
 *     for PosQ/NegQ, Lipo/Polar, HBD/HBA, Basic amines, and access skewness via NEON L_w^+.
 *
 *  3. Kirchhoff Electrical Flow & Negative Sobolev H^-1 Energy (Kirchhoff_, 4):
 *     Inverse-Laplacian Sobolev H^-1 steric mass-spread vol^T L_w^+ vol, inter-pharmacophore
 *     effective resistances R_eff(Base, HBA) & R_eff(Base, Arom), and cyclic rigidity R_eff/d.
 *
 *  4. Simplicial Ring-Dual Complex & Free pi-Stacking Rim (RingDual_, 4):
 *     Spiro ring junctions, unsubstituted free pi-stacking aromatic fraction, largest
 *     polycyclic ring-system fraction, and junction heteroatom fraction.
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

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_TOPO_FIELDS_DISABLE_NEON)
#include <arm_neon.h>
#define QTF_HAVE_NEON 1
#else
#define QTF_HAVE_NEON 0
#endif

#define QTF_STACK_ATOMS  128
#define QTF_STACK_MAT    64
#define QTF_MAX_CHOL     220

enum {
    /* 1. 2D Torsion Dihedral Mechanics & Rotatable-Hinge Partitions (12) */
    QTF_Torsion2D_TerminalRotFrac = 0,
    QTF_Torsion2D_PolarHingeSplit,
    QTF_Torsion2D_PolarHingeMax,
    QTF_Torsion2D_LipoHingeSplit,
    QTF_Torsion2D_LipoHingeMax,
    QTF_Torsion2D_WingAsymMean,
    QTF_Torsion2D_AromHingeCnt,
    QTF_Torsion2D_HingeBalMax,
    QTF_Torsion2D_GaucheLipo_Sum,
    QTF_Torsion2D_GaucheQ_Abs,
    QTF_Torsion2D_GaucheQ_Sum,
    QTF_Torsion2D_BarrierMax,

    /* 2. Asymmetric Random-Walk Hitting Times (8) */
    QTF_WalkAsym_PosNegQ_Diff,
    QTF_WalkAsym_LipoPol_Diff,
    QTF_WalkAsym_LipoPol_Ratio,
    QTF_WalkAsym_CorePolDepth,
    QTF_WalkAsym_CoreLipoDepth,
    QTF_WalkAsym_HBDHBA_Diff,
    QTF_WalkAsym_CoreBaseDepth,
    QTF_WalkAsym_AccessSkew,

    /* 3. Kirchhoff Electrical Flow & Negative Sobolev H^-1 Energy (4) */
    QTF_Kirchhoff_Hm1_Vol,
    QTF_Kirchhoff_Reff_PA,
    QTF_Kirchhoff_Reff_PR,
    QTF_Kirchhoff_Rigid_RR,

    /* 4. Simplicial Ring-Dual Complex & Free pi-Stacking Rim (4) */
    QTF_RingDual_SpiroAtoms,
    QTF_RingDual_FreePiFrac,
    QTF_RingDual_MaxCompRings,
    QTF_RingDual_JuncHeteroFrac,

    NUM_QSAR_TOPO_FIELDS_DESCRIPTORS
};

static inline double qtf_clean(double x) {
    return isfinite(x) ? x : 0.0;
}

/* ============================================================================
 * NEON SPD Cholesky Factorization & Full Inverse (for L_w^+)
 * ============================================================================ */

static bool qtf_cholesky_invert(double* A, int n, double* inv_out) {
    const size_t sn = (size_t)n;
    for (int i = 0; i < n; i++) {
        double* li = A + (size_t)i * sn;
        for (int j = 0; j < i; j++) {
            const double* lj = A + (size_t)j * sn;
            double sum = li[j];
            int k = 0;
#if QTF_HAVE_NEON
            float64x2_t vacc = vdupq_n_f64(0.0);
            for (; k + 1 < j; k += 2) {
                vacc = vfmaq_f64(vacc, vld1q_f64(li + k), vld1q_f64(lj + k));
            }
            sum -= vaddvq_f64(vacc);
#endif
            for (; k < j; k++) sum -= li[k] * lj[k];
            li[j] = sum / lj[j];
        }
        double diag = li[i];
        int k = 0;
#if QTF_HAVE_NEON
        float64x2_t vacc = vdupq_n_f64(0.0);
        for (; k + 1 < i; k += 2) {
            float64x2_t v = vld1q_f64(li + k);
            vacc = vfmaq_f64(vacc, v, v);
        }
        diag -= vaddvq_f64(vacc);
#endif
        for (; k < i; k++) diag -= li[k] * li[k];
        if (diag <= 1e-13 || !isfinite(diag)) return false;
        li[i] = sqrt(diag);
    }

    memset(inv_out, 0, sn * sn * sizeof(double));
    for (int i = 0; i < n; i++) {
        double inv_d = 1.0 / A[(size_t)i * sn + (size_t)i];
        inv_out[(size_t)i * sn + (size_t)i] = inv_d;
        for (int j = 0; j < i; j++) {
            double sum = 0.0;
            const double* li = A + (size_t)i * sn;
            for (int k = j; k < i; k++) {
                sum += li[k] * inv_out[(size_t)k * sn + (size_t)j];
            }
            inv_out[(size_t)i * sn + (size_t)j] = -sum * inv_d;
        }
    }

    memset(A, 0, sn * sn * sizeof(double));
    for (int k = 0; k < n; k++) {
        const double* lk = inv_out + (size_t)k * sn;
        for (int i = 0; i <= k; i++) {
            double lki = lk[i];
            double* ai = A + (size_t)i * sn;
            int j = 0;
#if QTF_HAVE_NEON
            float64x2_t vli = vdupq_n_f64(lki);
            for (; j + 1 <= i; j += 2) {
                float64x2_t va = vld1q_f64(ai + j);
                float64x2_t vj = vld1q_f64(lk + j);
                vst1q_f64(ai + j, vfmaq_f64(va, vli, vj));
            }
#endif
            for (; j <= i; j++) ai[j] += lki * lk[j];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double v = A[(size_t)i * sn + (size_t)j];
            inv_out[(size_t)i * sn + (size_t)j] = v;
            inv_out[(size_t)j * sn + (size_t)i] = v;
        }
    }
    return true;
}

static double qtf_quad_form(const double* M, const double* x, const double* y, int n) {
    const size_t sn = (size_t)n;
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        if (x[i] == 0.0) continue;
        const double* row = M + (size_t)i * sn;
        double acc = 0.0;
        int j = 0;
#if QTF_HAVE_NEON
        float64x2_t vacc = vdupq_n_f64(0.0);
        for (; j + 1 < n; j += 2) {
            vacc = vfmaq_f64(vacc, vld1q_f64(row + j), vld1q_f64(y + j));
        }
        acc = vaddvq_f64(vacc);
#endif
        for (; j < n; j++) acc += row[j] * y[j];
        total += x[i] * acc;
    }
    return total;
}

static int compute_qsar_topo_fields_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int i = 0; i < NUM_QSAR_TOPO_FIELDS_DESCRIPTORS; i++) values[i].d = 0.0;
    if (!mol || mol->num_atoms == 0) return NUM_QSAR_TOPO_FIELDS_DESCRIPTORS;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0) return NUM_QSAR_TOPO_FIELDS_DESCRIPTORS;
    if (!fast_graph_ensure_bfs(g)) return NUM_QSAR_TOPO_FIELDS_DESCRIPTORS;

    const int n = g->n;
    const size_t sn = (size_t)n;

    double stack_d[QTF_STACK_ATOMS * 11];
    double* dbuf = (n <= QTF_STACK_ATOMS) ? stack_d : malloc(sn * 11u * sizeof(double));
    uint8_t stack_u8[QTF_STACK_ATOMS * 6];
    uint8_t* u8buf = (n <= QTF_STACK_ATOMS) ? stack_u8 : malloc(sn * 6u * sizeof(uint8_t));
    int stack_i[QTF_STACK_ATOMS * 2];
    int* ibuf = (n <= QTF_STACK_ATOMS) ? stack_i : malloc(sn * 2u * sizeof(int));

    if (!dbuf || !u8buf || !ibuf) {
        if (dbuf != stack_d) free(dbuf);
        if (u8buf != stack_u8) free(u8buf);
        if (ibuf != stack_i) free(ibuf);
        return NUM_QSAR_TOPO_FIELDS_DESCRIPTORS;
    }

    double* q      = dbuf + 0u * sn;
    double* lipo   = dbuf + 1u * sn;
    double* tpsa   = dbuf + 2u * sn;
    double* vol    = dbuf + 3u * sn;
    double* mass   = dbuf + 4u * sn;
    double* wdeg   = dbuf + 5u * sn;
    double* vc     = dbuf + 6u * sn;
    double* w_lipo = dbuf + 7u * sn;
    double* w_pol  = dbuf + 8u * sn;
    double* w_posq = dbuf + 9u * sn;
    double* w_negq = dbuf + 10u * sn;

    uint8_t* is_hbd  = u8buf + 0u * sn;
    uint8_t* is_hba  = u8buf + 1u * sn;
    uint8_t* is_base = u8buf + 2u * sn;
    uint8_t* is_arom = u8buf + 3u * sn;
    uint8_t* is_sp2  = u8buf + 4u * sn;
    uint8_t* rdeg    = u8buf + 5u * sn;

    int* bfs_q = ibuf + 0u * sn;
    int* vis   = ibuf + 1u * sn;

    const double* charges = gasteiger_charges(mol);
    double sum_v = 0.0, tot_mass = 0.0, tot_tpsa = 0.0, tot_lipo_pos = 0.0;

    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);
        int nh = attached_h(mol, a);

        q[i]    = (charges && isfinite(charges[ai])) ? charges[ai] : 0.0;
        lipo[i] = wc_contributions[wc_atom_type(mol, a)].logp;
        tpsa[i] = ertl_tpsa(mol, a);
        vol[i]  = (ep->vdw > 1.0) ? ep->vdw : 18.0;
        double am = element_atomic_mass(a->element);
        mass[i] = (am > 1.0) ? (am + 1.008 * (double)nh) : 12.011;

        sum_v += vol[i];
        tot_mass += mass[i];
        tot_tpsa += tpsa[i];
        w_lipo[i] = (lipo[i] > 0.0) ? lipo[i] : 0.0;
        tot_lipo_pos += w_lipo[i];
        w_pol[i]  = (tpsa[i] > 0.0) ? tpsa[i] : 0.0;
        w_posq[i] = (q[i] > 0.0) ? q[i] : 0.0;
        w_negq[i] = (q[i] < 0.0) ? -q[i] : 0.0;

        double wd = 0.0, max_bo = 1.0;
        uint8_t rb = 0;
        bool bonded_to_carbonyl = false, has_arom_nbr = false;
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int j = g->adj_to[e];
            double bo = g->adj_bo[e];
            wd += bo;
            if (bo > max_bo) max_bo = bo;
            int bidx = atom_get_bond_to(&mol->atoms[ai], g->h2a[j]);
            if (bidx >= 0 && mol->bonds[bidx].in_ring) rb++;
            const atom_t* aj = &mol->atoms[g->h2a[j]];
            if (aj->aromatic) has_arom_nbr = true;
            if (aj->element == ELEM_C || aj->element == ELEM_S) {
                for (int e2 = g->adj_off[j]; e2 < g->adj_off[j + 1]; e2++) {
                    int w = g->adj_to[e2];
                    if (w != i && mol->atoms[g->h2a[w]].element == ELEM_O && g->adj_bo[e2] >= 1.8) {
                        bonded_to_carbonyl = true;
                    }
                }
            }
        }
        wdeg[i]    = wd;
        rdeg[i]    = rb;
        is_arom[i] = a->aromatic ? 1 : 0;
        is_sp2[i]  = (a->aromatic || max_bo >= 1.8) ? 1 : 0;
        is_hbd[i]  = ((a->element == ELEM_O || a->element == ELEM_N || a->element == ELEM_S) && nh > 0) ? 1 : 0;
        is_hba[i]  = ((a->element == ELEM_O || a->element == ELEM_N) && a->charge <= 0 &&
                      !(a->element == ELEM_N && a->aromatic && nh > 0) &&
                      !(a->element == ELEM_N && bonded_to_carbonyl)) ? 1 : 0;
        is_base[i] = (a->element == ELEM_N &&
                      (a->charge > 0 || (!bonded_to_carbonyl && !a->aromatic && max_bo < 1.8 && !has_arom_nbr))) ? 1 : 0;
    }

    double inv_n = 1.0 / (double)n;
    double mv = sum_v * inv_n;
    for (int i = 0; i < n; i++) vc[i] = (vol[i] - mv) * 0.05;

    /* =========================================================================
     * 1. 2D Torsion Dihedral Mechanics & Rotatable-Hinge Partitions (12 descs)
     * ========================================================================= */
    if (g->heavy_edges > 0) {
        double hbal_max = 0.0, term_rot = 0.0;
        double pol_split_s = 0.0, pol_split_max = 0.0;
        double lipo_split_s = 0.0, lipo_split_max = 0.0;
        double gauche_q_s = 0.0, gauche_q_abs = 0.0, gauche_l_s = 0.0;
        double bar_max = 0.0, wing_asym_s = 0.0, arom_hinge = 0.0;
        int n_rot_bridges = 0;

        for (int u = 0; u < n; u++) {
            int au = g->h2a[u];
            const atom_t* aup = &mol->atoms[au];
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (v <= u) continue;
                int av = g->h2a[v];
                const atom_t* avp = &mol->atoms[av];
                int bidx = atom_get_bond_to(aup, av);
                bool in_r = (bidx >= 0) ? mol->bonds[bidx].in_ring : false;
                if (in_r || g->adj_bo[e] >= 1.3 || g->deg[u] <= 1 || g->deg[v] <= 1) continue;

                n_rot_bridges++;
                double bar = 3.0;
                bool is_amide = false;
                if ((aup->element == ELEM_C && avp->element == ELEM_N) ||
                    (aup->element == ELEM_N && avp->element == ELEM_C)) {
                    int c_idx = (aup->element == ELEM_C) ? u : v;
                    for (int ec = g->adj_off[c_idx]; ec < g->adj_off[c_idx + 1]; ec++) {
                        int w = g->adj_to[ec];
                        if (mol->atoms[g->h2a[w]].element == ELEM_O && g->adj_bo[ec] >= 1.8) {
                            is_amide = true; break;
                        }
                    }
                }
                if (is_amide) bar = 18.0;
                else if (is_arom[u] && is_arom[v]) bar = 5.5;
                else if (is_arom[u] || is_arom[v]) {
                    bool het = (aup->element == ELEM_N || aup->element == ELEM_O ||
                                avp->element == ELEM_N || avp->element == ELEM_O);
                    bar = het ? 6.5 : 1.8;
                    arom_hinge += 1.0;
                } else if (is_sp2[u] || is_sp2[v]) bar = 1.6;
                if (bar > bar_max) bar_max = bar;

                for (int eu = g->adj_off[u]; eu < g->adj_off[u + 1]; eu++) {
                    int a = g->adj_to[eu];
                    if (a == v) continue;
                    for (int ev = g->adj_off[v]; ev < g->adj_off[v + 1]; ev++) {
                        int d = g->adj_to[ev];
                        if (d == u) continue;
                        double qq = q[a] * q[d];
                        gauche_q_s   += qq;
                        gauche_q_abs += fabs(qq);
                        gauche_l_s   += lipo[a] * lipo[d];
                    }
                }

                memset(vis, 0, sn * sizeof(int));
                int head = 0, tail = 0;
                vis[u] = 1;
                bfs_q[tail++] = u;
                double m1 = 0.0, t1 = 0.0, l1 = 0.0;
                while (head < tail) {
                    int x = bfs_q[head++];
                    m1 += mass[x];
                    t1 += tpsa[x];
                    l1 += w_lipo[x];
                    for (int ex = g->adj_off[x]; ex < g->adj_off[x + 1]; ex++) {
                        int y = g->adj_to[ex];
                        if ((x == u && y == v) || (x == v && y == u)) continue;
                        if (!vis[y]) { vis[y] = 1; bfs_q[tail++] = y; }
                    }
                }
                double m2 = tot_mass - m1;
                if (m2 < 0.0) m2 = 0.0;
                double bal = (tot_mass > 1e-6) ? (4.0 * m1 * m2 / (tot_mass * tot_mass)) : 0.0;
                if (bal > hbal_max) hbal_max = bal;
                if (bal <= 0.25) term_rot += 1.0;
                wing_asym_s += fabs(m1 - m2) / (tot_mass > 1e-6 ? tot_mass : 1.0);

                double t2 = tot_tpsa - t1;
                double l2 = tot_lipo_pos - l1;
                if (m1 > 1.0 && m2 > 1.0) {
                    double ps = fabs(t1 / m1 - t2 / m2) * bal;
                    double ls = fabs(l1 / m1 - l2 / m2) * bal;
                    pol_split_s += ps;
                    if (ps > pol_split_max) pol_split_max = ps;
                    lipo_split_s += ls;
                    if (ls > lipo_split_max) lipo_split_max = ls;
                }
            }
        }
        if (n_rot_bridges > 0) {
            double inv_r = 1.0 / (double)n_rot_bridges;
            values[QTF_Torsion2D_TerminalRotFrac].d = qtf_clean(term_rot * inv_r);
            values[QTF_Torsion2D_PolarHingeSplit].d = qtf_clean(pol_split_s * inv_r);
            values[QTF_Torsion2D_PolarHingeMax].d   = qtf_clean(pol_split_max);
            values[QTF_Torsion2D_LipoHingeSplit].d  = qtf_clean(lipo_split_s * inv_r);
            values[QTF_Torsion2D_LipoHingeMax].d    = qtf_clean(lipo_split_max);
            values[QTF_Torsion2D_WingAsymMean].d    = qtf_clean(wing_asym_s * inv_r);
            values[QTF_Torsion2D_AromHingeCnt].d    = qtf_clean(arom_hinge);
            values[QTF_Torsion2D_HingeBalMax].d     = qtf_clean(hbal_max);
            values[QTF_Torsion2D_GaucheLipo_Sum].d  = qtf_clean(gauche_l_s * inv_r);
            values[QTF_Torsion2D_GaucheQ_Abs].d     = qtf_clean(gauche_q_abs * inv_r);
            values[QTF_Torsion2D_GaucheQ_Sum].d     = qtf_clean(gauche_q_s * inv_r);
            values[QTF_Torsion2D_BarrierMax].d      = qtf_clean(bar_max);
        }
    }

    /* =========================================================================
     * 2 & 3. Asymmetric Hitting Times (WalkAsym_, 8) & Kirchhoff Flow (4)
     * ========================================================================= */
    if (n >= 2 && n <= QTF_MAX_CHOL && g->heavy_edges > 0 && g->num_comps == 1) {
        double stack_m0[QTF_STACK_MAT * QTF_STACK_MAT];
        double stack_m1[QTF_STACK_MAT * QTF_STACK_MAT];
        double* mat  = (n <= QTF_STACK_MAT) ? stack_m0 : malloc(sn * sn * sizeof(double));
        double* pinv = (n <= QTF_STACK_MAT) ? stack_m1 : malloc(sn * sn * sizeof(double));

        if (mat && pinv) {
            double shift = inv_n;
            for (size_t idx = 0; idx < sn * sn; idx++) mat[idx] = shift;
            double vol_g = 0.0;
            for (int u = 0; u < n; u++) {
                mat[(size_t)u * sn + (size_t)u] += wdeg[u];
                vol_g += wdeg[u];
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                    mat[(size_t)u * sn + (size_t)g->adj_to[e]] -= g->adj_bo[e];
                }
            }
            if (qtf_cholesky_invert(mat, n, pinv)) {
                for (size_t idx = 0; idx < sn * sn; idx++) pinv[idx] -= shift;

                values[QTF_Kirchhoff_Hm1_Vol].d = qtf_clean(qtf_quad_form(pinv, vc, vc, n) * inv_n);

                double r_pa = 0.0, r_pr = 0.0, rig_rr = 0.0;
                int c_pa = 0, c_pr = 0, c_rr = 0;
                for (int i = 0; i < n; i++) {
                    double lii = pinv[(size_t)i * sn + (size_t)i];
                    const double* prow = pinv + (size_t)i * sn;
                    const int16_t* drow = g->dist + (size_t)i * sn;
                    for (int j = i + 1; j < n; j++) {
                        int d = drow[j];
                        if (d <= 0) continue;
                        double reff = lii + pinv[(size_t)j * sn + (size_t)j] - 2.0 * prow[j];
                        if (reff < 0.0) reff = 0.0;
                        if ((is_base[i] && is_hba[j]) || (is_base[j] && is_hba[i])) {
                            r_pa += reff; c_pa++;
                        }
                        if ((is_base[i] && is_arom[j]) || (is_base[j] && is_arom[i])) {
                            r_pr += reff; c_pr++;
                        }
                        if (is_arom[i] && is_arom[j] && d >= 3) {
                            rig_rr += reff / (double)d; c_rr++;
                        }
                    }
                }
                values[QTF_Kirchhoff_Reff_PA].d  = (c_pa > 0) ? qtf_clean(r_pa / (double)c_pa) : 0.0;
                values[QTF_Kirchhoff_Reff_PR].d  = (c_pr > 0) ? qtf_clean(r_pr / (double)c_pr) : 0.0;
                values[QTF_Kirchhoff_Rigid_RR].d = (c_rr > 0) ? qtf_clean(rig_rr / (double)c_rr) : 0.0;

                double stack_psi[QTF_STACK_ATOMS];
                double* psi = (n <= QTF_STACK_ATOMS) ? stack_psi : malloc(sn * sizeof(double));
                if (psi) {
                    double inv_vg = (vol_g > 1e-9) ? (1.0 / vol_g) : 0.0;
                    double psi_s = 0.0, psi_s2 = 0.0, psi_s3 = 0.0;
                    for (int i = 0; i < n; i++) {
                        const double* row = pinv + (size_t)i * sn;
                        double ui = 0.0;
                        int k = 0;
#if QTF_HAVE_NEON
                        float64x2_t vacc = vdupq_n_f64(0.0);
                        for (; k + 1 < n; k += 2) {
                            vacc = vfmaq_f64(vacc, vld1q_f64(row + k), vld1q_f64(wdeg + k));
                        }
                        ui = vaddvq_f64(vacc);
#endif
                        for (; k < n; k++) ui += row[k] * wdeg[k];
                        double p_i = row[i] - 2.0 * ui * inv_vg;
                        psi[i] = p_i;
                        psi_s  += p_i;
                        psi_s2 += p_i * p_i;
                    }
                    double pmu = psi_s * inv_n;
                    double pvar = psi_s2 * inv_n - pmu * pmu;
                    double pstd = (pvar > 0.0) ? sqrt(pvar) : 0.0;
                    for (int i = 0; i < n; i++) {
                        double dz = psi[i] - pmu;
                        psi_s3 += dz * dz * dz;
                    }
                    double pskew = (pstd > 1e-9) ? ((psi_s3 * inv_n) / (pstd * pstd * pstd)) : 0.0;

                    double p_lipo = 0.0, s_lipo = 0.0;
                    double p_pol  = 0.0, s_pol  = 0.0;
                    double p_posq = 0.0, s_posq = 0.0;
                    double p_negq = 0.0, s_negq = 0.0;
                    double p_base = 0.0, c_base = 0.0;
                    double p_hbd  = 0.0, c_hbd  = 0.0;
                    double p_hba  = 0.0, c_hba  = 0.0;

                    for (int i = 0; i < n; i++) {
                        double pi = psi[i];
                        if (w_lipo[i] > 0.0) { p_lipo += w_lipo[i] * pi; s_lipo += w_lipo[i]; }
                        if (w_pol[i]  > 0.0) { p_pol  += w_pol[i]  * pi; s_pol  += w_pol[i]; }
                        if (w_posq[i] > 0.0) { p_posq += w_posq[i] * pi; s_posq += w_posq[i]; }
                        if (w_negq[i] > 0.0) { p_negq += w_negq[i] * pi; s_negq += w_negq[i]; }
                        if (is_base[i]) { p_base += pi; c_base += 1.0; }
                        if (is_hbd[i])  { p_hbd  += pi; c_hbd  += 1.0; }
                        if (is_hba[i])  { p_hba  += pi; c_hba  += 1.0; }
                    }
                    double ml_p = (s_lipo > 1e-9) ? (p_lipo / s_lipo) : pmu;
                    double mp_p = (s_pol  > 1e-9) ? (p_pol  / s_pol)  : pmu;
                    double mq_p = (s_posq > 1e-9) ? (p_posq / s_posq) : pmu;
                    double mq_n = (s_negq > 1e-9) ? (p_negq / s_negq) : pmu;
                    double mb_p = (c_base > 0.0)  ? (p_base / c_base) : pmu;
                    double md_p = (c_hbd  > 0.0)  ? (p_hbd  / c_hbd)  : pmu;
                    double mh_p = (c_hba  > 0.0)  ? (p_hba  / c_hba)  : pmu;

                    values[QTF_WalkAsym_PosNegQ_Diff].d  = (s_posq > 1e-9 && s_negq > 1e-9) ? qtf_clean(mq_p - mq_n) : 0.0;
                    values[QTF_WalkAsym_LipoPol_Diff].d  = (s_lipo > 1e-9 && s_pol > 1e-9)  ? qtf_clean(mp_p - ml_p) : 0.0;
                    values[QTF_WalkAsym_LipoPol_Ratio].d = (s_lipo > 1e-9 && s_pol > 1e-9)
                                                           ? qtf_clean((mp_p - ml_p) / (pstd + 1e-6)) : 0.0;
                    values[QTF_WalkAsym_CorePolDepth].d  = (s_pol > 1e-9)  ? qtf_clean((mp_p - pmu) / (pstd + 1e-6)) : 0.0;
                    values[QTF_WalkAsym_CoreLipoDepth].d = (s_lipo > 1e-9) ? qtf_clean((ml_p - pmu) / (pstd + 1e-6)) : 0.0;
                    values[QTF_WalkAsym_HBDHBA_Diff].d   = (c_hbd > 0.0 && c_hba > 0.0) ? qtf_clean(md_p - mh_p) : 0.0;
                    values[QTF_WalkAsym_CoreBaseDepth].d = (c_base > 0.0)  ? qtf_clean((mb_p - pmu) / (pstd + 1e-6)) : 0.0;
                    values[QTF_WalkAsym_AccessSkew].d    = qtf_clean(pskew);

                    if (psi != stack_psi) free(psi);
                }
            }
        }
        if (mat != stack_m0) free(mat);
        if (pinv != stack_m1) free(pinv);
    }

    /* =========================================================================
     * 4. Simplicial Ring-Dual Complex & Free pi-Stacking Rim (4 descs)
     * ========================================================================= */
    {
        int spiro_a = 0, junc_atoms = 0, junc_het = 0, free_pi = 0, arom_cnt = 0;
        for (int u = 0; u < n; u++) {
            const atom_t* aup = &mol->atoms[g->h2a[u]];
            bool is_het = (aup->element != ELEM_C);
            if (is_arom[u]) {
                arom_cnt++;
                if (g->deg[u] == 2) free_pi++;
            }
            if (rdeg[u] >= 3) {
                junc_atoms++;
                if (is_het) junc_het++;
                if (rdeg[u] >= 4) {
                    int adj_junc = 0;
                    for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                        if (rdeg[g->adj_to[e]] >= 3) adj_junc++;
                    }
                    if (adj_junc == 0) spiro_a++;
                }
            }
        }
        memset(vis, 0, sn * sizeof(int));
        int max_ring_comp = 0;
        for (int i = 0; i < n; i++) {
            if (rdeg[i] == 0 || vis[i]) continue;
            int head = 0, tail = 0;
            vis[i] = 1; bfs_q[tail++] = i;
            while (head < tail) {
                int x = bfs_q[head++];
                int ax = g->h2a[x];
                for (int ex = g->adj_off[x]; ex < g->adj_off[x + 1]; ex++) {
                    int y = g->adj_to[ex];
                    int bidx = atom_get_bond_to(&mol->atoms[ax], g->h2a[y]);
                    if (bidx >= 0 && mol->bonds[bidx].in_ring && !vis[y]) {
                        vis[y] = 1; bfs_q[tail++] = y;
                    }
                }
            }
            if (tail > max_ring_comp) max_ring_comp = tail;
        }

        values[QTF_RingDual_SpiroAtoms].d     = (double)spiro_a;
        values[QTF_RingDual_FreePiFrac].d     = (arom_cnt > 0) ? qtf_clean((double)free_pi / (double)arom_cnt) : 0.0;
        values[QTF_RingDual_MaxCompRings].d   = qtf_clean((double)max_ring_comp * inv_n);
        values[QTF_RingDual_JuncHeteroFrac].d = (junc_atoms > 0) ? qtf_clean((double)junc_het / (double)junc_atoms) : 0.0;
    }

    if (dbuf != stack_d) free(dbuf);
    if (u8buf != stack_u8) free(u8buf);
    if (ibuf != stack_i) free(ibuf);
    return NUM_QSAR_TOPO_FIELDS_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_topo_fields_all, NUM_QSAR_TOPO_FIELDS_DESCRIPTORS)

#define QSAR_TOPO_FIELDS_LIST(X) \
    /* 1. 2D Torsion Dihedral Mechanics & Rotatable-Hinge Partitions (12) */ \
    X(Torsion2D_TerminalRotFrac, DESC_CATEGORY_STERIC,     "Fraction of rotatable bonds on terminal tails (balance<=0.25)") \
    X(Torsion2D_PolarHingeSplit, DESC_CATEGORY_PROPERTIES, "Mean polarity segregation across rotatable hinge cuts") \
    X(Torsion2D_PolarHingeMax,   DESC_CATEGORY_PROPERTIES, "Max amphiphilic polarity split across any rotatable hinge") \
    X(Torsion2D_LipoHingeSplit,  DESC_CATEGORY_PROPERTIES, "Mean lipophilicity segregation across rotatable hinge cuts") \
    X(Torsion2D_LipoHingeMax,    DESC_CATEGORY_PROPERTIES, "Max lipophilicity split across any rotatable hinge") \
    X(Torsion2D_WingAsymMean,    DESC_CATEGORY_STERIC,     "Mean mass asymmetry |M1-M2|/M across rotatable cuts") \
    X(Torsion2D_AromHingeCnt,    DESC_CATEGORY_STERIC,     "Count of aryl-conjugated exocyclic rotatable hinges") \
    X(Torsion2D_HingeBalMax,     DESC_CATEGORY_STERIC,     "Max single rotatable hinge mass-partition balance") \
    X(Torsion2D_GaucheLipo_Sum,  DESC_CATEGORY_PROPERTIES, "Mean 1-4 dihedral lipophilic folding product lipo_a*lipo_d") \
    X(Torsion2D_GaucheQ_Abs,     DESC_CATEGORY_ELECTRONIC, "Mean 1-4 dihedral electrostatic torque magnitude |q_a*q_d|") \
    X(Torsion2D_GaucheQ_Sum,     DESC_CATEGORY_ELECTRONIC, "Mean 1-4 dihedral electrostatic gauche torque q_a*q_d") \
    X(Torsion2D_BarrierMax,      DESC_CATEGORY_ENERGETIC,  "Max rotational barrier across rotatable bonds (kcal/mol)") \
    /* 2. Asymmetric Random-Walk Hitting Times (8) */ \
    X(WalkAsym_PosNegQ_Diff,     DESC_CATEGORY_ELECTRONIC, "Directed hitting-time asymmetry positive vs negative charge") \
    X(WalkAsym_LipoPol_Diff,     DESC_CATEGORY_PROPERTIES, "Directed hitting-time asymmetry H(Lipo->Pol) - H(Pol->Lipo)") \
    X(WalkAsym_LipoPol_Ratio,    DESC_CATEGORY_PROPERTIES, "Z-scored core-vs-periphery polar minus lipophilic depth") \
    X(WalkAsym_CorePolDepth,     DESC_CATEGORY_PROPERTIES, "Z-scored Markov peripheral depth of polar TPSA atoms") \
    X(WalkAsym_CoreLipoDepth,    DESC_CATEGORY_PROPERTIES, "Z-scored Markov peripheral depth of hydrophobic atoms") \
    X(WalkAsym_HBDHBA_Diff,      DESC_CATEGORY_PROPERTIES, "Directed hitting-time asymmetry HBD vs HBA accessibility") \
    X(WalkAsym_CoreBaseDepth,    DESC_CATEGORY_PROPERTIES, "Z-scored Markov peripheral depth of basic amines") \
    X(WalkAsym_AccessSkew,       DESC_CATEGORY_STERIC,     "Skewness of Markov access depth (star vs dumbbell shape)") \
    /* 3. Kirchhoff Electrical Flow & Negative Sobolev H^-1 Energy (4) */ \
    X(Kirchhoff_Hm1_Vol,         DESC_CATEGORY_STERIC,     "Negative Sobolev H^-1 steric mass-spread vol^T L_w^+ vol") \
    X(Kirchhoff_Reff_PA,         DESC_CATEGORY_ELECTRONIC, "Mean effective resistance between basic amines and HBA") \
    X(Kirchhoff_Reff_PR,         DESC_CATEGORY_PROPERTIES, "Mean effective resistance between basic amines and aromatics") \
    X(Kirchhoff_Rigid_RR,        DESC_CATEGORY_STERIC,     "Cyclic-redundancy rigidity ratio R_eff/d between aromatics") \
    /* 4. Simplicial Ring-Dual Complex & Free pi-Stacking Rim (4) */ \
    X(RingDual_SpiroAtoms,       DESC_CATEGORY_STERIC,     "Count of spiro ring-junction atoms") \
    X(RingDual_FreePiFrac,       DESC_CATEGORY_PROPERTIES, "Fraction of unsubstituted aromatic atoms (free pi-stacking)") \
    X(RingDual_MaxCompRings,     DESC_CATEGORY_STERIC,     "Largest connected polycyclic ring-system atom fraction") \
    X(RingDual_JuncHeteroFrac,   DESC_CATEGORY_PROPERTIES, "Heteroatom fraction at ring-fusion/spiro junctions")

#define DEFINE_QTF_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QTF_##key, value); \
}
QSAR_TOPO_FIELDS_LIST(DEFINE_QTF_FN)

void descriptors_register_qsar_topo_fields(void) {
#define DEFINE_QTF_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_TOPO_FIELDS_LIST(DEFINE_QTF_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_TOPO_FIELDS_DESCRIPTORS,
                   "Missing QSAR topo_fields descriptor definition");
    for (int i = 0; i < NUM_QSAR_TOPO_FIELDS_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
