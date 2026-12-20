/* Original Untouched-Domain ARM NEON Molecular Graph Descriptors (56 descriptors).
 *
 * Four residual-targeted, first-principles physicochemical worlds completely absent
 * from existing cchem descriptors, engineered natively for ARM NEON (float64x2_t)
 * with exact scalar fallback and strict atom-order, Kekule, and explicit-H invariance:
 *
 *  1. Intramolecular Hydrogen Bonding, RAHB & Chameleonic Polar Shielding (HBShield_, 14):
 *     5/6/7-membered topological IMHB donor-acceptor pairing, Gilli Resonance-Assisted
 *     Hydrogen Bonds (RAHB), IMHB-shielded effective TPSA / masked HBD & HBA,
 *     intramolecular zwitterionic salt-bridge neutralization, chameleonic flexible
 *     IMHB capacity, and vicinal like-polarity crowding.
 *
 *  2. Hypervalent Semi-Polar Dipoles & Conjugated Lactam/Urea Resonance (DipoleRes_, 14):
 *     Semi-polar ylide bond dipoles (P=O, P=S, S=O, S(=O)2, N->O, NO2), hypervalent
 *     Abraham-like H-bond basicity, aromatic lactam / uracil / pyrazolone zwitterionic
 *     N-C(=O) resonance, bidirectional cooperative H-bond water-bridge motifs, vicinal
 *     polyol cooperative networks, all-heteroatom polar surface area, and Onsager
 *     quadratic local dipole reaction-field hydration energy.
 *
 *  3. Weisfeiler-Lehman Graph Symmetry, Carnelley Entropy & Crystal Packing (Crystal_, 14):
 *     Exact 5-round 1-WL color-refinement automorphism orbit partition (Carnelley
 *     symmetry entropy penalty), longest unbranched polymethylene lamellar chain,
 *     polyhalogenated aryl crystal packing & ortho-halogen crowding, rigid planar core
 *     fraction, conformational fusion entropy, and first-principles melting-point / GSE
 *     crystal lattice proxies.
 *
 *  4. Compact 2D COSMO-RS Self-Consistent Thermodynamics & Cheeger p-Laplacian (14):
 *     Non-collinear core of Klamt 2D COSMO-RS sigma-profile entropy, self-consistent
 *     pure-liquid mu_self, water/octanol transfer & activity potentials, plus Cheeger
 *     conductance & Sobolev gradient kurtosis (PLap_).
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

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_INFOGEO_DISABLE_NEON)
#include <arm_neon.h>
#define QIG_HAVE_NEON 1
#else
#define QIG_HAVE_NEON 0
#endif

#define QIG_STACK_ATOMS 128

enum {
    /* 1. Intramolecular Hydrogen Bonding & Chameleonic Polar Shielding (14) */
    QIG_HBShield_Pairs5 = 0, QIG_HBShield_Pairs6, QIG_HBShield_Pairs7,
    QIG_HBShield_RAHB_Score, QIG_HBShield_MaxStrength,
    QIG_HBShield_ShieldedTPSA, QIG_HBShield_EffTPSA, QIG_HBShield_ShieldFrac,
    QIG_HBShield_MaskedHBD, QIG_HBShield_MaskedHBA,
    QIG_HBShield_SaltBridge_E, QIG_HBShield_SaltBridge_MinD,
    QIG_HBShield_Chameleon_Idx, QIG_HBShield_VicinalPol_Repul,

    /* 2. Hypervalent Semi-Polar Dipoles & Conjugated Lactam/Urea Resonance (14) */
    QIG_DipoleRes_HyperPO, QIG_DipoleRes_HyperSO, QIG_DipoleRes_HyperNO,
    QIG_DipoleRes_HyperSum, QIG_DipoleRes_HyperHBA,
    QIG_DipoleRes_LactamRes, QIG_DipoleRes_AmideChain,
    QIG_DipoleRes_CoopHB, QIG_DipoleRes_PolyolCoop,
    QIG_DipoleRes_FullTPSA, QIG_DipoleRes_HydrDipoleE,
    QIG_DipoleRes_ChargeDipoleSpan, QIG_DipoleRes_ZwitterPot,
    QIG_DipoleRes_MaxHBA_Strength,

    /* 3. WL Graph Symmetry, Carnelley Entropy & Crystal Packing (14) */
    QIG_Crystal_WL_Orbits, QIG_Crystal_SymRatio, QIG_Crystal_SymEntropy,
    QIG_Crystal_MaxOrbitFrac, QIG_Crystal_MaxAliphRun, QIG_Crystal_AliphChainFrac,
    QIG_Crystal_PolyHalArom, QIG_Crystal_RigidPlanarFrac, QIG_Crystal_FlexEntropy,
    QIG_Crystal_Tm_Proxy, QIG_Crystal_GSE_Proxy, QIG_Crystal_RingFusedRatio,
    QIG_Crystal_HalogenClust, QIG_Crystal_HBondLattice,

    /* 4. Compact COSMO-RS Self-Consistent & Cheeger p-Laplacian Core (14) */
    QIG_COSMO_Prof_Ent, QIG_COSMO_M2_Dens, QIG_COSMO_M3,
    QIG_COSMO_Mu_Self, QIG_COSMO_dG_OctWat, QIG_COSMO_dG_SolSelf,
    QIG_COSMO_Misfit_Self, QIG_COSMO_HB_Self, QIG_COSMO_Prof_00, QIG_COSMO_dG_Hyd_Tot,
    QIG_PLap_Lipo_Cheeger, QIG_PLap_Lipo_Kurt, QIG_PLap_Q_Cheeger, QIG_PLap_TPSA_Cheeger,

    NUM_QSAR_INFOGEO_DESCRIPTORS
};

static inline double qig_clean(double x) {
    return isfinite(x) ? x : 0.0;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int cmp_u64(const void* a, const void* b) {
    uint64_t va = *(const uint64_t*)a;
    uint64_t vb = *(const uint64_t*)b;
    return (va > vb) - (va < vb);
}

/* ============================================================================
 * Compact 9-Bin Klamt (2000) COSMO-RS Solver (NEON float64x2_t)
 * ============================================================================ */

#define COSMO_NBINS 9
static const double COSMO_BINS[COSMO_NBINS] = {
    -0.024, -0.018, -0.012, -0.006, 0.000, 0.006, 0.012, 0.018, 0.024
};
static const double COSMO_RT        = 0.59249;
static const double COSMO_AEFF      = 7.5;
static const double COSMO_ALPHA_P   = 16466.7;
static const double COSMO_C_HB      = 85580.0;
static const double COSMO_SIGMA_HB  = 0.0084;
static const double COSMO_WATER_REF = 0.790;

static const double COSMO_MU_WATER[COSMO_NBINS] = {
    -9.494289, -3.579889, -0.020129, +0.800458, +0.886654,
    +0.800458, -0.020129, -3.579889, -9.494289
};
static const double COSMO_MU_OCT[COSMO_NBINS] = {
    -8.145458, -2.112969, +0.512246, +0.302638, +0.122853,
    +0.192344, -0.060248, -4.271458, -10.026644
};

static inline void cosmo_accum_patch(double area, double sigma, double prof[COSMO_NBINS]) {
    if (area <= 1e-12) return;
    const double inv_2w2 = 34626.038781163435;
    double w[COSMO_NBINS];
    double wsum = 0.0;
    for (int b = 0; b < COSMO_NBINS; b++) {
        double d = sigma - COSMO_BINS[b];
        double ex = d * d * inv_2w2;
        double g = (ex < 50.0) ? exp(-ex) : 0.0;
        w[b] = g;
        wsum += g;
    }
    if (wsum <= 1e-30) {
        prof[(sigma < 0.0) ? 0 : (COSMO_NBINS - 1)] += area;
        return;
    }
    double scale = area / wsum;
#if QIG_HAVE_NEON
    float64x2_t vs = vdupq_n_f64(scale);
    for (int b = 0; b < 8; b += 2) {
        float64x2_t vp = vld1q_f64(prof + b);
        float64x2_t vw = vld1q_f64(w + b);
        vst1q_f64(prof + b, vfmaq_f64(vp, vw, vs));
    }
    prof[8] += w[8] * scale;
#else
    for (int b = 0; b < COSMO_NBINS; b++) prof[b] += w[b] * scale;
#endif
}

static void cosmo_solve_mu_self(const double p_norm[COSMO_NBINS],
                                double mu_out[COSMO_NBINS],
                                double* out_misfit, double* out_hb) {
    double e_tot[COSMO_NBINS][COSMO_NBINS];
    double mis_avg = 0.0, hb_avg = 0.0;
    for (int i = 0; i < COSMO_NBINS; i++) {
        double pi = p_norm[i];
        for (int j = 0; j < COSMO_NBINS; j++) {
            double s = COSMO_BINS[i] + COSMO_BINS[j];
            double em = 0.5 * COSMO_ALPHA_P * s * s;
            double s_acc = (COSMO_BINS[i] > COSMO_BINS[j]) ? COSMO_BINS[i] : COSMO_BINS[j];
            double s_don = (COSMO_BINS[i] < COSMO_BINS[j]) ? COSMO_BINS[i] : COSMO_BINS[j];
            double a = s_acc - COSMO_SIGMA_HB;
            double d = s_don + COSMO_SIGMA_HB;
            double eh = (a > 0.0 && d < 0.0) ? (COSMO_C_HB * a * d) : 0.0;
            e_tot[i][j] = em + eh;
            double pij = pi * p_norm[j];
            mis_avg += pij * em;
            hb_avg  += pij * eh;
        }
        mu_out[i] = 0.0;
    }
    *out_misfit = mis_avg;
    *out_hb     = hb_avg;

    const double inv_rt = 1.0 / COSMO_RT;
    double mu_new[COSMO_NBINS];
    for (int it = 0; it < 20; it++) {
        for (int i = 0; i < COSMO_NBINS; i++) {
            double exps[COSMO_NBINS];
            double m = -1e300;
            for (int j = 0; j < COSMO_NBINS; j++) {
                double v = -(e_tot[i][j] - mu_out[j]) * inv_rt;
                exps[j] = v;
                if (v > m) m = v;
            }
            double sum = 0.0;
            for (int j = 0; j < COSMO_NBINS; j++) {
                double d = exps[j] - m;
                if (d > -60.0) sum += p_norm[j] * exp(d);
            }
            mu_new[i] = -COSMO_RT * (m + log(sum > 1e-300 ? sum : 1e-300));
        }
#if QIG_HAVE_NEON
        float64x2_t half = vdupq_n_f64(0.5);
        for (int i = 0; i < 8; i += 2) {
            float64x2_t a = vld1q_f64(mu_out + i);
            float64x2_t b = vld1q_f64(mu_new + i);
            vst1q_f64(mu_out + i, vmulq_f64(vaddq_f64(a, b), half));
        }
        mu_out[8] = 0.5 * (mu_out[8] + mu_new[8]);
#else
        for (int i = 0; i < COSMO_NBINS; i++) mu_out[i] = 0.5 * (mu_out[i] + mu_new[i]);
#endif
    }
}

/* ============================================================================
 * Main Compute Engine
 * ============================================================================ */

static int compute_qsar_infogeo_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int i = 0; i < NUM_QSAR_INFOGEO_DESCRIPTORS; i++) values[i].d = 0.0;
    if (!mol || mol->num_atoms == 0) return NUM_QSAR_INFOGEO_DESCRIPTORS;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0) return NUM_QSAR_INFOGEO_DESCRIPTORS;
    if (!fast_graph_ensure_bfs(g)) return NUM_QSAR_INFOGEO_DESCRIPTORS;

    const int n = g->n;
    const size_t sn = (size_t)n;

    /* Per-atom double scratch: 12 * n doubles */
    double stack_d[QIG_STACK_ATOMS * 12];
    double* dbuf = (n <= QIG_STACK_ATOMS) ? stack_d : malloc(sn * 12u * sizeof(double));
    uint8_t stack_u8[QIG_STACK_ATOMS * 6];
    uint8_t* u8buf = (n <= QIG_STACK_ATOMS) ? stack_u8 : malloc(sn * 6u * sizeof(uint8_t));
    uint64_t stack_u64[QIG_STACK_ATOMS * 2];
    uint64_t* u64buf = (n <= QIG_STACK_ATOMS) ? stack_u64 : malloc(sn * 2u * sizeof(uint64_t));

    if (!dbuf || !u8buf || !u64buf) {
        if (dbuf != stack_d) free(dbuf);
        if (u8buf != stack_u8) free(u8buf);
        if (u64buf != stack_u64) free(u64buf);
        return NUM_QSAR_INFOGEO_DESCRIPTORS;
    }

    double* q          = dbuf + 0u * sn;
    double* lipo       = dbuf + 1u * sn;
    double* tpsa       = dbuf + 2u * sn;
    double* hbd_str    = dbuf + 3u * sn; /* donor strength [0..1.5] */
    double* hba_str    = dbuf + 4u * sn; /* acceptor basicity [0..1.5] */
    double* shield_d   = dbuf + 5u * sn; /* IMHB donor shielding [0..1] */
    double* shield_a   = dbuf + 6u * sn; /* IMHB acceptor shielding [0..1] */
    double* a_heavy    = dbuf + 7u * sn;
    double* s_heavy    = dbuf + 8u * sn;
    double* s_smooth   = dbuf + 9u * sn;
    double* q_enh      = dbuf + 10u * sn; /* hypervalent/resonance enhanced charge */
    double* rvdw       = dbuf + 11u * sn;

    uint8_t* is_sp2    = u8buf + 0u * sn;
    uint8_t* is_ring   = u8buf + 1u * sn;
    uint8_t* is_acid   = u8buf + 2u * sn;
    uint8_t* is_base   = u8buf + 3u * sn;
    uint8_t* is_ch2    = u8buf + 4u * sn;
    uint8_t* is_oh     = u8buf + 5u * sn;

    uint64_t* wl_col   = u64buf + 0u * sn;
    uint64_t* wl_next  = u64buf + 1u * sn;

    const double* charges = gasteiger_charges(mol);

    /* Accumulators for Worlds 2 & 3 */
    double hyper_po = 0.0, hyper_so = 0.0, hyper_no = 0.0;
    double hyper_dipole_sum = 0.0, hyper_hba_sum = 0.0;
    double lactam_res = 0.0, amide_chain = 0.0;
    double full_tpsa = 0.0, hydr_dipole_e = 0.0, max_hba_str = 0.0;
    double disp_energy = 0.0;
    double total_tpsa = 0.0, total_hbd = 0.0, total_hba = 0.0;
    double polyhal_arom = 0.0, rigid_planar = 0.0, ring_fused_atoms = 0.0;
    int n_rot = 0, n_acid = 0, n_base = 0;

    /* =========================================================================
     * Pass 1: Atomic chemical physics, hypervalent dipoles, lactam/amide motifs,
     *         HBD/HBA strengths, acid/base sites, and initial WL colors
     * ========================================================================= */
    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);
        int deg = g->deg[i];
        int nh = attached_h(mol, a);

        q[i]    = (charges && isfinite(charges[ai])) ? charges[ai] : 0.0;
        q_enh[i] = q[i];
        lipo[i] = wc_contributions[wc_atom_type(mol, a)].logp;
        tpsa[i] = ertl_tpsa(mol, a);
        total_tpsa += tpsa[i];
        full_tpsa  += tpsa[i];

        double vol = (ep->vdw > 1.0) ? ep->vdw : 18.0;
        double r = cbrt(0.75 * vol / 3.14159265358979323846);
        if (r < 1.0) r = 1.0;
        rvdw[i] = r;

        double max_bo = 1.0;
        int ring_bonds = 0;
        bool has_dbl_o = false, has_dbl_s = false, has_arom_nbr = false;
        int n_oxy_dbl = 0, n_oxy_nbr = 0, n_hal_nbr = 0;
        bool bonded_to_carbonyl = false, bonded_to_po_so = false;

        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int v = g->adj_to[e];
            int av = g->h2a[v];
            double bo = g->adj_bo[e];
            if (bo > max_bo) max_bo = bo;
            int bidx = atom_get_bond_to(&mol->atoms[ai], av);
            bool b_in_ring = (bidx >= 0) ? mol->bonds[bidx].in_ring : false;
            if (b_in_ring) ring_bonds++;

            const atom_t* avp = &mol->atoms[av];
            if (avp->aromatic) has_arom_nbr = true;
            if (avp->element == ELEM_O) {
                n_oxy_nbr++;
                if (bo >= 1.8 || (avp->charge < 0 && g->deg[v] == 1)) {
                    has_dbl_o = true;
                    n_oxy_dbl++;
                }
            }
            if (avp->element == ELEM_S && bo >= 1.8) has_dbl_s = true;
            if (avp->element == ELEM_F || avp->element == ELEM_Cl ||
                avp->element == ELEM_Br || avp->element == ELEM_I) n_hal_nbr++;

            /* Check carbonyl / sulfonyl / phosphoryl neighbor */
            if (avp->element == ELEM_C || avp->element == ELEM_S || avp->element == ELEM_P) {
                for (int e2 = g->adj_off[v]; e2 < g->adj_off[v + 1]; e2++) {
                    int w = g->adj_to[e2];
                    if (w == i) continue;
                    const atom_t* awp = &mol->atoms[g->h2a[w]];
                    if ((awp->element == ELEM_O || awp->element == ELEM_S) &&
                        (g->adj_bo[e2] >= 1.8 || (awp->charge < 0 && g->deg[w] == 1))) {
                        if (avp->element == ELEM_C) bonded_to_carbonyl = true;
                        else bonded_to_po_so = true;
                    }
                }
            }
        }
        (void)n_hal_nbr;

        is_ring[i] = (ring_bonds > 0) ? 1 : 0;
        if (ring_bonds >= 3) ring_fused_atoms += 1.0;
        is_sp2[i] = (a->aromatic || max_bo >= 1.8) ? 1 : 0;
        if (is_sp2[i] || ring_bonds >= 2) rigid_planar += 1.0;

        /* Unbranched acyclic saturated CH2 (for lamellar crystal packing) */
        is_ch2[i] = (a->element == ELEM_C && !a->aromatic && !is_ring[i] &&
                     deg == 2 && nh == 2 && max_bo < 1.3) ? 1 : 0;
        is_oh[i]  = (a->element == ELEM_O && nh > 0 && !bonded_to_carbonyl) ? 1 : 0;

        /* Polyhalogenated aromatic crystal packing */
        if ((a->element == ELEM_F || a->element == ELEM_Cl ||
             a->element == ELEM_Br || a->element == ELEM_I) && has_arom_nbr) {
            double hw = (a->element == ELEM_F) ? 0.5 :
                        (a->element == ELEM_Cl) ? 1.2 :
                        (a->element == ELEM_Br) ? 1.6 : 2.0;
            polyhal_arom += hw;
        }

        /* ---- Hypervalent semi-polar dipoles & Onsager local dipole energy ---- */
        if (a->element == ELEM_P && (has_dbl_o || has_dbl_s)) {
            double mu = has_dbl_o ? 3.85 : 2.80;
            double hba_b = has_dbl_o ? 1.05 : 0.65;
            hyper_po += 1.0;
            hyper_dipole_sum += mu;
            hyper_hba_sum += hba_b;
            full_tpsa += has_dbl_o ? 24.0 : 14.0;
            hydr_dipole_e -= (mu * mu) / (r * r * r);
            q_enh[i] += 0.45;
        } else if (a->element == ELEM_S && n_oxy_dbl >= 1) {
            double mu = (n_oxy_dbl >= 2) ? 4.45 : 3.95; /* sulfone vs sulfoxide */
            double hba_b = (n_oxy_dbl >= 2) ? 0.72 : 0.92;
            hyper_so += (double)n_oxy_dbl;
            hyper_dipole_sum += mu;
            hyper_hba_sum += hba_b * (double)n_oxy_dbl;
            full_tpsa += (n_oxy_dbl >= 2) ? 34.0 : 22.0;
            hydr_dipole_e -= (mu * mu) / (r * r * r);
            q_enh[i] += (n_oxy_dbl >= 2) ? 0.50 : 0.35;
        } else if (a->element == ELEM_N && (a->charge > 0 || n_oxy_nbr >= 1) && has_dbl_o) {
            /* Nitro or N-oxide */
            double mu = (n_oxy_nbr >= 2) ? 3.55 : 4.25;
            double hba_b = (n_oxy_nbr >= 2) ? 0.35 : 1.10;
            hyper_no += 1.0;
            hyper_dipole_sum += mu;
            hyper_hba_sum += hba_b;
            hydr_dipole_e -= (mu * mu) / (r * r * r);
            q_enh[i] += 0.35;
        }

        /* ---- Conjugated lactam / uracil / pyrazolone / amide resonance ---- */
        if (a->element == ELEM_C && has_dbl_o) {
            int n_adj_n = 0;
            bool n_in_ring = false;
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                int v = g->adj_to[e];
                const atom_t* avp = &mol->atoms[g->h2a[v]];
                if (avp->element == ELEM_N) {
                    n_adj_n++;
                    int bidx = atom_get_bond_to(&mol->atoms[ai], g->h2a[v]);
                    if (bidx >= 0 && mol->bonds[bidx].in_ring) n_in_ring = true;
                }
            }
            if (n_adj_n > 0) {
                double res_w = (double)n_adj_n * (a->aromatic || n_in_ring ? 1.4 : 1.0);
                if (a->aromatic || n_in_ring) {
                    lactam_res += res_w;
                    /* Zwitterionic lactam/uracil resonance dipole (3.8 D) */
                    double mu = 3.70 * (a->aromatic ? 1.15 : 1.0);
                    hydr_dipole_e -= (mu * mu) / (r * r * r);
                    full_tpsa += 9.5 * res_w;
                } else {
                    amide_chain += res_w;
                    double mu = 3.50;
                    hydr_dipole_e -= 0.7 * (mu * mu) / (r * r * r);
                }
            }
        }

        /* ---- Donor & acceptor strengths + acid/base classification ---- */
        double ds = 0.0, as = 0.0;
        is_acid[i] = 0;
        is_base[i] = 0;
        if (a->element == ELEM_O) {
            if (nh > 0) {
                ds = bonded_to_carbonyl ? 1.25 : (has_arom_nbr ? 1.05 : 0.85);
                if (bonded_to_carbonyl || bonded_to_po_so) { is_acid[i] = 1; n_acid++; }
            }
            if (a->charge < 0) {
                as = 1.35;
                is_acid[i] = 1; n_acid++;
            } else if (deg == 1 && nh == 0 && max_bo >= 1.8) {
                /* Check if P=O, S=O, lactam/amide C=O, or ketone/ester C=O */
                int v = g->adj_to[g->adj_off[i]];
                element_t ve = mol->atoms[g->h2a[v]].element;
                if (ve == ELEM_P) { as = 1.10; q_enh[i] -= 0.45; }
                else if (ve == ELEM_S) { as = 0.90; q_enh[i] -= 0.35; }
                else if (ve == ELEM_N) { as = 0.60; q_enh[i] -= 0.25; }
                else {
                    /* Check if carbonyl C is bonded to N (amide/lactam =O is a strong HBA!) */
                    bool c_has_n = false;
                    for (int e2 = g->adj_off[v]; e2 < g->adj_off[v + 1]; e2++) {
                        if (mol->atoms[g->h2a[g->adj_to[e2]]].element == ELEM_N) { c_has_n = true; break; }
                    }
                    as = c_has_n ? 0.85 : 0.58;
                    if (c_has_n) q_enh[i] -= 0.20;
                }
            } else if (a->charge == 0) {
                as = (nh > 0) ? 0.60 : (has_arom_nbr ? 0.35 : 0.52);
            }
        } else if (a->element == ELEM_N) {
            if (nh > 0) {
                ds = (a->charge > 0) ? 1.35 :
                     (bonded_to_carbonyl || bonded_to_po_so) ? 0.95 :
                     (a->aromatic ? 0.80 : 0.55);
            }
            if (a->charge > 0) {
                is_base[i] = 1; n_base++;
            } else if (!bonded_to_carbonyl && !bonded_to_po_so) {
                if (a->aromatic && nh == 0) {
                    as = 0.72; /* pyridine / pyrimidine / imidazole N */
                    if (deg == 2) { is_base[i] = 1; n_base++; }
                } else if (!a->aromatic && max_bo < 1.8 && !has_arom_nbr) {
                    as = 0.78; /* aliphatic basic amine */
                    is_base[i] = 1; n_base++;
                } else if (max_bo >= 1.8 && nh == 0) {
                    as = 0.55; /* imine / nitrile / amidine */
                    if (max_bo < 2.5) { is_base[i] = 1; n_base++; }
                } else if (!a->aromatic && has_arom_nbr) {
                    as = 0.42; /* aniline */
                }
            } else if (bonded_to_po_so && nh > 0) {
                is_acid[i] = 1; n_acid++; /* sulfonamide NH */
            }
        } else if (a->element == ELEM_S && nh > 0) {
            ds = 0.40;
            as = 0.30;
        }
        hbd_str[i] = ds;
        hba_str[i] = as;
        if (as > max_hba_str) max_hba_str = as;
        if (ds > 0.0) total_hbd += (double)nh;
        if (as > 0.0) total_hba += 1.0;
        shield_d[i] = 0.0;
        shield_a[i] = 0.0;

        /* ---- COSMO-RS heavy-atom cavity patch ---- */
        double f_exp = 1.0 - 0.22 * (double)deg - 0.11 * (double)nh;
        if (f_exp < 0.04) f_exp = 0.04;
        double ah = 4.0 * 3.14159265358979323846 * r * r * f_exp;
        a_heavy[i] = ah;
        double polz = (ep->polz > 0.0) ? ep->polz : 1.0;
        double ie_v = (ep->ie > 1.0) ? ep->ie : 11.26;
        disp_energy -= 0.0085 * ah * sqrt(polz * (ie_v / 11.26));

        double sig = -q_enh[i] / ah;
        if (a->charge == 0) {
            if (a->element == ELEM_C || a->element == ELEM_Si || a->element == ELEM_B) {
                if (sig >  0.0072) sig =  0.0072;
                if (sig < -0.0072) sig = -0.0072;
            } else if (a->element == ELEM_F) {
                sig *= 0.35; if (sig > 0.0065) sig = 0.0065; if (sig < -0.0065) sig = -0.0065;
            } else if (a->element == ELEM_Cl) {
                sig *= 0.30; if (sig > 0.0050) sig = 0.0050; if (sig < -0.0050) sig = -0.0050;
            } else if (a->element == ELEM_Br || a->element == ELEM_I) {
                sig *= 0.25; if (sig > 0.0040) sig = 0.0040; if (sig < -0.0040) sig = -0.0040;
            } else if (a->element == ELEM_O) {
                if (deg == 1 && nh == 0 && max_bo >= 1.8) sig *= 1.40;
                if (sig > 0.022) sig = 0.022; if (sig < -0.022) sig = -0.022;
            } else if (a->element == ELEM_N) {
                if (a->aromatic && nh > 0) sig *= 0.50;
                else if (bonded_to_carbonyl) sig *= 0.55;
                else if (nh == 0 && (a->aromatic || max_bo >= 1.8)) sig *= 1.70;
                if (sig > 0.022) sig = 0.022; if (sig < -0.022) sig = -0.022;
            } else {
                if (sig > 0.024) sig = 0.024; if (sig < -0.024) sig = -0.024;
            }
        } else {
            if (sig > 0.026) sig = 0.026; if (sig < -0.026) sig = -0.026;
        }
        s_heavy[i] = sig;

        /* Initial Kekule-invariant 1-WL color */
        uint64_t c0 = ((uint64_t)(unsigned)a->element) |
                      ((uint64_t)(a->charge + 8) << 8) |
                      ((uint64_t)(a->aromatic ? 1 : 0) << 14) |
                      ((uint64_t)(deg & 15) << 16) |
                      ((uint64_t)(nh & 15) << 20) |
                      ((uint64_t)is_ring[i] << 24);
        wl_col[i] = splitmix64(c0);
    }

    /* Count rotatable bonds & vicinal halogen / polyol / cooperative H-bond motifs */
    double coop_hb = 0.0, polyol_coop = 0.0, hal_clust = 0.0;
    for (int u = 0; u < n; u++) {
        int au = g->h2a[u];
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            if (v <= u) continue;
            int av = g->h2a[v];
            int bidx = atom_get_bond_to(&mol->atoms[au], av);
            bool in_r = (bidx >= 0) ? mol->bonds[bidx].in_ring : false;
            if (!in_r && g->adj_bo[e] < 1.3 && g->deg[u] > 1 && g->deg[v] > 1) {
                n_rot++;
            }
        }
    }

    /* =========================================================================
     * 1. Intramolecular Hydrogen Bonding (IMHB), RAHB, Salt Bridges &
     *    Cooperative / Vicinal Polarity (using exact cached g->dist)
     * ========================================================================= */
    double imhb5 = 0.0, imhb6 = 0.0, imhb7 = 0.0;
    double rahb_score = 0.0, imhb_max = 0.0, chameleon = 0.0;
    double vic_repul = 0.0;
    double sb_e = 0.0, sb_mind = 1e9;
    double dipole_span_sum = 0.0;

    for (int i = 0; i < n; i++) {
        const int16_t* drow = g->dist + (size_t)i * sn;
        element_t ei = mol->atoms[g->h2a[i]].element;
        bool i_hal = (ei == ELEM_F || ei == ELEM_Cl || ei == ELEM_Br || ei == ELEM_I);
        for (int j = i + 1; j < n; j++) {
            int d = drow[j];
            if (d <= 0) continue;

            /* Topological enhanced charge-dipole span */
            if (q_enh[i] * q_enh[j] < 0.0) {
                dipole_span_sum += (-q_enh[i] * q_enh[j]) * (double)d;
            }

            /* Vicinal polyol cooperative H-bond network (d(O,O) == 3: HO-C-C-OH) */
            if (d == 3 && is_oh[i] && is_oh[j]) polyol_coop += 1.0;

            /* Ortho/geminal halogen clustering (PCBs & cyclodiene cages) */
            if (i_hal && (d == 2 || d == 3)) {
                element_t ej = mol->atoms[g->h2a[j]].element;
                if (ej == ELEM_F || ej == ELEM_Cl || ej == ELEM_Br || ej == ELEM_I) {
                    hal_clust += (d == 2) ? 1.0 : 0.7;
                }
            }

            /* Bidirectional cooperative H-bond motif (uracil/amide/carboxyl: D..A at d=2) */
            if (d == 2) {
                if ((hbd_str[i] > 0.5 && hba_str[j] > 0.5) ||
                    (hbd_str[j] > 0.5 && hba_str[i] > 0.5)) {
                    coop_hb += 1.0;
                }
                if (tpsa[i] > 5.0 && tpsa[j] > 5.0 &&
                    ((hbd_str[i] > 0.0 && hbd_str[j] > 0.0) ||
                     (hba_str[i] > 0.5 && hba_str[j] > 0.5 && hbd_str[i] == 0.0 && hbd_str[j] == 0.0))) {
                    vic_repul += 1.0;
                }
            }

            /* Intramolecular zwitterionic salt-bridge between acidic and basic centers */
            if ((is_acid[i] && is_base[j]) || (is_base[i] && is_acid[j])) {
                sb_e += 1.0 / (1.0 + (double)d);
                if ((double)d < sb_mind) sb_mind = (double)d;
            }

            /* Intramolecular H-bond (IMHB) candidate at d = 3 (5-ring), 4 (6-ring), 5 (7-ring) */
            if (d >= 3 && d <= 5) {
                for (int dir = 0; dir < 2; dir++) {
                    int id = (dir == 0) ? i : j;
                    int ia = (dir == 0) ? j : i;
                    if (hbd_str[id] <= 0.0 || hba_str[ia] <= 0.0) continue;

                    /* Avoid false IMHB when both atoms are locked rigidly in the same small ring
                     * pointing outward (both ring atoms at d=3 with no exocyclic attachment) */
                    if (d == 3 && is_ring[id] && is_ring[ia]) continue;

                    double ring_w = (d == 4) ? 1.00 : ((d == 3) ? 0.65 : 0.45);
                    /* Check if path is conjugated / ortho-aromatic (Gilli RAHB!) */
                    bool conj_path = false;
                    int n_sp2_on_path = 0;
                    int n_ring_on_path = 0;
                    for (int k = 0; k < n; k++) {
                        if (k == id || k == ia) continue;
                        if (g->dist[(size_t)id * sn + (size_t)k] +
                            g->dist[(size_t)k * sn + (size_t)ia] == d) {
                            if (is_sp2[k]) n_sp2_on_path++;
                            if (is_ring[k]) n_ring_on_path++;
                        }
                    }
                    if (n_sp2_on_path >= d - 1) conj_path = true;

                    double strength = hbd_str[id] * hba_str[ia] * ring_w * (conj_path ? 1.35 : 0.85);
                    if (d == 3) imhb5 += 1.0;
                    else if (d == 4) imhb6 += 1.0;
                    else imhb7 += 1.0;

                    if (conj_path && (d == 4 || (d == 3 && n_ring_on_path >= 2))) {
                        rahb_score += strength;
                    } else if (!conj_path && d >= 4) {
                        chameleon += strength;
                    }
                    if (strength > imhb_max) imhb_max = strength;
                    if (strength > shield_d[id]) shield_d[id] = strength;
                    if (strength > shield_a[ia]) shield_a[ia] = strength;
                }
            }
        }
    }

    double shielded_tpsa = 0.0, masked_hbd = 0.0, masked_hba = 0.0;
    for (int i = 0; i < n; i++) {
        double sd = shield_d[i];
        double sa = shield_a[i];
        double s_comb = (sd > sa) ? sd : sa;
        /* Saturating polar shielding fraction in [0, 0.72] */
        double frac = (s_comb > 0.0) ? (0.72 * s_comb / (s_comb + 0.65)) : 0.0;
        shielded_tpsa += tpsa[i] * frac;
        if (hbd_str[i] > 0.0) {
            int nh = attached_h(mol, &mol->atoms[g->h2a[i]]);
            double fd = (sd > 0.0) ? (0.85 * sd / (sd + 0.55)) : 0.0;
            masked_hbd += (double)nh * (1.0 - fd);
        }
        if (hba_str[i] > 0.0) {
            double fa = (sa > 0.0) ? (0.75 * sa / (sa + 0.65)) : 0.0;
            masked_hba += (1.0 - fa);
        }
    }

    values[QIG_HBShield_Pairs5].d            = qig_clean(imhb5);
    values[QIG_HBShield_Pairs6].d            = qig_clean(imhb6);
    values[QIG_HBShield_Pairs7].d            = qig_clean(imhb7);
    values[QIG_HBShield_RAHB_Score].d        = qig_clean(rahb_score);
    values[QIG_HBShield_MaxStrength].d       = qig_clean(imhb_max);
    values[QIG_HBShield_ShieldedTPSA].d      = qig_clean(shielded_tpsa);
    values[QIG_HBShield_EffTPSA].d           = qig_clean(total_tpsa - shielded_tpsa);
    values[QIG_HBShield_ShieldFrac].d        = (total_tpsa > 1e-6) ? qig_clean(shielded_tpsa / total_tpsa) : 0.0;
    values[QIG_HBShield_MaskedHBD].d         = qig_clean(masked_hbd);
    values[QIG_HBShield_MaskedHBA].d         = qig_clean(masked_hba);
    values[QIG_HBShield_SaltBridge_E].d      = qig_clean(sb_e);
    values[QIG_HBShield_SaltBridge_MinD].d   = (sb_mind < 1e8) ? qig_clean(sb_mind) : 0.0;
    values[QIG_HBShield_Chameleon_Idx].d     = qig_clean(chameleon);
    values[QIG_HBShield_VicinalPol_Repul].d  = qig_clean(vic_repul);

    /* =========================================================================
     * 2. Hypervalent Semi-Polar Dipoles & Resonance Outputs
     * ========================================================================= */
    values[QIG_DipoleRes_HyperPO].d          = qig_clean(hyper_po);
    values[QIG_DipoleRes_HyperSO].d          = qig_clean(hyper_so);
    values[QIG_DipoleRes_HyperNO].d          = qig_clean(hyper_no);
    values[QIG_DipoleRes_HyperSum].d         = qig_clean(hyper_dipole_sum);
    values[QIG_DipoleRes_HyperHBA].d         = qig_clean(hyper_hba_sum);
    values[QIG_DipoleRes_LactamRes].d        = qig_clean(lactam_res);
    values[QIG_DipoleRes_AmideChain].d       = qig_clean(amide_chain);
    values[QIG_DipoleRes_CoopHB].d           = qig_clean(coop_hb);
    values[QIG_DipoleRes_PolyolCoop].d       = qig_clean(polyol_coop);
    values[QIG_DipoleRes_FullTPSA].d         = qig_clean(full_tpsa);
    values[QIG_DipoleRes_HydrDipoleE].d      = qig_clean(hydr_dipole_e);
    values[QIG_DipoleRes_ChargeDipoleSpan].d = qig_clean(dipole_span_sum / (double)n);
    values[QIG_DipoleRes_ZwitterPot].d       = qig_clean((n_acid > 0 && n_base > 0) ? sqrt((double)(n_acid * n_base)) : 0.0);
    values[QIG_DipoleRes_MaxHBA_Strength].d  = qig_clean(max_hba_str);

    /* =========================================================================
     * 3. 5-Round 1-WL Automorphism Symmetry & Crystal Packing Physics
     * ========================================================================= */
    for (int round = 0; round < 5; round++) {
        for (int u = 0; u < n; u++) {
            uint64_t nbrs[16];
            int k = 0;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1] && k < 16; e++) {
                int v = g->adj_to[e];
                uint64_t bcls = (g->adj_bo[e] >= 2.5) ? 3ULL :
                                (g->adj_bo[e] >= 1.8) ? 2ULL :
                                (g->adj_bo[e] >= 1.3) ? 1ULL : 0ULL;
                nbrs[k++] = splitmix64(wl_col[v] ^ (bcls * 0x517cc1b727220a95ULL));
            }
            /* Insertion sort neighbor hashes for strict atom-order invariance */
            for (int a = 1; a < k; a++) {
                uint64_t key = nbrs[a];
                int b = a - 1;
                while (b >= 0 && nbrs[b] > key) { nbrs[b + 1] = nbrs[b]; b--; }
                nbrs[b + 1] = key;
            }
            uint64_t h = splitmix64(wl_col[u] ^ ((uint64_t)k << 48));
            for (int a = 0; a < k; a++) {
                h = splitmix64(h ^ (nbrs[a] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
            }
            wl_next[u] = h;
        }
        memcpy(wl_col, wl_next, sn * sizeof(uint64_t));
    }

    qsort(wl_col, sn, sizeof(uint64_t), cmp_u64);
    int n_orbits = 0;
    int max_orbit = 0;
    double sym_ent = 0.0;
    for (int i = 0; i < n; ) {
        int j = i + 1;
        while (j < n && wl_col[j] == wl_col[i]) j++;
        int sz = j - i;
        n_orbits++;
        if (sz > max_orbit) max_orbit = sz;
        if (sz > 1) sym_ent += (double)sz * log((double)sz);
        i = j;
    }
    double sym_ratio = (n_orbits > 0) ? ((double)n / (double)n_orbits) : 1.0;
    double carnelley_sym = log(sym_ratio) + sym_ent / (double)n;

    /* Longest unbranched aliphatic CH2 run (BFS/DFS on CH2-only subgraph) */
    int max_aliph_run = 0;
    int ch2_count = 0;
    for (int i = 0; i < n; i++) {
        if (!is_ch2[i]) continue;
        ch2_count++;
        int ch2_deg = 0;
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            if (is_ch2[g->adj_to[e]]) ch2_deg++;
        }
        if (ch2_deg <= 1) {
            /* Walk chain from endpoint */
            int prev = -1, cur = i, len = 1;
            while (len < n) {
                int nxt = -1;
                for (int e = g->adj_off[cur]; e < g->adj_off[cur + 1]; e++) {
                    int v = g->adj_to[e];
                    if (v != prev && is_ch2[v]) { nxt = v; break; }
                }
                if (nxt < 0) break;
                prev = cur; cur = nxt; len++;
            }
            if (len > max_aliph_run) max_aliph_run = len;
        }
    }

    double rigid_frac = rigid_planar / (double)n;
    double flex_ent = log(1.0 + (double)n_rot);
    double hb_lat = sqrt(total_hbd * total_hba) / (1.0 + 0.15 * (double)n_rot);
    /* First-principles Carnelley-Yalkowsky melting-point proxy:
     * H_pack / S_melt, where symmetry reduces S_melt and rigid/halogen/H-bond/chain raises H_pack */
    double h_pack = 1.0 + 0.45 * (double)n * rigid_frac + 1.8 * polyhal_arom +
                    0.55 * (double)max_aliph_run + 3.2 * hb_lat + 1.5 * lactam_res;
    double s_melt = 5.65 + 1.05 * (double)n_rot - 0.85 * carnelley_sym;
    if (s_melt < 1.5) s_melt = 1.5;
    double tm_proxy = h_pack / s_melt;

    values[QIG_Crystal_WL_Orbits].d       = (double)n_orbits;
    values[QIG_Crystal_SymRatio].d        = qig_clean(sym_ratio);
    values[QIG_Crystal_SymEntropy].d      = qig_clean(carnelley_sym);
    values[QIG_Crystal_MaxOrbitFrac].d    = qig_clean((double)max_orbit / (double)n);
    values[QIG_Crystal_MaxAliphRun].d     = (double)max_aliph_run;
    values[QIG_Crystal_AliphChainFrac].d  = qig_clean((double)ch2_count / (double)n);
    values[QIG_Crystal_PolyHalArom].d     = qig_clean(polyhal_arom);
    values[QIG_Crystal_RigidPlanarFrac].d = qig_clean(rigid_frac);
    values[QIG_Crystal_FlexEntropy].d     = qig_clean(flex_ent);
    values[QIG_Crystal_Tm_Proxy].d        = qig_clean(tm_proxy);
    values[QIG_Crystal_RingFusedRatio].d  = qig_clean(ring_fused_atoms / (double)n);
    values[QIG_Crystal_HalogenClust].d    = qig_clean(hal_clust);
    values[QIG_Crystal_HBondLattice].d    = qig_clean(hb_lat);

    /* =========================================================================
     * 4a. Compact 2D COSMO-RS Core (10 non-collinear descriptors)
     * ========================================================================= */
    double gse_proxy = 0.0;
    {
        for (int u = 0; u < n; u++) {
            int deg = g->deg[u];
            double sm = s_heavy[u];
            if (deg > 0) {
                double nb = 0.0;
                for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) nb += s_heavy[g->adj_to[e]];
                sm = 0.80 * s_heavy[u] + 0.20 * (nb / (double)deg);
            }
            const atom_t* au = &mol->atoms[g->h2a[u]];
            if (au->charge == 0 && (au->element == ELEM_C || au->element == ELEM_F ||
                                    au->element == ELEM_Cl || au->element == ELEM_Br ||
                                    au->element == ELEM_I)) {
                if (sm >  0.0075) sm =  0.0075;
                if (sm < -0.0075) sm = -0.0075;
            }
            s_smooth[u] = sm;
        }

        double prof[COSMO_NBINS] = {0};
        double m0 = 0.0, m2 = 0.0, m3 = 0.0;
        for (int i = 0; i < n; i++) {
            const atom_t* a = &mol->atoms[g->h2a[i]];
            int nh = attached_h(mol, a);
            double ah = a_heavy[i], sh = s_smooth[i];
            cosmo_accum_patch(ah, sh, prof);
            double s100 = sh * 100.0;
            m0 += ah;
            m2 += ah * s100 * s100;
            m3 += ah * s100 * s100 * s100;

            if (nh > 0) {
                double qh = 0.018, ah_each = 5.50;
                if (a->element == ELEM_O) {
                    ah_each = 6.00; qh = 0.132 + ((a->charge > 0) ? 0.05 * (double)a->charge : 0.0);
                } else if (a->element == ELEM_N) {
                    ah_each = 6.00; qh = 0.105 + (a->aromatic ? 0.022 : 0.0) + ((a->charge > 0) ? 0.06 * (double)a->charge : 0.0);
                } else if (a->element == ELEM_S) {
                    ah_each = 5.80; qh = 0.068;
                } else if (a->element == ELEM_C) {
                    double max_bo = 1.0;
                    for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) if (g->adj_bo[e] > max_bo) max_bo = g->adj_bo[e];
                    if (a->aromatic) qh = 0.036;
                    else if (max_bo >= 2.5) qh = 0.055;
                    else if (max_bo >= 1.8) qh = 0.028;
                    else qh = 0.015;
                    if (q[i] > 0.0) qh += 0.08 * q[i];
                }
                double a_htot = (double)nh * ah_each;
                disp_energy -= 0.0055 * a_htot;
                double sig_h = 0.82 * (-qh / ah_each) + 0.18 * s_heavy[i];
                if (sig_h > 0.024) sig_h = 0.024;
                if (sig_h < -0.024) sig_h = -0.024;
                cosmo_accum_patch(a_htot, sig_h, prof);
                double sh100 = sig_h * 100.0;
                m0 += a_htot;
                m2 += a_htot * sh100 * sh100;
                m3 += a_htot * sh100 * sh100 * sh100;
            }
        }

        if (m0 > 1e-9) {
            double p_norm[COSMO_NBINS];
            double ent = 0.0;
            for (int b = 0; b < COSMO_NBINS; b++) {
                p_norm[b] = prof[b] / m0;
                if (p_norm[b] > 1e-12) ent -= p_norm[b] * log(p_norm[b]);
            }
            double mu_self[COSMO_NBINS];
            double mis_self = 0.0, hb_self = 0.0;
            cosmo_solve_mu_self(p_norm, mu_self, &mis_self, &hb_self);

            double mu_w_liq = 0.0, mu_o_liq = 0.0, mu_s = 0.0, mu_w_gas = 0.0;
            const double inv_aeff = 1.0 / COSMO_AEFF;
            for (int b = 0; b < COSMO_NBINS; b++) {
                double nseg = prof[b] * inv_aeff;
                mu_w_liq += nseg * COSMO_MU_WATER[b];
                mu_o_liq += nseg * COSMO_MU_OCT[b];
                mu_s     += nseg * mu_self[b];
                mu_w_gas += nseg * (COSMO_MU_WATER[b] - COSMO_WATER_REF);
            }
            double dg_sol_self = mu_w_liq - mu_s;
            gse_proxy = -0.10 * dg_sol_self - 0.35 * tm_proxy;

            values[QIG_COSMO_Prof_Ent].d    = qig_clean(ent / log((double)COSMO_NBINS));
            values[QIG_COSMO_M2_Dens].d     = qig_clean(m2 / m0);
            values[QIG_COSMO_M3].d          = qig_clean(m3);
            values[QIG_COSMO_Mu_Self].d     = qig_clean(mu_s);
            values[QIG_COSMO_dG_OctWat].d   = qig_clean(mu_o_liq - mu_w_liq);
            values[QIG_COSMO_dG_SolSelf].d  = qig_clean(dg_sol_self);
            values[QIG_COSMO_Misfit_Self].d = qig_clean(mis_self);
            values[QIG_COSMO_HB_Self].d     = qig_clean(hb_self);
            values[QIG_COSMO_Prof_00].d     = qig_clean(prof[4]);
            values[QIG_COSMO_dG_Hyd_Tot].d  = qig_clean(mu_w_gas + disp_energy);
        }
    }
    values[QIG_Crystal_GSE_Proxy].d = qig_clean(gse_proxy);

    /* =========================================================================
     * 4b. Compact Cheeger p-Laplacian Interface Core (4 descriptors)
     * ========================================================================= */
    if (g->heavy_edges > 0) {
        const double* sigs[3] = { q, lipo, tpsa };
        double e1[3] = {0}, e2[3] = {0}, e4[3] = {0};
        int m = 0;
        for (int u = 0; u < n; u++) {
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int v = g->adj_to[e];
                if (v <= u) continue;
                m++;
                for (int c = 0; c < 3; c++) {
                    double d = fabs(sigs[c][u] - sigs[c][v]);
                    double d2 = d * d;
                    e1[c] += d;
                    e2[c] += d2;
                    e4[c] += d2 * d2;
                }
            }
        }
        if (m > 0) {
            double inv_m = 1.0 / (double)m;
            double inv_n = 1.0 / (double)n;
            double mad[3];
            for (int c = 0; c < 3; c++) {
                double mu = 0.0;
                for (int i = 0; i < n; i++) mu += sigs[c][i];
                mu *= inv_n;
                double s = 0.0;
                for (int i = 0; i < n; i++) s += fabs(sigs[c][i] - mu);
                mad[c] = s * inv_n;
                e1[c] *= inv_m;
                e2[c] = sqrt(e2[c] * inv_m);
                e4[c] = pow(e4[c] * inv_m, 0.25);
            }
            values[QIG_PLap_Q_Cheeger].d    = qig_clean(mad[0] > 1e-9 ? (e1[0] / mad[0]) : 0.0);
            values[QIG_PLap_Lipo_Cheeger].d = qig_clean(mad[1] > 1e-9 ? (e1[1] / mad[1]) : 0.0);
            values[QIG_PLap_Lipo_Kurt].d    = qig_clean(e2[1] > 1e-9 ? (e4[1] / e2[1]) : 0.0);
            values[QIG_PLap_TPSA_Cheeger].d = qig_clean(mad[2] > 1e-9 ? (e1[2] / mad[2]) : 0.0);
        }
    }

    if (dbuf != stack_d) free(dbuf);
    if (u8buf != stack_u8) free(u8buf);
    if (u64buf != stack_u64) free(u64buf);
    return NUM_QSAR_INFOGEO_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_infogeo_all, NUM_QSAR_INFOGEO_DESCRIPTORS)

#define QSAR_INFOGEO_LIST(X) \
    /* 1. Intramolecular Hydrogen Bonding & Chameleonic Polar Shielding (14) */ \
    X(HBShield_Pairs5,             DESC_CATEGORY_PROPERTIES, "Count of 5-membered topological IMHB donor-acceptor pairs") \
    X(HBShield_Pairs6,             DESC_CATEGORY_PROPERTIES, "Count of 6-membered topological IMHB donor-acceptor pairs") \
    X(HBShield_Pairs7,             DESC_CATEGORY_PROPERTIES, "Count of 7-membered topological IMHB donor-acceptor pairs") \
    X(HBShield_RAHB_Score,         DESC_CATEGORY_ENERGETIC,  "Gilli Resonance-Assisted Hydrogen Bond (RAHB) strength") \
    X(HBShield_MaxStrength,        DESC_CATEGORY_ENERGETIC,  "Strongest intramolecular H-bond pair closure strength") \
    X(HBShield_ShieldedTPSA,       DESC_CATEGORY_PROPERTIES, "Polar surface area shielded by intramolecular H-bonds") \
    X(HBShield_EffTPSA,            DESC_CATEGORY_PROPERTIES, "Effective solvent-exposed TPSA after IMHB shielding") \
    X(HBShield_ShieldFrac,         DESC_CATEGORY_PROPERTIES, "Fraction of TPSA shielded by intramolecular H-bonds") \
    X(HBShield_MaskedHBD,          DESC_CATEGORY_PROPERTIES, "Effective solvent-exposed HBD count after IMHB masking") \
    X(HBShield_MaskedHBA,          DESC_CATEGORY_PROPERTIES, "Effective solvent-exposed HBA count after IMHB masking") \
    X(HBShield_SaltBridge_E,       DESC_CATEGORY_ELECTRONIC, "Intramolecular zwitterionic salt-bridge stabilization") \
    X(HBShield_SaltBridge_MinD,    DESC_CATEGORY_STERIC,     "Shortest topological distance between acid and base sites") \
    X(HBShield_Chameleon_Idx,      DESC_CATEGORY_PROPERTIES, "Flexible-chain chameleonic IMHB folding capacity") \
    X(HBShield_VicinalPol_Repul,   DESC_CATEGORY_ELECTRONIC, "Vicinal like-polarity crowding count") \
    /* 2. Hypervalent Semi-Polar Dipoles & Conjugated Lactam/Urea Resonance (14) */ \
    X(DipoleRes_HyperPO,       DESC_CATEGORY_ELECTRONIC, "Hypervalent phosphoryl P=O/P=S semi-polar group count") \
    X(DipoleRes_HyperSO,       DESC_CATEGORY_ELECTRONIC, "Hypervalent sulfoxide/sulfone S=O bond count") \
    X(DipoleRes_HyperNO,       DESC_CATEGORY_ELECTRONIC, "Semi-polar N-oxide and nitro group count") \
    X(DipoleRes_HyperSum,      DESC_CATEGORY_ELECTRONIC, "Total hypervalent semi-polar ylide dipole sum (Debye)") \
    X(DipoleRes_HyperHBA,      DESC_CATEGORY_PROPERTIES, "Hypervalent semi-polar H-bond acceptor basicity sum") \
    X(DipoleRes_LactamRes,     DESC_CATEGORY_ELECTRONIC, "Cyclic lactam/uracil/pyrazolone N-C(=O) resonance score") \
    X(DipoleRes_AmideChain,    DESC_CATEGORY_ELECTRONIC, "Acyclic amide/urea/carbamate resonance score") \
    X(DipoleRes_CoopHB,        DESC_CATEGORY_PROPERTIES, "Bidirectional cooperative H-bond water-bridge motifs") \
    X(DipoleRes_PolyolCoop,    DESC_CATEGORY_PROPERTIES, "Vicinal polyol cooperative OH network count") \
    X(DipoleRes_FullTPSA,      DESC_CATEGORY_PROPERTIES, "All-heteroatom TPSA including P, S and lactam resonance") \
    X(DipoleRes_HydrDipoleE,   DESC_CATEGORY_ENERGETIC,  "Onsager local reaction-field dipole hydration energy") \
    X(DipoleRes_ChargeDipoleSpan, DESC_CATEGORY_ELECTRONIC, "Enhanced topological opposite-charge dipole span") \
    X(DipoleRes_ZwitterPot,    DESC_CATEGORY_ELECTRONIC, "Amphoteric/zwitterionic microspecies coexistence index") \
    X(DipoleRes_MaxHBA_Strength, DESC_CATEGORY_PROPERTIES, "Peak single-site H-bond acceptor basicity") \
    /* 3. WL Graph Symmetry, Carnelley Entropy & Crystal Packing (14) */ \
    X(Crystal_WL_Orbits,       DESC_CATEGORY_STERIC,     "5-round 1-WL color-refinement symmetry orbit count") \
    X(Crystal_SymRatio,        DESC_CATEGORY_STERIC,     "Graph automorphism symmetry degeneracy ratio n/orbits") \
    X(Crystal_SymEntropy,      DESC_CATEGORY_ENERGETIC,  "Carnelley rotational/automorphism symmetry entropy") \
    X(Crystal_MaxOrbitFrac,    DESC_CATEGORY_STERIC,     "Largest 1-WL symmetry equivalence class fraction") \
    X(Crystal_MaxAliphRun,     DESC_CATEGORY_STERIC,     "Longest unbranched saturated CH2 polymethylene chain") \
    X(Crystal_AliphChainFrac,  DESC_CATEGORY_STERIC,     "Fraction of heavy atoms in acyclic CH2 chains") \
    X(Crystal_PolyHalArom,     DESC_CATEGORY_PROPERTIES, "Polarizability-weighted aryl halogen crystal packing") \
    X(Crystal_RigidPlanarFrac, DESC_CATEGORY_STERIC,     "Fraction of atoms in rigid sp2/ring crystal cores") \
    X(Crystal_FlexEntropy,     DESC_CATEGORY_ENERGETIC,  "Log conformational fusion entropy ln(1 + N_rot)") \
    X(Crystal_Tm_Proxy,        DESC_CATEGORY_ENERGETIC,  "First-principles Carnelley-Yalkowsky melting-point proxy") \
    X(Crystal_GSE_Proxy,       DESC_CATEGORY_PROPERTIES, "First-principles General Solubility Equation proxy") \
    X(Crystal_RingFusedRatio,  DESC_CATEGORY_STERIC,     "Fused-ring bridgehead atom density") \
    X(Crystal_HalogenClust,    DESC_CATEGORY_STERIC,     "Geminal and ortho halogen crowding count") \
    X(Crystal_HBondLattice,    DESC_CATEGORY_ENERGETIC,  "Rigid crystal H-bond lattice cohesion index") \
    /* 4. Compact COSMO-RS Self-Consistent & Cheeger p-Laplacian Core (14) */ \
    X(COSMO_Prof_Ent,          DESC_CATEGORY_PROPERTIES, "COSMO-RS normalized sigma-profile Shannon entropy") \
    X(COSMO_M2_Dens,           DESC_CATEGORY_ELECTRONIC, "COSMO-RS surface polarity density M2/Area") \
    X(COSMO_M3,                DESC_CATEGORY_ELECTRONIC, "COSMO-RS 3rd sigma-moment (HBA/HBD asymmetry)") \
    X(COSMO_Mu_Self,           DESC_CATEGORY_ENERGETIC,  "COSMO-RS self-consistent pure-liquid chemical potential") \
    X(COSMO_dG_OctWat,         DESC_CATEGORY_ENERGETIC,  "COSMO-RS octanol-to-water transfer free energy") \
    X(COSMO_dG_SolSelf,        DESC_CATEGORY_ENERGETIC,  "COSMO-RS aqueous activity potential mu_water - mu_self") \
    X(COSMO_Misfit_Self,       DESC_CATEGORY_ENERGETIC,  "COSMO-RS pure-liquid electrostatic self-misfit density") \
    X(COSMO_HB_Self,           DESC_CATEGORY_ENERGETIC,  "COSMO-RS pure-liquid H-bond cohesive density") \
    X(COSMO_Prof_00,           DESC_CATEGORY_PROPERTIES, "COSMO-RS sigma-profile nonpolar area bin 0.000 e/A^2") \
    X(COSMO_dG_Hyd_Tot,        DESC_CATEGORY_ENERGETIC,  "COSMO-RS total hydration potential (elec+HB+disp)") \
    X(PLap_Lipo_Cheeger,       DESC_CATEGORY_PROPERTIES, "Cheeger cut conductance E1/MAD of Crippen LogP") \
    X(PLap_Lipo_Kurt,          DESC_CATEGORY_PROPERTIES, "Gradient intermittency kurtosis E4/E2 of Crippen LogP") \
    X(PLap_Q_Cheeger,          DESC_CATEGORY_ELECTRONIC, "Cheeger cut conductance E1/MAD of Gasteiger charge") \
    X(PLap_TPSA_Cheeger,       DESC_CATEGORY_PROPERTIES, "Cheeger cut conductance E1/MAD of Ertl TPSA")

#define DEFINE_QIG_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QIG_##key, value); \
}
QSAR_INFOGEO_LIST(DEFINE_QIG_FN)

void descriptors_register_qsar_infogeo(void) {
#define DEFINE_QIG_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_INFOGEO_LIST(DEFINE_QIG_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_INFOGEO_DESCRIPTORS,
                   "Missing QSAR infogeo descriptor definition");
    for (int i = 0; i < NUM_QSAR_INFOGEO_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
