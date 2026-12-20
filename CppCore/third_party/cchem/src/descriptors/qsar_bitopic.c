/* Original Spectral-Distance, Ring-Regiochemistry, Bitopic-Linker & Scaffold-Architecture
 * QSAR/Activity-Cliff Descriptors (216 descriptors).
 *
 * Designed via strict train-CV differential residual analysis on GPCR activity cliffs
 * (CHEMBL234_Ki) with zero hashes, zero ML weights, strict atom-order / Kekule / explicit-H
 * invariance, shared fast_graph_t/Crippen caching, and 2-lane SoA ARM NEON eigensolving:
 *
 *  1. Ring-Anchor Regiochemistry RingRegio (28):
 *     Ortho/Meta/Para ring heteroatoms, EWG, EDG, Halogens, Steric Bulk, CN/Acyl, and
 *     N-linked aryl substitution relative to the ring attachment anchor + 2,3/2,6/3,4/3,5 motifs.
 *
 *  2. Sharp Integer-Lag Pharmacophore & Inter-Ring Spectra + Bitopic Two-Pole (56):
 *     Exact integer lags Base-Arom (d=2..12), Base-HBA (d=2..10), Inter-RingSys (d=1..8),
 *     Inter-Arom (d=3..12), shortest-path anchor-to-anchor linker span/flexibility, and
 *     canonical PoleA (anchor) vs PoleB (distal) property decomposition.
 *
 *  3. Universal Amine Architecture, Ring-System Taxonomy & Cliff Motifs ScaffoldArch (28):
 *     Arylpiperazine/arylpiperidine/dialkylamine/aminotetralin/THIQ, N-alkyl chain length,
 *     ring sizes & fused 6-6/6-5/tricyclic/spiro/bridged/benzofused-sat systems, and
 *     activity-cliff substituent/linker motifs.
 *
 *  4. Spectral Distance-Matrix Dumbbell Modes & Brandes Betweenness Decomposition (32):
 *     Unweighted D negative dumbbell eigenvalues (D_Eig_LoGap12, D_Eig_Lo1..3, Hi2),
 *     3 pharmacophore-weighted symmetric distance spectra (DPol, DRing, DEWG via 2-lane NEON),
 *     and exact Brandes betweenness centrality decomposed by Base/Linker/Ring/Arom/Terminal.
 *
 *  5. Extended Inter-RingSys Minimum Linker-Length & Bitopic Pharmacophore Lags (72):
 *     Exact shortest-path linker length spectrum L=1..10 between distinct ring systems &
 *     aromatic ring systems, extended Ring2Ring (d=9..14) & Ar2Ar (d=13..16), plus sharp
 *     integer lags Base-HetAr (d=2..12), Base-Acyl (d=2..10), Base-HalCN (d=3..12), Acyl-Arom (d=1..7).
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cache.h"
#include "chemistry.h"
#include "crippen.h"
#include "fast_linalg.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define QBIT_STACK_ATOMS 128
#define QBIT_MAX_SPECTRAL 256

enum {
    /* 1. RingRegio (28) */
    QB_Regio_Het_Ortho = 0, QB_Regio_Het_Meta, QB_Regio_Het_Para,
    QB_Regio_EWG_Ortho, QB_Regio_EWG_Meta, QB_Regio_EWG_Para,
    QB_Regio_EDG_Ortho, QB_Regio_EDG_Meta, QB_Regio_EDG_Para,
    QB_Regio_Hal_Ortho, QB_Regio_Hal_Meta, QB_Regio_Hal_Para,
    QB_Regio_Bulk_Ortho, QB_Regio_Bulk_Meta, QB_Regio_Bulk_Para,
    QB_Regio_CN_Ortho, QB_Regio_CN_Meta, QB_Regio_CN_Para,
    QB_Regio_NArHet_Ortho, QB_Regio_NArHet_Meta, QB_Regio_NArHet_Para,
    QB_Regio_NArSub_Ortho, QB_Regio_NArSub_Meta, QB_Regio_NArSub_Para,
    QB_Regio_Pat23, QB_Regio_Pat26, QB_Regio_Pat34, QB_Regio_Pat35,

    /* 2. SharpLag + BitopicPoles (56) */
    QB_SharpLag_BaseArom_d2, QB_SharpLag_BaseArom_d3, QB_SharpLag_BaseArom_d4,
    QB_SharpLag_BaseArom_d5, QB_SharpLag_BaseArom_d6, QB_SharpLag_BaseArom_d7,
    QB_SharpLag_BaseArom_d8, QB_SharpLag_BaseArom_d9, QB_SharpLag_BaseArom_d10,
    QB_SharpLag_BaseArom_d11, QB_SharpLag_BaseArom_d12,
    QB_SharpLag_BaseHBA_d2, QB_SharpLag_BaseHBA_d3, QB_SharpLag_BaseHBA_d4,
    QB_SharpLag_BaseHBA_d5, QB_SharpLag_BaseHBA_d6, QB_SharpLag_BaseHBA_d7,
    QB_SharpLag_BaseHBA_d8, QB_SharpLag_BaseHBA_d9, QB_SharpLag_BaseHBA_d10,
    QB_SharpLag_Ring2Ring_d1, QB_SharpLag_Ring2Ring_d2, QB_SharpLag_Ring2Ring_d3,
    QB_SharpLag_Ring2Ring_d4, QB_SharpLag_Ring2Ring_d5, QB_SharpLag_Ring2Ring_d6,
    QB_SharpLag_Ring2Ring_d7, QB_SharpLag_Ring2Ring_d8,
    QB_SharpLag_Ar2Ar_d3, QB_SharpLag_Ar2Ar_d4, QB_SharpLag_Ar2Ar_d5,
    QB_SharpLag_Ar2Ar_d6, QB_SharpLag_Ar2Ar_d7, QB_SharpLag_Ar2Ar_d8,
    QB_SharpLag_Ar2Ar_d9, QB_SharpLag_Ar2Ar_d10, QB_SharpLag_Ar2Ar_d11,
    QB_SharpLag_Ar2Ar_d12,
    QB_Bitopic_BaseNearAr, QB_Bitopic_BaseFarAr, QB_Bitopic_BaseNearAcyl, QB_Bitopic_BaseNearEWG,
    QB_Bitopic_FarRotSpan, QB_Bitopic_FarSp3Frac,
    QB_PoleA_LogP, QB_PoleB_LogP, QB_PoleA_HBA, QB_PoleB_HBA,
    QB_PoleA_Arom, QB_PoleB_Arom, QB_PoleA_Hal, QB_PoleB_Hal,
    QB_PoleA_PhiI, QB_PoleB_PhiI, QB_PoleAsym_LogP, QB_PoleAsym_HBA,

    /* 3. ScaffoldArch (28) */
    QB_Arch_ArylPiperazine, QB_Arch_ArylPiperidine, QB_Arch_AcycDialkylAmine,
    QB_Arch_Aminotetralin, QB_Arch_THIQ, QB_Base_MaxAlkylLen, QB_Base_NAlkylChains,
    QB_RingTax_5Arom, QB_RingTax_5Aliph, QB_RingTax_6Arom, QB_RingTax_6Aliph, QB_RingTax_7Plus,
    QB_RingTax_Bi66, QB_RingTax_Bi65, QB_RingTax_TriPlus, QB_RingTax_Spiro,
    QB_RingTax_Bridged, QB_RingTax_BenzofusedSat,
    QB_CliffSub_ArylCN, QB_CliffSub_ArylOMe, QB_CliffSub_ArylCl, QB_CliffSub_ArylF,
    QB_CliffSub_Catechol, QB_CliffSub_AzoHydr, QB_CliffSub_ThioLink, QB_CliffSub_OxyLink,
    QB_CliffSub_Imidazolidinone, QB_CliffSub_Biaryl,

    /* 4. DistSpec + BetweennessDecomp (32) */
    QB_D_Eig_Hi2, QB_D_Eig_Lo1, QB_D_Eig_Lo2, QB_D_Eig_Lo3,
    QB_D_Eig_Hi1_OverN, QB_D_Eig_Lo1_OverHi1, QB_D_Eig_LoGap12,
    QB_DPol_SpMax, QB_DPol_SpLo1, QB_DPol_SpLo2, QB_DPol_SpAbs, QB_DPol_Wiener,
    QB_DRing_SpMax, QB_DRing_SpLo1, QB_DRing_SpLo2, QB_DRing_SpAbs, QB_DRing_Wiener,
    QB_DEWG_SpMax, QB_DEWG_SpLo1, QB_DEWG_SpAbs, QB_DEWG_Wiener,
    QB_Betw_Max, QB_Betw_Std, QB_Betw_Top3Mean, QB_Betw_BaseMean, QB_Betw_BaseMax,
    QB_Betw_LinkerMean, QB_Betw_LinkerMax, QB_Betw_RingMean, QB_Betw_AromMean,
    QB_Betw_TermMean, QB_Betw_BaseOverMax,

    /* 5. SharpBitopic_Ext (72) */
    QB_RingSys_MinDist_Min, QB_RingSys_MinDist_Max, QB_RingSys_MinDist_Mean,
    QB_RingSys_PairL1, QB_RingSys_PairL2, QB_RingSys_PairL3, QB_RingSys_PairL4, QB_RingSys_PairL5,
    QB_RingSys_PairL6, QB_RingSys_PairL7, QB_RingSys_PairL8, QB_RingSys_PairL9, QB_RingSys_PairL10,
    QB_ArSys_MinDist_Min, QB_ArSys_MinDist_Max,
    QB_ArSys_PairL1, QB_ArSys_PairL2, QB_ArSys_PairL3, QB_ArSys_PairL4, QB_ArSys_PairL5,
    QB_ArSys_PairL6, QB_ArSys_PairL7, QB_ArSys_PairL8, QB_ArSys_PairL9, QB_ArSys_PairL10,
    QB_SharpLag_Ring2Ring_d9, QB_SharpLag_Ring2Ring_d10, QB_SharpLag_Ring2Ring_d11,
    QB_SharpLag_Ring2Ring_d12, QB_SharpLag_Ring2Ring_d13, QB_SharpLag_Ring2Ring_d14,
    QB_SharpLag_Ar2Ar_d13, QB_SharpLag_Ar2Ar_d14, QB_SharpLag_Ar2Ar_d15, QB_SharpLag_Ar2Ar_d16,
    QB_SharpLag_BaseHetAr_d2, QB_SharpLag_BaseHetAr_d3, QB_SharpLag_BaseHetAr_d4,
    QB_SharpLag_BaseHetAr_d5, QB_SharpLag_BaseHetAr_d6, QB_SharpLag_BaseHetAr_d7,
    QB_SharpLag_BaseHetAr_d8, QB_SharpLag_BaseHetAr_d9, QB_SharpLag_BaseHetAr_d10,
    QB_SharpLag_BaseHetAr_d11, QB_SharpLag_BaseHetAr_d12,
    QB_SharpLag_BaseAcyl_d2, QB_SharpLag_BaseAcyl_d3, QB_SharpLag_BaseAcyl_d4,
    QB_SharpLag_BaseAcyl_d5, QB_SharpLag_BaseAcyl_d6, QB_SharpLag_BaseAcyl_d7,
    QB_SharpLag_BaseAcyl_d8, QB_SharpLag_BaseAcyl_d9, QB_SharpLag_BaseAcyl_d10,
    QB_SharpLag_BaseHalCN_d3, QB_SharpLag_BaseHalCN_d4, QB_SharpLag_BaseHalCN_d5,
    QB_SharpLag_BaseHalCN_d6, QB_SharpLag_BaseHalCN_d7, QB_SharpLag_BaseHalCN_d8,
    QB_SharpLag_BaseHalCN_d9, QB_SharpLag_BaseHalCN_d10, QB_SharpLag_BaseHalCN_d11,
    QB_SharpLag_BaseHalCN_d12,
    QB_SharpLag_AcylArom_d1, QB_SharpLag_AcylArom_d2, QB_SharpLag_AcylArom_d3,
    QB_SharpLag_AcylArom_d4, QB_SharpLag_AcylArom_d5, QB_SharpLag_AcylArom_d6,
    QB_SharpLag_AcylArom_d7,

    NUM_QSAR_BITOPIC_DESCRIPTORS
};

_Static_assert(NUM_QSAR_BITOPIC_DESCRIPTORS == 216, "Expected exactly 216 QSAR bitopic descriptors");

static inline double qb_sigma_i(int z) {
    switch (z) {
        case 6:  return  0.00;
        case 7:  return  0.30;
        case 8:  return  0.38;
        case 9:  return  0.54;
        case 15: return  0.12;
        case 16: return  0.25;
        case 17: return  0.47;
        case 35: return  0.45;
        case 53: return  0.40;
        case 5:  return -0.10;
        case 14: return -0.12;
        default: return  0.15;
    }
}

static inline double qb_vdw_vol_norm(int z) {
    double r;
    switch (z) {
        case 1:  r = 1.20; break;
        case 5:  r = 1.92; break;
        case 6:  r = 1.70; break;
        case 7:  r = 1.55; break;
        case 8:  r = 1.52; break;
        case 9:  r = 1.47; break;
        case 14: r = 2.10; break;
        case 15: r = 1.80; break;
        case 16: r = 1.80; break;
        case 17: r = 1.75; break;
        case 35: r = 1.85; break;
        case 53: r = 1.98; break;
        default: r = 1.80; break;
    }
    return ((4.0 / 3.0) * M_PI * r * r * r) / 20.0;
}

static int qb_cmp_int(const void* a, const void* b) {
    int ia = *(const int*)a, ib = *(const int*)b;
    return (ia > ib) - (ia < ib);
}

/* Exact Brandes betweenness centrality on CSR heavy graph (zero heap for n <= 128). */
static void qb_brandes_betweenness(const fast_graph_t* g, double* cb) {
    int n = g->n;
    memset(cb, 0, (size_t)n * sizeof(double));
    if (n < 3) return;

    int s_arr[3 * QBIT_STACK_ATOMS];
    double s_dbl[2 * QBIT_STACK_ATOMS];
    int* ibuf = (n <= QBIT_STACK_ATOMS) ? s_arr : (int*)malloc(3u * (size_t)n * sizeof(int));
    double* dbuf = (n <= QBIT_STACK_ATOMS) ? s_dbl : (double*)malloc(2u * (size_t)n * sizeof(double));
    if (!ibuf || !dbuf) {
        if (ibuf && ibuf != s_arr) free(ibuf);
        if (dbuf && dbuf != s_dbl) free(dbuf);
        return;
    }
    int* order = ibuf;
    int* queue = ibuf + n;
    int* dist  = ibuf + 2 * n;
    double* sigma = dbuf;
    double* delta = dbuf + n;

    for (int s = 0; s < n; s++) {
        for (int i = 0; i < n; i++) { dist[i] = -1; sigma[i] = 0.0; delta[i] = 0.0; }
        dist[s] = 0;
        sigma[s] = 1.0;
        int qh = 0, qt = 0, top = 0;
        queue[qt++] = s;
        while (qh < qt) {
            int v = queue[qh++];
            order[top++] = v;
            int dv = dist[v] + 1;
            for (int p = g->adj_off[v]; p < g->adj_off[v + 1]; p++) {
                int w = g->adj_to[p];
                if (dist[w] < 0) {
                    dist[w] = dv;
                    queue[qt++] = w;
                }
                if (dist[w] == dv) {
                    sigma[w] += sigma[v];
                }
            }
        }
        while (top > 0) {
            int w = order[--top];
            if (sigma[w] > 0.0) {
                double coeff = (1.0 + delta[w]) / sigma[w];
                int dw = dist[w] - 1;
                for (int p = g->adj_off[w]; p < g->adj_off[w + 1]; p++) {
                    int v = g->adj_to[p];
                    if (dist[v] == dw) {
                        delta[v] += sigma[v] * coeff;
                    }
                }
            }
            if (w != s) cb[w] += delta[w];
        }
    }

    double norm = 1.0 / ((double)(n - 1) * (double)(n - 2));
    for (int i = 0; i < n; i++) cb[i] *= norm;

    if (ibuf != s_arr) free(ibuf);
    if (dbuf != s_dbl) free(dbuf);
}

static int compute_qsar_bitopic_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int k = 0; k < NUM_QSAR_BITOPIC_DESCRIPTORS; k++) values[k].d = 0.0;
    if (!mol || mol->num_atoms <= 0) return NUM_QSAR_BITOPIC_DESCRIPTORS;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0) return NUM_QSAR_BITOPIC_DESCRIPTORS;
    if (!fast_graph_ensure_bfs(g)) return NUM_QSAR_BITOPIC_DESCRIPTORS;

    const int n = g->n;
    const int16_t* dist = g->dist;

    /* Single contiguous workspace (zero heap alloc for n <= 128) */
    enum { N_DBL = 6, N_INT = 9, N_U8 = 15 };
    double s_dbl[N_DBL * QBIT_STACK_ATOMS];
    int s_int[N_INT * QBIT_STACK_ATOMS];
    uint8_t s_u8[N_U8 * QBIT_STACK_ATOMS];

    double* dbuf = (n <= QBIT_STACK_ATOMS) ? s_dbl : (double*)malloc((size_t)N_DBL * (size_t)n * sizeof(double));
    int* ibuf    = (n <= QBIT_STACK_ATOMS) ? s_int : (int*)malloc((size_t)N_INT * (size_t)n * sizeof(int));
    uint8_t* ubuf = (n <= QBIT_STACK_ATOMS) ? s_u8 : (uint8_t*)malloc((size_t)N_U8 * (size_t)n * sizeof(uint8_t));
    if (!dbuf || !ibuf || !ubuf) {
        if (dbuf && dbuf != s_dbl) free(dbuf);
        if (ibuf && ibuf != s_int) free(ibuf);
        if (ubuf && ubuf != s_u8)  free(ubuf);
        return NUM_QSAR_BITOPIC_DESCRIPTORS;
    }
    memset(ubuf, 0, (size_t)N_U8 * (size_t)n);

    double* logp_a   = dbuf + 0 * n;
    double* sig_atom = dbuf + 1 * n;
    double* phi_I    = dbuf + 2 * n;
    double* base_str = dbuf + 3 * n;
    double* vdw_vol  = dbuf + 4 * n;
    double* cb       = dbuf + 5 * n;

    int* Z           = ibuf + 0 * n;
    int* fc          = ibuf + 1 * n;
    int* nh          = ibuf + 2 * n;
    int* deg         = ibuf + 3 * n;
    int* ring_sys_id = ibuf + 4 * n;
    int* rem_deg     = ibuf + 5 * n;
    int* q_bfs       = ibuf + 6 * n;
    int* tmp_i       = ibuf + 7 * n;
    int* anchor_list = ibuf + 8 * n;

    uint8_t* arom          = ubuf +  0 * n;
    uint8_t* in_ring       = ubuf +  1 * n;
    uint8_t* is_carbonyl_c = ubuf +  2 * n;
    uint8_t* is_sulfonyl_s = ubuf +  3 * n;
    uint8_t* is_nitro_n    = ubuf +  4 * n;
    uint8_t* is_nitrile_n  = ubuf +  5 * n;
    uint8_t* is_amide_n    = ubuf +  6 * n;
    uint8_t* is_sp2_c      = ubuf +  7 * n;
    uint8_t* is_hba        = ubuf +  8 * n;
    uint8_t* is_acyl       = ubuf +  9 * n;
    uint8_t* is_hal_cn     = ubuf + 10 * n;
    uint8_t* is_het_ar     = ubuf + 11 * n;
    uint8_t* peeled        = ubuf + 12 * n;
    uint8_t* on_path       = ubuf + 13 * n;
    uint8_t* vis_u         = ubuf + 14 * n;

    /* ---- 1. Atom extraction, Crippen LogP, functional flags, Taft Phi_I, base_str ---- */
    for (int i = 0; i < n; i++) {
        int orig = g->h2a[i];
        const atom_t* a = &mol->atoms[orig];
        Z[i] = (int)a->element;
        fc[i] = a->charge;
        arom[i] = a->aromatic ? 1 : 0;
        in_ring[i] = atom_in_ring(a) ? 1 : 0;
        deg[i] = g->deg[i];
        nh[i] = attached_h(mol, a);
        vdw_vol[i] = qb_vdw_vol_norm(Z[i]);

        wc_contribution_t wc = wc_contributions[wc_atom_type(mol, a)];
        if (nh[i] > 0) wc.logp += (double)nh[i] * wc_contributions[wc_hydrogen_type(mol, a)].logp;
        logp_a[i] = wc.logp;
        ring_sys_id[i] = -1;
    }

    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (Z[i] == 6) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                double bo = g->adj_bo[p];
                if (Z[v] == 8 && bo == 2.0) is_carbonyl_c[i] = 1;
                if (bo >= 1.5) is_sp2_c[i] = 1;
            }
            if (arom[i]) is_sp2_c[i] = 1;
        } else if (Z[i] == 16) {
            int oc = 0;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 8 && deg[v] == 1 && (g->adj_bo[p] == 2.0 || fc[v] == -1)) oc++;
            }
            if (oc >= 2) is_sulfonyl_s[i] = 1;
        } else if (Z[i] == 7) {
            int oc = 0;
            bool ht = false;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 8 && deg[v] == 1 && (g->adj_bo[p] == 2.0 || fc[v] == -1)) oc++;
                if (g->adj_bo[p] == 3.0) ht = true;
            }
            if (oc >= 2) is_nitro_n[i] = 1;
            else if (deg[i] == 1 && ht) is_nitrile_n[i] = 1;
        }
    }

    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (Z[i] == 7) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (is_carbonyl_c[v] || (!arom[i] && is_sulfonyl_s[v])) { is_amide_n[i] = 1; break; }
            }
        }
        double si = qb_sigma_i(Z[i]);
        if (fc[i] > 0) si += 0.65 * (double)fc[i];
        if (is_carbonyl_c[i]) si += 0.35;
        if (is_sulfonyl_s[i]) si += 0.60;
        if (is_nitro_n[i])    si += 0.65;
        if (Z[i] == 6) {
            for (int p = s; p < e; p++) if (g->adj_bo[p] == 3.0) { si += 0.45; break; }
        }
        sig_atom[i] = si;
        is_hba[i]    = (Z[i] == 8 || (Z[i] == 7 && !is_amide_n[i] && !is_nitro_n[i] && fc[i] <= 0)) ? 1 : 0;
        is_acyl[i]   = (is_carbonyl_c[i] || is_sulfonyl_s[i]) ? 1 : 0;
        is_hal_cn[i] = (Z[i] == 9 || Z[i] == 17 || Z[i] == 35 || Z[i] == 53 || is_nitrile_n[i]) ? 1 : 0;
        is_het_ar[i] = (arom[i] && Z[i] != 6) ? 1 : 0;
    }

    static const double k_decay[6] = {0.0, 1.0, 0.45, 0.2025, 0.091125, 0.041006};
    for (int i = 0; i < n; i++) {
        const int16_t* di = dist + (size_t)i * (size_t)n;
        double acc = 0.0;
        for (int j = 0; j < n; j++) {
            int d = di[j];
            if ((unsigned)(d - 1) < 5u) acc += k_decay[d] * sig_atom[j];
        }
        phi_I[i] = acc;
    }

    double max_bs = 0.0;
    for (int i = 0; i < n; i++) {
        base_str[i] = 0.0;
        if (Z[i] == 7) {
            int s = g->adj_off[i], e = g->adj_off[i + 1];
            bool hno = false, har = false;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 8 && fc[v] < 0) hno = true;
                if (arom[v]) har = true;
            }
            if (fc[i] > 0 && !hno) {
                base_str[i] = 1.2;
            } else if (fc[i] == 0 && !is_amide_n[i] && !is_nitro_n[i] && !is_nitrile_n[i]) {
                double damp = 1.0 - 0.25 * phi_I[i];
                if (damp < 0.1) damp = 0.1;
                if (!arom[i]) {
                    double bs = (har ? 0.35 : 1.0) * damp;
                    if (bs > 0.2) base_str[i] = bs;
                } else if (nh[i] == 0 && deg[i] == 2) {
                    double bs = 0.45 * damp;
                    if (bs > 0.15) base_str[i] = bs;
                }
            }
        }
        if (base_str[i] > max_bs) max_bs = base_str[i];
    }

    /* ---- 2. Ring-System Components, RingRegio (28), Ring Taxonomy & Amine Architecture ---- */
    double reg_het[3] = {0}, reg_ewg[3] = {0}, reg_edg[3] = {0}, reg_hal[3] = {0};
    double reg_blk[3] = {0}, reg_cn[3]  = {0}, reg_nar_het[3] = {0}, reg_nar_sub[3] = {0};
    double pat_23 = 0.0, pat_26 = 0.0, pat_34 = 0.0, pat_35 = 0.0;
    double arch_pipz = 0.0, arch_pipd = 0.0, arch_aminotet = 0.0, arch_thiq = 0.0;
    double r5_ar = 0.0, r5_al = 0.0, r6_ar = 0.0, r6_al = 0.0, r7_any = 0.0;
    double bi_66 = 0.0, bi_65 = 0.0, tri_plus = 0.0, spiro_c = 0.0, bridge_c = 0.0, benzofused_sat = 0.0;

    int n_rsys = 0;
    uint8_t rsys_is_ar_s[256];
    memset(rsys_is_ar_s, 0, sizeof(rsys_is_ar_s));

    if (mol->rings_computed && mol->num_rings > 0) {
        int nr = mol->num_rings;
        uint8_t vis_rs[256];
        int stk_s[256];
        int rcomp_s[256];
        uint8_t* vis_r = (nr <= 256) ? vis_rs : (uint8_t*)calloc((size_t)nr, 1);
        int* stk       = (nr <= 256) ? stk_s  : (int*)malloc((size_t)nr * sizeof(int));
        int* rcomp     = (nr <= 256) ? rcomp_s : (int*)malloc((size_t)nr * sizeof(int));

        /* 2A. Per-ring taxonomy, arylpiperazine/arylpiperidine, and RingRegio */
        for (int r = 0; r < nr; r++) {
            const ring_t* rg = &mol->rings[r];
            int rl = rg->size;
            int r_h[MAX_RING_SIZE];
            bool all_ar = (rl > 0), any_ar = false;
            int n_sat_n = 0;
            for (int k = 0; k < rl; k++) {
                int hi = g->a2h[rg->atoms[k]];
                r_h[k] = hi;
                if (hi < 0) { all_ar = false; continue; }
                if (arom[hi]) any_ar = true; else all_ar = false;
                if (Z[hi] == 7) n_sat_n++;
            }
            if (rl == 5) { if (all_ar) r5_ar += 1.0; else r5_al += 1.0; }
            else if (rl == 6) { if (all_ar) r6_ar += 1.0; else r6_al += 1.0; }
            else if (rl >= 7) r7_any += 1.0;

            /* Arylpiperazine & arylpiperidine */
            if (rl == 6 && !any_ar) {
                if (n_sat_n == 2) {
                    bool has_ar_nb = false;
                    for (int k = 0; k < 6 && !has_ar_nb; k++) {
                        int hi = r_h[k];
                        if (hi >= 0 && Z[hi] == 7) {
                            for (int p = g->adj_off[hi]; p < g->adj_off[hi + 1]; p++)
                                if (arom[g->adj_to[p]]) { has_ar_nb = true; break; }
                        }
                    }
                    if (has_ar_nb) arch_pipz += 1.0;
                } else if (n_sat_n == 1) {
                    bool has_ar_nb = false;
                    for (int k = 0; k < 6 && !has_ar_nb; k++) {
                        int hi = r_h[k];
                        if (hi >= 0 && Z[hi] == 6) {
                            for (int p = g->adj_off[hi]; p < g->adj_off[hi + 1]; p++)
                                if (arom[g->adj_to[p]]) { has_ar_nb = true; break; }
                        }
                    }
                    if (has_ar_nb) arch_pipd += 1.0;
                }
            }

            /* RingRegio on 5- and 6-membered aromatic rings */
            if ((rl == 5 || rl == 6) && all_ar) {
                bool exo_has[6] = {false}, exo_big[6] = {false}, exo_n[6] = {false};
                double exo_ewg[6] = {0}, exo_edg[6] = {0}, exo_hal[6] = {0}, exo_blk[6] = {0}, exo_cn[6] = {0};

                for (int k = 0; k < rl; k++) {
                    int a = r_h[k];
                    for (int p = g->adj_off[a]; p < g->adj_off[a + 1]; p++) {
                        int v = g->adj_to[p];
                        bool in_this_ring = false;
                        for (int m = 0; m < rl; m++) if (r_h[m] == v) { in_this_ring = true; break; }
                        if (in_this_ring) continue;
                        exo_has[k] = true;
                        if (Z[v] == 7) exo_n[k] = true;

                        int sub_sz = 1 + (deg[v] > 0 ? deg[v] - 1 : 0);
                        if (sub_sz >= 3 || in_ring[v]) exo_big[k] = true;

                        bool has_f_nb = false, has_cn_nb = false;
                        if (Z[v] == 6) {
                            for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                                int w = g->adj_to[q];
                                if (Z[w] == 9) has_f_nb = true;
                                if (is_nitrile_n[w]) has_cn_nb = true;
                            }
                        }
                        if (Z[v] == 9 || Z[v] == 17 || Z[v] == 35 || Z[v] == 53) {
                            exo_hal[k] += 1.0; exo_ewg[k] += sig_atom[v]; exo_blk[k] += vdw_vol[v];
                        } else if (Z[v] == 6 && has_f_nb) {
                            exo_hal[k] += 1.2; exo_ewg[k] += 0.9; exo_blk[k] += 2.2;
                        } else if (Z[v] == 6 && has_cn_nb) {
                            exo_cn[k] += 1.0; exo_ewg[k] += 0.85; exo_blk[k] += 1.3;
                        } else if (is_carbonyl_c[v] || is_sulfonyl_s[v] || is_nitro_n[v]) {
                            exo_cn[k] += 0.8; exo_ewg[k] += 0.75; exo_blk[k] += 1.5;
                        } else if ((Z[v] == 7 || Z[v] == 8) && !is_nitro_n[v]) {
                            exo_edg[k] += 1.0; exo_blk[k] += vdw_vol[v] + 0.5 * (double)(deg[v] - 1);
                        } else {
                            exo_blk[k] += vdw_vol[v] + 0.4 * (double)(deg[v] > 1 ? deg[v] - 1 : 0);
                        }
                    }
                }

                int ancs[6]; int n_anc = 0;
                for (int k = 0; k < rl; k++) if (exo_big[k] || exo_n[k]) ancs[n_anc++] = k;
                if (n_anc == 0) {
                    for (int k = 0; k < rl; k++) if (exo_has[k]) ancs[n_anc++] = k;
                }
                for (int ia = 0; ia < n_anc; ia++) {
                    int anc = ancs[ia];
                    bool is_na = exo_n[anc];
                    bool has_s[4] = {false};
                    int n_orth = 0, n_meta = 0;
                    for (int k = 0; k < rl; k++) {
                        if (k == anc) continue;
                        int sep = k - anc;
                        if (sep < 0) sep = -sep;
                        if (rl - sep < sep) sep = rl - sep;
                        if (sep < 1 || sep > 3) continue;
                        int isep = sep - 1;
                        if (Z[r_h[k]] != 6) {
                            reg_het[isep] += 1.0;
                            if (is_na) reg_nar_het[isep] += 1.0;
                        }
                        if (exo_has[k] && !exo_big[k]) {
                            has_s[sep] = true;
                            if (sep == 1) n_orth++;
                            if (sep == 2) n_meta++;
                            reg_ewg[isep] += exo_ewg[k];
                            reg_edg[isep] += exo_edg[k];
                            reg_hal[isep] += exo_hal[k];
                            reg_blk[isep] += exo_blk[k];
                            reg_cn[isep]  += exo_cn[k];
                            if (is_na) reg_nar_sub[isep] += 1.0;
                        }
                    }
                    if (rl == 6) {
                        if (has_s[1] && has_s[2]) pat_23 += 1.0;
                        if (n_orth >= 2) pat_26 += 1.0;
                        if (has_s[2] && has_s[3]) pat_34 += 1.0;
                        if (n_meta >= 2) pat_35 += 1.0;
                    }
                }
            }
        }

        /* 2B. Connected components of rings -> ring_sys_id & fused/spiro/bridged/benzofused */
        if (vis_r && stk && rcomp) {
            memset(vis_r, 0, (size_t)nr);
            for (int r = 0; r < nr; r++) {
                if (vis_r[r]) continue;
                int top = 0, nc_r = 0;
                stk[top++] = r;
                vis_r[r] = 1;
                bool sys_ar = false;
                while (top > 0) {
                    int cur = stk[--top];
                    rcomp[nc_r++] = cur;
                    const ring_t* rc = &mol->rings[cur];
                    for (int k = 0; k < rc->size; k++) {
                        int hi = g->a2h[rc->atoms[k]];
                        if (hi >= 0) {
                            ring_sys_id[hi] = n_rsys;
                            if (arom[hi]) sys_ar = true;
                        }
                    }
                    for (int m = 0; m < nr; m++) {
                        if (vis_r[m]) continue;
                        const ring_t* rm = &mol->rings[m];
                        bool share = false;
                        for (int k1 = 0; k1 < rc->size && !share; k1++)
                            for (int k2 = 0; k2 < rm->size; k2++)
                                if (rc->atoms[k1] == rm->atoms[k2]) { share = true; break; }
                        if (share) { vis_r[m] = 1; stk[top++] = m; }
                    }
                }
                if (n_rsys < 256) rsys_is_ar_s[n_rsys] = sys_ar ? 1 : 0;

                if (nc_r == 2) {
                    const ring_t* r0 = &mol->rings[rcomp[0]];
                    const ring_t* r1 = &mol->rings[rcomp[1]];
                    int sh = 0;
                    for (int k1 = 0; k1 < r0->size; k1++)
                        for (int k2 = 0; k2 < r1->size; k2++)
                            if (r0->atoms[k1] == r1->atoms[k2]) sh++;
                    if (sh == 1) spiro_c += 1.0;
                    else if (sh >= 3) bridge_c += 1.0;
                    else {
                        if (r0->size == 6 && r1->size == 6) bi_66 += 1.0;
                        else if ((r0->size == 6 && r1->size == 5) || (r0->size == 5 && r1->size == 6)) bi_65 += 1.0;
                    }
                    bool ar0 = true, ar1 = true;
                    for (int k = 0; k < r0->size; k++) { int hi = g->a2h[r0->atoms[k]]; if (hi < 0 || !arom[hi]) ar0 = false; }
                    for (int k = 0; k < r1->size; k++) { int hi = g->a2h[r1->atoms[k]]; if (hi < 0 || !arom[hi]) ar1 = false; }
                    if (ar0 != ar1 && sh >= 2) {
                        benzofused_sat += 1.0;
                        const ring_t* sat = ar0 ? r1 : r0;
                        bool has_n_sat = false, has_exo_base = false;
                        for (int k = 0; k < sat->size; k++) {
                            int hi = g->a2h[sat->atoms[k]];
                            if (hi < 0) continue;
                            if (Z[hi] == 7) has_n_sat = true;
                            for (int p = g->adj_off[hi]; p < g->adj_off[hi + 1]; p++) {
                                int v = g->adj_to[p];
                                if (ring_sys_id[v] != n_rsys && base_str[v] > 0.15) has_exo_base = true;
                            }
                        }
                        if (has_n_sat) arch_thiq += 1.0;
                        else if (has_exo_base) arch_aminotet += 1.0;
                    }
                } else if (nc_r >= 3) {
                    tri_plus += 1.0;
                    for (int i1 = 0; i1 < nc_r; i1++) {
                        const ring_t* r0 = &mol->rings[rcomp[i1]];
                        for (int i2 = i1 + 1; i2 < nc_r; i2++) {
                            const ring_t* r1 = &mol->rings[rcomp[i2]];
                            int sh = 0;
                            for (int k1 = 0; k1 < r0->size; k1++)
                                for (int k2 = 0; k2 < r1->size; k2++)
                                    if (r0->atoms[k1] == r1->atoms[k2]) sh++;
                            if (sh == 1) spiro_c += 1.0;
                            else if (sh >= 3) bridge_c += 1.0;
                        }
                    }
                }
                n_rsys++;
            }
        }
        if (vis_r && vis_r != vis_rs) free(vis_r);
        if (stk && stk != stk_s) free(stk);
        if (rcomp && rcomp != rcomp_s) free(rcomp);
    }

    /* ---- 3. Acyclic Dialkylamine, Terminal N-Alkyl Length & Cliff Substituent Motifs ---- */
    double arch_acyc_dialk = 0.0, base_max_alk = 0.0, base_n_alk = 0.0;
    double sub_ar_cn = 0.0, sub_ar_ome = 0.0, sub_ar_cl = 0.0, sub_ar_f = 0.0, sub_catechol = 0.0;
    double sub_azo_hydr = 0.0, sub_thio_link = 0.0, sub_oxy_link = 0.0, sub_imid = 0.0, sub_biaryl = 0.0;

    for (int i = 0; i < n; i++) {
        int s = g->adj_off[i], e = g->adj_off[i + 1];
        if (base_str[i] > 0.15) {
            if (!in_ring[i] && deg[i] >= 2) arch_acyc_dialk += 1.0;
            int n_ch = 0;
            for (int p = s; p < e; p++) {
                int nb = g->adj_to[p];
                if (Z[nb] == 6 && !in_ring[nb] && !is_sp2_c[nb]) {
                    memset(vis_u, 0, (size_t)n);
                    vis_u[i] = 1; vis_u[nb] = 1;
                    int qh = 0, qt = 0, max_l = 1;
                    q_bfs[qt] = nb; tmp_i[qt] = 1; qt++;
                    bool pure = true;
                    while (qh < qt && pure) {
                        int cur = q_bfs[qh], dc = tmp_i[qh]; qh++;
                        if (dc > max_l) max_l = dc;
                        for (int q = g->adj_off[cur]; q < g->adj_off[cur + 1]; q++) {
                            int w = g->adj_to[q];
                            if (vis_u[w]) continue;
                            if (Z[w] != 6 || in_ring[w] || is_sp2_c[w]) { pure = false; break; }
                            vis_u[w] = 1;
                            q_bfs[qt] = w; tmp_i[qt] = dc + 1; qt++;
                        }
                    }
                    if (pure) {
                        n_ch++;
                        if ((double)max_l > base_max_alk) base_max_alk = (double)max_l;
                    }
                }
            }
            if ((double)n_ch > base_n_alk) base_n_alk = (double)n_ch;
        }

        if (Z[i] == 6) {
            bool hcn = false, har = false;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (is_nitrile_n[v]) hcn = true;
                if (arom[v]) har = true;
            }
            if (hcn && har) sub_ar_cn += 1.0;
        } else if (Z[i] == 8 && deg[i] == 2 && !in_ring[i]) {
            int v0 = g->adj_to[s], v1 = g->adj_to[s + 1];
            if ((arom[v0] ^ arom[v1]) == 1) {
                int oth = arom[v0] ? v1 : v0;
                if (Z[oth] == 6 && deg[oth] == 1) sub_ar_ome += 1.0;
                else if (Z[oth] == 6 && deg[oth] >= 2) sub_oxy_link += 1.0;
            }
        } else if (Z[i] == 17) {
            for (int p = s; p < e; p++) if (arom[g->adj_to[p]]) { sub_ar_cl += 1.0; break; }
        } else if (Z[i] == 9) {
            for (int p = s; p < e; p++) if (arom[g->adj_to[p]]) { sub_ar_f += 1.0; break; }
        } else if (Z[i] == 16 && deg[i] == 2 && !in_ring[i] && !is_sulfonyl_s[i]) {
            sub_thio_link += 1.0;
        } else if (Z[i] == 7) {
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 7 && !arom[v]) { sub_azo_hydr += 0.5; break; }
            }
        }
        if (is_carbonyl_c[i] && in_ring[i] && !arom[i]) {
            int nrn = 0;
            for (int p = s; p < e; p++) {
                int v = g->adj_to[p];
                if (Z[v] == 7 && in_ring[v]) nrn++;
            }
            if (nrn >= 2) sub_imid += 1.0;
        }
    }

    for (int u = 0; u < n; u++) {
        if (!arom[u]) continue;
        const atom_t* au = &mol->atoms[g->h2a[u]];
        for (int p = g->adj_off[u]; p < g->adj_off[u + 1]; p++) {
            int v = g->adj_to[p];
            if (v <= u || !arom[v]) continue;
            bool b_ir = false;
            for (int k = 0; k < au->num_neighbors; k++) {
                if (au->neighbors[k] == g->h2a[v]) { b_ir = mol->bonds[au->neighbor_bonds[k]].in_ring; break; }
            }
            if (!b_ir) {
                sub_biaryl += 1.0;
            } else {
                bool u_oh = false, v_oh = false;
                for (int q = g->adj_off[u]; q < g->adj_off[u + 1]; q++) {
                    int w = g->adj_to[q];
                    if (Z[w] == 8 && nh[w] == 1 && deg[w] == 1) { u_oh = true; break; }
                }
                if (u_oh) {
                    for (int q = g->adj_off[v]; q < g->adj_off[v + 1]; q++) {
                        int w = g->adj_to[q];
                        if (Z[w] == 8 && nh[w] == 1 && deg[w] == 1) { v_oh = true; break; }
                    }
                    if (v_oh) sub_catechol += 1.0;
                }
            }
        }
    }

    /* ---- 4. FUSED SINGLE UPPER-TRIANGLE SCAN FOR ALL SHARP INTEGER LAGS (1..16) ---- */
    double lag_ba[11] = {0}, lag_bh[9] = {0}, lag_rr[14] = {0}, lag_aa[14] = {0};
    double lag_b_het[11] = {0}, lag_b_ac[9] = {0}, lag_b_hc[10] = {0}, lag_ac_ar[7] = {0};

    /* Inter-ring-system min distance table (for up to 64 ring systems, stack-allocated!) */
    int rs_cap = n_rsys < 64 ? n_rsys : 64;
    int rs_min_mat[64 * 64];
    if (rs_cap >= 2) {
        for (int a = 0; a < rs_cap * rs_cap; a++) rs_min_mat[a] = 1000000;
    }

    for (int i = 0; i < n; i++) {
        const int16_t* di = dist + (size_t)i * (size_t)n;
        double bsi = base_str[i];
        int ari = arom[i], hbai = is_hba[i], hetari = is_het_ar[i];
        int aci = is_acyl[i], hci = is_hal_cn[i], rsi = ring_sys_id[i];

        for (int j = i + 1; j < n; j++) {
            int d = di[j];
            if (d <= 0) continue;

            int rsj = ring_sys_id[j];
            bool diff_rs = (rsi >= 0 && rsj >= 0 && rsi != rsj);
            if (diff_rs && rsi < rs_cap && rsj < rs_cap) {
                int lo = rsi < rsj ? rsi : rsj;
                int hi = rsi < rsj ? rsj : rsi;
                int idx = lo * rs_cap + hi;
                if (d < rs_min_mat[idx]) rs_min_mat[idx] = d;
            }
            if (d > 16) continue;

            if (diff_rs) {
                if (d >= 1 && d <= 14) lag_rr[d - 1] += 1.0;
                if (ari && arom[j] && d >= 3 && d <= 16) lag_aa[d - 3] += 1.0;
            }

            if (d <= 12) {
                double bsj = base_str[j];
                if (bsi > 0.0 || bsj > 0.0) {
                    if (d >= 2) {
                        double w_ba = bsi * (double)arom[j] + (double)ari * bsj;
                        if (w_ba > 0.0) lag_ba[d - 2] += w_ba;
                        double w_bh = bsi * (double)is_het_ar[j] + (double)hetari * bsj;
                        if (w_bh > 0.0) lag_b_het[d - 2] += w_bh;
                    }
                    if (d >= 2 && d <= 10) {
                        double w_hba = bsi * (double)is_hba[j] + (double)hbai * bsj;
                        if (w_hba > 0.0) lag_bh[d - 2] += w_hba;
                        double w_ac = bsi * (double)is_acyl[j] + (double)aci * bsj;
                        if (w_ac > 0.0) lag_b_ac[d - 2] += w_ac;
                    }
                    if (d >= 3) {
                        double w_hc = bsi * (double)is_hal_cn[j] + (double)hci * bsj;
                        if (w_hc > 0.0) lag_b_hc[d - 3] += w_hc;
                    }
                }
                if (d <= 7 && ((aci && arom[j]) || (ari && is_acyl[j]))) {
                    lag_ac_ar[d - 1] += 1.0;
                }
            }
        }
    }

    /* Summarize Inter-RingSys Min Linker-Length Spectrum L = 1..10 */
    if (rs_cap >= 2) {
        double rs_min = 1e9, rs_max = 0.0, rs_sum = 0.0;
        double ar_min = 1e9, ar_max = 0.0;
        int rs_cnt = 0, ar_cnt = 0;
        for (int r1 = 0; r1 < rs_cap; r1++) {
            for (int r2 = r1 + 1; r2 < rs_cap; r2++) {
                int md = rs_min_mat[r1 * rs_cap + r2];
                if (md >= 1000000) continue;
                double dmd = (double)md;
                if (dmd < rs_min) rs_min = dmd;
                if (dmd > rs_max) rs_max = dmd;
                rs_sum += dmd;
                rs_cnt++;
                if (md >= 1 && md <= 10) values[QB_RingSys_PairL1 + md - 1].d += 1.0;
                if (rsys_is_ar_s[r1] && rsys_is_ar_s[r2]) {
                    if (dmd < ar_min) ar_min = dmd;
                    if (dmd > ar_max) ar_max = dmd;
                    ar_cnt++;
                    if (md >= 1 && md <= 10) values[QB_ArSys_PairL1 + md - 1].d += 1.0;
                }
            }
        }
        if (rs_cnt > 0) {
            values[QB_RingSys_MinDist_Min].d  = rs_min;
            values[QB_RingSys_MinDist_Max].d  = rs_max;
            values[QB_RingSys_MinDist_Mean].d = rs_sum / (double)rs_cnt;
        }
        if (ar_cnt > 0) {
            values[QB_ArSys_MinDist_Min].d = ar_min;
            values[QB_ArSys_MinDist_Max].d = ar_max;
        }
    }

    /* ---- 5. Bitopic Anchor-to-Anchor Geometry & Canonical Two-Pole Decomposition ---- */
    int n_anc = 0;
    if (max_bs > 0.1) {
        for (int i = 0; i < n; i++) if (base_str[i] >= max_bs - 1e-9) anchor_list[n_anc++] = i;
    } else {
        for (int i = 0; i < n; i++) if (Z[i] == 7 || Z[i] == 8) anchor_list[n_anc++] = i;
        if (n_anc == 0) {
            for (int i = 0; i < n; i++) anchor_list[n_anc++] = i;
        }
    }
    if (n_anc > 0) {
        double inv_anc = 1.0 / (double)n_anc;
        double bn_ar = 0.0, bf_ar = 0.0, bn_ac = 0.0, bn_ew = 0.0, bf_rot = 0.0, bf_sp3 = 0.0;
        double pa_lp = 0.0, pb_lp = 0.0, pa_hb = 0.0, pb_hb = 0.0;
        double pa_ar = 0.0, pb_ar = 0.0, pa_hl = 0.0, pb_hl = 0.0;
        double pa_ph = 0.0, pb_ph = 0.0, p_alp = 0.0, p_ahb = 0.0;

        int rs_dmin[256];
        for (int ia = 0; ia < n_anc; ia++) {
            int anc = anchor_list[ia];
            const int16_t* da = dist + (size_t)anc * (size_t)n;
            int min_ar = 1000000, min_ac = 1000000, min_ew = 1000000;
            int r_lim = n_rsys < 256 ? n_rsys : 256;
            for (int r = 0; r < r_lim; r++) rs_dmin[r] = 1000000;

            int n_reach = 0;
            for (int j = 0; j < n; j++) {
                int d = da[j];
                if (d >= 0) tmp_i[n_reach++] = d;
                if (d <= 0) continue;
                if (arom[j]) {
                    if (d < min_ar) min_ar = d;
                    int rj = ring_sys_id[j];
                    if (rj >= 0 && rj < r_lim && d < rs_dmin[rj]) rs_dmin[rj] = d;
                }
                if (is_acyl[j] && d < min_ac) min_ac = d;
                if (is_hal_cn[j] && d < min_ew) min_ew = d;
            }
            if (min_ar < 1000000) bn_ar += (double)min_ar * inv_anc;
            if (min_ac < 1000000) bn_ac += (double)min_ac * inv_anc;
            if (min_ew < 1000000) bn_ew += (double)min_ew * inv_anc;

            int far_d = 0;
            for (int r = 0; r < r_lim; r++) {
                if (rs_dmin[r] < 1000000 && rs_dmin[r] > far_d) far_d = rs_dmin[r];
            }
            if (far_d > 0) {
                bf_ar += (double)far_d * inv_anc;
                memset(on_path, 0, (size_t)n);
                for (int t = 0; t < n; t++) {
                    int rt = ring_sys_id[t];
                    if (rt >= 0 && rt < r_lim && rs_dmin[rt] == far_d && da[t] == far_d) {
                        const int16_t* dt = dist + (size_t)t * (size_t)n;
                        for (int k = 0; k < n; k++) {
                            if (k != anc && k != t && da[k] > 0 && dt[k] > 0 && da[k] + dt[k] == far_d)
                                on_path[k] = 1;
                        }
                    }
                }
                int n_op = 0, n_ac = 0, n_s3 = 0;
                for (int k = 0; k < n; k++) {
                    if (!on_path[k]) continue;
                    n_op++;
                    if (!in_ring[k]) {
                        n_ac++;
                        if (Z[k] == 6 && !is_sp2_c[k]) n_s3++;
                    }
                }
                if (n_op > 0) {
                    bf_rot += (double)n_ac * inv_anc;
                    bf_sp3 += ((double)n_s3 / (double)n_op) * inv_anc;
                }
            }

            if (n_reach >= 4) {
                qsort(tmp_i, (size_t)n_reach, sizeof(int), qb_cmp_int);
                double med_d = (n_reach & 1)
                    ? (double)tmp_i[n_reach / 2]
                    : 0.5 * (double)(tmp_i[n_reach / 2 - 1] + tmp_i[n_reach / 2]);
                double lpa = 0.0, lpb = 0.0, hba = 0.0, hbb = 0.0, ara = 0.0, arb = 0.0;
                double hla = 0.0, hlb = 0.0, pha = 0.0, phb = 0.0;
                int ca = 0, cb_c = 0;
                for (int j = 0; j < n; j++) {
                    int d = da[j];
                    if (d < 0) continue;
                    if ((double)d <= med_d) {
                        lpa += logp_a[j]; hba += (double)is_hba[j]; ara += (double)arom[j];
                        hla += (double)is_hal_cn[j]; pha += phi_I[j]; ca++;
                    } else {
                        lpb += logp_a[j]; hbb += (double)is_hba[j]; arb += (double)arom[j];
                        hlb += (double)is_hal_cn[j]; phb += phi_I[j]; cb_c++;
                    }
                }
                if (ca > 0 && cb_c > 0) {
                    pa_lp += lpa * inv_anc; pb_lp += lpb * inv_anc;
                    pa_hb += hba * inv_anc; pb_hb += hbb * inv_anc;
                    pa_ar += ara * inv_anc; pb_ar += arb * inv_anc;
                    pa_hl += hla * inv_anc; pb_hl += hlb * inv_anc;
                    pa_ph += (pha / (double)ca) * inv_anc;
                    pb_ph += (phb / (double)cb_c) * inv_anc;
                    p_alp += (lpa - lpb) * inv_anc;
                    p_ahb += (hba - hbb) * inv_anc;
                }
            }
        }
        values[QB_Bitopic_BaseNearAr].d   = bn_ar;
        values[QB_Bitopic_BaseFarAr].d    = bf_ar;
        values[QB_Bitopic_BaseNearAcyl].d = bn_ac;
        values[QB_Bitopic_BaseNearEWG].d  = bn_ew;
        values[QB_Bitopic_FarRotSpan].d   = bf_rot;
        values[QB_Bitopic_FarSp3Frac].d   = bf_sp3;
        values[QB_PoleA_LogP].d           = pa_lp;
        values[QB_PoleB_LogP].d           = pb_lp;
        values[QB_PoleA_HBA].d            = pa_hb;
        values[QB_PoleB_HBA].d            = pb_hb;
        values[QB_PoleA_Arom].d           = pa_ar;
        values[QB_PoleB_Arom].d           = pb_ar;
        values[QB_PoleA_Hal].d            = pa_hl;
        values[QB_PoleB_Hal].d            = pb_hl;
        values[QB_PoleA_PhiI].d           = pa_ph;
        values[QB_PoleB_PhiI].d           = pb_ph;
        values[QB_PoleAsym_LogP].d        = p_alp;
        values[QB_PoleAsym_HBA].d         = p_ahb;
    }

    /* ---- 6. Brandes Betweenness Decomposition (Murcko Linker/Ring/Arom/Base/Term) ---- */
    {
        int qh = 0, qt = 0;
        for (int i = 0; i < n; i++) {
            rem_deg[i] = deg[i];
            if (rem_deg[i] <= 1 && !in_ring[i]) q_bfs[qt++] = i;
        }
        while (qh < qt) {
            int u = q_bfs[qh++];
            if (peeled[u] || in_ring[u]) continue;
            peeled[u] = 1;
            for (int p = g->adj_off[u]; p < g->adj_off[u + 1]; p++) {
                int v = g->adj_to[p];
                if (!peeled[v] && !in_ring[v] && --rem_deg[v] <= 1) q_bfs[qt++] = v;
            }
        }

        qb_brandes_betweenness(g, cb);

        double sum = 0.0, mx = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
        double bs_s = 0.0, bs_m = 0.0, lk_s = 0.0, lk_m = 0.0;
        double rg_s = 0.0, ar_s = 0.0, tm_s = 0.0;
        int bs_c = 0, lk_c = 0, rg_c = 0, ar_c = 0, tm_c = 0;
        for (int i = 0; i < n; i++) {
            double c = cb[i];
            sum += c;
            if (c > mx) mx = c;
            if (c >= t1) { t3 = t2; t2 = t1; t1 = c; }
            else if (c >= t2) { t3 = t2; t2 = c; }
            else if (c > t3) { t3 = c; }
            if (base_str[i] > 0.15) { bs_s += c; if (c > bs_m) bs_m = c; bs_c++; }
            if (in_ring[i]) { rg_s += c; rg_c++; }
            else if (peeled[i]) { tm_s += c; tm_c++; }
            else { lk_s += c; if (c > lk_m) lk_m = c; lk_c++; }
            if (arom[i]) { ar_s += c; ar_c++; }
        }
        double mean = sum / (double)n, v2 = 0.0;
        for (int i = 0; i < n; i++) { double df = cb[i] - mean; v2 += df * df; }

        values[QB_Betw_Max].d         = mx;
        values[QB_Betw_Std].d         = sqrt(v2 / (double)n);
        values[QB_Betw_Top3Mean].d    = (n >= 3) ? (t1 + t2 + t3) / 3.0 : mx;
        values[QB_Betw_BaseMean].d    = bs_c > 0 ? bs_s / (double)bs_c : 0.0;
        values[QB_Betw_BaseMax].d     = bs_m;
        values[QB_Betw_LinkerMean].d  = lk_c > 0 ? lk_s / (double)lk_c : 0.0;
        values[QB_Betw_LinkerMax].d   = lk_m;
        values[QB_Betw_RingMean].d    = rg_c > 0 ? rg_s / (double)rg_c : 0.0;
        values[QB_Betw_AromMean].d    = ar_c > 0 ? ar_s / (double)ar_c : 0.0;
        values[QB_Betw_TermMean].d    = tm_c > 0 ? tm_s / (double)tm_c : 0.0;
        values[QB_Betw_BaseOverMax].d = bs_m / (mx + 1e-9);
    }

    /* ---- 7. Spectral Distance-Matrix Dumbbell Modes: D (reused!) + DPol/DRing (2-lane NEON!) + DEWG ---- */
    if (n >= 3) {
        int best_c = 0, nc = 0;
        for (int c = 0; c < g->num_comps; c++) {
            int sz = g->comp_off[c + 1] - g->comp_off[c];
            if (sz > nc) { nc = sz; best_c = c; }
        }
        if (nc >= 3 && nc <= QBIT_MAX_SPECTRAL) {
            const int* cidx = g->comp_nodes + g->comp_off[best_c];
            size_t nn = (size_t)nc * (size_t)nc;
            double s_mat[2 * 64 * 64 + 6 * 64];
            double* mbuf = (nc <= 64) ? s_mat : (double*)malloc((2u * nn + 6u * (size_t)nc) * sizeof(double));
            if (mbuf) {
                double* m0   = mbuf;
                double* m1   = mbuf + nn;
                double* ev0  = m1 + nn;
                double* ev1  = ev0 + nc;
                double* swp  = ev1 + nc;
                double* swr  = swp + nc;
                double* swe  = swr + nc;

                /* 7A. Unweighted D eigenvalues (reuse g->dist_eig at 0 us when connected!) */
                const double* dev = NULL;
                if (g->num_comps == 1 && fast_graph_ensure_dist_eig(g)) {
                    dev = g->dist_eig;
                } else {
                    for (int i = 0; i < nc; i++) {
                        const int16_t* di = dist + (size_t)cidx[i] * (size_t)n;
                        double* row = m0 + (size_t)i * (size_t)nc;
                        for (int j = 0; j < nc; j++) row[j] = (double)di[cidx[j]];
                    }
                    if (fast_symmetric_eigenvalues(m0, nc, ev0) == CCHEM_OK) dev = ev0;
                }
                if (dev) {
                    double hi1 = dev[nc - 1], hi2 = dev[nc - 2];
                    double lo1 = dev[0], lo2 = dev[1], lo3 = dev[2];
                    values[QB_D_Eig_Hi2].d         = hi2;
                    values[QB_D_Eig_Lo1].d         = lo1;
                    values[QB_D_Eig_Lo2].d         = lo2;
                    values[QB_D_Eig_Lo3].d         = lo3;
                    values[QB_D_Eig_Hi1_OverN].d   = hi1 / (double)nc;
                    values[QB_D_Eig_Lo1_OverHi1].d = fabs(lo1) / (hi1 + 1e-9);
                    values[QB_D_Eig_LoGap12].d     = fabs(lo1) - fabs(lo2);
                }

                /* 7B. Build DPol & DRing simultaneously -> 2-lane SoA NEON Householder! */
                for (int i = 0; i < nc; i++) {
                    int gi = cidx[i];
                    double wp = 1.0 + ((Z[gi] == 7 || Z[gi] == 8) ? 2.0 : 0.0) + 3.0 * base_str[gi];
                    double wr = 0.2 + 2.0 * (double)arom[gi] + (double)in_ring[gi];
                    double we = 0.5 + 3.0 * (double)is_hal_cn[gi] + 1.5 * (double)is_acyl[gi];
                    swp[i] = sqrt(wp);
                    swr[i] = sqrt(wr);
                    swe[i] = sqrt(we);
                }
                double w_pol_sum = 0.0, w_rng_sum = 0.0;
                for (int i = 0; i < nc; i++) {
                    const int16_t* di = dist + (size_t)cidx[i] * (size_t)n;
                    double* r0 = m0 + (size_t)i * (size_t)nc;
                    double* r1 = m1 + (size_t)i * (size_t)nc;
                    double pi = swp[i], ri = swr[i];
                    r0[i] = 0.0; r1[i] = 0.0;
                    for (int j = i + 1; j < nc; j++) {
                        double dij = (double)di[cidx[j]];
                        double vp = pi * swp[j] * dij;
                        double vr = ri * swr[j] * dij;
                        r0[j] = vp; r1[j] = vr;
                        w_pol_sum += vp; w_rng_sum += vr;
                    }
                }
                if (fast_symmetric_eigenvalues_pair(m0, m1, nc, ev0, ev1) == CCHEM_OK) {
                    double s0 = 0.0, s1 = 0.0;
                    for (int k = 0; k < nc; k++) { s0 += fabs(ev0[k]); s1 += fabs(ev1[k]); }
                    values[QB_DPol_SpMax].d  = ev0[nc - 1];
                    values[QB_DPol_SpLo1].d  = ev0[0];
                    values[QB_DPol_SpLo2].d  = ev0[1];
                    values[QB_DPol_SpAbs].d  = s0;
                    values[QB_DPol_Wiener].d = w_pol_sum;

                    values[QB_DRing_SpMax].d  = ev1[nc - 1];
                    values[QB_DRing_SpLo1].d  = ev1[0];
                    values[QB_DRing_SpLo2].d  = ev1[1];
                    values[QB_DRing_SpAbs].d  = s1;
                    values[QB_DRing_Wiener].d = w_rng_sum;
                }

                /* 7C. DEWG weighted distance matrix */
                double w_ewg_sum = 0.0;
                for (int i = 0; i < nc; i++) {
                    const int16_t* di = dist + (size_t)cidx[i] * (size_t)n;
                    double* r0 = m0 + (size_t)i * (size_t)nc;
                    double ei = swe[i];
                    r0[i] = 0.0;
                    for (int j = i + 1; j < nc; j++) {
                        double ve = ei * swe[j] * (double)di[cidx[j]];
                        r0[j] = ve;
                        w_ewg_sum += ve;
                    }
                }
                if (fast_symmetric_eigenvalues(m0, nc, ev0) == CCHEM_OK) {
                    double se = 0.0;
                    for (int k = 0; k < nc; k++) se += fabs(ev0[k]);
                    values[QB_DEWG_SpMax].d  = ev0[nc - 1];
                    values[QB_DEWG_SpLo1].d  = ev0[0];
                    values[QB_DEWG_SpAbs].d  = se;
                    values[QB_DEWG_Wiener].d = w_ewg_sum;
                }

                if (mbuf != s_mat) free(mbuf);
            }
        }
    }

    /* ---- 8. Write remaining scalar outputs ---- */
    for (int k = 0; k < 3; k++) {
        values[QB_Regio_Het_Ortho + k].d    = reg_het[k];
        values[QB_Regio_EWG_Ortho + k].d    = reg_ewg[k];
        values[QB_Regio_EDG_Ortho + k].d    = reg_edg[k];
        values[QB_Regio_Hal_Ortho + k].d    = reg_hal[k];
        values[QB_Regio_Bulk_Ortho + k].d   = reg_blk[k];
        values[QB_Regio_CN_Ortho + k].d     = reg_cn[k];
        values[QB_Regio_NArHet_Ortho + k].d = reg_nar_het[k];
        values[QB_Regio_NArSub_Ortho + k].d = reg_nar_sub[k];
    }
    values[QB_Regio_Pat23].d = pat_23;
    values[QB_Regio_Pat26].d = pat_26;
    values[QB_Regio_Pat34].d = pat_34;
    values[QB_Regio_Pat35].d = pat_35;

    for (int k = 0; k < 11; k++) values[QB_SharpLag_BaseArom_d2 + k].d  = lag_ba[k];
    for (int k = 0; k < 9;  k++) values[QB_SharpLag_BaseHBA_d2 + k].d   = lag_bh[k];
    for (int k = 0; k < 8;  k++) values[QB_SharpLag_Ring2Ring_d1 + k].d = lag_rr[k];
    for (int k = 0; k < 6;  k++) values[QB_SharpLag_Ring2Ring_d9 + k].d = lag_rr[8 + k];
    for (int k = 0; k < 10; k++) values[QB_SharpLag_Ar2Ar_d3 + k].d     = lag_aa[k];
    for (int k = 0; k < 4;  k++) values[QB_SharpLag_Ar2Ar_d13 + k].d    = lag_aa[10 + k];
    for (int k = 0; k < 11; k++) values[QB_SharpLag_BaseHetAr_d2 + k].d = lag_b_het[k];
    for (int k = 0; k < 9;  k++) values[QB_SharpLag_BaseAcyl_d2 + k].d  = lag_b_ac[k];
    for (int k = 0; k < 10; k++) values[QB_SharpLag_BaseHalCN_d3 + k].d = lag_b_hc[k];
    for (int k = 0; k < 7;  k++) values[QB_SharpLag_AcylArom_d1 + k].d  = lag_ac_ar[k];

    values[QB_Arch_ArylPiperazine].d     = arch_pipz;
    values[QB_Arch_ArylPiperidine].d     = arch_pipd;
    values[QB_Arch_AcycDialkylAmine].d   = arch_acyc_dialk;
    values[QB_Arch_Aminotetralin].d      = arch_aminotet;
    values[QB_Arch_THIQ].d               = arch_thiq;
    values[QB_Base_MaxAlkylLen].d        = base_max_alk;
    values[QB_Base_NAlkylChains].d       = base_n_alk;
    values[QB_RingTax_5Arom].d           = r5_ar;
    values[QB_RingTax_5Aliph].d          = r5_al;
    values[QB_RingTax_6Arom].d           = r6_ar;
    values[QB_RingTax_6Aliph].d          = r6_al;
    values[QB_RingTax_7Plus].d           = r7_any;
    values[QB_RingTax_Bi66].d            = bi_66;
    values[QB_RingTax_Bi65].d            = bi_65;
    values[QB_RingTax_TriPlus].d         = tri_plus;
    values[QB_RingTax_Spiro].d           = spiro_c;
    values[QB_RingTax_Bridged].d         = bridge_c;
    values[QB_RingTax_BenzofusedSat].d   = benzofused_sat;
    values[QB_CliffSub_ArylCN].d         = sub_ar_cn;
    values[QB_CliffSub_ArylOMe].d        = sub_ar_ome;
    values[QB_CliffSub_ArylCl].d         = sub_ar_cl;
    values[QB_CliffSub_ArylF].d          = sub_ar_f;
    values[QB_CliffSub_Catechol].d       = sub_catechol;
    values[QB_CliffSub_AzoHydr].d        = sub_azo_hydr;
    values[QB_CliffSub_ThioLink].d       = sub_thio_link;
    values[QB_CliffSub_OxyLink].d        = sub_oxy_link;
    values[QB_CliffSub_Imidazolidinone].d = sub_imid;
    values[QB_CliffSub_Biaryl].d         = sub_biaryl;

    for (int k = 0; k < NUM_QSAR_BITOPIC_DESCRIPTORS; k++) {
        if (!isfinite(values[k].d)) values[k].d = 0.0;
    }

    if (dbuf != s_dbl) free(dbuf);
    if (ibuf != s_int) free(ibuf);
    if (ubuf != s_u8)  free(ubuf);
    return NUM_QSAR_BITOPIC_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_bitopic_all, NUM_QSAR_BITOPIC_DESCRIPTORS)

/* ============================================================================
 * Descriptor Registration Table (216 Descriptors)
 * ============================================================================ */

#define QSAR_BITOPIC_LIST(X) \
    /* 1. RingRegio (28) */ \
    X(Regio_Het_Ortho, DESC_CATEGORY_ELECTRONIC, "Ring-anchor ortho heteroatom count") \
    X(Regio_Het_Meta, DESC_CATEGORY_ELECTRONIC, "Ring-anchor meta heteroatom count") \
    X(Regio_Het_Para, DESC_CATEGORY_ELECTRONIC, "Ring-anchor para heteroatom count") \
    X(Regio_EWG_Ortho, DESC_CATEGORY_ELECTRONIC, "Ring-anchor ortho EWG inductive substituent sum") \
    X(Regio_EWG_Meta, DESC_CATEGORY_ELECTRONIC, "Ring-anchor meta EWG inductive substituent sum") \
    X(Regio_EWG_Para, DESC_CATEGORY_ELECTRONIC, "Ring-anchor para EWG inductive substituent sum") \
    X(Regio_EDG_Ortho, DESC_CATEGORY_ELECTRONIC, "Ring-anchor ortho EDG donor substituent sum") \
    X(Regio_EDG_Meta, DESC_CATEGORY_ELECTRONIC, "Ring-anchor meta EDG donor substituent sum") \
    X(Regio_EDG_Para, DESC_CATEGORY_ELECTRONIC, "Ring-anchor para EDG donor substituent sum") \
    X(Regio_Hal_Ortho, DESC_CATEGORY_ELECTRONIC, "Ring-anchor ortho halogen/CF3 substituent sum") \
    X(Regio_Hal_Meta, DESC_CATEGORY_ELECTRONIC, "Ring-anchor meta halogen/CF3 substituent sum") \
    X(Regio_Hal_Para, DESC_CATEGORY_ELECTRONIC, "Ring-anchor para halogen/CF3 substituent sum") \
    X(Regio_Bulk_Ortho, DESC_CATEGORY_STERIC, "Ring-anchor ortho substituent steric bulk") \
    X(Regio_Bulk_Meta, DESC_CATEGORY_STERIC, "Ring-anchor meta substituent steric bulk") \
    X(Regio_Bulk_Para, DESC_CATEGORY_STERIC, "Ring-anchor para substituent steric bulk") \
    X(Regio_CN_Ortho, DESC_CATEGORY_ELECTRONIC, "Ring-anchor ortho nitrile/carbonyl/sulfonyl sum") \
    X(Regio_CN_Meta, DESC_CATEGORY_ELECTRONIC, "Ring-anchor meta nitrile/carbonyl/sulfonyl sum") \
    X(Regio_CN_Para, DESC_CATEGORY_ELECTRONIC, "Ring-anchor para nitrile/carbonyl/sulfonyl sum") \
    X(Regio_NArHet_Ortho, DESC_CATEGORY_ELECTRONIC, "N-linked aryl ortho ring-heteroatom count") \
    X(Regio_NArHet_Meta, DESC_CATEGORY_ELECTRONIC, "N-linked aryl meta ring-heteroatom count") \
    X(Regio_NArHet_Para, DESC_CATEGORY_ELECTRONIC, "N-linked aryl para ring-heteroatom count") \
    X(Regio_NArSub_Ortho, DESC_CATEGORY_STERIC, "N-linked aryl ortho substituent count") \
    X(Regio_NArSub_Meta, DESC_CATEGORY_STERIC, "N-linked aryl meta substituent count") \
    X(Regio_NArSub_Para, DESC_CATEGORY_STERIC, "N-linked aryl para substituent count") \
    X(Regio_Pat23, DESC_CATEGORY_COUNTS, "2,3-disubstituted 6-ring relative to anchor count") \
    X(Regio_Pat26, DESC_CATEGORY_COUNTS, "2,6-disubstituted 6-ring relative to anchor count") \
    X(Regio_Pat34, DESC_CATEGORY_COUNTS, "3,4-disubstituted 6-ring relative to anchor count") \
    X(Regio_Pat35, DESC_CATEGORY_COUNTS, "3,5-disubstituted 6-ring relative to anchor count") \
    /* 2. SharpLag + BitopicPoles (56) */ \
    X(SharpLag_BaseArom_d2, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=2") \
    X(SharpLag_BaseArom_d3, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=3") \
    X(SharpLag_BaseArom_d4, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=4") \
    X(SharpLag_BaseArom_d5, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=5") \
    X(SharpLag_BaseArom_d6, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=6") \
    X(SharpLag_BaseArom_d7, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=7") \
    X(SharpLag_BaseArom_d8, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=8") \
    X(SharpLag_BaseArom_d9, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=9") \
    X(SharpLag_BaseArom_d10, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=10") \
    X(SharpLag_BaseArom_d11, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=11") \
    X(SharpLag_BaseArom_d12, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-Aromatic pair weight d=12") \
    X(SharpLag_BaseHBA_d2, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=2") \
    X(SharpLag_BaseHBA_d3, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=3") \
    X(SharpLag_BaseHBA_d4, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=4") \
    X(SharpLag_BaseHBA_d5, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=5") \
    X(SharpLag_BaseHBA_d6, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=6") \
    X(SharpLag_BaseHBA_d7, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=7") \
    X(SharpLag_BaseHBA_d8, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=8") \
    X(SharpLag_BaseHBA_d9, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=9") \
    X(SharpLag_BaseHBA_d10, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Base-HBA pair weight d=10") \
    X(SharpLag_Ring2Ring_d1, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=1") \
    X(SharpLag_Ring2Ring_d2, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=2") \
    X(SharpLag_Ring2Ring_d3, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=3") \
    X(SharpLag_Ring2Ring_d4, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=4") \
    X(SharpLag_Ring2Ring_d5, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=5") \
    X(SharpLag_Ring2Ring_d6, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=6") \
    X(SharpLag_Ring2Ring_d7, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=7") \
    X(SharpLag_Ring2Ring_d8, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=8") \
    X(SharpLag_Ar2Ar_d3, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=3") \
    X(SharpLag_Ar2Ar_d4, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=4") \
    X(SharpLag_Ar2Ar_d5, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=5") \
    X(SharpLag_Ar2Ar_d6, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=6") \
    X(SharpLag_Ar2Ar_d7, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=7") \
    X(SharpLag_Ar2Ar_d8, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=8") \
    X(SharpLag_Ar2Ar_d9, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=9") \
    X(SharpLag_Ar2Ar_d10, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=10") \
    X(SharpLag_Ar2Ar_d11, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=11") \
    X(SharpLag_Ar2Ar_d12, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=12") \
    X(Bitopic_BaseNearAr, DESC_CATEGORY_STERIC, "Shortest distance from basic anchor to nearest aromatic atom") \
    X(Bitopic_BaseFarAr, DESC_CATEGORY_STERIC, "Shortest distance from basic anchor to farthest aromatic system") \
    X(Bitopic_BaseNearAcyl, DESC_CATEGORY_STERIC, "Shortest distance from basic anchor to nearest acyl/sulfonyl") \
    X(Bitopic_BaseNearEWG, DESC_CATEGORY_STERIC, "Shortest distance from basic anchor to nearest halogen/CN") \
    X(Bitopic_FarRotSpan, DESC_CATEGORY_STERIC, "Acyclic path atom count between anchor and farthest aromatic ring") \
    X(Bitopic_FarSp3Frac, DESC_CATEGORY_RATIOS, "Sp3 carbon fraction on shortest path to farthest aromatic ring") \
    X(PoleA_LogP, DESC_CATEGORY_PROPERTIES, "Two-pole anchor half (Pole A) Crippen LogP sum") \
    X(PoleB_LogP, DESC_CATEGORY_PROPERTIES, "Two-pole distal half (Pole B) Crippen LogP sum") \
    X(PoleA_HBA, DESC_CATEGORY_COUNTS, "Two-pole anchor half (Pole A) HBA count") \
    X(PoleB_HBA, DESC_CATEGORY_COUNTS, "Two-pole distal half (Pole B) HBA count") \
    X(PoleA_Arom, DESC_CATEGORY_COUNTS, "Two-pole anchor half (Pole A) aromatic atom count") \
    X(PoleB_Arom, DESC_CATEGORY_COUNTS, "Two-pole distal half (Pole B) aromatic atom count") \
    X(PoleA_Hal, DESC_CATEGORY_COUNTS, "Two-pole anchor half (Pole A) halogen/CN count") \
    X(PoleB_Hal, DESC_CATEGORY_COUNTS, "Two-pole distal half (Pole B) halogen/CN count") \
    X(PoleA_PhiI, DESC_CATEGORY_ELECTRONIC, "Two-pole anchor half (Pole A) mean inductive field") \
    X(PoleB_PhiI, DESC_CATEGORY_ELECTRONIC, "Two-pole distal half (Pole B) mean inductive field") \
    X(PoleAsym_LogP, DESC_CATEGORY_PROPERTIES, "Two-pole lipophilic asymmetry PoleA - PoleB") \
    X(PoleAsym_HBA, DESC_CATEGORY_ELECTRONIC, "Two-pole polar asymmetry PoleA - PoleB") \
    /* 3. ScaffoldArch (28) */ \
    X(Arch_ArylPiperazine, DESC_CATEGORY_COUNTS, "Arylpiperazine ring architecture count") \
    X(Arch_ArylPiperidine, DESC_CATEGORY_COUNTS, "Arylpiperidine ring architecture count") \
    X(Arch_AcycDialkylAmine, DESC_CATEGORY_COUNTS, "Acyclic secondary/tertiary basic amine count") \
    X(Arch_Aminotetralin, DESC_CATEGORY_COUNTS, "Aminotetralin/aminoindane benzofused-amine count") \
    X(Arch_THIQ, DESC_CATEGORY_COUNTS, "Tetrahydroisoquinoline/benzazepine fused N-ring count") \
    X(Base_MaxAlkylLen, DESC_CATEGORY_STERIC, "Longest pure terminal acyclic sp3-alkyl chain on basic N") \
    X(Base_NAlkylChains, DESC_CATEGORY_COUNTS, "Max count of terminal sp3-alkyl chains on a basic N") \
    X(RingTax_5Arom, DESC_CATEGORY_COUNTS, "5-membered all-aromatic SSSR ring count") \
    X(RingTax_5Aliph, DESC_CATEGORY_COUNTS, "5-membered non-aromatic SSSR ring count") \
    X(RingTax_6Arom, DESC_CATEGORY_COUNTS, "6-membered all-aromatic SSSR ring count") \
    X(RingTax_6Aliph, DESC_CATEGORY_COUNTS, "6-membered non-aromatic SSSR ring count") \
    X(RingTax_7Plus, DESC_CATEGORY_COUNTS, ">=7-membered SSSR ring count") \
    X(RingTax_Bi66, DESC_CATEGORY_COUNTS, "Fused 6-6 bicyclic ring system count") \
    X(RingTax_Bi65, DESC_CATEGORY_COUNTS, "Fused 6-5 bicyclic ring system count") \
    X(RingTax_TriPlus, DESC_CATEGORY_COUNTS, "Tricyclic or larger fused ring system count") \
    X(RingTax_Spiro, DESC_CATEGORY_COUNTS, "Spiro ring junction pair count") \
    X(RingTax_Bridged, DESC_CATEGORY_COUNTS, "Bridged ring junction pair count") \
    X(RingTax_BenzofusedSat, DESC_CATEGORY_COUNTS, "Benzofused saturated bicyclic ring system count") \
    X(CliffSub_ArylCN, DESC_CATEGORY_COUNTS, "Aryl-nitrile substituent count") \
    X(CliffSub_ArylOMe, DESC_CATEGORY_COUNTS, "Aryl-methoxy substituent count") \
    X(CliffSub_ArylCl, DESC_CATEGORY_COUNTS, "Aryl-chloro substituent count") \
    X(CliffSub_ArylF, DESC_CATEGORY_COUNTS, "Aryl-fluoro substituent count") \
    X(CliffSub_Catechol, DESC_CATEGORY_COUNTS, "Ortho-dihydroxy aromatic catechol pair count") \
    X(CliffSub_AzoHydr, DESC_CATEGORY_COUNTS, "Non-aromatic N-N azo/hydrazone bond count") \
    X(CliffSub_ThioLink, DESC_CATEGORY_COUNTS, "Acyclic thioether -S- linker count") \
    X(CliffSub_OxyLink, DESC_CATEGORY_COUNTS, "Aryl-O-alkyl ether linker count") \
    X(CliffSub_Imidazolidinone, DESC_CATEGORY_COUNTS, "Cyclic saturated urea/imidazolidinone count") \
    X(CliffSub_Biaryl, DESC_CATEGORY_COUNTS, "Direct exocyclic biaryl C(ar)-C(ar) bond count") \
    /* 4. DistSpec + BetweennessDecomp (32) */ \
    X(D_Eig_Hi2, DESC_CATEGORY_PROPERTIES, "Second largest eigenvalue of distance matrix D") \
    X(D_Eig_Lo1, DESC_CATEGORY_PROPERTIES, "Most negative (bipolar dumbbell) eigenvalue of distance matrix D") \
    X(D_Eig_Lo2, DESC_CATEGORY_PROPERTIES, "Second most negative (tripolar) eigenvalue of distance matrix D") \
    X(D_Eig_Lo3, DESC_CATEGORY_PROPERTIES, "Third most negative eigenvalue of distance matrix D") \
    X(D_Eig_Hi1_OverN, DESC_CATEGORY_RATIOS, "Normalized Perron distance eigenvalue SpMax(D)/n") \
    X(D_Eig_Lo1_OverHi1, DESC_CATEGORY_RATIOS, "Dumbbell bipolar ratio |lambda_min(D)|/lambda_max(D)") \
    X(D_Eig_LoGap12, DESC_CATEGORY_PROPERTIES, "Dumbbell spectral gap |lambda_min1(D)| - |lambda_min2(D)|") \
    X(DPol_SpMax, DESC_CATEGORY_ELECTRONIC, "Polar/basic-weighted distance matrix largest eigenvalue") \
    X(DPol_SpLo1, DESC_CATEGORY_ELECTRONIC, "Polar/basic-weighted distance matrix most negative eigenvalue") \
    X(DPol_SpLo2, DESC_CATEGORY_ELECTRONIC, "Polar/basic-weighted distance matrix 2nd negative eigenvalue") \
    X(DPol_SpAbs, DESC_CATEGORY_ELECTRONIC, "Polar/basic-weighted distance matrix spectral energy") \
    X(DPol_Wiener, DESC_CATEGORY_ELECTRONIC, "Polar/basic-weighted Wiener distance index") \
    X(DRing_SpMax, DESC_CATEGORY_STERIC, "Ring/aromatic-weighted distance matrix largest eigenvalue") \
    X(DRing_SpLo1, DESC_CATEGORY_STERIC, "Ring/aromatic-weighted distance matrix most negative eigenvalue") \
    X(DRing_SpLo2, DESC_CATEGORY_STERIC, "Ring/aromatic-weighted distance matrix 2nd negative eigenvalue") \
    X(DRing_SpAbs, DESC_CATEGORY_STERIC, "Ring/aromatic-weighted distance matrix spectral energy") \
    X(DRing_Wiener, DESC_CATEGORY_STERIC, "Ring/aromatic-weighted Wiener distance index") \
    X(DEWG_SpMax, DESC_CATEGORY_ELECTRONIC, "Halogen/CN/acyl-weighted distance matrix largest eigenvalue") \
    X(DEWG_SpLo1, DESC_CATEGORY_ELECTRONIC, "Halogen/CN/acyl-weighted distance matrix most negative eigenvalue") \
    X(DEWG_SpAbs, DESC_CATEGORY_ELECTRONIC, "Halogen/CN/acyl-weighted distance matrix spectral energy") \
    X(DEWG_Wiener, DESC_CATEGORY_ELECTRONIC, "Halogen/CN/acyl-weighted Wiener distance index") \
    X(Betw_Max, DESC_CATEGORY_PROPERTIES, "Maximum normalized Brandes betweenness centrality") \
    X(Betw_Std, DESC_CATEGORY_PROPERTIES, "Standard deviation of Brandes betweenness centrality") \
    X(Betw_Top3Mean, DESC_CATEGORY_PROPERTIES, "Mean of top-3 Brandes betweenness centralities") \
    X(Betw_BaseMean, DESC_CATEGORY_PROPERTIES, "Mean Brandes betweenness of basic nitrogen sites") \
    X(Betw_BaseMax, DESC_CATEGORY_PROPERTIES, "Maximum Brandes betweenness of basic nitrogen sites") \
    X(Betw_LinkerMean, DESC_CATEGORY_PROPERTIES, "Mean Brandes betweenness of Murcko linker atoms") \
    X(Betw_LinkerMax, DESC_CATEGORY_PROPERTIES, "Maximum Brandes betweenness of Murcko linker atoms") \
    X(Betw_RingMean, DESC_CATEGORY_PROPERTIES, "Mean Brandes betweenness of ring atoms") \
    X(Betw_AromMean, DESC_CATEGORY_PROPERTIES, "Mean Brandes betweenness of aromatic atoms") \
    X(Betw_TermMean, DESC_CATEGORY_PROPERTIES, "Mean Brandes betweenness of terminal substituent atoms") \
    X(Betw_BaseOverMax, DESC_CATEGORY_RATIOS, "Relative centrality of basic site Betw_BaseMax/Betw_Max") \
    /* 5. SharpBitopic_Ext (72) */ \
    X(RingSys_MinDist_Min, DESC_CATEGORY_STERIC, "Shortest linker length among all distinct ring-system pairs") \
    X(RingSys_MinDist_Max, DESC_CATEGORY_STERIC, "Longest minimum linker length among distinct ring-system pairs") \
    X(RingSys_MinDist_Mean, DESC_CATEGORY_STERIC, "Mean minimum linker length across distinct ring-system pairs") \
    X(RingSys_PairL1, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 1") \
    X(RingSys_PairL2, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 2") \
    X(RingSys_PairL3, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 3") \
    X(RingSys_PairL4, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 4") \
    X(RingSys_PairL5, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 5") \
    X(RingSys_PairL6, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 6") \
    X(RingSys_PairL7, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 7") \
    X(RingSys_PairL8, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 8") \
    X(RingSys_PairL9, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 9") \
    X(RingSys_PairL10, DESC_CATEGORY_COUNTS, "Distinct ring-system pairs separated by min linker length 10") \
    X(ArSys_MinDist_Min, DESC_CATEGORY_STERIC, "Shortest linker length between distinct aromatic ring systems") \
    X(ArSys_MinDist_Max, DESC_CATEGORY_STERIC, "Longest minimum linker length between distinct aromatic systems") \
    X(ArSys_PairL1, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 1") \
    X(ArSys_PairL2, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 2") \
    X(ArSys_PairL3, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 3") \
    X(ArSys_PairL4, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 4") \
    X(ArSys_PairL5, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 5") \
    X(ArSys_PairL6, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 6") \
    X(ArSys_PairL7, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 7") \
    X(ArSys_PairL8, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 8") \
    X(ArSys_PairL9, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 9") \
    X(ArSys_PairL10, DESC_CATEGORY_COUNTS, "Distinct aromatic ring-system pairs at min linker length 10") \
    X(SharpLag_Ring2Ring_d9, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=9") \
    X(SharpLag_Ring2Ring_d10, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=10") \
    X(SharpLag_Ring2Ring_d11, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=11") \
    X(SharpLag_Ring2Ring_d12, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=12") \
    X(SharpLag_Ring2Ring_d13, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=13") \
    X(SharpLag_Ring2Ring_d14, DESC_CATEGORY_COUNTS, "Inter-ring-system atom pairs at exact lag d=14") \
    X(SharpLag_Ar2Ar_d13, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=13") \
    X(SharpLag_Ar2Ar_d14, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=14") \
    X(SharpLag_Ar2Ar_d15, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=15") \
    X(SharpLag_Ar2Ar_d16, DESC_CATEGORY_COUNTS, "Inter-ring-system aromatic pairs at exact lag d=16") \
    X(SharpLag_BaseHetAr_d2, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=2") \
    X(SharpLag_BaseHetAr_d3, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=3") \
    X(SharpLag_BaseHetAr_d4, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=4") \
    X(SharpLag_BaseHetAr_d5, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=5") \
    X(SharpLag_BaseHetAr_d6, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=6") \
    X(SharpLag_BaseHetAr_d7, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=7") \
    X(SharpLag_BaseHetAr_d8, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=8") \
    X(SharpLag_BaseHetAr_d9, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=9") \
    X(SharpLag_BaseHetAr_d10, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=10") \
    X(SharpLag_BaseHetAr_d11, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=11") \
    X(SharpLag_BaseHetAr_d12, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-HeteroArom weight d=12") \
    X(SharpLag_BaseAcyl_d2, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=2") \
    X(SharpLag_BaseAcyl_d3, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=3") \
    X(SharpLag_BaseAcyl_d4, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=4") \
    X(SharpLag_BaseAcyl_d5, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=5") \
    X(SharpLag_BaseAcyl_d6, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=6") \
    X(SharpLag_BaseAcyl_d7, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=7") \
    X(SharpLag_BaseAcyl_d8, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=8") \
    X(SharpLag_BaseAcyl_d9, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=9") \
    X(SharpLag_BaseAcyl_d10, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Acyl/Sulfonyl weight d=10") \
    X(SharpLag_BaseHalCN_d3, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=3") \
    X(SharpLag_BaseHalCN_d4, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=4") \
    X(SharpLag_BaseHalCN_d5, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=5") \
    X(SharpLag_BaseHalCN_d6, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=6") \
    X(SharpLag_BaseHalCN_d7, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=7") \
    X(SharpLag_BaseHalCN_d8, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=8") \
    X(SharpLag_BaseHalCN_d9, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=9") \
    X(SharpLag_BaseHalCN_d10, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=10") \
    X(SharpLag_BaseHalCN_d11, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=11") \
    X(SharpLag_BaseHalCN_d12, DESC_CATEGORY_ELECTRONIC, "Exact integer-lag Base-Halogen/CN weight d=12") \
    X(SharpLag_AcylArom_d1, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Acyl/Sulfonyl-Aromatic count d=1") \
    X(SharpLag_AcylArom_d2, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Acyl/Sulfonyl-Aromatic count d=2") \
    X(SharpLag_AcylArom_d3, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Acyl/Sulfonyl-Aromatic count d=3") \
    X(SharpLag_AcylArom_d4, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Acyl/Sulfonyl-Aromatic count d=4") \
    X(SharpLag_AcylArom_d5, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Acyl/Sulfonyl-Aromatic count d=5") \
    X(SharpLag_AcylArom_d6, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Acyl/Sulfonyl-Aromatic count d=6") \
    X(SharpLag_AcylArom_d7, DESC_CATEGORY_PROPERTIES, "Exact integer-lag Acyl/Sulfonyl-Aromatic count d=7")

#define DEFINE_QB_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QB_##key, value); \
}
QSAR_BITOPIC_LIST(DEFINE_QB_FN)

void descriptors_register_qsar_bitopic(void) {
#define DEFINE_QB_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_BITOPIC_LIST(DEFINE_QB_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_BITOPIC_DESCRIPTORS,
                   "Missing QSAR bitopic descriptor definition");
    for (int i = 0; i < NUM_QSAR_BITOPIC_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
