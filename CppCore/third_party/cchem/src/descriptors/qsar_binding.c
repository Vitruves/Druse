/* Original Untouched-Domain Protein-Ligand Steric Occlusion & Aryl o/m/p NEON Descriptors (16).
 *
 * First-principles medicinal-chemistry steric-accessibility & positional-isomerism world
 * completely absent from existing cchem descriptors, engineered natively for ARM NEON
 * (float64x2_t FMA) with exact scalar fallback and strict atom-order, Kekule, and
 * explicit-H invariance:
 *
 *  - Local Pharmacophore Steric Occlusion (StericOcc_BaseAlphaCrowd, BaseConeVol,
 *    HBD_Crowd, HBA_Crowd, QuatNearWarhead): 1-2 hop vdW steric cone crowding and
 *    quaternary sp3 occlusion around basic amines, H-bond donors, and H-bond acceptors.
 *  - Biaryl / Aryl-Linker Dihedral Twist (StericOcc_BiarylTwist, BiarylMaxTwist):
 *    ortho-substituent steric bulk flanking exocyclic rotatable aryl-aryl, aryl-NH,
 *    and aryl-C(=O) linkers governing planar vs twisted bioactive conformations.
 *  - 6-Membered Aromatic Ring ortho/meta/para Positional Geometry (StericOcc_OrthoVol,
 *    MetaVol, ParaVol, ParaToOrthoRatio, OrthoLipo, ParaLipo, MetaHalElec, ParaPushPull,
 *    ArylSubDensity): exact positional isomerism steric, lipophilic, and electronic
 *    push-pull signatures capturing sharp positional activity cliffs.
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
#include "properties.h"

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(CCHEM_QSAR_BINDING_DISABLE_NEON)
#include <arm_neon.h>
#define QBND_HAVE_NEON 1
#else
#define QBND_HAVE_NEON 0
#endif

#define QBND_STACK_ATOMS 128
#define QBND_MAX_RINGS   32

enum {
    QBND_StericOcc_BaseAlphaCrowd = 0,
    QBND_StericOcc_BaseConeVol,
    QBND_StericOcc_HBD_Crowd,
    QBND_StericOcc_HBA_Crowd,
    QBND_StericOcc_BiarylTwist,
    QBND_StericOcc_BiarylMaxTwist,
    QBND_StericOcc_OrthoVol,
    QBND_StericOcc_MetaVol,
    QBND_StericOcc_ParaVol,
    QBND_StericOcc_ParaToOrthoRatio,
    QBND_StericOcc_OrthoLipo,
    QBND_StericOcc_ParaLipo,
    QBND_StericOcc_MetaHalElec,
    QBND_StericOcc_ParaPushPull,
    QBND_StericOcc_QuatNearWarhead,
    QBND_StericOcc_ArylSubDensity,
    NUM_QSAR_BINDING_DESCRIPTORS
};

static inline double qbnd_clean(double x) {
    return isfinite(x) ? x : 0.0;
}

typedef struct {
    int atoms[6];
    uint64_t sig;
} arom6_t;

/* Kekule-invariant 6-membered aromatic ring enumerator */
static int find_arom6_rings(const molecule_t* mol, const fast_graph_t* g,
                            arom6_t* out, int cap) {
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
                            for (int r = 0; r < nr; r++) {
                                if (out[r].sig == sig) { dup = true; break; }
                            }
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

static int compute_qsar_binding_all(const molecule_t* mol, descriptor_value_t* values) {
    for (int i = 0; i < NUM_QSAR_BINDING_DESCRIPTORS; i++) values[i].d = 0.0;
    if (!mol || mol->num_atoms == 0) return NUM_QSAR_BINDING_DESCRIPTORS;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n <= 0) return NUM_QSAR_BINDING_DESCRIPTORS;
    if (!fast_graph_ensure_bfs(g)) return NUM_QSAR_BINDING_DESCRIPTORS;

    const int n = g->n;
    const size_t sn = (size_t)n;

    double stack_d[QBND_STACK_ATOMS * 4];
    double* dbuf = (n <= QBND_STACK_ATOMS) ? stack_d : malloc(sn * 4u * sizeof(double));
    uint8_t stack_u8[QBND_STACK_ATOMS * 5];
    uint8_t* u8buf = (n <= QBND_STACK_ATOMS) ? stack_u8 : malloc(sn * 5u * sizeof(uint8_t));

    if (!dbuf || !u8buf) {
        if (dbuf != stack_d) free(dbuf);
        if (u8buf != stack_u8) free(u8buf);
        return NUM_QSAR_BINDING_DESCRIPTORS;
    }

    double* lipo = dbuf + 0u * sn;
    double* vol  = dbuf + 1u * sn;
    double* elec = dbuf + 2u * sn;
    double* tmpv = dbuf + 3u * sn;

    uint8_t* is_hbd  = u8buf + 0u * sn;
    uint8_t* is_hba  = u8buf + 1u * sn;
    uint8_t* is_base = u8buf + 2u * sn;
    uint8_t* is_sp2  = u8buf + 3u * sn;
    uint8_t* is_quat = u8buf + 4u * sn;

    for (int i = 0; i < n; i++) {
        int ai = g->h2a[i];
        const atom_t* a = &mol->atoms[ai];
        const elem_props_t* ep = get_elem_props(a->element);
        int deg = g->deg[i];
        int nh = attached_h(mol, a);

        lipo[i] = wc_contributions[wc_atom_type(mol, a)].logp;
        vol[i]  = (ep->vdw > 1.0) ? ep->vdw : 18.0;
        tmpv[i] = 0.0;

        double max_bo = 1.0;
        bool has_dbl_o = false, has_trp_n = false, has_arom_nbr = false;
        bool bonded_to_carbonyl = false, bonded_to_so_po = false;
        int n_f_nbr = 0, n_o_nbr = 0;

        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int j = g->adj_to[e];
            int aj = g->h2a[j];
            double bo = g->adj_bo[e];
            if (bo > max_bo) max_bo = bo;
            const atom_t* ajp = &mol->atoms[aj];
            if (ajp->aromatic) has_arom_nbr = true;
            if (ajp->element == ELEM_F) n_f_nbr++;
            if (ajp->element == ELEM_O) {
                n_o_nbr++;
                if (bo >= 1.8 || (ajp->charge < 0 && g->deg[j] == 1)) has_dbl_o = true;
            }
            if (ajp->element == ELEM_N && bo >= 2.5) has_trp_n = true;
            if (ajp->element == ELEM_C || ajp->element == ELEM_S || ajp->element == ELEM_P) {
                for (int e2 = g->adj_off[j]; e2 < g->adj_off[j + 1]; e2++) {
                    int w = g->adj_to[e2];
                    if (w == i) continue;
                    const atom_t* awp = &mol->atoms[g->h2a[w]];
                    if ((awp->element == ELEM_O || awp->element == ELEM_S) &&
                        (g->adj_bo[e2] >= 1.8 || (awp->charge < 0 && g->deg[w] == 1))) {
                        if (ajp->element == ELEM_C) bonded_to_carbonyl = true;
                        else bonded_to_so_po = true;
                    }
                }
            }
        }

        is_sp2[i]  = (a->aromatic || max_bo >= 1.8) ? 1 : 0;
        is_quat[i] = (a->element == ELEM_C && !a->aromatic && deg == 4 && nh == 0) ? 1 : 0;
        is_hbd[i]  = ((a->element == ELEM_O || a->element == ELEM_N || a->element == ELEM_S) && nh > 0) ? 1 : 0;
        is_hba[i]  = ((a->element == ELEM_O || a->element == ELEM_N) && a->charge <= 0 &&
                      !(a->element == ELEM_N && a->aromatic && nh > 0) &&
                      !(a->element == ELEM_N && bonded_to_carbonyl)) ? 1 : 0;
        is_base[i] = (a->element == ELEM_N &&
                      (a->charge > 0 ||
                       (!bonded_to_carbonyl && !bonded_to_so_po && !a->aromatic &&
                        max_bo < 1.8 && !has_arom_nbr))) ? 1 : 0;

        /* Combined Taft-Hammett substituent electronic constant (sigma_I + sigma_R) */
        double el = 0.0;
        if (a->element == ELEM_F)       el = +0.18;
        else if (a->element == ELEM_Cl) el = +0.24;
        else if (a->element == ELEM_Br) el = +0.26;
        else if (a->element == ELEM_I)  el = +0.23;
        else if (a->element == ELEM_O)  el = (has_dbl_o || (deg == 1 && max_bo >= 1.8)) ? +0.50 : -0.18;
        else if (a->element == ELEM_N) {
            if (n_o_nbr >= 2)            el = +0.80;
            else if (a->charge > 0)      el = +0.90;
            else if (a->aromatic && nh == 0) el = +0.52;
            else if (bonded_to_carbonyl) el = +0.01;
            else                         el = -0.41;
        } else if (a->element == ELEM_S) {
            el = (n_o_nbr >= 2) ? +0.71 : ((n_o_nbr == 1) ? +0.53 : +0.05);
        } else if (a->element == ELEM_C) {
            if (n_f_nbr >= 3)            el = +0.52;
            else if (has_trp_n)          el = +0.69;
            else if (has_dbl_o)          el = +0.44;
            else if (!a->aromatic && max_bo < 1.3 && deg == 1) el = -0.15;
        } else if (a->element == ELEM_P) {
            el = +0.45;
        }
        elec[i] = el;
    }

    /* 1. Local warhead steric cone crowding (NEON float64x2_t FMA) */
    double base_alpha = 0.0, base_cone = 0.0, hbd_crowd = 0.0, hba_crowd = 0.0;
    int n_base = 0, n_hbd = 0, n_hba = 0;
    double quat_near_wh = 0.0;

    for (int i = 0; i < n; i++) {
        if (!(is_base[i] || is_hbd[i] || is_hba[i])) continue;
        const int16_t* drow = g->dist + (size_t)i * sn;
        double c_alpha = 0.0, c_cone = 0.0;
        for (int j = 0; j < n; j++) {
            int d = drow[j];
            if (d == 1) {
                tmpv[j] = 1.0;
                c_alpha += (double)(g->deg[j] - 1) + (is_quat[j] ? 2.0 : 0.0);
                if (is_quat[j]) quat_near_wh += 1.0;
            } else if (d == 2) {
                tmpv[j] = 0.55;
                if (is_quat[j]) quat_near_wh += 0.5;
            } else {
                tmpv[j] = 0.0;
            }
        }
        int k = 0;
#if QBND_HAVE_NEON
        float64x2_t acc = vdupq_n_f64(0.0);
        for (; k + 1 < n; k += 2) {
            acc = vfmaq_f64(acc, vld1q_f64(tmpv + k), vld1q_f64(vol + k));
        }
        c_cone = vaddvq_f64(acc);
#endif
        for (; k < n; k++) c_cone += tmpv[k] * vol[k];

        if (is_base[i]) { base_alpha += c_alpha; base_cone += c_cone; n_base++; }
        if (is_hbd[i])  { hbd_crowd  += c_cone;  n_hbd++; }
        if (is_hba[i])  { hba_crowd  += c_cone;  n_hba++; }
    }
    values[QBND_StericOcc_BaseAlphaCrowd].d  = (n_base > 0) ? qbnd_clean(base_alpha / (double)n_base) : 0.0;
    values[QBND_StericOcc_BaseConeVol].d     = (n_base > 0) ? qbnd_clean(base_cone  / (double)n_base) : 0.0;
    values[QBND_StericOcc_HBD_Crowd].d       = (n_hbd  > 0) ? qbnd_clean(hbd_crowd  / (double)n_hbd)  : 0.0;
    values[QBND_StericOcc_HBA_Crowd].d       = (n_hba  > 0) ? qbnd_clean(hba_crowd  / (double)n_hba)  : 0.0;
    values[QBND_StericOcc_QuatNearWarhead].d = qbnd_clean(quat_near_wh);

    /* 2. Biaryl / aryl-NH / aryl-C(=O) ortho-substituent dihedral twist */
    double twist_sum = 0.0, twist_max = 0.0;
    for (int u = 0; u < n; u++) {
        const atom_t* au = &mol->atoms[g->h2a[u]];
        if (!au->aromatic) continue;
        for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
            int v = g->adj_to[e];
            int bidx = atom_get_bond_to(au, g->h2a[v]);
            if (bidx >= 0 && mol->bonds[bidx].in_ring) continue;
            const atom_t* av = &mol->atoms[g->h2a[v]];
            if (!(av->aromatic || is_sp2[v] || (av->element == ELEM_N && g->deg[v] >= 2))) continue;
            double ortho_bulk = 0.0;
            for (int eu = g->adj_off[u]; eu < g->adj_off[u + 1]; eu++) {
                int k = g->adj_to[eu];
                if (k == v || !mol->atoms[g->h2a[k]].aromatic) continue;
                for (int ek = g->adj_off[k]; ek < g->adj_off[k + 1]; ek++) {
                    int s = g->adj_to[ek];
                    if (s == u || mol->atoms[g->h2a[s]].aromatic) continue;
                    ortho_bulk += vol[s] * 0.05;
                }
            }
            if (ortho_bulk > 0.0) {
                twist_sum += ortho_bulk;
                if (ortho_bulk > twist_max) twist_max = ortho_bulk;
            }
        }
    }
    values[QBND_StericOcc_BiarylTwist].d    = qbnd_clean(twist_sum);
    values[QBND_StericOcc_BiarylMaxTwist].d = qbnd_clean(twist_max);

    /* 3. Exact ortho / meta / para substituent geometry on 6-membered aromatic rings */
    arom6_t rings[QBND_MAX_RINGS];
    int nr = find_arom6_rings(mol, g, rings, QBND_MAX_RINGS);
    double o_vol = 0.0, m_vol = 0.0, p_vol = 0.0;
    double o_lipo = 0.0, p_lipo = 0.0, m_hal_elec = 0.0, p_push_pull = 0.0;
    int total_subs = 0;

    for (int r = 0; r < nr; r++) {
        double sub_vol[6] = {0}, sub_lipo[6] = {0}, sub_elec[6] = {0};
        uint8_t has_sub[6] = {0}, is_hal_sub[6] = {0};
        for (int p = 0; p < 6; p++) {
            int u = rings[r].atoms[p];
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int s = g->adj_to[e];
                bool in_this = false;
                for (int q2 = 0; q2 < 6; q2++) if (rings[r].atoms[q2] == s) { in_this = true; break; }
                if (in_this) continue;
                has_sub[p] = 1;
                sub_vol[p]  += vol[s] * 0.05;
                sub_lipo[p] += lipo[s];
                sub_elec[p] += elec[s];
                element_t se = mol->atoms[g->h2a[s]].element;
                if (se == ELEM_F || se == ELEM_Cl || se == ELEM_Br || se == ELEM_I) is_hal_sub[p] = 1;
            }
            if (has_sub[p]) total_subs++;
        }
        for (int p = 0; p < 6; p++) {
            if (!has_sub[p]) continue;
            for (int q2 = p + 1; q2 < 6; q2++) {
                if (!has_sub[q2]) continue;
                int dist = q2 - p;
                if (dist > 3) dist = 6 - dist;
                double vp = sub_vol[p] * sub_vol[q2];
                if (dist == 1) {
                    o_vol  += vp;
                    o_lipo += 0.5 * (sub_lipo[p] + sub_lipo[q2]);
                } else if (dist == 2) {
                    m_vol += vp;
                    if (is_hal_sub[p] || is_hal_sub[q2]) m_hal_elec += fabs(sub_elec[p] + sub_elec[q2]);
                } else if (dist == 3) {
                    p_vol  += vp;
                    p_lipo += 0.5 * (sub_lipo[p] + sub_lipo[q2]);
                    p_push_pull += fabs(sub_elec[p] - sub_elec[q2]);
                }
            }
        }
    }
    values[QBND_StericOcc_OrthoVol].d         = qbnd_clean(o_vol);
    values[QBND_StericOcc_MetaVol].d          = qbnd_clean(m_vol);
    values[QBND_StericOcc_ParaVol].d          = qbnd_clean(p_vol);
    values[QBND_StericOcc_ParaToOrthoRatio].d = qbnd_clean((p_vol + 0.1) / (o_vol + 0.1));
    values[QBND_StericOcc_OrthoLipo].d        = qbnd_clean(o_lipo);
    values[QBND_StericOcc_ParaLipo].d         = qbnd_clean(p_lipo);
    values[QBND_StericOcc_MetaHalElec].d      = qbnd_clean(m_hal_elec);
    values[QBND_StericOcc_ParaPushPull].d     = qbnd_clean(p_push_pull);
    values[QBND_StericOcc_ArylSubDensity].d   = (nr > 0) ? qbnd_clean((double)total_subs / (double)nr) : 0.0;

    if (dbuf != stack_d) free(dbuf);
    if (u8buf != stack_u8) free(u8buf);
    return NUM_QSAR_BINDING_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(compute_qsar_binding_all, NUM_QSAR_BINDING_DESCRIPTORS)

#define QSAR_BINDING_LIST(X) \
    X(StericOcc_BaseAlphaCrowd,  DESC_CATEGORY_STERIC,     "Alpha branching steric crowding around basic amines") \
    X(StericOcc_BaseConeVol,     DESC_CATEGORY_STERIC,     "1-2 hop steric cone vdW volume around basic amines") \
    X(StericOcc_HBD_Crowd,       DESC_CATEGORY_STERIC,     "1-2 hop steric cone volume occluding H-bond donors") \
    X(StericOcc_HBA_Crowd,       DESC_CATEGORY_STERIC,     "1-2 hop steric cone volume occluding H-bond acceptors") \
    X(StericOcc_BiarylTwist,     DESC_CATEGORY_STERIC,     "Total ortho-substituent dihedral twist on aryl linkers") \
    X(StericOcc_BiarylMaxTwist,  DESC_CATEGORY_STERIC,     "Max single aryl-linker ortho dihedral twist bulk") \
    X(StericOcc_OrthoVol,        DESC_CATEGORY_STERIC,     "Ortho-substituted aryl pair steric volume product") \
    X(StericOcc_MetaVol,         DESC_CATEGORY_STERIC,     "Meta-substituted aryl pair steric volume product") \
    X(StericOcc_ParaVol,         DESC_CATEGORY_STERIC,     "Para-substituted aryl pair steric volume product") \
    X(StericOcc_ParaToOrthoRatio,DESC_CATEGORY_STERIC,     "Para-to-ortho aryl steric projection ratio") \
    X(StericOcc_OrthoLipo,       DESC_CATEGORY_PROPERTIES, "Mean lipophilicity of ortho-substituted aryl pairs") \
    X(StericOcc_ParaLipo,        DESC_CATEGORY_PROPERTIES, "Mean lipophilicity of para-substituted aryl pairs") \
    X(StericOcc_MetaHalElec,     DESC_CATEGORY_ELECTRONIC, "Electronic strength of meta-halogenated aryl pairs") \
    X(StericOcc_ParaPushPull,    DESC_CATEGORY_ELECTRONIC, "Para donor-acceptor electronic push-pull contrast") \
    X(StericOcc_QuatNearWarhead, DESC_CATEGORY_STERIC,     "Quaternary sp3 carbons within 1-2 bonds of HBD/HBA/Base") \
    X(StericOcc_ArylSubDensity,  DESC_CATEGORY_STERIC,     "Mean exocyclic substituent count per 6-membered aryl ring")

#define DEFINE_QBND_FN(key, cat, desc_str) \
static cchem_status_t desc_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, QBND_##key, value); \
}
QSAR_BINDING_LIST(DEFINE_QBND_FN)

void descriptors_register_qsar_binding(void) {
#define DEFINE_QBND_DEF(key, cat, desc_str) \
    { .name = #key, .description = desc_str, .category = cat, \
      .value_type = DESC_VALUE_DOUBLE, .compute = desc_##key },
    static const descriptor_def_t defs[] = { QSAR_BINDING_LIST(DEFINE_QBND_DEF) };
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_QSAR_BINDING_DESCRIPTORS,
                   "Missing QSAR binding descriptor definition");
    for (int i = 0; i < NUM_QSAR_BINDING_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
