/* Pharmacology and medicinal chemistry descriptors.
 *
 * Includes published 2D indices and local screening heuristics. The latter
 * do not establish bioavailability, toxicity or a physiological pKa.
 *
 * - QED / QED_Unweighted / QED_Max (Bickerton et al., Nature Chem. 2012)
 * - Veber (2002), Egan (2000), Ghose (1999), Muegge (2001), Astex Ro3 (2003),
 *   Pfizer 3/75 (Hughes 2008), GSK 4/400 (Gleeson 2008), Golden Triangle
 *   (Johnson 2009), Beyond-Ro5 (Doak 2014)
 * - Wager 6-parameter CNS MPO (2010), Clark logBB (1999), Didziapetris
 *   P-gp Rule of 4 (2003)
 * - GSK PFI (Young 2011), Delaney ESOL logS (2004), MCE-18 (Ivanenkov 2019)
 * - ZwitterionFlag, CationicAmphiphileRisk, MedChemAlertCount,
 *   MichaelAcceptorCount, MetabolicSoftSpotCount
 *
 * Wager and Golden Triangle use the embedded logD estimate, with an
 * explicit WCLogP fallback when the estimator is out of domain.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "chemistry.h"
#include "crippen.h"
#include "qsar.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"
#include "cchem/canonicalizer/molecule.h"

#define MEDCHEM_COLUMNS(X) \
    X(QED, DOUBLE, "Quantitative Estimate of Drug-likeness (Bickerton 2012, weighted)") \
    X(QED_Unweighted, DOUBLE, "Unweighted Quantitative Estimate of Drug-likeness") \
    X(QED_Max, DOUBLE, "Maximum-information weighted QED (Bickerton 2012)") \
    X(VeberViolations, INT, "Veber oral bioavailability rule violations (0-2)") \
    X(EganPass, INT, "Egan passive intestinal absorption filter (0/1)") \
    X(GhoseViolations, INT, "Ghose drug-likeness filter violations (0-4)") \
    X(MueggeViolations, INT, "Muegge pharmacophore filter violations (0-9)") \
    X(Ro3Violations, INT, "Astex Rule of 3 fragment-likeness violations (0-4)") \
    X(Ro3ExtViolations, INT, "Extended Astex Rule of 3 violations including RotB/TPSA (0-6)") \
    X(Pfizer375Warning, INT, "Pfizer 3/75 in vivo toxicology risk flag (LogP>3 & TPSA<75)") \
    X(GSK4400Pass, INT, "GSK 4/400 ADMET favorability flag (MW<=400 & LogP<=4)") \
    X(GoldenTrianglePass, INT, "Golden Triangle estimate using ccLogD74 or WCLogP (0/1)") \
    X(BeyondRo5, INT, "Doak oral beyond-Rule-of-5 (bRo5) zone indicator (0/1)") \
    X(CNS_MPO_Wager, DOUBLE, "Wager CNS MPO approximation with estimated logD and basic pKa (0-6)") \
    X(BBB_LogBB_Clark, DOUBLE, "Clark analytical blood-brain barrier logBB estimate") \
    X(PgpEffluxRuleOf4, INT, "Didziapetris P-gp Rule of 4 (+1 substrate, -1 non-substrate, 0 mid)") \
    X(PFI, DOUBLE, "Property Forecast Index proxy (WCLogP + AromaticRingCount)") \
    X(ESOL_LogS, DOUBLE, "Delaney analytical ESOL aqueous solubility estimate (log10 mol/L)") \
    X(MCE18, DOUBLE, "Ivanenkov MCE-18 graph complexity index") \
    X(ZwitterionFlag, INT, "Opposite ionizable pharmacophore sites in one component (0/1)") \
    X(CationicAmphiphileRisk, INT, "Lipophilic basic compound flag (heuristic, 0/1)") \
    X(MedChemAlertCount, INT, "Count of triggered medicinal chemistry structural alert classes") \
    X(MichaelAcceptorCount, INT, "Conjugated electrophilic Michael acceptor sites") \
    X(MetabolicSoftSpotCount, INT, "Candidate oxidation sites (structural heuristic)")

#define SLOT(name, type, text) MC_##name,
enum { MEDCHEM_COLUMNS(SLOT) NUM_MEDCHEM_DESCRIPTORS };
#undef SLOT

/* ============================================================================
 * Helpers: QED Asymmetric Double Sigmoid & Desirability Ramps
 * ============================================================================ */

typedef struct {
    double a, b, c, d, e, f, dmax;
} ads_param_t;

/* Bickerton et al., Nature Chemistry 4 (2012), 90-98 (Table S1 / RDKit QED). */
static const ads_param_t QED_PARAMS[8] = {
    {2.817065973,  392.5754953, 290.7489764, 2.419764353, 49.22325677, 65.37051707, 104.9805561}, /* MW */
    {3.172690585,  137.8624751, 2.534937431, 4.581497897, 0.822739154, 0.576295591, 131.3186604}, /* ALOGP */
    {2.948620388,  160.4605972, 3.615294657, 4.435986202, 0.290141953, 1.300669958, 148.7763046}, /* HBA */
    {1.618662227, 1010.051101,  0.985094388, 0.000000001, 0.713820843, 0.920922555, 258.1632616}, /* HBD */
    {1.876861559,  125.2232657, 62.90773554, 87.83366614, 12.01999824, 28.51324732, 104.5686167}, /* PSA */
    {0.010000000,  272.4121427, 2.558379970, 1.565547684, 1.271567166, 2.758063707, 105.4420403}, /* ROTB */
    {3.217788970,  957.7374108, 2.274627939, 0.000000001, 1.317690384, 0.375760881, 312.3372610}, /* AROM */
    {0.010000000, 1199.094025, -0.09002883,  0.000000001, 0.185904477, 0.875193782, 417.7253140}, /* ALERTS */
};

static double clamped_exp(double x) {
    if (x > 500.0) return exp(500.0);
    if (x < -500.0) return 0.0;
    return exp(x);
}

static double eval_ads(double x, const ads_param_t* p) {
    double e1 = 1.0 + clamped_exp(-(x - p->c + 0.5 * p->d) / p->e);
    double e2 = 1.0 + clamped_exp(-(x - p->c - 0.5 * p->d) / p->f);
    double val = (p->a + (p->b / e1) * (1.0 - 1.0 / e2)) / p->dmax;
    return val > 1e-12 ? val : 1e-12;
}

static double qed_score(const double d[8], const double w[8]) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 8; i++) {
        if (w[i] > 0.0) {
            num += w[i] * log(d[i]);
            den += w[i];
        }
    }
    return den > 0.0 ? exp(num / den) : 0.0;
}

/* Linear desirability ramp: 1 below lo, 0 above hi, linear in between. */
static double ramp_down(double x, double lo, double hi) {
    if (x <= lo) return 1.0;
    if (x >= hi) return 0.0;
    return (hi - x) / (hi - lo);
}

/* ============================================================================
 * Local chemical motifs
 * ============================================================================ */

static bool is_halogen_heavy(element_t e) {
    return e == ELEM_Cl || e == ELEM_Br || e == ELEM_I;
}

static bool is_any_halogen(element_t e) {
    return e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I;
}

static bool is_toxic_metal(element_t e) {
    switch (e) {
        case ELEM_Hg: case ELEM_Pb: case ELEM_As: case ELEM_Sb:
        case ELEM_Cd: case ELEM_Sn: case ELEM_Tl: case ELEM_Bi:
        case ELEM_Be: case ELEM_Cr: case ELEM_Ni: case ELEM_Se:
        case ELEM_Te: case ELEM_Ba: case ELEM_Sr:
            return true;
        default:
            return false;
    }
}

/* Electron-withdrawing group capable of activating a conjugated pi bond
 * as a Michael acceptor: C=O, C#N, S(=O)2, or NO2. */
static bool is_ewg_center(const molecule_t* mol, const atom_t* a) {
    if (a->element == ELEM_C) {
        if (has_double_bond_to(mol, a, ELEM_O)) return true;
        for (int j = 0; j < a->num_neighbors; j++) {
            if (mol->bonds[a->neighbor_bonds[j]].type == BOND_TRIPLE &&
                mol->atoms[a->neighbors[j]].element == ELEM_N) {
                return true;
            }
        }
        return false;
    }
    if (a->element == ELEM_S) return is_sulfonyl_sulfur(mol, a->index);
    return nitro_nitrogen(mol, a);
}

/* Count Michael acceptor sites: non-aromatic C=C or C#C conjugated to an EWG,
 * counted once per multiple bond even with two activating groups. */
static int count_michael_acceptors(const molecule_t* mol, bool* has_quinone_out) {
    int count = 0;
    bool has_quinone = false;
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        if (b->aromatic) continue;
        if (b->type != BOND_DOUBLE && b->type != BOND_TRIPLE) continue;
        const atom_t* a1 = &mol->atoms[b->atom1];
        const atom_t* a2 = &mol->atoms[b->atom2];
        if (a1->element != ELEM_C || a2->element != ELEM_C) continue;
        if (a1->aromatic || a2->aromatic) continue;
        /* Exclude cumulated C=C=O / C=C=C. */
        if (atom_bonds(mol, a1).doub > 1 || atom_bonds(mol, a2).doub > 1) continue;

        bool ewg1 = false, ewg2 = false;
        for (int j = 0; j < a1->num_neighbors; j++) {
            int nb = a1->neighbors[j];
            if (nb == b->atom2) continue;
            if (bond_get_order(&mol->bonds[a1->neighbor_bonds[j]]) == 1 &&
                is_ewg_center(mol, &mol->atoms[nb])) {
                ewg1 = true;
                break;
            }
        }
        for (int j = 0; j < a2->num_neighbors; j++) {
            int nb = a2->neighbors[j];
            if (nb == b->atom1) continue;
            if (bond_get_order(&mol->bonds[a2->neighbor_bonds[j]]) == 1 &&
                is_ewg_center(mol, &mol->atoms[nb])) {
                ewg2 = true;
                break;
            }
        }
        if (ewg1 || ewg2) count++;
    }

    /* Quinone membership is also used by the structural alert filter. */
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (ring->aromatic || ring->size != 6) continue;
        int c_count = 0, carbonyl_pos[6], n_carb = 0, endocyclic_double = 0;
        for (int j = 0; j < 6; j++) {
            const atom_t* a = &mol->atoms[ring->atoms[j]];
            if (a->element == ELEM_C) c_count++;
            if (a->element == ELEM_C && has_double_bond_to(mol, a, ELEM_O)) {
                carbonyl_pos[n_carb++] = j;
            }
            if (mol->bonds[ring->bonds[j]].type == BOND_DOUBLE) endocyclic_double++;
        }
        if (c_count == 6 && n_carb == 2 && endocyclic_double == 2) {
            int gap = abs(carbonyl_pos[1] - carbonyl_pos[0]);
            if (gap == 1 || gap == 5 || gap == 3) {
                has_quinone = true;
            }
        }
    }
    if (has_quinone_out) *has_quinone_out = has_quinone;
    return count;
}

/* Count primary CYP450 Phase-I oxidative metabolism soft spots:
 * - Benzylic CH/CH2/CH3 (sp3 C with >=1 H attached to an aromatic ring)
 * - Allylic CH/CH2/CH3 (sp3 C with >=1 H attached to a non-aromatic C=C)
 * - N-methyl, O-methyl, S-methyl (dealkylation sites)
 * - Aliphatic tertiary CH (methine, 3 heavy neighbors + 1 H, not already counted)
 * - Aliphatic thioether S (S-oxidation soft spot) */
static int count_metabolic_soft_spots(const molecule_t* mol) {
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_S) {
            if (acyl_neighbors(mol, a) == 0) count++;
            continue;
        }
        if (a->element != ELEM_C || a->aromatic || a->charge) continue;
        int h = attached_h(mol, a);
        if (h <= 0) continue;
        int deg = heavy_degree(mol, a);
        if (deg + h != 4) continue; /* sp3 carbon only */

        bool benzylic = false, allylic = false, hetero_methyl = false;
        for (int j = 0; j < a->num_neighbors; j++) {
            const atom_t* nb = &mol->atoms[a->neighbors[j]];
            if (nb->element == ELEM_H) continue;
            if (nb->aromatic) {
                benzylic = true;
            } else if (nb->element == ELEM_C && !nb->aromatic &&
                       has_double_bond_to(mol, nb, ELEM_C)) {
                allylic = true;
            } else if (h == 3 && deg == 1 &&
                       (nb->element == ELEM_N || nb->element == ELEM_O || nb->element == ELEM_S)) {
                hetero_methyl = true;
            }
        }
        bool tertiary_ch = (deg == 3 && h == 1);
        if (benzylic || allylic || hetero_methyl || tertiary_ch) count++;
    }
    return count;
}

/* Evaluate 24 distinct medicinal chemistry structural alert classes
 * (Brenk/Glaxo/Dundee/PAINS inspired). Each triggered class adds 1. */
static int count_medchem_alerts(const molecule_t* mol, int michael_count, bool has_quinone) {
    enum {
        ALERT_STRAINED_HETERO3 = 0,
        ALERT_ACYL_SULFONYL_HALIDE,
        ALERT_ALKYL_HALIDE,
        ALERT_ALDEHYDE,
        ALERT_MICHAEL,
        ALERT_ANHYDRIDE,
        ALERT_PEROXIDE_DISULFIDE,
        ALERT_HYDRAZINE_HYDRAZONE_AZO,
        ALERT_AZIDE_DIAZO,
        ALERT_NITRO_NITROSO,
        ALERT_ISOCYANATE_THIO,
        ALERT_THIOCARBONYL_THIOL,
        ALERT_HYDROXAMIC_OXIME,
        ALERT_CATECHOL_HYDROQUINONE,
        ALERT_ANILINE,
        ALERT_PAH_3PLUS,
        ALERT_SULFONATE_ESTER,
        ALERT_PHENOLIC_ESTER,
        ALERT_ALKYNE_ALLENE,
        ALERT_ALPHA_HALOCARBONYL,
        ALERT_TOXIC_METAL,
        ALERT_RHODANINE_LIKE,
        ALERT_ACYCLIC_ENOL,
        ALERT_12_DICARBONYL,
        ALERT_CLASS_COUNT
    };
    bool hit[ALERT_CLASS_COUNT] = {false};

    if (michael_count > 0 || has_quinone) hit[ALERT_MICHAEL] = true;

    /* Ring-level alerts: 3-membered heterocycles, catechols/hydroquinones,
     * rhodanine-like 5-rings, and PAH (>=3 fused aromatic rings). */
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (ring->size == 3) {
            for (int j = 0; j < 3; j++) {
                element_t e = mol->atoms[ring->atoms[j]].element;
                if (e == ELEM_O || e == ELEM_N || e == ELEM_S) {
                    hit[ALERT_STRAINED_HETERO3] = true;
                    break;
                }
            }
        }
        if (ring->aromatic) {
            /* A connected set of >=3 fused aromatic rings has at least
             * one ring with two different aromatic fusion neighbors. */
            int first = -1;
            for (int j = 0; j < ring->size; j++) {
                const bond_t* edge = &mol->bonds[ring->bonds[j]];
                for (int k = 0; k < edge->num_rings; k++) {
                    int other = edge->ring_ids[k];
                    if (other == r || !mol->rings[other].aromatic) continue;
                    if (first >= 0 && first != other) hit[ALERT_PAH_3PLUS] = true;
                    first = other;
                }
            }
        }
        /* Catechol / hydroquinone: 6-membered aromatic C6 ring with two -OH at 1,2 or 1,4 */
        if (ring->aromatic && ring->size == 6) {
            int oh_pos[6], n_oh = 0, carbons = 0;
            for (int j = 0; j < 6; j++) {
                const atom_t* a = &mol->atoms[ring->atoms[j]];
                if (a->element != ELEM_C) continue;
                carbons++;
                for (int k = 0; k < a->num_neighbors; k++) {
                    const atom_t* x = &mol->atoms[a->neighbors[k]];
                    if (hydroxyl_site(mol, x)) {
                        oh_pos[n_oh++] = j;
                        break;
                    }
                }
            }
            if (carbons == 6 && n_oh >= 2) {
                for (int u = 0; u < n_oh; u++) {
                    for (int v = u + 1; v < n_oh; v++) {
                        int gap = abs(oh_pos[v] - oh_pos[u]);
                        if (gap == 1 || gap == 5 || gap == 3) {
                            hit[ALERT_CATECHOL_HYDROQUINONE] = true;
                        }
                    }
                }
            }
        }
        /* Rhodanine / thiohydantoin PAINS core: 5-ring with exocyclic =S and =O */
        if (!ring->aromatic && ring->size == 5) {
            bool has_cs = false, has_co = false, has_ring_s = false, has_ring_n = false;
            for (int j = 0; j < 5; j++) {
                const atom_t* a = &mol->atoms[ring->atoms[j]];
                if (a->element == ELEM_S) has_ring_s = true;
                if (a->element == ELEM_N) has_ring_n = true;
                if (a->element == ELEM_C) {
                    if (has_double_bond_to(mol, a, ELEM_S)) has_cs = true;
                    if (has_double_bond_to(mol, a, ELEM_O)) has_co = true;
                }
            }
            if (has_cs && has_co && (has_ring_s || has_ring_n)) {
                hit[ALERT_RHODANINE_LIKE] = true;
            }
        }
    }

    /* Atom-level alerts */
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        if (e == ELEM_H) continue;

        if (is_toxic_metal(e)) hit[ALERT_TOXIC_METAL] = true;

        if (e == ELEM_O) {
            if (acyl_neighbors(mol, a) == 2) hit[ALERT_ANHYDRIDE] = true;
            /* Phenolic ester: Ar-O-C(=O)-R */
            if (acyl_neighbors(mol, a) == 1) {
                for (int j = 0; j < a->num_neighbors; j++) {
                    if (mol->atoms[a->neighbors[j]].aromatic) {
                        hit[ALERT_PHENOLIC_ESTER] = true;
                        break;
                    }
                }
            }
            continue;
        }

        if (e == ELEM_S) {
            if (!a->aromatic && !a->charge && heavy_degree(mol, a) == 1 && attached_h(mol, a) == 1) {
                hit[ALERT_THIOCARBONYL_THIOL] = true;
            }
            int oxo = oxo_groups(mol, a).count;
            int hal = 0, alkoxy = 0, carb = 0;
            for (int j = 0; j < a->num_neighbors; j++) {
                const atom_t* x = &mol->atoms[a->neighbors[j]];
                const bond_t* b = &mol->bonds[a->neighbor_bonds[j]];
                if (is_any_halogen(x->element) && bond_get_order(b) == 1) hal++;
                else if (x->element == ELEM_C && bond_get_order(b) == 1) carb++;
                else if (x->element == ELEM_O && !x->charge && !x->aromatic &&
                         heavy_degree(mol, x) == 2 && bond_get_order(b) == 1) alkoxy++;
            }
            if (oxo >= 1 && hal >= 1) hit[ALERT_ACYL_SULFONYL_HALIDE] = true;
            if (oxo >= 2 && carb >= 1 && alkoxy >= 1) hit[ALERT_SULFONATE_ESTER] = true;
            continue;
        }

        if (e == ELEM_N) {
            if (nitro_nitrogen(mol, a)) hit[ALERT_NITRO_NITROSO] = true;
            atom_bonds_t nb = atom_bonds(mol, a);
            /* Nitroso: N=O (neutral, degree 2) */
            if (!a->aromatic && !a->charge && has_double_bond_to(mol, a, ELEM_O)) {
                hit[ALERT_NITRO_NITROSO] = true;
            }
            /* Unsubstituted primary aniline: Ar-NH2 */
            if (!a->aromatic && !a->charge && nb.h == 2 && nb.single == 1 && !nb.doub && !nb.triple) {
                for (int j = 0; j < a->num_neighbors; j++) {
                    if (mol->atoms[a->neighbors[j]].aromatic) {
                        hit[ALERT_ANILINE] = true;
                        break;
                    }
                }
            }
            /* Hydroxamic acid / oxime: N-OH bonded to C=O or C=N */
            bool has_oh = false, has_c_double = false, has_acyl = false;
            int dn = 0, d_neg = 0, n_minus = 0, c_minus = 0, triple_n = 0, dc = 0;
            for (int j = 0; j < a->num_neighbors; j++) {
                const atom_t* x = &mol->atoms[a->neighbors[j]];
                double ord = bond_get_order(&mol->bonds[a->neighbor_bonds[j]]);
                if (ord == 1) {
                    if (hydroxyl_site(mol, x)) has_oh = true;
                    if (x->element == ELEM_C && has_double_bond_to(mol, x, ELEM_O)) has_acyl = true;
                    if (x->element == ELEM_N && x->charge == -1) n_minus++;
                    if (x->element == ELEM_C && x->charge == -1) c_minus++;
                } else if (ord == 2) {
                    if (x->element == ELEM_C) { has_c_double = true; dc++; }
                    if (x->element == ELEM_N) { dn++; if (x->charge == -1) d_neg++; }
                } else if (ord == 3 && x->element == ELEM_N) {
                    triple_n++;
                }
            }
            if (has_oh && (has_c_double || has_acyl)) hit[ALERT_HYDROXAMIC_OXIME] = true;
            if (!a->aromatic && a->charge == 1) {
                if ((dn == 2 && d_neg) || (n_minus && triple_n) ||
                    (dc && d_neg) || (c_minus && triple_n)) {
                    hit[ALERT_AZIDE_DIAZO] = true;
                }
            }
            continue;
        }

        if (e == ELEM_C && !a->aromatic) {
            atom_bonds_t cb = atom_bonds(mol, a);
            bool has_co = has_double_bond_to(mol, a, ELEM_O);
            bool has_cs = has_double_bond_to(mol, a, ELEM_S);
            bool has_cn = has_double_bond_to(mol, a, ELEM_N);
            if (has_cs) hit[ALERT_THIOCARBONYL_THIOL] = true;
            if ((has_co || has_cs) && has_cn) hit[ALERT_ISOCYANATE_THIO] = true;
            if (cb.doub == 2 && !has_co && !has_cs && !has_cn) hit[ALERT_ALKYNE_ALLENE] = true;

            int hal_all = 0, hal_heavy = 0, carb = 0, oh_cnt = 0;
            bool adj_co = false;
            for (int j = 0; j < a->num_neighbors; j++) {
                const atom_t* x = &mol->atoms[a->neighbors[j]];
                double ord = bond_get_order(&mol->bonds[a->neighbor_bonds[j]]);
                if (ord == 1) {
                    if (is_any_halogen(x->element)) hal_all++;
                    if (is_halogen_heavy(x->element)) hal_heavy++;
                    if (x->element == ELEM_C) {
                        carb++;
                        if (has_double_bond_to(mol, x, ELEM_O)) adj_co = true;
                    }
                    if (hydroxyl_site(mol, x)) oh_cnt++;
                }
            }
            if (has_co && hal_all > 0) hit[ALERT_ACYL_SULFONYL_HALIDE] = true;
            if (has_co && (cb.h == 2 || (cb.h == 1 && carb >= 1))) hit[ALERT_ALDEHYDE] = true;
            if (cb.single + cb.h == 4 && hal_heavy > 0 && cb.h >= 1) hit[ALERT_ALKYL_HALIDE] = true;
            if (cb.single + cb.h == 4 && hal_heavy > 0 && adj_co) hit[ALERT_ALPHA_HALOCARBONYL] = true;
            if (!a->ring_count && oh_cnt > 0 && has_double_bond_to(mol, a, ELEM_C)) hit[ALERT_ACYCLIC_ENOL] = true;
        }
    }

    /* Bond-level alerts: O-O, S-S, N-N, N=N, C#C, C(=O)-C(=O) */
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        const atom_t* a1 = &mol->atoms[b->atom1];
        const atom_t* a2 = &mol->atoms[b->atom2];
        if (a1->aromatic || a2->aromatic) continue;
        double ord = bond_get_order(b);
        if (ord == 1) {
            if (a1->element == ELEM_O && a2->element == ELEM_O) hit[ALERT_PEROXIDE_DISULFIDE] = true;
            if (a1->element == ELEM_S && a2->element == ELEM_S) hit[ALERT_PEROXIDE_DISULFIDE] = true;
            if (a1->element == ELEM_N && a2->element == ELEM_N) hit[ALERT_HYDRAZINE_HYDRAZONE_AZO] = true;
            if (a1->element == ELEM_C && a2->element == ELEM_C &&
                has_double_bond_to(mol, a1, ELEM_O) && has_double_bond_to(mol, a2, ELEM_O)) {
                hit[ALERT_12_DICARBONYL] = true;
            }
        } else if (ord == 2) {
            if (a1->element == ELEM_N && a2->element == ELEM_N && !a1->charge && !a2->charge) {
                hit[ALERT_HYDRAZINE_HYDRAZONE_AZO] = true;
            }
        } else if (ord == 3) {
            if (a1->element == ELEM_C && a2->element == ELEM_C) {
                hit[ALERT_ALKYNE_ALLENE] = true;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < ALERT_CLASS_COUNT; i++) total += hit[i];
    return total;
}

/* Estimate highest basic pKa across basic nitrogen sites for Wager CNS MPO
 * and Didziapetris P-gp Rule of 4, using the local acid/base site chemistry. */
static cchem_status_t ionization_estimates(const molecule_t* mol, bool* strong_base,
                                             bool* strong_acid, double* pka) {
    static const char* const names[7] = {
        "SuperAcidicCount", "StronglyAcidicCount", "ModeratelyAcidicCount",
        "SuperBasicCount", "StronglyBasicCount", "ModeratelyBasicCount", "WeaklyBasicCount"
    };
    static _Thread_local const descriptor_def_t* defs[7];
    static _Thread_local bool resolved = false;
    if (!resolved || !defs[0] || !defs[0]->registered) {
        resolved = false;
        for (int i = 0; i < 7; i++) {
            defs[i] = descriptor_get(names[i]);
            if (!defs[i]) return CCHEM_ERROR_INVALID_INPUT;
        }
        resolved = true;
    }
    descriptor_value_t ab[7];
    cchem_status_t status = CCHEM_OK;
    if (descriptor_cache_generation() != 0) {
        /* Reuse active outer batch token so acidbase.c cache is hit and not evicted. */
        for (int i = 0; i < 7; i++) {
            status = defs[i]->compute(mol, &ab[i]);
            if (status != CCHEM_OK) return status;
        }
    } else {
        status = descriptors_compute_resolved(mol, defs, 7, ab);
        if (status != CCHEM_OK) return status;
    }
    *strong_acid = ab[0].i || ab[1].i || ab[2].i;
    *strong_base = ab[3].i || ab[4].i;
    *pka = ab[3].i ? 14.0 : ab[4].i ? 9.5 : ab[5].i ? 7.0 : ab[6].i ? 4.0 : 0.0;
    return CCHEM_OK;
}

/* ============================================================================
 * Core Analytical Computation (fast, no ML runtime)
 * ============================================================================ */

typedef struct {
    descriptor_value_t values[NUM_MEDCHEM_DESCRIPTORS];
    double mw, logp, tpsa, basic_pka;
    int hbd;
    bool logd_done;
} medchem_cache_t;

static cchem_status_t compute_medchem_core(const molecule_t* mol, medchem_cache_t* cache) {
    memset(cache, 0, sizeof(*cache));
    descriptor_value_t* v = cache->values;

    int heavy = 0, total_atoms = 0, carbons = 0, hetero = 0, no_count = 0;
    int arom_atoms = 0, hbd = 0, hba_lipinski = 0;
    int sp3_c = 0, cyc_sp3_c = 0, acyc_sp3_c = 0;
    unsigned char ionization[MAX_ATOMS] = {0};
    bool has_positive = false, has_negative = false, zwitterion = false;
    int64_t zagreb_m1 = 0;
    double tpsa = 0.0;

    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        total_atoms += 1 + a->implicit_h_count;
        if (e == ELEM_H) continue;

        heavy++;
        int deg = heavy_degree(mol, a);
        zagreb_m1 += (int64_t)deg * deg;
        if (e == ELEM_C) {
            carbons++;
            if (!a->aromatic && a->num_neighbors + a->implicit_h_count == 4) {
                sp3_c++;
                if (a->ring_count > 0) cyc_sp3_c++;
                else acyc_sp3_c++;
            }
        } else {
            hetero++;
            if (e == ELEM_N || e == ELEM_O) {
                no_count++;
                tpsa += ertl_tpsa(mol, a);
            }
        }
        if (a->aromatic) arom_atoms++;
        if (hbond_donor(mol, a)) hbd++;
        if (hbond_acceptor(mol, a)) hba_lipinski++;
        int sign = pharmacophore_polarity(mol, a);
        if (sign) {
            int fragment = mol->num_fragments > 1 ? mol->fragment_ids[i] : 0;
            if (fragment < 0 || fragment >= MAX_ATOMS) return CCHEM_ERROR_INVALID_INPUT;
            ionization[fragment] |= sign > 0 ? 1 : 2;
            zwitterion |= ionization[fragment] == 3;
            has_positive |= sign > 0;
            has_negative |= sign < 0;
        }
    }

    if (!heavy) return CCHEM_OK;

    int rotors = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        if (strict_rotor(mol, &mol->bonds[i])) rotors++;
    }

    int rings = mol->num_rings, arom_rings = 0, aliph_rings = 0;
    for (int i = 0; i < rings; i++) {
        if (mol->rings[i].aromatic) arom_rings++;
        else aliph_rings++;
    }

    wc_contribution_t wc = wc_total(mol);
    double mw = round(molecule_calc_weight(mol) * 1e9) / 1e9;
    double logp = round(wc.logp * 1e6) / 1e6;
    double mr = round(wc.mr * 1e6) / 1e6;
    tpsa = round(tpsa * 100.0) / 100.0;

    bool has_quinone = false;
    int michael = count_michael_acceptors(mol, &has_quinone);
    int alerts = count_medchem_alerts(mol, michael, has_quinone);
    int soft_spots = count_metabolic_soft_spots(mol);

    /* QED (Bickerton 2012) */
    qed_counts_t qed = qed_counts(mol);
    double props[8] = {
        mw, logp, (double)qed.acceptors, (double)hbd, tpsa,
        (double)rotors, (double)qed.aromatic, (double)qed.alerts
    };
    double d[8];
    for (int i = 0; i < 8; i++) d[i] = eval_ads(props[i], &QED_PARAMS[i]);
    static const double W_MEAN[8] = {0.66, 0.46, 0.05, 0.61, 0.06, 0.65, 0.48, 0.95};
    static const double W_NONE[8] = {1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00};
    static const double W_MAX[8]  = {0.50, 0.25, 0.00, 0.50, 0.00, 0.50, 0.25, 1.00};
    v[MC_QED].d = qed_score(d, W_MEAN);
    v[MC_QED_Unweighted].d = qed_score(d, W_NONE);
    v[MC_QED_Max].d = qed_score(d, W_MAX);

    /* Oral bioavailability, fragment & ADME rules */
    v[MC_VeberViolations].i = (rotors > 10) + (tpsa > 140.0);
    v[MC_EganPass].i = (tpsa <= 131.6 && logp <= 5.88) ? 1 : 0;
    v[MC_GhoseViolations].i = (mw < 160.0 || mw > 480.0) +
                              (logp < -0.4 || logp > 5.6) +
                              (mr < 40.0 || mr > 130.0) +
                              (total_atoms < 20 || total_atoms > 70);
    v[MC_MueggeViolations].i = (mw < 200.0 || mw > 600.0) +
                               (logp < -2.0 || logp > 5.0) +
                               (tpsa > 150.0) +
                               (rings > 7) +
                               (carbons <= 4) +
                               (hetero <= 1) +
                               (rotors > 15) +
                               (hbd > 5) +
                               (hba_lipinski > 10);
    int ro3 = (mw > 300.0) + (logp > 3.0) + (hbd > 3) + (hba_lipinski > 3);
    v[MC_Ro3Violations].i = ro3;
    v[MC_Ro3ExtViolations].i = ro3 + (rotors > 3) + (tpsa > 60.0);
    v[MC_Pfizer375Warning].i = (logp > 3.0 && tpsa < 75.0) ? 1 : 0;
    v[MC_GSK4400Pass].i = (mw <= 400.0 && logp <= 4.0) ? 1 : 0;
    v[MC_BeyondRo5].i = (mw > 500.0 && mw <= 1000.0 && tpsa <= 250.0 &&
                         hbd <= 6 && hba_lipinski <= 15 && rotors <= 20 && logp >= -2.0 && logp <= 10.0) ? 1 : 0;

    /* CNS & efflux */
    v[MC_BBB_LogBB_Clark].d = 0.152 * logp - 0.0148 * tpsa + 0.139;

    bool strong_base, strong_acid;
    cchem_status_t status = ionization_estimates(mol, &strong_base, &strong_acid, &cache->basic_pka);
    if (status != CCHEM_OK) return status;
    if (no_count >= 8 && mw > 400.0 && !strong_acid) {
        v[MC_PgpEffluxRuleOf4].i = 1;
    } else if (no_count <= 4 && mw < 400.0 && !strong_base) {
        v[MC_PgpEffluxRuleOf4].i = -1;
    } else {
        v[MC_PgpEffluxRuleOf4].i = 0;
    }

    /* Developability, solubility & MCE-18 */
    v[MC_PFI].d = logp + (double)arom_rings;
    double arom_prop = (double)arom_atoms / (double)heavy;
    v[MC_ESOL_LogS].d = 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rotors - 0.74 * arom_prop;

    const stereo_counts_t* st = stereocenters(mol);
    if (!st) return CCHEM_ERROR_MEMORY;
    ring_junctions_t rj = ring_junctions(mol);
    double ar_flag = arom_rings > 0 ? 1.0 : 0.0;
    double nar_flag = aliph_rings > 0 ? 1.0 : 0.0;
    double chiral_flag = (st->tetrahedral > 0) ? 1.0 : 0.0;
    double spiro_flag = rj.spiro > 0 ? 1.0 : 0.0;
    double fsp3 = carbons > 0 ? (double)sp3_c / carbons : 0.0;
    double cyc = carbons > 0 ? (double)cyc_sp3_c / carbons : 0.0;
    double acyc = carbons > 0 ? (double)acyc_sp3_c / carbons : 0.0;
    double q1 = 3.0 - 2.0 * heavy + 0.5 * (double)zagreb_m1;
    if (q1 < 0.0) q1 = 0.0;
    v[MC_MCE18].d = (ar_flag + nar_flag + chiral_flag + spiro_flag +
                     (fsp3 + cyc - acyc) / (1.0 + fsp3)) * q1;

    /* Ionization & safety liabilities */
    v[MC_ZwitterionFlag].i = zwitterion;
    v[MC_CationicAmphiphileRisk].i = has_positive && logp > 3.0 && !has_negative;
    v[MC_MedChemAlertCount].i = alerts;
    v[MC_MichaelAcceptorCount].i = michael;
    v[MC_MetabolicSoftSpotCount].i = soft_spots;

    cache->mw = mw;
    cache->logp = logp;
    cache->tpsa = tpsa;
    cache->hbd = hbd;
    return CCHEM_OK;
}

/* Lazy LogD-dependent metrics (Wager 6-parameter CNS MPO & Golden Triangle).
 * Uses ccLogD74 when within its applicability domain and falls back to WCLogP. */
static cchem_status_t finish_logd_metrics(const molecule_t* mol, medchem_cache_t* cache) {
    descriptor_value_t* v = cache->values;
    if (mol->num_atoms <= 0) {
        v[MC_CNS_MPO_Wager].d = 0.0;
        v[MC_GoldenTrianglePass].i = 0;
        cache->logd_done = true;
        return CCHEM_OK;
    }

    descriptor_value_t result;
    cchem_status_t status = qsar_logd74(mol, &result);
    if (status != CCHEM_OK) return status;
    double logd = isfinite(result.d) ? round(result.d * 1e6) / 1e6 : cache->logp;

    /* Linear sides from (-2, 200) and (5, 200) to (1.5, 500).
     * A bounding box would also admit both high-MW corners. */
    v[MC_GoldenTrianglePass].i = cache->mw >= 200.0 &&
        300.0 * fabs(logd - 1.5) <= 3.5 * (500.0 - cache->mw) + 1e-10;

    /* Wager et al., ACS Chem. Neurosci. 1 (2010), 435-449 (Table 1). */
    double t_logp = ramp_down(cache->logp, 3.0, 5.0);
    double t_logd = ramp_down(logd, 2.0, 4.0);
    double t_mw = ramp_down(cache->mw, 360.0, 500.0);
    double t_tpsa;
    if (cache->tpsa >= 40.0 && cache->tpsa <= 90.0) {
        t_tpsa = 1.0;
    } else if (cache->tpsa > 20.0 && cache->tpsa < 40.0) {
        t_tpsa = (cache->tpsa - 20.0) / 20.0;
    } else if (cache->tpsa > 90.0 && cache->tpsa < 120.0) {
        t_tpsa = (120.0 - cache->tpsa) / 30.0;
    } else {
        t_tpsa = 0.0;
    }
    double t_hbd = ramp_down((double)cache->hbd, 0.5, 3.5);
    double t_pka = ramp_down(cache->basic_pka, 8.0, 10.0);

    v[MC_CNS_MPO_Wager].d = t_logp + t_logd + t_mw + t_tpsa + t_hbd + t_pka;
    cache->logd_done = true;
    return CCHEM_OK;
}

static cchem_status_t medchem_value(const molecule_t* mol, int index,
                                    descriptor_value_t* value) {
    static _Thread_local medchem_cache_t cache;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;

    if (!mol || !value || index < 0 || index >= NUM_MEDCHEM_DESCRIPTORS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
    uint64_t token = descriptor_cache_generation();
    if (!token || generation != token || owner != mol) {
        generation = 0;
        cchem_status_t status = compute_medchem_core(mol, &cache);
        if (status != CCHEM_OK) return status;
        owner = mol;
        generation = token;
    }
    if ((index == MC_CNS_MPO_Wager || index == MC_GoldenTrianglePass) && !cache.logd_done) {
        cchem_status_t status = finish_logd_metrics(mol, &cache);
        if (status != CCHEM_OK) return status;
    }
    *value = cache.values[index];
    return CCHEM_OK;
}

#define ACCESSOR(col, type, text) \
static cchem_status_t desc_mc_##col(const molecule_t* mol, descriptor_value_t* value) { \
    return medchem_value(mol, MC_##col, value); \
}
MEDCHEM_COLUMNS(ACCESSOR)
#undef ACCESSOR

void descriptors_register_medchem(void) {
#define DEF(col, type, text) \
    { .name = #col, .description = text, .category = DESC_CATEGORY_CUSTOM, \
      .value_type = DESC_VALUE_##type, .compute = desc_mc_##col },
    static const descriptor_def_t defs[] = { MEDCHEM_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_MEDCHEM_DESCRIPTORS,
                   "MedChem descriptor count mismatch");
    for (int i = 0; i < NUM_MEDCHEM_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
