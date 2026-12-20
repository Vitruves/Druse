/* Functional-group classes for the cchem descriptor profile. The two
 * weighted means summarize nominal bins, not molecular pKa predictions.
 * Count an acid at the group bearing its labile H. Classify a neutral
 * basic site at nitrogen, and anionic bases in a separate bin. */
#include "chemistry.h"
#include "cache.h"

typedef enum { NONE, STRONG, MODERATE, WEAK } base_class_t;

static int neighbors(const molecule_t* mol, const atom_t* a, element_t e, int order) {
    int count = 0;
    for (int k = 0; k < a->num_neighbors; k++) {
        const atom_t* b = &mol->atoms[a->neighbors[k]];
        if (b->element == e && (!order || bond_get_order(&mol->bonds[a->neighbor_bonds[k]]) == order))
            count++;
    }
    return count;
}

static bool contains(const ring_t* r, int atom) {
    for (int k = 0; k < r->size; k++)
        if (r->atoms[k] == atom) return true;
    return false;
}

/* Largest number of nitrogens in any aromatic ring containing this atom. */
static int ring_nitrogens(const molecule_t* mol, const atom_t* a, int size, bool* in_size) {
    int maximum = 0;
    *in_size = false;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* r = &mol->rings[i];
        if (!r->aromatic || !contains(r, a->index)) continue;
        *in_size |= r->size == size;
        int n = 0;
        for (int k = 0; k < r->size; k++) n += mol->atoms[r->atoms[k]].element == ELEM_N;
        if (n > maximum) maximum = n;
    }
    return maximum;
}

static bool electron_withdrawing(const molecule_t* mol, const atom_t* a) {
    if (a->element == ELEM_C)
        return has_double_bond_to(mol, a, ELEM_O) || neighbors(mol, a, ELEM_N, 3);
    if (a->element == ELEM_S) return is_sulfonyl_sulfur(mol, a->index);
    return nitro_nitrogen(mol, a);
}

/* Phenol bins use a coarse substituent score. Carbonyl and F contribute
 * one point. Nitro, nitrile, sulfonyl and trifluoromethyl contribute two. */
static int phenol_score(const molecule_t* mol, const atom_t* carbon) {
    int score = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* r = &mol->rings[i];
        if (!r->aromatic || !contains(r, carbon->index)) continue;
        for (int k = 0; k < r->size; k++) {
            const atom_t* a = &mol->atoms[r->atoms[k]];
            for (int j = 0; j < a->num_neighbors; j++) {
                const atom_t* b = &mol->atoms[a->neighbors[j]];
                if (contains(r, b->index)) continue;
                if (b->element == ELEM_F || (b->element == ELEM_C && has_double_bond_to(mol, b, ELEM_O)))
                    score++;
                else if (electron_withdrawing(mol, b) ||
                         (b->element == ELEM_C && neighbors(mol, b, ELEM_F, 0) >= 3))
                    score += 2;
            }
        }
    }
    return score;
}

static void carbon_acids(const molecule_t* mol, const atom_t* a, descriptor_value_t* out) {
    if (a->aromatic) return;
    if (has_double_bond_to(mol, a, ELEM_O) && hydroxyl_neighbors(mol, a)) {
        bool activated = false, protonated_ester = false;
        for (int k = 0; k < a->num_neighbors; k++) {
            const atom_t* b = &mol->atoms[a->neighbors[k]];
            /* A neutral carbonate half-ester retains an acidic OH.
             * A bridging oxonium can instead draw a protonated ester. */
            if (b->element == ELEM_O && b->charge > 0 && heavy_degree(mol, b) == 2)
                protonated_ester = true;
            if (b->element != ELEM_C) continue;
            int halogens = neighbors(mol, b, ELEM_F, 0) + neighbors(mol, b, ELEM_Cl, 0)
                         + neighbors(mol, b, ELEM_Br, 0) + neighbors(mol, b, ELEM_I, 0);
            activated |= halogens >= 2 || has_double_bond_to(mol, b, ELEM_O);
        }
        if (!protonated_ester) out[activated ? 1 : 2].i++;
    }
    if (attached_h(mol, a)) {
        int withdrawing = 0;
        for (int k = 0; k < a->num_neighbors; k++)
            withdrawing += electron_withdrawing(mol, &mol->atoms[a->neighbors[k]]);
        if (withdrawing >= 2) out[3].i++;
    }
}

static void nitrogen_acids(const molecule_t* mol, const atom_t* a, descriptor_value_t* out) {
    bool nh = attached_h(mol, a) > 0;
    if (a->aromatic) {
        if (!nh) return;
        bool five;
        int n = ring_nitrogens(mol, a, 5, &five);
        if (n < 4) out[3].i++;
        else if (five) out[2].i++;
        return;
    }
    int carbonyls = 0;
    bool sulfonamide = false;
    for (int k = 0; k < a->num_neighbors; k++) {
        const atom_t* b = &mol->atoms[a->neighbors[k]];
        if (b->element == ELEM_C && has_double_bond_to(mol, b, ELEM_O)) carbonyls++;
        if (is_sulfonyl_sulfur(mol, a->neighbors[k]) &&
            bond_get_order(&mol->bonds[a->neighbor_bonds[k]]) == 1) sulfonamide = true;
    }
    /* Count the N-H site. Two sulfonyl groups can share one nitrogen,
     * and a sulfamide has two nitrogens on one sulfur. */
    if (nh && carbonyls >= 2) out[a->ring_count ? 2 : 3].i++;
    else if (nh && !a->charge && sulfonamide) out[3].i++;
    /* The proton of a hydroxamic acid or oxime is on O. Requiring
     * an N-H here would drop ketoximes and N-substituted hydroxamates. */
    if (hydroxyl_neighbors(mol, a) && (carbonyls || has_double_bond_to(mol, a, ELEM_C))) out[3].i++;
}

static void acidic_groups(const molecule_t* mol, const atom_t* a, descriptor_value_t* out) {
    switch (a->element) {
        case ELEM_C: carbon_acids(mol, a, out); break;
        case ELEM_N: nitrogen_acids(mol, a, out); break;
        case ELEM_P:
            if (oxo_groups(mol, a).count) out[1].i += hydroxyl_neighbors(mol, a);
            break;
        case ELEM_B:
            if (hydroxyl_neighbors(mol, a) >= 2) out[3].i++;
            break;
        case ELEM_O:
            if (!hydroxyl_site(mol, a)) break;
            for (int k = 0; k < a->num_neighbors; k++) {
                const atom_t* b = &mol->atoms[a->neighbors[k]];
                if (b->element != ELEM_C || !b->aromatic) continue;
                int score = phenol_score(mol, b);
                out[score >= 6 ? 1 : score >= 2 ? 2 : 3].i++;
            }
            break;
        case ELEM_S: {
            int oxo = oxo_groups(mol, a).count;
            if (oxo && hydroxyl_neighbors(mol, a)) out[oxo >= 2 ? 0 : 1].i++;
            if (thiol_site(mol, a)) out[3].i++;
            break;
        }
        default: break;
    }
}

static bool only_alkyl_or_h(const molecule_t* mol, const atom_t* a) {
    for (int j = 0; j < a->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[a->neighbors[j]];
        if (x->element == ELEM_H) continue;
        if (x->element != ELEM_C || x->aromatic || atom_get_degree(x) != 4 ||
            bond_get_order(&mol->bonds[a->neighbor_bonds[j]]) != 1) return false;
    }
    return true;
}

/* Restrict the anionic bin to carbanions, alkoxides and NH2-/alkyl
 * amide bases. Local charge separation in CO, isocyanides, diazo and
 * azide groups does not supply an independent strongly basic site. */
static bool superbase(const molecule_t* mol, const atom_t* a) {
    if (a->charge != -1) return false;
    for (int j = 0; j < a->num_neighbors; j++)
        if (mol->atoms[a->neighbors[j]].charge > 0) return false;
    if (a->element == ELEM_C) return !neighbors(mol, a, ELEM_N, 3);
    if (a->element == ELEM_N) return atom_get_degree(a) == 2 && only_alkyl_or_h(mol, a);
    if (a->element == ELEM_O)
        return atom_get_degree(a) == 1 && heavy_degree(mol, a) == 1 && only_alkyl_or_h(mol, a);
    return false;
}

/* A trigonal carbon excludes cumulenes such as N=C=N and N=C=O.
 * In N=C-N and N=C(-N)-N the imino N locates the one basic group.
 * The amino nitrogens share its conjugated system. */
static const atom_t* imino_carbon(const molecule_t* mol, const atom_t* n) {
    if (atom_get_degree(n) != 2 + n->charge) return NULL;
    for (int j = 0; j < n->num_neighbors; j++) {
        const atom_t* c = &mol->atoms[n->neighbors[j]];
        if (c->element == ELEM_C && atom_get_degree(c) == 3 &&
            mol->bonds[n->neighbor_bonds[j]].type == BOND_DOUBLE) return c;
    }
    return NULL;
}

bool alkyl_or_amidine_nitrogen(const molecule_t* mol, const atom_t* a) {
    if (a->element != ELEM_N || a->aromatic || (a->charge != 0 && a->charge != 1))
        return false;
    if (a->charge && pharmacophore_polarity(mol, a) <= 0) return false;
    const atom_t* c = imino_carbon(mol, a);
    if (c) return neighbors(mol, c, ELEM_N, 1) && (a->charge || hbond_acceptor(mol, a));

    /* Alkyl amines and their conjugate acids. A permanent quaternary
     * center has no proton to lose. */
    if (atom_get_degree(a) != 3 + a->charge || !heavy_degree(mol, a) ||
        (a->charge && !attached_h(mol, a))) return false;
    return only_alkyl_or_h(mol, a);
}

bool cationic_nitrogen_site(const molecule_t* mol, const atom_t* a) {
    if (a->element != ELEM_N) return false;
    if (a->charge) return pharmacophore_polarity(mol, a) > 0;
    return alkyl_or_amidine_nitrogen(mol, a);
}

static base_class_t basic_nitrogen(const molecule_t* mol, const atom_t* a) {
    if (a->element != ELEM_N || a->charge) return NONE;
    if (a->aromatic) {
        if (!hbond_acceptor(mol, a)) return NONE;
        bool six;
        int n = ring_nitrogens(mol, a, 6, &six);
        if (n >= 4) return NONE;
        if (n >= 3 || (n > 1 && six)) return WEAK;
        for (int j = 0; j < a->num_neighbors; j++) {
            const atom_t* adj = &mol->atoms[a->neighbors[j]];
            if (adj->element == ELEM_N && adj->aromatic) return WEAK;
        }
        return MODERATE;
    }
    const atom_t* c = imino_carbon(mol, a);
    if (c) {
        if (!hbond_acceptor(mol, a)) return NONE;
        return neighbors(mol, c, ELEM_N, 1) ? STRONG : MODERATE;
    }
    if (!amine_degree(mol, a)) return NONE;
    for (int j = 0; j < a->num_neighbors; j++)
        if (mol->atoms[a->neighbors[j]].aromatic) return WEAK;
    /* Morpholine and related six-membered heterocycles. */
    if (a->ring_count) {
        for (int j = 0; j < mol->num_rings; j++) {
            const ring_t* r = &mol->rings[j];
            if (r->aromatic || r->size != 6) continue;
            bool here = false, hetero = false;
            for (int k = 0; k < r->size; k++) {
                element_t e = mol->atoms[r->atoms[k]].element;
                here |= r->atoms[k] == a->index;
                hetero |= e == ELEM_O || e == ELEM_S;
            }
            if (here && hetero) return MODERATE;
        }
    }
    return STRONG;
}

bool basic_nitrogen_site(const molecule_t* mol, const atom_t* atom) {
    base_class_t site = basic_nitrogen(mol, atom);
    return site == STRONG || site == MODERATE;
}

static void potential(descriptor_value_t* out, const double* midpoint) {
    int total = 0;
    double sum = 0;
    for (int i = 0; i < 4; i++) {
        total += (int)out[i].i;
        sum += out[i].i * midpoint[i];
    }
    out[4].i = total;
    out[5].d = total ? sum / total : 0;
}

static int acidbase_values(const molecule_t* mol, descriptor_value_t* out) {
    static const double acid[] = {-3, 0, 3, 9.5};
    static const double base[] = {17, 12, 7.5, 2.5};
    for (int i = 0; i < 4; i++) out[i].i = out[i+6].i = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        acidic_groups(mol, a, out);
        if (superbase(mol, a)) out[6].i++;
        base_class_t site = basic_nitrogen(mol, a);
        if (site != NONE) out[6 + site].i++;
    }
    potential(out, acid);
    potential(out + 6, base);
    return 12;
}

DEFINE_DESCRIPTOR_CACHE(acidbase_values, 12)
#define ACIDBASE_FN(name, slot) \
    static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* v) { \
        return cached_value(mol, slot, v); \
    }
ACIDBASE_FN(super_acidic_count, 0)
ACIDBASE_FN(strongly_acidic_count, 1)
ACIDBASE_FN(moderately_acidic_count, 2)
ACIDBASE_FN(weakly_acidic_count, 3)
ACIDBASE_FN(total_acidic_count, 4)
ACIDBASE_FN(mean_acidic_potential, 5)
ACIDBASE_FN(super_basic_count, 6)
ACIDBASE_FN(strongly_basic_count, 7)
ACIDBASE_FN(moderately_basic_count, 8)
ACIDBASE_FN(weakly_basic_count, 9)
ACIDBASE_FN(total_basic_count, 10)
ACIDBASE_FN(mean_basic_potential, 11)

void descriptors_register_acidbase(void) {
#define DEF(key, text, type, fn) { .name = key, .description = text, .category = DESC_CATEGORY_PROPERTIES, \
                                   .value_type = DESC_VALUE_##type, .compute = fn }
    static const descriptor_def_t defs[] = {
        DEF("SuperAcidicCount", "Super acidic groups (heuristic): sulfonic acids", INT, desc_super_acidic_count),
        DEF("StronglyAcidicCount", "Strongly acidic groups (heuristic): phosphoric, haloacetic", INT, desc_strongly_acidic_count),
        DEF("ModeratelyAcidicCount", "Moderately acidic groups (heuristic): carboxylic acids, tetrazoles", INT, desc_moderately_acidic_count),
        DEF("WeaklyAcidicCount", "Weakly acidic groups (heuristic): phenols, thiols, sulfonamides", INT, desc_weakly_acidic_count),
        DEF("TotalAcidicFunctions", "Total count of all acidic functional groups", INT, desc_total_acidic_count),
        DEF("MeanAcidicPotential", "Heuristic mean of acidic pKa class midpoints", DOUBLE, desc_mean_acidic_potential),
        DEF("SuperBasicCount", "Heuristic carbanion, alkoxide and NH2-/alkyl amide sites", INT, desc_super_basic_count),
        DEF("StronglyBasicCount", "Strongly basic groups (heuristic): aliphatic amines, guanidines", INT, desc_strongly_basic_count),
        DEF("ModeratelyBasicCount", "Moderately basic groups (heuristic): pyridines, morpholine", INT, desc_moderately_basic_count),
        DEF("WeaklyBasicCount", "Weakly basic groups (heuristic): anilines, diazines", INT, desc_weakly_basic_count),
        DEF("TotalBasicFunctions", "Total count of all basic functional groups", INT, desc_total_basic_count),
        DEF("MeanBasicPotential", "Heuristic mean of basic pKa class midpoints", DOUBLE, desc_mean_basic_potential),
    };
#undef DEF
    for (int i = 0; i < 12; i++) descriptor_register(&defs[i]);
}
