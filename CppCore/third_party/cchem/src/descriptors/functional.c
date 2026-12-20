/* Count the indicated functional center or bond once. Ring motifs
 * use perceived cycles and include substitutions and fused analogues.
 * Independent SMARTS checks live in benchmarks/qsar/structure_reference.py. */
#include <string.h>
#include "chemistry.h"
#include "cache.h"

#define GROUPS(X) \
    X(Aldehyde, "Aldehyde groups (-CHO)") \
    X(Ketone, "Ketone groups (C(=O)C)") \
    X(AcylHalide, "Acyl halide groups (C(=O)X)") \
    X(Anhydride, "Acid anhydride groups") \
    X(Imine, "Neutral imines (R2C=NH or R2C=NR, R = C/H)") \
    X(Oxime, "Oxime groups (C=N-OH)") \
    X(Hydrazine, "N-N bonds with H on both nitrogens") \
    X(Hydrazone, "Hydrazone groups (C=N-N)") \
    X(Azo, "Neutral N=N bonds") \
    X(Azide, "Azide groups including single/triple resonance form") \
    X(Diazo, "Diazo groups (C=N=N)") \
    X(Guanidine, "Guanidine groups (NC(=N)N)") \
    X(Amidine, "Amidine groups (C(=N)N)") \
    X(QuatAmmonium, "Quaternary ammonium (N+)") \
    X(NOxide, "N-oxides (excluding nitro and nitrate)") \
    X(Sulfide, "Non-acyl thioethers (C-S-C)") \
    X(Disulfide, "Disulfide bonds (S-S)") \
    X(Sulfoxide, "Sulfoxides (C-S(=O)-C or charge separated)") \
    X(Sulfonamide, "Sulfonamide groups (SO2N)") \
    X(SulfonicAcid, "Sulfonic acid groups (SO3H)") \
    X(SulfonateEster, "Sulfonate ester groups") \
    X(Epoxide, "Epoxide rings (3-ring with O)") \
    X(Peroxide, "Peroxide bonds (O-O)") \
    X(Acetal, "Acetal groups (C(OR)2)") \
    X(Hemiacetal, "Hemiacetal groups (C(OH)(OR))") \
    X(Enol, "Enolic hydroxyls (C=C-OH)") \
    X(Urea, "Urea groups (NC(=O)N)") \
    X(Thiourea, "Thiourea groups (NC(=S)N)") \
    X(Carbamate, "Carbamate groups (NC(=O)O)") \
    X(Isocyanate, "Isocyanate groups (N=C=O)") \
    X(Isothiocyanate, "Isothiocyanate groups (N=C=S)") \
    X(Phosphate, "Phosphate groups (PO4)") \
    X(Phosphonate, "Phosphonate groups (C-PO3)") \
    X(Benzene, "Benzene rings (C6 aromatic)") \
    X(Pyridine, "Pyridine rings (6-ring, 1N)") \
    X(Pyrimidine, "Pyrimidine rings (1,3-diazine)") \
    X(Pyrrole, "Pyrrole rings (5-ring, 1N)") \
    X(Furan, "Furan rings (5-ring, 1O)") \
    X(Thiophene, "Thiophene rings (5-ring, 1S)") \
    X(Imidazole, "Imidazole rings (1,3-diazole)") \
    X(Oxazole, "1,3-oxazole rings") \
    X(Thiazole, "1,3-thiazole rings") \
    X(Triazole, "Triazole rings (5-ring, 3N)") \
    X(Tetrazole, "Tetrazole rings (5-ring, 4N)") \
    X(Cyclopropane, "Cyclopropane rings") \
    X(Cyclobutane, "Cyclobutane rings") \
    X(Cyclopentane, "Cyclopentane rings") \
    X(Cyclohexane, "Cyclohexane rings") \
    X(Piperidine, "Piperidine rings (6-ring, 1N sat)") \
    X(Piperazine, "Piperazine rings (saturated 1,4-diazacycles)") \
    X(Morpholine, "Morpholine rings (saturated 1,4-N,O)") \
    X(Pyrrolidine, "Pyrrolidine rings (5-ring, 1N sat)") \
    X(THF, "Tetrahydrofuran rings (5-ring, 1O sat)") \
    X(Aziridine, "Aziridine rings (3-ring, 1N)") \
    X(Lactam, "Lactam rings (cyclic amide)") \
    X(Lactone, "Lactone rings (cyclic ester)") \
    X(BetaLactam, "Beta-lactam rings (4-ring lactam)") \
    X(Vinyl, "Terminal alkene bonds (C=CH2)") \
    X(Allyl, "Allyl groups (CH2=CH-CH2)") \
    X(Benzyl, "Benzyl groups (Ar-CH2)") \
    X(Phenyl, "Phenyl substituents (C6H5-)")

#define SLOT(name, description) FG_##name,
enum { GROUPS(SLOT) NUM_GROUPS };

static int neighbors(const molecule_t* mol, const atom_t* a, element_t element, int order) {
    int count = 0;
    for (int j = 0; j < a->num_neighbors; j++) {
        if (mol->atoms[a->neighbors[j]].element != element) continue;
        if (!order || bond_get_order(&mol->bonds[a->neighbor_bonds[j]]) == order) count++;
    }
    return count;
}

/* Return the O-linked carbon other than center, for a neutral ether
 * or ester bridge. In particular, the center itself is not an OR group. */
static const atom_t* alkoxy(const molecule_t* mol, const atom_t* center, const atom_t* o) {
    if (o->element != ELEM_O || o->charge || o->aromatic || o->num_neighbors != 2 ||
        atom_bonds(mol, o).single != 2) return NULL;
    const atom_t* x = &mol->atoms[o->neighbors[0]];
    if (x == center) x = &mol->atoms[o->neighbors[1]];
    return x->element == ELEM_C ? x : NULL;
}

static void count_center(const molecule_t* mol, const atom_t* a, int* v) {
    element_t e = a->element;
    if (e == ELEM_O) {
        v[FG_Anhydride] += acyl_neighbors(mol, a) == 2;
        return;
    }
    if (e == ELEM_P) {
        if (atom_get_degree(a) != 4 || oxo_groups(mol, a).count != 1) return;
        int oxygens = neighbors(mol, a, ELEM_O, 0);
        v[FG_Phosphate] += oxygens == 4;
        v[FG_Phosphonate] += oxygens == 3 && neighbors(mol, a, ELEM_C, 1) == 1;
        return;
    }
    if (e != ELEM_C && e != ELEM_N && e != ELEM_S) return;
    int carbon = 0, nitrogen = 0, hydroxy = 0, ether = 0, oxide = 0, halogen = 0;
    int methylene = 0, n_minus = 0, c_minus = 0, d_neg = 0;
    int dc = 0, dn = 0, ds = 0, oxygen = 0, triple_n = 0;
    bool imine_carbon = false;
    int h = a->implicit_h_count;
    const atom_t* imino = NULL;
    for (int j = 0; j < a->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[a->neighbors[j]];
        double order = bond_get_order(&mol->bonds[a->neighbor_bonds[j]]);
        element_t z = x->element;
        if (order == 1) {
            h += z == ELEM_H;
            carbon += z == ELEM_C;
            nitrogen += z == ELEM_N;
            halogen += z == ELEM_F || z == ELEM_Cl || z == ELEM_Br || z == ELEM_I;
            methylene += z == ELEM_C && !x->aromatic && attached_h(mol, x) == 2;
            c_minus += z == ELEM_C && x->charge == -1;
            n_minus += z == ELEM_N && x->charge == -1;
            if (z == ELEM_O) {
                hydroxy += hydroxyl_site(mol, x);
                oxide += x->charge == -1;
                ether += alkoxy(mol, a, x) != NULL;
            }
        } else if (order == 2) {
            dc += z == ELEM_C;
            if (z == ELEM_C && atom_get_degree(x) == 3) imine_carbon = true;
            ds += z == ELEM_S;
            oxygen += z == ELEM_O;
            if (z == ELEM_N) {
                imino = x;
                dn++;
                d_neg += x->charge == -1;
            }
        } else if (order == 3 && z == ELEM_N) triple_n++;
    }
    if (e == ELEM_N) {
        v[FG_NOxide] += a->charge == 1 && oxide && !oxygen;
        if (a->aromatic) return;
        v[FG_QuatAmmonium] += a->charge == 1 && carbon == 4;
        v[FG_Oxime] += imine_carbon && hydroxy;
        v[FG_Hydrazone] += imine_carbon && nitrogen;
        v[FG_Azide] += a->charge == 1 && ((dn == 2 && d_neg) || (n_minus && triple_n));
        v[FG_Diazo] += a->charge == 1 && ((dc && d_neg) || (c_minus && triple_n));
        return;
    }
    if (e == ELEM_S) {
        int oxo = oxo_groups(mol, a).count;
        v[FG_Sulfide] += acyl_neighbors(mol, a) == 0;
        v[FG_Sulfoxide] += carbon == 2 && atom_get_degree(a) == 3 && oxo == 1;
        v[FG_Sulfonamide] += oxo == 2 && nitrogen;
        v[FG_SulfonicAcid] += oxo == 2 && carbon && hydroxy;
        v[FG_SulfonateEster] += oxo == 2 && carbon && ether;
        return;
    }
    if (a->aromatic) {
        v[FG_Benzyl] += methylene;
        return;
    }
    if (oxygen) {
        v[FG_Aldehyde] += h == 2 || (h == 1 && carbon);
        v[FG_Ketone] += carbon == 2;
        v[FG_AcylHalide] += halogen > 0;
        v[FG_Urea] += nitrogen == 2;
        v[FG_Carbamate] += nitrogen && ether;
        v[FG_Isocyanate] += dn > 0;
    }
    if (dn) {
        v[FG_Guanidine] += nitrogen == 2;
        v[FG_Amidine] += nitrogen == 1;
        v[FG_Isothiocyanate] += ds > 0;
        v[FG_Imine] += h + carbon == 2 && !imino->charge && !imino->aromatic &&
                       (attached_h(mol, imino) || neighbors(mol, imino, ELEM_C, 1));
    }
    v[FG_Thiourea] += ds && nitrogen == 2;
    if (dc) v[FG_Enol] += hydroxy;
    if (carbon + h == 2) {
        v[FG_Acetal] += ether == 2;
        v[FG_Hemiacetal] += hydroxy == 1 && ether == 1;
    }
}

static void count_bond(const molecule_t* mol, const bond_t* b, int* v) {
    const atom_t* a = &mol->atoms[b->atom1];
    const atom_t* x = &mol->atoms[b->atom2];
    if (a->element != x->element || a->aromatic || x->aromatic) return;
    double order = bond_get_order(b);
    if (order == 1) {
        v[FG_Peroxide] += a->element == ELEM_O;
        v[FG_Disulfide] += a->element == ELEM_S;
        v[FG_Hydrazine] += a->element == ELEM_N && attached_h(mol, a) && attached_h(mol, x);
    } else if (order == 2) {
        v[FG_Azo] += a->element == ELEM_N && !a->charge && !x->charge;
        if (a->element != ELEM_C) return;
        int ha = attached_h(mol, a), hx = attached_h(mol, x);
        v[FG_Vinyl] += ha == 2 || hx == 2;
        if (!((ha == 1 && hx == 2) || (hx == 1 && ha == 2))) return;
        const atom_t* ch = ha == 1 ? a : x;
        for (int j = 0; j < ch->num_neighbors; j++) {
            const atom_t* t = &mol->atoms[ch->neighbors[j]];
            if (bond_get_order(&mol->bonds[ch->neighbor_bonds[j]]) == 1 &&
                t->element == ELEM_C && !t->aromatic && attached_h(mol, t) == 2)
                v[FG_Allyl]++;
        }
    }
}

/* Count heteroatoms and their separation instead of comparing only a
 * molecular formula. This is invariant to ring traversal and start atom. */
typedef struct {
    int c, n, o, s, gap;
} composition_t;

static composition_t composition(const molecule_t* mol, const ring_t* r) {
    composition_t p = {0};
    int first = -1;
    for (int j = 0; j < r->size; j++) {
        element_t e = mol->atoms[r->atoms[j]].element;
        if (e == ELEM_C) {
            p.c++;
            continue;
        }
        p.n += e == ELEM_N;
        p.o += e == ELEM_O;
        p.s += e == ELEM_S;
        if (first < 0) first = j;
        else {
            p.gap = j - first;
            if (2 * p.gap > r->size) p.gap = r->size - p.gap;
        }
    }
    return p;
}

aromatic_motifs_t aromatic_motifs(const molecule_t* mol) {
    aromatic_motifs_t m = {0};
    for (int k = 0; k < mol->num_rings; k++) {
        const ring_t* r = &mol->rings[k];
        if (!r->aromatic || (r->size != 5 && r->size != 6)) continue;
        composition_t p = composition(mol, r);
        if (r->size == 6) {
            m.benzene += p.c == 6;
            m.pyridine += p.c == 5 && p.n == 1;
            m.pyrimidine += p.c == 4 && p.n == 2 && p.gap == 2;
        } else {
            m.pyrrole += p.c == 4 && p.n == 1;
            m.furan += p.c == 4 && p.o == 1;
            m.thiophene += p.c == 4 && p.s == 1;
            m.imidazole += p.c == 3 && p.n == 2 && p.gap == 2;
            m.oxazole += p.c == 3 && p.n == 1 && p.o == 1 && p.gap == 2;
            m.thiazole += p.c == 3 && p.n == 1 && p.s == 1 && p.gap == 2;
            m.triazole += p.c == 2 && p.n == 3;
            m.tetrazole += p.c == 1 && p.n == 4;
        }
    }
    return m;
}

static void count_cycle(const molecule_t* mol, const ring_t* r, int* v) {
    bool saturated = !r->aromatic, lactam = false, lactone = false;
    int h = 0, attachments = 0;
    for (int j = 0; j < r->size; j++) {
        const atom_t* a = &mol->atoms[r->atoms[j]];
        if (a->aromatic || bond_get_order(&mol->bonds[r->bonds[j]]) != 1) saturated = false;
        if (a->element != ELEM_C) continue;
        h += attached_h(mol, a);
        attachments += heavy_degree(mol, a) - 2;
        if (a->num_neighbors + a->implicit_h_count != 4) saturated = false;
        if (!neighbors(mol, a, ELEM_O, 2)) continue;
        /* Both edges must be part of this cycle. Exclude cyclic
         * carbonates, ureas and anhydrides from the ester/amide motifs. */
        const atom_t* left = &mol->atoms[r->atoms[(j + r->size - 1) % r->size]];
        const atom_t* right = &mol->atoms[r->atoms[(j + 1) % r->size]];
        if (left->element != ELEM_C && right->element != ELEM_C) continue;
        const atom_t* other = left->element == ELEM_C ? right : left;
        lactam |= other->element == ELEM_N;
        if (other->element == ELEM_O) {
            const atom_t* next = &mol->atoms[r->atoms[(j + (other == right ? 2 : r->size - 2)) % r->size]];
            lactone |= next->element == ELEM_C && !neighbors(mol, next, ELEM_O, 2);
        }
    }
    v[FG_Lactam] += lactam;
    v[FG_Lactone] += lactone;
    v[FG_BetaLactam] += lactam && r->size == 4;
    if (r->size > 6) return;
    composition_t p = composition(mol, r);
    if (r->aromatic && p.c == 6 && h == 5 && attachments == 1) v[FG_Phenyl]++;
    if (!saturated) return;
    if (p.c == r->size) {
        if (p.c == 3) v[FG_Cyclopropane]++;
        if (p.c == 4) v[FG_Cyclobutane]++;
        if (p.c == 5) v[FG_Cyclopentane]++;
        if (p.c == 6) v[FG_Cyclohexane]++;
    } else if (r->size == 3) {
        v[FG_Epoxide] += p.c == 2 && p.o == 1;
        v[FG_Aziridine] += p.c == 2 && p.n == 1;
    } else if (r->size == 5) {
        v[FG_Pyrrolidine] += p.c == 4 && p.n == 1;
        v[FG_THF] += p.c == 4 && p.o == 1;
    } else if (r->size == 6) {
        v[FG_Piperidine] += p.c == 5 && p.n == 1;
        v[FG_Piperazine] += p.c == 4 && p.n == 2 && p.gap == 3;
        v[FG_Morpholine] += p.c == 4 && p.n == 1 && p.o == 1 && p.gap == 3;
    }
}

static int functional_counts(const molecule_t* mol, descriptor_value_t* values) {
    aromatic_motifs_t m = aromatic_motifs(mol);
    int v[NUM_GROUPS] = {
        [FG_Benzene] = m.benzene, [FG_Pyridine] = m.pyridine, [FG_Pyrimidine] = m.pyrimidine,
        [FG_Pyrrole] = m.pyrrole, [FG_Furan] = m.furan, [FG_Thiophene] = m.thiophene,
        [FG_Imidazole] = m.imidazole, [FG_Oxazole] = m.oxazole, [FG_Thiazole] = m.thiazole,
        [FG_Triazole] = m.triazole, [FG_Tetrazole] = m.tetrazole
    };
    for (int i = 0; i < mol->num_atoms; i++) count_center(mol, &mol->atoms[i], v);
    for (int i = 0; i < mol->num_bonds; i++) count_bond(mol, &mol->bonds[i], v);
    for (int i = 0; i < mol->num_rings; i++) count_cycle(mol, &mol->rings[i], v);
    for (int i = 0; i < NUM_GROUPS; i++) values[i].i = v[i];
    return NUM_GROUPS;
}

DEFINE_DESCRIPTOR_CACHE(functional_counts, NUM_GROUPS)

#define ACCESSOR(key, text) \
static cchem_status_t group_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, FG_##key, value); \
}
GROUPS(ACCESSOR)

void descriptors_register_functional(void) {
#define DEF(key, text) { .name = #key "Count", .description = text, .category = DESC_CATEGORY_COUNTS, \
                         .value_type = DESC_VALUE_INT, .compute = group_##key },
    static const descriptor_def_t defs[] = { GROUPS(DEF) };
    for (int i = 0; i < NUM_GROUPS; i++) descriptor_register(&defs[i]);
}
