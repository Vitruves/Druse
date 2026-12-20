/* Wildman & Crippen, J. Chem. Inf. Comput. Sci. 39 (1999), 868-873.
 * Fragment parameters and precedence from RDKit Data/Crippen.txt,
 * copyright (C) 2002-2012 Greg Landrum and Rational Discovery LLC.
 * See pycchem/LICENSE-RDKit.txt for redistribution terms. */
#include <stddef.h>
#include "cchem/utils/descriptors.h"
#include "chemistry.h"
#include "crippen.h"
#include "qsar.h"

const wc_contribution_t wc_contributions[WC_NUM_TYPES] = {
    [WC_C1] = {0.1441, 2.503},
    [WC_C2] = {0, 2.433},
    [WC_C3] = {-0.2035, 2.753},
    [WC_C4] = {-0.2051, 2.731},
    [WC_C5] = {-0.2783, 5.007},
    [WC_C6] = {0.1551, 3.513},
    [WC_C7] = {0.0017, 3.888},
    [WC_C8] = {0.08452, 2.464},
    [WC_C9] = {-0.1444, 2.412},
    [WC_C10] = {-0.0516, 2.488},
    [WC_C11] = {0.1193, 2.582},
    [WC_C12] = {-0.0967, 2.576},
    [WC_C13] = {-0.5443, 4.041},
    [WC_C14] = {0, 3.257},
    [WC_C15] = {0.245, 3.564},
    [WC_C16] = {0.198, 3.18},
    [WC_C17] = {0, 3.104},
    [WC_C18] = {0.1581, 3.35},
    [WC_C19] = {0.2955, 4.346},
    [WC_C20] = {0.2713, 3.904},
    [WC_C21] = {0.136, 3.509},
    [WC_C22] = {0.4619, 4.067},
    [WC_C23] = {0.5437, 3.853},
    [WC_C24] = {0.1893, 2.673},
    [WC_C25] = {-0.8186, 3.135},
    [WC_C26] = {0.264, 4.305},
    [WC_C27] = {0.2148, 2.693},
    [WC_CS] = {0.08129, 3.243},
    [WC_H1] = {0.123, 1.057},
    [WC_H2] = {-0.2677, 1.395},
    [WC_H3] = {0.2142, 0.9627},
    [WC_H4] = {0.298, 1.805},
    [WC_HS] = {0.1125, 1.112},
    [WC_N1] = {-1.019, 2.262},
    [WC_N2] = {-0.7096, 2.173},
    [WC_N3] = {-1.027, 2.827},
    [WC_N4] = {-0.5188, 3},
    [WC_N5] = {0.08387, 1.757},
    [WC_N6] = {0.1836, 2.428},
    [WC_N7] = {-0.3187, 1.839},
    [WC_N8] = {-0.4458, 2.819},
    [WC_N9] = {0.01508, 1.725},
    [WC_N10] = {-1.95, 0},
    [WC_N11] = {-0.3239, 2.202},
    [WC_N12] = {-1.119, 0},
    [WC_N13] = {-0.3396, 0.2604},
    [WC_N14] = {0.2887, 3.359},
    [WC_NS] = {-0.4806, 2.134},
    [WC_O1] = {0.1552, 1.08},
    [WC_O2] = {-0.2893, 0.8238},
    [WC_O3] = {-0.0684, 1.085},
    [WC_O4] = {-0.4195, 1.182},
    [WC_O5] = {0.0335, 3.367},
    [WC_O6] = {-0.3339, 0.7774},
    [WC_O12] = {-1.326, 0},
    [WC_O7] = {-1.189, 0},
    [WC_O8] = {0.1788, 3.135},
    [WC_O9] = {-0.1526, 0},
    [WC_O10] = {0.1129, 0.2215},
    [WC_O11] = {0.4833, 0.389},
    [WC_OS] = {-0.1188, 0.6865},
    [WC_F] = {0.4202, 1.108},
    [WC_Cl] = {0.6895, 5.853},
    [WC_Br] = {0.8456, 8.927},
    [WC_I] = {0.8857, 14.02},
    [WC_Hal] = {-2.996, 0},
    [WC_P] = {0.8612, 6.92},
    [WC_S2] = {-0.0024, 7.365},
    [WC_S1] = {0.6482, 7.591},
    [WC_S3] = {0.6237, 6.691},
    [WC_Me1] = {-0.3808, 5.754},
    [WC_Me2] = {-0.0025, 0},
    [WC_Other] = {0, 0}
};

static bool halogen(element_t e) {
    return e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I;
}

static bool double_to(const molecule_t* mol, const atom_t* atom, element_t e) {
    for (int j = 0; j < atom->num_neighbors; j++) {
        if (mol->bonds[atom->neighbor_bonds[j]].type == BOND_DOUBLE &&
            mol->atoms[atom->neighbors[j]].element == e) return true;
    }
    return false;
}

static wc_type_t aromatic_carbon(const molecule_t* mol, const atom_t* a, atom_bonds_t b) {
    if (b.h) return WC_C18;
    if (b.aromatic == 3) return WC_C19;
    for (int j = 0; j < a->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[a->neighbors[j]];
        const bond_t* bond = &mol->bonds[a->neighbor_bonds[j]];
        if (bond->aromatic || x->element == ELEM_H) continue;
        if (bond->type == BOND_DOUBLE) {
            /* C25 requires a nonaromatic [C,N,O] across the double bond. */
            if (!x->aromatic && (x->element == ELEM_C || x->element == ELEM_N || x->element == ELEM_O))
                return WC_C25;
            continue;
        }
        if (bond_get_order(bond) != 1) continue;
        if (x->aromatic) return WC_C20;
        switch (x->element) {
            case ELEM_F:  return WC_C14;
            case ELEM_Cl: return WC_C15;
            case ELEM_Br: return WC_C16;
            case ELEM_I:  return WC_C17;
            case ELEM_C:  return WC_C21;
            case ELEM_N:  return WC_C22;
            case ELEM_O:  return WC_C23;
            case ELEM_S:  return WC_C24;
            default:      return WC_C13;
        }
    }
    return WC_CS;
}

static wc_type_t carbon_type(const molecule_t* mol, const atom_t* a, atom_bonds_t b) {
    if (a->aromatic) return aromatic_carbon(mol, a, b);
    int aryl = 0, carbon = 0, hetero = 0, aromatic_c = 0;
    for (int j = 0; j < a->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[a->neighbors[j]];
        element_t e = x->element;
        if (x->aromatic) {
            aryl++;
            aromatic_c += e == ELEM_C;
        } else if (e == ELEM_C) {
            carbon++;
        } else if (e != ELEM_H) {
            if (mol->bonds[a->neighbor_bonds[j]].type == BOND_DOUBLE) return WC_C5;
            hetero += e == ELEM_N || e == ELEM_O || e == ELEM_P || e == ELEM_S || halogen(e);
        }
    }
    if (b.doub) {
        /* C6 and the aryl-substituted alkene patterns of C26 require
         * a complete valence. An exocyclic C=c is a separate C26 rule. */
        for (int j = 0; j < a->num_neighbors; j++) {
            const atom_t* x = &mol->atoms[a->neighbors[j]];
            if (x->aromatic && mol->bonds[a->neighbor_bonds[j]].type == BOND_DOUBLE)
                return x->element == ELEM_C ? WC_C26 : WC_CS;
        }
        if (b.single + b.h + 2 * b.doub != 4 || (aryl > 1 && !aromatic_c)) return WC_CS;
        return aryl ? WC_C26 : WC_C6;
    }
    if (b.triple) return b.single + b.h == 1 ? WC_C7 : WC_CS;
    if (b.single + b.h != 4) return WC_CS;
    if (aryl) {
        if (b.h == 3) return aromatic_c ? WC_C8 : WC_C9;
        if (b.h == 2) return WC_C10;
        return b.h ? WC_C11 : WC_C12;
    }
    if (hetero) return b.h >= 2 ? WC_C3 : WC_C4;
    if (carbon == b.single) return b.h >= 2 ? WC_C1 : WC_C2;
    return WC_C27;
}

static wc_type_t nitrogen_type(const molecule_t* mol, const atom_t* a, atom_bonds_t b) {
    if (a->aromatic) return a->charge > 0 ? WC_N12 : a->charge ? WC_NS : WC_N11;
    int aryl = 0;
    bool double_aryl = false;
    for (int j = 0; j < a->num_neighbors; j++) {
        if (!mol->atoms[a->neighbors[j]].aromatic) continue;
        aryl++;
        if (mol->bonds[a->neighbor_bonds[j]].type == BOND_DOUBLE) double_aryl = true;
    }
    if (a->charge < 0) return WC_N14;
    if (a->charge > 0) {
        if (b.h > 0 && b.h <= 3) return WC_N10;
        if (b.triple) return WC_N14;
        if ((b.single == 4 && !aryl) || (b.doub == 1 && !double_aryl && b.single > aryl && b.single >= 2) ||
            (double_to(mol, a, ELEM_C) && double_to(mol, a, ELEM_N))) return WC_N13;
        if (b.doub == 2 && a->num_neighbors == 2) {
            const atom_t* x = &mol->atoms[a->neighbors[0]];
            const atom_t* y = &mol->atoms[a->neighbors[1]];
            if (x->element == ELEM_N && y->element == ELEM_N &&
                (x->charge < 0 || y->charge < 0)) return WC_N14;
        }
        return WC_NS;
    }
    if (b.triple) return WC_N9;
    if (b.doub) return b.h ? WC_N5 : b.single ? WC_N6 : WC_NS;
    if (b.h == 2 && b.single == 1) return aryl ? WC_N3 : WC_N1;
    if (b.h == 1 && b.single == 2) return aryl ? WC_N4 : WC_N2;
    if (b.single == 3) return aryl ? WC_N8 : WC_N7;
    return WC_NS;
}

static wc_type_t carbonyl_oxygen(const molecule_t* mol, const atom_t* c, const atom_t* oxygen) {
    if (c->aromatic) return WC_O8;
    int h = attached_h(mol, c);
    int acyl = 0, aryl = 0, carbon = 0, other = 0, aromatic_hetero = 0;
    for (int j = 0; j < c->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[c->neighbors[j]];
        if (x == oxygen || x->element == ELEM_H) continue;
        if (mol->bonds[c->neighbor_bonds[j]].type == BOND_DOUBLE && x->element == ELEM_O)
            return WC_O9;
        if (x->element == ELEM_C) {
            if (x->aromatic) aryl++;
            else carbon++;
        } else {
            other++;
            aromatic_hetero += x->aromatic;
            if (!x->aromatic && (x->element == ELEM_N || x->element == ELEM_O)) acyl++;
        }
    }
    if (h == 2 || (h && (carbon || acyl)) || carbon == 2 ||
        (carbon && other && !aromatic_hetero)) return WC_O9;
    if (aryl || (carbon && aromatic_hetero)) return WC_O10;
    if (other == 2) return WC_O11;
    return WC_OS;
}

static wc_type_t oxygen_type(const molecule_t* mol, const atom_t* a, atom_bonds_t b) {
    if (a->aromatic) return WC_O1;
    if (b.h == 1 || b.h == 2) return WC_O2;
    if (b.single >= 2) {
        int aliphatic = 0;
        for (int j = 0; j < a->num_neighbors; j++)
            aliphatic += !mol->atoms[a->neighbors[j]].aromatic;
        return aliphatic >= 2 ? WC_O3 : WC_O4;
    }
    /* A three-valent oxonium may have both a single and a double
     * bond. Only the double-bond partner determines O5/O8-O11. */
    if (b.doub) {
        for (int j = 0; j < a->num_neighbors; j++) {
            if (mol->bonds[a->neighbor_bonds[j]].type != BOND_DOUBLE) continue;
            const atom_t* x = &mol->atoms[a->neighbors[j]];
            if (x->element == ELEM_N || x->element == ELEM_O) return WC_O5;
            if (x->element == ELEM_S && !x->charge && !a->charge) return WC_O6;
            if (x->element == ELEM_C) return carbonyl_oxygen(mol, x, a);
        }
    } else if (a->charge < 0 && b.single == 1) {
        const atom_t* x = &mol->atoms[a->neighbors[0]];
        if (x->element == ELEM_N) return WC_O5;
        if (x->element == ELEM_S) return WC_O6;
        if (x->element == ELEM_C && !x->aromatic && double_to(mol, x, ELEM_O))
            return WC_O12;
        return WC_O7;
    }
    return WC_OS;
}

wc_type_t wc_hydrogen_type(const molecule_t* mol, const atom_t* parent) {
    if (parent->element == ELEM_C || parent->element == ELEM_H) return WC_H1;
    if (parent->element == ELEM_N) return WC_H3;
    if (parent->element != ELEM_O || attached_h(mol, parent) >= 2) return WC_H2;
    /* Apply fragment precedence across all neighbors of a protonated
     * oxygen. H2 takes priority over H3, followed by H4 and HS. */
    wc_type_t type = WC_HS;
    for (int j = 0; j < parent->num_neighbors; j++) {
        /* H-O-X fragment queries require a single O-X bond. In a
         * protonated carbonyl H-O+=C the hydrogen uses the HS fallback. */
        if (bond_get_order(&mol->bonds[parent->neighbor_bonds[j]]) != 1) continue;
        const atom_t* x = &mol->atoms[parent->neighbors[j]];
        if (x->element == ELEM_H) continue;
        if (x->element == ELEM_N) {
            type = WC_H3;
        } else if (x->element == ELEM_O || x->element == ELEM_S) {
            if (!x->aromatic && type != WC_H3) type = WC_H4;
        } else if (x->element != ELEM_C || x->aromatic || x->num_neighbors + x->implicit_h_count == 4) {
            return WC_H2;
        } else if (type != WC_H3 && (double_to(mol, x, ELEM_O) || double_to(mol, x, ELEM_N) ||
                   double_to(mol, x, ELEM_C) || double_to(mol, x, ELEM_S))) {
            type = WC_H4;
        }
    }
    return type;
}

static wc_type_t wc_atom_type_uncached(const molecule_t* mol, const atom_t* a) {
    element_t e = a->element;
    switch (e) {
        case ELEM_H:
            if (a->implicit_h_count) return WC_H1;  /* [HH] has the same H-H bond as [H][H]. */
            return a->num_neighbors ? wc_hydrogen_type(mol, &mol->atoms[a->neighbors[0]]) : WC_HS;
        case ELEM_C: return carbon_type(mol, a, atom_bonds(mol, a));
        case ELEM_N: return nitrogen_type(mol, a, atom_bonds(mol, a));
        case ELEM_O: return oxygen_type(mol, a, atom_bonds(mol, a));
        case ELEM_P: return WC_P;
        case ELEM_S:
            if (a->aromatic) return WC_S3;
            if (a->charge || double_to(mol, a, ELEM_O) || double_to(mol, a, ELEM_N) ||
                double_to(mol, a, ELEM_P) || double_to(mol, a, ELEM_S)) return WC_S2;
            return WC_S1;
        case ELEM_F: case ELEM_Cl: case ELEM_Br: case ELEM_I:
            if (!a->charge) return e == ELEM_F ? WC_F : e == ELEM_Cl ? WC_Cl :
                                    e == ELEM_Br ? WC_Br : WC_I;
            if (a->charge == -1 || (e == ELEM_I && a->charge > 0 && a->charge <= 3))
                return WC_Hal;
            return WC_Other;
        case ELEM_Li: case ELEM_Na: case ELEM_K: case ELEM_Rb: case ELEM_Cs:
            return a->charge == 1 ? WC_Hal : WC_Me1;
        case ELEM_Be: case ELEM_Mg: case ELEM_Ca: case ELEM_Sr: case ELEM_Ba:
        case ELEM_B: case ELEM_Al: case ELEM_Ga: case ELEM_In: case ELEM_Tl:
        case ELEM_Si: case ELEM_Ge: case ELEM_Sn: case ELEM_Pb:
        case ELEM_As: case ELEM_Sb: case ELEM_Bi: case ELEM_Se: case ELEM_Te: case ELEM_Po:
            return WC_Me1;
        default:
            if ((e >= ELEM_Sc && e <= ELEM_Zn) || (e >= ELEM_Y && e <= ELEM_Cd) ||
                (e >= ELEM_Hf && e <= ELEM_Hg)) return WC_Me2;
            return WC_Other;
    }
}

/* Shared per-molecule Wildman-Crippen atom-type & total cache (reused across
 * logp, vsa, bcut, cpsa, electronic, steric, energetics, pharmacophore, medchem). */
typedef struct {
    const molecule_t* owner;
    uint64_t generation;
    int num_atoms;
    wc_contribution_t total;
    wc_type_t types[MAX_ATOMS];
} wc_cache_t;

static _Thread_local wc_cache_t g_wc_cache;

static bool wc_ensure_cache(const molecule_t* mol) {
    uint64_t token = descriptor_cache_generation();
    if (!token || !mol || mol->num_atoms > MAX_ATOMS) return false;
    if (g_wc_cache.generation == token && g_wc_cache.owner == mol) return true;

    g_wc_cache.generation = 0;
    wc_contribution_t total = {0, 0};
    int n = mol->num_atoms;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        wc_type_t t = wc_atom_type_uncached(mol, a);
        g_wc_cache.types[i] = t;
        wc_contribution_t atom = wc_contributions[t];
        total.logp += atom.logp;
        total.mr += atom.mr;
        if (a->implicit_h_count) {
            wc_contribution_t h = wc_contributions[wc_hydrogen_type(mol, a)];
            total.logp += a->implicit_h_count * h.logp;
            total.mr += a->implicit_h_count * h.mr;
        }
    }
    g_wc_cache.total = total;
    g_wc_cache.num_atoms = n;
    g_wc_cache.owner = mol;
    g_wc_cache.generation = token;
    return true;
}

wc_type_t wc_atom_type(const molecule_t* mol, const atom_t* a) {
    if (wc_ensure_cache(mol)) {
        ptrdiff_t idx = a - mol->atoms;
        if (idx >= 0 && idx < g_wc_cache.num_atoms) return g_wc_cache.types[idx];
    }
    return wc_atom_type_uncached(mol, a);
}

wc_contribution_t wc_total(const molecule_t* mol) {
    if (wc_ensure_cache(mol)) return g_wc_cache.total;
    wc_contribution_t result = {0};
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        wc_contribution_t atom = wc_contributions[wc_atom_type_uncached(mol, a)];
        result.logp += atom.logp;
        result.mr += atom.mr;
        if (a->implicit_h_count) {
            wc_contribution_t h = wc_contributions[wc_hydrogen_type(mol, a)];
            result.logp += a->implicit_h_count * h.logp;
            result.mr += a->implicit_h_count * h.mr;
        }
    }
    return result;
}

static cchem_status_t desc_wclogp(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->d = wc_total(mol).logp;
    return CCHEM_OK;
}

static cchem_status_t desc_mr(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->d = wc_total(mol).mr;
    return CCHEM_OK;
}

void descriptors_register_logp(void) {
    const descriptor_def_t logp = {
        .name = "WCLogP", .description = "Wildman-Crippen logP",
        .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE,
        .compute = desc_wclogp
    };
    const descriptor_def_t mr = {
        .name = "MolarRefractivity", .description = "Wildman-Crippen molar refractivity",
        .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE,
        .compute = desc_mr
    };
    const descriptor_def_t fitted = {
        .name = "ccLogP", .description = "Predicted neutral logP (Wildman-Crippen plus fitted residual)",
        .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE,
        .compute = qsar_logp
    };
    descriptor_register(&logp);
    descriptor_register(&fitted);
    descriptor_register(&mr);
}
