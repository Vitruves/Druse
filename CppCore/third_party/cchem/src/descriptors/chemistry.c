/* Local rules shared by counts, ratios, surface descriptors and QSAR.
 * Lipinski definitions and Ertl fragment parameters follow the RDKit
 * conventions (see pycchem/LICENSE-RDKit.txt). */
#include <math.h>
#include "chemistry.h"
#include "properties.h"
#include "cchem/canonicalizer/element.h"

bool has_double_bond_to(const molecule_t* mol, const atom_t* atom, element_t elem) {
    for (int i = 0; i < atom->num_neighbors; i++)
        if (mol->bonds[atom->neighbor_bonds[i]].type == BOND_DOUBLE &&
            mol->atoms[atom->neighbors[i]].element == elem) return true;
    return false;
}

int hydroxyl_neighbors(const molecule_t* mol, const atom_t* atom) {
    int count = 0;
    for (int i = 0; i < atom->num_neighbors; i++) {
        const atom_t* neighbor = &mol->atoms[atom->neighbors[i]];
        if (hydroxyl_site(mol, neighbor) && bond_get_order(&mol->bonds[atom->neighbor_bonds[i]]) == 1)
            count++;
    }
    return count;
}

/* Recognize S(IV), S(VI) and P(V) in either valence spelling. Only
 * terminal, unprotonated O- can balance a positive center. In particular
 * S(=O)[O-] on neutral sulfur is a sulfinate, not a second S=O.
 * The graph, charges, H counts and isotope labels stay untouched. */
oxo_groups_t oxo_groups(const molecule_t* mol, const atom_t* center) {
    oxo_groups_t result = {0};
    int charge = center->charge;
    int degree = atom_get_degree(center);
    int oxides = 0;
    const atom_t* candidate[2] = {NULL, NULL};
    bool simple = !center->aromatic;
    for (int j = 0; j < center->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[center->neighbors[j]];
        const bond_t* bond = &mol->bonds[center->neighbor_bonds[j]];
        if (x->element == ELEM_O && bond->type == BOND_DOUBLE) {
            result.count++;
            if (x->charge || atom_get_degree(x) != 1) simple = false;
        } else if (bond_get_order(bond) != 1) {
            simple = false;
        } else if (x->element == ELEM_O && x->charge == -1 && atom_get_degree(x) == 1) {
            /* Prefer the lighter label. Remaining ties are equivalent
             * terminal vertices with identical distances to other sites. */
            if (!candidate[0] || x->isotope < candidate[0]->isotope) {
                candidate[1] = candidate[0];
                candidate[0] = x;
            } else if (!candidate[1] || x->isotope < candidate[1]->isotope) {
                candidate[1] = x;
            }
            oxides++;
        }
    }
    if (!simple || charge < 0 || charge > 2 || oxides < charge) return result;
    int equivalents = result.count + charge;
    bool sulfur = center->element == ELEM_S &&
        ((degree == 3 && equivalents == 1) || (degree == 4 && equivalents == 2));
    bool phosphorus = center->element == ELEM_P && degree == 4 && equivalents == 1;
    if (sulfur || phosphorus) {
        result.standard_valence = true;
        result.count = equivalents;
        for (int k = 0; k < charge; k++) result.separated[k] = candidate[k];
    }
    return result;
}

/* Oxoacids or their conjugate bases. Exclude nitro, N-oxide and
 * alkoxide oxygens, and do not count a carbonyl oxygen as another site. */
bool acidic_oxygen_site(const molecule_t* mol, const atom_t* atom) {
    if (atom->element != ELEM_O || heavy_degree(mol, atom) != 1 ||
        (atom->charge != -1 && !hydroxyl_site(mol, atom))) return false;
    for (int j = 0; j < atom->num_neighbors; j++) {
        const atom_t* center = &mol->atoms[atom->neighbors[j]];
        if (bond_get_order(&mol->bonds[atom->neighbor_bonds[j]]) != 1) continue;
        if (center->element == ELEM_C && has_double_bond_to(mol, center, ELEM_O)) return true;
        if (center->element == ELEM_S || center->element == ELEM_P) {
            oxo_groups_t oxo = oxo_groups(mol, center);
            if (oxo.count && atom != oxo.separated[0] && atom != oxo.separated[1]) return true;
        }
    }
    return false;
}

bool has_acidic_oxygen(const molecule_t* mol, const atom_t* center) {
    for (int j = 0; j < center->num_neighbors; j++)
        if (acidic_oxygen_site(mol, &mol->atoms[center->neighbors[j]])) return true;
    return false;
}

/* Shared sign of the pharmacophore's ionizable role. Local charge
 * separation in a nitro group or an N-oxide is not a pair of ionic sites. */
int pharmacophore_polarity(const molecule_t* mol, const atom_t* a) {
    if (basic_nitrogen_site(mol, a)) return 1;
    if (acidic_oxygen_site(mol, a)) return -1;
    if (!a->charge) return 0;
    for (int i = 0; i < a->num_neighbors; i++)
        if (a->charge * mol->atoms[a->neighbors[i]].charge < 0) return 0;
    element_t e = a->element;
    if (a->charge > 0 && (e == ELEM_N || e == ELEM_P || e == ELEM_S)) return 1;
    if (a->charge < 0 && (e == ELEM_N || e == ELEM_O || e == ELEM_S)) return -1;
    return 0;
}

bool ionizable_site(const molecule_t* mol, const atom_t* atom) {
    if (atom->element == ELEM_O) return acidic_oxygen_site(mol, atom);
    if (atom->element != ELEM_N) return false;
    return (!atom->charge || attached_h(mol, atom)) && pharmacophore_polarity(mol, atom) > 0;
}

bool hbond_donor(const molecule_t* mol, const atom_t* atom) {
    if (atom->element == ELEM_O || atom->element == ELEM_S) {
        if (atom->aromatic || attached_h(mol, atom) != 1) return false;
        return !atom->charge || (atom->element == ELEM_S && atom->charge > 0 &&
                                 oxo_groups(mol, atom).separated[0]);
    }
    if (atom->element != ELEM_N) return false;
    atom_bonds_t b = atom_bonds(mol, atom);
    if (atom->aromatic) return b.h == 1 && !atom->charge;
    int valence = b.h + b.single + 2 * b.doub + 3 * b.triple;
    return b.h && (valence == 3 || (valence == 4 && atom->charge == 1));
}

/* Deactivate an amide-like N or the hydroxyl of an oxoacid. The N
 * exclusion only applies to an exocyclic double bond on the neighbor. */
static bool conjugated_heteroatom(const molecule_t* mol, const atom_t* atom) {
    for (int j = 0; j < atom->num_neighbors; j++) {
        if (bond_get_order(&mol->bonds[atom->neighbor_bonds[j]]) != 1) continue;
        const atom_t* center = &mol->atoms[atom->neighbors[j]];
        /* Charge-separated phosphoryl and sulfonyl groups deactivate
         * their OH and NH sites just as an explicit P=O or S=O does. */
        if (center->charge > 0 && (center->element == ELEM_S || center->element == ELEM_P) &&
            oxo_groups(mol, center).separated[0]) return true;
        for (int k = 0; k < center->num_neighbors; k++) {
            const bond_t* bond = &mol->bonds[center->neighbor_bonds[k]];
            if (bond->type != BOND_DOUBLE || (atom->element == ELEM_N && bond->in_ring))
                continue;
            element_t e = mol->atoms[center->neighbors[k]].element;
            if (e == ELEM_O || e == ELEM_N || e == ELEM_P || e == ELEM_S)
                return true;
        }
    }
    return false;
}

/* X-N(=O)-O with charge separation. An aromatic N-oxide may have
 * two oxygen neighbors too. A nitrate ester has three. */
bool nitro_nitrogen(const molecule_t* mol, const atom_t* atom) {
    if (atom->element != ELEM_N || atom->aromatic || atom->charge != 1 ||
        atom->num_neighbors != 3) return false;
    bool oxo = false, oxide = false, substituent = false;
    for (int i = 0; i < atom->num_neighbors; i++) {
        const atom_t* x = &mol->atoms[atom->neighbors[i]];
        const bond_t* b = &mol->bonds[atom->neighbor_bonds[i]];
        if (x->element != ELEM_O)
            substituent = x->element != ELEM_H && bond_get_order(b) == 1;
        else if (b->type == BOND_DOUBLE && !x->charge) oxo = true;
        else if (bond_get_order(b) == 1 && x->charge == -1) oxide = true;
    }
    return oxo && oxide && substituent;
}

/* A neutral primary, secondary or tertiary amine has only carbon
 * substituents, no pi bond and no delocalization into C(=O/S/N).
 * Aniline qualifies, unlike a pyrrole, amide, amidine or sulfonamide. */
int amine_degree(const molecule_t* mol, const atom_t* atom) {
    if (atom->element != ELEM_N || atom->aromatic || atom->charge) return 0;
    atom_bonds_t bonds = atom_bonds(mol, atom);
    if (!bonds.single || bonds.single + bonds.h != 3 || bonds.doub || bonds.triple) return 0;
    for (int j = 0; j < atom->num_neighbors; j++) {
        const atom_t* c = &mol->atoms[atom->neighbors[j]];
        if (c->element == ELEM_H) continue;
        if (c->element != ELEM_C) return 0;
        for (int k = 0; k < c->num_neighbors; k++) {
            if (mol->bonds[c->neighbor_bonds[k]].type != BOND_DOUBLE) continue;
            element_t e = mol->atoms[c->neighbors[k]].element;
            if (e == ELEM_O || e == ELEM_S || e == ELEM_N) return 0;
        }
    }
    return bonds.single;
}

bool hbond_acceptor(const molecule_t* mol, const atom_t* atom) {
    element_t e = atom->element;
    if (e != ELEM_N && e != ELEM_O && e != ELEM_S) return false;
    atom_bonds_t b = atom_bonds(mol, atom);
    if (atom->aromatic)
        return !atom->charge && (e != ELEM_N || (!b.h && atom->num_neighbors == 2));
    int valence = b.h + b.single + 2 * b.doub + 3 * b.triple;
    if (e == ELEM_N)
        return valence == 3 && !conjugated_heteroatom(mol, atom);
    return atom->charge == -1 || (valence == 2 &&
           (b.h == 0 || (b.h == 1 && b.single && !conjugated_heteroatom(mol, atom))));
}

static bool rotor_end(const molecule_t* mol, const atom_t* atom) {
    if (atom->element == ELEM_H || heavy_degree(mol, atom) <= 1) return false;
    int fluorine = 0, chlorine = 0, bromine = 0, methyl = 0;
    for (int j = 0; j < atom->num_neighbors; j++) {
        if (mol->bonds[atom->neighbor_bonds[j]].type == BOND_TRIPLE) return false;
        if (atom->element != ELEM_C || atom->aromatic || atom->num_neighbors < 3) continue;
        const atom_t* other = &mol->atoms[atom->neighbors[j]];
        fluorine += other->element == ELEM_F;
        chlorine += other->element == ELEM_Cl;
        bromine += other->element == ELEM_Br;
        methyl += other->element == ELEM_C && attached_h(mol, other) == 3;
    }
    return fluorine < 3 && chlorine < 3 && bromine < 3 && methyl < 3;
}

static bool resonance_bond(const molecule_t* mol, const atom_t* carbon, const atom_t* hetero) {
    if (carbon->element != ELEM_C || carbon->aromatic || heavy_degree(mol, carbon) != 3)
        return false;
    if (hetero->element != ELEM_N &&
        (hetero->aromatic || (hetero->element != ELEM_O && hetero->element != ELEM_S)))
        return false;
    for (int j = 0; j < carbon->num_neighbors; j++) {
        if (mol->bonds[carbon->neighbor_bonds[j]].type != BOND_DOUBLE) continue;
        element_t e = mol->atoms[carbon->neighbors[j]].element;
        if (e == ELEM_N || e == ELEM_O || e == ELEM_S) return true;
    }
    return false;
}

/* The strict SMARTS excludes resonance motifs on one end of the
 * matched bond. Either orientation can match, so a bond is excluded
 * only when both endpoints participate in such motifs. */
static bool resonance_end(const molecule_t* mol, const atom_t* a) {
    for (int i = 0; i < a->num_neighbors; i++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[i]];
        if (b->in_ring || bond_get_order(b) != 1) continue;
        const atom_t* other = &mol->atoms[a->neighbors[i]];
        if (other->element == ELEM_S && heavy_degree(mol, other) < 2) continue;
        if (resonance_bond(mol, a, other) || resonance_bond(mol, other, a)) return true;
    }
    return false;
}

bool strict_rotor(const molecule_t* mol, const bond_t* bond) {
    if (bond->in_ring || bond_get_order(bond) != 1) return false;
    const atom_t* a = &mol->atoms[bond->atom1];
    const atom_t* b = &mol->atoms[bond->atom2];
    return rotor_end(mol, a) && rotor_end(mol, b) &&
           !(resonance_end(mol, a) && resonance_end(mol, b));
}

static bool in_triangle(const molecule_t* mol, const atom_t* atom) {
    if (!atom->ring_count) return false;
    for (int j = 0; j < atom->num_neighbors; j++)
        for (int k = 0; k < j; k++)
            if (atom_is_bonded_to(&mol->atoms[atom->neighbors[j]], atom->neighbors[k]))
                return true;
    return false;
}

/* Ertl, Rohde & Selzer, J. Med. Chem. 43 (2000), 3714-3717.
 * The two strained-ring corrections apply to neutral amines and ethers. */
double ertl_tpsa(const molecule_t* mol, const atom_t* atom) {
    element_t e = atom->element;
    if (e != ELEM_N && e != ELEM_O && e != ELEM_P && e != ELEM_S) return 0;
    atom_bonds_t b = atom_bonds(mol, atom);
    int q = atom->charge;
    int n = b.single + b.doub + b.triple + b.aromatic;
    if (e == ELEM_N) {
        if (!q) {
            if (n == 1 && b.triple && !b.h) return 23.79;
            if (n == 1 && b.doub && b.h == 1) return 23.85;
            if (n == 1 && b.single && b.h == 2) return 26.02;
            if (n == 2 && b.doub && b.single && !b.h) return 12.36;
            if (n == 2 && b.doub && b.triple && !b.h) return 13.60;
            if (b.single == 2 && n == 2 && b.h == 1) return in_triangle(mol, atom) ? 21.94 : 12.03;
            if (b.aromatic == 2 && n == 2 && !b.h) return 12.89;
            if (b.aromatic == 2 && n == 2 && b.h == 1) return 15.79;
            if (n == 3 && !b.h) {
                if (b.single == 3) return in_triangle(mol, atom) ? 3.01 : 3.24;
                if (b.doub == 2 && b.single) return 11.68;
                if (b.aromatic == 3) return 4.41;
                if (b.aromatic == 2 && b.single) return 4.93;
                if (b.aromatic == 2 && b.doub) return 8.39;
            }
        } else if (q == 1) {
            if (n == 1 && b.doub && b.h == 2) return 25.59;
            if (n == 1 && b.single && b.h == 3) return 27.64;
            if (n == 2 && b.triple && b.single && !b.h) return 4.36;
            if (n == 2 && b.doub && b.single && b.h == 1) return 13.97;
            if (n == 2 && b.single == 2 && b.h == 2) return 16.61;
            if (n == 2 && b.aromatic == 2 && b.h == 1) return 14.14;
            if (n == 3 && b.single == 2 && b.doub && !b.h) return 3.01;
            if (n == 3 && b.single == 3 && b.h == 1) return 4.44;
            if (n == 3 && b.aromatic == 3 && !b.h) return 4.10;
            if (n == 3 && b.aromatic == 2 && b.single && !b.h) return 3.88;
            if (n == 4 && b.single == 4 && !b.h) return 0;
        }
        return fmax(0, 30.5 - 8.2 * n + 1.5 * b.h);
    }
    if (e == ELEM_O) {
        if (n == 1 && b.doub && !b.h && !q) return 17.07;
        if (n == 1 && b.single && b.h == 1 && !q) return 20.23;
        if (n == 1 && b.single && !b.h && q == -1) return 23.06;
        if (n == 2 && b.single == 2 && !b.h && !q) return in_triangle(mol, atom) ? 12.53 : 9.23;
        if (n == 2 && b.aromatic == 2 && !b.h && !q) return 13.14;
        return fmax(0, 28.5 - 8.6 * n + 1.5 * b.h);
    }
    if (q || b.triple) return 0;
    if (e == ELEM_P && !b.aromatic) {
        if (b.single == 1 && b.doub == 1 && !b.h) return 34.14;
        if (b.single == 3 && !b.doub && !b.h) return 13.59;
        if (b.single == 2 && b.doub == 1 && b.h == 1) return 23.47;
        if (b.single == 3 && b.doub == 1 && !b.h) return 9.81;
    }
    if (e == ELEM_S) {
        if (n == 1 && b.doub && !b.h) return 32.09;
        if (n == 1 && b.single && b.h == 1) return 38.80;
        if (n == 2 && b.single == 2 && !b.h) return 25.30;
        if (n == 2 && b.aromatic == 2 && !b.h) return 28.24;
        if (n == 3 && b.aromatic == 2 && b.doub && !b.h) return 21.70;
        if (n == 3 && b.single == 2 && b.doub && !b.h) return 19.21;
        if (n == 4 && b.single == 2 && b.doub == 2 && !b.h) return 8.38;
    }
    return 0;
}

int outer_electrons(element_t e) {
    return get_elem_props(e)->val;
}

double bond_radius(element_t e) {
    static const double by_atomic_number[] = {
        0.0, 0.33, 0.7, 1.23, 0.9, 0.82, 0.77, 0.7, 0.66, 0.611, 0.7, 1.54,
        1.36, 1.18, 0.937, 0.89, 1.04, 0.997, 1.74, 2.03, 1.74, 1.44, 1.32, 1.22,
        1.18, 1.17, 1.17, 1.16, 1.15, 1.17, 1.25, 1.26, 1.188, 1.2, 1.17, 1.167,
        1.91, 2.16, 1.91, 1.62, 1.45, 1.34, 1.3, 1.27, 1.25, 1.25, 1.28, 1.34,
        1.48, 1.44, 1.385, 1.4, 1.378, 1.387, 1.98, 2.35, 1.98, 1.69, 1.83, 1.82,
        1.81, 1.8, 1.8, 1.99, 1.79, 1.76, 1.75, 1.74, 1.73, 1.72, 1.94, 1.72,
        1.44, 1.34, 1.3, 1.28, 1.26, 1.27, 1.3, 1.34, 1.49, 1.48, 1.48, 1.45,
        1.46, 1.45, 2.4, 2.0, 1.9, 1.88, 1.79, 1.61, 1.58, 1.55, 1.53, 1.07,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    };
    return e >= ELEM_H && e <= ELEM_Og ? by_atomic_number[e] : 0;
}

/* A conjugated segment needs two incident bonds and a pi system with
 * three participating sites. A single isolated carbonyl is insufficient.
 * Follow the valence and period rules of RDKit MolOps::setConjugation. */
static bool can_conjugate(const molecule_t* mol, const atom_t* a) {
    int degree = a->num_neighbors + a->implicit_h_count;
    int valence = element_default_valence(a->element, 0);
    if (degree > 3 || valence <= 1) return false;
    int outer = outer_electrons(a->element);
    if (a->element > ELEM_Ne && (outer == 5 || (outer == 6 && degree >= 2))) return false;
    int actual = atom_bond_valence(a, mol) + a->implicit_h_count;
    if (!a->charge && actual > valence) return false;
    int lone = outer - valence - a->charge;
    /* Unpaired electrons occupy orbitals otherwise available for
     * conjugation. This distinguishes [CH2]C=C from [CH2-]C=C. */
    return valence - degree + (lone > 0 ? lone : 0) > atom_radical_electrons(mol, a);
}

static bool adjacent_pi(const molecule_t* mol, int center, const bond_t* bond) {
    const atom_t* a = &mol->atoms[center];
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* other = &mol->bonds[a->neighbor_bonds[k]];
        if (other == bond || (bond_get_order(bond) < 1.5 && bond_get_order(other) < 1.5))
            continue;
        if (can_conjugate(mol, &mol->atoms[a->neighbors[k]])) return true;
    }
    return false;
}

bool conjugated_bond(const molecule_t* mol, const bond_t* bond) {
    if (bond->aromatic || bond->type == BOND_AROMATIC) return true;
    if (!can_conjugate(mol, &mol->atoms[bond->atom1]) ||
        !can_conjugate(mol, &mol->atoms[bond->atom2])) return false;
    return adjacent_pi(mol, bond->atom1, bond) || adjacent_pi(mol, bond->atom2, bond);
}

bool conjugated_atom(const molecule_t* mol, const atom_t* a) {
    for (int k = 0; k < a->num_neighbors; k++)
        if (conjugated_bond(mol, &mol->bonds[a->neighbor_bonds[k]])) return true;
    return false;
}

/* Return the number of carbonyl neighbors of a neutral C-X-C bridge,
 * or -1 if the atom is not such a bridge. Exclude thioacyl substituents
 * on S when identifying thioethers. */
int acyl_neighbors(const molecule_t* mol, const atom_t* a) {
    if ((a->element != ELEM_O && a->element != ELEM_S) || a->charge ||
        a->aromatic || a->num_neighbors != 2 || atom_bonds(mol, a).single != 2) return -1;
    int acyl = 0;
    for (int j = 0; j < 2; j++) {
        const atom_t* c = &mol->atoms[a->neighbors[j]];
        if (c->element != ELEM_C) return -1;
        for (int k = 0; k < c->num_neighbors; k++) {
            if (mol->bonds[c->neighbor_bonds[k]].type != BOND_DOUBLE) continue;
            element_t e = mol->atoms[c->neighbors[k]].element;
            if (e == ELEM_O || (a->element == ELEM_S && e == ELEM_S)) {
                acyl++;
                break;
            }
        }
    }
    return acyl;
}

/* Each delocalized valence is counted at both ends of a Kekulé double
 * bond. This also covers fused rings and lone-pair aromatic donors. */
int graph_pi_bonds(const molecule_t* mol) {
    int pi_twice = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        pi_twice += atom_bond_valence(a, mol) - a->num_neighbors;
    }
    return pi_twice / 2;
}

/* Independent cycles plus pi bonds, including disconnected fragments. */
int graph_unsaturation(const molecule_t* mol) {
    int fragments = molecule_num_fragments(mol);
    if (fragments < 0) return -1;
    return mol->num_bonds - mol->num_atoms + fragments + graph_pi_bonds(mol);
}

int molecule_num_rotatable_bonds(const molecule_t* mol) {
    if (!mol) return 0;
    int count = 0;
    for (int i = 0; i < mol->num_bonds; i++)
        count += strict_rotor(mol, &mol->bonds[i]);
    return count;
}

/* Formal SMILES radical count, following MolOps::assignRadicals. This
 * describes the supplied valence, not the spin state of a complex.
 * The organic subset fills missing valences with implicit hydrogens.
 * Bracket atoms instead have an explicit hydrogen count (possibly 0). */
int atom_radical_electrons(const molecule_t* mol, const atom_t* a) {
    element_t z = a->element;
    if (z == ELEM_UNKNOWN || a->h_count < 0) return 0;
    const elem_props_t* p = get_elem_props(z);
    int electrons = p->val - a->charge;
    if ((p->group >= 3 && p->group <= 12) || z == ELEM_Tl || z >= ELEM_Ac)
        /* Apply the isolated-metal rule on the H-suppressed graph.
         * [CoH] and [H][Co] must give the same formal count. */
        return atom_get_heavy_degree(a) || electrons < 0 ? 0 : electrons % 2;

    int valence = atom_bond_valence(a, mol) + a->implicit_h_count;
    int deficit = (z <= ELEM_He ? 2 : 8) - electrons - valence;
    if (deficit < 0) {
        /* Successive allowed valences are two apart. */
        int max_valence = 0;
        switch (z) {
            case ELEM_P: case ELEM_As: case ELEM_Sb: case ELEM_Bi:
            case ELEM_I: case ELEM_At: max_valence = 5; break;
            case ELEM_S: case ELEM_Se: case ELEM_Te: case ELEM_Po:
            case ELEM_Xe: max_valence = 6; break;
            default: break;
        }
        deficit = max_valence && valence - a->charge <= max_valence ? (-deficit % 2) : 0;
    }
    int available = electrons - valence;
    return available >= 0 && available < deficit ? available : deficit;
}

/* Count sigma bonds, lone pairs and unpaired electrons, as in
 * MolOps::setHybridization. Encode sp/sp2/sp3 as 1/2/3 and leave
 * other geometries out of all three fractions. In particular a
 * six-coordinate complex is not automatically tetrahedral. */
int local_hybridization(const molecule_t* mol, const atom_t* atom) {
    if (atom->aromatic) return 2;
    if (atom->element <= ELEM_H) return 0;
    int degree = atom->num_neighbors + atom->implicit_h_count;
    int orbitals = degree;
    if (atom->element < ELEM_Ac) {
        const elem_props_t* p = get_elem_props(atom->element);
        int valence = atom_bond_valence(atom, mol) + atom->implicit_h_count;
        int available = p->val - atom->charge - valence;
        int unpaired = valence + p->val - atom->charge < 8 ? atom_radical_electrons(mol, atom) : 0;
        orbitals += (available - unpaired) / 2 + unpaired;
    }
    if (orbitals == 2) return 1;
    if (orbitals == 3) return 2;
    if (orbitals == 4) return degree <= 3 && conjugated_atom(mol, atom) ? 2 : 3;
    return 0;
}

double hall_kier_alpha(const molecule_t* mol) {
    double sum = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        int hyb = local_hybridization(mol, a);
        switch (a->element) {
            case ELEM_H: case ELEM_UNKNOWN: break;
            case ELEM_C: sum += hyb == 1 ? -0.22 : hyb == 2 ? -0.13 : 0; break;
            case ELEM_N: sum += hyb == 1 ? -0.29 : hyb == 2 ? -0.20 : -0.04; break;
            case ELEM_O: sum += hyb == 2 ? -0.20 : -0.04; break;
            case ELEM_F: sum -= 0.07; break;
            case ELEM_P: sum += hyb == 2 ? 0.30 : 0.43; break;
            case ELEM_S: sum += hyb == 2 ? 0.22 : 0.35; break;
            case ELEM_Cl: sum += 0.29; break;
            case ELEM_Br: sum += 0.48; break;
            case ELEM_I: sum += 0.73; break;
            default: sum += bond_radius(a->element) / bond_radius(ELEM_C) - 1;
        }
    }
    return sum;
}

double valence_delta(const molecule_t* mol, const atom_t* atom) {
    int z = atom->element;
    if (z <= 1) return 0;
    int outer = outer_electrons(atom->element);
    int denom = z > 10 ? z - outer - 1 : 1;
    return (double)(outer - attached_h(mol, atom)) / denom;
}
