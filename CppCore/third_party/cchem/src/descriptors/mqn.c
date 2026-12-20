/* Molecular Quantum Numbers, Nguyen et al., ChemMedChem 4 (2009).
 * Use the 42-component RDKit convention for ordering, polarity and
 * aromatic bond splitting (see pycchem/LICENSE-RDKit.txt). */
#include <string.h>
#include "cache.h"
#include "chemistry.h"

#define NUM_MQN 42

static int compute_mqn(const molecule_t* mol, descriptor_value_t* v) {
    memset(v, 0, NUM_MQN * sizeof(*v));
    /* Numbered from one in the literature and public API. */
#define MQN(k) v[(k) - 1].i
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        int degree = heavy_degree(mol, a);
        bool cyclic = a->ring_count > 0;
        MQN(12)++;
        switch (a->element) {
            case ELEM_C:  MQN(1)++; break;
            case ELEM_F:  MQN(2)++; break;
            case ELEM_Cl: MQN(3)++; break;
            case ELEM_Br: MQN(4)++; break;
            case ELEM_I:  MQN(5)++; break;
            case ELEM_S:  MQN(6)++; break;
            case ELEM_P:  MQN(7)++; break;
            case ELEM_N:
                MQN(8 + cyclic)++;
                if (degree != 4) {
                    MQN(20)++;
                    MQN(21)++;
                }
                break;
            case ELEM_O:
                MQN(10 + cyclic)++;
                MQN(20) += a->charge == -1 ? 3 : 2;
                MQN(21)++;
                break;
            default: break;
        }
        if (a->element == ELEM_N || a->element == ELEM_O) {
            int h = attached_h(mol, a);
            MQN(22) += h;
            MQN(23) += h > 0;
        }
        MQN(24) += a->charge < 0;
        MQN(25) += a->charge > 0;
        if (degree == 1) MQN(26)++;
        if (degree >= 2 && degree <= 4) MQN(25 + degree + 3 * cyclic)++;
        MQN(41) += a->ring_count >= 2;
    }
    int aromatic = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* b = &mol->bonds[i];
        if (mol->atoms[b->atom1].element == ELEM_H || mol->atoms[b->atom2].element == ELEM_H)
            continue;
        if (b->aromatic) aromatic++;
        else {
            int order = bond_get_int_order(b);
            if (order >= 1 && order <= 3) MQN(12 + order + 3 * b->in_ring)++;
        }
        MQN(19) += strict_rotor(mol, b);
        MQN(42) += b->num_rings >= 2;
    }
    MQN(16) += (aromatic + 1) / 2;
    MQN(17) += aromatic / 2;
    for (int i = 0; i < mol->num_rings; i++) {
        int size = mol->rings[i].size;
        if (size >= 3) MQN(size < 10 ? 30 + size : 40)++;
    }
#undef MQN
    return NUM_MQN;
}

DEFINE_DESCRIPTOR_CACHE(compute_mqn, NUM_MQN)

#define MQN_LIST(X) \
    X(1, "Carbon atoms") X(2, "Fluorine atoms") X(3, "Chlorine atoms") \
    X(4, "Bromine atoms") X(5, "Iodine atoms") X(6, "Sulfur atoms") X(7, "Phosphorus atoms") \
    X(8, "Acyclic nitrogen atoms") X(9, "Cyclic nitrogen atoms") \
    X(10, "Acyclic oxygen atoms") X(11, "Cyclic oxygen atoms") X(12, "Heavy atoms") \
    X(13, "Acyclic single bonds") X(14, "Acyclic double bonds") X(15, "Acyclic triple bonds") \
    X(16, "Cyclic single bonds") X(17, "Cyclic double bonds") X(18, "Cyclic triple bonds") \
    X(19, "Rotatable bonds") X(20, "MQN acceptor sites") X(21, "MQN acceptor atoms") \
    X(22, "MQN donor sites") X(23, "MQN donor atoms") \
    X(24, "Negatively charged atoms") X(25, "Positively charged atoms") \
    X(26, "Monovalent nodes") X(27, "Acyclic bivalent nodes") \
    X(28, "Acyclic trivalent nodes") X(29, "Acyclic tetravalent nodes") \
    X(30, "Cyclic bivalent nodes") X(31, "Cyclic trivalent nodes") X(32, "Cyclic tetravalent nodes") \
    X(33, "3-membered rings") X(34, "4-membered rings") X(35, "5-membered rings") \
    X(36, "6-membered rings") X(37, "7-membered rings") X(38, "8-membered rings") \
    X(39, "9-membered rings") X(40, "10+ membered rings") \
    X(41, "Atoms in at least two rings") X(42, "Bonds in at least two rings")

#define MQN_FUNC(k, text) \
static cchem_status_t mqn_##k(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, k - 1, value); \
}
MQN_LIST(MQN_FUNC)

void descriptors_register_mqn(void) {
#define MQN_DEF(k, text) { .name = "MQN" #k, .description = text, .category = DESC_CATEGORY_COUNTS, \
                            .value_type = DESC_VALUE_INT, .compute = mqn_##k },
    static const descriptor_def_t defs[] = {MQN_LIST(MQN_DEF)};
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_MQN, "Missing MQN descriptors");
    for (int i = 0; i < NUM_MQN; i++) descriptor_register(&defs[i]);
}
