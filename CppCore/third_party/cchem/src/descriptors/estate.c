/* Hall–Kier atom type counts. Prefixes denote exact bond multiplicities
 * (s/d/t/a = single/double/triple/aromatic), followed by element and H
 * count. Historical EState_ssCH3 corresponds to the sCH3 type. */
#include <string.h>
#include "chemistry.h"
#include "cache.h"

typedef struct {
    element_t element;
    atom_bonds_t bonds;
} atom_type_t;

/*                      H  s  d  t  a */
static const atom_type_t types[] = {
    {ELEM_C,            {3, 1, 0, 0, 0}}, /* sCH3 */
    {ELEM_C,            {2, 2, 0, 0, 0}},
    {ELEM_C,            {1, 3, 0, 0, 0}},
    {ELEM_C,            {0, 4, 0, 0, 0}},
    {ELEM_C,            {2, 0, 1, 0, 0}},
    {ELEM_C,            {1, 1, 1, 0, 0}},
    {ELEM_C,            {0, 2, 1, 0, 0}},
    {ELEM_C,            {1, 0, 0, 0, 2}},
    {ELEM_C,            {0, 1, 0, 0, 2}},
    {ELEM_C,            {1, 0, 0, 1, 0}},
    {ELEM_C,            {0, 1, 0, 1, 0}},
    {ELEM_N,            {3, 1, 0, 0, 0}},
    {ELEM_N,            {2, 1, 0, 0, 0}},
    {ELEM_N,            {1, 2, 0, 0, 0}},
    {ELEM_N,            {0, 3, 0, 0, 0}},
    {ELEM_N,            {1, 0, 1, 0, 0}},
    {ELEM_N,            {0, 1, 1, 0, 0}},
    {ELEM_N,            {1, 0, 0, 0, 2}},
    {ELEM_N,            {0, 0, 0, 0, 2}},
    {ELEM_N,            {0, 0, 0, 1, 0}},
    {ELEM_O,            {1, 1, 0, 0, 0}},
    {ELEM_O,            {0, 2, 0, 0, 0}},
    {ELEM_O,            {0, 0, 1, 0, 0}},
    {ELEM_O,            {0, 0, 0, 0, 2}},
    {ELEM_S,            {1, 1, 0, 0, 0}},
    {ELEM_S,            {0, 2, 0, 0, 0}},
    {ELEM_S,            {0, 0, 1, 0, 0}},
    {ELEM_S,            {0, 0, 0, 0, 2}},
    {ELEM_S,            {0, 2, 1, 0, 0}},
    {ELEM_S,            {0, 2, 2, 0, 0}},
    {ELEM_F,            {0, 1, 0, 0, 0}},
    {ELEM_Cl,           {0, 1, 0, 0, 0}},
    {ELEM_Br,           {0, 1, 0, 0, 0}},
    {ELEM_I,            {0, 1, 0, 0, 0}}
};
enum { NTYPES = sizeof(types) / sizeof(*types) };

static bool sulfonyl(const molecule_t* mol, const atom_t* a) {
    int terminal_o = 0, other_single = 0;
    for (int j = 0; j < a->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[a->neighbors[j]];
        if (x->element == ELEM_H) continue;
        if (x->element == ELEM_O && heavy_degree(mol, x) == 1 && !attached_h(mol, x))
            terminal_o++;
        else if (bond_get_order(&mol->bonds[a->neighbor_bonds[j]]) == 1) other_single++;
    }
    return terminal_o >= 2 && terminal_o + other_single == 4;
}

static int estate_types(const molecule_t* mol, descriptor_value_t* values) {
    memset(values, 0, NTYPES * sizeof(*values));
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        atom_bonds_t b = atom_bonds(mol, a);
        for (int j = 0; j < NTYPES; j++) {
            if (types[j].element != a->element) continue;
            const atom_bonds_t* t = &types[j].bonds;
            if (a->element == ELEM_S && t->doub == 2) {
                /* RDKit ddssS also accepts charge-separated S-O forms. */
                if (!b.h && sulfonyl(mol, a)) values[j].i++;
            } else if (b.single == t->single && b.doub == t->doub && b.triple == t->triple &&
                       b.aromatic == t->aromatic && b.h == t->h) {
                values[j].i++;
            }
        }
    }
    return NTYPES;
}

DEFINE_DESCRIPTOR_CACHE(estate_types, NTYPES)

#define ESTATE_FN(fn, index) \
static cchem_status_t fn(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, index, value); \
}

ESTATE_FN(estate_ssCH3, 0)
ESTATE_FN(estate_ssCH2, 1)
ESTATE_FN(estate_sssCH, 2)
ESTATE_FN(estate_ssssC, 3)
ESTATE_FN(estate_dCH2, 4)
ESTATE_FN(estate_dsCH, 5)
ESTATE_FN(estate_dssC, 6)
ESTATE_FN(estate_aaCH, 7)
ESTATE_FN(estate_aasC, 8)
ESTATE_FN(estate_tCH, 9)
ESTATE_FN(estate_tsC, 10)
ESTATE_FN(estate_sNH3, 11)
ESTATE_FN(estate_sNH2, 12)
ESTATE_FN(estate_ssNH, 13)
ESTATE_FN(estate_sssN, 14)
ESTATE_FN(estate_dNH, 15)
ESTATE_FN(estate_dsN, 16)
ESTATE_FN(estate_aaNH, 17)
ESTATE_FN(estate_aaN, 18)
ESTATE_FN(estate_tN, 19)
ESTATE_FN(estate_sOH, 20)
ESTATE_FN(estate_ssO, 21)
ESTATE_FN(estate_dO, 22)
ESTATE_FN(estate_aaO, 23)
ESTATE_FN(estate_sSH, 24)
ESTATE_FN(estate_ssS, 25)
ESTATE_FN(estate_dS, 26)
ESTATE_FN(estate_aaS, 27)
ESTATE_FN(estate_dssS, 28)
ESTATE_FN(estate_ddssS, 29)
ESTATE_FN(estate_sF, 30)
ESTATE_FN(estate_sCl, 31)
ESTATE_FN(estate_sBr, 32)
ESTATE_FN(estate_sI, 33)

#define REGISTER_ESTATE(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_COUNTS; \
    def.value_type = DESC_VALUE_INT; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_estate(void) {
    /* Carbon types */
    REGISTER_ESTATE("EState_ssCH3", "sCH3 methyl (legacy name)", estate_ssCH3);
    REGISTER_ESTATE("EState_ssCH2", "sp3 CH2 (methylene)", estate_ssCH2);
    REGISTER_ESTATE("EState_sssCH", "sp3 CH (methine)", estate_sssCH);
    REGISTER_ESTATE("EState_ssssC", "sp3 quaternary C", estate_ssssC);
    REGISTER_ESTATE("EState_dCH2", "sp2 =CH2 (terminal alkene)", estate_dCH2);
    REGISTER_ESTATE("EState_dsCH", "sp2 =CH- (internal alkene)", estate_dsCH);
    REGISTER_ESTATE("EState_dssC", "sp2 =C< (substituted)", estate_dssC);
    REGISTER_ESTATE("EState_aaCH", "aromatic CH", estate_aaCH);
    REGISTER_ESTATE("EState_aasC", "aromatic C-R", estate_aasC);
    REGISTER_ESTATE("EState_tCH", "sp CH (alkyne)", estate_tCH);
    REGISTER_ESTATE("EState_tsC", "sp C (internal alkyne)", estate_tsC);

    /* Nitrogen types */
    REGISTER_ESTATE("EState_sNH3", "sp3 NH3+ (charged)", estate_sNH3);
    REGISTER_ESTATE("EState_sNH2", "sNH2 nitrogen", estate_sNH2);
    REGISTER_ESTATE("EState_ssNH", "ssNH nitrogen", estate_ssNH);
    REGISTER_ESTATE("EState_sssN", "sssN nitrogen", estate_sssN);
    REGISTER_ESTATE("EState_dNH", "sp2 =NH (imine)", estate_dNH);
    REGISTER_ESTATE("EState_dsN", "sp2 =N- (imine)", estate_dsN);
    REGISTER_ESTATE("EState_aaNH", "aromatic NH (pyrrole)", estate_aaNH);
    REGISTER_ESTATE("EState_aaN", "aromatic N (pyridine)", estate_aaN);
    REGISTER_ESTATE("EState_tN", "sp N (nitrile)", estate_tN);

    /* Oxygen types */
    REGISTER_ESTATE("EState_sOH", "-OH (hydroxyl)", estate_sOH);
    REGISTER_ESTATE("EState_ssO", "-O- (ether)", estate_ssO);
    REGISTER_ESTATE("EState_dO", "=O (carbonyl)", estate_dO);
    REGISTER_ESTATE("EState_aaO", "aromatic O (furan)", estate_aaO);

    /* Sulfur types */
    REGISTER_ESTATE("EState_sSH", "-SH (thiol)", estate_sSH);
    REGISTER_ESTATE("EState_ssS", "-S- (thioether)", estate_ssS);
    REGISTER_ESTATE("EState_dS", "=S (thione)", estate_dS);
    REGISTER_ESTATE("EState_aaS", "aromatic S (thiophene)", estate_aaS);
    REGISTER_ESTATE("EState_dssS", "sulfoxide S", estate_dssS);
    REGISTER_ESTATE("EState_ddssS", "sulfone S", estate_ddssS);

    /* Halogen types */
    REGISTER_ESTATE("EState_sF", "fluorine", estate_sF);
    REGISTER_ESTATE("EState_sCl", "chlorine", estate_sCl);
    REGISTER_ESTATE("EState_sBr", "bromine", estate_sBr);
    REGISTER_ESTATE("EState_sI", "iodine", estate_sI);
}
