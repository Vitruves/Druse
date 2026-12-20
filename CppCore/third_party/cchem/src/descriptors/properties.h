#ifndef CCHEM_DESCRIPTOR_PROPERTIES_H
#define CCHEM_DESCRIPTOR_PROPERTIES_H

#include "cchem/canonicalizer/atom.h"

/* Fixed elemental weights, independent of atom environment. Masses are
 * isotope dependent and must instead come from atom_mass(). */
typedef struct {
    double en, sanderson;            /* Pauling, Sanderson */
    double rcov, vdw;                /* Covalent radius (Å), vdW volume (Å³) */
    double polz, ie, ea;             /* Polarizability (Å³), IE and EA (eV) */
    double mcgowan;                  /* McGowan atomic increment (cm³/mol) */
    int8_t ox, val, group;           /* Maximum oxidation, outer electrons, group */
    uint8_t flags;
} elem_props_t;

#define ELEM_FLAG_HALOGEN   0x01
#define ELEM_FLAG_HETERO    0x02
#define ELEM_FLAG_HEAVY_Z   0x04
#define ELEM_FLAG_METALLOID 0x08

extern const elem_props_t element_properties[ELEM_Og + 1];

static inline const elem_props_t* get_elem_props(element_t elem) {
    return &element_properties[elem >= ELEM_H && elem <= ELEM_Og ? elem : ELEM_UNKNOWN];
}

#endif
