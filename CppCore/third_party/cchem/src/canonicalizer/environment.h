#ifndef CCHEM_ENVIRONMENT_H
#define CCHEM_ENVIRONMENT_H

#include "cchem/canonicalizer/molecule.h"

/* Classify a bond in the hydrogen-suppressed graph. Directional marks
 * on a single bond carry stereo information, not a different order. */
static inline bond_type_t heavy_bond_type(const molecule_t* mol, const bond_t* bond) {
    if (mol->atoms[bond->atom1].element == ELEM_H ||
        mol->atoms[bond->atom2].element == ELEM_H) return BOND_NONE;
    return bond->aromatic ? BOND_AROMATIC : bond_base_type(bond->type);
}

/* Return the number of atoms in rings and linkers (degree >= 2).
 * A directly double-bonded exocyclic atom has degree 1, all other
 * removed atoms have degree 0. Both arrays have num_atoms entries. */
int molecule_scaffold_degrees(const molecule_t* mol, int* degree, int* queue);

/* Stable heavy-atom neighborhood classes. Output has mol->num_atoms
 * entries indexed by original atom number. Returns the number of heavy
 * classes or a negative status. Ignores tetrahedral and alkene labels. */
int environment_classes(const molecule_t* mol, uint64_t* classes);
/* Refine with extra site labels. Zero keeps a site's ordinary seed. */
int environment_classes_tagged(const molecule_t* mol, uint64_t* classes,
                               const uint64_t* tags);

/* Expand one caller-supplied label per heavy atom using the same
 * bond-aware circular neighborhoods and output order for both seeds. */
int environment_fingerprint(const molecule_t* mol, int radius, uint64_t* ids, size_t capacity,
                            uint64_t (*seed)(const molecule_t*, int));

#endif
