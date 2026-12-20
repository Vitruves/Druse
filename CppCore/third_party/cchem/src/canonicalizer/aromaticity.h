#ifndef CCHEM_DONOR_MATCHING_H
#define CCHEM_DONOR_MATCHING_H

#include "cchem/canonicalizer/molecule.h"

/* Localize a subset of a conjugated system without modifying the
 * molecule. Paired atom indices or -1 in the mol->num_atoms outputs. */
cchem_status_t aromatic_matching(const molecule_t* mol, const bool* retained, int* mates);

/* Number of localized aromatic C=C bonds for the ETA saturation step. */
int aromatic_carbon_pairs(const molecule_t* mol);

#endif
