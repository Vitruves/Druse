#ifndef CCHEM_DESCRIPTOR_CHARGES_H
#define CCHEM_DESCRIPTOR_CHARGES_H

#include "cchem/canonicalizer/molecule.h"

/* Per-atom PEOE charges, excluding the charge on implicit hydrogens.
 * Thread-local storage valid until the next calculation on this thread. */
const double* gasteiger_charges(const molecule_t* mol);

/* Per-atom charge of each implicit hydrogen attached to atom i (0 if none).
 * Populated alongside gasteiger_charges(mol) at zero extra cost. */
const double* gasteiger_h_charges(const molecule_t* mol);

#endif
