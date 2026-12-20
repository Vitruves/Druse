/**
 * @file canon_internal.h
 * @brief Internal canonicalization helpers shared across canonicalizer and splitter
 */

#ifndef CCHEM_CANON_INTERNAL_H
#define CCHEM_CANON_INTERNAL_H

#include "cchem/canonicalizer/canon.h"
#include "cchem/canonicalizer/smiles_writer.h"

/* Compute collision-free canonical atom ranks (mol->atoms[i].canon_rank)
 * and canonical atom order (mol->canon_order) using 1-WL partition refinement,
 * stereo-aware refinement, and iterative symmetry tie-breaking.
 * Optionally fills sym_classes[0..n-1] with pre-tiebreak symmetry class IDs. */
cchem_status_t canon_rank_atoms_internal(molecule_t* mol,
                                         const canon_options_t* options,
                                         int* sym_classes);

/* Canonicalize mol in place and return canonical SMILES (avoids molecule_clone). */
char* molecule_canonicalize_inplace_to_smiles(molecule_t* mol,
                                              const canon_options_t* options);

/* Write SMILES using optional pre-tiebreak symmetry classes for canonical E/Z. */
char* molecule_to_smiles_with_sym(const molecule_t* mol,
                                  const smiles_output_options_t* options,
                                  const int* sym_classes);

#endif /* CCHEM_CANON_INTERNAL_H */
