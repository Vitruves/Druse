#ifndef CCHEM_CRIPPEN_H
#define CCHEM_CRIPPEN_H

#include "cchem/canonicalizer/molecule.h"

/* In order of the Wildman-Crippen fragments, with element fallbacks. */
typedef enum {
    WC_C1, WC_C2, WC_C3, WC_C4, WC_C5, WC_C6, WC_C7, WC_C8,
    WC_C9, WC_C10, WC_C11, WC_C12, WC_C13, WC_C14, WC_C15, WC_C16,
    WC_C17, WC_C18, WC_C19, WC_C20, WC_C21, WC_C22, WC_C23, WC_C24,
    WC_C25, WC_C26, WC_C27, WC_CS, WC_H1, WC_H2, WC_H3, WC_H4,
    WC_HS, WC_N1, WC_N2, WC_N3, WC_N4, WC_N5, WC_N6, WC_N7,
    WC_N8, WC_N9, WC_N10, WC_N11, WC_N12, WC_N13, WC_N14, WC_NS,
    WC_O1, WC_O2, WC_O3, WC_O4, WC_O5, WC_O6, WC_O12, WC_O7,
    WC_O8, WC_O9, WC_O10, WC_O11, WC_OS, WC_F, WC_Cl, WC_Br,
    WC_I, WC_Hal, WC_P, WC_S2, WC_S1, WC_S3, WC_Me1, WC_Me2,
    WC_Other,
    WC_NUM_TYPES
} wc_type_t;

typedef struct {
    double logp, mr;
} wc_contribution_t;

extern const wc_contribution_t wc_contributions[WC_NUM_TYPES];
wc_type_t wc_atom_type(const molecule_t* mol, const atom_t* atom);
wc_type_t wc_hydrogen_type(const molecule_t* mol, const atom_t* parent);
wc_contribution_t wc_total(const molecule_t* mol);

#endif
