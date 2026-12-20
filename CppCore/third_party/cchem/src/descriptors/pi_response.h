#ifndef CCHEM_PI_RESPONSE_H
#define CCHEM_PI_RESPONSE_H

#include "cchem/utils/descriptors.h"

/* A connected pi system with eigenvectors in columns. The maps are borrowed
 * from the Hamiltonian builder for the duration of pi_response_add. */
typedef struct {
    int n, electrons;
    const int* component;     /* local orbital site -> pi index */
    const int* atom;          /* pi index -> molecule atom */
    const int* pi;            /* molecule atom -> pi index, or -1 */
    const int* local;         /* pi index in this component -> local site */
    const int* npi;           /* neutral reference population per pi index */
    const double* energies;
    const double* vectors;
} pi_component_t;

typedef struct pi_response pi_response_t;
cchem_status_t huckel_projections(const molecule_t* mol, pi_response_t* result);
void pi_response_add(pi_response_t* result, const molecule_t* mol,
                     const pi_component_t* component, double* work);

#endif
