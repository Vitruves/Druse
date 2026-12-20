#ifndef CCHEM_DESCRIPTOR_SPECTRUM_H
#define CCHEM_DESCRIPTOR_SPECTRUM_H

#include "cchem/utils/descriptors.h"

/* Limit dense O(n^2) scratch to 8 MiB per worker. */
#define MAX_SPECTRUM_ATOMS 1024

/* Replace a symmetric row-major matrix with scratch. Return its n
 * eigenvalues in ascending order. Only the upper triangle is read. */
cchem_status_t symmetric_eigenvalues(double* matrix, int n, double* eigenvalues);

/* Indices derived from the same hydrogen-suppressed adjacency and
 * Laplacian spectra as GraphEnergy and AlgebraicConnectivity. */
typedef struct {
    double estrada, laplacian_energy, kirchhoff, log_trees, gap, bipartivity;
} spectral_indices_t;

const spectral_indices_t* spectral_indices(const molecule_t* mol);

#endif
