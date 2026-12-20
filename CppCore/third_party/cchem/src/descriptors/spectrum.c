/* Symmetric eigenvalues for BCUT, adjacency and graph Laplacian.
 * Delegates to ARM NEON SIMD-accelerated Householder + implicit-shift QL
 * in fast_linalg.c (with portable scalar fallback on non-ARM targets). */
#include "spectrum.h"
#include "fast_linalg.h"

cchem_status_t symmetric_eigenvalues(double* a, int n, double* d) {
    return fast_symmetric_eigenvalues(a, n, d);
}
