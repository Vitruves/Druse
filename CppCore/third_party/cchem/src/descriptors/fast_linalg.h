#ifndef CCHEM_DESCRIPTOR_FAST_LINALG_H
#define CCHEM_DESCRIPTOR_FAST_LINALG_H

#include <stdbool.h>
#include <stdint.h>
#include "cchem/utils/descriptors.h"
#include "spectrum.h"

/* ============================================================================
 * Shared Thread-Local Heavy-Atom Graph, BFS & Spectral Cache
 * Eliminates redundant heavy-atom indexing, BFS all-pairs distances, and
 * duplicate A / D / Barysz-DzZ eigensolves across descriptor modules within
 * the same batch generation.
 * ============================================================================ */

typedef struct {
    int n;              /* Heavy atom count */
    int num_atoms;      /* Total atoms in mol */
    int heavy_edges;    /* Heavy-heavy bond count */
    bool has_dummy;     /* An attachment vertex has no elemental weights. */

    int* a2h;           /* [num_atoms] atom -> heavy index (-1 for H) */
    int* h2a;           /* [n] heavy index -> atom index */
    int* deg;           /* [n] heavy degree */

    /* Compact CSR heavy-atom adjacency list */
    int* adj_off;       /* [n + 1] */
    int* adj_to;        /* [2 * heavy_edges] heavy neighbor index */
    double* adj_bo;     /* [2 * heavy_edges] Kekule-invariant bond order */

    /* Connected components of heavy graph */
    int num_comps;
    int* comp_id;       /* [n] component index */
    int* comp_off;      /* [num_comps + 1] */
    int* comp_nodes;    /* [n] heavy indices grouped by component */

    /* Lazy all-pairs unweighted shortest-path distances (-1 if unreachable) */
    bool bfs_done;
    int16_t* dist;      /* [n * n] */

    /* Undirected simple paths of orders 0..8, shared by PathCount and MPC. */
    bool paths_done;
    int64_t paths[9];
    double weighted_paths[9];
    bool cycles[7];     /* Existence of simple cycles of lengths 3..6 */

    /* Lazy shared Adjacency A eigenvalues (ascending) & leading eigenvector */
    bool adj_eig_done;
    bool adj_eig_ok;
    double* adj_eig;    /* [n] */
    bool adj_vec_done;
    bool adj_vec_ok;
    double* adj_vec;    /* [n] */

    /* Lazy shared Distance D eigenvalues (ascending) & leading eigenvector */
    bool dist_eig_done;
    bool dist_eig_ok;
    double* dist_eig;   /* [n] */
    bool dist_vec_done;
    bool dist_vec_ok;
    double* dist_vec;   /* [n] */

    /* Lazy shared Barysz DzZ matrix, eigenvalues (ascending) & leading eigenvector */
    bool dzz_mat_done;
    double* dzz_mat;    /* [n * n] */
    bool dzz_eig_done;
    bool dzz_eig_ok;
    double* dzz_eig;    /* [n] */
    bool dzz_vec_done;
    bool dzz_vec_ok;
    double* dzz_vec;    /* [n] */
} fast_graph_t;

/* Return thread-local shared heavy-atom graph for (mol, current batch token). */
fast_graph_t* fast_graph_get(const molecule_t* mol);

/* Ensure unweighted BFS all-pairs distance matrix g->dist [n * n] is computed. */
bool fast_graph_ensure_bfs(fast_graph_t* g);

/* Ensure g->dist [n * n] storage is allocated so another module (distances.c)
 * can populate it during its own Brandes BFS and set g->bfs_done = true. */
int16_t* fast_graph_alloc_bfs(fast_graph_t* g);

/* Implemented with the walk counters. False means enumeration was incomplete. */
bool fast_graph_ensure_paths(fast_graph_t* g);

/* Ensure Adjacency A eigenvalues / leading eigenvector are computed. */
bool fast_graph_ensure_adj_eig(fast_graph_t* g);
bool fast_graph_ensure_adj_vec(fast_graph_t* g);

/* Ensure Distance D eigenvalues / leading eigenvector are computed. */
bool fast_graph_ensure_dist_eig(fast_graph_t* g);
bool fast_graph_ensure_dist_vec(fast_graph_t* g);

/* Barysz weights use scale[i] = property(carbon) / property(i). */
void fast_graph_barysz(const fast_graph_t* g, const double* scale, double* matrix);

/* Ensure Barysz DzZ matrix / eigenvalues / leading eigenvector are computed. */
bool fast_graph_ensure_dzz_mat(const molecule_t* mol, fast_graph_t* g);
bool fast_graph_ensure_dzz_eig(const molecule_t* mol, fast_graph_t* g);
bool fast_graph_ensure_dzz_vec(const molecule_t* mol, fast_graph_t* g);

/* Solve (DzZ, D) simultaneously via 2-lane SoA NEON Householder (also caches
 * leading eigenvectors for both). Ideal in batch mode when both are needed. */
bool fast_graph_ensure_dzz_and_dist_eig(const molecule_t* mol, fast_graph_t* g);

/* Solve (A, L) simultaneously via 2-lane SoA NEON Householder on connected
 * graphs (g->num_comps == 1), caching g->adj_eig and writing L eigenvalues
 * (ascending) to lap_eig_out[0..g->n-1]. */
bool fast_graph_ensure_adj_and_lap_eig(fast_graph_t* g, double* lap_eig_out);

/* ============================================================================
 * SIMD-Accelerated (ARM NEON) Dense Linear Algebra & Shortest-Path Kernels
 * ============================================================================ */

/* Symmetric eigenvalues (ascending) via NEON-vectorized Householder + DSTERF QL.
 * Reads upper triangle of `a`, overwrites `a` with scratch. */
cchem_status_t fast_symmetric_eigenvalues(double* a, int n, double* d);

/* Lower triangle in, orthonormal eigenvectors in columns out. Values
 * are sorted ascending. Both values and work must have n elements. */
bool fast_symmetric_eigenvectors(double* matrix, int n, double* values, double* work);

/* Top-3 and bottom-3 symmetric eigenvalues [hi1, hi2, hi3, lo1, lo2, lo3]
 * via NEON Householder + 6-way NEON division-free Sturm bisection.
 * Ranks >= n are set to 0.0. Reads upper triangle of `a`, overwrites `a`. */
cchem_status_t fast_symmetric_extrema6(double* a, int n, double out6[6]);

/* Solve two independent n x n symmetric eigenvalue problems simultaneously
 * using 2-lane SoA NEON Householder + DSTERF QL. */
cchem_status_t fast_symmetric_eigenvalues_pair(const double* a0, const double* a1,
                                               int n, double* d0, double* d1);

/* Top-3 and bottom-3 eigenvalues [hi1..3, lo1..3] for two independent n x n
 * symmetric matrices simultaneously (2-lane SoA NEON Householder + 6-way Sturm). */
cchem_status_t fast_symmetric_extrema6_pair(const double* a0, const double* a1,
                                            int n, double out0[6], double out1[6]);

/* Top-3 and bottom-3 eigenvalues [hi1..3, lo1..3] for FOUR BCUT matrices sharing
 * the same off-diagonal `base` [n x n] and distinct diagonals d0..d3 [n], using
 * 4-lane Quad-SoA NEON Householder + division-free power-of-2 NEON Sturm. */
cchem_status_t fast_bcut_quad_extrema6(const double* base,
                                       const double* d0, const double* d1,
                                       const double* d2, const double* d3,
                                       int n,
                                       double out0[6], double out1[6],
                                       double out2[6], double out3[6]);

/* Branchless NEON-vectorized Floyd-Warshall all-pairs shortest paths in-place.
 * Initialize unreachable entries to >= 1e17 and diagonal to 0.0. */
void fast_floyd_warshall(double* d, int n);

/* 4-row-blocked 8-wide int16x8_t NEON Floyd-Warshall for small integer weights
 * (e.g., Balaban J weights 2..6). Initialize unreachable entries to >= 15000. */
void fast_floyd_warshall_i16(int16_t* d, int n);

/* NEON-vectorized Cholesky factorization A = L * L^T (lower triangle in-place). */
bool fast_cholesky_factor(double* a, int n);

/* Solve (L * L^T) x = rhs given lower Cholesky factor L. */
void fast_cholesky_solve(const double* l, int n, const double* rhs, double* x);

/* Leading unit eigenvector of a nonnegative (or shifted-nonnegative) symmetric
 * matrix via NEON-vectorized shifted power iteration. */
bool fast_power_leading_eigenvector(const double* mat, int n, double* vec);

#endif
