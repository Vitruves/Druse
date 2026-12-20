#ifndef CCHEM_DESCRIPTOR_DISTANCES_H
#define CCHEM_DESCRIPTOR_DISTANCES_H

#include "cchem/utils/descriptors.h"

#define MAX_DIST 8

/* Queue of heavy atoms within a bond radius, with the origin first.
 * Supply mol->num_atoms zeroed entries. Reuse for distinct origins. */
typedef struct {
    int atom, distance, stamp;
} neighbor_t;
int heavy_neighborhood(const molecule_t* mol, int start, int radius, neighbor_t* work);
/* Multi-source BFS for distances to a feature spanning several atoms.
 * The sources must be distinct. Supply a fresh positive stamp per call. */
int heavy_neighborhood_from(const molecule_t* mol, const int* sources, int count,
                            int stamp, int radius, neighbor_t* work);

/* Atom type classification */
typedef enum {
    ATYPE_C = 0,
    ATYPE_N = 1,
    ATYPE_O = 2,
    ATYPE_S = 3,
    ATYPE_HAL = 4,
    ATYPE_OTHER = 5,
    NUM_ATYPES = 6
} atom_type_t;

/* Accumulated from shortest paths in the hydrogen-suppressed graph. */
typedef struct {
    int64_t wiener, linear_wiener, chargeable_path_sum;
    double hyper_wiener, average, schultz, gutman, balaban;
    int diameter, radius, components, girth;
    int64_t connected_pairs;
    int wiener_polarity;
    double harary, eccentric_connectivity, szeged, mostar, vertex_pi;
    double distance_information, distance_entropy;
    double mean_eccentricity, mean_closeness;
    double mean_betweenness, max_betweenness, polar_betweenness;
    int pairs[NUM_ATYPES][NUM_ATYPES][MAX_DIST];
    double hydrogen_hetero_estate;
    double estate[MAX_ATOMS];
    uint16_t eccentricity[MAX_ATOMS];  /* Heavy atoms only */
} distance_stats_t;

/* Thread-local, valid until the next calculation on the current thread. */
const distance_stats_t* distance_stats(const molecule_t* mol);

/* Symmetry classes from sorted bond-order-weighted distances (Bertz). */
bool weighted_distance_classes(const molecule_t* mol, int* classes);
cchem_status_t descriptor_bertz(const molecule_t* mol, descriptor_value_t* value);

#endif
