// SPDX-License-Identifier: Apache-2.0
#ifndef DRUS_ML1_H
#define DRUS_ML1_H
#include "ShaderTypes.h"

// Changing the meaning or order of an input requires a new schema and weights.
#define DRUS_ML1_SCHEMA 2
#define DRUS_ML1_FEATURES 96
#define DRUS_ML1_HIDDEN 64

struct DrusML1Topology {
    simd_uint4 neighbors;    // Directly bonded ligand heavy atoms.
    simd_uint4 excluded;     // Self and atoms at most three bonds away.
    uint32_t element;
    uint32_t degree;
    uint32_t unsaturated;
    uint32_t aromatic;
};

#endif
