// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0
#pragma once

#define DG_MAX_ATOMS 128u

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

struct DGParams {
    uint32_t atoms;
    uint32_t distCount;
    uint32_t chiralCount;
    uint32_t stage1Iters;
    uint32_t stage2Iters;
    uint32_t numConfs;
    uint32_t baseSeed;
    float    initRadius;
};

// Squared distance bound between atom i and atom j: lo2 <= |x_i - x_j|^2 <= hi2
struct DGDistBound {
    uint16_t i;
    uint16_t j;
    float    lo2;
    float    hi2;
    float    weight;
};

// Signed tetrahedral volume constraint on (a, b, c, d):
// V = dot(x_a - x_d, cross(x_b - x_d, x_c - x_d)) in [loVol, hiVol].
// Used for both tetrahedral chirality (loVol > 0 or hiVol < 0) and sp2/aromatic planarity ([-0.02, +0.02]).
struct DGChiralBound {
    uint16_t a;
    uint16_t b;
    uint16_t c;
    uint16_t d;
    float    loVol;
    float    hiVol;
    float    weight;
    float    _pad0;
};
