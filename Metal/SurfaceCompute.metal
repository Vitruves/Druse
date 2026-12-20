// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

// ============================================================================
// MARK: - Surface Compute Types
// ============================================================================

struct SurfaceVertex {
    packed_float3 position;
    packed_float3 normal;
    float4        color;
};

struct SurfaceAtom {
    packed_float3 position;
    float         vdwRadius;
    float         charge;
    uint          atomicNum;
    uint          flags;
    float         hydrophobicity;
};

#define SURFACE_ATOM_FLAG_DONOR       (1u << 0)
#define SURFACE_ATOM_FLAG_ACCEPTOR    (1u << 1)
#define SURFACE_ATOM_FLAG_AROMATIC    (1u << 2)
#define SURFACE_ATOM_FLAG_POSITIVE    (1u << 3)
#define SURFACE_ATOM_FLAG_NEGATIVE    (1u << 4)
#define SURFACE_ATOM_FLAG_HYDROPHOBIC (1u << 5)

struct SurfaceGridParams {
    packed_float3 origin;
    float         spacing;
    uint3         dims;       // nx, ny, nz
    uint          totalPoints;
    float         isovalue;
    uint          numAtoms;
    uint          maxVertices;
    uint          maxIndices;
    float         probeRadius; // 1.4 Angstroms for water
    float         _pad0;
    float         _pad1;
    float         _pad2;
};

// ============================================================================
// MARK: - Marching Cubes Lookup Tables
// ============================================================================

// Edge table: for each of 256 cube configurations, bitmask of which edges are intersected
constant uint edgeTable[256] = {
    0x0  , 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
    0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x099, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
    0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x033, 0x13a, 0x636, 0x73f, 0x435, 0x53c,
    0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0x0aa, 0x7a6, 0x6af, 0x5a5, 0x4ac,
    0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x066, 0x16f, 0x265, 0x36c,
    0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0x0ff, 0x3f5, 0x2fc,
    0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x055, 0x15c,
    0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0x0cc,
    0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
    0x0cc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
    0x15c, 0x055, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
    0x2fc, 0x3f5, 0x0ff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
    0x36c, 0x265, 0x16f, 0x066, 0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
    0x4ac, 0x5a5, 0x6af, 0x7a6, 0x0aa, 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
    0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x033, 0x339, 0x230,
    0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c,
    0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x099, 0x190,
    0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c,
    0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x000
};

// Triangle table: for each of 256 cube configurations, list of edge triplets forming triangles.
// -1 terminates the list. Maximum 5 triangles (15 edges) per configuration.
constant int triTable[256][16] = {
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  1,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  8,  3,  9,  8,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  3,  1,  2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 9,  2, 10,  0,  2,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 2,  8,  3,  2, 10,  8, 10,  9,  8, -1, -1, -1, -1, -1, -1, -1},
    { 3, 11,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0, 11,  2,  8, 11,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  9,  0,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1, 11,  2,  1,  9, 11,  9,  8, 11, -1, -1, -1, -1, -1, -1, -1},
    { 3, 10,  1, 11, 10,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0, 10,  1,  0,  8, 10,  8, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    { 3,  9,  0,  3, 11,  9, 11, 10,  9, -1, -1, -1, -1, -1, -1, -1},
    { 9,  8, 10, 10,  8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4,  7,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4,  3,  0,  7,  3,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  1,  9,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4,  1,  9,  4,  7,  1,  7,  3,  1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2, 10,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 3,  4,  7,  3,  0,  4,  1,  2, 10, -1, -1, -1, -1, -1, -1, -1},
    { 9,  2, 10,  9,  0,  2,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1},
    { 2, 10,  9,  2,  9,  7,  2,  7,  3,  7,  9,  4, -1, -1, -1, -1},
    { 8,  4,  7,  3, 11,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11,  4,  7, 11,  2,  4,  2,  0,  4, -1, -1, -1, -1, -1, -1, -1},
    { 9,  0,  1,  8,  4,  7,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1},
    { 4,  7, 11,  9,  4, 11,  9, 11,  2,  9,  2,  1, -1, -1, -1, -1},
    { 3, 10,  1,  3, 11, 10,  7,  8,  4, -1, -1, -1, -1, -1, -1, -1},
    { 1, 11, 10,  1,  4, 11,  1,  0,  4,  7, 11,  4, -1, -1, -1, -1},
    { 4,  7,  8,  9,  0, 11,  9, 11, 10, 11,  0,  3, -1, -1, -1, -1},
    { 4,  7, 11,  4, 11,  9,  9, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    { 9,  5,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 9,  5,  4,  0,  8,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  5,  4,  1,  5,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 8,  5,  4,  8,  3,  5,  3,  1,  5, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2, 10,  9,  5,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 3,  0,  8,  1,  2, 10,  4,  9,  5, -1, -1, -1, -1, -1, -1, -1},
    { 5,  2, 10,  5,  4,  2,  4,  0,  2, -1, -1, -1, -1, -1, -1, -1},
    { 2, 10,  5,  3,  2,  5,  3,  5,  4,  3,  4,  8, -1, -1, -1, -1},
    { 9,  5,  4,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0, 11,  2,  0,  8, 11,  4,  9,  5, -1, -1, -1, -1, -1, -1, -1},
    { 0,  5,  4,  0,  1,  5,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1},
    { 2,  1,  5,  2,  5,  8,  2,  8, 11,  4,  8,  5, -1, -1, -1, -1},
    {10,  3, 11, 10,  1,  3,  9,  5,  4, -1, -1, -1, -1, -1, -1, -1},
    { 4,  9,  5,  0,  8,  1,  8, 10,  1,  8, 11, 10, -1, -1, -1, -1},
    { 5,  4,  0,  5,  0, 11,  5, 11, 10, 11,  0,  3, -1, -1, -1, -1},
    { 5,  4,  8,  5,  8, 10, 10,  8, 11, -1, -1, -1, -1, -1, -1, -1},
    { 9,  7,  8,  5,  7,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 9,  3,  0,  9,  5,  3,  5,  7,  3, -1, -1, -1, -1, -1, -1, -1},
    { 0,  7,  8,  0,  1,  7,  1,  5,  7, -1, -1, -1, -1, -1, -1, -1},
    { 1,  5,  3,  3,  5,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 9,  7,  8,  9,  5,  7, 10,  1,  2, -1, -1, -1, -1, -1, -1, -1},
    {10,  1,  2,  9,  5,  0,  5,  3,  0,  5,  7,  3, -1, -1, -1, -1},
    { 8,  0,  2,  8,  2,  5,  8,  5,  7, 10,  5,  2, -1, -1, -1, -1},
    { 2, 10,  5,  2,  5,  3,  3,  5,  7, -1, -1, -1, -1, -1, -1, -1},
    { 7,  9,  5,  7,  8,  9,  3, 11,  2, -1, -1, -1, -1, -1, -1, -1},
    { 9,  5,  7,  9,  7,  2,  9,  2,  0,  2,  7, 11, -1, -1, -1, -1},
    { 2,  3, 11,  0,  1,  8,  1,  7,  8,  1,  5,  7, -1, -1, -1, -1},
    {11,  2,  1, 11,  1,  7,  7,  1,  5, -1, -1, -1, -1, -1, -1, -1},
    { 9,  5,  8,  8,  5,  7, 10,  1,  3, 10,  3, 11, -1, -1, -1, -1},
    { 5,  7,  0,  5,  0,  9,  7, 11,  0,  1,  0, 10, 11, 10,  0, -1},
    {11, 10,  0, 11,  0,  3, 10,  5,  0,  8,  0,  7,  5,  7,  0, -1},
    {11, 10,  5,  7, 11,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10,  6,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  3,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 9,  0,  1,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  8,  3,  1,  9,  8,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1},
    { 1,  6,  5,  2,  6,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  6,  5,  1,  2,  6,  3,  0,  8, -1, -1, -1, -1, -1, -1, -1},
    { 9,  6,  5,  9,  0,  6,  0,  2,  6, -1, -1, -1, -1, -1, -1, -1},
    { 5,  9,  8,  5,  8,  2,  5,  2,  6,  3,  2,  8, -1, -1, -1, -1},
    { 2,  3, 11, 10,  6,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11,  0,  8, 11,  2,  0, 10,  6,  5, -1, -1, -1, -1, -1, -1, -1},
    { 0,  1,  9,  2,  3, 11,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1},
    { 5, 10,  6,  1,  9,  2,  9, 11,  2,  9,  8, 11, -1, -1, -1, -1},
    { 6,  3, 11,  6,  5,  3,  5,  1,  3, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8, 11,  0, 11,  5,  0,  5,  1,  5, 11,  6, -1, -1, -1, -1},
    { 3, 11,  6,  0,  3,  6,  0,  6,  5,  0,  5,  9, -1, -1, -1, -1},
    { 6,  5,  9,  6,  9, 11, 11,  9,  8, -1, -1, -1, -1, -1, -1, -1},
    { 5, 10,  6,  4,  7,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4,  3,  0,  4,  7,  3,  6,  5, 10, -1, -1, -1, -1, -1, -1, -1},
    { 1,  9,  0,  5, 10,  6,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1},
    {10,  6,  5,  1,  9,  7,  1,  7,  3,  7,  9,  4, -1, -1, -1, -1},
    { 6,  1,  2,  6,  5,  1,  4,  7,  8, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2,  5,  5,  2,  6,  3,  0,  4,  3,  4,  7, -1, -1, -1, -1},
    { 8,  4,  7,  9,  0,  5,  0,  6,  5,  0,  2,  6, -1, -1, -1, -1},
    { 7,  3,  9,  7,  9,  4,  3,  2,  9,  5,  9,  6,  2,  6,  9, -1},
    { 3, 11,  2,  7,  8,  4, 10,  6,  5, -1, -1, -1, -1, -1, -1, -1},
    { 5, 10,  6,  4,  7,  2,  4,  2,  0,  2,  7, 11, -1, -1, -1, -1},
    { 0,  1,  9,  4,  7,  8,  2,  3, 11,  5, 10,  6, -1, -1, -1, -1},
    { 9,  2,  1,  9, 11,  2,  9,  4, 11,  7, 11,  4,  5, 10,  6, -1},
    { 8,  4,  7,  3, 11,  5,  3,  5,  1,  5, 11,  6, -1, -1, -1, -1},
    { 5,  1, 11,  5, 11,  6,  1,  0, 11,  7, 11,  4,  0,  4, 11, -1},
    { 0,  5,  9,  0,  6,  5,  0,  3,  6, 11,  6,  3,  8,  4,  7, -1},
    { 6,  5,  9,  6,  9, 11,  4,  7,  9,  7, 11,  9, -1, -1, -1, -1},
    {10,  4,  9,  6,  4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4, 10,  6,  4,  9, 10,  0,  8,  3, -1, -1, -1, -1, -1, -1, -1},
    {10,  0,  1, 10,  6,  0,  6,  4,  0, -1, -1, -1, -1, -1, -1, -1},
    { 8,  3,  1,  8,  1,  6,  8,  6,  4,  6,  1, 10, -1, -1, -1, -1},
    { 1,  4,  9,  1,  2,  4,  2,  6,  4, -1, -1, -1, -1, -1, -1, -1},
    { 3,  0,  8,  1,  2,  9,  2,  4,  9,  2,  6,  4, -1, -1, -1, -1},
    { 0,  2,  4,  4,  2,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 8,  3,  2,  8,  2,  4,  4,  2,  6, -1, -1, -1, -1, -1, -1, -1},
    {10,  4,  9, 10,  6,  4, 11,  2,  3, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  2,  2,  8, 11,  4,  9, 10,  4, 10,  6, -1, -1, -1, -1},
    { 3, 11,  2,  0,  1,  6,  0,  6,  4,  6,  1, 10, -1, -1, -1, -1},
    { 6,  4,  1,  6,  1, 10,  4,  8,  1,  2,  1, 11,  8, 11,  1, -1},
    { 9,  6,  4,  9,  3,  6,  9,  1,  3, 11,  6,  3, -1, -1, -1, -1},
    { 8, 11,  1,  8,  1,  0, 11,  6,  1,  9,  1,  4,  6,  4,  1, -1},
    { 3, 11,  6,  3,  6,  0,  0,  6,  4, -1, -1, -1, -1, -1, -1, -1},
    { 6,  4,  8, 11,  6,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 7, 10,  6,  7,  8, 10,  8,  9, 10, -1, -1, -1, -1, -1, -1, -1},
    { 0,  7,  3,  0, 10,  7,  0,  9, 10,  6,  7, 10, -1, -1, -1, -1},
    {10,  6,  7,  1, 10,  7,  1,  7,  8,  1,  8,  0, -1, -1, -1, -1},
    {10,  6,  7, 10,  7,  1,  1,  7,  3, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2,  6,  1,  6,  8,  1,  8,  9,  8,  6,  7, -1, -1, -1, -1},
    { 2,  6,  9,  2,  9,  1,  6,  7,  9,  0,  9,  3,  7,  3,  9, -1},
    { 7,  8,  0,  7,  0,  6,  6,  0,  2, -1, -1, -1, -1, -1, -1, -1},
    { 7,  3,  2,  6,  7,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 2,  3, 11, 10,  6,  8, 10,  8,  9,  8,  6,  7, -1, -1, -1, -1},
    { 2,  0,  7,  2,  7, 11,  0,  9,  7,  6,  7, 10,  9, 10,  7, -1},
    { 1,  8,  0,  1,  7,  8,  1, 10,  7,  6,  7, 10,  2,  3, 11, -1},
    {11,  2,  1, 11,  1,  7, 10,  6,  1,  6,  7,  1, -1, -1, -1, -1},
    { 8,  9,  6,  8,  6,  7,  9,  1,  6, 11,  6,  3,  1,  3,  6, -1},
    { 0,  9,  1, 11,  6,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 7,  8,  0,  7,  0,  6,  3, 11,  0, 11,  6,  0, -1, -1, -1, -1},
    { 7, 11,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 7,  6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 3,  0,  8, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  1,  9, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 8,  1,  9,  8,  3,  1, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1},
    {10,  1,  2,  6, 11,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2, 10,  3,  0,  8,  6, 11,  7, -1, -1, -1, -1, -1, -1, -1},
    { 2,  9,  0,  2, 10,  9,  6, 11,  7, -1, -1, -1, -1, -1, -1, -1},
    { 6, 11,  7,  2, 10,  3, 10,  8,  3, 10,  9,  8, -1, -1, -1, -1},
    { 7,  2,  3,  6,  2,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 7,  0,  8,  7,  6,  0,  6,  2,  0, -1, -1, -1, -1, -1, -1, -1},
    { 2,  7,  6,  2,  3,  7,  0,  1,  9, -1, -1, -1, -1, -1, -1, -1},
    { 1,  6,  2,  1,  8,  6,  1,  9,  8,  8,  7,  6, -1, -1, -1, -1},
    {10,  7,  6, 10,  1,  7,  1,  3,  7, -1, -1, -1, -1, -1, -1, -1},
    {10,  7,  6,  1,  7, 10,  1,  8,  7,  1,  0,  8, -1, -1, -1, -1},
    { 0,  3,  7,  0,  7, 10,  0, 10,  9,  6, 10,  7, -1, -1, -1, -1},
    { 7,  6, 10,  7, 10,  8,  8, 10,  9, -1, -1, -1, -1, -1, -1, -1},
    { 6,  8,  4, 11,  8,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 3,  6, 11,  3,  0,  6,  0,  4,  6, -1, -1, -1, -1, -1, -1, -1},
    { 8,  6, 11,  8,  4,  6,  9,  0,  1, -1, -1, -1, -1, -1, -1, -1},
    { 9,  4,  6,  9,  6,  3,  9,  3,  1, 11,  3,  6, -1, -1, -1, -1},
    { 6,  8,  4,  6, 11,  8,  2, 10,  1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2, 10,  3,  0, 11,  0,  6, 11,  0,  4,  6, -1, -1, -1, -1},
    { 4, 11,  8,  4,  6, 11,  0,  2,  9,  2, 10,  9, -1, -1, -1, -1},
    {10,  9,  3, 10,  3,  2,  9,  4,  3, 11,  3,  6,  4,  6,  3, -1},
    { 8,  2,  3,  8,  4,  2,  4,  6,  2, -1, -1, -1, -1, -1, -1, -1},
    { 0,  4,  2,  4,  6,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  9,  0,  2,  3,  4,  2,  4,  6,  4,  3,  8, -1, -1, -1, -1},
    { 1,  9,  4,  1,  4,  2,  2,  4,  6, -1, -1, -1, -1, -1, -1, -1},
    { 8,  1,  3,  8,  6,  1,  8,  4,  6,  6, 10,  1, -1, -1, -1, -1},
    {10,  1,  0, 10,  0,  6,  6,  0,  4, -1, -1, -1, -1, -1, -1, -1},
    { 4,  6,  3,  4,  3,  8,  6, 10,  3,  0,  3,  9, 10,  9,  3, -1},
    {10,  9,  4,  6, 10,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4,  9,  5,  7,  6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  3,  4,  9,  5, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1},
    { 5,  0,  1,  5,  4,  0,  7,  6, 11, -1, -1, -1, -1, -1, -1, -1},
    {11,  7,  6,  8,  3,  4,  3,  5,  4,  3,  1,  5, -1, -1, -1, -1},
    { 9,  5,  4, 10,  1,  2,  7,  6, 11, -1, -1, -1, -1, -1, -1, -1},
    { 6, 11,  7,  1,  2, 10,  0,  8,  3,  4,  9,  5, -1, -1, -1, -1},
    { 7,  6, 11,  5,  4, 10,  4,  2, 10,  4,  0,  2, -1, -1, -1, -1},
    { 3,  4,  8,  3,  5,  4,  3,  2,  5, 10,  5,  2, 11,  7,  6, -1},
    { 7,  2,  3,  7,  6,  2,  5,  4,  9, -1, -1, -1, -1, -1, -1, -1},
    { 9,  5,  4,  0,  8,  6,  0,  6,  2,  6,  8,  7, -1, -1, -1, -1},
    { 3,  6,  2,  3,  7,  6,  1,  5,  0,  5,  4,  0, -1, -1, -1, -1},
    { 6,  2,  8,  6,  8,  7,  2,  1,  8,  4,  8,  5,  1,  5,  8, -1},
    { 9,  5,  4, 10,  1,  6,  1,  7,  6,  1,  3,  7, -1, -1, -1, -1},
    { 1,  6, 10,  1,  7,  6,  1,  0,  7,  8,  7,  0,  9,  5,  4, -1},
    { 4,  0, 10,  4, 10,  5,  0,  3, 10,  6, 10,  7,  3,  7, 10, -1},
    { 7,  6, 10,  7, 10,  8,  5,  4, 10,  4,  8, 10, -1, -1, -1, -1},
    { 6,  9,  5,  6, 11,  9, 11,  8,  9, -1, -1, -1, -1, -1, -1, -1},
    { 3,  6, 11,  0,  6,  3,  0,  5,  6,  0,  9,  5, -1, -1, -1, -1},
    { 0, 11,  8,  0,  5, 11,  0,  1,  5,  5,  6, 11, -1, -1, -1, -1},
    { 6, 11,  3,  6,  3,  5,  5,  3,  1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2, 10,  9,  5, 11,  9, 11,  8, 11,  5,  6, -1, -1, -1, -1},
    { 0, 11,  3,  0,  6, 11,  0,  9,  6,  5,  6,  9,  1,  2, 10, -1},
    {11,  8,  5, 11,  5,  6,  8,  0,  5, 10,  5,  2,  0,  2,  5, -1},
    { 6, 11,  3,  6,  3,  5,  2, 10,  3, 10,  5,  3, -1, -1, -1, -1},
    { 5,  8,  9,  5,  2,  8,  5,  6,  2,  3,  8,  2, -1, -1, -1, -1},
    { 9,  5,  6,  9,  6,  0,  0,  6,  2, -1, -1, -1, -1, -1, -1, -1},
    { 1,  5,  8,  1,  8,  0,  5,  6,  8,  3,  8,  2,  6,  2,  8, -1},
    { 1,  5,  6,  2,  1,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  3,  6,  1,  6, 10,  3,  8,  6,  5,  6,  9,  8,  9,  6, -1},
    {10,  1,  0, 10,  0,  6,  9,  5,  0,  5,  6,  0, -1, -1, -1, -1},
    { 0,  3,  8,  5,  6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10,  5,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11,  5, 10,  7,  5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11,  5, 10, 11,  7,  5,  8,  3,  0, -1, -1, -1, -1, -1, -1, -1},
    { 5, 11,  7,  5, 10, 11,  1,  9,  0, -1, -1, -1, -1, -1, -1, -1},
    {10,  7,  5, 10, 11,  7,  9,  8,  1,  8,  3,  1, -1, -1, -1, -1},
    {11,  1,  2, 11,  7,  1,  7,  5,  1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  3,  1,  2,  7,  1,  7,  5,  7,  2, 11, -1, -1, -1, -1},
    { 9,  7,  5,  9,  2,  7,  9,  0,  2,  2, 11,  7, -1, -1, -1, -1},
    { 7,  5,  2,  7,  2, 11,  5,  9,  2,  3,  2,  8,  9,  8,  2, -1},
    { 2,  5, 10,  2,  3,  5,  3,  7,  5, -1, -1, -1, -1, -1, -1, -1},
    { 8,  2,  0,  8,  5,  2,  8,  7,  5, 10,  2,  5, -1, -1, -1, -1},
    { 9,  0,  1,  5, 10,  3,  5,  3,  7,  3, 10,  2, -1, -1, -1, -1},
    { 9,  8,  2,  9,  2,  1,  8,  7,  2, 10,  2,  5,  7,  5,  2, -1},
    { 1,  3,  5,  3,  7,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  7,  0,  7,  1,  1,  7,  5, -1, -1, -1, -1, -1, -1, -1},
    { 9,  0,  3,  9,  3,  5,  5,  3,  7, -1, -1, -1, -1, -1, -1, -1},
    { 9,  8,  7,  5,  9,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 5,  8,  4,  5, 10,  8, 10, 11,  8, -1, -1, -1, -1, -1, -1, -1},
    { 5,  0,  4,  5, 11,  0,  5, 10, 11, 11,  3,  0, -1, -1, -1, -1},
    { 0,  1,  9,  8,  4, 10,  8, 10, 11, 10,  4,  5, -1, -1, -1, -1},
    {10, 11,  4, 10,  4,  5, 11,  3,  4,  9,  4,  1,  3,  1,  4, -1},
    { 2,  5,  1,  2,  8,  5,  2, 11,  8,  4,  5,  8, -1, -1, -1, -1},
    { 0,  4, 11,  0, 11,  3,  4,  5, 11,  2, 11,  1,  5,  1, 11, -1},
    { 0,  2,  5,  0,  5,  9,  2, 11,  5,  4,  5,  8, 11,  8,  5, -1},
    { 9,  4,  5,  2, 11,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 2,  5, 10,  3,  5,  2,  3,  4,  5,  3,  8,  4, -1, -1, -1, -1},
    { 5, 10,  2,  5,  2,  4,  4,  2,  0, -1, -1, -1, -1, -1, -1, -1},
    { 3, 10,  2,  3,  5, 10,  3,  8,  5,  4,  5,  8,  0,  1,  9, -1},
    { 5, 10,  2,  5,  2,  4,  1,  9,  2,  9,  4,  2, -1, -1, -1, -1},
    { 8,  4,  5,  8,  5,  3,  3,  5,  1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  4,  5,  1,  0,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 8,  4,  5,  8,  5,  3,  9,  0,  5,  0,  3,  5, -1, -1, -1, -1},
    { 9,  4,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4, 11,  7,  4,  9, 11,  9, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    { 0,  8,  3,  4,  9,  7,  9, 11,  7,  9, 10, 11, -1, -1, -1, -1},
    { 1, 10, 11,  1, 11,  4,  1,  4,  0,  7,  4, 11, -1, -1, -1, -1},
    { 3,  1,  4,  3,  4,  8,  1, 10,  4,  7,  4, 11, 10, 11,  4, -1},
    { 4, 11,  7,  9, 11,  4,  9,  2, 11,  9,  1,  2, -1, -1, -1, -1},
    { 9,  7,  4,  9, 11,  7,  9,  1, 11,  2, 11,  1,  0,  8,  3, -1},
    {11,  7,  4,  11,  4,  2,  2,  4,  0, -1, -1, -1, -1, -1, -1, -1},
    {11,  7,  4, 11,  4,  2,  8,  3,  4,  3,  2,  4, -1, -1, -1, -1},
    { 2,  9, 10,  2,  7,  9,  2,  3,  7,  7,  4,  9, -1, -1, -1, -1},
    { 9, 10,  7,  9,  7,  4, 10,  2,  7,  8,  7,  0,  2,  0,  7, -1},
    { 3,  7, 10,  3, 10,  2,  7,  4, 10,  1, 10,  0,  4,  0, 10, -1},
    { 1, 10,  2,  8,  7,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4,  9,  1,  4,  1,  7,  7,  1,  3, -1, -1, -1, -1, -1, -1, -1},
    { 4,  9,  1,  4,  1,  7,  0,  8,  1,  8,  7,  1, -1, -1, -1, -1},
    { 4,  0,  3,  7,  4,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 4,  8,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 9, 10,  8, 10, 11,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 3,  0,  9,  3,  9, 11, 11,  9, 10, -1, -1, -1, -1, -1, -1, -1},
    { 0,  1, 10,  0, 10,  8,  8, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    { 3,  1, 10, 11,  3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  2, 11,  1, 11,  9,  9, 11,  8, -1, -1, -1, -1, -1, -1, -1},
    { 3,  0,  9,  3,  9, 11,  1,  2,  9,  2, 11,  9, -1, -1, -1, -1},
    { 0,  2, 11,  8,  0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 3,  2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 2,  3,  8,  2,  8, 10, 10,  8,  9, -1, -1, -1, -1, -1, -1, -1},
    { 9, 10,  2,  0,  9,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 2,  3,  8,  2,  8, 10,  0,  1,  8,  1, 10,  8, -1, -1, -1, -1},
    { 1, 10,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 1,  3,  8,  9,  1,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  9,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0,  3,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}
};

// ============================================================================
// MARK: - Signed Distance Field for Connolly / SES Surface
// ============================================================================

constant uint kSurfTileSize = 256u;

/// Compute the probe-inflated distance field for the Connolly surface mode.
/// Field value at point P = -min over all atoms of (|P - atom_center| - vdw_radius - probe_radius).
/// The sign is stored inside-positive (positive = inside, negative = outside, isosurface at 0)
/// so it follows the same convention as the Gaussian field: the marching-cubes kernels treat
/// `v >= iso` as inside and orient normals along -grad, which must point outward for lighting.
/// Uses cooperative threadgroup tiling and exact squared-distance culling to skip sqrt().
kernel void computeDistanceField(
    device float               *distanceField [[buffer(0)]],
    device const SurfaceAtom   *atoms         [[buffer(1)]],
    constant SurfaceGridParams &params        [[buffer(2)]],
    uint                        tid           [[thread_position_in_grid]],
    uint                        lid           [[thread_position_in_threadgroup]],
    uint                        tgSize        [[threads_per_threadgroup]])
{
    threadgroup float4 tilePosRad[kSurfTileSize];

    bool active = (tid < params.totalPoints);
    float3 gridPos = float3(0.0f);
    if (active) {
        uint nx = params.dims.x;
        uint ny = params.dims.y;
        uint plane = nx * ny;
        uint iz = tid / plane;
        uint rem = tid - iz * plane;
        uint iy = rem / nx;
        uint ix = rem - iy * nx;
        gridPos = float3(params.origin) + float3(float(ix), float(iy), float(iz)) * params.spacing;
    }

    float probe = params.probeRadius;
    float minDist = 1e10f;
    uint numAtoms = params.numAtoms;

    for (uint base = 0u; base < numAtoms; base += kSurfTileSize) {
        uint tileLen = min(kSurfTileSize, numAtoms - base);
        for (uint k = lid; k < tileLen; k += tgSize) {
            SurfaceAtom a = atoms[base + k];
            tilePosRad[k] = float4(float3(a.position), a.vdwRadius + probe);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0u; k < tileLen; k++) {
                float4 ap = tilePosRad[k];
                float bound = minDist + ap.w;
                if (bound <= 0.0f) continue;
                float3 diff = gridPos - ap.xyz;
                float distSq = dot(diff, diff);
                if (distSq < bound * bound) {
                    minDist = sqrt(distSq) - ap.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        distanceField[tid] = -minDist;
    }
}

// ============================================================================
// MARK: - Gaussian Field Computation
// ============================================================================

/// Compute Gaussian scalar field for molecular surface.
/// Uses threadgroup AABB culling + SIMD-compacted atom tiling.
kernel void computeGaussianField(
    device float               *scalarField  [[buffer(0)]],
    device const SurfaceAtom   *atoms        [[buffer(1)]],
    constant SurfaceGridParams &params       [[buffer(2)]],
    uint                        tid          [[thread_position_in_grid]],
    uint                        lid          [[thread_position_in_threadgroup]],
    uint                        tgSize       [[threads_per_threadgroup]],
    uint                        simdLane     [[thread_index_in_simdgroup]],
    uint                        simdGroup    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 tilePosRad[kSurfTileSize];
    threadgroup float3 tgMinSG[32];
    threadgroup float3 tgMaxSG[32];
    threadgroup atomic_uint tgTileCount;

    bool active = (tid < params.totalPoints);
    float3 gridPos = float3(0.0f);
    if (active) {
        uint nx = params.dims.x;
        uint ny = params.dims.y;
        uint plane = nx * ny;
        uint iz = tid / plane;
        uint rem = tid - iz * plane;
        uint iy = rem / nx;
        uint ix = rem - iy * nx;
        gridPos = float3(params.origin) + float3(float(ix), float(iy), float(iz)) * params.spacing;
    }

    float3 myMin = active ? gridPos : float3(1e30f);
    float3 myMax = active ? gridPos : float3(-1e30f);
    float3 sgMin = simd_min(myMin);
    float3 sgMax = simd_max(myMax);
    if (simdLane == 0u) {
        tgMinSG[simdGroup] = sgMin;
        tgMaxSG[simdGroup] = sgMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint numSG = (tgSize + 31u) >> 5;
        float3 bMin = tgMinSG[0];
        float3 bMax = tgMaxSG[0];
        for (uint s = 1u; s < numSG; s++) {
            bMin = min(bMin, tgMinSG[s]);
            bMax = max(bMax, tgMaxSG[s]);
        }
        tgMinSG[0] = bMin;
        tgMaxSG[0] = bMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 boxMin = tgMinSG[0];
    float3 boxMax = tgMaxSG[0];

    float fieldValue = 0.0f;
    const float negAlpha = -2.0f;
    const float cutoffSq = 64.0f; // 8.0 * 8.0
    uint numAtoms = params.numAtoms;

    for (uint base = 0u; base < numAtoms; base += kSurfTileSize) {
        uint tileLen = min(kSurfTileSize, numAtoms - base);
        if (lid == 0u) {
            atomic_store_explicit(&tgTileCount, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kBase = 0u; kBase < tileLen; kBase += tgSize) {
            uint k = kBase + lid;
            bool keep = false;
            float4 val = float4(0.0f);
            if (k < tileLen) {
                SurfaceAtom a = atoms[base + k];
                float3 ap = float3(a.position);
                float3 d = ap - clamp(ap, boxMin, boxMax);
                if (dot(d, d) <= cutoffSq) {
                    keep = true;
                    val = float4(ap, a.vdwRadius);
                }
            }
            uint localOff = simd_prefix_exclusive_sum(keep ? 1u : 0u);
            uint sgTotal = simd_sum(keep ? 1u : 0u);
            uint sgBase = 0u;
            if (simdLane == 0u && sgTotal > 0u) {
                sgBase = atomic_fetch_add_explicit(&tgTileCount, sgTotal, memory_order_relaxed);
            }
            sgBase = simd_broadcast_first(sgBase);
            if (keep) {
                tilePosRad[sgBase + localOff] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nTile = atomic_load_explicit(&tgTileCount, memory_order_relaxed);
        if (active) {
            for (uint k = 0u; k < nTile; k++) {
                float4 ap = tilePosRad[k];
                float3 diff = gridPos - ap.xyz;
                float distSq = dot(diff, diff);
                if (distSq > cutoffSq) continue;
                float dr = sqrt(distSq) - ap.w;
                fieldValue += exp(negAlpha * dr * dr);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        scalarField[tid] = fieldValue;
    }
}

// ============================================================================
// MARK: - Marching Cubes
// ============================================================================

/// Corner pair (in the p[]/v[] corner numbering) spanned by each of the 12 cube edges.
constant uchar2 kEdgeCorners[12] = {
    uchar2(0, 1), uchar2(1, 2), uchar2(2, 3), uchar2(3, 0),
    uchar2(4, 5), uchar2(5, 6), uchar2(6, 7), uchar2(7, 4),
    uchar2(0, 4), uchar2(1, 5), uchar2(2, 6), uchar2(3, 7)
};

/// Grid offsets of the 8 voxel corners, matching the p[]/v[] corner numbering.
constant uchar3 kCornerOffsets[8] = {
    uchar3(0, 0, 0), uchar3(1, 0, 0), uchar3(1, 1, 0), uchar3(0, 1, 0),
    uchar3(0, 0, 1), uchar3(1, 0, 1), uchar3(1, 1, 1), uchar3(0, 1, 1)
};

/// Compute gradient (normal) at a point in the scalar field using central differences.
inline float3 computeGradient(
    device const float *field,
    uint ix, uint iy, uint iz,
    uint nx, uint ny, uint nz)
{
    // Clamp to avoid out-of-bounds
    uint ixm = ix > 0 ? ix - 1 : 0;
    uint ixp = ix < nx - 1 ? ix + 1 : nx - 1;
    uint iym = iy > 0 ? iy - 1 : 0;
    uint iyp = iy < ny - 1 ? iy + 1 : ny - 1;
    uint izm = iz > 0 ? iz - 1 : 0;
    uint izp = iz < nz - 1 ? iz + 1 : nz - 1;

    uint plane = nx * ny;
    uint zOff = iz * plane;
    uint yOff = iy * nx;
    float dx = field[zOff + yOff + ixp] - field[zOff + yOff + ixm];
    float dy = field[zOff + iyp * nx + ix] - field[zOff + iym * nx + ix];
    float dz = field[izp * plane + yOff + ix] - field[izm * plane + yOff + ix];

    float3 grad = float3(dx, dy, dz);
    float lenSq = dot(grad, grad);
    return lenSq > 1e-16f ? -grad * rsqrt(lenSq) : float3(0.0f, 1.0f, 0.0f);
}

/// Compute positions and normals of the isosurface crossings on the voxel edges flagged in
/// `edges`. Only evaluates corner gradients for corners actually referenced by active edges.
inline void computeEdgeVertices(
    device const float *field,
    thread const float *v,
    thread const float3 *p,
    uint ix, uint iy, uint iz,
    uint nx, uint ny, uint nz,
    float iso, uint edges,
    thread float3 *edgeVerts,
    thread float3 *edgeNormals)
{
    uint cornerMask = 0u;
    for (uint e = 0u; e < 12u; e++) {
        if ((edges & (1u << e)) != 0u) {
            cornerMask |= (1u << kEdgeCorners[e].x) | (1u << kEdgeCorners[e].y);
        }
    }

    float3 cornerNormals[8];
    for (uint c = 0u; c < 8u; c++) {
        if ((cornerMask & (1u << c)) != 0u) {
            uint3 o = uint3(kCornerOffsets[c]);
            cornerNormals[c] = computeGradient(field, ix + o.x, iy + o.y, iz + o.z, nx, ny, nz);
        }
    }

    for (uint e = 0u; e < 12u; e++) {
        if ((edges & (1u << e)) == 0u) continue;
        uint a = kEdgeCorners[e].x;
        uint b = kEdgeCorners[e].y;
        // A flagged edge has exactly one corner >= iso, so v[a] != v[b].
        float t = clamp((iso - v[a]) / (v[b] - v[a]), 0.0f, 1.0f);
        edgeVerts[e] = mix(p[a], p[b], t);
        float3 n = mix(cornerNormals[a], cornerNormals[b], t);
        float lenSq = dot(n, n);
        edgeNormals[e] = lenSq > 1e-16f ? n * rsqrt(lenSq) : float3(0.0f, 1.0f, 0.0f);
    }
}

/// Marching cubes single-pass kernel (legacy fallback): each thread processes one voxel.
/// Uses atomic counters per triangle, which causes contention with millions of voxels.
kernel void marchingCubesSinglePass(
    device const float         *scalarField    [[buffer(0)]],
    device SurfaceVertex       *vertices       [[buffer(1)]],
    device uint                *indices        [[buffer(2)]],
    device atomic_uint         *vertexCounter  [[buffer(3)]],
    device atomic_uint         *indexCounter   [[buffer(4)]],
    constant SurfaceGridParams &params         [[buffer(5)]],
    uint                        tid            [[thread_position_in_grid]])
{
    uint nx = params.dims.x;
    uint ny = params.dims.y;
    uint nz = params.dims.z;

    // We process (nx-1) * (ny-1) * (nz-1) voxels
    uint voxelNx = nx - 1;
    uint voxelNy = ny - 1;
    uint voxelNz = nz - 1;
    uint totalVoxels = voxelNx * voxelNy * voxelNz;

    if (tid >= totalVoxels) return;

    uint iz = tid / (voxelNx * voxelNy);
    uint iy = (tid - iz * voxelNx * voxelNy) / voxelNx;
    uint ix = tid - iz * voxelNx * voxelNy - iy * voxelNx;

    float iso = params.isovalue;

    // 8 corner values of this voxel
    float v[8];
    v[0] = scalarField[ iz      * nx * ny +  iy      * nx + ix    ];
    v[1] = scalarField[ iz      * nx * ny +  iy      * nx + ix + 1];
    v[2] = scalarField[ iz      * nx * ny + (iy + 1) * nx + ix + 1];
    v[3] = scalarField[ iz      * nx * ny + (iy + 1) * nx + ix    ];
    v[4] = scalarField[(iz + 1) * nx * ny +  iy      * nx + ix    ];
    v[5] = scalarField[(iz + 1) * nx * ny +  iy      * nx + ix + 1];
    v[6] = scalarField[(iz + 1) * nx * ny + (iy + 1) * nx + ix + 1];
    v[7] = scalarField[(iz + 1) * nx * ny + (iy + 1) * nx + ix    ];

    // Build cube index from corner signs
    uint cubeIndex = 0;
    if (v[0] >= iso) cubeIndex |= 1;
    if (v[1] >= iso) cubeIndex |= 2;
    if (v[2] >= iso) cubeIndex |= 4;
    if (v[3] >= iso) cubeIndex |= 8;
    if (v[4] >= iso) cubeIndex |= 16;
    if (v[5] >= iso) cubeIndex |= 32;
    if (v[6] >= iso) cubeIndex |= 64;
    if (v[7] >= iso) cubeIndex |= 128;

    if (edgeTable[cubeIndex] == 0) return;

    // Corner positions in world space
    float3 origin = float3(params.origin);
    float sp = params.spacing;
    float3 p[8];
    p[0] = origin + float3(float(ix),     float(iy),     float(iz))     * sp;
    p[1] = origin + float3(float(ix + 1), float(iy),     float(iz))     * sp;
    p[2] = origin + float3(float(ix + 1), float(iy + 1), float(iz))     * sp;
    p[3] = origin + float3(float(ix),     float(iy + 1), float(iz))     * sp;
    p[4] = origin + float3(float(ix),     float(iy),     float(iz + 1)) * sp;
    p[5] = origin + float3(float(ix + 1), float(iy),     float(iz + 1)) * sp;
    p[6] = origin + float3(float(ix + 1), float(iy + 1), float(iz + 1)) * sp;
    p[7] = origin + float3(float(ix),     float(iy + 1), float(iz + 1)) * sp;

    // Compute edge intersection positions and normals (up to 12 edges)
    uint edges = edgeTable[cubeIndex];
    float3 edgeVerts[12];
    float3 edgeNormals[12];
    computeEdgeVertices(scalarField, v, p, ix, iy, iz, nx, ny, nz, iso, edges,
                        edgeVerts, edgeNormals);

    // Emit triangles
    for (int i = 0; triTable[cubeIndex][i] != -1; i += 3) {
        int e0 = triTable[cubeIndex][i];
        int e1 = triTable[cubeIndex][i + 1];
        int e2 = triTable[cubeIndex][i + 2];

        // Allocate 3 vertices and 3 indices atomically
        uint vBase = atomic_fetch_add_explicit(vertexCounter, 3, memory_order_relaxed);
        uint iBase = atomic_fetch_add_explicit(indexCounter, 3, memory_order_relaxed);

        if (vBase + 3 > params.maxVertices || iBase + 3 > params.maxIndices) return;

        // Default color: light gray, will be overwritten by ESP coloring if desired
        float4 defaultColor = float4(0.82f, 0.84f, 0.86f, 0.85f);

        vertices[vBase + 0].position = edgeVerts[e0];
        vertices[vBase + 0].normal   = edgeNormals[e0];
        vertices[vBase + 0].color    = defaultColor;

        vertices[vBase + 1].position = edgeVerts[e1];
        vertices[vBase + 1].normal   = edgeNormals[e1];
        vertices[vBase + 1].color    = defaultColor;

        vertices[vBase + 2].position = edgeVerts[e2];
        vertices[vBase + 2].normal   = edgeNormals[e2];
        vertices[vBase + 2].color    = defaultColor;

        indices[iBase + 0] = vBase + 0;
        indices[iBase + 1] = vBase + 1;
        indices[iBase + 2] = vBase + 2;
    }
}

// ============================================================================
// MARK: - Two-Pass Marching Cubes (Count + Emit)
// ============================================================================

/// Pass 1: Count triangles per voxel. Aggregates triangle counts across each
/// threadgroup (via SIMDgroup + TG reduction) so only ONE global atomic is issued
/// per non-empty threadgroup instead of one per voxel.
kernel void marchingCubesCount(
    device const float         *scalarField       [[buffer(0)]],
    device uint                *triCountPerVoxel  [[buffer(1)]],
    device atomic_uint         *globalTriCount    [[buffer(2)]],
    constant SurfaceGridParams &params            [[buffer(3)]],
    uint                        tid               [[thread_position_in_grid]],
    uint                        lid               [[thread_position_in_threadgroup]],
    uint                        tgSize            [[threads_per_threadgroup]],
    uint                        simdLane          [[thread_index_in_simdgroup]],
    uint                        simdGroup         [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint tgSGCounts[32];

    uint nx = params.dims.x;
    uint ny = params.dims.y;

    uint voxelNx = nx - 1u;
    uint voxelNy = ny - 1u;
    uint voxelNz = params.dims.z - 1u;
    uint totalVoxels = voxelNx * voxelNy * voxelNz;

    uint numTris = 0u;

    if (tid < totalVoxels) {
        uint vPlane = voxelNx * voxelNy;
        uint iz = tid / vPlane;
        uint rem = tid - iz * vPlane;
        uint iy = rem / voxelNx;
        uint ix = rem - iy * voxelNx;

        float iso = params.isovalue;
        uint plane = nx * ny;
        uint base0 = iz * plane + iy * nx + ix;
        uint base1 = base0 + plane;

        uint cubeIndex = 0u;
        if (scalarField[base0]          >= iso) cubeIndex |= 1u;
        if (scalarField[base0 + 1u]     >= iso) cubeIndex |= 2u;
        if (scalarField[base0 + nx + 1u]>= iso) cubeIndex |= 4u;
        if (scalarField[base0 + nx]     >= iso) cubeIndex |= 8u;
        if (scalarField[base1]          >= iso) cubeIndex |= 16u;
        if (scalarField[base1 + 1u]     >= iso) cubeIndex |= 32u;
        if (scalarField[base1 + nx + 1u]>= iso) cubeIndex |= 64u;
        if (scalarField[base1 + nx]     >= iso) cubeIndex |= 128u;

        if (edgeTable[cubeIndex] != 0u) {
            for (int i = 0; triTable[cubeIndex][i] != -1; i += 3) {
                numTris++;
            }
        }
        triCountPerVoxel[tid] = numTris;
    }

    uint sgSum = simd_sum(numTris);
    if (simdLane == 0u) {
        tgSGCounts[simdGroup] = sgSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint numSG = (tgSize + 31u) >> 5;
        uint tgTotal = 0u;
        for (uint s = 0u; s < numSG; s++) {
            tgTotal += tgSGCounts[s];
        }
        if (tgTotal > 0u) {
            atomic_fetch_add_explicit(globalTriCount, tgTotal, memory_order_relaxed);
        }
    }
}

/// Pass 2: Emit triangles using prefix-sum offsets. Each thread processes one voxel,
/// re-computes the cube index, and writes vertices/indices at the pre-computed offset.
/// NO atomics needed — each voxel writes to a unique, non-overlapping region.
kernel void marchingCubesEmit(
    device const float         *scalarField   [[buffer(0)]],
    device SurfaceVertex       *vertices      [[buffer(1)]],
    device uint                *indices       [[buffer(2)]],
    device const uint          *triOffsets    [[buffer(3)]],
    constant SurfaceGridParams &params        [[buffer(4)]],
    uint                        tid           [[thread_position_in_grid]])
{
    uint nx = params.dims.x;
    uint ny = params.dims.y;
    uint nz = params.dims.z;

    uint voxelNx = nx - 1;
    uint voxelNy = ny - 1;
    uint voxelNz = nz - 1;
    uint totalVoxels = voxelNx * voxelNy * voxelNz;

    if (tid >= totalVoxels) return;

    uint iz = tid / (voxelNx * voxelNy);
    uint iy = (tid - iz * voxelNx * voxelNy) / voxelNx;
    uint ix = tid - iz * voxelNx * voxelNy - iy * voxelNx;

    float iso = params.isovalue;

    // 8 corner values of this voxel
    float v[8];
    v[0] = scalarField[ iz      * nx * ny +  iy      * nx + ix    ];
    v[1] = scalarField[ iz      * nx * ny +  iy      * nx + ix + 1];
    v[2] = scalarField[ iz      * nx * ny + (iy + 1) * nx + ix + 1];
    v[3] = scalarField[ iz      * nx * ny + (iy + 1) * nx + ix    ];
    v[4] = scalarField[(iz + 1) * nx * ny +  iy      * nx + ix    ];
    v[5] = scalarField[(iz + 1) * nx * ny +  iy      * nx + ix + 1];
    v[6] = scalarField[(iz + 1) * nx * ny + (iy + 1) * nx + ix + 1];
    v[7] = scalarField[(iz + 1) * nx * ny + (iy + 1) * nx + ix    ];

    // Build cube index from corner signs
    uint cubeIndex = 0;
    if (v[0] >= iso) cubeIndex |= 1;
    if (v[1] >= iso) cubeIndex |= 2;
    if (v[2] >= iso) cubeIndex |= 4;
    if (v[3] >= iso) cubeIndex |= 8;
    if (v[4] >= iso) cubeIndex |= 16;
    if (v[5] >= iso) cubeIndex |= 32;
    if (v[6] >= iso) cubeIndex |= 64;
    if (v[7] >= iso) cubeIndex |= 128;

    if (edgeTable[cubeIndex] == 0) return;

    // Corner positions in world space
    float3 origin = float3(params.origin);
    float sp = params.spacing;
    float3 p[8];
    p[0] = origin + float3(float(ix),     float(iy),     float(iz))     * sp;
    p[1] = origin + float3(float(ix + 1), float(iy),     float(iz))     * sp;
    p[2] = origin + float3(float(ix + 1), float(iy + 1), float(iz))     * sp;
    p[3] = origin + float3(float(ix),     float(iy + 1), float(iz))     * sp;
    p[4] = origin + float3(float(ix),     float(iy),     float(iz + 1)) * sp;
    p[5] = origin + float3(float(ix + 1), float(iy),     float(iz + 1)) * sp;
    p[6] = origin + float3(float(ix + 1), float(iy + 1), float(iz + 1)) * sp;
    p[7] = origin + float3(float(ix),     float(iy + 1), float(iz + 1)) * sp;

    // Compute edge intersection positions and normals (up to 12 edges)
    uint edges = edgeTable[cubeIndex];
    float3 edgeVerts[12];
    float3 edgeNormals[12];
    computeEdgeVertices(scalarField, v, p, ix, iy, iz, nx, ny, nz, iso, edges,
                        edgeVerts, edgeNormals);

    // Write triangles at the pre-computed offset (no atomics)
    uint triOffset = triOffsets[tid];
    uint vBase = triOffset * 3; // 3 vertices per triangle
    uint iBase = triOffset * 3; // 3 indices per triangle

    float4 defaultColor = float4(0.82f, 0.84f, 0.86f, 0.85f);

    for (int i = 0; triTable[cubeIndex][i] != -1; i += 3) {
        int e0 = triTable[cubeIndex][i];
        int e1 = triTable[cubeIndex][i + 1];
        int e2 = triTable[cubeIndex][i + 2];

        vertices[vBase + 0].position = edgeVerts[e0];
        vertices[vBase + 0].normal   = edgeNormals[e0];
        vertices[vBase + 0].color    = defaultColor;

        vertices[vBase + 1].position = edgeVerts[e1];
        vertices[vBase + 1].normal   = edgeNormals[e1];
        vertices[vBase + 1].color    = defaultColor;

        vertices[vBase + 2].position = edgeVerts[e2];
        vertices[vBase + 2].normal   = edgeNormals[e2];
        vertices[vBase + 2].color    = defaultColor;

        indices[iBase + 0] = vBase + 0;
        indices[iBase + 1] = vBase + 1;
        indices[iBase + 2] = vBase + 2;

        vBase += 3;
        iBase += 3;
    }
}

// ============================================================================
// MARK: - Electrostatic Potential Coloring
// ============================================================================

/// Compute electrostatic potential (ESP) values for surface vertices using
/// Coulomb's law with distance-dependent dielectric (Mehler-Solmajer model).
/// Uses threadgroup AABB culling + SIMD-compacted atom tiling.
kernel void computeSurfaceESPValues(
    device SurfaceVertex       *vertices    [[buffer(0)]],
    device const SurfaceAtom   *atoms       [[buffer(1)]],
    constant SurfaceGridParams &params      [[buffer(2)]],
    device const uint          *vertexCount [[buffer(3)]],
    device float               *outValues   [[buffer(4)]],
    uint                        tid         [[thread_position_in_grid]],
    uint                        lid         [[thread_position_in_threadgroup]],
    uint                        tgSize      [[threads_per_threadgroup]],
    uint                        simdLane    [[thread_index_in_simdgroup]],
    uint                        simdGroup   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 tilePosQ[kSurfTileSize];
    threadgroup float3 tgMinSG[32];
    threadgroup float3 tgMaxSG[32];
    threadgroup atomic_uint tgTileCount;

    uint numVerts = vertexCount[0];
    bool active = (tid < numVerts);
    float3 vertPos = active ? float3(vertices[tid].position) : float3(0.0f);

    float3 myMin = active ? vertPos : float3(1e30f);
    float3 myMax = active ? vertPos : float3(-1e30f);
    float3 sgMin = simd_min(myMin);
    float3 sgMax = simd_max(myMax);
    if (simdLane == 0u) {
        tgMinSG[simdGroup] = sgMin;
        tgMaxSG[simdGroup] = sgMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint numSG = (tgSize + 31u) >> 5;
        float3 bMin = tgMinSG[0];
        float3 bMax = tgMaxSG[0];
        for (uint s = 1u; s < numSG; s++) {
            bMin = min(bMin, tgMinSG[s]);
            bMax = max(bMax, tgMaxSG[s]);
        }
        tgMinSG[0] = bMin;
        tgMaxSG[0] = bMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 boxMin = tgMinSG[0];
    float3 boxMax = tgMaxSG[0];

    float esp = 0.0f;
    const float cutoffSq = 400.0f; // 20.0 * 20.0
    const float kCoulomb = 332.06f;
    // Mehler & Solmajer 1991 constants hoisted out of inner loop
    const float A = -8.5525f;
    const float B = 78.4f - A;
    const float kMS = 7.7839f;
    const float negLambdaB = -0.003627f * B;
    uint numAtoms = params.numAtoms;

    for (uint base = 0u; base < numAtoms; base += kSurfTileSize) {
        uint tileLen = min(kSurfTileSize, numAtoms - base);
        if (lid == 0u) {
            atomic_store_explicit(&tgTileCount, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kBase = 0u; kBase < tileLen; kBase += tgSize) {
            uint k = kBase + lid;
            bool keep = false;
            float4 val = float4(0.0f);
            if (k < tileLen) {
                SurfaceAtom a = atoms[base + k];
                float q = a.charge;
                if (abs(q) >= 1e-6f) {
                    float3 ap = float3(a.position);
                    float3 d = ap - clamp(ap, boxMin, boxMax);
                    if (dot(d, d) <= cutoffSq) {
                        keep = true;
                        val = float4(ap, q);
                    }
                }
            }
            uint localOff = simd_prefix_exclusive_sum(keep ? 1u : 0u);
            uint sgTotal = simd_sum(keep ? 1u : 0u);
            uint sgBase = 0u;
            if (simdLane == 0u && sgTotal > 0u) {
                sgBase = atomic_fetch_add_explicit(&tgTileCount, sgTotal, memory_order_relaxed);
            }
            sgBase = simd_broadcast_first(sgBase);
            if (keep) {
                tilePosQ[sgBase + localOff] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nTile = atomic_load_explicit(&tgTileCount, memory_order_relaxed);
        if (active) {
            for (uint k = 0u; k < nTile; k++) {
                float4 ap = tilePosQ[k];
                float3 diff = vertPos - ap.xyz;
                float distSq = dot(diff, diff);
                if (distSq > cutoffSq) continue;

                float dist = max(sqrt(distSq), 0.5f);
                float eps = max(A + B / (1.0f + kMS * exp(negLambdaB * dist)), 1.0f);
                esp += (kCoulomb * ap.w) / (eps * dist);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        outValues[tid] = esp;
    }
}

// ============================================================================
// MARK: - Hydrophobicity Surface Coloring
// ============================================================================

/// Compute smooth per-vertex hydrophobicity values by projecting nearby atom
/// hydrophobicity scores onto the surface. Uses cooperative threadgroup tiling.
kernel void computeSurfaceHydrophobicityValues(
    device SurfaceVertex       *vertices    [[buffer(0)]],
    device const SurfaceAtom   *atoms       [[buffer(1)]],
    constant SurfaceGridParams &params      [[buffer(2)]],
    device const uint          *vertexCount [[buffer(3)]],
    device float               *outValues   [[buffer(4)]],
    uint                        tid         [[thread_position_in_grid]],
    uint                        lid         [[thread_position_in_threadgroup]],
    uint                        tgSize      [[threads_per_threadgroup]])
{
    threadgroup float4 tilePosH[kSurfTileSize];

    uint numVerts = vertexCount[0];
    bool active = (tid < numVerts);
    float3 vertPos = active ? float3(vertices[tid].position) : float3(0.0f);

    const float cutoffSq = 20.25f; // 4.5 * 4.5
    float weighted = 0.0f;
    float weightSum = 0.0f;
    float minDistSq = 1e20f;
    float nearestHydrophobicity = 0.0f;
    uint numAtoms = params.numAtoms;

    for (uint base = 0u; base < numAtoms; base += kSurfTileSize) {
        uint tileLen = min(kSurfTileSize, numAtoms - base);
        for (uint k = lid; k < tileLen; k += tgSize) {
            SurfaceAtom a = atoms[base + k];
            tilePosH[k] = float4(float3(a.position), a.hydrophobicity);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0u; k < tileLen; k++) {
                float4 ap = tilePosH[k];
                float3 diff = vertPos - ap.xyz;
                float dSq = dot(diff, diff);
                if (dSq < minDistSq) {
                    minDistSq = dSq;
                    nearestHydrophobicity = ap.w;
                }
                if (dSq <= cutoffSq) {
                    float w = 1.0f / max(dSq, 0.25f);
                    weighted += ap.w * w;
                    weightSum += w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        outValues[tid] = weightSum > 1e-6f ? weighted / weightSum : nearestHydrophobicity;
    }
}

// ============================================================================
// MARK: - Pharmacophore Surface Coloring
// ============================================================================

/// Color surface by pharmacophoric features:
///   H-bond donor (N-H, O-H): blue
///   H-bond acceptor (N, O lone pairs): red
///   Hydrophobic (C, halogen): yellow
///   Aromatic ring: purple
///   Charged positive: deep blue
///   Charged negative: deep red
kernel void computeSurfacePharmacophore(
    device SurfaceVertex       *vertices    [[buffer(0)]],
    device const SurfaceAtom   *atoms       [[buffer(1)]],
    constant SurfaceGridParams &params      [[buffer(2)]],
    device const uint          *vertexCount [[buffer(3)]],
    uint                        tid         [[thread_position_in_grid]],
    uint                        lid         [[thread_position_in_threadgroup]],
    uint                        tgSize      [[threads_per_threadgroup]])
{
    threadgroup float4 tilePosFlags[kSurfTileSize];

    uint numVerts = vertexCount[0];
    bool active = (tid < numVerts);
    float3 vertPos = active ? float3(vertices[tid].position) : float3(0.0f);

    float minDistSq = 1e20f;
    uint nearestFlags = 0u;
    uint numAtoms = params.numAtoms;

    for (uint base = 0u; base < numAtoms; base += kSurfTileSize) {
        uint tileLen = min(kSurfTileSize, numAtoms - base);
        for (uint k = lid; k < tileLen; k += tgSize) {
            SurfaceAtom a = atoms[base + k];
            tilePosFlags[k] = float4(float3(a.position), as_type<float>(a.flags));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0u; k < tileLen; k++) {
                float4 ap = tilePosFlags[k];
                float3 diff = vertPos - ap.xyz;
                float dSq = dot(diff, diff);
                if (dSq < minDistSq) {
                    minDistSq = dSq;
                    nearestFlags = as_type<uint>(ap.w);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    uint flags = nearestFlags;

    float3 color;
    if (flags & SURFACE_ATOM_FLAG_POSITIVE) {
        // Positive charge (e.g., protonated amine): deep blue
        color = float3(0.10f, 0.25f, 0.90f);
    } else if (flags & SURFACE_ATOM_FLAG_NEGATIVE) {
        // Negative charge (e.g., carboxylate): deep red
        color = float3(0.90f, 0.10f, 0.10f);
    } else if (flags & SURFACE_ATOM_FLAG_DONOR) {
        // N-H donor: sky blue
        color = float3(0.30f, 0.60f, 0.95f);
    } else if (flags & SURFACE_ATOM_FLAG_ACCEPTOR) {
        // N/O acceptor: red-pink
        color = float3(0.92f, 0.35f, 0.35f);
    } else if (flags & SURFACE_ATOM_FLAG_AROMATIC) {
        // Aromatic: purple
        color = float3(0.62f, 0.28f, 0.82f);
    } else if (flags & SURFACE_ATOM_FLAG_HYDROPHOBIC) {
        // Hydrophobe: warm yellow
        color = float3(0.88f, 0.72f, 0.18f);
    } else {
        // Default: light gray
        color = float3(0.80f, 0.80f, 0.80f);
    }

    vertices[tid].color = float4(color, 0.85f);
}
