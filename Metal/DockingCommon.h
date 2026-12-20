// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#ifndef DOCKING_COMMON_H
#define DOCKING_COMMON_H

#include <metal_stdlib>
using namespace metal;
#include "ShaderTypes.h"

// ============================================================================
// MARK: - Vina Scoring Weights (Trott & Olson, 2010)
// ============================================================================

constant float wGauss1      = -0.035579f;
constant float wGauss2      = -0.005156f;
constant float wRepulsion   = 0.840245f;
constant float wHydrophobic = -0.035069f;
constant float wHBond       = -0.587439f;
constant float wRotEntropy  = 0.05846f;
constant float wPenalty     = 10.0f;
constant uint  kAtomTileSize = 128u;

// Probe radius: weighted average of common drug atom VdW radii (C≈1.7, N≈1.55, O≈1.52).
// Lowered from 1.8 to reduce artificial repulsion at normal contact distances.
constant float kProbeRadius = 1.5f;
constant uint  kMaxVinaXSLookup = 32u;

constant float kVinaXSRadii[19] = {
    1.9f, 1.9f, 1.8f, 1.8f, 1.8f, 1.8f, 1.7f, 1.7f, 1.7f, 1.7f,
    2.0f, 2.1f, 1.5f, 1.8f, 2.0f, 2.2f, 2.2f, 2.3f, 1.2f
};

// ============================================================================
// MARK: - Helper Functions
// ============================================================================

/// Convert thread ID to 3D grid position in Angstroms.
inline float3 gridPosition(uint tid, constant GridParams &params) {
    uint nx = params.dims.x;
    uint ny = params.dims.y;
    uint iz = tid / (nx * ny);
    uint iy = (tid - iz * nx * ny) / nx;
    uint ix = tid - iz * nx * ny - iy * nx;
    return params.origin + float3(float(ix), float(iy), float(iz)) * params.spacing;
}

/// Trilinear interpolation on a 3D grid map stored in half precision.
/// Reads as half, promotes to float for interpolation math, returns float.
/// Returns smooth quadratic out-of-grid penalty when the query point lies outside the grid bounds.
inline float trilinearInterpolate(
    device const half *gridMap,
    float3 pos, float3 origin, float spacing, uint3 dims)
{
    float invS = 1.0f / spacing;
    float3 gc = (pos - origin) * invS;

    if (gc.x < 0 || gc.y < 0 || gc.z < 0 ||
        gc.x > float(dims.x - 1) || gc.y > float(dims.y - 1) || gc.z > float(dims.z - 1)) {
        // Smooth quadratic out-of-grid penalty (gives GA gradient back)
        float dx = max(max(-gc.x, gc.x - float(dims.x - 1)), 0.0f);
        float dy = max(max(-gc.y, gc.y - float(dims.y - 1)), 0.0f);
        float dz = max(max(-gc.z, gc.z - float(dims.z - 1)), 0.0f);
        return 100.0f * (dx * dx + dy * dy + dz * dz);
    }

    // Clamp the base cell so a point exactly on the upper face interpolates with frac = 1.
    // A single-node axis (dim 1) has no cell: base and neighbour collapse onto node 0.
    uint ix = min(uint(gc.x), max(dims.x, 2u) - 2u);
    uint iy = min(uint(gc.y), max(dims.y, 2u) - 2u);
    uint iz = min(uint(gc.z), max(dims.z, 2u) - 2u);
    float fx = gc.x - float(ix);
    float fy = gc.y - float(iy);
    float fz = gc.z - float(iz);
    uint nx = dims.x;
    uint slice = nx * dims.y;
    uint dx = (ix + 1u < nx) ? 1u : 0u;
    uint dy = (iy + 1u < dims.y) ? nx : 0u;
    uint dz = (iz + 1u < dims.z) ? slice : 0u;
    uint b00 = iz * slice + iy * nx + ix;
    uint b10 = b00 + dy;
    uint b01 = b00 + dz;
    uint b11 = b01 + dy;

    float c000 = float(gridMap[b00]);
    float c100 = float(gridMap[b00 + dx]);
    float c010 = float(gridMap[b10]);
    float c110 = float(gridMap[b10 + dx]);
    float c001 = float(gridMap[b01]);
    float c101 = float(gridMap[b01 + dx]);
    float c011 = float(gridMap[b11]);
    float c111 = float(gridMap[b11 + dx]);

    return mix(mix(mix(c000, c100, fx), mix(c010, c110, fx), fy),
               mix(mix(c001, c101, fx), mix(c011, c111, fx), fy), fz);
}

/// Rotate vector v by unit quaternion q = (xyz, w).
inline float3 quatRotate(float4 q, float3 v) {
    float3 u = q.xyz;
    float s = q.w;
    return 2.0f * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0f * s * cross(u, v);
}

/// Convert unit quaternion q = (xyz, w) to a 3×3 rotation matrix (column-major).
/// Amortizes quaternion arithmetic across all atoms in a rigid-body transform.
inline float3x3 quatToMat3(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return float3x3(
        float3(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy)),
        float3(2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)),
        float3(2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy))
    );
}

/// Reflect out-of-box translation back into [gMin, gMax] instead of hard wall clamping,
/// preventing walkers from piling up on box faces.
inline float3 reflectIntoBox(float3 pos, float3 gMin, float3 gMax) {
    float3 span = max(gMax - gMin, float3(1e-4f));
    for (int d = 0; d < 3; d++) {
        float v = pos[d];
        if (v < gMin[d]) {
            v = gMin[d] + (gMin[d] - v);
            if (v > gMax[d]) v = gMin[d] + fmod(v - gMin[d], span[d]);
        } else if (v > gMax[d]) {
            v = gMax[d] - (v - gMax[d]);
            if (v < gMin[d]) v = gMax[d] - fmod(gMax[d] - v, span[d]);
        }
        pos[d] = clamp(v, gMin[d], gMax[d]);
    }
    return pos;
}

/// Smooth quadratic penalty for atoms outside the grid (gives gradient back to GA).
/// Uses wPenalty scaling to match Vina's linear distance penalty behavior.
inline float outOfBoxPenalty(float3 pos, float3 boxMin, float3 boxMax) {
    float penalty = 0.0f;
    for (int d = 0; d < 3; d++) {
        if (pos[d] < boxMin[d]) {
            float dist = boxMin[d] - pos[d];
            penalty += dist * dist;
        } else if (pos[d] > boxMax[d]) {
            float dist = pos[d] - boxMax[d];
            penalty += dist * dist;
        }
    }
    return penalty;
}

/// Upper corner of the interpolatable grid region. The last grid node sits at
/// origin + (dims - 1) * spacing; anything beyond cannot be trilinearly sampled.
inline float3 gridUpperBound(constant GridParams &gp) {
    return gp.origin + float3(gp.dims - 1u) * gp.spacing;
}

/// The box the caller asked to search. A pose is confined to it by penalising every atom that
/// leaves it, which is how AutoDock Vina confines one. Clamping the pose's pre-torsion
/// reference point is not equivalent: rotating a branch moves the atoms without moving that
/// point, so a flexible ligand could reach a neighbouring pocket a full ligand extent outside
/// the requested box and win on score there.
inline float3 searchBoxMin(constant GridParams &gp) { return gp.searchCenter - gp.searchHalfExtent; }
inline float3 searchBoxMax(constant GridParams &gp) { return gp.searchCenter + gp.searchHalfExtent; }

/// Whether the affinity maps can be trilinearly interpolated at `pos`. The grid is built with
/// a ligand-extent margin around the search box, so an atom outside the grid is already deep
/// enough outside the box for the confinement penalty to dominate its score.
inline bool insideGrid(float3 pos, constant GridParams &gp) {
    return all(pos >= gp.origin) && all(pos <= gridUpperBound(gp));
}

/// outOfBoxPenalty with its gradient d(penalty)/d(pos).
inline float outOfBoxPenaltyWithGrad(float3 pos, float3 boxMin, float3 boxMax, thread float3 &grad) {
    float3 excess = max(pos - boxMax, float3(0.0f)) - max(boxMin - pos, float3(0.0f));
    grad = 2.0f * excess;
    return dot(excess, excess);
}

inline float slopeStep(float xBad, float xGood, float x) {
    if (xBad < xGood) {
        if (x <= xBad) return 0.0f;
        if (x >= xGood) return 1.0f;
    } else {
        if (x >= xBad) return 0.0f;
        if (x <= xGood) return 1.0f;
    }
    return (x - xBad) / (xGood - xBad);
}

/// Derivative of slopeStep w.r.t. x (piecewise constant, as in AutoDock Vina).
inline float slopeStepDeriv(float xBad, float xGood, float x) {
    bool inside = (xBad < xGood) ? (x > xBad && x < xGood) : (x < xBad && x > xGood);
    return inside ? 1.0f / (xGood - xBad) : 0.0f;
}

/// Soft Vina quality gate: attenuates Drusina only for badly clashing poses (vinaE > 0).
/// Much softer than the original gate (offset=1, slope=0.35): this only kicks in when
/// Vina energy is positive (steric clashes), allowing Drusina to contribute for all
/// reasonable poses. Prevents Drusina from creating false attractors in empty space.
inline float drusinaVinaQuality(float vinaE, constant DrusinaParams &params) {
    // Sigmoid centered at vinaE = +2 kcal/mol, gentle slope.
    // quality ≈ 1.0 for vinaE < 0 (any favorable pose)
    // quality ≈ 0.5 at vinaE = +2 (moderate clash)
    // quality → 0.0 for vinaE >> +2 (severe clash)
    return 1.0f / (1.0f + exp(0.5f * (vinaE - 2.0f)));
}

inline bool xsTypeSupported(int xsType) {
    return xsType >= VINA_C_H && xsType <= VINA_MET_D;
}

// Which properties each XS type carries. The pair energy consults these once per type and
// then bit-tests, instead of walking a comparison chain per property per pair — the pair
// loop is the hottest loop in the local search.
constant uint kXSHydrophobic = 1u;
constant uint kXSDonor       = 2u;
constant uint kXSAcceptor    = 4u;

constant uint kVinaXSFlags[19] = {
    kXSHydrophobic,            // C_H
    0u,                        // C_P
    0u,                        // N_P
    kXSDonor,                  // N_D
    kXSAcceptor,               // N_A
    kXSDonor | kXSAcceptor,    // N_DA
    0u,                        // O_P
    kXSDonor,                  // O_D
    kXSAcceptor,               // O_A
    kXSDonor | kXSAcceptor,    // O_DA
    0u,                        // S_P
    0u,                        // P_P
    kXSHydrophobic,            // F_H
    kXSHydrophobic,            // Cl_H
    kXSHydrophobic,            // Br_H
    kXSHydrophobic,            // I_H
    0u,                        // Si
    0u,                        // At
    kXSDonor                   // MET_D
};

/// Property flags of an XS type, zero for a type outside the supported range.
inline uint xsFlags(int xsType) {
    return xsTypeSupported(xsType) ? kVinaXSFlags[xsType] : 0u;
}

inline bool xsIsHydrophobic(int xsType) {
    return (xsFlags(xsType) & kXSHydrophobic) != 0u;
}

inline bool xsIsAcceptor(int xsType) {
    return (xsFlags(xsType) & kXSAcceptor) != 0u;
}

inline bool xsIsDonor(int xsType) {
    return (xsFlags(xsType) & kXSDonor) != 0u;
}

/// True when one type donates and the other accepts. Takes the flag words so a caller that
/// already holds them does not fetch them again.
inline bool xsHBondPossibleFlags(uint f1, uint f2) {
    return ((f1 & kXSDonor) != 0u && (f2 & kXSAcceptor) != 0u)
        || ((f2 & kXSDonor) != 0u && (f1 & kXSAcceptor) != 0u);
}

inline bool xsHBondPossible(int t1, int t2) {
    return xsHBondPossibleFlags(xsFlags(t1), xsFlags(t2));
}

/// AutoDock-Vina conf-independent rotatable-bond normalization.
/// Vina's num_tors_div term evaluates to E / (1 + weight_rot * num_tors).
inline float vinaRotNormalization(float nTorsions) {
    return 1.0f / (1.0f + wRotEntropy * nTorsions);
}

/// Decomposed Vina pair energy: steric (gauss1+gauss2+repulsion), hydrophobic, hbond.
struct VinaTerms {
    float steric;
    float hydrophobic;
    float hbond;
    float total;
};

inline VinaTerms vinaPairEnergyDecomposed(int probeType, int proteinType, float r) {
    VinaTerms t = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!xsTypeSupported(probeType) || !xsTypeSupported(proteinType) || r >= 8.0f) {
        return t;
    }

    uint f1 = kVinaXSFlags[probeType];
    uint f2 = kVinaXSFlags[proteinType];
    float d = r - (kVinaXSRadii[probeType] + kVinaXSRadii[proteinType]);

    float dOverHalf = d * 2.0f;
    t.steric += wGauss1 * exp(-(dOverHalf * dOverHalf));

    float dMinus3Over2 = (d - 3.0f) * 0.5f;
    t.steric += wGauss2 * exp(-(dMinus3Over2 * dMinus3Over2));

    if (d < 0.0f) {
        t.steric += wRepulsion * d * d;
    }
    if ((f1 & f2 & kXSHydrophobic) != 0u) {
        t.hydrophobic = wHydrophobic * slopeStep(1.5f, 0.5f, d);
    }
    if (xsHBondPossibleFlags(f1, f2)) {
        t.hbond = wHBond * slopeStep(0.0f, -0.7f, d);
    }
    t.total = t.steric + t.hydrophobic + t.hbond;
    return t;
}

/// Combined Vina pair energy (backward-compatible, used by grid map computation and intramolecular).
inline float vinaPairEnergy(int probeType, int proteinType, float r) {
    return vinaPairEnergyDecomposed(probeType, proteinType, r).total;
}

inline float sampleTypedAffinityMap(
    device const half *affinityMaps,
    device const int32_t *typeIndexLookup,
    int ligType,
    float3 pos,
    constant GridParams &gp)
{
    if (ligType < 0 || ligType >= int(kMaxVinaXSLookup)) {
        return 0.0f;
    }
    int mapIndex = typeIndexLookup[ligType];
    if (mapIndex < 0) {
        return 0.0f;
    }
    device const half *map = affinityMaps + uint(mapIndex) * gp.totalPoints;
    return trilinearInterpolate(map, pos, gp.origin, gp.spacing, gp.dims);
}

// ============================================================================
// MARK: - Analytical Gradient Helpers
// ============================================================================

/// Trilinear interpolation with analytical gradient w.r.t. position.
/// Reads half-precision grid, promotes to float for math.
/// Returns the interpolated value and writes gradient to `grad`.
inline float trilinearInterpolateWithGrad(
    device const half *gridMap,
    float3 pos, float3 origin, float spacing, uint3 dims,
    thread float3 &grad)
{
    float invS = 1.0f / spacing;
    float3 gc = (pos - origin) * invS;

    if (gc.x < 0 || gc.y < 0 || gc.z < 0 ||
        gc.x > float(dims.x - 1) || gc.y > float(dims.y - 1) || gc.z > float(dims.z - 1)) {
        // Out-of-grid: quadratic penalty with gradient
        float dx = gc.x < 0 ? -gc.x : max(gc.x - float(dims.x - 1), 0.0f);
        float dy = gc.y < 0 ? -gc.y : max(gc.y - float(dims.y - 1), 0.0f);
        float dz = gc.z < 0 ? -gc.z : max(gc.z - float(dims.z - 1), 0.0f);
        float sx = gc.x < 0 ? -1.0f : 1.0f;
        float sy = gc.y < 0 ? -1.0f : 1.0f;
        float sz = gc.z < 0 ? -1.0f : 1.0f;
        grad = float3(200.0f * dx * sx, 200.0f * dy * sy, 200.0f * dz * sz) * invS;
        return 100.0f * (dx * dx + dy * dy + dz * dz);
    }

    // Clamp the base cell so a point exactly on the upper face interpolates with frac = 1.
    // A single-node axis (dim 1) has no cell: base and neighbour collapse onto node 0.
    uint ix = min(uint(gc.x), max(dims.x, 2u) - 2u);
    uint iy = min(uint(gc.y), max(dims.y, 2u) - 2u);
    uint iz = min(uint(gc.z), max(dims.z, 2u) - 2u);
    float fx = gc.x - float(ix);
    float fy = gc.y - float(iy);
    float fz = gc.z - float(iz);
    uint nx = dims.x;
    uint slice = nx * dims.y;
    uint dx = (ix + 1u < nx) ? 1u : 0u;
    uint dy = (iy + 1u < dims.y) ? nx : 0u;
    uint dz = (iz + 1u < dims.z) ? slice : 0u;
    uint b00 = iz * slice + iy * nx + ix;
    uint b10 = b00 + dy;
    uint b01 = b00 + dz;
    uint b11 = b01 + dy;

    float c000 = float(gridMap[b00]);
    float c100 = float(gridMap[b00 + dx]);
    float c010 = float(gridMap[b10]);
    float c110 = float(gridMap[b10 + dx]);
    float c001 = float(gridMap[b01]);
    float c101 = float(gridMap[b01 + dx]);
    float c011 = float(gridMap[b11]);
    float c111 = float(gridMap[b11 + dx]);

    // Reuse x- and y-interpolated intermediates for both value and gradient.
    float c00 = mix(c000, c100, fx);
    float c10 = mix(c010, c110, fx);
    float c01 = mix(c001, c101, fx);
    float c11 = mix(c011, c111, fx);
    float c0  = mix(c00,  c10,  fy);
    float c1  = mix(c01,  c11,  fy);
    float val = mix(c0,   c1,   fz);

    grad.x = mix(mix(c100 - c000, c110 - c010, fy), mix(c101 - c001, c111 - c011, fy), fz) * invS;
    grad.y = mix(c10 - c00, c11 - c01, fz) * invS;
    grad.z = (c1 - c0) * invS;

    return val;
}

/// Sample typed affinity map with gradient.
inline float sampleTypedAffinityMapWithGrad(
    device const half *affinityMaps,
    device const int32_t *typeIndexLookup,
    int ligType,
    float3 pos,
    constant GridParams &gp,
    thread float3 &grad)
{
    grad = float3(0);
    if (ligType < 0 || ligType >= int(kMaxVinaXSLookup)) return 0.0f;
    int mapIndex = typeIndexLookup[ligType];
    if (mapIndex < 0) return 0.0f;
    device const half *map = affinityMaps + uint(mapIndex) * gp.totalPoints;
    return trilinearInterpolateWithGrad(map, pos, gp.origin, gp.spacing, gp.dims, grad);
}

/// Vina pair energy with analytical derivative dE/dr.
/// The energy is evaluated with the same expressions as vinaPairEnergyDecomposed so that
/// the gradient pass and the accept/reject verification see identical energies.
inline float vinaPairEnergyWithDeriv(int t1, int t2, float r, thread float &dEdr) {
    dEdr = 0.0f;
    if (!xsTypeSupported(t1) || !xsTypeSupported(t2) || r >= 8.0f) return 0.0f;

    uint f1 = kVinaXSFlags[t1];
    uint f2 = kVinaXSFlags[t2];
    float d = r - (kVinaXSRadii[t1] + kVinaXSRadii[t2]);
    float steric = 0.0f;

    // Gauss1: w1 * exp(-(d/0.5)²)
    float dOverHalf = d * 2.0f;
    float g1 = exp(-(dOverHalf * dOverHalf));
    steric += wGauss1 * g1;
    dEdr += wGauss1 * g1 * (-8.0f * d);

    // Gauss2: w2 * exp(-((d-3)/2)²)
    float dm3h = (d - 3.0f) * 0.5f;
    float g2 = exp(-(dm3h * dm3h));
    steric += wGauss2 * g2;
    dEdr += wGauss2 * g2 * (-dm3h);  // chain rule: d/dd of -(dm3h²) = -dm3h

    // Repulsion: w_rep * d² if d<0
    if (d < 0.0f) {
        steric += wRepulsion * d * d;
        dEdr += 2.0f * wRepulsion * d;
    }

    float hydrophobic = 0.0f;
    if ((f1 & f2 & kXSHydrophobic) != 0u) {
        hydrophobic = wHydrophobic * slopeStep(1.5f, 0.5f, d);
        dEdr += wHydrophobic * slopeStepDeriv(1.5f, 0.5f, d);
    }

    float hbond = 0.0f;
    if (xsHBondPossibleFlags(f1, f2)) {
        hbond = wHBond * slopeStep(0.0f, -0.7f, d);
        dEdr += wHBond * slopeStepDeriv(0.0f, -0.7f, d);
    }

    return steric + hydrophobic + hbond;
}

/// Apply torsion rotations to atom positions (in-place on stack array).
/// For each torsion edge: rotate all downstream atoms around the bond axis.
inline void applyTorsions(
    thread float3              *positions,
    uint                        nAtoms,
    device const DockPose      &pose,
    constant TorsionEdge       *torsionEdges,
    constant int32_t           *movingIndices,
    uint                        numTorsions)
{
    for (uint t = 0; t < numTorsions; t++) {
        float angle = pose.torsions[t];
        if (abs(angle) < 1e-6f) continue;

        TorsionEdge edge = torsionEdges[t];
        float3 pivot = positions[edge.atom1];
        float3 axisVec = positions[edge.atom2] - pivot;
        float axisLenSq = length_squared(axisVec);
        if (axisLenSq < 1e-12f) continue;
        float3 axis = axisVec * rsqrt(axisLenSq);

        // Rodrigues rotation
        float cosA = cos(angle);
        float sinA = sin(angle);
        float oneMinusCos = 1.0f - cosA;

        for (int i = 0; i < edge.movingCount; i++) {
            int atomIdx = movingIndices[edge.movingStart + i];
            if (atomIdx < 0 || uint(atomIdx) >= nAtoms) continue;

            float3 v = positions[atomIdx] - pivot;
            float3 rotated = v * cosA + cross(axis, v) * sinA + axis * (dot(axis, v) * oneMinusCos);
            positions[atomIdx] = pivot + rotated;
        }
    }
}

/// Compute Vina-style ligand intramolecular energy over pre-computed non-excluded pairs.
/// Each pair is packed as a uint32_t: low 16 bits = atom A, high 16 bits = atom B.
/// This replaces the O(N²) bitmask loop with a flat O(numPairs) loop.
inline float intramolecularLigandEnergy(
    thread float3              *positions,
    constant DockLigandAtom    *ligandAtoms,
    uint                        nAtoms,
    constant uint32_t          *intraPairs,
    uint                        numPairs)
{
    float total = 0.0f;
    for (uint p = 0; p < numPairs; p++) {
        uint packed = intraPairs[p];
        uint i = packed & 0xFFFFu;
        uint j = packed >> 16u;
        if (i >= nAtoms || j >= nAtoms) continue;
        float r2 = distance_squared(positions[i], positions[j]);
        if (r2 >= 64.0f) continue;
        total += vinaPairEnergy(ligandAtoms[i].vinaType, ligandAtoms[j].vinaType, sqrt(r2));
    }
    return total;
}

/// Transform all ligand atoms by rigid body + torsions, writing to output array.
inline void transformAtoms(
    thread float3              *outPositions,
    constant DockLigandAtom    *ligandAtoms,
    uint                        nAtoms,
    device const DockPose      &pose,
    constant TorsionEdge       *torsionEdges,
    constant int32_t           *movingIndices,
    uint                        numTorsions)
{
    // Step 1: rigid-body transform (precomputed 3x3 rotation matrix + translation)
    float3x3 rotMat = quatToMat3(pose.rotation);
    float3 trans = pose.translation;
    for (uint a = 0; a < nAtoms; a++) {
        outPositions[a] = rotMat * ligandAtoms[a].position + trans;
    }
    // Step 2: apply torsion rotations (root -> leaf order)
    applyTorsions(outPositions, nAtoms, pose, torsionEdges, movingIndices, numTorsions);
}

// ============================================================================
// MARK: - Pharmacophore Constraint Evaluation
// ============================================================================

/// True when the ligand XS type is set in a constraint's compatibility bitmask.
/// Types outside [0, 32) (e.g. unassigned = -1) never match; shifting by them is undefined.
inline bool constraintTypeCompatible(int vinaType, uint32_t mask) {
    return uint(vinaType) < 32u && ((1u << uint(vinaType)) & mask) != 0u;
}

/// Compute pharmacophore constraint penalty for a pose.
/// For each constraint group (shared groupID), finds the minimum distance from
/// any compatible ligand atom to any constraint target in that group, then applies
/// a smooth quadratic penalty if the distance exceeds the threshold.
/// Group OR-logic: a group is satisfied if ANY member constraint has a compatible
/// ligand atom within its distance threshold.
template <typename PositionPtr>
inline float evaluateConstraintPenalty(
    PositionPtr                  positions,
    constant DockLigandAtom     *ligandAtoms,
    uint                         nAtoms,
    constant PharmacophoreConstraint *constraints,
    constant PharmacophoreParams &params)
{
    if (params.numConstraints == 0 || params.globalScale < 1e-6f) return 0.0f;

    uint nC = min(params.numConstraints, MAX_PHARMACOPHORE_CONSTRAINTS);
    uint nG = min(params.numGroups, MAX_PHARMACOPHORE_CONSTRAINTS);

    // Per-group: track best (minimum) violation and associated strength
    float groupViolation[MAX_PHARMACOPHORE_CONSTRAINTS];
    float groupStrength[MAX_PHARMACOPHORE_CONSTRAINTS];
    for (uint i = 0; i < nG; i++) {
        groupViolation[i] = 1e6f;
        groupStrength[i] = 0.0f;
    }

    for (uint c = 0; c < nC; c++) {
        PharmacophoreConstraint con = constraints[c];
        uint gid = con.groupID;
        if (gid >= nG) continue;

        float bestDist = 1e6f;

        if (con.ligandAtomIndex >= 0 && uint(con.ligandAtomIndex) < nAtoms) {
            // Ligand-side constraint: only check the specified atom
            bestDist = distance(positions[con.ligandAtomIndex], con.position);
        } else {
            // Receptor-side: find closest compatible ligand atom
            for (uint a = 0; a < nAtoms; a++) {
                if (!constraintTypeCompatible(ligandAtoms[a].vinaType, con.compatibleVinaTypes)) continue;
                float d = distance(positions[a], con.position);
                bestDist = min(bestDist, d);
            }
        }

        float violation = max(bestDist - con.distanceThreshold, 0.0f);

        // OR-logic within group: keep the minimum violation
        if (violation < groupViolation[gid]) {
            groupViolation[gid] = violation;
            groupStrength[gid] = con.strength;
        }
    }

    // Sum quadratic penalties across all groups
    float totalPenalty = 0.0f;
    for (uint g = 0; g < nG; g++) {
        float v = groupViolation[g];
        if (v > 0.0f && v < 1e5f) {
            totalPenalty += groupStrength[g] * v * v;
        }
    }

    return totalPenalty * params.globalScale;
}

/// Compute constraint penalty WITH per-atom gradient/force accumulation.
/// Returns the total penalty and adds `gradSign * dE/dpos` to `forces`
/// (default `gradSign = -1.0f` for force = -grad; pass `+1.0f` for +grad).
template <typename PositionPtr, typename ForcePtr>
inline float evaluateConstraintPenaltyWithGrad(
    PositionPtr                  positions,
    ForcePtr                     forces,
    constant DockLigandAtom     *ligandAtoms,
    uint                         nAtoms,
    constant PharmacophoreConstraint *constraints,
    constant PharmacophoreParams &params,
    float                        gradSign = -1.0f)
{
    if (params.numConstraints == 0 || params.globalScale < 1e-6f) return 0.0f;

    uint nC = min(params.numConstraints, MAX_PHARMACOPHORE_CONSTRAINTS);
    uint nG = min(params.numGroups, MAX_PHARMACOPHORE_CONSTRAINTS);

    // Two-pass: first find best per-group, then compute gradient for the best
    float groupViolation[MAX_PHARMACOPHORE_CONSTRAINTS];
    float groupStrength[MAX_PHARMACOPHORE_CONSTRAINTS];
    uint  groupBestConstraint[MAX_PHARMACOPHORE_CONSTRAINTS];
    uint  groupBestAtom[MAX_PHARMACOPHORE_CONSTRAINTS];

    for (uint i = 0; i < nG; i++) {
        groupViolation[i] = 1e6f;
        groupStrength[i] = 0.0f;
        groupBestConstraint[i] = 0;
        groupBestAtom[i] = 0;
    }

    for (uint c = 0; c < nC; c++) {
        PharmacophoreConstraint con = constraints[c];
        uint gid = con.groupID;
        if (gid >= nG) continue;

        if (con.ligandAtomIndex >= 0 && uint(con.ligandAtomIndex) < nAtoms) {
            uint ai = uint(con.ligandAtomIndex);
            float d = distance(positions[ai], con.position);
            float violation = max(d - con.distanceThreshold, 0.0f);
            if (violation < groupViolation[gid]) {
                groupViolation[gid] = violation;
                groupStrength[gid] = con.strength;
                groupBestConstraint[gid] = c;
                groupBestAtom[gid] = ai;
            }
        } else {
            for (uint a = 0; a < nAtoms; a++) {
                if (!constraintTypeCompatible(ligandAtoms[a].vinaType, con.compatibleVinaTypes)) continue;
                float d = distance(positions[a], con.position);
                float violation = max(d - con.distanceThreshold, 0.0f);
                if (violation < groupViolation[gid]) {
                    groupViolation[gid] = violation;
                    groupStrength[gid] = con.strength;
                    groupBestConstraint[gid] = c;
                    groupBestAtom[gid] = a;
                }
            }
        }
    }

    float totalPenalty = 0.0f;
    for (uint g = 0; g < nG; g++) {
        float v = groupViolation[g];
        if (v > 0.0f && v < 1e5f) {
            float pen = groupStrength[g] * v * v * params.globalScale;
            totalPenalty += pen;

            // Gradient: d(strength * v^2)/d(pos_a) = 2 * strength * v * (pos_a - con.position) / |...|
            uint ai = groupBestAtom[g];
            uint ci = groupBestConstraint[g];
            float3 diff = positions[ai] - constraints[ci].position;
            float dist = length(diff);
            if (dist > 1e-6f) {
                float3 grad = 2.0f * groupStrength[g] * v * params.globalScale * (diff / dist);
                forces[ai] += gradSign * grad;
            }
        }
    }

    return totalPenalty;
}

// ============================================================================
// MARK: - Pose Evaluation Helpers
// ============================================================================

/// Helper: compute total Vina score for a set of transformed atom positions.
/// Applies torsion entropy normalization consistent with scorePoses and evaluatePose.
inline float vinaScorePositions(
    thread float3              *positions,
    constant DockLigandAtom    *ligandAtoms,
    uint                        nAtoms,
    uint                        nTorsions,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gp,
    float                       referenceIntraEnergy,
    constant uint32_t          *intraPairs = nullptr,
    uint                        numIntraPairs = 0)
{
    float3 boxMin = searchBoxMin(gp);
    float3 boxMax = searchBoxMax(gp);

    float totalIntermolecular = 0.0f;
    float penalty = 0.0f;

    for (uint a = 0; a < nAtoms; a++) {
        float3 r = positions[a];

        penalty += outOfBoxPenalty(r, boxMin, boxMax);
        if (!insideGrid(r, gp)) continue;

        totalIntermolecular += sampleTypedAffinityMap(
            affinityMaps, typeIndexLookup, ligandAtoms[a].vinaType, r, gp
        );
    }

    float intraDelta = 0.0f;
    if (intraPairs && numIntraPairs > 0) {
        intraDelta = intramolecularLigandEnergy(positions, ligandAtoms, nAtoms, intraPairs, numIntraPairs)
            - referenceIntraEnergy;
    }

    float nRotF = float(nTorsions);
    float normFactor = vinaRotNormalization(nRotF);
    return (totalIntermolecular + intraDelta) * normFactor + wPenalty * penalty;
}

/// Score a pose fully (transform + evaluate against grids). Returns total Vina energy.
inline float evaluatePose(
    device const DockPose      &pose,
    constant DockLigandAtom    *ligandAtoms,
    uint                        nAtoms,
    uint                        nTorsions,
    constant TorsionEdge       *torsionEdges,
    constant int32_t           *movingIndices,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gp,
    float                       referenceIntraEnergy,
    constant uint32_t          *intraPairs = nullptr,
    uint                        numIntraPairs = 0)
{
    float3 positions[128];
    uint nA = min(nAtoms, 128u);
    // Apply rigid-body + torsion transform
    for (uint a = 0; a < nA; a++) {
        positions[a] = quatRotate(pose.rotation, ligandAtoms[a].position) + pose.translation;
    }
    applyTorsions(positions, nA, pose, torsionEdges, movingIndices, nTorsions);

    float3 boxMin = searchBoxMin(gp);
    float3 boxMax = searchBoxMax(gp);

    float totalIntermolecular = 0.0f;
    float boundaryPenalty = 0.0f;

    for (uint a = 0; a < nA; a++) {
        float3 r = positions[a];

        boundaryPenalty += outOfBoxPenalty(r, boxMin, boxMax);
        if (!insideGrid(r, gp)) continue;

        totalIntermolecular += sampleTypedAffinityMap(
            affinityMaps, typeIndexLookup, ligandAtoms[a].vinaType, r, gp
        );
    }

    float intraDelta = 0.0f;
    if (intraPairs && numIntraPairs > 0) {
        intraDelta = intramolecularLigandEnergy(positions, ligandAtoms, nA, intraPairs, numIntraPairs)
            - referenceIntraEnergy;
    }

    float nRotF = float(nTorsions);
    float normFactor = vinaRotNormalization(nRotF);
    return (totalIntermolecular + intraDelta) * normFactor + wPenalty * boundaryPenalty;
}

/// Constrained version of evaluatePose: includes pharmacophore penalty.
inline float evaluatePoseConstrained(
    device const DockPose      &pose,
    constant DockLigandAtom    *ligandAtoms,
    uint                        nAtoms,
    uint                        nTorsions,
    constant TorsionEdge       *torsionEdges,
    constant int32_t           *movingIndices,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gp,
    float                       referenceIntraEnergy,
    constant uint32_t          *intraPairs,
    uint                        numIntraPairs,
    constant PharmacophoreConstraint *constraints,
    constant PharmacophoreParams &pharmaParams)
{
    float3 positions[128];
    uint nA = min(nAtoms, 128u);
    for (uint a = 0; a < nA; a++) {
        positions[a] = quatRotate(pose.rotation, ligandAtoms[a].position) + pose.translation;
    }
    applyTorsions(positions, nA, pose, torsionEdges, movingIndices, nTorsions);

    float3 boxMin = searchBoxMin(gp);
    float3 boxMax = searchBoxMax(gp);

    float totalIntermolecular = 0.0f;
    float boundaryPenalty = 0.0f;

    for (uint a = 0; a < nA; a++) {
        float3 r = positions[a];
        boundaryPenalty += outOfBoxPenalty(r, boxMin, boxMax);
        if (!insideGrid(r, gp)) continue;
        totalIntermolecular += sampleTypedAffinityMap(
            affinityMaps, typeIndexLookup, ligandAtoms[a].vinaType, r, gp
        );
    }

    float intraDelta = 0.0f;
    if (intraPairs && numIntraPairs > 0) {
        intraDelta = intramolecularLigandEnergy(positions, ligandAtoms, nA, intraPairs, numIntraPairs)
            - referenceIntraEnergy;
    }

    float constraintPen = evaluateConstraintPenalty(
        positions, ligandAtoms, nA, constraints, pharmaParams);

    float nRotF = float(nTorsions);
    float normFactor = vinaRotNormalization(nRotF);
    return (totalIntermolecular + intraDelta) * normFactor + wPenalty * boundaryPenalty + constraintPen;
}

// ============================================================================
// MARK: - GPU Random Number Generation
// ============================================================================

/// PCG-style hash for high-quality pseudorandom numbers on GPU.
/// Returns a uniform float in [0, 1): the top 24 bits are exactly representable, whereas
/// float(word) / float(0xFFFFFFFF) rounds the largest words up to exactly 1.0.
inline float gpuRandom(uint seed, uint seq) {
    uint state = seed * 747796405u + seq * 2891336453u + 1u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word >> 8u) * (1.0f / 16777216.0f);
}

inline float3 randomInsideUnitSphere(uint seed, uint seqBase) {
    for (uint attempt = 0; attempt < 4; attempt++) {
        float3 p = float3(
            gpuRandom(seed, seqBase + attempt * 3 + 0) * 2.0f - 1.0f,
            gpuRandom(seed, seqBase + attempt * 3 + 1) * 2.0f - 1.0f,
            gpuRandom(seed, seqBase + attempt * 3 + 2) * 2.0f - 1.0f
        );
        float r2 = dot(p, p);
        if (r2 > 1e-6f && r2 <= 1.0f) {
            return p;
        }
    }

    float3 dir = float3(
        gpuRandom(seed, seqBase + 16) * 2.0f - 1.0f,
        gpuRandom(seed, seqBase + 17) * 2.0f - 1.0f,
        gpuRandom(seed, seqBase + 18) * 2.0f - 1.0f
    );
    float len = max(length(dir), 1e-6f);
    float radius = pow(gpuRandom(seed, seqBase + 19), 1.0f / 3.0f);
    return dir / len * radius;
}

#endif // DOCKING_COMMON_H
