// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "DockingCommon.h"
#include "InteractionCriteria.h"
#include "SafeMath.h"

// ============================================================================
// MARK: - Drusina v3 Shared Helpers & Constants
// ============================================================================

constant float kVinardoGridRadii[19] = {
    1.95f, 1.95f,                // C_H, C_P (exact arom 1.9 / aliph 2.0 used in explicit scorer)
    1.70f, 1.70f, 1.70f, 1.70f,  // N_P, N_D, N_A, N_DA
    1.60f, 1.60f, 1.60f, 1.60f,  // O_P, O_D, O_A, O_DA
    2.00f, 2.10f,                // S_P, P_P
    1.50f, 1.80f, 2.00f, 2.20f,  // F, Cl, Br, I
    2.20f, 2.30f, 1.20f          // Si, At, MET_D
};

constant float kVinardoWGauss1 = -0.045f;
constant float kVinardoWRep    =  0.800f;
constant float kVinardoWHydro  = -0.035f;
constant float kVinardoWHBond  = -0.600f;

static inline bool d3IsMetalCoord(int t) {
    return t == VINA_N_A || t == VINA_N_DA || t == VINA_N_D ||
           t == VINA_O_A || t == VINA_O_DA || t == VINA_S_P;
}

static inline bool d3IsAcceptorOnly(int t) {
    return t == VINA_O_A || t == VINA_N_A;
}

static inline float d3SmoothGate(float val, float lo, float hi) {
    float t = clamp((val - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float d3SmoothGateDeriv(float val, float lo, float hi) {
    float denom = hi - lo;
    float t = (val - lo) / denom;
    if (t <= 0.0f || t >= 1.0f) return 0.0f;
    return 6.0f * t * (1.0f - t) / denom;
}

static inline float d3Ramp(float x, float inner, float outer) {
    float ax = abs(x);
    if (ax <= inner) return 1.0f;
    if (ax >= outer) return 0.0f;
    return (outer - ax) / (outer - inner);
}

static inline float d3LateralOffset(float3 origin, float3 normal, float3 other) {
    float3 delta = other - origin;
    float axial = dot(delta, normal);
    return sqrt(max(dot(delta, delta) - axial * axial, 0.0f));
}

static inline float3 d3Unit(float3 v) {
    float l2 = dot(v, v);
    return (l2 > 1e-12f) ? (v * rsqrt(l2)) : float3(0.0f);
}

/// Evaluate protein-side donor directional factor for a grid/ligand acceptor at direction `da = unit(acc - prot)`.
static inline float d3EvalProtDonorAngle(
    uint flags, float3 donorVec0, float3 donorVec1, float3 da)
{
    uint kind = (flags >> DRUSINA_PROT_DONOR_KIND_SHIFT) & DRUSINA_PROT_DONOR_KIND_MASK;
    if (kind == 0u) {
        float c = dot(donorVec0, da);
        if ((flags & DRUSINA_PROT_HAS_DONOR_VEC1) != 0u) {
            c = max(c, dot(donorVec1, da));
        }
        return d3SmoothGate(c, 0.35f, 0.85f);
    } else if (kind == 1u) {
        float c = dot(donorVec0, da);
        float s = (c > 0.70f)
            ? (d3SmoothGate(c, -0.10f, 0.50f) * d3SmoothGate(c, 0.99f, 0.70f))
            : d3SmoothGate(c, -0.10f, 0.45f);
        if (dot(donorVec1, donorVec1) > 0.25f) {
            float oop = abs(dot(da, donorVec1));
            s *= d3SmoothGate(oop, 0.75f, 0.35f);
        }
        return s;
    } else {
        float c = dot(donorVec0, da);
        return d3SmoothGate(c, -0.25f, 0.25f);
    }
}

/// Evaluate protein-side acceptor directional factor for a grid/ligand donor at direction `ad = unit(don - prot)`.
static inline float d3EvalProtAccAngle(
    uint flags, float3 accAxis, float3 accPlaneNormal, float3 ad)
{
    uint kind = (flags >> DRUSINA_PROT_ACC_KIND_SHIFT) & DRUSINA_PROT_ACC_KIND_MASK;
    float c = dot(accAxis, ad);
    if (kind == 0u) {
        float s = d3SmoothGate(c, 0.15f, -0.35f);
        if ((flags & DRUSINA_PROT_HAS_ACC_PLANE) != 0u) {
            float oop = abs(dot(ad, accPlaneNormal));
            s *= (0.35f + 0.65f * d3SmoothGate(oop, 0.85f, 0.50f));
        }
        return s;
    } else if (kind == 2u) {
        return d3SmoothGate(c, -0.35f, -0.82f);
    } else {
        return d3SmoothGate(c, 0.25f, -0.20f);
    }
}

/// Evaluate ligand-side donor directional factor for `da = unit(protAcc - ligDon)`.
static inline float d3EvalLigDonorAngle(
    DrusinaLigandAtomV3 la, float3 ligPos, float3 da, threadgroup const float3 *tg_pos, uint nAtoms)
{
    if (la.nbr0 < 0 || uint(la.nbr0) >= nAtoms) return 1.0f;
    uint kind = (la.flags >> DRUSINA_LIG_DONOR_KIND_SHIFT) & DRUSINA_LIG_DONOR_KIND_MASK;
    bool hasNbr1 = (la.nbr1 >= 0 && uint(la.nbr1) < nAtoms);
    if (kind == 0u && hasNbr1) {
        float3 bis = d3Unit(ligPos - 0.5f * (tg_pos[la.nbr0] + tg_pos[la.nbr1]));
        return d3SmoothGate(dot(bis, da), 0.35f, 0.85f);
    } else if (kind == 1u) {
        float3 ax = d3Unit(ligPos - tg_pos[la.nbr0]);
        return d3SmoothGate(dot(ax, da), -0.10f, 0.45f);
    } else {
        if (hasNbr1) {
            float3 bis = d3Unit(ligPos - 0.5f * (tg_pos[la.nbr0] + tg_pos[la.nbr1]));
            return d3SmoothGate(dot(bis, da), -0.20f, 0.30f);
        }
        float3 ax = d3Unit(ligPos - tg_pos[la.nbr0]);
        return d3SmoothGate(dot(ax, da), -0.25f, 0.25f);
    }
}

/// Evaluate ligand-side acceptor directional factor for `ad = unit(protDon - ligAcc)`.
static inline float d3EvalLigAccAngle(
    DrusinaLigandAtomV3 la, float3 ligPos, float3 ad, threadgroup const float3 *tg_pos, uint nAtoms)
{
    if (la.nbr0 < 0 || uint(la.nbr0) >= nAtoms) return 1.0f;
    uint kind = (la.flags >> DRUSINA_LIG_ACC_KIND_SHIFT) & DRUSINA_LIG_ACC_KIND_MASK;
    bool hasNbr1 = (la.nbr1 >= 0 && uint(la.nbr1) < nAtoms);
    float3 axToC;
    if (kind == 2u) {
        axToC = hasNbr1
            ? d3Unit(0.5f * (tg_pos[la.nbr0] + tg_pos[la.nbr1]) - ligPos)
            : d3Unit(tg_pos[la.nbr0] - ligPos);
        return d3SmoothGate(dot(axToC, ad), -0.35f, -0.82f);
    } else if (kind == 0u) {
        axToC = d3Unit(tg_pos[la.nbr0] - ligPos);
        return d3SmoothGate(dot(axToC, ad), 0.15f, -0.35f);
    } else {
        axToC = hasNbr1
            ? d3Unit(0.5f * (tg_pos[la.nbr0] + tg_pos[la.nbr1]) - ligPos)
            : d3Unit(tg_pos[la.nbr0] - ligPos);
        return d3SmoothGate(dot(axToC, ad), 0.25f, -0.20f);
    }
}

/// Protein-side H-bond directional multiplier for a pair (probeType, proteinAtom) with `dirP2L = unit(ligPos - protPos)`.
static inline float d3ProtSideHBFactor(
    uint probeFlags,
    uint pFlags,
    float3 donorVec0,
    float3 donorVec1,
    float donorStrength,
    float3 accAxis,
    float3 accPlaneNormal,
    float accStrength,
    float3 dirP2L,
    float floorAlpha)
{
    if ((pFlags & DRUSINA_PROT_IS_METAL) != 0u) return 1.0f;
    bool hasGeom = false;
    float bestF = 0.0f;
    if (((pFlags & DRUSINA_PROT_HAS_DONOR_GEOM) != 0u) && ((probeFlags & kXSAcceptor) != 0u)) {
        hasGeom = true;
        bestF = max(bestF, d3EvalProtDonorAngle(pFlags, donorVec0, donorVec1, dirP2L) * donorStrength);
    }
    if (((pFlags & DRUSINA_PROT_HAS_ACC_GEOM) != 0u) && ((probeFlags & kXSDonor) != 0u)) {
        hasGeom = true;
        bestF = max(bestF, d3EvalProtAccAngle(pFlags, accAxis, accPlaneNormal, dirP2L) * accStrength);
    }
    if (!hasGeom) return 1.0f;
    return floorAlpha + (1.0f - floorAlpha) * bestF;
}

// ============================================================================
// MARK: - Kernel 1: Drusina v3 Native GPU Affinity Maps (0 ms REMC Overhead!)
// ============================================================================

constant uint kD3MaxBatchTypes = 24u;
constant uint kD3TileSize = 128u;

/// Compute Drusina v3 affinity maps with 3D 8×4×4 AABB brick culling:
///   1. 50/50 Vina + Vinardo steric/hydrophobic base
///   2. Protein-side directional H-bond modulation (explicit H / exact bisectors / C=O planes)
///   3. AutoDock4Zn metal coordination well + softened clash (r_opt - 0.35 Å) + vacant TZ cone
///   4. Acceptor-acceptor (O_A/N_A) close-range lone-pair repulsion (< 3.15 Å)
kernel void computeDrusinaAffinityMaps(
    device half                   *affinityMaps   [[buffer(0)]],
    device const DrusinaProteinAtomV3 *protAtoms  [[buffer(1)]],
    constant GridParams           &params         [[buffer(2)]],
    constant int32_t              *affinityTypes  [[buffer(3)]],
    constant DrusinaV3Params      &d3Params       [[buffer(4)]],
    uint3                          gid            [[thread_position_in_grid]],
    uint                           lid            [[thread_index_in_threadgroup]],
    uint3                          tgPos          [[threadgroup_position_in_grid]],
    uint3                          tgSize         [[threads_per_threadgroup]],
    uint                           simdLane       [[thread_index_in_simdgroup]],
    uint                           simdGroup      [[simdgroup_index_in_threadgroup]])
{
    if (params.numAffinityTypes == 0 || params.totalPoints == 0) return;
    bool active = (gid.x < params.dims.x) && (gid.y < params.dims.y) && (gid.z < params.dims.z);
    uint nx = params.dims.x;
    uint ny = params.dims.y;
    uint pointIdx = active ? (gid.z * nx * ny + gid.y * nx + gid.x) : 0u;
    float3 gridPos = params.origin + float3(gid) * params.spacing;

    uint3 minCoord = tgPos * tgSize;
    uint3 maxCoord = min(minCoord + tgSize - 1u, params.dims - 1u);
    float3 tgMin = params.origin + float3(minCoord) * params.spacing;
    float3 tgMax = params.origin + float3(maxCoord) * params.spacing;

    uint nTypes = min(params.numAffinityTypes, kD3MaxBatchTypes);
    uint nProt = d3Params.numPocketProteinAtoms;
    float vBlend = d3Params.vinardoBlend;
    float vInv = 1.0f - vBlend;
    float hbFloor = d3Params.gridDirHBFloor;
    float wMetGrid = d3Params.wMetalGrid;
    float wOO = d3Params.wOORepulsion;

    // Compacted tile of protein indices within 8 Å of this 3D brick's AABB (only 512 bytes of TG memory!)
    threadgroup uint tileIdx[kD3TileSize];
    threadgroup uint sgCounts[4];

    constexpr uint batchWidth = 8u;
    for (uint first = 0u; first < nTypes; first += batchWidth) {
        int   probeTypes[batchWidth];
        float probeVinaRad[batchWidth];
        float probeVnrdRad[batchWidth];
        uint  probeFlags[batchWidth];
        bool  probeValid[batchWidth];
        bool  probeMetCoord[batchWidth];
        bool  probeAccOnly[batchWidth];
        float totalE[batchWidth];
        float hbAccum[batchWidth];
        float n6 = 0.0f;
        float3 dirSum = float3(0.0f);

        #pragma unroll
        for (uint t = 0u; t < batchWidth; t++) {
            int pt = (first + t < nTypes) ? affinityTypes[first + t] : -1;
            bool ok = xsTypeSupported(pt);
            probeTypes[t] = pt;
            probeValid[t] = ok;
            probeVinaRad[t] = ok ? kVinaXSRadii[pt] : 0.0f;
            probeVnrdRad[t] = ok ? kVinardoGridRadii[pt] : 0.0f;
            probeFlags[t] = ok ? kVinaXSFlags[pt] : 0u;
            probeMetCoord[t] = ok && d3IsMetalCoord(pt);
            probeAccOnly[t] = ok && d3IsAcceptorOnly(pt);
            totalE[t] = 0.0f;
            hbAccum[t] = 0.0f;
        }

        for (uint base = 0u; base < nProt; base += kD3TileSize) {
            uint tileCount = min(kD3TileSize, nProt - base);
            bool keep = false;
            uint myAtom = base + lid;
            if (lid < tileCount) {
                int pType = protAtoms[myAtom].vinaType;
                if (xsTypeSupported(pType)) {
                    float3 pPos = protAtoms[myAtom].position;
                    float3 clamped = clamp(pPos, tgMin, tgMax);
                    keep = distance_squared(pPos, clamped) < 64.0f;
                }
            }

            uint kVal = keep ? 1u : 0u;
            uint lanePrefix = simd_prefix_exclusive_sum(kVal);
            if (simdLane == 31u) sgCounts[simdGroup] = lanePrefix + kVal;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sgOffset = 0u;
            for (uint s = 0u; s < simdGroup; s++) sgOffset += sgCounts[s];
            uint keptCount = sgCounts[0] + sgCounts[1] + sgCounts[2] + sgCounts[3];

            if (keep) {
                tileIdx[sgOffset + lanePrefix] = myAtom;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active && keptCount > 0u) {
                for (uint i = 0u; i < keptCount; i++) {
                    DrusinaProteinAtomV3 pa = protAtoms[tileIdx[i]];
                    float3 diff = gridPos - pa.position;
                    float r2 = dot(diff, diff);
                    if (r2 >= 64.0f) continue;
                    float r = max(sqrt(r2), 0.1f);
                    float3 dirP2L = diff / r;
                    if (r2 < 36.0f) {
                        n6 += 1.0f;
                        dirSum -= dirP2L; // unit vector from grid voxel toward protein atom
                    }

                    int pT = pa.vinaType;
                    float pVinaRad = kVinaXSRadii[pT];
                    float pVnrdRad = pa.vinardoRadius;
                    uint pXS = kVinaXSFlags[pT];
                    uint pFlags = pa.flags;
                    bool isMetal = (pFlags & DRUSINA_PROT_IS_METAL) != 0u;
                    bool protAccOnly = d3IsAcceptorOnly(pT);

                    #pragma unroll
                    for (uint t = 0u; t < batchWidth; t++) {
                        if (!probeValid[t]) continue;
                        uint f1 = probeFlags[t];

                        // --- Vina terms ---
                        float dV = r - (probeVinaRad[t] + pVinaRad);
                        float dV2 = dV * 2.0f;
                        float dVf = (dV - 3.0f) * 0.5f;
                        float eVina = wGauss1 * exp(-(dV2 * dV2))
                                    + wGauss2 * exp(-(dVf * dVf));
                        float vinaRep = (dV < 0.0f) ? (wRepulsion * dV * dV) : 0.0f;
                        eVina += vinaRep;
                        bool isHydro = ((f1 & pXS & kXSHydrophobic) != 0u);
                        if (isHydro) {
                            eVina += wHydrophobic * slopeStep(1.5f, 0.5f, dV);
                        }

                        // --- Vinardo terms ---
                        float dN = r - (probeVnrdRad[t] + pVnrdRad);
                        float dNOver = dN * 1.25f; // / 0.8
                        float eVnrd = kVinardoWGauss1 * exp(-(dNOver * dNOver));
                        float vnrdRep = (dN < 0.0f) ? (kVinardoWRep * dN * dN) : 0.0f;
                        eVnrd += vnrdRep;
                        if (isHydro) {
                            eVnrd += kVinardoWHydro * clamp((2.5f - dN) * 0.4f, 0.0f, 1.0f);
                        }

                        float e = d3Params.nonHBScale * (vInv * eVina + vBlend * eVnrd);

                        // --- Protein-side directional H-bond modulation (enclosure-scaled below!) ---
                        // Exclude metals here: metal coordination is handled cleanly by AutoDock4Zn below
                        // (prevents sulfonyl S=O from stealing fake 1.95x Vina MET_D H-bond energy!).
                        if (!isMetal && xsHBondPossibleFlags(f1, pXS)) {
                            float hbV = wHBond * slopeStep(0.0f, -0.7f, dV);
                            float hbN = kVinardoWHBond * clamp(-dN / 0.6f, 0.0f, 1.0f);
                            float hbBase = vInv * hbV + vBlend * hbN;
                            if (hbBase < -1e-6f) {
                                float pFac = d3ProtSideHBFactor(
                                    f1, pFlags, pa.donorVec0, pa.donorVec1, pa.donorStrength,
                                    pa.accAxis, pa.accPlaneNormal, pa.accStrength, dirP2L, hbFloor);
                                hbAccum[t] += hbBase * pFac;
                            }
                        }

                        // --- AutoDock4Zn metal clash softening + coordination well + TZ cone ---
                        if (isMetal && probeMetCoord[t] && r < 3.6f) {
                            int pProbeT = probeTypes[t];
                            float rOpt = (pProbeT == VINA_S_P) ? (pa.metalOptDist + 0.25f) : pa.metalOptDist;
                            float rClash = rOpt - 0.22f;
                            float oldRep = d3Params.nonHBScale * (vInv * vinaRep + vBlend * vnrdRep);
                            float dSoft = r - rClash;
                            float newRep = (dSoft < 0.0f) ? (1.8f * dSoft * dSoft) : 0.0f;
                            e += (newRep - oldRep);
                            float wDist = d3Ramp(r - rOpt, 0.25f, 0.70f);
                            if (wDist > 0.0f) {
                                float dirBonus = 1.0f;
                                if ((pFlags & DRUSINA_PROT_HAS_METAL_TZ) != 0u) {
                                    float cosTZ = dot(dirP2L, pa.donorVec1);
                                    dirBonus = 0.65f + 0.55f * d3SmoothGate(cosTZ, 0.15f, 0.80f);
                                }
                                // Favor N/OH/thiolate coordinators over neutral O_A (prevents sulfonyl S=O pinching!)
                                float typeScale = (pProbeT == VINA_O_A) ? 0.55f
                                                : ((pProbeT == VINA_S_P) ? 0.70f : 1.15f);
                                e -= wMetGrid * typeScale * wDist * dirBonus;
                            }
                        }

                        // --- Acceptor-acceptor lone-pair repulsion (Bissantz p. 5066) ---
                        if (protAccOnly && probeAccOnly[t] && r < 3.15f) {
                            float oo = clamp((3.15f - r) / 0.65f, 0.0f, 1.5f);
                            e += wOO * oo * oo;
                        }

                        totalE[t] += e;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            // 3D Concave Pocket Enclosure (Glide XP / Williams 2013 / Bissantz 2010):
            // flat exterior surface -> encl ~ 0.0; deep concave binding pocket -> encl ~ 0.75-0.85.
            float encl = clamp((n6 - 5.0f) / 16.0f, 0.0f, 1.0f)
                       * (1.0f - clamp(length(dirSum) / max(n6, 1.0f), 0.0f, 1.0f));
            float hbScale = d3Params.wHBExposed + (d3Params.wHBBuried - d3Params.wHBExposed) * encl;
            float dangGridPen = (n6 < 3.0f && d3Params.wSurfaceDangling > 0.0f)
                              ? (0.04f * d3Params.wSurfaceDangling * (3.0f - n6) / 3.0f) : 0.0f;
            #pragma unroll
            for (uint t = 0u; t < batchWidth; t++) {
                if (first + t < nTypes) {
                    float val = totalE[t] + hbAccum[t] * hbScale + dangGridPen;
                    if (probeValid[t] && ((probeFlags[t] & kXSHydrophobic) != 0u)) {
                        val -= d3Params.wHydroEncl * encl;
                    }
                    affinityMaps[(first + t) * params.totalPoints + pointIdx] =
                        half(clamp(val, -100.0f, 10000.0f));
                }
            }
        }
    }
}

// ============================================================================
// MARK: - Kernel 2: SIMD Cooperative Transform Helper
// ============================================================================

static inline void d3TransformAtomsSIMD(
    threadgroup float3      *tg_pos,
    constant DockLigandAtom *ligandAtoms,
    uint                     nAtoms,
    float3                   translation,
    float4                   rotation,
    float2                   torsions,
    constant TorsionEdge    *torsionEdges,
    constant int32_t        *movingIndices,
    uint                     nTorsions,
    uint                     lane)
{
    float3x3 rotMat = quatToMat3(rotation);
    for (uint a = lane; a < nAtoms; a += 32u) {
        tg_pos[a] = rotMat * ligandAtoms[a].position + translation;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < nTorsions; t++) {
        uint srcLane = (t < 26u) ? (t + 6u) : (t - 26u);
        float angle = (t < 26u) ? simd_shuffle(torsions.x, srcLane) : simd_shuffle(torsions.y, srcLane);
        if (abs(angle) < 1e-6f) continue;
        TorsionEdge edge = torsionEdges[t];
        if (edge.movingCount <= 0 || edge.atom1 < 0 || uint(edge.atom1) >= nAtoms
            || edge.atom2 < 0 || uint(edge.atom2) >= nAtoms) continue;
        float3 pivot = tg_pos[edge.atom1];
        float3 axisVec = tg_pos[edge.atom2] - pivot;
        float axisLen = length(axisVec);
        if (axisLen < 1e-6f) continue;
        float3 axis = axisVec / axisLen;
        float cosA = cos(angle);
        float sinA = sin(angle);
        float oneMinusCos = 1.0f - cosA;
        for (int i = int(lane); i < edge.movingCount; i += 32) {
            int atomIdx = movingIndices[edge.movingStart + i];
            if (atomIdx < 0 || uint(atomIdx) >= nAtoms) continue;
            float3 v = tg_pos[atomIdx] - pivot;
            tg_pos[atomIdx] = pivot + v * cosA + cross(axis, v) * sinA + axis * (dot(axis, v) * oneMinusCos);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void d3TransformPoseSIMD(
    threadgroup float3      *tg_pos,
    constant DockLigandAtom *ligandAtoms,
    uint                     nAtoms,
    device const DockPose   &pose,
    constant TorsionEdge    *torsionEdges,
    constant int32_t        *movingIndices,
    uint                     nTorsions,
    uint                     lane)
{
    float3x3 rotMat = quatToMat3(pose.rotation);
    float3 trans = pose.translation;
    for (uint a = lane; a < nAtoms; a += 32u) {
        tg_pos[a] = rotMat * ligandAtoms[a].position + trans;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < nTorsions; t++) {
        float angle = pose.torsions[t];
        if (abs(angle) < 1e-6f) continue;
        TorsionEdge edge = torsionEdges[t];
        if (edge.movingCount <= 0 || edge.atom1 < 0 || uint(edge.atom1) >= nAtoms
            || edge.atom2 < 0 || uint(edge.atom2) >= nAtoms) continue;
        float3 pivot = tg_pos[edge.atom1];
        float3 axisVec = tg_pos[edge.atom2] - pivot;
        float axisLen = length(axisVec);
        if (axisLen < 1e-6f) continue;
        float3 axis = axisVec / axisLen;
        float cosA = cos(angle);
        float sinA = sin(angle);
        float oneMinusCos = 1.0f - cosA;
        for (int i = int(lane); i < edge.movingCount; i += 32) {
            int atomIdx = movingIndices[edge.movingStart + i];
            if (atomIdx < 0 || uint(atomIdx) >= nAtoms) continue;
            float3 v = tg_pos[atomIdx] - pivot;
            tg_pos[atomIdx] = pivot + v * cosA + cross(axis, v) * sinA + axis * (dot(axis, v) * oneMinusCos);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// MARK: - Kernel 3: Full Explicit Drusina v3 SIMD Scorer (32 lanes / pose)
// ============================================================================

/// Score poses with the complete, literature-calibrated Drusina v3 potential.
/// One SIMD group (32 threads) per pose. Dispatch `populationSize` threadgroups of width 32.
kernel void scorePosesDrusinaV3SIMD(
    device DockPose                  *poses           [[buffer(0)]],
    constant DockLigandAtom          *ligandAtoms     [[buffer(1)]],
    constant DrusinaLigandAtomV3     *ligV3           [[buffer(2)]],
    device const DrusinaProteinAtomV3 *protV3         [[buffer(3)]],
    constant GridParams              &gridParams      [[buffer(4)]],
    constant GAParams                &gaParams        [[buffer(5)]],
    constant TorsionEdge             *torsionEdges    [[buffer(6)]],
    constant int32_t                 *movingIndices   [[buffer(7)]],
    constant uint32_t                *intraPairs      [[buffer(8)]],
    constant DrusinaV3Params         &d3              [[buffer(9)]],
    constant DrusinaMetalV3          *metals          [[buffer(10)]],
    constant ProteinRingGPU          *proteinRings    [[buffer(11)]],
    constant DrusinaLigandRingV3     *ligandRings     [[buffer(12)]],
    constant DrusinaAmideV3          *amides          [[buffer(13)]],
    constant DrusinaSaltBridgeGroupV3 *sbGroups       [[buffer(14)]],
    constant HalogenBondInfo         *halogens        [[buffer(15)]],
    constant DrusinaFluorineV3       *fluorines       [[buffer(16)]],
    constant PharmacophoreConstraint *pharmaConstraints [[buffer(17)]],
    constant PharmacophoreParams     &pharmaParams    [[buffer(18)]],
    constant DrusinaTorsionV3        *torsionsV3      [[buffer(19)]],
    constant Drusina14PairV3         *pairs14         [[buffer(20)]],
    uint                              tgIdx           [[threadgroup_position_in_grid]],
    uint                              lane            [[thread_index_in_threadgroup]])
{
    if (tgIdx >= gaParams.populationSize) return;

    device DockPose &pose = poses[tgIdx];
    uint nAtoms = min(gaParams.numLigandAtoms, 128u);
    uint nTorsions = min(gaParams.numTorsions, 32u);

    threadgroup float3 tg_pos[128];
    threadgroup uint   tg_contacts5[128];
    threadgroup uint   tg_satisfied[128];
    threadgroup uint   tg_protTile[32];

    d3TransformPoseSIMD(tg_pos, ligandAtoms, nAtoms, pose, torsionEdges, movingIndices, nTorsions, lane);

    for (uint a = lane; a < nAtoms; a += 32u) {
        tg_contacts5[a] = 0u;
        tg_satisfied[a] = 0u;
    }

    float3 boxMin = searchBoxMin(gridParams);
    float3 boxMax = searchBoxMax(gridParams);

    float3 laneCent = float3(0.0f);
    float lanePen = 0.0f;
    for (uint a = lane; a < nAtoms; a += 32u) {
        float3 r = tg_pos[a];
        laneCent += r;
        lanePen += outOfBoxPenalty(r, boxMin, boxMax);
    }
    float3 ligCentroid = simd_sum(laneCent) / float(max(nAtoms, 1u));
    float boundaryPen = simd_sum(lanePen);

    float laneMaxR2 = 0.0f;
    for (uint a = lane; a < nAtoms; a += 32u) {
        laneMaxR2 = max(laneMaxR2, distance_squared(tg_pos[a], ligCentroid));
    }
    float cullR = sqrt(simd_max(laneMaxR2)) + 8.0f + 1e-4f;
    float cullR2 = cullR * cullR;

    simdgroup_barrier(mem_flags::mem_threadgroup);

    // --- 1. Pairwise explicit Vina+Vinardo + 100% Enclosure-Scaled FullDirHB + O...O + Contacts ---
    // Distribute ligand atoms across the 32 SIMD lanes with warp-uniform cooperative protV3 culling
    // so all 32 lanes cull protV3 in parallel (32x fewer checks) and read surviving protV3 in lockstep.
    float vBlend = d3.vinardoBlend;
    float vInv = 1.0f - vBlend;
    float hbFloor = d3.explicitDirHBFloor;
    uint nProt = d3.numPocketProteinAtoms;

    float laneSteric   = 0.0f;
    float laneHydro    = 0.0f;
    float laneHBond    = 0.0f;
    float laneOO       = 0.0f;
    float laneEncl     = 0.0f;
    float laneDangling = 0.0f;
    float laneElec     = 0.0f;

    for (uint aBase = 0u; aBase < nAtoms; aBase += 32u) {
        uint a = aBase + lane;
        bool atomValid = false;
        float3 aPos = float3(0.0f);
        DrusinaLigandAtomV3 la;
        int lT = -1;
        float lVinaRad = 0.0f;
        float lVnrdRad = 0.0f;
        uint lXS = 0u;
        bool lAccOnly = false;
        float qLig = 0.0f;
        if (a < nAtoms) {
            aPos = tg_pos[a];
            la = ligV3[a];
            lT = la.vinaType;
            atomValid = xsTypeSupported(lT);
            if (atomValid) {
                lVinaRad = kVinaXSRadii[lT];
                lVnrdRad = la.vinardoRadius;
                lXS = kVinaXSFlags[lT];
                lAccOnly = d3IsAcceptorOnly(lT);
                qLig = ligandAtoms[a].charge;
            }
        }
        uint c5 = 0u;
        uint sat = 0u;
        float n6 = 0.0f;
        float3 dirSum = float3(0.0f);
        float atomHBond = 0.0f;
        float atomCoul = 0.0f;

        for (uint pBase = 0u; pBase < nProt; pBase += 32u) {
            uint pCand = pBase + lane;
            bool keep = false;
            if (pCand < nProt) {
                float3 cPos = protV3[pCand].position;
                if (distance_squared(cPos, ligCentroid) < cullR2) {
                    keep = xsTypeSupported(protV3[pCand].vinaType);
                }
            }
            uint off = simd_prefix_exclusive_sum(keep ? 1u : 0u);
            uint nKeep = simd_sum(keep ? 1u : 0u);
            if (keep) tg_protTile[off] = pCand;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (atomValid && nKeep > 0u) {
                for (uint k = 0u; k < nKeep; k++) {
                    uint p = tg_protTile[k];
                    float3 pPos = protV3[p].position;
                    float3 diff = aPos - pPos;
                    float r2 = dot(diff, diff);
                    if (r2 >= 64.0f) continue;
                    if (r2 < 25.0f) c5++;

                    DrusinaProteinAtomV3 pa = protV3[p];
                    int pT = pa.vinaType;
                    float r = max(sqrt(r2), 0.1f);
                    float3 dirP2L = diff / r; // prot -> lig
                    if (r2 < 36.0f) {
                        n6 += 1.0f;
                        dirSum -= dirP2L; // unit vector from ligand atom toward protein
                    }
                    float pVinaRad = kVinaXSRadii[pT];
                    float pVnrdRad = pa.vinardoRadius;
                    uint pXS = kVinaXSFlags[pT];

                    // Vina
                    float dV = r - (lVinaRad + pVinaRad);
                    float dV2 = dV * 2.0f;
                    float dVf = (dV - 3.0f) * 0.5f;
                    float sV = wGauss1 * exp(-(dV2 * dV2)) + wGauss2 * exp(-(dVf * dVf));
                    if (dV < 0.0f) sV += wRepulsion * dV * dV;

                    // Vinardo
                    float dN = r - (lVnrdRad + pVnrdRad);
                    float dNOver = dN * 1.25f;
                    float sN = kVinardoWGauss1 * exp(-(dNOver * dNOver));
                    if (dN < 0.0f) sN += kVinardoWRep * dN * dN;

                    laneSteric += d3.nonHBScale * (vInv * sV + vBlend * sN);

                    if ((lXS & pXS & kXSHydrophobic) != 0u) {
                        float hyV = wHydrophobic * slopeStep(1.5f, 0.5f, dV);
                        float hyN = kVinardoWHydro * clamp((2.5f - dN) * 0.4f, 0.0f, 1.0f);
                        laneHydro += d3.nonHBScale * (vInv * hyV + vBlend * hyN);
                    }

                    // Full Donor+Acceptor Directional H-Bond * Bissantz/Labute Strength
                    // Metals excluded here: handled cleanly by AutoDock4Zn metal coordination below.
                    uint pFlags = pa.flags;
                    if (((pFlags & DRUSINA_PROT_IS_METAL) == 0u) && xsHBondPossibleFlags(lXS, pXS)) {
                        float hbV = wHBond * slopeStep(0.0f, -0.7f, dV);
                        float hbN = kVinardoWHBond * clamp(-dN / 0.6f, 0.0f, 1.0f);
                        float hbBase = vInv * hbV + vBlend * hbN;
                        if (hbBase < -1e-6f || r <= 3.55f) {
                            float fFac = 1.0f;
                            float3 dirL2P = -dirP2L;  // lig -> prot
                            bool hasGeom = false;
                            float bestF = 0.0f;
                            // Protein donor -> Ligand acceptor
                            if (((pFlags & DRUSINA_PROT_HAS_DONOR_GEOM) != 0u) && ((lXS & kXSAcceptor) != 0u)) {
                                hasGeom = true;
                                float pAng = d3EvalProtDonorAngle(pFlags, pa.donorVec0, pa.donorVec1, dirP2L);
                                float ps = pa.donorStrength;
                                if ((la.flags & DRUSINA_LIG_HAS_ACC_GEOM) != 0u) {
                                    float laAng = d3EvalLigAccAngle(la, aPos, dirL2P, tg_pos, nAtoms);
                                    bestF = max(bestF, pAng * laAng * sqrt(ps * la.accStrength));
                                } else {
                                    bestF = max(bestF, pAng * ps);
                                }
                            }
                            // Ligand donor -> Protein acceptor
                            if (((pFlags & DRUSINA_PROT_HAS_ACC_GEOM) != 0u) && ((lXS & kXSDonor) != 0u)) {
                                hasGeom = true;
                                float pAng = d3EvalProtAccAngle(pFlags, pa.accAxis, pa.accPlaneNormal, dirP2L);
                                float ps = pa.accStrength;
                                if ((la.flags & DRUSINA_LIG_HAS_DONOR_GEOM) != 0u) {
                                    float laAng = d3EvalLigDonorAngle(la, aPos, dirL2P, tg_pos, nAtoms);
                                    bestF = max(bestF, pAng * laAng * sqrt(ps * la.donorStrength));
                                } else {
                                    bestF = max(bestF, pAng * ps);
                                }
                            }
                            if (hasGeom) {
                                fFac = hbFloor + (1.0f - hbFloor) * bestF;
                            }
                            atomHBond += hbBase * fFac;
                            if (r >= 2.20f && r <= 3.55f && fFac > 0.20f) {
                                sat = 1u;
                            }
                        }
                    }

                    // O...O lone-pair repulsion
                    if (lAccOnly && d3IsAcceptorOnly(pT) && r < 3.15f) {
                        float oo = clamp((3.15f - r) / 0.65f, 0.0f, 1.5f);
                        laneOO += d3.wOORepulsion * oo * oo;
                    }

                    // Explicit-H AMBER ff14SB x MMFF94 ligand screened Coulomb (non-metal; Ratio=2.36x on CASF-2016!)
                    if (abs(qLig) > 1e-4f && ((pFlags & DRUSINA_PROT_IS_METAL) == 0u)) {
                        float qP = pa.charge;
                        float qH = float(pa._pad1) * 0.001f;
                        float fCut = clamp((8.0f - r) * 0.5f, 0.0f, 1.0f);
                        if (abs(qP) > 1e-4f) {
                            float rEff = max(r, 2.0f);
                            atomCoul += 83.0f * (qLig * qP) / (rEff * rEff) * fCut;
                        }
                        if (qH > 1e-4f && ((pFlags & DRUSINA_PROT_HAS_DONOR_GEOM) != 0u)) {
                            uint dKind = (pFlags >> DRUSINA_PROT_DONOR_KIND_SHIFT) & DRUSINA_PROT_DONOR_KIND_MASK;
                            if (dKind == 0u) {
                                float3 hPos0 = pPos + 1.01f * pa.donorVec0;
                                float rH0 = max(distance(aPos, hPos0), 1.8f);
                                atomCoul += 83.0f * (qLig * qH) / (rH0 * rH0) * fCut;
                                if ((pFlags & DRUSINA_PROT_HAS_DONOR_VEC1) != 0u) {
                                    float3 hPos1 = pPos + 1.01f * pa.donorVec1;
                                    float rH1 = max(distance(aPos, hPos1), 1.8f);
                                    atomCoul += 83.0f * (qLig * qH) / (rH1 * rH1) * fCut;
                                }
                            }
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (atomValid) {
            tg_contacts5[a] = c5;
            tg_satisfied[a] = sat;

            // 3D Concave Pocket Enclosure (Glide XP / Williams 2013 / Bissantz 2010):
            // redistributes directional H-bond strength from solvent-exposed surface to deep concave pockets.
            float encl = clamp((n6 - 5.0f) / 16.0f, 0.0f, 1.0f)
                       * (1.0f - clamp(length(dirSum) / max(n6, 1.0f), 0.0f, 1.0f));
            float hbScale = d3.wHBExposed + (d3.wHBBuried - d3.wHBExposed) * encl;
            laneHBond += atomHBond * hbScale;
            if (abs(atomCoul) > 1e-5f) {
                float bur = clamp(float(c5) / 15.0f, 0.0f, 1.0f);
                laneElec += 0.05f * 2.5f * safeTanh(atomCoul * (0.30f + 0.70f * bur) / 2.5f);
            }
            if ((lXS & kXSHydrophobic) != 0u) {
                laneEncl -= d3.wHydroEncl * encl;
            }
            if (n6 < 3.0f) {
                laneDangling += 1.0f;
            }
        }
    }

    float totalSteric   = simd_sum(laneSteric);
    float totalHydro    = simd_sum(laneHydro);
    float totalHBond    = simd_sum(laneHBond);
    float totalOO       = simd_sum(laneOO);
    float totalEncl     = simd_sum(laneEncl);
    float totalDangling = simd_sum(laneDangling);
    float totalElec     = simd_sum(laneElec);

    // --- 2. Intramolecular energy (parallel across 32 lanes) ---
    // Asymmetric Verdonk/Togo damping: penalize intramolecular steric clashes & broken IMHBs
    // at 100% (intraDelta > 0), while damping artificial self-folding attraction to 0.30x!
    float laneIntra = 0.0f;
    uint nPairs = gaParams.numIntraPairs;
    for (uint p = lane; p < nPairs; p += 32u) {
        uint packed = intraPairs[p];
        uint i = packed & 0xFFFFu;
        uint j = packed >> 16u;
        if (i >= nAtoms || j >= nAtoms) continue;
        float dist2 = distance_squared(tg_pos[i], tg_pos[j]);
        if (dist2 < 64.0f) {
            laneIntra += vinaPairEnergy(ligandAtoms[i].vinaType, ligandAtoms[j].vinaType, sqrt(dist2));
        }
    }
    float totalIntra = simd_sum(laneIntra);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Remaining compact geometric terms run on lane 0 (small pocket feature lists, < 20 us!)
    if (lane != 0u) return;

    // --- 3. AutoDock4Zn Metal Coordination (clash fix + best + bidentate + TZ) ---
    // Excludes non-coordinating sulfonyl S=O and sulfonyl S (Bissantz 2010 p. 5074);
    // rewards sulfonamide NH (-SO2-NH-, deprotonated on Zn2+) alongside carboxylate/thiolate.
    float metalE = 0.0f;
    for (uint m = 0u; m < d3.numMetals; m++) {
        float3 mPos = metals[m].position;
        if (distance_squared(mPos, ligCentroid) >= cullR2) continue;
        float rOptBase = metals[m].optDist;
        float best1 = 0.0f;
        int   best1Idx = -1;
        float best1RepDelta = 0.0f;
        float best2 = 0.0f;
        float best2RepDelta = 0.0f;
        for (uint a = 0u; a < nAtoms; a++) {
            int lT = ligV3[a].vinaType;
            if (!d3IsMetalCoord(lT)) continue;
            uint lf = ligV3[a].flags;
            float3 diff = tg_pos[a] - mPos;
            float r = length(diff);
            if ((lf & (DRUSINA_LIG_IS_SULFONYL_O | DRUSINA_LIG_IS_SULFONYL_S)) != 0u) {
                // Non-coordinating sulfonyl S=O / S cannot penetrate the metal coordination sphere (< 2.75 Å)
                if (r < 2.75f) {
                    float ov = 2.75f - r;
                    metalE += 1.8f * ov * ov;
                }
                continue;
            }
            if (r > 3.6f) continue;

            float rOpt = (lT == VINA_S_P) ? (rOptBase + 0.25f) : rOptBase;
            float rClash = rOpt - 0.22f;
            float dV = r - (kVinaXSRadii[lT] + 1.2f);
            float dN = r - (ligV3[a].vinardoRadius + 1.2f);
            float oldRep = d3.nonHBScale * (
                           vInv * ((dV < 0.0f) ? (wRepulsion * dV * dV) : 0.0f)
                         + vBlend * ((dN < 0.0f) ? (kVinardoWRep * dN * dN) : 0.0f));
            float dSoft = r - rClash;
            float newRep = (dSoft < 0.0f) ? (1.8f * dSoft * dSoft) : 0.0f;
            float repDelta = newRep - oldRep;

            float wDist = d3Ramp(r - rOpt, 0.25f, 0.70f);
            if (wDist > 0.0f) {
                float dirBonus = 1.0f;
                if (metals[m].hasTZ != 0 && r > 0.1f) {
                    float cosTZ = dot(diff / r, metals[m].tzVec);
                    dirBonus = 0.65f + 0.55f * d3SmoothGate(cosTZ, 0.15f, 0.80f);
                }
                float chemMult = ((lf & DRUSINA_LIG_IS_SULFONAMIDE_N) != 0u) ? 1.45f
                               : ((ligV3[a].formalCharge < 0 || lT == VINA_S_P) ? 1.25f : 1.0f);
                float sc = -wDist * dirBonus * chemMult;
                if (sc < best1) {
                    if (best1Idx >= 0 && distance(tg_pos[a], tg_pos[best1Idx]) >= 2.0f) {
                        best2 = best1;
                        best2RepDelta = best1RepDelta;
                    }
                    best1 = sc;
                    best1Idx = int(a);
                    best1RepDelta = repDelta;
                } else if (sc < best2 && best1Idx >= 0 && distance(tg_pos[a], tg_pos[best1Idx]) >= 2.0f) {
                    best2 = sc;
                    best2RepDelta = repDelta;
                }
                if (r < rOpt + 0.65f) tg_satisfied[a] = 1u;
            }
        }
        // Only soften metal clash for the coordinating atom(s); non-coordinating atoms keep full Pauli repulsion!
        // Tetrahedral 3-coordinated metals (hasTZ != 0, e.g. Zn(His)3) have 1 vacant site (monodentate).
        float bidentW = (metals[m].hasTZ != 0) ? 0.0f : 0.35f;
        metalE += best1RepDelta + ((metals[m].hasTZ == 0 && best2 < 0.0f) ? best2RepDelta : 0.0f)
                + d3.wMetal * (best1 + bidentW * best2);
    }

    // --- 4. Asymmetric Buried Unsatisfied Polar Desolvation (Bissantz p. 5066, Williams 2013) ---
    float desolvE = 0.0f;
    for (uint a = 0u; a < nAtoms; a++) {
        if (tg_satisfied[a] != 0u) continue;
        uint c = tg_contacts5[a];
        if (c < 12u) continue;
        float burial = clamp(float(c - 12u) / 13.0f, 0.0f, 1.0f);
        uint lf = ligV3[a].flags;
        if ((lf & DRUSINA_LIG_IS_POLAR_DONOR) != 0u) {
            desolvE += d3.wDesolvDonor * burial;
        } else if (((lf & DRUSINA_LIG_IS_POLAR_ACC_ONLY) != 0u) && ((lf & DRUSINA_LIG_IS_SULFONYL_O) == 0u)) {
            float accS = ((lf & DRUSINA_LIG_HAS_ACC_GEOM) != 0u) ? ligV3[a].accStrength : 0.8f;
            desolvE += d3.wDesolvAcceptor * burial * accS;
        }
    }

    // --- 5. Ligand aromatic rings (centroid, normal, in-plane dipole, N-count) ---
    const uint MAX_R = 8u;
    float3 rCent[MAX_R];
    float3 rNorm[MAX_R];
    float3 rDip[MAX_R];
    bool   rHasDip[MAX_R];
    int    rNCount[MAX_R];
    uint   nLR = 0u;

    for (uint lr = 0u; lr < min(d3.numLigandRings, MAX_R); lr++) {
        DrusinaLigandRingV3 ring = ligandRings[lr];
        int nr = min(ring.numAtoms, 6);
        if (nr < 3) continue;
        float3 cent = float3(0.0f);
        int valid = 0;
        for (int i = 0; i < nr; i++) {
            int idx = ring.atomIndices[i];
            if (idx >= 0 && uint(idx) < nAtoms) { cent += tg_pos[idx]; valid++; }
        }
        if (valid < 3) continue;
        cent /= float(valid);

        int i0 = ring.atomIndices[0], i1 = ring.atomIndices[1], i2 = ring.atomIndices[2];
        if (i0 < 0 || i1 < 0 || i2 < 0 || uint(i0) >= nAtoms || uint(i1) >= nAtoms || uint(i2) >= nAtoms) continue;
        float3 nrm = cross(tg_pos[i1] - tg_pos[i0], tg_pos[i2] - tg_pos[i0]);
        float nLen = length(nrm);
        if (nLen < 1e-6f) continue;
        nrm /= nLen;

        float3 dipRaw = float3(0.0f);
        for (int i = 0; i < nr; i++) {
            int idx = ring.atomIndices[i];
            if (idx >= 0 && uint(idx) < nAtoms) {
                dipRaw += ligandAtoms[idx].charge * (tg_pos[idx] - cent);
            }
        }
        float dipLen = length(dipRaw);
        rCent[nLR] = cent;
        rNorm[nLR] = nrm;
        rHasDip[nLR] = (dipLen > 0.05f);
        rDip[nLR] = (dipLen > 0.05f) ? (dipRaw / dipLen) : float3(0.0f);
        rNCount[nLR] = ring.numNitrogen;
        nLR++;
    }

    // --- 6. pi-pi v3 (Togo 2023 heteroarene N-deficiency) ---
    float piPiE = 0.0f;
    if (d3.wPiPi != 0.0f && nLR > 0u) {
        for (uint lr = 0u; lr < nLR; lr++) {
            float3 cent = rCent[lr];
            float3 nrm = rNorm[lr];
            float hetMult = 1.0f + 0.15f * float(min(rNCount[lr], 3));
            float bestUp = 0.0f, bestDn = 0.0f;
            for (uint pr = 0u; pr < d3.numProteinRings; pr++) {
                float3 pc = proteinRings[pr].centroid;
                if (distance_squared(ligCentroid, pc) > cullR2) continue;
                float d = distance(cent, pc);
                if (d < 3.2f || d > 4.9f) continue;
                float dotN = abs(dot(nrm, proteinRings[pr].normal));
                if (dotN < 0.80f) continue;
                if (d3LateralOffset(cent, nrm, pc) > 2.0f) continue;
                float sc = d3.wPiPi * d3SmoothGate(dotN, 0.80f, 1.0f) * d3Ramp(d - 3.90f, 0.30f, 1.0f) * hetMult;
                if (dot(pc - cent, nrm) >= 0.0f) bestUp = min(bestUp, sc);
                else                             bestDn = min(bestDn, sc);
            }
            piPiE += bestUp + bestDn;
        }
    }

    // --- 7. Amide-pi v3 (Harder 2013 antiparallel dipole alignment!) ---
    float amidePiE = 0.0f;
    if (d3.wAmidePi != 0.0f && nLR > 0u) {
        for (uint lr = 0u; lr < nLR; lr++) {
            float3 cent = rCent[lr];
            float3 nrm = rNorm[lr];
            float baseHet = 1.0f + 0.15f * float(min(rNCount[lr], 3));
            float bestUp = 0.0f, bestDn = 0.0f;
            for (uint am = 0u; am < d3.numAmides; am++) {
                float3 ac = amides[am].centroid;
                if (distance_squared(ligCentroid, ac) > cullR2) continue;
                float d = distance(cent, ac);
                if (d < 3.2f || d > 4.85f) continue;
                float dotN = abs(dot(nrm, amides[am].normal));
                if (dotN < 0.80f) continue;
                if (d3LateralOffset(cent, nrm, ac) > 2.0f) continue;
                float dipMult = baseHet;
                if (rHasDip[lr]) {
                    dipMult *= (1.0f - 0.50f * dot(rDip[lr], amides[am].dipole));
                }
                float sc = d3.wAmidePi * d3SmoothGate(dotN, 0.80f, 1.0f) * d3Ramp(d - 3.95f, 0.30f, 0.90f) * dipMult;
                if (dot(ac - cent, nrm) >= 0.0f) bestUp = min(bestUp, sc);
                else                             bestDn = min(bestDn, sc);
            }
            amidePiE += bestUp + bestDn;
        }
    }

    // --- 8. Salt bridge v3 (Donald 2011: heavy-atom N...O, Arg coplanar, bidentate, burial) ---
    float sbE = 0.0f;
    if (d3.wSaltBridge != 0.0f) {
        for (uint g = 0u; g < d3.numSaltBridgeGroups; g++) {
            DrusinaSaltBridgeGroupV3 grp = sbGroups[g];
            if (grp.numAtoms <= 0) continue;
            if (distance_squared(ligCentroid, grp.atom0) > cullR2) continue;
            float bestG = 0.0f;
            bool bidentate = false;
            float3 gCent = grp.atom0;
            if (grp.numAtoms == 2) gCent = 0.5f * (grp.atom0 + grp.atom1);
            else if (grp.numAtoms >= 3) gCent = (grp.atom0 + grp.atom1 + grp.atom2) / 3.0f;

            for (uint a = 0u; a < nAtoms; a++) {
                int fc = ligV3[a].formalCharge;
                if (fc == 0) continue;
                float3 pos = tg_pos[a];
                float d0 = distance(pos, grp.atom0);
                float dMin = d0;
                int closeCount = (d0 <= 3.6f) ? 1 : 0;
                if (grp.numAtoms >= 2) {
                    float d1 = distance(pos, grp.atom1);
                    dMin = min(dMin, d1);
                    if (d1 <= 3.6f) closeCount++;
                }
                if (grp.numAtoms >= 3) {
                    float d2 = distance(pos, grp.atom2);
                    dMin = min(dMin, d2);
                    if (d2 <= 3.6f) closeCount++;
                }
                if (dMin > 4.5f) continue;
                if (fc * grp.chargeSign > 0) {
                    // Same-charge electrostatic repulsion (Donald 2011)
                    sbE += 0.25f * clamp((4.5f - dMin) / 1.5f, 0.0f, 1.5f) * grp.burialFactor;
                    continue;
                }
                if (closeCount >= 2) bidentate = true;
                float sc = d3Ramp(dMin - 2.85f, 0.35f, 1.65f) * grp.burialFactor;
                if (grp.hasPlane != 0) {
                    float zOOP = abs(dot(pos - gCent, grp.planeNormal));
                    sc *= (0.55f + 0.45f * d3SmoothGate(zOOP, 1.8f, 0.6f));
                }
                bestG = min(bestG, d3.wSaltBridge * sc);
            }
            if (bidentate && bestG < 0.0f) bestG *= 1.25f;
            sbE += bestG;
        }
    }

    // --- 9. Halogen v3: Cl/Br/I (I > Br > Cl) + orthogonal C-F...C=O (Bissantz 2010) ---
    float halE = 0.0f;
    if (d3.wHalogen != 0.0f) {
        for (uint h = 0u; h < d3.numHalogens; h++) {
            int hi = halogens[h].halogenAtomIndex;
            int ci = halogens[h].carbonAtomIndex;
            int et = halogens[h].elementType;
            if (hi < 0 || ci < 0 || uint(hi) >= nAtoms || uint(ci) >= nAtoms || et <= 0) continue;
            float optD = (et == 1) ? 3.27f : ((et == 2) ? 3.24f : 3.17f);
            float elemW = (et == 1) ? 0.75f : ((et == 2) ? 1.25f : 1.60f);
            float3 xPos = tg_pos[hi];
            float3 xToC = d3Unit(tg_pos[ci] - xPos);
            float bestH = 0.0f;
            for (uint p = 0u; p < nProt; p++) {
                if (!xsIsAcceptor(protV3[p].vinaType)) continue;
                float3 dv = protV3[p].position - xPos;
                float dist = length(dv);
                if (dist < 2.5f || dist > 3.6f) continue;
                float cosT = dot(xToC, dv / dist);
                if (cosT > -0.766f) continue;
                float sc = d3.wHalogen * elemW * d3SmoothGate(cosT, -0.766f, -1.0f) * d3Ramp(dist - optD, 0.15f, 0.35f);
                bestH = min(bestH, sc);
            }
            halE += bestH;
        }
        // Orthogonal multipolar C-F...C=O
        for (uint f = 0u; f < d3.numFluorines; f++) {
            int fi = fluorines[f].fluorineIndex;
            if (fi < 0 || uint(fi) >= nAtoms) continue;
            float3 fPos = tg_pos[fi];
            float bestF = 0.0f;
            for (uint am = 0u; am < d3.numAmides; am++) {
                float3 pc = amides[am].carbonylC;
                float dfc = distance(fPos, pc);
                if (dfc < 2.9f || dfc > 3.7f) continue;
                if (distance(fPos, amides[am].carbonylO) < 2.9f) continue;
                float cosOrth = abs(dot((fPos - pc) / dfc, amides[am].normal));
                if (cosOrth < 0.60f) continue;
                float sc = d3.wHalogen * 0.50f * d3SmoothGate(cosOrth, 0.60f, 0.90f) * d3Ramp(dfc - 3.30f, 0.20f, 0.45f);
                bestF = min(bestF, sc);
            }
            halE += bestF;
        }
    }

    // --- 10. CH-pi ---
    float chPiE = 0.0f;
    if (d3.wCHPi != 0.0f && d3.numProteinRings > 0u) {
        for (uint pr = 0u; pr < d3.numProteinRings; pr++) {
            float3 pc = proteinRings[pr].centroid;
            if (distance_squared(ligCentroid, pc) > cullR2) continue;
            float3 pn = proteinRings[pr].normal;
            float bestU = 0.0f, bestD = 0.0f;
            for (uint a = 0u; a < nAtoms; a++) {
                if (ligV3[a].vinaType != VINA_C_H) continue;
                if ((ligV3[a].flags & DRUSINA_LIG_IS_AROMATIC) != 0u) continue;
                float3 dv = tg_pos[a] - pc;
                float dist = length(dv);
                if (dist < 3.2f || dist > 4.5f) continue;
                float axial = dot(dv, pn);
                if (sqrt(max(dist * dist - axial * axial, 0.0f)) > 2.0f) continue;
                float cosA = abs(axial) / dist;
                if (cosA < 0.70f) continue;
                float sc = d3.wCHPi * d3SmoothGate(cosA, 0.70f, 1.0f) * d3Ramp(dist - 3.80f, 0.20f, 0.70f);
                if (axial >= 0.0f) bestU = min(bestU, sc);
                else               bestD = min(bestD, sc);
            }
            chPiE += bestU + bestD;
        }
    }

    // --- 11. Torsional Strain & 1-4 Heavy-Atom Clash (Bissantz 2010 / Schärfer 2013) ---
    float torsE = 0.0f;
    for (uint ti = 0u; ti < d3.numTorsionsV3; ti++) {
        DrusinaTorsionV3 tr = torsionsV3[ti];
        if (tr.atom0 < 0 || tr.atom1 < 0 || tr.atom2 < 0 || tr.atom3 < 0 ||
            uint(tr.atom0) >= nAtoms || uint(tr.atom1) >= nAtoms ||
            uint(tr.atom2) >= nAtoms || uint(tr.atom3) >= nAtoms) continue;
        float3 b0 = tg_pos[tr.atom0] - tg_pos[tr.atom1];
        float3 b1 = tg_pos[tr.atom2] - tg_pos[tr.atom1];
        float3 b2 = tg_pos[tr.atom3] - tg_pos[tr.atom2];
        float n1 = length(b1);
        if (n1 < 1e-5f) continue;
        b1 /= n1;
        float3 v = b0 - dot(b0, b1) * b1;
        float3 w = b2 - dot(b2, b1) * b1;
        float phi = atan2(dot(cross(b1, v), w), dot(v, w));
        if (tr.kind == 0) {
            torsE += tr.weight * 0.5f * (1.0f + cos(3.0f * phi));
        } else {
            torsE += tr.weight * 0.5f * (1.0f - cos(2.0f * phi));
        }
    }
    float clash14E = 0.0f;
    if (d3.wClash14 > 0.0f) {
        for (uint p14 = 0u; p14 < d3.numPairs14; p14++) {
            Drusina14PairV3 pr = pairs14[p14];
            if (pr.atom0 < 0 || pr.atom1 < 0 || uint(pr.atom0) >= nAtoms || uint(pr.atom1) >= nAtoms) continue;
            float d = distance(tg_pos[pr.atom0], tg_pos[pr.atom1]);
            if (d < pr.rCut) {
                float ov = pr.rCut - d;
                clash14E += d3.wClash14 * ov * ov;
            }
        }
    }

    // --- 12. Sulfur-pi stacking (Bissantz 2010 p. 5069) ---
    float sulfurPiE = 0.0f;
    if (d3.wSulfurPi != 0.0f) {
        // Protein Met/Cys S -> ligand aromatic rings
        if (nLR > 0u) {
            for (uint p = 0u; p < nProt; p++) {
                if (protV3[p].vinaType != VINA_S_P) continue;
                float3 sPos = protV3[p].position;
                if (distance_squared(sPos, ligCentroid) >= cullR2) continue;
                float bestS = 0.0f;
                for (uint lr = 0u; lr < nLR; lr++) {
                    float3 dv = sPos - rCent[lr];
                    float dist = length(dv);
                    if (dist < 3.3f || dist > 4.6f) continue;
                    float axial = dot(dv, rNorm[lr]);
                    if (sqrt(max(dist * dist - axial * axial, 0.0f)) > 1.8f) continue;
                    float cosA = abs(axial) / dist;
                    if (cosA < 0.65f) continue;
                    bestS = min(bestS, d3.wSulfurPi * d3SmoothGate(cosA, 0.65f, 1.0f) * d3Ramp(dist - 3.90f, 0.25f, 0.70f));
                }
                sulfurPiE += bestS;
            }
        }
        // Ligand S -> protein aromatic rings
        if (d3.numProteinRings > 0u) {
            for (uint a = 0u; a < nAtoms; a++) {
                if (ligV3[a].vinaType != VINA_S_P) continue;
                float bestS = 0.0f;
                for (uint pr = 0u; pr < d3.numProteinRings; pr++) {
                    float3 pc = proteinRings[pr].centroid;
                    if (distance_squared(ligCentroid, pc) > cullR2) continue;
                    float3 dv = tg_pos[a] - pc;
                    float dist = length(dv);
                    if (dist < 3.3f || dist > 4.6f) continue;
                    float axial = dot(dv, proteinRings[pr].normal);
                    if (sqrt(max(dist * dist - axial * axial, 0.0f)) > 1.8f) continue;
                    float cosA = abs(axial) / dist;
                    if (cosA < 0.65f) continue;
                    bestS = min(bestS, d3.wSulfurPi * d3SmoothGate(cosA, 0.65f, 1.0f) * d3Ramp(dist - 3.90f, 0.25f, 0.70f));
                }
                sulfurPiE += bestS;
            }
        }
    }

    float danglingE = d3.wSurfaceDangling * (totalDangling / float(max(nAtoms, 1u)));
    float baseInter = totalSteric + totalHydro + totalHBond;
    float extendedCorr = totalOO + totalEncl + danglingE + totalElec + metalE + desolvE + torsE + clash14E
                       + piPiE + amidePiE + sbE + halE + chPiE + sulfurPiE;
    float intraDeltaRaw = totalIntra - gaParams.referenceIntraEnergy;
    float intraTerm = (d3.useRepulsiveOnlyIntra != 0u && intraDeltaRaw < 0.0f)
                    ? (0.30f * intraDeltaRaw) : intraDeltaRaw;
    float cPen = evaluateConstraintPenalty(tg_pos, ligandAtoms, nAtoms, pharmaConstraints, pharmaParams);
    float normFactor = vinaRotNormalization(float(nTorsions));

    float totalRaw = baseInter + extendedCorr + intraTerm;
    float normalizedE = totalRaw * normFactor;

    pose.stericEnergy      = totalSteric;
    pose.hydrophobicEnergy = totalHydro;
    pose.hbondEnergy       = totalHBond;
    pose.drusinaCorrection = extendedCorr * normFactor;
    pose.torsionPenalty    = normalizedE - totalRaw;
    pose.clashPenalty      = wPenalty * boundaryPen;
    pose.constraintPenalty = cPen;
    pose.energy            = normalizedE + wPenalty * boundaryPen + cPen;
}

// ============================================================================
// MARK: - Kernel 4: Continuous Explicit Drusina v3 SIMD L-BFGS Local Polish
// ============================================================================

static inline float d3LsDot(float2 a, float2 b) {
    return simd_sum(a.x * b.x + a.y * b.y);
}

static inline float d3LsComp(float2 v, uint idx) {
    return simd_shuffle(v.x, idx);
}

static inline float d3LsWrapAngle(float a) {
    a = fmod(a + M_PI_F, 2.0f * M_PI_F);
    if (a < 0.0f) a += 2.0f * M_PI_F;
    return a - M_PI_F;
}

static inline float4 d3LsQuatInc(float4 q, float3 dRot) {
    float angle = length(dRot);
    if (angle < 1e-8f) return q;
    float halfA = 0.5f * angle;
    float3 ax = dRot / angle;
    float4 dq = float4(ax * sin(halfA), cos(halfA));
    return normalize(float4(
        dq.w * q.x + dq.x * q.w + dq.y * q.z - dq.z * q.y,
        dq.w * q.y - dq.x * q.z + dq.y * q.w + dq.z * q.x,
        dq.w * q.z + dq.x * q.y - dq.y * q.x + dq.z * q.w,
        dq.w * q.w - dq.x * q.x - dq.y * q.y - dq.z * q.z));
}

constant float kD3ForceScale = 8192.0f;

static inline void d3AtomicAddForce(threadgroup atomic_int *abuf, uint atomIdx, float3 f) {
    float3 fc = clamp(f, float3(-250000.0f), float3(250000.0f));
    int qx = int(rint(fc.x * kD3ForceScale));
    int qy = int(rint(fc.y * kD3ForceScale));
    int qz = int(rint(fc.z * kD3ForceScale));
    if (qx != 0) atomic_fetch_add_explicit(&abuf[atomIdx * 3u + 0u], qx, memory_order_relaxed);
    if (qy != 0) atomic_fetch_add_explicit(&abuf[atomIdx * 3u + 1u], qy, memory_order_relaxed);
    if (qz != 0) atomic_fetch_add_explicit(&abuf[atomIdx * 3u + 2u], qz, memory_order_relaxed);
}

/// Evaluate continuous explicit Drusina v3 energy + exact analytical per-atom forces.
/// Uses exact radial + angular vector-calculus derivatives, cooperative 32-lane protV3 culling,
/// and 32-lane parallel fixed-point accumulation for intra/1-4/dihedral forces.
static inline float d3ExplicitEnergyAndForce(
    threadgroup const float3      *tg_pos,
    threadgroup float3            *tg_force,
    threadgroup atomic_int        *tg_fAux,
    threadgroup uint              *tg_protTile,
    constant DockLigandAtom       *ligandAtoms,
    constant DrusinaLigandAtomV3  *ligV3,
    uint                           nAtoms,
    device const DrusinaProteinAtomV3 *protV3,
    uint                           nProt,
    constant uint32_t             *intraPairs,
    uint                           nPairs,
    constant Drusina14PairV3      *pairs14,
    constant DrusinaTorsionV3     *torsionsV3,
    constant DrusinaSaltBridgeGroupV3 *sbGroups,
    constant GridParams           &gridParams,
    constant DrusinaV3Params      &d3,
    float                          refIntra,
    float                          normFactor,
    constant PharmacophoreConstraint *pharmaConstraints,
    constant PharmacophoreParams  &pharmaParams,
    bool                           computeForce,
    uint                           lane)
{
    float3 boxMin = searchBoxMin(gridParams);
    float3 boxMax = searchBoxMax(gridParams);

    float3 laneCent = float3(0.0f);
    float laneBound = 0.0f;
    for (uint a = lane; a < nAtoms; a += 32u) {
        float3 r = tg_pos[a];
        laneCent += r;
        float3 bGrad = float3(0.0f);
        laneBound += outOfBoxPenaltyWithGrad(r, boxMin, boxMax, bGrad);
        if (computeForce) tg_force[a] = wPenalty * bGrad;
    }
    float3 ligCent = simd_sum(laneCent) / float(max(nAtoms, 1u));
    float boundary = simd_sum(laneBound);

    float laneMaxR2 = 0.0f;
    for (uint a = lane; a < nAtoms; a += 32u) {
        laneMaxR2 = max(laneMaxR2, distance_squared(tg_pos[a], ligCent));
    }
    float cullR = sqrt(simd_max(laneMaxR2)) + 8.0f + 1e-4f;
    float cullR2 = cullR * cullR;

    float vBlend = d3.vinardoBlend;
    float vInv = 1.0f - vBlend;
    float hbFloor = d3.gridDirHBFloor; // smooth basin floor during continuous L-BFGS
    float wMet = d3.wMetal;
    float wOO = d3.wOORepulsion;

    // Pre-select the single best coordinating ligand atom for each tetrahedral TZ metal
    // so L-BFGS matches scorePosesDrusinaV3SIMD's exact monodentate AutoDock4Zn physics
    // (prevents pulling a 2nd ligand N/O atom onto Zn(His)3 and tilting sulfonamides off-axis!).
    int tzMetalBest[4];
    uint tzMetalIdx[4];
    uint nTZMetals = 0u;
    if (d3.numMetals > 0u) {
        for (uint p = 0u; p < nProt && nTZMetals < 4u; p++) {
            uint pf = protV3[p].flags;
            if ((pf & (DRUSINA_PROT_IS_METAL | DRUSINA_PROT_HAS_METAL_TZ))
                == (DRUSINA_PROT_IS_METAL | DRUSINA_PROT_HAS_METAL_TZ)) {
                tzMetalIdx[nTZMetals] = p;
                float3 mPos = protV3[p].position;
                float rOptBase = protV3[p].metalOptDist;
                float3 tzVec = protV3[p].donorVec1;
                float myBest = 0.0f;
                int myIdx = -1;
                for (uint a = lane; a < nAtoms; a += 32u) {
                    int lt = ligV3[a].vinaType;
                    if (!d3IsMetalCoord(lt)) continue;
                    uint lf = ligV3[a].flags;
                    if ((lf & (DRUSINA_LIG_IS_SULFONYL_O | DRUSINA_LIG_IS_SULFONYL_S)) != 0u) continue;
                    float3 dv = tg_pos[a] - mPos;
                    float rr = length(dv);
                    if (rr >= 3.6f) continue;
                    float rOpt = (lt == VINA_S_P) ? (rOptBase + 0.25f) : rOptBase;
                    float dr = rr - rOpt;
                    float gWell = exp(-(dr * dr) * 5.6689f);
                    float cosTZ = (rr > 0.1f) ? dot(dv / rr, tzVec) : 0.0f;
                    float dirB = 0.65f + 0.55f * d3SmoothGate(cosTZ, 0.15f, 0.80f);
                    float chemM = ((lf & DRUSINA_LIG_IS_SULFONAMIDE_N) != 0u) ? 1.45f
                                : ((ligV3[a].formalCharge < 0 || lt == VINA_S_P) ? 1.25f : 1.0f);
                    float sc = -gWell * dirB * chemM;
                    if (sc < myBest) { myBest = sc; myIdx = int(a); }
                }
                float globalBest = simd_min(myBest);
                int winner = (myBest == globalBest && myIdx >= 0) ? myIdx : 9999;
                int winIdx = simd_min(winner);
                tzMetalBest[nTZMetals] = (winIdx < 9999) ? winIdx : -1;
                nTZMetals++;
            }
        }
    }

    float laneInter = 0.0f;
    for (uint aBase = 0u; aBase < nAtoms; aBase += 32u) {
        uint a = aBase + lane;
        bool atomValid = false;
        float3 aPos = float3(0.0f);
        DrusinaLigandAtomV3 la;
        int lT = -1;
        float lVinaRad = 0.0f;
        float lVnrdRad = 0.0f;
        uint lXS = 0u;
        bool lMetCoord = false;
        bool lAccOnly = false;
        float qLig = 0.0f;
        if (a < nAtoms) {
            aPos = tg_pos[a];
            la = ligV3[a];
            lT = la.vinaType;
            atomValid = xsTypeSupported(lT);
            if (atomValid) {
                lVinaRad = kVinaXSRadii[lT];
                lVnrdRad = la.vinardoRadius;
                lXS = kVinaXSFlags[lT];
                lMetCoord = d3IsMetalCoord(lT);
                lAccOnly = d3IsAcceptorOnly(lT);
                qLig = ligandAtoms[a].charge;
            }
        }
        float3 fAcc = float3(0.0f);
        float3 fHBAcc = float3(0.0f);
        float3 gCoulAcc = float3(0.0f);
        float  eHBAcc = 0.0f;
        float  atomCoul = 0.0f;
        uint   c5 = 0u;
        float  n6 = 0.0f;
        float3 dirSum = float3(0.0f);

        for (uint pBase = 0u; pBase < nProt; pBase += 32u) {
            uint pCand = pBase + lane;
            bool keep = false;
            if (pCand < nProt) {
                float3 cPos = protV3[pCand].position;
                if (distance_squared(cPos, ligCent) < cullR2) {
                    keep = xsTypeSupported(protV3[pCand].vinaType);
                }
            }
            uint off = simd_prefix_exclusive_sum(keep ? 1u : 0u);
            uint nKeep = simd_sum(keep ? 1u : 0u);
            if (keep) tg_protTile[off] = pCand;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (atomValid && nKeep > 0u) {
                for (uint k = 0u; k < nKeep; k++) {
                    uint p = tg_protTile[k];
                    float3 pPos = protV3[p].position;
                    float3 diff = aPos - pPos;
                    float r2 = dot(diff, diff);
                    if (r2 >= 64.0f) continue;
                    if (r2 < 25.0f) c5++;

                    DrusinaProteinAtomV3 pa = protV3[p];
                    int pT = pa.vinaType;
                    float r = max(sqrt(r2), 0.1f);
                    float invR = 1.0f / r;
                    float3 dHat = diff * invR;
                    if (r2 < 36.0f) {
                        n6 += 1.0f;
                        dirSum -= dHat;
                    }
                    float pVinaRad = kVinaXSRadii[pT];
                    float pVnrdRad = pa.vinardoRadius;
                    uint pXS = kVinaXSFlags[pT];
                    uint pFlags = pa.flags;
                    bool isMetal = (pFlags & DRUSINA_PROT_IS_METAL) != 0u;

                    // --- Vina radial ---
                    float dV = r - (lVinaRad + pVinaRad);
                    float dV2 = dV * 2.0f;
                    float expV1 = exp(-(dV2 * dV2));
                    float dVf = (dV - 3.0f) * 0.5f;
                    float expV2 = exp(-(dVf * dVf));
                    float eV = wGauss1 * expV1 + wGauss2 * expV2;
                    float dEdRV = wGauss1 * expV1 * (-8.0f * dV) + wGauss2 * expV2 * (-0.5f * (dV - 3.0f));
                    float repV = (dV < 0.0f) ? (wRepulsion * dV * dV) : 0.0f;
                    float dRepV = (dV < 0.0f) ? (2.0f * wRepulsion * dV) : 0.0f;
                    eV += repV;
                    dEdRV += dRepV;

                    // --- Vinardo radial ---
                    float dN = r - (lVnrdRad + pVnrdRad);
                    float dNOver = dN * 1.25f;
                    float expN1 = exp(-(dNOver * dNOver));
                    float eN = kVinardoWGauss1 * expN1;
                    float dEdRN = kVinardoWGauss1 * expN1 * (-3.125f * dN);
                    float repN = (dN < 0.0f) ? (kVinardoWRep * dN * dN) : 0.0f;
                    float dRepN = (dN < 0.0f) ? (2.0f * kVinardoWRep * dN) : 0.0f;
                    eN += repN;
                    dEdRN += dRepN;

                    if ((lXS & pXS & kXSHydrophobic) != 0u) {
                        eV += wHydrophobic * slopeStep(1.5f, 0.5f, dV);
                        dEdRV += wHydrophobic * slopeStepDeriv(1.5f, 0.5f, dV);
                        eN += kVinardoWHydro * slopeStep(2.5f, 0.0f, dN);
                        dEdRN += kVinardoWHydro * slopeStepDeriv(2.5f, 0.0f, dN);
                    }

                    float ePair = d3.nonHBScale * (vInv * eV + vBlend * eN);
                    float dEdR  = d3.nonHBScale * (vInv * dEdRV + vBlend * dEdRN);
                    float3 fAng = float3(0.0f);

                    // --- Protein-side directional H-bond + exact angular gradient (metals excluded!) ---
                    if (!isMetal && xsHBondPossibleFlags(lXS, pXS)) {
                        float hbV = wHBond * slopeStep(0.0f, -0.7f, dV);
                        float dHbV = wHBond * slopeStepDeriv(0.0f, -0.7f, dV);
                        float hbN = kVinardoWHBond * slopeStep(0.0f, -0.6f, dN);
                        float dHbN = kVinardoWHBond * slopeStepDeriv(0.0f, -0.6f, dN);
                        float hbBase = vInv * hbV + vBlend * hbN;
                        float dHbBase = vInv * dHbV + vBlend * dHbN;
                        if (hbBase < -1e-6f) {
                            float pFac = d3ProtSideHBFactor(
                                lXS, pFlags, pa.donorVec0, pa.donorVec1, pa.donorStrength,
                                pa.accAxis, pa.accPlaneNormal, pa.accStrength, dHat, hbFloor);
                            eHBAcc += hbBase * pFac;
                            if (computeForce) {
                                fHBAcc += (dHbBase * pFac) * dHat;
                                if ((pFlags & DRUSINA_PROT_IS_METAL) == 0u) {
                                    float eps = 1e-3f;
                                    float3 gx = d3Unit(diff + float3(eps, 0.0f, 0.0f));
                                    float3 gy = d3Unit(diff + float3(0.0f, eps, 0.0f));
                                    float3 gz = d3Unit(diff + float3(0.0f, 0.0f, eps));
                                    float fx = d3ProtSideHBFactor(lXS, pFlags, pa.donorVec0, pa.donorVec1, pa.donorStrength,
                                                                  pa.accAxis, pa.accPlaneNormal, pa.accStrength, gx, hbFloor);
                                    float fy = d3ProtSideHBFactor(lXS, pFlags, pa.donorVec0, pa.donorVec1, pa.donorStrength,
                                                                  pa.accAxis, pa.accPlaneNormal, pa.accStrength, gy, hbFloor);
                                    float fz = d3ProtSideHBFactor(lXS, pFlags, pa.donorVec0, pa.donorVec1, pa.donorStrength,
                                                                  pa.accAxis, pa.accPlaneNormal, pa.accStrength, gz, hbFloor);
                                    fHBAcc += hbBase * float3(fx - pFac, fy - pFac, fz - pFac) / eps;
                                }
                            }
                        }
                    }

                    // --- AutoDock4Zn metal clash softening + smooth Gaussian well + exact TZ angular gradient ---
                    if (isMetal && ((la.flags & (DRUSINA_LIG_IS_SULFONYL_O | DRUSINA_LIG_IS_SULFONYL_S)) != 0u) && r < 2.75f) {
                        float ov = r - 2.75f;
                        ePair += 1.8f * ov * ov;
                        dEdR  += 3.6f * ov;
                    }
                    if (isMetal && lMetCoord && ((la.flags & (DRUSINA_LIG_IS_SULFONYL_O | DRUSINA_LIG_IS_SULFONYL_S)) == 0u) && r < 3.6f) {
                        bool allowCoord = true;
                        if ((pFlags & DRUSINA_PROT_HAS_METAL_TZ) != 0u) {
                            for (uint tm = 0u; tm < nTZMetals; tm++) {
                                if (tzMetalIdx[tm] == p) {
                                    allowCoord = (tzMetalBest[tm] == int(a));
                                    break;
                                }
                            }
                        }
                        if (allowCoord) {
                            float rOpt = (lT == VINA_S_P) ? (pa.metalOptDist + 0.25f) : pa.metalOptDist;
                            float rClash = rOpt - 0.22f;
                            ePair -= d3.nonHBScale * (vInv * repV + vBlend * repN);
                            dEdR  -= d3.nonHBScale * (vInv * dRepV + vBlend * dRepN);
                            float dSoft = r - rClash;
                            if (dSoft < 0.0f) {
                                ePair += 1.8f * dSoft * dSoft;
                                dEdR  += 3.6f * dSoft;
                            }
                            float dr = r - rOpt;
                            float gWell = exp(-(dr * dr) * 5.6689f);
                            float dgWell = gWell * (-11.3379f * dr);
                            float dirBonus = 1.0f;
                            float dDirDCos = 0.0f;
                            float cosTZ = 0.0f;
                            if ((pFlags & DRUSINA_PROT_HAS_METAL_TZ) != 0u) {
                                cosTZ = dot(dHat, pa.donorVec1);
                                dirBonus = 0.65f + 0.55f * d3SmoothGate(cosTZ, 0.15f, 0.80f);
                                dDirDCos = 0.55f * d3SmoothGateDeriv(cosTZ, 0.15f, 0.80f);
                            }
                            float chemMult = ((la.flags & DRUSINA_LIG_IS_SULFONAMIDE_N) != 0u) ? 1.45f
                                           : ((la.formalCharge < 0 || lT == VINA_S_P) ? 1.25f : 1.0f);
                            float effW = wMet * chemMult;
                            ePair -= effW * gWell * dirBonus;
                            dEdR  -= effW * dgWell * dirBonus;
                            if (computeForce && abs(dDirDCos) > 1e-8f) {
                                float3 gradCos = (pa.donorVec1 - cosTZ * dHat) * invR;
                                fAng -= (effW * gWell * dDirDCos) * gradCos;
                            }
                        }
                    }

                    // --- O...O lone-pair repulsion ---
                    if (lAccOnly && d3IsAcceptorOnly(pT) && r < 3.15f) {
                        float oo = clamp((3.15f - r) / 0.65f, 0.0f, 1.5f);
                        ePair += wOO * oo * oo;
                        if (r > 3.15f - 1.5f * 0.65f) {
                            dEdR += -2.0f * wOO * oo / 0.65f;
                        }
                    }

                    // --- Explicit-H AMBER ff14SB x MMFF94 ligand electrostatics + analytical gradient ---
                    if (!isMetal && abs(qLig) > 1e-4f) {
                        float qP = pa.charge;
                        float qH = float(pa._pad1) * 0.001f;
                        float fCut = clamp((8.0f - r) * 0.5f, 0.0f, 1.0f);
                        float dfCut = (r > 6.0f && r < 8.0f) ? -0.5f : 0.0f;
                        if (abs(qP) > 1e-4f) {
                            float rEff = max(r, 2.0f);
                            float invR2 = 1.0f / (rEff * rEff);
                            float c0 = 83.0f * (qLig * qP);
                            atomCoul += c0 * invR2 * fCut;
                            if (computeForce) {
                                float dR = (r > 2.0f ? (-2.0f * invR2 * invR) : 0.0f) * fCut + invR2 * dfCut;
                                gCoulAcc += (c0 * dR) * dHat;
                            }
                        }
                        if (qH > 1e-4f && ((pFlags & DRUSINA_PROT_HAS_DONOR_GEOM) != 0u)) {
                            uint dKind = (pFlags >> DRUSINA_PROT_DONOR_KIND_SHIFT) & DRUSINA_PROT_DONOR_KIND_MASK;
                            if (dKind == 0u) {
                                float cH = 83.0f * (qLig * qH);
                                float3 dh0 = aPos - (pPos + 1.01f * pa.donorVec0);
                                float rh0 = max(length(dh0), 0.1f);
                                float rEff0 = max(rh0, 1.8f);
                                float inv0 = 1.0f / (rEff0 * rEff0);
                                atomCoul += cH * inv0 * fCut;
                                if (computeForce) {
                                    if (rh0 > 1.8f) gCoulAcc += (cH * (-2.0f * inv0 / rh0) * fCut) * (dh0 / rh0);
                                    if (dfCut != 0.0f) gCoulAcc += (cH * inv0 * dfCut) * dHat;
                                }
                                if ((pFlags & DRUSINA_PROT_HAS_DONOR_VEC1) != 0u) {
                                    float3 dh1 = aPos - (pPos + 1.01f * pa.donorVec1);
                                    float rh1 = max(length(dh1), 0.1f);
                                    float rEff1 = max(rh1, 1.8f);
                                    float inv1 = 1.0f / (rEff1 * rEff1);
                                    atomCoul += cH * inv1 * fCut;
                                    if (computeForce) {
                                        if (rh1 > 1.8f) gCoulAcc += (cH * (-2.0f * inv1 / rh1) * fCut) * (dh1 / rh1);
                                        if (dfCut != 0.0f) gCoulAcc += (cH * inv1 * dfCut) * dHat;
                                    }
                                }
                            }
                        }
                    }

                    laneInter += ePair;
                    if (computeForce) {
                        fAcc += dEdR * dHat + fAng;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (atomValid) {
            float encl = clamp((n6 - 5.0f) / 16.0f, 0.0f, 1.0f)
                       * (1.0f - clamp(length(dirSum) / max(n6, 1.0f), 0.0f, 1.0f));
            float hbScale = d3.wHBExposed + (d3.wHBBuried - d3.wHBExposed) * encl;
            laneInter += eHBAcc * hbScale;
            if (abs(atomCoul) > 1e-5f) {
                float bur = clamp(float(c5) / 15.0f, 0.0f, 1.0f);
                float scaleB = 0.30f + 0.70f * bur;
                float th = safeTanh(atomCoul * scaleB / 2.5f);
                laneInter += 0.05f * 2.5f * th;
                if (computeForce) {
                    fAcc += (0.05f * scaleB * (1.0f - th * th)) * gCoulAcc;
                }
            }
            // --- Donald 2011 salt bridge + same-charge repulsion (smooth radial energy + force) ---
            if (la.formalCharge != 0 && d3.numSaltBridgeGroups > 0u) {
                int lSign = (la.formalCharge > 0) ? 1 : -1;
                for (uint s = 0u; s < d3.numSaltBridgeGroups; s++) {
                    DrusinaSaltBridgeGroupV3 grp = sbGroups[s];
                    int nGrp = min(grp.numAtoms, 3);
                    float3 bestPos = grp.atom0;
                    float bestD2 = 1e9f;
                    for (int gi = 0; gi < nGrp; gi++) {
                        float3 gp = (gi == 0) ? grp.atom0 : ((gi == 1) ? grp.atom1 : grp.atom2);
                        float d2 = distance_squared(aPos, gp);
                        if (d2 < bestD2) { bestD2 = d2; bestPos = gp; }
                    }
                    if (bestD2 >= 30.25f) continue; // 5.5 Å
                    float d = max(sqrt(bestD2), 0.1f);
                    float3 sbHat = (aPos - bestPos) / d;
                    float wBur = 0.70f + 0.30f * grp.burialFactor;
                    if (lSign * grp.chargeSign < 0) {
                        float wSB = d3.wSaltBridge * wBur;
                        float gVal = d3SmoothGate(4.5f - d, 0.0f, 1.0f);
                        float dgVal = -d3SmoothGateDeriv(4.5f - d, 0.0f, 1.0f);
                        laneInter += wSB * gVal;
                        if (computeForce && abs(dgVal) > 1e-8f) fAcc += (wSB * dgVal) * sbHat;
                    } else {
                        float wRepSB = 0.25f * wBur;
                        float gVal = d3SmoothGate(4.5f - d, 0.0f, 1.0f);
                        float dgVal = -d3SmoothGateDeriv(4.5f - d, 0.0f, 1.0f);
                        laneInter += wRepSB * gVal;
                        if (computeForce && abs(dgVal) > 1e-8f) fAcc += (wRepSB * dgVal) * sbHat;
                    }
                }
            }
            if (computeForce) tg_force[a] += normFactor * (fAcc + fHBAcc * hbScale);
        }
    }

    // Fused parallel intramolecular energy + gradient across all 32 lanes
    float laneIntra = 0.0f;
    if (computeForce && nPairs > 0u) {
        for (uint idx = lane; idx < nAtoms * 3u; idx += 32u) {
            atomic_store_explicit(&tg_fAux[idx], 0, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint p = lane; p < nPairs; p += 32u) {
        uint packed = intraPairs[p];
        uint i = packed & 0xFFFFu;
        uint j = packed >> 16u;
        if (i >= nAtoms || j >= nAtoms) continue;
        float3 diff = tg_pos[i] - tg_pos[j];
        float r2 = dot(diff, diff);
        if (r2 >= 64.0f) continue;
        float r = max(sqrt(r2), 0.1f);
        if (computeForce) {
            float dEdR = 0.0f;
            laneIntra += vinaPairEnergyWithDeriv(ligandAtoms[i].vinaType, ligandAtoms[j].vinaType, r, dEdR);
            if (dEdR != 0.0f) {
                float3 fVec = (dEdR / r) * diff;
                d3AtomicAddForce(tg_fAux, i, fVec);
                d3AtomicAddForce(tg_fAux, j, -fVec);
            }
        } else {
            laneIntra += vinaPairEnergy(ligandAtoms[i].vinaType, ligandAtoms[j].vinaType, r);
        }
    }
    float totalInter = simd_sum(laneInter);
    float totalIntra = simd_sum(laneIntra);
    float intraDeltaRaw = totalIntra - refIntra;
    float intraScale = (d3.useRepulsiveOnlyIntra != 0u && intraDeltaRaw < 0.0f) ? 0.30f : 1.0f;

    if (computeForce) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (nPairs > 0u) {
            float invScale = normFactor * intraScale * (1.0f / kD3ForceScale);
            for (uint a = lane; a < nAtoms; a += 32u) {
                float3 fIntra = float3(
                    float(atomic_load_explicit(&tg_fAux[a * 3u + 0u], memory_order_relaxed)),
                    float(atomic_load_explicit(&tg_fAux[a * 3u + 1u], memory_order_relaxed)),
                    float(atomic_load_explicit(&tg_fAux[a * 3u + 2u], memory_order_relaxed))
                ) * invScale;
                tg_force[a] += fIntra;
                atomic_store_explicit(&tg_fAux[a * 3u + 0u], 0, memory_order_relaxed);
                atomic_store_explicit(&tg_fAux[a * 3u + 1u], 0, memory_order_relaxed);
                atomic_store_explicit(&tg_fAux[a * 3u + 2u], 0, memory_order_relaxed);
            }
        } else {
            for (uint idx = lane; idx < nAtoms * 3u; idx += 32u) {
                atomic_store_explicit(&tg_fAux[idx], 0, memory_order_relaxed);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fused parallel 1-4 steric clash repulsion (energy + gradient across all 32 lanes)
    float laneClash14 = 0.0f;
    if (d3.wClash14 > 0.0f) {
        for (uint p14 = lane; p14 < d3.numPairs14; p14 += 32u) {
            Drusina14PairV3 pr = pairs14[p14];
            if (pr.atom0 < 0 || pr.atom1 < 0 || uint(pr.atom0) >= nAtoms || uint(pr.atom1) >= nAtoms) continue;
            float3 diff = tg_pos[pr.atom0] - tg_pos[pr.atom1];
            float d = length(diff);
            if (d < pr.rCut) {
                float ov = pr.rCut - d;
                laneClash14 += d3.wClash14 * ov * ov;
                if (computeForce) {
                    float r = max(d, 0.1f);
                    float dEdR = 2.0f * d3.wClash14 * (r - pr.rCut);
                    float3 fVec = (normFactor * dEdR / r) * diff;
                    d3AtomicAddForce(tg_fAux, uint(pr.atom0), fVec);
                    d3AtomicAddForce(tg_fAux, uint(pr.atom1), -fVec);
                }
            }
        }
    }
    float totalClash14 = simd_sum(laneClash14);

    // Fused parallel Blondel-Karplus physical-chemistry torsions (energy + gradient across all 32 lanes)
    float laneTors = 0.0f;
    for (uint ti = lane; ti < d3.numTorsionsV3; ti += 32u) {
        DrusinaTorsionV3 tr = torsionsV3[ti];
        if (tr.atom0 < 0 || tr.atom1 < 0 || tr.atom2 < 0 || tr.atom3 < 0 ||
            uint(tr.atom0) >= nAtoms || uint(tr.atom1) >= nAtoms ||
            uint(tr.atom2) >= nAtoms || uint(tr.atom3) >= nAtoms) continue;
        float3 b0 = tg_pos[tr.atom0] - tg_pos[tr.atom1];
        float3 b1 = tg_pos[tr.atom2] - tg_pos[tr.atom1];
        float3 b2 = tg_pos[tr.atom3] - tg_pos[tr.atom2];
        float len1 = length(b1);
        if (len1 < 1e-5f) continue;
        float3 u = b1 / len1;
        float3 v = b0 - dot(b0, u) * u;
        float3 w = b2 - dot(b2, u) * u;
        float phi = atan2(dot(cross(u, v), w), dot(v, w));
        laneTors += (tr.kind == 0) ? (tr.weight * 0.5f * (1.0f + cos(3.0f * phi)))
                                   : (tr.weight * 0.5f * (1.0f - cos(2.0f * phi)));
        if (computeForce) {
            float3 m = cross(b0, b1);
            float3 n = cross(b1, b2);
            float m2 = dot(m, m);
            float n2 = dot(n, n);
            if (m2 >= 1e-8f && n2 >= 1e-8f) {
                float dEdPhi = (tr.kind == 0) ? (-1.5f * tr.weight * sin(3.0f * phi))
                                              : (tr.weight * sin(2.0f * phi));
                float sc = normFactor * dEdPhi;
                float3 g0 = (len1 / m2) * m;
                float3 g3 = (len1 / n2) * n;
                float invLen1_2 = 1.0f / (len1 * len1);
                float c0 = dot(b0, b1) * invLen1_2;
                float c2 = dot(b2, b1) * invLen1_2;
                float3 g1 = (c0 - 1.0f) * g0 + c2 * g3;
                float3 g2 = -c0 * g0 - (1.0f + c2) * g3;
                d3AtomicAddForce(tg_fAux, uint(tr.atom0), sc * g0);
                d3AtomicAddForce(tg_fAux, uint(tr.atom1), sc * g1);
                d3AtomicAddForce(tg_fAux, uint(tr.atom2), sc * g2);
                d3AtomicAddForce(tg_fAux, uint(tr.atom3), sc * g3);
            }
        }
    }
    float totalTors = simd_sum(laneTors);

    if (computeForce) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint a = lane; a < nAtoms; a += 32u) {
            float3 fAux = float3(
                float(atomic_load_explicit(&tg_fAux[a * 3u + 0u], memory_order_relaxed)),
                float(atomic_load_explicit(&tg_fAux[a * 3u + 1u], memory_order_relaxed)),
                float(atomic_load_explicit(&tg_fAux[a * 3u + 2u], memory_order_relaxed))
            ) * (1.0f / kD3ForceScale);
            tg_force[a] += fAux;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float cPen = 0.0f;
    if (pharmaParams.numConstraints > 0u) {
        if (lane == 0u) {
            if (computeForce) {
                cPen = evaluateConstraintPenaltyWithGrad(
                    tg_pos, tg_force, ligandAtoms, nAtoms,
                    pharmaConstraints, pharmaParams, +1.0f);
            } else {
                cPen = evaluateConstraintPenalty(
                    tg_pos, ligandAtoms, nAtoms, pharmaConstraints, pharmaParams);
            }
        }
        if (computeForce) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        cPen = simd_broadcast_first(cPen);
    }
    float intraDelta = intraScale * intraDeltaRaw;
    return (totalInter + totalClash14 + totalTors + intraDelta) * normFactor + wPenalty * boundary + cPen;
}

static inline float2 d3ProjectGrad(
    threadgroup const float3 *tg_pos,
    threadgroup const float3 *tg_force,
    float3                    translation,
    uint                      nAtoms,
    uint                      nTor,
    constant TorsionEdge     *torsionEdges,
    constant int32_t         *movingIndices,
    uint                      lane)
{
    float3 laneF = float3(0.0f);
    float3 laneTau = float3(0.0f);
    for (uint a = lane; a < nAtoms; a += 32u) {
        float3 f = tg_force[a];
        laneF += f;
        laneTau += cross(tg_pos[a] - translation, f);
    }
    float3 sumF = simd_sum(laneF);
    float3 sumTau = simd_sum(laneTau);

    float2 g = float2(0.0f);
    if (lane < 3u) g.x = sumF[lane];
    else if (lane < 6u) g.x = sumTau[lane - 3u];

    if (lane >= 6u && (lane - 6u) < nTor) {
        TorsionEdge edge = torsionEdges[lane - 6u];
        if (edge.movingCount > 0 && edge.atom1 >= 0 && uint(edge.atom1) < nAtoms
            && edge.atom2 >= 0 && uint(edge.atom2) < nAtoms) {
            float3 piv = tg_pos[edge.atom1];
            float3 ax = d3Unit(tg_pos[edge.atom2] - piv);
            float gt = 0.0f;
            for (int i = 0; i < edge.movingCount; i++) {
                int idx = movingIndices[edge.movingStart + i];
                if (idx >= 0 && uint(idx) < nAtoms) {
                    gt += dot(ax, cross(tg_pos[idx] - piv, tg_force[idx]));
                }
            }
            g.x = gt;
        }
    }
    if ((lane + 26u) < nTor) {
        TorsionEdge edge = torsionEdges[lane + 26u];
        if (edge.movingCount > 0 && edge.atom1 >= 0 && uint(edge.atom1) < nAtoms
            && edge.atom2 >= 0 && uint(edge.atom2) < nAtoms) {
            float3 piv = tg_pos[edge.atom1];
            float3 ax = d3Unit(tg_pos[edge.atom2] - piv);
            float gt = 0.0f;
            for (int i = 0; i < edge.movingCount; i++) {
                int idx = movingIndices[edge.movingStart + i];
                if (idx >= 0 && uint(idx) < nAtoms) {
                    gt += dot(ax, cross(tg_pos[idx] - piv, tg_force[idx]));
                }
            }
            g.y = gt;
        }
    }
    return g;
}

/// Continuous explicit Drusina v3 SIMD L-BFGS local refinement (1 SIMD group = 32 lanes per pose).
/// Used during cluster reranking so metal binders (e.g. Zn2+ sulfonamides) and directional H-bonds
/// relax directly into continuous Drusina v3 minima instead of Vina's steric metal clash wall.
kernel void localSearchExplicitDrusinaSIMD(
    device DockPose               *poses          [[buffer(0)]],
    constant DockLigandAtom       *ligandAtoms    [[buffer(1)]],
    constant DrusinaLigandAtomV3  *ligV3          [[buffer(2)]],
    device const DrusinaProteinAtomV3 *protV3     [[buffer(3)]],
    constant GridParams           &gridParams     [[buffer(4)]],
    constant GAParams             &gaParams       [[buffer(5)]],
    constant TorsionEdge          *torsionEdges   [[buffer(6)]],
    constant int32_t              *movingIndices  [[buffer(7)]],
    constant uint32_t             *intraPairs     [[buffer(8)]],
    constant DrusinaV3Params      &d3             [[buffer(9)]],
    constant Drusina14PairV3      *pairs14        [[buffer(10)]],
    constant DrusinaTorsionV3     *torsionsV3     [[buffer(11)]],
    constant DrusinaSaltBridgeGroupV3 *sbGroups   [[buffer(12)]],
    constant PharmacophoreConstraint *pharmaConstraints [[buffer(15)]],
    constant PharmacophoreParams  &pharmaParams   [[buffer(16)]],
    uint                           tgIdx          [[threadgroup_position_in_grid]],
    uint                           lane           [[thread_index_in_threadgroup]])
{
    if (tgIdx >= gaParams.populationSize) return;

    device DockPose &pose = poses[tgIdx];
    uint nAtoms = min(gaParams.numLigandAtoms, 128u);
    uint nTor   = min(gaParams.numTorsions, 32u);
    uint nPairs = gaParams.numIntraPairs;
    uint nProt  = d3.numPocketProteinAtoms;
    float normFactor = vinaRotNormalization(float(nTor));
    float3 searchMin = searchBoxMin(gridParams);
    float3 searchMax = searchBoxMax(gridParams);

    threadgroup float3     tg_pos[128];
    threadgroup float3     tg_force[128];
    threadgroup atomic_int tg_fAux[128 * 3];
    threadgroup uint       tg_protTile[32];

    float3 translation = pose.translation;
    float4 rotation = pose.rotation;
    bool torInX = (lane >= 6u && (lane - 6u) < nTor);
    bool torInY = ((lane + 26u) < nTor);
    float2 torsions = float2(0.0f);
    if (torInX) torsions.x = pose.torsions[lane - 6u];
    if (torInY) torsions.y = pose.torsions[lane + 26u];

    d3TransformAtomsSIMD(tg_pos, ligandAtoms, nAtoms, translation, rotation, torsions,
                         torsionEdges, movingIndices, nTor, lane);
    float curE = d3ExplicitEnergyAndForce(
        tg_pos, tg_force, tg_fAux, tg_protTile, ligandAtoms, ligV3, nAtoms, protV3, nProt, intraPairs, nPairs, pairs14,
        torsionsV3, sbGroups,
        gridParams, d3, gaParams.referenceIntraEnergy, normFactor,
        pharmaConstraints, pharmaParams, true, lane);
    float2 grad = d3ProjectGrad(tg_pos, tg_force, translation, nAtoms, nTor, torsionEdges, movingIndices, lane);

    constexpr uint kHist = 5u;
    float2 sHist[kHist], yHist[kHist];
    float  rho[kHist];
    uint   stored = 0u, head = 0u;
    float  gamma = 1.0f;

    int maxSteps = max(int(gaParams.localSearchSteps), 1);
    for (int step = 0; step < maxSteps; step++) {
        // Two-loop L-BFGS direction
        float2 q = grad;
        float aHist[kHist];
        for (uint i = 0u; i < stored; i++) {
            uint idx = (head + kHist - 1u - i) % kHist;
            float ai = rho[idx] * d3LsDot(sHist[idx], q);
            aHist[i] = ai;
            q -= ai * yHist[idx];
        }
        float2 r = gamma * q;
        for (int i = int(stored) - 1; i >= 0; i--) {
            uint idx = (head + kHist - 1u - uint(i)) % kHist;
            float bi = rho[idx] * d3LsDot(yHist[idx], r);
            r += (aHist[i] - bi) * sHist[idx];
        }
        float2 dir = -r;
        // Box projection on translation
        if (lane < 3u) {
            if ((translation[lane] <= searchMin[lane] && dir.x < 0.0f) ||
                (translation[lane] >= searchMax[lane] && dir.x > 0.0f)) {
                dir.x = 0.0f;
            }
        }
        float slope = d3LsDot(grad, dir);
        if (slope >= -1e-9f) {
            dir = -grad;
            if (lane < 3u) {
                if ((translation[lane] <= searchMin[lane] && dir.x < 0.0f) ||
                    (translation[lane] >= searchMax[lane] && dir.x > 0.0f)) dir.x = 0.0f;
            }
            slope = d3LsDot(grad, dir);
            stored = 0u; head = 0u; gamma = 1.0f;
        }
        if (slope > -1e-9f) break;

        float3 dTrans = float3(d3LsComp(dir, 0u), d3LsComp(dir, 1u), d3LsComp(dir, 2u));
        float3 dRot   = float3(d3LsComp(dir, 3u), d3LsComp(dir, 4u), d3LsComp(dir, 5u));
        float laneTMax = 0.0f;
        if (torInX) laneTMax = abs(dir.x);
        if (torInY) laneTMax = max(laneTMax, abs(dir.y));
        float tNorm = length(dTrans);
        float rNorm = length(dRot);
        float torMax = simd_max(laneTMax);

        float alpha = 1.0f;
        if (tNorm  > 1e-12f) alpha = min(alpha, 0.5f / tNorm);
        if (rNorm  > 1e-12f) alpha = min(alpha, 0.35f / rNorm);
        if (torMax > 1e-12f) alpha = min(alpha, 0.35f / torMax);

        float prevE = curE;
        float3 trT = translation;
        float4 trR = rotation;
        float2 trTor = torsions;
        bool accepted = false;
        for (uint attempt = 0u; attempt < 8u; attempt++) {
            trT = clamp(translation + alpha * dTrans, searchMin, searchMax);
            trR = d3LsQuatInc(rotation, alpha * dRot);
            if (torInX) trTor.x = d3LsWrapAngle(torsions.x + alpha * dir.x);
            if (torInY) trTor.y = d3LsWrapAngle(torsions.y + alpha * dir.y);

            d3TransformAtomsSIMD(tg_pos, ligandAtoms, nAtoms, trT, trR, trTor,
                                 torsionEdges, movingIndices, nTor, lane);
            float trialE = d3ExplicitEnergyAndForce(
                tg_pos, tg_force, tg_fAux, tg_protTile, ligandAtoms, ligV3, nAtoms, protV3, nProt, intraPairs, nPairs, pairs14,
                torsionsV3, sbGroups,
                gridParams, d3, gaParams.referenceIntraEnergy, normFactor,
                pharmaConstraints, pharmaParams, false, lane);
            if (trialE <= prevE + 1e-4f * alpha * slope) {
                curE = trialE;
                accepted = true;
                break;
            }
            alpha *= 0.5f;
        }
        if (!accepted) break;

        float2 applied = float2(0.0f);
        if (lane < 3u) applied.x = trT[lane] - translation[lane];
        else if (lane < 6u) applied.x = alpha * dir.x;
        else if (torInX) applied.x = d3LsWrapAngle(trTor.x - torsions.x);
        if (torInY) applied.y = d3LsWrapAngle(trTor.y - torsions.y);
        translation = trT;
        rotation = trR;
        torsions = trTor;

        if (step + 1 >= maxSteps || (step >= 3 && (prevE - curE) < 1e-4f)) break;

        d3ExplicitEnergyAndForce(
            tg_pos, tg_force, tg_fAux, tg_protTile, ligandAtoms, ligV3, nAtoms, protV3, nProt, intraPairs, nPairs, pairs14,
            torsionsV3, sbGroups,
            gridParams, d3, gaParams.referenceIntraEnergy, normFactor,
            pharmaConstraints, pharmaParams, true, lane);
        float2 gradNext = d3ProjectGrad(tg_pos, tg_force, translation, nAtoms, nTor, torsionEdges, movingIndices, lane);
        float2 y = gradNext - grad;
        float curv = d3LsDot(applied, y);
        if (curv > 1e-10f) {
            sHist[head] = applied;
            yHist[head] = y;
            rho[head] = 1.0f / curv;
            gamma = curv / max(d3LsDot(y, y), 1e-20f);
            head = (head + 1u) % kHist;
            stored = min(stored + 1u, kHist);
        }
        grad = gradNext;
    }

    if (lane == 0u) {
        pose.translation = translation;
        pose.rotation = rotation;
        pose.energy = curE;
    }
    if (torInX) pose.torsions[lane - 6u] = torsions.x;
    if (torInY) pose.torsions[lane + 26u] = torsions.y;
}
